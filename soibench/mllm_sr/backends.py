"""OpenAI/vLLM-compatible MLLM spatial grounding backends for MLLM-SR."""

from __future__ import annotations

import ast
import base64
from io import BytesIO
import json
import os
import re
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

from ..geometry import clip_xywh, xyxy_to_xywh
from .config import GroundingConfig


GROUNDING_PROMPT_TEMPLATE = (
    "Locate the single target object described below. "
    "There may be similar distractors. Use the description to choose the correct target. "
    "Return only JSON with bbox_2d=[x1,y1,x2,y2] using normalized coordinates from 0 to 1000.\n"
    "Description: {text}"
)


def parse_bbox_from_response(raw: str, image_shape: Tuple[int, ...]) -> Optional[list]:
    """Parse [x1, y1, x2, y2] from JSON or bracketed text and rescale [0, 1000] to pixel xywh."""
    if not raw:
        return None
    text = str(raw).strip()
    if "```" in text:
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else text
        if text.lower().startswith("json"):
            text = text[4:].strip()
    data = None
    try:
        data = json.loads(text)
    except Exception:
        try:
            data = ast.literal_eval(text)
        except Exception:
            m = re.search(
                r"\[\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*\]",
                text,
            )
            if m:
                data = {"bbox_2d": ast.literal_eval(m.group(0))}

    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return None
    coords = data.get("bbox_2d") or data.get("bbox")
    if not coords or len(coords) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in coords]
    except Exception:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    h, w = float(image_shape[0]), float(image_shape[1])
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1000.0:
        x1, x2 = x1 / 1000.0 * w, x2 / 1000.0 * w
        y1, y2 = y1 / 1000.0 * h, y2 / 1000.0 * h
    return clip_xywh(xyxy_to_xywh([x1, y1, x2, y2]), image_shape)


class GroundingBackend:
    """Abstract base class for single-frame MLLM locators."""

    def __init__(self, config: GroundingConfig):
        self.config = config

    def ground(self, image: np.ndarray, text: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        raise NotImplementedError


class MockGroundingBackend(GroundingBackend):
    """Deterministic offline backend for unit tests and zero-GPU smoke verification."""

    def __init__(self, config: Optional[GroundingConfig] = None, box_fn: Optional[Callable] = None):
        super().__init__(config or GroundingConfig(backend="mock", use_cache=False))
        self.box_fn = box_fn

    def ground(self, image: np.ndarray, text: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ctx = dict(context or {})
        if self.box_fn is not None:
            box = self.box_fn(image, text, ctx)
        elif "mock_box" in ctx:
            box = list(map(float, ctx["mock_box"]))
        else:
            h, w = image.shape[:2]
            box = [w * 0.25, h * 0.25, w * 0.5, h * 0.5]
        return {"box": box, "raw": json.dumps({"bbox_2d": box}), "success": box is not None, "request_ok": True}


class OpenAICompatibleLocator(GroundingBackend):
    """OpenAI-compatible MLLM locator (works with local vLLM, DashScope, OpenRouter, OpenAI)."""

    def __init__(self, config: GroundingConfig):
        super().__init__(config)
        api_key = config.api_key or os.getenv("SOIBENCH_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=config.api_url)

    def _encode_jpeg(self, image: np.ndarray) -> str:
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
        buf = BytesIO()
        pil.save(buf, format="JPEG", quality=self.config.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def ground(self, image: np.ndarray, text: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        b64 = self._encode_jpeg(image)
        prompt = GROUNDING_PROMPT_TEMPLATE.format(text=text)
        req: Dict[str, Any] = {
            "model": self.config.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.enable_thinking is not None:
            req["extra_body"] = {"enable_thinking": self.config.enable_thinking}
        try:
            resp = self.client.chat.completions.create(**req)
            raw = resp.choices[0].message.content or ""
            box = parse_bbox_from_response(raw, image.shape)
            return {"box": box, "raw": raw, "success": box is not None, "request_ok": True}
        except Exception as exc:
            return {"box": None, "raw": str(exc), "success": False, "request_ok": False}


def build_locator(config: GroundingConfig) -> GroundingBackend:
    if config.backend == "mock":
        return MockGroundingBackend(config)
    if config.backend in ("openai", "qwen_api", "vllm"):
        return OpenAICompatibleLocator(config)
    raise ValueError(f"Unsupported grounding backend: {config.backend}")
