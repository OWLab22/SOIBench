"""Plug-in MLLM-SR processor: Trigger -> Full-frame MLLM Localization -> State Write-Back."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import numpy as np

from ..geometry import iou_xywh, valid_xywh
from ..text_protocol import DynamicSOITextLoader
from .backends import GroundingBackend, build_locator
from .config import MLLMSRConfig
from .triggers import TriggerPolicy


@dataclass
class MLLMSRResult:
    final_box: Sequence[float]
    tracker_box: Sequence[float]
    mllm_box: Optional[Sequence[float]]
    called: bool
    written_back: bool
    reason: str
    text: str = ""
    has_soi_text: bool = False
    raw: Any = None


class MLLMSRProcessor:
    """Stateless-interface wrapper plugging MLLM-SR into any unmodified RGB tracker."""

    def __init__(self, config: MLLMSRConfig, backend: Optional[GroundingBackend] = None):
        self.config = config
        self.text_loader = DynamicSOITextLoader(config.anno_root, config.text)
        self.trigger = TriggerPolicy(config.trigger)
        self.backend = backend or build_locator(config.grounding)
        self.record_dir = config.resolve_record_dir()
        self.cache_dir = config.resolve_cache_dir()
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def reset_sequence(self, seq_name: str) -> None:
        self.trigger.reset()
        self.text_loader.reset(seq_name)
        if self.record_dir:
            rec_file = self.record_dir / f"{seq_name}_mllm_sr.jsonl"
            if rec_file.exists():
                rec_file.unlink()

    def _cache_path(self, seq_name: str, frame_id: int, text: str, shape: tuple) -> Optional[Path]:
        if not self.cache_dir or not self.config.grounding.use_cache:
            return None
        key = f"{self.config.grounding.model_id}|{seq_name}|{frame_id}|{shape[0]}x{shape[1]}|{text}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def _append_record(self, seq_name: str, record: Dict[str, Any]) -> None:
        if not self.record_dir:
            return
        path = self.record_dir / f"{seq_name}_mllm_sr.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def step(
        self,
        seq_name: str,
        frame_id: int,
        image: np.ndarray,
        tracker_box: Sequence[float],
        confidence: float,
        peak_info: Optional[Dict[str, Any]] = None,
        gt_box: Optional[Sequence[float]] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> MLLMSRResult:
        """Process one frame; when ``result.written_back`` is True, write ``result.final_box`` into tracker state."""
        tinfo = self.text_loader.get(seq_name, frame_id)
        text = tinfo["text"]
        has_soi = tinfo["has_soi_text"]
        pinfo = dict(peak_info or {})
        multi_peak = bool(pinfo.get("multi_peak", False))

        decision = self.trigger.decide(
            frame_id=frame_id,
            confidence=confidence,
            has_soi_text=has_soi,
            multi_peak=multi_peak,
            peak_info=pinfo,
        )

        record: Dict[str, Any] = {
            "seq_name": seq_name,
            "frame_id": frame_id,
            "confidence": float(confidence),
            "tracker_box": [float(v) for v in tracker_box],
            "final_box": [float(v) for v in tracker_box],
            "mllm_box": None,
            "has_soi_text": has_soi,
            "text_source_frame": tinfo["source_frame"],
            "text_age": tinfo["text_age"],
            "text": text,
            "called": False,
            "written_back": False,
            "trigger_reason": decision.reason,
        }
        if gt_box is not None:
            record["tracker_iou"] = iou_xywh(tracker_box, gt_box)
            record["final_iou"] = record["tracker_iou"]

        if not decision.should_call:
            self._append_record(seq_name, record)
            return MLLMSRResult(
                final_box=list(map(float, tracker_box)),
                tracker_box=list(map(float, tracker_box)),
                mllm_box=None,
                called=False,
                written_back=False,
                reason=decision.reason,
                text=text,
                has_soi_text=has_soi,
            )

        self.trigger.mark_called(frame_id)
        cpath = self._cache_path(seq_name, frame_id, text, image.shape)
        if cpath and cpath.is_file():
            out = json.loads(cpath.read_text(encoding="utf-8"))
        else:
            out = self.backend.ground(image, text, context=extra_context)
            if cpath and out.get("request_ok"):
                cpath.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

        mllm_box = out.get("box")
        valid = valid_xywh(mllm_box)
        final_box = [float(v) for v in mllm_box] if valid else [float(v) for v in tracker_box]

        record.update({
            "called": True,
            "written_back": valid,
            "mllm_box": [float(v) for v in mllm_box] if valid else None,
            "final_box": final_box,
            "raw": out.get("raw"),
        })
        if gt_box is not None:
            record["mllm_iou"] = iou_xywh(mllm_box, gt_box) if valid else 0.0
            record["final_iou"] = iou_xywh(final_box, gt_box)

        self._append_record(seq_name, record)
        return MLLMSRResult(
            final_box=final_box,
            tracker_box=list(map(float, tracker_box)),
            mllm_box=[float(v) for v in mllm_box] if valid else None,
            called=True,
            written_back=valid,
            reason=f"{decision.reason}|{'write_back' if valid else 'invalid_box'}",
            text=text,
            has_soi_text=has_soi,
            raw=out.get("raw"),
        )
