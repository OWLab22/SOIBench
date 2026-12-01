#!/usr/bin/env python3
"""Concurrent, resumable OpenAI/vLLM-compatible MLLM grounding runner on SOIBench keyframes.

Evaluates any new MLLM over the exact 5,560 non-skip keyframes (or a subset via --limit)
and writes JSONL predictions directly consumable by ``scripts/eval_grounding.py``.

Example:
  SOIBENCH_API_KEY=... python3 scripts/run_grounding_api.py \
      --anno-root /path/to/SOIBench/test_anno \
      --lasot-root /path/to/lasot --mgit-root /path/to/MGIT --tnl2k-root /path/to/TNL2K_test_subset \
      --api-url http://127.0.0.1:8000/v1 \
      --model Qwen/Qwen3-VL-32B-Instruct \
      --output outputs/grounding/qwen3vl_32b.jsonl \
      --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soibench.geometry import corners_to_xywh, iou_xywh, xywh_to_xyxy  # noqa: E402
from soibench.mllm_sr.backends import OpenAICompatibleLocator  # noqa: E402
from soibench.mllm_sr.config import GroundingConfig  # noqa: E402
from soibench.text_protocol import format_description  # noqa: E402


def _resolve_image_path(
    subset: str,
    seq_name: str,
    rec: Dict,
    lasot_root: Path,
    mgit_root: Path,
    tnl2k_root: Path,
) -> Optional[Path]:
    raw_path = rec.get("image_path")
    if raw_path and Path(raw_path).is_file():
        return Path(raw_path)
    fname = Path(str(raw_path)).name if raw_path else None
    fidx = int(rec["frame_idx"])

    if subset == "lasot":
        cls_name = seq_name.split("-")[0]
        img_dir = lasot_root / cls_name / seq_name / "img"
        cand = img_dir / (fname or f"{fidx + 1:08d}.jpg")
        return cand if cand.is_file() else None

    if subset == "tnl2k":
        img_dir = tnl2k_root / seq_name / "imgs"
        if not img_dir.is_dir():
            return None
        if fname and (img_dir / fname).is_file():
            return img_dir / fname
        # TNL2K annotations may use 6-digit padding while imgs/ uses 5-digit (or vice versa)
        target_num = int(Path(fname).stem) if (fname and Path(fname).stem.isdigit()) else fidx
        for cand in img_dir.iterdir():
            if cand.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and cand.stem.isdigit():
                if int(cand.stem) == target_num:
                    return cand
        return None

    if subset == "mgit":
        eval_name = seq_name.removeprefix("frame_")
        frame_dir = seq_name if seq_name.startswith("frame_") else f"frame_{eval_name}"
        for prefix in ("data/test", "data/val", "data/train", "test", "data", ""):
            base = (mgit_root / prefix / eval_name / frame_dir) if prefix else (mgit_root / eval_name / frame_dir)
            if fname and (base / fname).is_file():
                return base / fname
    return None


def collect_keyframes(
    anno_root: Path,
    lasot_root: Path,
    mgit_root: Path,
    tnl2k_root: Path,
    levels: Tuple[int, ...] = (1, 2, 3, 4),
) -> List[Dict]:
    """Collect the canonical non-skip SOIBench keyframes with non-empty English descriptions."""
    items: List[Dict] = []
    seen = set()
    for subset in ("lasot", "mgit", "tnl2k"):
        sub_dir = anno_root / subset
        if not sub_dir.is_dir():
            continue
        for path in sorted(sub_dir.glob("*.jsonl")):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if str(rec.get("status", "")).lower() == "skip":
                        continue
                    seq_name = rec.get("sequence_name") or path.name.removesuffix("_descriptions.jsonl")
                    fidx = int(rec["frame_idx"])
                    key = (subset, seq_name, fidx)
                    if key in seen:
                        continue
                    seen.add(key)
                    text = format_description(rec, levels=levels)
                    if not text:
                        continue
                    img_path = _resolve_image_path(subset, seq_name, rec, lasot_root, mgit_root, tnl2k_root)
                    if img_path is None:
                        continue
                    gt_corners = rec.get("gt_box") or rec.get("gt_box_1")
                    gt_xywh = corners_to_xywh(gt_corners) if gt_corners else [0.0, 0.0, 0.0, 0.0]
                    items.append(
                        {
                            "dataset": subset,
                            "seq_name": seq_name,
                            "frame_idx": fidx,
                            "image_path": str(img_path),
                            "text": text,
                            "gt_xywh": gt_xywh,
                        }
                    )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent OpenAI/vLLM MLLM grounding runner for SOIBench")
    parser.add_argument("--anno-root", required=True, type=Path)
    parser.add_argument("--lasot-root", required=True, type=Path)
    parser.add_argument("--mgit-root", required=True, type=Path)
    parser.add_argument("--tnl2k-root", required=True, type=Path)
    parser.add_argument("--api-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
    parser.add_argument("--model", required=True, help="Model ID served by the endpoint")
    parser.add_argument("--api-key", default="", help="Optional API key (defaults to SOIBENCH_API_KEY env var)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of keyframes (0 = all)")
    args = parser.parse_args()

    items = collect_keyframes(args.anno_root, args.lasot_root, args.mgit_root, args.tnl2k_root)
    if args.limit > 0:
        items = items[: args.limit]

    done_keys = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file():
        with args.output.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                r = json.loads(line)
                done_keys.add((str(r["dataset"]).lower(), str(r["seq_name"]), int(r["frame_idx"])))

    todo = [it for it in items if (it["dataset"], it["seq_name"], it["frame_idx"]) not in done_keys]
    print(f"Total keyframes: {len(items)} | Already completed: {len(done_keys)} | Remaining: {len(todo)}")
    if not todo:
        return

    cfg = GroundingConfig(
        backend="openai",
        model_id=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        use_cache=False,
    )
    locator = OpenAICompatibleLocator(cfg)
    lock = threading.Lock()
    completed = 0

    def process_one(item: Dict) -> Dict:
        img = np.asarray(Image.open(item["image_path"]).convert("RGB"))
        res = locator.ground(img, item["text"])
        box_xywh = res["box"]
        pred_xyxy = [xywh_to_xyxy(box_xywh)] if box_xywh is not None else []
        iou_val = iou_xywh(box_xywh, item["gt_xywh"]) if box_xywh is not None else 0.0
        return {
            "dataset": item["dataset"],
            "seq_name": item["seq_name"],
            "frame_idx": item["frame_idx"],
            "image_path": item["image_path"],
            "model": args.model,
            "pred_box_xywh": box_xywh,
            "pred_bboxes_xyxy": pred_xyxy,
            "iou_gt": iou_val,
            "raw_response": res["raw"],
            "request_ok": res["request_ok"],
        }

    with args.output.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(process_one, it) for it in todo]
            for fut in as_completed(futures):
                row = fut.result()
                with lock:
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()
                    completed += 1
                    if completed % 50 == 0 or completed == len(todo):
                        print(f"Progress: {completed}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
