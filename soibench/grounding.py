"""Standalone 5,560-keyframe MLLM & Human text-guided localization evaluator (Section 5.5)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

from .geometry import corners_to_xywh, iou_xywh, xyxy_to_xywh


ORDINAL_CUE_PATTERN = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(st|nd|rd|th))\b",
    re.IGNORECASE,
)


def has_ordinal_cue(l4_text: str) -> bool:
    """Return True if L4 contains an explicit ordinal spatial cue (396 frames in SOIBench)."""
    return bool(ORDINAL_CUE_PATTERN.search(str(l4_text or "")))


def load_grounding_predictions(pred_jsonl: str | Path) -> Dict[Tuple[str, str, int], Dict]:
    """Load JSONL predictions indexed by ``(dataset, seq_name, frame_idx)``."""
    out: Dict[Tuple[str, str, int], Dict] = {}
    with Path(pred_jsonl).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (str(r["dataset"]).lower(), str(r["seq_name"]), int(r["frame_idx"]))
            out[key] = r
    return out


def compute_prediction_iou(pred_rec: Optional[Dict], gt_xywh: List[float]) -> float:
    """Return IoU with GT (invalid / missing predictions score 0.0, matching Table 5)."""
    if pred_rec is None:
        return 0.0
    if "iou_gt" in pred_rec and pred_rec["iou_gt"] is not None:
        return float(pred_rec["iou_gt"])
    boxes = pred_rec.get("pred_bboxes_xyxy") or []
    if boxes:
        return iou_xywh(xyxy_to_xywh(boxes[0]), gt_xywh)
    if pred_rec.get("pred_box_xywh"):
        return iou_xywh(pred_rec["pred_box_xywh"], gt_xywh)
    return 0.0


def evaluate_grounding_protocol(
    anno_root: str | Path,
    model_prediction_files: Dict[str, str | Path],
) -> Dict[str, Dict]:
    """Evaluate one or more MLLM prediction JSONLs alongside the independent human reference."""
    anno_root = Path(anno_root)
    preds_by_model = {name: load_grounding_predictions(path) for name, path in model_prediction_files.items()}
    if not preds_by_model:
        raise ValueError("Provide at least one model prediction JSONL.")

    # Canonical keyframe set = keys present in the protocol predictions
    first_model = next(iter(preds_by_model.values()))
    protocol_keys = set(first_model.keys())

    rows: List[Dict] = []
    for path in sorted(anno_root.glob("*/*.jsonl")):
        subset = path.parent.name.lower()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                seq_name = rec.get("sequence_name") or path.name.removesuffix("_descriptions.jsonl")
                fidx = int(rec["frame_idx"])
                key = (subset, seq_name, fidx)
                if key not in protocol_keys:
                    continue
                gt_corners = rec.get("gt_box") or rec.get("gt_box_1")
                gt_xywh = corners_to_xywh(gt_corners) if gt_corners else [0, 0, 0, 0]
                l4 = (rec.get("output-en") or {}).get("level4", "")
                human_iou = float(rec["iou"]) if rec.get("iou") is not None else (
                    iou_xywh(corners_to_xywh(rec["pred_boxes"]), gt_xywh) if rec.get("pred_boxes") else 0.0
                )
                row = {
                    "dataset": subset,
                    "seq_name": seq_name,
                    "frame_idx": fidx,
                    "ordinal": has_ordinal_cue(l4),
                    "Human": human_iou,
                }
                for mname, mpreds in preds_by_model.items():
                    row[mname] = compute_prediction_iou(mpreds.get(key), gt_xywh)
                rows.append(row)

    def summarize_locator(name: str) -> Dict:
        vals_all = np.asarray([r[name] for r in rows], dtype=np.float64)
        vals_ord = np.asarray([r[name] for r in rows if r["ordinal"]], dtype=np.float64)
        vals_oth = np.asarray([r[name] for r in rows if not r["ordinal"]], dtype=np.float64)
        return {
            "frames": int(vals_all.size),
            "ordinal_frames": int(vals_ord.size),
            "other_frames": int(vals_oth.size),
            "mIoU": float(vals_all.mean()) if vals_all.size else 0.0,
            "other_mIoU": float(vals_oth.mean()) if vals_oth.size else 0.0,
            "ordinal_mIoU": float(vals_ord.mean()) if vals_ord.size else 0.0,
            "ordinal_delta": float(vals_ord.mean() - vals_oth.mean()) if (vals_ord.size and vals_oth.size) else 0.0,
            "Acc@0.25": float((vals_all >= 0.25).mean() * 100.0) if vals_all.size else 0.0,
            "Acc@0.50": float((vals_all >= 0.50).mean() * 100.0) if vals_all.size else 0.0,
            "Acc@0.75": float((vals_all >= 0.75).mean() * 100.0) if vals_all.size else 0.0,
        }

    summary = {m: summarize_locator(m) for m in [*preds_by_model.keys(), "Human"]}
    return summary
