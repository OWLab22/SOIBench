"""Single-event causal analyzers for VLT text updates and MLLM-SR write-backs.

Implements the exact paired state-agreeing windows used in the paper's
supplementary mechanistic analyses:
- VLT first-update transitions (``u+5..u+59``, recovered vs. lost).
- MLLM-SR state-agreeing write-backs (``c-15..c-1`` agreeing, ``c+5..c+59``
  decisive corrections vs. decisive failures).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from ..geometry import batch_iou_xywh
from .dataset import EvaluationSequence, load_boxes_txt, resolve_soi_tracking_row


def analyze_vlt_first_update(
    orig_dir: str | Path,
    soi_dir: str | Path,
    sequences: Sequence[EvaluationSequence],
    anno_root: str | Path,
    window: int = 60,
    post_offset: int = 5,
    on_target_iou: float = 0.5,
    diverge_iou: float = 0.5,
) -> Dict[str, float]:
    """Measure post-update divergence, recovery, and loss after the first retained SOI text update."""
    orig_dir = Path(orig_dir)
    soi_dir = Path(soi_dir)
    anno_root = Path(anno_root)

    total_candidates = 0
    eligible = 0
    diverged = 0
    recovered = 0
    lost = 0
    deltas = []

    for seq in sequences:
        candidates = [
            anno_root / seq.subset / f"{seq.annotation_id}_descriptions.jsonl",
            anno_root / seq.subset / f"{seq.name}_descriptions.jsonl",
        ]
        anno_path = next((p for p in candidates if p.is_file()), None)
        if anno_path is None:
            continue

        update_rows = []
        with anno_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if str(rec.get("status", "")).lower() == "skip":
                    continue
                pos = resolve_soi_tracking_row(seq, rec)
                if pos is not None:
                    update_rows.append(pos)
        if not update_rows:
            continue
        u = min(update_rows)
        if u + window >= seq.num_frames:
            continue

        total_candidates += 1
        orig_boxes = load_boxes_txt(orig_dir / f"{seq.name}.txt")
        soi_boxes = load_boxes_txt(soi_dir / f"{seq.name}.txt")
        if not np.allclose(orig_boxes[:u], soi_boxes[:u]):
            continue

        eligible += 1
        w = slice(u, u + window)
        if (batch_iou_xywh(orig_boxes[w], soi_boxes[w]) < diverge_iou).any():
            diverged += 1

        p = slice(u + post_offset, u + window)
        gt = seq.ground_truth_rect
        mean_orig = float(batch_iou_xywh(orig_boxes[p], gt[p]).mean())
        mean_soi = float(batch_iou_xywh(soi_boxes[p], gt[p]).mean())
        deltas.append(mean_soi - mean_orig)
        if mean_orig < on_target_iou <= mean_soi:
            recovered += 1
        elif mean_soi < on_target_iou <= mean_orig:
            lost += 1

    return {
        "candidate_sequences": total_candidates,
        "eligible_sequences": eligible,
        "diverged": diverged,
        "recovered": recovered,
        "lost": lost,
        "net_recovered": recovered - lost,
        "mean_post_delta_iou": float(np.mean(deltas)) if deltas else 0.0,
    }


def analyze_mllm_writebacks(
    rgb_dir: str | Path,
    vlm_dir: str | Path,
    records_dir: str | Path,
    sequences: Sequence[EvaluationSequence],
    pre_window: int = 15,
    post_start: int = 5,
    post_end: int = 60,
    agree_iou: float = 0.9,
    low_iou: float = 0.2,
    high_iou: float = 0.6,
) -> Dict[str, int]:
    """Count total write-backs, state-agreeing write-backs, decisive corrections, and failures."""
    rgb_dir = Path(rgb_dir)
    vlm_dir = Path(vlm_dir)
    records_dir = Path(records_dir)

    writebacks = 0
    agreeing = 0
    corrections = 0
    failures = 0

    for seq in sequences:
        rec_candidates = [
            records_dir / f"{seq.name}_mllm_sr.jsonl",
            records_dir / f"{seq.name}_vlm_assist.jsonl",
        ]
        rec_path = next((p for p in rec_candidates if p.is_file()), None)
        if rec_path is None:
            continue

        gt = seq.ground_truth_rect
        valid = (gt[:, 2] > 0.0) & (gt[:, 3] > 0.0)
        rgb = load_boxes_txt(rgb_dir / f"{seq.name}.txt")
        ast = load_boxes_txt(vlm_dir / f"{seq.name}.txt")

        # Deduplicate reruns: latest record per frame_id wins
        accepted: Dict[int, Dict] = {}
        with rec_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row["frame_id"])
                is_wb = bool(row.get("written_back") or row.get("corrected"))
                if is_wb:
                    accepted[fid] = row
                else:
                    accepted.pop(fid, None)

        iou_rgb = batch_iou_xywh(rgb, gt)
        iou_ast = batch_iou_xywh(ast, gt)
        iou_same = batch_iou_xywh(rgb, ast)

        for c, row in accepted.items():
            if c < pre_window + 1 or c + post_end >= len(gt):
                continue
            if valid[c + post_start : c + post_end].mean() <= 0.9:
                continue
            writebacks += 1
            if iou_same[c - pre_window : c].mean() <= agree_iou:
                continue
            agreeing += 1

            mllm_box = row.get("mllm_box") if row.get("mllm_box") is not None else row.get("vlm_box")
            t_iou = float(batch_iou_xywh(np.asarray([row["tracker_box"]], dtype=np.float64), gt[c : c + 1])[0])
            v_iou = float(batch_iou_xywh(np.asarray([mllm_box], dtype=np.float64), gt[c : c + 1])[0])
            post_rgb = float(iou_rgb[c + post_start : c + post_end].mean())
            post_ast = float(iou_ast[c + post_start : c + post_end].mean())

            if t_iou < low_iou and v_iou >= high_iou and post_rgb < low_iou and post_ast >= high_iou:
                corrections += 1
            if t_iou >= high_iou and v_iou < low_iou and post_rgb >= high_iou and post_ast < low_iou:
                failures += 1

    return {
        "writebacks": writebacks,
        "agreeing": agreeing,
        "corrections": corrections,
        "failures": failures,
    }
