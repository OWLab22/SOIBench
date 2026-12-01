"""Pure-NumPy PyTracking-compatible One-Pass Evaluation (OPE).

Reproduces PyTracking / OSTrack ``calc_seq_err_robust`` and ``extract_results``
bit-for-bit (AUC, OP50, OP75, P@20, NP@0.20) with zero PyTorch dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import EvaluationSequence, SUBSET_DISPLAY_NAMES, load_boxes_txt


OVERLAP_THRESHOLDS = np.arange(0.0, 1.0 + 0.05, 0.05, dtype=np.float64)  # 21 bins
CENTER_THRESHOLDS = np.arange(0, 51, dtype=np.float64)  # 51 bins; index 20 -> P@20
NORM_CENTER_THRESHOLDS = np.arange(0, 51, dtype=np.float64) / 100.0  # index 20 -> NP@0.20


@dataclass
class SequenceOPEResult:
    """Per-sequence frame errors and PyTracking OPE curves."""

    sequence: str
    subset: str
    overlap: np.ndarray  # (N,) float64; invalid frames == -1.0
    center_err: np.ndarray  # (N,) float64
    norm_center_err: np.ndarray  # (N,) float64
    valid: np.ndarray  # (N,) bool
    success_curve: np.ndarray  # (21,) float32
    precision_curve: np.ndarray  # (51,) float32
    norm_precision_curve: np.ndarray  # (51,) float32
    avg_overlap_valid: float


def calc_err_center_np(
    pred_bb: np.ndarray,
    anno_bb: np.ndarray,
    normalized: bool = False,
) -> np.ndarray:
    """PyTracking pixel-inclusive center error (matches ``extract_results.calc_err_center``)."""
    pred_center = pred_bb[:, :2] + 0.5 * (pred_bb[:, 2:] - 1.0)
    anno_center = anno_bb[:, :2] + 0.5 * (anno_bb[:, 2:] - 1.0)
    if normalized:
        with np.errstate(divide="ignore", invalid="ignore"):
            pred_center = pred_center / anno_bb[:, 2:]
            anno_center = anno_center / anno_bb[:, 2:]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.sum((pred_center - anno_center) ** 2, axis=1))


def calc_iou_overlap_np(pred_bb: np.ndarray, anno_bb: np.ndarray) -> np.ndarray:
    """PyTracking discrete-pixel IoU (matches ``extract_results.calc_iou_overlap``)."""
    tl = np.maximum(pred_bb[:, :2], anno_bb[:, :2])
    br = np.minimum(
        pred_bb[:, :2] + pred_bb[:, 2:] - 1.0,
        anno_bb[:, :2] + anno_bb[:, 2:] - 1.0,
    )
    sz = np.clip(br - tl + 1.0, 0.0, None)
    intersection = np.prod(sz, axis=1)
    union = np.prod(pred_bb[:, 2:], axis=1) + np.prod(anno_bb[:, 2:], axis=1) - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return intersection / union


def calc_seq_err_robust(
    pred_bb: np.ndarray,
    anno_bb: np.ndarray,
    dataset: str,
    target_visible: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy drop-in equivalent of PyTracking's ``calc_seq_err_robust``."""
    pred_bb = np.array(pred_bb, dtype=np.float64, copy=True).reshape(-1, 4)
    anno_bb = np.asarray(anno_bb, dtype=np.float64).reshape(-1, 4)

    if np.isnan(pred_bb).any() or (pred_bb[:, 2:] < 0.0).any():
        raise ValueError("Invalid tracking results (NaN or negative width/height).")
    if np.isnan(anno_bb).any() and dataset != "uav":
        raise ValueError("NaNs in ground-truth annotation.")

    if (pred_bb[:, 2:] == 0.0).any():
        for index in range(1, pred_bb.shape[0]):
            if (pred_bb[index, 2:] == 0.0).any() and not np.isnan(anno_bb[index, :]).any():
                pred_bb[index, :] = pred_bb[index - 1, :]

    if pred_bb.shape[0] != anno_bb.shape[0]:
        if dataset == "lasot" and pred_bb.shape[0] < anno_bb.shape[0]:
            raise ValueError(
                f"Length mismatch on LaSOT: pred={pred_bb.shape[0]} < gt={anno_bb.shape[0]}"
            )
        if pred_bb.shape[0] > anno_bb.shape[0]:
            pred_bb = pred_bb[: anno_bb.shape[0], :]
        else:
            pad = np.zeros((anno_bb.shape[0] - pred_bb.shape[0], 4), dtype=np.float64)
            pred_bb = np.concatenate((pred_bb, pad), axis=0)

    pred_bb[0, :] = anno_bb[0, :]

    if target_visible is not None:
        vis = np.asarray(target_visible, dtype=bool).reshape(-1)
        valid = ((anno_bb[:, 2:] > 0.0).sum(axis=1) == 2) & vis
    else:
        vis = None
        valid = (anno_bb[:, 2:] > 0.0).sum(axis=1) == 2

    err_center = calc_err_center_np(pred_bb, anno_bb, normalized=False)
    err_center_norm = calc_err_center_np(pred_bb, anno_bb, normalized=True)
    err_overlap = calc_iou_overlap_np(pred_bb, anno_bb)

    err_center[~valid] = -1.0 if dataset == "uav" else float("inf")
    err_center_norm[~valid] = -1.0
    err_overlap[~valid] = -1.0
    if dataset == "lasot" and vis is not None:
        err_center_norm[~vis] = float("inf")
        err_center[~vis] = float("inf")
    if np.isnan(err_overlap).any():
        raise ValueError("NaNs in calculated overlap.")
    return err_overlap, err_center, err_center_norm, valid


def evaluate_sequence_ope(
    pred_bb: np.ndarray,
    seq: EvaluationSequence,
    exclude_invalid_frames: bool = False,
) -> SequenceOPEResult:
    """Compute PyTracking OPE curves for a single sequence."""
    overlap, center, center_norm, valid = calc_seq_err_robust(
        pred_bb,
        seq.ground_truth_rect,
        seq.dataset,
        seq.target_visible,
    )
    seq_len = int(valid.sum()) if exclude_invalid_frames else int(seq.num_frames)
    if seq_len <= 0:
        raise ValueError(f"Sequence has no evaluation frames: {seq.name}")

    # Match PyTracking float32 curve arithmetic exactly
    success_curve = (
        (overlap[:, None] > OVERLAP_THRESHOLDS[None, :]).sum(axis=0).astype(np.float32)
        / np.float32(seq_len)
    )
    precision_curve = (
        (center[:, None] <= CENTER_THRESHOLDS[None, :]).sum(axis=0).astype(np.float32)
        / np.float32(seq_len)
    )
    norm_precision_curve = (
        (center_norm[:, None] <= NORM_CENTER_THRESHOLDS[None, :]).sum(axis=0).astype(np.float32)
        / np.float32(seq_len)
    )
    avg_ov = float(overlap[valid].mean()) if valid.any() else 0.0
    return SequenceOPEResult(
        sequence=seq.name,
        subset=seq.subset,
        overlap=overlap,
        center_err=center,
        norm_center_err=center_norm,
        valid=valid,
        success_curve=success_curve,
        precision_curve=precision_curve,
        norm_precision_curve=norm_precision_curve,
        avg_overlap_valid=avg_ov,
    )


def aggregate_ope_scores(results: Sequence[SequenceOPEResult]) -> Dict[str, float]:
    """Aggregate per-sequence OPE curves into standard percentage-point metrics."""
    if not results:
        return {"sequences": 0, "AUC": 0.0, "OP50": 0.0, "OP75": 0.0, "P": 0.0, "NP": 0.0}
    succ = np.stack([r.success_curve for r in results], axis=0).astype(np.float32)
    prec = np.stack([r.precision_curve for r in results], axis=0).astype(np.float32)
    nprec = np.stack([r.norm_precision_curve for r in results], axis=0).astype(np.float32)

    auc_curve = succ.mean(axis=0) * np.float32(100.0)
    prec_curve = prec.mean(axis=0) * np.float32(100.0)
    nprec_curve = nprec.mean(axis=0) * np.float32(100.0)

    return {
        "sequences": int(len(results)),
        "AUC": float(auc_curve.mean()),
        "OP50": float(auc_curve[10]),
        "OP75": float(auc_curve[15]),
        "P": float(prec_curve[20]),
        "NP": float(nprec_curve[20]),
    }


def evaluate_tracker_ope(
    results_dir: str | Path,
    sequences: Sequence[EvaluationSequence],
    exclude_invalid_frames: bool = False,
    skip_missing: bool = False,
) -> Tuple[Dict[str, Dict[str, float]], List[SequenceOPEResult]]:
    """Evaluate a directory of ``<seq>.txt`` predictions over SOIBench sequences.

    Returns ``(metrics_by_group, per_sequence_results)``, where ``metrics_by_group``
    has keys ``'Overall'``, ``'LaSOT'``, ``'TNL2K'``, and ``'MGIT'`` (for whichever
    subsets are present).
    """
    results_dir = Path(results_dir)
    seq_results: List[SequenceOPEResult] = []
    for seq in sequences:
        pred_path = results_dir / f"{seq.name}.txt"
        if not pred_path.is_file():
            if skip_missing:
                continue
            raise FileNotFoundError(f"Prediction file not found: {pred_path}")
        pred_bb = load_boxes_txt(pred_path)
        seq_results.append(
            evaluate_sequence_ope(pred_bb, seq, exclude_invalid_frames=exclude_invalid_frames)
        )

    summary: Dict[str, Dict[str, float]] = {"Overall": aggregate_ope_scores(seq_results)}
    for subset in ("lasot", "tnl2k", "mgit"):
        sub_res = [r for r in seq_results if r.subset == subset]
        if sub_res:
            summary[SUBSET_DISPLAY_NAMES[subset]] = aggregate_ope_scores(sub_res)
    return summary, seq_results
