"""SOI-frame vs. unannotated-frame mIoU evaluator with paired sequence-cluster bootstrap.

Matches the exact protocol of Section 5.1, Section 5.4, and Table 7:
- Complete-trajectory PyTracking ``calc_seq_err_robust`` overlaps.
- Invalid frames contribute ``0.0`` to region mIoU (``max(overlap, 0.0)``) with
  full region frame count in the denominator.
- Paired sequence-cluster percentile bootstrap (95% CI, default ``seed=20261002``,
  ``n_boot=5000``) shared across baseline/guided and SOI/unannotated contrasts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import EvaluationSequence, SUBSET_DISPLAY_NAMES, load_boxes_txt, load_soi_frame_masks
from .ope import calc_seq_err_robust


DEFAULT_BOOTSTRAP_SEED = 20261002
DEFAULT_BOOTSTRAP_REPLICATES = 5000


def cluster_bootstrap_weights(
    n_sequences: int,
    n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generate paired sequence-cluster bootstrap weight matrix of shape ``(n_boot, n_sequences)``."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_sequences, size=(n_boot, n_sequences))
    weights = np.zeros((n_boot, n_sequences), dtype=np.float64)
    np.add.at(weights, (np.arange(n_boot)[:, None], indices), 1.0)
    return weights


def _percentile_ci(samples: np.ndarray) -> Tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(finite, [0.025, 0.975])
    return float(lo), float(hi)


def compute_sequence_region_ious(
    results_dir: str | Path,
    sequences: Sequence[EvaluationSequence],
    soi_masks: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute per-sequence full / SOI / unannotated mIoU (invalid frames = 0.0)."""
    results_dir = Path(results_dir)
    out: Dict[str, Dict[str, float]] = {}
    for seq in sequences:
        pred_bb = load_boxes_txt(results_dir / f"{seq.name}.txt")
        overlap, _, _, valid = calc_seq_err_robust(
            pred_bb,
            seq.ground_truth_rect,
            seq.dataset,
            seq.target_visible,
        )
        iou_nonneg = np.maximum(overlap, 0.0)
        soi = soi_masks[seq.name]
        unann = ~soi
        n_full = int(iou_nonneg.size)
        n_soi = int(soi.sum())
        n_unann = int(unann.sum())
        out[seq.name] = {
            "subset": seq.subset,
            "full_mean": float(iou_nonneg.sum() / n_full) if n_full > 0 else 0.0,
            "full_count": n_full,
            "soi_mean": float(iou_nonneg[soi].sum() / n_soi) if n_soi > 0 else 0.0,
            "soi_count": n_soi,
            "unann_mean": float(iou_nonneg[unann].sum() / n_unann) if n_unann > 0 else 0.0,
            "unann_count": n_unann,
            "soi_invalid": int((~valid & soi).sum()),
        }
    return out


def _paired_contrast_for_group(
    seq_names: Sequence[str],
    base_stats: Dict[str, Dict[str, float]],
    guided_stats: Dict[str, Dict[str, float]],
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    n_seq = len(seq_names)
    if n_seq == 0:
        return {}

    weights = cluster_bootstrap_weights(n_seq, n_boot=n_boot, seed=seed)

    # Shape: (n_seq, 3) for [full, soi, unann]
    a_vals = np.array(
        [[base_stats[s]["full_mean"], base_stats[s]["soi_mean"], base_stats[s]["unann_mean"]] for s in seq_names],
        dtype=np.float64,
    )
    b_vals = np.array(
        [[guided_stats[s]["full_mean"], guided_stats[s]["soi_mean"], guided_stats[s]["unann_mean"]] for s in seq_names],
        dtype=np.float64,
    )
    counts = np.array(
        [[base_stats[s]["full_count"], base_stats[s]["soi_count"], base_stats[s]["unann_count"]] for s in seq_names],
        dtype=np.float64,
    )

    def summarize_estimator(estimator: str) -> Dict[str, Dict[str, float]]:
        if estimator == "sequence_balanced":
            a_pt = a_vals.mean(axis=0)
            b_pt = b_vals.mean(axis=0)
            a_boot = (weights @ a_vals) / n_seq
            b_boot = (weights @ b_vals) / n_seq
        else:
            a_sums = a_vals * counts
            b_sums = b_vals * counts
            tot_counts = counts.sum(axis=0)
            a_pt = a_sums.sum(axis=0) / tot_counts
            b_pt = b_sums.sum(axis=0) / tot_counts
            den = weights @ counts
            a_boot = (weights @ a_sums) / den
            b_boot = (weights @ b_sums) / den

        regions = ("full_sequence", "all_annotated_soi", "unannotated_complement")
        res: Dict[str, Dict[str, float]] = {}
        for idx, reg in enumerate(regions):
            delta_boot = (b_boot[:, idx] - a_boot[:, idx]) * 100.0
            ci_lo, ci_hi = _percentile_ci(delta_boot)
            res[reg] = {
                "sequences": n_seq,
                "frames": int(counts[:, idx].sum()),
                "base_mIoU_pct": float(a_pt[idx] * 100.0),
                "guided_mIoU_pct": float(b_pt[idx] * 100.0),
                "delta_mIoU_pp": float((b_pt[idx] - a_pt[idx]) * 100.0),
                "ci95_low_pp": ci_lo,
                "ci95_high_pp": ci_hi,
            }
        # Interaction: (SOI delta) - (unannotated delta) on the exact same bootstrap draws
        inter_pt = ((b_pt[1] - a_pt[1]) - (b_pt[2] - a_pt[2])) * 100.0
        inter_boot = ((b_boot[:, 1] - a_boot[:, 1]) - (b_boot[:, 2] - a_boot[:, 2])) * 100.0
        ilo, ihi = _percentile_ci(inter_boot)
        res["soi_minus_unannotated_pp"] = {
            "sequences": n_seq,
            "delta_pp": float(inter_pt),
            "ci95_low_pp": ilo,
            "ci95_high_pp": ihi,
        }
        return res

    return {
        "sequence_balanced": summarize_estimator("sequence_balanced"),
        "frame_weighted": summarize_estimator("frame_weighted"),
    }


def evaluate_soi_frame_contrast(
    base_dir: str | Path,
    guided_dir: str | Path,
    sequences: Sequence[EvaluationSequence],
    anno_root: Optional[str | Path] = None,
    soi_masks: Optional[Dict[str, np.ndarray]] = None,
    n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Dict]:
    """Compare baseline vs. guided trajectories on annotated SOI frames and unannotated frames.

    Pass either ``soi_masks`` directly or ``anno_root`` to build the masks automatically.
    """
    if soi_masks is None:
        if anno_root is None:
            raise ValueError("Provide either anno_root or precomputed soi_masks.")
        soi_masks = load_soi_frame_masks(sequences, anno_root)

    base_stats = compute_sequence_region_ious(base_dir, sequences, soi_masks)
    guided_stats = compute_sequence_region_ious(guided_dir, sequences, soi_masks)

    all_names = [s.name for s in sequences]
    report: Dict[str, Dict] = {
        "Overall": _paired_contrast_for_group(all_names, base_stats, guided_stats, n_boot, seed)
    }
    for subset in ("lasot", "tnl2k", "mgit"):
        sub_names = [s.name for s in sequences if s.subset == subset]
        if sub_names:
            report[SUBSET_DISPLAY_NAMES[subset]] = _paired_contrast_for_group(
                sub_names, base_stats, guided_stats, n_boot, seed
            )
    return report
