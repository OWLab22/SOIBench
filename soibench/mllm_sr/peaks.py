"""Framework-agnostic 2D score-map peak diagnostics (supports NumPy arrays and PyTorch tensors)."""

from __future__ import annotations

from typing import Any, Dict
import numpy as np


def _to_2d_numpy(score_map: Any) -> np.ndarray:
    if hasattr(score_map, "detach"):
        score_map = score_map.detach().cpu().numpy()
    arr = np.asarray(score_map, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr.squeeze(0)
    return arr


def score_map_peak_diagnostics(
    score_map: Any,
    fallback_confidence: float = 0.0,
    rel_threshold: float = 0.65,
    abs_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Extract 3x3 local peak count, primary peak score, and secondary peak score."""
    if score_map is None:
        return {
            "has_score_map": False,
            "peak_count": 0,
            "max_score": float(fallback_confidence),
            "second_score": 0.0,
            "multi_peak": False,
        }
    sm = _to_2d_numpy(score_map)
    if sm.ndim != 2 or sm.size == 0:
        return {
            "has_score_map": False,
            "peak_count": 0,
            "max_score": float(fallback_confidence),
            "second_score": 0.0,
            "multi_peak": False,
        }

    max_score = float(sm.max())
    threshold = max(abs_threshold, max_score * rel_threshold)

    # Pure-NumPy 3x3 max pooling (exact match to F.max_pool2d(kernel=3, stride=1, padding=1))
    padded = np.pad(sm, 1, mode="constant", constant_values=-np.inf)
    windows = np.stack(
        [
            padded[dy : dy + sm.shape[0], dx : dx + sm.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ],
        axis=0,
    )
    pooled = windows.max(axis=0)
    peak_mask = (sm == pooled) & (sm >= threshold)
    peak_scores = np.sort(sm[peak_mask])[::-1]
    peak_count = int(peak_scores.size)
    second_score = float(peak_scores[1]) if peak_count >= 2 else 0.0
    return {
        "has_score_map": True,
        "peak_count": peak_count,
        "max_score": max_score,
        "second_score": second_score,
        "threshold": float(threshold),
        "multi_peak": peak_count >= 2,
    }
