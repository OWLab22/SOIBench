"""Tracker-guided SOI frame mining and four-state consensus voting (Section 4.1 & Appendix B)."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .geometry import iou_xywh


class TrackerState(str, Enum):
    CORRECT = "Correct"
    COMPROMISE = "Compromise"
    DRIFT = "Drift"
    FAIL = "Fail"

    @property
    def votes_soi(self) -> bool:
        return self in (TrackerState.COMPROMISE, TrackerState.DRIFT)


def deduplicate_candidates(
    gt_box: Sequence[float],
    candidate_boxes: Sequence[Sequence[float]],
    iou_nms: float = 0.4,
) -> List[List[float]]:
    """Build non-redundant candidate set C_t starting from GT box (Appendix B.1, beta=0.4)."""
    retained: List[List[float]] = [list(map(float, gt_box))]
    for box in candidate_boxes:
        b = list(map(float, box))
        if all(iou_xywh(b, r) <= iou_nms for r in retained):
            retained.append(b)
    return retained


def classify_tracker_state(
    pred_box: Sequence[float],
    gt_box: Sequence[float],
    candidate_boxes: Sequence[Sequence[float]],
    acc_threshold: float = 0.6,
    iou_nms: float = 0.4,
) -> Tuple[TrackerState, List[List[float]]]:
    """Assign mutually exclusive state (Correct / Compromise / Drift / Fail) for one tracker."""
    candidates = deduplicate_candidates(gt_box, candidate_boxes, iou_nms=iou_nms)
    accurate = iou_xywh(pred_box, gt_box) >= acc_threshold
    has_competitor = len(candidates) > 1
    if accurate and not has_competitor:
        return TrackerState.CORRECT, candidates
    if accurate and has_competitor:
        return TrackerState.COMPROMISE, candidates
    if (not accurate) and has_competitor:
        return TrackerState.DRIFT, candidates
    return TrackerState.FAIL, candidates


def vote_soi_frame(
    tracker_states: Sequence[TrackerState],
    target_box: Sequence[float],
    image_hw: Tuple[int, int],
    min_area_ratio: float = 0.001,
) -> Dict:
    """Majority consensus SOI frame decision: sum(votes) >= floor(N/2) + 1 and area >= 0.1%."""
    n = len(tracker_states)
    votes = sum(1 for st in tracker_states if st.votes_soi)
    needed = (n // 2) + 1
    img_area = float(max(1, image_hw[0] * image_hw[1]))
    box_area = max(0.0, float(target_box[2])) * max(0.0, float(target_box[3]))
    area_ratio = box_area / img_area
    is_soi = (votes >= needed) and (area_ratio >= min_area_ratio)
    return {
        "is_soi": bool(is_soi),
        "votes": votes,
        "needed": needed,
        "area_ratio": area_ratio,
        "states": [st.value for st in tracker_states],
    }


def extract_peaks_2d_numpy(
    score_map: np.ndarray,
    kernel_size: int = 5,
    stride: int = 5,
    alpha: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 2D local peak finder matching Appendix B.1 (MaxPool kxk, score >= alpha * M)."""
    sm = np.asarray(score_map, dtype=np.float64)
    while sm.ndim > 2:
        sm = sm.squeeze(0)
    H, W = sm.shape
    max_val = float(sm.max()) if sm.size else 0.0
    if max_val <= 0.0:
        return np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.float64)

    thresh = alpha * max_val
    coords = []
    scores = []
    for y0 in range(0, H, stride):
        for x0 in range(0, W, stride):
            patch = sm[y0 : min(H, y0 + kernel_size), x0 : min(W, x0 + kernel_size)]
            val = float(patch.max())
            if val >= thresh:
                rel_y, rel_x = np.unravel_index(int(np.argmax(patch)), patch.shape)
                coords.append((y0 + int(rel_y), x0 + int(rel_x)))
                scores.append(val)
    if not coords:
        return np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.float64)
    order = np.argsort(scores)[::-1]
    return np.asarray(coords, dtype=int)[order], np.asarray(scores, dtype=np.float64)[order]
