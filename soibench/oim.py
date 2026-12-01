"""Online Interference Masking (OIM) diagnostic intervention (Section 3 & Algorithm 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .geometry import iou_xywh


@dataclass
class OIMConfig:
    iou_threshold: float = 0.5
    fill_color: Tuple[int, int, int] = (128, 128, 128)


@dataclass
class OIMStatus:
    status: str  # Correct | Compromise | Drift | Fail
    track_iou_gt: float
    mask_boxes_xyxy: List[Tuple[int, int, int, int]]
    protect_box_xyxy: Tuple[int, int, int, int]


def _xywh_to_int_xyxy(box: Sequence[float]) -> Tuple[int, int, int, int]:
    x, y, w, h = [float(v) for v in box]
    return (int(round(x)), int(round(y)), int(round(x + max(0.0, w))), int(round(y + max(0.0, h))))


def analyze_oim_status(
    pred_box: Sequence[float],
    gt_box: Sequence[float],
    candidate_boxes: Optional[Sequence[Sequence[float]]] = None,
    iou_threshold: float = 0.5,
) -> OIMStatus:
    """Determine next-frame mask set R_t and target protection box P_t (Algorithm 1)."""
    track_iou = iou_xywh(pred_box, gt_box)
    candidates = list(candidate_boxes or [])
    other_boxes = candidates[1:] if len(candidates) > 1 else []
    has_other_good = any(iou_xywh(b, gt_box) >= iou_threshold for b in other_boxes)

    mask_boxes: List[Tuple[int, int, int, int]] = []
    if track_iou >= iou_threshold:
        status = "Compromise" if has_other_good else "Correct"
    else:
        mask_boxes.append(_xywh_to_int_xyxy(pred_box))
        if has_other_good:
            status = "Drift"
            for b in other_boxes:
                mask_boxes.append(_xywh_to_int_xyxy(b))
        else:
            status = "Fail"

    return OIMStatus(
        status=status,
        track_iou_gt=track_iou,
        mask_boxes_xyxy=mask_boxes,
        protect_box_xyxy=_xywh_to_int_xyxy(gt_box),
    )


def mask_image_online(
    image: np.ndarray,
    mask_boxes_xyxy: Sequence[Tuple[int, int, int, int]],
    protect_box_xyxy: Optional[Tuple[int, int, int, int]] = None,
    fill_color: Tuple[int, int, int] = (128, 128, 128),
    target_visible: bool = True,
) -> np.ndarray:
    """Overwrite competing regions with constant fill, then restore pixels inside true target."""
    if not target_visible or not mask_boxes_xyxy:
        return image
    masked = image.copy()
    H, W = masked.shape[:2]

    for x1, y1, x2, y2 in mask_boxes_xyxy:
        cx1, cx2 = max(0, min(W, int(x1))), max(0, min(W, int(x2)))
        cy1, cy2 = max(0, min(H, int(y1))), max(0, min(H, int(y2)))
        if cx2 > cx1 and cy2 > cy1:
            masked[cy1:cy2, cx1:cx2] = fill_color

    if protect_box_xyxy is not None:
        gx1, gy1, gx2, gy2 = protect_box_xyxy
        cx1, cx2 = max(0, min(W, int(gx1))), max(0, min(W, int(gx2)))
        cy1, cy2 = max(0, min(H, int(gy1))), max(0, min(H, int(gy2)))
        if cx2 > cx1 and cy2 > cy1:
            masked[cy1:cy2, cx1:cx2] = image[cy1:cy2, cx1:cx2]

    return masked
