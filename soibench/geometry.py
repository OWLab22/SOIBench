"""Bounding-box geometry and IoU utilities shared across SOIBench modules."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import numpy as np


def xyxy_to_xywh(box: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def xywh_to_xyxy(box: Sequence[float]) -> List[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def corners_to_xywh(corners: Sequence[Sequence[float]]) -> List[float]:
    """Convert [[x1, y1], [x2, y2]] annotation corners to [x, y, w, h]."""
    (x1, y1), (x2, y2) = corners
    lx, rx = min(float(x1), float(x2)), max(float(x1), float(x2))
    ty, by = min(float(y1), float(y2)), max(float(y1), float(y2))
    return [lx, ty, rx - lx, by - ty]


def valid_xywh(box: Optional[Sequence[float]], min_size: float = 1e-3) -> bool:
    if box is None or len(box) != 4:
        return False
    arr = np.asarray(box, dtype=np.float64)
    return bool(np.all(np.isfinite(arr)) and arr[2] > min_size and arr[3] > min_size)


def clip_xywh(box: Sequence[float], image_shape: Tuple[int, ...]) -> List[float]:
    h, w = float(image_shape[0]), float(image_shape[1])
    x, y, bw, bh = [float(v) for v in box]
    x1 = max(0.0, min(w - 1.0, x))
    y1 = max(0.0, min(h - 1.0, y))
    x2 = max(x1 + 1.0, min(w, x + max(0.0, bw)))
    y2 = max(y1 + 1.0, min(h, y + max(0.0, bh)))
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def iou_xywh(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    a = np.asarray(box_a, dtype=np.float64)
    b = np.asarray(box_b, dtype=np.float64)
    if a.shape != (4,) or b.shape != (4,):
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0
    if a[2] <= 0.0 or a[3] <= 0.0 or b[2] <= 0.0 or b[3] <= 0.0:
        return 0.0
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0.0 else 0.0


def iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    return iou_xywh(xyxy_to_xywh(box_a), xyxy_to_xywh(box_b))


def batch_iou_xywh(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Vectorized per-frame IoU for (N, 4) xywh arrays."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    px1, py1 = pred[:, 0], pred[:, 1]
    px2, py2 = pred[:, 0] + np.maximum(pred[:, 2], 0.0), pred[:, 1] + np.maximum(pred[:, 3], 0.0)
    gx1, gy1 = gt[:, 0], gt[:, 1]
    gx2, gy2 = gt[:, 0] + np.maximum(gt[:, 2], 0.0), gt[:, 1] + np.maximum(gt[:, 3], 0.0)

    ix1, iy1 = np.maximum(px1, gx1), np.maximum(py1, gy1)
    ix2, iy2 = np.minimum(px2, gx2), np.minimum(py2, gy2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(pred[:, 2], 0.0) * np.maximum(pred[:, 3], 0.0)
    area_g = np.maximum(gt[:, 2], 0.0) * np.maximum(gt[:, 3], 0.0)
    union = area_p + area_g - inter

    valid = np.all(np.isfinite(pred), axis=1) & np.all(np.isfinite(gt), axis=1) & (union > 0.0)
    out = np.zeros(len(pred), dtype=np.float64)
    out[valid] = inter[valid] / union[valid]
    return out
