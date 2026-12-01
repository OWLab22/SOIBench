"""Decoupled Online Interference Masking (OIM) runner (Section 3 & Algorithm 1).

Pairs any :class:`TrackerAdapter` with :func:`analyze_oim_status` and
:func:`mask_image_online` without modifying upstream tracker source files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from soibench.oim import OIMConfig, OIMStatus, analyze_oim_status, mask_image_online
from .base import TrackerAdapter


@dataclass
class OIMSequenceOutput:
    trajectory: List[List[float]]
    statuses: List[str]
    status_counts: Dict[str, int]


class OIMDiagnosticRunner:
    """Execute Algorithm 1 (OIM) on any RGB or VLT tracker adapter."""

    def __init__(self, adapter: TrackerAdapter, config: Optional[OIMConfig] = None):
        self.adapter = adapter
        self.config = config or OIMConfig()

    def run_sequence(
        self,
        frames: Sequence[np.ndarray],
        gt_boxes: Sequence[Sequence[float]],
        target_visible: Optional[Sequence[bool]] = None,
        init_text: str = "",
    ) -> OIMSequenceOutput:
        """Run OIM across a sequence, masking competing regions while protecting GT target pixels."""
        if not frames:
            return OIMSequenceOutput(trajectory=[], statuses=[], status_counts={})

        init_bbox = [float(v) for v in gt_boxes[0]]
        self.adapter.initialize(frames[0], init_bbox, text=init_text)
        trajectory: List[List[float]] = [init_bbox]
        statuses: List[str] = ["Init"]
        counts: Dict[str, int] = {"Correct": 0, "Compromise": 0, "Drift": 0, "Fail": 0}

        pending_masks: List[Tuple[int, int, int, int]] = []
        pending_protect: Optional[Tuple[int, int, int, int]] = None

        for t in range(1, len(frames)):
            gt_t = gt_boxes[t]
            vis_t = (
                bool(target_visible[t])
                if target_visible is not None
                else (float(gt_t[2]) > 0.0 and float(gt_t[3]) > 0.0)
            )

            img_t = mask_image_online(
                image=frames[t],
                mask_boxes_xyxy=pending_masks,
                protect_box_xyxy=pending_protect,
                fill_color=self.config.fill_color,
                target_visible=vis_t,
            )

            step_out = self.adapter.track(img_t)
            trajectory.append([float(v) for v in step_out.bbox])

            if vis_t and float(gt_t[2]) > 0.0 and float(gt_t[3]) > 0.0:
                oim_state: OIMStatus = analyze_oim_status(
                    pred_box=step_out.bbox,
                    gt_box=gt_t,
                    candidate_boxes=step_out.candidate_boxes,
                    iou_threshold=self.config.iou_threshold,
                )
                statuses.append(oim_state.status)
                counts[oim_state.status] = counts.get(oim_state.status, 0) + 1
                pending_masks = oim_state.mask_boxes_xyxy
                pending_protect = oim_state.protect_box_xyxy
            else:
                statuses.append("Invisible")
                pending_masks = []
                pending_protect = None

        return OIMSequenceOutput(
            trajectory=trajectory,
            statuses=statuses,
            status_counts=counts,
        )
