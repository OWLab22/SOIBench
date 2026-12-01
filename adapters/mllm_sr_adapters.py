"""Decoupled MLLM-SR adapters for response-map and autoregressive RGB trackers.

Zero upstream tracker code is bundled. Pass any instantiated PyTracking-style
tracker (OSTrack, ODTrack, SUTrack, AQATrack, MCITrack, SeqTrack) to the
corresponding adapter and run with :class:`MLLMSRRunner`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from soibench.mllm_sr.peaks import score_map_peak_diagnostics
from soibench.mllm_sr.processor import MLLMSRProcessor, MLLMSRResult
from .base import TrackerAdapter, TrackerStepOutput


def _to_numpy(arr: Any) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float32)


class PyTrackingResponseMapAdapter(TrackerAdapter):
    """Adapter for response-map trackers (OSTrack, ODTrack, SUTrack, AQATrack, MCITrack).

    Expects an upstream tracker object exposing:
    - ``tracker.initialize(image, {"init_bbox": list(init_bbox)})``
    - ``out = tracker.track(image)`` returning a dict with ``target_bbox``,
      and optionally ``best_score`` / ``conf_score`` and ``score_map``.
    - ``tracker.state`` attribute holding ``[x, y, w, h]``.
    """

    def __init__(
        self,
        tracker: Any,
        peak_rel_threshold: float = 0.65,
        peak_abs_threshold: float = 0.05,
        init_extra: Optional[Dict[str, Any]] = None,
    ):
        self.tracker = tracker
        self.peak_rel_threshold = float(peak_rel_threshold)
        self.peak_abs_threshold = float(peak_abs_threshold)
        self.init_extra = dict(init_extra or {})

    def initialize(
        self,
        image: np.ndarray,
        init_bbox: Sequence[float],
        text: str = "",
    ) -> None:
        info: Dict[str, Any] = {"init_bbox": [float(v) for v in init_bbox], **self.init_extra}
        if text:
            info["init_nlp"] = text
        self.tracker.initialize(image, info)

    def track(self, image: np.ndarray, text: Optional[str] = None) -> TrackerStepOutput:
        out = self.tracker.track(image)
        bbox = [float(v) for v in out["target_bbox"]]
        score_map = _to_numpy(out.get("score_map"))
        conf_val = out.get("best_score", out.get("conf_score", out.get("score")))
        fallback_conf = float(conf_val) if conf_val is not None else 0.0
        peak_info = None
        if score_map is not None:
            peak_info = score_map_peak_diagnostics(
                score_map,
                fallback_confidence=fallback_conf,
                rel_threshold=self.peak_rel_threshold,
                abs_threshold=self.peak_abs_threshold,
            )
        if conf_val is None and peak_info is not None:
            conf_val = peak_info["max_score"]
        confidence = float(conf_val) if conf_val is not None else 1.0
        return TrackerStepOutput(
            bbox=bbox,
            confidence=confidence,
            score_map=score_map,
            peak_info=peak_info,
            extra={k: v for k, v in out.items() if k not in ("target_bbox", "score_map")},
        )

    def get_state(self) -> List[float]:
        return [float(v) for v in self.tracker.state]

    def set_state(self, bbox: Sequence[float]) -> None:
        self.tracker.state = [float(v) for v in bbox]


class AutoregressiveTrackerAdapter(PyTrackingResponseMapAdapter):
    """Adapter for autoregressive box trackers without a 2-D score map (e.g., SeqTrack)."""

    def track(self, image: np.ndarray, text: Optional[str] = None) -> TrackerStepOutput:
        step = super().track(image, text=text)
        step.score_map = None
        step.peak_info = {"has_score_map": False, "multi_peak": False}
        return step


class MLLMSRRunner:
    """Sequence runner pairing any :class:`TrackerAdapter` with :class:`MLLMSRProcessor`."""

    def __init__(
        self,
        adapter: TrackerAdapter,
        processor: MLLMSRProcessor,
    ):
        self.adapter = adapter
        self.processor = processor

    def run_sequence(
        self,
        seq_name: str,
        frames: Sequence[np.ndarray],
        init_bbox: Sequence[float],
        gt_boxes: Optional[Sequence[Sequence[float]]] = None,
        init_text: str = "",
    ) -> List[List[float]]:
        """Run MLLM-SR on a full sequence and return per-frame ``[x, y, w, h]`` predictions."""
        if not frames:
            return []
        self.processor.reset_sequence(seq_name)
        self.adapter.initialize(frames[0], init_bbox, text=init_text)
        trajectory: List[List[float]] = [[float(v) for v in init_bbox]]
        trig_cfg = self.processor.config.trigger

        for frame_id in range(1, len(frames)):
            image = frames[frame_id]
            step_out = self.adapter.track(image)
            peak_info = step_out.peak_info
            if peak_info is None and step_out.score_map is not None:
                peak_info = score_map_peak_diagnostics(
                    step_out.score_map,
                    fallback_confidence=step_out.confidence,
                    rel_threshold=trig_cfg.peak_rel_threshold,
                    abs_threshold=trig_cfg.peak_abs_threshold,
                )
            gt_box = gt_boxes[frame_id] if gt_boxes is not None and frame_id < len(gt_boxes) else None
            res: MLLMSRResult = self.processor.step(
                seq_name=seq_name,
                frame_id=frame_id,
                image=image,
                tracker_box=step_out.bbox,
                confidence=step_out.confidence,
                peak_info=peak_info,
                gt_box=gt_box,
            )
            if res.written_back:
                self.adapter.set_state(res.final_box)
            trajectory.append([float(v) for v in res.final_box])

        return trajectory
