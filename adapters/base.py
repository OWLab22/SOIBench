"""Minimal tracker adapter interface for decoupling SOIBench from upstream tracker repos."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np


@dataclass
class TrackerStepOutput:
    """Standardized per-frame tracker output consumed by MLLM-SR and OIM."""

    bbox: List[float]  # [x, y, w, h] in image pixel coordinates
    confidence: float = 1.0
    score_map: Optional[np.ndarray] = None  # optional 2-D response map for peak diagnostics
    peak_info: Optional[Dict[str, Any]] = None  # precomputed peak diagnostics if available
    candidate_boxes: Optional[List[List[float]]] = None  # optional ranked [x, y, w, h] peaks for OIM
    extra: Dict[str, Any] = field(default_factory=dict)


class TrackerAdapter(ABC):
    """Minimal contract any RGB or VLT tracker implements to run under SOIBench."""

    @abstractmethod
    def initialize(
        self,
        image: np.ndarray,
        init_bbox: Sequence[float],
        text: str = "",
    ) -> None:
        """Initialize the tracker on frame 0 with ``[x, y, w, h]`` and optional language."""

    @abstractmethod
    def track(self, image: np.ndarray, text: Optional[str] = None) -> TrackerStepOutput:
        """Advance the tracker by one frame and return box + confidence (+ optional score map)."""

    @abstractmethod
    def get_state(self) -> List[float]:
        """Return the tracker's current internal target box ``[x, y, w, h]``."""

    @abstractmethod
    def set_state(self, bbox: Sequence[float]) -> None:
        """Overwrite the tracker's internal target state with ``[x, y, w, h]`` (MLLM-SR write-back)."""


class CallbackTrackerAdapter(TrackerAdapter):
    """Wrap any arbitrary tracker (e.g., SAM2, DAM4SAM, custom PyTorch model) via plain functions."""

    def __init__(
        self,
        init_fn: Callable[[np.ndarray, Sequence[float], str], None],
        track_fn: Callable[[np.ndarray, Optional[str]], TrackerStepOutput],
        get_state_fn: Callable[[], Sequence[float]],
        set_state_fn: Callable[[Sequence[float]], None],
    ):
        self._init_fn = init_fn
        self._track_fn = track_fn
        self._get_state_fn = get_state_fn
        self._set_state_fn = set_state_fn

    def initialize(
        self,
        image: np.ndarray,
        init_bbox: Sequence[float],
        text: str = "",
    ) -> None:
        self._init_fn(image, init_bbox, text)

    def track(self, image: np.ndarray, text: Optional[str] = None) -> TrackerStepOutput:
        return self._track_fn(image, text)

    def get_state(self) -> List[float]:
        return [float(v) for v in self._get_state_fn()]

    def set_state(self, bbox: Sequence[float]) -> None:
        self._set_state_fn([float(v) for v in bbox])
