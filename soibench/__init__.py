"""SOIBench: Benchmarking Fine-Grained Discriminative Text Guidance for Tracking under SOI."""

from .geometry import clip_xywh, corners_to_xywh, iou_xywh, iou_xyxy, valid_xywh, xyxy_to_xywh
from .text_protocol import (
    DynamicSOITextLoader,
    SOITextScheduleConfig,
    corrupt_characters,
    load_sequence_annotations,
)
from .oim import OIMConfig, OIMStatus, analyze_oim_status, mask_image_online
from .mining import TrackerState, classify_tracker_state, vote_soi_frame

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "clip_xywh",
    "corners_to_xywh",
    "iou_xywh",
    "iou_xyxy",
    "valid_xywh",
    "xyxy_to_xywh",
    "DynamicSOITextLoader",
    "SOITextScheduleConfig",
    "corrupt_characters",
    "load_sequence_annotations",
    "OIMConfig",
    "OIMStatus",
    "analyze_oim_status",
    "mask_image_online",
    "TrackerState",
    "classify_tracker_state",
    "vote_soi_frame",
]
