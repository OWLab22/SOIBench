"""Plug-in MLLM-driven State Rectification (MLLM-SR) baseline (Section 5)."""

from .config import GroundingConfig, MLLMSRConfig, TriggerConfig
from .peaks import score_map_peak_diagnostics
from .triggers import TriggerDecision, TriggerPolicy
from .backends import GroundingBackend, MockGroundingBackend, OpenAICompatibleLocator, build_locator
from .processor import MLLMSRProcessor, MLLMSRResult

__all__ = [
    "GroundingConfig",
    "MLLMSRConfig",
    "TriggerConfig",
    "score_map_peak_diagnostics",
    "TriggerDecision",
    "TriggerPolicy",
    "GroundingBackend",
    "MockGroundingBackend",
    "OpenAICompatibleLocator",
    "build_locator",
    "MLLMSRProcessor",
    "MLLMSRResult",
]
