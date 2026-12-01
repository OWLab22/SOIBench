"""Dataclass configuration for MLLM-SR (MLLM-driven State Rectification)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..text_protocol import SOITextScheduleConfig


@dataclass
class TriggerConfig:
    """Rule-based response trigger (Section 4 of paper)."""

    policy: str = "soi_confdrop_peakrise"  # soi_confdrop_peakrise | soi_confdrop | soi_frame | always | never
    confidence_drop_threshold: float = 0.15
    second_peak_rise_threshold: float = 0.05
    second_peak_abs_threshold: float = 0.05
    peak_ratio_threshold: float = 0.70
    peak_rel_threshold: float = 0.65
    peak_abs_threshold: float = 0.05
    cooldown: int = 0
    min_frame: int = 1


@dataclass
class GroundingConfig:
    """OpenAI/vLLM-compatible MLLM locator configuration."""

    backend: str = "openai"  # openai | mock
    model_id: str = "Qwen/Qwen3-VL-32B-Instruct"
    api_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 64
    enable_thinking: Optional[bool] = None
    jpeg_quality: int = 95
    use_cache: bool = True


@dataclass
class MLLMSRConfig:
    """Top-level configuration for a plug-in MLLM-SR tracking run."""

    anno_root: str = ""
    text: SOITextScheduleConfig = field(default_factory=lambda: SOITextScheduleConfig.from_preset("soi", mllm_sr=True))
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    record_dir: Optional[str] = None
    cache_dir: Optional[str] = None
    experiment_name: str = "mllm_sr"

    def resolve_record_dir(self) -> Optional[Path]:
        if not self.record_dir:
            return None
        return Path(self.record_dir) / self.experiment_name

    def resolve_cache_dir(self) -> Optional[Path]:
        if not self.cache_dir:
            return None
        return Path(self.cache_dir) / self.grounding.backend
