"""Rule-based invocation triggers for MLLM-SR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from .config import TriggerConfig


@dataclass
class TriggerDecision:
    should_call: bool
    reason: str = ""
    diagnostics: Dict = field(default_factory=dict)


class TriggerPolicy:
    """Monitor tracker response confidence drop and rising secondary peak."""

    def __init__(self, config: Optional[TriggerConfig] = None):
        self.config = config or TriggerConfig()
        self.reset()

    def reset(self) -> None:
        self.last_call_frame = -10**9
        self.prev_confidence: Optional[float] = None
        self.prev_second_score: Optional[float] = None
        self.prev_peak_ratio: Optional[float] = None

    def mark_called(self, frame_id: int) -> None:
        self.last_call_frame = frame_id

    def decide(
        self,
        frame_id: int,
        confidence: float,
        has_soi_text: bool,
        multi_peak: bool = False,
        peak_info: Optional[Dict] = None,
    ) -> TriggerDecision:
        info = dict(peak_info or {})
        max_score = float(info.get("max_score", confidence) or 0.0)
        second_score = float(info.get("second_score", 0.0) or 0.0)
        peak_ratio = second_score / max(max_score, 1e-6)
        conf_drop = 0.0 if self.prev_confidence is None else self.prev_confidence - confidence
        second_rise = 0.0 if self.prev_second_score is None else second_score - self.prev_second_score

        diagnostics = {
            "prev_confidence": self.prev_confidence,
            "confidence": confidence,
            "confidence_drop": conf_drop,
            "prev_second_score": self.prev_second_score,
            "second_score": second_score,
            "second_peak_rise": second_rise,
            "peak_ratio": peak_ratio,
        }

        def finish(dec: TriggerDecision) -> TriggerDecision:
            dec.diagnostics = diagnostics
            self.prev_confidence = confidence
            self.prev_second_score = second_score
            self.prev_peak_ratio = peak_ratio
            return dec

        if frame_id < self.config.min_frame:
            return finish(TriggerDecision(False, "before_min_frame"))
        if 0 <= (frame_id - self.last_call_frame) <= self.config.cooldown:
            return finish(TriggerDecision(False, "cooldown"))

        policy = self.config.policy
        if policy == "never":
            return finish(TriggerDecision(False, "never"))
        if policy == "always":
            return finish(TriggerDecision(True, "always"))
        if policy == "soi_frame":
            return finish(TriggerDecision(has_soi_text, "soi_frame" if has_soi_text else "no_soi_text"))
        if policy == "soi_confdrop":
            ok = has_soi_text and (conf_drop >= self.config.confidence_drop_threshold)
            return finish(TriggerDecision(ok, f"soi_confdrop_{conf_drop:.3f}" if ok else "not_triggered"))
        if policy == "soi_confdrop_peakrise":
            has_drop = conf_drop >= self.config.confidence_drop_threshold
            has_rise = second_rise >= self.config.second_peak_rise_threshold
            strong_second = (
                second_score >= self.config.second_peak_abs_threshold
                and peak_ratio >= self.config.peak_ratio_threshold
            )
            ok = has_soi_text and multi_peak and has_drop and (has_rise or strong_second)
            return finish(
                TriggerDecision(
                    ok,
                    f"soi_confdrop_peakrise_drop{conf_drop:.3f}_ratio{peak_ratio:.3f}" if ok else "not_triggered",
                )
            )
        raise ValueError(f"Unknown trigger policy: {policy}")
