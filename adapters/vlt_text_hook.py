"""Drop-in 5-line dynamic text hook for any Vision-Language Tracker (VLT).

Supports every VLT text protocol in SOIBench without modifying upstream model
architectures: ``original``, ``soi``, ``minus_l4``, ``soi_rt``, ``n30``, ``n50``,
``n70``, ``n90``.

Example inside any VLT tracker's evaluation loop::

    from adapters.vlt_text_hook import SOITextHook

    hook = SOITextHook(anno_root="/path/to/SOIBench/test_anno", preset="soi")
    init_text = hook.reset(seq.name, original_text=seq.language)
    tracker.initialize(frame0, {"init_bbox": init_bbox, "init_nlp": init_text})

    for frame_id, frame in enumerate(frames[1:], start=1):
        text, changed = hook.step(frame_id)
        if changed:
            tracker.update_language(text)  # re-encode only when text actually changes
        out = tracker.track(frame)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from soibench.text_protocol import DynamicSOITextLoader, SOITextScheduleConfig


class SOITextHook:
    """Stateful per-sequence wrapper around :class:`DynamicSOITextLoader`."""

    def __init__(
        self,
        anno_root: str | Path,
        preset: str = "soi",
        schedule: Optional[SOITextScheduleConfig] = None,
    ):
        self.schedule = schedule or SOITextScheduleConfig.from_preset(preset, mllm_sr=False)
        self.loader = DynamicSOITextLoader(anno_root, self.schedule)
        self._seq_name: str = ""
        self._original_text: str = ""
        self._last_text: Optional[str] = None

    def reset(self, seq_name: str, original_text: str = "") -> str:
        """Reset hook state for a new sequence and return the frame-0 initialization text."""
        self._seq_name = seq_name
        self._original_text = original_text or ""
        self.loader.reset(seq_name)
        info = self.loader.get(seq_name, frame_idx=0, original_text=self._original_text)
        self._last_text = info["text"]
        return info["text"]

    def step(self, frame_id: int) -> Tuple[str, bool]:
        """Return ``(active_text, changed)`` for ``frame_id``."""
        info = self.loader.get(self._seq_name, frame_idx=frame_id, original_text=self._original_text)
        text = info["text"]
        changed = text != self._last_text
        self._last_text = text
        return text, changed

    def get_details(self, frame_id: int) -> Dict:
        """Return full metadata dict (``text``, ``has_soi_text``, ``source_frame``, ``text_age``)."""
        return self.loader.get(self._seq_name, frame_idx=frame_id, original_text=self._original_text)
