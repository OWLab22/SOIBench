"""Unified SOIBench dynamic text loading and controlled diagnostic protocols.

Implements all text conditions evaluated in the paper:
  - original : source dataset sequence-level description only
  - soi      : dynamic four-level schedule (L1/L2 persistent until next update,
               L3 expires after 60 frames, L4 expires after 30 frames)
  - minus_l4 : identical schedule with L4 excluded (L1-L3 only)
  - soi_rt   : keyframe-only transient text (all lifetimes = 0, fallback to original)
  - noise    : deterministic seeded character replacement (N30 / N50 / N70 / N90)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import string
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


ALPHABET = string.ascii_lowercase + string.digits


def corrupt_characters(text: str, ratio: float, seed_key: str) -> str:
    """Deterministically replace ``ratio`` of non-space characters with random alphanumeric chars."""
    if not text or ratio <= 0.0:
        return text
    ratio = min(1.0, max(0.0, float(ratio)))
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))

    chars = list(text)
    non_space = [i for i, ch in enumerate(chars) if not ch.isspace()]
    num_replace = int(round(len(non_space) * ratio))
    if num_replace <= 0:
        return text
    chosen = rng.sample(non_space, k=min(num_replace, len(non_space)))
    for idx in chosen:
        chars[idx] = rng.choice(ALPHABET)
    return "".join(chars)


@dataclass
class SOITextScheduleConfig:
    """Text availability and diagnostic perturbation schedule."""

    condition: str = "soi"  # original | soi | minus_l4 | soi_rt
    levels: Tuple[int, ...] = (1, 2, 3, 4)
    # Per-level lifetimes in frames; None = persistent until superseded; 0 = keyframe only
    lifetimes: Dict[int, Optional[int]] = field(
        default_factory=lambda: {1: None, 2: None, 3: 60, 4: 30}
    )
    noise_ratio: float = 0.0  # 0.0 | 0.3 | 0.5 | 0.7 | 0.9
    joiner: str = " "
    fallback_to_original: bool = True
    # For MLLM-SR active window mode (single 30-frame persistence window, no fallback text)
    mllm_sr_window: Optional[int] = None

    @classmethod
    def from_preset(cls, name: str, mllm_sr: bool = False) -> "SOITextScheduleConfig":
        """Build canonical paper condition configs by short name."""
        key = name.lower().strip()
        noise = 0.0
        if key.startswith("n") and key[1:].isdigit():
            noise = int(key[1:]) / 100.0
            key = "soi"
        elif key.startswith("noise_"):
            digits = "".join(ch for ch in key if ch.isdigit())
            noise = int(digits) / 100.0 if digits else 0.0
            key = "soi"

        if mllm_sr:
            if key in ("soi", "full"):
                return cls(condition="soi", levels=(1, 2, 3, 4), noise_ratio=noise, fallback_to_original=False, mllm_sr_window=30)
            if key in ("minus_l4", "-l4", "l123"):
                return cls(condition="minus_l4", levels=(1, 2, 3), noise_ratio=noise, fallback_to_original=False, mllm_sr_window=30)
            if key in ("soi_rt", "realtime", "rt"):
                return cls(condition="soi_rt", levels=(1, 2, 3, 4), noise_ratio=noise, fallback_to_original=False, mllm_sr_window=0)
            raise ValueError(f"Unknown MLLM-SR text preset: {name}")

        if key in ("original", "orgnlp"):
            return cls(condition="original", levels=(), noise_ratio=noise)
        if key in ("soi", "soinlp", "full"):
            return cls(condition="soi", levels=(1, 2, 3, 4), lifetimes={1: None, 2: None, 3: 60, 4: 30}, noise_ratio=noise)
        if key in ("minus_l4", "-l4", "l123"):
            return cls(condition="minus_l4", levels=(1, 2, 3), lifetimes={1: None, 2: None, 3: 60, 4: 0}, noise_ratio=noise)
        if key in ("soi_rt", "realtime", "rt"):
            return cls(condition="soi_rt", levels=(1, 2, 3, 4), lifetimes={1: 0, 2: 0, 3: 0, 4: 0}, noise_ratio=noise)
        raise ValueError(f"Unknown VLT text preset: {name}")


def format_description(
    rec: Dict,
    levels: Sequence[int] = (1, 2, 3, 4),
    joiner: str = " ",
) -> str:
    """Assemble an English multi-level SOIBench description string from a JSONL record."""
    out = rec.get("output-en")
    if not isinstance(out, dict):
        return ""
    parts = [str(out.get(f"level{k}", "")).strip() for k in levels]
    return joiner.join(p for p in parts if p).strip()


def sequence_aliases(*names: str) -> List[str]:
    """Handle MGIT ``frame_XXX`` vs ``XXX`` sequence naming aliases."""
    out: List[str] = []
    for name in names:
        if not name:
            continue
        cands = [name, name.removeprefix("frame_") if name.startswith("frame_") else f"frame_{name}"]
        for c in cands:
            if c and c not in out:
                out.append(c)
    return out


def load_sequence_annotations(anno_root: str | Path) -> Dict[str, Dict[int, Dict]]:
    """Load all SOIBench ``*_descriptions.jsonl`` files indexed by ``(seq_alias -> frame_idx -> rec)``."""
    root = Path(anno_root)
    by_seq: Dict[str, Dict[int, Dict]] = {}
    if not root.exists():
        return by_seq
    for jsonl_path in sorted(root.glob("*/*.jsonl")):
        seq_id = jsonl_path.name.removesuffix("_descriptions.jsonl")
        records: Dict[int, Dict] = {}
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                fidx = rec.get("frame_idx")
                if isinstance(fidx, int):
                    records[fidx] = rec
        seq_name = next((r.get("sequence_name") for r in records.values() if r.get("sequence_name")), seq_id)
        for alias in sequence_aliases(seq_name, seq_id):
            by_seq[alias] = records
    return by_seq


class DynamicSOITextLoader:
    """Stateful per-sequence dynamic text loader for both VLT and MLLM-SR protocols."""

    def __init__(self, anno_root: str | Path, config: Optional[SOITextScheduleConfig] = None):
        self.config = config or SOITextScheduleConfig()
        self.annotations = load_sequence_annotations(anno_root)
        self._active_seq: Optional[str] = None
        self._active_levels: Dict[int, Tuple[str, int]] = {}  # level -> (text, update_frame)
        self._last_keyframe_rec: Optional[Tuple[Dict, int]] = None

    def reset(self, seq_name: str) -> None:
        self._active_seq = seq_name
        self._active_levels = {}
        self._last_keyframe_rec = None

    @staticmethod
    def _is_keyframe_update(rec: Dict) -> bool:
        """True if record holds newly generated text (not a reused/skipped copy)."""
        if (
            rec.get("skip")
            or str(rec.get("status", "")).lower() == "skip"
            or rec.get("reused")
            or rec.get("is_reused")
        ):
            return False
        return bool(format_description(rec))

    def get(self, seq_name: str, frame_idx: int, original_text: str = "") -> Dict:
        """Return active guidance string and metadata for ``(seq_name, frame_idx)``."""
        if self._active_seq != seq_name:
            self.reset(seq_name)

        seq_recs = self.annotations.get(seq_name, {})
        rec = seq_recs.get(frame_idx)

        if self.config.condition == "original":
            assembled = original_text.strip()
            has_soi = False
            source_frame = None
        elif self.config.mllm_sr_window is not None:
            # MLLM-SR active window schedule (standard 30 frames or 0 for SOI-RT)
            if rec is not None and self._is_keyframe_update(rec):
                self._last_keyframe_rec = (rec, frame_idx)
            assembled = ""
            has_soi = False
            source_frame = None
            if self._last_keyframe_rec is not None:
                last_rec, src_f = self._last_keyframe_rec
                age = frame_idx - src_f
                if 0 <= age <= self.config.mllm_sr_window:
                    out = last_rec.get("output-en", {})
                    parts = [str(out.get(f"level{k}", "")).strip() for k in self.config.levels]
                    assembled = self.config.joiner.join(p for p in parts if p).strip()
                    has_soi = bool(assembled)
                    source_frame = src_f if has_soi else None
        else:
            # VLT per-level lifetime schedule (Appendix C.1)
            if rec is not None and self._is_keyframe_update(rec):
                out = rec.get("output-en", {})
                for lvl in self.config.levels:
                    val = str(out.get(f"level{lvl}", "")).strip()
                    if val:
                        self._active_levels[lvl] = (val, frame_idx)
                    elif f"level{lvl}" in out:
                        self._active_levels.pop(lvl, None)

            parts = []
            latest_src = None
            for lvl in self.config.levels:
                item = self._active_levels.get(lvl)
                if item is None:
                    continue
                txt, upd_f = item
                life = self.config.lifetimes.get(lvl)
                age = frame_idx - upd_f
                if age >= 0 and (life is None or age <= life):
                    parts.append(txt)
                    latest_src = upd_f if latest_src is None else max(latest_src, upd_f)

            if parts:
                assembled = self.config.joiner.join(parts).strip()
                has_soi = True
                source_frame = latest_src
            else:
                assembled = original_text.strip() if self.config.fallback_to_original else ""
                has_soi = False
                source_frame = None

        if self.config.noise_ratio > 0.0 and assembled:
            seed_key = f"{seq_name}|{self.config.noise_ratio:.2f}|{assembled}"
            assembled = corrupt_characters(assembled, self.config.noise_ratio, seed_key)

        return {
            "text": assembled,
            "has_soi_text": has_soi,
            "source_frame": source_frame,
            "text_age": None if source_frame is None else frame_idx - source_frame,
            "record": rec,
        }
