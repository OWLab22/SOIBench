"""Result-only SOIBench dataset loader for canonical 253-sequence evaluation.

Pure NumPy implementation with zero dependency on PyTracking, PyTorch, or
third-party tracker repositories. Supports LaSOT, TNL2K, and MGIT ground truth
plus exact image-order alignment for SOI-frame evaluation.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "configs" / "sequence_manifest_253.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

SUBSET_DISPLAY_NAMES: Dict[str, str] = {
    "lasot": "LaSOT",
    "tnl2k": "TNL2K",
    "mgit": "MGIT",
    "videocube": "MGIT",
}


@dataclass
class EvaluationSequence:
    """Canonical ground-truth container for one SOIBench sequence."""

    name: str  # evaluation_sequence_name (e.g. 'airplane-1', '015')
    annotation_id: str  # annotation_sequence_id (e.g. 'airplane-1', 'frame_015')
    subset: str  # 'lasot', 'tnl2k', or 'mgit'
    dataset: str  # PyTracking dataset key: 'lasot', 'tnl2k', or 'videocube'
    ground_truth_rect: np.ndarray  # (N, 4) float64 [x, y, w, h]
    target_visible: Optional[np.ndarray]  # (N,) bool or None
    image_dir: Optional[Path] = None
    image_positions: Dict[str, int] = field(default_factory=dict)
    image_stem_positions: Dict[int, int] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.ground_truth_rect.shape[0])

    @property
    def display_subset(self) -> str:
        return SUBSET_DISPLAY_NAMES.get(self.subset, self.subset)


def load_boxes_txt(path: str | Path) -> np.ndarray:
    """Load an ``(N, 4)`` float64 bounding-box file (tab-, comma-, or space-delimited)."""
    raw = Path(path).read_bytes()
    for delimiter in ("\t", ",", None):
        try:
            arr = np.loadtxt(io.BytesIO(raw), delimiter=delimiter, dtype=np.float64, ndmin=2)
            if arr.ndim == 2 and arr.shape[1] == 4:
                return np.asarray(arr, dtype=np.float64).reshape(-1, 4)
        except ValueError:
            continue
    # Fallback line-by-line parser for mixed delimiters
    rows: List[List[float]] = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p for p in line.replace(",", " ").replace("\t", " ").split() if p]
        if len(parts) != 4:
            raise ValueError(f"Expected 4 box values per line in {path}, got {len(parts)}")
        rows.append([float(x) for x in parts])
    if not rows:
        raise ValueError(f"No bounding boxes found in {path}")
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def load_flags_txt(path: str | Path) -> np.ndarray:
    """Load a 1-D binary flag vector (e.g. LaSOT full_occlusion.txt / out_of_view.txt)."""
    raw = Path(path).read_bytes()
    for delimiter in (",", "\t", None):
        try:
            arr = np.loadtxt(io.BytesIO(raw), delimiter=delimiter, dtype=np.float64)
            return np.asarray(arr, dtype=np.float64).reshape(-1)
        except ValueError:
            continue
    raise ValueError(f"Could not parse 1-D flag file: {path}")


def _index_image_dir(
    image_dir: Optional[Path],
    numeric_sort: bool = False,
) -> Tuple[Dict[str, int], Dict[int, int]]:
    if image_dir is None or not image_dir.is_dir():
        return {}, {}
    names = [p.name for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    if numeric_sort:
        names.sort(key=lambda s: (int(Path(s).stem) if Path(s).stem.isdigit() else 10**12, s))
    else:
        names.sort()
    by_name: Dict[str, int] = {}
    by_stem: Dict[int, int] = {}
    for idx, name in enumerate(names):
        by_name[name] = idx
        by_name[name.lower()] = idx
        stem = Path(name).stem
        if stem.isdigit():
            by_stem.setdefault(int(stem), idx)
    return by_name, by_stem


def _find_mgit_image_dir(mgit_root: Path, eval_name: str, anno_id: str) -> Optional[Path]:
    frame_dir_name = anno_id if anno_id.startswith("frame_") else f"frame_{eval_name}"
    candidates = [
        mgit_root / "data" / "test" / eval_name / frame_dir_name,
        mgit_root / "data" / "val" / eval_name / frame_dir_name,
        mgit_root / "data" / "train" / eval_name / frame_dir_name,
        mgit_root / "test" / eval_name / frame_dir_name,
        mgit_root / "data" / eval_name / frame_dir_name,
        mgit_root / eval_name / frame_dir_name,
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def load_manifest_rows(manifest_path: str | Path = DEFAULT_MANIFEST) -> List[Dict[str, str]]:
    """Read the canonical 253-sequence SOIBench manifest CSV."""
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_lasot_sequence(
    eval_name: str,
    lasot_root: str | Path,
    annotation_id: Optional[str] = None,
    index_images: bool = False,
) -> EvaluationSequence:
    root = Path(lasot_root)
    cls_name = eval_name.split("-")[0]
    seq_dir = root / cls_name / eval_name
    gt = load_boxes_txt(seq_dir / "groundtruth.txt")
    full_occ = load_flags_txt(seq_dir / "full_occlusion.txt")
    out_of_view = load_flags_txt(seq_dir / "out_of_view.txt")
    visible = np.logical_and(full_occ == 0.0, out_of_view == 0.0)
    img_dir = seq_dir / "img"
    by_name, by_stem = _index_image_dir(img_dir, numeric_sort=False) if index_images else ({}, {})
    return EvaluationSequence(
        name=eval_name,
        annotation_id=annotation_id or eval_name,
        subset="lasot",
        dataset="lasot",
        ground_truth_rect=gt,
        target_visible=visible,
        image_dir=img_dir if img_dir.is_dir() else None,
        image_positions=by_name,
        image_stem_positions=by_stem,
    )


def load_mgit_sequence(
    eval_name: str,
    mgit_root: str | Path,
    annotation_id: Optional[str] = None,
    index_images: bool = False,
) -> EvaluationSequence:
    root = Path(mgit_root)
    anno_id = annotation_id or (eval_name if eval_name.startswith("frame_") else f"frame_{eval_name}")
    gt_candidates = [
        root / "attribute" / "groundtruth" / f"{eval_name}.txt",
        root / "groundtruth" / f"{eval_name}.txt",
    ]
    gt_path = next((p for p in gt_candidates if p.is_file()), gt_candidates[0])
    gt = load_boxes_txt(gt_path)
    visible = np.logical_and(gt[:, 2] > 0.0, gt[:, 3] > 0.0)
    img_dir = _find_mgit_image_dir(root, eval_name, anno_id) if index_images else None
    by_name, by_stem = _index_image_dir(img_dir, numeric_sort=True) if index_images else ({}, {})
    return EvaluationSequence(
        name=eval_name,
        annotation_id=anno_id,
        subset="mgit",
        dataset="videocube",
        ground_truth_rect=gt,
        target_visible=visible,
        image_dir=img_dir,
        image_positions=by_name,
        image_stem_positions=by_stem,
    )


def load_tnl2k_sequence(
    eval_name: str,
    tnl2k_root: str | Path,
    annotation_id: Optional[str] = None,
    index_images: bool = False,
) -> EvaluationSequence:
    root = Path(tnl2k_root)
    seq_dir = root / eval_name
    gt = load_boxes_txt(seq_dir / "groundtruth.txt")
    img_dir = seq_dir / "imgs"
    by_name, by_stem = _index_image_dir(img_dir, numeric_sort=False) if index_images else ({}, {})
    return EvaluationSequence(
        name=eval_name,
        annotation_id=annotation_id or eval_name,
        subset="tnl2k",
        dataset="tnl2k",
        ground_truth_rect=gt,
        target_visible=None,
        image_dir=img_dir if img_dir.is_dir() else None,
        image_positions=by_name,
        image_stem_positions=by_stem,
    )


def load_soibench_sequences(
    lasot_root: str | Path,
    mgit_root: str | Path,
    tnl2k_root: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    subsets: Optional[Iterable[str]] = None,
    index_images: bool = False,
) -> List[EvaluationSequence]:
    """Load the canonical 253 SOIBench sequences (173 LaSOT, 50 TNL2K, 30 MGIT)."""
    allowed = {s.lower() for s in subsets} if subsets is not None else None
    if allowed and "videocube" in allowed:
        allowed.add("mgit")

    rows = load_manifest_rows(manifest_path)
    sequences: List[EvaluationSequence] = []
    for row in rows:
        subset = row["subset"].strip().lower()
        if allowed is not None and subset not in allowed:
            continue
        eval_name = row["evaluation_sequence_name"].strip()
        anno_id = row["annotation_sequence_id"].strip()
        if subset == "lasot":
            seq = load_lasot_sequence(eval_name, lasot_root, anno_id, index_images=index_images)
        elif subset == "mgit":
            seq = load_mgit_sequence(eval_name, mgit_root, anno_id, index_images=index_images)
        elif subset == "tnl2k":
            seq = load_tnl2k_sequence(eval_name, tnl2k_root, anno_id, index_images=index_images)
        else:
            raise ValueError(f"Unsupported subset in manifest: {subset}")
        sequences.append(seq)
    return sequences


def resolve_soi_tracking_row(seq: EvaluationSequence, record: Dict) -> Optional[int]:
    """Map an annotation record to its exact 0-based trajectory row index.

    For LaSOT, ``tracking_row == frame_idx``.
    For MGIT, ``tracking_row == frame_idx + 1`` (matched via image filename when available).
    For TNL2K, image filenames may start at arbitrary offsets and differ in zero-padding
    length (e.g. ``000174.jpg`` vs ``00174.jpg``), so matching by filename (exact,
    case-insensitive, or numeric stem) against sorted files in ``imgs/`` gives the
    exact trajectory row index.
    """
    img_path = record.get("image_path")
    if img_path and (seq.image_positions or seq.image_stem_positions):
        fname = Path(str(img_path).replace("\\", "/")).name
        if fname in seq.image_positions:
            pos = seq.image_positions[fname]
            return pos if 0 <= pos < seq.num_frames else None
        if fname.lower() in seq.image_positions:
            pos = seq.image_positions[fname.lower()]
            return pos if 0 <= pos < seq.num_frames else None
        stem = Path(fname).stem
        if stem.isdigit() and int(stem) in seq.image_stem_positions:
            pos = seq.image_stem_positions[int(stem)]
            return pos if 0 <= pos < seq.num_frames else None

    fidx = int(record["frame_idx"])
    if seq.subset == "tnl2k" and fidx in seq.image_stem_positions:
        pos = seq.image_stem_positions[fidx]
        return pos if 0 <= pos < seq.num_frames else None
    if seq.subset == "mgit":
        pos = fidx + 1
    else:
        pos = fidx
    return pos if 0 <= pos < seq.num_frames else None


def load_soi_frame_masks(
    sequences: Sequence[EvaluationSequence],
    anno_root: str | Path,
) -> Dict[str, np.ndarray]:
    """Build deduplicated boolean SOI-frame masks aligned to each sequence's trajectory rows.

    Returns a mapping ``eval_seq_name -> bool array of shape (num_frames,)``.
    Matches the canonical 13,962 unique annotated SOI frames across 253 sequences
    (13,964 raw annotation rows minus 2 exact duplicate keys).
    """
    anno_root = Path(anno_root)
    masks: Dict[str, np.ndarray] = {}
    for seq in sequences:
        mask = np.zeros(seq.num_frames, dtype=bool)
        candidates = [
            anno_root / seq.subset / f"{seq.annotation_id}_descriptions.jsonl",
            anno_root / seq.subset / f"{seq.name}_descriptions.jsonl",
        ]
        anno_path = next((p for p in candidates if p.is_file()), None)
        if anno_path is not None:
            seen_keys = set()
            with anno_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    fidx = int(rec["frame_idx"])
                    if fidx in seen_keys:
                        continue
                    seen_keys.add(fidx)
                    pos = resolve_soi_tracking_row(seq, rec)
                    if pos is not None:
                        mask[pos] = True
        masks[seq.name] = mask
    return masks
