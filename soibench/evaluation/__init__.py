"""Pure-NumPy evaluation suite for SOIBench (OPE, SOI-frame mIoU, causal write-backs)."""

from .dataset import (
    DEFAULT_MANIFEST,
    EvaluationSequence,
    load_boxes_txt,
    load_manifest_rows,
    load_soi_frame_masks,
    load_soibench_sequences,
    resolve_soi_tracking_row,
)
from .ope import (
    SequenceOPEResult,
    aggregate_ope_scores,
    calc_seq_err_robust,
    evaluate_sequence_ope,
    evaluate_tracker_ope,
)
from .soi_frames import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    cluster_bootstrap_weights,
    compute_sequence_region_ious,
    evaluate_soi_frame_contrast,
)
from .writeback import analyze_mllm_writebacks, analyze_vlt_first_update

__all__ = [
    "DEFAULT_MANIFEST",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "DEFAULT_BOOTSTRAP_SEED",
    "EvaluationSequence",
    "SequenceOPEResult",
    "load_boxes_txt",
    "load_manifest_rows",
    "load_soi_frame_masks",
    "load_soibench_sequences",
    "resolve_soi_tracking_row",
    "calc_seq_err_robust",
    "evaluate_sequence_ope",
    "aggregate_ope_scores",
    "evaluate_tracker_ope",
    "cluster_bootstrap_weights",
    "compute_sequence_region_ious",
    "evaluate_soi_frame_contrast",
    "analyze_vlt_first_update",
    "analyze_mllm_writebacks",
]
