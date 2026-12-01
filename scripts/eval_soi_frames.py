#!/usr/bin/env python3
"""Evaluate paired Base vs. Guided mIoU on annotated SOI frames and unannotated frames.

Reproduces Table 7 / Section 5.4 with paired sequence-cluster percentile bootstrap
95% confidence intervals (default: 5,000 replicates, seed 20261002).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soibench.evaluation import (  # noqa: E402
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_MANIFEST,
    evaluate_soi_frame_contrast,
    load_soibench_sequences,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="SOIBench SOI-frame vs. unannotated-frame mIoU evaluator")
    parser.add_argument("--lasot-root", required=True, type=Path)
    parser.add_argument("--mgit-root", required=True, type=Path)
    parser.add_argument("--tnl2k-root", required=True, type=Path)
    parser.add_argument("--anno-root", required=True, type=Path, help="Path to SOIBench/test_anno")
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--guided-dir", required=True, type=Path)
    parser.add_argument("--label", default="Method")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--subsets", default="lasot,tnl2k,mgit")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    sequences = load_soibench_sequences(
        lasot_root=args.lasot_root,
        mgit_root=args.mgit_root,
        tnl2k_root=args.tnl2k_root,
        manifest_path=args.manifest,
        subsets=subsets,
        index_images=True,  # Exact image-order alignment for TNL2K & MGIT
    )

    report = evaluate_soi_frame_contrast(
        base_dir=args.base_dir,
        guided_dir=args.guided_dir,
        sequences=sequences,
        anno_root=args.anno_root,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    print(f"\nSOI-Frame mIoU Contrast: {args.label} (bootstrap={args.n_boot}, seed={args.seed})")
    for group_name, ests in report.items():
        sb = ests["sequence_balanced"]
        fw = ests["frame_weighted"]
        soi_sb = sb["all_annotated_soi"]
        una_sb = sb["unannotated_complement"]
        soi_fw = fw["all_annotated_soi"]
        print(
            f"  [{group_name:<7} | {soi_sb['sequences']:>3d} seqs, {soi_sb['frames']:>5d} SOI frames]\n"
            f"    Seq-Balanced SOI mIoU : {soi_sb['base_mIoU_pct']:6.2f} -> {soi_sb['guided_mIoU_pct']:6.2f} "
            f"(Delta {soi_sb['delta_mIoU_pp']:+6.2f}, 95% CI [{soi_sb['ci95_low_pp']:+.2f}, {soi_sb['ci95_high_pp']:+.2f}])\n"
            f"    Seq-Balanced Unann.   : {una_sb['base_mIoU_pct']:6.2f} -> {una_sb['guided_mIoU_pct']:6.2f} "
            f"(Delta {una_sb['delta_mIoU_pp']:+6.2f}, 95% CI [{una_sb['ci95_low_pp']:+.2f}, {una_sb['ci95_high_pp']:+.2f}])\n"
            f"    Frame-Weighted SOI    : {soi_fw['base_mIoU_pct']:6.2f} -> {soi_fw['guided_mIoU_pct']:6.2f} "
            f"(Delta {soi_fw['delta_mIoU_pp']:+6.2f}, 95% CI [{soi_fw['ci95_low_pp']:+.2f}, {soi_fw['ci95_high_pp']:+.2f}])"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
