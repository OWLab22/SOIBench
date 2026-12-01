#!/usr/bin/env python3
"""Evaluate tracker trajectory folders on the canonical 253 SOIBench sequences (PyTracking OPE).

Examples:
  # Single tracker folder
  python3 scripts/eval_ope.py \
      --lasot-root /path/to/lasot --mgit-root /path/to/MGIT --tnl2k-root /path/to/TNL2K_test_subset \
      --run SUTrack-L384=/path/to/results/SUTrack-L384/soinlp

  # Paired Base vs. Guided comparison
  python3 scripts/eval_ope.py \
      --lasot-root /path/to/lasot --mgit-root /path/to/MGIT --tnl2k-root /path/to/TNL2K_test_subset \
      --base-dir /path/to/results/SeqTrack-B384/RGB \
      --guided-dir /path/to/results/SeqTrack-B384/VLM \
      --label SeqTrack-B384
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soibench.evaluation import (  # noqa: E402
    DEFAULT_MANIFEST,
    evaluate_tracker_ope,
    load_soibench_sequences,
)


def _parse_run_arg(spec: str) -> Tuple[str, Path]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label.strip(), Path(path.strip())
    p = Path(spec.strip())
    return f"{p.parent.name}/{p.name}", p


def main() -> None:
    parser = argparse.ArgumentParser(description="SOIBench 253-sequence PyTracking-compatible OPE evaluator")
    parser.add_argument("--lasot-root", required=True, type=Path)
    parser.add_argument("--mgit-root", required=True, type=Path)
    parser.add_argument("--tnl2k-root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--subsets", default="lasot,tnl2k,mgit", help="Comma-separated subsets to include")
    parser.add_argument("--run", action="append", default=[], help="Tracker run spec: LABEL=/path/to/txt_dir")
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional baseline results directory")
    parser.add_argument("--guided-dir", type=Path, default=None, help="Optional guided results directory")
    parser.add_argument("--label", default="Method", help="Display label for --base-dir / --guided-dir pair")
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    runs: List[Tuple[str, Path]] = [_parse_run_arg(item) for item in args.run]
    paired = False
    if args.base_dir and args.guided_dir:
        runs.append((f"{args.label} (Base)", args.base_dir))
        runs.append((f"{args.label} (Guided)", args.guided_dir))
        paired = True
    if not runs:
        parser.error("Provide at least one --run LABEL=DIR or both --base-dir and --guided-dir.")

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    sequences = load_soibench_sequences(
        lasot_root=args.lasot_root,
        mgit_root=args.mgit_root,
        tnl2k_root=args.tnl2k_root,
        manifest_path=args.manifest,
        subsets=subsets,
        index_images=False,
    )

    all_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}
    csv_rows: List[Dict] = []

    print(f"\nSOIBench OPE Evaluation ({len(sequences)} sequences)")
    print(f"{'Run':<32} | {'Subset':<8} | {'Seqs':>4} | {'AUC':>6} | {'OP50':>6} | {'OP75':>6} | {'P@20':>6} | {'NP':>6}")
    print("-" * 92)
    for label, rdir in runs:
        summary, _ = evaluate_tracker_ope(rdir, sequences, skip_missing=args.skip_missing)
        all_summaries[label] = summary
        for group_name, metrics in summary.items():
            print(
                f"{label:<32} | {group_name:<8} | {metrics['sequences']:>4d} | "
                f"{metrics['AUC']:>6.2f} | {metrics['OP50']:>6.2f} | {metrics['OP75']:>6.2f} | "
                f"{metrics['P']:>6.2f} | {metrics['NP']:>6.2f}"
            )
            csv_rows.append({"run": label, "subset": group_name, **metrics, "results_dir": str(rdir)})

    if paired:
        base_sum = all_summaries[f"{args.label} (Base)"]
        guid_sum = all_summaries[f"{args.label} (Guided)"]
        print("-" * 92)
        for group_name in base_sum:
            b, g = base_sum[group_name], guid_sum[group_name]
            print(
                f"{args.label + ' (Delta)':<32} | {group_name:<8} | {b['sequences']:>4d} | "
                f"{g['AUC'] - b['AUC']:>+6.2f} | {g['OP50'] - b['OP50']:>+6.2f} | "
                f"{g['OP75'] - b['OP75']:>+6.2f} | {g['P'] - b['P']:>+6.2f} | {g['NP'] - b['NP']:>+6.2f}"
            )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(all_summaries, indent=2) + "\n", encoding="utf-8")
    if args.out_csv and csv_rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
