#!/usr/bin/env python3
"""Evaluate standalone MLLM grounding predictions alongside independent human blind reference.

Reproduces Table 5 (5,560 keyframes overall + 396 ordinal-cue subset breakdown).

Example:
  python3 scripts/eval_grounding.py \
      --anno-root /path/to/SOIBench/test_anno \
      --pred Qwen3-VL-32B=/path/to/qwen3vl_32b.jsonl \
      --pred Qwen3.6-Flash=/path/to/qwen36_flash.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soibench.grounding import evaluate_grounding_protocol  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="SOIBench 5,560-keyframe grounding evaluator")
    parser.add_argument("--anno-root", required=True, type=Path, help="Path to SOIBench/test_anno")
    parser.add_argument(
        "--pred",
        action="append",
        required=True,
        help="Model prediction file in format NAME=/path/to/pred.jsonl (repeatable)",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    model_files: Dict[str, Path] = {}
    for item in args.pred:
        if "=" in item:
            name, path = item.split("=", 1)
            model_files[name.strip()] = Path(path.strip())
        else:
            p = Path(item.strip())
            model_files[p.stem] = p

    summary = evaluate_grounding_protocol(args.anno_root, model_files)

    print(
        f"\n{'Locator':<20} | {'Frames':>6} | {'mIoU':>6} | {'@0.25':>6} | {'@0.50':>6} | {'@0.75':>6} | "
        f"{'Other':>6} | {'Ordinal':>7} | {'Ord. d':>7}"
    )
    print("-" * 96)
    for name, m in summary.items():
        print(
            f"{name:<20} | {m['frames']:>6d} | {m['mIoU']:>6.4f} | "
            f"{m['Acc@0.25']:>5.2f}% | {m['Acc@0.50']:>5.2f}% | {m['Acc@0.75']:>5.2f}% | "
            f"{m['other_mIoU']:>6.4f} | {m['ordinal_mIoU']:>7.4f} | {m['ordinal_delta']:>+7.4f}"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
