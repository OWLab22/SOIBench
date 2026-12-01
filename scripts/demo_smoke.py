#!/usr/bin/env python3
"""Offline zero-GPU end-to-end smoke test covering all SOIBench modules."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import CallbackTrackerAdapter, MLLMSRRunner, OIMDiagnosticRunner, SOITextHook  # noqa: E402
from adapters.base import TrackerStepOutput  # noqa: E402
from soibench.evaluation import (  # noqa: E402
    EvaluationSequence,
    analyze_mllm_writebacks,
    evaluate_soi_frame_contrast,
    evaluate_tracker_ope,
)
from soibench.grounding import evaluate_grounding_protocol  # noqa: E402
from soibench.mllm_sr import MLLMSRConfig, MLLMSRProcessor, MockGroundingBackend  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        anno_dir = root / "test_anno" / "lasot"
        anno_dir.mkdir(parents=True)

        # Create synthetic 90-frame sequence with SOI annotation at frame 20
        n_frames = 90
        gt = np.tile(np.array([100.0, 80.0, 50.0, 60.0]), (n_frames, 1))
        visible = np.ones(n_frames, dtype=bool)
        frames = [np.full((240, 320, 3), 200, dtype=np.uint8) for _ in range(n_frames)]

        anno_rec = {
            "sequence_name": "demo-1",
            "frame_idx": 20,
            "status": "normal",
            "gt_box": [[100.0, 80.0], [150.0, 140.0]],
            "iou": 0.92,
            "output-en": {
                "level1": "White sheep",
                "level2": "walking right",
                "level3": "on green grass",
                "level4": "the second sheep from the left in the front row",
            },
        }
        (anno_dir / "demo-1_descriptions.jsonl").write_text(json.dumps(anno_rec) + "\n", encoding="utf-8")

        # 1. VLT SOITextHook across protocols
        for preset in ("original", "soi", "minus_l4", "soi_rt", "n50"):
            hook = SOITextHook(root / "test_anno", preset=preset)
            init_t = hook.reset("demo-1", original_text="a sheep")
            t20, _ = hook.step(20)
            t55, _ = hook.step(55)
            assert isinstance(init_t, str) and isinstance(t20, str) and isinstance(t55, str)
        print("[OK] VLT SOITextHook (original / soi / minus_l4 / soi_rt / n50)")

        # 2. Toy drifting tracker wrapped with CallbackTrackerAdapter
        state = {"box": [100.0, 80.0, 50.0, 60.0], "t": 0}

        def make_adapter(drift_at: int = 20) -> CallbackTrackerAdapter:
            st = {"box": [100.0, 80.0, 50.0, 60.0], "t": 0}

            def init_fn(img, bbox, text):
                st["box"] = list(bbox)
                st["t"] = 0

            def track_fn(img, text):
                st["t"] += 1
                conf = 0.90
                sm = np.zeros((16, 16), dtype=np.float32)
                sm[8, 8] = 0.90
                if st["t"] == drift_at:
                    st["box"] = [10.0, 10.0, 50.0, 60.0]  # drift to distractor
                    conf = 0.55
                    sm[8, 8] = 0.55
                    sm[2, 2] = 0.50
                return TrackerStepOutput(
                    bbox=list(st["box"]),
                    confidence=conf,
                    score_map=sm,
                    candidate_boxes=[list(st["box"]), [100.0, 80.0, 50.0, 60.0]],
                )

            return CallbackTrackerAdapter(
                init_fn=init_fn,
                track_fn=track_fn,
                get_state_fn=lambda: st["box"],
                set_state_fn=lambda b: st.__setitem__("box", list(b)),
            )

        # 3. OIM diagnostic run
        oim_out = OIMDiagnosticRunner(make_adapter()).run_sequence(frames, gt, visible)
        assert len(oim_out.trajectory) == n_frames
        assert oim_out.status_counts["Drift"] >= 1
        print(f"[OK] OIMDiagnosticRunner (status_counts={oim_out.status_counts})")

        # 4. MLLM-SR run with MockGroundingBackend recovering the drifted box
        cfg = MLLMSRConfig(
            anno_root=str(root / "test_anno"),
            record_dir=str(root / "records"),
            experiment_name="smoke",
        )
        backend = MockGroundingBackend(box_fn=lambda img, txt, ctx: [100.0, 80.0, 50.0, 60.0])
        proc = MLLMSRProcessor(cfg, backend=backend)

        base_traj = []
        base_ad = make_adapter()
        base_ad.initialize(frames[0], gt[0])
        base_traj.append(list(gt[0]))
        for f in frames[1:]:
            base_traj.append(base_ad.track(f).bbox)

        sr_traj = MLLMSRRunner(make_adapter(), proc).run_sequence("demo-1", frames, gt[0], gt_boxes=gt)
        assert len(sr_traj) == n_frames

        # Save trajectories & run OPE, SOI-frame contrast, write-back analyzer
        rgb_dir = root / "res" / "RGB"
        vlm_dir = root / "res" / "VLM"
        rgb_dir.mkdir(parents=True)
        vlm_dir.mkdir(parents=True)
        np.savetxt(rgb_dir / "demo-1.txt", np.asarray(base_traj), fmt="%.2f", delimiter="\t")
        np.savetxt(vlm_dir / "demo-1.txt", np.asarray(sr_traj), fmt="%.2f", delimiter="\t")

        seq = EvaluationSequence(
            name="demo-1",
            annotation_id="demo-1",
            subset="lasot",
            dataset="lasot",
            ground_truth_rect=gt,
            target_visible=visible,
        )
        rgb_ope, _ = evaluate_tracker_ope(rgb_dir, [seq])
        vlm_ope, _ = evaluate_tracker_ope(vlm_dir, [seq])
        assert vlm_ope["Overall"]["AUC"] > rgb_ope["Overall"]["AUC"]
        print(
            f"[OK] OPE evaluator (RGB AUC={rgb_ope['Overall']['AUC']:.2f} -> "
            f"MLLM-SR AUC={vlm_ope['Overall']['AUC']:.2f})"
        )

        soi_report = evaluate_soi_frame_contrast(
            rgb_dir, vlm_dir, [seq], anno_root=root / "test_anno", n_boot=200
        )
        soi_delta = soi_report["Overall"]["sequence_balanced"]["all_annotated_soi"]["delta_mIoU_pp"]
        assert soi_delta > 90.0
        print(f"[OK] SOI-frame contrast (SOI mIoU Delta={soi_delta:+.2f} pp)")

        wb = analyze_mllm_writebacks(rgb_dir, vlm_dir, root / "records" / "smoke", [seq])
        assert wb["writebacks"] == 1 and wb["corrections"] == 1 and wb["failures"] == 0
        print(f"[OK] Write-back causal analyzer ({wb})")

        # 5. Grounding evaluator
        pred_file = root / "pred_mock.jsonl"
        pred_file.write_text(
            json.dumps(
                {
                    "dataset": "lasot",
                    "seq_name": "demo-1",
                    "frame_idx": 20,
                    "pred_bboxes_xyxy": [[105.0, 82.0, 148.0, 138.0]],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        gs = evaluate_grounding_protocol(root / "test_anno", {"MockMLLM": pred_file})
        assert gs["MockMLLM"]["ordinal_frames"] == 1 and gs["Human"]["mIoU"] == 0.92
        print(f"[OK] Grounding evaluator (MockMLLM mIoU={gs['MockMLLM']['mIoU']:.4f}, Human={gs['Human']['mIoU']:.4f})")
        print("\nAll SOIBench smoke checks passed!")


if __name__ == "__main__":
    main()
