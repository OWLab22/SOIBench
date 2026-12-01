"""Unit tests for SOIBench core protocols, OIM, MLLM-SR, OPE, SOI-frames, and grounding."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from soibench.geometry import corners_to_xywh, iou_xywh, xyxy_to_xywh
from soibench.grounding import evaluate_grounding_protocol, has_ordinal_cue
from soibench.mllm_sr.backends import parse_bbox_from_response
from soibench.mllm_sr.config import TriggerConfig
from soibench.mllm_sr.peaks import score_map_peak_diagnostics
from soibench.mllm_sr.triggers import TriggerPolicy
from soibench.oim import analyze_oim_status, mask_image_online
from soibench.text_protocol import (
    DynamicSOITextLoader,
    SOITextScheduleConfig,
    corrupt_characters,
)
from soibench.evaluation import (
    EvaluationSequence,
    calc_seq_err_robust,
    evaluate_sequence_ope,
    evaluate_soi_frame_contrast,
)


class TestGeometryAndText(unittest.TestCase):
    def test_geometry_roundtrip(self) -> None:
        box = corners_to_xywh([[10, 20], [50, 80]])
        self.assertEqual(box, [10.0, 20.0, 40.0, 60.0])
        self.assertAlmostEqual(iou_xywh(box, xyxy_to_xywh([10, 20, 50, 80])), 1.0)
        self.assertEqual(iou_xywh(box, [200, 200, 10, 10]), 0.0)

    def test_corrupt_characters_deterministic(self) -> None:
        text = "the second white sheep from the left"
        c1 = corrupt_characters(text, 0.5, "sheep-9|100|0.5")
        c2 = corrupt_characters(text, 0.5, "sheep-9|100|0.5")
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), len(text))
        # Whitespace positions must remain preserved
        self.assertEqual([i for i, ch in enumerate(text) if ch == " "], [i for i, ch in enumerate(c1) if ch == " "])
        self.assertNotEqual(c1, text)

    def test_text_schedule_lifetimes_and_mgit_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgit_dir = Path(tmp) / "mgit"
            mgit_dir.mkdir(parents=True)
            rec = {
                "sequence_name": "frame_015",
                "frame_idx": 10,
                "status": "normal",
                "output-en": {
                    "level1": "L1",
                    "level2": "L2",
                    "level3": "L3",
                    "level4": "L4",
                },
            }
            (mgit_dir / "frame_015_descriptions.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

            # soi: L1/L2 persistent, L3 60f (10..70), L4 30f (10..40)
            loader = DynamicSOITextLoader(tmp, SOITextScheduleConfig.from_preset("soi"))
            self.assertEqual(loader.get("015", 5, original_text="ORIG")["text"], "ORIG")
            self.assertEqual(loader.get("015", 10, original_text="ORIG")["text"], "L1 L2 L3 L4")
            self.assertEqual(loader.get("015", 40, original_text="ORIG")["text"], "L1 L2 L3 L4")
            self.assertEqual(loader.get("015", 41, original_text="ORIG")["text"], "L1 L2 L3")
            self.assertEqual(loader.get("015", 71, original_text="ORIG")["text"], "L1 L2")

            # minus_l4 excludes L4 at keyframe
            l_no4 = DynamicSOITextLoader(tmp, SOITextScheduleConfig.from_preset("minus_l4"))
            self.assertEqual(l_no4.get("015", 10, original_text="ORIG")["text"], "L1 L2 L3")

            # soi_rt is keyframe-only, falling back to ORIG at frame 11
            l_rt = DynamicSOITextLoader(tmp, SOITextScheduleConfig.from_preset("soi_rt"))
            self.assertEqual(l_rt.get("015", 10, original_text="ORIG")["text"], "L1 L2 L3 L4")
            self.assertEqual(l_rt.get("015", 11, original_text="ORIG")["text"], "ORIG")


class TestOIMAndMLLMSR(unittest.TestCase):
    def test_oim_protects_target_pixels(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[20:40, 20:40] = 250  # true target region
        img[30:60, 30:60] = 50   # overlapping distractor
        status = analyze_oim_status(
            pred_box=[30, 30, 30, 30],
            gt_box=[20, 20, 20, 20],
            candidate_boxes=[[30, 30, 30, 30], [20, 20, 20, 20]],
        )
        self.assertEqual(status.status, "Drift")
        masked = mask_image_online(img, status.mask_boxes_xyxy, status.protect_box_xyxy, fill_color=(128, 128, 128))
        # Non-overlapping distractor pixels masked to 128
        self.assertTrue(np.all(masked[45:55, 45:55] == 128))
        # Protected GT target region preserved verbatim from original image
        self.assertTrue(np.array_equal(masked[20:40, 20:40], img[20:40, 20:40]))

    def test_peak_diagnostics_and_trigger(self) -> None:
        sm = np.zeros((10, 10), dtype=np.float32)
        sm[2, 2] = 0.80
        sm[7, 7] = 0.60
        diag = score_map_peak_diagnostics(sm, rel_threshold=0.65, abs_threshold=0.05)
        self.assertTrue(diag["multi_peak"])
        self.assertEqual(diag["peak_count"], 2)
        self.assertAlmostEqual(diag["second_score"], 0.60, places=5)

        policy = TriggerPolicy(TriggerConfig(policy="soi_confdrop_peakrise", cooldown=5))
        d1 = policy.decide(frame_id=1, confidence=0.90, has_soi_text=True, multi_peak=False, peak_info={"has_score_map": True, "max_score": 0.90, "second_score": 0.0})
        self.assertFalse(d1.should_call)
        # Drop confidence by 0.25 -> should fire
        d2 = policy.decide(frame_id=2, confidence=0.65, has_soi_text=True, multi_peak=True, peak_info=diag)
        self.assertTrue(d2.should_call)
        policy.mark_called(2)
        # Cooldown active on frame 3
        d3 = policy.decide(frame_id=3, confidence=0.30, has_soi_text=True, multi_peak=True, peak_info=diag)
        self.assertFalse(d3.should_call)

    def test_parse_bbox_0_1000(self) -> None:
        raw = '```json\n{"bbox_2d": [100, 200, 500, 600]}\n```'
        box = parse_bbox_from_response(raw, (1000, 2000, 3))
        self.assertIsNotNone(box)
        self.assertAlmostEqual(box[0], 200.0)
        self.assertAlmostEqual(box[1], 200.0)
        self.assertAlmostEqual(box[2], 800.0)
        self.assertAlmostEqual(box[3], 400.0)


class TestEvaluationAndGrounding(unittest.TestCase):
    def test_ope_exact_match_and_invalid_frames(self) -> None:
        gt = np.array(
            [
                [10.0, 10.0, 20.0, 20.0],
                [10.0, 10.0, 20.0, 20.0],
                [0.0, 0.0, 0.0, 0.0],  # invalid/occluded frame
                [10.0, 10.0, 20.0, 20.0],
            ]
        )
        pred = np.array(
            [
                [99.0, 99.0, 5.0, 5.0],  # frame 0 overwritten by GT[0] in PyTracking
                [10.0, 10.0, 20.0, 20.0],
                [10.0, 10.0, 20.0, 20.0],
                [10.0, 10.0, 20.0, 20.0],
            ]
        )
        vis = np.array([True, True, False, True])
        ov, ctr, cnorm, valid = calc_seq_err_robust(pred, gt, "lasot", vis)
        self.assertEqual(ov[0], 1.0)
        self.assertEqual(ov[2], -1.0)
        self.assertTrue(np.isinf(ctr[2]))
        self.assertTrue(np.isinf(cnorm[2]))
        self.assertEqual(int(valid.sum()), 3)

        seq = EvaluationSequence("toy-1", "toy-1", "lasot", "lasot", gt, vis)
        res = evaluate_sequence_ope(pred, seq)
        # 3 of 4 frames have overlap=1.0 -> strict > 1.0 is 0 for last bin, 0.75 for first 20 bins
        self.assertAlmostEqual(float(res.success_curve[10]), 0.75, places=6)
        self.assertAlmostEqual(float(res.precision_curve[20]), 0.75, places=6)

    def test_soi_contrast_bootstrap_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir, gdir = root / "b", root / "g"
            bdir.mkdir(); gdir.mkdir()
            seqs = []
            masks = {}
            for i in range(4):
                gt = np.tile(np.array([10.0, 10.0, 40.0, 40.0]), (10, 1))
                base_pred = gt.copy()
                base_pred[5] = [200.0, 200.0, 40.0, 40.0]  # miss on SOI frame
                guid_pred = gt.copy()
                name = f"seq-{i}"
                np.savetxt(bdir / f"{name}.txt", base_pred, fmt="%.2f")
                np.savetxt(gdir / f"{name}.txt", guid_pred, fmt="%.2f")
                seqs.append(EvaluationSequence(name, name, "lasot", "lasot", gt, np.ones(10, dtype=bool)))
                m = np.zeros(10, dtype=bool)
                m[5] = True
                masks[name] = m

            r1 = evaluate_soi_frame_contrast(bdir, gdir, seqs, soi_masks=masks, n_boot=300, seed=20261002)
            r2 = evaluate_soi_frame_contrast(bdir, gdir, seqs, soi_masks=masks, n_boot=300, seed=20261002)
            self.assertEqual(r1, r2)
            self.assertAlmostEqual(r1["Overall"]["sequence_balanced"]["all_annotated_soi"]["delta_mIoU_pp"], 100.0)
            self.assertAlmostEqual(r1["Overall"]["sequence_balanced"]["unannotated_complement"]["delta_mIoU_pp"], 0.0)

    def test_ordinal_cue_regex(self) -> None:
        self.assertTrue(has_ordinal_cue("the second sheep from the left"))
        self.assertTrue(has_ordinal_cue("the 4th bottle from the right"))
        self.assertFalse(has_ordinal_cue("white sheep standing near the fence"))


if __name__ == "__main__":
    unittest.main()
