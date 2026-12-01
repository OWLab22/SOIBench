# Plugging Any Tracker into SOIBench (Zero-Fork Guide)

Instead of bundling 15+ heavy third-party tracker repositories, SOIBench interacts with trackers through three lightweight adapters. Adding a new tracker (e.g., SAM2, DAM4SAM, or a new VLT baseline) takes **5–15 lines of glue code** in the tracker's own conda environment.

---

## 1. Vision-Language Trackers (Dynamic Text Protocols: `original`, `soi`, `minus_l4`, `soi_rt`, `n30`–`n90`)

Use [`SOITextHook`](vlt_text_hook.py) inside your tracker's evaluation loop:

```python
from adapters import SOITextHook

hook = SOITextHook(anno_root="/path/to/SOIBench/test_anno", preset="soi")
init_text = hook.reset(seq_name, original_text=initial_caption)
tracker.initialize(frames[0], {"init_bbox": gt[0], "init_nlp": init_text})

for frame_id, frame in enumerate(frames[1:], start=1):
    active_text, changed = hook.step(frame_id)
    if changed:
        tracker.update_text_embedding(active_text)  # re-encode only on text updates
    pred_box = tracker.track(frame)["target_bbox"]
```

Switch `preset` to `"original"`, `"soi"`, `"minus_l4"`, `"soi_rt"`, `"n30"`, `"n50"`, `"n70"`, or `"n90"` to run every controlled diagnostic condition in the paper.

---

## 2. MLLM-SR on Any Unmodified RGB Tracker

For PyTracking-style response-map trackers (`OSTrack`, `ODTrack`, `SUTrack`, `AQATrack`, `MCITrack`), wrap your tracker instance with `PyTrackingResponseMapAdapter` (or `AutoregressiveTrackerAdapter` for `SeqTrack`, or `CallbackTrackerAdapter` for non-PyTracking models like SAM2):

```python
from adapters import MLLMSRRunner, PyTrackingResponseMapAdapter
from soibench.mllm_sr import MLLMSRConfig, MLLMSRProcessor

cfg = MLLMSRConfig(anno_root="/path/to/SOIBench/test_anno")
cfg.grounding.api_url = "http://127.0.0.1:8000/v1"
cfg.grounding.model_id = "Qwen/Qwen3-VL-32B-Instruct"

adapter = PyTrackingResponseMapAdapter(upstream_tracker)
runner = MLLMSRRunner(adapter, MLLMSRProcessor(cfg))
trajectory = runner.run_sequence(seq_name, frames, init_bbox=gt[0])
```

**Minimal requirement on the upstream tracker**:
1. Return `target_bbox` (`[x, y, w, h]`) and scalar confidence `best_score` (plus optional 2-D `score_map` for multi-peak rise detection).
2. Allow updating internal target box state (`tracker.state = new_box` or custom `set_state_fn`).

---

## 3. Online Interference Masking (OIM) Diagnostic

Run Algorithm 1 on any tracker implementing `TrackerAdapter`:

```python
from adapters import OIMDiagnosticRunner, PyTrackingResponseMapAdapter

oim = OIMDiagnosticRunner(PyTrackingResponseMapAdapter(upstream_tracker))
out = oim.run_sequence(frames, gt_boxes=gt, target_visible=visible)
print(out.status_counts)  # {'Correct': ..., 'Compromise': ..., 'Drift': ..., 'Fail': ...}
```

Save each sequence's `trajectory` as `<results_dir>/<eval_seq_name>.txt` (4 whitespace- or tab-separated floats per frame) and pass `<results_dir>` directly to `scripts/eval_ope.py` and `scripts/eval_soi_frames.py`.
