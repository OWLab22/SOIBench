<div align="center">

# SOIBench

### Benchmarking Fine-Grained Discriminative Text Guidance for Tracking under Similar-Object Interference

**Yipei Wang**<sup>1,2†</sup> · **Shiyu Hu**<sup>3†</sup> · **Hongfei Ma**<sup>1</sup> · **Yiping Ma**<sup>4</sup> · **Jungong Han**<sup>5</sup> · **Haibin Ling**<sup>6</sup> · **Xin Zhao**<sup>1*</sup> · **Xu-Cheng Yin**<sup>1</sup>

<sup>1</sup> University of Science and Technology Beijing &nbsp;·&nbsp; <sup>2</sup> Southeast University &nbsp;·&nbsp; <sup>3</sup> Nanyang Technological University &nbsp;·&nbsp; <sup>4</sup> East China Normal University &nbsp;·&nbsp; <sup>5</sup> Tsinghua University &nbsp;·&nbsp; <sup>6</sup> Westlake University  
<sup>†</sup> Equal contribution &nbsp;·&nbsp; <sup>*</sup> Corresponding author: `xinzhao@ustb.edu.cn`

[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Demo-c2412d?style=for-the-badge)](https://owlab22.github.io/SOIBench/)
[![arXiv](https://img.shields.io/badge/arXiv-2508.09524-b31b1b?style=for-the-badge)](https://arxiv.org/html/2508.09524v1)
[![Raw Results](https://img.shields.io/badge/Raw_Results-ModelScope-624aff?style=for-the-badge)](https://www.modelscope.ai/datasets/OWLab22/SOIBench-Raw-Results)
[![Annotations](https://img.shields.io/badge/Annotations-ModelScope_(Coming_Soon)-2563eb?style=for-the-badge)](#dataset--release-status)
[![License](https://img.shields.io/badge/License-MIT-15803d?style=for-the-badge)](./LICENSE)

</div>

---

> **TL;DR** — Following a target among look-alike objects is a problem of **identity**, not only of appearance. Natural language helps trackers resist similar-object interference (SOI) when **bound to one instance** and **written into the tracker state**, rather than through the implicit feature fusion of current vision-language trackers.

## Interactive Project Homepage

Explore the interactive **L1–L4 Hierarchical Text Explorer**, **Core Empirical Findings**, **Single-Event Case Replay**, and the **Human vs. MLLM Ordinal Grounding Challenge** on our project page:

👉 **https://owlab22.github.io/SOIBench/** *(supports EN / 中文)*

---

## Key Highlights

- **OIM Diagnostic Study (`18 / 18` configs improved):** Masking competing visual regions raises AUC across all 12 RGB and 6 VLT configurations on LaSOT (`+0.69` to `+4.35` pts) without changing weights, distilling three requirements for practical external guidance: **no ground truth at test time**, **positive instance binding**, and **state write-back**.
- **SOIBench Benchmark:** **253 complete sequences** (LaSOT `173` / TNL2K `50` / MGIT `30`), **13,964 tracker-mined SOI frames** (`13,962` unique frame keys), and **5,560 expert-verified keyframes** with four-level descriptions (**L1–L4**, where the discriminative level **L4** averages 58% of total length), paired with three controlled diagnostic protocols (`−L4`, `N30–N90` character corruption, and `SOI-RT` keyframe-only).
- **Cross-Paradigm Evaluation & MLLM-SR:** Seven mainstream VLT trackers (14 configs) split `7 up / 7 down` on SOI text (mean `+0.05` AUC) and react weakly to `−L4` or `N90`. Our plug-in baseline **MLLM-SR** improves all **10 / 10** RGB configurations (mean `+0.86` AUC, `+3.32` SOI-frame mIoU), drops to `+0.33` AUC without L4, falls below native RGB under `N90`, and achieves **214 decisive corrections vs. 13 failures**.
- **Ordinal Grounding Bottleneck:** Across all **5,560 keyframes**, even top MLLMs (`Qwen3.6-Flash` `0.6734`, `Qwen3-VL-32B` `0.6649`) trail independent blind human localizers (`0.8094`), and on the **396 ordinal-cue frames** the gap more than doubles (`0.136 → 0.283`).

---

## Repository Structure

This repository is intentionally **lightweight and decoupled**: it does **not** vendor third-party tracker repositories or checkpoints. Pure-NumPy evaluation runs with zero PyTorch/PyTracking dependency, while thin adapters plug into any upstream tracker in its own environment.

```text
SOIBench/
├── soibench/                 # Core Python package (pure NumPy + Pillow)
│   ├── geometry.py           # Box conversions & vectorized IoU
│   ├── text_protocol.py      # Dynamic L1-L4 schedules (original / soi / -L4 / soi_rt / N30-N90)
│   ├── mining.py             # Tracker-disagreement SOI frame mining & voting
│   ├── oim.py                # Online Interference Masking (Algorithm 1)
│   ├── grounding.py          # 5,560-keyframe & 396-ordinal-cue grounding evaluator
│   ├── mllm_sr/              # Plug-in MLLM-SR (peak diagnostics, triggers, OpenAI/vLLM backend, processor)
│   └── evaluation/           # PyTracking-compatible OPE, SOI-frame paired cluster bootstrap, write-back analyzers
├── adapters/                 # Zero-fork tracker glue (VLT text hook, MLLM-SR adapters, OIM wrapper)
├── configs/
│   ├── sequence_manifest_253.csv   # Canonical 253-sequence split (173 LaSOT + 50 TNL2K + 30 MGIT)
│   ├── protocols.yaml              # Exact protocol & hyperparameter definitions
│   └── model_zoo.md                # All 14 VLT, 10 RGB, and 5 MLLM upstream references
├── scripts/                  # Ready-to-run CLI tools (OPE, SOI-frame, grounding eval & API runner, smoke test)
├── tests/                    # Unit test suite
└── docs/                     # Interactive bilingual project homepage (GitHub Pages)
```

---

## Installation & Offline Smoke Test

Core evaluation, text schedules, OIM, and MLLM-SR orchestration only require Python `>= 3.9`, `numpy`, and `pillow`:

```bash
git clone https://github.com/OWLab22/SOIBench.git
cd SOIBench
pip install -e .

# Optional: OpenAI / vLLM client for live MLLM grounding & MLLM-SR runs
pip install -e ".[api]"
```

Verify the full pipeline offline (zero GPU, zero dataset download required):

```bash
python3 -m unittest discover -s tests -v
python3 scripts/demo_smoke.py
```

---

## Reproducing Paper Evaluations

All evaluation scripts operate directly on standard `<seq>.txt` trajectory folders (4 whitespace-, tab-, or comma-separated `[x, y, w, h]` values per frame) and JSONL grounding outputs, and have been verified to match the paper tables to `0.00` error.

### 1. Canonical 253-Sequence OPE (`AUC`, `OP50`, `OP75`, `P@20`, `NP@0.20`)

```bash
python3 scripts/eval_ope.py \
  --lasot-root /path/to/lasot \
  --mgit-root /path/to/MGIT \
  --tnl2k-root /path/to/TNL2K_test_subset \
  --base-dir /path/to/results/SeqTrack-B384/RGB \
  --guided-dir /path/to/results/SeqTrack-B384/VLM \
  --label SeqTrack-B384
```

### 2. SOI-Frame vs. Unannotated-Frame mIoU with Paired Sequence-Cluster Bootstrap (95% CI)

```bash
python3 scripts/eval_soi_frames.py \
  --lasot-root /path/to/lasot \
  --mgit-root /path/to/MGIT \
  --tnl2k-root /path/to/TNL2K_test_subset \
  --anno-root /path/to/SOIBench/test_anno \
  --base-dir /path/to/results/SUTrack-B384/RGB \
  --guided-dir /path/to/results/SUTrack-B384/VLM \
  --label SUTrack-B384
```

### 3. Standalone 5,560-Keyframe Grounding Evaluation (+ 396 Ordinal-Cue Breakdown)

Evaluate any archived or newly generated MLLM prediction JSONL alongside the independent blind human reference:

```bash
python3 scripts/eval_grounding.py \
  --anno-root /path/to/SOIBench/test_anno \
  --pred Qwen3-VL-32B=/path/to/qwen3vl_32b.jsonl \
  --pred Qwen3.6-Flash=/path/to/qwen36_flash.jsonl
```

To benchmark a new MLLM served via vLLM, SGLang, DashScope, or any OpenAI-compatible API:

```bash
SOIBENCH_API_KEY=your_key python3 scripts/run_grounding_api.py \
  --anno-root /path/to/SOIBench/test_anno \
  --lasot-root /path/to/lasot \
  --mgit-root /path/to/MGIT \
  --tnl2k-root /path/to/TNL2K_test_subset \
  --api-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-VL-32B-Instruct \
  --output outputs/grounding/qwen3vl_32b.jsonl \
  --workers 8
```

### 4. Plugging in New RGB or VLT Trackers

See [`adapters/README.md`](./adapters/README.md) for 5–15 line integration examples covering:
- **`SOITextHook`**: dynamic L1–L4, `−L4`, `SOI-RT`, and `N30–N90` schedules for any VLT tracker.
- **`MLLMSRRunner`**: trigger + full-frame MLLM localization + state write-back for any unmodified RGB tracker.
- **`OIMDiagnosticRunner`**: Algorithm 1 online interference masking for any tracker.

---

## Dataset & Release Status

- [x] **Interactive Project Page** (`docs/` → [owlab22.github.io/SOIBench](https://owlab22.github.io/SOIBench/))
- [x] **arXiv Preprint** ([arXiv:2508.09524](https://arxiv.org/html/2508.09524v1), updated revision coming soon)
- [x] **Lightweight Evaluation Toolkit & Baselines** (`soibench/`, `adapters/`, `scripts/`, `configs/`, `tests/`)
- [x] **Sanitized v1.0 Raw Trajectory & Grounding Archives** (`OWLab22/SOIBench-Raw-Results` on [ModelScope](https://www.modelscope.ai/datasets/OWLab22/SOIBench-Raw-Results): 14 VLT × 8 protocols, 10 MLLM-SR × 8 protocols + write-backs, 15 OIM runs, and text-stripped 5,560-keyframe MLLM grounding boxes)
- [ ] **SOIBench Annotations (`v1.0-paper` & Refined Public Edition)** (253 sequences, 13,964 SOI frames, 5,560 L1–L4 verified keyframes + blind human boxes — to be released on ModelScope under `OWLab22`)

Source video frames come from the official releases of [LaSOT](https://vision.cs.stonybrook.edu/~lasot/), [TNL2K](https://sites.google.com/view/langtrackbenchmark/), and [MGIT](http://videocube.aitestunion.com/).

---

## Citation

```bibtex
@article{wang2025soibench,
  title   = {Benchmarking Fine-Grained Discriminative Text Guidance for Tracking under Similar-Object Interference},
  author  = {Wang, Yipei and Hu, Shiyu and Ma, Hongfei and Ma, Yiping and Han, Jungong and Ling, Haibin and Zhao, Xin and Yin, Xu-Cheng},
  journal = {arXiv preprint arXiv:2508.09524},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.09524}
}
```

## Acknowledgements

This work is supported by the Beijing Natural Science Foundation (No. JQ24024) and the National Natural Science Foundation of China (No. 62572043).
