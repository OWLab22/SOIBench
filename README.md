<div align="center">

# SOIBench

### Benchmarking Fine-Grained Discriminative Text Guidance for Tracking under Similar-Object Interference

**Yipei Wang**<sup>1,2†</sup> · **Shiyu Hu**<sup>3†</sup> · **Hongfei Ma**<sup>1</sup> · **Yiping Ma**<sup>4</sup> · **Xu-Cheng Yin**<sup>1</sup> · **Xin Zhao**<sup>1*</sup>

<sup>1</sup> University of Science and Technology Beijing &nbsp;·&nbsp; <sup>2</sup> Southeast University &nbsp;·&nbsp; <sup>3</sup> Nanyang Technological University &nbsp;·&nbsp; <sup>4</sup> East China Normal University  
<sup>†</sup> Equal contribution &nbsp;·&nbsp; <sup>*</sup> Corresponding author: `xinzhao@ustb.edu.cn`

[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Demo-c2412d?style=for-the-badge)](https://owlab22.github.io/SOIBench/)
[![arXiv](https://img.shields.io/badge/arXiv-2508.09524-b31b1b?style=for-the-badge)](https://arxiv.org/html/2508.09524v1)
[![Dataset](https://img.shields.io/badge/Dataset-Baidu_Netdisk_(Coming_Soon)-2563eb?style=for-the-badge)](#dataset--release-roadmap)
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
- **SOIBench Benchmark:** **253 complete sequences** (LaSOT `173` / TNL2K `50` / MGIT `30`), **13,964 tracker-mined SOI frames**, and **5,560 expert-verified keyframes** with four-level descriptions (**L1–L4**, where the discriminative level **L4** averages 58% of total length), paired with three controlled diagnostic protocols (`−L4`, `N30–N90` character corruption, and `SOI-RT` keyframe-only).
- **Cross-Paradigm Evaluation & MLLM-SR:** Seven mainstream VLT trackers (14 configs) split `7 up / 7 down` on SOI text (mean `+0.05` AUC) and react weakly to `−L4` or `N90`. Our plug-in baseline **MLLM-SR** improves all **10 / 10** RGB configurations (mean `+0.86` AUC, `+3.32` SOI-frame mIoU), drops to `+0.33` AUC without L4, falls below native RGB under `N90`, and achieves **214 decisive corrections vs. 13 failures**.
- **Ordinal Grounding Bottleneck:** Across all **5,560 keyframes**, even top MLLMs (`Qwen3.6-Flash` `0.673`, `Qwen3-VL-32B` `0.665`) trail independent blind human localizers (`0.809`), and on the **396 ordinal-cue frames** the gap more than doubles (`0.136 → 0.283`).

---

## Dataset & Release Roadmap

- [x] **Interactive Project Page** (`docs/` → [owlab22.github.io/SOIBench](https://owlab22.github.io/SOIBench/))
- [x] **arXiv Preprint** ([arXiv:2508.09524](https://arxiv.org/html/2508.09524v1), revised version updating soon)
- [ ] **Lightweight Evaluation Toolkit & Baselines** (`soibench/`: dynamic text loader, OPE + SOI-frame evaluator, OIM wrapper, plug-in MLLM-SR, standalone grounding evaluator, and minimal tracker adapters)
- [ ] **SOIBench Annotations & Raw Trajectory Archives** (253 sequences, 13,964 SOI frames, 5,560 L1–L4 verified keyframes + blind human boxes, hosted on Baidu Netdisk)

---

## Citation

```bibtex
@article{wang2025soibench,
  title   = {Benchmarking Fine-Grained Discriminative Text Guidance for Tracking under Similar-Object Interference},
  author  = {Wang, Yipei and Hu, Shiyu and Ma, Hongfei and Ma, Yiping and Yin, Xu-Cheng and Zhao, Xin},
  journal = {arXiv preprint arXiv:2508.09524},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.09524}
}
```

## Acknowledgements

This work is supported by the Beijing Natural Science Foundation (No. JQ24024) and the National Natural Science Foundation of China (No. 62572043).
