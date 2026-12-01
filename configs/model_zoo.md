# SOIBench Model Zoo & Upstream References

SOIBench intentionally **does not vendor third-party tracker repositories or checkpoints**.
Install any upstream tracker you wish to evaluate in its own environment, then plug in the lightweight wrappers in [`adapters/`](../adapters/).

## 1. Vision-Language Trackers (14 Configurations)

| Tracker Config | Venue | Text Encoder | Official Upstream Repository |
| :--- | :--- | :--- | :--- |
| `ATCTrack-B256` / `ATCTrack-L256` | ICCV 2025 | RoBERTa-Base | https://github.com/Alexadlu/ATCTrack |
| `DUTrack-B256` / `DUTrack-B384` | CVPR 2025 | BERT-Base | https://github.com/ZikaiSong/DUTrack |
| `JointNLT-B320` | CVPR 2023 | BERT-Base | https://github.com/lizhou-cs/JointNLT |
| `MMTrack-B384` | TCSVT 2024 | RoBERTa-Base | https://github.com/Azuki-T/MMTrack |
| `SUTrack-B384` / `SUTrack-L384` | AAAI 2025 | CLIP-Large | https://github.com/chenxin-dlut/SUTrack |
| `SeqTrackV2-B256` / `B384` / `L256` / `L384` | ECCV 2024 | BERT-Base | https://github.com/chenxin-dlut/SeqTrackv2 |
| `UVLTrack-B256` / `UVLTrack-L256` | AAAI 2024 | BERT-Base | https://github.com/OpenSpaceAI/UVLTrack |

## 2. RGB Trackers Evaluated with MLLM-SR (10 Configurations) & OIM

| Tracker Config | Venue | Output Interface | Official Upstream Repository |
| :--- | :--- | :--- | :--- |
| `OSTrack-B256` / `B384` | ECCV 2022 | Dense response map | https://github.com/botaoye/OSTrack |
| `ODTrack-B384` / `L384` | AAAI 2024 | Dense response map | https://github.com/GXNU-ZhongLab/ODTrack |
| `AQATrack-B256` | CVPR 2024 | Dense response map | https://github.com/GXNU-ZhongLab/AQATrack |
| `MCITrack-B224` / `L224` | AAAI 2025 | Dense response map | https://github.com/kangben258/MCITrack |
| `SUTrack-B384` / `L384` (RGB) | AAAI 2025 | Dense response map | https://github.com/chenxin-dlut/SUTrack |
| `SeqTrack-B256` / `B384` / `L256` / `L384` | CVPR 2023 | Autoregressive tokens | https://github.com/microsoft/VideoX |
| `LoRAT-B378` / `L378` / `G378` (OIM) | ECCV 2024 | Dense response map | https://github.com/LitingLin/LoRAT |
| `All-in-One-B256` (OIM) | ACM MM 2023 | Dense response map | https://github.com/ZhangChunhui/All-in-One |

## 3. Standalone MLLM Grounding & MLLM-SR Backends (5 Models)

All MLLMs are evaluated via any OpenAI-compatible Vision-Language endpoint (e.g., vLLM, SGLang, DashScope, OpenRouter) using [`scripts/run_grounding_api.py`](../scripts/run_grounding_api.py):

| Model Name | Scale / Type | Default `model_id` Example |
| :--- | :--- | :--- |
| `Qwen2.5-VL-3B` | 3B Open-weights | `Qwen/Qwen2.5-VL-3B-Instruct` |
| `Qwen2.5-VL-7B` | 7B Open-weights | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `Qwen2.5-VL-32B` | 32B Open-weights | `Qwen/Qwen2.5-VL-32B-Instruct` |
| `Qwen3-VL-32B` | 32B Open-weights (Default MLLM-SR) | `Qwen/Qwen3-VL-32B-Instruct` |
| `Qwen3.6-Flash` | Proprietary API | `qwen3.6-flash` |
