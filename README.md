# PointStream: Coding Video with Object Keypoints and Trajectories

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset: PointStream-Bench](https://img.shields.io/badge/Dataset-PointStream--Bench-teal.svg)](dataset/README.md)
[![Project Page](https://img.shields.io/badge/Project-Page-indigo.svg)](docs/site/index.html)

**PointStream** is a shot-adaptive, object-centric semantic video codec that unifies **ultra-low-bitrate perceptual playback for humans** and **zero-decode Video Coding for Machines (VCM)** in a single bitstream.

<p align="center">
  <img src="docs/site/assets/teaser.png" alt="PointStream broadcast visit timeline: cold court visit, cutaway fallback, warm return reusing cache" width="96%">
</p>

- **One bitstream, two consumers:** Transmits 17-joint COCO athlete skeletons, compact projectile trajectories, a donor-cleaned SVT-AV1 court base, and a persistent appearance cache—serving both visual playback and `< 2 ms/frame` CPU analytics without pixel decoding.
- **Backbone-agnostic client (`Live` 1-CPU vs. `VoD` GPU):** The identical 15.5 kbps wire payload drives either a zero-GPU, single-CPU multi-view Moving Least Squares warper (**25.9–32.3 fps** end-to-end) or interchangeable 3D video diffusion models (**Moore-AnimateAnyone**, **Wan2.2-Animate-14B**, **MimicMotion 1.1 + LoRA**).
- **Shot-adaptive fallback:** Planar court-homography registration routes ineligible close-ups, crowd shots, and replays cleanly to conventional video (`Baseline`) while retaining the appearance cache across cutaways.

---

## Architecture & Client Pipeline

<p align="center">
  <img src="docs/site/assets/architecture.png" alt="PointStream Server and Dual Human/Machine Client Architecture" width="92%">
</p>

<p align="center">
  <img src="docs/site/assets/client-pipeline.png" alt="PointStream Client Pipeline: Direct VCM, Pose Stabilization, Live 1-CPU vs VoD GPU Synthesis, and Depth-Ordered Compositing" width="96%">
</p>

---

## Headline Results (12 Prospective RacketVision TEST Matches, 15.7–26.2 kbps Warm)

| Evaluation Axis | PointStream | SVT-AV1 | DCVC-UF | Significance / Notes |
|---|---:|---:|---:|---|
| **Body-Crop DISTS ↓** (1-CPU `MLS K=3`, 240 fr) | **0.2814** | 0.4693 | 0.4238 | **−40.0%** vs. AV1, **−33.6%** vs. DCVC-UF ($p = 0.002$) |
| **Body-Crop DISTS ↓** (GPU `MimicMotion+LoRA`, 48 fr) | **0.2878** | 0.4616 | 0.4044 | **11/11 wins** vs. both ($p = 0.00098$) |
| **VCM: Player Pose Accuracy (OKS ↑)** | **0.978** | 0.100 | 0.588 | Zero pixel decode, **0.43–1.79 ms/frame** on 1 CPU |
| **VCM: Player Mask IoU (Overall / Far ↑)** | **0.564 / 0.552** | 0.096 / 0.068 | 0.405 / 0.154 | **0 extra FPs** (vs. 686 AV1 / 1,639 DCVC-UF) |
| **VCM: Ball Localization (12 matches ↑)** | **86.6%** (348/402) | 0.0%* | — | *0/208 via post-decode WASB on AV1 vs. 182/208 on PS |
| **Live 1-CPU End-to-End Throughput** | **25.9–32.3 fps** | — | — | Zero GPU, zero client SAM, 0 extra warm bytes |

<p align="center">
  <img src="docs/site/assets/backbone-frontier.png" alt="Six-backbone quality-throughput and temporal-pose frontier" width="92%">
</p>

---

## Quick Start

### 1. Verify Receipts & Reproduce Paper Figures (No GPU or Source Video Needed)

```bash
pip install -e ".[reproduction]"

# Verify all PointStream-Bench SHA-256 receipts
python3 dataset/reconstruct.py verify

# Redraw external operating-range ladders and 12-match ball summaries
scripts/reproduce-tomm /tmp/pointstream-repro
```

### 2. Development Setup & Checks

```bash
scripts/link-storage        # Links Models/ and Datasets/ on cluster hosts
pip install -e ".[dev]"

ruff check
mypy --config-file pyproject.toml
python -m pytest
```

### 3. Codec CLI & Demo Video Builder

```bash
# Inspect PointStream codec endpoints (encode, decode, inspect)
python -m src.pointstream --help

# Build a 2x2 side-by-side comparison MP4/WebM via FFmpeg
python3 tools/build_demo_clips.py \
  --tl source.mp4 --tl-label "Source (1080p)" \
  --tr av1.mp4 --tr-label "SVT-AV1 (17.7 kbps)" \
  --bl dcvc.mp4 --bl-label "DCVC-UF (17.4 kbps)" \
  --br ps.mp4 --br-label "PointStream Full-FG (17.8 kbps warm)" \
  --out docs/site/assets/shanghai-demo.mp4 --webm
```

---

## PointStream-Bench Dataset & Project Website

- **Benchmark receipts & manifest:** [`dataset/README.md`](dataset/README.md) · [`dataset/manifest.json`](dataset/manifest.json)
- **Corollary dataset paper outline (ACM MMSys Dataset Track):** [`docs/dataset-paper-outline.md`](docs/dataset-paper-outline.md)
- **Static GitHub Pages website:** [`docs/site/index.html`](docs/site/index.html)

---

## Repository Layout

| Path | Contents |
|---|---|
| `src/pointstream/` | Core semantic codec: bitstream framing, ball/pose payloads, compositing, CLI |
| `src/segmentation/` | Foreground/background segmentation (`SAM 3.1`, `YOLOE`), mask utilities, evaluation |
| `src/codecs/` | Neural video codec worker wrappers (`DCVC-UF`) |
| `dataset/` | `PointStream-Bench` SHA-256 receipt manifest, verifier, and reproduction CLI |
| `docs/site/` | Static GitHub Pages project website and publication figure assets |
| `tools/` | Demo-clip builder (`build_demo_clips.py`), dataset/model setup utilities |
| `experiments/` | Fleet job dispatcher (`experiments/jobs/`), tennis & multi-sport benchmark drivers |
| `tests/` | Unit and integration tests (`segmentation/`, `fleet/`) |

## Development & Experiment Archive

- Paper figure plan & dispatch ledger: [`PLAN.md`](PLAN.md)
- Research brief & claims index: [`RESEARCH.md`](RESEARCH.md)
- Submission handoff & replication checklist: [`docs/submission-handoff.md`](docs/submission-handoff.md)
- Architecture, fleet, and protocol docs: [`docs/components.md`](docs/components.md), [`docs/experiments.md`](docs/experiments.md), [`docs/fleet.md`](docs/fleet.md), [`docs/codec-endpoint.md`](docs/codec-endpoint.md)
- Pre-reset archive tag: `archive/pre-reset-2026-10-05`
