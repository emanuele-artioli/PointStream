# PointStream-Bench: Ultra-Low-Bitrate Multi-Codec & VCM Sports Benchmark

`PointStream-Bench` packages the verified numerical receipts, per-match rate–distortion ladders, 3-task Video Coding for Machines (VCM) evaluations, and 6-backbone client-swap results from the PointStream ACM TOMM study.

## Contents & Schema

Every artifact in [`manifest.json`](manifest.json) is SHA-256 verified and linked directly to its committed receipt in [`docs/experiments/`](../docs/experiments/):

| Cohort | Clips | Bitrate Range | Metrics & Tasks |
|---|---:|---|---|
| **Prospective Tennis `Full-FG` & 3-Task VCM** | 12 RacketVision TEST matches (11 court-eligible + 1 cutaway, 2,880 frames) | 15.7–26.2 kbps warm | Body & Joint-FG DISTS, paired Wilcoxon/bootstrap CIs, Pose OKS, Player Mask IoU, Ball localization |
| **Prospective Tennis `+Ball` RD** | 12 RacketVision TEST matches (402 visible ball labels) | 15–100 kbps | Multi-resolution SVT-AV1 / DCVC-UF / PointStream BD-rate, direct readout vs. post-decode WASB |
| **Six-Backbone Client Swap** | Shanghai `match102` (48 frames, 96 player crops, frozen 15.48 kbps payload) | 15.48 kbps warm | Masked DISTS, LPIPS, PSNR, `self_flow`, `tLPIPS`, `YOLO26x-pose` OKS, exclusive Ada GPU / 1-CPU timing |
| **Real-Time 1-CPU `MLS K=3`** | Shanghai, Sydney, Halle (720 frames, 1,440 player observations) | 13.4–21.4 kbps warm | End-to-end 1-CPU FPS, $K{=}1$ vs. $K{=}3$ body & joint-FG DISTS, cold amortization |
| **Multi-Sport Transfer** | 24 RacketVision TEST clips (12 badminton + 12 table tennis) + 3 badminton singles `Full-FG` | 12.0–35.0 kbps | Ball/shuttlecock DISTS & PSNR, zero-shot badminton player DISTS/LPIPS/OKS |

## Research Use Cases

1. **Generative & perceptual VQA:** Paired outputs where pixel metrics (`PSNR`/`SSIM`) and perceptual metrics (`DISTS`/`LPIPS`) diverge systematically on identical frames.
2. **Ultra-low-bitrate VCM benchmarking:** Tiny far-court objects (70–100 px athletes, 5–10 px projectiles) across hard, clay, and grass courts.
3. **Client-side synthesis benchmarking:** Frozen semantic wire payloads (`poses + AVIF ref + cleaned AV1 base`) for apples-to-apples evaluation of pose-to-video diffusion models and real-time geometric warpers.
4. **Semantic ABR policy research:** Complete cold/warm rate–distortion–amortization tables across `Baseline`, `+Ball`, and `Full-FG`.
5. **Subjective QoE / MOS studies:** Rate-matched codec configurations ready for human-preference experiments.

## Quick Verification & Reproduction

```bash
# Verify every SHA-256 receipt in manifest.json
python3 dataset/reconstruct.py verify

# Print headline summary tables directly from verified receipts
python3 dataset/reconstruct.py summary

# Reproduce paper figures and metric summaries (no GPU or source video needed)
python3 dataset/reconstruct.py reproduce --out /tmp/pointstream-repro
```

## Licensing & Media Rights

- **Code, schemas, and numerical receipts:** MIT License.
- **Broadcast video frames:** Source clips originate from the public [RacketVision](https://github.com/RacketVision) TEST splits (MIT metadata/annotations; YouTube broadcast sources). No raw broadcast footage is redistributed in this repository; `manifest.json` indexes official clip IDs and salted SHA-256 selection provenance so eligible researchers can reproduce all bitstreams locally.
