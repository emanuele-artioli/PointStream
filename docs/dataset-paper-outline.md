# Corollary Dataset Paper Outline: PointStream-Bench (ACM MMSys Dataset Track)

## Working Title
**PointStream-Bench: A Multi-Codec, Multi-Backbone, and Dual Human–Machine Benchmark for Ultra-Low-Bitrate Sports Video**

## Target Venue
ACM Multimedia Systems Conference (MMSys) — **Dataset Track** (natural sister venue to ACM TOMM).

## Core Dataset Contribution
Existing video compression datasets focus either on high-bitrate pixel fidelity or single-paradigm codecs. `PointStream-Bench` is the first benchmark providing **rate-matched, multi-paradigm comparisons (10–200 kbps)** across conventional hybrid (`SVT-AV1`, `AV1 ROI`), neural pixel (`DCVC-UF`), and semantic object-centric coding (`PointStream` across 6 interchangeable client backbones: 3D video diffusion, 2D control, and real-time single-CPU geometric warping), paired with **dual human perceptual and 3-task VCM ground truth** across 36 prospectively selected RacketVision TEST clips (12 tennis, 12 badminton, 12 table tennis).

## Research Use Cases Enabled
1. **Perceptual & generative VQA:** Paired stimuli with systematic PSNR/SSIM vs. DISTS/LPIPS disagreement on identical sports frames, plus temporal stability (`tLPIPS`, `self_flow`, `source_flow`).
2. **Subjective QoE / MOS evaluation *(key addition for MMSys)*:** Running a crowdsourced/lab pairwise-preference or ACR-HR MOS study across SVT-AV1, DCVC-UF, 1-CPU `MLS K=3`, and GPU 3D diffusion at 15–25 kbps directly quantifies human preference where objective metrics diverge.
3. **Ultra-low-bitrate VCM benchmarking:** Tiny far-court objects (70–100 px athletes, 5–10 px projectiles) for pose (`OKS`), silhouette (`Mask IoU`), and projectile (`WASB`/direct) evaluation.
4. **Client-side synthesis benchmarking:** Standardized frozen semantic payloads (`17-joint poses + AVIF ref + cleaned AV1 base`) for benchmarking new pose-to-video models or real-time CPU warpers without rebuilding the encoder.
5. **Semantic ABR policy simulation:** Per-shot cold/warm byte ledgers, mode-eligibility labels, and cache amortization curves.

## Distribution & Rights Hygiene
- **Openly released (MIT / CC-BY on GitHub + Zenodo):** JSON receipts, extracted 17-joint pose streams, ball trajectories, court homographies, packet byte ledgers, subjective MOS scores, and deterministic scripts to regenerate bitstreams from user-fetched RacketVision clip IDs.
- **No raw YouTube broadcast frames redistributed**, keeping licensing strictly compliant with RacketVision's metadata-only MIT release.
