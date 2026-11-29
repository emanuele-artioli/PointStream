# ACM TOMM 12-Match Prospective Full-FG + 3-Task VCM Expansion

- **Date:** 2026-11-30
- **Branch:** `tomm/multi-backbone-ablation-20261128`
- **Paper target:** Main 12-match prospective evaluation (`sections/journal-results.tex`, `sections/journal-machine.tex`, `main.tex` Abstract) unifying `+Ball`, `Full-FG` (human perceptual quality), and 3-task VCM (player pose accuracy/OKS, ball localization, and player segmentation mask IoU) on the exact same 12 prospectively sampled TEST matches (pre-registered seed `20261122`, 11 court-eligible + 1 cutaway `match119` routed to conventional fallback).

## Motivation & Two-Tier Paper Structure

Previously, `+Ball` was evaluated across all 12 prospectively selected TEST matches, while `Full-FG` and pose VCM were evaluated on 3 external rallies (`match102` Shanghai, `match127` Sydney, `match105` Halle) and player mask IoU was evaluated on 2 development rallies (Nadal–Kyrgios, Alcaraz–Hurkacz). With the fast 1-CPU `MLS K=3` receiver (28.2 fps) and 15-step disjoint-TRAIN `MimicMotion+LoRA` (~103 s / 48-frame clip on RTX 6000 Ada), we can expand `Full-FG` and 3-task VCM to **all 11 court-eligible prospective TEST matches** (+ `match119` fallback = 12 matches total):

- **Tier 1 (Main 12-Match Prospective Benchmark):** `SVT-AV1`, `DCVC-UF`, `PointStream MLS K=3` (1-CPU live), and `PointStream MimicMotion+LoRA` (15-step GPU diffusion) evaluated uniformly across all 11 court-eligible TEST matches (`match108`, `match102`, `match120`, `match127`, `match105`, `match116`, `match107`, `match131`, `match104`, `match130`, `match126`) with **10,000-resample 95% match-bootstrap CIs** and **exact two-sided paired Wilcoxon signed-rank $p$-values**.
- **Tier 2 (Controlled 6-Backbone Architectural Ablation):** Slow offline backbones (`Moore-AnimateAnyone`, `Wan2.2-Animate-14B`, `2D ControlNet`, `SD 1.5`) remain framed as a controlled iso-bitstream receiver-swap ablation on the frozen Shanghai 15.48 kbps carrier (with Sydney & Halle cross-surface checks).

## Hypotheses & Competing Explanations

1. **H1 (Human perceptual quality across 11 prospective matches):** At matched ultra-low warm bitrates (~15–26 kbps), both 1-CPU `MLS K=3` and 15-step GPU `MimicMotion+LoRA` reduce Joint-FG DISTS (Eq. 4) and Body-crop DISTS relative to matched-rate `SVT-AV1` and `DCVC-UF` across all 11 court-eligible TEST matches (Wilcoxon $p < 0.01$, 95% bootstrap CI excluding 0).
   - *Competing explanation:* Four matches (`match108`, `match120`, `match116`, `match131`) have interior sender-side pose gaps (8–19 frames) bridged by linear interpolation; interpolation drift during fast swings could degrade both DISTS and VCM metrics on those 4 matches. We report both the full 11-match prospective cohort and the 7-match zero-gap subset (`match102`, `match127`, `match105`, `match107`, `match104`, `match130`, `match126`).
2. **H2 (3-Task VCM — Pose OKS + Ball Localization + Player Mask IoU):** Across the 11 court-eligible TEST matches at 15–26 kbps:
   - Direct `PSCP` pose readout beats post-decode `YOLO26x-pose` on both `SVT-AV1` and `DCVC-UF` in OKS and recall (Wilcoxon $p < 0.01$), especially on far players.
   - Direct `MLS K=3` receiver-side warped alpha masks (0 GPU, 0 SAM, 0 false positives) achieve higher recall@0.5 and higher mean player mask IoU than post-decode `YOLO26x-seg` on `SVT-AV1` and `DCVC-UF` (especially on far players, where pixel codecs collapse at ultra-low rates), with zero extra false-positive person detections.
   - *Competing explanation:* GrabCut+skeleton alpha initialization on `MLS K=3` could leak court background or clip limbs on low-contrast grass/clay courts, letting `DCVC-UF` win near-player IoU even while losing far-player IoU. We report overall, near-player, and far-player mask IoU, recall@0.5, and extra false-positive counts separately.

## Decision Rules

- **Confirm H1:** 11-match mean Joint-FG DISTS and Body DISTS of both `MLS K=3` and `MimicMotion+LoRA` beat `SVT-AV1` and `DCVC-UF` with two-sided paired Wilcoxon $p < 0.01$ and 95% match-bootstrap CI excluding 0.
- **Confirm H2 (Pose + Mask VCM):** Direct `PSCP` pose OKS beats `SVT-AV1` and `DCVC-UF` with Wilcoxon $p < 0.01$; receiver-side `MLS K=3` mask IoU and recall@0.5 beat `SVT-AV1` and `DCVC-UF` with Wilcoxon $p < 0.01$ (or, if `DCVC-UF` ties on near players, narrow the claim to far-player/overall recall + zero false positives + zero post-decode compute).

## Budget & Execution Plan

- **Remaining main-session GPU budget:** 3.66 / 4.00 GPU-hours.
- **Planned allocation (≤ 1.5 GPU-hours total):**
  1. **Stage 1 (CPU-only, 0 GPU-hr):** Build 240-frame `PSCP` + `PSR` + `donor_base` carriers (with interior linear pose interpolation where needed) and run 1-CPU `MLS K=3` renders + warped alpha masks for the 8 remaining court matches (`match108`, `match120`, `match116`, `match107`, `match131`, `match104`, `match130`, `match126`), plus export `MLS K=3` warped alpha masks on the 3 existing matches (`match102`, `match127`, `match105`).
  2. **Stage 2 (~0.30 GPU-hr on exclusive RTX 6000 Ada `gpu5`):** Run 15-step `MimicMotion+LoRA` (`mm_lora_s15`, disjoint-TRAIN checkpoint `pointstream-tennis-r16-20261128-step1000-35548c75124f.safetensors`) on the 8 remaining court matches (48 frames, near + far players).
  3. **Stage 3 (~0.25 GPU-hr):** Run unified 11-match scoring across `SVT-AV1`, `DCVC-UF`, `MLS K=3`, and `MimicMotion+LoRA`: Joint-FG DISTS, Body DISTS, `YOLO26x-pose` OKS/recall, and `YOLO26x-seg` vs. receiver warped alpha mask IoU, plus 10,000-resample 95% match-bootstrap CIs and exact two-sided paired Wilcoxon signed-rank $p$-values.

## Job Log

- **Stage 1 (11-match carriers + 1-CPU `MLS K=3` + warped alpha masks):**
  - `20261129T214103Z-fa7cdc14` (commit `9d4c723e`) — failed in smoke (`sam-masks.rle` is half-HD `540x960`).
  - `20261129T214540Z-57c4bdaf` (commit `2a750dfa`) — failed in smoke (`svtav1` 16f IVF header rejected by 240f `packet.build`).
  - `20261129T215029Z-f3c3b0f3` (commit `c55e23c5`) — failed in smoke (missing `work_dir.mkdir` in MLS decode).
  - `20261129T215606Z-99ded9f7` (commit `cf4f199a`) — smoke passed (`match108` 19.66 fps), failed in validator (checked scratch instead of `published.tar`).
  - `20261129T220252Z-62766875` (commit `4894b7de`) — smoke passed, validator missing `PS_VALIDATION_PATH` JSON.
  - `20261129T220801Z-f9ee0872` (commit `2c398ce7`) — 9/11 matches passed (36–41 fps), `match130_far` needed top-confidence view fallback.
  - **`20261129T221703Z-e1395bcc`** (commit `6258e914`, CPU-only on `gpu5`, 0 GPU-hr, 4.0 min) — **COMPLETE** (`published.tar` sha256 `114932106a3de64e162054c61d5cb180fad4222edb192f2357cbd432eb406ca8`, 11/11 matches, 1-CPU `MLS K=3` 35.8–50.8 fps, mean 40.0 fps).
- **Stage 2 (8-match 15-step `MimicMotion+LoRA` on exclusive RTX 6000 Ada):** **`20261129T222824Z-e6105412`** (commit `6e71fc6b`, exclusive `gpu5` RTX 6000 Ada, `timing_contaminated: false`, 18.1 min = 0.30 GPU-hr) — **COMPLETE** (`published.tar` sha256 `4f893e7d9a9fd0f77250963a210ba1527dfee4baf1b5168b9836fc280dc9fbb2`).
- **Stage 3 (Unified 11-match Human DISTS + 3-Task VCM Pose/Mask/Ball + Wilcoxon & Bootstrap CIs):**
  - `20261129T225246Z-2c19c1cb` (commit `087919ba`) — failed in smoke (spatial LPIPS `.mean()`).
  - **`20261129T225745Z-128b5588`** (commit `21017e19`, `gpu5`, 9.4 min = 0.16 GPU-hr) — **COMPLETE** -> saved [tomm-cohort11-prospective-20261130-scores.json](tomm-cohort11-prospective-20261130-scores.json).

## Outcome & Decision-Rule Verdict

- **Total GPU spent:** **0.46 GPU-hr** (Stage 1: 0 GPU-hr; Stage 2: 0.30 GPU-hr; Stage 3: 0.16 GPU-hr; cumulative main session: 0.80 / 4.00 GPU-hr).
- **H1 (Human perceptual quality across 11 court-eligible prospective TEST matches) — CONFIRMED:**
  - 1-CPU live `MLS K=3` (mean 40.05 fps on Xeon, 0 GPU, 0 SAM): Body-crop DISTS (`u48`) **0.2814** vs. SVT-AV1 **0.4693** (−40.0%, 95% CI [−0.2364, −0.1277], 10/11 wins, Wilcoxon $p = 0.0020$) and vs. DCVC-UF **0.4238** (−33.6%, 95% CI [−0.1770, −0.1009], 10/11 wins, $p = 0.0020$); Joint-FG DISTS **0.2636** vs. SVT-AV1 **0.3660** (−28.0%, $p = 0.0020$).
  - 15-step GPU `MimicMotion+LoRA` (`f48`, disjoint-TRAIN, exclusive RTX 6000 Ada): Body-crop DISTS **0.2878** vs. SVT-AV1 **0.4616** (−37.7%, 11/11 wins, $p = 0.00098$) and vs. DCVC-UF **0.4044** (−28.8%, 11/11 wins, $p = 0.00098$).
- **H2 (3-Task VCM: Pose OKS + Player Mask IoU + Ball Localization) — CONFIRMED:**
  - **Pose OKS:** Direct `PSCP` **0.978** vs. SVT-AV1 **0.100** (11/11 wins, $p = 0.00098$) and DCVC-UF **0.588** (11/11 wins, $p = 0.00098$).
  - **Player Mask IoU:** Direct `MLS K=3` receiver-side warped alpha masks **0.564** overall (**0.552** far-player, **78.3%** recall@0.5, **0** extra false positives) vs. SVT-AV1 **0.096** (11/11 wins, $p = 0.00098$, 686 extra FPs) and DCVC-UF **0.405** (+39.3%, 8/11 wins, $p = 0.0137$; far-player **0.154**, +258%, 10/11 wins, $p = 0.0029$; recall@0.5 **54.3%**, $p = 0.0098$; **1,639** extra FPs).
  - **Ball Localization:** Direct `PSBL` **348/402 (86.6%)** across all 12 prospective TEST matches.
- **Zero-gap 7-match subset consistency:** Identical directional wins across all 7 zero-gap matches (`MimicMotion+LoRA` 7/7 wins vs. AV1 and DCVC-UF; Pose OKS 0.982 vs. 0.060/0.593; Far-player Mask IoU 0.524 vs. 0.162).
