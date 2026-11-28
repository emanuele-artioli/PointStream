# Experiments: TOMM MimicMotion acceleration on Shanghai match102

The multi-backbone ablation is missing a lower-cost MimicMotion 1.1 operating point. On the frozen 48-frame two-player match102 payload, fewer denoising steps may beat Moore-AnimateAnyone's 100.1 s while retaining the 25-step model's temporal consistency and pose fidelity. Reduced steps may instead degrade either metric, and the low-resolution far-player render may trade local detail for speed. [25-step baseline](tomm-backbone-mimicmotion-20261128.md)

### Pre-run decision rule

- Each configuration uses the same zero-shot weights, seeds, conditioning, guidance, output size and timing boundaries as the baseline. The payload SHA-256 is `3ebc2e455509db026919f17c17d2bfce3eba899fd29a0888c47440b576a219af`. Internal sizes below are width × height. All outputs are 512 × 784.
- The exclusive RTX 6000 Ada smoke renders the first 16 frames for both players twice at every point. Require all six seeded pairs to differ by at most one uint8 level, all outputs to have at least 15 distinct frames, exact shape and finite positive render time, peak allocation at most 32,000 MiB, and fleet-confirmed uncontaminated timing. An unsuccessful smoke stops the campaign before full generation.
- Run all three points at 48 frames on the same exclusive claim. Stop on external contention. Require the fleet's full execution receipt to confirm `timing_contaminated == false`, and verify all six generated player sequences before scoring. Pair the points through the existing CPU scorer and its frozen source, masks, base decode and judges. Require finite metrics and the baseline's scoring denominators.
- A point succeeds only if its summed synchronized two-player render time is below 100.1 s and its tLPIPS and mean YOLO26x-pose OKS match or improve on the 25-step baseline at the reported precision. The thresholds are tLPIPS ≤ 0.0442 at four decimals and OKS ≥ 0.863 at three decimals. Report DISTS and the unrounded metric changes as well. Select the fastest qualifying point. If all miss, report all three and the criterion each missed.

| Point | Steps | Near | Far |
|---|---:|---:|---:|
| `mm_s15` | 15 | 512 × 768 | 512 × 768 |
| `mm_s12` | 12 | 512 × 768 | 512 × 768 |
| `mm_s12_asym` | 12 | 512 × 768 | 384 × 576 |

The prior 159.48 s render implies 95.7 s at 15 steps and 76.6 s at 12 steps if the entire workload scales with step count. These are optimistic planning estimates because the render also includes fixed costs. The measured sweep resolves whether those costs leave enough margin.

The generation campaign reserves at most 1,500 GPU seconds (0.417 GPU-hours) including its 540 s smoke, 750 s full stage, and validation and staging overhead. The remaining 300 GPU seconds are unallocated. CPU scoring has a separate 1,500 s budget and takes no GPU claim. There are no automatic retries or additional points.

### Execution ledger

Generation job `20261128T122006Z-965e9802` was submitted with source commit `51e8cf4a5420475e2a02ab3720c0d4bec8d667bc`, no worktree changes, and spec SHA-256 `00a1103fb92f5f747f860b1796806cfbf12e144297edf0ecdac66fc970e924e6`. The deadline is 12:55 UTC on November 28. The fleet job directory is `/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T122006Z-965e9802/`.

The first smoke ended with native exit code `-11` after publishing both 15-step player crops and the 12-step near crop. The fleet reported no contention and blocked full generation. Charge 182 GPU seconds from supervisor start to the terminal update, including setup and salvage. The partial archive remains under that job's smoke directory and is excluded from scoring.

Recovery attempt: launch each sweep point in its own fresh Python and CUDA process to avoid native state accumulation across points. Each child reloads the same checkpoints from the same single extraction within its stage, with native traceback and per-render logging enabled. The protocol and thresholds are identical. The retry has a fresh 1,500 s fleet cap, bringing the cumulative maximum to 1,682 GPU seconds (0.467 GPU-hours). No further GPU attempt is budgeted.

Recovery generation job `20261128T122759Z-7d07e9dd` was submitted with source commit `2b1787f9152d27e5f81e474e96029cea3698c6bd`, no worktree changes, and spec SHA-256 `2d87cea56c00d154d32a4e2fbc8ff67fea93ee8c7544f2a29475c5af350f1768`. Its deadline is 13:00 UTC on November 28, and its results are under `/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T122759Z-7d07e9dd/`. Both compatible hosts were occupied at the pre-submission probe. Fleet admission waits for a free exclusive claim.

The recovery completed on `gpu6`, NVIDIA RTX 6000 Ada Generation, UUID `GPU-dbbb295f-6156-1133-8658-841f3f5b17d0`. All six smoke comparisons had maximum uint8 pixel difference zero. Both execution receipts confirmed exclusive placement and `timing_contaminated == false`. Full peak CUDA allocation was 7,401 MiB. Supervisor runtime was 604.2 s. Total accounted spend including the first attempt was 786.2 GPU seconds (0.2184 GPU-hours).

The verified full `published.tar` SHA-256 is `9aefe28814702a38e12347709dd3694172e30d8b4a5de9b5dbaa79a4ae355057`. The generation dispatch records source snapshot SHA-256 `28fecfe587354f87617063ab292a5bea75d0be1f8832e4e976af727f578e8e1c` with an empty selected patch. [Generation spec and frozen model/environment hashes](tomm-mimicmotion-accel-20261128-gen-spec.json)

Paired CPU scoring job `20261128T191038Z-7171429b` uses source commit `2b1787f9152d27e5f81e474e96029cea3698c6bd` and spec SHA-256 `c6321f220666690933074a5713d61b2871c7eac9c227e4865a5d89c6c96d718f`. Its budget is 1500 CPU seconds, with deadline `2026-11-28T19:45:23Z` and result `/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T191038Z-7171429b/full/tomm-multi-backbone-scores.json`. [Scoring spec and frozen source, mask and judge hashes](tomm-mimicmotion-accel-20261128-score-spec.json)

### Verified results

The CPU job completed on `gpu6` with no GPU allocation and used FFmpeg `/opt/local/bin/ffmpeg` at `n7.1.1-56-gc2184b65d2` for decoding the frozen scoring inputs. The full scores match the frozen generation archive, frame and role identities, source mask digest, and the baseline's denominators (96 DISTS, 94 flow, 22 tLPIPS, 24 YOLO26x-pose samples per point). The scorer used `--expected-backbones mm_s15,mm_s12,mm_s12_asym`. The byte-identical [score receipt](tomm-mimicmotion-accel-20261128-scores.json) has SHA-256 `e8fe42f5b21003debf5e49477bc0dac415c32acaf92266dbcc133d99f5ece518`.

| Point | DISTS ↓ | LPIPS ↓ | PSNR dB ↑ | Source flow error ↓ | Self flow error ↓ | tLPIPS ↓ | Pose recall ↑ | OKS ↑ | Render time (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25-step baseline | 0.3350 | 0.3391 | 12.85 | 23.86 | 14.71 | 0.0442 | 91.7% | 0.863 | 159.48 |
| `mm_s15` | 0.3385 | 0.3386 | 12.99 | 23.10 | 13.77 | 0.0433 | 91.7% | 0.860 | 102.78 |
| `mm_s12` | 0.3410 | 0.3390 | 13.05 | 22.82 | 13.36 | 0.0427 | 95.8% | 0.885 | 85.50 |
| `mm_s12_asym` | 0.3677 | 0.3654 | 12.26 | 24.07 | 14.30 | 0.0431 | 95.8% | 0.882 | 65.54 |

The timings sum the two synchronized renders. Both 12-step points pass the prespecified speed and quality rule. `mm_s12_asym` is the fastest, 34.56 s ahead of Moore-AnimateAnyone and 2.43× faster than 25-step MimicMotion. Its tLPIPS changed by -0.00107431 and OKS by +0.01919659; its DISTS increased by 0.03275338. Symmetric `mm_s12` changed tLPIPS by -0.00147262 and OKS by +0.02226552; its DISTS increased by 0.00607117. The 15-step point missed the runtime and OKS thresholds, with tLPIPS changing by -0.00091441 and OKS by -0.00309999. The comparison covers this Shanghai excerpt.
