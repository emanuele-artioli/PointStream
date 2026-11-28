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

Generation job `20261128T122006Z-965e9802` was submitted with source commit `51e8cf4a5420475e2a02ab3720c0d4bec8d667bc`, no worktree changes, and spec SHA-256 `00a1103fb92f5f747f860b1796806cfbf12e144297edf0ecdac66fc970e924e6`. The deadline is 12:55 UTC on November 28. The fleet job directory is `/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T122006Z-965e9802/`. Use its `full/staging.json`, `full/execution.json` and `full/multi_backbone_summary.json` to verify the archive and timing before CPU scoring.

The first smoke ended with native exit code `-11` after publishing both 15-step player crops and the 12-step near crop. The fleet reported no contention and blocked full generation. Charge 182 GPU seconds from supervisor start to the terminal update, including setup and salvage. The partial archive remains under that job's smoke directory and is excluded from scoring.

Recovery attempt: launch each sweep point in its own fresh Python and CUDA process to avoid native state accumulation across points. Each child reloads the same checkpoints from the same single extraction within its stage, with native traceback and per-render logging enabled. The protocol and thresholds are identical. The retry has a fresh 1,500 s fleet cap, bringing the cumulative maximum to 1,682 GPU seconds (0.467 GPU-hours). No further GPU attempt is budgeted.
