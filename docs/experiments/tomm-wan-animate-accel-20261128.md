# Experiments: Wan2.2-Animate-14B step-count ablation

### 2026-11-28

This adds a speed–quality comparison to the TOMM Synthesize multi-backbone
table and its quality–speed figure. The missing comparison is the same Wan
model at 10 and 8 Flow-DPM++ steps versus the
[20-step operating point](tomm-backbone-wan-animate-20261128.md). The result
determines whether a faster measured Wan point qualifies for the figure and
which point to use for this clip. Claims are scoped to this Shanghai rally.

## Frozen inputs and adapter audit

Use the exact 48-frame, two-player `match102` carrier `players.pscp`, SHA256
`3ebc2e455509db026919f17c17d2bfce3eba899fd29a0888c47440b576a219af`.
An independent SHA256 read on gpu6 matched it. Generation reuses the
baseline's staged Wan code, configs, tokenizers and weights with
`pointstream-jcv`. Preserve the baseline's crop resolution, pose maps, packet
seeds, black face conditioning, solver shift of 5, and guidance of 1. The
CPU scoreboard uses the baseline scoring entry point, environment, native
tools, source, support, base and judges.

The shared `Models/Wan/` inventory on gpu6 contained Wan2.1 I2V and Wan2.2
Animate weights, with no candidate distillation adapter. The official
[Wan-AI Animate file list](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/main)
did not expose a qualifying adapter. LightX2V's Apache-2.0
[4-step LoRA release](https://huggingface.co/lightx2v/Wan2.2-Distill-Loras/blob/570044187a5219776ef30a5c60c6f76428a3a10a/README.md)
targets separate I2V high- and low-noise experts. The upstream
[LightX2V Animate configuration](https://raw.githubusercontent.com/ModelTC/LightX2V/main/configs/wan22/wan_animate.json)
uses 20 steps. No candidate satisfied the Animate provenance, license and
key compatibility requirements, so the 4-step arm is excluded.

## Pre-run decision rule

- **Hypothesis.** Fewer denoising steps reduce per-player render time while
  preserving masked appearance, temporal stability and pose on this clip.
  The competing explanation is that shorter denoising trades away fidelity
  or fixed CLIP, VAE and transfer costs absorb the speedup. Forecasts of
  roughly 2× and 2.5× from step counts are upper-bound planning estimates
  under linear denoising cost with zero fixed overhead.
- **Smoke.** Render the first 16 near-player frames twice per point on one
  exclusive RTX 6000 Ada. Require seeded RGB max absolute difference ≤ 1,
  at least 15 distinct frames per point, positive finite times, native Flash
  SDPA calls for each point, SM 8.9, peak allocation < 44 GiB and a
  fleet execution receipt confirming uncontaminated timing. Promote only
  if the sum of both first-pass smoke times × 3 × 2 × 1.35 forecasts ≤ 900 s
  of full rendering. The successful baseline smoke and full stage establish
  model and hardware feasibility at a higher step count.
- **Full and score.** Run 10 and 8 steps over both 48-frame tracks in one
  generation campaign on the same exclusive Ada, then score both together
  on CPU. Require both roles, all 96 DISTS measurements per point, matching
  support hash and matching counts for temporal and pose scores, finite
  metrics, verified generation and score artifact hashes, and fleet
  `timing_contaminated == false`. Report total wall render seconds on the
  same boundary as the baseline, per-player quality, and all trade-offs.
- **Qualification.** Choose the faster valid point with ≥ 1.5× render speedup,
  DISTS increase ≤ 0.010, tLPIPS increase ≤ 0.005 and OKS drop ≤ 0.030 from
  the exact frozen 20-step receipt. These are prespecified practical
  tolerances for this comparison. If neither qualifies, retain 20 steps and
  report both outcomes.

## Budget and stop conditions

One exclusive job, one GPU, 1,800 s maximum campaign budget (0.50 GPU-hours)
within the 1.0 GPU-hour ceiling. Allow 600 s for smoke, 1,050 s for full and
60 s for the validator, with total wall budget also enforced by the fleet.
Stop on contention or smoke failure. CPU scoring is a separate fleet job.
No adapter or weight downloads, training, or schedule search.

## Execution ledger

| Stage | Job ID | State | Deadline (UTC) | Budget |
|---|---|---|---|---:|
| Exclusive Ada generation | `20261128T122109Z-a5eca826` | Failed on runtime forecast | 2026-11-28 13:10 | 1,800 s |
| Exclusive Ada generation retry | `20261128T123306Z-f4c4c25a` | Expired before GPU claim | 2026-11-28 13:16 | 2,160 s |
| Renewed Ada admission | `20261128T191113Z-5218a9ba` | Expired before GPU claim | 2026-11-28 20:30 | 2,160 s |
| Ada sweep after idle probe | `20261128T205638Z-c69546ef` | Complete and verified | 2026-11-28 22:10 | 2,160 s |
| Paired CPU scoring | `20261128T225607Z-b7888595` | Complete and verified | 2026-11-28T23:39:49Z | 2,300 s CPU only |

Generation snapshot commit `b80f1fa89e6ccc013686bd2d9c4691951106aebd`,
SHA256 `cdeb45699a877d20d6134982bbacd63a82a28c7c09a366f5806eb0eba0a59dc3`,
with no worktree patch. Fleet spec SHA256
`4e20f0d33b2afbe790559293ccdae8435c14e6ebb730df4e8d70a7a5de918fa7`.
Generation artifacts are under
`/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T122109Z-a5eca826/`.

## Attempt 1 and retry decision

The first attempt passed only the 16-frame quality and hardware checks. Both
points rendered 16 distinct frames with RGB max difference 0 and Flash SDPA
active. Peak allocation was 34,901 MiB, with exclusive, uncontaminated GPU
execution. First-pass times of 63.18 s and 54.76 s produced a 955.4 s
extrapolation, above the original 900 s cutoff. The fleet stopped before
the full run; this is no evidence of full-clip speed or quality.

Preserve the conservative extrapolation formula and the full score and
qualification rules. Retry once with a cutoff of 1,100 s and a full-stage
timeout of 1,300 s to accommodate the bounded forecast plus setup and
publication. Recheck the 16-frame gate on the retry. The first attempt
held the supervisor for 342.7 s (reserve 360 s). The retry is capped at
2,160 s total, including a 600 s smoke and 60 s validator. Combined
reserved GPU time is at most 2,520 s (0.70 GPU-hours), within the
original 1.0 GPU-hour ceiling. Both attempts use the same frozen inputs,
workload and candidate operating points.

Retry snapshot commit `f34ebbcca57772aa5381c4e60c33d7b868e9256b`,
SHA256 `451d18f1afa1ffaee14c314bc3a9aee95a12bf5de44037dda5ab722ef4b36b60`,
with no worktree patch. Fleet spec SHA256
`3324e89eea81b69cf86e38e712244a8cf98bc369c4f206b03d895b584d27278e`.
Retry artifacts are under
`/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T123306Z-f4c4c25a/`.

## Admission recovery

Fleet request `20261128T123306Z-f4c4c25a` expired before assignment, with
no host, supervisor, smoke gate or GPU time. Its fleet state reports
insufficient remaining time before the deadline. On resumption, both
eligible hosts responded and all four Ada devices were occupied. Submit
one new request for the unexecuted retry with a later deadline
(2026-11-28 20:30 UTC). The runtime limits, inputs, workload, validation
and cumulative reserved GPU budget stay as recorded for the retry.

Renewed request commit `c2c9768cb7dd3453845ab653ac1c86bfb39fac95`,
snapshot SHA256 `877fe1a2513f3c40c702e48b6c2033791d492f4ea7bd1e43a77c361d4e7404e6`,
with no worktree patch. Fleet spec SHA256
`2f2f59d3044aedc031c8feeec2a4c10f6eb382a92b8170f21b28986d34828fce`.
Result path
`/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T191113Z-5218a9ba/`.
CPU scoring remains conditional on the verified 48-frame generation archive.

## Hardware options after the second expiration

Request `20261128T191113Z-5218a9ba` expired before assignment. It added no
GPU time. On the next fleet probe, gpu6 had an idle RTX 6000 Ada with
48,645 MiB free. Retain the exclusive Ada spec and queue the same
unexecuted workload through 2026-11-28 22:10 UTC. The combined GPU cap
remains 2,520 s.

A shared Ada run would support separately labeled quality scores and
could not establish speedup. An exclusive RTX A6000 run would require a
new SM 8.6 model smoke and a 20-step control on the same device for a
timing comparison. On this probe all A6000 devices had active processes.

Request `20261128T205638Z-c69546ef` uses commit
`654a4b6d0424cafab5cc9e02960ed5b3b048a59a`, clean snapshot SHA256
`fe8ba80cc2bd6df97926113adc7f88d7fe9729b3ee6cf4606e3f181b552056bd`,
and fleet spec SHA256 `6a16d87bbe215c5f794a70100e8828f686729ba1cc0f7dd9af84d851591f50d4`.
Result path
`/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T205638Z-c69546ef/`.

## Verified generation

The sweep ran on gpu6 Ada index 1 (GPU UUID
`GPU-ef96fc4f-134e-4c01-290e-9a6c8bbef553`). The baseline used Ada
index 0 on the same host. The repeat smokes were pixel-identical,
and both fleet execution receipts recorded exclusive,
uncontaminated timing. Full peak CUDA memory was 37,382 MiB allocated
and 38,622 MiB reserved. The full run exercised 4,444 native Flash SDPA
calls. All four 48-frame player tracks, hashes, shapes, paired ticks and
boxes passed archive verification. The generation archive SHA256 is
`c1dc8f5b7086ad4f2724630b369d30f317b9e5ae3045d61aca43c3c9ed41d130`.

Render times were 268.546 s at 10 steps and 229.730 s at 8 steps.
The successful supervisor held the GPU for 965.6 s. Together with the
initial smoke attempt, observed supervisor time was 1,308.3 s
(0.3634 GPU-hours). Both expired requests ended before a claim.

## Paired CPU scoring

Request `20261128T225607Z-b7888595` uses commit
`47b54efad4c5925e6f8edcbe09fd0a62e13d95ae`, clean snapshot SHA256
`fec7cbfddd4adc139bf131b92dc3c66d19606ee40db990f20b408521bc7f9c64`,
and fleet spec SHA256 `7134837a8926e07e39d531a4e876fb9099ee0c347b271b361ded458ce26ddcd0`.
Result path
`/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T225607Z-b7888595/`.

The scoring job ran CPU-only on gpu5 in the baseline packed environment
and used `/opt/local/bin/ffmpeg` (`n7.1.1-56-gc2184b65d2`).
The published score archive matched SHA256
`01f643cf891ceb22a57a03dc739eefd1fdf2ba727995ab9af6f63104637723c7`.
The [verified scorer output](tomm-wan-animate-accel-20261128-scores.json)
matches the JSON inside the archive, SHA256
`e501e8ea60402f8d862fb6d03b88edc8eae59e2de8026dcf25ece920b91c00d0`.
The frozen source mask support hash and score counts match the baseline.
Each point has 96 DISTS, 94 flow, 22 tLPIPS and 24 pose measurements.

## Result and decision

| Flow-DPM++ steps | Masked DISTS ↓ | tLPIPS ↓ | OKS ↑ | Render (s) ↓ | Speedup vs 20 steps | Qualifies |
|---|---:|---:|---:|---:|---:|---|
| 20 | 0.32262 | 0.05799 | 0.77579 | 465.51 | 1.00× | Baseline |
| 10 | 0.31389 | 0.05584 | 0.73770 | 268.55 | 1.73× | No |
| 8 | 0.31258 | 0.05420 | 0.81693 | 229.73 | 2.03× | Yes |

Use 8 steps for this Shanghai operating point. Relative to 20 steps,
it improved pooled DISTS by 0.01004, tLPIPS by 0.00379 and OKS by 0.04114.
Near-player DISTS rose from 0.29602 to 0.29678 while far-player DISTS fell
from 0.34922 to 0.32838. The 10-step point exceeded the maximum allowed
OKS drop (0.03809 observed versus 0.030). Render times sum both player
renders on the baseline timing boundary. This comparison covers one
48-frame clip, and the Ada baseline and sweep used different physical
GPUs of the same model on the same host.
