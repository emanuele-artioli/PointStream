# Experiments: TOMM MimicMotion LoRA on held-out Shanghai

### 2026-11-28 — Comparison and decision

Add two points to the TOMM multi-backbone speed, appearance and motion
comparison. The missing comparison is whether adapting the zero-shot,
25-step MimicMotion 1.1 model to other tennis broadcasts closes its appearance
gap on exactly the frozen Shanghai match102 payload, while retaining its
temporal and pose advantages.

- **Hypothesis**. A rank-16 adapter on the spatial and temporal UNet
  attention projections improves masked DISTS by at least 0.015 while
  retaining MimicMotion's temporal continuity and pose fidelity.
- **Competing explanation**. The appearance gap may come from the limited
  body-only COCO-17 pose, the paid appearance reference, or model scale.
  Adapting on a few matches may fit their appearance without transferring to
  Shanghai. Reducing denoising steps can erode either pose or appearance.
- **Success**. Either the 25-step `mm_lora_s25` or the 15-step
  `mm_lora_s15` has masked DISTS ≤ 0.3200, tLPIPS ≤ 0.050 and YOLO26x-pose
  mean OKS ≥ 0.85. Report whether either meets or beats Moore-AnimateAnyone
  on masked DISTS (0.3041) and elapsed generation (100.11 s), separately
  and jointly. The 15-step point targets < 100 s. Neither point is used
  to choose the checkpoint.

An oracle for appearance is source crop reconstruction under a frozen mask.
It bounds attainable distortion under exact source pixels and leaves the paid
conditioning question open. The frozen scoring run has an existing identical
source-patch DISTS check of 1.19e-7. This checks the appearance metric floor.
There is no valid general upper bound on temporal smoothness across different
images. In the frozen paid-reference pipeline, the zero-shot MimicMotion
measurement already clears both the temporal and OKS requirements at 25 steps.

[Zero-shot MimicMotion record](tomm-backbone-mimicmotion-20261128.md) · [Moore-AnimateAnyone record](tomm-multi-backbone-20261128.md)

## Training inputs and isolation

The Moore-AnimateAnyone common tennis base used a rank-64 LoRA on the
K4b.1 windows of five physical matches, excluding the eight K6 windows.
Its original recipe also evaluates a match-specific adapter on top of that
base. Audit the crop archive and the cited fit independently of that
comparator's exposure. [K6b step 5](k6b-players.md)

The official RacketVision release contains 350 TRAIN, 38 validation and
43 TEST clips. Its split pairs identify the installed match and rally.
The historical crop archives already contain the RGB and pose pairs.
Use Alcaraz–Hurkacz at the 2025 Rotterdam semifinal for optimizer updates
and Medvedev–Struff at Dubai 2025 for held-out development. The archived
scoreboards, court branding and ATP records confirm these source events.
RacketVision TRAIN was inspected as a candidate source. The archive uses
only the historical crops listed below.
[Official split format](https://huggingface.co/datasets/linfeng302/RacketVision/blob/main/README.md) · [Rotterdam match](https://www.atptour.com/en/scores/stats-centre/live/2025/407/ms002) · [Dubai match](https://www.atptour.com/en/news/medvedev-struff-dubai-2025-tuesday)

The audit checked all 43 official TEST videos, including match102
(Shanghai), match127 (Sydney), match105 (Halle), match107 (Miami),
match104 (Marseille), match130 (Queen's Club) and match126 (Lyon).
Thirty-nine scoreboards excluded both source matches by player pairing.
Four TEST clips with no readable scoreboard show different courts at
Cincinnati (match1 and match13), Turin (match118) and Miami (match129).
These venues exclude both admitted source events. The builder requires
all 43 exclusions and source hashes, accepts only the two pinned K6b
archives and the clip whitelist, and rejects shared RGB sequence hashes
across splits. The official TEST split SHA256 is
`120612c7d0b46e2fc94f6d33535d7be5c86339aec5573585c4b2c8b1d7678781`.
Shanghai pixels, poses and metrics are excluded from training and selection.
[TEST source audit](tomm-mimicmotion-lora-20261128-test-audit.json)

| Split | Source clip | 16-frame player sequences | Native cadence |
|---|---|---:|---:|
| Train | Alcaraz–Hurkacz `002` | 30 | 25 fps |
| Train | Alcaraz–Hurkacz `006` | 30 | 25 fps |
| Train | Alcaraz–Hurkacz `011` | 30 | 25 fps |
| Dev | Medvedev–Struff `006` | 25 | 50 fps |
| Dev | Medvedev–Struff `008` | 28 | 50 fps |

The original video SHA256 values from the K6b staging specifications
were also checked programmatically against all 43 TEST file hashes.
The intersection is empty. A readback rehashed the five source files
and verified each exact clip's scoreboard and venue. The five-frame
contact sheet SHA256 is
`1fbc0a2e48b591e265c54c7fa822ab470b3e0b77d3e384df7f6b036822dde4da`.

- Alcaraz–Hurkacz 002 `48a06aae54b5c265e3113ff2d2f7e1f9244a4c41f1f1e6e81160412e676047ae`
- Alcaraz–Hurkacz 006 `09c47e0966a2b99a69bf93a91d2cdad1b62e45d7b8f5d27d12ffccbaff24d828`
- Alcaraz–Hurkacz 011 `2b8234f204616d16c447f702bc59f8a63ac6e12f8d784dec521528edbcbe542a`
- Medvedev–Struff 006 `174cfe9e3309ef2ed2c12138edd2b3947b46093b93a34794c4b80a8278f92629`
- Medvedev–Struff 008 `5942ddf13cfcc74d2f4d24e6d29ade98e0334eab7ba3b0de765562382cbc44b5`

The archive contains 90 training sequences and 53 development sequences
across ten player tracks. Each sequence pairs consecutive 512×768 uint8
RGB crops with `k6b.pose_map` COCO-17 rasters in MimicMotion RGB order.
The first crop supplies the image reference. The builder preserved native
ticks, skipped discontinuous windows and matched Track B's pose resize
and channel reversal. The manifest binds each sequence to its source
job, archive, member hash and native tick range. The optimizer sees one
broadcast. Checkpoint selection uses the fixed dev probe
`records/dev/000090.npz` from Dubai clip `006`, ticks 0–15. Its SHA256 is
`e69fc1a635ce4d72895220fd322ef73d4f512424caee10c54ddd00cbee2cb593`.

The archive was built on host-local scratch and read back after publication
at `/home/itec/emanuele/Datasets/pointstream-data/tennis/tomm-mimicmotion-lora-20261128/tennis-pairs.tar`.
It is 446,781,440 bytes. The archive SHA256 is
`6ab92ba26d6ced0ffb6f020e6e4ad1b7eaa1eb28c6e931fb42516b287e609060`.
The enclosed manifest SHA256 is
`f4f82f70331b2e845d3d160514f17ccc89ef6fa3ed536d979e32fe046e67d239`.

## Runtime and budget

Use the existing packaged `pointstream-jcv` environment (archive SHA256
`bf738ce596552875e81d067de933ba1ae610c970dba915570efdb2784add8a7e`),
with torch 2.7.0+cu128, diffusers 0.30.3 and PEFT 0.18.0. These distribution
versions were read from the already-staged environment on gpu6.
Use the frozen MimicMotion 1.1/SVD-XT archive, SHA256
`74a9c8b72bee21ec2d355eabbefb64d858e104c213167d241b93188c7adaaba4`.
Keep PoseNet, VAE, CLIP and original UNet weights frozen. Train only the
attention adapter using the shipped Euler scheduler's continuous EDM
v-prediction convention and zero reference noise augmentation. The backward
pass uses standard GEGLU because MimicMotion's in-place inference patch writes
through a split view. Evaluation merges the trained LoRA into the attention
weights before timing.

| Stage | Ceiling | Promotion check |
|---|---:|---|
| Exclusive Ada correctness smoke | 10 GPU-min | 10 finite, stable or decreasing steps, positive LoRA gradients, peak < 36 GiB, verified save/reload and repeated seeded 4-frame outputs within one pixel level |
| Throughput pilot and checkpointed training | 120 GPU-min total | Smoke and pilot must project 1,000 steps within this cap. Stop or revise the configuration if the projection fails. Save each 500-step checkpoint. Choose the smallest fixed dev loss among eligible checkpoints after 1,000–1,500 steps |
| Exclusive Ada frozen generation | Approximately 10 GPU-min | Both 48-frame roles at both points, exact carrier identity, uncontaminated timing |
| Frozen CPU scoring | Approximately 5 min | Existing scorer, expected four role/operating-point combinations and finite metric receipts |

Campaign GPU ceiling is 3.0 GPU-hours including failed and repeated attempts.
Each fleet stage is at most 45 min. A 500-step interval may span multiple
stages if the pilot requires smaller restartable work units. Training plus
pilot must remain within 2.0 GPU-hours. The final selected adapter is published
under `/home/itec/emanuele/Models/MimicMotion/` with a SHA256.

Generation and scoring use `players.pscp` SHA256
`3ebc2e455509db026919f17c17d2bfce3eba899fd29a0888c47440b576a219af`,
the exact existing `source.mkv` and SAM 3.1 masks, cleaned SVT-AV1 base,
vgg16, alexnet and yolo26x-pose.pt, and 674.4666 s DDIM-30 anchor.
Use the same source masks, scores and denominators as the Track B receipt.
[Generation inputs](tomm-backbone-mimicmotion-20261128-gen-spec.json) · [Scoring inputs](tomm-backbone-mimicmotion-20261128-score-spec.json)

## Execution ledger

| Campaign | Job ID | Frozen revision | Status | Declared GPU ceiling |
|---|---|---|---|---:|
| Ten-step correctness and 32-step timing pilot | `20261128T123159Z-d2ef9d23` | `f2eb088b41d265432bf1baaeb3203b35a4605ab6` | Expired before admission (0 GPU-hours) | 1,420 s |
| Resumed correctness and timing pilot | `20261128T191038Z-0caa469d` | `f2eb088b41d265432bf1baaeb3203b35a4605ab6` | Expired before admission (0 GPU-hours) | 1,420 s |
| Correctness and timing pilot after idle GPU observed | `20261128T205008Z-37125918` | `3def90f9b40eefeefd6e398f64678594fdcd5b89` | Failed before optimizer ran | 1,420 s |
| Pilot with full source snapshot | `20261128T205239Z-9a5e317b` | `3def90f9b40eefeefd6e398f64678594fdcd5b89` | Completed 10 steps, replay gate failed | 1,420 s |
| Repaired production replay and pilot, shared Ada | `20261128T205850Z-e4510da6` | `1f427b923fb23c1a64cc46612d84bd0fc6ea448d` | Passed and published step 32 | 1,420 s |
| Shared training through step 250 | `20261128T225536Z-1590c97a` | `b4da25d24ea295d15e39577bb7cd1b01e73e111f` | Expired before admission (0 GPU-hours) | 2,200 s |
| Exclusive Ada training through step 500 | `20261129T054615Z-b6bba0d1` | `82acd7f563afd1369a3dec0eb96ce51ac0a2d0fe` | Completed and published step 500 | 2,350 s |
| Exclusive Ada training through step 1,000 | `20261129T072313Z-e977d480` | `16a96dd6` | Completed and published step 1,000 | 2,350 s |
| Exclusive frozen Shanghai renders, both step counts | `20261129T075016Z-73b115ec` | `a3ff0037` | Completed, exclusive and uncontaminated | 1,000 s |
| CPU scoring of both frozen points | `20261129T080114Z-a3de2242` | `7dd5d01f` | Completed and receipt verified | 0 GPU-s |

Pilot specification SHA256
`c434ad0d58453f72ed81acc492643270baa97e98914b5e24a05a9d9035e38ade`,
code archive SHA256
`104aaf9697a4a6bb7e7314632ed076ea476f26f14788b1bfcc27471fc2b00ae8`.
The fleet stages and receipts are under
`jobs/fleet/inbox/20261128T123159Z-d2ef9d23/` at the external fleet data
root. Admission is for gpu5 or gpu6. The original request expired without a host, GPU or gate.
On 2026-11-29 AEST both hosts were reachable and all four Ada devices were
occupied. The resumed campaign keeps the same model, archive, stage lengths,
and gates with a fresh 45-minute campaign deadline. The overall limit remains
3.0 GPU-hours.

[Pilot specification](tomm-mimicmotion-lora-20261128-pilot-spec.json)

[Resumed pilot specification](tomm-mimicmotion-lora-20261128-pilot-retry-spec.json)

The resumed request was published with spec SHA256
`a63053eb5a46482d8330e43a84653336f05e88d0ac2c1fb466bd0120819fed4f`,
the same source archive and deadline `2026-11-28T19:55:25Z`.
Its receipts will be under `jobs/fleet/inbox/20261128T191038Z-0caa469d/`.
Inspect this request before any later dispatch. Promote only after the smoke
passes and the 32-step timing pilot supports 1,000 steps within the training budget.

### 2026-11-29 — GPU allocation

Use a qualified shared GPU for optimization if its full memory reservation
fits. Shared runs can contribute checkpoints and quality evidence. Treat
their optimizer step times only as an operational budget check. The first
GPU-class qualification uses an exclusive claim. Keep the frozen Shanghai
inference timings on exclusive RTX 6000 Ada and require the fleet timing
receipt to be uncontaminated for the Moore-AnimateAnyone speed comparison.

The renewed request expired without admission or GPU spend. The next fleet
probe found an idle RTX 6000 Ada on gpu6, so the next request uses the
original two-host exclusive Ada pool with the same frozen workload.
[29 November pilot specification](tomm-mimicmotion-lora-20261128-pilot-nov29-spec.json)

The submitted job is `20261128T205008Z-37125918`, with deadline
`2026-11-28T21:35:04Z`. Spec SHA256
`8a95627439b4a28dfe45eb45b36a3ef8073a9293e1f10a8a799fbf47ffe32396`.
The selected source tree SHA256
`9da3b1b89fe4e28a122cba1aeec7e0f05a5d91f4724d8da1344d21a6cd0804a1`
matches the two expired requests. Receipts are under
`jobs/fleet/inbox/20261128T205008Z-37125918/`.

The first admitted smoke ran on gpu6, RTX 6000 Ada UUID
`GPU-ef96fc4f-134e-4c01-290e-9a6c8bbef553`. The command exited after
3.869 s because the restricted source snapshot omitted `tools.datasets`,
a transitive import. The supervisor held the GPU for 20.31 s (0.00564
GPU-hours). Use a full tracked checkout snapshot for the repair.
[Full-source pilot specification](tomm-mimicmotion-lora-20261128-pilot-full-source-spec.json)

The repair request is `20261128T205239Z-9a5e317b`, with deadline
`2026-11-28T21:37:35Z`. Spec SHA256
`004bbfa5d338c52001fa4fdfb3e2d92c59a613a78b46bb047e8652547e7df65b`.
The full source archive SHA256 is
`5ac85c8d3f47011b119f8e1336f6217fe6d1ca838318bfcdea025a47dd57e97f`.
Receipts are under `jobs/fleet/inbox/20261128T205239Z-9a5e317b/`.

The full-source smoke completed ten Ada optimizer steps with finite losses
and nonzero adapter gradients. Fixed Dubai loss fell from 0.43568 to 0.41127,
peak reserved GPU memory was 35.10 GiB, and median/p95 step time was
2.13/2.22 s. The 4-frame pixel replay differed by 78 levels. The smoke did
not pass and its checkpoint is excluded. The supervisor held the GPU for
80.77 s. Total GPU allocation through this failure was 101.07 s
(0.02808 GPU-hours).

The next smoke checks checkpoint tensors bitwise before and after zeroing
and restoring the adapter in FP32. It then renders twice through a freshly
loaded production FP16 pipeline with the checkpoint merged into the UNet.
The previous replay reused frozen weights rounded through BF16, so it
did not exercise the production inference path. The one-level pixel
threshold and training configuration stay fixed. The first ten-step
p95 suggests sufficient training throughput, subject to the repaired
smoke and the longer 32-step pilot.
[Replay repair specification](tomm-mimicmotion-lora-20261128-pilot-replay-spec.json)

The post-smoke probe showed 42,687 MiB free on a shared Ada, while the
other Ada on gpu6 had a PointStream claim. The corrected pilot therefore
uses shared Ada admission with the same 36 GiB allocator cap and a 4 GiB
fleet margin (40,960 MiB required). Only the evidence about the optimizer,
checkpoint and repeatability carries forward. Hardware and scheduling are
recorded, and the 48-frame Shanghai timing comparison remains exclusive.

The shared pilot is `20261128T205850Z-e4510da6` (deadline
`2026-11-28T21:43:46Z`). Spec SHA256
`c21043459c32a761a338b00dfa4014678497527168355c40e08b50c8780f1d81`,
source archive SHA256
`82122882897b5d0d91f558d61878626180a69116164675bfaf870fe515f13e38`.
Receipts are under `jobs/fleet/inbox/20261128T205850Z-e4510da6/`.

### 2026-11-29 — Shared pilot result and training promotion

The shared Ada job completed the smoke and 32-step pilot on gpu6.
Checkpoint restoration was bitwise exact, both repeated seeded renders
had maximum pixel difference 0, and the peak reserved memory was 35.10 GiB.
Pilot fixed dev loss fell from 0.43568 to 0.40229. Its median/p95 step
time was 4.88/5.53 s under sharing. Use that timing only to plan the budget.
The shared pilot held the GPU for 403.58 s. The confirmed total across
all requests so far is 504.65 s (0.14018 GPU-hours).

Resume the published step-32 checkpoint, archive SHA256
`124b9e6cdc528e47f7c443e2594d2888460acae21d6b55074e9c8741d529c931`,
adapter SHA256
`7d44c0214bf41e1b5810c40fdd420dd92127cb81ac6884e6d13e7ce27d65a645`.
Plan stages ending at steps 250, 500, 750 and 1,000. Select only between
the 500- and 1,000-step checkpoints, by the frozen Dubai probe. At the
pilot p95, the remaining 968 updates take about 89 min. The measured
startup, replay and fleet overhead leave an estimated total under 120 min
for the pilot and the four training jobs. Recalculate from each receipt.
The new stage's full timeout is 1,610 s.

The new probe found four busy Ada devices with at most 26,311 MiB free.
None meets the 40,960 MiB shared reservation. Three A6000s were busy
with at most 35,989 MiB free, below the measured peak plus margin.
The A6000 path needs exclusive first qualification when capacity permits.
Keep the current stage eligible for both Ada hosts.
[Step 250 training specification](tomm-mimicmotion-lora-20261128-train-250-spec.json)

Step-250 job `20261128T225536Z-1590c97a` has deadline `2026-11-28T23:40:32Z`.
Spec SHA256 `b0c876488d61a3c7a000975d26c0fe4d69951f4d81f5af2f154955429419bb34`.
Source archive SHA256
`51fa3612e652bfc494dcd1cc7939c226e19ad5c205a58e3f90d49ad0d4bc8e0d`.
Receipts are under `jobs/fleet/inbox/20261128T225536Z-1590c97a/`.
Check the saved job before submitting any successor.

### 2026-11-29 — Exclusive Ada available again

The step-250 request expired before admission. The next probe found gpu6
Ada index 1 idle with 48,645 MiB free. The verified step-32 checkpoint
is still the resume input. Use exclusive Ada admission and run to the
preselected step-500 checkpoint. The earlier exclusive smoke measured
2.22 s p95 per update, so 468 updates project to 1,038 s before
startup, replay and checkpoint work. The full stage is capped at 1,750 s.
The dev selection rule, training objective and all data hashes stay fixed.
[Step 500 training specification](tomm-mimicmotion-lora-20261128-train-500-spec.json)

Step-500 job `20261129T054615Z-b6bba0d1` has deadline `2026-11-29T06:31:11Z`.
Spec SHA256 `d93ee19024b5b303b47ec6cb524d0f15c7124c1d1d26d1f5765e607fdde499c6`.
Source archive SHA256
`bd8126b82c2d7cfa289ddab693beb8cd1431380bc5827ccd3b72a28918ab3db3`.
Receipts are under `jobs/fleet/inbox/20261129T054615Z-b6bba0d1/`.

Fleet confirmed exclusive admission on gpu6 index 1, RTX 6000 Ada UUID
`GPU-ef96fc4f-134e-4c01-290e-9a6c8bbef553`. The checkpoint-resume
smoke precedes the full step-500 stage.

The resume smoke passed after ten incremental updates through step 42.
It reported fixed dev loss 0.40068, 35.10 GiB reserved peak, bitwise-exact
adapter restoration and zero difference in repeated renders. The fleet
then started the full stage from the original step-32 resume input.


### 2026-11-29 — Step 500 complete

The first exclusive training stage finished all 468 resumed updates on
gpu6 RTX 6000 Ada `GPU-ef96fc4f-134e-4c01-290e-9a6c8bbef553`.
Fixed Dubai dev loss was 0.3919155. Checkpoint restoration was bitwise
exact and production replay pixel difference was 0. Median/p95 optimizer
step time was 2.267/2.287 s. The allocation lasted 1,219.31 s, giving
1,723.97 s (0.47888 GPU-hours) total confirmed spend. Step 500 archive
SHA256 `41efe478194a6c5cd7797823eb8baa174c55c25edfda463d17a02479bda7b56e`.
Adapter SHA256 `d0a7dd5d038a92f3461a96150e9a3e7618034785dbca7581cc254343bfd80b3f`.
Both gpu6 Ada devices were idle when checked. Resume to step 1,000 on
the qualified exclusive Ada pool with the same 1,750 s full-stage cap.
[Step 1,000 specification](tomm-mimicmotion-lora-20261128-train-1000-spec.json)

The step-1,000 request is `20261129T072313Z-e977d480`. Its deadline is
`2026-11-29T08:08:08Z` and its saved spec SHA256 is
`08631f988655b997f4471e863f767138921684e74adc6c36714b777777e7bb26`.
Inspect this request before any replacement submission. Receipts are under
`jobs/fleet/inbox/20261129T072313Z-e977d480/`.

Fleet confirmed publication. Source archive SHA256
`18a266cf243e6c8aace3aa0c8f413c96ef97cf8fd82a1d51fe9b4958270b32d7`.


### 2026-11-29 — Training complete and adapter selected

The step-1,000 run used gpu6 RTX 6000 Ada
`GPU-dbbb295f-6156-1133-8658-841f3f5b17d0`. Its fixed Dubai loss was 0.38956913,
versus 0.39191550 at step 500. Both archive digests
were reverified and the training signatures matched. The step-1,000
checkpoint passed exact tensor restoration and produced identical repeated
renders. Its archive SHA256 is
`9358bd7fce9ee350505d890f870a3d066ed932d400a4ef48deda4d79094a1861`.
The stage held the GPU for 1280.54 s.
Total confirmed spend before evaluation is 3,004.51 s (0.83459 GPU-hours).

Published the selected immutable adapter at
`/home/itec/emanuele/Models/MimicMotion/pointstream-tennis-r16-20261128-step1000-35548c75124f.safetensors`. Its SHA256 is
`35548c75124f89d2bb2e287760c15df2c396b7453a651640a4460cd5bc51df85`.
The fleet input is a verified hard link to that same file. Both frozen
48-frame points are scheduled with the same adapter and on exclusive Ada.
[Generation specification](tomm-mimicmotion-lora-20261128-gen-spec.json)

Generation job `20261129T075016Z-73b115ec` uses deadline
`2026-11-29T08:34:53Z` and spec SHA256
`be9b06e55fb0b3cd835b9ca6182ba5832bca4c77776631fa34232a2cb7e7ef5f`.
Receipts are under `jobs/fleet/inbox/20261129T075016Z-73b115ec/`.

Generation source archive SHA256
`5919ce25414d5cbd62769cabda62a24629f8cf1e0fb181e47f70988fb1b46402`.


### 2026-11-29 — Frozen generation complete

Generation verified both 48-frame roles at both operating points and
the four output file hashes. The four-frame smoke had zero pixel difference
at either point. Full generation timing was uncontaminated on gpu6,
RTX 6000 Ada `GPU-dbbb295f-6156-1133-8658-841f3f5b17d0`. Combined near/far render time was
160.72679 s at 25 steps and 100.98750 s
at 15 steps. The exclusive allocation lasted 413.38 s, making the
total confirmed experiment spend 3,417.89 s (0.94941 GPU-hours).
The archive SHA256 is `b475ae87fb3b584104fe66249157b40cdbff32403e7f39a38fda6f73acc31bf1` and the full execution
receipt SHA256 is `c88a7cdb6b180d8083354ae64132eb464fbde31ad3ff36b10611f244fd5cd4b4`.
Use both identities in scoring with the unchanged Track B inputs.
[Scoring specification](tomm-mimicmotion-lora-20261128-score-spec.json)

CPU scoring job `20261129T080114Z-a3de2242` has deadline `2026-11-29T08:46:09Z`.
Spec SHA256 `9727e78976079376651048d2dd7b99aa78c3e9c89bbe02ff1d800511fc9a0cac`.
Source archive SHA256
`4c86080dca450ab467c5b906b45571d2a315dd73507984b52ec28d6cfe416a53`.
Receipts are under `jobs/fleet/inbox/20261129T080114Z-a3de2242/`.


### 2026-11-29 — Scores and decision

The frozen Shanghai `match102` comparison used the two-player 48-frame
payload and the original matching source pixels, SAM 3.1 mask support,
cleaned SVT-AV1 witness, VGG16, AlexNet and YOLO26x-pose. Per operating
point the scorer checked 96 DISTS observations, 94 flow observations,
22 tLPIPS observations and 24 OKS observations. The full receipt was
checked against its published CPU archive, all four render records, and
the uncontaminated Ada execution receipt.

| Receiver | Masked DISTS ↓ | tLPIPS ↓ | Mean OKS ↑ | Both renders (s) ↓ |
|---|---:|---:|---:|---:|
| Zero-shot MimicMotion 1.1, 25 steps | 0.3350 | 0.0442 | 0.8631 | 159.48 |
| Domain-fitted Moore-AnimateAnyone | 0.3041 | 0.0571 | 0.8153 | 100.11 |
| `mm_lora_s25` | 0.3157 | 0.0410 | 0.8966 | 160.73 |
| `mm_lora_s15` | 0.3213 | 0.0400 | 0.8968 | 100.99 |


**The prespecified success rule passed at 25 steps.** Masked DISTS fell
by 0.01924 from zero-shot MimicMotion, tLPIPS fell to 0.04103 and OKS
rose to 0.89660. At 15 steps the DISTS gain was 0.01364, below the
required 0.015, and generation took 100.99 s, above the 100 s target.
Both adapted points improved tLPIPS and OKS versus Moore-AnimateAnyone.
Moore-AnimateAnyone retained the lower masked DISTS and shorter render
time. The frozen DDIM-30 generation anchor was 674.47 s. The result
applies to the Shanghai excerpt after adaptation on one Rotterdam
broadcast and checkpoint selection on a disjoint Dubai match.

The CPU scorer used gpu5 for 532.16 s total, with 426.39 s in its
full stage. The recorded source decoder was `/opt/local/bin/ffmpeg`
version `n7.1.1-56-gc2184b65d2`. The cleaned SVT-AV1 witness was the
existing SHA256-identified Track B input. Its mode consumed no GPU hours. Final allocation spend across
all submitted GPU attempts was 3,417.89 s or 0.94941 GPU-hours.
The score receipt SHA256 is
`6d91b27dde537ca2ed26fcfc41b049fd37f26a7d336da44bd039e6a9e9ddf35b`.
The CPU publication archive SHA256 is
`cc82d6512538fa6a04a2a5bab9a6ea0413213a81cdeaa2bc3285bb9feb3fbcf7`.
[Verified score receipt](tomm-mimicmotion-lora-20261128-scores.json)

Ruff passed across the configured files and both focused trainer tests
passed. The repository-wide checks still show 22 mypy errors in nine
unchanged files and 13 pytest failures in pre-existing tests in this
checkout/environment (2,736 passed and 42 skipped).
