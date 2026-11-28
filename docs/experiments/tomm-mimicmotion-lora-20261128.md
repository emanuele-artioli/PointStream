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

The allowlist must tie each selected clip to an original match and broadcast
identity and an immutable source hash. Audit installed RacketVision TRAIN
as a candidate source and use the complete official TEST split in the
overlap check. The seven explicitly excluded external broadcasts are
match102 (Shanghai), match127 (Sydney), match105 (Halle), match107 (Miami),
match104 (Marseille), match130 (Queen's Club) and match126 (Lyon).
Compare clip IDs, source hashes and verified physical match/broadcast identities.
A source missing affirmative provenance is ineligible. Reserve a whole
disjoint dev rally for checkpoint selection. Shanghai source pixels, test
poses and test metrics are excluded from training and checkpoint selection.

The final manifest must record the exact admitted source clip/window list,
roles, source hashes, split audit and archive SHA256 before a GPU request.
The crop archive schema pairs contiguous 16-frame 512×768 uint8 RGB
crops with `k6b.pose_map` COCO-17 rasters in MimicMotion RGB order.
Reference conditioning uses the first crop. Host-local intermediate files
go under `PS_SCRATCH_DIR` and published data under the fleet data root.

**Manifest state**. Source audit in progress. No training archive admitted.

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

No fleet jobs submitted. GPU-hours consumed by this experiment are 0.
