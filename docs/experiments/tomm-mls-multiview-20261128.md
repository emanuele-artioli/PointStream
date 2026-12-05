# Experiments: Multi-view CPU player receiver

### 2026-11-28 — Native 240-frame CPU receiver

This addresses the out-of-plane turn failure in the TOMM receiver-cost comparison. The operating point is the existing 240-frame cleaned AV1 base and PSCP pose stream. The comparison holds both payloads and scoring support fixed and varies only the cold appearance cache.

**Hypothesis.** Extra decoded appearance views reduce moving least squares (MLS) errors during body turns because a more similarly oriented crop exposes the relevant clothing and body surfaces. Competing explanations are unreliable torso orientation from 2D keypoints, articulation differences within the same orientation, and matte errors from comparing later views with the shot's first base frame.

**Upper bound.** An unrestricted sender with a source-aligned per-frame appearance and exact target support can reproduce the scored pixels, setting the DISTS floor at zero and strictly clearing the quality trigger. It can reproduce any finite-cache output as well. This bound relaxes the appearance budget and says nothing about receiver speed. The existing Shanghai SAM-matte control is a separate diagnostic. Its DISTS is 0.34341106538971267 and pose recall is 40/48, using the original single view. [Native receiver experiment](tomm-realtime-warp-20261128.md)

**Decision rule.** Start with a 16-frame two-player smoke on the real carrier. Repeat the receiver from cold initialization for every tested K and require pixel max absolute difference of zero. The full Shanghai pilot compares K=1, K=2 and K=3 over 240 frames. Promote a candidate only if Shanghai receiver throughput is at least 25.0 fps on one CPU and masked DISTS decreases by at least 0.010 or YOLO26x-pose recall at OKS 0.50 increases by at least 0.10 absolute against the paired K=1 arm. If both qualify, select the lower DISTS, then higher recall, then smaller cache. Run only the winning K on Sydney and Halle. Report each measured throughput independently of the broadcast cadence. If neither qualifies, stop at Shanghai. Historical Shanghai K=1 is 0.3536325709273418 DISTS, 25/48 recall and 30.823449367566838 fps under the earlier timing boundary. [Historical Shanghai receipt](tomm-warp-native240-match102-scores.json)

**Method.** Keep the original paid reference as view 0. The sender uses decoded track poses to select progressively more diverse subsequent frames using signed horizontal shoulder and hip spread normalized by torso length. The additional AVIF Q90 crops and their tick bindings are serialized as a separate cold PSR attachment, bound to the original carrier hash. Extra references use box geometry already derivable from PSCP. Receiver view selection uses decoded poses with a switching margin and two consecutive eligible frames before switching, so each frame uses one warp per player. At shot initialization, the receiver decodes the added crops and runs seeded GrabCut against the first cleaned AV1 base frame. Measure AVIF payload bytes and the complete cold attachment including framing. Verify the original carrier bytes and warm accounting are identical by construction.

**Budget.** Zero GPU-hours. No receiver SAM, including the determinism smoke. Use one pinned CPU thread for every fleet job. Per match, allow 400 seconds for the smoke, 2400 seconds for the scored run and 30 seconds per validation, with a 2900-second job budget. Stage 2 is conditional. Report receiver timing including base decode/upscale, carrier and cache decoding, matte extraction, view selection, warping and compositing. Exclude the offline sender and judges. Use the same immutable source, feature supports and judge weights as the existing native benchmark.

## Fleet ledger

| Match | Fleet job | Frozen revision | Status |
|---|---|---|---|
| Shanghai, K=1/2/3 | `20261128T122416Z-4f6db8c2` | `c2f1863770e29612ac993367fdaea3046235ca78` | Smoke rejected on gpu1 |
| Shanghai retry, K=1/2/3 | `20261128T123108Z-31ae2163` | `04d8511bbf53fe28739c78c31aab570790458b60` | Completed on gpu5 |
| Sydney, K=3 | `20261128T191221Z-29c72214` | `c2f3cef9c006c8f36ea513fd122bf9f8899c6f66` | Completed on gpu3 |
| Halle, K=3 | `20261128T191228Z-f4f55861` | `c2f3cef9c006c8f36ea513fd122bf9f8899c6f66` | Completed on gpu1 |

The Shanghai deadline is 2026-11-28 18:00 UTC. The publication root is
`/home/itec/emanuele/Datasets/pointstream-data/jobs/fleet/inbox/20261128T122416Z-4f6db8c2/`;
retrieve and validate the score JSON from `smoke/` and `full/`. The committed [job specification](tomm-mls-multiview-match102-spec.json) pins the input, environment and declared resource caps.
Snapshot SHA256 is `539ec0f4bdcaff039c974b75c3e2996a5a771cd1a5f38d9a41201c8b8e0ccf1e` with an empty worktree patch.
The pool passed the [fleet doctor](../fleet.md#one-entry-point) using check `1920c785c6ec420b8f9079277b70ca49`.
Archived SAM masks supply the existing scoring support. They are read by the judge, and the new receiver path never receives a matte from them.

Local synthetic verification used real AVIF Q90 encode/decode, two players, all 16 frames, both added cache sizes, and a constructed orientation change. It exercised the cold binding and zero warm bytes, rejected a different carrier hash, switched views and obtained pixel max absolute difference zero. The native smoke and 240-frame job provide the broadcast measurements.

Repository-wide Ruff and mypy passed with the CI-pinned tools after switching single-channel OpenCV scalar arguments to one-element tuples. A local pixel comparison confirmed the typed call form preserved the GrabCut matte and composite output exactly. The common packet, packet finish and pose-rate tests passed. The full suite encountered an inherited experiment-card format failure on `tomm-backbone-mimicmotion-20261128.md`. The macOS process-suspension test also failed under sandbox restrictions on `ps` and passed when rerun with process inspection available.

The first native smoke produced exact repeated pixels for all three arms and zero warm-byte additions. AVIF Q90 payload and total cold increments were 41,087 B and 41,552 B for K=2 and 80,373 B and 81,100 B for K=3. The validator blocked full scoring because Ultralytics changed PyTorch's thread setting to eight during the CPU judge, despite verified one-core affinity, empty CUDA visibility and no GPU claim. The retry pins the judge's thread setting and verifies it before each timed arm. It targets gpu5, the historical Shanghai timing host, and reduces the cap to 2,650 seconds to account for the failed smoke within the Shanghai campaign budget.

The retry preserves the same inputs and 18:00 UTC deadline. Its snapshot SHA256 is `38a1b8c3ed0baecd64572c70bceac19537165044fb91e3fd099ee3dfcec1f755` with an empty worktree patch. Its result path is `20261128T123108Z-31ae2163/full/tomm-mls-multiview-match102-scores.json` under the fleet inbox.

### Shanghai pilot result

The 16-frame native smoke passed with pixel max absolute difference zero for K=1, K=2 and K=3. The full run matched the historical Shanghai K=1 DISTS and pose recall exactly. The timing boundary includes the cold carrier and cache decoding, pose preparation, and frame copies. All arms delivered the same 15,493 warm bytes.

| K | Masked DISTS | Pose recall at OKS 0.50 | Receiver fps | Extra AVIF Q90 bytes | Total extra cold bytes |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.3536325709 | 25/48 (52.0833%) | 31.0709 | 0 | 0 |
| 2 | 0.3430926344 | 28/48 (58.3333%) | 32.7543 | 41,087 | 41,552 |
| 3 | 0.3414179256 | 29/48 (60.4167%) | 32.2581 | 80,373 | 81,100 |

Both multi-view arms passed through DISTS. K=3 improved DISTS by 0.0122146454 and recall by 8.3333 percentage points against the paired K=1 baseline. It had the lowest DISTS and advances to [Sydney](tomm-mls-multiview-match127-spec.json) and [Halle](tomm-mls-multiview-match105-spec.json), using their historical CPU hosts to avoid sharing a timing core. The Stage 2 deadline is 2026-11-29 07:00 AEST, which is 2026-11-28 21:00 UTC.

[Verified Shanghai score receipt](tomm-mls-multiview-match102-scores.json), SHA256 `c2ff946dcb8ef3aba2cee44bb6b80c1a01514f88d96c5a941dee9c864b713048`.

Stage 2 uses frozen snapshot SHA256 `055086a5650c5a29fc439b5b9d753fecca5bb51051d07bd9b87a76ef033d9045` with an empty code patch. Each job publishes matching smoke and full receipts under its fleet inbox directory as `tomm-mls-multiview-<match>-scores.json`. The job cap is 2,900 seconds per match with zero GPU-hours. Codec and metric code match the Shanghai retry.

### Sydney and Halle replication

Each 16-frame smoke passed with pixel max absolute difference zero. Full jobs scored all 240 frames, yielding 480 player frames for masked DISTS and 48 player frames for YOLO pose recall. Each receiver used one pinned CPU, zero GPU-hours, zero receiver SAM calls, and zero additional warm bytes.

| Match | Historical K=1 DISTS | K=3 DISTS | Historical K=1 pose recall | K=3 pose recall | K=3 receiver fps | Extra AVIF Q90 bytes | Total extra cold bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sydney | 0.3538014269 | 0.3202105064 | 20/48 (41.6667%) | 24/48 (50.0000%) | 26.5005 | 81,382 | 82,109 |
| Halle | 0.3425108691 | 0.3251156315 | 25/48 (52.0833%) | 26/48 (54.1667%) | 25.9462 | 83,277 | 84,002 |

K=3 reduced DISTS by 0.0335909205 on Sydney and 0.0173952376 on Halle. Those changes and Shanghai's paired improvement cleared the 0.010 quality trigger across all three broadcasts. The Sydney and Halle K=1 scores come from prior runs on the same inputs and respective CPU hosts. Their prior timing excludes some of the initialization measured here. All K=3 runs exceeded 25 fps. Shanghai and Halle also exceeded their native cadence, while Sydney sustained 26.5005 fps for 60 fps source footage. These are whole-shot results. They leave the turn-specific contribution and temporal fidelity unmeasured.

The verified full score receipts are [Sydney](tomm-mls-multiview-match127-scores.json), SHA256 `bb27caa953e4843335c82215fbf058dd66e17f0acafd4b131ec20e78be600b40`, and [Halle](tomm-mls-multiview-match105-scores.json), SHA256 `8f0d85813d8d8d865b1cf16ac39aad7497a57bb51aa6bb96ceb1c79e5ebb7a48`. Both full receipts passed the Stage 2 validator locally after SHA256 verification against their fleet exports. Ruff and mypy passed again on the completed branch, with 68 focused tests passing and one skipped.
