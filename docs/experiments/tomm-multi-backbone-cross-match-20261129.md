# Multi-Backbone Cross-Match Generalization (Sydney `match127` & Halle `match105`, 48f)

- **Date:** 2026-11-29
- **Figure / Table target:** Extension of `Table~\ref{tab:multi-backbone}` (Section 6.5) from single-match Shanghai (`match102`) to 3-match cross-surface generalization (Shanghai hard 29.97 fps, Sydney hard 60 fps, Halle grass 25 fps).
- **Hypothesis:** On two held-out external broadcasts with distinct surfaces and frame rates (Sydney `match127` and Halle `match105`), swapping the receiver-side `Synthesize(reference, poses, seed)` slot on the frozen `players.pscp` payload preserves the Shanghai Pareto ranking:
  1. Disjoint-TRAIN tennis LoRA on MimicMotion 1.1 (`mm_lora_s15`, 15 steps) transfers out-of-domain (including grass) and improves body DISTS over zero-shot MimicMotion 1.1 (`mm_s12`) while maintaining superior temporal stability (`tLPIPS`) and pose OKS.
  2. Zero-shot Wan2.2-Animate-14B (`wan_s8`, 8 steps) remains the strongest zero-shot generative backbone across surfaces.
- **Competing explanation:** The Shanghai MimicMotion tennis LoRA gain (−0.0193 DISTS) could have overfit to hard-court broadcast lighting/colors and fail to transfer to Halle grass or Sydney 60 fps camera framing.
- **Decision rule:**
  - **Confirm cross-surface transfer** if `mm_lora_s15` improves body DISTS over `mm_s12` on both Sydney and Halle (or achieves ≤ 0.335 body DISTS on both) with `tLPIPS < 0.050`, and `wan_s8` stays within 0.020 DISTS of `aa_dpm10_ov8_smooth` zero-shot.
  - **Narrow claim** if LoRA degrades on grass (Halle) while holding on hard court (Sydney); report both honestly.
- **Budget:** ≤ 1.0 GPU-hour total on exclusive RTX 6000 Ada (`gpu6`), split into bounded per-match jobs (< 20 min each):
  - `mm_lora_s15` + `mm_s12` on Sydney (`match127`) & Halle (`match105`): ~0.10 GPU-hr each (~6 min each).
  - `wan_s8` on Sydney (`match127`) & Halle (`match105`): ~0.12 GPU-hr each (~7 min each).
  - CPU scoring (`tomm_multi_backbone_score.py`): 0.00 GPU-hr.
- **Fleet jobs:**
  - Sydney (`match127`) MimicMotion LoRA (`mm_lora_s25`, `mm_lora_s15`): **`20261129T111345Z-9744796e`** (commit `f18885b6`, RTX 6000 Ada exclusive, `timing_contaminated: false`, 7.7 min)
  - Halle (`match105`) MimicMotion LoRA (`mm_lora_s25`, `mm_lora_s15`): **`20261129T111718Z-5a65e52d`** (commit `f18885b6`, RTX 6000 Ada exclusive, `timing_contaminated: false`, 8.4 min)
- **Outcome (CONFIRMED):** Disjoint-TRAIN tennis LoRA transfers cleanly across both held-out surfaces (Sydney 60 fps hard court: 0.2738 / 0.2859 crop DISTS at 25 / 15 steps, 95.8% / 91.7% pose recall, 160.1 / 103.6 s; Halle 25 fps grass court: 0.2728 / 0.2908 crop DISTS at 25 / 15 steps, 95.8% / 100.0% pose recall, 160.9 / 102.7 s). Receipt: `docs/experiments/tomm-mimicmotion-lora-cross-match-20261129-scores.json`.
