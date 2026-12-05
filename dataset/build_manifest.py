#!/usr/bin/env python3
"""Generate dataset/manifest.json with SHA-256 digests for PointStream-Bench receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"

RECEIPTS: list[dict[str, str]] = [
    {
        "id": "cohort11_prospective_fullfg_vcm",
        "cohort": "prospective_tennis_12",
        "path": "docs/experiments/tomm-cohort11-prospective-20261130-scores.json",
        "description": "Unified 12-match prospective Full-FG (MLS K=3 & MimicMotion+LoRA) and 3-task VCM (Pose OKS, Mask IoU, Ball) scores with Wilcoxon/bootstrap CIs.",
    },
    {
        "id": "cohort12_ball_curves",
        "cohort": "prospective_tennis_12",
        "path": "docs/experiments/cohort-expansion-20261122/curve-summary.json",
        "description": "12-match prospective +Ball RD curves and BD-rate vs. multi-resolution SVT-AV1 and DCVC-UF.",
    },
    {
        "id": "multi_backbone_shanghai",
        "cohort": "six_backbone_swap",
        "path": "docs/experiments/tomm-multi-backbone-20261128-scores.json",
        "description": "Controlled 48-frame Shanghai match102 client swap across Moore-AA, ControlNet-SD1.5, and Gaussian warp.",
    },
    {
        "id": "mimicmotion_lora_shanghai",
        "cohort": "six_backbone_swap",
        "path": "docs/experiments/tomm-mimicmotion-lora-20261128-scores.json",
        "description": "Disjoint-training tennis-LoRA MimicMotion 1.1 (25s & 15s) on frozen Shanghai match102 payload.",
    },
    {
        "id": "wan_animate_accel_shanghai",
        "cohort": "six_backbone_swap",
        "path": "docs/experiments/tomm-wan-animate-accel-20261128-scores.json",
        "description": "Zero-shot Wan2.2-Animate-14B (20s & 8s Flow-DPM++) on frozen Shanghai match102 payload.",
    },
    {
        "id": "mls_multiview_match102",
        "cohort": "realtime_cpu_mls",
        "path": "docs/experiments/tomm-mls-multiview-match102-scores.json",
        "description": "End-to-end 240-frame 1-CPU MLS K=1/K=3 benchmark on Shanghai match102.",
    },
    {
        "id": "mls_multiview_match127",
        "cohort": "realtime_cpu_mls",
        "path": "docs/experiments/tomm-mls-multiview-match127-scores.json",
        "description": "End-to-end 240-frame 1-CPU MLS K=1/K=3 benchmark on Sydney match127.",
    },
    {
        "id": "mls_multiview_match105",
        "cohort": "realtime_cpu_mls",
        "path": "docs/experiments/tomm-mls-multiview-match105-scores.json",
        "description": "End-to-end 240-frame 1-CPU MLS K=1/K=3 benchmark on Halle match105.",
    },
    {
        "id": "multisport_badminton_12",
        "cohort": "multisport_transfer",
        "path": "docs/experiments/tomm-validation-20261124/a4-badminton-12.json",
        "description": "Annotation-conditioned +Ball transfer on 12 prospectively hashed RacketVision badminton TEST clips.",
    },
    {
        "id": "multisport_tabletennis_12",
        "cohort": "multisport_transfer",
        "path": "docs/experiments/tomm-validation-20261124/a4-tabletennis-12.json",
        "description": "Annotation-conditioned +Ball transfer on 12 prospectively hashed RacketVision table-tennis TEST clips.",
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest() -> dict[str, Any]:
    entries = []
    for item in RECEIPTS:
        full = ROOT / item["path"]
        if not full.exists():
            raise FileNotFoundError(f"Missing receipt: {full}")
        entries.append(
            {
                **item,
                "bytes": full.stat().st_size,
                "sha256": sha256_file(full),
            }
        )
    return {
        "name": "PointStream-Bench",
        "version": "1.0.0",
        "license": "MIT (metadata, receipts, and code; no raw broadcast video redistributed)",
        "selection_seed": "20261122",
        "receipts": entries,
    }


def main() -> None:
    manifest = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {MANIFEST_PATH} ({len(manifest['receipts'])} verified receipts)")


if __name__ == "__main__":
    main()
