"""Run 15-step disjoint-TRAIN MimicMotion+LoRA across the 8 remaining prospective TEST court matches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Any

import numpy as np
import torch

from experiments.tennis import common_player_packet as packet
from experiments.tennis import k6b
from experiments.tennis.tomm_backbone_mimicmotion_generate import (
    DEFAULT_SIZE,
    OUT_H,
    OUT_W,
    build_mimicmotion_pipeline,
    check_render,
    render_mimicmotion,
)
from experiments.tennis.tomm_mimicmotion_lora_train import load_lora
from experiments.tennis.tomm_v5_pareto_pilot import smooth_keypoints

NEW_MATCHES = [
    "match108",
    "match120",
    "match116",
    "match107",
    "match131",
    "match104",
    "match130",
    "match126",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate() -> None:
    stage_dir = Path(os.environ.get("PS_STAGE_DIR", "."))
    tar_path = stage_dir / "published.tar"
    if not tar_path.exists():
        raise SystemExit(f"Missing {tar_path}")
    with tarfile.open(tar_path) as tf:
        names = set(tf.getnames())
        if "publish/result.json" not in names:
            raise SystemExit("Missing publish/result.json in published.tar")
        fobj = tf.extractfile("publish/result.json")
        assert fobj is not None
        res = json.loads(fobj.read().decode("utf-8"))
        if res.get("timing_contaminated"):
            raise SystemExit("Timing contaminated: requires exclusive GPU")
        runs = res.get("runs", [])
        if not runs:
            raise SystemExit("No runs recorded")
        for r in runs:
            if f"publish/mm_lora_s15/{r['unit']}.npz" not in names:
                raise SystemExit(f"Missing publish/mm_lora_s15/{r['unit']}.npz")
    checks = {"runs": len(runs), "timing_uncontaminated": True, "all_files_present": True}
    val_path = os.environ.get("PS_VALIDATION_PATH")
    if val_path:
        Path(val_path).write_text(json.dumps({"passed": True, "checks": checks}, indent=2) + "\n")
    print(json.dumps({"passed": True, "checks": checks}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-tar", type=Path)
    parser.add_argument("--mm-tar", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    scratch_default = Path(os.environ.get("PS_SCRATCH_DIR", "scratch"))
    parser.add_argument("--publish-dir", type=Path, default=scratch_default / "publish")
    parser.add_argument("--scratch-dir", type=Path, default=scratch_default)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    if args.validate:
        validate()
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    gpu_name = torch.cuda.get_device_name(0)
    if "RTX 6000 Ada" not in gpu_name:
        raise RuntimeError(f"Requires RTX 6000 Ada for matched timing, got {gpu_name}")

    stage_dir = Path(os.environ.get("PS_STAGE_DIR", "."))
    dispatch = json.loads((stage_dir / "dispatch.json").read_text()) if (stage_dir / "dispatch.json").exists() else {}
    sharing = dispatch.get("gpu_sharing", {}).get("mode")
    if sharing != "exclusive":
        raise ValueError(f"Exclusive GPU required, got {sharing!r}")

    stage_name = os.environ.get("PS_STAGE_NAME", "full" if args.frames == 48 else "smoke")
    args.publish_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.publish_dir / "mm_lora_s15"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract carriers from Stage 1 published.tar
    assert args.stage1_tar is not None and args.mm_tar is not None and args.lora is not None
    carriers: dict[str, bytes] = {}
    target_matches = NEW_MATCHES[:1] if stage_name == "smoke" else NEW_MATCHES
    with tarfile.open(args.stage1_tar) as tf:
        for m in target_matches:
            member = f"publish/{m}-players.pscp"
            fobj = tf.extractfile(member)
            assert fobj is not None, f"Missing {member} in {args.stage1_tar}"
            carriers[m] = fobj.read()

    # Load MimicMotion 1.1 + merged disjoint-TRAIN tennis LoRA once
    t0 = time.perf_counter()
    mm_pipe = build_mimicmotion_pipeline(args.mm_tar, args.scratch_dir, "cuda", extract_weights=True)
    lora_sha = sha256_file(args.lora)
    load_lora(mm_pipe.unet, args.lora, merge=True)
    mm_pipe.unet.eval()
    load_s = time.perf_counter() - t0

    run_records: list[dict[str, Any]] = []
    determinism_max_diff: int | None = None

    for m in target_matches:
        cbytes = carriers[m]
        profile = packet._embedded_profile(cbytes)
        _, _, decoded = packet.unpack(cbytes, profile)
        units = [f"{m}_near", f"{m}_far"]
        if stage_name == "smoke":
            units = units[:1]

        for unit in units:
            run_data = decoded[unit][0]
            raw_kp = np.asarray(run_data["kp"][: args.frames], dtype=np.float32)
            smooth_kp = smooth_keypoints(raw_kp)
            boxes = np.asarray(run_data["boxes"][: args.frames], dtype=np.float64)
            ref_crop = np.asarray(run_data["reference"], dtype=np.uint8)
            seed = int(run_data["seed"])
            ticks = np.asarray(run_data["t"][: args.frames], dtype=np.int32)
            smooth_poses = np.stack([k6b.pose_map(k6b.to_crop(smooth_kp[t], boxes[t])) for t in range(args.frames)])

            if stage_name == "smoke" and determinism_max_diff is None:
                a, _ = render_mimicmotion(
                    mm_pipe, ref_crop, smooth_poses[:4], seed,
                    steps=args.steps, guidance_scale=args.guidance_scale, size=DEFAULT_SIZE,
                )
                b, _ = render_mimicmotion(
                    mm_pipe, ref_crop, smooth_poses[:4], seed,
                    steps=args.steps, guidance_scale=args.guidance_scale, size=DEFAULT_SIZE,
                )
                determinism_max_diff = int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))
                if determinism_max_diff > 1:
                    raise RuntimeError(f"Determinism check failed: max_diff={determinism_max_diff}")

            crops, render_s = render_mimicmotion(
                mm_pipe, ref_crop, smooth_poses, seed,
                steps=args.steps, guidance_scale=args.guidance_scale, size=DEFAULT_SIZE,
            )
            if crops.shape != (args.frames, OUT_H, OUT_W, 3) or crops.dtype != np.uint8:
                raise ValueError(f"{unit}: invalid crops shape {crops.shape}")
            distinct = len({hashlib.sha256(c.tobytes()).hexdigest() for c in crops})
            check_render(args.frames, render_s, distinct)
            npz_path = out_dir / f"{unit}.npz"
            np.savez_compressed(npz_path, t=ticks, box=boxes, crops=crops)
            run_records.append(
                {
                    "match": m,
                    "unit": unit,
                    "frames": args.frames,
                    "steps": args.steps,
                    "seed": seed,
                    "render_seconds": round(render_s, 3),
                    "sec_per_frame": round(render_s / args.frames, 4),
                    "npz_sha256": sha256_file(npz_path),
                }
            )
            print(f"[{m}/{unit}] {args.frames}f @ {args.steps}s in {render_s:.1f}s", flush=True)

    result = {
        "backbone": "mm_lora_s15",
        "gpu_name": gpu_name,
        "timing_contaminated": False,
        "load_seconds": round(load_s, 3),
        "lora_sha256": lora_sha,
        "determinism_max_diff": determinism_max_diff,
        "runs": run_records,
    }
    (args.publish_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"DONE {len(run_records)} unit renders -> {args.publish_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
