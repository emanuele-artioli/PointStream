"""TOMM Track B (MimicMotion) Synthesize(reference, poses, seed) ablation on Shanghai match102."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any

import cv2
import numpy as np

from experiments.tennis import common_player_packet as packet
from experiments.tennis import k6b
from experiments.tennis.tomm_v5_pareto_pilot import (
    CARRIER_SHA256,
    sha256,
    smooth_keypoints,
)

DDIM30_48F_SECONDS = 674.4665817180066
BACKBONE_NAME = "mimicmotion_svdx"
LORA_OPERATING_POINTS = {"mm_lora_s25": 25, "mm_lora_s15": 15}
INFER_W = 512
INFER_H = 768  # Exact multiple of 64 for 3-level SVD-XT UNet (nearest to 512x784)
OUT_W = 512
OUT_H = 784
DEFAULT_SIZE = (INFER_W, INFER_H)
FAR_SMALL_SIZE = (384, 576)
ACCEL_CONFIGS = {
    "mm_s15": (15, DEFAULT_SIZE),
    "mm_s12": (12, DEFAULT_SIZE),
    "mm_s12_asym": (12, FAR_SMALL_SIZE),
}


def build_mimicmotion_pipeline(
    mm_tar: Path,
    scratch: Path,
    device: str = "cuda",
    *,
    extract_weights: bool = True,
    patch_geglu: bool = True,
) -> Any:
    import torch
    from diffusers.models import AutoencoderKLTemporalDecoder
    from diffusers.schedulers import EulerDiscreteScheduler
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    root = scratch / "mimicmotion"
    if extract_weights:
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(mm_tar) as tf:
            tf.extractall(root, filter="data")

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from mimicmotion.modules.pose_net import PoseNet
    from mimicmotion.modules.unet import UNetSpatioTemporalConditionModel
    from mimicmotion.pipelines.pipeline_mimicmotion import MimicMotionPipeline
    from mimicmotion.utils.geglu_patch import patch_geglu_inplace

    if patch_geglu:
        patch_geglu_inplace()

    svd_dir = root / "stable-video-diffusion-img2vid-xt-1-1"
    ckpt_path = root / "MimicMotion_1-1.pth"

    unet_config = UNetSpatioTemporalConditionModel.load_config(
        str(svd_dir),
        subfolder="unet",
        local_files_only=True,
    )
    unet = UNetSpatioTemporalConditionModel.from_config(unet_config)
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        str(svd_dir),
        subfolder="vae",
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        str(svd_dir),
        subfolder="image_encoder",
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    scheduler = EulerDiscreteScheduler.from_pretrained(
        str(svd_dir),
        subfolder="scheduler",
        local_files_only=True,
    )
    feature_extractor = CLIPImageProcessor.from_pretrained(
        str(svd_dir),
        subfolder="feature_extractor",
        local_files_only=True,
    )
    pose_net = PoseNet(noise_latent_channels=unet.config.block_out_channels[0])

    # Load MimicMotion_1-1.pth (contains fine-tuned unet.* and pose_net.* state dicts)
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    unet_sd = {k[len("unet.") :]: v for k, v in checkpoint.items() if k.startswith("unet.")}
    pose_sd = {k[len("pose_net.") :]: v for k, v in checkpoint.items() if k.startswith("pose_net.")}
    if not unet_sd or not pose_sd:
        raise RuntimeError(
            f"Unexpected MimicMotion checkpoint keys: unet={len(unet_sd)}, pose_net={len(pose_sd)}"
        )
    unet_missing, unet_unexpected = unet.load_state_dict(unet_sd, strict=True)
    pose_missing, pose_unexpected = pose_net.load_state_dict(pose_sd, strict=True)
    if unet_missing or unet_unexpected or pose_missing or pose_unexpected:
        raise RuntimeError(
            f"State dict mismatch: unet=({len(unet_missing)},{len(unet_unexpected)}), "
            f"pose=({len(pose_missing)},{len(pose_unexpected)})"
        )
    del checkpoint, unet_sd, pose_sd
    gc.collect()

    unet = unet.to(dtype=torch.float16).eval()
    pose_net = pose_net.to(dtype=torch.float16).eval()
    vae = vae.eval()
    image_encoder = image_encoder.eval()

    pipe = MimicMotionPipeline(
        vae=vae,
        image_encoder=image_encoder,
        unet=unet,
        scheduler=scheduler,
        feature_extractor=feature_extractor,
        pose_net=pose_net,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _prepare_pose_tensor(
    poses_rgb: np.ndarray,
    size: tuple[int, int] = DEFAULT_SIZE,
    *,
    pose_in_mimicmotion_rgb: bool = False,
) -> Any:
    """Convert (N, 784, 512, 3) k6b.pose_map RGB frames to MimicMotion (N+1, 3, H, W) fp16 tensor in [-1, 1].

    MimicMotion's dwpose/util.py draws openpose colors onto a BGR canvas and converts BGR->RGB,
    so reversing the RGB channels of k6b.pose_map reproduces MimicMotion's exact PoseNet color convention.
    Frame 0 is prepended as the reference pose and dropped after synthesis (matching MimicMotion inference.py).
    """
    import torch

    width, height = size
    n_frames = len(poses_rgb)
    resized = np.empty((n_frames + 1, 3, height, width), dtype=np.float32)
    for idx in range(n_frames):
        # Convert to MimicMotion's BGR2RGB channel convention and resize to size
        colors = poses_rgb[idx] if pose_in_mimicmotion_rgb else poses_rgb[idx, :, :, ::-1]
        pose_mm = cv2.resize(colors, size, interpolation=cv2.INTER_LINEAR)
        resized[idx + 1] = pose_mm.transpose(2, 0, 1)
    resized[0] = resized[1]
    return torch.from_numpy(resized / 127.5 - 1.0).to(dtype=torch.float16)


def render_mimicmotion(
    pipe: Any,
    reference: np.ndarray,
    poses: np.ndarray,
    seed: int,
    steps: int = 25,
    guidance_scale: float = 2.0,
    noise_aug_strength: float = 0.0,
    fps: int = 7,
    decode_chunk_size: int = 8,
    size: tuple[int, int] = DEFAULT_SIZE,
    *,
    pose_in_mimicmotion_rgb: bool = False,
) -> tuple[np.ndarray, float]:
    import torch
    from PIL import Image

    ref_img = Image.fromarray(reference).resize(size, Image.Resampling.BILINEAR)
    pose_pixels = _prepare_pose_tensor(poses, size, pose_in_mimicmotion_rgb=pose_in_mimicmotion_rgb)
    num_frames = int(pose_pixels.shape[0])  # N + 1 (frame 0 = reference anchor)
    tile_size = min(72, num_frames)
    tile_overlap = min(6, max(1, tile_size - 1))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        gen = torch.Generator(device="cuda").manual_seed(seed)
        frames = pipe(
            [ref_img],
            image_pose=pose_pixels,
            num_frames=num_frames,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            height=size[1],
            width=size[0],
            fps=fps,
            noise_aug_strength=noise_aug_strength,
            num_inference_steps=steps,
            generator=gen,
            min_guidance_scale=guidance_scale,
            max_guidance_scale=guidance_scale,
            decode_chunk_size=decode_chunk_size,
            output_type="pt",
            device=torch.device("cuda"),
        ).frames.cpu()
    torch.cuda.synchronize()
    render_s = time.perf_counter() - t0

    # frames: (1, N+1, 3, INFER_H, INFER_W) in [0, 1]; drop reference frame 0
    vid = (frames[0, 1:].clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    out = np.empty((len(poses), OUT_H, OUT_W, 3), dtype=np.uint8)
    for idx in range(len(poses)):
        out[idx] = cv2.resize(vid[idx], (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    return out, render_s


def run_ablation(args: argparse.Namespace) -> None:
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

    stage = Path(os.environ["PS_STAGE_DIR"])
    scratch = Path(os.environ["PS_SCRATCH_DIR"])
    stage_name = os.environ["PS_STAGE"]
    expected = {"smoke": 16, "full": 48}[stage_name]
    if args.frames != expected:
        raise ValueError(f"frames={args.frames} mismatches stage {stage_name} ({expected})")
    if sha256(args.carrier) != args.carrier_sha256:
        raise ValueError("carrier sha256 mismatch")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    limit_mib = int(os.environ.get("PS_GPU_MEMORY_LIMIT_MIB", "32000"))
    total_mib = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_mib * 2**20 / total_mib))

    mm_tar_sha256 = sha256(args.mm_tar)
    if args.acceleration_sweep and mm_tar_sha256 != args.mm_tar_sha256:
        raise ValueError("MimicMotion staged archive SHA-256 mismatch")

    lora_path = args.lora
    if lora_path is not None:
        if "RTX 6000 Ada" not in torch.cuda.get_device_name(0):
            raise RuntimeError("LoRA evaluation requires an RTX 6000 Ada")
        if len([u for u in args.units.split(",") if u.strip()]) != 2 or args.guidance_scale != 2.0:
            raise ValueError("LoRA evaluation requires both frozen roles and guidance scale 2.0")

    carrier_bytes = args.carrier.read_bytes()
    profile = packet._embedded_profile(carrier_bytes)
    _, _, decoded = packet.unpack(carrier_bytes, profile)
    requested_units = [u.strip() for u in args.units.split(",") if u.strip()]
    if args.acceleration_sweep:
        configs: dict[str, tuple[int, tuple[int, int]]] = {args.sweep_point: ACCEL_CONFIGS[args.sweep_point]}
    elif lora_path is not None:
        configs = {name: (s, DEFAULT_SIZE) for name, s in LORA_OPERATING_POINTS.items()}
    else:
        configs = {BACKBONE_NAME: (args.steps, DEFAULT_SIZE)}
    if args.acceleration_sweep and requested_units != ["match102_near", "match102_far"]:
        raise ValueError("acceleration sweep requires both match102 players in near/far order")
    units = requested_units
    if stage_name == "smoke" and not args.acceleration_sweep:
        units = requested_units[:1]

    unit_inputs: dict[str, dict[str, Any]] = {}
    for unit in units:
        run_data = decoded[unit][0]
        raw_kp = np.asarray(run_data["kp"][: args.frames], dtype=np.float32)
        smooth_kp = smooth_keypoints(raw_kp)
        boxes = np.asarray(run_data["boxes"][: args.frames], dtype=np.float64)
        ref_crop = np.asarray(run_data["reference"], dtype=np.uint8)
        seed = int(run_data["seed"])
        ticks = np.asarray(run_data["t"][: args.frames], dtype=np.int32)
        smooth_poses = np.stack([k6b.pose_map(k6b.to_crop(smooth_kp[t], boxes[t])) for t in range(args.frames)])
        unit_inputs[unit] = {
            "smooth_kp": smooth_kp,
            "boxes": boxes,
            "ref_crop": ref_crop,
            "seed": seed,
            "ticks": ticks,
            "smooth_poses": smooth_poses,
        }

    pub = scratch / "publish"
    pub.mkdir(parents=True, exist_ok=True)
    run_records: list[dict[str, Any]] = []
    determinism: dict[str, int] = {}

    t0 = time.perf_counter()
    extract_weights = not args.acceleration_sweep or args.sweep_point == next(iter(ACCEL_CONFIGS))
    mm_pipe = build_mimicmotion_pipeline(args.mm_tar, scratch, "cuda", extract_weights=extract_weights)
    lora_sha256 = None
    if lora_path is not None:
        from experiments.tennis.tomm_mimicmotion_lora_train import load_lora

        lora_sha256 = sha256(lora_path)
        load_lora(mm_pipe.unet, lora_path, merge=True)
        mm_pipe.unet.eval()
    load_s = time.perf_counter() - t0

    dispatch = json.loads((stage / "dispatch.json").read_text()) if (stage / "dispatch.json").exists() else {}
    sharing = dispatch.get("gpu_sharing", {}).get("mode")
    if (args.acceleration_sweep or lora_path is not None) and sharing != "exclusive":
        raise ValueError("acceleration/LoRA timing requires an exclusive GPU claim")
    timing_contaminated = sharing == "shared"

    for backbone, (steps, far_size) in configs.items():
        if stage_name == "smoke" and not args.acceleration_sweep:
            u0 = unit_inputs[units[0]]
            short_args = (mm_pipe, u0["ref_crop"], u0["smooth_poses"][:4], u0["seed"])
            a, _ = render_mimicmotion(*short_args, steps=steps, guidance_scale=args.guidance_scale)
            b, _ = render_mimicmotion(*short_args, steps=steps, guidance_scale=args.guidance_scale)
            determinism[backbone] = int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))
            if determinism[backbone] > 1:
                raise RuntimeError(f"{backbone} failed seeded generation determinism")

        out_dir = pub / backbone
        out_dir.mkdir(parents=True, exist_ok=True)
        for unit in units:
            u = unit_inputs[unit]
            size = far_size if unit.endswith("_far") else DEFAULT_SIZE
            render_args = (mm_pipe, u["ref_crop"], u["smooth_poses"], u["seed"])
            render_kwargs: dict[str, Any] = {"steps": steps, "guidance_scale": args.guidance_scale, "size": size}
            if args.acceleration_sweep:
                print(f"{stage_name}: {backbone}/{unit} render", flush=True)
            crops, render_s = render_mimicmotion(*render_args, **render_kwargs)
            if stage_name == "smoke" and args.acceleration_sweep:
                print(f"{stage_name}: {backbone}/{unit} determinism repeat", flush=True)
                repeated, _ = render_mimicmotion(*render_args, **render_kwargs)
                key = f"{backbone}/{unit}"
                determinism[key] = int(np.max(np.abs(crops.astype(np.int16) - repeated.astype(np.int16))))

            if crops.shape != (args.frames, OUT_H, OUT_W, 3) or crops.dtype != np.uint8:
                raise ValueError(f"{backbone}/{unit} returned invalid crops")
            distinct = len({hashlib.sha256(c.tobytes()).hexdigest() for c in crops})
            check_render(args.frames, render_s, distinct)
            npz_path = out_dir / f"{unit}.npz"
            np.savez_compressed(npz_path, t=u["ticks"], box=u["boxes"], crops=crops)
            run_records.append(
                {
                    "backbone": backbone,
                    "unit": unit,
                    "frames": args.frames,
                    "seed": u["seed"],
                    "steps": steps,
                    "infer_width": size[0],
                    "infer_height": size[1],
                    "render_seconds": render_s,
                    "sec_per_frame": render_s / args.frames,
                    "distinct_frames": distinct,
                    "timing_contaminated": timing_contaminated,
                    "npz_relpath": f"{backbone}/{unit}.npz",
                    "npz_sha256": sha256(npz_path),
                }
            )

    del mm_pipe
    gc.collect()
    torch.cuda.empty_cache()

    inference_config: dict[str, Any] = {
        "out_width": OUT_W,
        "out_height": OUT_H,
        "guidance_scale": args.guidance_scale,
        "noise_aug_strength": 0.0,
        "fps": 7,
        "decode_chunk_size": 8,
        "dtype": "float16",
    }
    if not args.acceleration_sweep:
        inference_config.update(
            infer_width=INFER_W,
            infer_height=INFER_H,
            steps=LORA_OPERATING_POINTS if lora_path else args.steps,
        )
    summary = {
        "event": args.event,
        "stage": stage_name,
        "frames": args.frames,
        "units": units,
        "device": torch.cuda.get_device_name(0),
        "gpu_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "timing_contaminated": timing_contaminated,
        "model_load_seconds": dict.fromkeys(configs, load_s),
        "determinism_max_abs_diff": determinism,
        "inference_config": inference_config,
        **({"lora_sha256": lora_sha256, "lora_merged": True} if lora_path else {}),
        "carrier_sha256": args.carrier_sha256,
        "mm_tar_sha256": mm_tar_sha256,
        "ddim30_48f_seconds_ref": DDIM30_48F_SECONDS,
        "records": run_records,
    }
    if args.acceleration_sweep:
        point_path = scratch / f"{args.sweep_point}.json"
        point_path.write_text(json.dumps(summary) + "\n")
    else:
        publish_summary(summary, stage, pub)


def run_acceleration_sweep() -> None:
    stage = Path(os.environ["PS_STAGE_DIR"])
    scratch = Path(os.environ["PS_SCRATCH_DIR"])
    command = [sys.executable, "-X", "faulthandler", "-m", "experiments.tennis.tomm_backbone_mimicmotion_generate", *sys.argv[1:]]
    results = []
    for point in ACCEL_CONFIGS:
        context = subprocess.run([*command, "--sweep-point", point], check=False)
        if context.returncode != 0:
            raise RuntimeError(f"{point} child process exited with {context.returncode}")
        results.append(json.loads((scratch / f"{point}.json").read_text()))

    summary = {
        **results[0],
        "gpu_peak_mib": max(result["gpu_peak_mib"] for result in results),
        "model_load_seconds": {name: seconds for result in results for name, seconds in result["model_load_seconds"].items()},
        "determinism_max_abs_diff": {name: diff for result in results for name, diff in result["determinism_max_abs_diff"].items()},
        "records": [record for result in results for record in result["records"]],
    }
    publish_summary(summary, stage, scratch / "publish")


def publish_summary(summary: dict[str, Any], stage: Path, pub: Path) -> None:
    text = json.dumps(summary, indent=2) + "\n"
    (pub / "multi_backbone_summary.json").write_text(text)
    (stage / "multi_backbone_summary.json").write_text(text)

    archive = stage / "published.tar"
    tmp = stage / ".mb-mm-published.tar"
    with tarfile.open(tmp, "x") as tf:
        tf.add(pub, arcname="publish")
    tmp.rename(archive)


def check_render(frames: int, render_seconds: float, distinct_frames: int) -> None:
    if distinct_frames < frames - 1 or not math.isfinite(render_seconds) or render_seconds <= 0:
        raise ValueError(f"invalid render: {distinct_frames}/{frames} distinct frames in {render_seconds} s")


def validate(args: argparse.Namespace) -> None:
    stage = Path(os.environ["PS_STAGE_DIR"])
    stage_name = os.environ["PS_STAGE"]
    expected = {"smoke": 16, "full": 48}[stage_name]
    data = json.loads((stage / "multi_backbone_summary.json").read_text())
    assert data["frames"] == expected
    records = data["records"]
    if args.acceleration_sweep:
        configs: dict[str, tuple[int, tuple[int, int]]] = ACCEL_CONFIGS
    elif args.lora:
        configs = {name: (s, DEFAULT_SIZE) for name, s in LORA_OPERATING_POINTS.items()}
    else:
        configs = {BACKBONE_NAME: (args.steps, DEFAULT_SIZE)}
    backbones = set(configs)
    units = [u.strip() for u in args.units.split(",") if u.strip()]
    if stage_name == "smoke" and not args.acceleration_sweep:
        units = units[:1]
    expected_pairs = {(name, unit) for name in configs for unit in units}
    assert len(records) == len(expected_pairs)
    assert {(r["backbone"], r["unit"]) for r in records} == expected_pairs
    assert data["carrier_sha256"] == args.carrier_sha256
    assert data["timing_contaminated"] is False
    if args.acceleration_sweep or args.lora:
        execution = json.loads((stage / "execution.json").read_text())
        assert execution["gpu_sharing"]["mode"] == "exclusive"
        assert execution["timing_contaminated"] is False
        assert data["device"] == "NVIDIA RTX 6000 Ada Generation"
        assert 0 < data["gpu_peak_mib"] <= 32000
    if args.acceleration_sweep:
        assert data["mm_tar_sha256"] == args.mm_tar_sha256
    if args.lora:
        assert data["lora_sha256"] == sha256(args.lora)
        assert data["inference_config"]["steps"] == LORA_OPERATING_POINTS
    for r in records:
        steps, far_size = configs[r["backbone"]]
        expected_size = far_size if r["unit"].endswith("_far") else DEFAULT_SIZE
        assert (r["infer_width"], r["infer_height"]) == expected_size
        assert r["steps"] == steps
        assert r["frames"] == expected
        check_render(expected, r["render_seconds"], r["distinct_frames"])
        assert r["timing_contaminated"] is False
    if stage_name == "smoke":
        determinism = data["determinism_max_abs_diff"]
        keys = {f"{name}/{unit}" for name, unit in expected_pairs} if args.acceleration_sweep else backbones
        assert set(determinism) == keys
        for name, diff in determinism.items():
            assert 0 <= diff <= 1, f"determinism failed for {name}: max_abs_diff={diff}"
    Path(os.environ["PS_VALIDATION_PATH"]).write_text(
        json.dumps(
            {
                "passed": True,
                "checks": {
                    "frames": expected,
                    "backbones": sorted(backbones),
                    "records": len(records),
                    "cuda_device": data["device"],
                    "gpu_peak_mib": data["gpu_peak_mib"],
                    "determinism_max_abs_diff": data["determinism_max_abs_diff"],
                    "archive_sha256": sha256(stage / "published.tar"),
                },
                "timing_contaminated": data["timing_contaminated"],
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carrier", type=Path, required=True)
    p.add_argument("--mm-tar", type=Path, required=True)
    p.add_argument("--frames", type=int, choices=(16, 48), required=True)
    p.add_argument("--event", default="match102")
    p.add_argument("--carrier-sha256", default=CARRIER_SHA256)
    p.add_argument("--units", default="match102_near,match102_far")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--lora", type=Path, help="selected tennis adapter; render 25- and 15-step points")
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--acceleration-sweep", action="store_true")
    p.add_argument("--mm-tar-sha256")
    p.add_argument("--sweep-point", choices=ACCEL_CONFIGS, help=argparse.SUPPRESS)
    p.add_argument("--validate", action="store_true")
    if sys.argv[1:] == ["--validate"]:
        stage = Path(os.environ["PS_STAGE_DIR"])
        argv = json.loads((stage / "dispatch.json").read_text())["command"]
        validate(p.parse_args(["--validate", *argv[3:]]))
    else:
        args = p.parse_args()
        if args.validate:
            validate(args)
        elif args.acceleration_sweep and args.sweep_point is None:
            run_acceleration_sweep()
        else:
            run_ablation(args)


if __name__ == "__main__":
    main()
