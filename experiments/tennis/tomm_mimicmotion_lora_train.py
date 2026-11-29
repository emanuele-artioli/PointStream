"""Train rank-16 attention LoRA on MimicMotion clips; never downloads models.

Manifest: {"records": [{"split": "train"|"dev", "path": "clip.npz"}, ...]}.
Paths are relative to the manifest; NPZ keys are rgb and pose, both uint8
(16, 768, 512, 3). Pose channels already use MimicMotion's RGB convention.
The adapter is PEFT-format safetensors, consumable with :func:`load_lora`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import tarfile
import tempfile
import time
from typing import Any

import numpy as np

RANK = 16
TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
SHAPE = (16, 768, 512, 3)


def manifest_records(path: Path) -> dict[str, list[Path]]:
    data = json.loads(path.read_text())
    records: dict[str, list[Path]] = {"train": [], "dev": []}
    for row in data["records"]:
        split = row["split"]
        if split not in records:
            raise ValueError(f"unknown split: {split}")
        clip = (path.parent / row["path"]).resolve()
        if not clip.is_file():
            raise FileNotFoundError(clip)
        records[split].append(clip)
    if not all(records.values()):
        raise ValueError("manifest requires nonempty train and dev splits")
    if set(records["train"]) & set(records["dev"]):
        raise ValueError("train and dev paths overlap")
    return records


def read_clip(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        rgb, pose = data["rgb"], data["pose"]
    if rgb.shape != SHAPE or pose.shape != SHAPE or rgb.dtype != np.uint8 or pose.dtype != np.uint8:
        raise ValueError(f"{path}: expected uint8 rgb and pose of shape {SHAPE}")
    return rgb, pose


def add_lora(unet: Any) -> None:
    from peft import LoraConfig, inject_adapter_in_model

    unet.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian", target_modules=TARGETS), unet)
    names = [n for n, p in unet.named_parameters() if p.requires_grad]
    if not names or any("lora_" not in n for n in names):
        raise RuntimeError("unexpected trainable UNet parameters")
    if not any("temporal" in n for n in names) or not any("temporal" not in n for n in names):
        raise RuntimeError("LoRA did not attach to both spatial and temporal attention")
    # Trainable weights and optimizer moments remain fp32, frozen weights stay low precision.
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()


def load_lora(unet: Any, path: Path, *, merge: bool = False) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    add_lora(unet)
    state = load_file(str(path), device="cpu")
    result = set_peft_model_state_dict(unet, state)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise ValueError(f"unexpected adapter keys: {unexpected}")
    from peft import get_peft_model_state_dict

    expected = set(get_peft_model_state_dict(unet))
    if set(state) != expected:
        raise ValueError(f"adapter key mismatch: missing={sorted(expected - set(state))}")
    if merge:
        import torch
        from peft.tuners.lora import LoraLayer

        layers = [module for module in unet.modules() if isinstance(module, LoraLayer)]
        if not layers:
            raise ValueError("no LoRA layers to merge")
        with torch.no_grad():
            for layer in layers:
                layer.merge(safe_merge=True)
        if not all(layer.merged for layer in layers):
            raise RuntimeError("adapter merge incomplete")


def save_adapter(unet: Any, path: Path) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    state = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    save_file(state, str(path))


def conditioning(pipe: Any, rgb: np.ndarray, pose: np.ndarray, dtype: Any) -> tuple[Any, ...]:
    """Encode each frozen conditioning once; cached tensors are kept on CPU."""
    import torch
    from PIL import Image

    device = torch.device("cuda")
    pixels = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device=device, dtype=dtype) / 127.5 - 1
    pose = np.concatenate([pose[:1], pose], axis=0)
    pose_pixels = torch.from_numpy(pose.copy()).permute(0, 3, 1, 2).to(device=device, dtype=dtype) / 127.5 - 1
    with torch.no_grad():
        # Mode matches upstream reference encoding; batching avoids 17 encoder launches.
        encoded = torch.cat([pipe.vae.encode(chunk).latent_dist.mode() for chunk in pixels.split(2)])
        latents = torch.cat([encoded[:1], encoded]).unsqueeze(0) * pipe.vae.config.scaling_factor
        ref_latent = encoded[:1].unsqueeze(1).expand(-1, 17, -1, -1, -1)
        embeddings = pipe._encode_image([Image.fromarray(rgb[0])], device, 1, False)
        pose_latents = pipe.pose_net(pose_pixels)
        ids = pipe._get_add_time_ids(6, 127, 0.0, dtype, 1, 1, False).to(device)
    return tuple(x.detach().cpu() for x in (latents, ref_latent, embeddings, pose_latents, ids))


def loss_for_clip(pipe: Any, cached: tuple[Any, ...], generator: Any, dtype: Any) -> Any:
    import torch

    device = torch.device("cuda")
    latents, ref_latent, embeddings, pose_latents, ids = (x.to(device) for x in cached)
    # SVD EDM training: sigma ~ lognormal(-1.2, 1.2), v-prediction.
    sigma = (torch.randn((), device=device, generator=generator) * 1.2 - 1.2).exp()
    noise = torch.randn(latents.shape, generator=generator, device=device, dtype=latents.dtype)
    noisy = latents + sigma * noise
    scaled = noisy / torch.sqrt(sigma.square() + 1)
    timestep = 0.25 * sigma.log()
    model_input = torch.cat([scaled, ref_latent], dim=2)
    model_input.requires_grad_(True)
    with torch.autocast("cuda", dtype=dtype):
        pred = pipe.unet(model_input, timestep, encoder_hidden_states=embeddings,
                         added_time_ids=ids, pose_latents=pose_latents,
                         image_only_indicator=False, return_dict=False)[0]
    denoised = pred.float() * (-sigma / torch.sqrt(sigma.square() + 1)) + noisy.float() / (sigma.square() + 1)
    return (((denoised - latents.float()) ** 2) * ((sigma.square() + 1) / sigma.square())).mean()


def timing_summary(durations: list[float]) -> dict[str, float | int]:
    if not durations:
        return {"count": 0}
    ordered = sorted(durations)
    return {"count": len(ordered), "median_seconds": statistics.median(ordered),
            "p95_seconds": ordered[math.ceil(len(ordered) * 0.95) - 1], "max_seconds": ordered[-1]}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(pipe: Any, optimizer: Any, step: int, output: Path, signature: dict[str, Any]) -> Path:
    import torch

    root = Path(os.environ.get("PS_CHECKPOINT_DIR", str(output)))
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step-{step:06d}"
    dest = root / f".step-{step:06d}.incomplete"
    if final.exists():
        raise FileExistsError(final)
    dest.mkdir(exist_ok=False)
    save_adapter(pipe.unet, dest / "adapter.safetensors")
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(), "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(), "signature": signature}, dest / "state.pt")
    (dest / "complete.json").write_text(json.dumps({"step": step, "adapter_sha256": sha(dest / "adapter.safetensors"), "eligible_for_main": os.environ.get("PS_STAGE") != "smoke"}) + "\n")
    dest.rename(final)
    if root.resolve() != output.resolve():
        # Both are on scratch; hard links avoid storing large optimizer states twice.
        shutil.copytree(final, output / final.name, copy_function=os.link)
    return output / final.name


def validate(output: Path) -> None:
    report = json.loads((output / "report.json").read_text())
    losses = report["losses"]
    if not losses or len(losses) != report["steps"] - report["start_step"] or not all(math.isfinite(x) and x > 0 for x in losses):
        raise ValueError("expected finite positive training losses for every step")
    if os.environ.get("PS_STAGE") == "smoke" and report["steps"] - report["start_step"] != 10:
        raise ValueError("smoke requires ten incremental training steps")
    if max(losses) > 100 * min(losses) or not report["nonzero_gradient"]:
        raise ValueError("unstable loss or absent gradient")
    if (not math.isfinite(report["initial_dev_loss"]) or report["initial_dev_loss"] <= 0
            or not math.isfinite(report["dev_loss"]) or report["dev_loss"] <= 0
            or report["dev_loss"] > 10 * report["initial_dev_loss"]):
        raise ValueError("invalid fixed dev loss")
    if report["peak_bytes"] >= 36 * 2**30:
        raise ValueError("peak GPU memory reached 36 GiB")
    if report["adapter_roundtrip_exact"] is not True:
        raise ValueError("LoRA checkpoint tensor round-trip failed")
    if report["reload_max_abs_diff"] > 1:
        raise ValueError(f"seeded production render difference: {report['reload_max_abs_diff']} > 1")
    if report["gpu_capability"] != [8, 9] or not report["checkpoint"].startswith("step-"):
        raise ValueError("Ada GPU or checkpoint missing")
    ckpt = output / report["checkpoint"]
    receipt = json.loads((ckpt / "complete.json").read_text())
    if receipt["adapter_sha256"] != sha(ckpt / "adapter.safetensors") or not (ckpt / "state.pt").is_file():
        raise ValueError("incomplete or corrupt checkpoint")
    from safetensors.torch import load_file
    import torch

    tensors = load_file(str(ckpt / "adapter.safetensors"))
    if not tensors or not all(torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("invalid adapter tensors")
    if not any(torch.count_nonzero(t).item() for k, t in tensors.items() if "lora_B" in k):
        raise ValueError("adapter contains no learned updates")
    if os.environ.get("PS_STAGE") == "smoke" and os.environ.get("PS_VALIDATION_PATH"):
        Path(os.environ["PS_VALIDATION_PATH"]).write_text(json.dumps({"passed": True, "checks": {"checkpoint": report["checkpoint"], "steps": report["steps"], "dev_loss": report["dev_loss"], "peak_bytes": report["peak_bytes"], "adapter_roundtrip_exact": report["adapter_roundtrip_exact"], "reload_max_abs_diff": report["reload_max_abs_diff"]}}) + "\n")
    print("validation passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dataset", type=Path, help="staged extracted root containing manifest.json")
    parser.add_argument("--mm-tar", type=Path)
    scratch_default = os.environ.get("PS_SCRATCH_DIR")
    parser.add_argument("--output", type=Path, default=Path(scratch_default) / "publish" if scratch_default else None)
    parser.add_argument("--scratch", type=Path, default=Path(scratch_default) if scratch_default else None)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-seconds", type=int, default=2400, help="stage deadline; reserve time for checkpoint and validation")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        stage = os.environ.get("PS_STAGE_DIR")
        if stage:
            archive = Path(stage) / "published.tar"
            local_root = Path(os.environ["TMPDIR"])
            with tempfile.TemporaryDirectory(dir=local_root) as tmp:
                with tarfile.open(archive) as tf:
                    tf.extractall(tmp, filter="data")
                validate(Path(tmp) / "publish")
        else:
            if args.output is None:
                parser.error("--output is required outside fleet validation")
            validate(args.output)
        return
    if args.dataset:
        if args.manifest:
            parser.error("choose --dataset or --manifest")
        args.manifest = args.dataset / "manifest.json"
    if args.manifest is None or args.mm_tar is None or args.scratch is None or args.output is None or args.steps < 1 or args.lr <= 0 or args.max_seconds < 1:
        parser.error("--manifest, --mm-tar, positive --steps and --lr required")
    train(args)


def train(args: argparse.Namespace) -> None:
    import torch
    import diffusers
    import peft
    from experiments.tennis.tomm_backbone_mimicmotion_generate import build_mimicmotion_pipeline

    if torch.__version__ != "2.7.0+cu128" or diffusers.__version__ != "0.30.3" or peft.__version__ != "0.18.0":
        raise RuntimeError(f"unexpected versions: torch={torch.__version__}, diffusers={diffusers.__version__}, peft={peft.__version__}")

    deadline = time.monotonic() + args.max_seconds
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("training requires CUDA on Ada (compute capability 8.9)")
    requested_mib = int(os.environ.get("PS_GPU_MEMORY_LIMIT_MIB", str(36 * 1024)))
    if requested_mib <= 0:
        raise ValueError("PS_GPU_MEMORY_LIMIT_MIB must be positive")
    cap_bytes = min(requested_mib * 2**20, 36 * 2**30)
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_bytes / total_bytes), 0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA support required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    records = manifest_records(args.manifest)
    # Bind resume to exact training data and model bytes, not just path names.
    signature = {"manifest": sha(args.manifest), "mm_tar": sha(args.mm_tar), "lr": args.lr, "seed": args.seed,
                 "clips": {split: [sha(p) for p in paths] for split, paths in records.items()}}
    if not args.resume and int(os.environ.get("PS_ATTEMPT", "1")) > 1:
        checkpoint_root = os.environ.get("PS_CHECKPOINT_DIR")
        if not checkpoint_root:
            raise RuntimeError("fleet resume requires PS_CHECKPOINT_DIR")
        args.resume = Path(checkpoint_root)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(args.output.iterdir()):
        raise FileExistsError("output directory must be empty unless resuming")
    pipe = build_mimicmotion_pipeline(args.mm_tar, args.scratch, "cuda", patch_geglu=False)
    if pipe.scheduler.config.prediction_type != "v_prediction" or pipe.scheduler.config.timestep_type != "continuous":
        raise RuntimeError("expected continuous SVD v-prediction Euler scheduler")
    dtype = torch.bfloat16
    for component in (pipe.vae, pipe.image_encoder, pipe.pose_net, pipe.unet):
        component.requires_grad_(False).to(device="cuda", dtype=dtype).eval()
    if args.resume:
        if not (args.resume / "adapter.safetensors").exists():
            roots = [args.resume, args.resume / "publish"]
            candidates = sorted(p for root in roots if root.exists() for p in root.glob("step-*") if (p / "complete.json").exists())
            if not candidates:
                raise ValueError("no complete checkpoint found under --resume")
            args.resume = candidates[-1]
        load_lora(pipe.unet, args.resume / "adapter.safetensors")
    else:
        add_lora(pipe.unet)
    pipe.unet.train()
    pipe.unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW([p for p in pipe.unet.parameters() if p.requires_grad], lr=args.lr)
    start = 0
    if args.resume:
        receipt = json.loads((args.resume / "complete.json").read_text())
        if not receipt.get("eligible_for_main", False) and not (os.environ.get("PS_STAGE") == "smoke" and int(os.environ.get("PS_ATTEMPT", "1")) > 1):
            raise ValueError("smoke checkpoints are not eligible for main training or a new smoke")
        if receipt["adapter_sha256"] != sha(args.resume / "adapter.safetensors"):
            raise ValueError("adapter checksum mismatch")
        state = torch.load(args.resume / "state.pt", map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("resume inputs or hyperparameters changed")
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        start = state["step"]
    if os.environ.get("PS_STAGE") == "smoke":
        if args.steps != 10:
            raise ValueError("fleet smoke requires --steps 10")
        args.steps += start
    if args.steps <= start:
        raise ValueError("--steps is the total target and must exceed checkpoint step")
    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    nonzero = False
    cache: dict[Path, tuple[Any, ...]] = {}
    def get_cached(path: Path) -> tuple[Any, ...]:
        if path not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[path] = conditioning(pipe, *read_clip(path), dtype)
        return cache[path]

    dev = get_cached(records["dev"][0])
    pipe.unet.eval()
    with torch.no_grad():
        initial_dev_loss = float(loss_for_clip(pipe, dev, torch.Generator(device="cuda").manual_seed(args.seed + 1), dtype))
    pipe.unet.train()
    last_step_seconds = 0.0
    durations: list[float] = []
    last_progress = 0.0
    for step in range(start + 1, args.steps + 1):
        reserve = max(30.0, 2 * last_step_seconds) if os.environ.get("PS_STAGE") == "smoke" else max(180.0, 2 * last_step_seconds)
        if time.monotonic() + reserve >= deadline:
            if step - 1 > start and (step - 1) % 500 != 0:
                save_checkpoint(pipe, optimizer, step - 1, args.output, signature)
            terminal = {"reason": "deadline_reserve", "completed_step": step - 1, "timing": timing_summary(durations)}
            if os.environ.get("PS_STAGE_DIR"):
                (Path(os.environ["PS_STAGE_DIR"]) / "training_status.json").write_text(json.dumps(terminal) + "\n")
            print(f"stage deadline approaching; stopped after step {step - 1}; resume from latest complete checkpoint")
            raise SystemExit(2)
        step_started = time.monotonic()
        clip = records["train"][random.randrange(len(records["train"]))]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for_clip(pipe, get_cached(clip), None, dtype)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        loss.backward()
        grads = [p.grad for p in pipe.unet.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all().item():
            raise RuntimeError(f"missing or nonfinite gradients at step {step}")
        nonzero |= bool(torch.stack([torch.count_nonzero(g) for g in grads]).sum().item())
        torch.nn.utils.clip_grad_norm_([p for p in pipe.unet.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        last_step_seconds = time.monotonic() - step_started
        durations.append(last_step_seconds)
        if os.environ.get("PS_STAGE_DIR") and (step == start + 1 or step == args.steps or time.monotonic() - last_progress >= 30):
            from experiments.jobs.monitor import publish_progress
            publish_progress(os.environ.get("PS_STAGE", "training"), step)
            last_progress = time.monotonic()
        if step % 500 == 0 or step == args.steps:
            checkpoint = save_checkpoint(pipe, optimizer, step, args.output, signature)
    pipe.unet.eval()
    # The same fixed clip and noise probe before/after training.
    with torch.no_grad():
        dev_loss = float(loss_for_clip(pipe, dev, torch.Generator(device="cuda").manual_seed(args.seed + 1), dtype))
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_path = checkpoint / "adapter.safetensors"
    saved = load_file(str(adapter_path), device="cpu")
    live = get_peft_model_state_dict(pipe.unet)
    if set(saved) != set(live) or any(not torch.equal(saved[k], v.detach().cpu()) for k, v in live.items()):
        raise ValueError("serialized LoRA tensors differ from the trained adapter")
    del live
    # Restore into the original FP32 trainable adapter parameters before releasing the training model.
    with torch.no_grad():
        for name, parameter in pipe.unet.named_parameters():
            if "lora_" in name:
                parameter.zero_()
    restored = set_peft_model_state_dict(pipe.unet, saved)
    if restored.unexpected_keys or any("lora_" in key for key in restored.missing_keys):
        raise ValueError("incomplete LoRA checkpoint restoration")
    live = get_peft_model_state_dict(pipe.unet)
    if set(saved) != set(live) or any(not torch.equal(saved[k], v.detach().cpu()) for k, v in live.items()):
        raise ValueError("reloaded LoRA tensors differ from the saved adapter")

    # Exercise the production FP16 base and merged adapter in a fresh pipeline.
    # Converting the BF16 training base in-place would round the frozen weights twice.
    del live, saved, optimizer, grads, loss
    pipe = None
    gc.collect()
    torch.cuda.empty_cache()
    from experiments.tennis.tomm_backbone_mimicmotion_generate import render_mimicmotion

    inference = build_mimicmotion_pipeline(args.mm_tar, args.scratch, "cuda")
    load_lora(inference.unet, adapter_path, merge=True)
    inference.unet.eval()
    rgb, pose = read_clip(records["dev"][0])
    before, _ = render_mimicmotion(inference, rgb[0], pose[:4], args.seed, pose_in_mimicmotion_rgb=True)
    after, _ = render_mimicmotion(inference, rgb[0], pose[:4], args.seed, pose_in_mimicmotion_rgb=True)
    diff = int(np.abs(before.astype(np.int16) - after.astype(np.int16)).max())
    report = {"steps": args.steps, "start_step": start, "losses": losses, "nonzero_gradient": nonzero, "dev_loss": dev_loss, "initial_dev_loss": initial_dev_loss,
              "peak_bytes": torch.cuda.max_memory_reserved(), "allocator_cap_bytes": cap_bytes, "gpu_name": torch.cuda.get_device_name(), "gpu_capability": list(torch.cuda.get_device_capability()),
              "adapter_roundtrip_exact": True, "reload_max_abs_diff": diff, "checkpoint": checkpoint.name, "signature": signature,
              "timing": timing_summary(durations), "reason": "completed"}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    validate(args.output)
    if os.environ.get("PS_STAGE_DIR"):
        stage = Path(os.environ["PS_STAGE_DIR"])
        (stage / "training_status.json").write_text(json.dumps({"reason": "completed", "completed_step": args.steps, "timing": timing_summary(durations)}) + "\n")


if __name__ == "__main__":
    main()
