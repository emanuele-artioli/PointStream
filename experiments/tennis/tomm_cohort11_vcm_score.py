"""Unified 11-match prospective evaluation: Human Quality (DISTS) + 3-Task VCM (Pose OKS, Mask IoU, Ball) + Wilcoxon & Bootstrap CIs."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/experiments/test-crop-joint-20261122"))

from experiments.tennis import common_player_packet as packet  # noqa: E402
from experiments.tennis import k6b, tomm_mls_appearance as appearance  # noqa: E402
from experiments.tennis.k4b_pose import player_masks  # noqa: E402
from experiments.tennis.tomm_cohort11_carriers import read_source_frames, uniform_ticks  # noqa: E402
from experiments.tennis.tomm_multi_backbone_score import coco_oks, detect_yolo_pose, match_yolo_pose  # noqa: E402
from experiments.tennis.tomm_realtime_warp_native240 import (  # noqa: E402
    compute_mls_similarity_maps_step,
    decode_ivf_to_canvas,
)
from experiments.tennis.tomm_v5_pareto_pilot import smooth_keypoints  # noqa: E402
from experiments.tennis.tomm_warp_v2_pilot import (  # noqa: E402
    _crop_from_canvas,
    _paste_soft_alpha,
    extract_ref_alpha_from_base,
)
from src.codecs import quality, svtav1  # noqa: E402
from src.segmentation.masks import ClipMasks  # noqa: E402

TOTAL = 240
ZERO_GAP_MATCHES = {"match102", "match127", "match105", "match107", "match104", "match130", "match126"}


def crop_tensor_rgb(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def compute_dists(dists_metric: Any, pred_rgb: np.ndarray, ref_rgb: np.ndarray, device: torch.device) -> float:
    if pred_rgb.shape != ref_rgb.shape:
        pred_rgb = cv2.resize(pred_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    with torch.no_grad():
        val = dists_metric(crop_tensor_rgb(pred_rgb).to(device), crop_tensor_rgb(ref_rgb).to(device))
    return float(val.mean().item())


def compute_lpips(lpips_metric: Any, a_rgb: np.ndarray, b_rgb: np.ndarray, device: torch.device) -> float:
    if a_rgb.shape != b_rgb.shape:
        a_rgb = cv2.resize(a_rgb, (b_rgb.shape[1], b_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    with torch.no_grad():
        val = lpips_metric(
            crop_tensor_rgb(a_rgb).to(device) * 2.0 - 1.0,
            crop_tensor_rgb(b_rgb).to(device) * 2.0 - 1.0,
        )
    return float(val.mean().item())


def decode_svtav1_matched(
    rate_tar: Path, budget_kbps: float, fps: Fraction, work_dir: Path
) -> tuple[list[np.ndarray], str, float]:
    """Select the highest-rate SVT-AV1 arm <= budget_kbps * 1.05 (or lowest available) and decode to 1080p RGB."""
    duration_s = float(TOTAL) / float(fps)
    with tarfile.open(rate_tar) as tf:
        ivfs = [m for m in tf.getmembers() if m.name.endswith(".ivf") and m.isfile()]
        candidates = []
        for m in ivfs:
            kbps = (m.size * 8.0) / (duration_s * 1000.0)
            arm = Path(m.name).stem
            candidates.append((kbps, arm, m))
        candidates.sort(key=lambda x: x[0])
        affordable = [c for c in candidates if c[0] <= budget_kbps * 1.05]
        chosen = affordable[-1] if affordable else candidates[0]
        kbps, arm, member = chosen
        fobj = tf.extractfile(member)
        assert fobj is not None
        ivf_path = work_dir / f"av1_{arm}.ivf"
        ivf_path.write_bytes(fobj.read())

    ff = svtav1.tool("ffmpeg")["path"]
    raw_path = work_dir / f"av1_{arm}.rgb"
    subprocess.run(
        [
            ff, "-nostdin", "-v", "error", "-threads", "4",
            "-i", str(ivf_path),
            "-vf", "scale=1920:1080:flags=bicubic",
            "-pix_fmt", "rgb24",
            "-frames:v", str(TOTAL),
            "-f", "rawvideo", "-y", str(raw_path),
        ],
        check=True,
        timeout=180,
    )
    arr = np.fromfile(raw_path, dtype=np.uint8).reshape(TOTAL, 1080, 1920, 3)
    frames = [arr[t].copy() for t in range(TOTAL)]
    raw_path.unlink(missing_ok=True)
    ivf_path.unlink(missing_ok=True)
    return frames, arm, round(kbps, 3)


def decode_dcvc_matched(
    q36_tar: Path | None, q24_tar: Path, budget_kbps: float, fps: Fraction, work_dir: Path
) -> tuple[list[np.ndarray], str, float]:
    """Select the DCVC-UF arm (q36 or q24) closest to budget_kbps and decode 480x272 YUV420p -> 1080p RGB."""
    duration_s = float(TOTAL) / float(fps)
    options = []
    for label, tpath in (("q36", q36_tar), ("q24", q24_tar)):
        if tpath is None or not tpath.exists():
            continue
        with tarfile.open(tpath) as tf:
            psdc = tf.getmember("publish/stream.psdc")
            kbps = (psdc.size * 8.0) / (duration_s * 1000.0)
            options.append((kbps, label, tpath))
    options.sort(key=lambda x: x[0])
    affordable = [o for o in options if o[0] <= budget_kbps * 1.15]
    chosen = affordable[-1] if affordable else options[0]
    kbps, label, tpath = chosen

    with tarfile.open(tpath) as tf:
        yuv_obj = tf.extractfile("publish/decoded.yuv")
        assert yuv_obj is not None
        raw = yuv_obj.read()
    # 480x272 YUV420p: 480 * 272 * 3 // 2 bytes per frame = 195840
    frame_bytes = 480 * 272 * 3 // 2
    n_avail = len(raw) // frame_bytes
    assert n_avail >= TOTAL, f"Expected {TOTAL} frames in {tpath}, got {n_avail}"
    yuv_arr = np.frombuffer(raw[: TOTAL * frame_bytes], dtype=np.uint8).reshape(TOTAL, 272 * 3 // 2, 480)
    frames = [
        cv2.resize(cv2.cvtColor(yuv_arr[t], cv2.COLOR_YUV2RGB_I420), (1920, 1080), interpolation=cv2.INTER_CUBIC)
        for t in range(TOTAL)
    ]
    return frames, f"dcvc-480-{label}", round(kbps, 3)


def reconstruct_mls_k3_canvases(
    carrier_bytes: bytes, views_npz: Path, work_dir: Path, needed_ticks: set[int]
) -> tuple[dict[int, np.ndarray], dict[str, dict[str, Any]]]:
    """Reconstruct exact MLS K=3 1080p RGB canvases at needed_ticks from carrier + extra views."""
    work_dir.mkdir(parents=True, exist_ok=True)
    sections, _, decoded = packet.unpack(carrier_bytes)
    profile = packet._embedded_profile(carrier_bytes)
    roles = list(profile["order"])
    base_frames, _ = decode_ivf_to_canvas(sections["base"], 160, 96, 1920, 1080, TOTAL, work_dir)

    unit_inputs: dict[str, dict[str, Any]] = {}
    for role in roles:
        run_data = decoded[role][0]
        kp = np.asarray(run_data["kp"][:TOTAL], dtype=np.float32)
        smooth_kp = smooth_keypoints(kp)
        boxes = k6b.run_boxes(list(smooth_kp))
        unit_inputs[role] = {
            "kp": kp,
            "smooth_kp": smooth_kp,
            "boxes": boxes,
            "ref_crop": np.asarray(run_data["reference"], dtype=np.uint8),
            "reference_box": np.asarray(run_data["reference_box"], dtype=np.float64),
        }

    z = np.load(views_npz, allow_pickle=False)
    ref_images: dict[str, list[np.ndarray]] = {}
    ref_alphas: dict[str, list[np.ndarray]] = {}
    ref_kps: dict[str, list[np.ndarray]] = {}
    choices: dict[str, list[int]] = {}
    for role in roles:
        inp = unit_inputs[role]
        role_key = "far" if role.endswith("_far") or role == roles[0] else "near"
        ex_ticks = [int(x) for x in z[f"{role_key}_ticks"]]
        ex_imgs = z[f"{role_key}_images"]
        box0 = inp["reference_box"]
        pose0 = k6b.to_crop(inp["smooth_kp"][0], box0)
        ref_images[role] = [inp["ref_crop"]]
        ref_kps[role] = [pose0]
        ref_alphas[role] = [extract_ref_alpha_from_base(inp["ref_crop"], base_frames[0], box0, pose0)]
        ticks_all = [0]
        for idx, tk in enumerate(ex_ticks):
            rbox = np.asarray(k6b.int_box(inp["boxes"][tk]), dtype=np.float64)
            rpose = k6b.to_crop(inp["smooth_kp"][tk], rbox)
            ticks_all.append(tk)
            ref_images[role].append(ex_imgs[idx])
            ref_kps[role].append(rpose)
            ref_alphas[role].append(extract_ref_alpha_from_base(ex_imgs[idx], base_frames[0], rbox, rpose))
        choices[role] = appearance.view_schedule(inp["kp"], ticks_all)[:TOTAL]

    canvases: dict[int, np.ndarray] = {}
    for t in sorted(needed_ticks):
        canvas = base_frames[t].copy()
        for role in reversed(roles):
            inp = unit_inputs[role]
            slot = choices[role][t]
            ref_crop = ref_images[role][slot]
            h, w = ref_crop.shape[:2]
            dst_kp = k6b.to_crop(inp["smooth_kp"][t], inp["boxes"][t])
            maps = compute_mls_similarity_maps_step(h, w, ref_kps[role][slot], dst_kp, step=8)
            if maps is None:
                warped_rgb = ref_crop.copy()
                warped_alpha = ref_alphas[role][slot].copy()
            else:
                mx, my = maps
                warped_rgb = cv2.remap(ref_crop, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                warped_alpha = cv2.remap(
                    ref_alphas[role][slot],
                    mx,
                    my,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0.0,),
                )
            _paste_soft_alpha(canvas, warped_rgb, warped_alpha, inp["boxes"][t])
        canvases[t] = canvas
    return canvases, unit_inputs


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int(np.count_nonzero(pred & gt))
    union = int(np.count_nonzero(pred | gt))
    return float(inter) / float(union) if union > 0 else 0.0


def score_yolo_seg_frame(
    seg_model: YOLO, frame_rgb: np.ndarray, gt_far: np.ndarray, gt_near: np.ndarray, device: str
) -> tuple[float, float, int]:
    """Run YOLO26x-seg on a 1080p RGB frame and Hungarian-match predictions to (gt_far, gt_near)."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    res = seg_model.predict(
        bgr, imgsz=1280, conf=0.25, iou=0.7, classes=[0], retina_masks=True, device=device, verbose=False
    )[0]
    preds: list[np.ndarray] = []
    if res.masks is not None and res.masks.data is not None:
        m_arr = res.masks.data.detach().cpu().numpy()
        for k in range(m_arr.shape[0]):
            mk = m_arr[k] > 0.5
            if mk.shape != (1080, 1920):
                mk = cv2.resize(mk.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
            preds.append(mk)
    gts = [gt_far, gt_near]
    if not preds:
        return 0.0, 0.0, 0
    cost = np.zeros((2, len(preds)), dtype=np.float64)
    for gi, gm in enumerate(gts):
        for pi, pm in enumerate(preds):
            cost[gi, pi] = -mask_iou(pm, gm)
    row_ind, col_ind = linear_sum_assignment(cost)
    ious = [0.0, 0.0]
    for r, c in zip(row_ind, col_ind, strict=True):
        ious[r] = -float(cost[r, c])
    extra = max(0, len(preds) - len(row_ind))
    return ious[0], ious[1], extra


def paired_stats(a_vals: list[float], b_vals: list[float], higher_is_better: bool) -> dict[str, Any]:
    """Compute paired mean diff, relative %, win count, 10,000-resample 95% bootstrap CI, and exact Wilcoxon p."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(a)
    rng = np.random.default_rng(20261122)
    idx = rng.integers(0, n, size=(10000, n))
    boot_diff = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])
    if higher_is_better:
        wins = int(np.sum(a > b))
    else:
        wins = int(np.sum(a < b))
    if np.all(diff == 0):
        p_val = 1.0
    else:
        res = wilcoxon(a, b, alternative="two-sided", method="exact")
        p_val = float(res.pvalue)
    rel_pct = float((a.mean() - b.mean()) / max(abs(b.mean()), 1e-9) * 100.0)
    return {
        "n": n,
        "a_mean": round(float(a.mean()), 4),
        "b_mean": round(float(b.mean()), 4),
        "diff_mean": round(float(diff.mean()), 4),
        "rel_pct": round(rel_pct, 2),
        "diff_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "wins": wins,
        "wilcoxon_p_exact": float(p_val),
    }


def validate() -> None:
    stage_dir = Path(os.environ.get("PS_STAGE_DIR", "."))
    tar_path = stage_dir / "published.tar"
    if not tar_path.exists():
        raise SystemExit(f"Missing {tar_path}")
    with tarfile.open(tar_path) as tf:
        names = set(tf.getnames())
        if "publish/cohort11-summary.json" not in names:
            raise SystemExit("Missing publish/cohort11-summary.json in published.tar")
        fobj = tf.extractfile("publish/cohort11-summary.json")
        assert fobj is not None
        d = json.loads(fobj.read().decode("utf-8"))
        if not d.get("matches"):
            raise SystemExit("No matches scored")
    checks = {"matches": len(d["matches"]), "summary_present": True}
    val_path = os.environ.get("PS_VALIDATION_PATH")
    if val_path:
        Path(val_path).write_text(json.dumps({"passed": True, "checks": checks}, indent=2) + "\n")
    print(json.dumps({"passed": True, "checks": checks}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--stage1-tar", type=Path)
    parser.add_argument("--stage2-tar", type=Path)
    parser.add_argument("--mm-102-tar", type=Path)
    parser.add_argument("--mm-127-tar", type=Path)
    parser.add_argument("--mm-105-tar", type=Path)
    parser.add_argument("--vgg", type=Path)
    parser.add_argument("--alexnet", type=Path)
    parser.add_argument("--yolo-pose", type=Path)
    parser.add_argument("--yolo-seg", type=Path)
    parser.add_argument("--frames", type=int, default=48)
    scratch_default = Path(os.environ.get("PS_SCRATCH_DIR", "scratch"))
    parser.add_argument("--publish-dir", type=Path, default=scratch_default / "publish")
    parser.add_argument("--scratch-dir", type=Path, default=scratch_default)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    if args.validate:
        validate()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    args.publish_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)

    assert args.manifest is not None and args.stage1_tar is not None and args.stage2_tar is not None
    man = json.loads(args.manifest.read_text())["matches"]
    selected = ["match108", "match107"] if args.frames < 48 else list(man.keys())

    # Unpack Stage 1 artifacts into scratch
    s1_dir = args.scratch_dir / "stage1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.stage1_tar) as tf:
        tf.extractall(s1_dir)
    s1_pub = s1_dir / "publish"
    s1_res = json.loads((s1_pub / "result.json").read_text())

    # Unpack Stage 2 + existing MimicMotion+LoRA crops
    mm_dir = args.scratch_dir / "mm_crops"
    mm_dir.mkdir(parents=True, exist_ok=True)
    for tpath in (args.stage2_tar, args.mm_102_tar, args.mm_127_tar, args.mm_105_tar):
        if tpath is not None and tpath.exists():
            with tarfile.open(tpath) as tf:
                for mem in tf.getmembers():
                    if "mm_lora_s15/" in mem.name and mem.name.endswith(".npz"):
                        fobj = tf.extractfile(mem)
                        if fobj is not None:
                            (mm_dir / Path(mem.name).name).write_bytes(fobj.read())

    # Load DISTS, LPIPS, YOLO26x-pose, YOLO26x-seg
    dists_metric = quality.load_dists(args.vgg, dev_str)
    lpips_metric = quality.load_lpips(args.alexnet, dev_str)
    pose_model = YOLO(str(args.yolo_pose))
    seg_model = YOLO(str(args.yolo_seg))

    u48_ticks = uniform_ticks(TOTAL, args.frames)
    f48_ticks = list(range(args.frames))
    needed_ticks = set(u48_ticks) | set(f48_ticks)

    per_match: dict[str, Any] = {}
    for m in selected:
        entry = man[m]
        fps = Fraction(entry["fps_str"])
        m_dir = args.scratch_dir / m
        m_dir.mkdir(parents=True, exist_ok=True)

        # Load carrier
        if entry.get("existing_carrier_pscp"):
            carrier_bytes = Path(entry["existing_carrier_pscp"]).read_bytes()
        else:
            carrier_bytes = (s1_pub / f"{m}-players.pscp").read_bytes()

        # Estimate PointStream warm bitrate (base + KPS2 + ball overhead ~2.3 kbps)
        s1_m = s1_res["matches"][m]
        c_info = s1_m["carrier"]
        dur_s = float(TOTAL) / float(fps)
        ps_player_base_kbps = (c_info["base_bytes"] + c_info.get("kps2_bytes", 0)) * 8.0 / (dur_s * 1000.0)
        # Match actual warm budget including ball (~2.3 kbps for 25-30 fps, ~4.5 kbps for 60 fps)
        ball_overhead_kbps = 4.5 if float(fps) > 40.0 else 2.3
        ps_warm_kbps = round(ps_player_base_kbps + ball_overhead_kbps, 2)

        # Decode source, SVT-AV1, DCVC-UF, and MLS K=3
        src_frames = read_source_frames(Path(entry["source_path"]), TOTAL)
        av1_frames, av1_arm, av1_kbps = decode_svtav1_matched(Path(entry["rate_tar"]), ps_warm_kbps, fps, m_dir)
        q36_p = Path(entry["neural_q36_tar"]) if entry.get("neural_q36_tar") else None
        dcvc_frames, dcvc_arm, dcvc_kbps = decode_dcvc_matched(q36_p, Path(entry["neural_q24_tar"]), ps_warm_kbps, fps, m_dir)
        mls_canvases, unit_inputs = reconstruct_mls_k3_canvases(
            carrier_bytes, s1_pub / f"{m}-mls-views.npz", m_dir, needed_ticks
        )

        # Load ground-truth SAM masks from features_tar
        with tarfile.open(entry["features_tar"]) as tf:
            fmem = [x.name for x in tf.getmembers() if x.name.endswith("features.json")][0]
            pref = fmem[: -len("features.json")]
            f_obj = tf.extractfile(pref + "features.json")
            m_obj = tf.extractfile(pref + "sam-masks.rle")
            assert f_obj is not None and m_obj is not None
            root_feat = json.load(f_obj)
            rle_p = m_dir / "sam.rle"
            rle_p.write_bytes(m_obj.read())
        clip_masks = ClipMasks.load(rle_p)
        far_tr, near_tr = entry["roles"]["far"], entry["roles"]["near"]

        # Load pre-exported MLS K=3 receiver-side warped alpha masks at u48
        z_mask = np.load(s1_pub / f"{m}-mls-masks-u48.npz", allow_pickle=False)
        mask_ticks_all = [int(x) for x in z_mask["ticks"]]
        mask_tick_idx = {tk: i for i, tk in enumerate(mask_ticks_all)}
        far_packed = z_mask["far_packed"]
        near_packed = z_mask["near_packed"]

        roles_order = list(packet._embedded_profile(carrier_bytes)["order"])
        far_role = next(r for r in roles_order if r.endswith("_far") or r == roles_order[0])
        near_role = next(r for r in roles_order if r != far_role)

        # 1) Human Quality (Body DISTS on u48) + VCM Pose OKS + VCM Mask IoU on u48
        body_dists: dict[str, list[float]] = {"av1": [], "dcvc": [], "mls_k3": []}
        pose_oks: dict[str, list[float]] = {"av1": [], "dcvc": [], "mls_k3_vid": [], "pscp_direct": []}
        pose_rec: dict[str, dict[str, list[int]]] = {
            k: {"far": [], "near": []} for k in ("av1", "dcvc", "mls_k3_vid", "pscp_direct")
        }
        seg_iou: dict[str, dict[str, list[float]]] = {
            k: {"far": [], "near": []} for k in ("av1", "dcvc", "mls_k3_vid", "mls_k3_warped_mask")
        }
        seg_extra: dict[str, int] = {"av1": 0, "dcvc": 0, "mls_k3_vid": 0, "mls_k3_warped_mask": 0}

        for t in u48_ticks:
            src_rgb = src_frames[t]
            av1_rgb = av1_frames[t]
            dcvc_rgb = dcvc_frames[t]
            mls_rgb = mls_canvases[t]

            # Body-crop DISTS for far and near
            for role in (far_role, near_role):
                box = unit_inputs[role]["boxes"][t]
                ref_c = _crop_from_canvas(src_rgb, box)
                body_dists["av1"].append(compute_dists(dists_metric, _crop_from_canvas(av1_rgb, box), ref_c, device))
                body_dists["dcvc"].append(compute_dists(dists_metric, _crop_from_canvas(dcvc_rgb, box), ref_c, device))
                body_dists["mls_k3"].append(compute_dists(dists_metric, _crop_from_canvas(mls_rgb, box), ref_c, device))

            # Source YOLO26x-pose targets on uncompressed source
            src_dets = detect_yolo_pose(pose_model, src_rgb, device=dev_str)

            def box_xyxy(box_arr: np.ndarray) -> tuple[int, int, int, int]:
                x0, y0, bw, bh = k6b.int_box(box_arr)
                return (x0, y0, x0 + max(1, bw), y0 + max(1, bh))

            def pick_src_gt(ref_kp: np.ndarray, bxy: tuple[int, int, int, int]) -> np.ndarray | None:
                area = float(max(1, (bxy[2] - bxy[0]) * (bxy[3] - bxy[1])))
                best_k: np.ndarray | None = None
                best_s = 0.2
                for det in src_dets:
                    sc = coco_oks(ref_kp, det, area)
                    if sc > best_s:
                        best_s = sc
                        best_k = det
                return best_k

            far_bxy = box_xyxy(unit_inputs[far_role]["boxes"][t])
            near_bxy = box_xyxy(unit_inputs[near_role]["boxes"][t])
            far_gt_kp = pick_src_gt(unit_inputs[far_role]["kp"][t], far_bxy)
            near_gt_kp = pick_src_gt(unit_inputs[near_role]["kp"][t], near_bxy)

            # Score Pose VCM for AV1, DCVC, MLS video, and Direct PSCP
            for arm_name, rgb_frame in (("av1", av1_rgb), ("dcvc", dcvc_rgb), ("mls_k3_vid", mls_rgb)):
                dets = detect_yolo_pose(pose_model, rgb_frame, device=dev_str)
                for rname, gt_kp, bxy in (("far", far_gt_kp, far_bxy), ("near", near_gt_kp, near_bxy)):
                    if gt_kp is None:
                        continue
                    oks = match_yolo_pose(dets, gt_kp, bxy)
                    pose_oks[arm_name].append(oks)
                    pose_rec[arm_name][rname].append(1 if oks >= 0.5 else 0)

            for rname, role_k, gt_kp, bxy in (
                ("far", far_role, far_gt_kp, far_bxy),
                ("near", near_role, near_gt_kp, near_bxy),
            ):
                if gt_kp is None:
                    continue
                direct_kp = unit_inputs[role_k]["kp"][t]
                oks = match_yolo_pose(np.asarray([direct_kp]), gt_kp, bxy)
                pose_oks["pscp_direct"].append(oks)
                pose_rec["pscp_direct"][rname].append(1 if oks >= 0.5 else 0)

            # Score Mask Segmentation VCM against ground-truth SAM masks (resized to 1080p if half-HD)
            people = player_masks(clip_masks.frames[t], root_feat["aliases"], [far_tr, near_tr])
            raw_far = people.get(far_tr, np.zeros((1080, 1920), dtype=bool))
            raw_near = people.get(near_tr, np.zeros((1080, 1920), dtype=bool))
            gt_far_m = (
                raw_far
                if raw_far.shape == (1080, 1920)
                else cv2.resize(raw_far.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
            )
            gt_near_m = (
                raw_near
                if raw_near.shape == (1080, 1920)
                else cv2.resize(raw_near.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
            )
            for arm_name, rgb_frame in (("av1", av1_rgb), ("dcvc", dcvc_rgb), ("mls_k3_vid", mls_rgb)):
                fi, ni, ex = score_yolo_seg_frame(seg_model, rgb_frame, gt_far_m, gt_near_m, dev_str)
                seg_iou[arm_name]["far"].append(fi)
                seg_iou[arm_name]["near"].append(ni)
                seg_extra[arm_name] += ex

            if t in mask_tick_idx:
                mi = mask_tick_idx[t]
                wf = np.unpackbits(far_packed[mi])[: 1080 * 1920].reshape(1080, 1920) > 0
                wn = np.unpackbits(near_packed[mi])[: 1080 * 1920].reshape(1080, 1920) > 0
                seg_iou["mls_k3_warped_mask"]["far"].append(mask_iou(wf, gt_far_m))
                seg_iou["mls_k3_warped_mask"]["near"].append(mask_iou(wn, gt_near_m))

        # 2) First-48 consecutive frames: MimicMotion+LoRA (15s) vs MLS K=3 vs AV1 vs DCVC
        f48_dists: dict[str, list[float]] = {"av1": [], "dcvc": [], "mls_k3": [], "mm_lora_s15": []}
        tlpips: dict[str, list[float]] = {"mls_k3": [], "mm_lora_s15": []}
        mm_near_p = mm_dir / f"{m}_near.npz"
        mm_far_p = mm_dir / f"{m}_far.npz"
        mm_loaded = {}
        if mm_near_p.exists() and mm_far_p.exists():
            mm_loaded[near_role] = np.load(mm_near_p, allow_pickle=False)
            mm_loaded[far_role] = np.load(mm_far_p, allow_pickle=False)

        for role in (far_role, near_role):
            prev_mls = None
            prev_mm = None
            for idx_f, t in enumerate(f48_ticks):
                box = unit_inputs[role]["boxes"][t]
                ref_c = _crop_from_canvas(src_frames[t], box)
                av1_c = _crop_from_canvas(av1_frames[t], box)
                dcvc_c = _crop_from_canvas(dcvc_frames[t], box)
                mls_c = _crop_from_canvas(mls_canvases[t], box)
                f48_dists["av1"].append(compute_dists(dists_metric, av1_c, ref_c, device))
                f48_dists["dcvc"].append(compute_dists(dists_metric, dcvc_c, ref_c, device))
                f48_dists["mls_k3"].append(compute_dists(dists_metric, mls_c, ref_c, device))
                if prev_mls is not None:
                    tlpips["mls_k3"].append(compute_lpips(lpips_metric, mls_c, prev_mls, device))
                prev_mls = mls_c
                if role in mm_loaded:
                    mm_c = mm_loaded[role]["crops"][idx_f]
                    f48_dists["mm_lora_s15"].append(compute_dists(dists_metric, mm_c, ref_c, device))
                    if prev_mm is not None:
                        tlpips["mm_lora_s15"].append(compute_lpips(lpips_metric, mm_c, prev_mm, device))
                    prev_mm = mm_c

        # Joint-FG DISTS (Eq. 4: 0.5 * body + 0.5 * ball)
        bc = entry["ball_cohort"]
        ball_ps = float(bc["candidate_dists"])
        ball_av1 = float(bc["ordinary_dists"])
        # Use ball_av1 as conservative proxy for DCVC ball if not separately scored, or candidate/ordinary
        m_body_av1 = float(np.mean(body_dists["av1"]))
        m_body_dcvc = float(np.mean(body_dists["dcvc"]))
        m_body_mls = float(np.mean(body_dists["mls_k3"]))
        m_f48_mm = float(np.mean(f48_dists["mm_lora_s15"])) if f48_dists["mm_lora_s15"] else None

        def summarize_seg(d: dict[str, list[float]], extra: int) -> dict[str, Any]:
            all_v = d["far"] + d["near"]
            return {
                "mean_iou": round(float(np.mean(all_v)), 4),
                "near_iou": round(float(np.mean(d["near"])), 4),
                "far_iou": round(float(np.mean(d["far"])), 4),
                "recall_at_0_5": round(float(np.mean([v >= 0.5 for v in all_v])), 4),
                "far_recall_at_0_5": round(float(np.mean([v >= 0.5 for v in d["far"]])), 4),
                "extra_predictions": int(extra),
            }

        def summarize_pose(oks_list: list[float], rec_d: dict[str, list[int]]) -> dict[str, Any]:
            all_r = rec_d["far"] + rec_d["near"]
            return {
                "oks": round(float(np.mean(oks_list)), 4) if oks_list else 0.0,
                "recall": round(float(np.mean(all_r)), 4) if all_r else 0.0,
                "near_recall": round(float(np.mean(rec_d["near"])), 4) if rec_d["near"] else 0.0,
                "far_recall": round(float(np.mean(rec_d["far"])), 4) if rec_d["far"] else 0.0,
            }

        per_match[m] = {
            "event": entry["event"],
            "fps": float(fps),
            "zero_gap": m in ZERO_GAP_MATCHES,
            "rates_kbps": {
                "ps_warm_est": ps_warm_kbps,
                "av1_arm": av1_arm,
                "av1_kbps": av1_kbps,
                "dcvc_arm": dcvc_arm,
                "dcvc_kbps": dcvc_kbps,
            },
            "mls_k3_fps_e2e": s1_m["mls_k3"]["fps_e2e"],
            "body_dists_u48": {
                "av1": round(m_body_av1, 4),
                "dcvc": round(m_body_dcvc, 4),
                "mls_k3": round(m_body_mls, 4),
            },
            "joint_fg_dists_u48": {
                "av1": round(0.5 * m_body_av1 + 0.5 * ball_av1, 4),
                "mls_k3": round(0.5 * m_body_mls + 0.5 * ball_ps, 4),
                "mm_lora_s15_f48": round(0.5 * m_f48_mm + 0.5 * ball_ps, 4) if m_f48_mm is not None else None,
            },
            "body_dists_f48": {
                "av1": round(float(np.mean(f48_dists["av1"])), 4),
                "dcvc": round(float(np.mean(f48_dists["dcvc"])), 4),
                "mls_k3": round(float(np.mean(f48_dists["mls_k3"])), 4),
                "mm_lora_s15": round(m_f48_mm, 4) if m_f48_mm is not None else None,
            },
            "tlpips_f48": {
                "mls_k3": round(float(np.mean(tlpips["mls_k3"])), 4),
                "mm_lora_s15": round(float(np.mean(tlpips["mm_lora_s15"])), 4) if tlpips["mm_lora_s15"] else None,
            },
            "vcm_pose_u48": {k: summarize_pose(pose_oks[k], pose_rec[k]) for k in pose_oks},
            "vcm_seg_u48": {k: summarize_seg(seg_iou[k], seg_extra[k]) for k in seg_iou},
            "vcm_ball_cohort": bc["direct"],
        }
        print(
            f"[{m}] BodyDISTS(u48): AV1={m_body_av1:.3f} DCVC={m_body_dcvc:.3f} MLS={m_body_mls:.3f} "
            f"MM15(f48)={m_f48_mm:.3f} | PoseOKS: AV1={per_match[m]['vcm_pose_u48']['av1']['oks']:.3f} "
            f"DCVC={per_match[m]['vcm_pose_u48']['dcvc']['oks']:.3f} PSCP={per_match[m]['vcm_pose_u48']['pscp_direct']['oks']:.3f} | "
            f"MaskIoU: AV1={per_match[m]['vcm_seg_u48']['av1']['mean_iou']:.3f} "
            f"DCVC={per_match[m]['vcm_seg_u48']['dcvc']['mean_iou']:.3f} "
            f"MLS-Mask={per_match[m]['vcm_seg_u48']['mls_k3_warped_mask']['mean_iou']:.3f}",
            flush=True,
        )

    # Aggregate 11-match + 7-match zero-gap paired statistics
    def build_agg(m_list: list[str]) -> dict[str, Any]:
        if len(m_list) < 2:
            return {}
        mm_avail = [m for m in m_list if per_match[m]["body_dists_f48"]["mm_lora_s15"] is not None]
        agg: dict[str, Any] = {
            "n_matches": len(m_list),
            "mls_k3_fps_mean": round(float(np.mean([per_match[m]["mls_k3_fps_e2e"] for m in m_list])), 2),
            "body_dists_u48_mls_vs_av1": paired_stats(
                [per_match[m]["body_dists_u48"]["mls_k3"] for m in m_list],
                [per_match[m]["body_dists_u48"]["av1"] for m in m_list],
                higher_is_better=False,
            ),
            "body_dists_u48_mls_vs_dcvc": paired_stats(
                [per_match[m]["body_dists_u48"]["mls_k3"] for m in m_list],
                [per_match[m]["body_dists_u48"]["dcvc"] for m in m_list],
                higher_is_better=False,
            ),
            "joint_fg_dists_u48_mls_vs_av1": paired_stats(
                [per_match[m]["joint_fg_dists_u48"]["mls_k3"] for m in m_list],
                [per_match[m]["joint_fg_dists_u48"]["av1"] for m in m_list],
                higher_is_better=False,
            ),
            "pose_oks_pscp_vs_av1": paired_stats(
                [per_match[m]["vcm_pose_u48"]["pscp_direct"]["oks"] for m in m_list],
                [per_match[m]["vcm_pose_u48"]["av1"]["oks"] for m in m_list],
                higher_is_better=True,
            ),
            "pose_oks_pscp_vs_dcvc": paired_stats(
                [per_match[m]["vcm_pose_u48"]["pscp_direct"]["oks"] for m in m_list],
                [per_match[m]["vcm_pose_u48"]["dcvc"]["oks"] for m in m_list],
                higher_is_better=True,
            ),
            "seg_iou_mls_mask_vs_av1": paired_stats(
                [per_match[m]["vcm_seg_u48"]["mls_k3_warped_mask"]["mean_iou"] for m in m_list],
                [per_match[m]["vcm_seg_u48"]["av1"]["mean_iou"] for m in m_list],
                higher_is_better=True,
            ),
            "seg_iou_mls_mask_vs_dcvc": paired_stats(
                [per_match[m]["vcm_seg_u48"]["mls_k3_warped_mask"]["mean_iou"] for m in m_list],
                [per_match[m]["vcm_seg_u48"]["dcvc"]["mean_iou"] for m in m_list],
                higher_is_better=True,
            ),
            "seg_far_iou_mls_mask_vs_dcvc": paired_stats(
                [per_match[m]["vcm_seg_u48"]["mls_k3_warped_mask"]["far_iou"] for m in m_list],
                [per_match[m]["vcm_seg_u48"]["dcvc"]["far_iou"] for m in m_list],
                higher_is_better=True,
            ),
            "seg_recall05_mls_mask_vs_dcvc": paired_stats(
                [per_match[m]["vcm_seg_u48"]["mls_k3_warped_mask"]["recall_at_0_5"] for m in m_list],
                [per_match[m]["vcm_seg_u48"]["dcvc"]["recall_at_0_5"] for m in m_list],
                higher_is_better=True,
            ),
            "seg_extra_fp_totals": {
                k: int(sum(per_match[m]["vcm_seg_u48"][k]["extra_predictions"] for m in m_list))
                for k in ("av1", "dcvc", "mls_k3_vid", "mls_k3_warped_mask")
            },
        }
        if len(mm_avail) >= 2:
            agg["body_dists_f48_mm15_vs_av1"] = paired_stats(
                [per_match[m]["body_dists_f48"]["mm_lora_s15"] for m in mm_avail],
                [per_match[m]["body_dists_f48"]["av1"] for m in mm_avail],
                higher_is_better=False,
            )
            agg["body_dists_f48_mm15_vs_dcvc"] = paired_stats(
                [per_match[m]["body_dists_f48"]["mm_lora_s15"] for m in mm_avail],
                [per_match[m]["body_dists_f48"]["dcvc"] for m in mm_avail],
                higher_is_better=False,
            )
            agg["body_dists_f48_mm15_vs_mls"] = paired_stats(
                [per_match[m]["body_dists_f48"]["mm_lora_s15"] for m in mm_avail],
                [per_match[m]["body_dists_f48"]["mls_k3"] for m in mm_avail],
                higher_is_better=False,
            )
        return agg

    summary = {
        "frames_evaluated": args.frames,
        "u48_ticks": u48_ticks,
        "matches": per_match,
        "aggregate_all_court": build_agg(selected),
        "aggregate_zero_gap": build_agg([m for m in selected if m in ZERO_GAP_MATCHES]),
    }
    out_p = args.publish_dir / "cohort11-summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
