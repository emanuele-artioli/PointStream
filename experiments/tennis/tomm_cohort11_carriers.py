"""Build 240-frame PointStream carriers and 1-CPU MLS K=3 renders across the 11 court-eligible prospective TEST matches."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/experiments/test-crop-joint-20261122"))

from experiments.tennis import common_player_packet as packet  # noqa: E402
from experiments.tennis import common_receiver_manifest as manifest  # noqa: E402
from experiments.tennis import k6b, k6b_rate_streams as rates, tomm_mls_appearance as appearance, w2_pose_rate  # noqa: E402
from experiments.tennis.k4b_pose import player_masks  # noqa: E402
from experiments.tennis.tomm_realtime_warp_native240 import (  # noqa: E402
    compute_mls_similarity_maps_step,
    decode_ivf_to_canvas,
)
from experiments.tennis.tomm_v5_pareto_pilot import smooth_keypoints  # noqa: E402
from experiments.tennis.tomm_warp_v2_pilot import (  # noqa: E402
    _paste_soft_alpha,
    extract_ref_alpha_from_base,
)
from price_tracks import portable  # noqa: E402
from src.codecs import svtav1  # noqa: E402
from src.segmentation.masks import ClipMasks  # noqa: E402

TOTAL = 240


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def uniform_ticks(total: int, count: int) -> list[int]:
    if count >= total:
        return list(range(total))
    ticks = sorted({min(total - 1, int(round(i * (total - 1) / (count - 1)))) for i in range(count)})
    if len(ticks) != count:
        ticks = list(range(0, total, max(1, total // count)))[:count]
    return ticks


def interpolate_interior_poses(kp: np.ndarray, fitted: np.ndarray) -> tuple[np.ndarray, int]:
    """Linearly interpolate strictly interior missing pose ticks."""
    out = np.asarray(kp, dtype=np.float32).copy()
    mask = np.asarray(fitted, dtype=bool)
    if mask.all():
        return out, 0
    if not (mask[0] and mask[-1]):
        raise ValueError("Boundary pose tick is unfitted; interior interpolation requires fitted endpoints.")
    good = np.flatnonzero(mask)
    bad = np.flatnonzero(~mask)
    for t in bad:
        pos = int(np.searchsorted(good, t))
        left = int(good[pos - 1])
        right = int(good[pos])
        alpha = float(t - left) / float(right - left)
        out[t] = (1.0 - alpha) * out[left] + alpha * out[right]
    return out, int(len(bad))


def load_pilot_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "donor_pilot", ROOT / "docs/experiments/clean-court-rally-20261118/pilot.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recipe_for_fps(fps: Fraction) -> dict[str, Any]:
    if fps == Fraction(25):
        return packet.RECIPE_25
    if fps == Fraction(60):
        return packet.RECIPE_60
    return packet.RECIPE_2997


def read_source_frames(source_path: Path, n_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(source_path), cv2.CAP_FFMPEG)
    frames: list[np.ndarray] = []
    for _ in range(n_frames):
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != n_frames:
        raise RuntimeError(f"Expected {n_frames} frames from {source_path}, got {len(frames)}")
    return frames


def build_carrier_for_match(
    match: str,
    entry: dict[str, Any],
    source_path: Path,
    features_tar: Path,
    poses_tar: Path,
    work_dir: Path,
) -> tuple[bytes, dict[str, Any]]:
    """Build a 240-frame players.pscp carrier using exact PointStream build_joint logic."""
    n_frames = TOTAL
    work_dir.mkdir(parents=True, exist_ok=True)
    fps = Fraction(entry["fps_str"])
    crf = int(entry["crf"])
    roles = entry["roles"]
    first_rgb = read_source_frames(source_path, 1)[0]

    units: list[dict[str, Any]] = []
    interp_counts: dict[str, int] = {}
    with tarfile.open(poses_tar) as packed:
        for role in ("far", "near"):
            track = roles[role]
            member = "publish/" + track.replace(":", "_") + ".npz"
            raw = packed.extractfile(member)
            assert raw is not None, f"Missing {member} in {poses_tar}"
            with np.load(io.BytesIO(raw.read()), allow_pickle=False) as z:
                kp_raw = np.asarray(z["kp"][:TOTAL], dtype=np.float32)
                fitted = np.asarray(z["fitted"][:TOTAL], dtype=bool)
                t_arr = np.asarray(z["t"][:TOTAL], dtype=np.int32)
                assert np.array_equal(t_arr, np.arange(TOTAL, dtype=np.int32))
                kp_full, n_interp = interpolate_interior_poses(kp_raw, fitted)
                interp_counts[role] = n_interp
                units.append(dict(name=f"{match}_{role}", t=t_arr, kp=kp_full))

    setting = w2_pose_rate.Setting(q=4, key=4, predictor="previous", interp="linear", vis="all")
    out = w2_pose_rate.encode_window(units, setting).expected
    names = [u["name"] for u in units]
    coded = portable(
        rates.encode_keypoints_kps2(
            {"native_frames": TOTAL}, [dict(name=n, **u) for n, u in zip(names, out, strict=True)]
        )
    )
    _, paid = packet._bounded_keypoints(coded, names)
    refs: dict[str, bytes] = {}
    for i, u in enumerate(paid):
        assert np.array_equal(out[i]["kp"], u["kp"])
        box = k6b.run_boxes(list(u["kp"]))[0]
        crop = k6b.crop_image(first_rgb, box)
        metadata = dict(
            unit=u["name"],
            reference_frame=0,
            reference_box=box.tolist(),
            pixels="full_prepared_conditioning_crop",
        )
        refs[f"ref{i}"] = portable(rates.encode_reference(crop, metadata))
        assert np.array_equal(packet._bounded_reference(refs[f"ref{i}"])[1], crop)

    # Raster source to 960x544 YUV420p
    ff = svtav1.tool("ffmpeg")["path"]
    src_yuv_path = work_dir / "source.yuv"
    subprocess.run(
        [
            ff, "-nostdin", "-v", "error", "-threads", "1",
            "-i", str(source_path),
            "-vf", "scale=960:544:flags=area",
            "-pix_fmt", "yuv420p",
            "-frames:v", str(n_frames),
            "-f", "rawvideo", "-y", str(src_yuv_path),
        ],
        check=True,
        timeout=180,
    )
    src_yuv = np.memmap(src_yuv_path, np.uint8, "r", shape=(n_frames, 816, 960))

    # Extract SAM masks from features tar for clean-court donor plate
    with tarfile.open(features_tar) as archive:
        feat_members = [m.name for m in archive.getmembers() if m.name.endswith("features.json")]
        assert len(feat_members) == 1, f"Expected 1 features.json in {features_tar}, got {feat_members}"
        prefix = feat_members[0][: -len("features.json")]
        f_obj = archive.extractfile(prefix + "features.json")
        m_obj = archive.extractfile(prefix + "sam-masks.rle")
        assert f_obj is not None and m_obj is not None
        root_feat = json.load(f_obj)
        rle_path = work_dir / "source-sam.rle"
        rle_path.write_bytes(m_obj.read())

    clip = ClipMasks.load(rle_path)
    tracks = [roles["far"], roles["near"]]
    masks = np.empty((n_frames, 544, 960), np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for t in range(n_frames):
        people = player_masks(clip.frames[t], root_feat["aliases"], tracks)
        m_bin: np.ndarray | None = None
        for tr in tracks:
            if tr in people:
                m_bin = people[tr].copy() if m_bin is None else (m_bin | people[tr])
        if m_bin is None:
            m = np.zeros((544, 960), dtype=np.uint8)
        else:
            m = cv2.resize(m_bin.astype(np.uint8) * 255, (960, 544), interpolation=cv2.INTER_NEAREST)
        masks[t] = cv2.dilate(m, kernel)

    # Clean-court donor background via ORB+homography median plate
    pilot = load_pilot_module()
    orb = cv2.ORB_create(nfeatures=8000)
    key0, desc0 = orb.detectAndCompute(cv2.cvtColor(src_yuv[0], cv2.COLOR_YUV2BGR_I420), 255 - masks[0])
    assert desc0 is not None
    n_donors = 3 if n_frames < 60 else 17
    donor_ticks = np.linspace(0, n_frames - 1, n_donors).round().astype(int)
    homs = []
    for t in donor_ticks:
        keys, desc = orb.detectAndCompute(cv2.cvtColor(src_yuv[t], cv2.COLOR_YUV2BGR_I420), 255 - masks[t])
        if desc is None:
            homs.append(np.eye(3, dtype=np.float64))
            continue
        pair = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, desc0, k=2)
        valid = [m_p for m_p, n_p in pair if m_p.distance < 0.7 * n_p.distance]
        if len(valid) >= 20:
            h_mat, keep = cv2.findHomography(
                np.float32([keys[m_p.queryIdx].pt for m_p in valid]),
                np.float32([key0[m_p.trainIdx].pt for m_p in valid]),
                cv2.RANSAC,
                2.5,
            )
            if h_mat is not None and keep is not None and int(keep.sum()) >= 20:
                homs.append(h_mat / h_mat[2, 2])
                continue
        homs.append(np.eye(3, dtype=np.float64))
    hs = np.stack(homs)

    plates = []
    for plane, scale in enumerate((1.0, 0.5, 0.5)):
        plate, _ = pilot.plate_for(
            [pilot.planes(src_yuv[t])[plane] for t in donor_ticks], masks[donor_ticks], hs, scale
        )
        plates.append(plate)

    clean_path = work_dir / "clean.yuv"
    target = np.memmap(clean_path, np.uint8, "w+", shape=src_yuv.shape)
    target[:] = src_yuv
    for t in range(n_frames):
        h_mat = np.array([[np.interp(t, donor_ticks, hs[:, y, x]) for x in range(3)] for y in range(3)])
        inv = np.linalg.inv(h_mat)
        for dst, plate, scale in zip(pilot.planes(target[t]), plates, (1.0, 0.5, 0.5), strict=True):
            bounds = tuple(reversed(dst.shape))
            mask_s = (
                masks[t] if scale == 1.0 else cv2.resize(masks[t], bounds, interpolation=cv2.INTER_AREA)
            ) > 0
            mat = np.diag([scale, scale, 1.0])
            warped = cv2.warpPerspective(
                plate,
                mat @ inv @ np.linalg.inv(mat),
                bounds,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            dst[mask_s] = warped[mask_s]
    target.flush()
    del target, src_yuv

    low_path = work_dir / "low.yuv"
    subprocess.run(
        [
            ff, "-nostdin", "-v", "error", "-threads", "1",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "960x544", "-r", str(fps),
            "-i", str(clean_path),
            "-vf", "scale=160:96:flags=area",
            "-frames:v", str(n_frames),
            "-f", "rawvideo", "-y", str(low_path),
        ],
        check=True,
        timeout=180,
    )

    enc, dec = svtav1.tool("SvtAv1EncApp"), svtav1.tool("dav1d")
    crf_dir = work_dir / f"crf{crf}"
    crf_dir.mkdir(exist_ok=True)
    svtav1.code(
        low_path,
        crf_dir,
        width=160,
        height=96,
        fps=fps,
        frames=n_frames,
        crf=crf,
        preset=4,
        threads=1,
        full_range=False,
        encoder=enc["path"],
        decoder=dec["path"],
        timeout=300,
    )
    base_bytes = (crf_dir / "stream.ivf").read_bytes()

    resources = json.loads(
        (ROOT / "docs/experiments/med-mixed-receiver-20261122/installed-resources.json").read_text()
    )
    resources["native_decoder"] = manifest.NATIVE
    profile = dict(
        mode="players",
        canvas_size=[1920, 1080],
        coded_size=[160, 96],
        recipe=recipe_for_fps(fps),
        order=names,
        cuts=[],
        runs=[dict(unit=n, start=0, end=TOTAL, reference=f"ref{i}") for i, n in enumerate(names)],
        resources=resources,
    )
    carrier_bytes = packet.build(profile, base_bytes, coded, refs)

    # Clean up bulky scratch YUVs
    for p_rm in (src_yuv_path, clean_path, low_path):
        if p_rm.exists():
            p_rm.unlink()

    duration_s = float(n_frames) / float(fps)
    meta = {
        "built_new": True,
        "crf": crf,
        "fps": float(fps),
        "interpolated_ticks": interp_counts,
        "base_bytes": len(base_bytes),
        "kps2_bytes": len(coded),
        "ref0_bytes": sum(len(v) for v in refs.values()),
        "carrier_bytes": len(carrier_bytes),
        "carrier_sha256": sha256_bytes(carrier_bytes),
        "warm_player_base_kbps": round((len(base_bytes) + len(coded)) * 8.0 / (duration_s * 1000.0), 3),
    }
    return carrier_bytes, meta


def run_mls_k3_and_export_masks(
    match: str,
    carrier_bytes: bytes,
    source_path: Path,
    work_dir: Path,
    n_frames: int,
    eval_ticks: list[int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run 1-CPU MLS K=3 (zero GPU, zero SAM) and export extra views + 48-tick warped alpha masks."""
    work_dir.mkdir(parents=True, exist_ok=True)
    sections, _, decoded = packet.unpack(carrier_bytes)
    profile = packet._embedded_profile(carrier_bytes)
    roles = list(profile["order"])
    assert len(roles) == 2

    base_frames, base_decode_s = decode_ivf_to_canvas(
        sections["base"], 160, 96, 1920, 1080, n_frames, work_dir
    )

    unit_inputs: dict[str, dict[str, Any]] = {}
    for role in roles:
        run_data = decoded[role][0]
        kp = np.asarray(run_data["kp"][:n_frames], dtype=np.float32)
        smooth_kp = smooth_keypoints(kp)
        boxes = k6b.run_boxes(list(smooth_kp))
        unit_inputs[role] = {
            "kp": kp,
            "smooth_kp": smooth_kp,
            "selection_kp": kp,
            "boxes": boxes,
            "ref_crop": np.asarray(run_data["reference"], dtype=np.uint8),
            "reference_box": np.asarray(run_data["reference_box"], dtype=np.float64),
        }

    # Extract K-1=2 extra orientation-diverse AVIF q90 cold views from source
    source_frames = read_source_frames(source_path, n_frames)
    carrier_sha = sha256_bytes(carrier_bytes)
    try:
        encoded_views = appearance.encode_views(source_frames, unit_inputs, views=3)
    except ValueError:
        from PIL import Image
        from experiments.tennis.tomm_warp_v2_pilot import _crop_from_canvas

        encoded_views = {}
        for role, track in unit_inputs.items():
            ticks_sel = appearance.select_reference_ticks(track["selection_kp"], 3)
            if len(ticks_sel) < 3:
                # Fallback for very small far players: pick top-confidence spaced frames
                scores = np.asarray(track["selection_kp"][:, :, 2], dtype=np.float32).sum(axis=1)
                order = np.argsort(-scores)
                for cand in order:
                    c_int = int(cand)
                    if c_int == 0 or c_int in ticks_sel:
                        continue
                    if all(abs(c_int - prev) >= 15 for prev in ticks_sel) or len(ticks_sel) < 3:
                        ticks_sel.append(c_int)
                    if len(ticks_sel) == 3:
                        break
            encoded_views[role] = []
            for tick in ticks_sel[1:3]:
                box = np.asarray(k6b.int_box(track["boxes"][tick]), dtype=np.float64)
                crop = _crop_from_canvas(source_frames[tick], box)
                with io.BytesIO() as dst:
                    Image.fromarray(crop).save(
                        dst, format="AVIF", quality=appearance.QUALITY, subsampling="4:4:4", max_threads=1
                    )
                    encoded_views[role].append((tick, dst.getvalue()))
    cache_blob = appearance.pack_cache(encoded_views, carrier_sha, views=3)
    extra_views, _ = appearance.unpack_cache(cache_blob, carrier_sha, views=3, roles=tuple(roles), track_frames=n_frames)
    extra_cold_bytes = len(cache_blob)
    extra_views_payload: dict[str, Any] = {}
    for role in roles:
        role_key = "far" if role.endswith("_far") or role == roles[0] else "near"
        extra_views_payload[f"{role_key}_ticks"] = np.asarray([int(t_v) for t_v, _ in extra_views[role]], dtype=np.int32)
        extra_views_payload[f"{role_key}_images"] = np.stack([img for _, img in extra_views[role]], axis=0)

    del source_frames

    # Time 1-CPU MLS K=3 synth + composite + collect warped binary masks at eval_ticks
    eval_set = set(eval_ticks)
    t_synth0 = time.perf_counter()
    ref_images: dict[str, list[np.ndarray]] = {}
    ref_alphas: dict[str, list[np.ndarray]] = {}
    ref_kps: dict[str, list[np.ndarray]] = {}
    choices: dict[str, list[int]] = {}
    for role in roles:
        inp = unit_inputs[role]
        box0 = inp["reference_box"]
        pose0 = k6b.to_crop(inp["smooth_kp"][0], box0)
        ref_images[role] = [inp["ref_crop"]]
        ref_kps[role] = [pose0]
        ref_alphas[role] = [extract_ref_alpha_from_base(inp["ref_crop"], base_frames[0], box0, pose0)]
        ticks_all = [0]
        for tick, img in extra_views[role]:
            rbox = np.asarray(k6b.int_box(inp["boxes"][tick]), dtype=np.float64)
            rpose = k6b.to_crop(inp["smooth_kp"][tick], rbox)
            ticks_all.append(tick)
            ref_images[role].append(img)
            ref_kps[role].append(rpose)
            ref_alphas[role].append(extract_ref_alpha_from_base(img, base_frames[0], rbox, rpose))
        choices[role] = appearance.view_schedule(inp["selection_kp"], ticks_all)[:n_frames]

    crop_kps = {
        role: [k6b.to_crop(unit_inputs[role]["smooth_kp"][t], unit_inputs[role]["boxes"][t]) for t in range(n_frames)]
        for role in roles
    }

    packed_masks: dict[str, list[np.ndarray]] = {"far": [], "near": []}
    for t in range(n_frames):
        canvas = base_frames[t].copy()
        for role_idx_rev, role in enumerate(reversed(roles)):
            inp = unit_inputs[role]
            slot = choices[role][t]
            ref_crop = ref_images[role][slot]
            h, w = ref_crop.shape[:2]
            maps = compute_mls_similarity_maps_step(h, w, ref_kps[role][slot], crop_kps[role][t], step=8)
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

            if t in eval_set:
                # Project warped alpha onto 1080x1920 binary mask (receiver-side, zero SAM)
                x0, y0, bw, bh = k6b.int_box(inp["boxes"][t])
                x1, y1 = min(1920, x0 + bw), min(1080, y0 + bh)
                cx0, cy0 = max(0, x0), max(0, y0)
                full_m = np.zeros((1080, 1920), dtype=np.uint8)
                if x1 > cx0 and y1 > cy0 and bw > 0 and bh > 0:
                    resized_a = cv2.resize(warped_alpha, (bw, bh), interpolation=cv2.INTER_LINEAR)
                    sub_a = resized_a[cy0 - y0 : y1 - y0, cx0 - x0 : x1 - x0]
                    full_m[cy0:y1, cx0:x1] = (sub_a >= 0.5).astype(np.uint8)
                role_key = "near" if role_idx_rev == 0 else "far"
                packed_masks[role_key].append(np.packbits(full_m.reshape(-1)))

    synth_s = time.perf_counter() - t_synth0
    e2e_s = base_decode_s + synth_s
    fps_e2e = float(n_frames) / max(e2e_s, 1e-6)

    masks_payload = {
        "ticks": np.asarray(eval_ticks, dtype=np.int32),
        "far_packed": np.stack(packed_masks["far"], axis=0),
        "near_packed": np.stack(packed_masks["near"], axis=0),
    }
    stats = {
        "match": match,
        "frames": n_frames,
        "base_decode_seconds": round(base_decode_s, 4),
        "synth_and_composite_seconds": round(synth_s, 4),
        "e2e_seconds": round(e2e_s, 4),
        "fps_e2e": round(fps_e2e, 2),
        "extra_views_cold_bytes": int(extra_cold_bytes),
    }
    return stats, extra_views_payload, masks_payload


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
        matches = res.get("matches", {})
        if not matches:
            raise SystemExit("No matches in result.json")
        for m, info in matches.items():
            if info["mls_k3"]["fps_e2e"] <= 5.0:
                raise SystemExit(f"{m}: unexpectedly slow MLS K=3 fps_e2e={info['mls_k3']['fps_e2e']}")
            if f"publish/{m}-mls-views.npz" not in names:
                raise SystemExit(f"Missing publish/{m}-mls-views.npz")
            if f"publish/{m}-mls-masks-u48.npz" not in names:
                raise SystemExit(f"Missing publish/{m}-mls-masks-u48.npz")
            if info["carrier"]["built_new"] and f"publish/{m}-players.pscp" not in names:
                raise SystemExit(f"Missing publish/{m}-players.pscp")
    checks = {"matches": len(matches), "all_files_present": True, "fps_ok": True}
    val_path = os.environ.get("PS_VALIDATION_PATH")
    if val_path:
        Path(val_path).write_text(json.dumps({"passed": True, "checks": checks}, indent=2) + "\n")
    print(json.dumps({"passed": True, "checks": checks}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--staged-dir", type=Path)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--matches", type=str, default="all")
    scratch_default = Path(os.environ.get("PS_SCRATCH_DIR", "scratch"))
    parser.add_argument("--publish-dir", type=Path, default=scratch_default / "publish")
    parser.add_argument("--scratch-dir", type=Path, default=scratch_default)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    if args.validate:
        validate()
        return

    cv2.setNumThreads(1)
    assert args.manifest is not None
    man = json.loads(args.manifest.read_text())["matches"]
    if args.matches == "all":
        selected = list(man.keys())
    else:
        selected = [x.strip() for x in args.matches.split(",") if x.strip()]
    if args.frames < 240:
        # Smoke mode: test 1 interpolated-gap match (full 240f carrier build + 16f MLS K=3)
        selected = ["match108"] if "match108" in man else selected[:1]

    args.publish_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    eval_ticks = uniform_ticks(args.frames, min(48, args.frames))

    results: dict[str, Any] = {}
    for m in selected:
        entry = man[m]
        m_dir = args.scratch_dir / m
        m_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(entry["source_path"])
        feat_tar = Path(entry["features_tar"])
        pose_tar = Path(entry["poses_tar"])
        assert sha256_file(src_path) == entry["source_sha256"], f"{m} source sha mismatch"
        assert sha256_file(feat_tar) == entry["features_sha256"], f"{m} features sha mismatch"
        assert sha256_file(pose_tar) == entry["poses_sha256"], f"{m} poses sha mismatch"

        if entry.get("existing_carrier_pscp"):
            c_path = Path(entry["existing_carrier_pscp"])
            carrier_bytes = c_path.read_bytes()
            assert sha256_bytes(carrier_bytes) == entry["existing_carrier_sha256"], f"{m} carrier sha mismatch"
            sections_ex, _, _ = packet.unpack(carrier_bytes)
            fps = Fraction(entry["fps_str"])
            carrier_meta = {
                "built_new": False,
                "crf": int(entry["crf"]),
                "fps": float(fps),
                "interpolated_ticks": {"far": 0, "near": 0},
                "base_bytes": len(sections_ex["base"]),
                "kps2_bytes": len(sections_ex.get("keypoints", b"")),
                "carrier_bytes": len(carrier_bytes),
                "carrier_sha256": sha256_bytes(carrier_bytes),
                "existing_carrier_pscp": str(c_path),
            }
        else:
            carrier_bytes, carrier_meta = build_carrier_for_match(
                m, entry, src_path, feat_tar, pose_tar, m_dir / "carrier"
            )
            (args.publish_dir / f"{m}-players.pscp").write_bytes(carrier_bytes)

        mls_stats, views_payload, masks_payload = run_mls_k3_and_export_masks(
            m, carrier_bytes, src_path, m_dir / "mls", args.frames, eval_ticks
        )
        np.savez_compressed(args.publish_dir / f"{m}-mls-views.npz", **views_payload)
        np.savez_compressed(args.publish_dir / f"{m}-mls-masks-u48.npz", **masks_payload)

        results[m] = {
            "event": entry["event"],
            "fitted_both": entry["fitted_both"],
            "carrier": carrier_meta,
            "mls_k3": mls_stats,
        }
        print(
            f"[{m}] new={carrier_meta['built_new']} interp={carrier_meta['interpolated_ticks']} "
            f"mls_k3_fps={mls_stats['fps_e2e']} extra_cold={mls_stats['extra_views_cold_bytes']}B",
            flush=True,
        )

    out_doc = {
        "frames": args.frames,
        "eval_ticks": eval_ticks,
        "matches": results,
    }
    (args.publish_dir / "result.json").write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"DONE {len(results)} matches -> {args.publish_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
