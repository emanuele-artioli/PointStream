#!/usr/bin/env python3
"""Build synchronized 2x2 side-by-side comparison MP4s (and optional WebM) via FFmpeg.

Designed for ACM TOMM supplementary video, GitHub README previews, and the
PointStream GitHub Pages project site.

Example:
    python3 tools/build_demo_clips.py \
        --tl source.mp4 --tl-label "Source (1080p)" \
        --tr av1.mp4 --tr-label "SVT-AV1 (17.7 kbps)" \
        --bl dcvc.mp4 --bl-label "DCVC-UF (17.4 kbps)" \
        --br ps.mp4 --br-label "PointStream Full-FG (17.8 kbps warm)" \
        --out docs/site/assets/shanghai-demo.mp4 --webm
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def _escape_drawtext(label: str) -> str:
    return label.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_grid(
    tl: Path,
    tr: Path,
    bl: Path,
    br: Path,
    labels: tuple[str, str, str, str],
    out_mp4: Path,
    tile_w: int = 960,
    tile_h: int = 540,
    crf: int = 18,
    also_webm: bool = False,
) -> None:
    for p in (tl, tr, bl, br):
        if not p.exists():
            raise FileNotFoundError(f"Missing input video: {p}")

    filters = []
    for idx, label in enumerate(labels):
        esc = _escape_drawtext(label)
        filters.append(
            f"[{idx}:v]scale={tile_w}:{tile_h}:flags=lanczos,"
            f"drawbox=x=0:y=0:w={tile_w}:h=36:color=black@0.62:t=fill,"
            f"drawtext=text='{esc}':fontcolor=white:fontsize=20:x=14:y=9[v{idx}]"
        )
    filters.append("[v0][v1]hstack=inputs=2[top]")
    filters.append("[v2][v3]hstack=inputs=2[bot]")
    filters.append("[top][bot]vstack=inputs=2[grid]")
    filter_complex = ";".join(filters)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(tl),
        "-i",
        str(tr),
        "-i",
        str(bl),
        "-i",
        str(br),
        "-filter_complex",
        filter_complex,
        "-map",
        "[grid]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote {out_mp4}")

    if also_webm:
        out_webm = out_mp4.with_suffix(".webm")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(out_mp4),
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "30",
                "-b:v",
                "0",
                "-row-mt",
                "1",
                str(out_webm),
            ],
            check=True,
        )
        print(f"Wrote {out_webm}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tl", type=Path, required=True, help="Top-left video (e.g. Source)")
    parser.add_argument("--tr", type=Path, required=True, help="Top-right video (e.g. SVT-AV1)")
    parser.add_argument("--bl", type=Path, required=True, help="Bottom-left video (e.g. DCVC-UF)")
    parser.add_argument("--br", type=Path, required=True, help="Bottom-right video (e.g. PointStream)")
    parser.add_argument("--tl-label", default="Source")
    parser.add_argument("--tr-label", default="SVT-AV1")
    parser.add_argument("--bl-label", default="DCVC-UF")
    parser.add_argument("--br-label", default="PointStream Full-FG")
    parser.add_argument("--tile-width", type=int, default=960)
    parser.add_argument("--tile-height", type=int, default=540)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--webm", action="store_true", help="Also emit VP9 .webm alongside MP4")
    args = parser.parse_args()
    build_grid(
        args.tl,
        args.tr,
        args.bl,
        args.br,
        (args.tl_label, args.tr_label, args.bl_label, args.br_label),
        args.out,
        tile_w=args.tile_width,
        tile_h=args.tile_height,
        crf=args.crf,
        also_webm=args.webm,
    )


if __name__ == "__main__":
    main()
