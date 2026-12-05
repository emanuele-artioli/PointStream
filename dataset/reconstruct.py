#!/usr/bin/env python3
"""Verify PointStream-Bench receipts, print headline summaries, or trigger reproduction."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).resolve().parent / "manifest.json"


def cmd_verify() -> int:
    data = json.loads(MANIFEST.read_text())
    ok = 0
    for entry in data["receipts"]:
        path = ROOT / entry["path"]
        if not path.exists():
            print(f"MISSING: {entry['path']}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            print(f"HASH MISMATCH: {entry['path']} (expected {entry['sha256']}, got {digest})", file=sys.stderr)
            return 1
        ok += 1
    print(f"OK: {ok}/{len(data['receipts'])} PointStream-Bench receipts verified.")
    return 0


def cmd_summary() -> int:
    data = json.loads(MANIFEST.read_text())
    print(f"{data['name']} v{data['version']} — {len(data['receipts'])} verified receipts")
    for entry in data["receipts"]:
        print(f"  - [{entry['cohort']}] {entry['id']}: {entry['path']} ({entry['bytes']:,} B)")
    return 0


def cmd_reproduce(out_dir: Path) -> int:
    script = ROOT / "scripts" / "reproduce-tomm"
    if not script.exists():
        print(f"Missing reproduction script: {script}", file=sys.stderr)
        return 1
    subprocess.run([str(script), str(out_dir)], check=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Verify SHA-256 digests of all indexed receipts.")
    sub.add_parser("summary", help="Print manifest summary.")
    rep = sub.add_parser("reproduce", help="Run scripts/reproduce-tomm into --out.")
    rep.add_argument("--out", type=Path, required=True, help="Output directory for reproduced figures/tables.")
    args = parser.parse_args()
    if args.command == "verify":
        return cmd_verify()
    if args.command == "summary":
        return cmd_summary()
    return cmd_reproduce(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
