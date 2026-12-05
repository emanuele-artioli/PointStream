"""Build temporal training pairs from authenticated historical K6b crop archives.

Requires an explicit complete TEST-identity audit; missing/uncertain records fail closed.
Runs on CPU with both input archives and output on local scratch, never on NFS.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ARCHIVES = {
    '20261023T093741Z-1ce1d61b': '33e037eb4a07541310f431c8bad4c78ffb6ffd1ee9ee51f976e75292b0f0bb1b',
    '20261023T192031Z-c32a29a2': '71e7bc58a0feaac2323b22d051bf6a64cf1eb605d8d41cb7320a6e8fca341c23',
}
TEST_IDS = {f'match{x}' for x in (1, 10, 11, 12, 13, *range(100, 138))}
TRAIN_CLIPS = ('alcaraz_hurkacz__002_', 'alcaraz_hurkacz__006_', 'alcaraz_hurkacz__011_')
DEV_CLIPS = ('medvedev_struff__006_', 'medvedev_struff__008_')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit_check(audit: dict[str, Any]) -> None:
    """Require evidence for all official TEST identities, including ambiguous clips."""
    rows = audit['test_clips']
    if len(rows) != len(TEST_IDS) or {row['id'] for row in rows} != TEST_IDS:
        raise ValueError('audit must cover every official TEST clip exactly once')
    for row in rows:
        if row.get('disjoint_from_rotterdam_alcaraz_hurkacz_and_dubai_medvedev_struff') is not True:
            raise ValueError(f"TEST overlap unresolved: {row['id']}")
        if not row.get('evidence') or not row.get('source_sha256'):
            raise ValueError(f"missing TEST provenance: {row['id']}")
    if not audit.get('audit_method'):
        raise ValueError('audit_method is required')


def put(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    info.mode = 0o644
    info.mtime = 0
    tar.addfile(info, io.BytesIO(payload))


def build(archives: list[Path], audit_path: Path, output: Path) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text())
    audit_check(audit)
    identified: dict[str, Path] = {}
    for path in archives:
        sha = digest(path)
        jobs = [job for job, expected in ARCHIVES.items() if expected == sha]
        if len(jobs) != 1 or jobs[0] in identified:
            raise ValueError(f'unrecognized or duplicate input archive: {path}')
        identified[jobs[0]] = path
    if set(identified) != set(ARCHIVES):
        raise ValueError('both authenticated K6b crop archives are required')
    if output.exists():
        raise FileExistsError(output)
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    # Exclusive creation prevents accidental overwrite of an earlier artifact.
    with output.open('xb') as out, tarfile.open(fileobj=out, mode='w|') as result:
        for job, path in sorted(identified.items()):
            with tarfile.open(path, mode='r|*') as source:
                for member in source:
                    if not member.isfile() or not member.name.startswith('publish/fit/') or not member.name.endswith('.npz'):
                        continue
                    stream = source.extractfile(member)
                    if stream is None:
                        raise ValueError(f'missing payload: {member.name}')
                    content = stream.read()
                    with np.load(io.BytesIO(content), allow_pickle=False) as a:
                        t, rgb, pose = a['t'], a['image'], a['pose']
                    if rgb.shape != pose.shape or rgb.shape[1:] != (784, 512, 3) or rgb.dtype != np.uint8 or pose.dtype != np.uint8 or len(t) != len(rgb):
                        raise ValueError(f'invalid crop data: {member.name}')
                    filename = Path(member.name).name
                    if filename.startswith(TRAIN_CLIPS):
                        split = 'train'
                    elif filename.startswith(DEV_CLIPS):
                        split = 'dev'
                    else:
                        raise ValueError(f'unapproved source clip: {member.name}')
                    for start in range(0, len(t) - 15, 16):
                        ticks = t[start:start + 16]
                        if not np.all(np.diff(ticks) == 1):
                            continue
                        # Same resize and channel swap used by _prepare_pose_tensor.
                        images = np.stack([cv2.resize(x, (512, 768), interpolation=cv2.INTER_LINEAR) for x in rgb[start:start + 16]])
                        maps = np.stack([cv2.resize(x[:, :, ::-1], (512, 768), interpolation=cv2.INTER_LINEAR) for x in pose[start:start + 16]])
                        payload = io.BytesIO()
                        np.savez_compressed(payload, rgb=images, pose=maps)
                        data = payload.getvalue()
                        sequence_sha = hashlib.sha256(images.tobytes()).hexdigest()
                        if sequence_sha in seen and seen[sequence_sha] != split:
                            raise ValueError('identical RGB sequence in both splits')
                        seen[sequence_sha] = split
                        name = f'records/{split}/{len(rows):06d}.npz'
                        put(result, name, data)
                        rows.append({'split': split, 'path': name, 'sha256': hashlib.sha256(data).hexdigest(),
                                     'source_job': job, 'source_archive_sha256': ARCHIVES[job],
                                     'source_member': member.name, 'source_member_sha256': hashlib.sha256(content).hexdigest(),
                                     'rgb_sha256': sequence_sha, 'ticks': [int(ticks[0]), int(ticks[-1])]})
        if not any(r['split'] == 'train' for r in rows) or not any(r['split'] == 'dev' for r in rows):
            raise ValueError('train and development splits must both be nonempty')
        manifest = {'records': rows, 'test_identity_audit_sha256': digest(audit_path),
                    'train_clips': list(TRAIN_CLIPS), 'dev_clips': list(DEV_CLIPS),
                    'train_match': 'alcaraz_hurkacz/rotterdam-2025', 'dev_match': 'medvedev_struff/dubai-2025',
                    'pose_convention': 'MimicMotion RGB, k6b channels reversed'}
        put(result, 'manifest.json', json.dumps(manifest, sort_keys=True, indent=2).encode())
        put(result, 'test_identity_audit.json', audit_path.read_bytes())
    return {'archive': str(output), 'sha256': digest(output), 'train': sum(r['split'] == 'train' for r in rows),
            'dev': sum(r['split'] == 'dev' for r in rows)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, action='append', required=True)
    p.add_argument('--test-identity-audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(build(args.archive, args.test_identity_audit, args.output), sort_keys=True))


if __name__ == '__main__':
    main()
