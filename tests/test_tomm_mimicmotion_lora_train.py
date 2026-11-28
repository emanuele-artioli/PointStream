"""CPU checks for the MimicMotion training input contract."""
import json

import numpy as np
import pytest

from experiments.tennis.tomm_mimicmotion_lora_train import manifest_records, read_clip


def test_manifest_requires_disjoint_splits(tmp_path):
    clip = tmp_path / "clip.npz"
    clip.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [
        {"split": "train", "path": "clip.npz"},
        {"split": "dev", "path": "clip.npz"},
    ]}))
    with pytest.raises(ValueError, match="overlap"):
        manifest_records(manifest)


def test_reject_wrong_clip_shape_or_dtype(tmp_path):
    clip = tmp_path / "clip.npz"
    np.savez(clip, rgb=np.zeros((1, 2, 3), dtype=np.uint8), pose=np.zeros((1, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="expected uint8"):
        read_clip(clip)
