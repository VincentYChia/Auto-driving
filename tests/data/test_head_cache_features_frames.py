"""RL_PLAN D4: ``cache_features.py`` with four camera frames. The stored tokens start at the current (last) image,
and navtest's past frames come oldest first from ``past_frames.py navtest --steps 3``'s output."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft"))

cf = pytest.importorskip("cache_features")
tl = pytest.importorskip("train_lora")

VS, PAD, END = 7, 9, 8


def expand(ids, n_visual):
    out = []
    for i in ids:
        out.extend([PAD] * n_visual if i == PAD else [i])
    return out


def test_last_image_start_matches_the_expanded_sequence():
    text = [1, 2, VS, PAD, END, VS, PAD, END, VS, PAD, END, VS, PAD, END, 3, 4, 5]  # four frames, then the prompt
    n_visual, n_images = 6, 4
    last = cf.last_index(text, VS)
    start = last + (n_images - 1) * (n_visual - 1)
    full = expand(text, n_visual)
    assert full[start] == VS and VS not in full[start + 1:]
    assert len(full) - start == len(text) - last + n_visual - 1  # the stored-token count the script expects
    one = [1, 2, VS, PAD, END, 3]
    assert cf.last_index(one, VS) == one.index(VS)  # one frame: unchanged


def test_navtest_past_files_oldest_first(tmp_path):
    (tmp_path / "cam_f0").mkdir()
    json.dump([{"id": "p15", "image": "cam_f0/p15.jpg"}], open(tmp_path / "inputs_past.json", "w"))
    records = [{"id": "a", "image": "/nt/a.jpg"}, {"id": "b", "image": "/nt/b.jpg"}]
    past_map = {"a": ["b", None, "p15"], "b": [None, None, None]}  # newest first: 0.5, 1.0, 1.5 s
    out = cf.navtest_past_files(records, past_map, str(tmp_path))
    assert out["a"] == [os.path.join(str(tmp_path), "cam_f0/p15.jpg"), None, "/nt/b.jpg"]
    assert out["b"] == [None, None, None]
    it = tl.with_frames({"image": "/nt/a.jpg", "past_images": out["a"], "prompt": "Front camera image (CAM_F0)."}, 4)
    assert it["frames"] == [os.path.join(str(tmp_path), "cam_f0/p15.jpg"), "/nt/a.jpg", "/nt/b.jpg", "/nt/a.jpg"]
