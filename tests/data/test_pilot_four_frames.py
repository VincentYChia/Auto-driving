"""RL_PLAN D4: four camera frames (-1.5, -1.0, -0.5 s and now) from a view with three past images."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft"))

tl = pytest.importorskip("train_lora")


def test_four_frames_from_three_past_images():
    it = {"image": "now.jpg", "past_images": ["m15.jpg", None, "m05.jpg"], "prompt": "Front camera image (CAM_F0).\nEgo state: x"}
    out = tl.with_frames(it, 4)
    assert out["frames"] == ["m15.jpg", "now.jpg", "m05.jpg", "now.jpg"]
    assert out["prompt"].split("\n")[0] == "Front camera images (CAM_F0) at -1.5, -1.0, -0.5 and 0 s, oldest first."
    assert tl.with_frames(it, 2)["frames"] == ["now.jpg", "now.jpg"]  # -1.0 s missing: the current image


def test_old_view_unchanged_and_four_frames_need_the_new_view():
    it = {"image": "now.jpg", "past_images": ["m10.jpg", "m05.jpg"], "prompt": "Front camera image (CAM_F0)."}
    assert tl.with_frames(it, 3)["frames"] == ["m10.jpg", "m05.jpg", "now.jpg"]
    with pytest.raises(ValueError):
        tl.with_frames(it, 4)
