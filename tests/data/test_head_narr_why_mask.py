"""``pilot_sft/heads/narr_why_mask.py``: the pure parts of the narration "why" masking test."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_why_mask as nwm  # noqa: E402


def test_reason_and_car_ahead():
    assert nwm.reason("(1.0, 0.0)\nNarration: slow down: car ahead braking.") == "car ahead braking"
    assert nwm.reason("(1.0, 0.0)\nNarration: hold speed.") is None
    assert nwm.reason("(1.0, 0.0)") is None
    assert nwm.names_car_ahead("x\nNarration: stop: car ahead stopped, close.")
    assert nwm.names_car_ahead("x\nNarration: slow down: slower car ahead.")
    assert not nwm.names_car_ahead("x\nNarration: slow down: pedestrian on right.")


def test_line_and_mask_name():
    prompt = "Front camera image (CAM_F0).\nInstructor: car ahead stopped.\nPredict the path."
    assert nwm.with_line(prompt, "Instructor: nothing notable.").split("\n")[1] == "Instructor: nothing notable."
    assert nwm.masked_name("images/a.jpg", [1, 2.0, 3, 4]) == "mask|images/a.jpg|1,2,3,4"
    assert abs(nwm.travel([[3.0, 4.0], [6.0, 8.0]]) - 10.0) < 1e-9
