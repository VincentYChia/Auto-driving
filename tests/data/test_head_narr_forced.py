"""``pilot_sft/heads/narr_forced.py``: the pure parts of the forced-path narration test."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_forced as nf  # noqa: E402


def test_path_text_matches_training_format():
    assert nf.path_text([[1.04, -0.04], [2.0, 0.26]]) == "(1.0, 0.0) (2.0, 0.3)"  # no "-0.0"


def test_split_and_score():
    assert nf.split_narration(" slow down: car ahead braking.\nmore") == ("slow down", "car ahead braking")
    assert nf.split_narration(" hold speed.") == ("hold speed", None)
    straight = [[2.0 * (k + 1), 0.0] for k in range(8)]  # 4 m/s throughout
    rows = [{"path": straight, "speed": 4.0, "narration": "hold speed."},
            {"path": straight, "speed": 4.0, "narration": "slow down: car ahead stopped."}]
    s = nf.score(rows)
    assert s["items"] == 2 and s["what_exact_pct"] == 50.0 and s["gives_reason"] == 1 and s["lateral_pct"] == 100.0


def test_line_text():
    assert nf.line_text(" slow down: car ahead stopped.\nx") == "Slow down: car ahead stopped."
    assert nf.line_text("") == ""
