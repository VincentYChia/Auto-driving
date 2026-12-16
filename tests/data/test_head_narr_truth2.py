"""``pilot_sft/heads/narr_truth2.py`` (NARRATION_PLAN N8): the consensus truth and its halves."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_eval as ne  # noqa: E402
import narr_truth2 as nt  # noqa: E402

LIVE = [[1.0 * (k + 1), 0.0] for k in range(8)]


def moved(dx):
    return LIVE[:7] + [[8.0 + dx, 0.0]]


def test_judge_object_uses_medians():
    bands = ne.fixed_bands({"edges": [100.0], "p90": {"0": 0.5, "1": 3.0}})
    j = nt.judge_object([(4.0, 4.0, 0.0), (5.0, 5.0, 0.0), (0.2, 0.2, 0.0)], [0.1, 3.0, 0.2], 50, bands)
    assert j["effect_m"] == 4.0 and j["noise_m"] == 0.2 and j["causal"] and j["how"] == "held back"
    assert not nt.judge_object([(1.5, 1.5, 0.0)] * 3, [1.0, 0.9, 0.8], 50, bands)["causal"]  # 1.5 < 2 x 0.9
    assert not nt.judge_object([(2.0, 2.0, 0.0)] * 3, [], 500, bands)["causal"]  # band fallback: 2.0 < 3.0
    assert nt.judge_object([(2.0, 2.0, 0.0)] * 3, [], 50, bands)["causal"]


def test_truth_halves_and_stability():
    rec = {"ego_speed": 4.0, "log": "x_1_2", "objects": [{"track": "a", "lead": True, "rect": [0, 0, 10, 10]},
                                                         {"track": "b", "lead": False, "rect": [50, 0, 60, 10]}]}
    P = {"live": LIVE}
    for k in range(6):  # a: big effect in every version; b: big only in half A's versions
        P[f"obj0b{k}"] = moved(5.0)
        P[f"obj1b{k}"] = moved(6.0 if k < 3 else 0.1)
    for j in range(8):
        P[f"ctrl0c{j}"] = moved(0.1)
        P[f"ctrl1c{j}"] = moved(0.1)
    bands = ne.fixed_bands({"edges": [], "p90": {"0": 1.0}})
    T = nt.truth({"t": rec}, {"t": P}, bands)
    TA, TB = nt.truth({"t": rec}, {"t": P}, bands, "A"), nt.truth({"t": rec}, {"t": P}, bands, "B")
    assert TA["t"]["main"] == "b" and TB["t"]["main"] == "a"
    assert T["t"]["main"] == "a"  # all six versions: b's median is 3.05 m, a's 5 m
    assert abs(nt.ceiling(0.82) - 0.9) < 1e-3 and abs(nt.ceiling(1.0) - 1.0) < 1e-9


def test_margin_silences_borderline_causes():
    bands = ne.fixed_bands({"edges": [], "p90": {"0": 1.0}})
    j1 = nt.judge_object([(1.3, 1.3, 0.0)] * 3, [0.5, 0.5, 0.6], 50, bands)
    j2 = nt.judge_object([(1.3, 1.3, 0.0)] * 3, [0.5, 0.5, 0.6], 50, bands, k=1.5)
    assert j1["causal"] and not j2["causal"]


def test_union_adds_the_detection_versions():
    rec = {"ego_speed": 4.0, "log": "x_1_2", "objects": [{"track": "a", "lead": True, "rect": [0, 0, 10, 10]}]}
    P = {"live": LIVE}
    for k in range(6):
        P[f"obj0b{k}"] = moved(0.5)  # the recordings' box hides too little
    for k in range(4):
        P[f"obj0d{k}"] = moved(5.0)  # the detection's box removes it
    for j in range(8):
        P[f"ctrl0c{j}"] = moved(0.1)
    bands = ne.fixed_bands({"edges": [], "p90": {"0": 1.0}})
    assert nt.truth({"t": rec}, {"t": P}, bands)["t"]["main"] is None
    assert nt.truth({"t": rec}, {"t": P}, bands, union=True)["t"]["main"] == "a"  # mean of the two shapes: (0.5 + 5.0) / 2


def test_control_summary():
    import narr_control as nc
    rec = {"ego_speed": 4.0, "objects": [{"track": "c0", "name": "traffic light", "lead": False, "rect": [300, 20, 310, 45]}]}
    P = {"live": LIVE, **{f"obj0b{k}": moved(4.0) for k in range(6)}, **{f"ctrl0c{j}": moved(0.1) for j in range(8)}}
    bands = ne.fixed_bands({"edges": [], "p90": {"0": 1.0}})
    s, frames = nc.summarize({"t": rec}, {"t": P}, bands)
    assert s["frames_where_it_moves_the_plan"] == 1 and s["cause_by_class"] == {"traffic light": 1}
