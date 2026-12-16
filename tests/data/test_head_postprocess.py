"""R32's post-processing (``pilot_sft/heads/postprocess.py``): what each family does to a path, and the pick rule."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import postprocess as pp  # noqa: E402

STRAIGHT = [[2.0 * (i + 1), 0.0] for i in range(8)]  # 16 m in 4 s, 4 m/s
LANE = [[2.0 * (i + 1), min(3.5, 0.5 * (i + 1))] for i in range(8)]  # a 3.5-m lane change done by 3.5 s


def arc(pts):
    p = [(0.0, 0.0)] + [tuple(x) for x in pts]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p, p[1:]))


def test_speed_keeps_the_curve_and_covers_f_of_its_length():
    out = pp.speed(LANE, 0.85)
    assert arc(out) == pytest.approx(0.85 * arc(LANE), abs=2e-3)
    assert out[-1][1] < 3.5  # at 4 s the slowed car has not finished the sideways move
    assert pp.speed(STRAIGHT, 0.9) == [[round(1.8 * (i + 1), 3), 0.0] for i in range(8)]


def test_forward_keeps_the_full_sideways_move():
    out = pp.forward(LANE, 0.85)
    assert [p[1] for p in out] == [p[1] for p in LANE] and out[-1][0] == pytest.approx(13.6)


def test_whole_shrinks_the_sideways_move_too():
    out = pp.whole(LANE, 0.85)
    assert out[-1] == [pytest.approx(13.6), pytest.approx(0.85 * 3.5)]


def test_accel_keeps_braking_and_current_speed_and_scales_only_the_speed_up():
    braking = [[1.8 * (i + 1) - 0.05 * (i + 1) ** 2, 0.0] for i in range(8)]  # slowing from 3.6 m/s
    assert pp.accel(braking, 0.0, v0=3.6) == [[round(x, 3), 0.0] for x, _ in braking]
    speeding = [[0.5 * (i + 1) + 0.25 * (i + 1) ** 2, 0.0] for i in range(8)]  # from 1 m/s, speeding up
    assert pp.accel(speeding, 0.0, v0=1.0)[-1][0] == pytest.approx(4.0)  # k = 0: 1 m/s for 4 s
    half = pp.accel(speeding, 0.5, v0=1.0)[-1][0]
    assert half == pytest.approx(4.0 + 0.5 * (speeding[-1][0] - 4.0), abs=1e-3)
    assert pp.accel(speeding, 1.0, v0=1.0)[-1][0] == pytest.approx(speeding[-1][0])


def test_accel_steps_never_faster_than_the_current_speed_in_any_step():
    import math
    # starts slower than v0 = 3 m/s, then speeds up past it: accel (distance) catches up faster than v0, accel_steps not
    plan = [[x, 0.0] for x in (1.0, 2.0, 3.5, 5.5, 8.0, 11.0, 14.5, 18.5)]
    steps = lambda w: [math.hypot(b[0] - a[0], b[1] - a[1]) / 0.5 for a, b in zip([[0.0, 0.0]] + w, w)]
    assert max(steps(pp.accel(plan, 0.0, v0=3.0))) > 3.0 + 1e-6
    out = pp.accel_steps(plan, 0.0, v0=3.0)
    assert max(steps(out)) <= 3.0 + 2e-3
    assert out[:3] == [[1.0, 0.0], [2.0, 0.0], [3.5, 0.0]]  # slower steps unchanged
    assert pp.accel_steps(plan, 1.0, v0=3.0) == plan
    half = pp.accel_steps(plan, 0.5, v0=3.0)
    assert half[-1][0] == pytest.approx(3.5 + sum(3.0 + 0.5 * (v - 3.0) for v in steps(plan)[3:]) * 0.5, abs=1e-3)
    assert pp.parse("accelv025") == ("accelv", 0.25)
    assert pp.apply("accelv", 0.0, plan, 3.0) == out


def test_maneuver_labels_from_the_models_own_path():
    assert pp.maneuver(STRAIGHT) == "straight"
    assert pp.maneuver(LANE) == "lane change or curve"
    turn = [[2.0 * math.sin(a), 2.0 * (1 - math.cos(a))] for a in [0.25 * (i + 1) for i in range(8)]]
    assert pp.maneuver(turn) == "turn"


def test_r32_picks_the_best_navdev_score_that_keeps_r31s_collision_level():
    def row(pdms, coll):
        return {"navdev": {"pdms": pdms}, "navdev_all": {"collision_scenes": coll}}
    res = {"speed100": row(89.46, 43), "speed092": row(90.01, 36), "speed085": row(89.61, 27),
           "accel050": row(89.95, 26), "forward085": row(89.80, 22), "whole090": row(89.10, 20)}
    assert pp.choose(res) == "forward085"  # accel050 is 0.15 above it, a tie, and forward085 has fewer collisions
    res["accel050"] = row(90.20, 26)
    assert pp.choose(res) == "accel050"  # 0.40 above every other variant that keeps the collision level
    assert len({pp.name(k, f) for k, f in pp.VARIANTS}) == len(pp.VARIANTS) == 30


def test_parse_reads_a_variant_name():
    assert pp.parse("speed094") == ("speed", 0.94) and pp.parse("accel000") == ("accel", 0.0)
    assert all(pp.parse(pp.name(k, f)) == (k, f) for k, f in pp.VARIANTS)


def test_retime_keeps_the_base_shape_and_only_slows():
    base = [[2.0 * i, 0.5 * i] for i in range(1, 9)]  # a straight diagonal, about 2.06 m per step
    slower = [[1.0 * i, 0.0] for i in range(1, 9)]  # 1 m per step, another shape
    out = pp.retime(base, slower)
    seg = math.hypot(2.0, 0.5)
    for i, (x, y) in enumerate(out, start=1):
        assert abs(y - 0.25 * x) < 1e-3  # on the base's line
        assert abs(math.hypot(x, y) - min(1.0 * i, seg * i)) < 1e-2  # the slower distance
    faster = [[3.0 * i, 0.0] for i in range(1, 9)]
    assert pp.retime(base, faster) == [[round(v, 3) for v in p] for p in base]  # never ahead of the base
    free = pp.retime(base, faster, slow_only=False)
    assert free[0][0] > base[0][0] and free[-1] == [round(v, 3) for v in base[-1]]  # ahead, clamped at the base's end
