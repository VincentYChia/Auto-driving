"""``pilot_sft/heads/narr_route.py`` (NARRATION_PLAN N13): the route command as a cause."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_route as nr  # noqa: E402

PROMPT = "Front camera image (CAM_F0).\nEgo state: speed 5.0 m/s.\nRoute command: turn left.\nPredict the path."


def test_command_line():
    assert nr.command_of(PROMPT) == "left"
    p = nr.with_command(PROMPT, "none")
    assert "Route command: none given." in p and nr.command_of(p) == "none"
    assert p.split("\n")[0] == PROMPT.split("\n")[0]


def test_verdicts_and_summary():
    left = [[1.0 * (k + 1), 0.3 * (k + 1) ** 1.5] for k in range(8)]
    straight = [[1.0 * (k + 1), 0.0] for k in range(8)]
    paths = {"a": {"live": left, "cmd_none": straight, "cmd_right": straight},
             "b": {"live": straight, "cmd_none": straight}}
    V = nr.verdicts(paths, {"a": 2.0, "b": 2.0}, {"a": "left", "b": "straight"})
    assert V["a"]["follows_route"] and not V["b"]["follows_route"]
    s = nr.summarize(V, paths)
    assert s["follows_route"] == 1 and s["by_command_pct"]["left"]["follows_pct"] == 100.0
    assert s["turn_command_flips_under_the_opposite_pct"] == 100.0


def test_route_clause_and_score():
    import n6_labels as nl
    import narr_n2 as n2
    rv = {"follows_route": True}
    assert nl.with_route("Narration: turn left.", "turn left", rv) == "Narration: turn left: following the route."
    assert nl.with_route("Narration: slow down: holding back for the car ahead; without it, 6 m farther.", "slow down", rv) == \
        "Narration: slow down: holding back for the car ahead; without it, 6 m farther; following the route."
    assert nl.with_route("Narration: hold speed, turn left.", "hold speed, turn left", {"follows_route": False}) == \
        "Narration: hold speed, turn left: following the road."
    assert nl.with_route("Narration: hold speed.", "hold speed", {"follows_route": False}) == "Narration: hold speed."
    assert n2.narration_pick("turn left: following the route.", []) is None
    V = {"a": {"follows_route": True}, "b": {"follows_route": False}, "c": {"follows_route": True}}
    rows = {"a": "turn left: following the route.", "b": "turn left: following the road.", "c": "turn left: following the road."}
    r = nr.score_route(V, rows)
    assert r["route_precision_pct"] == 100.0 and r["route_recall_pct"] == 50.0 and r["road_but_route_decided"] == 1


def test_traffic_clause_parser_gate_and_score():
    import n6_gate as ng
    import n6_labels as nl
    import narr_control as nc
    import narr_n2 as n2
    cv = {"cause": {"how": "held back", "name": "traffic light"}}
    n = nl.with_clause("Narration: slow down: holding back for the car ahead; without it, 6 m farther.", nl.traffic_clause(cv))
    assert n == "Narration: slow down: holding back for the car ahead; without it, 6 m farther; holding back for the traffic light."
    assert nl.with_clause("Narration: slow down.", nl.traffic_clause(cv)) == "Narration: slow down: holding back for the traffic light."
    assert nl.traffic_clause({"cause": None}) == ""
    assert n2.narration_pick("slow down: holding back for the traffic light.", []) is None
    t = "slow down: holding back for the car ahead; without it, 6 m farther; holding back for the traffic light; following the route."
    assert ng.gated(t, 0.1, 0.5) == "slow down: holding back for the traffic light; following the route."
    assert nc.said_control(t) == ("held back", "traffic light")
    r = nc.score_control({"a": cv, "b": {"cause": None}}, {"a": {}, "b": {}}, {"a": t, "b": "hold speed."})
    assert r["precision_pct"] == 100.0 and r["recall_pct"] == 100.0 and r["agreement_pct"] == 100.0
