"""docs/archive/RL_PLAN.md step B: one arm's measures on navdev and navdev_all (desktop, CPU only).

For a run's weights (default: the average of its last five saves), the navdev paths its job wrote are scored on navdev
(743 scenes, navtest's filter: PDMS) and on navdev_all (all 1,990 scored dev-v2 scenes: collision scenes, more
power). Optionally the same paths driven slower along their shape (R31's step) at each ``--speeds`` factor.

    python pilot_sft/heads/b_eval.py --run c-r152-l12-18-24-s2-soup-b0 [--weights avg_3000_5000] [--speeds 0.92,0.88,0.85]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import single_pick as sp  # noqa: E402
import speed_pick  # noqa: E402


def slowed_folder(src: str, f: float) -> str:
    """``<src>/../single_s<f>`` with every waypoint at the fraction f of its arc length (R31's step)."""
    dst = os.path.join(os.path.dirname(src), f"single_{speed_pick.tag(f)}")
    out = os.path.join(dst, "shard_000_of_001.jsonl")
    if not os.path.exists(out):
        os.makedirs(dst, exist_ok=True)
        with open(os.path.join(src, "shard_000_of_001.jsonl"), encoding="utf-8") as fi, open(out + ".part", "w", encoding="utf-8") as fo:
            for line in fi:
                if line.strip():
                    r = json.loads(line)
                    r["waypoints"] = speed_pick.slow_path(r["waypoints"], f)
                    fo.write(json.dumps(r) + "\n")
        os.replace(out + ".part", out)
    return dst


def measure_all(folder: str) -> dict:
    """navdev (PDMS, collision scenes) and navdev_all (collision scenes, PDMS) of one path folder."""
    nd = sp.measure(folder, "navdev")
    name = f"{driver.score_name(folder)}_navdev_all_v1"
    if sp.scores_table(name) is None:
        driver.SCORER(folder, "navdev_all", name)
    t = sp.scores_table(name)
    nc = t["no_at_fault_collisions"].astype(float)
    return {"navdev": nd, "navdev_all": {"scenes": int(len(t)), "pdms": round(100 * float(t["score"].astype(float).mean()), 2),
                                         "collision_scenes": int((nc == 0).sum()),
                                         "collision_pct": round(100 * float((nc == 0).mean()), 2)}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--weights", default="avg_3000_5000")
    p.add_argument("--speeds", default="", help="comma-separated speed factors for R31's slowed paths")
    a = p.parse_args()
    folder = os.path.join(driver.P["heads"], a.run, f"navdev_{a.weights}", "steps2", "single")
    if not os.path.exists(os.path.join(folder, "shard_000_of_001.jsonl")):
        raise SystemExit(f"no navdev paths: {folder}")
    res = {"run": a.run, "weights": a.weights, "speed_1.00": measure_all(folder)}
    for f in [float(x) for x in a.speeds.split(",") if x]:
        res[f"speed_{f:.2f}"] = measure_all(slowed_folder(folder, f))
    out = os.path.join(driver.P["heads"], "choices", f"b_eval_{a.run}_{a.weights}.json")
    driver.write_json(out, res)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
