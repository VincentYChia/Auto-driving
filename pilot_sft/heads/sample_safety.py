"""docs/archive/RL_PLAN.md A2: are safe paths in the policy's own samples? Analysis only, navdev.

For R28's single model (the seed-2 soup): K sampled paths per navdev scene at its sampling setting (predicted first if
missing, GPU), each scored by NAVSIM v1.1 on navdev. On the scenes where its deterministic path has an at-fault
collision: how many have at least one collision-free sample, and how many samples collide on average. If most such
scenes have a safe sample, RL can move probability toward it; if few do, the fix needs information, not reward.

    python pilot_sft/heads/sample_safety.py [--k 8]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import single_pick as sp  # noqa: E402

RUN, W, STEPS = "c-r152-l12-18-24-s2-soup", "soup", 2


def summarize(single_nc: dict, samples_nc: list) -> dict:
    """single_nc: token -> NC of the deterministic path; samples_nc: one token -> NC dict per sample."""
    toks = sorted(single_nc)
    coll = [t for t in toks if single_nc[t] == 0]
    safe_any = [t for t in coll if any(s.get(t, 0.0) > 0 for s in samples_nc)]
    k = len(samples_nc)
    per_scene = {t: sum(1 for s in samples_nc if s.get(t, 0.0) == 0) for t in coll}
    return {"scenes": len(toks), "k": k, "single_collision_scenes": len(coll),
            "with_a_safe_sample": len(safe_any),
            "mean_colliding_samples_in_those_scenes": round(sum(per_scene.values()) / max(len(coll), 1), 2),
            "colliding_samples_per_scene": per_scene,
            "best_of_k_collision_scenes": sum(1 for t in toks if all(s.get(t, 0.0) == 0 for s in samples_nc)),
            "mean_sample_collision_pct": round(100 * sum(sum(1 for t in toks if s.get(t, 0.0) == 0) for s in samples_nc)
                                               / max(k * len(toks), 1), 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()
    run = os.path.join(driver.P["heads"], RUN)
    base = os.path.join(run, f"navdev_{W}", f"steps{STEPS}")
    if not all(os.path.exists(os.path.join(base, f"sample_{j}", "shard_000_of_001.jsonl")) for j in range(a.k)):
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "predict_head.py"),
                        "--run", run, "--weights", W, "--split", "navdev", "--cache",
                        os.path.join(driver.P["cache"], "dev"), "--steps", str(STEPS), "--k", str(a.k), "--scales", "1"],
                       check=True, stdout=subprocess.DEVNULL)

    def nc_of(folder: str) -> dict:
        if driver.score(folder, "navdev") is None:
            raise SystemExit(f"could not score {folder}")
        t = sp.scores_table(f"{driver.score_name(folder)}_navdev_v1")
        return t["no_at_fault_collisions"].astype(float).to_dict()

    res = summarize(nc_of(os.path.join(base, "single")), [nc_of(os.path.join(base, f"sample_{j}")) for j in range(a.k)])
    out = os.path.join(driver.P["heads"], "choices", "a2_sample_safety.json")
    driver.write_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "colliding_samples_per_scene"}))


if __name__ == "__main__":
    main()
