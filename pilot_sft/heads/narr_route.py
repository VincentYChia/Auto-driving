"""NARRATION_PLAN N13: does the default's plan follow the route? The route command line of the prompt replaced, the
default re-run (exact text intervention: same image, no sampling noise).

    python pilot_sft/heads/narr_route.py run --adapter <H1> --view <v1-hard-p12> --split dev --writer-run <B0> --out <dir>
    python pilot_sft/heads/narr_route.py run --adapter <H1> --view <view> --navtest navtest_inputs.json --writer-run <B0> --out <dir>
    python pilot_sft/heads/narr_route.py summarize --paths <dir>/paths.json --out <dir>/summary.json

Variants per frame: ``live`` (the frame's own command) and ``cmd_<name>`` for each of "turn left", "go straight",
"turn right" and "none given". The plan follows the route when removing it (``cmd_none``) moves the 4-s point by at
least ``narr_eval.CAUSAL_M``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

COMMANDS = {"left": "turn left", "straight": "go straight", "right": "turn right", "none": "none given"}
PREFIX = "Route command: "


def command_of(prompt: str):
    """The command key of a prompt's route line, or None."""
    for line in prompt.split(chr(10)):
        if line.startswith(PREFIX):
            text = line[len(PREFIX):].rstrip(".").strip()
            return next((k for k, v in COMMANDS.items() if v == text), None)
    return None


def with_command(prompt: str, key: str) -> str:
    """The prompt with its route line set to ``COMMANDS[key]``."""
    return chr(10).join(f"{PREFIX}{COMMANDS[key]}." if l.startswith(PREFIX) else l for l in prompt.split(chr(10)))


def verdicts(paths: dict, speeds: dict, commands: dict) -> dict:
    """token -> {command, follows_route, move_m, along_m, across_m, what, what_without}."""
    import narr_eval as ne
    import narr_what as nw
    out = {}
    for tok, P in paths.items():
        if "live" not in P or "cmd_none" not in P:
            continue
        d, al, ac = ne.end_move(P["live"], P["cmd_none"])
        v = speeds.get(tok, 0.0)
        out[tok] = {"command": commands.get(tok), "follows_route": bool(d >= ne.CAUSAL_M), "move_m": round(d, 3),
                    "along_m": round(al, 3), "across_m": round(ac, 3), "what": nw.describe(P["live"], v)["text"],
                    "what_without": nw.describe(P["cmd_none"], v)["text"]}
    return out


def summarize(V: dict, paths: dict) -> dict:
    import narr_eval as ne
    by_cmd = defaultdict(Counter)
    by_what = defaultdict(Counter)
    opposite = Counter()
    for tok, r in V.items():
        by_cmd[r["command"]][r["follows_route"]] += 1
        by_what[r["what"].split(",")[0] + (" (" + r["what"].split(", ")[1] + ")" if ", " in r["what"] else "")][r["follows_route"]] += 1
        c = r["command"]
        if c in ("left", "right"):
            other = paths[tok].get("cmd_" + ("right" if c == "left" else "left"))
            if other is not None:
                opposite[ne.end_move(paths[tok]["live"], other)[0] >= ne.CAUSAL_M] += 1
    share = lambda c: round(100 * c[True] / max(1, c[True] + c[False]), 1)
    ex = [dict(token=t, **r) for t, r in list(V.items()) if r["follows_route"]][:12]
    return {"frames": len(V), "follows_route": sum(r["follows_route"] for r in V.values()),
            "follows_route_pct": round(100 * np.mean([r["follows_route"] for r in V.values()]), 1) if V else None,
            "by_command_pct": {str(k): {"frames": v[True] + v[False], "follows_pct": share(v)} for k, v in by_cmd.items()},
            "by_what_pct": {k: {"frames": v[True] + v[False], "follows_pct": share(v)} for k, v in sorted(by_what.items()) if v[True] + v[False] >= 20},
            "turn_command_flips_under_the_opposite_pct": share(opposite), "examples": ex}


def cmd_run(a) -> None:
    import torch  # noqa: F401
    import train_lora
    from narr_interventions import Driver
    if a.navtest:
        import narr_forced as nf
        items = {it["id"].rsplit("/", 1)[-1]: it for it in nf.navtest_items(a.navtest, a.adapter)}
        for it in items.values():
            it["file"] = it["image"]
    else:
        items = {it["id"].rsplit("/", 1)[-1]: it for it in train_lora.read_jsonl(os.path.join(a.view, f"{a.split}.jsonl"))}
    if a.tokens:  # N14: only the frames of a labels or scenes file
        keep = set(json.load(open(a.tokens, encoding="utf-8"))["scenes"])
        items = {t: it for t, it in items.items() if t in keep}
    if a.limit:
        items = dict(list(items.items())[: a.limit])
    drv = Driver(a.model, a.adapter, a.view, os.path.join(a.writer_run, f"{a.writer_weights}.pt"), a.steps)
    jobs = [(tok, "live", it) for tok, it in items.items()]
    jobs += [(tok, f"cmd_{k}", dict(it, prompt=with_command(it["prompt"], k))) for tok, it in items.items() for k in COMMANDS]
    jobs.sort(key=lambda j: j[0])
    out, frames = {}, {}
    for s in range(0, len(jobs), a.bs):
        part = jobs[s:s + a.bs]
        fr = []
        for tok, _, it in part:
            if tok not in frames:
                frames.clear() if len(frames) > 64 else None
                frames[tok] = drv.frame(items[tok])
            fr.append(frames[tok])
        for (tok, name, _), p in zip(part, drv.paths([j[2] for j in part], fr)):
            out.setdefault(tok, {})[name] = np.round(p, 3).tolist()
        if (s // a.bs) % 100 == 0:
            print(f"{s + len(part)}/{len(jobs)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "paths.json"), "w"))
    json.dump({t: it["meta"]["speed"] for t, it in items.items()}, open(os.path.join(a.out, "speeds.json"), "w"))
    json.dump({t: command_of(it["prompt"]) for t, it in items.items()}, open(os.path.join(a.out, "commands.json"), "w"))
    print(json.dumps({"frames": len(out)}))


def said_route(narration: str):
    """"route", "road" or None: what a narration says about the route."""
    t = narration.lower()
    return "route" if "following the route" in t else "road" if "following the road" in t else None


def score_route(V: dict, rows: dict) -> dict:
    """N14: against N13's verdicts. Precision of "following the route", its recall over route-driven plans, and how
    often "following the road" is said of a plan the route did decide."""
    said = {t: said_route(rows[t]) for t in V if t in rows}
    route_said = [t for t, x in said.items() if x == "route"]
    driven = [t for t in said if V[t]["follows_route"]]
    road_said = [t for t, x in said.items() if x == "road"]
    agree = sum(1 for t, x in said.items() if (x == "route") == V[t]["follows_route"])
    return {"frames": len(said), "says_route": len(route_said), "route_precision_pct": round(100 * np.mean([V[t]["follows_route"] for t in route_said]), 1) if route_said else None,
            "route_driven": len(driven), "route_recall_pct": round(100 * np.mean([said[t] == "route" for t in driven]), 1) if driven else None,
            "says_road": len(road_said), "road_but_route_decided": sum(1 for t in road_said if V[t]["follows_route"]),
            "route_agreement_pct": round(100 * agree / max(1, len(said)), 1)}


def cmd_score(a) -> None:
    V = json.load(open(a.summary, encoding="utf-8"))["frames"]
    out = {}
    for spec in a.narrations.split(","):
        label, fn = spec.split("=", 1)
        rows = {json.loads(l)["id"].rsplit("/", 1)[-1]: json.loads(l)["narration"] for l in open(fn, encoding="utf-8") if l.strip()}
        out[label] = score_route(V, rows)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


def cmd_summarize(a) -> None:
    d = os.path.dirname(a.paths)
    paths = json.load(open(a.paths, encoding="utf-8"))
    V = verdicts(paths, json.load(open(os.path.join(d, "speeds.json"))), json.load(open(os.path.join(d, "commands.json"))))
    res = dict(summarize(V, paths), rule="docs/archive/NARRATION_PLAN.md N13")
    json.dump({"summary": res, "frames": V}, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    s.add_argument("--adapter", required=True)
    s.add_argument("--view", required=True)
    s.add_argument("--split", default="dev")
    s.add_argument("--navtest", default=None)
    s.add_argument("--writer-run", required=True)
    s.add_argument("--writer-weights", default="avg_3000_5000")
    s.add_argument("--steps", type=int, default=2)
    s.add_argument("--bs", type=int, default=20)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--tokens", default=None, help="a labels or scenes file: only its frames")
    s.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--summary", required=True)
    s.add_argument("--narrations", required=True, help="label=narrations.jsonl,...")
    s.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--paths", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
