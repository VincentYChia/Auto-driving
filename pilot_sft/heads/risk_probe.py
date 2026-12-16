"""docs/archive/SAFETY_STUDY_PLAN.md WP4c (§8 level 2): how well can each input tell risky scenes from the rest? The input's
risk discriminability is the navtest AUROC of the best reader we can train on it (trained on the probe pool, never on
navtest; the save is chosen on the pool's held-out logs).

    python pilot_sft/heads/risk_probe.py train --store <h1_l12-18-24-like pool features> --risk <risk_pool.json> \\
        --val-logs <val_logs.json> --out <run> [--layer 18 --frames 3 --past-store <past pool features> --past-map <pm>]
    python pilot_sft/heads/risk_probe.py predict --store <navtest features> --probe <run>/probe_best.pt --out <p.json> \\
        [the same --layer/--frames, with navtest's --past-store/--past-map]
    python pilot_sft/heads/risk_probe.py tabular --train-store <pool features> --risk-train <risk_pool.json> \\
        --val-logs <val_logs.json> --store <navtest features> --risk <risk_navtest.json> --out <dir>
    python pilot_sft/heads/risk_probe.py compare --risk <risk_navtest.json> --drives <drives_navtest.json> \\
        --preds name=<p.json> name2=<p2.json> ... --out <json>

Readers:
- **Neural** (``lead_probe.Probe``: attention-pooled stored features plus the ego vector; one logit used): one frame
  (layers 12/18/24 of the current frame), or with ``--layer 18 --frames 3`` the current frame and the two before it
  (0.5 s, 1.0 s earlier), each encoded on its own by the 0.8B (iteration 10's features). D4's four-frame features are
  read like one frame (their rows have H1's layout).
- **Tabular** (gradient-boosted trees, chosen on the held-out logs): the ego vector alone; and the oracle state = the ego
  vector plus the recorded car ahead at t <= 0 (present, distance, speed, acceleration; ``risk_labels.py``).
Label: ``risk_labels.py``'s pre-registered ``risky``. ``compare``: AUROC per reader with the drive-level bootstrap
95% interval, and each reader minus the first, paired (the same resampled drives).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


def auroc(p: np.ndarray, y: np.ndarray, w: np.ndarray = None) -> float:
    """Area under the ROC curve (ties count half), with optional per-scene weights (bootstrap counts)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y).astype(bool)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    order = np.argsort(p, kind="mergesort")
    p, y, w = p[order], y[order], w[order]
    # group ties: for each distinct score, positives beat the negatives below it, and half of those tied with it
    uniq, start = np.unique(p, return_index=True)
    end = np.append(start[1:], len(p))
    wp = np.array([w[s:e][y[s:e]].sum() for s, e in zip(start, end)])
    wn = np.array([w[s:e][~y[s:e]].sum() for s, e in zip(start, end)])
    below = np.concatenate([[0.0], np.cumsum(wn)[:-1]])
    tot_p, tot_n = wp.sum(), wn.sum()
    if tot_p == 0 or tot_n == 0:
        return float("nan")
    return float((wp * (below + 0.5 * wn)).sum() / (tot_p * tot_n))


def drive_weights(groups, n: int, seed: int = 0) -> np.ndarray:
    """[n, scenes] bootstrap counts: drives resampled with replacement, each scene weighted by its drive's count."""
    u, inv = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n)])
    return cnt[:, inv]


def load_risk(path: str) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["scenes"]


def risky(r: dict, ttc: float = None, brake: float = None) -> bool:
    """The stored pre-registered label, or the rule at other thresholds (the registered sensitivity sweep)."""
    if ttc is None and brake is None:
        return bool(r["risky"])
    from risk_labels import is_risky
    return is_risky(r, 4.0 if ttc is None else ttc, 2.0 if brake is None else brake)


def labels_for(ids: List[str], risk: Dict[str, dict], ttc: float = None, brake: float = None) -> np.ndarray:
    """1 risky, 0 not, -1 no label (skipped)."""
    out = np.full(len(ids), -1, dtype=np.int64)
    for i, s in enumerate(ids):
        r = risk.get(s.rsplit("/", 1)[-1])
        if r is not None:
            out[i] = int(risky(r, ttc, brake))
    return out


def mean_probe(entries: int, d: int = 1024, w: int = 256):
    """The second probe design (§9 caveat): each entry's tokens mean-pooled (no attention), layer-normed,
    concatenated with the ego vector, then an MLP. Output [b, 4] like ``lead_probe.Probe``; column 0 is the logit."""
    import torch
    import torch.nn as nn
    import features

    class MeanProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch, self.entries = "mean", entries
            self.norm = nn.LayerNorm(d)
            self.ego = nn.Sequential(nn.Linear(features.EGO_DIM, w), nn.GELU())
            self.mlp = nn.Sequential(nn.Linear(entries * d + w, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 4))

        def forward(self, feats, mask, ego):
            b, L, t, _ = feats.shape
            m = (mask[:, None, :].expand(b, L, t) if mask.dim() == 2 else mask).to(feats.dtype)[..., None]
            pooled = (feats * m).sum(2) / m.sum(2).clamp(min=1.0)
            x = self.norm(pooled.float()).reshape(b, -1)
            return self.mlp(torch.cat([x, self.ego(ego.float())], -1)).float()

    return MeanProbe()


def build_probe(arch: str, entries: int, per_entry: bool):
    import lead_probe as lp
    return lp.Probe(layers=entries, per_entry=per_entry) if arch == "attn" else mean_probe(entries)


def load_any_probe(path: str, device: str, a):
    import torch
    import lead_probe as lp
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("arch", "attn") == "attn":
        return lp.load_probe(path, device, a)
    if (ck["layer"], ck["frames"]) != (a.layer, a.frames if a.layer else ck["frames"]):
        raise SystemExit(f"{path} was trained with --layer {ck['layer']} --frames {ck['frames']}")
    m = mean_probe(ck["entries"]).to(device)
    m.load_state_dict(ck["model"])
    return m


def oracle_state(ids: List[str], risk: Dict[str, dict]) -> np.ndarray:
    """[n, 5]: car ahead at t <= 0 present, distance, speed, acceleration, acceleration known (recordings)."""
    out = np.zeros((len(ids), 5), dtype=np.float32)
    for i, s in enumerate(ids):
        r = risk.get(s.rsplit("/", 1)[-1])
        if r and r["lead0"]:
            a = r["lead0_accel"]
            out[i] = [1.0, r["lead0_x"], r["lead0_speed"], 0.0 if a is None else a, 0.0 if a is None else 1.0]
    return out


def split_rows(ids: List[str], y: np.ndarray, val_logs_path: str):
    with open(val_logs_path, encoding="utf-8") as f:
        val_logs = set(json.load(f))
    rows = [i for i in range(len(ids)) if y[i] >= 0]
    val = [i for i in rows if ids[i].split("/")[1] in val_logs]
    train = [i for i in rows if ids[i].split("/")[1] not in val_logs]
    return train, val


def cmd_train(a) -> None:
    import torch
    import torch.nn.functional as F
    import lead_probe as lp
    import train_head as th

    device = "cuda"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    store, entries = lp.open_store(a)
    y = labels_for(store.ids, load_risk(a.risk), a.ttc, a.brake)
    train, val = split_rows(store.ids, y, a.val_logs)
    model = build_probe(a.arch, entries, a.layer is not None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    rng = random.Random(a.seed)
    order = []
    while len(order) < a.updates * a.batch:
        order += rng.sample(train, len(train))
    order = order[: a.updates * a.batch]
    best, log = -1.0, open(os.path.join(a.out, "log.jsonl"), "w", encoding="utf-8")
    run = {"args": vars(a), "train": len(train), "val": len(val), "risky_share_train": float(y[train].mean()),
           "risky_share_val": float(y[val].mean()), "entries": entries,
           "past_coverage": store.coverage() if isinstance(store, lp.Frames) else None}
    print(json.dumps(run), flush=True)
    t0 = time.time()
    for u, b in enumerate(th.batches(store, order, a.batch, 4)):
        tb = th.to_torch(b, device)
        yb = torch.from_numpy(y[order[u * a.batch:(u + 1) * a.batch]].astype(np.float32)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(tb["feats"], tb["mask"], tb["ego"])[:, 0]
        loss = F.binary_cross_entropy_with_logits(logit.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (u + 1) % a.eval_every == 0 or u + 1 == a.updates:
            pv = lp.run_store(model, store, val, device)[:, 0]
            va = auroc(pv, y[val])
            rec = {"update": u + 1, "loss": round(float(loss), 5), "val_auroc": round(va, 4), "s": round(time.time() - t0, 1)}
            if va > best:
                best = va
                torch.save({"model": model.state_dict(), "update": u + 1, "entries": entries, "layer": a.layer,
                            "frames": a.frames, "per_entry": getattr(model, "per_entry", False), "arch": a.arch}, os.path.join(a.out, "probe_best.pt"))
                rec["best"] = True
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    run.update({"best_val_auroc": round(best, 4), "seconds": round(time.time() - t0, 1)})
    with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


def cmd_predict(a) -> None:
    import lead_probe as lp

    store, _ = lp.open_store(a)
    logit = lp.run_store(load_any_probe(a.probe, "cuda", a), store, list(range(store.rows)), "cuda")[:, 0]
    p = 1.0 / (1.0 + np.exp(-logit.astype(np.float64)))
    write_preds(a.out, {i.rsplit("/", 1)[-1]: float(x) for i, x in zip(store.ids, p)})


def write_preds(path: str, preds: Dict[str, float]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump({k: round(v, 6) for k, v in preds.items()}, f)
    os.replace(path + ".part", path)


def fit_trees(X: np.ndarray, y: np.ndarray, Xv: np.ndarray, yv: np.ndarray, seed: int = 0):
    """The gradient-boosted trees with the best held-out AUROC over a small grid (depth, learning rate)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    best = (-1.0, None, None)
    for depth in (3, 6, None):
        for lr in (0.05, 0.1):
            m = HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=400, random_state=seed)
            m.fit(X, y)
            va = auroc(m.predict_proba(Xv)[:, 1], yv)
            if va > best[0]:
                best = (va, m, {"max_depth": depth, "learning_rate": lr})
    return best


def cmd_tabular(a) -> None:
    import features

    tr = features.Store(a.train_store)
    te = features.Store(a.store)
    risk_tr, risk_te = load_risk(a.risk_train), load_risk(a.risk)
    y = labels_for(tr.ids, risk_tr, a.ttc, a.brake)
    train, val = split_rows(tr.ids, y, a.val_logs)
    readers = {"ego": (tr.ego, te.ego),
               "oracle_state": (np.hstack([tr.ego, oracle_state(tr.ids, risk_tr)]),
                                np.hstack([te.ego, oracle_state(te.ids, risk_te)]))}
    rec = {}
    for name, (Xtr, Xte) in readers.items():
        va, m, params = fit_trees(Xtr[train], y[train], Xtr[val], y[val])
        p = m.predict_proba(Xte)[:, 1]
        write_preds(os.path.join(a.out, f"preds_{name}.json"), {i.rsplit("/", 1)[-1]: float(x) for i, x in zip(te.ids, p)})
        rec[name] = {"val_auroc": round(va, 4), "params": params, "features": int(Xtr.shape[1])}
    rec.update({"train": len(train), "val": len(val)})
    with open(os.path.join(a.out, "tabular.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))


def compare(risk: Dict[str, dict], drives: Dict[str, str], preds: Dict[str, Dict[str, float]], n: int = 1000,
            ttc: float = None, brake: float = None) -> dict:
    """AUROC per reader on the scenes every reader and the labels cover, with drive-bootstrap 95% intervals, and
    each reader minus the first (paired)."""
    names = list(preds)
    toks = sorted(set(risk).intersection(*[set(p) for p in preds.values()]))
    y = np.array([int(risky(risk[t], ttc, brake)) for t in toks])
    P = {k: np.array([preds[k][t] for t in toks]) for k in names}
    W = drive_weights([drives.get(t, t) for t in toks], n)
    boot = {k: np.array([auroc(P[k], y, w) for w in W]) for k in names}
    ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 4), round(float(np.nanpercentile(x, 97.5)), 4)]
    out = {"scenes": len(toks), "risky": int(y.sum()), "bootstrap": n, "ttc": ttc, "brake": brake, "readers": {}}
    for k in names:
        r = {"auroc": round(auroc(P[k], y), 4), "interval": ci(boot[k])}
        if k != names[0]:
            r[f"minus_{names[0]}"] = {"diff": round(r["auroc"] - auroc(P[names[0]], y), 4), "interval": ci(boot[k] - boot[names[0]])}
        out["readers"][k] = r
    return out


def cmd_compare(a) -> None:
    risk = load_risk(a.risk)
    with open(a.drives, encoding="utf-8") as f:
        drives = json.load(f)
    preds = {}
    for spec in a.preds:
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            preds[name] = json.load(f)
    out = compare(risk, drives, preds, a.bootstrap, a.ttc, a.brake)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("train", "predict", "tabular", "compare"))
    p.add_argument("--store")
    p.add_argument("--risk")
    p.add_argument("--val-logs")
    p.add_argument("--probe")
    p.add_argument("--train-store")
    p.add_argument("--risk-train")
    p.add_argument("--drives")
    p.add_argument("--preds", nargs="*", default=[])
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--past-store", default=None)
    p.add_argument("--past-map", default=None)
    p.add_argument("--arch", choices=("attn", "mean"), default="attn", help="attn = lead_probe.Probe; mean = mean_probe")
    p.add_argument("--ttc", type=float, default=None, help="sensitivity sweep: risky if min TTC < this (default: stored label)")
    p.add_argument("--brake", type=float, default=None, help="sensitivity sweep: risky if peak braking >= this")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"train": cmd_train, "predict": cmd_predict, "tabular": cmd_tabular, "compare": cmd_compare}[a.step](a)


if __name__ == "__main__":
    main()
