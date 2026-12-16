"""docs/archive/CONTEXT_PLAN.md section 5, iteration 9: does the driver already know the car ahead's state? (GPU)

    python pilot_sft/heads/lead_probe.py train --store <head_cache>/it4_unseen/train --cues <cues_it4_pool.json> \\
        --val-logs <it4-unseen-p12>/val_logs.json --out <run>
    python pilot_sft/heads/lead_probe.py eval --store <head_cache>/h1_l12-18-24/dev --cues <cues_navdev_all.json> \\
        --probe <run>/probe_best.pt --out <run>/dev_eval.json
    python pilot_sft/heads/lead_probe.py predict --store <head_cache>/h1_l12-18-24/navtest --probe <run>/probe_best.pt \\
        --cues <cues_navtest.json> --out <run>/navtest

A small network on H1's stored features (layers 12/18/24 from the image on, attention-pooled by 4 learned queries) and
the ego vector (speed, acceleration, yaw rate, the 4 past poses, the route command) predicts whether a car is ahead in
our lane (the cue rule: the nearest vehicle 0-40 m ahead within 1.8 m) and its distance, speed and acceleration. Labels
are ``cue_gen.py``'s facts from the recordings at t <= 0. ``predict`` writes the guard's input files
(``lead_guard.py guard --leads``): ``leads_probe.json`` (the predicted lead, centred in our lane, when the probe says a
car is ahead) and ``leads_oracle_corridor.json`` (the same corridor lead from the recordings: the control).

Iteration 10 (temporal): ``--layer 18 --frames 3 --past-store <past cache> --past-map <past_map.json>`` gives the probe
layer 18 of the current frame and of the frames 0.5 s and 1.0 s earlier (``past_frames.py``; a past frame that is a scene
of the set itself is read from ``--store``; a missing one is masked out), each frame pooled on its own by the shared
queries with a learned frame embedding, then concatenated with the ego vector; ``--layer 18
--frames 1`` is the single-frame control on the same layer. The checkpoint records the mode, so eval and predict take
the same flags.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import features  # noqa: E402

SCALE = (10.0, 5.0, 2.0)  # distance, speed, acceleration
LEAD_LENGTH = 4.5


class Probe(nn.Module):
    def __init__(self, d: int = 1024, layers: int = 3, w: int = 256, queries: int = 4, ego_dim: int = features.EGO_DIM,
                 per_entry: bool = False):
        super().__init__()
        self.per_entry = per_entry  # iteration 10: pool each frame on its own (shared queries), then concatenate
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, w)
        self.layer_emb = nn.Parameter(torch.zeros(layers, w))
        self.queries = nn.Parameter(torch.randn(queries, w) * 0.02)
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True)
        self.ego = nn.Sequential(nn.Linear(ego_dim, w), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear((layers if per_entry else 1) * queries * w + w, 512), nn.GELU(), nn.Linear(512, 4))

    def forward(self, feats, mask, ego):
        """feats [b, L, t, d] (L = layers, or frames in the temporal mode); mask [b, t] or per entry [b, L, t]."""
        b, L, t, d = feats.shape
        x = self.proj(self.norm(feats)) + self.layer_emb[None, :, None, :]
        m = mask[:, None, :].expand(b, L, t) if mask.dim() == 2 else mask
        if self.per_entry:
            x, m = x.reshape(b * L, t, -1), m.reshape(b * L, t)
            empty = ~m.any(1)  # a missing past frame: attend to its first (zero) token, then zero its output
            m = m.clone()
            m[empty, 0] = True
            o, _ = self.attn(self.queries[None].expand(b * L, -1, -1), x, x, key_padding_mask=~m)
            o = o.masked_fill(empty[:, None, None], 0.0)
        else:
            x, m = x.reshape(b, L * t, -1), m.reshape(b, L * t)
            o, _ = self.attn(self.queries[None].expand(b, -1, -1), x, x, key_padding_mask=~m)
        return self.mlp(torch.cat([o.reshape(b, -1), self.ego(ego)], -1)).float()  # [logit, x, v, a] scaled


class Frames:
    """``features.Store``'s ``batch`` for the temporal mode: one layer of the current frame and of its past frames.

    ``batch(idx)``: ``feats`` ``[b, frames, t, d]``, ``mask`` ``[b, frames, t]`` (a missing past frame is all False)."""

    def __init__(self, store: str, layer: int, frames: int = 1, past_store: str = None, past_map: str = None):
        self.cur = features.Store(store, layers=[layer])
        self.ids, self.rows, self.ego, self.frames = self.cur.ids, self.cur.rows, self.cur.ego, frames
        self.stores = [self.cur]
        self.src = np.zeros((self.rows, max(frames - 1, 0)), dtype=np.int64)  # 0 missing, 1 --store, 2 past store
        self.row = np.zeros_like(self.src)
        if frames > 1:
            self.stores.append(features.Store(past_store, layers=[layer]))
            where = {}
            for s, st in ((2, self.stores[1]), (1, self.cur)):  # the set's own rows win
                where.update({i.rsplit("/", 1)[-1]: (s, r) for r, i in enumerate(st.ids)})
            with open(past_map, encoding="utf-8") as f:
                pm = json.load(f)
            for r, i in enumerate(self.ids):
                for k, p in enumerate((pm.get(i.rsplit("/", 1)[-1]) or [])[: frames - 1]):
                    if p and p in where:
                        self.src[r, k], self.row[r, k] = where[p]

    def coverage(self) -> dict:
        return {f"{0.5 * (k + 1):.1f}s_earlier": round(float((self.src[:, k] > 0).mean()), 4) for k in range(self.frames - 1)}

    def batch(self, idx):
        idx = np.asarray(idx)
        b = self.cur.batch(idx)
        if self.frames == 1:
            return b
        parts = [(b["feats"][:, 0], b["mask"])]
        for k in range(self.frames - 1):
            src, row = self.src[idx, k], self.row[idx, k]
            t = max([int(self.stores[s - 1].lengths[row[src == s]].max()) for s in (1, 2) if (src == s).any()] or [1])
            f = np.zeros((len(idx), t, self.cur.width), dtype=np.uint16)
            m = np.zeros((len(idx), t), dtype=bool)
            for s in (1, 2):
                sel = np.nonzero(src == s)[0]
                if len(sel):
                    sub = self.stores[s - 1].batch(row[sel])
                    f[sel, : sub["feats"].shape[2]] = sub["feats"][:, 0]
                    m[sel, : sub["mask"].shape[1]] = sub["mask"]
            parts.append((f, m))
        t = max(p[0].shape[1] for p in parts)
        feats = np.zeros((len(idx), self.frames, t, self.cur.width), dtype=np.uint16)
        mask = np.zeros((len(idx), self.frames, t), dtype=bool)
        for j, (f, m) in enumerate(parts):
            feats[:, j, : f.shape[1]], mask[:, j, : m.shape[1]] = f, m
        return {"feats": feats, "mask": mask, "ego": b["ego"]}


def open_store(a):
    """``--layer`` unset: every stored layer of the current frame (iteration 9); set: the ``Frames`` reader."""
    if a.layer is None:
        st = features.Store(a.store)
        return st, len(st.layers)
    return Frames(a.store, a.layer, a.frames, a.past_store, a.past_map), a.frames


def labels(tokens, facts: dict, known: set):
    """[n, 5]: exists, x, v, a, a_known (NaN-free); rows whose token has no cue output get exists = -1 (skipped)."""
    out = np.zeros((len(tokens), 5), dtype=np.float32)
    for i, t in enumerate(tokens):
        if t not in known:
            out[i, 0] = -1
            continue
        f = facts.get(t)
        if f is None:
            continue
        acc = f.get("lead_accel")
        out[i] = [1.0, f["lead_x"] / SCALE[0], f["lead_speed"] / SCALE[1], 0.0 if acc is None else acc / SCALE[2],
                  0.0 if acc is None else 1.0]
    return out


def loss_of(pred, y):
    ex = y[:, 0]
    bce = F.binary_cross_entropy_with_logits(pred[:, 0], ex)
    reg = F.smooth_l1_loss(pred[:, 1], y[:, 1], reduction="none") + F.smooth_l1_loss(pred[:, 2], y[:, 2], reduction="none") \
        + y[:, 4] * F.smooth_l1_loss(pred[:, 3], y[:, 3], reduction="none")
    return bce + (ex * reg).sum() / ex.sum().clamp(min=1.0)


def load_cues(path: str):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("facts", {}), set(d["cues"])


@torch.no_grad()
def run_store(model, store, rows, device, bs: int = 128) -> np.ndarray:
    import train_head as th

    model.eval()
    out = []
    for b in th.batches(store, rows, bs, 4):
        tb = th.to_torch(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(tb["feats"], tb["mask"], tb["ego"]).cpu().numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros((0, 4), dtype=np.float32)


def cmd_train(a) -> None:
    import train_head as th

    device = "cuda"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    store, entries = open_store(a)
    facts, known = load_cues(a.cues)
    toks = [r.rsplit("/", 1)[-1] for r in store.ids]
    y = labels(toks, facts, known)
    with open(a.val_logs, encoding="utf-8") as f:
        val_logs = set(json.load(f))
    rows = [i for i in range(store.rows) if y[i, 0] >= 0]
    val = [i for i in rows if store.ids[i].split("/")[1] in val_logs]
    train = [i for i in rows if store.ids[i].split("/")[1] not in val_logs]
    model = Probe(layers=entries, per_entry=a.layer is not None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    rng = random.Random(a.seed)
    order = []
    while len(order) < a.updates * a.batch:
        order += rng.sample(train, len(train))
    order = order[: a.updates * a.batch]
    yv = torch.from_numpy(y[val]).to(device)
    best, log = float("inf"), open(os.path.join(a.out, "log.jsonl"), "w", encoding="utf-8")
    run = {"args": vars(a), "train": len(train), "val": len(val), "lead_share_train": float(y[train, 0].mean()),
           "parameters": int(sum(p.numel() for p in model.parameters())), "entries": entries,
           "past_coverage": store.coverage() if isinstance(store, Frames) else None}
    print(json.dumps(run), flush=True)
    t0 = time.time()
    for u, b in enumerate(th.batches(store, order, a.batch, 4)):
        tb = th.to_torch(b, device)
        yb = torch.from_numpy(y[order[u * a.batch:(u + 1) * a.batch]]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(tb["feats"], tb["mask"], tb["ego"])
        loss = loss_of(pred, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (u + 1) % a.eval_every == 0 or u + 1 == a.updates:
            pv = torch.from_numpy(run_store(model, store, val, device)).to(device)
            vl = float(loss_of(pv, yv))
            rec = {"update": u + 1, "loss": round(float(loss), 5), "val_loss": round(vl, 5), "s": round(time.time() - t0, 1)}
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "update": u + 1, "entries": entries, "layer": a.layer,
                            "frames": a.frames, "per_entry": model.per_entry}, os.path.join(a.out, "probe_best.pt"))
                rec["best"] = True
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    run.update({"best_val_loss": best, "seconds": round(time.time() - t0, 1)})
    best_model = load_probe(os.path.join(a.out, "probe_best.pt"), device)
    run["held_out_logs"] = metrics(run_store(best_model, store, val, device), y[val], store.ego[val, 0])
    with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


def load_probe(path: str, device: str, a=None) -> Probe:
    ck = torch.load(path, map_location=device, weights_only=False)
    if a is not None and "layer" in ck and (ck["layer"], ck["frames"]) != (a.layer, a.frames if a.layer else ck["frames"]):
        raise SystemExit(f"{path} was trained with --layer {ck['layer']} --frames {ck['frames']}")
    m = Probe(layers=ck.get("entries", 3), per_entry=ck.get("per_entry", False)).to(device)
    m.load_state_dict(ck["model"])
    return m


def metrics(pred: np.ndarray, y: np.ndarray, ego_speed: np.ndarray) -> dict:
    keep = y[:, 0] >= 0
    pred, y, ego_speed = pred[keep], y[keep], ego_speed[keep]
    p = 1.0 / (1.0 + np.exp(-pred[:, 0]))
    has, says = y[:, 0] > 0.5, p > 0.5
    both = has & says
    acc_known = both & (y[:, 4] > 0.5)
    err = lambda k, s, m: float(np.mean(np.abs(pred[m, k] - y[m, k]))) * s if m.any() else float("nan")
    return {"scenes": int(len(y)), "with_a_car_ahead": int(has.sum()),
            "detection": {"accuracy": round(float((has == says).mean()), 3),
                          "precision": round(float(both.sum() / max(says.sum(), 1)), 3),
                          "recall": round(float(both.sum() / max(has.sum(), 1)), 3)},
            "mean_abs_error_where_both_say_a_car": {
                "distance_m": round(err(1, SCALE[0], both), 2), "speed_mps": round(err(2, SCALE[1], both), 2),
                "accel_mps2": round(err(3, SCALE[2], acc_known), 2)},
            "baselines_same_scenes": {
                "speed_equals_ours_mps": round(float(np.mean(np.abs(ego_speed[both] - y[both, 2] * SCALE[1]))), 2),
                "accel_zero_mps2": round(float(np.mean(np.abs(y[acc_known, 3] * SCALE[2]))), 2)}}


def cmd_eval(a) -> None:
    device = "cuda"
    store, _ = open_store(a)
    facts, known = load_cues(a.cues)
    toks = [r.rsplit("/", 1)[-1] for r in store.ids]
    y = labels(toks, facts, known)
    pred = run_store(load_probe(a.probe, device, a), store, list(range(store.rows)), device)
    out = metrics(pred, y, store.ego[:, 0])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def cmd_predict(a) -> None:
    device = "cuda"
    store, _ = open_store(a)
    toks = [r.rsplit("/", 1)[-1] for r in store.ids]
    pred = run_store(load_probe(a.probe, device, a), store, list(range(store.rows)), device)
    os.makedirs(a.out, exist_ok=True)
    probe = {}
    for t, p in zip(toks, pred):
        probe[t] = [[round(float(p[1] * SCALE[0]), 2), 0.0, LEAD_LENGTH, round(max(0.0, float(p[2] * SCALE[1])), 2),
                     round(float(p[3] * SCALE[2]), 2)]] if p[0] > 0 else []
    facts, _ = load_cues(a.cues)
    oracle = {t: ([[f["lead_x"], f["lead_y"], LEAD_LENGTH, f["lead_speed"], f.get("lead_accel")]] if (f := facts.get(t)) else [])
              for t in toks}
    for name, d in (("leads_probe.json", probe), ("leads_oracle_corridor.json", oracle)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            json.dump({"settings": {"what": name, "probe": os.path.abspath(a.probe)}, "scenes": d}, f)
    if a.cues:
        y = labels(toks, facts, set(toks))
        m = metrics(pred, y, store.ego[:, 0])
        with open(os.path.join(a.out, "navtest_accuracy.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
    print(json.dumps({"scenes": len(toks), "probe_says_a_car": sum(1 for v in probe.values() if v),
                      "recordings_car": sum(1 for v in oracle.values() if v)}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("train", "eval", "predict"))
    p.add_argument("--store", required=True)
    p.add_argument("--cues")
    p.add_argument("--val-logs")
    p.add_argument("--probe")
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--layer", type=int, default=None, help="iteration 10: one layer per frame (18)")
    p.add_argument("--frames", type=int, default=1, help="with --layer: 1 = the current frame, 3 = and 0.5 s, 1.0 s earlier")
    p.add_argument("--past-store", default=None)
    p.add_argument("--past-map", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "predict": cmd_predict}[a.step](a)


if __name__ == "__main__":
    main()
