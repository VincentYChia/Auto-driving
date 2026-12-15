"""docs/archive/RL_PLAN.md step H: the researcher's small CNN. From the last three front-camera frames, the ego state and the
plan, it predicts how far the recordings-fed guards (CONTEXT_PLAN iterations 5 and 16) would hold the plan back.

    python pilot_sft/heads/hold_cnn.py labels --plans <folder> --leads <leads.json> --users <users.json> --out <labels.json>
        [--paths-out <folder>]
    python pilot_sft/heads/hold_cnn.py train --view <D2 view> --plans <folder> --labels <labels.json> --out <run>
    python pilot_sft/heads/hold_cnn.py predict --view <view> --split dev --plans <folder> --run <run> --out <folder>

``labels`` (CPU): the teacher. Each plan (``shard_000_of_001.jsonl``, the default's 94% plans) goes through iteration
5's car-ahead guard (tau 0.5, the recordings' speeds and braking) and then iteration 16's overlap guard (every road
user at constant velocity). The target is the held-back fraction of the plan's distance at each of the 8 waypoint
times (1 where nothing is held; 1 where the plan has not moved 0.05 m). Also the car ahead by the cue rule (the
nearest vehicle 0-40 m ahead within 1.8 m of our line): present, distance, speed, acceleration (iteration 9's facts).

``train`` (GPU): ResNet-18 (ImageNet weights), its first convolution widened to the three stacked frames (-1.0, -0.5,
0 s, oldest first; a missing past frame repeats the current one) at 320 x 180 each. The pooled image features, the ego
vector (``features.parse_ego`` of the scene's prompt) and the plan's 8 waypoints feed an MLP with the heads: 8
fractions (sigmoid, L1), car-ahead presence (BCE) and its distance / 40 m, speed / 15 m/s and acceleration / 5 m/s^2
where present (L1). Held scenes (any fraction under 0.99) carry as much total weight in the fraction loss as the
others (amendment, see RL_PLAN step H). ``--heldout-drives`` drives (``drive_map.heldout_drives``) are kept out; the
epoch with the lowest held-out fraction loss is ``best.pt``.

``predict``: the predicted fractions for a split's scenes and two guarded path folders: ``always`` (each time's
distance times its predicted fraction, never above the plan's, never decreasing) and ``below0.9`` (the same, only
where the predicted 4-s fraction is under 0.9).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
import zipfile
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lead_guard as lg  # noqa: E402
import postprocess as pp  # noqa: E402

SHARD = "shard_000_of_001.jsonl"
TAU = 0.5
HELD = 0.99
W, H = 320, 180
SCALE = np.array([40.0, 15.0, 5.0], dtype=np.float32)


def read_plans(folder: str) -> Dict[str, list]:
    with open(os.path.join(folder, SHARD), encoding="utf-8") as f:
        return {r["token"]: r["waypoints"] for r in map(json.loads, f) if r}


def arc(waypoints) -> List[float]:
    """The plan's distance along its own path at each waypoint (from the origin)."""
    return pp._arc([[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in waypoints])[1:]


def fractions(plan, guarded) -> List[float]:
    a, b = arc(plan), arc(guarded)
    return [1.0 if s < 0.05 else round(min(1.0, max(0.0, g / s)), 4) for s, g in zip(a, b)]


def car_ahead(vehicles) -> Optional[list]:
    """The cue rule's car ahead among [x, y, length, speed, accel] rows: [distance, speed, accel or None], or None."""
    c = [v for v in vehicles if 0.0 < v[0] < 40.0 and abs(v[1]) < 1.8]
    if not c:
        return None
    x, _, _, speed, accel = min(c, key=lambda v: v[0])
    return [round(x, 2), round(speed, 2), None if accel is None else round(accel, 2)]


def teacher(plan, vehicles, users):
    g1, _ = lg.guard(plan, lg.degrade(vehicles, "track"), TAU)
    g2, _ = lg.overlap_guard(g1, users)
    return g2


def cmd_labels(a) -> None:
    plans = read_plans(a.plans)
    leads = json.load(open(a.leads, encoding="utf-8"))["scenes"]
    users = json.load(open(a.users, encoding="utf-8"))["scenes"]
    out, held, missing, t0 = {}, 0, 0, time.time()
    paths = None
    if a.paths_out:  # the teacher's own guarded paths (scored as the step's ceiling); scenes without states keep theirs
        os.makedirs(a.paths_out, exist_ok=True)
        paths = open(os.path.join(a.paths_out, SHARD), "w", encoding="utf-8")
    for tok, wp in plans.items():
        if tok not in leads or tok not in users:
            missing += 1
            if paths:
                paths.write(json.dumps({"token": tok, "waypoints": wp}) + chr(10))
            continue
        g = teacher(wp, leads[tok], users[tok])
        fr = fractions(wp, g)
        held += min(fr) < HELD
        out[tok] = {"frac": fr, "lead": car_ahead(leads[tok])}
        if paths:
            paths.write(json.dumps({"token": tok, "waypoints": g}) + chr(10))
    if paths:
        paths.close()
    info = {"plans": os.path.abspath(a.plans), "scenes": len(out), "without_states": missing, "held": held,
            "tau": TAU, "seconds": round(time.time() - t0, 1)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"settings": info, "scenes": out}, f)
    print(json.dumps(info))


def apply_fractions(plan, fr, below: Optional[float] = None):
    """The plan with each time's distance times its fraction, never above the plan's own and never decreasing."""
    if below is not None and fr[-1] >= below:
        return [list(map(float, p[:2])) for p in plan]
    pts = [[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in plan]
    cum = pp._arc(pts)
    out, prev = [], 0.0
    for k in range(1, len(pts)):
        s = min(cum[k], max(prev, fr[k - 1] * cum[k]))
        prev = s
        out.append([round(c, 3) for c in pp._at(pts, cum, s)])
    return out


# ---- the network (torch only below) ----

def view_rows(view: str, split: str) -> Dict[str, dict]:
    import features
    out = {}
    with open(os.path.join(view, f"{split}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            frames = [p or r["image"] for p in (r.get("past_images") or [None, None])] + [r["image"]]
            out[r["id"].rsplit("/", 1)[-1]] = {"id": r["id"], "frames": frames, "ego": features.parse_ego(r["prompt"])}
    return out


def navtest_rows(inputs: str, past_dir: str, meta: str) -> Dict[str, dict]:
    """NAVSIM test scenes: the current CAM_F0 (``inputs``: navtest_inputs.json records), the frames 0.5 s and 1.0 s
    earlier (``past_frames.py navtest``: ``past_map.json``, ``cam_f0/<token>.jpg``; a past frame that is itself a
    navtest scene comes from ``inputs``; a missing one repeats the current) and the ego vector the driver saw
    (the navtest feature cache's ``meta.jsonl``). Frames are absolute paths to raw camera images."""
    recs = json.load(open(inputs, encoding="utf-8"))
    img = {r["id"]: r["image"] for r in recs}
    pmap = json.load(open(os.path.join(past_dir, "past_map.json"), encoding="utf-8"))
    ego = {}
    with open(meta, encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            ego[m["id"].rsplit("/", 1)[-1]] = m["ego"]

    def path(p):
        if p is None:
            return None
        if p in img:
            return img[p]
        f = os.path.join(past_dir, "cam_f0", f"{p}.jpg")
        return f if os.path.exists(f) else None

    out = {}
    for t, cur in img.items():
        p05, p10 = (pmap.get(t) or [None, None])[:2]
        out[t] = {"id": t, "frames": [path(p10) or cur, path(p05) or cur, cur], "ego": ego[t]}
    return out


class Frames:
    """Reads and stacks a scene's three frames (one zip handle per worker): names inside the view's images.zip, or
    absolute paths to raw camera images, first resized as the views are (``pilot_view.resize_bytes``, 640 px wide)."""

    def __init__(self, view: Optional[str]):
        self.path, self.zf = (os.path.join(view, "images.zip") if view else None), None

    def read(self, n: str) -> bytes:
        if os.path.isabs(n):
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            from data_pipeline.v1 import pilot_view
            with open(n, "rb") as f:
                return pilot_view.resize_bytes(f.read())
        if self.zf is None:
            self.zf = zipfile.ZipFile(self.path)
        return self.zf.read(n)

    def __call__(self, names: List[str]) -> np.ndarray:
        from PIL import Image
        arrs = []
        for n in names:
            im = Image.open(io.BytesIO(self.read(n))).convert("RGB").resize((W, H), Image.BILINEAR)
            arrs.append(np.asarray(im, dtype=np.uint8))
        return np.concatenate(arrs, axis=2).transpose(2, 0, 1)  # [9, H, W]


def build_model():
    import torch
    import torch.nn as nn
    import torchvision

    class HoldNet(nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            w = r.conv1.weight.data
            r.conv1 = nn.Conv2d(9, 64, 7, 2, 3, bias=False)
            r.conv1.weight.data = w.repeat(1, 3, 1, 1) / 3.0
            r.fc = nn.Identity()
            self.backbone = r
            self.mlp = nn.Sequential(nn.Linear(512 + 19 + 16, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
            self.frac = nn.Linear(256, 8)
            self.present = nn.Linear(256, 1)
            self.lead = nn.Linear(256, 3)
            mean = torch.tensor([0.485, 0.456, 0.406] * 3).view(1, 9, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225] * 3).view(1, 9, 1, 1)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, img, ego, plan):
            x = (img.float() / 255.0 - self.mean) / self.std
            h = self.mlp(torch.cat([self.backbone(x), ego, plan.flatten(1) / 20.0], dim=1))
            return torch.sigmoid(self.frac(h)), self.present(h).squeeze(1), self.lead(h)

    return HoldNet()


def make_loader(rows, toks, plans, labels, view, batch, shuffle, workers, seed=0):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class DS(Dataset):
        def __init__(self):
            self.frames = Frames(view)

        def __len__(self):
            return len(toks)

        def __getitem__(self, i):
            t = toks[i]
            r = rows[t]
            item = {"img": torch.from_numpy(self.frames(r["frames"])), "ego": torch.tensor(r["ego"], dtype=torch.float32),
                    "plan": torch.tensor(np.asarray(plans[t], dtype=np.float32)[:, :2]), "i": i}
            if labels is not None:
                lab = labels[t]
                lead = lab["lead"]
                item["frac"] = torch.tensor(lab["frac"], dtype=torch.float32)
                item["present"] = torch.tensor(float(lead is not None))
                vals = [0.0, 0.0, 0.0] if lead is None else [lead[0], lead[1], 0.0 if lead[2] is None else lead[2]]
                item["lead"] = torch.tensor(np.asarray(vals, dtype=np.float32) / SCALE)
                item["lead_mask"] = torch.tensor([0.0] * 3 if lead is None else [1.0, 1.0, float(lead[2] is not None)])
            return item

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(DS(), batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, generator=g, drop_last=shuffle)


def losses(out, b, held_weight: float):
    import torch
    import torch.nn.functional as F
    frac, present, lead = out
    w = torch.where(b["frac"].min(1).values < HELD, held_weight, 1.0)
    l_frac = ((frac - b["frac"]).abs().mean(1) * w).sum() / w.sum()
    l_pres = F.binary_cross_entropy_with_logits(present, b["present"])
    m = b["lead_mask"]
    l_lead = ((lead - b["lead"]).abs() * m).sum() / m.sum().clamp(min=1.0)
    return l_frac, l_pres, l_lead


def cmd_train(a) -> None:
    import torch
    import drive_map

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    rows = view_rows(a.view, "train")
    plans = read_plans(a.plans)
    labels = json.load(open(a.labels, encoding="utf-8"))["scenes"]
    toks = sorted(t for t in labels if t in rows and t in plans)
    held_out = drive_map.heldout_drives([rows[t]["id"] for t in toks], n=a.heldout_drives, seed=a.seed)
    val = [t for t in toks if drive_map.drive_of_id(rows[t]["id"]) in held_out]
    train = [t for t in toks if drive_map.drive_of_id(rows[t]["id"]) not in held_out]
    n_held = sum(min(labels[t]["frac"]) < HELD for t in train)
    held_weight = (len(train) - n_held) / max(1, n_held)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    model = build_model().to(dev)
    back = list(model.backbone.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": back, "lr": a.lr_backbone}, {"params": rest, "lr": a.lr}], weight_decay=0.01)
    tl = make_loader(rows, train, plans, labels, a.view, a.batch, True, a.workers, a.seed)
    vl = make_loader(rows, val, plans, labels, a.view, a.batch, False, a.workers)
    total = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr_backbone, a.lr], total_steps=total, pct_start=0.05)
    run = {"args": vars(a), "train_scenes": len(train), "val_scenes": len(val), "heldout_drives": sorted(held_out),
           "held_train": n_held, "held_weight": round(held_weight, 3), "rule": "docs/archive/RL_PLAN.md step H"}
    json.dump(run, open(os.path.join(a.out, "run.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    best, step, t0 = None, 0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        for b in tl:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b["img"], b["ego"], b["plan"])
            lf, lp, ll = losses([o.float() for o in out], b, held_weight)
            loss = lf + 0.2 * lp + 0.2 * ll
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                log.write(json.dumps({"step": step, "epoch": round(step / len(tl), 3), "frac": round(lf.item(), 5),
                                      "present": round(lp.item(), 4), "lead": round(ll.item(), 4),
                                      "samples_per_s": round(step * a.batch / (time.time() - t0), 1)}) + "\n")
                log.flush()
        v = evaluate(model, vl, labels, val, held_weight)
        v.update({"epoch": ep, "elapsed_s": round(time.time() - t0, 1)})
        log.write(json.dumps(v) + "\n")
        log.flush()
        torch.save({"model": model.state_dict(), "epoch": ep}, os.path.join(a.out, f"epoch_{ep}.pt"))
        if best is None or v["val_frac"] < best["val_frac"]:
            best = v
            torch.save({"model": model.state_dict(), "epoch": ep}, os.path.join(a.out, "best.pt"))
    run.update({"best": best, "elapsed_s": round(time.time() - t0, 1)})
    json.dump(run, open(os.path.join(a.out, "run.json"), "w"), indent=1)


def run_model(model, loader, device: str = "cuda"):
    import torch
    model.eval()
    fr, pr, ld = [], [], []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                f, p, l = model(b["img"], b["ego"], b["plan"])
            fr.append(f.float().cpu().numpy())
            pr.append(torch.sigmoid(p.float()).cpu().numpy())
            ld.append(l.float().cpu().numpy() * SCALE)
    model.train()
    return np.concatenate(fr), np.concatenate(pr), np.concatenate(ld)


def evaluate(model, loader, labels, toks, held_weight) -> dict:
    fr, pr, ld = run_model(model, loader)
    y = np.array([labels[t]["frac"] for t in toks])
    held = y.min(1) < HELD
    w = np.where(held, held_weight, 1.0)
    l1 = np.abs(fr - y).mean(1)
    pred_held = fr[:, -1] < 0.9
    lead = [labels[t]["lead"] for t in toks]
    pres = np.array([l is not None for l in lead])
    err = np.array([[abs(ld[i, 0] - l[0]), abs(ld[i, 1] - l[1])] for i, l in enumerate(lead) if l is not None])
    acc_err = [abs(ld[i, 2] - l[2]) for i, l in enumerate(lead) if l is not None and l[2] is not None]
    tp = int((pred_held & held).sum())
    return {"val_frac": round(float((l1 * w).sum() / w.sum()), 5), "val_frac_plain": round(float(l1.mean()), 5),
            "held": int(held.sum()), "pred_held_4s_below_0.9": int(pred_held.sum()), "true_pos": tp,
            "precision": round(tp / max(1, int(pred_held.sum())), 3), "recall": round(tp / max(1, int(held.sum())), 3),
            "present_acc": round(float(((pr > 0.5) == pres).mean()), 4),
            "lead_dist_mae": round(float(err[:, 0].mean()), 3) if len(err) else None,
            "lead_speed_mae": round(float(err[:, 1].mean()), 3) if len(err) else None,
            "lead_accel_mae": round(float(np.mean(acc_err)), 3) if acc_err else None}


def cmd_predict(a) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"  # CPU: float32 (the GPU runs bfloat16)
    if a.navtest_inputs:
        rows = navtest_rows(a.navtest_inputs, a.past_dir, a.meta)
    else:
        rows = view_rows(a.view, a.split)
    plans = read_plans(a.plans)
    toks = [t for t in plans if t in rows]
    model = build_model().to(device)
    ck = torch.load(os.path.join(a.run, a.weights), map_location=device)
    model.load_state_dict(ck["model"])
    loader = make_loader(rows, toks, plans, None, a.view, a.batch, False, a.workers)
    fr, pr, ld = run_model(model, loader, device)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for i, t in enumerate(toks):
            f.write(json.dumps({"token": t, "frac": np.round(fr[i], 4).tolist(), "present": round(float(pr[i]), 4),
                                "lead": np.round(ld[i], 2).tolist()}) + "\n")
    for name, below in (("always", None), ("below0.9", 0.9)):
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        n = 0
        with open(os.path.join(d, SHARD), "w", encoding="utf-8") as f:
            for i, t in enumerate(toks):
                wp = apply_fractions(plans[t], fr[i].tolist(), below)
                n += wp != [list(map(float, p[:2])) for p in plans[t]]
                f.write(json.dumps({"token": t, "waypoints": wp}) + "\n")
        print(json.dumps({"variant": name, "scenes": len(toks), "changed": n, "epoch": ck.get("epoch")}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("labels")
    s.add_argument("--plans", required=True)
    s.add_argument("--leads", required=True)
    s.add_argument("--users", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--paths-out", default=None, help="also write the teacher's guarded paths here")
    s = sub.add_parser("train")
    s.add_argument("--view", required=True)
    s.add_argument("--plans", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--epochs", type=int, default=6)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--lr-backbone", type=float, default=1e-4)
    s.add_argument("--heldout-drives", type=int, default=10)
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("predict")
    s.add_argument("--view", default=None, help="a view (with --split); or the three --navtest-* inputs below")
    s.add_argument("--navtest-inputs", default=None, help="navtest_inputs.json (current CAM_F0 per scene)")
    s.add_argument("--past-dir", default=None, help="past_frames.py navtest output (past_map.json, cam_f0/)")
    s.add_argument("--meta", default=None, help="the navtest feature cache's meta.jsonl (ego vectors)")
    s.add_argument("--split", default="dev")
    s.add_argument("--plans", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--weights", default="best.pt")
    s.add_argument("--out", required=True)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    {"labels": cmd_labels, "train": cmd_train, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    main()
