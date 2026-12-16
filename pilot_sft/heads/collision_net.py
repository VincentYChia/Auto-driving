"""Study C (docs/STUDY_PLAN_2026-12-15.md): the probability that a planned path has an at-fault collision, from three
front-camera frames (-1.0, -0.5, 0 s), the ego state and the path.

    python pilot_sft/heads/collision_net.py train --arm new --encoder convnext_tiny --lr 1e-4 --depth 2 --seed 0 \\
        --view <v1-hard-pf-p12> --pool <pool.npz> --out <run> [--adapter <H1 run>/adapter]
    python pilot_sft/heads/collision_net.py choose --runs <tuning folder>          # each arm's best setting
    python pilot_sft/heads/collision_net.py predict --run <run> --plans name=<folder> ... --inputs <navtest_inputs.json> \\
        --past-dir <d4_past/navtest> --meta <navtest features>/meta.jsonl --out <folder> [--shuffle-images]
    python pilot_sft/heads/collision_net.py check-encoder --view <view> --adapter <H1 run>/adapter

Arms: ``new`` trains an ImageNet-pretrained image network (``--encoder resnet34|convnext_tiny``) from the pixels;
``frozen`` uses the driving model's own vision encoder (H1's, merged; never updated); ``blind`` has no image. All three
share ``Head``: the 8 waypoints and the ego state query the image tokens through ``--depth`` decoder layers.

Scenes and paths: ``collision_pool.py``'s pool. Half of each batch's scenes come from those where some generator plan
collides, half from all; each scene gives ``K`` paths, up to half of them colliding. Whole drives are held out for
validation (``heldout``): no training on them, and settings are compared on them at the natural collision rate, on the
single plans of the four tuned masked-diffusion and flow generators (``VAL_SOURCES``), the closest to the test's plans.
The last save is used. Labels: ``nc < 1``.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

W, H, FRAMES, K = 640, 360, 3, 8
VAL_DRIVES = 24
VAL_SOURCES = ("gen:a4:single", "gen:a6:single", "gen:c4:single", "gen:c6:single")
EGO = 19


# ---- metrics ----

def metrics(p, y) -> dict:
    """AUROC, average precision (ties by stable order), and the share of collisions caught at 1, 5, 10% false alarms."""
    from risk_probe import auroc
    p, y = np.asarray(p, dtype=float), np.asarray(y).astype(bool)
    o = np.argsort(-p, kind="mergesort")
    hit = np.cumsum(y[o])
    ap = float((hit[y[o]] / (np.flatnonzero(y[o]) + 1)).mean()) if y.any() else float("nan")
    neg = np.sort(p[~y])[::-1]
    out = {"n": int(len(y)), "collisions": int(y.sum()), "auroc": auroc(p, y), "ap": ap}
    for f in (0.01, 0.05, 0.10):
        cut = neg[min(len(neg) - 1, int(math.floor(f * len(neg))))]
        out[f"caught_at_{int(f * 100)}pct"] = float((p[y] > cut).mean()) if y.any() else float("nan")
    return out


# ---- data ----

def path_features(xy: np.ndarray) -> np.ndarray:
    """[..., 8, 2] metres -> [..., 8, 6]: position / 20, step / 5, step length / 5 and its change / 2."""
    prev = np.concatenate([np.zeros_like(xy[..., :1, :]), xy[..., :-1, :]], -2)
    d = xy - prev
    s = np.linalg.norm(d, axis=-1, keepdims=True)
    ds = np.concatenate([np.zeros_like(s[..., :1, :]), np.diff(s, axis=-2)], -2)
    return np.concatenate([xy / 20.0, d / 5.0, s / 5.0, ds / 2.0], -1).astype(np.float32)


class PoolData:
    def __init__(self, path: str):
        from drive_map import drive_of_log
        z = np.load(path)
        ok = ~np.isnan(z["nc"])
        self.tokens, self.sources = [str(t) for t in z["tokens"]], [str(s) for s in z["sources"]]
        self.drives = np.array([drive_of_log(str(l)) for l in z["logs"]])
        self.scene, self.source, self.path = z["token"][ok], z["source"][ok], z["path"][ok]
        self.y = (z["nc"][ok] < 1).astype(np.float32)
        order = np.argsort(self.scene, kind="stable")
        self.scene, self.source, self.path, self.y = (a[order] for a in (self.scene, self.source, self.path, self.y))
        self.start = np.searchsorted(self.scene, np.arange(len(self.tokens) + 1))
        gen = np.array([s.startswith("gen:") for s in self.sources])
        self.is_gen = gen[self.source]
        self.scene_has_gen = np.bincount(self.scene, self.is_gen, len(self.tokens)) > 0
        self.scene_gen_hit = np.bincount(self.scene, self.is_gen * self.y, len(self.tokens)) > 0

    def heldout(self, n: int = VAL_DRIVES, seed: int = 0) -> np.ndarray:
        """Scenes of ``n`` whole drives, drawn among the drives that have generator plans."""
        d = sorted(set(self.drives[self.scene_has_gen]))
        pick = set(random.Random(f"study-c-{seed}").sample(d, n))
        return np.array([x in pick for x in self.drives])

    def draw(self, scene: int, rng: np.random.Generator, k: int = K) -> np.ndarray:
        """``k`` of the scene's paths: up to half colliding; generator plans three times as likely as rule paths."""
        i = np.arange(self.start[scene], self.start[scene + 1])
        w = np.where(self.is_gen[i], 3.0, 1.0)
        pos = i[self.y[i] == 1]
        neg = i[self.y[i] == 0]
        n_pos = min(len(pos), k // 2) if len(neg) else k
        n_neg = k - n_pos
        out = []
        for idx, m in ((pos, n_pos), (neg, n_neg)):
            if m:
                q = w[idx - i[0]]
                out.append(rng.choice(idx, m, replace=len(idx) < m, p=q / q.sum()))
        return np.concatenate(out)


def make_loader(items, rows, view, batch, workers):
    """``items``: one list per batch of (token, paths [k, 8, 2], labels [k]). Images are uint8 [b, 3 frames, 3, H, W]."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    import hold_cnn

    class DS(Dataset):
        def __init__(self):
            self.frames = hold_cnn.Frames(view)

        def __len__(self):
            return len(items)

        def __getitem__(self, b):
            import io
            from PIL import Image
            its = items(b) if callable(items) else items[b]
            imgs = []
            for tok, _, _ in its:
                for n in rows[tok]["frames"]:
                    im = Image.open(io.BytesIO(self.frames.read(n))).convert("RGB")
                    imgs.append(np.asarray(im if im.size == (W, H) else im.resize((W, H), Image.BICUBIC), dtype=np.uint8))
            img = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).reshape(len(its), FRAMES, 3, H, W)
            return (img, torch.tensor(np.array([rows[t]["ego"] for t, _, _ in its], dtype=np.float32)),
                    torch.from_numpy(np.stack([path_features(p) for _, p, _ in its])),
                    torch.from_numpy(np.stack([y for _, _, y in its]).astype(np.float32)))

    return DataLoader(DS(), batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4 if workers else None)


class Schedule:
    """The batches of one run, each drawn from its own seed, so a resumed run repeats the same order."""

    def __init__(self, pool: PoolData, train: np.ndarray, batch: int, updates: int, seed: int):
        self.pool, self.batch, self.updates, self.seed = pool, batch, updates, seed
        self.all, self.hit = np.flatnonzero(train), np.flatnonzero(train & pool.scene_gen_hit)

    def __len__(self):
        return self.updates

    def __getitem__(self, u):
        rng = np.random.default_rng([self.seed, u])
        s = np.concatenate([rng.choice(self.hit, self.batch // 2), rng.choice(self.all, self.batch - self.batch // 2)])
        out = []
        for i in s:
            j = self.pool.draw(int(i), rng)
            out.append((self.pool.tokens[i], self.pool.path[j], self.pool.y[j]))
        return out


# ---- model ----

def build(arm: str, encoder: str, depth: int, adapter: str = None, width: int = 256):
    import torch
    import torch.nn as nn

    class ImageNetEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            import torchvision.models as M
            if encoder == "resnet34":
                r = M.resnet34(weights=M.ResNet34_Weights.IMAGENET1K_V1)
                self.net, self.dim = nn.Sequential(*list(r.children())[:-2]), 512
            elif encoder == "convnext_tiny":
                self.net, self.dim = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).features, 768
            else:
                raise SystemExit(f"unknown encoder {encoder}")
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, img):  # [n, 3, H, W] uint8 -> [n, rows, cols, dim]
            return self.net((img.float() / 255 - self.mean) / self.std).permute(0, 2, 3, 1)

    class DriverEncoder(nn.Module):
        """H1's vision encoder, frozen: the same resize and patch order as its image processor (``check-encoder``)."""

        def __init__(self):
            super().__init__()
            from peft import PeftModel
            from transformers import AutoModelForImageTextToText
            m = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16)
            self.net = PeftModel.from_pretrained(m, adapter).merge_and_unload().model.visual.eval()
            self.dim = 1024
            for p in self.net.parameters():
                p.requires_grad_(False)

        def train(self, mode=True):
            return super().train(False)

        @torch.no_grad()
        def forward(self, img):
            x = driver_pixels(img)
            n, gh, gw = x[1]
            out = self.net(x[0].to(torch.bfloat16), grid_thw=torch.tensor([[1, gh, gw]] * n, device=img.device))
            t = out if torch.is_tensor(out) else out.pooler_output
            t = torch.cat(list(t)) if isinstance(t, (list, tuple)) else t
            return t.reshape(n, gh // 2, gw // 2, -1).float()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = arm
            self.encoder = None if arm == "blind" else ImageNetEncoder() if arm == "new" else DriverEncoder()
            if self.encoder is not None:
                self.norm, self.proj = nn.LayerNorm(self.encoder.dim), nn.Linear(self.encoder.dim, width)
                self.row, self.col = nn.Parameter(torch.randn(12, width) * 0.02), nn.Parameter(torch.randn(20, width) * 0.02)
                self.frame = nn.Parameter(torch.randn(FRAMES, width) * 0.02)
            else:
                self.none = nn.Parameter(torch.zeros(1, 1, width))
            self.step = nn.Parameter(torch.randn(8, width) * 0.02)
            self.path = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
            self.ego = nn.Sequential(nn.LayerNorm(EGO), nn.Linear(EGO, width), nn.GELU(), nn.Linear(width, width))
            self.layers = nn.ModuleList([nn.TransformerDecoderLayer(width, 8, 4 * width, 0.1, "gelu", batch_first=True,
                                                                    norm_first=True) for _ in range(depth)])
            self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

        def image_tokens(self, img):
            if self.encoder is None:
                return None
            b = img.shape[0]
            f = self.encoder(img.flatten(0, 1))
            r, c = f.shape[1:3]
            x = self.proj(self.norm(f)) + self.row[None, :r, None] + self.col[None, None, :c]
            x = x.reshape(b, FRAMES, r * c, -1) + self.frame[None, :, None]
            return x.flatten(1, 2)

        def forward(self, img, ego, path):  # path features [b, k, 8, 6] -> logits [b, k]
            b, k = path.shape[:2]
            mem = self.image_tokens(img)
            mem = self.none.expand(b, 1, -1) if mem is None else mem
            q = torch.cat([self.ego(ego)[:, None].expand(b, k, -1)[:, :, None], self.path(path) + self.step], 2)
            x = q.flatten(0, 1)
            mem = mem[:, None].expand(b, k, -1, -1).flatten(0, 1)
            for l in self.layers:
                x = l(x, mem)
            return self.out(x.mean(1)).reshape(b, k).float()

    return Net()


def driver_pixels(img):
    """uint8 [n, 3, 360, 640] -> the flattened patches Qwen's image processor gives (352 x 640, patch 16, merge 2, two
    copies of the frame in time), and (n, patch rows, patch columns)."""
    import torch
    import torchvision.transforms.v2.functional as TF
    n = img.shape[0]
    h, w = round(img.shape[2] / 32) * 32, round(img.shape[3] / 32) * 32
    x = TF.resize(img, [h, w], interpolation=TF.InterpolationMode.BICUBIC, antialias=True).float() / 255 * 2 - 1
    gh, gw = h // 16, w // 16
    x = x.reshape(n, 3, gh // 2, 2, 16, gw // 2, 2, 16).permute(0, 2, 5, 3, 6, 1, 4, 7)  # n, R, C, r, c, 3, 16, 16
    x = x[:, :, :, :, :, :, None].expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
    return x.reshape(n * gh * gw, 3 * 2 * 16 * 16), (n, gh, gw)


# ---- commands ----

def run_model(model, loader, device="cuda", shuffle=False):
    import torch
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for img, ego, path, _ in loader:
            img = img.to(device, non_blocking=True)
            if shuffle:  # arm C3: each scene sees another scene's frames
                img = img.roll(1, 0)
            out.append(model(img, ego.to(device), path.to(device)).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def val_items(pool: PoolData, held: np.ndarray, batch: int = 32):
    src = [pool.sources.index(s) for s in VAL_SOURCES]
    rows = []
    for i in np.flatnonzero(held & pool.scene_has_gen):
        j = np.arange(pool.start[i], pool.start[i + 1])
        j = np.concatenate([j[pool.source[j] == s] for s in src])
        if len(j) == len(src):
            rows.append((pool.tokens[i], pool.path[j], pool.y[j]))
    return [rows[i:i + batch] for i in range(0, len(rows), batch)]


def cmd_train(a) -> None:
    import torch
    import torch.nn.functional as F
    import hold_cnn

    if os.path.exists(os.path.join(a.out, "run.json")):
        return print("already finished")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    pool = PoolData(a.pool)
    held = pool.heldout()
    rows = hold_cnn.view_rows(a.view, "train")
    sched = Schedule(pool, ~held, a.batch, a.updates, a.seed)
    val = val_items(pool, held)
    vy = np.concatenate([np.stack([y for _, _, y in b]) for b in val])
    model = build(a.arm, a.encoder, a.depth, a.adapter).cuda()
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    groups = [{"params": rest, "lr": a.lr}] + ([{"params": enc, "lr": a.lr * a.encoder_lr_scale}] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    warm = 500
    lrs = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.updates))))
    run = {"args": vars(a), "train_scenes": len(sched.all), "train_scenes_with_a_collision": len(sched.hit),
           "val_scenes": int(len(vy)), "val_paths": int(vy.size), "val_collisions": int(vy.sum()),
           "val_drives": sorted(set(pool.drives[held])), "trainable": sum(p.numel() for p in enc + rest)}
    print(json.dumps({k: v for k, v in run.items() if k != "val_drives"}), flush=True)
    log, t0 = open(os.path.join(a.out, "log.jsonl"), "w", encoding="utf-8"), time.time()

    def validate():
        p = run_model(model, make_loader(val, rows, a.view, None, a.workers))
        return p, metrics(p.ravel(), vy.ravel())

    for u, (img, ego, path, y) in enumerate(make_loader(sched, rows, a.view, a.batch, a.workers)):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for i in range(0, len(y), a.micro):  # one update in parts, to fit the trained encoders in memory
            j = slice(i, i + a.micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(img[j].cuda(non_blocking=True), ego[j].cuda(), path[j].cuda())
            part = F.binary_cross_entropy_with_logits(logit, y[j].cuda()) * len(y[j]) / len(y)
            part.backward()
            loss += float(part.detach())
        torch.nn.utils.clip_grad_norm_(enc + rest, 1.0)
        opt.step()
        lrs.step()
        rec = {"update": u + 1, "loss": round(loss, 4), "s": round(time.time() - t0, 1)}
        if (u + 1) % a.eval_every == 0 or u + 1 == a.updates:
            p, m = validate()
            rec["val"] = {k: round(v, 4) for k, v in m.items()}
            print(json.dumps(rec), flush=True)
        elif (u + 1) % 100 == 0:
            print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    torch.save({k: v for k, v in model.state_dict().items() if a.arm != "frozen" or not k.startswith("encoder.")},
               os.path.join(a.out, "model.pt"))
    np.savez(os.path.join(a.out, "val.npz"), logit=p, y=vy, tokens=np.array([t for b in val for t, _, _ in b]))
    run.update({"val": m, "seconds": round(time.time() - t0, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


def cmd_choose(a) -> None:
    """Each arm's setting with the highest validation AUROC; an unfinished setting stops the choice."""
    best, table = {}, {}
    for f in sorted(glob.glob(os.path.join(a.runs, "*", ""))):
        r = json.load(open(os.path.join(f, "run.json"), encoding="utf-8"))
        s = {k: r["args"][k] for k in ("arm", "encoder", "lr", "depth")}
        table[os.path.basename(f.rstrip(os.sep))] = {**s, "val": r["val"]}
        if s["arm"] not in best or r["val"]["auroc"] > best[s["arm"]]["auroc"]:
            best[s["arm"]] = {**s, "auroc": r["val"]["auroc"]}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"best": best, "settings": table}, f, indent=1)
    for arm, s in best.items():
        print(arm, s["encoder"], f"{s['lr']:g}", s["depth"])


def cmd_predict(a) -> None:
    import torch
    import hold_cnn

    r = json.load(open(os.path.join(a.run, "run.json"), encoding="utf-8"))["args"]
    rows = hold_cnn.navtest_rows(a.inputs, a.past_dir, a.meta)
    plans = {}
    for spec in a.plans:
        name, folder = spec.split("=", 1)
        plans[name] = hold_cnn.read_plans(folder)
    names = list(plans)
    toks = [t for t in rows if all(t in p for p in plans.values())]
    random.Random(0).shuffle(toks)  # so that --shuffle-images swaps unrelated scenes, not neighbours of one drive
    b = 32
    items = [[(t, np.array([np.asarray(plans[n][t], dtype=float)[:, :2] for n in names]), np.zeros(len(names)))
              for t in toks[i:i + b]] for i in range(0, len(toks), b)]
    model = build(r["arm"], r["encoder"], r["depth"], r["adapter"]).cuda()
    miss = model.load_state_dict(torch.load(os.path.join(a.run, "model.pt"), map_location="cuda"), strict=False)
    if miss.unexpected_keys or any(not k.startswith("encoder.") or r["arm"] != "frozen" for k in miss.missing_keys):
        raise SystemExit(f"weights do not match: {miss}")
    p = run_model(model, make_loader(items, rows, None, None, a.workers), shuffle=a.shuffle_images)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, tokens=np.array(toks), names=np.array(names), logit=p)
    print(json.dumps({"scenes": len(toks), "plans": names, "out": a.out}))


def cmd_check_encoder(a) -> None:
    """The frozen arm's tokens against the driving model's own processor and vision encoder on real images."""
    import torch
    from transformers import AutoProcessor
    from view_images import ViewImages
    items = [json.loads(l) for _, l in zip(range(8), open(os.path.join(a.view, "dev.jsonl"), encoding="utf-8"))]
    v = ViewImages(a.view)
    ims = [v.open(i["image"]).convert("RGB") for i in items]
    o = AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B").image_processor(images=ims, return_tensors="pt")
    enc = build("frozen", "", 1, a.adapter).encoder.cuda()
    img = torch.from_numpy(np.stack([np.asarray(i) for i in ims])).permute(0, 3, 1, 2).cuda()
    mine, (n, gh, gw) = driver_pixels(img)
    assert o["image_grid_thw"].tolist() == [[1, gh, gw]] * n, (o["image_grid_thw"], gh, gw)
    d = (mine.cpu() - o["pixel_values"].reshape(mine.shape)).abs()
    with torch.no_grad():
        ref = enc.net(o["pixel_values"].cuda().to(torch.bfloat16), grid_thw=o["image_grid_thw"].cuda())
        ref = ref if torch.is_tensor(ref) else ref.pooler_output
        ref = (torch.cat(list(ref)) if isinstance(ref, (list, tuple)) else ref).float()
        cos = torch.nn.functional.cosine_similarity(enc(img).flatten(0, 2), ref, dim=-1)
    res = {"pixel_abs_diff_mean": float(d.mean()), "pixel_abs_diff_max": float(d.max()), "token_cosine_mean": float(cos.mean()),
           "token_cosine_min": float(cos.min()), "tokens_per_image": int(ref.shape[0] // n)}
    print(json.dumps(res))
    if res["token_cosine_mean"] < 0.99:
        raise SystemExit("the frozen arm does not reproduce the driving model's image tokens")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=("new", "frozen", "blind"), required=True)
    t.add_argument("--encoder", default="")
    t.add_argument("--adapter", default=None)
    t.add_argument("--lr", type=float, required=True)
    t.add_argument("--encoder-lr-scale", type=float, default=0.3)
    t.add_argument("--depth", type=int, default=2)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--view", required=True)
    t.add_argument("--pool", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--batch", type=int, default=48, help="scenes per update")
    t.add_argument("--micro", type=int, default=16, help="scenes per forward pass")
    t.add_argument("--updates", type=int, default=10000)
    t.add_argument("--eval-every", type=int, default=2500)
    t.add_argument("--workers", type=int, default=14)
    c = sub.add_parser("choose")
    c.add_argument("--runs", required=True)
    c.add_argument("--out", required=True)
    q = sub.add_parser("predict")
    q.add_argument("--run", required=True)
    q.add_argument("--plans", nargs="+", required=True)
    q.add_argument("--inputs", required=True)
    q.add_argument("--past-dir", required=True)
    q.add_argument("--meta", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--shuffle-images", action="store_true")
    q.add_argument("--workers", type=int, default=14)
    e = sub.add_parser("check-encoder")
    e.add_argument("--view", required=True)
    e.add_argument("--adapter", required=True)
    a = p.parse_args()
    {"train": cmd_train, "choose": cmd_choose, "predict": cmd_predict, "check-encoder": cmd_check_encoder}[a.cmd](a)


if __name__ == "__main__":
    main()
