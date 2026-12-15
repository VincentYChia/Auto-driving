"""docs/archive/CONTEXT_PLAN.md section 3: post-train the default system with hand-annotated instructor cues (no RL).

    python pilot_sft/heads/cue_sft.py --adapter <H1>/adapter --view <v1-hard-p12> \\
        --cues docs/training_data/cues_v0/annotations_v0.jsonl --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 \\
        --writer-weights avg_3000_5000 --out <heads>/<run>

The default system's 0.8B (H1's adapter merged) gets a new LoRA (rank 16, alpha 32, no dropout, every language-model
linear layer, vision frozen, gradient checkpointing) and is trained together with its path writer (B0) on the writer's
own supervised loss on the logged path (imitation), with live features exactly as ``rl_whole.py`` computes them:
- **Each update:** ``--scenes`` scenes. A share ``--cue-share`` are cue scenes (the annotations' training split), each
  shown with its instructor line in the system text (``cues.apply_cue`` place "system") or, with probability
  ``--cue-dropout``, without it; the rest are ordinary training scenes (a fixed random pool of the view, no cue), which
  keep the default driving. AdamW (0.9, 0.95), 3e-5 for the LoRA and 1e-5 for the writer, ``--warmup`` steps, gradient
  clip 1.0, bf16.
- **Probes** every ``--probe-every`` updates, no gradient: the writer's loss on the annotated scenes with and without
  their line, with the same noise draws (paired). ``cue_gain`` = loss without - loss with: on 32 training cue scenes
  (from ``--extra-view`` when given: scenes the 0.8B never trained on) it shows the pathway being learned; on the
  dev-v2 annotations (never trained on) it is the held-out measure.
- **Saves** every ``--save-every``: the writer ``cue_<u>.pt`` (``predict_head.py --weights cue_<u>``) and the LoRA
  ``lora_cue_<u>/`` (``cache_features.py --extra-adapter``).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cues as C  # noqa: E402
import features  # noqa: E402
import rl_head  # noqa: E402
import train_lora  # noqa: E402

LAYERS = (12, 18, 24)
EXTRA = "_extra_view"  # marks a sample taken from --extra-view: its image is in that view's archive


def two_view_encoder(encoder_cls, processor_dir: str, view: str, extra_view: str):
    """``cache_features.Encoder`` that reads the image of a sample marked ``EXTRA`` from ``extra_view``."""
    from view_images import ViewImages

    class TwoViews(encoder_cls):
        def image(self, it, images):
            if it.get(EXTRA):
                if not hasattr(self.local, "extra_images"):
                    self.local.extra_images = ViewImages(extra_view)
                return self.local.extra_images.open(it["image"]).convert("RGB")
            return super().image(it, images)

    return TwoViews(processor_dir, view)


def extra_cue_items(view: str, extra_view: str, annotations: list, have: dict) -> dict:
    """The samples of ``extra_view``'s training split that an annotation names and ``have`` lacks, marked ``EXTRA``;
    the two views must use the same prompt."""
    def prompt_version(v):
        with open(os.path.join(v, "view.json"), encoding="utf-8") as f:
            return json.load(f).get("prompt_version")
    if prompt_version(view) != prompt_version(extra_view):
        raise SystemExit(f"{extra_view} has prompt {prompt_version(extra_view)}, {view} has {prompt_version(view)}")
    wanted = {f"openscene/{a['log']}/{a['token']}" for a in annotations if a["split"] == "train"} - set(have)
    out = {}
    with open(os.path.join(extra_view, "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                if it["id"] in wanted:
                    out[it["id"]] = {**it, EXTRA: True}
    return out


def read_cues(paths: str) -> list:
    """The annotations of one or more files (comma-separated; a scene in several files: the last one wins)."""
    by_scene = {}
    for path in paths.split(","):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line)
                    by_scene[(a["log"], a["token"], a["split"])] = a
    return list(by_scene.values())


def cue_items(view_items: dict, annotations: list, split: str) -> list:
    """(item, cue line) for the annotations of one split whose scene is in the view."""
    out = []
    for a in annotations:
        if a["split"] != split:
            continue
        it = view_items.get(f"openscene/{a['log']}/{a['token']}")
        if it is not None:
            out.append((it, a["cue"]))
    return out


def batch_features(backbone, batch, vision_start: int, layers=LAYERS):
    """feats [B, L, t, d] and mask [B, t] from one prefill, each row from its own image start (a cue in the system
    text lengthens the prefix), laid out as ``cache_features.py`` stores them."""
    out = backbone(**batch, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    start = (batch["input_ids"] == vision_start).int().argmax(dim=1)
    stored = batch["attention_mask"].sum(dim=1) - start
    t = int(stored.max())
    feats = torch.stack([features.from_image(hs[l], start, t) for l in layers], dim=1)
    mask = torch.arange(t, device=feats.device)[None, :] < stored[:, None]
    return feats, mask


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--view", required=True, help="pilot_v1 view with train.jsonl and dev.jsonl")
    p.add_argument("--extra-view", default=None, help="a second view for training cue scenes outside --view")
    p.add_argument("--cues", required=True, help="annotations JSONL, or several comma-separated (docs/training_data/cues_v0)")
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr-lora", type=float, default=3e-5)
    p.add_argument("--lr-writer", type=float, default=1e-5)
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--scenes", type=int, default=32)
    p.add_argument("--cue-share", type=float, default=0.25)
    p.add_argument("--cue-dropout", type=float, default=0.5)
    p.add_argument("--regular", type=int, default=20000, help="size of the ordinary-scene pool")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--probe-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-updates-smoke", action="store_true", help="3 updates, probes on 8 scenes (smoke test)")
    args = p.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText
    from cache_features import Encoder
    from predict_head import load_head

    torch.set_num_threads(2)
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    train_items = train_lora.read_jsonl(os.path.join(args.view, "train.jsonl"))
    by_id = {it["id"]: it for it in train_items}
    dev_by_id = {it["id"]: it for it in train_lora.read_jsonl(os.path.join(args.view, "dev.jsonl"))}
    ann = read_cues(args.cues)
    extra = extra_cue_items(args.view, args.extra_view, ann, by_id) if args.extra_view else {}
    by_id.update(extra)
    cue_train = cue_items(by_id, ann, "train")
    missing = sum(a["split"] == "train" for a in ann) - len(cue_train)
    if missing:
        print(f"warning: {missing} training annotations name scenes in neither view", flush=True)
    cue_dev = cue_items(dev_by_id, ann, "dev")
    cue_tokens = {a["token"] for a in ann}
    regular = [it for it in rng.sample(train_items, min(len(train_items), args.regular + len(cue_tokens)))
               if it["id"].rsplit("/", 1)[-1] not in cue_tokens][: args.regular]
    if not cue_train:
        raise SystemExit("no training cue scenes found in the view(s)")
    if args.limit_updates_smoke:
        args.updates, cue_dev, args.probe_every, args.save_every = 3, cue_dev[:8], 3, 3

    encoder = two_view_encoder(Encoder, args.adapter, args.view, args.extra_view) if extra else Encoder(args.adapter, args.view)
    processor, _ = encoder.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = train_lora.language_linear_layers(model)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                             target_modules=targets, task_type="CAUSAL_LM")).to(device)
    model.train()
    backbone = model.base_model.model.model
    lora_params = [q for q in model.parameters() if q.requires_grad]
    src_path = os.path.join(args.writer_run, f"{args.writer_weights}.pt")
    src = torch.load(src_path, map_location="cpu", weights_only=False)
    head = load_head(src_path, device)
    head.train()
    if tuple(head.cfg.layers) != LAYERS:
        raise SystemExit(f"the writer reads layers {head.cfg.layers}, the live features give {LAYERS}")
    weights = {k: src[k] for k in ("config", "stats")}
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr_lora}, {"params": head.parameters(), "lr": args.lr_writer}],
                            betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    run = {"args": vars(args), "cue_train_scenes": len(cue_train), "cue_train_from_extra_view": len(extra),
           "cue_dev_scenes": len(cue_dev),
           "regular_pool": len(regular), "lora_targets": len(targets),
           "lora_parameters": int(sum(q.numel() for q in lora_params)),
           "writer_start": {"run": args.writer_run, "weights": args.writer_weights},
           "rule": "docs/archive/CONTEXT_PLAN.md section 3 (cues v0 post-training)"}
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    print(f"cue post-training: {len(cue_train)} training cue scenes, {len(cue_dev)} dev probes, {len(regular)} ordinary "
          f"scenes, LoRA {run['lora_parameters']:,} parameters, {args.updates} updates x {args.scenes} scenes", flush=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
    pool = ThreadPoolExecutor(args.workers)

    def loss_of(chunk, seed):
        batch = pool.submit(encoder, chunk).result().to(device)
        ego = torch.tensor([features.parse_ego(it["prompt"]) for it in chunk], dtype=torch.float32, device=device)
        xy = torch.tensor([it["target_xy"] for it in chunk], dtype=torch.float32, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats, mask = batch_features(backbone, batch, vision_start)
        return rl_head.bc_loss(head, {"feats": feats, "mask": mask, "ego": ego, "xy": xy}, device, seed)

    def probe(pairs, tag, bs=16):
        with torch.no_grad():
            lw, lo = [], []
            for k in range(0, len(pairs), bs):
                part = pairs[k : k + bs]
                seed = 424242 + k
                lw.append(float(loss_of([C.apply_cue(it, cue, "system") for it, cue in part], seed)) * len(part))
                lo.append(float(loss_of([it for it, _ in part], seed)) * len(part))
        n = max(1, len(pairs))
        return {f"{tag}_loss_with_cue": round(sum(lw) / n, 5), f"{tag}_loss_without": round(sum(lo) / n, 5),
                f"{tag}_cue_gain": round((sum(lo) - sum(lw)) / n, 5)}

    # The training-side probe: scenes from --extra-view when there are any (scenes the 0.8B never trained on, where a
    # cue can lower the loss); otherwise any training cue scenes.
    probe_pool = [x for x in cue_train if x[0].get(EXTRA)] or cue_train
    probe_train = rng.sample(probe_pool, min(32, len(probe_pool)))
    run["train_probe_from"] = "extra view (unseen)" if probe_pool is not cue_train else "all training cue scenes"
    head.eval()
    model.eval()
    rec = {"update": 0, **probe(cue_dev, "dev"), **probe(probe_train, "train")}
    head.train()
    model.train()
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(json.dumps(rec), flush=True)
    n_cue = max(1, int(round(args.cue_share * args.scenes)))
    cue_order = []
    for u in range(args.updates):
        t0 = time.time()
        if len(cue_order) < n_cue:
            cue_order += rng.sample(range(len(cue_train)), len(cue_train))
        picks, cue_order = cue_order[:n_cue], cue_order[n_cue:]
        shown = 0
        chunk = []
        for i in picks:
            it, cue = cue_train[i]
            if rng.random() >= args.cue_dropout:
                chunk.append(C.apply_cue(it, cue, "system"))
                shown += 1
            else:
                chunk.append(it)
        chunk += rng.sample(regular, args.scenes - len(chunk))
        loss = loss_of(chunk, 100003 * (args.seed + 1) + u)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g_lora = float(torch.norm(torch.stack([q.grad.detach().float().norm() for q in lora_params if q.grad is not None])))
        gn = torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        rec = {"update": u + 1, "loss": round(float(loss), 5), "cue_scenes": len(picks), "cues_shown": shown,
               "grad_norm": round(float(gn), 3), "grad_norm_lora": round(g_lora, 4), "lr_lora": sched.get_last_lr()[0],
               "s_update": round(time.time() - t0, 2)}
        if (u + 1) % args.probe_every == 0 or u + 1 == args.updates:
            head.eval()
            model.eval()
            rec.update(probe(cue_dev, "dev"))
            rec.update(probe(probe_train, "train"))
            head.train()
            model.train()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (u + 1) % 10 == 0 or "dev_cue_gain" in rec:
            print(json.dumps(rec), flush=True)
        if (u + 1) % args.save_every == 0 or u + 1 == args.updates:
            rl_head.save(os.path.join(args.out, f"cue_{u + 1}.pt"), {**weights, "model": head.state_dict(), "epoch": f"cue_{u + 1}"})
            model.save_pretrained(os.path.join(args.out, f"lora_cue_{u + 1}"))
    pool.shutdown()
    run["finished_updates"] = args.updates
    run["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


if __name__ == "__main__":
    main()
