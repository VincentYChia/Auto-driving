"""LoRA fine-tuning of a small Qwen VLM as the driving pilot, on the ``pilot_v1`` view.

Reads only the view written by ``data_pipeline/v1/pilot_view.py`` (``train.jsonl``, ``dev.jsonl``, and
``images/`` or ``images.zip``, through ``view_images.py``), so it runs anywhere the view is copied: this
computer, Anvil or a rented GPU.

    python pilot_sft/train_lora.py --view data/pretrain/v1.0-pilot/views/pilot_v1/smoke \\
        --model Qwen/Qwen3.5-2B --out runs/qwen35-2b-smoke --epochs 2

What is trained: LoRA on every linear layer of the language model. ``--vision`` sets what happens to
the vision encoder and its projector: ``frozen`` (the default), ``lora`` (LoRA on their linear layers too)
or ``full`` (every vision weight trained, at ``--vision-lr``, saved inside the adapter through PEFT's
``modules_to_save``, so the evaluation scripts load it unchanged). The loss covers the answer only (the 8
"(x, y)" pairs and the end token). Settings are [proposed] starting points, not tuned.

Writes ``<out>/adapter/`` (PEFT), ``<out>/log.jsonl`` (loss per step, dev loss per evaluation) and
``<out>/run.json`` (settings, data checksums, timings, peak GPU memory). With ``--snapshot-epochs`` it also
keeps the adapter at the end of every epoch but the last, as ``<out>/epoch_<k>/``.

``--workers N`` builds the training micro-batches (prompts, JPEG decode, the processor, labels) in N threads,
up to ``--prefetch`` ahead of the GPU, instead of in the loop (``batch_stream.py``). The micro-batches, and a
resume from a checkpoint, are the same for any N [proposed]. ``--torch-threads T`` caps torch's CPU threads,
which the processor's image ops use in each encode thread. On CPU with a simulated training step (2026-11-09),
workers under torch's default thread count competed with the loop and gave no speed-up; with 2 torch threads,
one worker gave about +30%. Not measured on a GPU yet [proposed].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from batch_stream import Drawn, Draws, Prefetcher  # pilot_sft/: the draws in order, encoding ahead in threads
from view_images import ViewImages  # pilot_sft/: images.zip if the view is packed, else the loose files


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


FRAME_PAST = {1: [], 2: [0], 3: [0, 1]}  # RL_PLAN D2: the past_images (oldest first: -1.0 s, -0.5 s) an N-frame input uses
FRAME_PAST3 = {1: [], 2: [1], 3: [1, 2], 4: [0, 1, 2]}  # D4: a view with three past_images (-1.5, -1.0, -0.5 s)
FRAME_TIMES = {2: "-1.0 and 0 s", 3: "-1.0, -0.5 and 0 s", 4: "-1.5, -1.0, -0.5 and 0 s"}
NL = chr(10)


def with_frames(item: Dict[str, Any], n: int) -> Dict[str, Any]:
    """RL_PLAN D2: the item with ``frames`` (image names, oldest first, the current image last) for an ``n``-frame
    input, and the prompt's first line naming their times; a past frame the log lacks repeats the current image."""
    if n <= 1:
        return item
    past = item.get("past_images") or [None, None]
    use = FRAME_PAST3 if len(past) == 3 else FRAME_PAST
    if n not in use:
        raise ValueError(f"{n} frames need a view with three past images (D4)")
    names = [past[i] or item["image"] for i in use[n]] + [item["image"]]
    lines = item["prompt"].split(NL)
    if lines and lines[0].startswith("Front camera image"):
        lines[0] = f"Front camera images (CAM_F0) at {FRAME_TIMES[n]}, oldest first."
    return {**item, "frames": names, "prompt": NL.join(lines)}


def item_images(item: Dict[str, Any]) -> List[str]:
    """The image names of one sample, in prompt order (one, or ``frames`` for a past-frame input)."""
    return item.get("frames") or [item["image"]]


def prompt_messages(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    images = [{"type": "image"} for _ in item_images(item)]
    return [
        {"role": "system", "content": [{"type": "text", "text": item["system"]}]},
        {"role": "user", "content": images + [{"type": "text", "text": item["prompt"]}]},
    ]


def prompt_text(processor, item: Dict[str, Any]) -> str:
    """The chat-templated prompt, ending where the answer starts. Thinking is off where the template has it."""
    try:
        return processor.apply_chat_template(prompt_messages(item), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return processor.apply_chat_template(prompt_messages(item), tokenize=False, add_generation_prompt=True)


def mask_ego(item: Dict[str, Any]) -> Dict[str, Any]:
    """The item with its ego-state and past-position lines replaced by "not available"; the command stays."""
    lines = [("Ego state: not available." if l.startswith("Ego state:") else
              "Past positions: not available." if l.startswith("Past positions") else
              "Past poses: not available." if l.startswith("Past poses") else l)
             for l in item["prompt"].split("\n")]
    return {**item, "prompt": "\n".join(lines)}


def check_adapter_config(config: Dict[str, Any], rank: int, alpha: int, vision: str) -> None:
    """A saved adapter can seed a run only with the same LoRA rank and alpha and the same vision setting."""
    trained_vision = "full" if config.get("modules_to_save") else None
    problems = []
    if config.get("r") != rank:
        problems.append(f"rank {config.get('r')} vs --rank {rank}")
    if config.get("lora_alpha") != alpha:
        problems.append(f"alpha {config.get('lora_alpha')} vs --alpha {alpha}")
    if (vision == "full") != (trained_vision == "full"):
        problems.append(f"vision tower {'trained' if trained_vision else 'frozen'} vs --vision {vision}")
    if problems:
        raise SystemExit("--init-adapter does not match this run: " + "; ".join(problems))


def load_adapter_weights(model: Any, folder: str, args: argparse.Namespace) -> int:
    """Copy a saved adapter's weights (``adapter_model.safetensors``) into the fresh PEFT ``model``; returns how
    many tensors it set. Every trainable LoRA tensor of the model must be in the file, and nothing else."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    with open(os.path.join(folder, "adapter_config.json"), encoding="utf-8") as f:
        check_adapter_config(json.load(f), args.rank, args.alpha, args.vision)
    weights = load_file(os.path.join(folder, "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, weights)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    missing = [k for k in (getattr(result, "missing_keys", []) or []) if "lora_" in k or "modules_to_save" in k]
    if unexpected or missing:
        raise SystemExit(f"{folder} does not fit this model: unexpected {unexpected[:3]}, missing {missing[:3]}")
    return len(weights)


def view_prompt_version(view: str) -> str:
    """The view's prompt version (``view.json``), recorded in run.json so prediction can rebuild the same prompt;
    views without one are pilot_v1.1."""
    path = os.path.join(view, "view.json")
    if not os.path.exists(path):
        return "pilot_v1.1"
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("prompt_version") or "pilot_v1.1"


def answer_end(processor) -> str:
    """The token that closes an assistant turn (``<|im_end|>`` for Qwen, ``<turn|>`` for Gemma 4)."""
    tok = processor.tokenizer
    vocab = tok.get_vocab()
    return next((t for t in ("<|im_end|>", "<turn|>") if t in vocab), tok.eos_token)


def batch_images(processor, items: List[Dict[str, Any]], open_image: Callable[[str], Any]) -> List[Any]:
    """The images of ``items`` as the processor takes them: one flat list in prompt order for Qwen, one list per
    sample for Gemma (its processor matches images to texts by sample)."""
    nested = [[open_image(n) for n in item_images(it)] for it in items]
    return nested if "Gemma" in type(processor).__name__ else [im for row in nested for im in row]


class Batches:
    """Tokenised batches. The prompt part of ``labels`` is -100, so the loss covers the answer only.

    With ``ego_dropout`` > 0, training batches hide the ego state and past positions of that share of
    samples (``mask_ego``), so the answer has to come from the image and the command. Dev batches never do.

    ``collate`` is ``encode(items, draw(items, train))``: ``draw`` makes the batch's only random choice, and
    ``encode`` is pure, so ``--workers`` threads can run it ahead of the GPU, each with its own processor and
    ``ViewImages`` (``train_stream``).
    """

    def __init__(self, processor, view: str, items: List[Dict[str, Any]], ego_dropout: float = 0.0, seed: int = 0):
        self.processor, self.view, self.items = processor, view, items
        self.images = ViewImages(view)
        self.end = answer_end(processor)
        self.ego_dropout, self.rng = ego_dropout, random.Random(seed + 1)

    def draw(self, items: List[Dict[str, Any]], train: bool = False) -> List[bool]:
        """Which of ``items`` get ``mask_ego``: one ``self.rng`` draw per item in training batches with ego
        dropout, none otherwise, as ``collate`` has always drawn them."""
        if train and self.ego_dropout > 0:
            return [self.rng.random() < self.ego_dropout for _ in items]
        return [False] * len(items)

    def encode(self, items: List[Dict[str, Any]], masked: List[bool], processor=None,
               images: Optional[ViewImages] = None) -> Dict[str, torch.Tensor]:
        """The model inputs and labels for ``items``, ``mask_ego`` applied where ``masked``. Draws nothing.
        An encode thread passes its own ``processor`` and ``images``; by default this batcher's are used."""
        processor = self.processor if processor is None else processor
        images = self.images if images is None else images
        items = [mask_ego(it) if m else it for it, m in zip(items, masked)]
        prompts = [prompt_text(processor, it) for it in items]
        texts = [p + it["target"] + self.end for p, it in zip(prompts, items)]
        pictures = batch_images(processor, items, lambda n: images.open(n).convert("RGB"))
        batch = processor(text=texts, images=pictures, padding=True, return_tensors="pt")
        prompt_ids = processor(text=prompts, images=pictures, padding=False)["input_ids"]
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for row, ids in enumerate(prompt_ids):
            n_prompt = len(ids)
            pad = int((batch["attention_mask"][row] == 0).sum()) if processor.tokenizer.padding_side == "left" else 0
            labels[row, : pad + n_prompt] = -100
        batch["labels"] = labels
        return batch

    def collate(self, items: List[Dict[str, Any]], train: bool = False) -> Dict[str, torch.Tensor]:
        return self.encode(items, self.draw(items, train))


def train_stream(batches: Batches, train: List[Dict[str, Any]], order: List[int], batch: int, workers: int = 0,
                 prefetch: Optional[int] = None,
                 make_tools: Optional[Callable[[], Tuple[Any, ViewImages]]] = None) -> Prefetcher:
    """The training micro-batches from ``order`` on, as ``(drawn, encoded)``: the same for any ``workers``.

    The draws take the ``random`` module's and ``batches.rng``'s current states (seeded, or restored from a
    checkpoint). ``make_tools()`` gives each encode thread its own ``(processor, ViewImages)``; it is required
    with ``workers``, and runs ``workers`` times when the stream is made, before anything is drawn.
    """

    def encode(drawn: Drawn, tools: Optional[Tuple[Any, ViewImages]]) -> Dict[str, torch.Tensor]:
        processor, images = tools or (None, None)  # None: the batcher's own, in the calling thread
        return batches.encode([train[i] for i in drawn.idx], drawn.masked, processor, images)

    draws = Draws(len(train), batch, order, random, lambda idx: batches.draw([train[i] for i in idx], train=True),
                  batches.rng)
    return Prefetcher(draws, encode, workers, prefetch, make_tools)


VISION_KEYS = ("visual", "vision", "merger", "multi_modal_projector")


def language_linear_layers(model) -> List[str]:
    """Names of every nn.Linear in the language model: not the vision or audio tower, projector or LM head."""
    skip = VISION_KEYS + ("audio", "lm_head")
    return sorted({name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and not any(s in name for s in skip)})


def vision_linear_layers(model) -> List[str]:
    """Names of every nn.Linear in the vision tower and its projector."""
    return sorted({name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and any(s in name for s in VISION_KEYS)})


def vision_tower_names(model) -> List[str]:
    """The modules holding the vision encoder and projector, for ``modules_to_save``: ``visual`` in Qwen3.5 (both);
    ``vision_tower`` and ``embed_vision`` (its projector) in Gemma 4."""
    last = {name.split(".")[-1] for name, _ in model.named_modules()}
    if "visual" in last:
        return ["visual"]
    if "vision_tower" in last:
        return ["vision_tower"] + [n for n in ("embed_vision", "multi_modal_projector") if n in last]
    raise SystemExit("no vision tower found (expected a module named 'visual' or 'vision_tower')")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--view", required=True,
                        help="pilot_v1 view directory (train.jsonl, dev.jsonl, images/ or images.zip)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--frames", type=int, default=1, choices=(1, 2, 3, 4),
                        help="RL_PLAN D2: camera frames per sample (2: -1.0 s and now; 3: -1.0, -0.5 s and now); "
                             "the view needs past_images (past_frames.py view)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch", type=int, default=4, help="per-device batch")
    parser.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--warmup", type=float, default=0.03, help="share of steps")
    parser.add_argument("--eval-every", type=int, default=200, help="optimizer steps")
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (timing tests)")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N train samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-checkpointing", action="store_true", help="faster, needs more memory")
    parser.add_argument("--ego-dropout", type=float, default=0.0,
                        help="share of training samples whose ego state and past positions are hidden [proposed]")
    parser.add_argument("--vision", choices=("frozen", "lora", "full"), default="frozen",
                        help="what to train in the vision encoder and projector [proposed]")
    parser.add_argument("--vision-lr", type=float, default=2e-5,
                        help="learning rate for the vision weights with --vision full [proposed]")
    parser.add_argument("--snapshot-epochs", action="store_true",
                        help="save the adapter at the end of every epoch but the last, as <out>/epoch_<k>/")
    parser.add_argument("--save-every", type=int, default=50, help="optimizer steps between checkpoints; 0 = none")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt if it exists")
    parser.add_argument("--init-adapter", default=None,
                        help="start from this saved adapter's weights instead of a fresh LoRA, for a staged run "
                             "(e.g. navtrain after the 490k set); its rank, alpha and vision setting must match. "
                             "A resumed run's checkpoint replaces them [proposed 2026-11-11]")
    parser.add_argument("--workers", type=int, default=0,
                        help="threads that build training micro-batches ahead of the GPU; 0 = in the loop. "
                             "Same micro-batches either way [proposed]")
    parser.add_argument("--prefetch", type=int, default=None,
                        help="micro-batches built ahead with --workers (default 2 x workers)")
    parser.add_argument("--torch-threads", type=int, default=None,
                        help="CPU threads for torch ops, the processor's in every encode thread included "
                             "(default: torch's choice); with --workers, try 1-2 [proposed]")
    args = parser.parse_args()
    args.prefetch = 2 * args.workers if args.prefetch is None else args.prefetch  # recorded in run.json
    if args.workers < 0 or (args.workers and args.prefetch < 1):
        parser.error("--workers must be >= 0, and --prefetch >= 1 with workers")
    if args.torch_threads is not None and args.torch_threads < 1:
        parser.error("--torch-threads must be >= 1")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)  # threads started later (the encode threads) take it too

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    train = [with_frames(it, args.frames) for it in read_jsonl(os.path.join(args.view, "train.jsonl"))[: args.limit]]
    dev = [with_frames(it, args.frames) for it in read_jsonl(os.path.join(args.view, "dev.jsonl"))]
    dev = random.Random(args.seed).sample(dev, min(args.eval_samples, len(dev)))

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype).to(device)
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    targets = language_linear_layers(model)
    if args.vision == "lora":
        targets += vision_linear_layers(model)
    to_save = vision_tower_names(model) if args.vision == "full" else None
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=targets, modules_to_save=to_save,
                                             task_type="CAUSAL_LM"))
    if args.init_adapter:
        print(f"started from {args.init_adapter}: {load_adapter_weights(model, args.init_adapter, args)} tensors",
              flush=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    batches = Batches(processor, args.view, train, ego_dropout=args.ego_dropout, seed=args.seed)

    def thread_tools() -> Tuple[Any, ViewImages]:  # an encode thread's own processor and images: not shareable
        own = AutoProcessor.from_pretrained(args.model)
        own.tokenizer.padding_side = processor.tokenizer.padding_side
        return own, ViewImages(args.view)

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.accum))
    steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    # with --vision full the copied vision tower ("modules_to_save") gets its own, lower learning rate
    is_vision = lambda n: args.vision == "full" and "modules_to_save" in n
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in params if not is_vision(n)], "lr": args.lr}]
    if args.vision == "full":
        groups.append({"params": [p for n, p in params if is_vision(n)], "lr": args.vision_lr})
        if not groups[1]["params"]:
            raise SystemExit("--vision full found no trainable vision weights")
    optim = torch.optim.AdamW(groups, weight_decay=0.0)
    warm = max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))

    def dev_loss() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(dev), args.batch):
                batch = {k: v.to(device) for k, v in batches.collate(dev[i : i + args.batch]).items()}
                losses.append(float(model(**batch).loss))
        model.train()
        return sum(losses) / max(1, len(losses))

    ckpt = os.path.join(args.out, "checkpoint.pt")
    log_path = os.path.join(args.out, "log.jsonl")
    order: List[int] = []
    step = seen = tokens = 0
    done_s = 0.0  # training seconds before this process, for resumed runs
    first = None
    if args.resume and os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        loaded = model.load_state_dict(state["trainable"], strict=False)
        if loaded.unexpected_keys:
            raise SystemExit(f"{ckpt} does not match this model: {loaded.unexpected_keys[:3]}")
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        step, seen, tokens, order, done_s, first = (state[k] for k in ("step", "seen", "tokens", "order", "elapsed_s",
                                                                      "dev_loss_start"))
        random.setstate(state["py_rng"])
        batches.rng.setstate(state["dropout_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        with open(log_path, encoding="utf-8") as f:  # drop what was logged after the checkpoint
            kept = [line for line in f if line.strip() and json.loads(line)["step"] <= step]
        with open(log_path, "w", encoding="utf-8") as f:
            f.writelines(kept)
        print(f"resumed from {ckpt} at step {step}", flush=True)

    def save_checkpoint() -> None:
        state = {"trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                 "optim": optim.state_dict(), "sched": sched.state_dict(), "step": step, "seen": seen,
                 "tokens": tokens, "order": order, "elapsed_s": time.time() - start, "dev_loss_start": first,
                 "py_rng": py_rng, "dropout_rng": dropout_rng, "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}
        torch.save(state, ckpt + ".part")
        os.replace(ckpt + ".part", ckpt)

    log = open(log_path, "a", encoding="utf-8")
    run = {"args": vars(args), "prompt_version": view_prompt_version(args.view), "frames": args.frames,
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "dtype": str(dtype), "torch_threads": torch.get_num_threads(),
           "train_samples": len(train), "dev_samples_for_loss": len(dev),
           "trainable_params": trainable, "total_params": total, "lora_targets": len(targets),
           "vision_trainable_params": sum(p.numel() for n, p in model.named_parameters()
                                          if p.requires_grad and any(s in n for s in VISION_KEYS)),
           "optimizer_steps": steps, "resumed_at_step": step or None,
           "data": {f: sha256(os.path.join(args.view, f)) for f in ("train.jsonl", "dev.jsonl")}}
    print(json.dumps({k: run[k] for k in ("device", "train_samples", "trainable_params", "optimizer_steps")}), flush=True)
    if first is None:
        first = dev_loss()
        log.write(json.dumps({"step": 0, "dev_loss": first}) + "\n")
    # made before the clock starts, like the first dev loss: with --workers it loads a processor per thread
    stream = train_stream(batches, train, order, args.batch, args.workers, args.prefetch, thread_tools)
    start = time.time() - done_s
    model.train()
    # A checkpoint stores the draw state as it was right after the last micro-batch trained on, not the live one,
    # which --workers keeps ahead; so a resume, with any --workers, draws what this run would have drawn next.
    py_rng, dropout_rng = random.getstate(), batches.rng.getstate()
    with stream:
        while step < steps:
            for _ in range(args.accum):
                drawn, batch = next(stream)
                order, py_rng, dropout_rng = drawn.state
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32):
                    loss = model(**batch).loss / args.accum
                loss.backward()
                seen += len(drawn.idx)
                tokens += int(batch["attention_mask"].sum())
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            entry = {"step": step, "loss": round(loss.item() * args.accum, 4), "lr": sched.get_last_lr()[0],
                     "samples": seen, "elapsed_s": round(time.time() - start, 1)}
            if step % args.eval_every == 0 or step == steps:
                entry["dev_loss"] = round(dev_loss(), 4)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if step % 10 == 0 or "dev_loss" in entry:
                print(json.dumps(entry), flush=True)
            if args.snapshot_epochs and step % steps_per_epoch == 0 and step < steps:
                snap = os.path.join(args.out, f"epoch_{step // steps_per_epoch}")
                model.save_pretrained(snap)
                processor.save_pretrained(snap)  # evaluate.py loads the processor from the adapter folder
            if args.save_every and step % args.save_every == 0 and step < steps:
                save_checkpoint()
    elapsed = time.time() - start
    model.save_pretrained(os.path.join(args.out, "adapter"))
    processor.save_pretrained(os.path.join(args.out, "adapter"))
    if os.path.exists(ckpt):
        os.remove(ckpt)  # the adapter is saved; the checkpoint only served a restart
    run.update({"elapsed_s": round(elapsed, 1), "samples_seen": seen, "samples_per_s": round(seen / elapsed, 3),
                "tokens_seen": tokens, "tokens_per_s": round(tokens / elapsed, 1), "dev_loss_start": first,
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None})
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    print(json.dumps({k: run[k] for k in ("elapsed_s", "samples_per_s", "tokens_per_s", "peak_gpu_gb")}), flush=True)


if __name__ == "__main__":
    main()
