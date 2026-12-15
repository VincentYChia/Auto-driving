"""Path generators ("heads") on stored pilot features: one shared network body, four ways to make paths.

The body (``Trunk``) is the same for every option, so the comparison isolates the kind of generation. It reads
the stored layers through cross-attention (one LayerNorm and projection per stored layer, a layer embedding and
a token-position embedding), takes the ego state and the generation time through AdaLN-Zero, and runs
``depth`` blocks of self-attention, cross-attention and an MLP over a few query tokens. Only the query tokens'
input and output layers change between options:

- ``masked`` (A): 16 tokens, x and y of the 8 waypoints on a metric grid (``bin_m``). Training hides a random
  share and predicts it; generation starts fully hidden and commits the most confident tokens over ``steps``
  rounds, the goal (last waypoint) first. The "how continuous" ladder: distance-aware bin embeddings, soft
  labels (``soft_sigma``), an L1 loss on a local expectation readout (``l1_weight``, ``expect_window``), and a
  deterministic sub-bin offset (``offset``).
- ``ddim`` (B): 8 waypoint tokens, Gaussian diffusion on normalised (x, y) predicting the clean path, DDIM.
- ``flow`` (C): the same tokens, rectified flow from a narrow Gaussian start (``flow_sigma``), Euler steps.
- ``anchor`` (D): one token per anchor path (``anchors`` k-means paths), truncated diffusion from the noised
  anchors (DiffusionDrive), a score per anchor; generation ranks the refined anchors.
- ``regression`` (R): the control without generation: 8 query tokens, an L1 loss on the normalised
  waypoints, one path.

``generate(..., temperature=0)`` is every method's deterministic best guess; above 0 it is each method's one
sampling setting (docs/archive/HEADS_PLAN.md R7).

K paths per scene share one copy of the scene's features: their tokens sit side by side in one row with a
block-diagonal self-attention mask, so the memory is never repeated. Settings are [proposed] starting points.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

N_WP = 8
EGO_DIM = 19  # features.EGO_DIM
EGO_SCALE = [10.0, 3.0, 0.5] + [10.0, 2.0, 0.5] * 4 + [1.0] * 4  # speed, accel, yaw rate; poses; command


@dataclass
class HeadConfig:
    kind: str = "masked"  # masked (A) | ddim (B) | flow (C) | anchor (D) | regression (R)
    layers: List[int] = field(default_factory=lambda: [12, 18, 24])
    d_in: int = 1024
    width: int = 384
    depth: int = 12
    heads: int = 6
    mlp: int = 4
    max_tokens: int = 512
    # masked (A)
    bin_m: float = 0.1
    x_range: Tuple[float, float] = (-5.0, 90.0)
    y_range: Tuple[float, float] = (-45.0, 45.0)
    metric_embed: bool = True
    soft_sigma: float = 0.0  # in bins; 0 = hard labels
    l1_weight: float = 0.0
    expect_window: int = 3  # bins on each side of the committed bin for the expectation readout
    offset: bool = False
    # continuous (B, C, D)
    flow_sigma: float = 0.1
    anchors: int = 20
    anchor_trunc: float = 0.05  # DiffusionDrive: 50 of 1,000 noise steps
    steps: int = 4
    # R15's tuning settings (docs/archive/HEADS_PLAN.md); the defaults are the phase-1 configurations
    target: str = "x0"  # B: what the network predicts: x0 (the clean path), eps (the noise) or v
    schedule: str = "cosine"  # B: cosine, or linear (DDPM's beta from 1e-4 to 0.02 over 1,000 steps)
    time_sampling: str = "uniform"  # C's training times: uniform, beta (pi0) or logit-normal (SD3)

    def to_dict(self) -> Dict:
        return asdict(self)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1] (scaled to 0-1000), [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def fourier(x: torch.Tensor, n: int = 16, scale: float = 100.0) -> torch.Tensor:
    """Fourier features of metric values (metres), [...] -> [..., 2n + 1]: smooth in distance."""
    freqs = torch.exp(torch.linspace(0.0, math.log(scale), n, device=x.device)) * (2 * math.pi / scale)
    a = x[..., None].float() * freqs
    return torch.cat([x[..., None].float() / scale, torch.cos(a), torch.sin(a)], dim=-1)


class Block(nn.Module):
    """AdaLN-Zero self-attention and MLP (DiT), plus cross-attention to the stored features."""

    def __init__(self, width: int, heads: int, mlp: int):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.o1 = nn.Linear(width, width)
        self.nx = nn.LayerNorm(width, eps=1e-6)
        self.q2 = nn.Linear(width, width)
        self.kv2 = nn.Linear(width, 2 * width)
        self.o2 = nn.Linear(width, width)
        self.n3 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, mlp * width), nn.GELU(approximate="tanh"), nn.Linear(mlp * width, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        for m in (self.ada[1], self.o2):  # zero-init: each block starts as the identity
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        return x.view(b, n, self.heads, d // self.heads).transpose(1, 2)

    def memory_kv(self, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv2(mem).chunk(2, dim=-1)
        return self.split(k), self.split(v)

    def forward(self, x, kv, mem_mask, cond, self_mask):
        b, n, d = x.shape
        s1, c1, g1, s3, c3, g3 = self.ada(cond)[:, None].chunk(6, dim=-1)
        h = self.n1(x) * (1 + c1) + s1
        q, k, v = (self.split(t) for t in self.qkv(h).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self_mask)
        x = x + g1 * self.o1(a.transpose(1, 2).reshape(b, n, d))
        q = self.split(self.q2(self.nx(x)))
        a = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=mem_mask)
        x = x + self.o2(a.transpose(1, 2).reshape(b, n, d))
        h = self.n3(x) * (1 + c3) + s3
        return x + g3 * self.mlp(h)


class Trunk(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        w, L = cfg.width, len(cfg.layers)
        self.mem_norm = nn.ModuleList(nn.LayerNorm(cfg.d_in) for _ in range(L))
        self.mem_proj = nn.ModuleList(nn.Linear(cfg.d_in, w) for _ in range(L))
        self.mem_layer = nn.Parameter(torch.zeros(L, w))
        self.mem_pos = nn.Parameter(torch.randn(cfg.max_tokens, w) * 0.02)
        self.cond = nn.Sequential(nn.Linear(EGO_DIM + w, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(Block(w, cfg.heads, cfg.mlp) for _ in range(cfg.depth))
        self.out_norm = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 2 * w))
        nn.init.zeros_(self.out_ada[1].weight)
        nn.init.zeros_(self.out_ada[1].bias)
        self.register_buffer("ego_scale", torch.tensor(EGO_SCALE), persistent=False)
        self.width = w

    def memory(self, feats: torch.Tensor, mask: torch.Tensor):
        """feats [B, L, t, d] (bf16 or float), mask [B, t] -> per-block (k, v) and the attention mask."""
        b, L, t, _ = feats.shape
        # a row longer than any training row (1 navtest scene of 12,146 has 420 tokens, training at most 419)
        # takes the last position embedding for the extra tokens
        pos = self.mem_pos[torch.arange(t, device=feats.device).clamp(max=self.mem_pos.shape[0] - 1)]
        parts = [self.mem_proj[i](self.mem_norm[i](feats[:, i].float())) + self.mem_layer[i] + pos
                 for i in range(L)]
        mem = torch.cat(parts, dim=1)  # [B, L*t, w]
        mem_mask = mask.repeat(1, L)[:, None, None, :]  # [B, 1, 1, L*t], True = attend
        return [blk.memory_kv(mem) for blk in self.blocks], mem_mask

    def condition(self, ego: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.cond(torch.cat([ego / self.ego_scale, timestep_embedding(t, self.width)], dim=-1))

    def forward(self, x, kvs, mem_mask, cond, self_mask=None):
        for blk, kv in zip(self.blocks, kvs):
            x = blk(x, kv, mem_mask, cond, self_mask)
        s, c = self.out_ada(cond)[:, None].chunk(2, dim=-1)
        return self.out_norm(x) * (1 + c) + s


def block_mask(k: int, n: int, device) -> Optional[torch.Tensor]:
    """Self-attention mask for k paths of n tokens in one row: each path sees only its own tokens."""
    if k == 1:
        return None
    ids = torch.arange(k * n, device=device) // n
    return (ids[:, None] == ids[None, :])[None, None]


class Head(nn.Module):
    """One path generator: the trunk plus the option's token input and output layers."""

    def __init__(self, cfg: HeadConfig, stats: Dict[str, torch.Tensor]):
        super().__init__()
        self.cfg = cfg
        self.trunk = Trunk(cfg)
        w = cfg.width
        # normalisation of (x, y) per waypoint, from the training targets
        self.register_buffer("mean", stats["mean"].float().reshape(N_WP, 2))
        self.register_buffer("std", stats["std"].float().reshape(N_WP, 2).clamp_min(0.05))
        if cfg.kind == "masked":
            self.vx = int(round((cfg.x_range[1] - cfg.x_range[0]) / cfg.bin_m)) + 1
            self.vy = int(round((cfg.y_range[1] - cfg.y_range[0]) / cfg.bin_m)) + 1
            self.slot = nn.Parameter(torch.randn(2 * N_WP, w) * 0.02)
            self.mask_tok = nn.Parameter(torch.randn(w) * 0.02)
            if cfg.metric_embed:
                self.emb = nn.Sequential(nn.Linear(33, w), nn.SiLU(), nn.Linear(w, w))
            else:
                self.emb_x, self.emb_y = nn.Embedding(self.vx, w), nn.Embedding(self.vy, w)
            self.out_x, self.out_y = nn.Linear(w, self.vx), nn.Linear(w, self.vy)
            if cfg.offset:
                self.out_off = nn.Linear(w, 1)
        elif cfg.kind in ("ddim", "flow"):
            self.slot = nn.Parameter(torch.randn(N_WP, w) * 0.02)
            self.inp = nn.Linear(2, w)
            self.out = nn.Linear(w, 2)
        elif cfg.kind == "anchor":
            self.register_buffer("anchor_paths", stats["anchors"].float().reshape(cfg.anchors, 2 * N_WP))
            self.anchor_id = nn.Parameter(torch.randn(cfg.anchors, w) * 0.02)
            self.inp = nn.Sequential(nn.Linear(2 * N_WP, w), nn.SiLU(), nn.Linear(w, w))
            self.out = nn.Linear(w, 2 * N_WP)
            self.score = nn.Linear(w, 1)
        elif cfg.kind == "regression":  # R: the control without generation, one path from 8 query tokens
            self.slot = nn.Parameter(torch.randn(N_WP, w) * 0.02)
            self.out = nn.Linear(w, 2)
        else:
            raise ValueError(f"unknown head kind {cfg.kind}")

    # ---- shared helpers -------------------------------------------------------------------------------------
    def norm(self, xy):
        return (xy - self.mean) / self.std

    def denorm(self, z):
        return z * self.std + self.mean

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        """The signal share at noise level t in [0, 1]: the cosine schedule, or with ``schedule="linear"`` DDPM's
        betas from 1e-4 to 0.02 over 1,000 steps in continuous time: alpha_bar(1) = 4.3e-5 (DDPM's discrete product
        gives 4.0e-5)."""
        t = t.clamp(0, 1)
        if self.cfg.schedule == "linear":
            return torch.exp(-1000.0 * (1e-4 * t + (0.02 - 1e-4) * t ** 2 / 2))
        return torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    def ddim_x0(self, out: torch.Tensor, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """B's clean-path estimate from the network output ``out`` at the noisy ``z`` with signal share ``a``, by
        ``cfg.target`` (R15). The noise target's estimate is clipped to +-6 SD (normalised), as DDPM samplers clip
        theirs; DDIM then recomputes the noise from the clipped estimate."""
        if self.cfg.target == "x0":
            return out
        if self.cfg.target == "eps":
            return ((z - (1 - a).sqrt() * out) / a.sqrt().clamp_min(1e-3)).clamp(-6.0, 6.0)
        if self.cfg.target == "v":
            return a.sqrt() * z - (1 - a).sqrt() * out
        raise ValueError(f"unknown target {self.cfg.target}")

    def flow_times(self, b: int, dev) -> torch.Tensor:
        """C's training times (0 = noise, 1 = data): uniform; pi0's tau = 0.999 (1 - u), u ~ Beta(1.5, 1), weighted
        toward the noisy end; or SD3's logit-normal(0, 1)."""
        if self.cfg.time_sampling == "beta":
            u = torch.distributions.Beta(torch.tensor(1.5, device=dev), torch.tensor(1.0, device=dev)).sample((b,))
            return 0.999 * (1 - u)
        if self.cfg.time_sampling == "logit-normal":
            return torch.sigmoid(torch.randn(b, device=dev))
        if self.cfg.time_sampling != "uniform":
            raise ValueError(f"unknown time sampling {self.cfg.time_sampling}")
        return torch.rand(b, device=dev)

    # ---- masked (A) -------------------------------------------------------------------------------------------
    def bins(self, xy: torch.Tensor) -> torch.Tensor:
        """[B, 8, 2] metres -> [B, 16] token ids, x then y per waypoint, clipped to the grid."""
        c = self.cfg
        bx = ((xy[..., 0] - c.x_range[0]) / c.bin_m).round().clamp(0, self.vx - 1)
        by = ((xy[..., 1] - c.y_range[0]) / c.bin_m).round().clamp(0, self.vy - 1)
        return torch.stack([bx, by], dim=-1).reshape(xy.shape[0], 2 * N_WP).long()

    def centers(self, tok: torch.Tensor) -> torch.Tensor:
        """[..., 16] ids -> [..., 16] metres at the bin centres."""
        c = self.cfg
        lo = torch.tensor([c.x_range[0], c.y_range[0]] * N_WP, device=tok.device)
        return lo + tok.float() * c.bin_m

    def embed_tokens(self, tok, known):
        """tok [B, M] (M = k * 16), known [B, M] bool -> [B, M, w]."""
        m = tok.shape[1]
        slot = self.slot.repeat(m // (2 * N_WP), 1)
        if self.cfg.metric_embed:
            e = self.emb(fourier(self.centers(tok.reshape(-1, 2 * N_WP)).reshape(tok.shape)))
        else:
            is_x = (torch.arange(m, device=tok.device) % 2 == 0)[None].expand_as(tok)
            e = torch.where(is_x[..., None], self.emb_x(tok.clamp(max=self.vx - 1)), self.emb_y(tok.clamp(max=self.vy - 1)))
        e = torch.where(known[..., None], e, self.mask_tok.expand_as(e))
        return e + slot

    def logits(self, h):
        """h [B, M, w] -> x logits for even slots [B, M/2, vx], y logits for odd slots [B, M/2, vy]."""
        return self.out_x(h[:, 0::2]), self.out_y(h[:, 1::2])

    def soft_targets(self, tgt: torch.Tensor, v: int) -> torch.Tensor:
        idx = torch.arange(v, device=tgt.device, dtype=torch.float32)
        d = idx[None, None] - tgt[..., None].float()
        p = torch.exp(-0.5 * (d / self.cfg.soft_sigma) ** 2) * (d.abs() <= 3 * self.cfg.soft_sigma + 0.5)
        return p / p.sum(-1, keepdim=True)

    def local_expectation(self, logits: torch.Tensor, center: torch.Tensor, lo: float) -> torch.Tensor:
        """Expected value (metres) of the bins within ``expect_window`` of ``center`` [B, M] under softmax."""
        w = self.cfg.expect_window
        offs = torch.arange(-w, w + 1, device=logits.device)
        idx = (center[..., None] + offs).clamp(0, logits.shape[-1] - 1)
        p = torch.softmax(logits.float(), -1).gather(-1, idx)
        vals = lo + idx.float() * self.cfg.bin_m
        return (p * vals).sum(-1) / p.sum(-1).clamp_min(1e-9)

    def masked_loss(self, kvs, mem_mask, ego, xy):
        c, b = self.cfg, xy.shape[0]
        tok = self.bins(xy)
        r = torch.rand(b, device=xy.device).clamp_min(1.0 / (2 * N_WP))
        hidden = torch.rand(b, 2 * N_WP, device=xy.device) < r[:, None]
        hidden[torch.arange(b), torch.randint(0, 2 * N_WP, (b,), device=xy.device)] = True  # at least one
        h = self.trunk(self.embed_tokens(tok, ~hidden), kvs, mem_mask, self.trunk.condition(ego, r))
        lx, ly = self.logits(h)
        hx, hy = hidden[:, 0::2], hidden[:, 1::2]
        tx, ty = tok[:, 0::2], tok[:, 1::2]
        if c.soft_sigma > 0:
            ce_x = -(self.soft_targets(tx, self.vx) * F.log_softmax(lx.float(), -1)).sum(-1)
            ce_y = -(self.soft_targets(ty, self.vy) * F.log_softmax(ly.float(), -1)).sum(-1)
        else:
            ce_x = F.cross_entropy(lx.float().transpose(1, 2), tx, reduction="none")
            ce_y = F.cross_entropy(ly.float().transpose(1, 2), ty, reduction="none")
        n = hidden.sum().clamp_min(1)
        loss = ((ce_x * hx).sum() + (ce_y * hy).sum()) / n
        out = {"ce": loss.detach()}
        if c.l1_weight > 0:
            ex = self.local_expectation(lx, lx.argmax(-1), c.x_range[0])
            ey = self.local_expectation(ly, ly.argmax(-1), c.y_range[0])
            l1 = (((ex - xy[..., 0]).abs() * hx).sum() + ((ey - xy[..., 1]).abs() * hy).sum()) / n
            loss = loss + c.l1_weight * l1
            out["l1"] = l1.detach()
        if c.offset:  # sub-bin residual of the tokens the model can see, in bins (deterministic, outside RL)
            resid = (xy.reshape(b, 2 * N_WP) - self.centers(tok)) / c.bin_m
            pred = 0.5 * torch.tanh(self.out_off(h).squeeze(-1).float())
            known = ~hidden
            off = ((pred - resid).abs() * known).sum() / known.sum().clamp_min(1)
            loss = loss + off
            out["offset"] = off.detach()
        out["loss"] = loss
        return out

    @torch.no_grad()
    def masked_generate(self, kvs, mem_mask, ego, k: int, steps: int, temperature: float, generator=None,
                        trace: Optional[dict] = None):
        """K paths per scene: the goal (last waypoint's x and y) sampled first (greedy when temperature is 0),
        then the most confident hidden tokens, ``steps`` rounds in all. Returns metres [B, k, 8, 2] and the
        mean log-probability of the committed tokens [B, k]. With ``trace`` (RL), records the tokens and the step
        at which each was committed, which ``masked_logprob`` needs."""
        c, b, dev = self.cfg, ego.shape[0], ego.device
        m = 2 * N_WP
        tok = torch.zeros(b, k * m, dtype=torch.long, device=dev)
        known = torch.zeros(b, k * m, dtype=torch.bool, device=dev)
        step_of = torch.full((b, k * m), -1, dtype=torch.long, device=dev)
        value = torch.zeros(b, k * m, device=dev)
        logp = torch.zeros(b, k * m, device=dev)
        smask = block_mask(k, m, dev)
        slot = torch.arange(k * m, device=dev) % m
        goal = (slot >= m - 2)[None].expand(b, -1)
        schedule = [int(math.floor(m * math.cos(math.pi / 2 * (s + 1) / steps))) for s in range(steps)]
        schedule[-1] = 0
        for s in range(steps):
            t = torch.full((b,), (m - known[:, :m].sum(1)[0].item()) / m, device=dev)
            h = self.trunk(self.embed_tokens(tok, known), kvs, mem_mask, self.trunk.condition(ego, t), smask)
            lx, ly = self.logits(h)
            scores, picks, vals, lps = [], [], [], []
            for lg, lo in ((lx, c.x_range[0]), (ly, c.y_range[0])):
                lsm = F.log_softmax(lg.double(), -1)  # fp64 Gumbel sampling
                if temperature > 0:
                    g = -torch.log(-torch.log(torch.rand(lsm.shape, dtype=torch.float64, device=dev,
                                                         generator=generator).clamp(1e-20, 1 - 1e-12)))
                    pick = (lsm / temperature + g).argmax(-1)
                else:
                    pick = lsm.argmax(-1)
                lp = lsm.gather(-1, pick[..., None]).squeeze(-1)
                v = (self.local_expectation(lg, pick, lo) if c.l1_weight > 0 else lo + pick.float() * c.bin_m)
                picks.append(pick), lps.append(lp.float()), vals.append(v)
                scores.append(lsm.max(-1).values.float())
            def merge(a, bb):
                out = torch.empty(b, k * m, dtype=a.dtype, device=dev)
                out[:, 0::2], out[:, 1::2] = a, bb
                return out
            pick, lp, val, conf = merge(*picks), merge(*lps), merge(*vals), merge(*scores)
            if s == 0:  # the goal first, sampled; then confidence order
                conf = torch.where(goal, torch.full_like(conf, 1e9), conf)
            conf = torch.where(known, torch.full_like(conf, -1e9), conf)
            n_commit = (m - schedule[s]) - int(known[0, :m].sum().item())
            per_path = conf.view(b, k, m)
            top = per_path.topk(max(n_commit, 0), dim=-1).indices if n_commit > 0 else None
            if top is not None:
                new = torch.zeros(b, k, m, dtype=torch.bool, device=dev).scatter_(-1, top, True).view(b, k * m)
                new &= ~known
                tok = torch.where(new, pick, tok)
                value = torch.where(new, val, value)
                logp = torch.where(new, lp, logp)
                step_of = torch.where(new, torch.full_like(step_of, s), step_of)
                known |= new
        if c.offset:  # one pass with every token known: the deterministic sub-bin offsets
            t = torch.zeros(b, device=dev)
            h = self.trunk(self.embed_tokens(tok, known), kvs, mem_mask, self.trunk.condition(ego, t), smask)
            value = value + c.bin_m * 0.5 * torch.tanh(self.out_off(h).squeeze(-1).float())
        xy = value.view(b, k, N_WP, 2)
        if trace is not None:
            trace.update(kind="masked", tok=tok, step_of=step_of, steps=steps, temperature=temperature, k=k)
        return xy, logp.view(b, k, m).mean(-1)

    def masked_logprob(self, kvs, mem_mask, ego, trace: dict, ref=None):
        """The exact log-probability [B, k] of the paths ``masked_generate`` sampled, with gradients: for each step,
        the tokens committed at that step under softmax(logits / temperature), given the tokens committed before
        it. The commit order itself is deterministic given those tokens, so this is the paths' full probability.
        With ``ref`` = (reference head, its kvs, its mask), also the exact KL to it along the path [B, k]: the full
        categorical KL of each committed position's distribution at its commit step (R12)."""
        tok, step_of, steps, tau, k = (trace[x] for x in ("tok", "step_of", "steps", "temperature", "k"))
        b, dev, m = tok.shape[0], tok.device, 2 * N_WP
        smask = block_mask(k, m, dev)
        total, kl = torch.zeros(b, k, device=dev), torch.zeros(b, k, device=dev)
        for s in range(steps):
            known = (step_of >= 0) & (step_of < s)
            t = torch.full((b,), (m - known[:, :m].sum(1)[0].item()) / m, device=dev)
            h = self.trunk(self.embed_tokens(tok, known), kvs, mem_mask, self.trunk.condition(ego, t), smask)
            lx, ly = self.logits(h)
            lsx, lsy = F.log_softmax(lx.float() / tau, -1), F.log_softmax(ly.float() / tau, -1)
            lp = torch.empty(b, k * m, device=dev)
            lp[:, 0::2] = lsx.gather(-1, tok[:, 0::2, None]).squeeze(-1)
            lp[:, 1::2] = lsy.gather(-1, tok[:, 1::2, None]).squeeze(-1)
            now = step_of == s
            total = total + (lp * now).view(b, k, m).sum(-1)
            if ref is not None:
                rh, rkvs, rmask = ref
                with torch.no_grad():
                    hr = rh.trunk(rh.embed_tokens(tok, known), rkvs, rmask, rh.trunk.condition(ego, t), smask)
                    rx, ry = rh.logits(hr)
                    rsx, rsy = F.log_softmax(rx.float() / tau, -1), F.log_softmax(ry.float() / tau, -1)
                kpos = torch.empty(b, k * m, device=dev)
                kpos[:, 0::2] = (lsx.exp() * (lsx - rsx)).sum(-1)
                kpos[:, 1::2] = (lsy.exp() * (lsy - rsy)).sum(-1)
                kl = kl + (kpos * now).view(b, k, m).sum(-1)
        return total, kl

    # ---- continuous (B, C) ------------------------------------------------------------------------------------
    def cont_forward(self, z, kvs, mem_mask, ego, t, k=1):
        b = z.shape[0]
        x = self.inp(z.reshape(b, k * N_WP, 2)) + self.slot.repeat(k, 1)
        h = self.trunk(x, kvs, mem_mask, self.trunk.condition(ego, t), block_mask(k, N_WP, z.device))
        return self.out(h).reshape(b, k, N_WP, 2)

    def cont_loss(self, kvs, mem_mask, ego, xy):
        b, x1 = xy.shape[0], self.norm(xy)[:, None]
        if self.cfg.kind == "ddim":
            t = torch.rand(b, device=xy.device)
            a = self.alpha_bar(t)[:, None, None, None]
            noise = torch.randn_like(x1)
            zt = a.sqrt() * x1 + (1 - a).sqrt() * noise
            target = {"x0": x1, "eps": noise, "v": a.sqrt() * noise - (1 - a).sqrt() * x1}[self.cfg.target]
            loss = F.mse_loss(self.cont_forward(zt, kvs, mem_mask, ego, t).float(), target)
        else:
            t = self.flow_times(b, xy.device)
            z0 = torch.randn_like(x1) * self.cfg.flow_sigma
            tt = t[:, None, None, None]
            zt = (1 - tt) * z0 + tt * x1
            loss = F.mse_loss(self.cont_forward(zt, kvs, mem_mask, ego, t).float(), x1 - z0)
        return {"loss": loss, "mse": loss.detach()}

    @torch.no_grad()
    def cont_generate(self, kvs, mem_mask, ego, k: int, steps: int, scale: float = 1.0, generator=None):
        """B and C from a start of scale x their training noise: 0 is the zero-noise start, the deterministic
        best guess; the sampler itself is deterministic (DDIM with eta 0, Euler steps)."""
        b, dev = ego.shape[0], ego.device
        shape = (b, k, N_WP, 2)
        if self.cfg.kind == "ddim":  # deterministic DDIM (eta 0), predicting the clean path
            z = torch.randn(shape, device=dev, generator=generator) * scale
            ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
            for i in range(steps):
                t, tn = ts[i], ts[i + 1]
                a, an = self.alpha_bar(t), self.alpha_bar(tn)
                x0 = self.ddim_x0(self.cont_forward(z, kvs, mem_mask, ego, t.expand(b), k).float(), z, a)
                eps = (z - a.sqrt() * x0) / (1 - a).sqrt().clamp_min(1e-6)
                z = an.sqrt() * x0 + (1 - an).sqrt() * eps
            out = z
        else:  # Euler steps along the learned velocity
            z = torch.randn(shape, device=dev, generator=generator) * self.cfg.flow_sigma * scale
            for i in range(steps):
                t = torch.full((b,), i / steps, device=dev)
                z = z + self.cont_forward(z, kvs, mem_mask, ego, t, k).float() / steps
            out = z
        return self.denorm(out), torch.zeros(b, k, device=dev)

    # ---- anchored (D) -----------------------------------------------------------------------------------------
    def anchor_forward(self, z, kvs, mem_mask, ego, t):
        """z [B, A, 16] noised anchors (normalised) -> clean paths [B, A, 16] and scores [B, A]."""
        x = self.inp(z) + self.anchor_id
        h = self.trunk(x, kvs, mem_mask, self.trunk.condition(ego, t))
        return self.out(h), self.score(h).squeeze(-1)

    def anchor_loss(self, kvs, mem_mask, ego, xy):
        b = xy.shape[0]
        x1 = self.norm(xy).reshape(b, 2 * N_WP)
        anchors = self.anchor_paths[None].expand(b, -1, -1)
        t = torch.rand(b, device=xy.device) * self.cfg.anchor_trunc
        a = self.alpha_bar(t)[:, None, None]
        zt = a.sqrt() * anchors + (1 - a).sqrt() * torch.randn_like(anchors)
        pred, score = self.anchor_forward(zt, kvs, mem_mask, ego, t)
        best = ((anchors - x1[:, None]) ** 2).sum(-1).argmin(-1)
        cls = F.cross_entropy(score.float(), best)
        reg = F.l1_loss(pred.float()[torch.arange(b), best], x1)
        return {"loss": cls + reg, "cls": cls.detach(), "reg": reg.detach()}

    @torch.no_grad()
    def anchor_generate(self, kvs, mem_mask, ego, k: int, steps: int, scale: float = 1.0, generator=None):
        """The top-k refined anchors by score. The anchors start with scale x their training noise: 0 starts
        from the clean anchors, the deterministic best guess. More paths than anchors come from further noise
        draws."""
        a = self.cfg.anchors
        if k > a:
            parts = [self.anchor_generate(kvs, mem_mask, ego, min(a, k - i), steps, scale, generator)
                     for i in range(0, k, a)]
            return torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 1)
        b, dev = ego.shape[0], ego.device
        anchors = self.anchor_paths[None].expand(b, -1, -1)
        ts = torch.linspace(self.cfg.anchor_trunc, 0.0, steps + 1, device=dev)
        a0 = self.alpha_bar(ts[0])
        noise = torch.randn(anchors.shape, device=dev, generator=generator) * scale
        z = a0.sqrt() * anchors + (1 - a0).sqrt() * noise
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            x0, score = self.anchor_forward(z, kvs, mem_mask, ego, t.expand(b))
            x0 = x0.float()
            a, an = self.alpha_bar(t), self.alpha_bar(tn)
            eps = (z - a.sqrt() * x0) / (1 - a).sqrt().clamp_min(1e-6)
            z = an.sqrt() * x0 + (1 - an).sqrt() * eps
        order = score.float().argsort(-1, descending=True)[:, :k]
        paths = z.gather(1, order[..., None].expand(-1, -1, 2 * N_WP)).reshape(b, k, N_WP, 2)
        return self.denorm(paths), torch.log_softmax(score.float(), -1).gather(1, order)

    # ---- RL for the anchored method (D) ----------------------------------------------------------------------
    def _anchor_step(self, z, x0, t, tn, floor: float = 0.01):
        """One stochastic refinement step (DDIM with eta 1) from noise level t to tn. The noise SD is floored at
        ``floor`` (normalised units) when sampling and in the log-density alike, so the density stays finite
        near t = 0."""
        a, an = self.alpha_bar(t), self.alpha_bar(tn)
        eps = (z - a.sqrt() * x0) / (1 - a).sqrt().clamp_min(1e-6)
        sig = (((1 - an) / (1 - a)).clamp_min(0) * (1 - a / an).clamp_min(0)).sqrt().clamp_min(floor)
        mu = an.sqrt() * x0 + (1 - an - sig ** 2).clamp_min(0).sqrt() * eps
        return mu, sig

    @torch.no_grad()
    def anchor_rl_sample(self, kvs, mem_mask, ego, g: int, steps: int, scale: float, generator=None):
        """G candidates per scene for RL. Every anchor starts at ``scale`` x its training noise and is refined by
        stochastic steps; then one anchor is drawn from softmax(score) of the last step. Returns metres
        [B, G, 8, 2] and the trace ``anchor_logprob`` needs."""
        b, dev = ego.shape[0], ego.device
        anchors = self.anchor_paths[None].expand(b, -1, -1)
        ts = torch.linspace(self.cfg.anchor_trunc, 0.0, steps + 1, device=dev)
        rows = torch.arange(b, device=dev)
        zs, picks, paths = [], [], []
        for _ in range(g):
            a0 = self.alpha_bar(ts[0])
            z = a0.sqrt() * anchors + (1 - a0).sqrt() * scale * torch.randn(anchors.shape, device=dev, generator=generator)
            seq = [z]
            for i in range(steps):
                x0, score = self.anchor_forward(z, kvs, mem_mask, ego, ts[i].expand(b))
                mu, sig = self._anchor_step(z, x0.float(), ts[i], ts[i + 1])
                z = mu + sig * torch.randn(z.shape, device=dev, generator=generator)
                seq.append(z)
            a = torch.multinomial(torch.softmax(score.float(), -1), 1, generator=generator).squeeze(-1)
            zs.append(torch.stack(seq))
            picks.append(a)
            paths.append(z[rows, a])
        xy = self.denorm(torch.stack(paths, 1).reshape(b, g, N_WP, 2))
        return xy, {"kind": "anchor", "z": torch.stack(zs), "pick": torch.stack(picks), "steps": steps, "k": g}

    def anchor_logprob(self, kvs, mem_mask, ego, trace: dict, ref=None, lp_floor: float = 0.0):
        """Log-probability [B, G] of each candidate, with gradients: the drawn anchor under softmax(score), plus the
        Gaussian log-density of that anchor's refinement steps (docs/archive/HEADS_PLAN.md phase 4). With ``ref``, also the
        exact KL to the reference along the path: the anchor-choice categorical KL plus each step's Gaussian KL,
        ||mu - mu_ref||^2 / (2 sigma^2) (R12). ``lp_floor`` > 0 (R13) uses max(sigma, lp_floor) inside the
        log-density and KL of each step; sampling is unchanged, so this scales down the steps with small sigma."""
        z, pick, steps = trace["z"], trace["pick"], trace["steps"]  # z [G, steps+1, B, A, 16], pick [G, B]
        g, b, dev = z.shape[0], z.shape[2], z.device
        ts = torch.linspace(self.cfg.anchor_trunc, 0.0, steps + 1, device=dev)
        rows = torch.arange(b, device=dev)
        total, kls = [], []
        for gi in range(g):
            a, lp, kl = pick[gi], torch.zeros(b, device=dev), torch.zeros(b, device=dev)
            for i in range(steps):
                x0, score = self.anchor_forward(z[gi, i], kvs, mem_mask, ego, ts[i].expand(b))
                mu, sig = self._anchor_step(z[gi, i], x0.float(), ts[i], ts[i + 1])
                if lp_floor > 0:
                    sig = sig.clamp_min(lp_floor)
                d = (z[gi, i + 1][rows, a] - mu[rows, a]) / sig
                lp = lp + (-0.5 * d ** 2 - torch.log(sig) - 0.5 * math.log(2 * math.pi)).sum(-1)
                if ref is not None:
                    rh, rkvs, rmask = ref
                    with torch.no_grad():
                        x0r, score_r = rh.anchor_forward(z[gi, i], rkvs, rmask, ego, ts[i].expand(b))
                        mur, _ = rh._anchor_step(z[gi, i], x0r.float(), ts[i], ts[i + 1])
                    kl = kl + ((mu[rows, a] - mur[rows, a]) ** 2).sum(-1) / (2 * sig ** 2)
                if i == steps - 1:
                    ls = F.log_softmax(score.float(), -1)
                    lp = lp + ls[rows, a]
                    if ref is not None:
                        kl = kl + (ls.exp() * (ls - F.log_softmax(score_r.float(), -1))).sum(-1)
            total.append(lp)
            kls.append(kl)
        return torch.stack(total, 1), torch.stack(kls, 1)

    # ---- RL for the continuous methods (B, C) ---------------------------------------------------------------
    FLOW_GRPO_A = 0.7  # Flow-GRPO's noise level a (its code default, paper section 5.3)

    def _flow_sde_step(self, z, v, tau, dtau):
        """One step of Flow-GRPO's SDE in our time (tau: 0 = noise, 1 = data; Flow-GRPO's t = 1 - tau).

        Our start noise has SD c = ``flow_sigma``, so the score is -(z - tau v) / (c^2 (1 - tau)), and
        sigma_t = a c sqrt(t / (1 - t)) keeps Flow-GRPO's SDE scale-equivariant. That gives
        mean = z + v dtau - a^2 / (2 tau_m) (z - tau v) dtau and SD = a c sqrt((1 - tau_m) / tau_m) sqrt(dtau),
        with tau_m = tau + dtau / 2: Flow-GRPO's sigma is infinite at the noise end, which its code also avoids."""
        a, c = self.FLOW_GRPO_A, self.cfg.flow_sigma
        tm = tau + dtau / 2
        mu = z + v * dtau - (a ** 2) / (2 * tm) * (z - tau * v) * dtau
        sd = a * c * math.sqrt((1 - tm) / tm) * math.sqrt(dtau)
        return mu, torch.tensor(sd, device=z.device)

    @torch.no_grad()
    def cont_rl_sample(self, kvs, mem_mask, ego, g: int, steps: int, scale: float, generator=None):
        """G candidates per scene for RL. B: stochastic DDIM (eta 1, noise SD floored at 0.01 as for D) from a start
        of ``scale`` x unit noise. C: Flow-GRPO's SDE (``_flow_sde_step``) from ``scale`` x its training noise.
        Returns metres [B, G, 8, 2] and the trace ``cont_logprob`` needs."""
        b, dev = ego.shape[0], ego.device
        shape = (b, g, N_WP, 2)
        if self.cfg.kind == "ddim":
            z = torch.randn(shape, device=dev, generator=generator) * scale
            ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
            seq = [z]
            for i in range(steps):
                x0 = self.ddim_x0(self.cont_forward(z, kvs, mem_mask, ego, ts[i].expand(b), g).float(), z,
                                  self.alpha_bar(ts[i]))
                mu, sig = self._anchor_step(z, x0, ts[i], ts[i + 1])
                z = mu + sig * torch.randn(shape, device=dev, generator=generator)
                seq.append(z)
        else:
            z = torch.randn(shape, device=dev, generator=generator) * self.cfg.flow_sigma * scale
            seq = [z]
            for i in range(steps):
                tau = i / steps
                v = self.cont_forward(z, kvs, mem_mask, ego, torch.full((b,), tau, device=dev), g).float()
                mu, sd = self._flow_sde_step(z, v, tau, 1.0 / steps)
                z = mu + sd * torch.randn(shape, device=dev, generator=generator)
                seq.append(z)
        return self.denorm(z), {"kind": self.cfg.kind, "z": torch.stack(seq), "steps": steps, "k": g}

    def _cont_mean(self, head, z, kvs, mem_mask, ego, kind, i, steps, ts, g):
        b, dev = z.shape[0], z.device
        if kind == "ddim":
            x0 = head.ddim_x0(head.cont_forward(z, kvs, mem_mask, ego, ts[i].expand(b), g).float(), z,
                              head.alpha_bar(ts[i]))
            return head._anchor_step(z, x0, ts[i], ts[i + 1])
        tau = i / steps
        v = head.cont_forward(z, kvs, mem_mask, ego, torch.full((b,), tau, device=dev), g).float()
        return head._flow_sde_step(z, v, tau, 1.0 / steps)

    def cont_logprob(self, kvs, mem_mask, ego, trace: dict, ref=None, lp_floor: float = 0.0):
        """Log-probability [B, G] of B's or C's sampled candidates, with gradients: the Gaussian log-density of every
        stochastic step (the start noise does not depend on the network). With ``ref``, also each step's exact
        Gaussian KL to the reference, ||mu - mu_ref||^2 / (2 sd^2) (R12). ``lp_floor`` > 0 (R13) uses
        max(sd, lp_floor) inside the log-density and KL; sampling is unchanged."""
        z, steps, g, kind = trace["z"], trace["steps"], trace["k"], trace["kind"]  # z [steps+1, B, G, 8, 2]
        b, dev = z.shape[1], z.device
        ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        lp, kl = torch.zeros(b, g, device=dev), torch.zeros(b, g, device=dev)
        for i in range(steps):
            mu, sd = self._cont_mean(self, z[i], kvs, mem_mask, ego, kind, i, steps, ts, g)
            if lp_floor > 0:
                sd = sd.clamp_min(lp_floor)
            d = (z[i + 1] - mu) / sd
            lp = lp + (-0.5 * d ** 2 - torch.log(sd) - 0.5 * math.log(2 * math.pi)).sum((-1, -2))
            if ref is not None:
                rh, rkvs, rmask = ref
                with torch.no_grad():
                    mur, _ = self._cont_mean(rh, z[i], rkvs, rmask, ego, kind, i, steps, ts, g)
                kl = kl + ((mu - mur) ** 2).sum((-1, -2)) / (2 * sd ** 2)
        return lp, kl

    # ---- RL entry points ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def rl_sample(self, feats, mask, ego, g: int, steps: int, scale: float, generator=None):
        """G candidate paths per scene from the method's stochastic policy, [B, G, 8, 2] metres, and a trace."""
        kvs, mem_mask = self.trunk.memory(feats, mask)
        if self.cfg.kind == "masked":
            trace: dict = {}
            xy, _ = self.masked_generate(kvs, mem_mask, ego, g, steps, scale, generator, trace=trace)
            return xy, trace
        if self.cfg.kind == "anchor":
            return self.anchor_rl_sample(kvs, mem_mask, ego, g, steps, scale, generator)
        if self.cfg.kind in ("ddim", "flow"):
            return self.cont_rl_sample(kvs, mem_mask, ego, g, steps, scale, generator)
        raise NotImplementedError(f"no RL policy for '{self.cfg.kind}': R has no stochastic policy (docs/archive/HEADS_PLAN.md R11)")

    def rl_logprob(self, feats, mask, ego, trace: dict, ref: Optional["Head"] = None, lp_floor: float = 0.0):
        """The exact log-probability [B, G] of the candidates ``rl_sample`` drew, with gradients. With a reference
        head ``ref`` (the frozen starting policy), returns (log-probability, exact KL to ``ref`` along each path).
        ``lp_floor`` > 0 floors the SD of every Gaussian step inside the log-density and KL (R13; D, B and C; A has
        no Gaussian steps)."""
        kvs, mem_mask = self.trunk.memory(feats, mask)
        r = None
        if ref is not None:
            with torch.no_grad():
                r = (ref, *ref.trunk.memory(feats, mask))
        if trace["kind"] == "masked":
            lp, kl = self.masked_logprob(kvs, mem_mask, ego, trace, r)
        elif trace["kind"] == "anchor":
            lp, kl = self.anchor_logprob(kvs, mem_mask, ego, trace, r, lp_floor)
        elif trace["kind"] in ("ddim", "flow"):
            lp, kl = self.cont_logprob(kvs, mem_mask, ego, trace, r, lp_floor)
        else:
            raise NotImplementedError(trace["kind"])
        return (lp, kl) if ref is not None else lp

    # ---- regression (R) ---------------------------------------------------------------------------------------
    def regression_forward(self, kvs, mem_mask, ego):
        b = ego.shape[0]
        x = self.slot[None].expand(b, -1, -1)
        h = self.trunk(x, kvs, mem_mask, self.trunk.condition(ego, torch.zeros(b, device=ego.device)))
        return self.out(h).float()  # normalised (x, y) per waypoint, [B, 8, 2]

    def regression_loss(self, kvs, mem_mask, ego, xy):
        loss = F.l1_loss(self.regression_forward(kvs, mem_mask, ego), self.norm(xy))
        return {"loss": loss, "l1": loss.detach()}

    # ---- entry points -----------------------------------------------------------------------------------------
    def loss(self, feats, mask, ego, xy):
        kvs, mem_mask = self.trunk.memory(feats, mask)
        if self.cfg.kind == "masked":
            return self.masked_loss(kvs, mem_mask, ego, xy)
        if self.cfg.kind == "anchor":
            return self.anchor_loss(kvs, mem_mask, ego, xy)
        if self.cfg.kind == "regression":
            return self.regression_loss(kvs, mem_mask, ego, xy)
        return self.cont_loss(kvs, mem_mask, ego, xy)

    @torch.no_grad()
    def generate(self, feats, mask, ego, k: int = 1, steps: Optional[int] = None, temperature: float = 1.0,
                 generator=None):
        """[B, k, 8, 2] metres and a per-path score (higher = the generator prefers it).

        ``temperature`` is each method's one sampling setting (docs/archive/HEADS_PLAN.md R7): A's sampling temperature,
        B and C's start-noise multiplier, D's starting-noise multiplier on the anchors. **0 gives every method's
        deterministic best guess**: A's most confident tokens, B and C from the zero-noise start, D from the
        clean anchors. R always gives its one path (repeated k times)."""
        steps = steps or self.cfg.steps
        kvs, mem_mask = self.trunk.memory(feats, mask)
        if self.cfg.kind == "masked":
            return self.masked_generate(kvs, mem_mask, ego, k, steps, temperature, generator)
        if self.cfg.kind == "anchor":
            return self.anchor_generate(kvs, mem_mask, ego, k, steps, temperature, generator)
        if self.cfg.kind == "regression":
            one = self.denorm(self.regression_forward(kvs, mem_mask, ego))
            return one[:, None].expand(-1, k, -1, -1), torch.zeros(ego.shape[0], k, device=ego.device)
        return self.cont_generate(kvs, mem_mask, ego, k, steps, temperature, generator)


def kmeans_anchors(paths: torch.Tensor, n: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
    """n k-means centres of [N, 16] normalised paths (k-means++ start)."""
    g = torch.Generator().manual_seed(seed)
    x = paths.float()
    centres = [x[torch.randint(0, len(x), (1,), generator=g)].squeeze(0)]
    for _ in range(1, n):
        d = torch.cdist(x, torch.stack(centres)).min(1).values ** 2
        centres.append(x[torch.multinomial(d / d.sum(), 1, generator=g)].squeeze(0))
    c = torch.stack(centres)
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(1)
        for j in range(n):
            sel = x[assign == j]
            if len(sel):
                c[j] = sel.mean(0)
    return c
