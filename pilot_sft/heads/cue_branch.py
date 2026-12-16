"""docs/archive/CONTEXT_PLAN.md section 4, iteration 3: an instructor-cue branch on a frozen path writer.

The default system (the 0.8B's features and B0's flow writer) stays frozen. The branch adds, after each chosen writer
block, a gated cross-attention from the writer's path tokens to the instructor line's tokens:

    x <- x + tanh(gate_i) * o_i(attention(q_i(norm_i(x)), k_i(cue), v_i(cue)))

with every gate starting at 0, so at the start the branch changes nothing. The line's tokens are the frozen 0.8B's
hidden states of the line's text alone (``Instructor: car ahead stopped.``), read at the writer's layers (12, 18, 24)
through their own LayerNorm, projection, layer embedding and position embedding. **A scene without a line skips the
branch, so its path is the default system's path, bit for bit**: the branch can change the driving only where the
instructor speaks.

``loss`` is the writer's flow-matching imitation loss with the branch; ``generate`` is the writer's deterministic
best guess (zero-noise start, Euler steps) with the branch. Only the flow writer (C) is supported.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import model as hm


class CueBranch(nn.Module):
    def __init__(self, cfg: hm.HeadConfig, blocks: Sequence[int], n_layers: int = 3, max_tokens: int = 64):
        super().__init__()
        w, d = cfg.width, cfg.d_in
        self.heads, self.blocks = cfg.heads, [int(b) for b in blocks]
        self.cue_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.cue_proj = nn.ModuleList(nn.Linear(d, w) for _ in range(n_layers))
        self.cue_layer = nn.Parameter(torch.zeros(n_layers, w))
        self.cue_pos = nn.Parameter(torch.randn(max_tokens, w) * 0.02)
        n = len(self.blocks)
        self.norm = nn.ModuleList(nn.LayerNorm(w, eps=1e-6) for _ in range(n))
        self.q = nn.ModuleList(nn.Linear(w, w) for _ in range(n))
        self.kv = nn.ModuleList(nn.Linear(w, 2 * w) for _ in range(n))
        self.o = nn.ModuleList(nn.Linear(w, w) for _ in range(n))
        self.gate = nn.Parameter(torch.zeros(n))

    def split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        return x.view(b, n, self.heads, d // self.heads).transpose(1, 2)

    def memory(self, cue_feats: torch.Tensor, cue_mask: torch.Tensor):
        """cue_feats [B, L, n, d], cue_mask [B, n] (True = a token) -> the per-branch-block (k, v), the attention
        mask and ``has`` [B] (rows with a line). Rows without a line attend to one dummy token and are zeroed."""
        b, L, n, _ = cue_feats.shape
        pos = self.cue_pos[torch.arange(n, device=cue_feats.device).clamp(max=self.cue_pos.shape[0] - 1)]
        mem = torch.cat([self.cue_proj[i](self.cue_norm[i](cue_feats[:, i].float())) + self.cue_layer[i] + pos
                         for i in range(L)], dim=1)
        has = cue_mask.any(dim=1)
        m = cue_mask.clone()
        m[~has, 0] = True  # a dummy key for rows without a line (their output is multiplied by 0)
        mask = m.repeat(1, L)[:, None, None, :]
        kvs = []
        for j in range(len(self.blocks)):
            k, v = self.kv[j](mem).chunk(2, dim=-1)
            kvs.append((self.split(k), self.split(v)))
        return kvs, mask, has

    def apply(self, j: int, x: torch.Tensor, cue) -> torch.Tensor:
        kvs, mask, has = cue
        b, n, d = x.shape
        q = self.split(self.q[j](self.norm[j](x)))
        a = F.scaled_dot_product_attention(q, kvs[j][0], kvs[j][1], attn_mask=mask)
        out = self.o[j](a.transpose(1, 2).reshape(b, n, d))
        return x + torch.tanh(self.gate[j]) * out * has[:, None, None].to(out.dtype)


def trunk_forward(trunk: hm.Trunk, x, kvs, mem_mask, cond, self_mask, branch: Optional[CueBranch], cue):
    """``hm.Trunk.forward`` with the branch after its chosen blocks (no branch or no cue: the trunk itself)."""
    at = {b: j for j, b in enumerate(branch.blocks)} if (branch is not None and cue is not None) else {}
    for i, (blk, kv) in enumerate(zip(trunk.blocks, kvs)):
        x = blk(x, kv, mem_mask, cond, self_mask)
        if i in at:
            x = branch.apply(at[i], x, cue)
    s, c = trunk.out_ada(cond)[:, None].chunk(2, dim=-1)
    return trunk.out_norm(x) * (1 + c) + s


def cont_forward(head: hm.Head, branch, z, kvs, mem_mask, ego, t, cue):
    b = z.shape[0]
    x = head.inp(z.reshape(b, hm.N_WP, 2)) + head.slot
    h = trunk_forward(head.trunk, x, kvs, mem_mask, head.trunk.condition(ego, t), None, branch, cue)
    return head.out(h).reshape(b, 1, hm.N_WP, 2)


def loss(head: hm.Head, branch, feats, mask, ego, xy, cue_feats=None, cue_mask=None) -> torch.Tensor:
    """The flow writer's imitation loss (``hm.Head.cont_loss``) with the branch reading the lines."""
    if head.cfg.kind != "flow":
        raise ValueError("the cue branch supports the flow writer only")
    kvs, mem_mask = head.trunk.memory(feats, mask)
    cue = branch.memory(cue_feats, cue_mask) if cue_feats is not None else None
    b, x1 = xy.shape[0], head.norm(xy)[:, None]
    t = head.flow_times(b, xy.device)
    z0 = torch.randn_like(x1) * head.cfg.flow_sigma
    tt = t[:, None, None, None]
    zt = (1 - tt) * z0 + tt * x1
    return F.mse_loss(cont_forward(head, branch, zt, kvs, mem_mask, ego, t, cue).float(), x1 - z0)


@torch.no_grad()
def generate(head: hm.Head, branch, feats, mask, ego, steps: int, cue_feats=None, cue_mask=None) -> torch.Tensor:
    """The deterministic best guess (``hm.Head.cont_generate`` with scale 0), [B, 8, 2] metres."""
    kvs, mem_mask = head.trunk.memory(feats, mask)
    cue = branch.memory(cue_feats, cue_mask) if cue_feats is not None else None
    b = ego.shape[0]
    z = torch.zeros(b, 1, hm.N_WP, 2, device=ego.device)
    for i in range(steps):
        t = torch.full((b,), i / steps, device=ego.device)
        z = z + cont_forward(head, branch, z, kvs, mem_mask, ego, t, cue).float() / steps
    return head.denorm(z)[:, 0]


def parse_blocks(spec: str, depth: int) -> List[int]:
    """"all", "6-11" or "3,7,11" -> block indices."""
    if spec == "all":
        return list(range(depth))
    if "-" in spec:
        a, b = (int(x) for x in spec.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in spec.split(",")]
