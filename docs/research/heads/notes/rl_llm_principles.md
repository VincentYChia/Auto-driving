# RL/LLM training principles for (a) whole-model RL of a 0.8B VLM + flow head and (b) cutting rare collisions (state as of 2026-12-02)

**Evidence tags**
- **V**: read in the primary source this session (arXiv HTML full text or the official blog), with tables extracted.
- **R**: abstract, search snippet or third-party summary only.
- **D**: derived by me, with the arithmetic or reasoning shown.
- **"Existing note"** means `Auto-driving/docs/research/heads/notes/rl_for_diffusion_heads.md`. Its numbers were verified there and are not re-fetched or repeated here.

Most LLM evidence below comes from binary-reward math RL over long token sequences. Whether it transfers to our 2-step continuous flow head is **D** unless a line says otherwise. "Head-only RL" means RL updates only the 41M flow head with the VLM frozen. "Whole-model RL" means RL also updates the 0.8B VLM, through LoRA or by unfreezing part of it.

## Takeaway for our case

1. **Diagnose before re-weighting the collision term (D).** With group-centred advantages (Dr. GRPO, G = 8), a fixed penalty c on colliding plans changes the gradient only in *mixed* groups, where m of 8 plans collide with 0 < m < 8. In those groups it adds −c(1 − m/8) to the colliding plans' advantages and +c·m/8 to the others. In groups where every plan collides, or none does, it is a constant shift, and centring removes it. If our training scenes rarely collide (95.9 train PDMS vs 88.6 held-out), the 1.8% held-out collisions are a generalization problem that no reward weight can see, fixed or Lagrangian. Measure three things first:
   - the deterministic-plan collision rate on the RL scenes;
   - the share of groups that are mixed;
   - on held-out colliding scenes, whether best-of-8 contains a safe plan.
2. **Make rare collisions visible.** The chance that a group is mixed is 1 − p^G − (1−p)^G, where p is the per-sample collision probability. At p = 0.02 that is 15% for G = 8 and 28% for G = 16 (D). Over-sample collision-prone scenes and drop zero-variance groups (groups where all G samples score the same):
   - RIPT-VLA's dynamic sampling: +3.3 average success (V).
   - Keeping only prompts with pass rate in 0.3–0.7: +2.2 to +3.8 average, in under 50% of the steps (V).
   - Curious-VLA's ADAS filter keeps scenes with p^G + (1−p)^G < ε. Its "Human Difficulty" sampler collapsed to 35.2 PDMS (the paper says random and full-trainset sampling collapsed similarly), while ADAS reached 90.3 (V).
   - CeSoR over-samples risky conditions with importance weights clipped to [1/5, 5] and cut the CVaR cost of a driving task by 28% (V).
3. **Give all-collide groups a direction.**
   - SpanVLA's virtual reference sets μ̃ = (Σr + 1)/(G + 1), so a group whose rewards are all 0 gets A = −1/(G+1) (V). On its reasoning benchmark: std-GRPO 61.5 → mean-only 68.4 → plus virtual reference 69.6 PDMS (V).
   - ELF-VLA adds one guided, corrected sample to failing groups (V). Its total-failure rate fell from 2.73% to 1.08%, NAVSIM PDMS rose from 89.0 to 91.0, and NC from 98.5 to 98.9.
   - For us (D): add the logged expert path, or a safe plan found by search, as a ninth group member in all-collide scenes. Shape its ratio as ELF-VLA does, x/(x+0.1).
4. **For a collision budget, use a Lagrange multiplier, not a fixed weight.** Apply it to the sampled-plan collision rate Ĉ.
   - Safe RLHF's update (V): ln λ ← ln λ + α·λ·(Ĉ − d), with λ₀ = 0.5–1, α = 0.01–0.04, a moving-average cost estimate, and the loss divided by (1 + λ).
   - In Safe RLHF, each fixed weight ν ∈ {0.01 … 100} over-optimized one objective at the expense of the other (V).
   - SafeVLA sets the threshold d to 20% of the baseline's converged cost. It cut cost by 83.6% while raising success by 3.85%, and its dynamic multiplier beat every fixed penalty that met the same cost (V).
   - Add a proportional term if λ oscillates (PID Lagrangian, V).
5. **Asymmetric weighting is a cheap knob.**
   - W-REINFORCE scales positives by 0.1. It kept pass@k (AIME25 pass@256: 56.7 vs GRPO 50.0) at equal pass@1, but only in LLM math (V).
   - The NAVSIM precedent is DiffusionDriveV2: collisions get A = −1 and every other advantage is clamped to max(0, A) (existing note).
   - Positive-only variants collapse: entropy collapses in RAFT++ (V), and reward collapses in DiffusionNFT without its negative branch (V).
6. **Adapter for whole-model RL.**
   - Put LoRA on all LM linear layers, including the MLP; attention-only LoRA is clearly worse (V).
   - Use rank 16–32, not 1. In a 1.5B RLVR (RL with verifiable rewards) benchmark: r1 40.5, r16 43.9, full fine-tuning 44.9, DoRA 46.6, while PiSSA collapsed to 0.2 (V). This conflicts with Thinking Machines (TML) finding that rank 1 matches full fine-tuning at 8B with tuned learning rates (V).
   - Keep the vision tower frozen, as AutoVLA does (existing note).
7. **Learning rates.**
   - LoRA LR ≈ 10× the full fine-tuning LR. The fitted factor is 9.8, about 15× for runs under 100 steps, and it depends only weakly on rank (V).
   - Driving-VLM LoRA RL used 3e-5 (AutoVLA at r = 8; SpanVLA) (V).
   - VLA RL runs that are full fine-tuning (SimpleVLA-RL) or do not say whether they use LoRA (Poutine, ELF-VLA, AdaThinkDrive, NoRD) used 1e-6 to 5e-6 (V).
   - Give the adapter and the action head separate LR groups, as RIPT-VLA does: 1e-4 for LoRA, 1e-5 for the head (V).
8. **Start conservative and watch drift.**
   - In πRL, VLM LoRA (r = 32) only matched the frozen-VLM run at LR 1e-6 with 2 updates per epoch, and never beat it on LIBERO. The authors say that tuning the VLM "requires a more conservative optimization configuration" (V).
   - Many recent recipes drop the KL term (DAPO, SimpleVLA-RL, NoRD, RL's Razor), while AutoVLA and Poutine kept β = 0.04 (V).
   - Keep the BC / flow-matching term on the ground-truth path flowing through the LoRA as the anchor. Log the forward KL of action distributions on held-out scenes, since forgetting tracks KL (R² 0.71–0.96, V).
9. **Exploration comes from the SDE noise, not from tokens.**
   - Our VLM samples nothing, so token-entropy fixes (clip-higher 0.28, Clip-Cov / KL-Cov) do not map one-to-one (D). If each batch gets a single update (π = π_old), the PPO clip is inactive anyway (D).
   - Keep std floors: 0.02–0.04 when sampling (ReCogDrive, DiffusionDriveV2; DPPO's range is 0.01–0.1) and 0.1 inside the log-prob (existing note and DPPO, V).
   - In πRL, noise a = 0.2 was unstable (eval 73.1) against 0.5 (94.5) and 0.8 (98.1) (V). One SDE step gave a large discretization error (V), and our two steps are close to that edge. Try 3–4 SDE training steps while still deploying 2 steps (D).
10. **One algorithm swap worth a training run: DiffusionNFT.**
    - It trains a reward-weighted flow-matching loss with a positive and a negative implicit policy, on clean samples from any sampler, including a deterministic one. It needs no likelihood and no SDE. It was 3–25× faster than Flow-GRPO, and removing the negative branch collapsed training (V).
    - For us its loss has the same form as SFT, so gradients reach the VLM LoRA exactly as in SFT (D). It is untested at 1–2 steps and in control tasks (gap).
    - FPO is the PPO-style counterpart: best clip 0.05, N_mc = 8. It was unstable when fine-tuning Stable Diffusion (V).
11. **Cheap backbone warm-start.**
    - RAFT/ReST-style SFT of the VLM LoRA plus head on our own best safe samples roughly matches GRPO early (RAFT++ 56.1 vs GRPO 56.3). GRPO pulls ahead later, and RAFT collapses entropy faster (V).
    - ReST-EM regressed after one iteration on a small problem set (V).
    - Semi-online DPO, synced every 10–100 steps, matched GRPO on math: 58.9 vs 58.1 on Math500 (V).
12. **Calibrate expectations: NAVSIM RL moves NC (no-at-fault-collision score) little.**
    - Reported NC changes: ReCogDrive −0.2, Curious-VLA +0.1, ELF-VLA +0.4 over GRPO, WAM-Diff +1.1 (existing note and V).
    - In NoRD, std-normalized GRPO cut NC from 96.45 to 91.89, while Dr. GRPO raised it to 97.56 (V).
    - Our ~1.8% collision rate corresponds to NC ≈ 98. Reaching WAM-Diff's 99.1 would roughly halve collisions (D).

## 1. Whole-model RL of small VLMs/LLMs

### 1a. LoRA vs full fine-tuning for RL
**Thinking Machines, "LoRA Without Regret" (blog, 2025)** — [TML](https://thinkingmachines.ai/blog/lora/)
- LoRA matched full fine-tuning in policy-gradient RL "even with ranks as low as 1". Ranks 1–512 were swept with a separate LR sweep per setting, on Llama-3.1-8B (MATH, GSM8K) and Qwen3-8B-Base (DeepMath, tested on AIME) (V).
- The optimal LoRA LR is about 10× the full fine-tuning LR. The fit over 14 models gives 9.8, and runs under 100 steps suggest about 15× (anecdotal). The optimum moves by less than 2× between rank 4 and rank 512, and rank 1 has a somewhat lower optimum (V).
- Attention-only LoRA is significantly worse than MLP-only, and MLP plus attention is about equal to MLP-only. This held in RL on MATH, and attention-only at rank 256 (0.25B params) lost to MLP-only at rank 128 (0.24B) (V).
- The capacity argument: policy-gradient RL absorbs about O(1) bits per episode. 10k problems × 32 samples ≈ 320k bits, while rank-1 LoRA on an 8B model has about 3M parameters (V; the blog presents the 1-bit scaling as a prediction, not a test).
- LoRA tolerates large batches less well. This was measured in SFT, not RL, and the gap did not close with higher rank (V). Setup: α = 32, B initialized to zero, 1/r scaling (V).

**Benchmark of parameter-efficient methods for RLVR (arXiv 2512.23165)** — [PEFT-RLVR](https://arxiv.org/html/2512.23165v1)
- Models: DeepSeek-R1-Distill-Qwen-1.5B (and others) on DAPO-Math-17k. Average accuracy:

  | Method | Avg. accuracy |
  |---|---|
  | Full fine-tuning | 44.9 |
  | DoRA | 46.6 |
  | AdaLoRA | 44.2 |
  | LoRA+ | 43.9 |
  | LoRA | 42.5 |
  | VeRA | 40.7 |
  | MiLoRA | 18.0 |
  | PiSSA | 0.2 |

  All methods used a constant LR of 1e-5 (V).
- Rank sweep: 1 → 40.5, 8 → 42.3, 16 → 43.9, 32 → 42.5 (V).
- The authors explain the PiSSA and MiLoRA collapse as principal-component updates conflicting with RL's off-principal update pattern (V).
- **Conflict with TML on rank 1 (D):** this benchmark used one untuned LR for every method and rank, while TML tuned LR per setting. The rank-1 deficit may therefore be partly an LR effect. At 0.8B, rank 16–32 is the safer choice.

**RL updates are sparse but full-rank**
- 68.5–96% of parameters are unchanged after RL. Update ranks are 99.2–99.8% of the maximum. Training only that subnetwork matches full RL: DPO average 41.9 vs 40.3, PRIME 72.2 vs 69.8 (V) — [arXiv 2505.11711](https://arxiv.org/html/2505.11711)
- The main cause is in-distribution (on-policy) data. KL regularization barely matters (sparsity 69.8% with KL vs 68.8% without) (V).
- "The Path Not Taken" (arXiv 2511.08567): RLVR updates lie off the principal directions, and fine-tuning only the principal weights gave the worst results (R) — [abs](https://arxiv.org/abs/2511.08567)

### 1b. Which parts are trained in VLA RL (driving and robotics)
| Paper (arXiv) | Model | Trained in RL | LR | KL | G / batch | Length | Tag |
|---|---|---|---|---|---|---|---|
| AutoVLA (2506.13757) | Qwen2.5-VL-3B | LoRA r = 8; vision frozen | 3e-5 | 0.04 | G not stated | 6,000 steps | V, existing note |
| SpanVLA (2604.19710) | Qwen2.5-VL-3B plus flow-matching expert (reads the KV cache of every 2nd layer) | VLM via LoRA (rank not stated); expert's RL status not stated; SFT had frozen the VLM | 3e-5 | symbol only | not stated | 3 epochs (1 positive-only, then 2 with negative/recovery samples); 1 update per step, no clip | V |
| Curious-VLA (2603.06049) | Qwen2.5-VL-3B | not stated (SFT stage 2 is full) | not stated | not stated | 8 / 256 | 130 steps | V |
| NoRD (2602.21172) | Qwen2.5-VL-3B | not stated (SFT is full, including vision) | 5e-6 | none | 8 / 128 trajectories | 160 steps, T = 1.0 | V |
| AdaThinkDrive (2509.13769) | InternVL3-8B | not stated | 2e-6 | not stated | not stated / 4 | 2 epochs, 64 H20 | V |
| ELF-VLA (2603.01063) | InternVL3-8B | not stated | 2e-6 | not stated | 8 (+1 refined) / 3 × 16 accumulation | about 18 h on 32 H20; T = 1.2 | V |
| Poutine (2506.11234) | Qwen2.5-VL-3B | not stated (Fig. 1 says vision frozen; text says all modules) | 1e-6, linear decay | 0.04 | 8 / 32 | 2,000 steps on 479 frames, 12 h on 4 A100 | V |
| AlphaDrive (2503.07608) | Qwen2VL-2B | not reported | not reported | not reported | not reported | 16 A800 | V |
| SimpleVLA-RL (2509.09674) | OpenVLA-OFT 7B | full | 5e-6 | none | 8 / 64 | T = 1.6, clip 0.2/0.28, dynamic sampling | V |
| VLA-RL (2505.18719) | OpenVLA-7B | LoRA (rank not stated) | 2e-5 (2e-4 unstable) | not stated | PPO | 48 GPU-h, T = 1.5 | V |
| RIPT-VLA (2505.17016) | OpenVLA-OFT 7B | LoRA r = 32 plus action head | 1e-4 LoRA / 1e-5 head | none mentioned | 8 / 192 | PPO ε = 0.1 | V |
| RL4VLA (2505.19789) | OpenVLA 7B | LoRA r = 32 on all linear layers; value head full | not visible | not visible | PPO (GRPO run as 32 × 8) | about 42 h on 1 A100 | V |
| πRL (2510.25889) | π0 / π0.5 (3.3B) | action expert only (300M); VLM frozen | actor 5e-6, critic 1e-4 | none listed | PPO batch 2,048–5,120 | K = 3–5 SDE steps, noise 0.3–0.5 | V |

Table sources: [SpanVLA](https://arxiv.org/html/2604.19710), [Curious-VLA](https://arxiv.org/html/2603.06049), [NoRD](https://arxiv.org/html/2602.21172v2), [AdaThinkDrive](https://arxiv.org/html/2509.13769v1), [ELF-VLA](https://arxiv.org/html/2603.01063), [Poutine](https://arxiv.org/html/2506.11234), [AlphaDrive](https://arxiv.org/html/2503.07608), [SimpleVLA-RL](https://arxiv.org/html/2509.09674), [VLA-RL](https://arxiv.org/html/2505.18719), [RIPT-VLA](https://arxiv.org/html/2505.17016), [RL4VLA](https://arxiv.org/html/2505.19789), [πRL](https://arxiv.org/html/2510.25889)

**πRL: VLM LoRA ablation (Appendix F.2)** — the closest published test of RL on a VLM through a flow action expert's likelihood (V) — [πRL](https://arxiv.org/html/2510.25889)
- Setting: π0, Flow-SDE, LIBERO-Long. LoRA r = 32, α = 32 on the VLM, with the action expert fully trainable.
- Configurations:
  - LoRA-I: 5e-6, 4 updates per epoch.
  - LoRA-II: 1e-6, 2 updates per epoch.
  - Frozen VLM: 5e-6, 4 updates per epoch.
- LoRA-II "achieves a learning trajectory comparable to the VLM frozen baseline". No LoRA variant beat the frozen VLM. The authors blame low scene variability in LIBERO and conclude that VLM tuning "requires a more conservative optimization configuration".
- Appendix G: KL "increased steadily throughout training"; a cosine LR schedule was used to contain it.

**SpanVLA's RL acts on the VLM's sampled text tokens (V).** For us (D): our VLM samples nothing. Any RL gradient into the VLM must pass through the head's action log-prob, as in πRL, or through a flow-matching-loss surrogate such as DiffusionNFT or FPO (Section 3).
- NAVSIM v1: one-shot 82.1 PDMS / 79.4 EPDMS → post-RFT 90.8 / 86.9. A search summary gives 90.3, which conflicts with the 90.8 in the table (V for 90.8, R for 90.3).
- Layer-bridging ablation:

  | Bridging | PDMS |
  |---|---|
  | Full KV cache | 88.1 |
  | Last layer only | 79.3 |
  | Every 4th layer | 82.2 |
  | Every 2nd layer, no historical init | 86.4 |
  | Every 2nd layer, with historical init | 90.8 |

- For us (D): which VLM layers the head reads moved PDMS by up to 11.5 points (79.3 → 90.8) in their setup. Our 3-layer read (12/18/24) may matter as much as RL on the VLM does.

**Other module findings**
- RL4VLA shared one backbone between actor and critic. A separate critic backbone was 35% slower and used 81.3 GB vs 44.4 GB of memory. More than one PPO epoch per batch added no return (V).
- Curious-VLA froze the vision encoder and projector in SFT stage 1 and unfroze them in stage 2. Its RL setting is not stated (V).

### 1c. KL to the reference model, forgetting, generalization
- **RL's Razor** (V) — [arXiv 2509.04259](https://arxiv.org/html/2509.04259)
  - Forgetting is predicted by the forward KL E_{x~new task}[KL(π₀‖π)]: R² 0.96 on ParityMNIST and 0.71 for LLMs. Weight change, activation change and other alternatives reach only 0.34–0.58.
  - LLM runs: Qwen2.5-3B, GRPO with group 64, Dr. GRPO loss, **no KL**, LR 1e-5 to 5e-5. Robotics runs used OpenVLA-7B.
  - On-policy data is what matters, not negatives: 1–0 REINFORCE behaves like GRPO, and offline SimPO behaves like SFT.
- **DAPO removed KL** (V) — [arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- **Reference KL in the entropy paper** "stabilizes entropy but fails to improve policy and instead leads to a degradation in performance" (V) — [arXiv 2505.22617](https://arxiv.org/html/2505.22617)
- **Flow-RL papers that keep KL use small β:** MixGRPO 0.001; TempFlow-GRPO 0.001–0.004. GRPO-Guard uses none (V) — [MixGRPO](https://arxiv.org/html/2507.21802), [TempFlow](https://arxiv.org/html/2508.04324), [GRPO-Guard](https://arxiv.org/html/2510.22319v1)
  - (D) For a Gaussian denoising step with a shared σ, KL = ‖μ_θ − μ_ref‖²/(2σ²). A per-step KL to the pre-RL head is therefore cheap if we want one alongside BC.
- **RL vs SFT generalization:** RL4VLA reports RL 42.6% better than SFT on unseen objects and tables, roughly equal on vision shifts, and "significantly better" on execution shifts (V) — [RL4VLA](https://arxiv.org/html/2505.19789)
  - (D) Our head-only RL gap of 7.3 points between train and held-out (95.9 vs 88.6) is larger than RL typically shows. With VLM LoRA, early-stop on held-out PDMS and NC, not on train reward.

### 1d. Entropy and exploration collapse, and fixes
- **DAPO** (V) — [arXiv 2503.14476](https://arxiv.org/html/2503.14476)
  - Clip-higher: ε_low 0.2, ε_high 0.28. Dynamic sampling. Token-level loss. No KL.
  - Settings: Qwen2.5-32B, LR 1e-6, 512 prompts × 16, 16 gradient updates per rollout step.
  - Cumulative AIME24 ablation: naive GRPO 30 → overlong filtering 36 → clip-higher 38 → soft overlong 41 → token-level loss 42 → dynamic sampling 50. The gains are cumulative, not isolated.
- **Entropy mechanism** (V) — [arXiv 2505.22617](https://arxiv.org/html/2505.22617)
  - R = −a·e^H + b: performance is capped once entropy is spent. Entropy change ≈ −η·Cov(log π, A).
  - Clip-Cov: detach r = 2e-4 of tokens with covariance in [1, 5]. KL-Cov: KL with β = 1 on the top k = 2e-3 (7B) or 2e-4 (32B) tokens by covariance.
  - Results: 7B average 38.6 → 40.6; 32B 45.8 → 52.2; 32B AIME24 21.8 → 36.8.
  - An entropy loss is fragile: 0.01 explodes, and 0.005 is stable but no better. Clip-higher scored 47.2 at 32B and "gradually becomes unstable".
- **Negative samples keep entropy near the base model; positive-only training collapses it.** NSR vs PSR (V) — [arXiv 2506.01347](https://arxiv.org/html/2506.01347). RAFT++ vs GRPO (V) — [arXiv 2504.11343](https://arxiv.org/html/2504.11343)
- **VLA exploration knobs** (V):
  - SimpleVLA-RL: rollout temperature 1.6, clip-higher, dynamic sampling. LIBERO 91.0 → 99.1; RoboTwin 2.0 38.3 → 68.8; one demo per task, LIBERO-Long 17.1 → 91.7 (the text also says 17.3).
  - VLA-RL: T = 1.5 vs 1.0 on LIBERO-Spatial, 90.2 vs 85.8.
  - Sources: [SimpleVLA-RL](https://arxiv.org/html/2509.09674), [VLA-RL](https://arxiv.org/html/2505.18719)
- **Flow-head analogue** (V):
  - πRL entropy bonus 0.005 with learnable noise (Flow-Noise); ReinFlow entropy α = 0.03 on state tasks.
  - DPPO std floors: sampling σ_min^exp 0.01–0.1, log-prob σ_min^prob 0.1.
  - Sources: [πRL](https://arxiv.org/html/2510.25889), [ReinFlow](https://arxiv.org/html/2505.22094), [DPPO](https://arxiv.org/html/2409.00588)

## 2. Focusing RL on rare failures

### 2a. Why a fixed collision penalty can fail
- **Group-centring argument (D).** With m of G plans colliding and Dr. GRPO, a penalty c shifts advantages by −c(1 − m/G) for colliding plans and +c·m/G for the rest, but only when 0 < m < G.
  - With std-normalized GRPO, a lone colliding sample's z-score tends to −√(G−1) as c grows, so a larger c has no further effect: −2.65 for G = 8. Arithmetic: with G−1 rewards at 0 and one at −c, mean = −c/G, std = c√(G−1)/G, z = −√(G−1).
  - PDMS already sets a colliding plan's score to 0 through the NC factor, so in mixed groups the colliding plan is already the lowest. The penalty only widens an existing gap.
- **Fixed weights fail in Safe RLHF (V).** Reward shaping R − ν·C with ν ∈ {0.01, 0.5, 1, 2, 5, 10, 100}: high and low ν "over-optimiz[e] one objective at the expense of the other", and moderate ν "still cannot effectively address the tension". The Lagrangian version cut the harmful rate from 53.08% to 2.45% (Beaver-v3) — [arXiv 2310.12773](https://arxiv.org/html/2310.12773)
- **SafeVLA (constrained MDP on a VLA, V)** — [arXiv 2503.03480](https://arxiv.org/html/2503.03480v3)
  - Cost is 1 at each violating step. Threshold b = 20% of the baseline's converged cost.
  - Results: cost −83.58% and success +3.85% on average. ObjNav success / cost: ISA 0.865 / 1.854; FLaRe 0.822 / 12.356; reward-shaping FLaRe-RS 0.75 / 4.755.
  - Dynamic multipliers reach "a higher success rate than any fixed-penalty baseline that meets the same cost constraint". The fixed-penalty numbers themselves were not visible in the fetched text.
  - A 10% threshold slightly hurts success.
- **PID Lagrangian (V)** — [arXiv 2007.03964](https://ar5iv.labs.arxiv.org/html/2007.03964)
  - The standard multiplier update is integral control, which causes oscillation and cost overshoot. Severity depends on the multiplier LR K_I.
  - Adding K_P = 0.25–1 damped oscillations "to the noise floor for K_I > 1e-4". A derivative term removed overshoot.
  - Reward-scale invariance comes from scaling the cost gradient by ‖∇J‖/‖∇J_C‖. Dynamics were nearly identical for reward scale ρ ∈ {0.1, 1, 10}.
- **Safety Gym:** the conventional approach fixes the penalty for the whole run, whereas Lagrangian methods raise it until the behaviour stops. CPO performed worse than Lagrangian PPO/TRPO (R) — [OpenAI Safety Gym](https://openai.com/index/safety-gym)
- **When a Lagrangian fails too (D).** λ responds only to the cost it measures. If the training-scene collision rate is already below d, λ falls to 0. Measure the constraint on sampled plans from scenes that resemble the held-out failures (Section 2f), never on navtest.

### 2b. Zero-variance groups, difficulty filtering, prioritized scene sampling
| Method | Rule | Result | Tag |
|---|---|---|---|
| DAPO dynamic sampling | keep 0 < #correct < G; over-sample until the batch is full | AIME24 42 → 50 (last cumulative step) | V [2503.14476](https://arxiv.org/html/2503.14476) |
| RIPT-VLA dynamic sampling | discard contexts where all K rollouts get the same reward | average 90.2 → 93.5 (+3.3, D); keeps the effective batch constant, which helped stability | V [2505.17016](https://arxiv.org/html/2505.17016) |
| Reinforce-Rej | drop prompts that are all-correct or all-wrong | equals GRPO (56.4 vs 56.3); "GRPO's main advantage" comes from discarding all-wrong prompts, not from std normalization | V [2504.11343](https://arxiv.org/html/2504.11343) |
| Online difficulty filtering | keep pass rate p ∈ [0.3, 0.7], G = 16 | 3B average 26.3 → 30.1; 7B 39.6 → 41.8; beats plain GRPO in < 50% of the steps; a 0.4–0.6 band costs many extra rollouts | V [2504.03380](https://arxiv.org/html/2504.03380) |
| Curious-VLA ADAS | keep scenes with p̂^G + (1−p̂)^G < ε_div; active set 6k / 3k / 1k per outer loop | Human Difficulty 35.2 (NC 73.9); the text says random and full-trainset sampling collapsed similarly (no numbers); Reject Unimodal 88.8; ADAS 1× 89.6; 3× 90.1; plus SDR 90.3. Thresholds not given | V [2603.06049](https://arxiv.org/html/2603.06049) |
| VLA-RL curriculum | P(task) ∝ exp((0.5 − s)/τ), where s is the success rate | without the curriculum, LIBERO-Spatial 88.0 vs 90.2 | V [2505.18719](https://arxiv.org/html/2505.18719) |
| CeSoR | cross-entropy-method (CEM) over-sampling of high-risk conditions; IS weights clipped to [1/5, 5]; 20% reference batch | −28% CVaR cost on a driving game at α = 0.01 | V [2205.05138](https://arxiv.org/html/2205.05138) |
| Prioritized Level Replay | replay levels by TD-error "learning potential" | ">76%" test-return gain when combined with another method (Procgen) | R [2010.03934](https://arxiv.org/abs/2010.03934) |
| DriveWLA | RL only on scenes with imitation PDMS < 90 | (see existing note) | V, existing note |

- **Arithmetic for G (D).** P(mixed group) = 1 − p^G − (1−p)^G:

  | p | G = 8 | G = 16 |
  |---|---|---|
  | 0.02 | 0.149 | 0.276 |
  | 0.05 | 0.337 | 0.560 |

  Raising G only on collision-prone scenes buys signal where it is rare.
- **Unweighted counting dilutes the step (D).** If the loss is averaged over all 32 scenes, zero-variance groups shrink the effective step. Refill the batch DAPO-style instead of averaging over dead groups.

### 2c. All-fail groups (every sampled plan collides)
- **SpanVLA advantage correction (V)** — [arXiv 2604.19710](https://arxiv.org/html/2604.19710)
  - Drops std normalization, which "can amplify small reward differences".
  - Sets μ̃ = (Σ_j r_j + F)/(G + F), with F = 1 when all driving rewards are 0. Then A_i = r_i − μ̃, which is −1/(G+1) for an all-zero group.
  - Ablation (nuReasoning-NR PDMS): standard GRPO 61.5 → without std 68.4 → plus virtual reference 69.6.
  - Negative and recovery reward terms: positive-only 60.6 → +negative 64.2 → +recovery 69.6. With λ_N = λ_R = 0 the score was 87.6 vs 90.8. The proximity threshold δ: 0.8 → 89.7, 1.7 → 90.8, 2.5 → 89.2.
- **ELF-VLA (V)** — [arXiv 2603.01063](https://arxiv.org/html/2603.01063)
  - Rollouts with PDMS < 0.8 count as wrong. A 32B VLM teacher writes corrective feedback; the student re-generates; one sample that beats the batch maximum joins the group (n + k, k = 1). The refined sample's ratio is shaped as x/(x + 0.1), and clipping applies only to original rollouts.
  - Total-failure rate 2.73% → 1.08%.
  - NAVSIM v1:

    | Model | NC | DAC | TTC | EP | PDMS |
    |---|---|---|---|---|---|
    | SFT | 98.5 | 95.5 | 95.3 | 81.2 | 87.4 |
    | GRPO | 98.5 | 96.7 | 95.4 | 83.2 | 89.0 |
    | ELF-VLA | 98.9 | 98.1 | 96.0 | 85.3 | 91.0 |
- **LUFFY** mixes off-policy expert traces into on-policy groups with regularized importance sampling. It reports +6.4 on average over RLVR, and says it trains weak models where on-policy RLVR "completely fails" (R) — [arXiv 2504.14945](https://arxiv.org/abs/2504.14945)
- **NoRD** (V) — [arXiv 2602.21172](https://arxiv.org/html/2602.21172v2)
  - Std normalization mis-scales groups with mean PDMS ≥ 0.8 or ≤ 0.15.
  - Base → GRPO → Dr. GRPO:

    | Metric | Base | GRPO | Dr. GRPO |
    |---|---|---|---|
    | NC | 96.45 | 91.89 | 97.56 |
    | TTC | 90.37 | 80.13 | 93.53 |
    | DAC | 86.37 | 90.12 | 94.92 |
    | PDMS | 76.66 | 77.18 | 85.62 |

    Std-normalized GRPO *raised* collisions.
- **Our flow head (D).** Lowering the likelihood of a colliding sample moves each step mean away from that sample, but says nothing about where to go. A bare virtual-reference push is therefore weak for a continuous head. Pair it with a positive anchor in the same scene: the BC loss on the expert path, or an injected safe plan as in ELF-VLA or LUFFY.

### 2d. Negative-sample reinforcement and asymmetric advantages
- **NSR and W-REINFORCE** (V) — [arXiv 2506.01347](https://arxiv.org/html/2506.01347)
  - NSR penalizes wrong samples only. Its gradient is scaled by (1 − π), and the freed mass is redistributed according to the model's prior.
  - W-REINFORCE = λ·L_PSR + L_NSR with λ = 0.1; results are stable for λ ≤ 0.2.
  - Qwen2.5-Math-7B: MATH pass@1 76.6 (PPO 76.6, GRPO 76.3); pass@256 96.7 (PPO 96.3, GRPO 95.5); AIME25 pass@256 56.7 (PPO 43.3, GRPO 50.0).
  - Settings: LR 1e-6, 1,024 prompts × 8 rollouts.
- **AsymRE** (V) — [arXiv 2506.20520](https://arxiv.org/html/2506.20520)
  - Off-policy REINFORCE with baseline V. If V is at or above the behaviour policy's value, the support collapses.
  - LLM runs (Llama-3.1-8B, Qwen2.5-3B; G = 8; behaviour policy refreshed every 250 steps): δV = 0 collapsed in 7 of 7 runs; δV = −0.1 was stable.
  - (D) This applies to stale or replayed rollouts. A strictly on-policy single update avoids it, but scene-replay buffers or multiple updates per batch would not.
- **Positive-only training fails** (V):
  - DiffusionNFT without its negative branch: rewards "collapse almost instantly".
  - RAFT++ (positive-only): faster entropy collapse; clip-higher helped.
  - Sources: [DiffusionNFT](https://arxiv.org/html/2509.16117), [RAFT++](https://arxiv.org/html/2504.11343)
- **NAVSIM asymmetric precedent:** DiffusionDriveV2's inter-anchor truncation (collision A = −1, others max(0, A)): off 89.5 → on 90.1. DriveDPO's safety pairs, where the rejected plan is the anchor closest to the human path with PDMS < 0.3: 88.8 → 90.0 (V, existing note).

### 2e. Risk-sensitive objectives
- **CVaR policy gradient has two problems** (V) — [arXiv 2205.05138](https://arxiv.org/html/2205.05138)
  - It uses only the worst α of each batch (α is often 0.01–0.05), so 1 − α of the data is wasted.
  - It is "blind to success": a tail of identical worst returns gives zero gradient and a local optimum.
  - CeSoR fixes both: soft-risk scheduling anneals α′ from 1 to α over 80% of training, and CEM over-samples high-risk conditions with clipped IS weights.
  - Ideal tail sampling would cut gradient variance by a factor of α (theory). In practice: −28% CVaR cost on the driving game, while plain CVaR-PG was worse than risk-neutral PG.
- **RS-GRPO** (V) — [arXiv 2509.24261](https://arxiv.org/html/2509.24261v1)
  - Objective: J = E_x[(1/β) log E_y e^{β r}]. Drop-in group advantage: Â_β(y_i) = (1/β)(e^{β r_i} / mean_j e^{β r_j} − 1).
  - β = 2 (risk-seeking) is recommended for pass@k. Qwen2.5-Math-7B pass@1 / pass@32: 26.6 / 45.3 → 28.6 / 48.3.
  - β < 0 is the risk-averse direction and was **not** tested. The method drops std normalization and uses DAPO tricks.
- **PKPO** (V) — [arXiv 2505.15201](https://arxiv.org/html/2505.15201)
  - Unbiased max@k advantages: sorted-reward weights C(i−1, k−1)/C(n, k) with a leave-one-out max@(k−1) baseline.
  - Annealing k from 8 to 1 after 1,500 steps kept pass@1. A static k = 8 lowered pass@1 (Gemma2-9B 22.24 → 20.69).
  - min@k is not discussed in the paper. (D) min@k of r equals −max@k of −r, so the same estimator gives a "worst-of-k" objective.
- **RiskPO:** a Mixed Value-at-Risk objective aimed at the vanishing advantage when all samples are wrong (R) — [arXiv 2510.00911](https://arxiv.org/html/2510.00911v1)
- **Two different tails (D).**
  - The within-scene tail: bad samples among a scene's G plans. RS-GRPO with β < 0 and min@k reshape this one.
  - The across-scene tail: 1.8% of scenes fail under the *deterministic* plan. This is the one that costs NC. It is a scene-sampling problem (2b, CeSoR), not an advantage-shape problem.

### 2f. Hard-negative mining and eliciting failure cases
- **SafeVLA** builds scenes with five safety-critical components: corners, blind spots, fragile collections, critical points, dangerous equipment. Training without them raised cost from 1.854 to 5.01 and lowered success from 0.865 to 0.645 (V) — [arXiv 2503.03480](https://arxiv.org/html/2503.03480v3)
- **DriveDPO pair selection:** imitation-based 90.0 vs distance-based 89.7 vs vanilla 89.3 (V, existing note).
- (D) For NAVSIM: build the RL scene pool from navtrain scenes that resemble held-out collision cases (same manoeuvre, agent density, low TTC), never from navtest. Pick negatives as the colliding samples closest to the expert or the selected plan, where the decision boundary is sharpest.

## 3. RL for flow and diffusion policies beyond Flow-GRPO-style SDE sampling

| Method (arXiv) | What replaces the per-step likelihood | Sampler / steps tested | Evidence | Fit for our 2-step head plus VLM LoRA (D) |
|---|---|---|---|---|
| DiffusionNFT (2509.16117) | None: reward-weighted flow-matching (CFM) loss on clean samples, positive policy (1−β)v_old + βv_θ and negative policy (1+β)v_old − βv_θ | any black-box solver; tested 10 and 40 steps, 1st/2nd-order ODE (ODE beat SDE) | V | High: SFT-shaped, so gradients reach the VLM; untested at 1–2 steps |
| FPO (2507.21053) | ratio = exp(L_CFM,old − L_CFM,θ), N_mc (τ, ε) pairs | black box; 10 steps used | V | Medium: PPO-style; needs N_mc ≈ 8 extra head passes; untested on pretrained policies |
| ReinFlow (2505.22094) | learnable noise network gives an exact chain log-prob at any step size | 1 step and 4 steps | V (partial) | High for 1–2 steps; adds a small noise network |
| πRL Flow-Noise / Flow-SDE (2510.25889) | learnable noise, or ODE→SDE with scale a | K = 3–5 in main runs; K = 1 bad | V | Same family as ours; settings directly reusable |
| GRPO-Guard (2510.22319) | Flow-GRPO plus per-step ratio normalization and gradient reweighting | step count not stated (clip analysis shows ≥ 8 steps) | V | Low if each batch gets one update (ratio ≡ 1); its finding that gradient size varies by step still applies |
| MixGRPO (2507.21802) | SDE only in a sliding window of w = 4 steps, ODE elsewhere | T = 25 (FLUX) | V | Not useful at 2 steps |
| TempFlow-GRPO (2508.04324) | branch at one step, ODE elsewhere; noise-aware weights per step | 10 train / 50 eval | V | Low at 2 steps; its per-step weighting matches our discount on steps |
| Adjoint Matching (2409.08861) | stochastic optimal control regression; needs ∇r | memoryless noise required while fine-tuning | V | Not applicable: PDMS is not differentiable |
| DPPO (2409.00588) | per-step Gaussian, fine-tune the last K′ steps | DDIM as few as 5 | V | Already our recipe (std floors) |
| DSRL (2506.15799) | RL on the initial noise of a frozen policy (black box) | any | V | Cheap steering; cannot create plans the head never produces |

**DiffusionNFT** (V) — [arXiv 2509.16117](https://arxiv.org/html/2509.16117)
- Reward to optimality probability: r = 0.5 + 0.5·clip(r_norm/Z_c, −1, 1), with group-mean-centred r_norm. The optimum is v* = v_old + (2/β)Δ.
- Settings: SD3.5-M (2.5B), LoRA r = 32, α = 64, LR 3e-4, G = 24, 48 groups per epoch, soft old-policy update η_i = min(0.001·i, 0.5), β = 1 (0.1 for multi-reward), no CFG.
- Speed: GenEval 0.24 → 0.98 in about 1k iterations, while Flow-GRPO reached 0.95 after more than 5k. "3× to 25×" better wall-clock efficiency.
- Failure modes:
  - Fully on-policy updates (η = 0) were unstable; heavily off-policy updates (η = 0.9) were slow.
  - Time weighting w(t) = 1 − t collapsed.
  - No negative branch collapsed.
- Our case (D): sample G plans with the deployed 2-step ODE, so there is no train/deploy mismatch. Score them with PDMS and apply the NFT loss to head plus VLM LoRA. The BC term becomes the r = 1 expert sample.

**FPO** (V) — [arXiv 2507.21053](https://arxiv.org/html/2507.21053)
- MuJoCo Playground: FPO 759.3 vs Gaussian PPO 667.8 vs DPPO 652.5. N_mc = 1 / 4 / 8 → 691.6 / 731.2 / 759.3. Clip 0.05 was best (0.1 → 623.3; 0.2 → 526.4).
- LR 3e-4, 10 sampling steps.
- Stable Diffusion fine-tuning was "unstable". Fine-tuning a pretrained BC policy is listed as future work.

**ReinFlow** (V, appendix tables not read) — [arXiv 2505.22094](https://arxiv.org/html/2505.22094)
- Noise conditioned on (observation, t) beat observation-only conditioning. Exact log-prob "even for arbitrarily large step sizes".
- Results: 1-step on Can/Square and 4-step on Transport; +135.36% locomotion reward; Shortcut policies +40.34% success. Wall-time saving vs DPPO is 82.63% in the abstract but 62.82% in the introduction (conflict).
- Moderate noise gave "up to three times higher rewards" than small noise.

**πRL** (V) — [arXiv 2510.25889](https://arxiv.org/html/2510.25889)
- Few-shot SFT → RL: LIBERO π0 57.6 → 97.6 (Flow-Noise), π0.5 77.1 → 98.3; ManiSkill π0.5 40.1 → 90.9.
- With K = 1, train success was 73.8 and eval 88.5, attributed to large discretization error. Noise a = 0.2 raised the clip fraction and was unstable.
- PPO settings: clip 0.2, γ 0.99, GAE λ 0.95. A critic on the VLM output was slightly better than one on the expert.

**GRPO-Guard** (V) — [arXiv 2510.22319](https://arxiv.org/html/2510.22319v1)
- In Flow-GRPO the importance-ratio mean falls below 1, so positive-advantage updates are rarely clipped. Gradient magnitudes vary by about 20× across timesteps.
- With RatioNorm plus 1/dt reweighting, the gold-score average rose 0.84 → 0.89 (GenEval proxy, step 1,860) and 0.88 → 0.99 (OCR proxy, step 480). Clip range 2e-6 vs 1e-4 for the baseline; no KL.

**MixGRPO** (V) — [arXiv 2507.21802](https://arxiv.org/html/2507.21802)
- Iteration time on FLUX: DanceGRPO 291.3 s → MixGRPO 149.3 s → Flash 112.4 s → Flash* 83.3 s. The "71%" saving in the abstract matches Flash*, not Flash (paper inconsistency).
- ImageReward 1.436 → 1.645.

**TempFlow-GRPO** (V) — [arXiv 2508.04324](https://arxiv.org/html/2508.04324)
- GenEval 0.95 in about 2,000 steps vs about 5,600 for Flow-GRPO. Noise-aware weighting alone: 0.82 → 0.92 at 1,200 steps. Group of 4 seeds × 6 branches = 24.

**Adjoint Matching** (V) — [arXiv 2409.08861](https://arxiv.org/html/2409.08861)
- Terminal condition ã(1) = ∇g(X₁) with g = −r, so it requires the reward gradient. Fine-tuning must use the memoryless schedule σ(t) = √(2η_t); any sampler can be used afterwards.

**DPPO** (V; hyperparameter appendix not read) — [arXiv 2409.00588](https://arxiv.org/html/2409.00588)
- Robust to action noise "if at least four denoising steps are used". Solved Transport from pixels at > 50%. Sim-to-real 16/20 vs 0% for the Gaussian policy. No BC regularizer.

**DSRL** (V) — [arXiv 2506.15799](https://arxiv.org/html/2506.15799)
- "At least a 5-10×" efficiency gain over DPPO, IDQL, DQL, DIPO and QSM. π0 on LIBERO went from about 20% to about 100% after about 10k online samples. Real Franka robot 2/10 → 9/10 in about 3,500 steps.
- Exploration is "inherently determined by the underlying diffusion policy".

**Small models and very few steps (D):**
- Published RL at 1–2 steps: ReinFlow (1 step), DiffusionDriveV2 (2 truncated steps, existing note), and πRL's K = 1 failure case.
- DiffusionNFT, FPO and DSRL treat the sampler as a black box, so step count does not limit them in principle, but none was tested at 1–2 steps.
- Ranked by evidence for our setting: per-step Gaussian, our current method (NAVSIM-proven) > ReinFlow (1-step proven, control) > DiffusionNFT (fastest in image models, SFT-shaped) > FPO (control only, unstable on image fine-tuning).

## 4. Cheaper alternatives and complements to online RL for the backbone

- **RAFT / RAFT++ / Reinforce-Rej** (V) — [arXiv 2504.11343](https://arxiv.org/html/2504.11343)
  - Qwen2.5-Math-7B average: RAFT 52.3, RAFT++ 56.1, PPO 52.5, GRPO 56.3, Reinforce 53.9, Reinforce-Rej 56.4, Iterative DPO 48.8.
  - Llama-3.2-3B: RAFT++ 27.6, GRPO 28.4, Reinforce-Rej 28.5.
  - RAFT++ leads early, slows around iteration 100, and GRPO overtakes it. RAFT++ entropy collapses faster.
  - Settings: LR 1e-6, 1,024 prompts × 4 samples.
- **ReST-EM** (V) — [arXiv 2312.06585](https://arxiv.org/html/2312.06585)
  - Sample 32 solutions per MATH problem (64 for APPS), keep at most 10 correct ones per problem, and re-fine-tune *from the base model* each iteration.
  - MATH: 3 iterations reached 41.9 vs 40.3 for one iteration on 3× the data. On APPS (2,342 problems), more iterations regressed both APPS and HumanEval, which the authors attribute to overfitting the small problem set.
  - No comparison with online RL.
- **Offline vs semi-online vs online DPO vs GRPO** (V; Llama-3.1-8B-Instruct, LR 1e-6) — [arXiv 2506.21495](https://arxiv.org/html/2506.21495)
  - Math500: seed 47.4, offline DPO 53.7, semi-online s = 100 58.9, s = 10 57.2, online 58.7, GRPO 58.1.
  - Pairs: a random correct vs a random incorrect sample, skipping all-same prompts. β = 0.1. Adam ε raised to 1e-4 against divergence. Reference-model sync was needed. Entropy still collapsed.
  - On non-verifiable tasks, online DPO beat GRPO (AlpacaEval LC 83.1 vs 75.2).
- **RL's Razor:** offline SimPO, which does use negatives, forgets like SFT. On-policy sampling is the protective factor (V) — [arXiv 2509.04259](https://arxiv.org/html/2509.04259)
- **On-policy distillation** (V) — [TML OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)
  - The student samples; the teacher's per-token reverse KL is the dense reward, with discount 0.
  - Qwen3-8B-Base: 74.4% AIME'24 with 1,800 GPU-h vs 67.6% with 17,920 GPU-h for RL. These are the Qwen3 report's figures as quoted by the blog.
  - Self-distillation from an RL-trained LoRA teacher matched RL in 7–10× fewer steps (50–100× less compute, an estimate).
  - LoRA r = 32 trailed full fine-tuning by 13% after SFT but only 6% after on-policy distillation.
  - It requires the teacher's log-probabilities on student samples, with the student "within the support" of the teacher.
- **SFT and RL stack** (V) — [arXiv 2503.07608](https://arxiv.org/html/2503.07608)
  - AlphaDrive planning accuracy: SFT 65.40, RL-only 72.41, SFT+RL 77.12.
  - At 20k samples: 41.12 / 45.46 / 55.64. The text gives 46.08 for RL, the table 45.46.
- **Driving DPO** (existing note): DriveDPO safety DPO 88.8 → 90.0 on an anchor softmax. TrajHF found DPO "unstable" on a diffusion policy.
- **When the cheap methods match online RL (D, from the above):**
  - Semi-online DPO with sync ≤ 100 steps matches GRPO when correct and incorrect samples are separable.
  - RAFT matches only early.
  - ReST overfits small scene sets.
  - On-policy distillation is cheapest when a stronger teacher exists. Our RL-trained head is such a teacher for a jointly trained student, but continuous flow heads have no per-token log-prob. One would need a flow-matching-loss / ELBO surrogate as in FPO: untested.
- **Suggested order for us (D):**
  1. One RAFT round on VLM LoRA + head, using best non-colliding samples with PDMS ≥ the group mean, plus BC on the expert path. This warms the VLM cheaply.
  2. Online RL with dynamic sampling and all-fail injection (Sections 2b–2c).
  3. If online RL on the VLM is unstable at LR ≥ 1e-5, use semi-online DPO or DiffusionNFT on safe-vs-colliding pairs from the same scene as the fallback.

## Gaps
- **No NAVSIM paper runs RL on a VLM through a continuous flow head's action likelihood** (no text decoding). SpanVLA's RL acts on text tokens, and its action expert's role during RL is not stated in the visible text. Its G, KL, LoRA rank and step count were not visible (Appendix D lists symbols only). The only direct test is πRL's LIBERO ablation: LoRA-VLM matched the frozen VLM and gave no gain.
- **No driving paper compares fixed-penalty and Lagrangian collision constraints, or applies a constrained-MDP / Lagrangian method to NAVSIM.** SafeVLA's fixed-penalty numbers were not in the fetched part.
- **No paper tests min@k or worst-of-k, or RS-GRPO with β < 0.** Risk-averse LLM evidence is limited to RiskPO (snippet only).
- **DiffusionNFT, FPO and DSRL are untested at 1–2 sampling steps and on driving.** FPO lists fine-tuning pretrained policies as future work. πRL gives no numbers for K = 2 or 4. ReinFlow's appendix hyperparameters (noise bounds, PPO settings) were not read.
- **The LoRA evidence conflicts.** TML says rank 1 is enough at 8B with tuned LR; the 1.5B benchmark found rank 1 −4.4 points vs full fine-tuning with a fixed LR. No study covers RL LoRA rank at about 1B for a vision-language model. LoRA's large-batch weakness was measured only in SFT.
- **Several methods' details are unknown.**
  - Curious-VLA: the "Human Difficulty" sampler is undefined, the ADAS thresholds are not given, and the text claims random and full-trainset sampling collapsed like it but gives no numbers.
  - AlphaDrive reports no RL hyperparameters.
  - Poutine, AdaThinkDrive and ELF-VLA do not say whether RL used LoRA or full fine-tuning.
- **Read only at abstract or snippet level (R):** Prioritized Level Replay, LUFFY, RiskPO, "The Path Not Taken", Safety Gym. Their mechanisms, such as PLR scoring and staleness or LUFFY's group mixing, are unverified.
- **On-policy distillation and DPO for continuous flow heads:** no source found. Diffusion-DPO-style surrogates were not fetched.
- **Unmeasured on our side, and needed before choosing a fix:**
  - training-scene collision rate under the deterministic plan;
  - share of mixed groups;
  - whether best-of-G on held-out colliding scenes contains a safe plan.
