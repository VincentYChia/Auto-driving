# 04. Path generators on H1's frozen features

**Scope.** This report covers the work that replaced H1's text output with a separate neural network, the *path generator*, trained on H1's stored hidden states. It covers the controlled comparison of four ways to generate a path and a regression control, the reinforcement-learning (RL) stage on the NAVSIM score, learned selectors, seed replications, weight averaging and ensembles, up to the single model used by all later work: a flow-matching path generator that scores **90.94 PDMS** on the full navtest with **218 collision scenes of 12,146**.

**Status.** Finished (runs of 2026-11-19 to 2026-12-02). The RL step that follows the single model (checkpoint B0), the 94% speed step and the experiments with past camera frames are in [05_rl_speed_and_past_frames.md](05_rl_speed_and_past_frames.md).

**Contents**
1. [Key results](#1-key-results)
2. [Definitions](#2-definitions)
3. [Setup shared by all experiments](#3-setup-shared-by-all-experiments)
4. [Architecture and supervised losses](#4-architecture-and-supervised-losses)
5. [The RL stage](#5-the-rl-stage)
6. [The configuration that ended up in use](#6-the-configuration-that-ended-up-in-use)
7. [Experiments](#7-experiments)
8. [What did not work](#8-what-did-not-work)
9. [Caveats and known limits](#9-caveats-and-known-limits)
10. [How to reproduce, including on features of another base model](#10-how-to-reproduce-including-on-features-of-another-base-model)
11. [Not done](#11-not-done)

---

## 1. Key results

All scores are NAVSIM v1.1 PDMS × 100 of one path per scene, on navtest (12,146 scenes, 44 drives). Intervals are 95% drive-level bootstrap intervals.

| System | Seeds | navtest PDMS | Collision scenes | Chosen how |
|---|---|---|---|---|
| H1, path written as text (reference) | 1 | 85.61 (84.41 to 86.90) | 202 (1.66%) | chosen on navtest among earlier supervised runs |
| Regression control, no generation, no RL | 3 | 84.64 (mean) | | navdev |
| Masked diffusion (A), no RL | 3 | 84.69 (mean) | | navdev |
| DDIM (B), no RL | 3 | 84.64 (mean) | | navdev |
| Flow matching (C), no RL | 3 | 83.85 (mean) | | navdev |
| Anchored diffusion (D), no RL | 3 | 82.20 (mean) | | navdev |
| Masked diffusion after 1,500 updates of recipe RL6 | 3 | 88.63 (mean) | | navdev |
| Masked diffusion, long RL with recipe RL4 (the registered final system of the comparison) | 1 | 88.83 (87.37 to 90.46) | 215 (1.77%) | navdev, before any navtest score of this stage |
| The same pipeline, three seeds | 3 | 87.79 (mean) | | replication |
| Flow matching, long RL with recipe RL6, three seeds | 3 | 89.65 (mean) | | replication; method choice post hoc |
| Ensemble of 3 flow-matching models | | 90.89 (89.93 to 91.99) | 221 (1.82%) | navdev; method choice post hoc |
| Ensemble of 7 flow-matching models | | 91.03 (90.11 to 92.08) | 227 (1.87%) | navdev; registered after the previous row's navtest score |
| **Single model: weight average ("soup") of five flow-matching RL runs** | 1 | **90.94 (90.00 to 92.02)** | **218 (1.79%)** | navdev; registered after the two previous navtest scores |

Main findings:
- **Before RL, generation did not beat regression.** Masked diffusion minus regression: +0.05 (−0.53 to +0.63), three seeds each. At seed 0, all five comparison configurations scored below H1's text output (−0.93 to −2.69, all intervals below 0).
- **Anchored diffusion is worse than the other three on its own top choice, before and after RL**, although its best of 6 candidates was the highest before RL.
- **RL on the NAVSIM score raised A, B and C by 2.46 to 4.50 points on navtest in 1,500 updates.** The sub-scores that rose most were drivable-area compliance and progress. Collisions did not fall: the final single model's share of collision scenes shows no clear difference from H1's (+0.13 percentage points, −0.24 to +0.49).
- **Learned selectors helped only the one path generator that had no RL.** None of the 49 selectors trained on RL-tuned generators had an interval above 0 on navdev.
- **One training seed is not enough to rank pipelines here.** The navdev choice (masked diffusion, one seed) was reversed on navtest by a three-seed replication: flow matching minus masked diffusion +1.86 (+0.35 to +3.55).

Sources: [heads_method_seeds](../navsim_eval/results/heads_method_seeds_2026-11-21.json), [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json), [heads_r20_seed_replication](../navsim_eval/results/heads_r20_seed_replication_2026-11-29.json), [heads_r22_final_pick](../navsim_eval/results/heads_r22_final_pick_2026-12-01.json), [heads_r26_final_pick](../navsim_eval/results/heads_r26_final_pick_2026-12-01.json), [heads_r28_single_pick](../navsim_eval/results/heads_r28_single_pick_2026-12-02.json). The count of 218 for the single model is from [heads_r32_navtest_all](../navsim_eval/results/heads_r32_navtest_all_2026-12-02.json) (set `post_1202-speed100`, the unchanged single model). The other counts are the only integers consistent with the two-decimal percentages in the files above.

---

## 2. Definitions

**Models and data**

| Term | Meaning |
|---|---|
| **H1** | The supervised vision-language model this work builds on: Qwen3.5-0.8B with rank-32 LoRA on the language model and a fully trained vision encoder, trained 4 epochs on v1-hard. Input: one front-camera image, the ego state, 4 past poses and the route command. Output: the path as text. 85.61 PDMS. Its weights are frozen throughout this report. |
| **v1-hard** | The training set: 236,133 scenes from 158 nuPlan drives. It trained H1 and every path generator here. |
| **v1-nt** | The 80,626 v1-hard scenes that belong to NAVSIM's *navtrain* split (101 drives). They are the RL scenes unless stated otherwise. |
| **Path** | 8 waypoints (x forward, y left, metres, ego frame), 0.5 s apart, 4 s ahead. |
| **Stored features** | H1's hidden states after decoder layers 12, 18 and 24 (of 24), computed once per scene and saved, so that path generators train without running H1. |
| **Path generator** | A separate network of about 41M parameters that reads the stored features and outputs the path as numbers. The code calls it a "head". |

**Generation methods**

| Letter | Method |
|---|---|
| **A** | Masked discrete diffusion over 16 path tokens (x and y of the 8 waypoints on a grid) |
| **B** | DDIM: continuous Gaussian diffusion on the normalised coordinates |
| **C** | Flow matching: rectified flow from a narrow Gaussian start |
| **D** | Anchored diffusion: refines 20 typical paths (k-means centres) and scores each |
| **R** | Regression control: one path, L1 loss, no generation |

**Splits**

| Split | Content | Use |
|---|---|---|
| **navtest** | NAVSIM's test split, 12,146 scenes from 44 drives | reporting |
| **navdev_all** | 2,000 held-out scenes ("dev-v2") from 11 drives, of which NAVSIM can score 1,990 | difficulty filter, collision checks in later work |
| **navdev** | the 743 navdev_all scenes that pass navtest's own difficulty filter (constant velocity scores PDMS ≤ 0.8 and the logged human path ≥ 0.8) | every choice |

**Measures**

| Term | Meaning |
|---|---|
| **PDMS** | NAVSIM v1.1's score. Per scene it is NC × DAC × (5·TTC + 5·EP + 2·C) / 12, with NC no at-fault collision, DAC drivable-area compliance, TTC time to collision, EP ego progress, C comfort. Driving-direction compliance is reported by NAVSIM but has weight 0 in v1.1. |
| **Single path** | PDMS of the generator's deterministic best guess (defined per method in section 4). This is the headline measure. |
| **Best of 6** | Draw 6 sampled paths per scene, score all, keep the best one per scene. It needs the scorer, so it cannot be used when driving; it measures what an ideal selector could reach. |
| **Best of 7** | The same with the single path added to the 6 samples. |
| **Collision scenes** | Scenes whose NAVSIM `no_at_fault_collisions` sub-score is exactly 0. A sub-score of 0.5 (contact with a static object) is not counted. Definition as in [`navtest_summary.py`](../../pilot_sft/heads/navtest_summary.py). |
| **Drive** | One nuPlan recording: the date-and-vehicle part of the log name. |
| **Drive-level bootstrap** | Resample whole drives with replacement, keep all their scenes, 10,000 resamples, 95% percentile interval. Paired when two systems are compared. |
| **Hierarchical bootstrap** | The same, but each resample also redraws each method's training seeds. A method with one seed gets an added normal draw with the largest between-seed standard deviation (SD) measured among the three-seed methods. |

**RL terms**

| Term | Meaning |
|---|---|
| **Update** | One optimizer step of the RL stage: 32 scenes × 8 sampled paths, each scored by NAVSIM. |
| **Group** | The 8 sampled paths of one scene. |
| **GRPO advantage** | (reward − group mean) / (group SD + 1e-4). |
| **Dr. GRPO advantage** | reward − group mean, no division. |
| **BC term** | Behaviour cloning: the method's own supervised loss on the logged human paths of the same 32 scenes, added to the RL loss. |
| **SD floor** | Inside the log-probability of every Gaussian sampling step, the SD is raised to at least 0.1 (normalised units). Sampling is unchanged. It acts on B, C and D; A has no Gaussian steps. |
| **RL4** | Recipe: Dr. GRPO advantage, SD floor, no BC term. |
| **RL6** | Recipe: RL4 plus the BC term. This is the recipe in use. |

**Contenders.** After the matched comparison, each method went on under both recipes. They are written method/recipe here: **A/RL4** is masked diffusion with RL4, **C/RL6** is flow matching with RL6. The repository files call them `A4` and `C6`. This clashes with the continuity series, where **A0 to A4** are *configurations* of method A (section 7.2). In this report "A4" always means the series configuration. The contender A/RL4 uses configuration A3, not A4.

**Run names**

| Pattern | Meaning |
|---|---|
| `a1-…`, `b-…`, `c-…`, `d-…`, `r-…` | method (and series configuration for A) |
| `-l24`, `-l12-18-24` | stored layers read |
| `-s1`, `-s2` | training seed (no suffix: seed 0) |
| `-r150` … `-r153` | the four tuning runs of B, C or D (section 7.6). `c-r152` is flow matching with Beta time sampling |
| `-rl`, `-rl6` | 1,500-update matched stage with RL4, RL6 |
| `-rlfull4`, `-rlfull6` | long RL stage with RL4, RL6 |
| `-scn`, `-xs`, `-xf`, `-nc` | RL continuations with informative scenes, more scenes, filtered scenes, collision penalty (section 7.11) |
| `rl_<u>.pt`, `avg_<lo>_<hi>.pt` | weights after update u; weight average of saves lo to hi |

**Rule numbers.** The plan file registered its rules as R1 to R30, and code comments and result files refer to them. The ones needed to read those files:

| Number | Plain meaning |
|---|---|
| R1, R3 | choices on navdev, results on navtest; drive-level bootstrap |
| R4 | four confirmatory tests fixed in advance (section 7.5) |
| R5 | ranking of methods after RL with the hierarchical bootstrap |
| R10, R11 | how epoch, steps, sampling setting and RL checkpoint are chosen on navdev |
| R12, R13 | the RL recipe search, RL0–RL3 and RL4–RL7 |
| R14 | selector design and adoption rule |
| R15, R19 | four tuning runs per method; fallback when RL improves nothing |
| R16 | final system = highest navdev score of path generator plus selector |
| R17 | how the continuity series is read against seed noise |
| R18 | the long RL stage continues in rounds while navdev still rises |
| R20 | seeds 1 and 2 of two contenders |
| R21 | the RL settings screen (8 runs) |
| R22, R25, R26, R28 | the successive final picks: 3-model ensemble, re-check, 7-model ensemble, single model |
| R23, R24, R27, R29 | the RL continuations `-scn`, `-xs`, `-xf`, `-nc` |
| R30 | distillation of the 7-model ensemble |

---

## 3. Setup shared by all experiments

### 3.1 Stored features

[`cache_features.py`](../../pilot_sft/heads/cache_features.py) runs H1 (adapter merged, bf16) once per scene on exactly the prompt it was trained on, up to where the answer starts, and keeps `hidden_states[12]`, `[18]` and `[24]`.
- **Tokens kept:** all tokens from the image on: 220 image tokens, the vision start and end markers, the prompt text and the start of the answer. 416 to 420 tokens per scene, 1,024 numbers each. The constant system prefix before the image is dropped.
- **Format:** [`features.py`](../../pilot_sft/heads/features.py): one memory-mapped bf16 file per layer, rows zero-padded, plus lengths and metadata. The full set (train, dev, navtest) takes about 650 GB. Measured speed: 53 scenes/s on an RTX 4090.
- **Ego vector:** 19 numbers read back from the prompt text: speed, acceleration, yaw rate; 4 past poses (x, y, heading) at −1.5, −1.0, −0.5 and 0 s; one-hot route command (left, straight, right, none).

### 3.2 Leakage audit

| Check | Count |
|---|---|
| Drives shared by navdev and training / RL scenes | 0 / 0 |
| Drives shared by navtest and training / RL scenes | 0 / 0 |
| Drives shared by navdev and navtest | 0 |
| NAVSIM warm-up scenes in training, RL or navdev | 0 |

The pre-training data of the Qwen3.5 base model cannot be audited. Source: [heads_leakage_audit](../navsim_eval/results/heads_leakage_audit_2026-11-19.json), script [`leakage_audit.py`](../../pilot_sft/heads/leakage_audit.py).

### 3.3 Scoring

Every PDMS is NAVSIM's own `run_pdm_score.py` (v1.1 devkit, default scorer config) with an agent that returns the precomputed path. The RL reward service ([`pdm_server.py`](../../pilot_sft/heads/pdm_server.py)) calls the same simulator and scorer, one candidate at a time next to the PDM-Closed reference, because scoring candidates together would change the progress normalisation. On 200 navtest scenes its scores equalled the official per-scene scores with a maximum difference of 0.0 ([plan, rule R11](../archive/HEADS_PLAN.md)).

### 3.4 How choices were made

Fixed before any navdev score existed, and the same for every method ([plan, rules R7, R10, R11](../archive/HEADS_PLAN.md); code [`driver.py`](../../pilot_sft/heads/driver.py)). In this order, all on navdev:

1. **Epoch:** highest single-path PDMS among epochs 5, 10, 15 and 20, at the method's default step count.
2. **Generation steps:** highest single-path PDMS over the method's grid.
3. **Sampling setting:** highest best of 6 over a 3-point grid.
4. **Stored layers:** layer 24 alone, or 12, 18 and 24: the higher single-path PDMS.
5. **RL start epoch:** highest best of 6 among the four epochs, seed 0.
6. **RL checkpoint:** highest single-path PDMS among the saves and update 0 (no RL).

| Method | Steps grid | Sampling setting | Grid | Default steps |
|---|---|---|---|---|
| A | 1, 2, 4, 8 | token temperature | 0.5, 1, 1.5 | 4 |
| B | 1, 2, 5, 10 | multiplier on the start noise | 0.5, 1, 1.5 | 5 |
| C | 1, 2, 5 | multiplier on the start noise | 0.5, 1, 2 | 2 |
| D | 1, 2 | multiplier on the anchor noise | 0.5, 1, 2 | 2 |
| R | 1 | none | | 1 |

Seeds 1 and 2 reuse seed 0's epoch, steps and sampling setting. Ties go to the earlier epoch, fewer steps, the training setting, or the cheaper layer setting.

---

## 4. Architecture and supervised losses

Code: [`model.py`](../../pilot_sft/heads/model.py) (networks, losses, samplers), [`train_head.py`](../../pilot_sft/heads/train_head.py) (training).

### 4.1 The shared body

All methods use the same body (`Trunk`), so that the comparison isolates how the path is generated.

- **Inputs from H1:** for each stored layer, its own LayerNorm and linear projection from 1,024 to 384, plus a learned layer embedding and a learned token-position embedding. The three layers are concatenated into one memory of up to 3 × 420 tokens.
- **Conditioning vector:** the 19 ego numbers, each divided by a fixed scale (speed 10, acceleration 3, yaw rate 0.5, pose x 10, pose y 2, pose heading 0.5, command 1), are concatenated with a 384-wide sinusoidal embedding of the generation time and passed through Linear, SiLU, Linear.
- **12 blocks**, width 384, 6 attention heads, MLP ratio 4. Each block: self-attention over the query tokens, cross-attention to the memory, MLP. The conditioning vector modulates self-attention and MLP through AdaLN-Zero (shift, scale, gate, initialised at 0). The cross-attention output layer is also initialised at 0.
- **Output:** LayerNorm with AdaLN shift and scale, then the method's own output layer.
- **Several paths per scene** are generated side by side in one row with a block-diagonal self-attention mask, so paths do not see each other and the memory is read once.
- **Normalisation:** x and y of each waypoint are normalised by their mean and SD over the training paths (SD at least 0.05 m). Below, "normalised units" refers to this.

Parameters with three stored layers: A1 41.85M, B and C 40.98M, D 41.14M, R 40.98M.

### 4.2 The five methods

`x1` is the normalised logged path, `z` the current noisy path.

| | Query tokens | Supervised loss | Generation | Deterministic single path |
|---|---|---|---|---|
| **A** | 16: x and y of each waypoint. Grid 0.1 m: x −5 to 90 m (951 values), y −45 to 45 m (901 values) | Draw a masking rate r uniformly, hide each token with probability r (at least one hidden), cross-entropy on hidden tokens. The generation time fed to the network is r | Start with all tokens hidden. Over S rounds commit the most confident tokens, with a cosine schedule; the last waypoint is always committed first | Most probable token at each commitment |
| **B** | 8 waypoints | MSE between the network output and x1, at a uniform noise level t with a cosine schedule | Deterministic DDIM (η = 0) | Start from zero noise |
| **C** | 8 waypoints | MSE between the network output and the velocity x1 − z0, at zt = (1 − t)·z0 + t·x1, with z0 ~ N(0, 0.1²) and t uniform | Euler steps from z0 to the path | Start from z0 = 0 |
| **D** | 20 anchors, one token each (k-means of 50,000 training paths) | Cross-entropy for the anchor nearest to x1, plus L1 between that anchor's refined path and x1. Noise level uniform in [0, 0.05] | DDIM from the noised anchors; return the top-scored refined anchors | Start from the clean anchors; top-scored |
| **R** | 8 learned queries | L1 to x1 | one pass | the same |

### 4.3 The continuity series of method A

Each configuration adds one feature to the previous one. A1 is the configuration used in the method comparison.

| Configuration | Adds | Flag |
|---|---|---|
| A0 | plain learned bin embeddings, no notion of distance | `--no-metric-embed` |
| A1 | bin embeddings computed from the bin's position in metres (Fourier features and a small MLP) | default |
| A2 | soft labels: Gaussian over neighbouring bins, σ = 1 bin, cut at 3σ | `--soft-sigma 1` |
| A3 | L1 loss in metres, weight 1, on the probability-weighted mean of the bins within ±3 of the most probable one; the same averaged value is used at generation | `--l1-weight 1` |
| A4 | a predicted offset within the bin (±0.5 bin, tanh), one extra pass at generation | `--offset` |

### 4.4 Supervised training settings

Identical for every method and configuration:

| Setting | Value |
|---|---|
| Data | 236,133 v1-hard scenes; order reshuffled each epoch from the seed |
| Epochs, batch size | 20, 256 (923 steps per epoch) |
| Optimizer | AdamW, learning rate 1e-4, betas (0.9, 0.95), weight decay 0.01 |
| Schedule | 1,000 warm-up steps multiplied by a cosine decay to 0 at the last step |
| Gradient clip | 1.0 (global norm) |
| Precision | bf16 autocast |
| Saves | every epoch |
| Training time | 39 to 48 min reading one stored layer; 1 h 43 min to 2 h 20 min reading three, seed 0, RTX 4090 |

---

## 5. The RL stage

Code: [`rl_head.py`](../../pilot_sft/heads/rl_head.py). One update:

1. Take 32 RL scenes in a fixed shuffled order, the same for every method and seed.
2. Sample 8 paths per scene from the method's stochastic policy at its chosen step count and sampling setting.
3. Score each path with NAVSIM v1.1 PDMS. This is the reward.
4. Compute group-relative advantages. A group with 8 equal rewards gives no gradient.
5. One gradient step on `−mean(advantage × log p) + w × BC loss` (plus `β × KL` to the starting policy in recipes RL1 to RL3).

`log p` is the exact log-probability of what was sampled:

| Method | Stochastic policy | Log-probability |
|---|---|---|
| A | token sampling at the chosen temperature | sum over all tokens of their log-probability at the round in which they were committed |
| B | DDIM with η = 1, step SD at least 0.01 | Gaussian log-density of every step |
| C | the SDE of Flow-GRPO (arXiv 2505.05470), noise level a = 0.7 | Gaussian log-density of every step |
| D | η = 1 refinement of every anchor, then one anchor drawn from the softmax of the scores | Gaussian log-density of the drawn anchor's steps plus the log-probability of the draw |

**C's SDE.** Two adaptations to Flow-GRPO: the start noise has SD c = 0.1 instead of 1, and coefficients are taken at the midpoint of each step, because the noise level is infinite at the start. With step size dt and midpoint m = t + dt/2:

```
mean = z + v·dt − a² / (2m) · (z − t·v) · dt
SD   = a · c · sqrt((1 − m) / m) · sqrt(dt)
```

**Optimizer:** AdamW, learning rate 1e-5, betas (0.9, 0.95), no weight decay, 50 warm-up updates then constant, gradient clip 1.0, bf16. No value network. One gradient step per batch, so no ratio clipping.

**BC weight.** `w` is measured once per run, at the starting weights: the mean gradient norm of the RL term over the first 4 batches divided by that of the BC term, times `--bc-balance` (1 in RL6). It is then fixed and logged in `run.json`. The measured weights depend strongly on the loss's scale: 0.7 to 0.8 for A, 5.3 to 9.8 for B, 11.5 to 12.1 for C, and 0.2 to 0.5 for D in the runs of sections 7.5 and 7.7.

**Speed.** The scorer takes 84 to 86% of each update (1.35 to 1.68 s of about 1.6 to 2.0 s, 12 CPU workers) ([plan, R21](../archive/HEADS_PLAN.md)).

---

## 6. The configuration that ended up in use

This section is the complete recipe of the single model. Section 10 gives the commands. The default system adds one more RL run (B0) and the 94% speed step, described in [report 05](05_rl_speed_and_past_frames.md).

**Step 1. Supervised training: run `c-r152-l12-18-24-s2`.** Flow matching with everything as in section 4, and these choices:

| Setting | Value |
|---|---|
| Stored layers | 12, 18, 24 |
| Body | 12 blocks, width 384, 6 heads, 40,977,794 parameters |
| Start noise SD | 0.1 (normalised units) |
| Training times | Beta time sampling: t = 0.999 · (1 − u), u ~ Beta(1.5, 1), which puts more weight on the noisy end (`--time-sampling beta`) |
| Loss | MSE on the velocity |
| Seed, epochs, batch, learning rate | 2, 20, 256, 1e-4 |
| Weights passed on | **epoch 10** (not the last). The choice was made on seed 0: best of 6 on navdev by epoch 88.64, **89.60**, 88.96, 89.39 for epochs 5, 10, 15, 20 |
| Generation | 2 Euler steps from z0 = 0: `z ← z + ½·v(z, 0)`, `z ← z + ½·v(z, ½)`, then denormalise |

**Step 2. RL6: run `c-r152-l12-18-24-s2-rlfull6`.**

| Setting | Value |
|---|---|
| Start | epoch 10 of step 1 (navdev 80.75) |
| RL scenes | 80,626 (v1-nt) |
| Candidates × scenes per update | 8 × 32 |
| Policy | 2 SDE steps, a = 0.7, start noise 2 × 0.1 (`--steps 2 --scale 2`) |
| Reward | PDMS |
| Advantage | reward − group mean (`--adv dr`) |
| SD floor | 0.1 |
| BC weight | measured at the start: 12.0718 |
| KL term | none |
| Learning rate, seed | 1e-5, 2 |
| Updates, saves | 15,000, every 500 (5.95 passes over the scenes) |
| Result | **weight average of the saves 13,000, 13,500, 14,000, 14,500, 15,000** (`avg_13000_15000.pt`), navdev 88.58 |

With these settings the SDs used for sampling follow from the formula in section 5: 0.086 and 0.029 (normalised) for the two steps. Both are below the floor, so the log-probability uses SD 0.1 in both steps.

**Step 3. Four continuations.** Each starts from `avg_13000_15000` of step 2 with a fresh optimizer, keeps every setting of step 2 (learning rate 1e-5, BC weight 12.0718, a = 0.7, 8 × 32, RL seed 2, saves every 500), and is represented by the weight average of its last five saves.

| Run suffix | RL scenes | Reward | Updates | Average used | navdev PDMS | navdev collision scenes (of 743) |
|---|---|---|---|---|---|---|
| (step 2 itself) | 80,626 | PDMS | 15,000 | 13,000–15,000 | 88.58 | 16 (2.15%) |
| `-scn` informative scenes | 80,626 minus the 27,629 where all 7 candidates of C/RL6 seed 0 scored 1.0 | PDMS | 5,000 | 3,000–5,000 | 88.42 | 19 (2.56%) |
| `-xs` more scenes | 222,392: v1-nt plus 141,766 further v1-hard scenes | PDMS | 10,000 | 8,000–10,000 | 88.00 | 19 (2.56%) |
| `-xf` filtered scenes | 101,466: v1-nt plus the 20,840 of those that pass navtest's difficulty filter | PDMS | 10,000 | 8,000–10,000 | 89.06 | 14 (1.88%) |
| `-nc` collision penalty | the same 101,466 | PDMS − 0.5 × (1 − NC) | 10,000 | 8,000–10,000 | 88.86 | 15 (2.02%) |

**Step 4. Soup: `c-r152-l12-18-24-s2-soup/soup.pt`.** The uniform average of the five weight files in the table. The four continuations all start from the first file, the step-2 average. navdev 89.46 with 14 collision scenes (1.88%); navtest 90.94 with 218 (1.79%).

Nothing in steps 3 and 4 was selected by its own result: the soup takes every finished seed-2 RL run that starts from the step-2 average, including the two that scored below it on navdev.

Sources: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`rl`, `methods.C_tuned`, `methods.C_tuned_rl_start`), [heads_r28_single_pick](../navsim_eval/results/heads_r28_single_pick_2026-12-02.json), [`rl_screen.py`](../../pilot_sft/heads/rl_screen.py), [`single_pick.py`](../../pilot_sft/heads/single_pick.py); scene counts from [the plan](../archive/HEADS_PLAN.md) (R23, R24, R27). File checksums are in [MODELS.md](../../pilot_sft/MODELS.md).

---

## 7. Experiments

Unless stated otherwise: differences are in PDMS points, intervals are 95%, navtest intervals resample 44 drives and navdev intervals 11 drives. "Drives and seeds" marks the hierarchical bootstrap.

### 7.1 First training runs: which stored layers does each method need?

**Question.** Is the last layer enough, or do layers 12, 18 and 24 together help, and does this depend on the method?

**Setup.** Ten training runs, seed 0: five methods × two layer settings, with the settings of section 4.4. Only the layers read differ within a method.

| Method | navdev, layer 24: single / best of 6 | navdev, layers 12, 18, 24 | navtest, three layers − layer 24: single | navtest: best of 6 |
|---|---|---|---|---|
| A | 81.48 / 89.52 | 81.86 / 89.65 | −0.01 (−0.43 to +0.41) | −0.03 (−0.33 to +0.26) |
| B | 80.98 / 88.16 | 81.40 / 89.33 | +0.13 (−0.25 to +0.51) | +0.85 (+0.55 to +1.18) |
| C | 78.41 / 89.45 | 80.77 / 89.74 | +0.83 (+0.44 to +1.19) | +0.29 (−0.00 to +0.63) |
| D | 76.80 / 89.57 | 78.41 / 92.17 | +1.28 (+0.77 to +1.78) | +2.17 (+1.73 to +2.55) |
| R | 81.04 / n/a | 81.58 / n/a | −0.18 (−0.64 to +0.22) | n/a |

**Outcome.** Every method scored higher on navdev with three layers, so all later runs read layers 12, 18 and 24. On navtest the single-path difference is above 0 for C and D. There is no clear difference for A, B and R.

Choices made on navdev, and the navtest score of seed 0 at those choices:

| Method | Epoch | Steps | Sampling setting | RL start epoch | navtest single path | minus H1's text output |
|---|---|---|---|---|---|---|
| A | 15 | 8 | 1.5 | 20 | 84.67 (83.39 to 86.07) | −0.93 (−1.37 to −0.49) |
| B | 20 | 10 | 1.5 | 10 | 84.56 (83.22 to 86.03) | −1.05 (−1.50 to −0.56) |
| C | 10 | 2 | 2.0 | 10 | 84.34 (82.78 to 86.06) | −1.27 (−1.90 to −0.61) |
| D | 10 | 2 | 0.5 | 5 | 82.92 (81.13 to 84.88) | −2.69 (−3.47 to −1.84) |
| R | 10 | 1 | n/a | n/a | 84.57 (83.26 to 86.00) | −1.03 (−1.48 to −0.58) |

Every path generator and the regression control scored below H1's text output. Sub-scores on navtest (seed 0, × 100):

| System | PDMS | NC | DAC | TTC | EP | C |
|---|---|---|---|---|---|---|
| H1, text output | 85.61 | 98.25 | 94.28 | 93.93 | 79.70 | 100.00 |
| A, configuration A1 | 84.67 | 98.09 | 93.46 | 93.55 | 79.00 | 99.91 |
| B | 84.56 | 97.92 | 93.66 | 92.75 | 79.17 | 99.98 |
| C | 84.34 | 97.95 | 93.41 | 93.44 | 78.46 | 99.98 |
| D | 82.92 | 97.80 | 91.96 | 92.45 | 77.61 | 99.99 |
| R | 84.57 | 97.84 | 93.67 | 92.49 | 79.59 | 99.96 |

Off-road failures are more frequent at turns for every system. H1 leaves the drivable area in 3.56% of straight scenes, 9.60% of left turns and 10.67% of right turns; method A (configuration A1) in 4.25%, 10.52% and 11.94%.

**Generation steps and time** (seed 0, layers 12, 18, 24; navtest point estimates, no intervals available):

| Method | Single-path PDMS by steps | Time at the chosen steps, 1 path / 6 paths |
|---|---|---|
| A (A1) | 1: 84.67, 2: 85.06, 4: 85.10, 8: 84.67 | 1.13 / 1.42 ms per scene |
| B | 1: 84.23, 2: 84.50, 5: 84.49, 10: 84.56 | 0.78 / 0.87 ms |
| C | 1: 83.52, 2: 84.34, 5: 84.16 | 0.24 / 0.28 ms |
| D | 1: 82.85, 2: 82.92 | 0.27 / 0.26 ms |

Times are throughput on an RTX 4090 at batch 128 from stored features. They exclude H1 and are not single-scene latency.

Sources: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`runs`, `layer_tests`, `methods`), [heads_by_command](../navsim_eval/results/heads_by_command_2026-11-20.json). Steps and times: [GAPS.md](../archive/GAPS.md), items H7 and H8 (the per-run files are not in the repository).

### 7.2 Continuity series: how continuous should the discrete tokens be?

**Question.** For masked diffusion, does it help to make the bins behave more like continuous numbers?

**Setup.** Configurations A0 to A4 (section 4.3), one training run each (seed 0), then follow-ups on the series' best by navdev single path, A3: one added feature removed at a time, and bins of 0.05 m and 0.25 m. A3 without the L1 loss is A2, so it was not retrained. Each run made its own navdev choices. This series was analysis only and could not change the method comparison.

**Reading rule, fixed before the runs.** The between-seed SD of A1 is 0.50 on navtest, so a difference between two single-seed runs counts as a measured effect only if it exceeds 1.4 points and its drive interval excludes 0.

| Configuration | Epoch / steps / temperature | navdev single | navtest single | minus A1 | navtest best of 6 | minus A1 |
|---|---|---|---|---|---|---|
| A1 (reference) | 15 / 8 / 1.5 | 81.86 | 84.67 | | 91.77 | |
| A0 (plain bins) | 15 / 2 / 1 | 81.80 | 84.94 | +0.27 (−0.10 to +0.63) | 91.09 | −0.69 (−0.94 to −0.43) |
| A2 (+ soft labels) | 20 / 2 / 1.5 | 82.36 | 85.19 | +0.51 (+0.20 to +0.85) | 92.27 | +0.49 (+0.23 to +0.80) |
| A3 (+ L1 and averaged readout) | 5 / 2 / 1 | 82.79 | 84.60 | −0.07 (−1.05 to +0.82) | 92.27 | +0.49 (+0.08 to +0.99) |
| A4 (+ offset) | 15 / 2 / 1.5 | 82.75 | 85.56 | +0.89 (+0.59 to +1.19) | 92.13 | +0.36 (+0.01 to +0.78) |
| A3 without metric embedding | 15 / 2 / 1.5 | 82.36 | 85.57 | +0.89 (+0.59 to +1.22) | 91.48 | −0.29 (−0.61 to +0.08) |
| A3 without soft labels | 20 / 4 / 1.5 | 82.92 | 85.10 | +0.43 (+0.08 to +0.80) | 91.47 | −0.30 (−0.54 to −0.05) |
| A3, 0.05 m bins | 15 / 1 / 1 | 82.82 | 85.19 | +0.52 (+0.14 to +0.91) | 90.37 | −1.40 (−1.80 to −1.01) |
| A3, 0.25 m bins | 20 / 1 / 1.5 | 82.33 | 85.32 | +0.65 (+0.35 to +0.98) | 89.65 | −2.12 (−2.58 to −1.64) |

**Three-seed check of the series' best.** Seeds 0, 1 and 2 on navtest: A3 84.60, 82.36, 82.02; A1 84.67, 84.20, 85.20. A3 minus A1: **−1.70 (−2.94 to −0.09)**, drives and seeds resampled. On navdev: −2.65 (−5.68 to +1.13). Best of 6 on navtest: −0.63 (−1.59 to +0.40).

**Outcome.** No single-path effect of the series reached the 1.4-point bar. A3's lead on navdev with seed 0 did not hold: over three seeds it is below A1 on navtest. Two single-path effects (A4, and A3 without the metric embedding, both +0.89) have drive intervals above 0 but rest on one seed each and stay below the bar. Bins of 0.25 m lowered best of 6 by 2.12 points, beyond the bar.

Sources: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`runs`, `series`, `methods.A_series`), [heads_method_seeds](../navsim_eval/results/heads_method_seeds_2026-11-21.json) (`series_best_vs_a1`).

### 7.3 Method comparison before RL, three seeds

**Question.** On the same features, body and data, which way of generating a path scores highest, and does generation beat plain regression?

**Setup.** Seeds 0, 1 and 2 of each method at its chosen layers, with seed 0's epoch, steps and sampling setting.

| Method | navtest single path, seeds 0, 1, 2 | Mean | SD | navtest best of 6, mean (SD) | navdev single, mean (SD) | Spread of the 6 end points (seed 0, navtest) |
|---|---|---|---|---|---|---|
| A | 84.67, 84.20, 85.20 | **84.69** | 0.50 | 91.85 (0.35) | 81.56 (0.44) | 6.6 m |
| B | 84.56, 84.74, 84.61 | **84.64** | 0.09 | 91.99 (0.13) | 80.96 (0.49) | 1.4 m |
| C | 84.34, 83.55, 83.65 | **83.85** | 0.43 | 91.35 (0.49) | 80.59 (1.00) | 1.4 m |
| D | 82.92, 82.08, 81.59 | **82.20** | 0.67 | 93.47 (0.22) | 77.81 (1.12) | 4.4 m |
| R | 84.57, 84.88, 84.46 | **84.64** | 0.22 | n/a | 81.53 (0.82) | n/a |

Pairs (drives and seeds resampled):

| Pair | navtest single path | navtest best of 6 | navdev single path |
|---|---|---|---|
| A − B | +0.06 (−0.56 to +0.68) | −0.14 (−0.67 to +0.33) | +0.60 (−1.15 to +1.91) |
| A − C | +0.85 (+0.06 to +1.60) | +0.50 (−0.18 to +1.12) | +0.97 (−0.88 to +2.88) |
| A − D | +2.50 (+1.41 to +3.67) | −1.61 (−2.11 to −1.05) | +3.75 (+2.14 to +5.49) |
| A − R | +0.05 (−0.53 to +0.63) | n/a | +0.03 (−1.52 to +1.27) |
| B − C | +0.79 (+0.22 to +1.32) | +0.64 (+0.09 to +1.13) | +0.37 (−1.55 to +2.74) |
| B − D | +2.44 (+1.56 to +3.31) | −1.47 (−1.94 to −0.95) | +3.14 (+1.36 to +5.17) |
| B − R | −0.00 (−0.37 to +0.36) | n/a | −0.57 (−2.10 to +1.41) |
| C − D | +1.65 (+0.62 to +2.60) | −2.11 (−2.73 to −1.40) | +2.78 (+0.49 to +5.13) |
| C − R | −0.79 (−1.36 to −0.19) | n/a | −0.94 (−2.68 to +0.77) |
| D − R | −2.45 (−3.42 to −1.51) | n/a | −3.72 (−6.05 to −1.96) |

**Outcome.**
- A, B and R show no clear difference on the single path. No method beat regression.
- C is below A and B on navtest (exploratory pairs, no correction for multiple comparisons). navdev shows no clear difference between A, B and C.
- D is below all others on the single path and above all others on best of 6.
- B's and C's six candidates end 1.4 m apart on average, A's 6.6 m. Their best-of-6 scores lie within 0.64 points of each other.

Sources: [heads_method_seeds](../navsim_eval/results/heads_method_seeds_2026-11-21.json); spread from [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json); per-seed paired differences in [heads_seed_pairs](../navsim_eval/results/heads_seed_pairs_2026-11-20.json).

### 7.4 Choosing the RL recipe

**Question.** Which RL settings raise both a masked and an anchored path generator?

**A 200-update trial first** (`a1-l24`, recipe RL0, 2,662 RL scenes of 3 drives). navdev fell from 81.18 to 75.58 after 100 updates (−5.6, −11.5 to −1.8) and to 73.97 after 200 (−7.2, −13.3 to −2.6). This led to a search instead of running the registered recipe.

**Setup.** Eight recipes, each 500 updates from the RL start epoch on A (configuration A1) and D, seed 0, on the 80,626 RL scenes. Recipes RL4 to RL7 were added after the navdev scores of RL0 and RL1 were known. Choice rule: the highest navdev single-path gain (the better of 250 and 500 updates), averaged over A and D. Starts: A 81.43, D 77.10.

| Recipe | Advantage | Learning rate | KL weight | Candidates × scenes | BC term | SD floor | A: navdev at 250 / 500 | D: navdev at 250 / 500 | Gain A | Gain D | Mean gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0 | GRPO | 1e-5 | none | 8 × 32 | no | no | 75.72 / 77.19 | 60.93 / 64.23 | −4.24 | −12.87 | **−8.56** |
| RL1 | GRPO | 1e-5 | 0.04 | 8 × 32 | no | no | 77.58 / 78.76 | 75.27 / 75.28 | −2.67 | −1.82 | **−2.25** |
| RL2 | GRPO | 3e-6 | 0.04 | 8 × 32 | no | no | 79.64 / 79.01 | 75.55 / 75.80 | −1.79 | −1.30 | **−1.54** |
| RL3 | GRPO | 3e-6 | 0.04 | 16 × 16 | no | no | 80.68 / 78.61 | 75.95 / 74.90 | −0.75 | −1.15 | **−0.95** |
| RL4 | Dr. GRPO | 1e-5 | none | 8 × 32 | no | yes | 85.08 / 86.30 | 76.84 / 70.39 | +4.87 | −0.26 | **+2.31** |
| RL5 | GRPO | 1e-5 | none | 8 × 32 | yes | yes | 81.99 / 78.11 | 67.55 / 66.25 | +0.56 | −9.55 | **−4.50** |
| RL6 | Dr. GRPO | 1e-5 | none | 8 × 32 | yes | yes | 83.61 / 84.75 | 78.24 / 76.89 | +3.32 | +1.14 | **+2.23** |
| RL7 | GRPO | 1e-5 | none | 8 × 32 | no | yes | 75.72 / 77.19 (RL0's run) | 62.39 / 62.53 | −4.24 | −14.57 | **−9.40** |

**Outcome.**
- All four recipes of the first round (RL0 to RL3) lowered both methods. Under RL0, A's progress rose (73.5 to 78.3) while time to collision (93.9 to 84.4), no-collision (97.5 to 92.3) and drivable-area compliance (91.8 to 88.7) fell.
- Removing the division by the group SD is the only difference between RL0 and RL4 on A. The gain went from −4.24 to +4.87.
- RL4 had the highest mean gain and RL6 was 0.08 behind it. Both went into the matched stage.
- RL pulls the candidates together. The end points of A's six samples were 6.4 m apart at the start. After 500 updates they were 2.0 m apart under RL0, 0.8 m under RL4 and 2.2 m under RL6.

The three changes tested in the second round (Dr. GRPO, the BC term, the SD floor) come from published RL stages listed in [the plan, rule R13](../archive/HEADS_PLAN.md).

Sources: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`rl.*-rlrecipe*`, `rl.a1-l24-rl-trial`, `methods.rl_recipe`); the trial's intervals from [the plan, rule R12](../archive/HEADS_PLAN.md). By route command: [heads_rl_by_command](../navsim_eval/results/heads_rl_by_command_2026-11-20.json).

### 7.5 Matched RL stage: 1,500 updates for every method

**Question.** How do the methods compare after the same RL stage, and does the BC term matter?

**Setup.** Recipes RL4 and RL6, 1,500 updates (0.6 of a pass over the 80,626 scenes), saves every 250, checkpoint chosen on navdev with update 0 allowed. A and D have three seeds, where RL seed s starts from supervised seed s. B and C have seed 0 only. "Change" pairs each RL seed with its supervised seed at the choices of section 7.1. R has no stochastic policy and gets no RL.

| Method / recipe | navtest single, per seed | Mean | Change from before RL | Best of 6 | Change | navdev single | Updates chosen |
|---|---|---|---|---|---|---|---|
| A/RL4 | 87.27, 89.05, 87.33 | **87.88** | +3.19 (+1.69 to +4.88) | 91.17 | −0.69 (−1.47 to +0.15) | 86.37 | 1250 / 1500 / 750 |
| B/RL4 | 87.02 | **87.02** | +2.46 (+1.51 to +3.35) | 92.65 | +0.78 (+0.08 to +1.41) | 85.07 | 750 |
| C/RL4 | 88.84 | **88.84** | +4.50 (+3.76 to +5.25) | 92.52 | +0.61 (+0.23 to +0.96) | 86.36 | 750 |
| D/RL4 | 82.83, 80.74, 82.72 | **82.10** | −0.10 (−1.57 to +1.44) | 92.49 | −0.97 (−1.68 to −0.37) | 76.68 | 1000 / 250 / 500 |
| A/RL6 | 88.92, 88.73, 88.24 | **88.63** | +3.94 (+2.95 to +4.92) | 92.98 | +1.13 (+0.55 to +1.78) | 86.62 | 1500 / 1250 / 1500 |
| B/RL6 | 87.37 | **87.37** | +2.81 (+2.30 to +3.43) | 92.90 | +1.03 (+0.80 to +1.28) | 84.21 | 1250 |
| C/RL6 | 88.50 | **88.50** | +4.16 (+3.51 to +4.88) | 93.22 | +1.31 (+0.93 to +1.67) | 86.52 | 1250 |
| D/RL6 | 83.42, 83.47, 83.74 | **83.54** | +1.35 (+0.37 to +2.28) | 93.65 | +0.18 (−0.09 to +0.45) | 78.78 | 1500 / 1500 / 1000 |

Method pairs after RL, navtest single path (drives and seeds resampled; single-seed methods get an added normal draw):

| Pair | Seeds | Under RL4 | Under RL6 |
|---|---|---|---|
| A − B | 3, 1 | +0.86 (−1.83 to +3.52) | +1.26 (+0.32 to +2.14) |
| A − C | 3, 1 | −0.95 (−3.53 to +1.59) | +0.13 (−0.76 to +0.98) |
| A − D | 3, 3 | +5.79 (+4.22 to +7.46) | +5.09 (+4.19 to +6.03) |
| B − C | 1, 1 | −1.81 (−5.14 to +1.57) | −1.12 (−2.16 to −0.03) |
| B − D | 1, 3 | +4.93 (+2.23 to +7.70) | +3.83 (+2.87 to +4.86) |
| C − D | 1, 3 | +6.74 (+4.06 to +9.48) | +4.95 (+3.94 to +6.01) |

RL6 minus RL4, navtest:

| Method | Seeds | Single path | Best of 6 |
|---|---|---|---|
| A | 3 | +0.75 (−0.35 to +1.79) | +1.82 (+1.15 to +2.57) |
| B | 1 | +0.35 (−0.60 to +1.38) | +0.25 (−0.35 to +0.87) |
| C | 1 | −0.34 (−0.79 to +0.18) | +0.70 (+0.41 to +0.98) |
| D | 3 | +1.45 (+0.32 to +2.70) | +1.15 (+0.51 to +1.82) |

**Outcome.**
- RL raised A, B and C under both recipes. D gained +1.35 under RL6 and showed no clear change under RL4.
- After RL, A and C show no clear difference. A is above B under RL6 only. D is below all others.
- On the single path, RL6 against RL4 shows no clear difference for A, B and C, and is higher for D. On best of 6, RL6 is higher for A, C and D.

**Confirmatory tests.** Four comparisons were named before any RL result and tested on navtest with Holm's correction at a family-wise level of 0.05. "The chosen method" in the rule was the navdev leader after RL4, which was A. p-values have a resolution of 1e-4.

| Test | Difference | 95% interval | p (Holm) | Result |
|---|---|---|---|---|
| A minus D, both after RL4 (primary) | +5.79 | +4.22 to +7.46 | < 1e-4 | significant |
| A after RL4 minus H1's text output | +2.28 | +1.00 to +3.62 | < 1e-4 | significant |
| A before RL minus regression | +0.05 | −0.53 to +0.63 | 0.87 | not significant |
| A after RL4 minus A before RL | +3.19 | +1.69 to +4.88 | < 1e-4 | significant |

**Which methods continued.** On navdev, A led under both recipes without a clear margin over B (+1.30 under RL4, +2.41 under RL6) or C (+0.01 and +0.10; all four intervals include 0), and with a clear margin over D (+9.69 and +7.84). B and C passed the pre-set gate (not clearly behind the best of A and D). The rule kept A and D in any case, so all four methods went on under both recipes: eight contenders.

Sources: [heads_method_seeds](../navsim_eval/results/heads_method_seeds_2026-11-21.json) (`phase4`, `phase4_recipe_change`), [heads_confirmatory](../navsim_eval/results/heads_confirmatory_2026-11-22.json), [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`methods.decision_phase5*`, `methods.phase6_gate_bc`).

### 7.6 Tuning each method's main settings

**Question.** Does another setting of B, C or D raise its navdev score before RL?

**Setup.** Four training runs per method, seed 0, listed before any matched RL result existed. For A, the continuity series of section 7.2 took this role; its best by navdev was A3 (82.79). The configuration with the highest navdev single path became the method's *tuned configuration* for the long RL stage.

| Configuration | Run | Epoch / steps / sampling setting | navdev single | navdev best of 6 | navtest single | navtest best of 6 |
|---|---|---|---|---|---|---|
| B: clean-path target, cosine schedule (comparison configuration) | `b` | 20 / 10 / 1.5 | 81.40 | 89.33 | 84.56 | 91.87 |
| B: noise target | `b-r150` | 20 / 10 / 1.5 | 80.33 | 89.52 | 84.76 | 92.20 |
| B: v target | `b-r151` | 20 / 10 / 1.5 | 81.11 | 89.93 | 85.19 | 92.28 |
| B: linear schedule | `b-r152` | 20 / 5 / 1.5 | 80.63 | 86.63 | 84.30 | 88.66 |
| **B: noise target, linear schedule** | `b-r153` | 20 / 10 / 1.5 | **81.77** | 89.35 | not in the repo | not in the repo |
| C: start noise 0.1, uniform times (comparison configuration) | `c` | 10 / 2 / 2 | 80.77 | 89.74 | 84.34 | 91.91 |
| C: start noise 0.3 | `c-r150` | 10 / 2 / 2 | 80.64 | 89.57 | 84.93 | 91.94 |
| C: start noise 1.0 | `c-r151` | 5 / 2 / 2 | 81.12 | 88.27 | 84.09 | 90.54 |
| **C: Beta(1.5, 1) times** | `c-r152` | 20 / 2 / 2 | **81.34** | 89.39 | 85.25 | 91.13 |
| C: logit-normal times | `c-r153` | 20 / 5 / 2 | 79.61 | 90.65 | not in the repo | not in the repo |
| D: 20 anchors, truncation 0.05 (comparison configuration) | `d` | 10 / 2 / 0.5 | 78.41 | 92.17 | 82.92 | 93.67 |
| D: 10 anchors | `d-r150` | 10 / 2 / 0.5 | 77.44 | 91.34 | 81.87 | 93.20 |
| D: 40 anchors | `d-r151` | 20 / 2 / 0.5 | 78.14 | 88.98 | 82.15 | 90.67 |
| D: truncation 0.02 | `d-r152` | 20 / 2 / 0.5 | 74.32 | 88.90 | 79.16 | 90.80 |
| **D: truncation 0.1** | `d-r153` | 20 / 1 / 0.5 | **79.84** | 89.50 | not in the repo | not in the repo |

Bold: chosen.

**Outcome.** On navdev (seed 0) the chosen configurations minus their comparison configuration are +0.37 for B (−1.19 to +2.25), +0.57 for C (−2.27 to +2.68) and +1.43 for D (+0.29 to +3.15). Only D's interval excludes 0. On navtest, Beta time sampling minus C's comparison configuration is +0.91 (+0.35 to +1.48) on the single path and −0.77 (−1.04 to −0.51) on best of 6, one seed each. Against H1's text output this run shows no clear difference on navtest (−0.36, −0.72 to +0.07).

Source: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`runs`, `comparisons.B-B_tuned`, `C-C_tuned`, `D-D_tuned`, `methods.*_tuned`).

### 7.7 Long RL stages for eight contenders

**Question.** How far does each contender rise with more RL?

**Setup.** From the tuned configuration's RL start epoch, seed 0, in rounds of 5,000 updates with saves every 500. If the best of all saves so far on navdev was the round's last one, another round followed, at most four. If no save beat the start, the method's comparison configuration got the same stage, and the better of the two was deployed.

navdev single path at selected updates (the best save over all saves is in the second column from the right):

| Contender | Run | 0 | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | Best update | Updates run |
|---|---|---|---|---|---|---|---|---|---|---|
| A/RL4 | `a3-rlfull4` | 82.79 | 84.73 | 84.18 | 83.64 | 86.31 | 84.83 | 84.92 | 2,500: **88.09** | 5,000 |
| A/RL6 | `a3-rlfull6` | 82.79 | 86.15 | 86.38 | 86.60 | 87.57 | 86.68 | 86.56 | 3,000: **87.57** | 5,000 |
| B/RL4, tuned | `b-r153-rlfull4` | 79.34 | 58.77 | 45.80 | 40.00 | 60.28 | 46.52 | 63.33 | 0: **79.34** | 5,000 |
| B/RL4, comparison configuration | `b-rlfull4` | 79.93 | 83.73 | 85.30 | 72.96 | 84.26 | 82.70 | 84.65 | 1,000: **85.30** | 5,000 |
| B/RL6 | `b-r153-rlfull6` | 79.34 | 81.81 | 82.41 | 83.04 | 84.16 | 83.11 | 84.48 | 6,000: **86.74** | 10,000 |
| C/RL4 | `c-r152-rlfull4` | 80.41 | 85.78 | 85.72 | 86.64 | 86.89 | 87.17 | 86.43 | 2,500: **87.28** | 5,000 |
| C/RL6 | `c-r152-rlfull6` | 80.41 | 84.73 | 85.63 | 85.87 | 85.78 | 86.67 | 86.81 | 4,500: **87.43** | 5,000 |
| D/RL4, tuned | `d-r153-rlfull4` | 76.57 | 75.24 | 74.94 | 65.98 | 70.44 | 70.27 | 73.30 | 0: **76.57** | 5,000 |
| D/RL4, comparison configuration | `d-rlfull4` | 77.10 | 71.47 | 72.00 | 68.14 | 65.53 | 46.76 | 20.83 | 0: **77.10** | 5,000 |
| D/RL6 | `d-r153-rlfull6` | 76.57 | 78.48 | 80.83 | 80.51 | 82.65 | 82.53 | 81.79 | 3,000: **82.65** | 5,000 |

**Outcome.**
- A and C rose under both recipes, and B and D under RL6. The curves are noisy from save to save: A/RL4's best save (88.09) has neighbours at 83.64 and 86.31.
- RL4, which has no BC term, lowered B's tuned configuration and both D configurations at every save. D's comparison configuration fell from 77.10 to 20.83 after 5,000 updates (navdev NC 97.6 to 77.1, DAC 87.5 to 42.5, comfort 100 to 5.9). D/RL4 was therefore deployed without RL, and B/RL4 from the comparison configuration.
- In this stage no RL6 run had a save below its start.

**How optimistic is the best save?** For 18 RL runs, the checkpoint was chosen on part of the navdev drives and scored on the others, over 500 splits. The navdev score of the chosen save overstates this held-out value by 0.61 points on average (range −0.15 to 0.94).

Sources: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`rl`, `methods.r19_b4`, `methods.r19_d4`), [heads_choice_optimism](../navsim_eval/results/heads_choice_optimism_2026-11-24.json), script [`choice_optimism.py`](../../pilot_sft/heads/choice_optimism.py).

### 7.8 Learned selectors

**Question.** Can a small network pick a better path than the generator's own single path, from 7 candidates?

**The selector** ([`selector.py`](../../pilot_sft/heads/selector.py), [`train_selector.py`](../../pilot_sft/heads/train_selector.py)):
- **Candidates:** the single path plus 6 samples at the deployed sampling setting. The single path carries no marker.
- **Network:** the path generator's body with 4 blocks of width 256 and 4 heads, 7.2M parameters. It reads the same stored layers and the ego state. Each candidate is one token built from its waypoints only: per step, normalised x and y, heading, speed and acceleration, through Fourier features and a 2-layer MLP. There is no attention between candidates.
- **Output and loss:** one logit each for NC, DAC, TTC, EP and C, trained with binary cross-entropy on the true (soft) sub-scores. EP is left out of the loss where NC × DAC is 0. The predicted PDMS is the v1.1 formula over the predicted sub-scores.
- **Selection:** the candidate with the highest predicted PDMS, unless it is at most δ above the single path, which is then kept.
- **Training:** AdamW, learning rate 1e-4, weight decay 0.01, dropout 0.1, 128 scenes per step, 1,000 warm-up steps then cosine, 20 epochs. Epoch and δ (from 0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1) are chosen on 10 of the 101 RL drives, which are held out of selector training: 70,889 scenes train, 9,737 are held out.
- **Cross-fitting:** the training drives are split in two halves. A path generator is trained on each half with the contender's configuration, recipe and update count, and makes the candidates for the other half's RL scenes. The *in-fold* control trains on the deployed generator's own candidates instead.
- **Adoption rule:** the cross-fitted seed-0 selector is adopted if its navdev score exceeds the single path's (point estimate). A gain is claimed only if the interval excludes 0.

**Cross-fitted seed-0 selector on navdev:**

| Contender | Single path | Selected | Selected − single (drives) | Best of 7 | Scenes switched | Wins / losses / ties | Epoch, δ | Half-data generators, single path |
|---|---|---|---|---|---|---|---|---|
| A/RL4 | 88.09 | 87.73 | −0.36 (−1.07 to +0.53) | 90.42 | 29.2% | 80 / 78 / 59 | 5, 0.03 | 81.69 / 81.29 |
| A/RL6 | 87.57 | 87.70 | +0.13 (−0.01 to +0.48) | 90.76 | 4.3% | 15 / 11 / 6 | 12, 0.1 | 86.04 / 86.13 |
| B/RL4 | 85.30 | 84.87 | −0.43 (−0.60 to −0.03) | 89.98 | 11.0% | 25 / 31 / 26 | 17, 0.05 | 83.24 / 84.61 |
| B/RL6 | 86.74 | 84.87 | −1.87 (−2.40 to −0.73) | 91.10 | 26.2% | 71 / 81 / 43 | 10, 0.03 | 83.07 / 83.72 |
| C/RL4 | 87.28 | 86.89 | −0.40 (−1.16 to +0.10) | 91.55 | 23.6% | 62 / 79 / 34 | 7, 0.03 | 82.68 / 79.42 |
| C/RL6 | 87.43 | 87.17 | −0.26 (−0.44 to −0.01) | 91.81 | 2.6% | 4 / 8 / 7 | 7, 0.1 | 86.06 / 85.24 |
| D/RL6 | 82.65 | 80.48 | −2.16 (−3.95 to −1.32) | 92.20 | 46.2% | 146 / 141 / 56 | 8, 0.02 | 79.97 / 77.92 |
| D/RL4 (no RL) | 77.10 | 83.13 | +6.02 (+2.70 to +7.78) | 92.28 | 84.9% | 324 / 198 / 109 | 10, 0 | 72.51 / 72.01 |

**All variants, selected minus single path on navdev:**

| Variant | A/RL4 | A/RL6 | B/RL4 | B/RL6 | C/RL4 | C/RL6 | D/RL6 | D/RL4 (no RL) |
|---|---|---|---|---|---|---|---|---|
| cross-fitted, seed 0 (decides adoption) | −0.36 | +0.13 | −0.43 | −1.87 | −0.40 | −0.26 | −2.16 | +6.02 |
| cross-fitted, seed 1 | −0.37 | +0.27 | +0.06 | −0.64 | −0.47 | −0.18 | −2.62 | +5.90 |
| in-fold candidates | −0.21 | +0.14 | +0.48 | −1.09 | −0.01 | +0.01 | +1.34 | +5.41 |
| direct PDMS target | −0.55 | −0.05 | −0.17 | −0.30 | −0.66 | −0.00 | −1.57 | +5.28 |
| + listwise term | 0.00 | +0.22 | +0.12 | +0.01 | −0.36 | −0.00 | −3.18 | +4.77 |
| + imitation output | −1.55 | +0.13 | −0.18 | −1.10 | −0.40 | 0.00 | −1.18 | +6.62 |
| + boundary paths | −0.38 | +0.14 | +0.07 | −1.61 | −1.54 | −0.79 | −2.32 | +4.75 |

**Variants.** *Direct PDMS target:* one output trained on the PDMS itself. *Listwise term:* KL between softmaxes of the true and predicted PDMS over the scene's candidates, weight 0.25. *Imitation output:* a sixth output trained towards softmax(−mean distance to the logged path / 1 m), entering the selection with exponent 0.1. *Boundary paths:* 4 extra training candidates per scene, perturbations of the logged path on both sides of the drivable-area and collision limits ([`boundary_paths.py`](../../pilot_sft/heads/boundary_paths.py)).

**Outcome.**
- On the seven generators with RL (49 selectors), no interval lies above 0. The seed-0 selector was adopted for A/RL6 only, with no gain claimed. On navtest it changed A/RL6 by +0.03 (−0.07 to +0.11).
- On the generator without RL (D/RL4), all 7 selectors gained, +4.75 to +6.62, every interval above 0. On navtest the adopted one gained +3.47 (+2.69 to +4.18), from 81.31 to 84.77, which is still below H1 (−0.83, −1.63 to −0.08).
- Between the single path and best of 7 there are 2.33 to 4.68 points on navdev for A, B and C with RL, and 9.55 for D/RL6. The selectors did not close this gap.

**Rehearsal.** A run of the same chain on A (configuration A1) without RL, used for no choice: single path 81.43, selected 82.77, +1.35 (+0.48 to +3.65). With boundary paths 83.51, +2.08 (+0.93 to +5.15). Boundary against base: +0.74 (−0.30 to +2.10).

**In-fold against cross-fitted candidates**, PDMS of the selected path on navdev:

| Contender | In-fold | Cross-fitted | Difference (drives) |
|---|---|---|---|
| A/RL4 | 87.88 | 87.73 | +0.15 (−0.83 to +0.85) |
| A/RL6 | 87.71 | 87.70 | +0.01 (−0.79 to +0.60) |
| B/RL4 | 85.78 | 84.87 | +0.91 (+0.18 to +1.29) |
| B/RL6 | 85.66 | 84.87 | +0.79 (−0.31 to +1.35) |
| C/RL4 | 87.27 | 86.89 | +0.39 (−0.11 to +1.14) |
| C/RL6 | 87.44 | 87.17 | +0.26 (+0.02 to +0.44) |
| D/RL4 (no RL) | 82.51 | 83.13 | −0.61 (−1.75 to +1.80) |
| D/RL6 | 83.99 | 80.48 | +3.50 (+2.56 to +4.40) |
| **Seven generators with RL, pooled (post hoc)** | | | **+0.86 (+0.47 to +1.07)** |

After RL, training on the deployed generator's own candidates scored higher than cross-fitting. The pooling was defined after the pattern was seen. It did not produce a selector with an interval above 0 either.

Interpretation (not tested): the generators trained on half of the data score 1.4 to 6.6 points below the deployed RL-tuned one on navdev, so cross-fitted candidates differ from the ones the selector meets when deployed.

Sources: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`selectors`, `selector_halves`, `methods.selector_*_adoption`, `final_system`), [heads_infold_vs_xfit](../navsim_eval/results/heads_infold_vs_xfit_2026-11-28.json), [heads_selector_rehearsal_pair](../navsim_eval/results/heads_selector_rehearsal_pair_2026-11-21.json). How many off-road single paths have a drivable alternative among the candidates, before RL: [heads_dac_headroom](../navsim_eval/results/heads_dac_headroom_2026-11-20.json).

### 7.9 The registered final system, chosen on navdev

**Rule.** The contender with the highest navdev PDMS of its system path: the selected path where the selector was adopted, the single path otherwise. The choice was recorded before any navtest score of this stage. Each contender was then scored once on navtest.

| Contender | Deployed weights | Selector used | navdev | A/RL4 minus it, navdev | navtest (drives) | A/RL4 minus it, navtest |
|---|---|---|---|---|---|---|
| A/RL4 | `a3-rlfull4` rl_2500 | no | 88.09 | (chosen) | **88.83** (87.37 to 90.46) |  |
| A/RL6 | `a3-rlfull6` rl_3000 | yes | 87.70 | +0.39 (−0.87 to +1.52) | **88.70** (87.32 to 90.23) | +0.13 (−0.35 to +0.68) |
| C/RL6 | `c-r152-rlfull6` rl_4500 | no | 87.43 | +0.66 (−1.34 to +4.02) | **89.50** (88.28 to 90.87) | −0.67 (−1.25 to −0.08) |
| C/RL4 | `c-r152-rlfull4` rl_2500 | no | 87.28 | +0.81 (−1.65 to +2.30) | **89.21** (87.98 to 90.60) | −0.38 (−0.91 to +0.23) |
| B/RL6 | `b-r153-rlfull6` rl_6000 | no | 86.74 | +1.35 (−0.94 to +2.68) | **87.96** (86.59 to 89.45) | +0.87 (+0.20 to +1.53) |
| B/RL4 | `b-rlfull4` rl_1000 | no | 85.30 | +2.79 (−0.34 to +5.25) | **88.22** (86.81 to 89.81) | +0.61 (+0.08 to +1.12) |
| D/RL4 | `d` epoch_5 | yes | 83.13 | +4.96 (+3.39 to +7.34) | **84.77** (83.39 to 86.26) | +4.06 (+3.13 to +5.06) |
| D/RL6 | `d-r153-rlfull6` rl_3000 | no | 82.65 | +5.44 (+2.68 to +6.92) | **86.29** (84.72 to 88.08) | +2.54 (+1.98 to +3.07) |

Sub-scores on navtest (× 100):

| System | PDMS | NC | DAC | TTC | EP | C |
|---|---|---|---|---|---|---|
| H1, text output | 85.61 | 98.25 | 94.28 | 93.93 | 79.70 | 100.00 |
| A/RL4 | 88.83 | 98.12 | 96.69 | 94.83 | 83.58 | 99.73 |
| A/RL6 | 88.70 | 97.88 | 96.85 | 94.16 | 83.78 | 99.95 |
| B/RL4 | 88.22 | 98.04 | 96.31 | 94.61 | 82.78 | 99.97 |
| B/RL6 | 87.96 | 98.21 | 96.25 | 93.84 | 82.97 | 99.98 |
| C/RL4 | 89.21 | 98.42 | 96.88 | 95.31 | 83.55 | 100.00 |
| C/RL6 | 89.50 | 98.35 | 97.21 | 94.68 | 84.45 | 99.96 |
| D/RL4 | 84.77 | 96.79 | 94.58 | 90.33 | 81.43 | 99.88 |
| D/RL6 | 86.29 | 97.47 | 95.41 | 93.40 | 80.81 | 99.95 |

**Outcome.** A/RL4 was chosen and scores **88.83** on navtest, +3.23 (+2.43 to +4.10) over H1. On navdev it was not clearly ahead of A/RL6, B or C. On navtest C/RL6 scored 0.67 higher (+0.08 to +1.25). All systems are one training seed.

Source: [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`final_system`).

### 7.10 Seed replication of the two leading contenders

**Question.** Does the order of A/RL4 and C/RL6 hold over training seeds?

**Setup.** Post hoc: prompted by C/RL6's navtest lead. Seeds 1 and 2 of the whole pipeline for both contenders: supervised training with seed s, long RL with RL seed s from seed 0's start epoch under the same continuation rule, checkpoint chosen on navdev, navtest scored once per seed.

| Contender | Seed | Chosen update | navdev | navtest |
|---|---|---|---|---|
| A/RL4 | 0 | 2,500 of 5,000 | 88.09 | 88.83 |
| A/RL4 | 1 | 4,500 of 5,000 | 84.84 | 86.06 |
| A/RL4 | 2 | 4,000 of 5,000 | 85.06 | 88.46 |
| **A/RL4, mean (SD)** | | | 86.00 (1.82) | **87.79** (1.50) |
| C/RL6 | 0 | 4,500 of 5,000 | 87.43 | 89.50 |
| C/RL6 | 1 | 4,500 of 5,000 | 87.05 | 89.01 |
| C/RL6 | 2 | 13,500 of 15,000 | 88.89 | 90.43 |
| **C/RL6, mean (SD)** | | | 87.79 (0.97) | **89.65** (0.72) |

| C/RL6 minus A/RL4 | Difference | Interval (drives and seeds) |
|---|---|---|
| navtest | **+1.86** | +0.35 to +3.55 |
| navdev | +1.79 | −1.43 to +4.21 |

**Outcome.** C/RL6 is above A/RL4 on navtest when seeds are resampled too. A/RL4 had been chosen on one seed whose navdev score (88.09) is about 3 points above its other two. Later work uses C/RL6, a choice made after seeing these navtest scores.

Seed 2 of C/RL6 is the only one of the six runs whose last save was its best after 5,000 and after 10,000 updates, so it ran three rounds. Its navdev single path:

| From update | +0 | +500 | +1,000 | +1,500 | +2,000 |
|---|---|---|---|---|---|
| 0 | 80.75 | 85.31 | 84.42 | 86.58 | 85.62 |
| 2,500 | 87.09 | 86.52 | 87.10 | 86.86 | 86.37 |
| 5,000 | 87.41 | 88.47 | 86.89 | 88.40 | 87.68 |
| 7,500 | 87.73 | 87.53 | 88.15 | 88.83 | 87.14 |
| 10,000 | 88.86 | 87.29 | 88.33 | 87.35 | 88.11 |
| 12,500 | 87.57 | 88.41 | 88.89 | 87.35 | 87.75 |
| 15,000 | 87.58 |  |  |  |  |

Training statistics of this run, means over all sampled paths:

| | Updates 1–2,500 | 5,001–7,500 | 12,501–15,000 |
|---|---|---|---|
| Mean reward (PDMS / 100) | 0.889 | 0.917 | 0.930 |
| NC | 0.986 | 0.989 | 0.990 |
| DAC | 0.957 | 0.976 | 0.982 |
| TTC | 0.944 | 0.953 | 0.956 |
| EP | 0.854 | 0.887 | 0.905 |
| Share of groups with 8 equal rewards | 0.270 | 0.339 | 0.385 |

Seeds 0 and 1 were later also continued from 5,000 to 15,000 updates with unchanged settings. Mean navdev score of five saves:

| Seed | Saves 3,000–5,000 | 8,000–10,000 | 13,000–15,000 |
|---|---|---|---|
| 0 | 86.64 | 86.64 | 87.68 |
| 1 | 86.72 | 87.23 | 87.36 |
| 2 | 86.85 | 88.10 | 88.00 |

**Training scenes against held-out scenes** (seed 2, 4,000 of its own RL scenes): single-path PDMS 88.51 before RL, 94.39 at 2,500 updates, 95.48 at 7,500, 95.68 at 15,000, and 95.91 for the weight average of saves 13,000–15,000. The same weight average scores 88.58 on navdev.

Sources: [heads_r20_seed_replication](../navsim_eval/results/heads_r20_seed_replication_2026-11-29.json), [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json) (`rl.c-r152-l12-18-24-s2-rlfull6`). Not in a result JSON: the 15,000-update continuations ([MODELS.md](../../pilot_sft/MODELS.md), [STATUS.md](../archive/STATUS.md)) and the training-scene check ([the plan, rule R24](../archive/HEADS_PLAN.md)).

### 7.11 Getting more from flow matching with RL6

From here on every experiment is on C/RL6, is judged on navdev at 2 steps, and was designed after the navtest scores of section 7.10 were known. The navdev numbers of this subsection come from [the plan](../archive/HEADS_PLAN.md) and [MODELS.md](../../pilot_sft/MODELS.md). The candidates' final values are also in the result file of section 7.13.

**a) Weight averages and a first path ensemble.**

| Seed | Saves averaged | Weight average | Mean of those saves | Best of them |
|---|---|---|---|---|
| 2 | 9,000–15,000 (13) | 88.55 | 87.96 | 88.89 |
| 2 | 13,000–15,000 (5) | 88.58 | 88.00 | 88.89 |
| 0 | 3,000–5,000 (5) | 86.89 | 86.64 | 87.43 |
| 0 | 13,000–15,000 (5) | 88.15 | 87.68 | 88.66 |
| 1 | 3,000–5,000 (5) | 86.82 | 86.72 | 87.05 |
| 1 | 13,000–15,000 (5) | 88.01 | 87.36 | 87.98 |

The weight average scored above the average of its saves in all six cases, by 0.10 to 0.65 points. Against the best of its saves it was lower in five cases and 0.03 higher in one. From here on every RL run is represented by the average of its last five saves, so no save is picked by its navdev score. The per-scene mean of the three seeds' paths, at their chosen single saves, scored 89.21.

**b) RL settings screen.** Eight runs of 2,500 updates from seed 0's save at 5,000 updates (navdev 86.81), a 2^(4−1) fractional factorial design. Response: navdev of the weight average over saves 1,500 to 2,500. "Informative" leaves out the 27,629 RL scenes (34.3%) where all 7 candidates of C/RL6 seed 0 scored 1.0.

| Run | Learning rate | BC weight | SDE noise a | RL scenes | navdev |
|---|---|---|---|---|---|
| 1 (plain continuation) | 1e-5 | 11.74 | 0.7 | all | 86.79 |
| 2 | 3e-5 | 11.74 | 0.7 | informative | 87.69 |
| 3 | 1e-5 | 2.93 | 0.7 | informative | 87.88 |
| 4 | 3e-5 | 2.93 | 0.7 | all | 86.99 |
| 5 | 1e-5 | 11.74 | 1.0 | informative | 87.38 |
| 6 | 3e-5 | 11.74 | 1.0 | all | 87.11 |
| 7 | 1e-5 | 2.93 | 1.0 | all | 86.98 |
| 8 | 3e-5 | 2.93 | 1.0 | informative | 84.11 |

| Change | Main effect | Interval (drives) |
|---|---|---|
| Learning rate 3e-5 instead of 1e-5 | −0.78 | −1.68 to +0.54 |
| A quarter of the BC weight | −0.75 | −2.37 to +0.07 |
| SDE noise 1.0 instead of 0.7 | −0.94 | −1.61 to −0.37 |
| Informative scenes only | −0.20 | −1.06 to +1.43 |

The three two-factor contrasts, used as the measure of noise, were −1.10, −0.79 and −0.95. The rule asked for a main effect of at least +0.5 that is larger than every contrast. **Nothing was adopted.**

**c) Informative scenes alone** (`-scn`). Post hoc, because runs 2, 3 and 5 were the best of the screen. Each seed continued from its average of saves 13,000–15,000 for 5,000 updates.

| Seed | Average | Before | Difference (drives) |
|---|---|---|---|
| 2 | 88.42 | 88.58 | −0.17 (−0.68 to +0.23) |
| 0 | 88.23 | 88.15 | +0.09 (−0.32 to +0.47) |
| 1 | 87.99 | 88.01 | −0.02 (−1.62 to +1.07) |

No clear difference for any seed.

**d) More RL scenes** (`-xs`). NAVSIM metric caches were built for the v1-hard scenes outside navtrain: 141,766 of 155,507 could be built, so RL had 222,392 scenes. Seed 2, 10,000 updates (about 1.4 passes): 88.00 against 88.58, −0.58 (−1.39 to +0.61), no clear difference. The pre-set bar for running the other seeds was +0.3, so they did not run.

**e) More RL scenes, filtered** (`-xf`). The difficulty filter that defines navtest (constant velocity ≤ 0.8, logged human path ≥ 0.8) was applied to the new scenes. 14.70% pass. In 71.00% constant velocity scores over 0.8, and in 20.94% the logged path scores under 0.8. Of 10,000 navtrain scenes, 94.38% pass. RL scenes: 80,626 + 20,840 = 101,466. 10,000 updates.

| Seed | Average of saves 8,000–10,000 | Before | Difference (drives) | navdev collision scenes |
|---|---|---|---|---|
| 2 | 89.06 | 88.58 | **+0.47 (+0.03 to +1.33)** | 14, before 16 |
| 0 | 88.58 | 88.23 | +0.34 (−0.55 to +1.23) | 17, before 19 |

Seed 2's interval excludes 0; seed 0's does not. No result exists for seed 1.

**f) Collision penalty in the reward** (`-nc`). The seed-2 run of (e) with the reward PDMS − 0.5 × (1 − NC): 88.86 against 89.06, −0.19 (−0.60 to +0.28), and 15 collision scenes against 14 (+0.13 percentage points, 0.00 to +0.45). **The penalty did not lower collisions.**

**g) Distillation of an ensemble into one model.** The teacher is the 7-model ensemble of section 7.12: its paths on all 236,133 training scenes. The student is seed 2's average of saves 13,000–15,000, trained with the supervised flow loss on the teacher's paths for 4 epochs: batch 256, learning rate 2e-5, 200 warm-up steps then cosine, weight decay 0.01, training seed 0 ([`distill.py`](../../pilot_sft/heads/distill.py)). The last epoch was fixed as the candidate. It scores 89.27 on navdev with 17 collision scenes:

| Student minus | Difference (drives) |
|---|---|
| its start (88.58) | +0.68 (−0.01 to +1.99) |
| seed 2 with filtered scenes (89.06) | +0.21 (−0.75 to +1.55) |
| the teacher (89.32) | −0.06 (−0.59 to +0.83) |

None of the three is a clear difference.

### 7.12 Ensembles

An ensemble here is the per-scene mean of the waypoints of several separately trained models' single paths. Both were decided on navdev by a rule registered before their own scores, then scored once on navtest.

| Ensemble | Members | navdev | navtest (drives) | Collision scenes |
|---|---|---|---|---|
| 3 models (first final pick) | one weight average per seed, the higher on navdev: seed 0 `-scn`, seeds 1 and 2 at 15,000 updates | 89.08 | 90.89 (89.93 to 91.99) | 221 (1.82%) |
| 7 models (second final pick) | seeds 0 and 1: 15,000 updates and `-scn`; seed 2: 15,000 updates, `-scn` and `-xs`. Averaged within each seed first, then over seeds | 89.32 | 91.03 (90.11 to 92.08) | 227 (1.87%) |

| Difference on navtest (drives) | 3 models | 7 models |
|---|---|---|
| minus H1 (85.61) | +5.28 (+4.50 to +6.08) | +5.42 (+4.57 to +6.26) |
| minus A/RL4 (88.83) | +2.06 (+1.30 to +2.77) | +2.19 (+1.40 to +2.95) |
| minus C/RL6 seed 0 (89.50) | +1.39 (+0.86 to +1.90) | +1.53 (+0.96 to +2.07) |
| minus C/RL6 seed 2, save 13,500 (90.43) | +0.46 (+0.24 to +0.68) | +0.60 (+0.34 to +0.84) |
| minus the 3-model ensemble (90.89) | | +0.13 (+0.01 to +0.25) |

On navdev the 7-model ensemble was +0.24 (−0.34 to +1.02) over the 3-model one. Between the two, the 3-model rule was repeated with the `-xs` run as an extra candidate. The pick stayed the same, so no new navtest score was taken.

Sources: [heads_r22_final_pick](../navsim_eval/results/heads_r22_final_pick_2026-12-01.json), [heads_r26_final_pick](../navsim_eval/results/heads_r26_final_pick_2026-12-01.json); scripts [`final_pick.py`](../../pilot_sft/heads/final_pick.py), [`r26_pick.py`](../../pilot_sft/heads/r26_pick.py).

### 7.13 The single model

**Question.** Which single set of weights should later work build on?

**Rule, registered before the results of `-xf`, `-nc` and the distillation.** Among all candidates that are one set of weights, the highest navdev PDMS. Candidates within 0.20 of it tie, and among those the fewest navdev collision scenes wins, then fewer RL updates. Then navtest once.

| Candidate | navdev PDMS | navdev collision scenes (of 743) |
|---|---|---|
| **Seed 2 soup (the pick)** | 89.46 | 14 (1.88%) |
| Seed 2, distilled from the 7-model ensemble | 89.27 | 17 (2.29%) |
| Seed 2, filtered scenes (`-xf`) | 89.06 | 14 (1.88%) |
| Seed 2, collision penalty (`-nc`) | 88.86 | 15 (2.02%) |
| Seed 2, RL6 at 15,000 updates | 88.58 | 16 (2.15%) |
| Seed 2, informative scenes (`-scn`) | 88.42 | 19 (2.56%) |
| Seed 0, informative scenes (`-scn`) | 88.23 | 19 (2.56%) |
| Seed 0, RL6 at 15,000 updates | 88.15 | 20 (2.69%) |
| Seed 1, RL6 at 15,000 updates | 88.01 | 15 (2.02%) |
| Seed 2, all new scenes (`-xs`) | 88.00 | 19 (2.56%) |
| Seed 1, informative scenes (`-scn`) | 87.99 | 16 (2.15%) |

The soup (section 6, step 4) had the highest PDMS. The distilled student was within the tie band and had more collision scenes, so the soup was chosen.

**navtest, scored once:** 90.94 PDMS (90.00 to 92.02), 218 collision scenes (1.79%), 237 off-road scenes (1.95%), 3.71% of scenes at 0. Sub-scores: NC 98.10, DAC 98.05, TTC 94.29, EP 87.38, C 99.99.

| Soup minus | PDMS (drives) | Collision scenes, percentage points (drives) |
|---|---|---|
| 7-model ensemble (91.03) | −0.08 (−0.30 to +0.13) | −0.07 (−0.25 to +0.09) |
| 3-model ensemble (90.89) | +0.05 (−0.18 to +0.28) | −0.02 (−0.20 to +0.13) |
| A/RL4 (88.83) | +2.11 (+1.35 to +2.82) | +0.02 (−0.23 to +0.28) |
| H1 (85.61) | +5.34 (+4.50 to +6.19) | +0.13 (−0.24 to +0.49) |

**Outcome.** The single model shows no clear difference from either ensemble in PDMS or collisions and is 5.34 points above H1. Its collision share shows no clear difference from H1's.

Sources: [heads_r28_single_pick](../navsim_eval/results/heads_r28_single_pick_2026-12-02.json), [heads_r32_navtest_all](../navsim_eval/results/heads_r32_navtest_all_2026-12-02.json) (scene counts), script [`single_pick.py`](../../pilot_sft/heads/single_pick.py).

### 7.14 Compute used

Up to 2026-11-29, before the runs of section 7.11 b to g: 62 path-generator training runs, 60 RL runs with 161,700 updates, 58 selectors.

| Part | RTX 4090 hours |
|---|---|
| Long RL stages (7.7) | 72.8 |
| Selectors (7.8) | 37.5 |
| First training runs and seeds (7.1, 7.3) | 34.7 |
| Tuning runs (7.6) | 25.4 |
| Continuity series (7.2) | 22.3 |
| Seed replication (7.10) | 19.4 |
| Matched RL stage (7.5) | 14.6 |
| RL recipe search (7.4) | 5.1 |
| **Total stated in the source** | **232.7** |

The parts sum to 231.8. An RL update took about 1.65 s in the later runs, so 10,000 updates take about 4.6 hours. Sources: [STUDY_HISTORY](../archive/STUDY_HISTORY_2026-11-19_to_30.md), [the plan](../archive/HEADS_PLAN.md) (R24). The number of RL runs, updates and selectors agrees with [heads_aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json).

---

## 8. What did not work

| Tried | Result | Split | Section |
|---|---|---|---|
| Generation instead of regression, before RL | no clear difference for A and B; C and D below regression | navtest, 3 seeds | 7.3 |
| Path generator instead of H1's text output, without RL | −0.93 to −2.69 for the five comparison configurations, all intervals below 0 | navtest, seed 0 | 7.1 |
| Making masked-diffusion tokens more continuous (A2 to A4) | no single-path effect above seed noise; A3 −1.70 (−2.94 to −0.09) over 3 seeds | navtest | 7.2 |
| Bins of 0.25 m | best of 6 −2.12 (−2.58 to −1.64) | navtest, seed 0 | 7.2 |
| GRPO advantage divided by the group SD, without a BC term (RL0 to RL3, RL7) | mean change −0.95 to −9.40 | navdev, seed 0 | 7.4 |
| The same with the BC term (RL5) | mean change −4.50 | navdev, seed 0 | 7.4 |
| Long RL without the BC term (RL4) on D and on B's noise-target configuration | 77.10 to 20.83 (D), 79.34 to 63.33 (B) after 5,000 updates | navdev, seed 0 | 7.7 |
| Anchored diffusion's own top choice | below A by 5.09 (RL6) and 5.79 (RL4) | navtest, 3 seeds | 7.5 |
| Learned selectors on RL-tuned generators | 49 selectors, none with an interval above 0 | navdev | 7.8 |
| Higher learning rate, weaker BC term, more exploration noise | nothing adopted; all three point estimates negative | navdev, seed 0 | 7.11 b |
| Skipping scenes where all candidates are perfect | −0.17, +0.09, −0.02 on three seeds, no clear difference | navdev | 7.11 c |
| 141,766 more RL scenes, unfiltered | −0.58 (−1.39 to +0.61) | navdev, seed 2 | 7.11 d |
| Collision penalty of 0.5 in the reward | 15 collision scenes against 14; PDMS −0.19 (−0.60 to +0.28) | navdev, seed 2 | 7.11 f |
| Reducing collisions by any step up to the single model | 1.79% against H1's 1.66%, no clear difference | navtest | 7.13 |

---

## 9. Caveats and known limits

**Selection on navtest**
- H1 was chosen on navtest among about 15 supervised runs.
- The comparison's final system (A/RL4, 88.83) was chosen on navdev before any navtest score of that stage.
- Everything from section 7.10 on is post hoc with respect to navtest. Flow matching with long RL was continued after its navtest scores were seen, including 90.43 for one save of seed 2. The soup is built from that seed.
- The single model is the third final pick scored on navtest (90.89, 91.03, 90.94). Each was decided on navdev and scored once, but each rule was registered after earlier navtest scores were known.

**navdev is small**
- 743 scenes from 11 drives. One collision scene is 0.13 percentage points. The collision differences in section 7.11 e and f are 1 or 2 scenes.
- Choosing the best of many saves on navdev overstates it by 0.61 points on average (7.7).

**Seeds**
- B and C have one seed in the matched RL stage. All eight contenders have one seed in the long stage. The continuity series has one seed per configuration except A1 and A3.
- The single model exists for training seed 2 only. Seed 2 had the highest score of the three seeds on navdev and navtest.
- Paired intervals for single-seed runs resample drives only and do not contain training noise.

**Comparison design**
- "Change from before RL" compares the RL result with the supervised model at its own navdev-chosen epoch. For A, B and D that is not the epoch RL started from (15 against 20, 20 against 10, 10 against 5).
- The RL recipe was chosen on A and D only. B and C were run with it untuned.
- H1 was trained on the same 236,133 scenes as the path generators, so the stored features of training scenes are in-sample. The RL scenes were also supervised training scenes.

**Missing from the repository**
- navtest scores of the tuned supervised configurations of B and D, and of C with logit-normal times.
- Result JSONs for the RL settings screen, the runs `-scn`, `-xs`, `-xf`, `-nc`, the distillation and the weight averages. Their navdev values are in [MODELS.md](../../pilot_sft/MODELS.md) and [the plan](../archive/HEADS_PLAN.md).
- The per-run step sweeps and timing files.
- The script that wrote the filter scores for `-xf` (`filter_scores.jsonl`: one line per scene with `token`, `navtrain`, `human` and `cv`, the PDMS of the logged and of the constant-velocity path). [`rl_screen.py`](../../pilot_sft/heads/rl_screen.py) only reads that file.

**Result files**
- The final-pick files list `driving_direction_compliance` among the causes of zero scores. It has weight 0 in NAVSIM v1.1's PDMS, and scenes with that sub-score at 0 can score above 0 ([RL_PLAN.md](../archive/RL_PLAN.md), section 1).

---

## 10. How to reproduce, including on features of another base model

The commands below follow the ones the project's job generators write ([`driver.py`](../../pilot_sft/heads/driver.py), [`rl_screen.py`](../../pilot_sft/heads/rl_screen.py)), with shortened paths. Two Python environments are needed: `$PY` with PyTorch, transformers and peft, and `$NAVSIM_PY`, the NAVSIM v1.1 devkit's Python 3.9 environment.

```bash
H=$NAVSIM_EXP_ROOT/heads       # all runs go here
C=<feature cache root>         # holds train/, dev/, navtest/
VIEWS=<folder with the v1-hard-p12 and v1-nt-p12 views>
cd <repo>
```

### 10.1 Features

```bash
for split in train dev; do
  $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter <H1 run>/adapter \
      --view $VIEWS/v1-hard-p12 --split $split --out $C/$split --layers 12,18,24
done
$PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter <H1 run>/adapter \
    --navtest <navtest_inputs.json> --out $C/navtest --layers 12,18,24
```

An interrupted extraction resumes when the command is repeated.

### 10.2 Supervised training (step 1 of section 6)

```bash
$PY pilot_sft/heads/train_head.py --cache $C --kind flow --layers 12,18,24 \
    --out $H/c-r152-l12-18-24-s2 --epochs 20 --seed 2 --time-sampling beta --resume
```

Batch 256, learning rate 1e-4, weight decay 0.01, 1,000 warm-up steps, width 384, depth 12 and start noise 0.1 are the defaults. For the other methods use `--kind masked`, `ddim`, `anchor` or `regression`, with the flags of section 4.3 for A, `--target` and `--schedule` for B, `--anchors` and `--anchor-trunc` for D.

### 10.3 RL (step 2)

The reward service runs beside the trainer and needs a NAVSIM metric cache for the RL scenes. navtrain's cache is built with NAVSIM's `run_metric_caching.py` (`STEP=cache SPLIT=navtrain` of [`navsim_score.sbatch`](../../scripts/anvil/navsim_eval/navsim_score.sbatch)). The service also needs NAVSIM's usual environment variables (`NAVSIM_DEVKIT_ROOT`, `OPENSCENE_DATA_ROOT`, `NUPLAN_MAPS_ROOT`, `NUPLAN_MAP_VERSION`).

```bash
PYTHONPATH=<repo> $NAVSIM_PY pilot_sft/heads/pdm_server.py serve \
    --cache $NAVSIM_EXP_ROOT/metric_cache_navtrain_v1 --workers 12 --port 47411 &

$PY pilot_sft/heads/rl_head.py --run $H/c-r152-l12-18-24-s2 --weights epoch_10 \
    --out $H/c-r152-l12-18-24-s2-rlfull6 --cache $C/train --rl-scenes $VIEWS/v1-nt-p12 \
    --steps 2 --scale 2 --lr 1e-5 --kl-beta 0 --g 8 --scenes-per-update 32 \
    --adv dr --bc-balance 1 --lp-sd-floor 0.1 --seed 2 --updates 15000 --save-every 500 --resume

$PY pilot_sft/heads/rl_screen.py average --run $H/c-r152-l12-18-24-s2-rlfull6 --lo 13000 --hi 15000
```

`rl_head.py --cache` defaults to H1's feature folder. Pass it explicitly for any other features. The original run was made in three rounds of 5,000 updates resumed from the checkpoint; optimizer, schedule and sampling state carry over.

### 10.4 The four continuations (step 3)

All share this command. `<w>` is the BC weight measured in step 2 (`bc.weight` in its `run.json`):

```bash
$PY pilot_sft/heads/rl_head.py --run $H/c-r152-l12-18-24-s2-rlfull6 --weights avg_13000_15000 \
    --out $H/c-r152-l12-18-24-s2-rlfull6<suffix> --cache $C/train \
    --steps 2 --scale 2 --lr 1e-5 --kl-beta 0 --g 8 --scenes-per-update 32 \
    --adv dr --bc-weight <w> --lp-sd-floor 0.1 --sde-a 0.7 --seed 2 --save-every 500 --resume <extra>
```

| Suffix | `<extra>` | Caches served |
|---|---|---|
| `-scn` | `--rl-scenes $VIEWS/v1-nt-p12 --skip-tokens <all-perfect scenes> --updates 5000` | navtrain |
| `-xs` | `--rl-scenes $VIEWS/v1-hard-p12 --only-tokens <all cached scenes> --updates 10000` | navtrain and the two extra caches, comma-separated |
| `-xf` | `--rl-scenes $VIEWS/v1-hard-p12 --only-tokens <filtered scenes> --updates 10000` | the same three |
| `-nc` | as `-xf`, plus `--nc-penalty 0.5` | the same three |

Then average saves 3,000–5,000 (`-scn`) or 8,000–10,000 (the others) with `rl_screen.py average`.

The scene lists are text files with one token per line:
- **All-perfect scenes** (27,629): `rl_screen.py prepare`, from the scored candidates of C/RL6 seed 0 on the RL scenes.
- **Extra metric caches:** [`rl_split.py`](../../navsim_eval/rl_split.py) writes the scene filters and [`rl_extra_cache.sbatch`](../../scripts/anvil/helpers/rl_extra_cache.sbatch) builds the caches (CPU only). `rl_screen.py more-tokens` then lists every scene with a cache.
- **Filtered scenes** (101,466): `rl_screen.py filtered-tokens`, which needs `filter_scores.jsonl` (section 9).

### 10.5 Soup (step 4)

```bash
cd pilot_sft/heads && $PY - <<'PYEOF'
import os
import single_pick
h = os.path.join(os.environ["NAVSIM_EXP_ROOT"], "heads")
r = os.path.join(h, "c-r152-l12-18-24-s2-rlfull6")
single_pick.average_files(
    [f"{r}/avg_13000_15000.pt", f"{r}-scn/avg_3000_5000.pt", f"{r}-xs/avg_8000_10000.pt",
     f"{r}-xf/avg_8000_10000.pt", f"{r}-nc/avg_8000_10000.pt"],
    os.path.join(h, "c-r152-l12-18-24-s2-soup", "soup.pt"))
PYEOF
```

With the project's folder layout, `single_pick.py soup` does the same and finds the members itself.

### 10.6 Prediction and scoring

```bash
$PY pilot_sft/heads/predict_head.py --run $H/c-r152-l12-18-24-s2-soup --weights soup \
    --split navtest --cache $C/navtest --steps 2 --k 0
SPLIT=navtest bash scripts/desk/score_head_run.sh $H/c-r152-l12-18-24-s2-soup
```

For navdev use `--split navdev --cache $C/dev` and `SPLIT=navdev`. [`score_head_run.sh`](../../scripts/desk/score_head_run.sh) assumes the training workstation's folder layout and CPU pinning. It wraps NAVSIM's `run_pdm_score.py` with the agent `navsim_eval.precomputed_agent.PrecomputedTrajectoryAgent`. One navtest path set takes about 220 s on 12 threads ([EXPERIMENTS.md](../archive/EXPERIMENTS.md)).

### 10.7 What to change for another base model

- **Layers.** 12, 18 and 24 are the middle, three-quarter and last layer of a 24-layer model. Choose the corresponding indices. The feature width and the maximum token count are read from the cache.
- **Feature extraction.** `cache_features.py` builds H1's prompt, finds the image by its `<|vision_start|>` token and keeps everything after it. It reads the ego state back from the prompt text (`features.parse_ego`, prompt version `pilot_v1.2`). A base model with another prompt or tokenizer needs its own writer. The format to produce is in [`features.py`](../../pilot_sft/heads/features.py): per split `cache.json`, `feat_<layer>.u16`, `lengths.i32`, and `meta.jsonl` with `id`, the 19 ego numbers and `target_xy`.
- **Re-measure:** the BC weight (`--bc-balance 1` does it), and on navdev the epoch (5, 10, 15, 20) and the step count.
- **Can be reused:** the RL scene views, the metric caches and the filtered scene list, which do not depend on the base model. The all-perfect list was derived from C/RL6 seed 0's candidates on H1's features.
- **Hard-coded names.** `rl_screen.py`, `final_pick.py`, `r26_pick.py` and `single_pick.py` contain run names and folder paths of this study. For new runs use the plain commands above. [`d4_chain.py`](../../pilot_sft/heads/d4_chain.py) is a worked example: it replays steps 1 to 4 with every choice fixed on the features of another fine-tuned model (four camera frames).

### 10.8 Regenerating the comparison tables

| Output | Script |
|---|---|
| `heads_aggregate` | [`collect_results.py`](../../pilot_sft/heads/collect_results.py) |
| `heads_method_seeds` | [`method_seeds.py`](../../pilot_sft/heads/method_seeds.py) |
| `heads_confirmatory` | [`confirmatory.py`](../../pilot_sft/heads/confirmatory.py) |
| `heads_seed_pairs` | [`seed_pairs.py`](../../pilot_sft/heads/seed_pairs.py) |
| `heads_choice_optimism` | [`choice_optimism.py`](../../pilot_sft/heads/choice_optimism.py) |
| `heads_infold_vs_xfit` | [`infold_vs_xfit.py`](../../pilot_sft/heads/infold_vs_xfit.py) |
| `heads_by_command`, `heads_rl_by_command`, `heads_dac_headroom` | [`by_command.py`](../../pilot_sft/heads/by_command.py), [`rl_by_command.py`](../../pilot_sft/heads/rl_by_command.py), [`dac_headroom.py`](../../pilot_sft/heads/dac_headroom.py) |

They read the per-scene NAVSIM CSVs under `$NAVSIM_EXP_ROOT`, which are not in the repository. Unit tests are in `tests/data/test_head_*.py`.

---

## 11. Not done

- The filtered-scenes run for seed 1 was parked and has no result in the repository. The soup was built for seed 2 only, so the variation of the final recipe over training seeds is not measured.
- B and C with more than one seed in the matched RL stage.
- RL settings for B and D beyond the recipe search.
- Selectors for the models of section 7.11 and for the soup.
- A soup that includes the distilled student, and RL after distillation.
- No navtest scores are in the repository for the individual runs `-scn`, `-xs`, `-xf`, `-nc`, the plain weight averages and the distilled student.
- Training H1 and the path generator together. In this report H1 stays frozen. RL on the whole model is covered in [report 05](05_rl_speed_and_past_frames.md).
