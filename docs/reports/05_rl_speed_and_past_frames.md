# 05. Speed step, reinforcement learning against collisions, and past camera frames

**Scope.** The work recorded in [RL_PLAN.md](../archive/RL_PLAN.md) (2026-12-02 to 2026-12-14): where the model loses points on NAVSIM, the fixed speed step after the network, collision-aware reinforcement learning (RL) on the path generator and on the whole model, picking among several models' paths, the types of collision that remain, a small past-frame network that holds the plan back, and two tests of past camera frames. The second of these, **D4**, repeats the full training recipe with four camera frames.

**Status.** Finished. One part was prepared but never run: distilling the speed step into the weights (§5.3). Open items are in §12.

## 1. Key results

Rows are navtest (12,146 scenes), NAVSIM v1.1, unless marked navdev_all (1,990 development scenes). One training run per result. Intervals are 95%, resampling whole drives, paired by scene.

| Question | Result | Compared with | Outcome |
|---|---|---|---|
| Does driving the same path slower help? | Single model at 94% speed: 91.25 PDMS, 156 collision scenes | Same model at 100%: 90.94, 218 | +0.31 PDMS (+0.09 to +0.54), −0.51 pp collision scenes (−0.63 to −0.40). **94% was chosen after these navtest scores were seen.** Cross-validated gain: +0.13 and +0.38 on the two held-out halves |
| The default system | B0 at 94%: **91.43 PDMS, 156 collision scenes** | B0 at 100%: 90.98, 220 | +0.44 (+0.10 to +0.83), −0.53 pp (−0.74 to −0.35). Same post hoc choice. Cross-validated: +0.25 and +0.66 |
| Do 5,000 more updates of plain RL help (B0)? | 91.43 at 94% | Single model at 94%: 91.25 | +0.17 (−0.02 to +0.36): no clear difference |
| Does collision-aware RL on the path generator help (B1, B2, E1–E3)? | B1, B2 and E3 collide less and make less progress | Plain slowing at the same collision count | B1, B2 and E3 score below it; E1 is level with it |
| Does RL on the whole model help (C0)? | 90.65 PDMS, 264 collision scenes at 100% | Its control: 90.98, 228 | −0.33 (−0.71 to −0.02), +0.30 pp (+0.09 to +0.52): worse |
| Does picking among four models' paths help? (navdev_all) | Learned selector: 87.88, 45 | Default: 88.07, 40 | Not adopted; no navtest run |
| Does a small past-frame CNN that holds the plan back help? | 91.30, 155 | Default: 91.43, 156 | −0.12 (−0.28 to +0.03): no clear difference, after a gain on navdev_all |
| Do past frames help in short runs (D2)? (navdev_all, text paths) | 2 frames 79.80; 3 frames 79.43 | 1 frame: 80.14 | 2 frames −0.35 (−0.73 to +0.14); 3 frames −0.72 (−0.97 to −0.26) |
| Does the full recipe with four frames help (D4)? | **91.42, 148** at 94% | Default: 91.43, 156 | 0.00 (−0.53 to +0.49), −0.07 pp (−0.31 to +0.18): no clear difference |

Sources: [heads_r32_navtest_all](../navsim_eval/results/heads_r32_navtest_all_2026-12-02.json), [rl_step_e_navtest](../navsim_eval/results/rl_step_e_navtest_2026-12-04.json), [heads_speed_rule_cv](../navsim_eval/results/heads_speed_rule_cv_2026-12-02.json), [heads_rlb_matched](../navsim_eval/results/heads_rlb_matched_2026-12-02.json), [safety_wp2_matched_gap](../navsim_eval/results/safety_wp2_matched_gap_2026-12-12.json), [heads_rlc_c0_navtest](../navsim_eval/results/heads_rlc_c0_navtest_2026-12-02.json), [rl_step_f_selector](../navsim_eval/results/rl_step_f_selector_2026-12-05.json), [rl_step_h_cnn_navtest](../navsim_eval/results/rl_step_h_cnn_navtest_2026-12-05.json), [d2_minis](../navsim_eval/results/d2_minis_2026-12-04.json), [d4_navtest_final](../navsim_eval/results/d4_navtest_final_2026-12-14.json).

## 2. Definitions

### Data and measures

| Term | Meaning |
|---|---|
| navtest | NAVSIM's standard test split: 12,146 scenes from 44 drives. Used for reporting |
| navdev_all | Our development split: the 1,990 scorable scenes of dev-v2 (2,000 scenes from 11 drives that no training set contains) |
| navdev | The 743 navdev_all scenes that pass navtest's own filter: constant velocity scores PDMS ≤ 0.8 and the logged human path ≥ 0.8 |
| RL scenes | The 101,466 training scenes used for the RL runs here: the 80,626 of navtrain (NAVSIM's training split) plus 20,840 other training scenes that pass the same filter |
| PDMS | NAVSIM v1.1's score, shown ×100. Per scene: NC × DAC × (5 TTC + 5 EP + 2 C) / 12. This formula is recorded as exact on all 12,146 rows. Driving-direction compliance is reported by NAVSIM but is not a factor |
| NC, DAC, TTC, EP, C | No at-fault collision (0, 0.5 or 1; 0.5 is a hit on a static object), drivable-area compliance, time to collision within bound, ego progress, comfort |
| Collision scene | A scene with NC = 0. Scenes with NC = 0.5 are not counted ([navtest_summary.py](../../pilot_sft/heads/navtest_summary.py)) |
| Off-road scene | A scene with DAC = 0 |
| pp | Percentage points of the share of scenes |
| Drive-level bootstrap | 95% interval of the mean paired difference, resampling whole drives; 10,000 resamples, seed 0, in `navtest_summary.py` |
| ADE / FDE | Average / final distance in metres between the predicted and the logged path |

### Models and steps

| Name | Meaning | Run name |
|---|---|---|
| H1 | The supervised model: Qwen3.5-0.8B, LoRA rank 32 on the language model, vision encoder fully trained, v1-hard data (236,133 samples), 4 epochs, one front camera. Writes its path as text: 85.61 PDMS | `qwen35-0.8b-v1hard-p12-visfull-ep4` |
| Path generator | A 41M-parameter flow-matching network. It reads H1's stored hidden states (layers 12, 18, 24) and outputs 8 waypoints over 4 s. H1 stays frozen | `c-r152-l12-18-24-s2` (seed 2) |
| Soup | The uniform average of the weights of several training runs. The result is one model | |
| **Single model** | The starting point of this report: H1 plus the path generator whose weights average five RL runs of seed 2. 90.94 PDMS, 218 collision scenes. Chosen on navdev by rule R28 | `c-r152-l12-18-24-s2-soup` (`soup.pt`) |
| B0, B1, B2 | 5,000 more RL updates from the single model: the plain recipe (B0), with safety-first credit (B1), with a margin penalty added to B1 (B2). Weights: the average of saves 3,000–5,000 | `…-soup-b0`, `-b1`, `-b2` |
| C0 | RL on the whole model (H1 and the path generator together), 3,000 updates | `…-soup-c0` |
| E1, E2, E3 | B0's recipe with collision penalty 2; 10; and 10 plus B1's credit | `…-soup-e1`, `-e2`, `-e3` |
| Speed step *f* | A fixed step after the network. Each waypoint moves to the fraction *f* of its distance along the same path. The shape stays; the car is slower on it | `speed094` = 94% |
| **Default system** | H1 (frozen) + B0 + speed step 94%: 91.43 PDMS, 156 collision scenes | `rlb-b0-speed094` |
| D2 | Short runs of H1's recipe with 1, 2 and 3 camera frames | `d2-mini-f1`, `-f2`, `-f3` |
| **D4** | H1's full recipe with four camera frames (−1.5, −1.0, −0.5 and 0 s), then the default's whole post-training chain | `qwen35-0.8b-v1hard-pf4-p12-visfull-ep4`, `d4-c-r152-…` |
| R*nn*, steps A–H | Labels of decision rules and steps written before their runs, in [RL_PLAN.md](../archive/RL_PLAN.md) and [HEADS_PLAN.md](../archive/HEADS_PLAN.md) | |

**Name clash.** In [HEADS_PLAN.md](../archive/HEADS_PLAN.md), in the November entries of `STATUS.md` and in the `selector-d4-*` rows of [MODELS.md](../../pilot_sft/MODELS.md), "D4" is an unrelated path-generator contender (method D under RL recipe 4). In this report D4 is always the four-frame model.

How H1 was chosen is in [03_supervised_finetuning.md](03_supervised_finetuning.md). The path generator and its earlier RL are in [04_path_generators.md](04_path_generators.md).

## 3. Method and setup

### RL recipe shared by the runs here

| Setting | Value |
|---|---|
| Reward | NAVSIM v1.1 PDMS of each sampled path, from a local scoring server ([pdm_server.py](../../pilot_sft/heads/pdm_server.py)) |
| Samples | 8 paths per scene, 32 scenes per update, 2 generation steps, noise level a = 0.7, `--scale 2` |
| Advantage | Reward minus the mean of the scene's 8 rewards (Dr. GRPO). A scene whose 8 rewards are equal gives no gradient |
| Imitation term | The path generator's supervised loss on the logged paths. Its weight is measured once per chain, so that its gradient norm equals the RL term's at the start: 12.07 for the default's chain |
| Optimizer | AdamW, learning rate 1e-5, 50 warm-up updates, gradient clip 1.0 |
| Weights kept | Saves every 500 updates; the average of the last five is the result |
| Seeds | RL seed 2, one run per arm |

Code: [rl_head.py](../../pilot_sft/heads/rl_head.py) (trainer), [rl_screen.py](../../pilot_sft/heads/rl_screen.py) (job definitions, `B_ARMS`).

### How choices were made
- Each step's question and rule were written in `RL_PLAN.md` before its runs. The sections below say where the final decision departed from the registered rule.
- **From the afternoon of 2026-12-02, full navtest scores were used for decisions in steps B and C and for the speed step.** The registered rules used navdev. The choice of B0 over B1 and B2 and the 94% speed step are therefore post hoc on navtest. Steps F, H and D2 kept development scores as the gate.
- navtest paths were scored with NAVSIM's own v1.1 scorer on the cluster (Anvil, CPU). The training workstation (RTX 4090) gave the same numbers where both were run (for example the single model at 100% and D4 at 94%).

## 4. Where points are lost

**Question.** Which failures cost the single model its points, and has RL changed them?

**Setup.** The navtest loss of each scene is assigned to a cause. A scene at 0 loses everything to its cause. Any other scene loses its weighted share to TTC, progress or comfort.

| Lost points (navtest) | Single model (90.94) | H1, text output (85.61) |
|---|---|---|
| Collisions (scene at 0, plus 0.04 from half-scored hits on static objects) | 1.83 | 1.69 |
| Time to collision under 1 s | 1.56 | 1.60 |
| Off the drivable area (scene at 0) | 1.92 | 5.67 |
| Progress | 3.70 | 5.39 |
| Comfort | 0.00 | 0.00 |
| Total | 9.06 | 14.39 |

The listed causes sum to 9.01 and 14.35, slightly short of the recorded totals. Source: `RL_PLAN.md` §1 (no separate result file).

**Outcome.** Between H1 and the single model, off-road and progress losses fell. Collision and TTC losses stayed about the same.

**Collisions on the model's own RL scenes** (4,000 of them, seed 2's RL runs):

| Measure | Before RL | After RL |
|---|---|---|
| Scenes where the deterministic path collides | 0.54% | 0.15% |
| Sampled paths that collide during training | 1.6% | 0.9–1.0% |
| Scenes whose 8 rewards are all equal (no gradient) | 23% | 38–41% |

On navtest the single model's share of collision scenes is 1.79%. Source: `RL_PLAN.md` §2.

**Are there safe paths among the model's own samples?** (Step A2, navdev, [sample_safety.py](../../pilot_sft/heads/sample_safety.py).) For each of the single model's 14 navdev collision scenes, 8 paths were sampled:
- 3 of the 14 scenes have at least one collision-free sample.
- On average 7.7 of the 8 samples collide in those scenes.
- Over all 743 scenes, 2.19% of samples collide.

Source: `RL_PLAN.md` §4.

**Collision scenes by current speed** (navtest):

| Current speed | Scenes | Single model, 100% | Single model, 94% | B0, 94% (default) |
|---|---|---|---|---|
| Below 2 m/s | 2,539 | 54 (2.13%) | 46 (1.81%) | 45 (1.77%) |
| 2–6 m/s | 4,754 | 96 (2.02%) | 75 (1.58%) | 72 (1.51%) |
| 6–10 m/s | 3,885 | 57 (1.47%) | 28 (0.72%) | 31 (0.80%) |
| 10 m/s and above | 968 | 11 (1.14%) | 7 (0.72%) | 8 (0.83%) |

For the default, 117 of the 156 collision scenes are below 6 m/s. By the shape of the path, 102 are on straight paths (of 6,815 scenes), 34 on lane changes or curves (of 3,257) and 20 on turns (of 2,074). Source: [heads_speed_rule_cv](../navsim_eval/results/heads_speed_rule_cv_2026-12-02.json), field `where`.

## 5. The fixed speed step

### 5.1 First curve on the development split, and rule R31

**Question.** Does driving the single model's path slower along the same shape remove collisions, and at what cost?

**Setup.** Seven speeds, scored on navdev and navdev_all. Rule R31 was written after the navdev curve was seen, and before any navdev_all or navtest score of a slowed path. Among speeds whose navdev PDMS is at least the unchanged model's 89.46, it takes the fewest navdev_all collision scenes.

| Speed | navdev PDMS | navdev collision scenes (of 743) | navdev_all PDMS | navdev_all collision scenes (of 1,990) |
|---|---|---|---|---|
| 100% | 89.46 | 14 | 88.14 | 43 |
| 97% | 89.41 | 14 | not scored | not scored |
| 94% | 89.91 | 12 | 88.09 | 40 |
| 92% | 90.01 | 10 | 87.94 | 36 |
| 90% | 89.76 | 10 | 87.68 | 36 |
| 88% | 89.63 | 7 | 87.57 | 32 |
| **85% (R31's pick)** | 89.61 | 7 | 87.50 | 27 |

**navtest, scored once for the pick:** 85% gives 90.67 PDMS (89.58 to 91.88) and 121 collision scenes. Against the single model at 100%: −0.27 PDMS (−0.67 to +0.14) and −0.80 pp collision scenes (−1.05 to −0.59).

**Outcome.** Fewer collisions, no clear PDMS change. The 85% step was not kept; §5.2 and §5.4 replaced it. Source: [heads_r31_speed_pick](../navsim_eval/results/heads_r31_speed_pick_2026-12-02.json). Code: [speed_pick.py](../../pilot_sft/heads/speed_pick.py).

### 5.2 The post-processing study (R32)

**Question.** Which fixed change after the network works best: the speed along the path, the forward motion only, the whole path, or only the planned speed-up?

**Setup.** 30 variants of the single model's path in four families ([postprocess.py](../../pilot_sft/heads/postprocess.py)):

| Family | What it does | Values |
|---|---|---|
| `speed f` | Same curve; each waypoint at the fraction f of its distance along it | 19 values, 1.00 to 0.80 |
| `forward f` | Forward distance × f, sideways unchanged | 0.95, 0.90, 0.85, 0.80 |
| `whole f` | Forward and sideways × f | 0.95, 0.90, 0.85 |
| `accel k` | Keeps the current speed and all braking; scales only the planned speed-up by k | 0.75, 0.50, 0.25, 0 |

The study was registered with a pick on development scores and one navtest run. It was amended before its navtest results: **all 30 variants were scored on the full navtest.** Any choice among them is therefore post hoc.

**Speed along the same curve** (single model, navtest):

| Speed | PDMS | Δ PDMS vs 100% (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| 100% | 90.94 | reference | 218 (1.79%) | reference | 237 | 87.38 | 94.29 |
| 99% | 91.04 | +0.10 (+0.01 to +0.20) | 209 (1.72%) | −0.07 (−0.13 to −0.03) | 226 | 87.23 | 94.53 |
| 98% | 91.13 | +0.18 (+0.07 to +0.33) | 194 (1.60%) | −0.20 (−0.29 to −0.12) | 223 | 87.06 | 94.81 |
| 97% | 91.16 | +0.21 (+0.07 to +0.37) | 186 (1.53%) | −0.26 (−0.35 to −0.18) | 217 | 86.85 | 94.99 |
| 96% | 91.20 | +0.26 (+0.10 to +0.43) | 174 (1.43%) | −0.36 (−0.47 to −0.26) | 212 | 86.63 | 95.22 |
| 95% | 91.23 | +0.29 (+0.10 to +0.49) | 164 (1.35%) | −0.44 (−0.55 to −0.35) | 204 | 86.42 | 95.41 |
| **94%** | **91.25** | +0.31 (+0.09 to +0.54) | **156** (1.28%) | −0.51 (−0.63 to −0.40) | 194 | 86.19 | 95.55 |
| 93% | 91.22 | +0.28 (+0.03 to +0.53) | 151 (1.24%) | −0.55 (−0.71 to −0.42) | 190 | 85.88 | 95.74 |
| 92% | 91.18 | +0.24 (−0.03 to +0.51) | 146 (1.20%) | −0.59 (−0.76 to −0.46) | 187 | 85.57 | 95.92 |
| 91% | 91.19 | +0.25 (−0.03 to +0.54) | 142 (1.17%) | −0.63 (−0.83 to −0.47) | 178 | 85.27 | 96.12 |
| 90% | 91.16 | +0.22 (−0.08 to +0.52) | 134 (1.10%) | −0.69 (−0.90 to −0.53) | 171 | 84.98 | 96.24 |
| 89% | 91.07 | +0.12 (−0.20 to +0.45) | 127 (1.05%) | −0.75 (−0.97 to −0.57) | 170 | 84.64 | 96.33 |
| 88% | 90.97 | +0.02 (−0.33 to +0.37) | 128 (1.05%) | −0.74 (−0.96 to −0.56) | 167 | 84.24 | 96.45 |
| 87% | 90.91 | −0.03 (−0.40 to +0.33) | 123 (1.01%) | −0.78 (−0.99 to −0.60) | 159 | 83.90 | 96.55 |
| 86% | 90.84 | −0.10 (−0.49 to +0.29) | 120 (0.99%) | −0.81 (−1.04 to −0.62) | 153 | 83.53 | 96.69 |
| 85% | 90.67 | −0.27 (−0.67 to +0.14) | 121 (1.00%) | −0.80 (−1.05 to −0.59) | 153 | 83.08 | 96.73 |
| 84% | 90.56 | −0.38 (−0.80 to +0.04) | 119 (0.98%) | −0.82 (−1.08 to −0.60) | 147 | 82.69 | 96.78 |
| 82% | 90.30 | −0.64 (−1.09 to −0.16) | 106 (0.87%) | −0.92 (−1.21 to −0.68) | 145 | 81.87 | 96.91 |
| 80% | 90.03 | −0.91 (−1.42 to −0.37) | 99 (0.82%) | −0.98 (−1.28 to −0.72) | 136 | 81.03 | 96.98 |

**Forward-only and whole-path:**

| Variant | PDMS | Δ PDMS vs unchanged (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| forward-only 95% | 90.55 | −0.39 (−0.79 to −0.03) | 202 (1.66%) | −0.13 (−0.27 to +0.03) | 274 | 85.87 | 95.21 |
| forward-only 90% | 88.47 | −2.47 (−3.46 to −1.48) | 231 (1.90%) | +0.11 (−0.18 to +0.43) | 450 | 82.85 | 95.20 |
| forward-only 85% | 84.61 | −6.33 (−8.28 to −4.31) | 275 (2.26%) | +0.47 (+0.09 to +0.89) | 830 | 78.23 | 94.80 |
| forward-only 80% | 79.08 | −11.87 (−14.89 to −8.74) | 365 (3.01%) | +1.21 (+0.61 to +1.86) | 1371 | 72.14 | 93.58 |
| whole path 95% | 91.10 | +0.16 (−0.08 to +0.39) | 178 (1.47%) | −0.33 (−0.46 to −0.20) | 214 | 86.28 | 95.36 |
| whole path 90% | 90.60 | −0.34 (−0.74 to +0.04) | 155 (1.28%) | −0.52 (−0.71 to −0.33) | 233 | 84.48 | 96.09 |
| whole path 85% | 89.59 | −1.35 (−1.97 to −0.74) | 144 (1.19%) | −0.61 (−0.83 to −0.38) | 292 | 82.13 | 96.61 |

**Keeping only part of the planned speed-up.** The first version (`accel`) limits the distance travelled. A check of every navtest scene found that with k = 0 it could still move faster than the current speed within one 0.5-s step (3,013 scenes, by up to 0.93 m per step). The per-step version (`accelv`) cannot.

| Planned speed-up kept | PDMS | Δ PDMS vs unchanged (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| 75%, by distance (`accel`) | 90.43 | −0.51 (−0.71 to −0.31) | 196 (1.61%) | −0.18 (−0.28 to −0.10) | 216 | 85.59 | 94.57 |
| 50%, by distance (`accel`) | 88.88 | −2.07 (−2.50 to −1.67) | 215 (1.77%) | −0.02 (−0.18 to +0.16) | 199 | 81.91 | 94.62 |
| 25%, by distance (`accel`) | 86.37 | −4.57 (−5.28 to −3.98) | 293 (2.41%) | +0.62 (+0.26 to +1.04) | 198 | 77.00 | 94.57 |
| 0%, by distance (`accel`) | 83.71 | −7.24 (−8.28 to −6.39) | 386 (3.18%) | +1.38 (+0.85 to +1.95) | 188 | 72.15 | 94.10 |
| 75%, per step (`accelv`) | 90.43 | −0.51 (−0.72 to −0.31) | 196 (1.61%) | −0.18 (−0.28 to −0.10) | 214 | 85.58 | 94.56 |
| 50%, per step (`accelv`) | 88.88 | −2.06 (−2.51 to −1.67) | 212 (1.75%) | −0.05 (−0.21 to +0.13) | 199 | 81.88 | 94.64 |
| 25%, per step (`accelv`) | 86.40 | −4.54 (−5.25 to −3.94) | 291 (2.40%) | +0.60 (+0.24 to +1.02) | 193 | 76.96 | 94.61 |
| 0%, per step (`accelv`) | 83.46 | −7.49 (−8.59 to −6.58) | 422 (3.47%) | +1.68 (+1.07 to +2.32) | 183 | 71.92 | 94.12 |

**Outcome.**
- The speed family has its highest navtest PDMS at 94%. Its point estimates stay at or above the unchanged model's down to 88%. Collision scenes fall almost steadily with speed.
- Forward-only and partial speed-up score below the unchanged model at every value tested. Whole-path shows no clear difference at 95% and 90% and is worse at 85%.
- The registered development rule had picked `accel 75%` (8 navdev and 24 navdev_all collision scenes). On navtest that variant scores 90.43, below every speed step from 99% to 84%.
- On navdev_all, the 85% speed step reaches 0.77 of the original sideways move by 4 s; forward-only keeps 1.0 and whole-path 0.85. Forward-only at 85% adds 24 off-road scenes in lane changes and curves and 25 in turns. The speed step at 85% removes 11 in lane changes and curves.

Sources: [heads_r32_navtest_all](../navsim_eval/results/heads_r32_navtest_all_2026-12-02.json), [heads_accelv_navtest](../navsim_eval/results/heads_accelv_navtest_2026-12-02.json). The manoeuvre split, geometry check and development picks are in `RL_PLAN.md` §4. [check_r32_geometry.py](../../pilot_sft/heads/check_r32_geometry.py) found 29 of the 30 path files exact to 3 decimals; the exception is the `accel` behaviour above.

### 5.3 Distilling the speed step into the weights (not run)

**Plan.** Train the path generator for 4 epochs on its own paths driven at 85% speed, so that no output step is needed. Acceptance: navdev PDMS at least 89.41 and at most 30 navdev_all collision scenes.

**Outcome.** Stopped before the run; the speed change stays a step after the network. The code exists ([distill.py](../../pilot_sft/heads/distill.py), `speed-teacher` and `queue-speed`). There is no result.

### 5.4 How 94% was chosen, and the cross-validated numbers

**The 94% speed step was chosen after the navtest speed curves were seen. It is a post hoc choice on the test split, so 91.43 PDMS / 156 collision scenes may be optimistic.** The sequence:

| Date | Event |
|---|---|
| Dec 2 | R31 picks 85% on development scores; navtest 90.67 / 121 for the single model |
| Dec 2 | R32 scores all 19 speeds of the single model on navtest; 94% has the highest PDMS |
| Dec 2 | B0, B1 and B2 are scored on navtest at 100, 97, 94 and 90%; B0 at 94% has the highest PDMS |
| Dec 3 | The default step is first set to 90% (91.28 / 136) |
| Dec 3 | B0 is also scored at 85% and 80%. With the full navtest curve known, the default is set to **94%** |

**Default path generator (B0) at every speed** (navtest):

| B0 at speed | PDMS | Δ PDMS vs 94% (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| 100% | 90.98 | −0.44 (−0.83 to −0.10) | 220 (1.81%) | +0.53 (+0.35 to +0.74) | 240 | 87.80 | 94.02 |
| 97% | 91.31 | −0.11 (−0.28 to +0.03) | 182 (1.50%) | +0.21 (+0.13 to +0.33) | 214 | 87.40 | 94.86 |
| **94%** | **91.43** | reference | **156** (1.28%) | reference | 193 | 86.74 | 95.43 |
| 90% | 91.28 | −0.15 (−0.29 to −0.01) | 136 (1.12%) | −0.16 (−0.25 to −0.10) | 174 | 85.51 | 96.04 |
| 85% | 90.93 | −0.50 (−0.78 to −0.22) | 118 (0.97%) | −0.31 (−0.46 to −0.19) | 151 | 83.69 | 96.71 |
| 80% | 90.26 | −1.17 (−1.57 to −0.75) | 104 (0.86%) | −0.43 (−0.64 to −0.23) | 137 | 81.55 | 97.04 |

Sources: [rl_step_e_navtest](../navsim_eval/results/rl_step_e_navtest_2026-12-04.json) (differences against 94%), [default_speed_curve_anvil](../navsim_eval/results/default_speed_curve_anvil_2026-12-03.json) (same scores, differences against 90%).

**Cross-validation.** This estimates what the choosing rule gains on drives it did not choose on. navtest's 44 drives are split into two halves. The rule chooses on one half and is measured on the other; then the halves swap.

*Rule "highest PDMS":*

| Model and candidates | Chosen on the first half / second half | Held-out half, chosen speed: PDMS / collision scenes | Same half, 100% speed | Gain in PDMS |
|---|---|---|---|---|
| Single model, all 30 R32 variants | 94% (first) | 91.61 / 61 | 91.48 / 92 | **+0.13** |
| | 95% (second) | 90.73 / 101 | 90.35 / 126 | **+0.38** |
| B0, speeds 100, 97, 94, 90% | 94% (first) | 91.77 / 60 | 91.52 / 89 | **+0.25** |
| | 94% (second) | 91.05 / 96 | 90.39 / 131 | **+0.66** |

*Rule "fewest collision scenes with PDMS at least the unchanged model's":*

| Model and candidates | Chosen on the first half / second half | Held-out half, chosen speed: PDMS / collision scenes | Same half, 100% speed | Change in PDMS |
|---|---|---|---|---|
| Single model, all 30 R32 variants | 84% (first) | 90.69 / 50 | 91.48 / 92 | −0.79 |
| | 91% (second) | 90.80 / 85 | 90.35 / 126 | +0.45 |
| B0, speeds 100, 97, 94, 90% | 90% (first) | 91.54 / 52 | 91.52 / 89 | +0.02 |
| | 90% (second) | 90.99 / 84 | 90.39 / 131 | +0.60 |

- With "highest PDMS", every held-out half has a higher PDMS and fewer collision scenes than at 100% speed. No interval was computed for these held-out gains.
- For B0, both halves choose 94%, also when 85% and 80% are added as candidates. The two held-out halves together then cover all of navtest at 94%, so the pooled held-out gain equals the full comparison of 94% against 100%: +0.44 PDMS (+0.10 to +0.83).
- With B0, B1, B2 and three single-model settings all as candidates, both halves choose B0 at 94%. Against the single model at 100% it gains +0.29 (91.77 against 91.48; 60 against 92 collision scenes) and +0.70 (91.05 against 90.35; 96 against 126).
- The halves do not undo earlier choices that used navtest, such as H1 itself and the RL recipe ([04_path_generators.md](04_path_generators.md)).

Sources: the `cross_validation` fields of [heads_r32_navtest_all](../navsim_eval/results/heads_r32_navtest_all_2026-12-02.json), [heads_rlb_b0_b1_navtest](../navsim_eval/results/heads_rlb_b0_b1_navtest_2026-12-02.json) and [default_speed_curve_anvil](../navsim_eval/results/default_speed_curve_anvil_2026-12-03.json); [heads_speed_rule_cv](../navsim_eval/results/heads_speed_rule_cv_2026-12-02.json).

### 5.5 A speed step that depends on the scene

**Question.** Does choosing between two speeds per scene beat one fixed speed?

**Setup.** Exploratory, on existing navtest scores ([speed_rule_cv.py](../../pilot_sft/heads/speed_rule_cv.py)). Two speeds and a threshold on one feature known at planning time: current speed, the path's mean speed minus the current speed, or path length. Chosen on one half of the drives, measured on the other.

| Model, rule | Chosen on half | Held out, fixed speed: PDMS / collision scenes | Held out, scene rule | Difference in PDMS |
|---|---|---|---|---|
| Single model, highest PDMS | first | 91.61 / 61 | 91.81 / 70 | +0.20 |
| | second | 90.73 / 101 | 90.87 / 100 | +0.14 |
| B0, highest PDMS | first | 91.77 / 60 | 91.91 / 67 | +0.14 |
| | second | 91.05 / 96 | 90.99 / 104 | −0.07 |
| Single model, fewest collisions | first | 90.69 / 50 | 90.47 / 46 | −0.22 |
| | second | 90.80 / 85 | 90.73 / 81 | −0.07 |
| B0, fewest collisions | first | 91.54 / 52 | 91.61 / 53 | +0.07 |
| | second | 90.99 / 84 | 90.97 / 86 | −0.01 |

**Outcome.** Not adopted. The PDMS changes have both signs. In the one case where the scene rule has both a higher PDMS and fewer collisions, the collision difference is one scene. Source: [heads_speed_rule_cv](../navsim_eval/results/heads_speed_rule_cv_2026-12-02.json).

## 6. RL against collisions

### 6.1 Collision-aware RL on the path generator (step B: B0, B1, B2)

**Question.** Does RL that treats collisions specially lower them without losing score?

**Setup.** All arms start from the single model and run 5,000 updates on the 101,466 RL scenes with H1 frozen. They differ only in the credit rule:

| Arm | Change | Flags |
|---|---|---|
| B0 (control) | None: the plain recipe of §3 | — |
| B1 | *Safety-first credit:* a sample that collides (NC < 1) or leaves the road gets advantage −1; the others keep their advantage, clamped at ≥ 0. *Failure replay:* a quarter of each update's scenes comes from scenes with an earlier failure | `--adv safety --replay-frac 0.25` |
| B2 | B1 plus a penalty when a sample fails a 2-s time-to-collision check that the logged human path passes. The penalty weight adjusts itself within [0.01, 2] | B1's, plus `--margin-lambda 0.5 --margin-target 0.5 --margin-lr 0.02`; server `--ttc2 2` |

B2's penalty weight rose to its cap of 2.0, and its violation rate ended at 0.039, still above the target. Before B2 ran, the server's 1-s time-to-collision check was corrected until it matched NAVSIM's on all 743 navdev scenes.

**Development scores** (100% speed):

| | navdev PDMS | navdev collision scenes | navdev_all collision scenes |
|---|---|---|---|
| Single model | 89.46 | 14 | 43 |
| B0 | 88.83 | 18 | 58 |
| B1 | 89.53 | 8 | 29 |
| B2 | 89.37 | 8 | 32 |

Source: [MODELS.md](../../pilot_sft/MODELS.md) and `RL_PLAN.md` §4. The registered rule asks for at least 25% fewer navdev_all collision scenes than B0 and a navdev PDMS of at least B0's − 0.2, then takes the fewest collisions. It selects B1. **The decision did not follow that rule; it used navtest:**

| Run, speed | PDMS | Δ PDMS vs the single model at 100% (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| Single model, 100% | 90.94 | reference | 218 (1.79%) | reference | 237 | 87.38 | 94.29 |
| Single model, 94% | 91.25 | +0.31 (+0.09 to +0.54) | 156 (1.28%) | −0.51 (−0.63 to −0.40) | 194 | 86.19 | 95.55 |
| Single model, 90% | 91.16 | +0.22 (−0.08 to +0.52) | 134 (1.10%) | −0.69 (−0.90 to −0.53) | 171 | 84.98 | 96.24 |
| B0, 100% | 90.98 | +0.04 (−0.32 to +0.38) | 220 (1.81%) | +0.02 (−0.11 to +0.16) | 240 | 87.80 | 94.02 |
| B0, 97% | 91.31 | +0.37 (+0.13 to +0.59) | 182 (1.50%) | −0.30 (−0.42 to −0.18) | 214 | 87.40 | 94.86 |
| B0, 94% | 91.43 | +0.48 (+0.25 to +0.72) | 156 (1.28%) | −0.51 (−0.66 to −0.37) | 193 | 86.74 | 95.43 |
| B0, 90% | 91.28 | +0.33 (+0.05 to +0.63) | 136 (1.12%) | −0.68 (−0.85 to −0.51) | 174 | 85.51 | 96.04 |
| B1, 100% | 90.72 | −0.22 (−0.51 to +0.05) | 159 (1.31%) | −0.49 (−0.66 to −0.29) | 155 | 84.54 | 95.50 |
| B1, 97% | 90.72 | −0.23 (−0.55 to +0.08) | 136 (1.12%) | −0.68 (−0.87 to −0.48) | 136 | 83.75 | 95.99 |
| B1, 94% | 90.53 | −0.41 (−0.80 to −0.01) | 116 (0.96%) | −0.84 (−1.05 to −0.64) | 128 | 82.79 | 96.35 |
| B1, 90% | 90.11 | −0.83 (−1.28 to −0.36) | 102 (0.84%) | −0.96 (−1.20 to −0.73) | 115 | 81.33 | 96.62 |
| B2, 100% | 90.96 | +0.01 (−0.38 to +0.43) | 141 (1.16%) | −0.63 (−0.88 to −0.40) | 138 | 84.34 | 96.05 |
| B2, 97% | 90.83 | −0.12 (−0.54 to +0.34) | 132 (1.09%) | −0.71 (−0.93 to −0.50) | 122 | 83.45 | 96.43 |
| B2, 94% | 90.51 | −0.44 (−0.93 to +0.09) | 120 (0.99%) | −0.81 (−1.04 to −0.59) | 117 | 82.43 | 96.61 |
| B2, 90% | 90.19 | −0.75 (−1.28 to −0.18) | 104 (0.86%) | −0.94 (−1.22 to −0.69) | 101 | 81.04 | 96.99 |

**At matched collision counts** (navtest; the single model is slowed until its count is about equal, or to the same speed for B0):

| Run | PDMS / collision scenes | Compared with | PDMS / collision scenes | Δ PDMS (95%) | Δ collision share, pp (95%) |
|---|---|---|---|---|---|
| B0, 94% | 91.43 / 156 | single model, 94% | 91.25 / 156 | +0.17 (−0.02 to +0.36) | 0.00 (−0.09 to +0.09) |
| B0, 90% | 91.28 / 136 | single model, 90% | 91.16 / 134 | +0.12 (−0.07 to +0.30) | +0.02 (−0.08 to +0.13) |
| B1, 100% | 90.72 / 159 | single model, 94% | 91.25 / 156 | −0.53 (−0.77 to −0.34) | +0.02 (−0.14 to +0.22) |
| B1, 97% | 90.72 / 136 | single model, 90% | 91.16 / 134 | −0.44 (−0.66 to −0.26) | +0.02 (−0.14 to +0.19) |
| B1, 94% | 90.53 / 116 | single model, 86% | 90.84 / 120 | −0.31 (−0.52 to −0.11) | −0.03 (−0.14 to +0.08) |
| B2, 100% | 90.96 / 141 | single model, 91% | 91.19 / 142 | −0.23 (−0.48 to +0.04) | −0.01 (−0.20 to +0.19) |
| B2, 97% | 90.83 / 132 | single model, 90% | 91.16 / 134 | −0.33 (−0.57 to −0.07) | −0.02 (−0.18 to +0.17) |
| B2, 94% | 90.51 / 120 | single model, 86% | 90.84 / 120 | −0.33 (−0.61 to −0.05) | 0.00 (−0.14 to +0.13) |

**Outcome.**
- B0 shows no clear difference from the single model, at 100% speed or at the same speed step.
- B1 and B2 have fewer collision scenes than B0 at 100% speed (159 and 141 against 220) and less progress (84.54 and 84.34 against 87.80).
- At matched collision counts, the slowed single model scores higher than B1 at all three points and than B2 at two of three. At the third (B2 at 100%) the interval includes 0.
- B0 became the path generator of the default system.

Sources: [heads_rlb_b0_b1_navtest](../navsim_eval/results/heads_rlb_b0_b1_navtest_2026-12-02.json), [heads_rlb_matched](../navsim_eval/results/heads_rlb_matched_2026-12-02.json). Code: [b_eval.py](../../pilot_sft/heads/b_eval.py), [navtest_summary.py](../../pilot_sft/heads/navtest_summary.py).

### 6.2 RL on the whole model (step C: C0)

**Question.** Does RL help when H1 itself can change, not only the path generator?

**Setup** ([rl_whole.py](../../pilot_sft/heads/rl_whole.py)).
- H1's adapter is merged in. A new LoRA (rank 16, alpha 32, 10.8M parameters) is added to every linear layer of the language model. The vision encoder stays frozen.
- The LoRA (learning rate 3e-5) and the path generator (1e-5) train together with B0's recipe for 3,000 updates. The result is the last save, not an average.
- Control: B0's own save at update 3,000. Same scenes, reward and length, with H1 frozen.
- C0's paths use features computed by its own trained model.

| C0 at speed | PDMS / collision / off-road scenes | Compared with | PDMS / collision / off-road scenes | Δ PDMS (95%) | Δ collision share, pp (95%) |
|---|---|---|---|---|---|
| C0, 100% | 90.65 / 264 / 273 | control (B0 at update 3,000), 100% | 90.98 / 228 / 223 | −0.33 (−0.71 to −0.02) | +0.30 (+0.09 to +0.52) |
| C0, 94% | 91.16 / 200 / 230 | control (B0 at update 3,000), 94% | 91.29 / 170 / 184 | −0.14 (−0.36 to +0.07) | +0.25 (+0.14 to +0.36) |
| C0, 90% | 91.22 / 165 / 204 | control (B0 at update 3,000), 90% | 91.11 / 148 / 166 | +0.11 (−0.12 to +0.33) | +0.14 (+0.03 to +0.25) |
| C0, 94% | 91.16 / 200 / 230 | B0 (averaged), 94% | 91.43 / 156 / 193 | −0.27 (−0.54 to −0.02) | +0.36 (+0.19 to +0.55) |
| C0, 100% | 90.65 / 264 / 273 | B0 (averaged), 100% | 90.98 / 220 / 240 | −0.34 (−0.73 to +0.05) | +0.36 (+0.16 to +0.58) |
| C0, 100% | 90.65 / 264 / 273 | single model, 100% | 90.94 / 218 / 237 | −0.30 (−0.71 to +0.05) | +0.38 (+0.16 to +0.64) |
| C0, 94% | 91.16 / 200 / 230 | single model, 100% | 90.94 / 218 / 237 | +0.21 (−0.10 to +0.54) | −0.15 (−0.31 to +0.01) |
| C0, 90% | 91.22 / 165 / 204 | single model, 100% | 90.94 / 218 / 237 | +0.28 (−0.07 to +0.66) | −0.44 (−0.63 to −0.25) |

**Outcome.** C0 has more collision scenes than its control at every speed, with intervals above 0. Its PDMS is lower at 100% speed and shows no clear difference at 94% and 90%. Not adopted. The registered rule was stated on navdev; the decision used navtest, and no navdev score of C0 is recorded in the docs. Source: [heads_rlc_c0_navtest](../navsim_eval/results/heads_rlc_c0_navtest_2026-12-02.json).

### 6.3 Collision-first RL (step E: E1, E2, E3)

**Question.** How low do collisions go when they are weighted heavily in the reward, and does that beat slowing down?

**Setup.** B0's recipe with one change: each sample's reward is PDMS − *p* × (1 − NC).

| Arm | Penalty *p* | Other |
|---|---|---|
| E1 | 2 | — |
| E2 | 10 | — |
| E3 | 10 | B1's safety-first credit and failure replay |

An earlier run with *p* = 0.5 (R29, one of the five runs averaged in the single model) had shown no clear change on navdev: −0.19 PDMS (−0.60 to +0.28), +0.13 pp collision scenes. No adoption rule was registered for step E. The reference is the default's speed curve (§5.4).

| Run, speed | PDMS | Δ PDMS vs the default (B0, 94%) (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| E1, 100% | 91.27 | −0.16 (−0.48 to +0.14) | 205 (1.69%) | +0.40 (+0.21 to +0.63) | 232 | 87.87 | 94.42 |
| E1, 97% | 91.44 | +0.01 (−0.15 to +0.15) | 180 (1.48%) | +0.20 (+0.09 to +0.32) | 212 | 87.31 | 95.12 |
| E1, 94% | 91.43 | 0.00 (−0.13 to +0.13) | 154 (1.27%) | −0.02 (−0.11 to +0.08) | 202 | 86.57 | 95.64 |
| E1, 90% | 91.35 | −0.08 (−0.23 to +0.07) | 134 (1.10%) | −0.18 (−0.30 to −0.06) | 173 | 85.40 | 96.25 |
| E2, 100% | 90.71 | −0.72 (−1.01 to −0.48) | 224 (1.84%) | +0.56 (+0.32 to +0.84) | 229 | 87.55 | 93.45 |
| E2, 97% | 91.06 | −0.37 (−0.57 to −0.16) | 186 (1.53%) | +0.25 (+0.08 to +0.43) | 202 | 87.08 | 94.37 |
| E2, 94% | 91.14 | −0.28 (−0.47 to −0.10) | 165 (1.36%) | +0.07 (−0.10 to +0.26) | 184 | 86.29 | 95.08 |
| E2, 90% | 91.06 | −0.37 (−0.58 to −0.11) | 140 (1.15%) | −0.13 (−0.32 to +0.06) | 165 | 85.05 | 95.85 |
| E3, 100% | 90.81 | −0.62 (−0.85 to −0.38) | 152 (1.25%) | −0.03 (−0.18 to +0.14) | 165 | 84.89 | 95.50 |
| E3, 97% | 90.79 | −0.64 (−0.90 to −0.38) | 139 (1.14%) | −0.14 (−0.29 to +0.03) | 148 | 84.00 | 96.09 |
| E3, 94% | 90.58 | −0.85 (−1.13 to −0.55) | 123 (1.01%) | −0.27 (−0.43 to −0.12) | 132 | 83.08 | 96.31 |
| E3, 90% | 90.26 | −1.17 (−1.53 to −0.76) | 104 (0.86%) | −0.43 (−0.61 to −0.26) | 121 | 81.68 | 96.73 |

At similar collision counts, reading the two tables side by side:
- E3 at 94% has 123 collision scenes at 90.58 PDMS; the default at 85% has 118 at 90.93.
- E3 at 90% and the default at 80% both have 104 at 90.26.

**Paired comparison at equal collision counts.** A later analysis ([matched_gap.py](../../pilot_sft/heads/matched_gap.py)) interpolates B0's speed curve (eight speeds, 100% to 80%) to each run's collision count:

| Run | Collision scenes | PDMS | B0's curve at the same count | Difference (95%) |
|---|---|---|---|---|
| B1, 100% | 159 | 90.72 | 91.41 | −0.69 (−1.0 to −0.4) |
| B1, 94% | 116 | 90.53 | 90.83 | −0.30 (−0.5 to −0.1) |
| B2, 100% | 141 | 90.96 | 91.31 | −0.36 (−0.6 to −0.1) |
| B2, 94% | 120 | 90.51 | 90.97 | −0.46 (−0.7 to −0.2) |
| E1, 100% | 205 | 91.27 | 91.11 | +0.15 (0.0 to +0.3) |
| E2, 100% | 224 | 90.71 | outside the curve | — |
| E3, 100% | 152 | 90.81 | 91.40 | −0.59 (−0.8 to −0.4) |
| E3, 94% | 123 | 90.58 | 91.04 | −0.46 (−0.7 to −0.3) |

**navdev_all at 94%** (PDMS / collision scenes): default 88.07 / 40, E1 87.82 / 42, E2 87.66 / 45, E3 86.68 / 30.

**Outcome.**
- E1 is level with the default at the same speed step. E2 is below it at 94% (−0.28, −0.47 to −0.10), with no clear change in collisions.
- E3 has fewer collision scenes than B0 at 100% speed (152 against 220) and scores below B0's speed curve at the same count.
- In this step the fewest collision scenes at PDMS ≥ 90 is 104. Outside it, B1 at 90% has 102 at 90.11, and the single model at 80% has 99 at 90.03.
- Cross-validating the rule "highest PDMS" over the default and the three arms, one half picks the default. The other picks E1 at 94%, which scores 90.90 on the held-out half against the default's 91.05.

Sources: [rl_step_e_navtest](../navsim_eval/results/rl_step_e_navtest_2026-12-04.json), [safety_wp2_matched_gap](../navsim_eval/results/safety_wp2_matched_gap_2026-12-12.json), [rl_step_f_dev094](../navsim_eval/results/rl_step_f_dev094_2026-12-04.json) (navdev_all). How these runs spread their slowing over risky and calm scenes is in [08_safety_study_and_replanning.md](08_safety_study_and_replanning.md).

> **Interpretation (not tested).** Where RL lowered collisions here (B1, B2, E3), progress fell with them. Together with the few safe samples found in §4, this is consistent with the reward teaching general slowing, not scene-specific avoidance.

After step C, the only further RL runs were step E and D4's chain (§8.2).

## 7. Other attempts on the remaining collisions

### 7.1 Picking among several models' paths (step F)

**Question.** Can one of four optimized models' paths be picked per scene, without the future, so that collisions fall?

**Setup.** Candidates: the default (B0), E1, E2 and E3, all at 94%. Two fixed rules ([pick_among.py](../../pilot_sft/heads/pick_among.py)):
- **Consensus:** the candidate closest on average to the others.
- **Caution:** if the candidates' 4-s points spread more than 2 m, the candidate that travels least; otherwise the default's.

The oracle picks the best candidate by its true score. A learned selector would follow if the oracle had at least 20% fewer collision scenes, or at least 1 PDMS more, than the default. That condition was met.
- **Selector:** width 256, depth 4, predicts each candidate's sub-scores from H1's stored features ([train_selector.py](../../pilot_sft/heads/train_selector.py)). 20 epochs on the four models' paths for the 101,466 RL scenes.
- **Its epoch and switching margin** were chosen on 10 held-out training drives.
- **Adoption rule:** the fewest navdev_all collision scenes, with PDMS at least the default's.

| navdev_all, 94% speed (1,990 scenes) | PDMS | Collision scenes | Off-road scenes |
|---|---|---|---|
| Default | 88.07 | 40 | 74 |
| E1 | 87.82 | 42 | 81 |
| E2 | 87.66 | 45 | 76 |
| E3 | 86.68 | 30 | 69 |
| Oracle best of 4 (uses the future) | 89.89 | 27 | not recorded |
| Consensus | 87.85 | 40 | 76 |
| Caution | 86.65 | 38 | 68 |
| Learned selector | 87.88 | 45 | 75 |

On the RL scenes themselves the default scores 95.50 with 185 collision scenes, and the oracle 96.30 with 50 (`RL_PLAN.md`, step F). On the selector's held-out training drives its picks score 96.24.

**Outcome.** No rule and no selector reached the default's PDMS on navdev_all. Nothing was sent to navtest. No intervals are recorded for this table. Sources: [rl_step_f_dev094](../navsim_eval/results/rl_step_f_dev094_2026-12-04.json), [rl_step_f_selector](../navsim_eval/results/rl_step_f_selector_2026-12-05.json).

### 7.2 What kind of collisions remain (step G, analysis only)

**Setup.** NAVSIM's own collision type plus the first object hit, for every at-fault collision ([collision_study.py](../../pilot_sft/heads/collision_study.py), [collision_types.py](../../pilot_sft/heads/collision_types.py)). This analysis was never run on navtest.

| At 94% speed | Default, navdev_all | E3, navdev_all | Default, RL scenes (seen in training) |
|---|---|---|---|
| Scenes / collision scenes | 1,990 / 40 | 1,990 / 30 | 101,466 / 185 |
| Type: front / stopped object / lateral / rear | 23 / 13 / 4 / 0 | 18 / 7 / 5 / 0 | 85 / 81 / 18 / 1 |
| Object: vehicle / pedestrian / bicycle / other | 37 / 2 / 1 / 0 | 28 / 1 / 1 / 0 | 148 / 27 / 8 / 2 |
| Object heading: same way / crossing / oncoming | 22 / 11 / 7 | 15 / 8 / 7 | 91 / 47 / 47 |
| Position: ahead in lane / beside / behind | 33 / 7 / 0 | 24 / 5 / 1 | 100 / 71 / 14 |
| Object stopped / slow (0.5–3 m/s) / moving | 13 / 14 / 13 | 7 / 8 / 15 | 91 / 44 / 50 |
| Collision 3–4 s into the plan | 30 | 22 | 153 |
| Ego starts below 1 m/s | 18 | 12 | 50 |
| Logged human path also collides | 8 | 6 | 0 |
| Front collision with a vehicle going our way (the registered class) | 22 (55%) | 14 (47%) | 81 (44%) |

**Outcome.**
- The registered threshold for targeting only the car ahead was 60%; the result is 55%. The next class is crossing road users (11 of 40).
- Read after the result: 18 of the 40 collision scenes start below 1 m/s. In 17 of them the human path does not collide. Of those 17, 10 are with same-direction objects and 7 with crossing ones.
- The default and E3 collide in 26 common scenes.

Sources: [rl_step_g_collision_types](../navsim_eval/results/rl_step_g_collision_types_2026-12-05.json); the 26 common scenes: `RL_PLAN.md`, step G.

### 7.3 A small past-frame CNN that holds the plan back (step H)

**Question.** Can a small camera-only network learn from the last three frames when the plan should be held back?

**Setup** ([hold_cnn.py](../../pilot_sft/heads/hold_cnn.py)).

| Part | Detail |
|---|---|
| Teacher | Two rule-based guards applied to the default's 94% plan: hold back behind the car ahead, then hold back where the plan would overlap any road user moving at constant velocity. They read road users' states from the recordings at t ≤ 0, so the teacher is not deployable |
| Target | The held-back fraction of the plan's distance at each of 8 times, plus facts about the car ahead |
| Network | ResNet-18 (ImageNet weights), three stacked front-camera frames (−1.0, −0.5, 0 s) at 320 × 180, plus the ego state and the plan |
| Training | 93,240 RL scenes, with 8,226 held out from 10 drives. 6 epochs, best at epoch 3. The teacher holds back 10.6% of the RL scenes; those carry the same total loss weight as the rest |
| Rule | A candidate if, on navdev_all, it has fewer collision scenes than the default with PDMS not lower by more than 0.1. Then navtest once |

**navdev_all (1,990 scenes):**

| | PDMS | Collision scenes | Against the default (95%, 11 drives) |
|---|---|---|---|
| Default | 88.07 | 40 | |
| CNN, always applied | 88.95 | 30 | +0.89 PDMS (+0.11 to +2.04); −10 scenes (−26 to 0) |
| CNN, only where its 4-s fraction is below 0.9 | 88.95 | 30 | the same (0.0006 PDMS below "always") |
| Teacher (recordings) | 89.18 | 17 | +1.11 (+0.22 to +2.38); −23 scenes (−42 to −8) |

**navtest, scored once for the CNN.** The last three rows are references. The car-ahead guard and the probe-fed guard come from [CONTEXT_PLAN.md](../archive/CONTEXT_PLAN.md), iterations 5 and 10; see also [06_context_and_collision_guards.md](06_context_and_collision_guards.md).

| System, 94% speed | PDMS | Δ PDMS vs the default (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| Default | 91.43 | reference | 156 (1.28%) | reference | 193 | 86.74 | 95.43 |
| Default + CNN, always applied | 91.30 | −0.12 (−0.28 to +0.03) | 155 (1.28%) | −0.01 (−0.13 to +0.10) | 190 | 86.30 | 95.64 |
| Default + teacher (uses recordings) | 91.38 | −0.05 (−0.32 to +0.24) | 88 (0.72%) | −0.56 (−0.84 to −0.31) | 200 | 86.53 | 96.29 |
| Default + car-ahead guard only (uses recordings) | 91.71 | +0.28 (+0.11 to +0.48) | 121 (1.00%) | −0.29 (−0.48 to −0.12) | 191 | 86.72 | 96.11 |
| Default + guard fed by a probe on H1's stored features of 3 frames | 90.27 | −1.16 (−1.55 to −0.80) | 205 (1.69%) | +0.40 (+0.22 to +0.62) | 193 | 84.48 | 95.62 |

**Agreement with the teacher** (a "hold" is a 4-s fraction below 0.9):

| | navdev_all | navtest |
|---|---|---|
| Precision / recall of the holds | 0.54 / 0.57 | 0.58 / 0.45 |
| Error of the car-ahead speed | 1.16 m/s | 0.95 m/s |

An earlier study put the speed accuracy such a guard needs at about 0.3 m/s (CONTEXT_PLAN, iteration 8).

**Outcome.** The CNN passed the registered rule on navdev_all. On navtest it shows no clear difference in PDMS or collisions. Not adopted. The teacher has 68 fewer collision scenes on navtest with no clear PDMS difference. Sources: [rl_step_h_cnn_navtest](../navsim_eval/results/rl_step_h_cnn_navtest_2026-12-05.json); navdev_all intervals: `RL_PLAN.md`, step H.

## 8. Past camera frames

### 8.1 Short runs with 1, 2 and 3 frames (D2)

**Question.** Do past front-camera frames help the supervised model?

**Setup.** H1's recipe, 40,000 samples each (17% of one epoch), seed 0, on the RTX 4090. Two frames means −1.0 and 0 s; three means −1.0, −0.5 and 0 s. Measured on the model's own text paths at 100% speed, without a path generator. Rule: the fewest navdev_all collision scenes among runs within 0.3 PDMS of the best. If one frame wins, stop.

| Frames | dev-v2 ADE / FDE (m) | navdev_all PDMS | Difference to 1 frame (95%, 11 drives) | Collision scenes | Difference | Off-road scenes |
|---|---|---|---|---|---|---|
| 1 | 0.819 / 2.144 | 80.14 | reference | 44 | reference | 205 |
| 2 | 0.787 / 2.051 | 79.80 | −0.35 (−0.73 to +0.14) | 39 | −5 (−17 to +3) | 219 |
| 3 | 0.802 / 2.084 | 79.43 | −0.72 (−0.97 to −0.26) | 44 | 0 (−4 to +4) | 221 |

**Outcome.** Two frames show no clear difference in PDMS or collisions. Three frames score lower. By the rule D2 stopped with one frame. Source: [d2_minis](../navsim_eval/results/d2_minis_2026-12-04.json).

### 8.2 D4: the full recipe with four frames

**Question.** Does the default system's complete recipe score higher, or collide less, when the model sees four camera frames?

**Why after D2.** D2 tested at most three frames, at 17% of one epoch. AR-WAM, a published one-camera model that reads past frames, reports 94.0 PDMS (§8.4).

#### Supervised training

| Setting | D4 | H1 |
|---|---|---|
| Camera input | Four front-camera frames, −1.5, −1.0, −0.5 and 0 s, oldest first | One frame, 0 s |
| Prompt | First line names the four frame times; otherwise identical | — |
| Tokens per sample | 690 more than H1 | — |
| Data | `v1-hard-pf4-p12`: v1-hard's 236,133 rows, same ids and order, three past images each. None missing (0 of 708,399) | `v1-hard-p12` |
| Recipe | Qwen3.5-0.8B, LoRA rank 32 / alpha 64, full vision encoder at learning rate 2e-5, 2e-4 elsewhere, batch 4 × 4, ego dropout 0.5, 4 epochs, seed 0 | The same |
| Optimizer steps | 59,036 | 59,036 |
| Hardware | RTX 4090 to step 12,150 (4.6 samples/s), then one H100 on the cluster, resumed from that checkpoint (8.5 samples/s, 24.5 h) | RTX 4090 (9.0 samples/s) |
| Final dev loss | 0.244 | 0.218 |
| Lowest dev loss | 0.182 at step 27,400 | 0.182 |

D4's epochs 1–3 are kept. The chain uses epoch 4, as the default does. Source: `RL_PLAN.md` D4.

#### The post-training chain

Registered before any D4 result. Every choice is fixed to what the default system ended up with; nothing was re-selected on navdev. Code: [d4_chain.py](../../pilot_sft/heads/d4_chain.py).

| Stage | What | Scenes | Length | Weights used next | Time |
|---|---|---|---|---|---|
| 1 | Store hidden states 12, 18 and 24, from the current frame's tokens on (641 GB) | 236,133 training rows, dev-v2, navtest | — | — | about 3 h |
| 2 | Path generator, flow matching, seed 2 | 236,133 | 20 epochs | epoch 10 | 2 h 23 min |
| 3 | RL (§3), the "member" | 80,626 (navtrain) | 15,000 updates | average 13,000–15,000 | 6 h 42 min |
| 4a | Branch `-scn` (R23): without scenes where every stored candidate path already scored 1 | 52,997 | 5,000 updates | average 3,000–5,000 | 2 h 13 min |
| 4b | Branch `-xs` (R24): every training row with a metric cache | 222,392 | 10,000 updates | average 8,000–10,000 | 4 h 28 min |
| 4c | Branch `-xf` (R27): the filtered RL scenes | 101,466 | 10,000 updates | average 8,000–10,000 | 4 h 26 min |
| 4d | Branch `-nc` (R29): 4c with collision penalty 0.5 | 101,466 | 10,000 updates | average 8,000–10,000 | 4 h 25 min |
| 5 | Soup: uniform average of the member and the four branch averages | — | — | `soup.pt` | — |
| 6 | B0's recipe from the soup | 101,466 | 5,000 updates | average 3,000–5,000 | 2 h 13 min, with the navtest paths |
| 7 | Speed step 94% (100% and 90% also scored) | — | — | — | — |

- All four branches start from stage 3's average.
- The path generator's dev ADE / FDE is 0.721 / 1.872 m, against 0.726 / 1.916 m for the one-frame one.
- The imitation weight, measured by the same rule, is 10.69 for D4 and 12.07 for the default.

Sources: `RL_PLAN.md` D4, [MODELS.md](../../pilot_sft/MODELS.md). Scene counts of 4a and 4b: `HEADS_PLAN.md`, R23 and R24.

#### Official navtest scores

D4 against the default's path generator at the same speed (12,146 scenes, one training chain each):

| Speed | PDMS, D4 / default path generator | Δ PDMS (95%) | Collision scenes | Δ collision share, pp (95%) | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|---|---|
| 100% | 90.90 / 90.98 | −0.08 (−0.63 to +0.49) | 213 / 220 | −0.06 (−0.35 to +0.22) | 287 / 240 | 88.55 / 87.80 | 93.55 / 94.02 |
| **94% (registered)** | 91.42 / 91.43 | 0.00 (−0.53 to +0.49) | 148 / 156 | −0.07 (−0.31 to +0.18) | 243 / 193 | 87.40 / 86.74 | 95.28 / 95.43 |
| 90% | 91.51 / 91.28 | +0.23 (−0.19 to +0.66) | 123 / 136 | −0.11 (−0.35 to +0.14) | 209 / 174 | 86.32 / 85.51 | 96.11 / 96.04 |

**Outcome.** No clear difference in PDMS or collision share at any of the three speeds. D4's point estimates show more progress and more off-road scenes at each speed; no intervals were computed for those two.

**D4 at 90% is a post hoc comparison.** The registered speed was 94%. Against the default at 94%, D4 at 90% has 123 against 156 collision scenes: −0.27 pp (−0.52 to −0.03), and +0.09 PDMS (−0.39 to +0.54). Cross-validation over the default at 94% and D4 at 100, 94 and 90%:

| Rule | Chosen on one half | Held-out half: PDMS / collision scenes | Default on the same half |
|---|---|---|---|
| Highest PDMS | default, 94% | 91.77 / 60 | 91.77 / 60 |
| | D4, 94% | 90.61 / 82 | 91.05 / 96 |
| Fewest collisions, PDMS at least the default's | default, 94% | 91.77 / 60 | 91.77 / 60 |
| | D4, 90% | 90.99 / 66 | 91.05 / 96 |

Sources: [d4_navtest_final](../navsim_eval/results/d4_navtest_final_2026-12-14.json), [d4_same100](../navsim_eval/results/d4_same100_2026-12-14.json), [d4_same090](../navsim_eval/results/d4_same090_2026-12-14.json). A first score on the workstation is identical: [d4_desk_preview](../navsim_eval/results/d4_desk_preview_2026-12-14.json).

### 8.3 Checks on D4

**Fairness audit.** The two chains were compared setting by setting after the 94% result:
- The supervised runs' settings are identical except `--frames 4`, the data view, and the resume on the H100.
- Path generator, RL, branches, soup and B0 have identical settings. Only the measured imitation weight differs.
- Two things count against D4: the recipe was tuned on one-frame features, and D4's dev loss rose more in epoch 4 (final 0.244 against 0.218) while epoch 4 is used for both.

**Missing frames on navtest.** For 1,771 of the 12,146 scenes NAVSIM's test images lack at least one past frame:
- 1,713 scenes lack only the −1.5 s frame, 29 have only the −0.5 s one, and 29 have none.
- In 40 checked scenes of the 1,713, the frame exists in the log but its image is not in NAVSIM's test sensor data.
- The official D4 run repeats the current image in an empty slot. No training sample of D4 had an empty slot.

| navtest at 94% | Scenes | D4, PDMS | Default, PDMS | Difference |
|---|---|---|---|---|
| All three past frames present | 10,375 | 91.68 | 91.58 | +0.10 (−0.43 to +0.59); collision share −0.08 pp (−0.31 to +0.16) |
| At least one missing | 1,771 | 89.93 | 90.55 | −0.62; interval not recorded |

**Filling the gap.** The same D4 model, with an empty slot filled by the nearest earlier frame in place of the current image:

| navtest at 94% (12,146 scenes) | PDMS | Collision scenes | Off-road scenes | Against the default |
|---|---|---|---|---|
| D4, current image repeated (official) | 91.42 | 148 | 243 | 0.00 (−0.53 to +0.49); −0.07 pp (−0.31 to +0.18) |
| D4, nearest earlier frame | 91.24 | 162 | 255 | −0.19 (−0.66 to +0.25); +0.05 pp (−0.21 to +0.33) |

On the 1,771 affected scenes the filled version scores 88.67 with 37 collision scenes, against 89.93 with 23 for the official handling. The official handling was kept.

**No history.** The same D4 model with all three past frames replaced by the current image:

| navtest at 94% | PDMS | Collision scenes | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|
| D4 | 91.42 | 148 | 243 | 87.40 | 95.28 |
| D4, past frames replaced | 74.34 | 1,266 | 863 | 72.02 | 79.43 |

The difference is −17.08 PDMS (−18.50 to −15.66) and +9.20 pp collision share (+7.12 to +11.39). The path's end point moves by a median of 3.2 m.

**Outcome.** D4's output depends strongly on its past frames. Its score still shows no clear difference from the one-frame system, also on the scenes with complete history. D4 never saw four identical images in training, so the no-history check shows that the model depends on the frames, not what the frames are worth.

Sources: [d4_fill_desk](../navsim_eval/results/d4_fill_desk_2026-12-14.json), [d4_nohist_desk](../navsim_eval/results/d4_nohist_desk_2026-12-14.json). The complete-history split, the numbers on the 1,771 scenes and the 3.2 m are only in `RL_PLAN.md` D4. The scripts of both runs are in [`scripts/desk/checks/`](../../scripts/desk/checks/) (`d4_fill.sh`, `d4_nohist.sh`).

### 8.4 Differences from the published AR-WAM

AR-WAM (arXiv 2611.21851) was not run here: it has no released code or weights. Its column holds what we read in the paper ([SAFETY_SURVEY.md](../research/SAFETY_SURVEY.md), row 3, and a second reading on 2026-12-14). Nothing in it was measured by us.

| | AR-WAM (as recorded) | D4 |
|---|---|---|
| Base model | Causal video diffusion transformer, OmniDreams initialization | Vision-language model, Qwen3.5-0.8B |
| Network size | 28 layers of width 2,048 (video model) plus 28 of width 1,536 (action part). The paper gives no parameter count | 0.8B language model plus a 41.0M path generator |
| Training data | navtrain only: 103,288 scenes, 25 passes. The data behind the OmniDreams starting weights is not described in the paper | v1-hard: 236,133 samples, 4 epochs |
| Extra training target | Predicts future video frames (loss weight 3) | None: the path only |
| Image size | 352×640 | 640 px wide |
| Sensors | One camera, 4 past frames, no lidar | One camera, 3 past frames plus the current one, no lidar |
| Supervised stage | Supervised fine-tuning of the base model | LoRA fine-tuning that writes the path as text, then a separate flow-matching path generator on frozen features |
| RL algorithm | Flow-GRPO | Policy gradient on the flow sampler with mean-centred advantages (Dr. GRPO), plus an imitation term |
| RL reward | v1 PDMS; a second variant uses the v2 score (EPDMS) | v1 PDMS |
| What RL trains | Not recorded in our docs | The path generator only; the vision-language model is frozen |
| Step after the network | Not recorded in our docs | Speed step 94% |
| PDMS before RL | 91.5 in the paper's table, 91.6 in its text | Not scored. H1, the one-frame counterpart, scores 85.61 as text |
| PDMS after RL | 94.0 (PDMS reward), 92.7 (EPDMS reward) | 90.90 at 100% speed, 91.42 at 94% |
| NC / DAC / TTC / EP after RL | 99.0 / 99.3 / 96.1 / 90.7 (PDMS reward); 99.3 / 99.3 / 97.1 / 86.6 (EPDMS reward) | At 94%: TTC 95.28, EP 87.40, 1.22% collision scenes, 2.00% off-road scenes |

D4 shares the sensor setup (one camera with past frames), not the method. The gap between the two systems was not decomposed. AR-WAM's paper tests the effect of history only in its streaming setting, where five frames score 91.5 on the v2 metric against 90.7 with the current frame alone.

## 9. What did not work

| Attempt | Result against its reference |
|---|---|
| Forward-only and partial speed-up post-processing (R32) | Below the unchanged model at every value on navtest |
| Speed step that depends on the scene | Held-out PDMS change between −0.22 and +0.20; collisions not clearly lower |
| B1, safety-first credit and failure replay | 0.31 to 0.53 PDMS below the slowed single model at matched collisions |
| B2, B1 plus a 2-s margin penalty | 0.23 to 0.33 PDMS below; one of three intervals includes 0 |
| C0, RL on the whole model | More collision scenes than its control at every speed |
| E1 and E2, collision penalty 2 and 10 | E1 level with the default at 94%; E2 −0.28 (−0.47 to −0.10) |
| E3, penalty 10 plus safety-first credit | 0.46 to 0.59 PDMS below B0's speed curve at the same collision count |
| Picking among four models (consensus, caution, learned selector) | All below the default's PDMS on navdev_all |
| Past-frame CNN that holds the plan back | +0.89 PDMS on navdev_all, −0.12 (−0.28 to +0.03) on navtest |
| D2, 2 and 3 frames in short runs | −0.35 (−0.73 to +0.14) and −0.72 (−0.97 to −0.26) PDMS on navdev_all |
| D4, four frames with the full recipe | 0.00 PDMS (−0.53 to +0.49) at 94% |
| Filling D4's missing navtest frames with earlier ones | 91.24 PDMS against 91.42 |

## 10. Caveats and known limits

- **Selection on navtest.** The 94% step, B0 over B1 and B2, and the comparison of D4 at 90% were made with navtest scores in view. Use the cross-validated numbers of §5.4 for the speed step. navtest scores exist for 30 R32 variants, 12 settings of the B arms, 12 of the E arms and 3 of C0, so any new "best of" choice among them is post hoc too.
- **One seed.** Every RL run and the whole D4 chain is one training run. The intervals resample drives and do not cover training noise.
- **Small development set.** navdev_all has 11 drives and, for the default, 40 collision scenes. It disagreed with navtest in three cases:

| Case | Development result | navtest result |
|---|---|---|
| B0 against the single model, 100% speed | navdev 88.83 against 89.46; navdev_all 58 against 43 collision scenes | 90.98 against 90.94; 220 against 218 |
| `accel 75%` | Picked by the registered R32 rule | 90.43, below every speed step from 99% to 84% |
| Past-frame CNN against the default | +0.89 PDMS, −10 collision scenes | −0.12 PDMS, −1 collision scene |

- **One plan per scene.** navtest scores a single 4-s plan. In a separate replay on 4,242 navtest scenes, the 94% step removes 24 collision scenes with single plans (60 to 36) and 12 when the model re-plans every second (30 to 18). See [08_safety_study_and_replanning.md](08_safety_study_and_replanning.md) and [SAFETY_STUDY_PLAN.md](../archive/SAFETY_STUDY_PLAN.md) §10.1.
- **Numbers without a result file.** These exist only in `RL_PLAN.md`: the loss split and training-scene diagnostics of §4, the sampled-path test, the development scores of B0–B2 (also in `MODELS.md`), the selector's training-scene scores, step H's navdev_all intervals, and D4's audit and complete-history split.
- **Driving direction.** Some older records list driving-direction compliance as a cause of zero scores (for example [heads_r28_single_pick](../navsim_eval/results/heads_r28_single_pick_2026-12-02.json)). Per `RL_PLAN.md` §1 it is not part of the v1.1 score: 162 of the 187 scenes that fail it score above 0.

## 11. How to reproduce

The environment, data views and the default's own chain are in [01_system_and_reproduction.md](01_system_and_reproduction.md). Below, `$H` is `$NAVSIM_EXP_ROOT/heads`. `rl_screen.py step-*`, `d4_chain.py` and `distill.py queue-speed` write shell jobs for the training workstation's job queue; the job bodies in these scripts hold the exact flags.

```bash
# Speed step and the other post-processing families (R31, R32)
python pilot_sft/heads/speed_pick.py pick
python pilot_sft/heads/postprocess.py sweep          # navdev and navdev_all
python pilot_sft/heads/postprocess.py maneuvers
python pilot_sft/heads/postprocess.py pick
python pilot_sft/heads/postprocess.py write-navtest  # all 30 variants, for scoring on the cluster

# Step A2: sampled paths in the collision scenes
python pilot_sft/heads/sample_safety.py --k 8

# Steps B and E (path generator only), then development scores
python pilot_sft/heads/rl_screen.py step-b --arms b0,b1,b2
python pilot_sft/heads/rl_screen.py step-b --arms e1,e2,e3
python pilot_sft/heads/b_eval.py --run c-r152-l12-18-24-s2-soup-b0 --speeds 0.94,0.90

# Step C (whole model): a smoke test, then the full run
python pilot_sft/heads/rl_screen.py step-c-smoke --arms b0
python pilot_sft/heads/rl_screen.py step-c --arms b0

# navtest: paths at 100%, slowed variants, scoring on the cluster, paired summary with cross-validation
python pilot_sft/heads/predict_head.py --run $H/<run> --weights avg_3000_5000 --split navtest \
    --cache <H1 features>/navtest --steps 2 --k 0
python pilot_sft/heads/postprocess.py run-variants --run <run> --weights avg_3000_5000 \
    --variants speed100,speed097,speed094,speed090
LIST=<file of "<name> <folder>" lines> sbatch -A <cpu allocation> scripts/anvil/navsim_eval/score_many.sbatch
python pilot_sft/heads/navtest_summary.py --exp $NAVSIM_EXP_ROOT --names <file of names> --ref <name> \
    --drives <drives_navtest.json> --out <result.json>
python pilot_sft/heads/speed_rule_cv.py <exp> <navtest_inputs.json> <drives.json> <out.json>

# Step F: the fixed rules and the oracle
python pilot_sft/heads/pick_among.py --paths <default 94%> <e1> <e2> <e3> --names default e1 e2 e3 \
    --split navdev_all --out <dir>

# Step G: collisions of each path set, then the counts
python pilot_sft/heads/collision_study.py --cache <metric cache> --paths <folder> --human <feature split> \
    --tokens <file> --out <study.json>
python pilot_sft/heads/collision_types.py --study <default.json> --study <e3.json> --names default e3 --out <json>

# Step H
python pilot_sft/heads/hold_cnn.py labels --plans <94% plans> --leads <leads.json> --users <users.json> --out <labels.json>
python pilot_sft/heads/hold_cnn.py train --view <past-frame view> --plans <94% plans> --labels <labels.json> --out <run>
python pilot_sft/heads/hold_cnn.py predict --view <view> --split dev --plans <94% plans> --run <run> --out <folder>

# Past-frame views (D2: --steps 2, D4: --steps 3)
python pilot_sft/heads/past_frames.py view-plan --view <v1-hard-p12> --full-view <v1-full-p12> \
    --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <plan dir> --steps 3
#   then extract <plan dir>/members.txt from the trainval camera archives into <extracted>
python pilot_sft/heads/past_frames.py view --view <v1-hard-p12> --full-view <v1-full-p12> --plan <plan dir> \
    --extracted <extracted> --out <v1-hard-pf4-p12> --steps 3
python pilot_sft/heads/past_frames.py navtest --inputs <navtest_inputs.json> \
    --logs $OPENSCENE_DATA_ROOT/navsim_logs/test --sensor $OPENSCENE_DATA_ROOT/sensor_blobs/test --out <dir> --steps 3

# D4: supervised training, then the chain
python pilot_sft/train_lora.py --view <v1-hard-pf4-p12> --model Qwen/Qwen3.5-0.8B --frames 4 --out <run> \
    --epochs 4 --batch 4 --accum 4 --lr 2e-4 --rank 32 --alpha 64 --vision full --vision-lr 2e-5 \
    --ego-dropout 0.5 --seed 0 --snapshot-epochs --resume
python pilot_sft/heads/d4_chain.py queue        # features, path generator, RL; its last job queues the rest
```

- D2 uses the same training script with `--frames 1`, `2` or `3`. Its 40,000 samples are 2,500 optimizer steps of 16 (`--max-steps 2500`).
- Every RL run needs the scoring server (`pdm_server.py serve`) running in the NAVSIM environment. B2 needs it with `--ttc2 2`. The queued jobs start and stop it themselves.
- Tests: `tests/data/test_head_postprocess.py`, `test_head_navtest_summary.py`, `test_head_collision_types.py`, `test_head_hold_cnn.py`, `test_head_d4_chain.py`, `test_head_cache_features_frames.py`, `test_head_matched_gap.py`.

## 12. Not done / open

- **Distilling the speed step into the weights** (§5.3): code exists, never run.
- **Step A3**, how often the logged human path fails the 2-s time-to-collision check on RL scenes: planned, no result recorded.
- **D4's supervised-stage measures** (dev-v2 ADE/FDE and navdev_all scores of its text paths against H1): registered, no result recorded.
- **D4's epochs 1–3:** kept, not carried through the chain.
- **D4 in the safety study** (its speed curve beyond three speeds, how its slowing is spread over risky scenes, a probe on its features): no result recorded.
- **Second seeds** of the B and E arms, C0 and the D4 chain: none.
- **D4 at 90% speed:** needs a test registered in advance to count.
- **Four frames with a recipe tuned on four-frame features, or with RL on the whole model:** not tried.
