# Context cues, collision guards, and the reasoner with a narrating driver

**Scope.** This report covers work from 2026-12-02 to 2026-12-06 on one question: does extra information about the scene (as a text line, as a rule after the network, or from a second model) reduce the default system's collisions without lowering its NAVSIM score? It covers the context study, post-training with annotated text lines (iterations 1-4), a rule-based guard on the car ahead fed by recorded state (iterations 5-8), probes of the camera features (9-10), the same guard fed by a lidar tracker (11-15 and 19), guards for other road users (16-18 and 20), and a reasoner with a narrating driver.

**Status: finished.** None of these parts is in the default system, which is camera-only and unchanged. The lidar guard met its own adoption rule, but it is kept only as a **reference**, because it needs lidar.

## 1. Key results

NAVSIM test (navtest, 12,146 scenes). Differences are against the default system, paired by scene, with a 95% drive-level bootstrap interval. pp = percentage points of scenes that collide.

| System | Information source | PDMS | Collision scenes | Δ PDMS | Δ collisions (pp) |
|---|---|---|---|---|---|
| **Default system** (94% speed) | one camera | 91.43 | 156 | - | - |
| Default at 85% speed | one camera | 90.93 | 118 | -0.50 (-0.78 to -0.22) | -0.31 (-0.46 to -0.19) |
| Text line per scene, learned branch, speed-only (iteration 4, R) | **recordings (oracle)** | 88.16 | 167 | -3.26 (-3.86 to -2.78) | +0.09 (-0.15 to +0.34) |
| Car-ahead guard (iteration 5) | **recordings (oracle)** | 91.71 | 121 | +0.28 (+0.11 to +0.48) | -0.29 (-0.48 to -0.12) |
| Car-ahead guard fed by a one-frame probe (iteration 9) | one camera | 91.41 | 156 | -0.01 (-0.06 to +0.04) | 0.00 (-0.02 to +0.02) |
| Car-ahead guard fed by a three-frame probe (iteration 10) | one camera, 3 frames | 90.27 | 205 | -1.16 (-1.55 to -0.80) | +0.40 (+0.22 to +0.62) |
| **Lidar guard A** (iteration 14), reference only | **lidar**, 4 sweeps | 91.64 | 98 | +0.21 (-0.02 to +0.47) | -0.48 (-0.72 to -0.29) |
| Lidar guard A + filtered lidar movers (iteration 20) | lidar | 91.11 | 111 | -0.32 (-0.64 to -0.00) | -0.37 (-0.60 to -0.17) |

Sources: [speed curve](../navsim_eval/results/default_speed_curve_anvil_2026-12-03.json), [iteration 4](../navsim_eval/results/context_it4_lines_everywhere_2026-12-03.json), [iteration 5](../navsim_eval/results/context_it5_lead_guard_2026-12-03.json), [iteration 9](../navsim_eval/results/context_it9_lead_probe_2026-12-04.json), [iteration 10](../navsim_eval/results/context_it10_temporal_probe_2026-12-04.json), [iteration 14](../navsim_eval/results/context_it14_lidar_guard_hanging_2026-12-04.json), [iteration 20](../navsim_eval/results/context_it20_mover_filter_2026-12-04.json).

In short:
- **Text lines did not help.** The untrained system ignored them. The frozen-system branch learned to slow down whenever a line was present, whatever it said.
- **The car ahead's state applied as a rule after the network did reduce collisions** when its position, speed and braking were accurate (recordings or lidar).
- **No camera-only source tried here was accurate enough** to feed that rule.
- **The reasoner's lines gave no clear change in driving scores.** The narrating driver's explanations matched its own path in 92.5% of answers, and its "car ahead" reason disappeared when that car was masked out of the image.

## 2. Which versions use recordings, lidar, or camera only

Several rows use information a car would not have, so check this table before reusing a number.

| Source of the extra information | Where it is used | Available to a deployed car? |
|---|---|---|
| **Recordings (oracle):** annotated boxes and tracks at t ≤ 0, never the future | the context study's lines; simulated lines in iterations 3-4; the guards in iterations 5-8; the control in iteration 9; the overlap guard in iteration 16 | No. These runs measure what perfect knowledge is worth |
| **Lidar** that a NAVSIM agent receives (the current sweep and three earlier ones, 1.5 s) | iterations 11-15 and 17-20 | Only with a lidar. Not part of the camera-only system |
| **Camera only** | the constant-line governor (iteration 3); the probes in iterations 9-10; the reasoner and narrating driver at run time | Yes |
| **Written by an annotator** from the camera frames plus a sketch of the recorded boxes | the annotated lines in iterations 1-3 | No |

## 3. Definitions

- **PDMS:** NAVSIM v1.1's score per plan, ×100 here. **Progress** is its ego-progress term (×100). **Off-road scenes** fail its drivable-area term.
- **Collision scene:** a scene whose no-at-fault-collision sub-score is exactly 0 ([navtest_summary.py](../../pilot_sft/heads/navtest_summary.py)).
- **navtest:** the official test split, 12,146 scenes from 44 drives.
- **dev-v2:** 2,000 held-out scenes from 11 drives. The 1,990 that are scored form **navdev_all**. **navdev** is the 743 of them that pass navtest's own difficulty filter.
- **Drive-level bootstrap:** whole drives (recordings by one vehicle on one date) are resampled with replacement.
- **H1:** the supervised model: Qwen3.5-0.8B, LoRA rank 32 on the language model, vision encoder fully trained, v1-hard data (236,133 samples), 4 epochs, one front camera, path written as text (85.6 PDMS).
- **Path generator:** the flow-matching network that turns H1's hidden states (layers 12, 18, 24) into 8 waypoints over 4 s. **B0** is its checkpoint after RL (`c-r152-l12-18-24-s2-soup-b0`, `avg_3000_5000`).
- **Speed step f:** the path is kept, and the car is moved to fraction f of the planned distance at each time ([postprocess.py](../../pilot_sft/heads/postprocess.py)).
- **Default system:** H1 frozen + B0 + speed step 0.94. During iterations 1-3 the step in use was 0.90 (91.28 PDMS, 136 collision scenes), and those iterations were judged against it.
- **Line:** a short text such as `Instructor: car ahead stopped.` **Annotated lines** were written scene by scene (section 5.2). **Simulated lines** were computed by rules from the recordings at t ≤ 0 ([cues.py](../../pilot_sft/heads/cues.py)).
- **As produced / speed-only:** the path a modified model writes, or only its slowing: the default's path travelled at the modified path's distance, never ahead of the default.
- **Guard:** a rule applied after the network that shortens the plan so that it stays behind an obstacle. It keeps the path's shape. A **capped** plan is one the guard shortened.
- **Pool:** 24,000 training scenes, new frames of drives H1 has seen but outside H1's own training scenes ([cue_it4_pool.py](../../pilot_sft/heads/cue_it4_pool.py)). The trained parts used 22,638 of them: 20,373 for training and 2,265 from held-out logs.

### The default's speed curve

Slowing down also reduces collisions, so each method is also compared with the default slowed to a similar collision count.

| Speed step | PDMS | Collision scenes | Off-road scenes | Progress |
|---|---|---|---|---|
| 100% | 90.98 | 220 | 240 | 87.80 |
| 97% | 91.31 | 182 | 214 | 87.40 |
| **94%** | **91.43** | **156** | 193 | 86.74 |
| 90% | 91.28 | 136 | 174 | 85.51 |
| 85% | 90.93 | 118 | 151 | 83.69 |
| 80% | 90.26 | 104 | 137 | 81.55 |

navtest, 12,146 scenes. Source: [default_speed_curve_anvil_2026-12-03.json](../navsim_eval/results/default_speed_curve_anvil_2026-12-03.json). The 94% step was chosen after seeing this curve (*post hoc*). A 2-fold cross-validation over drives picks 94% for PDMS on both halves.

## 4. Method common to all experiments

- **Rules before runs.** Settings, measures and the decision rule of each iteration were written in [CONTEXT_PLAN.md](../archive/CONTEXT_PLAN.md) before its runs. Choices made after seeing a result are marked *post hoc* below.
- **Scoring.** NAVSIM v1.1's own `run_pdm_score.py` on precomputed paths, through [score_many.sbatch](../../scripts/anvil/navsim_eval/score_many.sbatch), then [navtest_summary.py](../../pilot_sft/heads/navtest_summary.py) (10,000 bootstrap resamples).
- **Seeds.** Every trained part in this report is a single seed.
- **The † mark.** These results have no result file in the repo. They come from [CONTEXT_PLAN.md](../archive/CONTEXT_PLAN.md) only: the dev results of the context study and iterations 1-3, iterations 15 and 18, and a few details marked in place.

## 5. Experiments: text lines

### 5.1 Context study: does the untrained system use a line?

**Question.** If simulated lines from the recordings are added to the prompt of the unchanged default system, does it drive better?

**Setup.** One control puts the same content-free line, "Instructor: nothing notable.", in every scene. The content effect is each condition minus its control. Rule set before the runs: at least 20% fewer navdev_all collision scenes than the control with navdev PDMS no more than 0.2 lower, or +0.3 navdev PDMS with no more collisions.

| Condition (94% speed) † | navdev PDMS (collisions) | navdev_all collisions | Against its control |
|---|---|---|---|
| P0: no line | 89.75 (12) | 40 | - |
| P1: content-free control, in the system text | 89.81 (13) | 42 | vs P0: +0.04 PDMS, +2 |
| P2: car ahead | 89.75 (13) | 42 | vs P1: -0.04, 0 |
| P3: P2 + bikes and pedestrians | 89.75 (13) | 41 | vs P1: +0.01, -1 |
| P4: P3 + cars alongside or cutting in | 89.81 (13) | 42 | vs P1: +0.01, 0 |
| S1: content-free control, at the end of the user text | 89.81 (13) | 42 | vs P0: +0.02, +2 |
| S4: all lines, at the end of the user text | 89.88 (13) | 43 | vs S1: -0.09, +1 |

**Outcome.** No condition met the rule. Every content effect was within ±0.1 PDMS and ±1 collision scene. H1 had never seen such lines in training.

**Follow-up: a speed step that depends on the line.** Scenes with a line of a given kind get one speed, the rest another. Both speeds are chosen on one half of navtest's drives and measured on the other, against a single fixed speed chosen the same way. The paths are those of the path generator before B0's RL stage.

| Line set (scenes flagged) | Speeds chosen for | Held-out half 1: rule vs fixed (PDMS / collisions) | Held-out half 2: rule vs fixed |
|---|---|---|---|
| car ahead (3,298) | PDMS | 91.39 / 55 vs 91.61 / 61 | 90.86 / 94 vs 90.73 / 101 |
| car ahead (3,298) | collisions | 90.81 / 49 vs 90.69 / 50 | 90.81 / 75 vs 90.80 / 85 |
| car ahead stopped or close (2,172) | PDMS | 91.60 / 62 vs 91.61 / 61 | 90.59 / 110 vs 90.73 / 101 |
| car ahead stopped or close (2,172) | collisions | 90.57 / 50 vs 90.69 / 50 | 90.77 / 80 vs 90.80 / 85 |
| car ahead, bike or pedestrian (4,563) | PDMS | 91.60 / 61 vs 91.61 / 61 | 90.74 / 107 vs 90.73 / 101 |
| car ahead, bike or pedestrian (4,563) | collisions | 90.70 / 49 vs 90.69 / 50 | 90.78 / 75 vs 90.80 / 85 |
| any line (6,839) | PDMS | 91.59 / 60 vs 91.61 / 61 | 90.71 / 105 vs 90.73 / 101 |
| any line (6,839) | collisions | 90.48 / 50 vs 90.69 / 50 | 90.81 / 76 vs 90.80 / 85 |

No consistent gain. No intervals were computed. Source: [context_cue_rule_cv_2026-12-03.json](../navsim_eval/results/context_cue_rule_cv_2026-12-03.json).

Code: [cue_gen.py](../../pilot_sft/heads/cue_gen.py), [context_eval.py](../../pilot_sft/heads/context_eval.py), [cue_rule_cv.py](../../pilot_sft/heads/cue_rule_cv.py).

### 5.2 The annotated lines (cues v0 to v0.3)

900 scenes have a written line: at most three short descriptions that never instruct. They use only the camera frames now and 1 s earlier, plus a top-down sketch of the recorded road users.

| Version | Training scenes | Dev scenes | How chosen |
|---|---|---|---|
| v0 | 200, from H1's own training scenes | 100 from dev-v2 | by strata (stopped car ahead, braking, close, bikes and pedestrians, random) |
| v0.1 | 200 new frames H1 never trained on | - | same strata |
| v0.2 | 200 new frames, from logs not used before | - | same strata |
| v0.3 | 200 new frames | - | 120 where the default plans over 8 m farther than the human at 4 s, 30 where it plans over 4 m shorter, 50 random |

- **The annotator was an AI model, not a person.** The source files call the lines "hand-annotated". There was one annotator and no second pass.
- **The 100 dev scenes are not a random sample.** They are all 35 navdev_all collision scenes of the default at 90% speed, 40 scenes chosen by strata and 25 random ones.
- **v0.3 was not used in iterations 1-4.** In its "plans much farther" stratum, 57 of 120 lines name a traffic control (crossing, light, stop sign, junction), 8 name a stopped or slow road user, and 19 say "nothing notable". NAVSIM v1's score has no traffic-light or stop-sign term.

Source: [cues_v0/README.md](../training_data/cues_v0/README.md). Code: [cue_sheets.py](../../pilot_sft/heads/cue_sheets.py), [cue_candidates.py](../../pilot_sft/heads/cue_candidates.py).

### 5.3 Iterations 1 and 2: post-train the 0.8B model and the path generator with lines

**Question.** Do H1 and the path generator learn to use the line when both are trained further with it?

**Setup.**
- Start from the default's weights. A new LoRA (rank 16, alpha 32, vision frozen) on the 0.8B trains together with the path generator, on the generator's supervised loss on logged paths, without RL.
- 1,000 updates of 32 scenes. A quarter are annotated scenes, each shown with its line half the time. The rest come from 20,000 ordinary scenes.
- Iteration 1 used the 200 v0 scenes. Iteration 2 added the 400 v0.1 and v0.2 scenes.
- **Rule:** on the 100 annotated dev scenes at 90% speed, fewer collision scenes with the line than without, and PDMS not more than 0.5 lower. Also, without lines, within 0.3 navdev PDMS and 3 navdev_all collision scenes of the default.

| Measure (90% speed unless noted) † | Iteration 1 | Iteration 2 |
|---|---|---|
| PDMS with minus without the line, 100 annotated dev scenes | +0.58 (-0.02 to +2.09) | +0.90 (-0.07 to +2.26) |
| Collision scenes with / without the line | 19 / 20 | 17 / 17 |
| Mean change of the planned distance at 4 s from the line | 0.02 m | 0.03 m |
| Held-out dev loss without minus with the line, last update | -0.0001 | -0.00024 |
| **Without lines:** navdev PDMS, vs the default's 89.92 | 86.44: -3.48 (-5.35 to -0.88) | 86.82: -3.10 (-4.21 to -1.02) |
| Without lines: navdev_all collision scenes, vs the default's 35 | 22 | 21 |
| Without lines: planned distance at 4 s, vs the default | -1.96 m | -1.44 m |

**Outcome.** Both failed the rule, and neither got a navtest run. The line moved the plan by 2-3 cm. The training itself changed the driving even without a line: paths about 7% shorter (iteration 1), fewer collisions, and navdev PDMS about 3 points lower. This is the **slow-down drift**. Later iterations froze the default system to avoid it.

Code: [cue_sft.py](../../pilot_sft/heads/cue_sft.py), [cue_sft_eval.py](../../pilot_sft/heads/cue_sft_eval.py).

### 5.4 Iteration 3: a separate branch on the frozen system, with controls on the line's content

**Question.** If nothing in the default system can change, does a small added branch learn to use the line?

**Setup.**
- H1 and B0 stay frozen. A branch of 8.3 M parameters adds a gated cross-attention from the path tokens to the line's tokens after each of the generator's 12 blocks. All gates start at 0, and a scene without a line skips the branch.
- It trained on 502 annotated scenes, with 98 held out for validation, for 1,500 updates of 32.
- Two saves were evaluated: update 500 (best validation gain from the line) and update 1,500 (last). At update 500 the validation loss was 0.0076 with the line and 0.0098 without †.

**Annotated lines, 100 annotated dev scenes, 90% speed †** (without a line: 60.11 PDMS, 35 collision scenes)

| Save | With the scene's own line | With another scene's line (shuffled control) |
|---|---|---|
| Update 500 | +12.28 PDMS (+2.28 to +23.64), 18 collision scenes | +12.74 PDMS, 19 collision scenes |
| Update 1,500 | +11.07 PDMS, 19 collision scenes | 17 collision scenes |

The own lines passed the first part of the rule. The shuffled control then showed the same gain when each scene gets another scene's line.

**Simulated lines, all 1,990 navdev_all scenes, speed-only form †** (PDMS / collision scenes)

| Line given | Update 500, 90% | Update 1,500, 90% | Update 500, 100% | Update 1,500, 100% |
|---|---|---|---|---|
| The scene's own simulated line | 88.01 / 20 | 88.19 / 18 | 88.85 / 23 | 88.83 / 21 |
| Shuffled simulated lines | 88.09 / 19 | 88.08 / 21 | 88.83 / 23 | 88.73 / 27 |
| "car ahead stopped" in every scene | 88.13 / 19 | 88.13 / 16 | 88.93 / 23 | 88.74 / 20 |
| "nothing notable" in every scene | 88.04 / 19 | - | 88.79 / 24 | - |

For comparison, the default alone on navdev_all: 87.63 / 57 at 100%, 87.88 / 35 at 90%, 87.27 / 28 at 85%, 86.82 / 24 at 80% †.

As produced instead of speed-only, the branch gave no clear PDMS difference at 90% (-0.81, -1.90 to +0.57, and -0.51, -1.87 to +0.98) and more off-road scenes (87 and 93 against 71) †. That failed the second part of the rule.

**navtest.** The version with one constant line was added after the dev results (*post hoc*). It needs neither recordings nor a reasoner.

| System at 90% speed | PDMS | Collisions | Off-road | vs the default at 90% (91.28 / 136) |
|---|---|---|---|---|
| Update 500, simulated lines, as produced | 88.12 | 194 | 333 | -3.16 (-3.83 to -2.55); +0.48 pp (+0.23 to +0.77) |
| Update 500, simulated lines, speed-only | 90.26 | 111 | 148 | -1.02 (-1.26 to -0.78); -0.21 pp (-0.34 to -0.09) |
| Update 1,500, "car ahead stopped" everywhere, speed-only | 90.45 | 98 | 153 | -0.83 (-1.05 to -0.60); -0.31 pp (-0.50 to -0.16) |

Against the default slowed to 80% (90.26 / 104), the last row is +0.19 PDMS (-0.04 to +0.40) and -0.05 pp collisions (-0.18 to +0.07): no clear difference.

Other variants at 90%, speed-only †: update 1,500 with simulated lines, 90.47 / 122; update 500 with "car ahead stopped", 90.43 / 109; update 500 with "nothing notable", 90.21 / 110.

**Outcome.** The branch read a line as "slow down" regardless of its content. On navtest, its best form did not differ clearly from slowing everything to 80%. The dev gain (speed-only: +0.2 to +0.4 PDMS with about half the collisions) did not carry over.

Source (navtest table): [context_it3_anvil_confirm_2026-12-03.json](../navsim_eval/results/context_it3_anvil_confirm_2026-12-03.json). Code: [cue_branch.py](../../pilot_sft/heads/cue_branch.py), [cue_branch_train.py](../../pilot_sft/heads/cue_branch_train.py), [cue_branch_eval.py](../../pilot_sft/heads/cue_branch_eval.py), [cue_branch_navtest.py](../../pilot_sft/heads/cue_branch_navtest.py).

### 5.5 Iteration 4: a line on every training scene, its content against a fixed line

**Question.** If every training scene has a line, so that its presence carries no signal, does the content help?

**Setup.** The same frozen system and branch design, 2,000 updates of 64 pool scenes. Branch **R** reads each scene's own simulated line. Branch **F** reads "nothing notable" in every scene. Both use the same seed and scene order. Rule: the content helps if R, speed-only at 94%, has clearly fewer collision scenes than F with PDMS not more than 0.1 lower.

Held-out loss: R with the right lines 0.007692, R with shuffled lines 0.007700, F at its best save 0.007655, the default without a line 0.010496.

| navtest, 94% speed | PDMS | Collisions | Progress | vs the default (91.43 / 156) |
|---|---|---|---|---|
| R as produced | 80.40 | 631 | 74.74 | -11.03 (-12.25 to -9.88); +3.91 pp (+2.85 to +5.07) |
| F as produced | 80.23 | 651 | 74.84 | -11.20 (-12.41 to -10.03); +4.08 pp (+2.98 to +5.27) |
| R speed-only | 88.16 | 167 | 78.55 | -3.26 (-3.86 to -2.78); +0.09 pp (-0.15 to +0.34) |
| F speed-only | 88.27 | 161 | 78.81 | -3.15 (-3.71 to -2.69); +0.04 pp (-0.21 to +0.29) |

**Outcome.** R against F, speed-only at 94%: -0.11 PDMS (-0.17 to -0.05) and +0.05 pp collisions (+0.01 to +0.09). The content did not help, and R was slightly worse.

Source: [context_it4_lines_everywhere_2026-12-03.json](../navsim_eval/results/context_it4_lines_everywhere_2026-12-03.json). Code: [cue_branch_it4.py](../../pilot_sft/heads/cue_branch_it4.py).

**Where the default out-drives the human (navdev_all, *post hoc*).** The default's planned distance at 4 s minus the human's, by what the simulated line says:

| Simulated line says | Scenes | Mean (standard error) |
|---|---|---|
| nothing notable | 1,096 | +3.42 m (0.12) |
| other (side, cut-in, bike, pedestrian) | 640 | +2.31 m (0.16) |
| car ahead stopped | 185 | +1.82 m (0.17) |
| car ahead braking | 40 | +1.14 m (0.48) |
| car ahead slower | 19 | -0.02 m (0.68) |
| car ahead close | 10 | -0.49 m (1.67) |

The difference is largest where the line says nothing.

**Road users outside the camera's view (navdev_all, *post hoc*).** Road users that the front camera cannot see and that move toward our lane appear in 45 of 1,990 scenes. Those scenes hold 5 of the default's 40 collision scenes at 94% speed (11.1% of them collide, against 1.8% of the rest).

Sources: [context_line_info_check_dev_2026-12-03.json](../navsim_eval/results/context_line_info_check_dev_2026-12-03.json), [context_oov_info_check_dev_2026-12-03.json](../navsim_eval/results/context_oov_info_check_dev_2026-12-03.json). Code: [cue_info_check.py](../../pilot_sft/heads/cue_info_check.py), [cues_oov.py](../../pilot_sft/heads/cues_oov.py).

## 6. Experiments: the car-ahead guard with recorded state (oracle)

### 6.1 The rule

[lead_guard.py](../../pilot_sft/heads/lead_guard.py) runs after the speed step:
1. The car ahead is the nearest vehicle whose centre at t = 0 is within 1.8 m of the planned path and ahead along it.
2. Its position is predicted from its state at t ≤ 0: its current speed and, if it is braking, its deceleration until it stops.
3. At each waypoint time, our distance along the path may not exceed its predicted position, minus half its length, minus 4.0 m (our rear axle to front bumper), minus a 2.0 m gap, minus tau times its speed.
4. The capped distances never decrease and never exceed the original plan's. The path's shape is unchanged.

### 6.2 Iteration 5: perfect knowledge of the car ahead

**Rule:** fewer collisions than the default (interval below 0) with PDMS not more than 0.1 lower; or clearly higher PDMS than the default slowed to a matched collision count.

| navtest | PDMS | Collisions | Progress | Plans capped | vs the default (94%) |
|---|---|---|---|---|---|
| Guard, 94%, tau 0.5 s | **91.71** | **121** | 86.72 | 802 | +0.28 (+0.11 to +0.48); -0.29 pp (-0.48 to -0.12) |
| Guard, 94%, tau 1.0 s | 91.64 | 124 | 86.56 | 1,020 | +0.21 (+0.03 to +0.42); -0.26 pp (-0.46 to -0.09) |
| Guard, 100%, tau 0.5 s | 91.58 | 156 | 87.93 | 990 | +0.15 (-0.14 to +0.40); 0.00 pp (-0.16 to +0.16) |
| Guard, 100%, tau 1.0 s | 91.51 | 156 | 87.78 | 1,230 | +0.08 (-0.22 to +0.35); 0.00 pp (-0.17 to +0.17) |

Against the default slowed to 85% (90.93 / 118), the guard at 94% and tau 0.5 is +0.78 PDMS (+0.50 to +1.06) and +0.02 pp collisions (-0.18 to +0.21).

**Outcome.** It met both parts of the rule. Tau 0.5 s at 94% was selected from the four settings on navtest (*post hoc*). A 2-fold cross-validation over drives estimates that choice on unseen drives. Its collisions-first rule picks this setting on both halves: 91.93 / 51 against the default's 91.77 / 60, and 91.46 / 70 against 91.05 / 96. On navdev_all the guard removes 13 of the default's 40 collision scenes and adds none (88.95 against 88.07 PDMS).

Source: [context_it5_lead_guard_2026-12-03.json](../navsim_eval/results/context_it5_lead_guard_2026-12-03.json).

### 6.3 Iterations 6 and 8: how accurate must that knowledge be?

Descriptive, without a decision rule. All at 94% and tau 0.5 s. In the tracker rows, the speed and braking errors follow from differencing noisy positions 0.5 s apart.

| Knowledge of the car ahead | PDMS | Collisions | vs the default |
|---|---|---|---|
| Perfect (iteration 5) | 91.71 | 121 | +0.28 (+0.11 to +0.48); -0.29 pp (-0.48 to -0.12) |
| Position and speed, no braking | 91.56 | 138 | +0.13 (-0.01 to +0.30); -0.15 pp (-0.31 to -0.02) |
| Perfect + noise of 1 m and 1 m/s | 91.34 | 139 | -0.09 (-0.27 to +0.09); -0.14 pp (-0.29 to 0.00) |
| **Position only** (every car assumed stopped) | 87.59 | 231 | -3.84 (-5.24 to -2.66); +0.62 pp (+0.25 to +1.03) |
| Tracker, 0.1 m position error (0.28 m/s, 0.98 m/s²) | 91.52 | 127 | +0.10 (-0.08 to +0.29); -0.24 pp (-0.42 to -0.08) |
| Tracker, 0.25 m (0.71 m/s, 2.45 m/s²) | 91.03 | 149 | -0.39 (-0.69 to -0.14); -0.06 pp (-0.25 to +0.13) |
| Tracker, 0.5 m (1.41 m/s, 4.90 m/s²) | 90.55 | 162 | -0.88 (-1.31 to -0.51); +0.05 pp (-0.15 to +0.25) |
| Tracker, 0.1 m, braking ignored | 91.49 | 140 | +0.06 (-0.09 to +0.24); -0.13 pp (-0.30 to +0.01) |
| Tracker, 0.25 m, braking ignored | 91.33 | 146 | -0.10 (-0.25 to +0.05); -0.08 pp (-0.21 to +0.04) |
| Tracker, 0.5 m, braking ignored | 91.18 | 147 | -0.25 (-0.43 to -0.08); -0.07 pp (-0.22 to +0.07) |

**Outcome.** With tracker errors of about 0.3 m/s in speed and 1 m/s² in braking, the collision reduction is still clear. At the next level tested (0.7 m/s and 2.5 m/s²) it is not. These two numbers are the **specification** used for the camera probes and the lidar tracker below. With the position alone, both measures got worse, and 3,035 plans were capped instead of 802.

Sources: [context_it6_guard_knowledge_2026-12-03.json](../navsim_eval/results/context_it6_guard_knowledge_2026-12-03.json), [context_it8_tracker_accuracy_2026-12-03.json](../navsim_eval/results/context_it8_tracker_accuracy_2026-12-03.json).

### 6.4 Iteration 7: guard against every road user, not only the car ahead

**Setup.** Every vehicle, bicycle and pedestrian in the recordings, including those outside the camera's view, is predicted at constant velocity. Any of them predicted within 1.8 m plus half its width of our path, and ahead of us, caps the plan (the "corridor guard"). 94% speed, tau 0.5 s.

| Corridor guard (navtest: **90.42 / 112**, 2,107 plans capped) against | Δ PDMS | Δ collisions (pp) |
|---|---|---|
| The default | -1.01 (-1.46 to -0.53) | -0.36 (-0.63 to -0.13) |
| The car-ahead guard (iteration 5) | -1.29 (-1.75 to -0.83) | -0.07 (-0.33 to +0.15) |
| The default at 80% speed | +0.16 (-0.41 to +0.75) | +0.07 (-0.20 to +0.33) |

**Outcome.** Lower PDMS than the car-ahead guard, with no clear difference in collisions. No clear difference from slowing everything to 80%.

Source: [context_it7_corridor_guard_2026-12-03.json](../navsim_eval/results/context_it7_corridor_guard_2026-12-03.json).

## 7. Experiments: can the camera supply the car ahead's state?

### 7.1 Iteration 9: a probe of one frame's features

**Question.** Do H1's stored features already contain the car ahead's distance, speed and braking?

**Setup.** A network of 1.2 M parameters ([lead_probe.py](../../pilot_sft/heads/lead_probe.py)) reads H1's layers 12, 18 and 24 plus the ego state. It predicts whether a car is ahead (0-40 m, within 1.8 m sideways) and its distance, speed and acceleration. The labels come from the recordings at t ≤ 0. It trained on the pool, never on dev-v2 or navtest.

| Accuracy | navdev_all | navtest | Specification |
|---|---|---|---|
| Car ahead or not | 95.4% | 94.5% | - |
| Mean distance error | 1.62 m | 1.89 m | - |
| Mean speed error (if our own speed is assumed instead) | 1.14 m/s (1.37) | 1.80 m/s (2.51) | about 0.3 m/s |
| Mean acceleration error (if zero is assumed instead) | 0.50 m/s² (0.55) | 0.58 m/s² (0.66) | about 1 m/s² |

| Guard at 94%, tau 0.5 s, navtest | PDMS | Collisions | vs the default |
|---|---|---|---|
| Fed by the probe | 91.41 | 156 | -0.01 (-0.06 to +0.04); 0.00 pp (-0.02 to +0.02) |
| Fed by the probe, braking ignored | 91.42 | 156 | -0.01 (-0.06 to +0.04); 0.00 pp (-0.02 to +0.02) |
| Control: the recordings' car ahead under the probe's straight-ahead definition | 91.59 | 132 | +0.16 (+0.05 to +0.30); -0.20 pp (-0.34 to -0.07) |

**Outcome.** Not a candidate: the collision count did not change. Source: [context_it9_lead_probe_2026-12-04.json](../navsim_eval/results/context_it9_lead_probe_2026-12-04.json).

### 7.2 Iteration 10: add the two previous frames' features

**Setup.** The same kind of probe on layer 18 of the current frame and of the frames 0.5 s and 1.0 s earlier, each encoded separately by the frozen H1. The control is a one-frame probe on the same layer. Both earlier frames exist for 23,737 of the 24,000 pool scenes and 12,088 of the 12,146 navtest scenes ([past_frames.py](../../pilot_sft/heads/past_frames.py)).

| navtest | Three frames | One frame (control) |
|---|---|---|
| Error in distance / speed / acceleration | 1.52 m / 1.51 m/s / 0.59 m/s² | 1.88 m / 1.77 m/s / 0.58 m/s² |
| Mean signed error in distance / speed | -0.09 m / +0.71 m/s | +0.75 m / +1.32 m/s |
| Plans capped by the guard | 760 | 464 |
| Guard: PDMS / collisions | 90.27 / 205 | 91.37 / 156 |
| vs the default | -1.16 (-1.55 to -0.80); +0.40 pp (+0.22 to +0.62) | -0.06 (-0.12 to 0.00); 0.00 pp (-0.05 to +0.05) |

**Outcome.** Not a candidate. The earlier frames lowered the speed error from 1.77 to 1.51 m/s, still about five times the specification. The guard fed by this probe had 49 more collision scenes than the default.

Source: [context_it10_temporal_probe_2026-12-04.json](../navsim_eval/results/context_it10_temporal_probe_2026-12-04.json).

## 8. Experiments: the lidar guard (reference only)

The default system does not read lidar. These runs measure what an accurate source of the obstacle's motion, without learning, is worth.

### 8.1 The tracker

[lidar_lead.py](../../pilot_sft/heads/lidar_lead.py) uses the four merged lidar sweeps a NAVSIM agent receives (0, -0.5, -1.0 and -1.5 s) and the ego poses:
- Points are moved into the current ego frame and projected onto the planned path.
- Points are kept within 1.3 m of the path, 4.3-60 m ahead, and 0.4-2.5 m above the local ground (the 10th-percentile height in each 5-m stretch).
- The obstacle's rear is the first distance with at least 8 kept points within the next 1.0 m.
- Its speed comes from a fit over the sweeps that agree. Braking is used only when all four agree.
- The result enters the guard of section 6 as a vehicle 4.5 m long. Anything on the path counts, not only cars.

The rule for joining sweeps was changed once after a synthetic unit test, before any lidar file was read.

### 8.2 Iteration 11: accuracy and first navtest score

**Accuracy** against the recordings' car ahead, in the 3,790 navtest scenes where both see one: mean absolute error 0.51 m in distance, 0.35 m/s in speed (0.43 for moving cars) and 0.33 m/s² in braking. An obstacle was found in 9,148 scenes and tracked in 8,439.

**Rule:** fewer collisions than the default (interval below 0) and PDMS not more than 0.1 lower.

| navtest, 94%, tau 0.5 s | PDMS | Collisions | Off-road | Progress | Plans capped |
|---|---|---|---|---|---|
| Lidar guard | 91.32 (-0.11, -0.40 to +0.18) | 96 (-0.49 pp, -0.72 to -0.30) | 176 | 85.58 | 1,288 |
| Lidar guard, braking ignored | 91.17 (-0.25, -0.53 to +0.02) | 115 (-0.34 pp, -0.56 to -0.16) | 176 | 85.53 | 1,161 |

**Outcome.** 60 fewer collision scenes, and no clear difference in PDMS. It failed the rule, because the PDMS point estimate was 0.11 lower and the limit was 0.1.

Source: [context_it11_lidar_guard_2026-12-04.json](../navsim_eval/results/context_it11_lidar_guard_2026-12-04.json).

### 8.3 Iteration 12: other speed steps with this guard (navtest)

| Speed | Lidar guard: PDMS / collisions | vs the default (94%) | Default without guard |
|---|---|---|---|
| 100% | 91.24 / 125 | -0.18 (-0.62 to +0.21); -0.26 pp (-0.47 to -0.06) | 90.98 / 220 |
| 97% | 91.35 / 110 | -0.08 (-0.42 to +0.23); -0.38 pp (-0.61 to -0.18) | 91.31 / 182 |
| 94% | 91.32 / 96 | -0.11 (-0.40 to +0.18); -0.49 pp (-0.72 to -0.30) | 91.43 / 156 |
| 90% | 91.09 / 86 | -0.34 (-0.65 to -0.00); -0.58 pp (-0.82 to -0.37) | 91.28 / 136 |

**Outcome.** No speed reached the required 91.43. At similar collision counts the plainly slowed default scores lower (85%: 90.93 / 118; 80%: 90.26 / 104), but no paired interval was computed for those pairs.

Source: [context_it12_lidar_speed_2026-12-04.json](../navsim_eval/results/context_it12_lidar_speed_2026-12-04.json).

### 8.4 Iteration 13: tracker settings chosen on navdev_all

**Setup.** 24 variants were scored on navdev_all: path half-width 1.0 or 1.3 m, 8 or 20 points, lowest height 0.4 or 0.7 m, speed 94, 97 or 100%. The variant with the highest PDMS and no more than iteration 11's 25 collision scenes goes to navtest once. The rule there: fewer collisions than the default (interval below 0) and PDMS no lower than 91.43.

| System | navdev_all PDMS / collisions | navtest PDMS / collisions |
|---|---|---|
| Default | 88.07 / 40 | 91.43 / 156 |
| Iteration 11's settings | 88.67 / 25 | 91.32 / 96 |
| **Pick:** lowest height 0.7 m, 94% | 88.74 / 25 | 91.39 / 95 |
| Highest dev PDMS: 1.3 m, 20 points, 0.7 m, 100% | 89.15 / 30 | not run |

The pick against the default on navtest: -0.03 PDMS (-0.32 to +0.25) and -0.50 pp collisions (-0.73 to -0.32).

**Outcome.** It failed the rule by 0.04 PDMS. The dev caps were then split by the class of the annotated box at the obstacle's position:

| Obstacle | Plans capped | Contribution to PDMS | Collision scenes removed / added |
|---|---|---|---|
| Vehicle | 136 | +1.01 | 15 / 0 |
| No annotated box | 53 | -0.28 | 1 / 0 |
| Pedestrian | 4 | -0.04 | 0 / 1 |
| Construction sign | 1 | -0.02 | 0 / 0 |

The obstacles without a box were mostly sparse and above the road: their median lowest point was 1.29 m above the ground, against 0.70 m for vehicles †. NAVSIM checks collisions against annotated boxes only.

Source: [context_it13_lidar_dev_tuning_2026-12-04.json](../navsim_eval/results/context_it13_lidar_dev_tuning_2026-12-04.json).

### 8.5 Iteration 14: skip obstacles that do not reach near the ground (lidar guard A)

**Setup.** Iteration 13's pick plus one of three filters: (A) the obstacle's points must reach down to 1.0 m or less above the ground; (B) the obstacle has at least 50 points; (C) both. One pick on navdev_all, then navtest once, with the same rule as iteration 13.

| navdev_all | PDMS | Collisions |
|---|---|---|
| **A** | **89.14** | 25 |
| B | 88.86 | 27 |
| C | 88.96 | 27 |
| Iteration 13's pick | 88.74 | 25 |

| navtest | PDMS | Collisions | Off-road | Progress | Plans capped |
|---|---|---|---|---|---|
| **Lidar guard A** | **91.64** (+0.21, -0.02 to +0.47) | **98** (-0.48 pp, -0.72 to -0.29) | 180 | 86.30 | 1,081 |
| Default | 91.43 | 156 | 193 | 86.74 | - |

**Outcome.** It met the rule. The reduction in collisions is clear; the PDMS difference is not. Against iteration 13's pick it is +0.25 PDMS (+0.09 to +0.43). On the two halves of navtest's drives it scores 91.66 / 47 against the default's 91.77 / 60, and 91.62 / 51 against 91.05 / 96. It was **not adopted**, because the system is camera-only.

**Full settings of guard A:** half-width 1.3 m, at least 8 points, lowest height 0.7 m, ground reach 1.0 m, speed 94%, tau 0.5 s, gap 2.0 m, braking on.

Sources: [context_it14_lidar_guard_hanging_2026-12-04.json](../navsim_eval/results/context_it14_lidar_guard_hanging_2026-12-04.json); the second drive half from [context_it19_guard_spacing_2026-12-04.json](../navsim_eval/results/context_it19_guard_spacing_2026-12-04.json).

### 8.6 Iterations 15 and 19: speed and spacing with guard A

**Speed (iteration 15, navdev_all, PDMS / collisions) †:** 94% 89.14 / 25; 97% 89.33 / 27; 100% 89.54 / 29. The rule (no more than 25 collision scenes) kept 94%, so there was no navtest run.

**Spacing (iteration 19, navdev_all, PDMS / collisions):**

| Gap | tau 0.3 s | tau 0.5 s | tau 0.8 s |
|---|---|---|---|
| 1.0 m | 88.98 / 27 | 89.05 / 26 | 89.06 / 25 |
| 2.0 m | 89.15 / 25 | 89.14 / 25 (guard A) | 89.21 / 25 |

The pick (2.0 m, 0.8 s) scored 91.63 / 97 on navtest, against guard A's 91.64 / 98: -0.01 PDMS (-0.05 to +0.02), no clear difference. Guard A's settings stayed.

Source: [context_it19_guard_spacing_2026-12-04.json](../navsim_eval/results/context_it19_guard_spacing_2026-12-04.json).

## 9. Experiments: holding back for other road users

### 9.1 Iteration 16: the overlap guard with recorded road users (oracle)

**Setup.** At each waypoint time, our footprint (grown by 0.5 m) is tested against every road user's footprint, predicted at constant velocity from t ≤ 0. Where they overlap, the plan is pulled back. Road users behind us are skipped, and so are those that would reach us even if we stood still. The overlap guard runs after lidar guard A.

| navdev_all | PDMS | Collisions | vs guard A |
|---|---|---|---|
| Guard A | 89.14 | 25 | - |
| + overlap guard, every road user | 89.15 | 17 | +0.02 (-0.24 to +0.31); -0.40 pp (-0.70 to -0.15) |
| + overlap guard, vehicles only | 89.13 | 18 | -0.01 (-0.26 to +0.28); -0.35 pp (-0.64 to -0.11) |

**Outcome.** With recorded road users, 8 fewer collision scenes and no clear change in PDMS. 100 plans were held back.

**A related oracle result on navtest.** Iteration 5's car-ahead guard plus this overlap guard, both fed by the recordings, scores **91.38 / 88**. Against the default that is -0.05 PDMS (-0.32 to +0.24) and -0.56 pp collisions (-0.84 to -0.31). It was the training target of a small image network that predicts when to hold back (step H in [RL_PLAN.md](../archive/RL_PLAN.md)).

Sources: [context_it16_overlap_guard_dev_2026-12-04.json](../navsim_eval/results/context_it16_overlap_guard_dev_2026-12-04.json), [rl_step_h_cnn_navtest_2026-12-05.json](../navsim_eval/results/rl_step_h_cnn_navtest_2026-12-05.json).

### 9.2 Iterations 17, 18 and 20: the same guard with road users tracked by lidar

- **Iteration 17:** lidar point clusters linked over three sweeps, with speeds from a constant-velocity fit.
- **Iteration 18:** stricter linking over four sweeps, with size checks.
- **Iteration 20:** iteration 17's moving clusters, filtered by a gradient-boosted classifier. It trained on 39,187 candidates (28% real) from 3,000 scenes in the training logs, with its threshold set for 80% precision on held-out logs.

**Rule:** on navdev_all, fewer than guard A's 25 collision scenes and PDMS no more than 0.1 below 89.14. Only then navtest, once.

| After guard A, navdev_all | PDMS | Collisions | Plans held back | Moving objects: precision / recall |
|---|---|---|---|---|
| Recordings (iteration 16) | 89.15 | 17 | 100 | - |
| Iteration 17, every cluster | 87.04 | 21 | 540 | - |
| Iteration 17, moving clusters only | 87.98 | 24 | 353 | 19% / 37% |
| Iteration 18, first version † | 89.09 | 25 | 12 | 45.5% / 7.4% |
| Iteration 20, filtered clusters | 89.07 | 23 | not recorded | 70.8% / 32.7% |

Iteration 20 passed the dev rule and went to navtest: **91.11 / 111**. Against guard A that is -0.53 PDMS (-0.70 to -0.39) and +0.11 pp collisions (+0.04 to +0.19).

**Outcome.** Every lidar version failed: iterations 17 and 18 on dev, iteration 20 on navtest. Adjusted settings of iteration 18 reached 42-44% precision with 23-25% recall, on a slightly different matching rule †.

Sources: [context_it17_lidar_overlap_dev_2026-12-04.json](../navsim_eval/results/context_it17_lidar_overlap_dev_2026-12-04.json), [context_it20_mover_filter_2026-12-04.json](../navsim_eval/results/context_it20_mover_filter_2026-12-04.json).

## 10. Experiments: the reasoner and the narrating driver (camera only at run time)

### 10.1 Design

- **Reasoner:** a separate, larger model (Gemma 4 E4B with a rank-16 LoRA). It reads three front-camera frames (-1.0, -0.5 and 0 s), the ego state and the route, and writes the line. It is meant to run about once a second and to replace the recordings as the source of lines.
- **Narrating driver:** H1's recipe, trained with two additions on 9.3% of the training samples: the reasoner's own line in the prompt, and a sentence after the path, `Narration: <what it does>: <reason>`. One front-camera frame, 4 epochs, seed 0, 944,576 samples, 29.4 h on the training workstation (RTX 4090).
- **Labels** ([reason_labels.py](../../pilot_sft/heads/reason_labels.py)) come from the recordings: the line from road users at t ≤ 0, and the narration from what the logged path does next ([narr_what.py](../../pilot_sft/heads/narr_what.py)).

### 10.2 The reasoner's accuracy

**Setup.** 1 epoch, 835 optimizer steps, learning rate 1e-4, seed 0, on lines computed from the recordings plus the annotated training lines, three times each. Measured on dev-v2 (2,000 frames) against the recordings' lines.

| Content of the line | True | Said | Precision | Recall |
|---|---|---|---|---|
| car ahead (any state) | 255 | 392 | 0.54 | 0.84 |
| stopped | 186 | 298 | 0.50 | 0.80 |
| braking | 40 | 90 | 0.16 | 0.35 |
| slower | 19 | 0 | 0 | 0 |
| cut-in | 32 | 1 | 0 | 0 |
| pedestrian | 210 | 217 | 0.74 | 0.76 |
| bike | 31 | 26 | 0.81 | 0.68 |

**Outcome.** 64.7% of lines match exactly. "Nothing notable" is kept in 76.3% of the scenes where it is true. On the 100 annotated dev lines, 16% match exactly. Accuracy is lowest for the states that need motion: braking, slower and cut-in.

Source: [reasoner_v1_dev_2026-12-05.json](../navsim_eval/results/reasoner_v1_dev_2026-12-05.json). Code: [reasoner.py](../../pilot_sft/reasoner.py).

### 10.3 Does the line help driving?

**The driver's own text paths, navdev_all** (ADE = mean distance to the human's path):

| | PDMS | Collisions | Off-road | dev-v2 ADE |
|---|---|---|---|---|
| With the reasoner's lines | 84.11 | 40 | 131 | 0.793 m |
| Without lines | 84.21 | 35 | 135 | 0.729 m |

Lines minus no lines: -0.09 PDMS (-0.59 to +0.37) and +5 collision scenes (-0.9 to +12.3). No clear difference. The interval resamples 11 drives 5,000 times.

Source: [narrating_driver_text_2026-12-06.json](../navsim_eval/results/narrating_driver_text_2026-12-06.json).

**With a path generator and RL on the driver's features.** The default's own path generator comes from a longer series of RL runs. The comparison therefore uses one shorter recipe on both feature sets: a supervised path generator, then 5,000 RL updates from its epoch 10, then 94% speed.

| navdev_all | PDMS | Collisions | vs the same recipe on H1's features |
|---|---|---|---|
| On H1's features | 85.78 | 50 | - |
| On the narrating driver's features, with lines | 85.30 | 61 | -0.48 (-2.02 to +0.89); +11 scenes (-3 to +27) |
| On the narrating driver's features, without lines | 85.20 | 62 | -0.57 (-2.00 to +0.82); +12 scenes (-2 to +27) |
| Default system, for reference | 88.07 | 40 | - |

**Outcome.** No clear difference in any comparison. The rule set before the runs required a better result than H1's for a navtest run, so there was none.

Source: [narrating_driver_chain_2026-12-06.json](../navsim_eval/results/narrating_driver_chain_2026-12-06.json).

### 10.4 Does the driver read the line?

Every dev-v2 line was replaced by one fixed text, and the new paths were compared with those under the reasoner's lines (1,999 scenes).

| Every line replaced by | Mean change of the distance at 4 s | Paths changed by more than 1 m |
|---|---|---|
| "nothing notable" | +0.04 m | 53 (36 longer, 17 shorter) |
| "car ahead braking" | -0.45 m | 218 (8 longer, 210 shorter) |

In the 388 scenes whose own line said that a car ahead was braking or stopped, "nothing notable" lengthened the path by 0.24 m on average.

**Outcome.** The line changes the path, by a small amount.

Source: [narrating_driver_line_edit_2026-12-06.json](../navsim_eval/results/narrating_driver_line_edit_2026-12-06.json).

### 10.5 Is the narration faithful?

| Test (dev-v2, 2,000 items) | Result |
|---|---|
| The "what" matches the driver's own path | 92.5% (along the road 95.6%, sideways 96.7%) |
| The same "what" matches the human's path | 64.8% |
| The "what" matches when the default system's 94% path is written into the answer | 87.0% (along the road 90.1%, sideways 96.8%) |
| It narrates when the prompt has no line | 0 of 2,000 |
| It gives a reason | 303 answers, of which 169 repeat the line |

**The reason, tested by masking.** In 97 scenes whose answer named a car ahead, that car was painted out of the image. In a control run an equal patch elsewhere was painted out. The reading was fixed before the run: the reason refers to the car if masking the car removes the reason at least twice as often as masking the control.

| Of 97 answers, how many name a car ahead | Image unchanged | Car masked | Control patch masked |
|---|---|---|---|
| With the reasoner's line | 95 | 6 | 93 |
| With the line set to "nothing notable" | 80 | 1 | 79 |

With the reasoner's line, masking the car also lengthened the path by 2.24 m at 4 s, and masking the control by 0.12 m.

**Outcome.** The "what" describes the driver's own path, and the "car ahead" reason depends on the car in the image. The narration appears only when the prompt contains a line. Later narrators that work without a line are in [NARRATION_PLAN.md](../archive/NARRATION_PLAN.md).

Sources: [narrating_driver_narration_what_2026-12-06.json](../navsim_eval/results/narrating_driver_narration_what_2026-12-06.json), [narrating_driver_forced_default_2026-12-06.json](../navsim_eval/results/narrating_driver_forced_default_2026-12-06.json), [narrating_driver_why_mask_2026-12-06.json](../navsim_eval/results/narrating_driver_why_mask_2026-12-06.json). Code: [narr_view.py](../../pilot_sft/heads/narr_view.py), [narr_forced.py](../../pilot_sft/heads/narr_forced.py), [narr_why_mask.py](../../pilot_sft/heads/narr_why_mask.py).

## 11. What did not work

| Attempt | Result |
|---|---|
| Lines in the prompt without training | content effect within ±0.1 PDMS and ±1 collision scene (dev) |
| Post-training H1 and the path generator with lines (iterations 1-2) | line ignored; navdev PDMS 3.1-3.5 lower without lines |
| Branch on the frozen system (iteration 3) | reads any line as "slow down"; on navtest no clear difference from an 80% speed step |
| A line on every training scene (iteration 4) | own lines slightly worse than one fixed line; both 3 PDMS below the default |
| Guard with the car ahead's position only (iteration 6) | 87.59 / 231 |
| Guard for every road user in a corridor (iteration 7) | 90.42 / 112, no clear difference from an 80% speed step |
| Guard fed by camera probes (iterations 9-10) | one frame: no change; three frames: 49 more collision scenes |
| Overlap guard fed by lidar clusters (iterations 17, 18, 20) | failed on dev or on navtest |
| The reasoner's lines for driving | no clear difference |

## 12. Caveats and known limits

- **navtest was used repeatedly.** The 94% speed step and the guard's tau were chosen on it. Iterations 5-20 scored 29 sets of guarded paths there. Iterations 13, 14, 19 and 20 chose their settings on navdev_all, but their design followed earlier navtest results.
- **navdev_all has only 11 drives.** Its ranking did not hold on navtest for iterations 3 and 20.
- **Single seeds** for every trained part.
- **Lidar guard A ignores obstacles that stay more than 1.0 m above the ground.** NAVSIM scores collisions against annotated boxes only, so its score cannot show a collision with such an object.
- **Open-loop scoring.** NAVSIM scores one 4-s plan against replayed traffic. No guard was tested in a closed loop.
- **The reasoner's delay is not simulated on dev.** There, the line is written at the frame where it is used. In training, some lines were 0.5 s old.
- **Results marked †** cannot be checked against a file in the repo.

## 13. How to reproduce

[MODELS.md](../../pilot_sft/MODELS.md) lists the saved runs with checksums: `cue_v0_it1`, `cue_v0_it2`, `cue_branch_it3`, `cue_branch_it4`, `lead_probe_it9`, `lead_probe_it10`, `reasoner/gemma4-e4b-lora-v1` and `qwen35-0.8b-v1hard-rn-p12-visfull-ep4`. Each script's docstring gives its full usage. `<...>` marks a placeholder.

**Guard with recorded state (iteration 5):**
```bash
python pilot_sft/heads/postprocess.py run-variants --run c-r152-l12-18-24-s2-soup-b0 --weights avg_3000_5000 --variants speed094
python pilot_sft/heads/lead_guard.py states --filter <navtest scene filter yaml> --logs <navsim_logs/test> --out <leads.json>
python pilot_sft/heads/lead_guard.py guard --paths <speed094 folder> --leads <leads.json> --tau 0.5 --out <guarded folder>
```

| Variant | Change to the commands above |
|---|---|
| Iteration 6 | `guard --mode zero`, `--mode const`, or `--noise-pos 1 --noise-speed 1` |
| Iteration 7 | `states --velocity`, then `guard --corridor` |
| Iteration 8 | `guard --tracker-sigma <m>`, with and without `--mode const` |
| Iteration 16 | `states --velocity`, then `guard --overlap all` (or `vehicle`) |
| Iteration 19 | `guard --gap <m> --tau <s>` |

**Lidar guard A (iteration 14):**
```bash
python pilot_sft/heads/lidar_lead.py files --inputs <navtest_inputs.json> --logs <navsim_logs/test> --out <files.txt>
# extract the listed sweeps from the public OpenScene test lidar archives into <sensor_blobs/test>
python pilot_sft/heads/lidar_lead.py track --inputs <navtest_inputs.json> --logs <navsim_logs/test> \
    --sensor <sensor_blobs/test> --paths <speed094 folder> --set z_lo=0.7 --set h_floor=1.0 --out <dir>
python pilot_sft/heads/lead_guard.py guard --paths <speed094 folder> --leads <dir>/leads_lidar.json --tau 0.5 --out <guarded folder>
```

**Scoring:**
```bash
LIST=<file of "<name> <predictions folder>" lines> sbatch -A <account> -p shared --cpus-per-task=64 --time=01:30:00 \
    scripts/anvil/navsim_eval/score_many.sbatch          # SPLIT=navdev_all for the dev split
python pilot_sft/heads/navtest_summary.py --exp $NAVSIM_EXP_ROOT --names <file of names> --ref <the default's score name> \
    --drives <drives_navtest.json> --out <json>          # --split navdev_all for the dev split
```

**Other parts, in order:**
- **Iteration 3:** `cue_gen.py` (simulated lines), `cue_branch_train.py`, `cue_branch_eval.py`. The controls are `--shuffle-seed` and `--constant-line`; `--speed-only` writes the speed-only form.
- **Iteration 4:** `cue_it4_pool.py`, `cue_gen.py`, `cache_features.py`, then `cue_branch_it4.py lines`, `train` and `navtest`.
- **Camera probes:** `lead_probe.py train`, `eval` and `predict`. Iteration 10 first runs `past_frames.py` and adds `--layer 18 --frames 3 --past-store --past-map`.
- **Reasoner and narrating driver:** `reason_labels.py`; `reasoner.py data`, `train`, `predict` and `score`; `narr_view.py`; H1's training settings on the new view ([train_lora.py](../../pilot_sft/train_lora.py)); then `narr_forced.py` and `narr_why_mask.py`.

**Tests:**
```bash
python -m pytest tests/data/test_head_cues.py tests/data/test_head_cue_branch.py tests/data/test_head_context_tools.py \
    tests/data/test_head_narr_view.py tests/data/test_head_narr_forced.py tests/data/test_head_narr_why_mask.py
```

## 14. Not done

- A camera-based source of the car ahead's motion that meets the specification (about 0.3 m/s and 1 m/s²).
- A learned lidar detector and tracker for the overlap guard.
- Lidar guard A in a closed loop.
- Training a driver on the v0.3 lines. Whether lines about traffic controls belong in training for a score without a traffic-light term was left open.
- A training target that rewards following the line's content, or many more annotated scenes.
