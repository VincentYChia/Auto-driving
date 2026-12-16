# Safety study: do the safety methods only slow the car down? And the stitched re-planning replay

**Scope.** This report covers work from 2026-12-12 to 2026-12-13 on one claim: on NAVSIM, the collision reductions of a single-camera planner come from driving slower everywhere, not from slowing where it is risky. It covers the matched-slowing test, the targeting index, a probe of how well one camera frame tells risky scenes apart, a replay in which the planner is asked again during the 4-s plan, and a literature survey. An earlier analysis of collision types (2026-12-05) is included because the study builds on it.

**Status: partly done, stopped.** The tests on our own models, the probe and the replay are done. The tests on published models, the theoretical bound and a camera-only method were not started.

**The registered condition "one frame cannot tell risk apart" was not met.** It required an AUROC of at most 0.80 for one camera frame and at least 0.90 for the recorded state of the car ahead. The measured values are 0.88-0.89 and 0.85. The planned argument, that missing input information forces uniform slowing, therefore has no support in its registered form.

## 1. Key results

| Question | Result | Split |
|---|---|---|
| Do our RL safety rewards beat plain slowing at the same collision count? | No. B1, B2 and E3 score 0.36-0.69 PDMS **below** the default's path generator slowed to the same count, all intervals below 0 | navtest, 12,146 |
| Do they slow where it is risky? | No. They slow calm scenes about two to four times as much as risky ones (targeting index 0.24-0.52; uniform slowing = 1) | navtest, 12,112 |
| Can one camera frame tell risky scenes apart? | AUROC 0.878 (0.853-0.898) and 0.894 (0.871-0.912) with two probe designs | navtest, 12,146 |
| Does the recorded state of the car ahead do better? | No: 0.852 (0.832-0.866) | navtest, 12,146 |
| Does re-planning every 1.0 s reduce the default's collisions? | 18 against 36 collision scenes. Raw interval includes 0 (-0.9 to +0.1% of scenes). After subtracting the replay's own cost it is at the edge (-0.9 to -0.0%) | 4,242 navtest scenes |
| Does it reduce them without the speed step? | Yes: 30 against 60 (-1.2 to -0.2% of scenes), no clear PDMS change, 1.4 lower progress | 4,242 navtest scenes |
| Does re-planning every 0.5 s help? | No: no clear collision change and 4.3-4.4 lower PDMS | 4,242 navtest scenes |
| Does it need new camera images? | Yes: with the old image, 178 collision scenes instead of 18 at 1.0 s | 4,242 navtest scenes |

Sources are given in each section.

## 2. Definitions

- **PDMS:** NAVSIM v1.1's score per plan, ×100 here. **Progress** is its ego-progress term (×100). **Off-road scenes** fail its drivable-area term.
- **Collision scene:** a scene whose no-at-fault-collision sub-score is exactly 0 ([navtest_summary.py](../../pilot_sft/heads/navtest_summary.py)).
- **navtest:** the official test split, 12,146 scenes from 44 drives. **navdev_all:** our dev split, 1,990 scenes from 11 drives.
- **Drive-level bootstrap:** whole drives are resampled with replacement. All intervals are 95%, and all differences are paired by scene.
- **H1:** the supervised model: Qwen3.5-0.8B, LoRA rank 32 on the language model, vision encoder fully trained, v1-hard data (236,133 samples), 4 epochs, one front camera, path written as text (85.6 PDMS).
- **Path generator:** the flow-matching network that turns H1's hidden states into 8 waypoints over 4 s. **B0** is its checkpoint after RL on the PDMS reward.
- **Speed step f:** the path is kept, and the car is moved to fraction f of the planned distance at each time.
- **Default system:** H1 frozen + B0 + speed step 0.94: 91.43 PDMS, 156 collision scenes on navtest. **B0 at 100%** is the same system without the speed step: 90.98 PDMS, 220 collision scenes.

**The safety variants tested.** The RL runs all start from the same checkpoint as B0, with the same scenes and length. B0 is therefore their control run, not their parent. Details: [RL_PLAN.md](../archive/RL_PLAN.md), steps B, E and H.

| Name | Change |
|---|---|
| B1 | a sample that collides or leaves the road gets a fixed negative advantage; a quarter of the scenes are replayed failures |
| B2 | B1 + a penalty when the plan fails a 2-s time-to-collision check that the human's path passes |
| E1 / E2 | collision penalty of 2 / 10 in the reward |
| E3 | penalty 10 + B1's changes |
| Step H | the default + a small image network on three camera frames that shortens the plan |
| Lidar guard A | the default + a rule that keeps the plan behind the first obstacle seen by lidar. A reference, not camera-only; see [report 06](06_context_and_collision_guards.md) |

## 3. Setup common to all parts

- The plan, the definitions and the reading of each result were written in [SAFETY_STUDY_PLAN.md](../archive/SAFETY_STUDY_PLAN.md) before the runs. Those are called **registered** below. Later changes are marked *post hoc*.
- The recordings (boxes, speeds) label risk and feed oracle references. They are never a model input unless a row says "oracle". Nothing was trained on navtest.
- All trained parts are single seeds.
- **The † mark.** These values have no result file in the repo and come from the plan document only.

## 4. Background: what kinds of collisions remain (2026-12-05)

**Question.** What does the default system hit, and what did collision-first RL (E3) remove? Both at 94% speed.

| | Default, navdev_all | E3, navdev_all | Default, its own RL training scenes |
|---|---|---|---|
| Collision scenes | 40 of 1,990 | 30 of 1,990 | 185 † of 101,466 |
| NAVSIM type: front / stopped object / lateral / rear | 23 / 13 / 4 / 0 | 18 / 7 / 5 / 0 | 85 / 81 / 18 / 1 |
| Object: vehicle / pedestrian / bicycle / other | 37 / 2 / 1 / 0 | 28 / 1 / 1 / 0 | 148 / 27 / 8 / 2 |
| Its heading: same direction / crossing / oncoming | 22 / 11 / 7 | 15 / 8 / 7 | 91 / 47 / 47 |
| Hit between 3 and 4 s into the plan | 30 | 22 | 153 |
| Ego below 1 m/s at the start | 18 | 12 | 50 |
| The human's path also collides | 8 | 6 | 0 |

**Outcome.** Front collisions with a vehicle moving our way are 22 of 40 (55%), below the 60% set in advance for making a car-ahead detector the only target. Crossing road users are the next largest class (11 of 40). Most collisions happen late in the plan.

Source: [rl_step_g_collision_types_2026-12-05.json](../navsim_eval/results/rl_step_g_collision_types_2026-12-05.json) (the 101,466 † is from [RL_PLAN.md](../archive/RL_PLAN.md), step G). Code: [collision_types.py](../../pilot_sft/heads/collision_types.py).

## 5. The matched-slowing test

**Question.** Is a safety method better than simply driving its base slower until it has the same number of collisions?

**Method** ([matched_gap.py](../../pilot_sft/heads/matched_gap.py)).
1. B0's plans are scored at several speed steps. This is the **slowing curve**.
2. For a method with N collision scenes, the two neighbouring curve points are mixed per scene so that the mix also has N.
3. The **matched gap** is the method minus that mix. The method is *above*, *on* or *below* the curve when the PDMS interval is above 0, includes 0, or is below 0.

**The slowing curve of B0 (navtest)**

| Speed | 100% | 97% | 94% | 91% | 90% | 88% | 85% | 80% | 75% | 70% |
|---|---|---|---|---|---|---|---|---|---|---|
| Collision scenes | 220 | 182 | 156 | 142 | 136 | 129 | 118 | 104 | 90 | 90 |
| PDMS | 90.98 | 91.31 | 91.43 | 91.32 | 91.28 | 91.17 | 90.93 | 90.26 | 89.34 | 88.15 |
| Progress | 87.80 | 87.40 | 86.74 | 85.82 | 85.51 | 84.81 | 83.69 | 81.55 | 79.25 | 76.74 |

Source: [default_speed_curve_full_2026-12-15.json](../navsim_eval/results/default_speed_curve_full_2026-12-15.json).

**Matched gaps (navtest)**

| Method | Collisions | PDMS | Slowed B0 at that count | Gap in PDMS | Gap in progress | Place |
|---|---|---|---|---|---|---|
| B1 | 159 | 90.72 | 91.41 | -0.69 (-1.0 to -0.4) | -2.27 (-3.0 to -1.5) | **below** |
| B2 | 141 | 90.96 | 91.31 | -0.36 (-0.6 to -0.1) | -1.42 (-2.2 to -0.7) | **below** |
| E3 | 152 | 90.81 | 91.40 | -0.59 (-0.8 to -0.4) | -1.59 (-2.1 to -1.1) | **below** |
| B1 + 94% speed | 116 | 90.53 | 90.83 | -0.30 (-0.5 to -0.1) | -0.59 (-1.1 to 0.0) | **below** |
| B2 + 94% speed | 120 | 90.51 | 90.97 | -0.46 (-0.7 to -0.2) | -1.46 (-2.2 to -0.8) | **below** |
| E3 + 94% speed | 123 | 90.58 | 91.04 | -0.46 (-0.7 to -0.3) | -1.12 (-1.5 to -0.7) | **below** |
| E1 | 205 | 91.27 | 91.11 | +0.15 (0.0 to +0.3) | +0.23 (+0.1 to +0.4) | on |
| Step H | 155 | 91.30 | 91.42 | -0.11 (-0.3 to 0.0) | -0.37 (-0.6 to -0.2) | on |
| E2 | 224 | 90.71 | - | - | - | outside: more collisions than B0 at 100% |
| Lidar guard A | 98 | 91.64 | 90.26 (80% speed, 104 collision scenes) | +1.38 (+1.00 to +1.73) | +4.75 | **above** (paired with the nearest scored speed, not a mix) |

**Outcome.**
- Every RL variant that includes B1's changes (B1, B2, E3) is below the curve, with and without the speed step.
- E1 and step H do not differ clearly from plain slowing.
- **The lidar guard is above the curve.** Against B0 at 80% speed it scores +1.38 PDMS (+1.00 to +1.73) with no clear difference in collisions (−0.05 percentage points, −0.34 to +0.18). Against B0 at 75% it scores +2.30 (+1.86 to +2.71), also with no clear difference in collisions (+0.07, −0.21 to +0.30). Source: [default_speed_curve_full_2026-12-15.json](../navsim_eval/results/default_speed_curve_full_2026-12-15.json).
- Below 75% speed, slowing further does not reduce collision scenes (90 at both 75% and 70%).
- For the guard fed by recorded state instead of lidar, a paired comparison exists: +0.78 PDMS (+0.50 to +1.06) against B0 at 85%, with collisions matched to +0.02 percentage points ([iteration 5](../navsim_eval/results/context_it5_lead_guard_2026-12-03.json)).

Source: [safety_wp2_matched_gap_2026-12-12.json](../navsim_eval/results/safety_wp2_matched_gap_2026-12-12.json).

## 6. The targeting index

**Question.** Does a method slow down in risky scenes, or everywhere?

**Method** ([targeting_index.py](../../pilot_sft/heads/targeting_index.py)). Slowdown = 1 − (length of the method's plan) / (length of the base plan). **Index** = mean slowdown in risky scenes / mean slowdown in calm scenes. Uniform slowing scores 1. Scenes whose base plan is under 1 m are left out, which keeps 12,112 scenes. 1,000 bootstrap resamples.

**Risk label** ([risk_labels.py](../../pilot_sft/heads/risk_labels.py)). It comes from the recordings. The ego is assumed to hold its current speed along its logged path for 4 s:
- **Risky:** the time to contact with the car ahead falls below 4 s, or that car brakes at 2 m/s² or more over some 1-s window. A car that cuts in counts. 3,830 navtest scenes (31.5%).
- **Calm:** no vehicle, bicycle or pedestrian within 1.8 m of that path, up to 40 m ahead. 5,471 navtest scenes †.

| Method | Base | Slowdown, risky | Slowdown, calm | Risky minus calm (points) | Index |
|---|---|---|---|---|---|
| B0 at 94% (check: uniform) | B0 | 6.2% | 6.1% | +0.2 (+0.1 to +0.2) | 1.03 (1.02-1.03) |
| B0 at 90% (check: uniform) | B0 | 10.2% | 10.1% | +0.1 (+0.1 to +0.2) | 1.01 (1.01-1.02) |
| B1 | B0 | 2.9% | 12.1% | -9.2 (-10.2 to -7.7) | **0.24** (0.20-0.31) |
| B2 | B0 | 6.6% | 12.6% | -6.1 (-7.4 to -4.1) | **0.52** (0.46-0.62) |
| E3 | B0 | 5.6% | 11.4% | -5.8 (-6.5 to -5.0) | **0.49** (0.44-0.55) |
| E1 | B0 | 0.1% | -0.5% | +0.6 (+0.3 to +0.9) | not meaningful |
| E2 | B0 | -0.5% | 3.2% | -3.7 (-4.4 to -2.9) | not meaningful |
| Step H | default | 1.8% | 0.1% | +1.6 (+1.3 to +2.0) | 13 (8-21) |
| Lidar guard A | default | 2.2% | 1.6% | +0.6 (-0.4 to +1.5) | 1.39 (0.84-2.56) |

The index divides by the calm slowdown, so it is not meaningful or very large when that is near 0 (E1, E2, step H). The difference column is the safer reading there. Against B0 at 100% instead of the default, step H scores 1.28 (1.23-1.34) and lidar guard A 1.10 (0.98-1.22).

**Outcome.**
- The expectation written before the run was an index near 1 for every trained variant and well above 1 for the lidar guard. Neither held.
- B1, B2 and E3 slow calm scenes **more** than risky ones.
- The lidar guard does not differ clearly from uniform slowing on this index. The label looks along the human's logged path, and the guard reacts to obstacles on its own planned path.
- Step H does slow more in risky scenes, by 1.6 points.

**Limit.** In many risky scenes B0 already plans a short path, so there is less left to slow. The check planned for this, the index on scenes where B0's plan is not already short, was not run.

Source: [safety_wp2_targeting_2026-12-12.json](../navsim_eval/results/safety_wp2_targeting_2026-12-12.json).

## 7. The one-frame risk probe

### 7.1 Question and registered reading

**Question.** How well can each kind of input tell risky scenes from the rest? If one frame cannot, then no loss or reward could make a one-frame planner slow only where it is risky.

**Reading fixed before the run:**

| Condition | Meaning |
|---|---|
| One frame ≤ 0.80 AUROC **and** recorded state ≥ 0.90 | the information argument has force; continue as planned |
| One frame ≥ 0.90 | one frame already separates risk; the claim becomes "methods do not use information they have" |
| In between | report as measured |

### 7.2 Setup

[risk_probe.py](../../pilot_sft/heads/risk_probe.py) trains one reader per input on 22,638 † training scenes outside H1's own training set (1,403 † of them risky, 6.2%). Held-out logs choose the checkpoint. Every reader is tested on navtest.

| Input | Reader |
|---|---|
| One frame | H1's hidden states (layers 12, 18, 24) + ego state, in a small network |
| Three frames | layer 18 of the current frame and of the frames 0.5 s and 1.0 s earlier, each encoded separately by H1, + ego state |
| One frame, layer 18 | the control for three frames |
| Ego state only | gradient-boosted trees |
| Recorded state (oracle) | ego state + the recorded car ahead at t ≤ 0 (present, distance, speed, acceleration), gradient-boosted trees |

The neural readers were built in two designs: attention pooling, and mean pooling. The registered rule takes the higher one for each input.

### 7.3 Result (navtest, 12,146 scenes, 3,830 risky, 1,000 bootstrap resamples)

| Input | Attention pooling | Mean pooling |
|---|---|---|
| One frame, layers 12/18/24 | 0.878 (0.853-0.898) | **0.894 (0.871-0.912)** |
| One frame, layer 18 | 0.851 (0.825-0.874) | 0.877 (0.852-0.898) |
| Three frames, layer 18 | 0.847 (0.821-0.867) | 0.887 (0.861-0.906) |

| Input | Trees |
|---|---|
| Ego state only | 0.789 (0.771-0.805) |
| Recorded state (oracle) | 0.852 (0.832-0.866) |

| Paired difference | AUROC |
|---|---|
| Recorded state minus one frame (attention) | -0.026 (-0.047 to -0.004) |
| Ego state only minus one frame (attention) | -0.089 (-0.110 to -0.063) |
| Three frames minus one frame, layer 18, attention | -0.004 (-0.014 to +0.004) |
| Three frames minus one frame, layer 18, mean pooling | +0.010 (+0.003 to +0.016) |

**Outcome.**
- **The registered "one frame cannot tell risk apart" condition was not met, on either side.** One frame scores 0.878-0.894, not 0.80 or less. The recorded state scores 0.852, not 0.90 or more.
- One frame also stays below the 0.90 of the opposite condition, so the registered reading is "in between". The interval of the better design reaches 0.912.
- The recorded present state of the car ahead is not an upper limit on what one frame gives.
- Two earlier frames add at most about 0.01 AUROC in this setup.

**Interpretation (not tested):** what the readers miss is mostly what happens after t = 0, such as later braking and cut-ins.

### 7.4 Sensitivity to the risk label

Every reader was retrained for each label. One frame = attention pooling. The last column is paired.

| Time to contact below | Braking at least | One frame | Ego only | Recorded state | Recorded state minus one frame |
|---|---|---|---|---|---|
| 2 s | 1 m/s² | 0.871 | 0.744 | 0.817 | -0.054 (-0.069 to -0.035) |
| 2 s | 2 m/s² | 0.817 | 0.705 | 0.832 | +0.016 (-0.008 to +0.041) |
| 2 s | 3 m/s² | 0.777 | 0.725 | 0.824 | +0.047 (+0.029 to +0.069) |
| 3 s | 1 m/s² | 0.868 | 0.758 | 0.833 | -0.035 (-0.052 to -0.016) |
| 3 s | 2 m/s² | 0.864 | 0.709 | 0.823 | -0.041 (-0.065 to -0.016) |
| 3 s | 3 m/s² | 0.858 | 0.737 | 0.822 | -0.036 (-0.061 to -0.010) |
| 4 s | 1 m/s² | 0.857 | 0.764 | 0.841 | -0.016 (-0.031 to +0.001) |
| **4 s** | **2 m/s²** (registered) | 0.878 | 0.789 | 0.852 | -0.026 (-0.047 to -0.004) |
| 4 s | 3 m/s² | 0.871 | 0.794 | 0.864 | -0.008 (-0.030 to +0.017) |

**Outcome.** The recorded state stays below 0.90 for every label (0.817-0.864), so the condition fails for every label. One frame is clearly better than the recorded state for five labels and clearly worse for one (2 s, 3 m/s²). For three there is no clear difference.

Sources: [safety_wp4c_navtest_2026-12-12.json](../navsim_eval/results/safety_wp4c_navtest_2026-12-12.json), [safety_wp4c_followups_2026-12-12.json](../navsim_eval/results/safety_wp4c_followups_2026-12-12.json).

## 8. The stitched re-planning replay

### 8.1 Question and loop

**Question.** NAVSIM scores one 4-s plan made at t = 0. Does slowing down stand in for the re-planning that a real car would do?

[replan_stitch.py](../../pilot_sft/heads/replan_stitch.py) asks the planner again every k seconds (k = 1.0 or 0.5):
1. At t = 0 the model plans as usual.
2. NAVSIM's own simulator drives the plan and gives the ego state at the next query time.
3. The model is asked again with the logged camera frame of that time, the simulated speed and acceleration, the past poses (logged before t = 0, simulated after) and the logged route command.
4. The first k seconds of each plan are joined into one 4-s trajectory, which the unchanged NAVSIM v1.1 scorer scores.

**Analysis set.** NAVSIM's test release has all the needed future camera frames for only **4,242 of 12,146** navtest scenes (35%). All results below are on this set, paired against the same model's single t = 0 plan unless stated otherwise.

**Reading fixed before the run:** if B0 at 100%, re-planned every 0.5 s, has no more collision scenes than the default's single plan **and** higher progress, re-planning does the work that slowing did.

### 8.2 A correction before any valid result: where a new plan is anchored

The first runs placed each new plan at the simulated ego pose. They scored 54-58 PDMS † at k = 0.5 s and are **invalid**. A test without any model, on 300 scenes, showed the cause: the camera image is taken from the logged pose, so the plan must be anchored relative to that pose.

| What was used as the plan at each query, k = 0.5 s † | Stitched PDMS | Single-plan PDMS |
|---|---|---|
| The t = 0 plan, re-expressed | 91.62 | 91.62 |
| The human's future, anchored where it really lies | 91.80 | 91.80 |
| The human's future, anchored at the simulated pose | 51.45 | 91.80 |
| The human's future, **hybrid anchor** | 89.80 | 91.80 |

The **hybrid anchor** uses the logged heading and sideways position, and the simulated position along the road. All results below use it.

### 8.3 The replay's own floor

The hybrid anchor still costs something, even with a perfect planner. [replan_oracle.py](../../pilot_sft/heads/replan_oracle.py) measures this by using the human's own future as the plan at every query, on all 4,242 scenes.

| Interval, speed | PDMS, single → stitched | Collision scenes | Progress | Drivable-area score |
|---|---|---|---|---|
| 1.0 s, 100% | 90.61 → 89.58 | 2 → 3 | 82.88 → 83.09 | 96.61 → 96.04 |
| 1.0 s, 94% | 89.54 → 88.50 | 0 → 3 | 80.30 → 81.94 | 96.51 → 95.33 |
| 0.5 s, 100% | 90.61 → 88.54 | 2 → 8 | 82.88 → 82.84 | 96.61 → 96.39 |
| 0.5 s, 94% | 89.54 → 87.63 | 0 → 14 | 80.30 → 82.01 | 96.51 → 96.28 |

"Floor-adjusted" below means that this human change is subtracted scene by scene.

### 8.4 Results against the same model's single plan

**Raw**

| Run | Collision scenes, run / single | Δ collisions (% of scenes) | PDMS, run / single | Δ PDMS | Δ progress | Off-road scenes, run / single |
|---|---|---|---|---|---|---|
| Default, every 1.0 s | **18 / 36** | -0.9 to +0.1 | 90.25 / 90.85 | -0.60 (-1.8 to +0.5) | -1.81 (-3.0 to -0.7) | 107 / 69 |
| B0 at 100%, every 1.0 s | **30 / 60** | -1.2 to -0.2 | 89.65 / 90.11 | -0.46 (-1.5 to +0.8) | -1.40 (-2.5 to -0.2) | 155 / 88 |
| Default, every 0.5 s | 50 / 36 | -0.3 to +1.1 | 86.49 / 90.85 | -4.36 (-5.8 to -3.2) | -5.37 (-7.1 to -3.6) | 110 / 69 |
| B0 at 100%, every 0.5 s | 54 / 60 | -0.7 to +0.5 | 85.83 / 90.11 | -4.28 (-5.4 to -3.2) | -4.10 (-5.8 to -2.3) | 177 / 88 |
| Default, 1.0 s, **stale image** | 178 / 36 | +1.9 to +5.1 | 80.13 / 90.85 | -10.72 (-12.8 to -8.9) | -7.75 (-9.7 to -5.9) | 280 / 69 |
| Default, 0.5 s, **stale image** | 278 / 36 | +3.6 to +8.2 | 79.32 / 90.85 | -11.53 (-14.7 to -8.7) | -9.76 (-11.8 to -8.1) | 130 / 69 |
| B0 at 100%, 0.5 s, **stale image** | 388 / 60 | +5.2 to +10.7 | 74.31 / 90.11 | -15.80 (-18.6 to -13.4) | -12.02 (-13.8 to -10.3) | 254 / 88 |

"Stale image" is the control: every query gets the t = 0 camera image again, with the simulated speed as before.

**Floor-adjusted**

| Run | Δ collision scenes (% of scenes) | Δ PDMS | Δ progress |
|---|---|---|---|
| Default, every 1.0 s | -21 (-0.9 to -0.0) | +0.44 (-1.0 to +2.1) | -3.44 (-4.5 to -2.4) |
| B0 at 100%, every 1.0 s | -31 (-1.2 to -0.3) | +0.57 (-0.6 to +2.0) | -1.61 (-2.5 to -0.6) |
| Default, every 0.5 s | 0 (-0.6 to +0.6) | -2.45 (-3.8 to -1.1) | -7.07 (-8.6 to -5.6) |
| B0 at 100%, every 0.5 s | -12 (-0.8 to +0.3) | -2.21 (-3.4 to -0.8) | -4.06 (-5.5 to -2.6) |
| Default, 1.0 s, stale image | +139 (+1.9 to +5.0) | -9.68 (-11.7 to -8.0) | -9.39 (-11.3 to -7.6) |
| Default, 0.5 s, stale image | +228 (+3.4 to +7.8) | -9.62 (-12.3 to -7.3) | -11.47 (-13.5 to -9.9) |
| B0 at 100%, 0.5 s, stale image | +322 (+5.1 to +10.5) | -13.73 (-16.4 to -11.5) | -11.98 (-13.9 to -10.3) |

**Outcome.**
- **Every 1.0 s:** B0 at 100% has clearly fewer collision scenes (30 against 60) and no clear PDMS change. The default goes from 36 to 18, but its raw interval includes 0, and its adjusted interval ends at -0.0 after rounding. Progress is clearly lower in both.
- **Every 0.5 s:** PDMS and progress are clearly lower, with no clear change in collisions.
- **Off-road scenes rise in every re-planned run.** For comparison, the floor alone adds about 24 (100%) and 50 (94%) off-road scenes at 1.0 s, derived from its drivable-area scores. No interval was computed for this.

### 8.5 New images or only a new state?

Both runs of a pair are re-planned, so the raw difference is the right one (see section 12).

| Live minus stale image | Collision scenes, live / stale | Δ PDMS |
|---|---|---|
| Default, 1.0 s | 18 / 178 (-5.4 to -2.5% of scenes) | +10.13 (+8.6 to +12.0) |
| Default, 0.5 s | 50 / 278 | +7.17 (+5.1 to +9.6 †) |
| B0 at 100%, 0.5 s | 54 / 388 | +11.52 (+9.2 to +14.1 †) |

**Outcome.** The collision reduction needs the new camera images. Re-planning from a new state with the old image is much worse than not re-planning.

### 8.6 Does slowing stand in for re-planning?

**The registered test: B0 at 100%, re-planned, against the default's single plan** (36 collision scenes, 90.85 PDMS, 85.46 progress)

| Interval | Collision scenes | PDMS | Progress | Condition met? |
|---|---|---|---|---|
| 0.5 s (registered) | 54 | 85.83 | 82.64 | **No** |
| 1.0 s (*post hoc*, added after the 0.5-s result) | 30 (-0.6 to +0.4% of scenes) | 89.65: -1.20 (-2.2 to -0.2) | 85.34: -0.12 (-1.2 to +1.0) | Collisions yes on the point estimate, progress **no** |

At 1.0 s the floor-adjusted differences are -7 collision scenes (-0.7 to +0.4%), -0.17 PDMS (-1.3 to +1.0) and -0.33 progress (-1.4 to +0.6). So the raw PDMS is clearly lower, and only the adjusted one shows no clear difference.

**What the 94% speed step changes, with and without re-planning** (point values)

| | B0 at 100% → default (94%), collision scenes | PDMS |
|---|---|---|
| Single plan | 60 → 36 | 90.11 → 90.85 |
| Re-planned every 1.0 s | 30 → 18 | 89.65 → 90.25 |
| Re-planned every 0.5 s | 54 → 50 | 85.83 → 86.49 |

**Outcome.** The registered condition was not met. At 1.0 s, full speed with re-planning has a similar number of collisions and similar progress to the slowed single plan. The speed step removes 24 collision scenes with single plans, 12 with 1.0-s re-planning and 4 with 0.5-s re-planning. No intervals were computed for how these three numbers differ.

### 8.7 Secondary checks

**Low-drift scenes:** only scenes where the simulated ego stays within 2 m and 2 m/s of the logged ego at every query.

| Run against | Scenes | Collision scenes | Δ PDMS |
|---|---|---|---|
| Default, 1.0 s, vs its single plan | 3,036 | 7 / 21 (-0.9 to -0.1%) | +0.04 (-1.0 to +1.1) |
| B0 at 100%, 1.0 s, vs its single plan | 2,778 | 9 / 23 (-1.0 to -0.1%) | +0.93 (-0.3 to +2.4) |
| B0 at 100%, 1.0 s, vs the default's single plan | 2,778 | 9 / 11 (-0.4 to +0.3%) | +0.40 (-0.9 to +1.6) |
| Default, 0.5 s, vs its single plan | 2,396 | 19 / 15 (-0.4 to +0.8%) | -3.98 (-5.6 to -2.7) |
| B0 at 100%, 0.5 s, vs its single plan | 2,213 | 15 / 21 (-0.8 to +0.3%) | -3.46 (-5.1 to -1.7) |

**Full navtest.** The other 7,904 scenes keep their single plan, so any change is diluted. Re-planned every 1.0 s, the default has 138 collision scenes and 91.22 PDMS (single: 156, 91.43). B0 at 100% has 190 and 90.82 (single: 220, 90.98).

Sources: [safety_replan_stitched_2026-12-13.json](../navsim_eval/results/safety_replan_stitched_2026-12-13.json) (0.5 s, default at 1.0 s, floors), [safety_replan_k10_2026-12-13.json](../navsim_eval/results/safety_replan_k10_2026-12-13.json) (1.0 s).

## 9. Literature survey

[SAFETY_SURVEY.md](../research/SAFETY_SURVEY.md) (2026-12-12) lists 40 entries: 39 published methods and one rule-based planner with perfect perception. For each it records the safety component, the sensors, the paper's own scores with and without that component, and which code and weights are released.

### 9.1 Verification status

**It is a first draft.** No checkpoint was downloaded or run.

| Item | Status |
|---|---|
| Table numbers, rows 1-23 | read once in the paper's table or text. Some pages were read through a tool that summarises them, so transcription errors are possible |
| Table numbers, rows 24-40 | **not re-read. Do not quote them before re-reading the papers** |
| BeyondDrive (row 33), its Tables 1 and 7 | re-checked |
| Weight file lists of AUGUstus, ReCogDrive, DiffusionDriveV2, GTRS | re-checked on Hugging Face |
| Weights on Google Drive | only the links were seen |
| WAM-Flow and WAM-Diff weights | the release does not say whether they are the supervised or the RL stage |
| GTRS, DriveSuprim and ZTRS weights | built for NAVSIM v2 or navhard; scoring on v1 navtest untested |
| Contradictions inside papers | listed for DriveIK, AR-WAM, WoTE, TISA, ReCogDrive and AUGUstus |

### 9.2 What is available to run

- **Weights released: 21 methods.** 14 use only cameras, and 4 of those run from one front camera (ReCogDrive, WAM-Flow, WAM-Diff, C2R).
- **Base and safety version both released: 6 pairs.** The plan asked for at least 4 runnable methods, so this was counted as met. "Runnable" was judged from the release pages only.

| Pair | Sensors | PDMS reported by the papers | Known obstacle |
|---|---|---|---|
| AUGUstus: supervised → RL on PDMS → RL with a safety reward | 3 cameras × 4 frames | 90.6 → 94.0 → 94.6 | - |
| ReCogDrive 2B: imitation → RL | front camera | 86.5 → 90.8 | needs a 1-2 TB cache |
| BeyondDrive: LTF* → LTFv7 | cameras | 88.7 → 89.7 | - |
| DiffusionDrive → DiffusionDriveV2 | 3 cameras + lidar | 88.1 → 91.2 | open issue about loading the weights |
| GTRS: proposals → with scorer | cameras | different metric (navhard) | NAVSIM v2 code |
| DriveIK: supervised → RL | 3 cameras | 90.3 → 92.2 | code repository closed since 2026-12-09 |

### 9.3 What the papers' own ablations show (rows 1-23 only)

No-collision, time-to-collision and progress sub-scores, without → with the component, as reported by the papers on v1 navtest unless noted:

| Method | No collision | Time to collision | Progress |
|---|---|---|---|
| AR-WAM, RL on PDMS | 99.4 → 99.0 | 98.0 → 96.1 | 84.5 → 90.7 |
| AR-WAM, RL on the v2 score | 99.4 → 99.3 | 98.0 → 97.1 | 84.5 → 86.6 |
| AUGUstus, RL on PDMS | 99.0 → 98.6 | 96.4 → 96.6 | 84.2 → 91.4 |
| AUGUstus, + safety reward | 98.6 → 98.9 | 96.6 → 97.1 | 91.4 → 91.9 |
| ReCogDrive 2B, RL on PDMS | 98.1 → 97.9 | 94.2 → 94.9 | 80.9 → 87.3 |
| AutoVLA, RL on PDMS minus a text-length penalty | 96.9 → 98.4 | 88.1 → 98.0 | 75.8 → 81.9 |
| DriveDPO | 97.9 → 98.5 | 93.6 → 94.8 | 84.0 → 84.3 |
| GoalFlow | 97.9 → 98.4 | 94.2 → 94.6 | 79.9 → 85.0 |
| Hydra-MDP++, weighted selection | 97.5 → 97.4 | 91.8 → 92.8 | 80.4 → 81.0 |
| Hydra-NeXt, grid-searched weights | 98.4 → 98.1 | 94.8 → 94.6 | 80.6 → 81.8 |

In ZTRS (NAVSIM v2), training on the safety rewards alone gives a progress sub-score of 63.3, against 84.1 with all rewards.

**Outcome.** Progress rose in every v1 row of this table. By the papers' own numbers, none of these components lowered progress. Between AR-WAM's two rewards, the v2 score gives higher no-collision and time-to-collision scores and lower progress (86.6 against 90.7). Progress is measured relative to a reference planner and is not speed, so only the matched-slowing test on the released weights would answer the question. That test was not run.

The survey's summary says that explicit safety modules raise the collision and progress scores together, and it includes Hydra-MDP++ and Hydra-NeXt in that group. Its own table shows a slightly lower no-collision score for both.

## 10. What did not work or did not hold

| Expectation | Result |
|---|---|
| One frame cannot tell risk apart (≤ 0.80), the recorded state can (≥ 0.90) | not met: 0.88-0.89 and 0.85, and the recorded state stays below 0.90 for all nine labels |
| All our safety variants lie on the slowing curve with an index near 1 | B1, B2 and E3 lie **below** it, with an index of 0.24-0.52 |
| The lidar guard's index is well above 1 | 1.39 (0.84-2.56), not clearly different from 1 |
| B0 at full speed, re-planned every 0.5 s, matches the slowed single plan | not met: 54 against 36 collision scenes |
| Re-planning more often helps more | 0.5 s is worse than 1.0 s on PDMS, progress and collision scenes (point values) |
| Anchoring new plans at the simulated pose | invalid: the human's own plan falls from 91.80 to 51.45 † |
| Scoring the driven path instead of the stitched plans | invalid: the human's path scores 80.6 instead of 90.7 (100 scenes) †, because NAVSIM's scorer tracks its input again |

## 11. Caveats and known limits

- **Scope.** All model results are for our own models, under NAVSIM v1.1's open-loop scoring with replayed traffic. They do not show that published methods behave the same way.
- **Single seeds** for every RL run and every probe.
- **Few collisions.** The 4,242-scene set has 36 (default) and 60 (B0) collision scenes with single plans.
- **The analysis set is not a random third of navtest.** It is the set of scenes for which future images exist.
- **Image mismatch.** Images come from the logged pose. A slowed ego is behind that pose, so the car ahead looks closer than it is. The low-drift check limits this effect but does not remove it.
- **The floor comes from human plans.** Subtracting it assumes that the replay costs a model the same as it costs the human's plan.
- **The probes give a lower bound.** A better reader could score higher. The oracle and ego-only readers are trees, and the camera readers are networks.
- **The risk label leans on the ego's speed.** The ego state alone reaches 0.789. Risky scenes are 6.2% † of the probes' training pool and 31.5% of navtest.

## 12. Known trap in `replan_summary.py`

[replan_summary.py](../../pilot_sft/heads/replan_summary.py) matches its `--floor` option on the **run name only**. If a pair compares two re-planned runs, for example live against stale image, the script still subtracts the human floor from it. That is wrong, because both runs carry the same replay cost.

**Use the raw numbers (`analysis`) for run-against-run pairs, and ignore `floor_adjusted`.** One committed record is affected: in `safety_replan_k10_2026-12-13.json`, the pair `replan-h-def94-k10=replan-h-def94-k10-stale` shows +11.17 PDMS and -163 collision scenes under `floor_adjusted`. The correct raw values are +10.13 and -160.

## 13. How to reproduce

`<...>` marks a placeholder. `<drives>` is `drives_navtest.json` from [drive_map.py](../../pilot_sft/heads/drive_map.py).

**Risk labels and probes:**
```bash
python pilot_sft/heads/risk_labels.py --filter <scene_filter.yaml> --logs $OPENSCENE_DATA_ROOT/navsim_logs/<split> --out <risk.json>
python pilot_sft/heads/risk_probe.py train --store <pool features> --risk <risk_pool.json> --val-logs <val_logs.json> --out <run> [--arch mean]
python pilot_sft/heads/risk_probe.py predict --store <navtest features> --probe <run>/probe_best.pt --out <p.json>
python pilot_sft/heads/risk_probe.py tabular --train-store <pool features> --risk-train <risk_pool.json> --val-logs <val_logs.json> \
    --store <navtest features> --risk <risk_navtest.json> --out <dir>
python pilot_sft/heads/risk_probe.py compare --risk <risk_navtest.json> --drives <drives> --preds name=<p.json> name2=<p2.json> --out <json>
```
Three frames add `--layer 18 --frames 3 --past-store <...> --past-map <...>` to `train` and `predict`. The label sweep adds `--ttc` and `--brake`.

**Matched gap and targeting index:**
```bash
python pilot_sft/heads/matched_gap.py --exp $NAVSIM_EXP_ROOT --drives <drives> \
    --curve rlb-b0-speed100,rlb-b0-speed097,rlb-b0-speed094,rlb-b0-speed091,rlb-b0-speed090,rlb-b0-speed088,rlb-b0-speed085,rlb-b0-speed080 \
    --model rlb-b1-speed100 rlb-b2-speed100 --out <json>
python pilot_sft/heads/targeting_index.py --base <B0 prediction folder> --risk <risk_navtest.json> --drives <drives> \
    --model name=<prediction folder> --out <json>
```

**Re-planning replay:** [replan_run.sh](../../scripts/desk/replan_run.sh) runs one complete replay on a GPU workstation. It contains machine-specific folders and CPU-core settings that must be changed.
```bash
bash scripts/desk/replan_run.sh check0                        # input check at t = 0
bash scripts/desk/replan_run.sh <name> 1.0 0.94 live          # <k seconds> <speed step> <live|stale>
python pilot_sft/heads/replan_oracle.py --tokens <replan_k05_tokens.json> --inputs <navtest_inputs.json> --logs <navsim_logs/test> \
    --metric-cache <metric_cache_navtest_v1> --speeds 1.0,0.94 --k 1.0 --out <floor.json>
# score each <name>/stitched folder with scripts/anvil/navsim_eval/score_many.sbatch, then:
python pilot_sft/heads/replan_summary.py --exp $NAVSIM_EXP_ROOT --tokens <replan_k05_tokens.json> --drives <drives> \
    --pair <run>=<reference> --floor <run>=<floor.json>:0.94 --out <json>      # --floor only when the reference is a single plan
```

**Tests:**
```bash
python -m pytest tests/data/test_head_risk_labels.py tests/data/test_head_risk_probe.py tests/data/test_head_targeting_index.py \
    tests/data/test_head_matched_gap.py tests/data/test_head_replan_stitch.py tests/data/test_head_collision_types.py
```

## 14. Not done

| Planned item | State |
|---|---|
| The same tests on published checkpoints | not started |
| A bound linking risk AUROC to the highest possible targeting index | not derived |
| Oracle information ladder (position, speed, braking, future), each with its slowing curve and index | not run in this form. Related guard runs with position only, speed, and speed with braking are in [report 06](06_context_and_collision_guards.md), section 6.3 |
| Camera-only estimate of the closing speed from the car ahead's growth in the image | not started |
| Risk reader on the four-frame model's own features | not run. That model was trained later and shows no clear difference from the default on navtest at 94%: 91.42 PDMS (0.00, -0.53 to +0.49), 148 collision scenes ([record](../navsim_eval/results/d4_navtest_final_2026-12-14.json)) |
| Targeting index on scenes where B0's plan is not already short | not run |
| Matched gap of the small past-frame models | no navtest predictions exist |
| Slowing curve and safety variants under re-planning | only 100% and 94% of B0 were run |
| Re-reading survey rows 24-40 | not done |
| NAVSIM v2 | not tested |
