# Results summary

A single-camera driving model of about 1 billion parameters, tested on the NAVSIM v1.1 benchmark. Work from October to December 15, 2026. This page lists what was measured. Methods, settings and full tables are in the [reports](reports/README.md).

**How to read it**
- **Test:** NAVSIM v1.1 navtest, 12,146 scenes, unless another split is named. One path per scene.
- **PDMS:** NAVSIM's score, 0–100, higher is better. **Collision scenes** and **off-road scenes** are counts out of 12,146.
- **Brackets** are 95% intervals. They resample whole drives (44 in navtest), except where marked "scenes".
- **"No clear difference"** means the interval includes 0.
- **Post hoc** means chosen after navtest scores had been seen.

## 1. The system

One front-camera image, the car's own motion and the route command go into a fine-tuned Qwen3.5-0.8B. A 41M-parameter path generator (flow matching, 2 steps) reads its hidden states and writes a 4-second path. The path is then driven at 94% of its speed. No lidar, map, ensemble or selector.

| System | PDMS | Collision scenes | Off-road scenes | Progress |
|---|---|---|---|---|
| Constant velocity (NAVSIM's simple baseline) | 20.65 | | | 19.44 |
| Fine-tuned model alone, path written as text (H1) | 85.61 | 202 | | 79.70 |
| + path generator with reinforcement learning, averaged (one model) | 90.94 | 218 | | 87.38 |
| + 5,000 more updates (B0), full speed | 90.98 | 220 | 240 | 87.80 |
| **+ 94% speed (the system in use)** | **91.43** | **156** | **193** | **86.74** |
| Human driver's recorded path | 94.55 | 0 | 0 | 86.96 |

The 94% speed is post hoc. Details: [report 01](reports/01_system_and_reproduction.md).

## 2. Supervised fine-tuning

Intervals in this table resample scenes and come from single training runs, so they do not cover training noise. Repeated short runs differed by 0.75 and 0.91 PDMS between seeds.

| Comparison | PDMS | Difference |
|---|---|---|
| 236,133 harder samples vs 489,771 general samples, 4 epochs each | 85.61 vs 84.67 | +0.94 [0.6, 1.3] |
| 8 epochs vs 4 | 85.62 vs 85.61 | no clear difference |
| Image encoder trained vs frozen | 83.17 vs 80.72 | +2.45 [2.0, 2.9] |
| 4 past poses vs 3 past positions in the prompt | 78.62 vs 77.90 | +0.72 [0.3, 1.2] |
| 2B vs 0.8B model (45,000 samples, image encoder frozen) | 75.13 vs 75.24 | no clear difference |
| Own-motion inputs hidden on 80% vs 50% of samples | 74.22 vs 75.24 | −1.02 [−1.4, −0.6] |

Details: [report 03](reports/03_supervised_finetuning.md).

## 3. Path generators and reinforcement learning

Every generator reads the same stored features of the same frozen model.

| Method | Before RL, 3-seed mean |
|---|---|
| Masked diffusion | 84.69 |
| DDIM diffusion | 84.64 |
| Regression (no generation) | 84.64 |
| Flow matching | 83.85 |
| Anchored diffusion | 82.20 |

- **Before RL, masked diffusion and regression showed no clear difference** (+0.05 [−0.53, 0.63]).
- **RL on the NAVSIM score added 2.46 to 4.50 PDMS** to masked diffusion, DDIM and flow matching in 1,500 updates.
- **After long RL, flow matching scored above masked diffusion:** 89.65 vs 87.79, three seeds each, +1.86 [0.35, 3.55]. This comparison is post hoc.
- **One seed gave the wrong ranking.** Masked diffusion was chosen on the development split with one seed; three seeds reversed the order on navtest.
- **Averaging the weights of five RL runs** gave one model at 90.94, with no clear difference from a 7-model ensemble at 91.03 (−0.08 [−0.30, 0.13]).
- **Learned selectors** did not clearly help any RL-trained generator (49 selectors, development split).
- **RL did not lower collisions.** Collision rate of the averaged model against the supervised model: +0.13 percentage points [−0.24, 0.49].

Details: [report 04](reports/04_path_generators.md).

## 4. Speed and collisions

Same network, same path shape, driven slower:

| Speed | 100% | 97% | **94%** | 91% | 90% | 88% | 85% | 80% | 75% | 70% |
|---|---|---|---|---|---|---|---|---|---|---|
| PDMS | 90.98 | 91.31 | **91.43** | 91.32 | 91.28 | 91.17 | 90.93 | 90.26 | 89.34 | 88.15 |
| Collision scenes | 220 | 182 | **156** | 142 | 136 | 129 | 118 | 104 | 90 | 90 |
| Progress | 87.80 | 87.40 | **86.74** | 85.82 | 85.51 | 84.81 | 83.69 | 81.55 | 79.25 | 76.74 |

Source: [default_speed_curve_full_2026-12-15.json](navsim_eval/results/default_speed_curve_full_2026-12-15.json).

**The comparison that matters for a safety method** is against the same system slowed to the same number of collisions:

| Method | Information used | Collision scenes | PDMS | PDMS against slowing alone |
|---|---|---|---|---|
| RL with safety-first credit and failure replay (B1) | camera | 159 | 90.72 | −0.69 [−1.0, −0.4] |
| B1 + a 2-second margin penalty (B2) | camera | 141 | 90.96 | −0.36 [−0.6, −0.1] |
| RL with collision penalty + safety-first credit (E3) | camera | 152 | 90.81 | −0.59 [−0.8, −0.4] |
| Small network on past frames that holds the plan back | camera | 155 | 91.30 | no clear difference |
| Rule that brakes for the car ahead, fed by **recordings** | not available to a real car | 121 | 91.71 | +0.78 [0.50, 1.06] |
| Rule that brakes for the obstacle ahead, fed by **lidar** | lidar | 98 | 91.64 | +1.38 [1.00, 1.73] |

- **No camera-only method tested clearly beat plain slowing.** The two camera-based estimates of the car ahead were not accurate enough: one left collisions at 156, the other raised them to 205.
- **Against the system in use, the lidar rule** has 58 fewer collision scenes (−0.48 percentage points [−0.72, −0.29]) with no clear PDMS difference (+0.21 [−0.02, 0.47]). It is not part of the system.
- **Advice written as a text line** lowered the score (88.16 in its largest test), even when its content came from recordings.

Details: [report 05](reports/05_rl_speed_and_past_frames.md), [report 06](reports/06_context_and_collision_guards.md).

## 5. Past camera frames

The full training chain was repeated with four camera frames (1.5 s of history) instead of one. One seed.

| Speed | Four frames: PDMS / collision scenes | One frame: PDMS / collision scenes | PDMS difference |
|---|---|---|---|
| 100% | 90.90 / 213 | 90.98 / 220 | −0.08 [−0.63, 0.49] |
| **94% (planned test)** | **91.42 / 148** | **91.43 / 156** | **0.00 [−0.53, 0.49]** |
| 90% | 91.51 / 123 | 91.28 / 136 | +0.23 [−0.19, 0.66] |

- **No clear difference at any speed**, in PDMS or in collisions.
- **Scenes with complete history only** (10,375): +0.10 [−0.43, 0.59].
- **The model does use the frames.** Replacing the past frames with copies of the current one drops it to 74.34 PDMS and 1,266 collision scenes.
- **Cost:** about 1,146 input tokens per sample instead of 457.
- **Off-road scenes at 94%:** 243 vs 193.

Details: [report 05](reports/05_rl_speed_and_past_frames.md), section 8.

## 6. Explaining the driver

A separate 0.8B narrator writes what the plan does and why. It does not change the driving. A stated reason counts as correct only if removing that road user from the image changes the driver's plan.

| On navtest, 10,489 scenes with road users | Correct | Invented or wrong causes |
|---|---|---|
| Always giving no reason | 47.5% | 0 |
| Always naming the car ahead, if there is one | 72.7% [70.9, 74.7] | 1,260 |
| **Narrator in use (N14 with a confidence gate)** | **75.3% [73.1, 77.6]** | **257** |
| Driver re-run about 70 times per frame with objects removed, strict setting | 79.2% [77.2, 81.4] | 157 |
| The same, setting with the most correct answers | 84.5% [83.1, 85.8] | 727 |
| Agreement between two halves of the reference itself | 89.0% [88.0, 90.0] | |

- **What the plan does** is described correctly in 95.5% of scenes.
- **When the narrator names a road user,** it is the main cause 90.1% of the time. It names 55.6% of the road-user causes.
- **On the development split** (1,710 scenes), naming the car ahead scored higher than the narrator: 72.3% vs 69.8%. No paired interval was computed on either split.

Details: [report 07](reports/07_narration.md).

## 7. Re-planning every second

Each scene is replayed for 4 seconds with a new plan each second, using recorded camera images from the human's drive. Test set: 4,242 navtest scenes. The replay itself costs about 1 PDMS; "adjusted" removes that cost.

| | Collision scenes | Change in collision rate | Change in PDMS |
|---|---|---|---|
| Full-speed system: re-planned vs one plan | 30 vs 60 | −1.2 to −0.2 points (adjusted −1.2 to −0.3) | −0.46 [−1.5, 0.8] |
| 94%-speed system: re-planned vs one plan | 18 vs 36 | −0.9 to +0.1 points (adjusted −0.9 to 0.0) | −0.60 [−1.8, 0.5] |
| Full speed re-planned vs 94% speed, one plan | 30 vs 36 | no clear difference | −1.20 [−2.2, −0.2] (adjusted: no clear difference) |
| Re-planned with a frozen, stale image vs one plan | 178 vs 36 | +1.9 to +5.1 points | −10.72 [−12.8, −8.9] |

- **Re-planning lowered collisions clearly for the full-speed system.** For the 94%-speed system the count halved, but the unadjusted interval includes 0.
- **Re-planning raised off-road scenes** in every run: 88 to 155 at full speed, 69 to 107 at 94%.
- **Re-planning every 0.5 s** did not clearly lower collisions, and cost more than 4 PDMS.
- Other road users follow their recorded paths and do not react.

Details: [report 08](reports/08_safety_study_and_replanning.md).

## 8. Can one camera frame tell risky scenes apart?

A small classifier on the model's one-frame features separates risky from calm navtest scenes with AUROC 0.894 [0.871, 0.912]; using only the car's own motion gives 0.789. Three frames instead of one add 0.010 [0.003, 0.016] with one classifier design and no clear difference with the other. **This does not support the idea that one frame lacks the information to judge risk.** Details: [report 08](reports/08_safety_study_and_replanning.md).

## 9. Limits that apply to everything above
- **Navtest was used many times.** The choices marked post hoc, including the 94% speed, the use of flow matching and the use of seed 2, were made after seeing navtest scores.
- **Most late experiments have one training seed.**
- **NAVSIM is not closed-loop driving.** A plan is scored against a recording, and other road users do not react.
- **One data source:** nuPlan logs from four cities.
- **The annotated advice lines** used in some experiments were written by an AI model, not by people.
- **Collisions are rare** (about 1.3% of scenes), so differences of a few dozen scenes are often within the margin of error.

## 10. Not finished

| Item | State |
|---|---|
| The same supervised recipe on Qwen3.5-4B and Gemma 4 E2B | Queued on 2026-12-15, no result |
| Path generator and RL on a larger model | Not started |
| Safety study: published models under the slowing test, a camera-only method | Not started |
| How much slowing is needed when re-planning | Not measured |
