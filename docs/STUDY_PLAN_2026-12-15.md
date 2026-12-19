# Study plan: harder data, progress-only RL, collision prediction

**Registered 2026-12-15, before any run of these studies.** Anything changed later goes in the [change log](#change-log) with its date and reason, and whether results had been seen. Results are reported whatever they show.

## The three questions

| Study | Question |
|---|---|
| **A. Data** | Smaller, harder training data beat larger data once (236,133 vs 489,771 samples: +0.94 PDMS). Does it hold at about 65,000 samples? |
| **B. Reward** | What happens when RL rewards progress only, and any collision or road departure scores 0? |
| **C. Collision predictor** | How accurately can a network predict that a given plan will collide: with a new visual encoder, or on top of the driving model's frozen one? |

## Rules for all three

- **Test set.** navtest (12,146 scenes, 44 drives) is used once per finished model. It never selects a model, checkpoint, threshold or setting. It has been used often in this project, so a claim here is about these fixed comparisons, not about a best-of-many score.
- **No navtest, navhard or warm-up scene is ever trained on.**
- **Seeds.** At least three per arm. A single run never supports a claim. No seed is dropped; a crashed run is resumed or repeated with the same seed.
- **Same hardware within a comparison.** Older single runs (H1, the default system) are quoted as context, not mixed into an arm.
- **Last checkpoint**, not the best one, unless a study says otherwise below.
- **Uncertainty covers scenes and seeds.** Standard error = √(drive-bootstrap variance of the seed-averaged, scene-paired difference + pooled seed variance × (1/n₁ + 1/n₂)). Intervals use the t distribution with the pooled seed degrees of freedom. Drives are resampled whole (10,000 draws, seed 0).
- **Wording of outcomes:**

| Outcome | Condition |
|---|---|
| Difference | The corrected 95% interval excludes 0 |
| Equivalent | The 90% interval lies inside ±0.5 PDMS |
| Undecided | Neither. Reported as undecided, not as "no effect" |

- **Several primary comparisons** in one study are corrected with Holm's method.

## Study A. Smaller and harder data

### Arms
Qwen3.5-0.8B from its public weights with H1's exact recipe (LoRA rank 32, vision encoder trained, batch 4 × 4, learning rates 2e-4 and 2e-5, ego dropout 0.5, prompt v1.2).

| Arm | Training set | Samples | Isolates |
|---|---|---|---|
| **A0 Full** | v1-hard, as H1 | 236,133 | reference |
| **A1 Clean** | A0 without bad human paths | 193,119 | cleaning |
| **A2 Hard** | A1, only the hard frames | 64,827 | **the question** |
| **A3 Random** | A1, random frames, as many as A2; redrawn for each seed | 64,827 | size without difficulty |

- **Clean:** the recorded human path stays on the road, has no collision and scores at least 80 PDMS. This is NAVSIM's own quality rule plus the road and collision conditions. The 13,741 frames without a scoring cache are left out.
- **Hard:** holding the current speed and heading scores **0** on the same frame (it collides or leaves the road). The cut uses no model of ours.
- **Equal training.** Every run takes 59,036 updates (944,576 samples, as H1) with the same learning-rate schedule. A2 and A3 therefore repeat their frames about 14.6 times and A0 4 times.
- **Seeds** 0-4: 20 runs, all on Anvil H100s, about 15 hours each (estimate from 17.6 samples/s in an earlier run).

### Measures
Primary: navtest PDMS of the path written as text (H1's measure: 85.61). Secondary: collision scenes, off-road scenes, progress, time to collision.

### Comparisons

| Primary (Holm, 3) | Answers |
|---|---|
| A2 − A0 | Does the trend hold? |
| A2 − A3 | Is it difficulty, at equal size? |
| A1 − A0 | Does removing bad paths help by itself? |

A1 − A3 (size alone) is secondary.

### Known limits
- About 94% of A2 comes from navtrain, against half of A1. navtest was filtered with a similar rule, so A2 is closer to the test set as well as harder. This study cannot separate the two, and the report must say so.
- Repeating 65,000 frames 14.6 times may overfit. Eight epochs on A0's set did not change PDMS (85.62 vs 85.61). Train and dev error are recorded to show it.
- Hard frames are mostly moving: 4% of A2 starts below 1 m/s, against 13% of A0's scored frames. Waiting behaviour may suffer, so scores are also reported by starting speed.
- **Sensitivity.** If seeds vary by 0.3 PDMS (a guess; never measured at full length), one uncorrected comparison finds differences of about 0.8 with 80% power. No comparison is read before all 20 runs are scored, and no seeds are added afterwards.

## Study B. Progress-only RL

### Design
Two data arms × two rewards, three seeds each: 12 RL runs. Seed *s* uses the Study A model of seed *s*, so each seed repeats the whole pipeline.

| | PDMS reward (current) | Progress-only reward |
|---|---|---|
| **A0 Full** model | B00 | B01 |
| **A2 Hard** model | B10 | **B11, the requested system** |

- **Progress-only reward** = NAVSIM's ego-progress score, set to 0 for any at-fault collision (also with static objects) or any road departure. NAVSIM already zeroes progress for moving-object collisions and road departures. Time to collision and comfort no longer count.
- **Held equal:** path generator recipe (trained on the arm's own data, the same number of updates: 20 epochs or 73, RL from epoch 10 or 37), RL scenes (A2's 64,827 for all four cells), 15,000 updates, and the average of the saves at 13,000-15,000.
- **The imitation term stays,** with one weight per model, measured with the PDMS reward and used for both rewards. Only the reward differs. The reward is therefore progress-only, but the training still pulls towards the recorded paths.

### Measures and comparisons
- **Primary (Holm, 2):** PDMS at 100% speed, progress minus PDMS reward (mean over both models); and the same for the share of collision scenes.
- **Secondary:** the data effect after RL, the interaction, progress, time to collision, road departures.
- **The fair test against just driving faster or slower.** Each model is also scored at eleven speeds (80-100%, steps of 2 points). A reward only counts as *better*, rather than *faster*, if it has the higher PDMS at the same number of collision scenes.
- The 94% speed step was chosen on navtest, so it is context only.

### Expectation, written down now
More progress, more time-to-collision failures, and no PDMS gain at equal collisions. Three collision-weighted rewards were tested before and none beat plain slowing. A result against this expectation is reported the same way.

## Study C. Predicting collisions

### Task
Input: camera frames, ego state and one planned path. Output: the probability that this path has an **at-fault collision** within 4 s, as NAVSIM scores it. Camera only; recordings give labels, never inputs.

### Data
- **Scenes:** the v1-hard training scenes that have a scoring cache.
- **Paths:** the recorded human path at several speeds, the constant-velocity path, and our path generators' plans. Generator plans are taken **out of fold**: from generators trained on the other half of the drives. Our deployed model almost never fails on scenes it has trained on (0.2%, against 1.8% on navtest), so its own plans there would mislabel hard scenes as easy.
- **Size:** 9 path generators × 7 plans on 80,626 scenes (about 5.1 million), plus five rule paths on each of 222,392 scenes: the human path at 80, 100, 120 and 150% speed, and constant velocity.
- **Label:** any at-fault contact, with a moving or a static object.
- **Batches:** half the scenes are drawn from those where some generator plan collides, half from all; at most half of a scene's 8 paths collide unless all do. This changes the predicted probability level, not the ranking.
- **Splits:** by whole drive. 24 held-out training drives compare settings, at the natural collision rate, on the single plans of the four tuned flow and masked-diffusion generators (the closest to the test's plans). The last save is always used. navtest tests.

### Arms

| Arm | Visual part | Trained |
|---|---|---|
| **C1 New encoder** | A small image network with public pretrained weights | encoder + small network |
| **C2 Frozen encoder** | The driving model's own vision encoder (H1), unchanged | small network only |
| **C0 No image** | none: ego state and path only | baseline |
| **C3 Wrong image** | C1 and C2 given another scene's images at test time | check that the image is used |

- C1 and C2 share the same small network, frames, paths, labels and tuning budget, so only the encoder differs.
- **Inputs:** three front-camera frames (−1.0, −0.5 and 0 s, 640 × 360), the ego state with four past poses, and the path.
- **Shared small network:** the waypoints and ego state query the image tokens (220 per frame in both arms) through a small transformer decoder.
- **Tuning, 6 settings per arm:** learning rate 3e-5, 1e-4 or 3e-4, times encoder (ResNet-34 or ConvNeXt-Tiny, ImageNet weights) for C1, or decoder depth 2 or 4 for C2 and C0. 10,000 updates of 48 scenes each, seed 0.
- **Final:** seeds 10, 11 and 12 of each arm's best setting, then one pass over navtest.

### Measures
- **Primary:** AUROC on navtest for the plans of B0 at 100% speed, the default system's generator (220 collision scenes of 12,146).
- **Secondary:** average precision, the share of collisions caught at 1%, 5% and 10% false alarms, calibration, and AUROC on other systems' plans.
- **Plain accuracy is not used.** Always answering "no collision" is already 98.2% accurate.
- **Primary comparisons (Holm, 3):** C1 − C0, C2 − C0, C1 − C2.
- **Useful for driving?** Below 30% caught at 5% false alarms, the predictor is not taken further as a brake ([NEXT_IDEAS.md](NEXT_IDEAS.md), idea 3).

### Known limits
- H1's encoder was trained on the same scenes, so C2's validation score may look better than it is. navtest is clean for both arms.
- navtest has 220 positive scenes, so intervals of about ±0.03 AUROC are expected.
- NAVSIM replays other road users. A "collision" means a contact with their recorded motion.

## Change log

| Date | Change | Results seen? |
|---|---|---|
| 2026-12-15 | Study C's data sizes, batches, inputs, network and tuning grid filled in | No |
| 2026-12-15 | C1 − C2 uses encoders of different size and pretraining (28M or 21M parameters from ImageNet; 101M from the driving model). It compares two practical choices, not one factor | No |
| 2026-12-15 | Study B: path generator updates matched between arms; speed curve 80-100% instead of 80-110%, because the slowing tool cannot extend a path past its end | No |
| 2026-12-18 | Study C's label check failed on the human path (99.47% agreement, threshold 99.5%; 2,807 collision scenes in the pool, 1,959 on the cluster). Cause: the cluster scored the human path with its recorded headings, while the pool scores every path from its x, y points with headings along the direction of travel, as every model plan here (navtest included) is scored. Re-scoring both ways reproduced all 1,184 disagreeing scenes and a 1,000-scene sample of agreeing ones exactly ([result](navsim_eval/results/study_c_human_heading_check_2026-12-18.json)). A second, independent build of the pool on the cluster gave identical counts for all 68 sources. The check now passes the human path if every disagreement is explained this way; the pool's labels are unchanged. Training had not started | No (label counts only) |

## Code

| Part | File |
|---|---|
| Study A's sets | [difficulty_sets.py](../data_pipeline/v1/difficulty_sets.py), counts and checksums in [difficulty.json](../data/pretrain/v1.0-full/splits/difficulty.json) |
| Study A's runs | [study_a.sbatch](../scripts/anvil/pilot_sft/study_a.sbatch) |
| Study B's runs and reward | [study_b.sbatch](../scripts/anvil/pilot_sft/study_b.sbatch), `--reward progress` in [rl_head.py](../pilot_sft/heads/rl_head.py) |
| Study C's data, network, runs | [collision_pool.py](../pilot_sft/heads/collision_pool.py), [collision_net.py](../pilot_sft/heads/collision_net.py), [study_c.sh](../scripts/desk/study_c.sh) |
| The comparison rule, all studies | [study_stats.py](../pilot_sft/heads/study_stats.py) |
