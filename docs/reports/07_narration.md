# 07. Narration: saying what the driver does and why, and testing it

**Scope.** The default driving system outputs a path and no explanation. This report covers the work that adds one line of text per plan: *what* the plan does ("slow down, nudge left") and *why* ("holding back for the car ahead; without it, 6 m farther"). It describes the intervention test bed that decides whether a stated reason is true of this driver, every narrator built (N1 to N16), the self-explaining module, the confidence gate, the route and traffic-control reasons, and the narrator in use at the close.

**Status: finished, with one decision left open.** The narrator in use is **N14 + gate**: one 0.8B model, with the driving weights unchanged. A more faithful but slower alternative (the self-explaining module) was measured on navtest and not adopted.

Experiments in which the driving model itself was retrained to narrate ("the narrating driver", `narrating_driver_*.json`) are in [06_context_and_collision_guards.md](06_context_and_collision_guards.md).

Plan and log of the work: [../NARRATION_PLAN.md](../archive/NARRATION_PLAN.md). Numbers marked † appear only in that document and have no result file.

**Contents:** [1 Key results](#1-key-results) · [2 Definitions](#2-definitions) · [3 Which truth is each number against](#3-which-truth-is-each-number-against) · [4 The narrator in use](#4-the-narrator-in-use-n14--gate) · [5 All narrator versions](#5-all-narrator-versions) · [6 Experiments](#6-experiments) · [7 What did not work](#7-what-did-not-work) · [8 Caveats](#8-caveats-and-known-limits) · [9 How to reproduce](#9-how-to-reproduce) · [10 Open](#10-not-done--open) · [11 Files](#11-files)

---

## 1. Key results

All shares are point estimates. Brackets are 95% intervals from resampling drives. No paired interval between two narrators was computed, so small differences between rows are not established.

**Narrators on navtest** (truth B, the consensus truth of [section 3](#3-which-truth-is-each-number-against); 10,489 of the 12,146 scenes have a listed road user):

| | Faithful share | Invented + wrong causes | Silent although the driver reacted | Re-runs of the driver per frame |
|---|---|---|---|---|
| Always silent (gives no reason) | 47.5% | 0 | 5,508 | 0 |
| "The car ahead if there is one" (no model) | 72.7% [70.9, 74.7] | 1,260 | 1,399 | 0 |
| **N14 + gate (in use)** | **75.3% [73.1, 77.6]** | **257** | 2,251 | 0 |
| Self-explaining module N8c, margin 1.7 | 79.2% [77.2, 81.4] | 157 | 1,832 | about 70† |
| Self-explaining module N8c, margin 1 | 84.5% [83.1, 85.8] | 727 | 620 | about 70† |
| The truth's own two halves against each other | 89.0% [88.0, 90.0] | – | – | – |

Sources: [narration_n14](../navsim_eval/results/narration_n14_2026-12-10.json), [narration_n8c_navtest](../navsim_eval/results/narration_n8c_navtest_2026-12-09.json). The "always silent" row is computed from the truth counts in those files.

**Other results**

| Finding | Number | Split, truth |
|---|---|---|
| N14's "what" matches the path it is given, exactly | 95.5% (dev-v2 95.7%) | navtest, 12,146 |
| When N14 + gate names a road user, it is the main cause | 90.1% (3,061 of 3,398) | navtest, truth B |
| Share of the driver's road-user causes that N14 + gate names | 55.6% | navtest, truth B |
| N14's "following the route": right when said / share of cases found | 74.9% / 61.2% | navtest, exact route test |
| The driver's plan depends on at least one listed road user | 41.9% of scenes with road users | dev-v2, truth A |
| The car ahead is causal when there is one | 69.0% (400 of 580) | dev-v2, truth A |
| Removing the route command moves the plan by 1 m or more | 10.1% of frames | navtest |
| The plan depends on a detected traffic light or stop sign | 7.7% of frames showing one (597 of 7,780) | navtest |
| A vision-language model asked "why" invents a cause where none exists | 990 of 994 scenes (Qwen3.5-2B) | dev-v2, truth A |
| One run of the masking test agrees with a second run of itself | 76.7% [73.6, 79.8] | dev-v2 |

Precision figures ("when it names a road user, ...") are computed here from the outcome counts in the result files; the formula is in [section 2.5](#25-outcomes-and-measures).

---

## 2. Definitions

### 2.1 Systems
- **H1:** the supervised driving model. Qwen3.5-0.8B, LoRA rank 32 on the language model, vision encoder fully trained, v1-hard data (236,133 samples), 4 epochs, one front camera.
- **Default system ("the driver"):** H1 frozen, plus a flow-matching path generator trained with RL (checkpoint B0, weights `avg_3000_5000`), plus the **speed step** 0.94, which shortens the path along its own shape. 91.43 PDMS, 156 collision scenes of 12,146 on navtest. Narration never changes its path.
- **Plan:** 8 waypoints at 0.5 s steps over 4 s. The **4-s point** is the last one.

### 2.2 Data splits

| Name | Frames | Used for |
|---|---|---|
| dev-v2 | 2,000 frames from 11 held-out drives for "what", route and traffic measures; the 1,990 of them that NAVSIM can score ([navdev_all](../../navsim_eval/navsim_configs/train_test_split/scene_filter/navdev_all.yaml)) for the masking test, of which 1,710 have at least one listed road user | development |
| navtest | 12,146; 10,489 with at least one listed road user | test, and some adoption decisions (section 8) |
| Training frames | sampled from v1-hard | labels for the learned narrators |
| Calibration frames | 5,067 frames from 97† whole drives of v1-hard, 4,666 with road users | choosing thresholds and margins only. Never used to train N6b or later narrators |
| Replay | 10 drives × 41 re-plans = 410 frames | demonstration |

### 2.3 Parts of a narration
- **What:** a description computed from the waypoints and the current speed by fixed rules in [`narr_what.describe`](../../pilot_sft/heads/narr_what.py).

| Along the path (first match) | Rule |
|---|---|
| stay stopped / start off | speed now under 0.5 m/s, and under / at least 1 m travelled in 4 s |
| stop | the last second under 0.5 m/s |
| slow down | speed over the last second below 80% of now and at least 1 m/s lower |
| speed up | above 120% of now and at least 1 m/s higher |
| hold speed | otherwise |

| Sideways at 4 s | Rule |
|---|---|
| turn left / right | heading changed by more than 30° |
| change lanes left / right | at least 2.5 m to the side, heading within 20° of straight |
| nudge left / right | 0.75 m to 2.5 m to the side |
| (keep lane, not written) | otherwise |

- **Why:** the reason: a road user, the route command, or traffic control.
- **Counterfactual:** "without it, N m farther / shorter / more to the left / more to the right": how the 4-s point moves when the named road user is removed.

### 2.4 The intervention test
- **Listed road user:** a vehicle, pedestrian or bicycle in the recordings at t = 0, with a projected box of at least 6 × 6 px on the 640-px front image and a centre between -5 and 60 m ahead. The 8 nearest per scene are kept. The recordings only locate objects for the test; the driver never sees them.
- **The car ahead:** the nearest vehicle 0 to 40 m ahead and within 1.8 m of the ego's centre line.
- **Mask:** the object's image rectangle filled from the colours on its border, so that it disappears into its surroundings ([`narr_mask.fill_rects`](../../pilot_sft/heads/narr_mask.py)).
- **Control mask:** the same-size rectangle on the same rows at the mirrored place, shifted sideways if it would touch a road user. It measures what masking does by itself.
- **Re-run:** the driver run from a fresh reading of the changed image. The path generator starts from zero noise, so there is no sampling noise. Moves are measured on the network's path **before** the 0.94 speed step.
- **Causal:** removing the object moves the 4-s point by at least 1.0 m **and** by at least twice the control's move.
- **Main cause:** the causal road user with the largest move, or *none*.
- **Direction:** *held back* (without it the plan goes farther), *drew forward* (without it the plan is shorter), *sideways*.

*None* means "no listed road user is causal". It does not mean the plan has no cause.

### 2.5 Outcomes and measures
Each scene with at least one listed road user gets one outcome ([`narr_n2.outcome`](../../pilot_sft/heads/narr_n2.py)):

| Outcome | Meaning |
|---|---|
| right | names the main cause, or gives no road-user reason when there is none |
| invented | names a road user when none is causal |
| wrong cause | names a road user that is not causal, while another one is |
| another causal road user | names a causal road user that is not the main one |
| missed | gives no reason although a road user is causal |

- **Faithful share** ("driver-faithfulness"): right / all scenes with a listed road user. Being silent in a scene without a cause counts as right, so an always-silent narrator scores 58.1% (dev-v2) and 48.6% (navtest) under truth A, and 53.5% and 47.5% under truth B.
- **Invented + wrong:** the count the adoption rules bound. "Another causal road user" is not right but is not in this count.
- **Precision when a road user is named** (computed here): right scenes that have a cause / all scenes where a road user is named.
- The verb and the counterfactual are **not** part of the faithful share. They are reported separately.
- **95% interval:** 2.5th to 97.5th percentile over 5,000 resamplings of whole drives.

### 2.6 Baselines
- **Plausible story:** names the car ahead when there is one, else nothing. No model.
- **Nearest road user:** always names the nearest listed one.

---

## 3. Which truth is each number against

The word "faithful" was measured in several ways. **Scores from different rows of this table are not comparable.**

| Label | What it is | Recorded for | Repeatability |
|---|---|---|---|
| **What match** | the narration's "what" equals `describe` of the path the narrator was given | every learned narrator | exact rule |
| **Narrator-input masking test** | the car ahead is masked in the **narrator's** image while the path stays fixed. Does the narrator stop naming it? It tests that the reason refers to the picture, not that the **driver** used the car | N5a, N5b, N6, N6b | – |
| **Truth A, single run** | section 2.4's test on the **driver**, with one mask and one control per road user. Road users without a free place for a control are judged against controls of similar size (this part was added after seeing the first results) | N1 to N7, N6c | 76.7% on dev-v2 |
| **Truth B, consensus** | each road user removed in 6 box versions (0, ±2, ±4, +6 px) with up to 8 controls. Effect = median move over the versions, noise = median over the controls, same 1 m and 2× rule | N8 onward | halves agree in 84.9% (dev-v2), 89.0% (navtest) |
| **Truth C1 / C2, wide consensus** | as B, but every recorded road user in view (to 100 m, at most 16). C1: recordings' boxes. C2: the recordings' box and the matched detector box count equally | N9, dev-v2 only | 83.6% / 85.8% |
| **Exact route test** | the route line in the prompt replaced by "none given". The plan "follows the route" if the 4-s point moves by at least 1 m. No control needed | N13 onward | a text change, no sampling noise |
| **Traffic-control test** | truth B's procedure on detected traffic lights and stop signs | N15, N16 | not measured |
| **Verified in post** | of the reasons a narrator gives, the share whose named road user is causal under truth A on that frame. A precision, not a faithful share | N6, N6b, N14 replays; N6c | – |

The same text scores differently against different truths:

| Same narrations | dev-v2, truth A | dev-v2, truth B | navtest, truth A | navtest, truth B |
|---|---|---|---|---|
| N5a | 66.4% | 61.9% | 68.7% | 68.7% |
| N6 + gate | 72.6% | 68.9% | 74.4% | – |
| N6b + gate | 73.6% | 70.4% | 75.6% | 76.1% |
| Plausible story | 72.9% | 72.3% | 71.2% | 72.7% |

The truth finds a road-user cause in 716 (A) and 796 (B) of the 1,710 dev-v2 scenes, and in 5,391 (A) and 5,508 (B) of the 10,489 navtest scenes.

**Stable scenes.** Truth B is split into two halves with different versions and controls. A scene is stable when both halves name the same main cause: 1,452 of 1,710 on dev-v2, 9,331 of 10,489 on navtest.

**The ceiling.** If two runs agree at a share *a* and their errors are independent, each run errs at e = (1 - √(2a - 1)) / 2, and no narrator can score above 1 - e against one run. This gives 86.5% for truth A (dev-v2), and 91.8% (dev-v2) and 94.2% (navtest) for one half of truth B. The independence assumption was not tested.

Sources: [n5](../navsim_eval/results/narration_n5_driver_faithful_2026-12-08.json), [n6_gate](../navsim_eval/results/narration_n6_gate_2026-12-08.json), [n6b](../navsim_eval/results/narration_n6b_2026-12-08.json), [n6c](../navsim_eval/results/narration_n6c_navtest_2026-12-08.json), [n7_dev](../navsim_eval/results/narration_n7_dev_2026-12-08.json), [n8](../navsim_eval/results/narration_n8_consensus_2026-12-09.json), [n8c_navtest](../navsim_eval/results/narration_n8c_navtest_2026-12-09.json), [n9](../navsim_eval/results/narration_n9_dev_2026-12-09.json).

---

## 4. The narrator in use: N14 + gate

### 4.1 How it works
1. H1's 0.8B reads the frame and prompt. The path generator drives from that reading and the speed step is applied. Nothing here changes.
2. The final 0.94 path is written into the answer as text, followed by a new line and `Narration:`.
3. A narration LoRA (rank 16, alpha 32, on the language model's linear layers, 42 MB) decodes one line greedily, at most 40 tokens. The LoRA is multiplied by 0 on the prompt and image tokens and by 1 on the answer tokens, in training and in use, so the image and prompt are always processed with H1's weights alone.
4. **The confidence gate** removes an uncertain road-user reason.

Code: [`narr_single.py`](../../pilot_sft/heads/narr_single.py) (model, training, decoding), [`n6_gate.py`](../../pilot_sft/heads/n6_gate.py) (gate), [`n6_labels.py`](../../pilot_sft/heads/n6_labels.py) (label text).

**Not built:** the driver and the narrator have only been run as two separate passes. The design allows one shared reading, because the prompt and image use the same weights, but no integrated single-pass program exists and the narrator's latency was not recorded.

### 4.2 The confidence gate
- At the end of the "what", p(reason) is the probability of `:` (a reason follows) against `.` (the line ends).
- Confidence = p(reason) × the probability of the reason's tokens up to the first `;`.
- If the confidence is below the threshold, the road-user reason and its counterfactual are deleted. The gate never adds a reason. Route and traffic clauses are not gated.
- The threshold is the lowest one at which invented + wrong on the **calibration frames** is at most a fixed share. It is never set on dev-v2 or navtest.

| Narrator | Calibration truth | Bound on invented + wrong | Threshold | Calibration at threshold (faithful / bad) |
|---|---|---|---|---|
| N6 | A | 2.98% (N5a's dev-v2 share, 51 of 1,710) | 0.582 | 75.0% / 2.98% |
| N6b | A | 2.98% | 0.511 | 76.1% / 2.98% |
| N10 | B | 2.05% (N6b + gate's dev-v2 share, 35 of 1,710) | 0.640 | 75.8% / 2.04% |
| **N14** | B | 2.05% | **0.573** | 76.4% / 2.04% |
| N16 | B | 2.05% | 0.594 | not recorded |

Sources: [n6_gate](../navsim_eval/results/narration_n6_gate_2026-12-08.json), [n6b](../navsim_eval/results/narration_n6b_2026-12-08.json), [n10](../navsim_eval/results/narration_n10_2026-12-09.json), [n14](../navsim_eval/results/narration_n14_2026-12-10.json), [n16](../navsim_eval/results/narration_n16_2026-12-11.json).

### 4.3 The lines it writes
Text templates. These lines were produced by calling the functions in `n6_labels.py` with example distances:

| Case | Line |
|---|---|
| No reason | `Narration: hold speed.` |
| Held back | `Narration: slow down: holding back for the car ahead; without it, 6 m farther.` |
| Drew forward | `Narration: hold speed: following the car ahead; without it, 4 m shorter.` |
| Sideways, not the nearest with that name | `Narration: hold speed, nudge right: steering around the second car on the left; without it, 2 m more to the left.` |
| Road user and route | `Narration: slow down: holding back for the car ahead; without it, 6 m farther; following the route.` |
| A turn the route did not decide | `Narration: hold speed, turn left: following the road.` |
| N16 only, traffic control | `Narration: slow down: holding back for the car ahead; without it, 6 m farther; holding back for the traffic light.` |
| N16 only, traffic control drawing the plan forward | `Narration: speed up: going with the stop sign.` |

The wording:
- Road users are named "the car ahead", "the car ahead in our lane", "the car on the left", "the pedestrian on the right", "the bike on the left", and so on. A road user that is not the nearest with its name gets "second", "third", ... .
- "Following the route" is said when removing the route moves the plan by at least 1 m. "Following the road" is said when the plan turns but the route did not decide it.
- The gate turns `slow down: holding back for the car ahead; without it, 6 m farther; following the route.` into `slow down: following the route.` when the road-user reason is uncertain.

Lines N14 + gate actually wrote on the replay, with the tag that `narr_verify.display` adds afterwards (the replay page is local, because it embeds camera images):

```
Slow down: holding back for the car ahead; without it, 3 m farther. [verified in post: masking it moves the plan 3.2 m]
Slow down, nudge left: holding back for the car ahead; without it, 10 m farther. [verified in post: masking it moves the plan 13.1 m]
Stay stopped: holding back for the car ahead; without it, 9 m farther. [verified in post: masking it moves the plan 9.5 m]
Speed up, nudge left: following the route. [route: verified, without it the plan moves 2.8 m]
Hold speed, turn right: following the road. [route: verified, without it the plan moves 0.3 m]
Speed up, turn left: following the road. [route: not confirmed, without it the plan moves 3.3 m]
Stop: holding back for the car ahead; without it, 2 m farther. [not confirmed in post: masking it moves the plan 0.8 m]
Hold speed, change lanes left.
```

"Speed up: holding back for the car ahead" is intended wording: the plan speeds up less than it would without that car.

### 4.4 Its measured performance

| | dev-v2 | navtest |
|---|---|---|
| "What" matches the path exactly (along / sideways parts) | 95.7% (96.8 / 98.8) of 2,000 | 95.5% (97.4 / 98.1) of 12,146 |
| Faithful share, truth B, all scenes | 69.8% [65.2, 74.2] of 1,710 | 75.3% [73.1, 77.6] of 10,489 |
| Faithful share, truth B, stable scenes | 75.4% [71.3, 79.4] | 79.7% [77.5, 82.1] |
| Invented / wrong cause / another causal / missed | 19 / 11 / 8 / 478 | 141 / 116 / 80 / 2,251 |
| When it names a road user, it is the main cause | 88.7% (299 of 337) | 90.1% (3,061 of 3,398) |
| Share of road-user causes it names | 37.6% | 55.6% |
| Route statement agrees with the exact route test | 92.2% | 94.0% |
| The same for a narrator that never mentions the route | 87.0% | 89.9% |
| "Following the route": said / right when said / share of route-driven plans found | 184 / 78.3% / 55.4% of 260 | 1,002 / 74.9% / 61.2% of 1,226 |
| "Following the road" said of a plan the route decided | 12 of 142 | 132 of 1,655 |

Source: [narration_n14_2026-12-10.json](../navsim_eval/results/narration_n14_2026-12-10.json). The "never mentions the route" row is computed from the counts.

On dev-v2 the plausible story has a higher point estimate than N14 + gate (72.3% [68.8, 76.8] against 69.8%) with 127 invented or wrong causes against 30. On navtest the order is reversed (72.7% against 75.3%, with 1,260 against 257).

---

## 5. All narrator versions

"Faithful" is the share of scenes with a listed road user; the truth column says which truth. The "what" column has its own denominator (2,000 on dev-v2, 12,146 on navtest). "Inv." = invented, "wr." = wrong cause. Compare rows only within one truth **and** one split.

### 5.1 What each version is

| Version | What changed | Labels it learned from | Training frames | Decision |
|---|---|---|---|---|
| N1 | The masking test itself, on the driver (no narrator) | – | – | defines truth A |
| N2a | Models asked to pick the reason from lettered road users: Qwen3.5-2B, the driver's own 0.8B, the base 0.8B | none | – | none reports the driver |
| N2b | 16 image regions masked live, no recordings | none | – | region level only |
| N3 | Demonstration on the replay: "why" from the masking test with the recordings' boxes | none | – | demonstration |
| N4, N4b, N4c | Masking test with lidar clusters instead of recorded boxes; b: whole-car masks; c: queues split, fewer points needed far away | none | – | N4 kept as the lidar variant |
| Dec 6 narrator | The narrating driver (report 06), a separate 0.8B that needs an instructor line in its prompt | logged human path, rule-based cue | labels on 21,892 (9.3%) of v1-hard | replaced by N5a |
| N5a | H1's adapter trained 1 more epoch, as a second adapter; no instructor line | logged human path; the cue rule, only when slowing or stopping | 236,133 | in use until N6 + gate |
| N5b | As N5a with Qwen3.5-2B, new LoRA rank 32 | as N5a | 236,133 | no clear difference from N5a |
| N6 | Single model: LoRA on the answer tokens only, on frozen H1 | the driver's own reactions (truth A method) | 39,851 | not adopted: too many invented causes |
| N6 + gate | N6 with the confidence gate | – | – | adopted on dev-v2 |
| N6b (+ gate) | More frames, ordinal names, the counterfactual | truth A method | 91,375 | adopted on navtest (N6c) |
| N7 | Self-explaining module: the driver re-run with each camera detection masked, one run each | none (measures) | – | not adopted |
| N8b | N7 with the consensus procedure | none | – | not adopted |
| N8c | N8b with calibrated box shape, detection score 0.3, optional margin 1.7 | none | – | not adopted |
| N9 | Not a narrator: wider truths C1 and C2 | – | – | did not close the gap |
| N10 (+ gate) | From N6b's adapter, 1 epoch on consensus labels | truth B method | 20,000 | not adopted |
| N11 | N8c that speaks only when its two halves agree | none | – | not adopted |
| N12 | N8c with detection score 0.15 and up to 12 detections | none | – | stopped after dev-v2 |
| N13 | Not a narrator: the exact route test | – | – | defines the route truth |
| **N14 + gate** | From N6b's adapter, 1 epoch on labels with the route clause | truth A method + exact route test | 91,375 | **adopted, in use** |
| N15 | Not a narrator: the traffic-control test | – | – | defines the traffic truth |
| N16 (+ gate) | From N14's adapter, 1 epoch on labels with the traffic clause | N14's + traffic-control test | 91,375 | not adopted |

All learned narrators are single training runs (seed 0).

### 5.2 Scores against truth A (single run)

| Version | Split, scenes | What match | Faithful [95%] | Inv. + wr. | Missed |
|---|---|---|---|---|---|
| Always silent | dev-v2, 1,710 | – | 58.1% | 0 | 716 |
| Plausible story | dev-v2 | – | 72.9% [68.2, 77.0] | 128 + 52 | 264 |
| Nearest road user | dev-v2 | – | 13.4% [10.2, 17.0] | 994 + 436 | 0 |
| N2a, Qwen3.5-2B | dev-v2 | given | 25.1% [18.7, 33.4] | 990 + 241 | 2 |
| N2a, the driver's own 0.8B | dev-v2 | given | 13.0% [10.1, 16.6] | 926 + 490 | 13 |
| N2a, base 0.8B | dev-v2 | given | 16.0% [11.3, 21.1] | 994 + 387 | 0 |
| N2b, region masks | dev-v2 | – | 57.5% [49.8, 64.5] | 172 + 106 | 403 |
| N4 / N4b / N4c, lidar clusters | dev-v2 | – | 65.4% / 64.6% / 65.1% (match within 2 m) | other categories, see 6.4 | 313 / 317 / 353 |
| Dec 6 narrator | dev-v2 | 87.0% | 66.7% [58.6, 72.4] | 44 + 37 | 482 |
| N5a | dev-v2 | 91.7% | 66.4% [57.7, 72.8] | 26 + 25 | 519 |
| N5b (2B) | dev-v2 | 92.7% | 66.1% [57.5, 72.7] | 25 + 24 | 524 |
| N6 | dev-v2 | 94.3% | 72.8% [69.6, 76.5] | 129 + 105 | 201 |
| N6 + gate | dev-v2 | 94.3% | 72.6% [67.7, 76.7] | 25 + 22 | 413 |
| N6b | dev-v2 | 96.0% | 73.8% [70.3, 77.3] | 123 + 121 | 180 |
| N6b + gate | dev-v2 | 96.0% | 73.6% [69.0, 77.3] | 32 + 23 | 388 |
| N7 module, one run | dev-v2 | exact by construction | 75.4% [70.6, 79.4] | 138 + 74 | 166 |
| Always silent | navtest, 10,489 | – | 48.6% | 0 | 5,391 |
| Plausible story | navtest | – | 71.2% [69.3, 73.2] | 1,106 + 322 | 1,404 |
| N5a | navtest | 91.5% | 68.7% [65.3, 72.3] | 315 + 305 | 2,569 |
| N6 | navtest | 94.6% | 75.9% [73.5, 78.2] | 627 + 608 | 1,071 |
| N6 + gate | navtest | 94.6% | 74.4% [71.9, 76.9] | 223 + 170 | 2,196 |
| N6b | navtest | 95.6% | 77.1% [75.2, 79.2] | 539 + 582 | 1,066 |
| N6b + gate | navtest | 95.6% | 75.6% [73.4, 77.9] | 237 + 178 | 2,038 |
| N7 module, one run | navtest | exact by construction | 77.7% [75.8, 79.8] | 532 + 291 | 1,222 |

Sources: [n2](../navsim_eval/results/narration_n2_2026-12-03.json), [n4](../navsim_eval/results/narration_n4_2026-12-04.json), [n4b](../navsim_eval/results/narration_n4b_2026-12-04.json), [n4c](../navsim_eval/results/narration_n4c_2026-12-04.json), [n5 faithful](../navsim_eval/results/narration_n5_driver_faithful_2026-12-08.json), [n5a](../navsim_eval/results/narrator_n5a_2026-12-07.json), [n5b](../navsim_eval/results/narrator_n5b_2b_2026-12-08.json), [n6](../navsim_eval/results/narration_n6_2026-12-08.json), [n6_gate](../navsim_eval/results/narration_n6_gate_2026-12-08.json), [n6b](../navsim_eval/results/narration_n6b_2026-12-08.json), [n6c](../navsim_eval/results/narration_n6c_navtest_2026-12-08.json), [n7 dev](../navsim_eval/results/narration_n7_dev_2026-12-08.json), [n7 navtest](../navsim_eval/results/narration_n7_navtest_2026-12-09.json).

### 5.3 Scores against truth B (consensus)

| Version | Split | What match | Faithful, all [95%] | Faithful, stable | Inv. + wr. | Missed |
|---|---|---|---|---|---|---|
| Always silent | dev-v2, 1,710 | – | 53.5% | – | 0 | 796 |
| Plausible story | dev-v2 | – | 72.3% [68.8, 76.8] | 78.4% | 94 + 33 | 310 |
| N5a | dev-v2 | 91.7% | 61.9% [53.2, 68.9] | 66.7% | 25 + 23 | 598 |
| N6 + gate | dev-v2 | 94.3% | 68.9% [64.1, 73.3] | 74.6% | 19 + 14 | 487 |
| N6b | dev-v2 | 96.0% | 73.6% [70.3, 77.5] | 79.2% | 79 + 117 | 216 |
| N6b + gate | dev-v2 | 96.0% | 70.4% [66.1, 74.6] | 76.3% | 22 + 13 | 458 |
| N7 module, one run | dev-v2 | exact | 75.1% [71.2, 78.6] | 81.5% | 93 + 65 | 201 |
| N8b module | dev-v2 | exact | 80.0% [76.4, 83.5] | 86.0% | 64 + 50 | 176 |
| N8c module, margin 1 | dev-v2 | exact | 80.4% [77.5, 83.9] | 87.3% | 107 + 51 | 116 |
| N8c module, margin 1.7 | dev-v2 | exact | 76.5% [72.5, 80.8] | 82.9% | 25 + 29 | 309 |
| N10 | dev-v2 | 95.2% | 73.0% [69.8, 76.7] | 79.1% | 96 + 123 | 196 |
| N10 + gate | dev-v2 | 95.2% | 70.1% [66.1, 74.4] | 75.8% | 15 + 10 | 473 |
| N11 module† | dev-v2 | exact | 76.7% | 83.0% | 67 in all | – |
| N12 module, margin 1 | dev-v2 | exact | 79.4% [76.9, 82.4] | 85.7% | 120 + 55 | 118 |
| N12 module, margin 1.7 | dev-v2 | exact | 76.1% [72.4, 80.4] | 82.2% | 30 + 34 | 305 |
| N14 | dev-v2 | 95.7% | 72.2% [68.9, 76.0] | 77.7% | 106 + 121 | 205 |
| **N14 + gate** | dev-v2 | 95.7% | **69.8% [65.2, 74.2]** | 75.4% | 19 + 11 | 478 |
| N16 + gate | dev-v2 | 95.5% | 69.7% [64.9, 74.1] | 75.3% | 17 + 9 | 484 |
| Truth A scored as a narrator | dev-v2 | – | 86.4% [84.4, 88.6] | 91.2% | 45 + 26 | 125 |
| Always silent | navtest, 10,489 | – | 47.5% | – | 0 | 5,508 |
| Plausible story | navtest | – | 72.7% [70.9, 74.7] | 76.8% | 984 + 276 | 1,399 |
| N5a | navtest | 91.5% | 68.7% [65.3, 72.2] | 72.6% | 266 + 283 | 2,637 |
| N6b | navtest | 95.6% | 78.0% [76.0, 80.0] | 82.8% | 455 + 535 | 1,099 |
| N6b + gate | navtest | 95.6% | 76.1% [73.9, 78.4] | 80.6% | 178 + 147 | 2,096 |
| N8c module, margin 1 | navtest | exact | 84.5% [83.1, 85.8] | 88.6% | 508 + 219 | 620 |
| N8c module, margin 1.7 | navtest | exact | 79.2% [77.2, 81.4] | 83.5% | 82 + 75 | 1,832 |
| N10 | navtest | 95.0% | 77.5% [75.6, 79.5] | 82.3% | 551 + 588 | 996 |
| N10 + gate | navtest | 95.0% | 74.8% [72.5, 77.2] | 79.2% | 128 + 120 | 2,325 |
| N11 module† | navtest | exact | 79.6% | 83.9% | 392 in all | – |
| N14 | navtest | 95.5% | 77.4% [75.5, 79.4] | 82.2% | 489 + 543 | 1,113 |
| **N14 + gate** | navtest | 95.5% | **75.3% [73.1, 77.6]** | 79.7% | 141 + 116 | 2,251 |
| N16 + gate | navtest | 95.2% | 74.8% [72.4, 77.2] | 79.2% | 142 + 115 | 2,312 |
| Truth A scored as a narrator | navtest | – | 90.6% [89.8, 91.5] | 95.0% | 275 + 86 | 392 |

Sources: [n8](../navsim_eval/results/narration_n8_consensus_2026-12-09.json), [n8b](../navsim_eval/results/narration_n8b_2026-12-09.json), [n8c dev](../navsim_eval/results/narration_n8c_dev_2026-12-09.json), [n8c navtest](../navsim_eval/results/narration_n8c_navtest_2026-12-09.json), [n10](../navsim_eval/results/narration_n10_2026-12-09.json), [n12](../navsim_eval/results/narration_n12_dev_2026-12-09.json), [n14](../navsim_eval/results/narration_n14_2026-12-10.json), [n16](../navsim_eval/results/narration_n16_2026-12-11.json).

> **Label trap in the JSON files.** In `narration_n8c_*`, `n9`, `n10` and `n12`, the row named `N8b (consensus on detections)` is the **N8c (or N12) module at margin 1**, not N8b. N8b's own result is only in `narration_n8b_2026-12-09.json`.

---

## 6. Experiments

Rules and expectations were written in the plan before each run unless marked *post hoc*.

### 6.1 N1: which road users does the driver react to?
**Setup.** The default system on dev-v2's 1,990 scenes. Each of 9,827 listed road users (7,261 vehicles, 2,477 pedestrians, 89 bicycles) was masked one at a time, and so was its control; 22,591 re-runs. The unchanged frame's path matched the driver's stored path to 4.3 cm on average (29 cm at most).

**What masking does by itself.** The median control moves the 4-s point by 0.19 m and the 90th percentile by 1.14 m. 11.6% of the controls move it by 1 m or more.

**Amendment (*post hoc*).** 2,371 road users (24%) have no free place for a control, among them 300 of the 580 cars ahead. The registered rule leaves them unjudged. The amended rule judges them causal if their move is at least 1 m and at least the 90th percentile of control moves in their size band. **Truth A uses the amended rule.**

| | Registered rule | Amended rule |
|---|---|---|
| Scenes with a causal road user (of 1,710) | 486 (28.4%) | 716 (41.9%) |
| Car ahead causal | 185 of 280 (66.1%) | 400 of 580 (69.0%) |
| – stopped car ahead | 45 of 63 (71.4%) | 151 of 180 (83.9%) |
| – moving car ahead | 140 of 217 (64.5%) | 249 of 400 (62.2%) |
| Other vehicles ahead in the lane | 109 of 431 (25.3%) | 132 of 548 (24.1%) |
| Beside or crossing | 467 of 6,745 (6.9%) | 594 of 8,699 (6.8%) |
| Vehicles / pedestrians / bicycles causal | 13.9 / 2.2 / 2.4% | 14.7 / 2.1 / 4.5% |
| Direction of causal road users: held back / drew forward / sideways | 523 / 226 / 12 | 803 / 305 / 18 |

When the car ahead is causal (amended), it holds the plan back in 360 of 400 cases and draws it forward in 35. In 674 of the 1,126 causal cases (60%) the "what" category stays the same without the road user, so the effect is one of degree.

**Collisions.** Of the default system's 40 collision scenes on these 1,990 scenes, the object hit had been masked in 27. The other 13 were outside the front camera (6), appeared after t = 0 (4), or were out of range (3). Of the 27, 14 held the plan back by 1 m or more, 6 drew it forward by 1 m or more, and 7 moved it by less than 1 m.

**Time for one step on an RTX 4090**, from the decoded frame to the paths, with K masked copies in the same batch:

| K | 0 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Median ms | 76 | 93 | 111 | 175 | 314 |

Source: [narration_n1_2026-12-03.json](../navsim_eval/results/narration_n1_2026-12-03.json).

### 6.2 N2a and N2b: can a model, or region masks, name the cause?
**N2a setup.** Each model saw the frame with lettered boxes, the plan's "what" and the speed, and chose a letter or "none of them". The same 1,710 scenes and truth A.

**N2a outcome.** The three models named a road user in 926 to 994 of the 994 scenes without a cause. When a road user was the cause, the 2B named the right one in 59.4%, the driver's own 0.8B in 21.6% and the base 0.8B in 38.1%. Full scores are in section 5.2.

**N2b setup.** 16 fixed regions (8 columns, 2 bands) masked one at a time. A region qualifies if it moves the plan by at least 1 m and at least twice the median region move.

**N2b outcome.** In 675 of the 994 scenes without a road-user cause, the top region was one with no road user in it. When a road user was the cause, its region ranked top in 189 of 716. The exercise led to object-shaped proposals.

Source: [narration_n2_2026-12-03.json](../navsim_eval/results/narration_n2_2026-12-03.json) (includes N2a, also in [n2a](../navsim_eval/results/narration_n2a_2026-12-03.json)).

### 6.3 N3: narration on the replay (demonstration)
410 re-plans with 5,836† masked re-runs, for the default system plus the car-ahead guard of report 06. The reason comes from the masking test with the recordings' boxes. 39† lines carry the guard's own action, 205† name a road user and 166† say "following the road". No scores and no result file. Code: [`narr_replay.py`](../../pilot_sft/heads/narr_replay.py).

### 6.4 N4, N4b, N4c: lidar clusters instead of recorded boxes
**Question.** Does the masking test work without recordings if lidar clusters propose the objects?

| dev-v2, 1,710 scenes, against truth A | N4 | N4b (whole-car masks) | N4c (queues split) |
|---|---|---|---|
| Same verdict (both none, or centres within 2 m) | **65.4%** | 64.6% | 65.1% |
| Both none / same object | 855 / 263 | 854 / 250 | 887 / 227 |
| Only truth A names a cause | 313 | 317 | 353 |
| Only lidar names a cause | 139 | 140 | 107 |
| Different objects | 140 | 149 | 136 |
| Truth A's main causes covered | 38.8% | 36.6% | 33.2% |

**Outcome.** The two changes did not raise agreement or coverage. In 207 of N4's 313 misses a cluster lies within 2.5 m of the cause, but its mask moves the plan 0.81 m (median) against 2.21 m for the recorded box. 84 lidar causes have no road user near them.

Sources: [n4](../navsim_eval/results/narration_n4_2026-12-04.json), [n4b](../navsim_eval/results/narration_n4b_2026-12-04.json), [n4c](../navsim_eval/results/narration_n4c_2026-12-04.json).

### 6.5 N5a and N5b: trained narrators on the default's path
**Setup.** The narrator gets the frame, the prompt and the default's 0.94 path, and writes the line. Labels ([`reason_labels.py --all`](../../pilot_sft/heads/reason_labels.py)) describe the **logged human path**. A reason is added only when that path slows, stops or stays stopped, taken from a fixed cue rule on the recordings ("car ahead stopped", "pedestrian ahead"). Example output: `slow down: car ahead stopped.`

| dev-v2 | Dec 6 narrator (needs an instructor line) | N5a, 0.8B | N5b, 2B |
|---|---|---|---|
| What match, 2,000 frames | 87.0% | 91.7% | 92.7% |
| Reasons given | 279 | 224 | 218 |
| Narrator-input masking test: scenes still naming a car ahead with frame unchanged / car masked / control masked | 103 / 6 / 100 of 103 | 79 / 1 / 75 of 80 | 76 / 1 / 75 of 76 |
| Faithful share, truth A | 66.7% [58.6, 72.4] | 66.4% [57.7, 72.8] | 66.1% [57.5, 72.7] |
| Share of road-user causes named | 26.5% | 23.3% | 22.6% |

**Outcome.** N5a was adopted over the Dec 6 narrator by the rule (higher "what", passes the narrator-input masking test, no instructor line). Against the driver's own reactions, N5a names the main cause in 167 of the 223 scenes where it names a road user (75%), and is silent in 519 of the 716 scenes with a cause. N5b shows no clear difference in the faithful share.

Sources: [Dec 6 why](../navsim_eval/results/narrator_dec6_why_forced_default_2026-12-07.json), [Dec 6 what](../navsim_eval/results/narrating_driver_forced_default_2026-12-06.json), [n5a](../navsim_eval/results/narrator_n5a_2026-12-07.json), [n5b](../navsim_eval/results/narrator_n5b_2b_2026-12-08.json), [faithfulness](../navsim_eval/results/narration_n5_driver_faithful_2026-12-08.json).

### 6.6 N6: one model, labels from the driver's own reactions
**Setup.** The single-model design of section 4.1. Labels: the masking test was run on 39,851 training frames (492,095† re-runs); 15,985† frames (40%) have a main cause. The "what" is read from the driver's own 0.94 path. One epoch, learning rate 2e-4, batch 4 × 4, 73 minutes.

**Rule:** replace N5a if the faithful share beats 66.4%, invented + wrong is at most 51, and "what" is at most 1 point lower.

**Outcome.** N6 names more of the driver's causes (53.1% against 23.3%) and has 234 invented or wrong causes against 51. It failed the rule.

| Truth A class on dev-v2 (scenes) | N5a right | N6 right | N6 + gate right | N6b + gate right |
|---|---|---|---|---|
| Car ahead, held back (347) | 159 | 320 | 265 | 287 |
| Car ahead, drew forward (30) | 4 | 20 | 4 | 5 |
| Another car, held back (165) | 0 | 22 | 4 | 5 |
| Another car, drew forward (132) | 0 | 9 | 0 | 0 |
| Pedestrian (24) | 3 | 1 | 0 | 0 |

Sources: [n6](../navsim_eval/results/narration_n6_2026-12-08.json), [n6_gate](../navsim_eval/results/narration_n6_gate_2026-12-08.json), [n6b](../navsim_eval/results/narration_n6b_2026-12-08.json).

### 6.7 N6 + gate, and N6b
**Gate on N6.** At the calibration threshold, invented + wrong falls from 234 to 47 on dev-v2 and the faithful share goes from 72.8% to 72.6%. Causes named fall from 53.1% to 38.1%. It passed the rule and replaced N5a. The *post hoc* dev-v2 curve peaks at 74.1% near a threshold of 0.35 with 7.5% invented or wrong; it was not used.

**N6b.** 91,375 training frames (36,945† with a cause), ordinal names and the counterfactual. With its gate it names 55 invented or wrong causes on dev-v2, above the bound of 51, so N6 + gate stayed until the navtest test below.

**The counterfactual** (N6b + gate, where the right road user is named):

| | dev-v2 (297) | navtest (3,073) |
|---|---|---|
| Kind right (farther / shorter / left / right) | 98.3% | 99.3% |
| Median error | 1.20 m | 1.03 m |
| Median measured move | 5.56 m | 4.22 m |
| Within 50% of the measured move | 86.2% | 83.5% |

**Narrator-input masking test.** N6: 202 scenes; the car ahead is still named in 8 with the car masked and in 188 with the control masked. N6b: 196 scenes; 14 and 189.

Sources: as 6.6 and [n6c](../navsim_eval/results/narration_n6c_navtest_2026-12-08.json).

### 6.8 N6c: the narrators on navtest
**Setup.** Truth A on all navtest frames. The rule was registered after the dev-v2 results and before the navtest runs: pass if the faithful share beats N5a's, invented + wrong is no more than N5a's, and "what" is at most 1 point lower. The higher faithful share wins.

| navtest, truth A | N5a | N6 + gate | N6b + gate |
|---|---|---|---|
| Faithful share | 68.7% [65.3, 72.3] | 74.4% [71.9, 76.9] | 75.6% [73.4, 77.9] |
| Invented + wrong | 620 | 393 | 415 |
| Reasons verified in post | 2,517 of 3,137 (80.2%) | 3,025 of 3,418 (88.5%) | 3,175 of 3,590 (88.4%) |

**Outcome.** Both gated narrators passed. N6b + gate was adopted on the higher point estimate; the intervals of the two overlap and no paired comparison was made.

**By cause** (N6b + gate, navtest): car ahead holding back, right in 2,943 of 3,299; another car holding back, 105 of 1,132 with 815 silences; another car drawing forward, 1 of 578; pedestrians, 1 of 87; bicycles, 0 of 19. No such breakdown was recorded for N14.

Source: [narration_n6c_navtest_2026-12-08.json](../navsim_eval/results/narration_n6c_navtest_2026-12-08.json).

### 6.9 N7: the self-explaining module, and how repeatable the truth is
**Method.** The module does not predict the reason. It measures it at narration time:
1. A public COCO detector (RT-DETR v2 R50, `PekingU/rtdetr_v2_r50vd`, score at least 0.5) finds vehicles, people and bicycles in the camera frame.
2. A homography fitted on training scenes gives each box a ground position (median error 1.72 m), and from it the 8 nearest, the car ahead and the names.
3. The driver is re-run with each box masked and with each control masked: 10.5 re-runs per frame on dev-v2, 10.7 on navtest.
4. The main cause is named with the measured counterfactual, in N6b's wording. The "what" is computed from the path, so it is exact.

It uses no recordings. It needs a second network (the detector).

**Scoring.** The detection named as the cause is matched to the recorded road user it overlaps most (IoU at least 0.3). Without a match it counts as invented or wrong.

| dev-v2, against truth A | Faithful / agreement | Invented + wrong | Missed |
|---|---|---|---|
| N7 module | 75.4% [70.6, 79.4] | 138 + 74 | 166 |
| Truth A re-run with a flat grey fill | 75.1% [70.9, 79.0] | 131 + 70 | 184 |
| Truth A re-run, same fill, boxes grown 4 px and second control places | 76.7% [73.6, 79.8] | 127 + 77 | 161 |

**Outcome.** Changing two arbitrary choices in the test changes its verdict in 23% of scenes. A working target of about 90% could therefore not be measured with truth A (ceiling 86.5% under independence). The module failed the bound of 51. On navtest it scored 77.7% with 823 invented or wrong (N5a 620) and failed again.

The detector finds 93.2% of truth A's main causes at IoU 0.3 on dev-v2 (94.7% on navtest). 66.3% (70.8%) are both detected and judged causal.

Sources: [n7 dev](../navsim_eval/results/narration_n7_dev_2026-12-08.json), [n7 navtest](../navsim_eval/results/narration_n7_navtest_2026-12-09.json).

### 6.10 N8, N8b, N8c: the consensus truth, and the module with the same procedure
**N8.** Truth B on dev-v2, 105,555 re-runs. The halves agree in 84.9% [82.4, 87.5], against 76.7% for single runs. All earlier narrations were re-scored (section 5.3).

**N8b.** The module with the consensus procedure on its own detections, about 60† re-runs per frame: 80.0% with 114 invented or wrong. The bound was N6b + gate's 35, so it was not adopted.

**N8c.** Three changes, all fitted on the calibration frames:
- **Box shape:** detector boxes are scaled to the recordings' boxes (vehicles 1.21 × wide and high, 5 px lower; pedestrians 1.83 × wide, 1.11 × high, 2 px lower).
- **More proposals:** detection score 0.3, which gives 5.6 boxes per frame on dev-v2.
- **Speaking margin k:** both thresholds are multiplied by k. The smallest k with at most 2.05% invented or wrong on calibration is 1.7 (80.8% faithful, 1.82% bad there; at k = 1, 85.6% and 6.92%).

| Truth B | dev-v2 faithful | dev-v2 inv. + wr. | navtest faithful | navtest inv. + wr. |
|---|---|---|---|---|
| N6b + gate (in use then) | 70.4% [66.1, 74.6] | 35 | 76.1% [73.9, 78.4] | 325 |
| N8c, margin 1.7 | 76.5% [72.5, 80.8] | 54 | 79.2% [77.2, 81.4] | 157 |
| N8c, margin 1 | 80.4% [77.5, 83.9] | 158 | 84.5% [83.1, 85.8] | 727 |

**Rule:** agree more **and** name no more invented or wrong causes than N6b + gate, on dev-v2 **and** on navtest.

**Outcome.** At margin 1.7 the module met both conditions on navtest and failed the second on dev-v2 (54 against 35). By the rule it was not adopted. Navtest took 752,323 re-runs (truth and module together).

**Where the module's navtest errors are** (margin 1)†: of 620 silences, 195 are causes the detector misses, 285 are moves under 1 m, 140 fail the control rule. The median effect of its invented causes is 1.34 m, near the 1 m threshold.

Sources: [n8](../navsim_eval/results/narration_n8_consensus_2026-12-09.json), [n8b](../navsim_eval/results/narration_n8b_2026-12-09.json), [n8c dev](../navsim_eval/results/narration_n8c_dev_2026-12-09.json), [n8c navtest](../navsim_eval/results/narration_n8c_navtest_2026-12-09.json).

### 6.11 N9: a wider truth
**Question.** Do the module's unconfirmed causes come from limits of truth B (only 8 road users, one box shape)? Truths C1 and C2 list 8.0† road users per scene instead of 4.9†, in 1,754 scenes.

| dev-v2, faithful / inv. + wr. | Truth C1 | Truth C2 | Any causal road user accepted, C2 (*post hoc*) |
|---|---|---|---|
| Halves agree | 83.6% [81.1, 86.4] | 85.8% [83.3, 88.3] | – |
| Module N8c, margin 1 | 78.2% / 139 | 78.4% / 159 | 82.9% |
| Module N8c, margin 1.7 | 73.8% / 44 | 75.5% / 43 | 78.4% |
| N6b | 72.4% / 177 | 72.6% / 187 | 75.9% |
| N6b + gate | 68.2% / 27 | 69.7% / 30 | 70.7% |
| Plausible story | 69.6% / 135 | 70.3% / 143 | 73.0% |
| N5a | 59.6% / 44 | 61.3% / 44 | 61.8% |

**Outcome.** The wider truth did not raise the module's score. The navtest run was stopped and truth B was kept. C2 shares one box source with the module, which favours it.

Source: [narration_n9_dev_2026-12-09.json](../navsim_eval/results/narration_n9_dev_2026-12-09.json).

### 6.12 N10: the single model trained on consensus labels
**Setup.** From N6b's adapter, 1 epoch on 20,000 training frames relabelled with the consensus (8,245† with a cause).

**Outcome.** N10 + gate scored 70.1% on dev-v2 and 74.8% on navtest, against 70.4% and 76.1% for N6b + gate, with fewer invented or wrong causes (25 against 35, 248 against 325). It did not agree more, so it was not adopted. Across N6, N6b, N10, N14 and N16, the learned narrators score 69 to 78% against truth B.

Source: [narration_n10_2026-12-09.json](../navsim_eval/results/narration_n10_2026-12-09.json).

### 6.13 N11 and N12: two more changes to the module
- **N11:** speak only when the module's two halves name the same road user. 76.7% / 67 on dev-v2 and 79.6% / 392 on navtest†, against 76.5% / 54 and 79.2% / 157 for margin 1.7. Not adopted. These results are only in the plan document. The N11 row inside `narration_n12_dev_2026-12-09.json` is the same rule on N12's detections (74.3%, 77).
- **N12:** detection score 0.15, up to 12 boxes, 9.2 per frame. 79.4% with 175 invented or wrong at margin 1. The registered limit for going on to navtest was 174, so the run stopped at dev-v2.

Source: [narration_n12_dev_2026-12-09.json](../navsim_eval/results/narration_n12_dev_2026-12-09.json).

### 6.14 N13: does the plan follow the route command?
**Setup.** The prompt line `Route command: turn left.` was replaced by each of the other commands and by `none given`, and the driver re-run (70,730† re-runs).

| | dev-v2 (2,000) | navtest (12,146) |
|---|---|---|
| Plan follows the route (removal moves it at least 1 m) | 260 (13.0%) | 1,226 (10.1%) |
| – command left / right / straight | 24.8 / 31.1 / 8.8% | 14.5 / 23.6 / 6.1% |
| Plans that turn and follow the route | 64 of 243† (26%) | 498 of 2,757 (18%) |
| A turn command replaced by the opposite one moves the plan at least 1 m | 53.5% | 49.1% |

**Outcome.** Most of the driver's turns do not depend on the route command. The last row counts moves of 1 m or more, not turns in the other direction.

Source: [narration_n13_route_2026-12-10.json](../navsim_eval/results/narration_n13_route_2026-12-10.json).

### 6.15 N14: the route as a second kind of reason
**Setup.** N6b's 91,375 frames got the route test (456,875 re-runs). 4,893† follow the route, and 10,927† turns follow the road. From N6b's adapter, 1 epoch, 2.8 h.

**Rule:** replace N6b + gate if, on dev-v2 and navtest, the faithful share is within 1 point, invented + wrong is no higher, and route statements agree with the exact test in at least 90% of frames.

| Truth B | dev-v2: N14 + gate / N6b + gate | navtest: N14 + gate / N6b + gate |
|---|---|---|
| Faithful share | 69.8% / 70.4% | 75.3% / 76.1% |
| Invented + wrong | 30 / 35 | 257 / 325 |
| Route agreement | 92.2% / – | 94.0% / – |

**Outcome.** It passed all three and is the narrator in use. Its faithful share is 0.6 and 0.8 points lower as a point estimate; the intervals overlap. The 90% route bound is weak, because a narrator that never mentions the route scores 87.0% and 89.9%. Precision and recall (section 4.4) carry the information.

**Fix after the result.** The first gate also deleted the route clause along with an uncertain road-user reason. It now keeps it. The scores did not change, because they were computed on ungated route text and on road users only.

Source: [narration_n14_2026-12-10.json](../navsim_eval/results/narration_n14_2026-12-10.json).

### 6.16 N15: does the driver react to traffic lights and stop signs?
**Setup.** The detector's traffic lights and stop signs at score 0.3, the 4 largest per frame, each removed with the consensus procedure. The light's colour is not read.

| | dev-v2 | navtest |
|---|---|---|
| Frames showing one | 1,212 of 2,000 | 7,780 of 12,146 |
| Plan depends on it | 170 (14.0%) | 597 (7.7%) |
| – traffic light / stop sign | 113 / 57 | 459 / 138 |
| – held back / drew forward / sideways | 102 / 61 / 7 | 361 / 219 / 17 |
| Median effect | 1.58 m | 1.40 m |
| Plan is then "stop" or "stay stopped" | 5 | 18 |

**Outcome.** The dependence is uncommon and small. It rarely coincides with a stop.

Source: [narration_n15_traffic_control_2026-12-10.json](../navsim_eval/results/narration_n15_traffic_control_2026-12-10.json).

### 6.17 N16: traffic control as a third kind of reason
**Setup.** From N14's adapter, 1 epoch on labels with a traffic clause (61,736 training frames show a light or sign; 4,550 are causal).

| | dev-v2 | navtest | Required on both |
|---|---|---|---|
| Traffic clause right when said | 59.7% of 62 | 53.8% of 132 | at least 60% |
| Share of traffic-caused plans found | 22.7% of 163 | 12.2% of 580 | at least 30% |
| Frame agreement (never saying it would score) | 92.4% (91.9%) | 95.3% (95.2%) | – |
| Faithful share, truth B: N16 + gate / N14 + gate | 69.7% / 69.8% | 74.8% / 75.3% | within 1 point |
| Invented + wrong | 26 / 30 | 257 / 257 | no higher |
| Route agreement: N16 / N14 | 92.8% / 92.2% | 94.3% / 94.0% | within 1 point |

**Outcome.** The traffic clause failed both bounds on both splits. N14 + gate stayed.

Source: [narration_n16_2026-12-11.json](../navsim_eval/results/narration_n16_2026-12-11.json).

### 6.18 Verification in post, on the replay
Every reason in a replay is checked afterwards with the masking test (truth A) and, for N14, the route test ([`narr_verify.py`](../../pilot_sft/heads/narr_verify.py)). Nothing is checked live. The 10 drives were chosen for demonstration, so these shares do not transfer to navtest.

| 410 re-plans | What match | Road-user reasons | Verified | Not confirmed | Not checkable |
|---|---|---|---|---|---|
| N6 + gate† | 97.1% | 167 | 159 | 6 | 2 |
| N6b + gate | 97.3% | 172 | 169 | 1 | 2 |
| N14 + gate† | 97.1% | 163 | 160 | 1 | 2 |

N14 + gate also made 77† route statements, 68† of them verified. The N6b row is in [narration_n7_navtest](../navsim_eval/results/narration_n7_navtest_2026-12-09.json) (`n6b_replay`).

---

## 7. What did not work

| Attempt | Result | Section |
|---|---|---|
| Asking a vision-language model, or the driver's own model, for the reason | names a road user almost always; 13 to 25% faithful against 58.1% for silence (dev-v2, truth A) | 6.2 |
| Masking fixed image regions | regions without a road user often rank top; 22.6% of causes named | 6.2 |
| Lidar clusters as proposals, and two changes to them | 65.4%, then 64.6% and 65.1% agreement | 6.4 |
| A 2B narrator in place of 0.8B | no clear difference (66.1% against 66.4%) | 6.5 |
| Labels from the human's path and a fixed rule | silent in 519 of 716 scenes with a cause | 6.5 |
| N6 and N6b without the gate | 234 and 244 invented or wrong, bound 51 | 6.6, 6.7 |
| More training frames (39,851 to 91,375, with new wording) | gated: 72.6% to 73.6% on dev-v2, intervals overlap | 6.7 |
| Cleaner (consensus) labels | 74.8% against 76.1% on navtest | 6.12 |
| A wider truth | module 78.2 to 78.4% against 80.4% with truth B | 6.11 |
| Speaking only when the module's halves agree | no better than margin 1.7, with more invented causes on navtest | 6.13 |
| More detections for the module | 79.4% against 80.4%, more invented causes | 6.13 |
| Traffic control learned by the single model | right 54 to 60% when said, 12 to 23% of cases found | 6.17 |
| Naming cars other than the car ahead, pedestrians and bicycles | N6b + gate: 106 of 1,814 such causes on navtest (other cars), 1 of 106 (pedestrians and bicycles) | 6.8 |

---

## 8. Caveats and known limits

1. **The truth is a test, not ground truth.** Removal is a colour fill, not a real empty road. The thresholds (1 m, 2×) are conventions, and many effects lie near 1 m.
2. **Truth A's handling of road users without a control was decided after the first results.** Truth B keeps a similar fallback, with size bands fixed on the calibration frames.
3. **"None" covers everything not tested.** The faithful share ignores lanes, kerbs, buildings and anything beyond 60 m or the 8 nearest road users. The scenes without any listed road user (1,657 on navtest) are not in it.
4. **Silence is rewarded** in scenes without a cause. Read the faithful share together with the share of causes named.
5. **The plausible story is a strong baseline.** On dev-v2 it scores above N14 + gate (72.3% against 69.8%, truth B). N14 + gate differs mainly in invented and wrong causes.
6. **The module and truth B use the same procedure** and the same driver. They differ in where the boxes come from. Their agreement is partly built in, and so is that of truth A with truth B, which shares one mask and one control.
7. **Navtest was used for decisions.** It chose N6b + gate over N6 + gate, and it was part of the rules for N8c, N10, N14 and N16. The rules were written before each run and no threshold was fitted on it, but it is no longer an untouched test for narrators.
8. **Calibration frames come from v1-hard, H1's own training set.** They were held out from narrator training (N6b onward), not from the driver's. N6 was trained on other frames of the same drives.
9. **Single seeds** for every trained narrator. dev-v2 has only 11 drives, so its drive-level intervals rest on few units. No paired intervals between narrators. Raw per-frame narrations are not in the repository, so these cannot be computed from it.
10. **The counterfactual refers to the path before the 0.94 speed step**, while the "what" refers to the path after it.
11. **The 94% to 97% "what" match is not 100%.** If an exact "what" is needed, replace the model's text with `narr_what.describe`, as the module does.
12. **`reasons_dropped_on_dev` in the N14 and N16 gate records** counts every low-confidence line, including lines whose only clause is a route or traffic clause, which the gate keeps. It overstates the deletions. In the navtest files the key has the same name.

---

## 9. How to reproduce

Paths: `$VIEW` = the v1-hard-p12 view, `$H1` = `$NAVSIM_EXP_ROOT/pilot_sft/qwen35-0.8b-v1hard-p12-visfull-ep4/adapter`, `$B0` = `$NAVSIM_EXP_ROOT/heads/c-r152-l12-18-24-s2-soup-b0`, `$NARR` = `$NAVSIM_EXP_ROOT/heads/narration`. The weights are not in the repository; the list with checksums is [../../pilot_sft/MODELS.md](../../pilot_sft/MODELS.md). N14's adapter is `$NARR/n14/narrator/adapter` (SHA-256 starts `1cc750107a0c72a9`). Names in `<...>` stand for files that the earlier steps write. Commands were assembled from the scripts' docstrings and argument parsers; they were not re-run for this report.

### 9.1 Run the narrator in use
Input: a folder with `shard_000_of_001.jsonl`, one `{"token", "waypoints"}` row per frame, holding the default system's 0.94 paths.

```bash
# 1. Narrate. dev-v2:
python pilot_sft/heads/narr_single.py narrate --view $VIEW --split dev --paths <paths folder> \
    --run $NARR/n14/narrator --h1 $H1 --out <out>
#    navtest or other NAVSIM-format records: replace --view/--split by --navtest navtest_inputs.json

# 2. Gate (rewrites narrations.jsonl; keeps the original text under "ungated")
python pilot_sft/heads/n6_gate.py --calib-scenes $NARR/n6b/calib_scenes.json \
    --calib-paths <calibration consensus paths.json> --calib-narrations <N14 on the calibration frames>/narrations.jsonl \
    --consensus-bands <bands.json> --max-bad 0.0205 --narrations <out>/narrations.jsonl --out <gated>
```

The calibration narrations come from the same `narrate` command with `--split train --labels <calibration labels.json>` in place of `--split dev --paths`. Step 2 chooses the threshold again from the calibration files. To apply the recorded threshold without them, use the function directly: `n6_gate.gated(row["narration"], row["conf"], 0.573334)`.

Each output row holds `id`, `speed`, `path`, `narration`, `p_reason`, `reason_logp` and `conf`.

### 9.2 Build the truth and score
```bash
# Road users (CPU, NAVSIM environment)
python pilot_sft/heads/narr_scenes.py --filter navsim_eval/navsim_configs/train_test_split/scene_filter/navdev_all.yaml \
    --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <scenes.json>

# Truth A: one mask and one control (GPU). Truth B: add --consensus; --chunk makes a long run resumable
python pilot_sft/heads/narr_interventions.py --adapter $H1 --view $VIEW --scenes <scenes.json> \
    --writer-run $B0 --writer-weights avg_3000_5000 --out <interv>

# Score against truth A (CPU)
python pilot_sft/heads/narr_n2.py --scenes <scenes.json> --paths <interv>/paths.json \
    --narrations n14=<gated>/narrations.jsonl --out <summary.json>

# Size bands from the calibration frames' single runs, then score against truth B (CPU)
python pilot_sft/heads/narr_self.py bands --scenes <calib_scenes.json> --paths <calib_interv>/paths.json --out <bands.json>
python pilot_sft/heads/narr_truth2.py --scenes <scenes.json> --paths <consensus>/paths.json --bands <bands.json> \
    --narrations n14=<gated>/narrations.jsonl --out <truth2.json>

# Route test and score
python pilot_sft/heads/narr_route.py run --adapter $H1 --view $VIEW --split dev --writer-run $B0 --out <route>
python pilot_sft/heads/narr_route.py summarize --paths <route>/paths.json --out <route>/summary.json
python pilot_sft/heads/narr_route.py score --summary <route>/summary.json --narrations n14=<out>/narrations.jsonl --out <route_score.json>

# Tag each reason (truth A runs of the same frames)
python pilot_sft/heads/narr_verify.py --scenes <scenes.json> --paths <interv>/paths.json \
    --narrations <gated>/narrations.jsonl --route <route>/summary.json --out <verify.json> --lines-out <lines.json>
```

For navtest, `narr_scenes.py` needs NAVSIM's own navtest filter and the test logs, and `narr_interventions.py` takes `--navtest navtest_inputs.json`.

### 9.3 Train N14
```bash
# Labels: road users (truth A method, wording v2, calibration drives excluded) plus the route clause
python pilot_sft/heads/n6_labels.py --scenes <scenes 1>,<scenes 2> --paths <paths 1>,<paths 2> --wording v2 \
    --exclude <calibration tokens.txt> --route <training-frame route summary.json> --out <labels.json>

python pilot_sft/heads/narr_single.py train --view $VIEW --labels <labels.json> --h1 $H1 \
    --init $NARR/n6b/narrator/adapter --batch 4 --accum 4 --out $NARR/n14/narrator
```

Recorded settings: 1 epoch, batch 4 × 4, learning rate 2e-4, rank 16, alpha 32, seed 0, 5,711 steps, 10,066 s on the training workstation (RTX 4090). The script's defaults are batch 8 and accumulation 2, so pass both flags. N16's traffic clause adds `--control` and `--control-frames` to `n6_labels.py`.

### 9.4 Run the self-explaining module (N8c)
```bash
python pilot_sft/heads/narr_detect.py fit --scenes <training scenes.json> --out <ground.json>
python pilot_sft/heads/narr_detect.py detect --view $VIEW --split dev --adapter $H1 --ground <ground.json> \
    --score 0.3 --box-map <box_map.json> --out <det.json>          # box_map.json: narr_detect.py fit-boxes
python pilot_sft/heads/narr_interventions.py --adapter $H1 --view $VIEW --scenes <det.json> \
    --writer-run $B0 --consensus --out <det_consensus>
python pilot_sft/heads/narr_truth2.py --scenes <scenes.json> --paths <consensus>/paths.json --bands <bands.json> \
    --det-scenes <det.json> --det-consensus-paths <det_consensus>/paths.json --module-margin 1.7 --out <module.json>
```

This scores the module. Text lines are written by `narr_self.py eval --narrations-out` for the one-run version (N7). No recorded run wrote lines for the consensus version.

Tests of the pure functions: `tests/data/test_head_narr*.py` and `tests/data/test_head_n6_*.py`.

---

## 10. Not done / open

- **Adopt the module or not.** It has the highest faithful share measured (84.5% at margin 1, 79.2% at margin 1.7, navtest, truth B) and needs a detector and about 70† re-runs per frame. Its latency was not measured.
- **One-pass integration** of driving and narration, and the narrator's latency.
- **Route and traffic reasons in the module.** Both tests exist (one extra re-run for the route, about 26† per frame with a light for traffic control), but no module combines them.
- **Reasons not attempted:** crosswalks, stop lines, lane geometry, the ego's speed or past poses, the colour of a light.
- **A breakdown by cause for N14 + gate,** paired intervals between narrators, and second seeds.
- **Truth C on navtest:** stopped before completion.
- **Change over time:** whether the line changes sensibly from one re-plan to the next was listed as a test in the plan and has no recorded result.

---

## 11. Files

| File in `pilot_sft/heads/` | Role |
|---|---|
| [`narr_what.py`](../../pilot_sft/heads/narr_what.py) | the "what" rules |
| [`narr_scenes.py`](../../pilot_sft/heads/narr_scenes.py), [`narr_mask.py`](../../pilot_sft/heads/narr_mask.py) | listed road users; masks and controls |
| [`narr_interventions.py`](../../pilot_sft/heads/narr_interventions.py) | re-runs of the driver (single, grid, consensus, timing) |
| [`narr_eval.py`](../../pilot_sft/heads/narr_eval.py) | truth A verdicts, N1 summary |
| [`narr_n2.py`](../../pilot_sft/heads/narr_n2.py), [`narr_vlm.py`](../../pilot_sft/heads/narr_vlm.py) | scoring against truth A; asking a model |
| [`narr_truth2.py`](../../pilot_sft/heads/narr_truth2.py) | truths B and C, halves, module margin |
| [`narr_lidar_objects.py`](../../pilot_sft/heads/narr_lidar_objects.py), [`narr_n4.py`](../../pilot_sft/heads/narr_n4.py) | lidar proposals and their comparison |
| [`reason_labels.py`](../../pilot_sft/heads/reason_labels.py), [`narr_view.py`](../../pilot_sft/heads/narr_view.py), [`narr_forced.py`](../../pilot_sft/heads/narr_forced.py), [`narr_why_mask.py`](../../pilot_sft/heads/narr_why_mask.py) | N5 labels, view, decoding on a given path, narrator-input masking test |
| [`n6_labels.py`](../../pilot_sft/heads/n6_labels.py), [`narr_single.py`](../../pilot_sft/heads/narr_single.py), [`n6_gate.py`](../../pilot_sft/heads/n6_gate.py), [`n6_analysis.py`](../../pilot_sft/heads/n6_analysis.py) | single-model narrator: labels, training and decoding, gate, breakdown by cause |
| [`narr_detect.py`](../../pilot_sft/heads/narr_detect.py), [`narr_self.py`](../../pilot_sft/heads/narr_self.py) | the self-explaining module: detections, narration and scoring |
| [`narr_route.py`](../../pilot_sft/heads/narr_route.py), [`narr_control.py`](../../pilot_sft/heads/narr_control.py) | route test, traffic-control test |
| [`narr_verify.py`](../../pilot_sft/heads/narr_verify.py), [`narr_replay.py`](../../pilot_sft/heads/narr_replay.py) | tags after the fact; N3's replay lines |

Adapters (checksums in [MODELS.md](../../pilot_sft/MODELS.md)): N5a `e29d4c7ad90a065b`, N5b `dc57b73722b3c462`, N6 `b64459d80fdb32d8`, N6b `858e6561b0da29dd`, N10 `f5395f0a27a5f2fc`, **N14 `1cc750107a0c72a9`**, N16 `383060699da91abc`.
