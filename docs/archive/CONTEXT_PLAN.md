# Context plan: what context helps the default system avoid collisions (from 2026-12-02)

**The researcher, 2026-12-02 ~22:20–22:35:** "the real problem ... is a problem of managing context. So the proper
question is to consider what context would be helpful here. ... We could test this by simulating a neutral
reasoner/narrator before collisions to test if and what helps avoid. Then for everything good we think about how we
can get that in the system automatically." "Everything above and in the future should be building on our best
model." The reasoner "updates slower and gives more general terms. For example, caution of car on X. Or upcoming left
turn. Or Bike on right. Or Car ahead braking ... think like a very chill hands off driving instructor." Narration
(explaining each drive command at the fast loop's rate) is a separate track. Perfect advice "is fine to look for ...
But I just wanted to caution against making it a goal. It does not need to be neutral, but neutral is easiest to
later reproduce en masse." "anytime you have a strong candidate the full NAVSIM test is fine ... don't hesitate to
final assembly and test multiple times. The goal will once again to maximize scores with emphasis on no collisions."

## The default system (everything builds on it and is compared with it)
- Inputs: one front-camera frame; speed, acceleration, yaw rate; 4 past poses over 1.5 s; route command.
- 0.8B pilot H1 (Qwen3.5-0.8B, LoRA SFT, vision encoder trained), one prefill.
- Path writer: B0 (`heads/c-r152-l12-18-24-s2-soup-b0`, `avg_3000_5000`): the flow generator on H1's layers
  12/18/24, RL on the PDM score.
- Fixed speed step after it: **94%** (the researcher, 2026-12-03 20:04, after the full speed curve on Anvil's NAVSIM test: 91.43 PDMS, 156 collision scenes, 1.28%; `docs/navsim_eval/results/default_speed_curve_anvil_2026-12-03.json`). "We can try to tackle collisions in another way, since collisions don't converge on a single speed it seems." From 2026-12-03 ~10:30 until then the step was 90% (91.28, 136); section 4's iterations 1-3 were registered and judged at 90%.
- Step C (RL on the whole fast model) replaces B0 if it beats it on the NAVSIM test.

## 1. Quantization benchmark (first, quick, measurement only)
Five settings of the 0.8B (bf16 reference, FP8, int8 weight-only, 4-bit NF4, 4-bit int4 group-wise), the writer
unchanged: NAVSIM test (PDMS and collision scenes at 100/94/90% speed), time per plan at batch 1 on the 4090 (median
and p95; the highest steady plan rate), peak memory. Re-checked on the final system.

## 2. The context study (registered 2026-12-02 22:34, before any result)
**Simulated reasoner cues from the recordings.** At the moment of planning, from the scene's annotations at t ≤ 0
only (the current frame and the one 0.5 s earlier; nothing from the future, no instructions), short cues in the
reasoner's style:
- **Car ahead** (nearest vehicle with 0 < x < 40 m, |y| < 1.8 m in the ego frame): "car ahead stopped" (speed below
  0.5 m/s), "car ahead braking" (deceleration over the last 0.5 s above 1 m/s²), "slower car ahead" (more than 2 m/s
  slower than us), "car close ahead" (gap under max(5 m, 1 s at our speed)).
- **Bikes and pedestrians** within 25 m ahead and 6 m to the side: "bike on right", "pedestrian ahead", ...
- **Cars alongside** (1.8–5.5 m to the side, −5 to 15 m along): "car on left"; moving toward our lane faster than
  0.5 m/s: "car cutting in from right".
- None: "nothing notable". At most three cues, in that order of priority.

**How they enter the default system, untrained (zero-shot):** the line "Instructor: <cues>." is appended to the
0.8B's system text, before the image. The writer reads the hidden states from the image on, so its input layout is
unchanged and the cue acts only through the 0.8B's attention. Conditions:
- P0 no cue (the default; reproduces the stored features); P1 format control ("Instructor: nothing notable." in
  every scene); P2 car-ahead cues only; P3 + bikes and pedestrians; P4 + cars alongside and cutting in (all cues).
- S1/S4: the control and all cues as a line at the end of the user text instead (the writer then sees new tokens).
- The content effect is each condition minus its format control (P1 or S1), paired by scene.

**Test bed:** dev-v2 (navdev, 743 scenes, PDMS; navdev_all, 1,990 scenes, collision scenes), each condition at
100/94/90% speed (the curve, so caution is not mistaken for information).

**Rule:** a condition is a strong candidate if, at 94% speed, its navdev_all collision scenes are at least 20% below
its format control's and its navdev PDMS is at least the control's − 0.2; or its navdev PDMS is +0.3 or more with no
more collision scenes. A strong candidate goes to the full NAVSIM test (its cues computed the same way for navtest).
Cues from the recordings are an upper reference for what a reasoner could give, not a goal: the next step for any
cue that helps is producing it automatically (a reasoner over the last frames), and post-training the 0.8B with such
cues (likely needed, since H1 never saw them).

## 3. Then
Automatic cues (a reasoner over the last few seconds of video, checked against the recordings); post-training the
default 0.8B and writer with cue data (cue dropout so it drives without them), building on their weights; the
complete assembly and the full NAVSIM test, as often as a strong candidate appears.

## Results
- **Context study, zero-shot (2026-12-02 23:12-23:44, desktop; `heads/context_1202/context_eval.json`; scored 00:10 Dec 3):** the default system ignores the cues. At 94% speed (navdev PDMS with navdev collision scenes; navdev_all collision scenes):

  | Condition | navdev | navdev_all collisions | Against its control (paired by scene) |
  |---|---|---|---|
  | P0 no cue (recomputed default) | 89.75 (12) | 40 | — |
  | P1 "Instructor: nothing notable." in the system text | 89.81 (13) | 42 | vs P0: +0.04 PDMS, +2 collision scenes |
  | P2 car-ahead cues | 89.75 (13) | 42 | vs P1: −0.04, 0 (no scene changes) |
  | P3 + bikes and pedestrians | 89.75 (13) | 41 | vs P1: +0.01, −1 |
  | P4 all cues | 89.81 (13) | 42 | vs P1: +0.01, 0 |
  | S1 the control line at the end of the user text | 89.81 (13) | 42 | vs P0: +0.02, +2 |
  | S4 all cues at the end of the user text | 89.88 (13) | 43 | vs S1: −0.09, +1 |

  - **No strong candidate** (the registered rule): every content effect is within ±0.1 PDMS and ±1 collision scene.
  - **Reproduction check:** P0 at full speed scores navdev 88.77 against 88.83 with the stored features, so the ~6% feature difference of the recomputation (another batch layout and kernel path) does not change the result.
  - **Reading:** as expected for an untrained pathway. H1 was fine-tuned on one fixed prompt and the path writer on its hidden states; neither has ever had a reason to use an instructor line. A zero-shot null does not show the cues are useless; it shows the default system cannot read them without training (CONTEXT_PLAN section 3: post-training with cue data). The cue vocabulary covers about two thirds of B0's 156 navtest collision scenes at 94% speed (car close ahead: 8.2% of those scenes collide; cutting in 3.5%; braking 2.2%; bikes and pedestrians 2.2%; no cue 0.9%).
- **Is the cue information worth teaching? (registered 2026-12-03 00:11, before its result; analysis only, no training and no rescoring):** a speed step that depends on the cue: scenes with a cue of a given set get speed f_in, the rest f_out (both from the 19 scored speeds of the single model, R32). Cue sets, fixed now: `lead` (any car-ahead cue), `stopped_close` (car ahead stopped, or close), `lead_vru` (car ahead or bike or pedestrian), `all` (any cue). Each chosen on one half of navtest's drives and measured on the other (R32's folds), against the fixed speed chosen the same way; objectives as in R32 (highest PDMS; fewest collision scenes with PDMS at least the unchanged model's). If it beats the fixed speed on held-out halves, the cue carries usable information, which supports post-training the 0.8B with cue data; a cue-conditioned speed step would also be a candidate system once a reasoner gives the cues.
  - **Result (00:12; `docs/navsim_eval/results/context_cue_rule_cv_2026-12-03.json`):** weak and inconsistent. Held-out halves, rule against the fixed speed chosen the same way (PDMS / collision scenes): `lead` (3,298 scenes flagged), collisions-first: 90.81 / 49 against 90.69 / 50, and 90.81 / 75 against 90.80 / 85; score-first: 91.39 / 55 against 91.61 / 61, and 90.86 / 94 against 90.73 / 101. `stopped_close`, `lead_vru` and `all` are flat (within ±0.2 and ±10 collision scenes, either sign). Slowing down more where the instructor would speak avoids few of the collisions: in these scenes the safe plan is a different one (for example, not pulling away at all behind a stopped car), which a proportional slow-down cannot express and only a trained model can. So this test neither supports nor rules out post-training with cue data.
- **Quantization benchmark (section 1; 2026-12-03 01:11; `docs/archive/QUANT_BENCH.md`):** 8-bit (int8, FP8) costs nothing on the NAVSIM test; 4-bit costs collisions (NF4: 174 against 156 at 94%) or off-road scenes (int4); bf16 is the fastest at batch 1 in eager mode (69.9 ms per plan, 14.3 plans/s on the 4090). To be repeated on the final system.

## 4. Post-training with hand-annotated cues (the researcher, 2026-12-03 ~11:00: "Go ahead. work autonomously. You can expand the dataset as you go")
### Iteration 1 (registered 2026-12-03 11:12, before its run)
- **Start:** the default system's weights (H1's 0.8B with its adapter merged, B0's writer `avg_3000_5000`). A new LoRA (rank 16, alpha 32, every language-model linear layer, vision frozen) on the 0.8B is trained together with the writer on the writer's own supervised loss on the logged path (imitation, no RL): `pilot_sft/heads/cue_sft.py`.
- **Data:** the 200 hand-cued training scenes of cues v0 (`docs/training_data/cues_v0/`), each shown with its line in the system text or, half the time, without it; they fill a quarter of each update's 32 scenes, the rest come from a fixed random pool of 20,000 ordinary v1-hard training scenes without cues (they keep the default driving). 1,000 updates, saves every 250.
- **Expectation, written before the run: weak.** The 200 cue scenes come from the 0.8B's own training set, which the default system has memorized (RL_PLAN section 2); a cue adds little to predicting a path it already knows. This iteration mainly tests the pipeline. Iteration 2 adds hand-cued scenes that neither the 0.8B nor the writer trained on (frames of v1-full outside v1-hard), where the cue carries information.
- **Measures:** (1) during training, the held-out probe: the writer's loss on the 100 annotated dev scenes without minus with their cue (paired noise), the dev cue gain; (2) on dev-v2 (`cue_sft_eval.py`), the same weights with and without the hand-written lines on the annotated dev scenes: PDMS, collision scenes and the change of the planned distance, overall, on the 35 collision scenes of the default system and by kind of cue; (3) no harm: the run without cues against the default system on navdev (PDMS) and navdev_all (collision scenes), at 100% and 90% speed.
- **Rule:** the cue pathway works if, at 90% speed, the annotated dev scenes have fewer collision scenes with their cue than without and their PDMS is not lower by more than 0.5, and the run without cues is within 0.3 PDMS (navdev) and 3 collision scenes (navdev_all) of the default system. Then its NAVSIM test without cues (no harm on the full test) is run; with cues, only the hand-annotated dev scenes can measure it until a reasoner gives cues for navtest.
- **Result, training probes (run 11:14-11:48, `cue_v0_it1`):** no use of the cue. The dev cue gain (held out) was -0.0001 to -0.0003 at every probe and -0.0001 at update 1,000; on the 200 training cue scenes the loss was 0.0032 with or without the line (dev: about 0.015), so the line had nothing left to explain. The dev loss without cues drifted from 0.0139 to 0.0147 (0.0168 at its highest, update 900). PDMS on dev-v2 (the registered rule): below.
- **Result, the registered rule (scored 11:58, `cue_v0_it1/eval_cue_1000/cue_sft_eval.json`): fails; no NAVSIM test.**
  - *The cue's effect* (same weights, with and without the line, 100 annotated dev scenes): at 90% speed +0.58 PDMS (-0.02 to +2.09) and 19 collision scenes with the line against 20 without; at full speed +0.58 (-0.01 to +1.39), 25 against 26. The planned distance at 4 s changes by 0.02 m on average: the line moves almost nothing, and the gain rests on about one scene. By kind, every group is within 0.1 PDMS except "car ahead stopped or queue" at 90% (+2.70, 2 collision scenes against 3).
  - *No harm without cues: fails.* The run without lines against the default system at 90%: navdev 86.44 against 89.92 PDMS (-3.48, -5.35 to -0.88); navdev_all -1.81 (-3.53 to -0.06) with 22 collision scenes against 35. At full speed: navdev -2.56, navdev_all -1.13, 37 collision scenes against 57.
  - *Why (checked after the result):* the post-trained 0.8B and writer plan shorter paths: 25.58 m at 4 s against the default's 27.54 m on navdev_all (-1.96 m; shorter by over 1 m in 1,380 of 1,990 scenes), about 7% slower, so fewer collisions and less progress (ego progress 80.6 against 83.6 at full speed); off-road scenes also rise (drivable-area compliance 94.8 against 95.7). Not a return to the pre-RL writer: the soup before RL plans 27.41 m. Candidate causes: drift of the new LoRA's features under imitation, and the cue scenes' share of stopping cases (a quarter of each update from a set where most scenes have a stopped or slow car ahead).
  - *Consequence:* the post-training recipe itself changes the default driving; any cue effect must be measured on top of a recipe that leaves the no-cue driving as it is.

### Iteration 2 (registered 2026-12-03 11:58, before its run)
- **One change from iteration 1: the training cue scenes.** v0's 200 (from the 0.8B's own training set) plus v0.1 and v0.2: 400 hand-cued training scenes the 0.8B never trained on (v1-full-thin scenes outside v1-hard's training scenes: new frames of the same drives, by scene id, corrected 2026-12-03 20:30; v0.2 from logs no earlier version used; `docs/training_data/cues_v0/README.md`), read with `cue_sft.py --extra-view` and comma-separated `--cues`. Everything else as iteration 1: the same start, LoRA, learning rates, 1,000 updates of 32 scenes of which a quarter are cue scenes (each shown with its line half the time), the same 20,000 ordinary v1-hard scenes, the same dev probe and evaluation (`cue_v0_it2`).
- **Why:** iteration 1 showed that on scenes the 0.8B has memorized the line cannot lower the loss (its training cue scenes: 0.0032 with or without the line, against about 0.015 on dev), so training gets no signal to read it. On scenes it has not seen, the image alone does not settle the path and the line can carry information.
- **Probe change:** the training-side probe now samples 32 of the 400 unseen cue scenes (in iteration 1 it sampled the memorized ones); the dev probe is unchanged.
- **Expectation, written before the run:** a small positive cue gain on the unseen training probe while training; on dev, still near zero, because 400 scenes seen about 13 times each are also partly memorized. If dev stays at or below zero, the next levers are many more cue scenes (the larger-model annotation the researcher plans) or making the line necessary in training (for example a degraded image on some cue scenes).
- **Measures and rule:** as iteration 1.
- **Result (run 11:58-12:43, `cue_v0_it2`; scored 12:43): fails the rule, as expected; no NAVSIM test.**
  - *Training probes:* no use of the line. Dev cue gain -0.0001 to -0.00025 at every probe (-0.00024 at update 1,000); on the unseen training scenes +0.00001 to +0.00009, while their loss without the line fell from 0.0067 to 0.0042: the 0.8B memorized them instead of reading the line.
  - *The cue's effect* (100 annotated dev scenes): at 90% speed +0.90 PDMS (-0.07 to +2.26) with 17 collision scenes with and without the line; at full speed +0.55 (-0.06 to +1.40), 23 against 24. The planned distance moves 0.03 m.
  - *Without cues against the default:* navdev 86.82 against 89.92 (-3.10, -4.21 to -1.02) at 90%; the same drift as iteration 1: paths 1.44 m shorter at 4 s (1.60 m at full speed), 21 collision scenes on navdev_all against 35.
  - *Reading:* adding 400 unseen cue scenes did not change the outcome; retraining the 0.8B and the writer does not teach them to read a line from a few hundred examples, and it changes the default driving. Iteration 3 freezes both.

### Iteration 3 (registered 2026-12-03 12:09, before its run; queued behind iteration 2)
- **The change: a recipe that cannot alter the default driving.** The whole default system stays frozen (the 0.8B with H1's adapter merged, B0's writer). A new cue branch (`pilot_sft/heads/cue_branch.py`) adds after each of the writer's 12 blocks a gated cross-attention from the path tokens to the instructor line's tokens, every gate starting at 0. The line enters as the frozen 0.8B's hidden states (layers 12, 18, 24) of the line's text alone; the scene's own input is unchanged (no line in the prompt). **A scene without a line skips the branch, so its path is the default system's path, bit for bit** (`tests/data/test_head_cue_branch.py`).
- **Why:** iterations 1 and 2 retrain the 0.8B and the writer, and iteration 1 showed that this alone slows the driving by about 7% without any line. Here the driving without a line cannot change, so any effect is the line's.
- **Training (`cue_branch_train.py`):** the branch alone (about 8.3 M parameters), on the hand-cued training scenes with their lines (cues v0 + v0.1 + v0.2, 600 scenes), the writer's flow-matching imitation loss on the logged paths. A quarter of the unseen scenes' logs are held out for validation; AdamW, learning rate 1e-4, weight decay 0.01, 1,500 updates of 32 scenes. Kept: the branch at its best validation cue gain (`branch_best.pt`; the start, which changes nothing, unless a probe beats it) and the final one (`branch_1500.pt`, reported). The dev-v2 annotations never steer training. A smoke run precedes it.
- **Measures:** (1) as before, the 100 annotated dev-v2 scenes with against without their line (`cue_sft_eval.py`), now on paths that differ only through the branch; (2) secondary, a test bed: the context study's simulated lines (log-based, t <= 0, cars and road users only, worded in the hand vocabulary) on all 1,990 dev-v2 scenes, with against without (`cue_branch_eval.py --score-sim`).
- **Expectation, written before the run:** a small effect at most. The branch learns from 600 scenes, 200 of which the default already drives like the logs; a positive validation cue gain would be the first sign that the line is read.
- **Rule:** the cue pathway works if, at 90% speed, the annotated dev scenes have fewer collision scenes with their line than without and their PDMS is not lower by more than 0.5 (as before). No harm holds by construction; `check.json` confirms that the live no-line paths equal the default's stored ones up to the numerical noise of a second prefill. **A strong candidate** also gains with the simulated lines on all of dev-v2 (fewer collision scenes, PDMS not lower); it then gets a NAVSIM test with the simulated lines on navtest (a test bed: those lines know the logged road users perfectly), against the default system.
- **Result (run 12:38-12:43, `cue_branch_it3`; scored 12:57; `eval_branch_best` and `eval_branch_1500`): the cue pathway works on the hand-cued dev scenes; not a strong candidate by the registered rule.**
  - *Training:* the validation cue gain (held-out unseen training scenes) rose to about +0.002 by update 150 and peaked at +0.0024 at update 500 (the writer's loss 0.0076 with the line against 0.0098 without, 20% lower); `branch_best` = update 500. It declined to +0.0012 by update 1,500 (overfitting). Dev was positive at most probes (+0.0003 to +0.0017).
  - *No harm, by construction, confirmed:* without lines the dev-v2 scores equal the default's (PDMS difference 0.00; collision scenes 57 = 57 at full speed). The live no-line paths differ from the stored ones by 4.5 cm on average (34 cm at most; a second prefill's numerical noise).
  - *Hand lines, 100 annotated dev scenes (the rule's first part), `branch_best` at 90% speed:* 18 collision scenes with the line against 35 without, PDMS 72.39 against 60.11 (+12.28, +2.28 to +23.64): **passes**. On the default's 35 collision scenes, 17 no longer collide (PDMS 37.36 against 0). On the other 65 the line costs about 1.2 PDMS. By kind: car ahead stopped or queue +18.4 (2 collision scenes against 7), crossing or turning +24.9 (2 against 7), pedestrian or bike +13.5 (4 against 8), slow or close car +1.2, nothing notable +6.7 (4 against 4). The line shortens the plan by 1.2-2.0 m at 4 s for stop, crossing and pedestrian lines and by 0.6 m for "nothing notable". `branch_1500`: +11.07 (19 against 35).
  - *Simulated lines, all 1,990 dev-v2 scenes (the strong-candidate test), at 90% speed:* `branch_best` -0.81 PDMS (-1.90 to +0.57), 34 collision scenes against 35, off-road scenes 87 against 71; `branch_1500` -0.51 (-1.87 to +0.98), 22 against 35, off-road 93 against 71. **PDMS lower: not a strong candidate** at the default's speed. At full speed both gain: `branch_best` +0.05 (37 against 58 collision scenes), `branch_1500` +0.37 (-1.65 to +2.85; 25 against 58), off-road again up (+18, +20).
  - *Reading:* the branch reads the line and slows where the line warns, which removes collisions; but it also adds off-road scenes, and on top of the 90% step the extra slowing costs progress. `branch_1500` with simulated lines at full speed (87.92 PDMS, 25 collision scenes) is level with the default at 90% (87.88, 35): targeted caution in place of the blanket step, a post-hoc observation that only a NAVSIM test can settle.
  - *Before any claim (next, registered below):* a shuffled-line control (is it the line's content, or any line?), the off-road scenes, and a NAVSIM test with simulated lines.

#### Iteration 3 follow-ups (registered 2026-12-03 13:00, before they run)
- **Shuffled-line control (is it the line's content?):** `branch_best` and `branch_1500` with every line given to another scene (one seeded permutation: hand lines among the 100 annotated dev scenes, simulated lines among all dev-v2 scenes); measured as above. The content matters if, at 90% speed, the real lines leave fewer collision scenes than the shuffled ones on both sets.
- **Speed-only variant (do the extra off-road scenes come from the branch's change of the path's shape?):** the no-line path's geometry, travelled at the with-line path's distance at each time but never ahead of the no-line path (`postprocess.retime`): the line can then only slow the default down along its own path. Measured as above on dev-v2 (hand and simulated lines), at 100% and 90% speed.
- **NAVSIM test (a test bed; partly post hoc, labelled so):** both branches with the simulated lines on all 12,146 navtest scenes, as produced and speed-only, each at 100% and 90% speed, against the same prefills' paths without lines and against the default system (B0 at 90%: 91.28 PDMS, 136 collision scenes). The full-speed comparison (the branch's targeted caution in place of the 90% step) was suggested by the dev result, so it is post hoc. A claim needs fewer collision scenes than the default at 90% and PDMS not lower, with paired intervals; the simulated lines know the logged road users at t <= 0 perfectly, so a result is about what such information is worth, not about a working reasoner.
- **Off-road scenes:** which scenes turn off-road with the line, by kind of line (a diagnosis, no rule).
- **Results on dev-v2 (scored 13:46; NAVSIM test pending, Anvil job 22543078):**
  - *Shuffled-line control: the content mostly does not matter.* Hand lines, 100 annotated scenes, 90% speed: `branch_best` 18 collision scenes with the real lines, 19 with shuffled ones (+12.28 against +12.74 PDMS); `branch_1500` 19 real, 17 shuffled. Simulated lines, all 1,990: `branch_best` 34 real against 33 shuffled; `branch_1500` 22 against 29 (at full speed 25 against 38). **By the registered criterion (fewer with the real lines on both sets) the content does not matter**; only `branch_1500` with simulated lines shows some. The hand-line gain is mostly a generic effect of a line being present: the branch slows down for any line, "nothing notable" included (0.7 m shorter at 4 s). Why: the default plans about 2.6 m farther at 4 s than the human drivers on average (cues v0.3's candidates), so imitating the logged paths whenever a line is present means slowing.
  - *Speed-only variant: no off-road cost, most of the collision gain kept.* Simulated lines, all 1,990, at 90%: `branch_best` PDMS 88.01 against 87.83 without lines (+0.17, -0.71 to +1.42), 20 collision scenes against 35, off-road 70 against 71; `branch_1500` 88.19 (+0.35, -0.54 to +1.49), 18 against 35, off-road 71 = 71. At full speed: 88.85 and 88.83 PDMS with 23 and 21 collision scenes (the default at 90%: 87.83 live, 35). Hand lines: about the same as the produced paths (+11.3 to +12.5 PDMS, 20-24 of the 35 default collision scenes still colliding).
  - *Off-road diagnosis:* with the produced paths, 26-35 scenes turn off-road with the simulated line (9-15 turn back), about half of them with the line "nothing notable"; nearly all of them got a shorter path (0.2-5.6 m). The branch reshapes the path, not only its speed, and does so for lines that say nothing.
  - *Diagnostic (scored 14:03): the speed-only gain is not the line's content.* Simulated lines, all 1,990, speed-only, real against shuffled: `branch_best` at 90% 88.01 / 20 collision scenes against 88.09 / 19; at full speed 88.85 / 23 against 88.83 / 23. `branch_1500` at 90% 88.19 / 18 against 88.08 / 21; at full speed 88.83 / 21 against 88.73 / 27 (a small content effect, 3-6 collision scenes).
  - *But it beats blanket slowing.* The default system alone on navdev_all: 100% 87.63 PDMS / 57 collision scenes, 90% 87.88 / 35, 85% 87.27 / 28, 80% 86.82 / 24. The branch in speed-only form at 90% has 18-20 collision scenes, fewer than the default slowed to 80%, at 1.2-1.4 PDMS more.
  - *Reading:* the line works mainly as a switch; what helps is a learned, scene-dependent slow-down toward how the human drivers drove (learned from 502 scenes), with the scene, not the line, deciding where to slow. If the NAVSIM test agrees, such a slow-down needs no reasoner at all (a constant line, or none), and could be learned from many more unannotated scenes; the instructor's content would then have to add something beyond it to earn its place.

#### Iteration 3 diagnostic 2: no reasoner (registered 2026-12-03 14:05, before it runs)
- Both branches with one constant line for every dev-v2 scene, "Instructor: nothing notable." and "Instructor: car ahead stopped." (the most common warning), as produced and speed-only, at 100% and 90% speed, against the same prefills without lines (`cue_branch_eval.py --constant-line`). The question: does the branch work as a scene-dependent speed governor without any per-scene line? No rule; it decides whether the next iteration trains such a governor without lines, on many unannotated scenes, and whether a constant-line version gets a NAVSIM test.
- **Result (scored 14:32): a constant line works as well as the real simulated lines.** Speed-only, all 1,990 dev-v2 scenes: `branch_best` with "car ahead stopped" for every scene 88.13 PDMS / 19 collision scenes at 90% and 88.93 / 23 at full speed (+1.37 over the same prefills without lines, +0.03 to +3.40); with "nothing notable" 88.04 / 19 and 88.79 / 24; `branch_1500` with "car ahead stopped" 88.13 / 16 and 88.74 / 20 (the real simulated lines: 88.01-88.19 / 18-20 at 90%). The default alone: 87.88 / 35 at 90%. The branch with a fixed line is a learned speed governor that needs no reasoner and no privileged information.

#### The NAVSIM test, on the desktop, with the constant-line governor added (registered 2026-12-03 14:35, before it runs)
- **Where:** the desktop's navtest metric cache scores exactly as Anvil's (docs/reports/09_operations_and_handoff.md: H1 0.856069 on both); Anvil's queue today estimates a start of the 12 simulated-line sets tomorrow 03:05 (shared; debug later), so they are scored on the desktop now, and the default system is re-scored there as a check (B0 at 90%: Anvil 91.28 PDMS, 136 collision scenes). The Anvil copy on shared stays queued as a confirmation.
- **Added, deployable (no privileged information), chosen after the dev results (post hoc, labelled so):** the speed-only governor with one constant line: `branch_best` with "car ahead stopped" and with "nothing notable", `branch_1500` with "car ahead stopped", each at 100% and 90% speed (`cue_branch_navtest.py --constant-line`).
- **Claim (as registered for the simulated lines):** fewer collision scenes than the default at 90% and PDMS not lower, with the paired drive intervals; a gain within the interval is reported as a tie.
- **Result, the simulated-line sets (scored on the desktop 14:36-15:25, `cue_branch_it3/navtest_desk_phase1.json`): no claim; the dev result does not carry over.**
  - *Check:* the default re-scored on the desktop gives Anvil's numbers exactly (B0 at 90%: 91.28 PDMS, 136 collision scenes); the live no-line paths 91.30 / 134 (+0.02, -0.03 to +0.07).
  - *As produced, at 90%:* `branch_best` 88.12 PDMS (-3.16, -3.83 to -2.55 against the default) with 194 collision scenes (+58) and 333 off-road scenes (default 174); `branch_1500` 88.99 (-2.29), 169 (+33). The branch's change of the path's shape is harmful on navtest, collisions included.
  - *Speed-only, at 90%:* `branch_best` 90.26 (-1.02, -1.26 to -0.78), 111 collision scenes (-25, -0.21 pp, -0.34 to -0.09); `branch_1500` 90.47 (-0.81, -1.01 to -0.62), 122 (-14). At full speed: 90.69 / 175 and 90.74 / 180. Fewer collisions, paid for with progress (85.5 -> 82.4).
  - *Against dev:* dev-v2 (1,990 scenes, 35 collision scenes at 90%) showed +0.17 to +0.35 PDMS with 18-20 collision scenes for the speed-only form; navtest shows -0.8 to -1.0 PDMS for 14-25 fewer collision scenes of 136. The dev screen misled for this intervention; the fixed 90% step stays the default.
- **Result, the constant-line governor and blanket slowing (desktop, 15:26-15:55; `navtest_desk.json`, `navtest_blanket.json`, `navtest_frontier_pairs.json`): no claim; the governor is a point on the blanket-slowing frontier.**
  - *The default alone (B0) on navtest:* 100% 90.98 PDMS / 220 collision scenes; 94% 91.43 / 156; 90% 91.28 / 136; 85% 90.93 / 118; 80% 90.26 / 104.
  - *The governor at 90%:* `branch_1500` + "car ahead stopped" 90.45 / 98 (against the default at 90%: -0.83, -1.05 to -0.60; -38 collision scenes); `branch_best` + "car ahead stopped" 90.43 / 109; + "nothing notable" 90.21 / 110. At full speed: 90.89 / 152 at best. None meets the claim (PDMS lower than the default at 90% in every case).
  - *At a matched collision count:* `branch_1500` + "car ahead stopped" at 90% against the default at 80%: +0.19 PDMS (-0.04 to +0.40), 6 fewer collision scenes (-0.05 pp, -0.18 to +0.07): **a tie**. Against the default at 85%: -0.48 PDMS (-0.66 to -0.31) with 20 fewer collision scenes (-0.16 pp, -0.31 to -0.05). The branch's learned slow-down buys collisions at the same price as slowing everything down.
- **Iteration 3, conclusion.** A frozen-system cue branch learns to read a line, but on this data (600 hand-cued scenes) it reads it as "slow down", not by its content (the shuffled and constant-line controls); its slow-down looked targeted on dev-v2 but on the full navtest it is no better than the blanket speed step at a matched collision count. The default system stays as it is (90% step). The hand-cue question, whether a reasoner's lines can help the 0.8B avoid collisions, has no positive answer at this scale; a fair second attempt needs lines that carry information the scene features do not (or many more annotated scenes) and a training target that rewards following their content, not just slowing (the logged paths are slower than the default's on average, 2.6 m at 4 s).
- **Confirmed on Anvil (job 22545541, shared, 19:35-19:44; `docs/navsim_eval/results/context_it3_anvil_confirm_2026-12-03.json`):** NAVSIM's own scorer on Anvil gives the desktop's numbers exactly for the five sets this conclusion rests on (12,146 scenes each, none invalid): the governor (`branch_1500` + "car ahead stopped", speed-only, 90%) 90.45 PDMS / 98 collision scenes; `branch_best` with the simulated lines, speed-only, 90.26 / 111, as produced 88.12 / 194; the default at 85% 90.93 / 118 and at 80% 90.26 / 104. Against the default at 80% the governor is +0.19 PDMS (-0.04 to +0.40) with -0.05 pp collision scenes (-0.18 to +0.07): a tie; against the default system (90%) -0.83 (-1.05 to -0.60) with -0.31 pp (-0.50 to -0.16). The conclusion stands.

## 5. Advice integration (the researcher, 2026-12-03 ~20:08: "Autonomously go through and work on narration and advice integration")
### Iteration 4: a line on every training scene, its content against a fixed line (registered 2026-12-03 20:19, before its runs)
- **Question:** does a line that carries what one frame cannot show (whether the car ahead is stopped or braking, measured over the last 0.5 s; cars cutting in; bikes and pedestrians) help the default system once the mere presence of a line carries no signal?
- **Why this design:** iteration 3's branch learned "a line is present, slow down": shuffled lines and one constant line did as well as the right ones, because only the 600 annotated scenes had lines and the logged paths are slower than the default's (2.6 m at 4 s). Here every training scene has a line, and a second branch trained identically on one fixed line takes up the generic slowing, so the difference between the two is the content.
- **Lines:** the context study's simulated lines (`cues.py`, set "all", t <= 0, worded by `cue_branch_eval.SIM_WORDS`), computed from the recordings by `cue_gen.py`. They are automatic and log-based, so this is a test bed for what such information is worth, not training data for the product (the researcher, 2026-12-03 ~10:30: no automated annotation for the product's data yet; the hand-annotated cues stay the product's line data).
- **Scenes:** 24,000 training scenes outside the 0.8B's training view: v1-full-thin-p12 training scenes not in v1-hard-p12's training view (by scene id; new frames of drives the 0.8B has seen), without the hand-cued scenes of cues v0-v0.3, at most 40 per log, seed 4 (`cue_it4_pool.py`); 10% of their logs held out for validation. Each scene's features from one prefill (`cache_features.py`, layers 12/18/24 as the default system stores them) into a new cache split.
- **Training (`cue_branch_it4.py`):** the frozen default system (H1's 0.8B, B0's writer `avg_3000_5000`) with iteration 3's branch (`cue_branch.py`: every writer block, the line's hidden states from layers 12/18/24 of the frozen 0.8B on the line text alone); the writer's flow-matching imitation loss on the logged path; AdamW, learning rate 1e-4, weight decay 0.01; 2,000 updates of 64 scenes, the same seed and scene order for both branches: **R** reads each scene's own simulated line, **F** reads the fixed line "Instructor: nothing notable." on every scene. Saves every 250 updates; each branch keeps its save with the lowest validation loss (its own kind of line).
- **Probes, every 250 updates:** validation loss of R with the right lines and with shuffled lines (one seeded permutation among the validation scenes), and F's; the content gain is R shuffled minus R right (above 0: R reads the content).
- **Evaluation, the NAVSIM test (scored on the desktop; the sets a decision rests on re-scored on Anvil):** navtest's simulated lines (`context_1202/cues_navtest.json`) from the navtest feature cache (no second prefill, so a scene without a branch is the default's stored path exactly); R with its lines and F with its fixed line, as produced and speed-only (`postprocess.retime` on the default's path), at 100% and with the 94% step; against the default's speed curve on Anvil (`docs/navsim_eval/results/default_speed_curve_anvil_2026-12-03.json`).
- **Rule:**
  1. *The content helps* if R speed-only at 94% has fewer collision scenes than F speed-only at 94% (paired by scene, the interval of the collision-share difference below 0) and its PDMS is not lower by more than 0.1.
  2. *A strong candidate* beats plain slowing: R speed-only (100% or 94%, whichever is closer to the default's 156 collision scenes) against the default at the speed whose collision count on Anvil's curve is nearest to R's: PDMS higher with a paired interval above 0, or PDMS within 0.1 with fewer collision scenes (interval below 0). Its sets then go to Anvil, and producing such lines without the recordings (a reasoner) becomes the open question.
  3. Otherwise the line pathway does not carry this information usefully at this scale; the next lever is the information as an input (a past camera frame, RL_PLAN D2), reported and not started without the researcher.
- **Expectation, written before the runs:** a small content effect at most and no gain over plain slowing: the cue-conditioned speed test (Results above) found that slowing more where these lines speak avoids few collisions, so the lines may add little to the frame and the 4 past poses.
- **Diagnostic while iteration 4 trains (analysis only, post hoc; 20:38; `pilot_sft/heads/cue_info_check.py`, `docs/navsim_eval/results/context_line_info_check_dev_2026-12-03.json`): does a line's content say where the default out-runs the human?** On dev-v2's 1,990 scenes, the default's planned distance at 4 s minus the human's, by the simulated line's car-ahead content: "nothing notable" +3.42 m (1,096 scenes; 33% over 5 m); other lines (side, cut-in, bike, pedestrian) +2.31 m (640); car ahead stopped +1.82 m (185; median +0.96 m); braking +1.14 m (40); slower -0.02 m (19); close -0.49 m (10). The default already plans most like the human where a car ahead is stopped, braking or slower (it reacts to that car: NARRATION_PLAN N1), and out-runs the human most on the open road, where the line says nothing; the human's extra caution there comes from things the lines do not mention (cues v0.3: mostly traffic controls). So imitation with these lines can teach a general slow-down but has little content to learn, which matches R's training probes so far (content gain about 0 at update 1,250).
- **Diagnostic 2 (analysis only; `pilot_sft/heads/cues_oov.py`, `docs/navsim_eval/results/context_oov_info_check_dev_2026-12-03.json`): out-of-view cues.** Road users the front camera cannot see at t = 0 that head for our lane within 4 s (what a reasoner seeing every camera could add): 45 of dev-v2's 1,990 scenes (2.3%), but 5 of the default's 40 collision scenes at 94% (11.1% of those scenes collide against 1.8% of the rest). The human drives about as far as the default in them on average (cars +2.87 m against +2.81 m elsewhere), so imitation would learn little from them; their value is for collisions only and they are rare.

- **Result (training on the desktop; NAVSIM test on Anvil, job 22548858, read 21:04; `docs/navsim_eval/results/context_it4_lines_everywhere_2026-12-03.json`): rule part 3, the line pathway does not carry the information.**
  - *Training:* on the 2,048 held-out probe scenes, R with the right lines 0.007692, with shuffled lines 0.007700, R's fixed line 0.007721; F's fixed line 0.007655 at its best save; no line (the default) 0.010496. Both branches cut the writer's loss by about a quarter with a generic adjustment toward the human driver, and the content adds nothing (content gain 0.000008 at the end).
  - *As produced (the path the branch writes):* far worse than the default on the NAVSIM test: R at 94% 80.40 PDMS with 631 collision scenes, F 80.23 with 651 (off-road 557 and 550 against 193). On these new frames of known drives, imitation pulls the RL-tuned writer a long way from what scores.
  - *Speed-only (the registered form):* R at 94% 88.16 with 167 collision scenes, F 88.27 with 161 (the default 91.43 with 156): rule 1 fails (R against F: +6 collision scenes, +0.05 pp, +0.01 to +0.09; -0.11 PDMS, -0.17 to -0.05), and neither is near the speed curve (EP 78.6 against 86.7: a large generic slow-down that removes no collisions).
  - *No-line check:* the paths without a line from the cached features differ from the default's stored ones by 2.6 cm on average (16 cm at most), numerical; the registration said "exactly", which was wrong.
  - *Reading:* with the presence signal removed, a learned branch still does not use the line's content, consistent with the diagnostic above (the default already reacts to the car ahead; the human's extra caution comes from things the lines do not name). The same information applied as a rule after the network (iteration 5) is what works.

### Iteration 5: advice as a constraint, the car ahead's state from the recordings caps the plan's speed (registered 2026-12-03 20:41, before its runs)
- **Why:** iterations 1-4 gave the information to a learned branch as a line, and imitation learned a general slow-down without the content. NARRATION_PLAN N1 found that in about 16 of the default's 40 dev-v2 collisions at 94% the object hit is the car ahead, which the driver sees but closes on too fast (it reacts too little or follows it). This tests how many collisions perfect knowledge of the car ahead removes when it is applied as a rule, without training.
- **The guard (`pilot_sft/heads/lead_guard.py`, post-processing like the speed step):** the lead is the nearest vehicle whose centre at t = 0 lies within 1.8 m of the plan's path and ahead along it; its position along our path is predicted from t <= 0 only (`cues.agents_from_tracks`: current speed, and its deceleration if braking, until it stops). At each waypoint time the plan's distance along its own path is capped at the lead's predicted position minus half its length, 4.0 m (our rear axle to front bumper) and a gap of 2.0 m plus tau times the lead's speed; the capped distances never decrease and never exceed the original plan's, and the path keeps its geometry (`postprocess`-style retiming). tau = 0.5 s and 1.0 s.
- **Applied to:** the default system's NAVSIM-test paths at 100% and with the 94% step; lead states for navtest from the recordings (`lead_states.py`, t <= 0).
- **Rule:** a strong candidate if, against the default at 94%, it has fewer collision scenes (paired interval below 0) with PDMS not lower by more than 0.1; or, at a collision count matched on the default's speed curve (Anvil), a higher PDMS (paired interval above 0). Then its sets go to Anvil, and getting the lead's state without the recordings (two frames, RL_PLAN D2, or a perception module) becomes the question.
- **Expectation, written before the runs:** fewer collision scenes than any speed step at the same PDMS, because it slows only where a car ahead is close; the open question is how much progress it costs in queues where the human closes the gap.
- **Result (Anvil NAVSIM test, job 22548842, scored 20:44-20:51, read 20:52; `docs/navsim_eval/results/context_it5_lead_guard_2026-12-03.json`): a strong candidate by both parts of the rule.**
  - *The guard at the default's 94% step, tau = 0.5 s: 91.71 PDMS with 121 collision scenes (1.00%)*, against the default system's 91.43 and 156: +0.28 PDMS (+0.11 to +0.48) and -0.29 pp collision scenes (-0.48 to -0.12), 35 fewer. tau = 1.0 s: 91.64 and 124 (+0.21, +0.03 to +0.42; -0.26 pp, -0.46 to -0.09).
  - *At a matched collision count* the default needs 85% speed (118 collision scenes, 90.93 PDMS): the guard scores +0.78 (+0.50 to +1.06) with the same collisions (+0.02 pp, -0.18 to +0.21). Against 90% (136): +0.43 (+0.22 to +0.65), -0.12 pp (-0.32 to +0.05).
  - *Without the speed step* (100%) the guard gives 91.58 and 156: the 94% step's collision count with more progress (87.93 against 86.74).
  - *Honest estimate (2-fold over drives, choosing among the default's six speeds and the four guard sets):* the collisions-first choice picks the guard at 94% (tau 0.5) on both halves; on the held-out halves it scores 91.93 against 91.77 with 51 against 60 collision scenes, and 91.46 against 91.05 with 70 against 96.
  - *How (dev-v2, analysis next to the test):* it caps the plan in 132 of dev-v2's 2,000 scenes, removes 13 of the default's 40 collision scenes at 94% and adds none (PDMS 88.95 against 88.07); 11 of the 13 are collisions with the car ahead, where N1 found the driver reacting too little (9) or following it (2).
  - *What it means:* the car ahead's state carries real value for collisions when it is applied as a rule after the network, where as a line for a learned branch (iterations 3-4) it was ignored. The guard uses the recordings for the lead's position and its speed over the last 0.5-1 s (perfect two-frame perception), so it is a test bed, not yet a deployable system. The open question is getting that state without the recordings: a past frame for the 0.8B (RL_PLAN D2), a perception step, or the slow loop's reasoner reporting the car ahead's state, with the fast loop applying it as this guard.

### Iteration 6: how good must the knowledge of the car ahead be? (registered 2026-12-03 20:53, before its runs)
- **Why:** iteration 5's guard knew the car ahead perfectly from the recordings (its position, its speed over the last 0.5 s and its braking over 1 s). Any source without the recordings will know less. This measures what each part of that knowledge is worth, so the deployable source can be chosen for what the guard needs.
- **Variants** of the guard at the default's 94% step, tau = 0.5 s (iteration 5's better setting, chosen after its results: labelled post hoc), on the NAVSIM test (Anvil): (a) *position only*, every vehicle assumed stopped (what one camera frame gives); (b) *speed without braking*, constant speed from two frames; (c) *noisy*, iteration 5's knowledge with Gaussian noise of 1 m on the position along the road and 1 m/s on the speed, seeded by the scene (`lead_guard.degrade`).
- **Measures, no rule (descriptive):** PDMS and collision scenes against the default at 94% and against iteration 5's guard, paired by scene.
- **Result (Anvil NAVSIM test, job 22548933, read 21:00; `docs/navsim_eval/results/context_it6_guard_knowledge_2026-12-03.json`):** the guard needs the car ahead's speed, and its braking, measured well.

  | Knowledge of the car ahead (94%, tau 0.5) | PDMS | Collision scenes | Against the default (91.43 / 156) | Against iteration 5's guard |
  |---|---|---|---|---|
  | Perfect: position, speed, braking (iteration 5) | 91.71 | 121 | +0.28 (+0.11 to +0.48), -35 | - |
  | Speed without the braking term | 91.56 | 138 | +0.13 (-0.01 to +0.30), -18 | -0.15 (-0.25 to -0.06), +17 |
  | Perfect plus noise (1 m, 1 m/s) | 91.34 | 139 | -0.09 (-0.27 to +0.09), -17 | -0.37 (-0.50 to -0.25), +18 |
  | Position only (every car assumed stopped) | 87.59 | 231 | -3.84 (-5.24 to -2.66), +75 | -4.12, +110 |

  Position alone is harmful: the guard brakes behind every moving car (it caps 3,035 plans instead of 802), losing progress (EP 79.3 against 86.7) and adding collisions. Speed from two frames keeps about half of the collision gain; knowing that the car ahead is braking (about 1 s of history) doubles it; 1 m and 1 m/s of error cost most of the score gain and half of the collision gain. So the deployable source must track the car ahead over about a second, accurately: a single camera frame, or a probe of the 0.8B's one-frame features, will not do.

### Iteration 7: every road user in our path, not only the car ahead (registered 2026-12-03 20:55, before its runs)
- **Why:** the car-ahead guard removed mostly collisions with the car ahead. The rest involve road users that cut in or cross, and objects outside the front camera (NARRATION_PLAN N1). A guard that knows every road user's position and velocity at t <= 0 (perfect perception from the recordings, including what the front camera cannot see) and predicts them at constant velocity bounds what a perception-based safety rule could do; it is also what a slow loop seeing every camera could tell the fast loop.
- **The corridor guard (`lead_guard.corridor_guard`, post-processing):** at each waypoint time, every road user (vehicle, bicycle, pedestrian; not those behind us in our own lane) predicted at constant velocity, from its last 0.5 s, to be within 1.8 m plus half its width of our path and ahead of us caps our distance along the path at its position minus half its length, 4.0 m, and 2 m plus tau times its speed along our path. Crossing traffic is yielded to until it has passed. The capped distances never decrease or exceed the plan's own; the path keeps its geometry.
- **Applied:** the default at 94%, tau = 0.5 s; the NAVSIM test on Anvil, with dev-v2 beside it as a screen (not a gate).
- **Rule:** the extra knowledge is worth having if, against iteration 5's guard (the car ahead only), it has fewer collision scenes (paired interval below 0) with PDMS not lower by more than 0.1; against the default, iteration 5's rule.
- **Expectation, written before the runs:** fewer collisions than the car-ahead guard, but constant-velocity predictions brake for crossing road users that would have cleared in time, which costs progress; the net could go either way.
- **Result (Anvil NAVSIM test, job 22548944, read 21:05; `docs/navsim_eval/results/context_it7_corridor_guard_2026-12-03.json`): the extra knowledge is not worth having in this form.** The corridor guard caps 2,107 plans (the car-ahead guard 802) and scores 90.42 PDMS with 112 collision scenes: against the car-ahead guard -1.29 PDMS (-1.75 to -0.83) for 9 fewer collision scenes (-0.07 pp, -0.33 to +0.15, within noise); against the default at 94% -1.01 (-1.46 to -0.53) with 44 fewer; at a matched collision count (the default at 80%, 104) +0.16 (-0.41 to +0.75), a tie with plain slowing. Constant-velocity predictions brake for crossing and cutting-in road users that would have cleared in time (progress 85.2 against 86.7). The car-ahead guard (iteration 5) stays the best use of this knowledge.

### Iteration 8: the accuracy a tracker must reach for the guard (registered 2026-12-03 21:28, before its runs)
- **Why:** iteration 6 showed that 1 m and 1 m/s of independent error cancel the guard's score gain. A tracker gets speed and braking by differencing positions, so their errors follow from its position error: over frames 0.5 s apart, speed about 2.8 times it and braking about 9.8 times (`lead_guard.tracker_noise`). This maps the guard's gain against a tracker's position error, the specification a deployable source must meet.
- **Variants** of the guard at 94%, tau = 0.5 s, on the NAVSIM test (Anvil): position error 0.1, 0.25 and 0.5 m with the derived speed and braking errors, each with the braking term (iteration 5's guard) and without it (constant speed; braking from noisy positions may not help): 6 sets.
- **Measures, no rule (descriptive):** PDMS and collision scenes against the default at 94% and against iteration 5's guard, paired by scene.
- **Result (Anvil NAVSIM test, job 22549295, read 21:41; `docs/navsim_eval/results/context_it8_tracker_accuracy_2026-12-03.json`): the guard needs speed to about 0.3 m/s and braking to about 1 m/s^2.**

  | Tracker position error (speed / braking error) | With the braking term | Without it (constant speed) |
  |---|---|---|
  | 0, iteration 5 | 91.71 PDMS, 121 collision scenes | 91.56, 138 |
  | 0.1 m (0.28 m/s / 0.98 m/s^2) | 91.52, 127 (+0.10, -0.08 to +0.29; -29) | 91.49, 140 |
  | 0.25 m (0.71 m/s / 2.45 m/s^2) | 91.03, 149 (-0.39, -0.69 to -0.14) | 91.33, 146 |
  | 0.5 m (1.41 m/s / 4.90 m/s^2) | 90.55, 162 (-0.88) | 91.18, 147 |

  (Differences against the default at 94%, 91.43 and 156.) At 0.1 m the guard keeps most of its collision gain (127) but a third of its score gain; from 0.25 m on, braking estimates from noisy positions trigger false braking and cost more than they save, and only the speed-only form still removes about ten collisions. So the deployable source must deliver filtered tracking of the car ahead, lidar- or radar-grade (speed to about 0.3 m/s, braking to about 1 m/s^2), not single-frame camera estimates.

### Proposed next (written 2026-12-03 21:29; NOT started: needs the researcher's go, because it trains on new labels from the logs)
**Does the driver already know the car ahead's state?** A small probe on H1's stored features (layers 12/18/24 from the image on, and the ego vector with the 4 past poses) predicts whether there is a car ahead in our lane and its distance, speed and braking, trained on those values from the recordings at t <= 0 (`cue_gen`-style tracks) on the v1-hard training rows plus iteration 4's pool, checked on dev-v2 (errors against iteration 8's tracker specification), then the guard fed by the probe's estimates on the NAVSIM test (Anvil) against the default and the recordings-fed guard. About half a day; no change to the driver. Expected: distance well, speed partly (one frame shows brake lights and queues, not motion), braking poorly; if so, the case for past camera frames (RL_PLAN D2) or a tracker is made with numbers.

### Iteration 9: does the driver already know the car ahead's state? (registered 2026-12-04 08:46, before its runs; the researcher's "continue" at 08:46 after the proposal above is taken as the go)
- **Probe (`pilot_sft/heads/lead_probe.py`):** a small network on H1's stored features (layers 12/18/24 from the image on, attention-pooled; plus the ego vector with the 4 past poses) predicts whether a car is ahead in our lane (the cue rule: nearest vehicle 0-40 m ahead, within 1.8 m) and its distance, speed and acceleration. Labels from the recordings at t <= 0 (`cue_gen` facts, already computed). Trained on iteration 4's pool (new frames of known drives; 2,265 held-out scenes from held-out logs for choosing the save), checked on dev-v2 (navdev_all), never trained on navtest.
- **Accuracy on dev-v2** against iteration 8's specification (speed to about 0.3 m/s, braking to about 1 m/s^2): detection accuracy, distance, speed and acceleration errors where a car is ahead.
- **The guard fed by the probe, NAVSIM test (Anvil), 94%, tau 0.5:** (a) *control*: the same corridor lead from the recordings (so the probe's errors are separated from the corridor definition); (b) the probe's lead (distance, speed, acceleration) when it says a car is ahead; (c) the probe's lead without the braking term.
- **Rule:** (b) or (c) is a deployable candidate if, against the default at 94%, it has fewer collision scenes (paired interval below 0) with PDMS not lower by more than 0.1: it uses only the driver's own inputs. Otherwise the numbers say what a past frame or a tracker must add.
- **Expectation:** detection and distance good; speed partly (one frame plus our own motion: a car we follow tends to move at our speed); braking poor. So (c) at best, a small collision gain.
- **Result (probe on the desktop 08:48-08:54; NAVSIM test on Anvil, job 22554386; read 09:01; `docs/navsim_eval/results/context_it9_lead_probe_2026-12-04.json`): not a deployable candidate; the driver's features do not carry the car ahead's motion.**
  - *Accuracy* (dev-v2 / navtest): a car ahead detected with 95.4% / 94.5% accuracy; distance error 1.62 / 1.89 m; speed error 1.14 / 1.80 m/s, little better than taking our own speed (1.37 / 2.51 m/s); acceleration error 0.50 / 0.58 m/s^2, no better than assuming none (0.55 / 0.66). Iteration 8's specification is about 0.3 m/s and 1 m/s^2. (The held-out loss was lowest early and rose with more updates; the kept save is the best one.)
  - *The guard fed by the probe:* 91.41 PDMS with 156 collision scenes, the default's own count (-0.01, -0.06 to +0.04); without the braking term 91.42 and 156. It caps 391 plans and removes no collision. *Control,* the recordings' lead in the same straight corridor: 91.59 with 132 (+0.16, +0.05 to +0.30; -24); the path-based lead of iteration 5 does better still (121), because the corridor misses leads on curved paths.
  - *Reading:* one camera frame and our own motion tell where the car ahead is, not how it moves. The guard's gain needs that motion, measured to about 0.3 m/s: past camera frames for the 0.8B (RL_PLAN D2) or a tracker, the researcher's call.

### Iteration 10: the car ahead's motion from the driver's own previous steps (registered 2026-12-04 09:08, before its runs; the researcher's go for past frames, RL_PLAN D2, ~09:05: "Yes. I approve. Go, autonosmously. We are at a stage where you have freedom")
- **Why this first:** iteration 9 showed one frame does not show motion. At 2 Hz the frames 0.5 s and 1.0 s ago were already run through the 0.8B on the two previous steps, so their features cost nothing extra at run time. A temporal probe on the current and the two previous steps' features, with our own motion, may meet iteration 8's specification without retraining the driver; if it does not, the full D2 retrain (past frames as input to the 0.8B) follows.
- **Data:** iteration 4's pool scenes with their frames 0.5 s and 1.0 s earlier taken from the v1-full view (the prompt and image the driver had at that moment); every navtest scene with its two earlier frames exported from the test logs as NAVSIM agent inputs (`export_mvlad_inputs.build_records`, history padded as navtest's inputs are). Features from H1, layer 18 only for every frame (disk), via `cache_features.py`.
- **Probe (`lead_probe.py`, temporal mode):** each frame's layer-18 tokens attention-pooled by shared queries with a frame embedding, concatenated with the ego vector; the same labels and training as iteration 9 (the save with the lowest held-out loss on held-out pool logs). A single-frame probe on the same layer-18 features is trained beside it as the control.
- **Measures and rule:** speed and braking errors on navtest against iteration 8's specification (descriptive); the guard fed by the temporal probe on the NAVSIM test (Anvil, 94%, tau 0.5), against the default and the single-frame control. A deployable candidate if it has fewer collision scenes than the default (paired interval below 0) with PDMS not lower by more than 0.1.

- **Result (2026-12-04 09:59; Anvil jobs 22554512 and 22554736, desktop job 630; record `docs/navsim_eval/results/context_it10_temporal_probe_2026-12-04.json`): not a candidate.**
  - **Data:** of the 24,000 pool scenes, 23,737 have both earlier frames; so do 12,088 of the 12,146 navtest scenes. The single-frame control is trained on the same rows; both probes are best at update 500.
  - **Accuracy:**

    | Probe | Held-out pool logs: speed / braking error | Navtest: distance / speed / braking error | Signed bias: distance / speed |
    |---|---|---|---|
    | Temporal (3 frames) | 0.77 m/s / 0.40 m/s^2 | 1.52 m / 1.51 m/s / 0.59 m/s^2 | -0.09 m / +0.71 m/s |
    | Single frame (layer 18) | 0.76 m/s / 0.42 m/s^2 | 1.88 m / 1.77 m/s / 0.58 m/s^2 | +0.75 m / +1.32 m/s |

    Reference points on navtest: assuming the car ahead moves at our speed gives a 2.48 m/s speed error, assuming it does not brake gives 0.66 m/s^2, and iteration 8's specification is about 0.3 m/s and 1 m/s^2.
  - **NAVSIM test (guard at 94%, tau 0.5):**

    | Guard fed by | PDMS | Collision scenes | Plans capped |
    |---|---|---|---|
    | Temporal probe | 90.27 (-1.16, -1.55 to -0.80) | 205 (+0.40 pp, +0.22 to +0.62) | 760 |
    | Temporal probe, constant speed | 90.27 | 205 | 749 |
    | Single-frame probe | 91.37 (-0.06, -0.12 to 0.00) | 156 | 464 |
    | Default | 91.43 | 156 | |

  - **Reading:**
    - The single-frame probes place the car ahead too far and too fast, so the guard rarely acts on them and nothing changes.
    - The temporal probe is nearly unbiased but noisy: it caps twice as many plans, and its false caps add 49 collision scenes.
    - The earlier frames' features do carry some motion: the navtest speed error falls from 1.77 to 1.51 m/s and the distance error from 1.88 to 1.52 m. But that is five times the error the guard tolerates.
    - Camera features of a frozen 0.8B are not the source. Next: a geometric tracker on the lidar NAVSIM provides (iteration 11), before the full D2 retrain.

### Iteration 11: the car ahead's motion from the lidar a NAVSIM agent receives (registered 2026-12-04 09:53, before any lidar is downloaded or looked at; under the researcher's 09:05 grant: "We are at a stage where you have freedom")
- **What it changes:** the system would read lidar as well as the front camera, for the guard only. NAVSIM agents receive the merged lidar point cloud of the current frame and the three earlier ones (-1.5 to 0 s) with the ego poses; nothing here has used it. **The researcher may veto lidar as an input;** the test runs meanwhile because it is CPU only and changes nothing else.
- **Why:** iterations 9 and 10: the driver's camera features give the car ahead's distance to 1.5-1.9 m and its speed to 1.5-1.8 m/s on navtest; iteration 8 asks for about 0.3 m/s and 1 m/s^2, lidar or radar grade.
- **Tracker (`pilot_sft/heads/lidar_lead.py`; no learning; every setting fixed here, none tuned on navtest):**
  - The points of the four frames are moved into the current ego frame with the ego poses and projected onto the default plan's path, extended straight for 60 m as the guard does.
  - A point is kept if it is within 1.3 m of the path sideways (half a car's width plus 0.3 m), ahead of our front (4.3 to 60 m along the path) and 0.4 to 2.5 m above the local ground. The local ground is the 10th-percentile height of the points within 4 m of the path, in each 5 m stretch.
  - In each frame the obstacle's rear is the smallest distance along the path with at least 8 kept points within the next 1.0 m.
  - **Track:** the speed comes from the current frame and the frame 0.5 s earlier, and is accepted if it lies between -1 and 35 m/s. The frames 1.0 s and 1.5 s earlier join if each lies within 0.75 m of the line so far. The final speed is a least-squares line through the frames that joined. Braking comes from a quadratic fit, only when all four frames joined; otherwise the speed is held constant.
  - With an obstacle in the current frame only, there is no lead and the plan is unchanged.
  - **Amended 2026-12-04 09:57, before any lidar was extracted or read**. The synthetic unit test showed two problems with the rule above:
    - A car braking at 2 m/s^2 drops its oldest frame (0.83 m off the line), so braking would never be measured.
    - The straight line over 1.5 s overstates a braking car's current speed by 0.75 x its braking (2.25 m/s at 3 m/s^2), exactly where collisions happen.
    - **Now:** the frame 1.0 s earlier joins if it lies within 0.75 m of the line through the first two frames. The frame 1.5 s earlier joins if it lies within 0.75 m of the quadratic through the first three.
    - With all four joined, speed and braking come from the least-squares quadratic at t = 0. With position errors of 0.1 m that gives ±0.31 m/s and ±0.40 m/s^2, against iteration 8's 0.28 and 0.98.
    - With two or three joined, the speed is the line's slope and is held constant.
- **Into the guard:** a vehicle 2.25 m beyond the obstacle's rear along the path, 4.5 m long, at the tracked speed (at least 0) and braking. The guard runs as in iteration 5 (94%, tau 0.5). Anything in the corridor counts, not only cars.
- **Data:** the 32 public OpenScene test lidar archives (about 86 GB), downloaded to Anvil scratch without a token. Only the four history frames of navtest scenes are extracted, because scratch is near its file limit.
- **Measures and rule:**
  - (a) Accuracy against the recordings' corridor lead (iteration 9's control) where both see one: the rear's distance, speed and braking errors. This is descriptive.
  - (b) The NAVSIM test (Anvil) for the lidar guard with braking and at constant speed, against the default (91.43, 156), the recordings' corridor lead (91.59, 132) and iteration 5's guard (91.71, 121).
  - The lidar guard is a deployable candidate if it has fewer collision scenes than the default (paired interval below 0) and its PDMS is not more than 0.1 lower.
- **Result (2026-12-04 10:10; Anvil job 22554810; record `docs/navsim_eval/results/context_it11_lidar_guard_2026-12-04.json`): the largest collision cut so far; by the rule, PDMS misses the margin by 0.01.**
  - **Tracking:** an obstacle on the path in 9,148 of 12,146 navtest scenes; a track in 8,439. Of those, 6,702 used all four frames, 744 three and 993 two.
  - **Accuracy against the recordings' corridor lead** (3,790 scenes where both see one): rear distance error 0.51 m (median -0.05), speed 0.35 m/s (median -0.06; 0.43 for moving leads), braking 0.33 m/s^2. That is about iteration 8's specification, with no learning.
  - **NAVSIM test (guard at 94%, tau 0.5):**

    | Guard fed by | PDMS | Collision scenes | Off-road scenes | Progress | Plans capped |
    |---|---|---|---|---|---|
    | Lidar tracker | 91.32 (-0.11, -0.40 to +0.18) | **96** (-0.49 pp, -0.72 to -0.30) | 176 | 85.58 | 1,288 |
    | Lidar tracker, constant speed | 91.17 (-0.25) | 115 | 176 | 85.53 | 1,161 |
    | Recordings' state (iteration 5) | 91.71 | 121 | 191 | 86.72 | 638 |
    | Default (no guard) | 91.43 | 156 | 193 | 86.74 | |

  - **Reading:**
    - The lidar guard removes 60 of the default's 156 collision scenes, more than the guard with the recordings' perfect state (35). It guards against anything on the path, not only the car ahead.
    - It pays in progress (-1.2): it caps twice as many plans as iteration 5.
    - By the registered rule, PDMS may fall at most 0.1; it falls 0.11, with an interval that includes 0. So it is not yet a deployable candidate.
    - The braking term matters: at constant speed the guard keeps 19 more collision scenes and scores 0.15 lower.
    - The next lever is speed: with the guard holding collisions down, the 94% step may no longer be needed.

### Iteration 12: speed with the lidar guard (registered 2026-12-04 10:10, before its runs)
- **Why:** the 94% step was chosen against collisions without a guard (Dec 2-3). With the lidar guard cutting collisions to 96, the speed step may cost more progress than it saves.
- **Candidates:** the lidar guard (iteration 11, braking on, tau 0.5) on the default paths at 90%, 94%, 97% and 100% speed. The tracks are unchanged: they depend only on the path's shape, which the speed step keeps.
- **Pick and estimate:**
  - The candidate with the highest PDMS by 2-fold drive cross-validation on the NAVSIM test (`navtest_summary.py`, as for the speed step on Dec 2). The cross-validated score is the honest estimate.
  - The rule: a deployable candidate if it has fewer collision scenes than the default (interval below 0) and PDMS no lower than the default's 91.43 (interval may include 0).
  - Collisions first: the candidates are also reported at matched collision counts against the default's speed curve.
- **Result (2026-12-04 10:18; Anvil job 22554950; record `docs/navsim_eval/results/context_it12_lidar_speed_2026-12-04.json`): speed does not recover the PDMS; at any matched collision count the lidar guard beats the plain speed step.**

  | Speed | Lidar guard: PDMS / collision scenes / off-road / progress | Default without guard: PDMS / collision scenes |
  |---|---|---|
  | 100% | 91.24 / 125 / 213 / 86.83 | 90.98 / 220 |
  | 97% | **91.35** / 110 / 195 / 86.26 | 91.31 / 182 |
  | 94% | 91.32 / 96 / 176 / 85.58 | 91.43 / 156 |
  | 90% | 91.09 / 86 / 160 / 84.36 | 91.28 / 136 |
  | 85%, 80% | | 90.93 / 118, 90.26 / 104 |

  - **Cross-validation:** 2-fold drive cross-validation picks 94% on one half and 97% on the other, and scores the same on the held-out halves as 94% alone (91.41 and 91.22). On all of navtest it picks 97%: 91.35 PDMS (-0.08 against the default, -0.42 to +0.23) with 110 collision scenes (-0.38 pp, -0.61 to -0.18).
  - **By the rule** (PDMS no lower than 91.43) no speed makes the lidar guard a deployable candidate.
  - **Collisions first** it is the best lever found:
    - 110 collision scenes at 91.35, where the speed step needs 85% for 118 at 90.93.
    - 96 at 91.32, where the speed step needs 80% for 104 at 90.26.
  - **What limits it:** progress. The lidar guard caps about twice as many plans as the guard with the recordings' state, which reaches 91.71 / 121. Next: tune the tracker's false caps on a dev set with lidar (iteration 13), not on navtest.

### Iteration 13: the lidar tracker's settings chosen on navdev_all (registered 2026-12-04 10:19, before any trainval lidar is downloaded)
- **Why:** the lidar guard's limit is progress lost to caps the guard with the recordings' state does not make (iterations 11-12). The tracker's settings were fixed by reasoning, not data. Choosing them on navtest would tune on the test, so they are chosen on navdev_all and navtest is scored once.
- **Data:**
  - The default system's navdev_all paths (1,990 scenes, 34 trainval logs; the desktop's `context_1202/p0` single paths, driven at 94/97/100% with `postprocess.speed`).
  - Their history lidar from the public OpenScene trainval lidar archives (200, about 800 GB, to Anvil scratch without a token; only these scenes' history files are extracted).
  - Scored with the navdev_all metric cache.
- **Grid (24 variants), all with braking on and tau 0.5:**
  - Lateral reach: half_width 1.0 or 1.3 m.
  - Points needed: cluster_n 8 or 20.
  - Lowest height: z_lo 0.4 or 0.7 m.
  - Speed: 94, 97 or 100%.
- **Pick (navdev_all):** the highest PDMS among the variants with no more collision scenes than iteration 11's settings (1.3, 8, 0.4) at 94% on navdev_all. If that reference is itself the best, nothing changes.
- **Then navtest once (Anvil)** for the pick, against the default and iteration 11's lidar guard. A deployable candidate if it has fewer collision scenes than the default (interval below 0) and PDMS no lower than 91.43.
- **navdev_all result (2026-12-04 11:00; Anvil job 22555150):** the trainval lidar (822 GB) was downloaded and navdev_all's 5,940 history files extracted. The speed-94% paths equal the desktop's exactly.

  | navdev_all (1,990 scenes) | PDMS | Collision scenes | Off-road |
  |---|---|---|---|
  | Default 94% / 97% / 100% | 88.07 / 87.89 / 87.63 | 40 / 44 / 57 | 74 / 83 / 85 |
  | Lidar guard, iteration 11 settings, 94% | 88.67 | 25 | 70 |
  | **Pick: the same with z_lo 0.7, 94%** | **88.74** | **25** | 71 |
  | Best PDMS: lidar guard at 100% (half_width 1.3, cluster_n 20, z_lo 0.7) | 89.15 | 30 | 84 |

  - On navdev_all every lidar-guard variant beats the default: +0.6 to +1.1 PDMS with 25-33 collision scenes against 40.
  - The settings matter little: half_width, cluster_n and z_lo move PDMS by at most 0.2 at a given speed.
  - **Speed:** on navdev_all PDMS rises with speed under the guard (94%: 88.7-88.9; 100%: 89.0-89.15), but navtest's iteration 12 had 97% ≈ 94% > 100%.
  - The registered rule (no more collision scenes than 25) picks z_lo 0.7 at 94%, a small change. It goes to navtest once (Anvil job 22555324).
- **navtest result (2026-12-04 11:07; Anvil job 22555324; record `docs/navsim_eval/results/context_it13_lidar_dev_tuning_2026-12-04.json`):** **91.39 PDMS (-0.03, -0.32 to +0.25) with 95 collision scenes (-0.50 pp, -0.73 to -0.32)**, 179 off-road, progress 85.78; against iteration 11, +0.07 (-0.01 to +0.17). A PDMS tie with the default and 61 fewer collision scenes. By the rule (PDMS no lower than 91.43) it is 0.04 short.
- **Dev analysis (navdev_all, the pick; the class of the annotated box at the obstacle's centroid):**

  | Capped obstacle | Caps | PDMS contribution | Collision scenes removed / added | Points (median) | Lowest point above ground (median) | Lateral span (median) | Covers the path centre |
  |---|---|---|---|---|---|---|---|
  | Vehicle | 136 | +1.01 | 15 / 0 | 1,314 | 0.70 m | 1.83 m | 79% |
  | No annotated box | 53 | -0.28 | 1 / 0 | 15 | 1.29 m | 0.38 m | 11% |
  | Pedestrian | 4 | -0.04 | 0 / 1 | 439 | 0.70 m | 0.67 m | 25% |
  | Construction sign | 1 | -0.02 | 0 / 0 | | | | |

  The unannotated obstacles are sparse objects hanging above the road (branches, signs), mostly far ahead while we drive at speed (median 25 m, ego 9 m/s). NAVSIM checks collisions against annotated boxes only, so braking for them only costs progress. (In a real car, a branch at 1.3-1.8 m could still touch the roof; that is outside NAVSIM's score.)

### Iteration 14: ignore obstacles hanging above the road (registered 2026-12-04 11:07, before its runs)
- **Change (`lidar_lead.py`, two new settings, off by default):** the first obstacle along the path must pass these checks; a cluster that fails is skipped, and the search continues beyond it.
  - `h_floor`: its points within 1.0 m of its rear must reach down to at most this height above the local ground.
  - `n_min`: at least this many points.
  - The same rule applies in every frame.
- **Variants (iteration 13's pick otherwise: half_width 1.3, cluster_n 8, z_lo 0.7, 94%, tau 0.5):** (A) h_floor 1.0 m; (B) n_min 50; (C) both. These were set from the dev analysis above (vehicles: lowest point 0.70 m, 10th-percentile points 128; hanging objects: 1.29 m, median 15).
- **Pick (navdev_all):** the highest PDMS among A, B, C and iteration 13's pick, with no more collision scenes than iteration 13's pick on navdev_all (25).
- **Then navtest once** (Anvil). A deployable candidate if it has fewer collision scenes than the default (interval below 0) and PDMS no lower than 91.43.
- **Result (2026-12-04 11:19; Anvil job 22555365; code 2377aa9; record `docs/navsim_eval/results/context_it14_lidar_guard_hanging_2026-12-04.json`): a deployable candidate by the rule.**
  - **navdev_all:**

    | Variant | PDMS | Collision scenes | Off-road |
    |---|---|---|---|
    | A (h_floor 1.0) | **89.14** | 25 | 71 |
    | B (n_min 50) | 88.86 | 27 | 75 |
    | C (both) | 88.96 | 27 | 75 |
    | Iteration 13's pick | 88.74 | 25 | 71 |
    | Default | 88.07 | 40 | 74 |

    The rule picks A.
  - **navtest (once):**

    | System | PDMS | Collision scenes | Off-road | Progress | Plans capped |
    |---|---|---|---|---|---|
    | **Default + lidar guard A** | **91.64** (+0.21, -0.02 to +0.47) | **98 (0.81%)** (-0.48 pp, -0.72 to -0.29) | 180 | 86.30 | 1,081 |
    | Iteration 13's pick | 91.39 | 95 | 179 | 85.78 | |
    | Guard with the recordings' state (iteration 5, not deployable) | 91.71 | 121 | 191 | 86.72 | 638 |
    | Default | 91.43 | 156 (1.28%) | 193 | 86.74 | |

  - Against iteration 13: +0.25 PDMS (+0.09 to +0.43) and +3 collision scenes (not significant).
  - Against the guard with the recordings' perfect state: 0.07 lower PDMS and 23 fewer collision scenes. It guards against anything on the path that reaches near the ground, not only cars.
  - The 2-fold drive cross-validation over all navtest systems so far picks it on one half for PDMS (91.66 on the other half) and on all of navtest for collisions.
  - **What it is:** the default system (H1 0.8B, B0's path writer, the 94% speed step) plus a post-processing guard. A geometric tracker with no learning follows the first obstacle along the plan's path in the lidar a NAVSIM agent receives (the current and three earlier frames, 1.5 s). It skips obstacles that do not reach within 1.0 m of the ground, estimates the obstacle's speed and braking, and caps the plan's distance behind it.
  - **For the researcher:** adopting it as the new default system makes lidar an input; the call is the researcher's.

### Iteration 15: speed with the iteration 14 guard (registered 2026-12-04 11:30, before its runs)
- **Why:** the 94% step was chosen against collisions without a guard. On navdev_all the lidar guard's PDMS rose with speed (iteration 13), but on navtest iteration 11's guard was flat from 94% to 97% (iteration 12). Iteration 14's guard caps fewer false obstacles, so the balance may differ.
- **Candidates:** iteration 14's guard (A) at 97% and 100% on navdev_all, against its 94% (89.14 PDMS, 25 collision scenes).
- **Pick:** the highest navdev_all PDMS with no more than 25 collision scenes. If 94% is picked, nothing changes. Otherwise the pick is scored on navtest once, under the same deployable rule.
- **Result (2026-12-04 11:32; Anvil job 22555819), navdev_all:**

  | Guard A at | PDMS | Collision scenes | Off-road | Progress |
  |---|---|---|---|---|
  | 94% | 89.14 | 25 | 71 | 83.26 |
  | 97% | 89.33 | 27 | 78 | 83.94 |
  | 100% | 89.54 | 29 | 79 | 84.81 |

  - The rule keeps 94%, so there is no navtest run.
  - Faster speeds trade collisions for score: each step up adds 2 collision scenes and about 0.2 PDMS on navdev_all. On navtest (iteration 12, with iteration 11's guard) 100% scored lower than 94%.
  - A score-first choice (97% or 100% with the guard) is the researcher's call.

### Iteration 16: hold back only where the plan would hit a road user (registered 2026-12-04 12:04, before its runs; a test bed with the recordings' states, navdev_all only)
- **Why:** iteration 14's guard leaves 25 of the default's 40 navdev_all collision scenes. Most come from a road user that enters the path after t = 0: crossing or merging traffic when we pull away, or a vehicle in the next lane. Iteration 7 capped the plan behind any road user predicted inside a wide corridor (2.8 m between centres), and over-braked (90.42 PDMS on navtest).
- **Rule (`lead_guard.overlap_guard`):**
  - At each waypoint time, the ego's footprint (nuPlan's Pacifica, grown by 0.5 m) at its planned place is tested against each road user's footprint. The road user is predicted at constant velocity from its position and velocity at t <= 0 in the recordings.
  - Where they overlap, that time's distance is pulled back until they do not, less 0.5 m. Earlier times are lowered so the distance never decreases.
  - Road users behind our rear axle are skipped, and so are those that would reach us even if we stayed put.
  - It is applied after iteration 14's lidar guard.
- **Variants:** every road user, or vehicles only.
- **Measure (navdev_all):** PDMS and collision scenes against iteration 14's guard alone (89.14, 25).
- **Next step:** if a variant removes collision scenes with PDMS no more than 0.1 lower, a lidar version follows. It will need every cluster tracked over the history frames, not only the first on the path.
- **Result (2026-12-04 12:08; Anvil job 22556121; record `docs/navsim_eval/results/context_it16_overlap_guard_dev_2026-12-04.json`), navdev_all:**

  | System | PDMS | Collision scenes | Off-road | TTC |
  |---|---|---|---|---|
  | Default | 88.07 | 40 | 74 | 94.47 |
  | Iteration 14's lidar guard | 89.14 | 25 | 71 | 96.48 |
  | **+ overlap guard, every road user** | **89.15** (+0.02, -0.24 to +0.31) | **17** | 70 | 96.83 |
  | + overlap guard, vehicles only | 89.13 | 18 | 70 | 96.83 |

  - It holds back 100 plans, removes 8 more collision scenes and costs no PDMS. It passes the step-on condition.
  - It used the recordings' road users, so it is a test bed. A lidar version that tracks every cluster follows (iteration 17).

### Iteration 17: the overlap guard on lidar-tracked road users (registered 2026-12-04 12:08, before its runs)
- **Tracker (`lidar_lead.py users`; no learning; settings fixed here):**
  - **Clusters:** N4's lidar clusters (`narr_lidar_objects.clusters`) in the current frame and the two earlier ones (0.5 s, 1.0 s), moved into the current frame with the ego poses.
  - **Association:** a current cluster takes a cluster 0.5 s earlier within 8 m as its past if a cluster 1.0 s earlier lies within 1.0 m of the constant-velocity point behind it. The best match by that residual wins. Its velocity is the least-squares line through the three centres.
  - **No consistent triple:** the cluster counts as static if a cluster 0.5 s earlier lies within 0.75 m; otherwise it is left out (velocity unknown).
  - **Speed:** speeds under 1.0 m/s count as 0.
- **Footprints:** a moving vehicle-sized cluster is a 4.5 x 1.9 m car along its velocity, or its extent if larger. Others keep their extent (at least 0.5 m).
- **Guard:** iteration 16's overlap guard (every kind, 0.5 m margin), after iteration 14's lidar guard.
- **Variants:** (a) every tracked cluster; (b) moving clusters only. The car-ahead guard already handles static obstacles on the path.
- **Pick (navdev_all):** the variant with the highest PDMS among those with fewer collision scenes than iteration 14's guard (25), with PDMS no more than 0.1 below its 89.14. If none qualifies, nothing goes to navtest.
- **Then navtest once (Anvil).** A deployable candidate if it has fewer collision scenes than the default (interval below 0) and PDMS no lower than 91.43; reported against iteration 14's guard (91.64, 98).
- **Result (2026-12-04 12:14; Anvil job 22556153; record `docs/navsim_eval/results/context_it17_lidar_overlap_dev_2026-12-04.json`): fails on navdev_all; nothing went to navtest.**

  | System (navdev_all) | PDMS | Collision scenes | Plans held back |
  |---|---|---|---|
  | Iteration 14's lidar guard | 89.14 | 25 | |
  | + overlap guard, recordings' road users (iteration 16) | 89.15 | 17 | 100 |
  | + overlap guard, every lidar-tracked cluster | 87.04 | 21 | 540 |
  | + overlap guard, moving lidar clusters only | 87.98 | 24 | 353 |

  - **Why:** the tracker's moving clusters are mostly false. Of 27,116 movers, only 19% lie within 2.5 m of a road user the recordings show moving at 1 m/s or more. Small clusters make up 15,295 of the false ones. It finds 37% of the 14,709 real movers.
  - Where it is right, the velocity is good (median error 0.37 m/s), but the 90th percentile is 9.65 m/s: wrong associations.
  - A tracker this loose holds back the wrong plans (iteration 10's lesson again).

### Iteration 18: a stricter lidar tracker for the overlap guard (registered 2026-12-04 12:14, before its runs)
- **Development on navdev_all only:** the tracker's movers are scored against the recordings' moving road users (precision and recall within 2.5 m, velocity error), as above. Settings may be adjusted on navdev_all and each version is logged here. The overlap guard is then run on navdev_all with the iteration 17 rule. Navtest is scored once, only for a version that passes that rule.
- **First version (fixed here):**
  - **Frames:** four (0, -0.5, -1.0 and -1.5 s).
  - **Association between frames:** within 8 m, with a similar size (length and width each within 1.5 m) and the same size class.
  - **Track:** a chain through the three most recent frames, each step within 0.5 m of constant velocity. The frame 1.5 s earlier must agree when it exists. Each past cluster is used once, greedily by residual.
  - **Mover:** at least 1.5 m/s. A small cluster counts only if person-shaped (footprint at most 1.2 m both ways, height span at least 1.0 m).
  - Only movers go to the overlap guard; the car-ahead guard already handles static obstacles on the path.
- **Result (2026-12-04 12:21; Anvil jobs 22556239 and 22556270, code e155422): does not qualify; the lidar-cluster route stops here.**
  - **The first version on navdev_all:** 89.09 PDMS with 25 collision scenes (iteration 14 alone: 89.14, 25). It held back 12 plans. Its movers are 45.5% precise but find only 7.4% of the recordings' movers (median velocity error 0.19 m/s).
  - **Logged adjustments, scored on movers only** (within the tracker's region, -5 to 60 m ahead and 20 m sideways, matched within 3 m):

    | Tracker | Precision | Real movers found | Near our path (0-40 m, 8 m sideways): precision / found |
    |---|---|---|---|
    | Iteration 17 | 20.8% | 63.3% | 30.7% / 76.6% |
    | Iteration 18 first version | 47.7% | 13.1% | 49.4% / 22.0% |
    | Without the fourth frame, size within 2.5 m, constant velocity within 0.75-1.0 m | 42-44% | 23-25% | ~51% / 35-37% |

  - No setting gives the precision the overlap guard needs (iteration 10: noisy estimates are worse than none) with useful recall.
  - Geometric clusters merge neighbours and change shape between frames, so matching them over time stays unreliable.
  - **The gain is real:** with the recordings' road users, the overlap guard removes 8 of iteration 14's 25 navdev_all collision scenes at no cost (iteration 16).
  - **For the researcher:** delivering it needs a learned lidar detector and tracker, trained on the trainval logs' boxes and never on navtest. That is a multi-day project.

### Iteration 19: the guard's spacing (registered 2026-12-04 12:22, before its runs)
- **Why:** iteration 14's guard holds the plan back at the obstacle's rear minus 4.0 m (our front), a standstill gap of 2.0 m, and tau = 0.5 s of the obstacle's speed. Gap and tau were fixed by reasoning in iteration 5. Its remaining cost is progress (navtest 86.30 against the default's 86.74).
- **Grid (navdev_all, guard A's lidar tracks, 94%):** gap 1.0 or 2.0 m, times tau 0.3, 0.5 or 0.8 s (6 variants, one of them guard A itself).
- **Pick:** the highest navdev_all PDMS with no more collision scenes than guard A (25). If guard A is picked, nothing changes. Otherwise the pick is scored on navtest once, against the default and guard A (91.64, 98).
- **Result (2026-12-04 12:27; Anvil job 22556323; record `docs/navsim_eval/results/context_it19_guard_spacing_2026-12-04.json`): spacing makes no difference, so guard A stays.**
  - **navdev_all:**

    | Gap (m) | tau 0.3 s | tau 0.5 s | tau 0.8 s |
    |---|---|---|---|
    | 1.0 | 88.98 / 27 | 89.05 / 26 | 89.06 / 25 |
    | 2.0 | 89.15 / 25 | 89.14 / 25 (guard A) | 89.21 / 25 |

    Cells are PDMS / collision scenes.
  - **navtest, once:** the pick (gap 2.0 m, tau 0.8 s) scores 91.63 PDMS with 97 collision scenes, against guard A's 91.64 with 98 (-0.01, -0.05 to +0.02).

### Iteration 20: a learned filter for the lidar movers (registered 2026-12-04 12:29, before its runs; under the 09:05 grant of freedom; it trains a small model on labels from the training logs)
- **Why:** iteration 17's loose tracker finds most real movers near our path (77%) but only 31% of its movers are real. A filter that rejects false movers could supply the overlap guard (iteration 16's gain: a third of the remaining dev collisions).
- **Data:**
  - **Training:** 3,000 scenes drawn (seed 20) from iteration 4's pool, all from training logs and none from dev or navtest. Their history lidar is extracted from the trainval archives.
  - **Validation:** the pool's held-out logs (`val_logs.json`) within those 3,000.
  - **Labels:** a candidate mover is real if a road user the recordings show moving at 1 m/s or more lies within 2.5 m.
- **Model (`lidar_lead.py`):** a gradient-boosted classifier (scikit-learn, CPU) on each candidate's features. These are its position, distance, size, height, point count, size class, speed, how well its three positions fit constant velocity, and how much its size changes between frames.
- **Threshold:** the lowest score that keeps precision at least 80% on the validation logs.
- **Use:** iteration 17's tracker (moving clusters only), keeping only candidates the filter accepts, then the overlap guard after iteration 14's guard.
- **Measures:** movers' precision and recall on navdev_all (as iteration 18). Then iteration 17's rule on navdev_all: fewer than 25 collision scenes, PDMS no more than 0.1 below 89.14. Navtest once only if it passes.
- **Result (2026-12-04 12:45; Anvil job 22556406; record `docs/navsim_eval/results/context_it20_mover_filter_2026-12-04.json`): fails on navtest; guard A stays.**
  - **The filter:** trained on 39,187 candidates from the training logs (28% real). At the threshold it is 80.2% precise with 86% recall on the validation logs. On navdev_all its movers are 70.8% precise (iteration 17: 19%), with median velocity error 0.27 m/s.
  - **navdev_all:** 89.07 PDMS with 23 collision scenes against guard A's 89.14 with 25. That passed the step-on rule by 2 scenes, so it went to navtest.
  - **navtest:** **91.11 PDMS with 111 collision scenes** against guard A's 91.64 with 98 (-0.53, -0.70 to -0.39; 13 more collision scenes) and the default's 91.43 with 156. It held back 595 plans.
  - The plans it holds back for wrongly predicted movers make collisions of their own, and the narrow dev pass was noise.
  - With 70-80% precise movers, the overlap guard costs more than it saves. Only near-perfect road users (the recordings, iteration 16) make it pay. The overlap-guard route is closed for geometric and lightly learned trackers.

## 6. The reasoner and the narrating driver (registered 2026-12-04 15:16, before its runs)
The researcher, Dec 4 ~14:30-14:55: reasoning and narration in some of the training data, "roughly every second", "quality then quantity" (10% of scenes); the reasoner is Gemma 4 E4B, "lightly finetune" on our reasoned text (no AnvilGPT access); the narration "as accurate as possible": the driver produces its path first, then a brief explanation, in the same model; the advice comes from the separate reasoner. Camera only.
- **Labels (`pilot_sft/heads/reason_labels.py`):**
  - **The reasoner's line:** `cues.cue_text(..., "all")` from the recordings at t <= 0 (the instructor-style cues of section 2).
  - **The 1 Hz rule:** a line written at an anchor frame is also the line the driver sees 0.5 s later. 10% of v1-hard's training samples get a line, 80% of anchors notable and 20% "nothing notable".
  - **The driver's narration:** what the logged path does next, with the road-user cue as the reason when it slows, stops or stays stopped.
  - The labels are checked by hand on a 200-sample preview before any training.
  - **Amended 2026-12-04 15:51, after the first build's review and before any training:** most "notable" anchors said only "car on left/right", which rarely matters. Anchors are now 70% with a car-ahead, cut-in or bike/pedestrian cue, 15% with only cars alongside and 15% "nothing notable".
- **Reasoner:** Gemma 4 E4B (`google/gemma-4-E4B-it`) with a LoRA.
  - **Input:** the three frames (-1.0, -0.5, 0 s), the ego state and the route (the driver's prompt).
  - **Output:** the line.
  - **Training data:** the training anchors plus the 800 hand-written lines (`docs/training_data/cues_v0`, three times each), 2 epochs, on an Anvil H100.
  - **Amended 2026-12-04 19:19, before the run:** it runs on the 4090 because Anvil's GPU queues are closed. The smoke test peaked at 24.0 GB (the 4090's limit) at about 1 sample/s, so the run is 1 epoch at batch 1 with 16-step accumulation, the "light" fine-tune the researcher asked for: about 3.7 h.
  - **Measured on dev-v2 against the recordings' lines:** accuracy per cue type (car ahead and its state, cut-in, bike or pedestrian), and how often it names a road user that is not there.
- **Driver:** D2's pick (frame count) with H1's recipe.
  - **Input:** on the labelled 10%, the reasoner's own line for that sample (so training matches use) as an `Instructor:` line in the prompt.
  - **Target:** the path, then `Narration: ...`.
  - **Use:** the path writer's path is written into the answer, and the 0.8B then decodes the narration after it.
- **Measures:**
  - navdev_all PDMS and collision scenes with the reasoner's lines at 1 Hz, against the same driver without lines.
  - **Narration accuracy:** its "what" against the executed path; its "why" by N1's masking test.
  - **The line's use:** edit the line ("car ahead braking" to "nothing notable") and measure the path's change.
  - Then the path writer and RL (step B's recipe) on top, and the NAVSIM test once.
- **The reasoner's result (desktop job 509r, trained 04:03-06:45; read 07:19; record `docs/navsim_eval/results/reasoner_v1_dev_2026-12-05.json`).** On dev-v2's 2,000 frames against the recordings' lines: 64.7% exact; "nothing notable" kept where true in 76.3%.

  | Cue (dev-v2) | True | Said | Precision | Recall |
  |---|---|---|---|---|
  | car ahead | 255 | 392 | 0.54 | 0.83 |
  | stopped | 186 | 298 | 0.50 | 0.80 |
  | braking | 40 | 90 | 0.16 | 0.35 |
  | slower | 19 | 0 | 0.00 | 0.00 |
  | cut-in | 32 | 1 | 0.00 | 0.00 |
  | pedestrian | 210 | 217 | 0.74 | 0.76 |
  | bike | 31 | 26 | 0.81 | 0.68 |

  - **What it sees well:** things visible in one frame. Pedestrians and bikes are right three times in four. A car ahead is caught 84% of the time, but only half of the cars it names are inside the cue rule's narrow corridor (0-40 m, within 1.8 m); often it names a car just outside it.
  - **What it does not see:** motion. "Braking" is right 16% of the time and catches 35%. "Slower car ahead" and "cut-in" are never said.
  - This matches every camera result so far: three frames 0.5 s apart do not show other road users' motion well enough.
  - **On the 100 hand-written dev lines:** 16% exact (the hand style differs); car ahead precision 0.66 and recall 0.80, pedestrian 0.77 and 0.54.
  - Its lines for the training set are being written now (13,346 items, about 2.3 h). The narrating driver's run starts after them.
- **Amendments (2026-12-05 05:51, before the driver's run):**
  1. **Frames:** D2 stopped at one frame (RL_PLAN D2's outcome), so the driver is H1's input, view `v1-hard-p12`. The reasoner keeps its three frames.
  2. **View:** built by `pilot_sft/heads/narr_view.py` from the reasoner's `train_lines.jsonl`. A follower sample (0.5 s after its anchor) gets its anchor's line.
  3. **Dev:**
     - Every dev-v2 item gets the reasoner's line written at that frame. Dev-v2 has no consecutive frames, so the 0.5-s staleness is not simulated there, a mildly optimistic setting.
     - `dev_nolines.jsonl` holds the same items without the line, for the "same driver without lines" measure.
  4. **Run:** H1's exact settings: 4 epochs, batch 4, accumulation 4, lr 2e-4, LoRA rank 32 / alpha 64, ego dropout 0.5, full vision at lr 2e-5, seed 0.
     - On the 4090 after the reasoner: about 30 h (H1 took 29.3 h).
     - Its text paths on navdev_all, with and without lines, come first. The feature cache, path writer and RL follow (registered when the run ends).
  5. **Correction (2026-12-05 17:23):** the job lacked H1's `--snapshot-epochs` (a saving setting, not a training one), so the epoch-1 adapter was not kept. The run was stopped right after its step-15,800 checkpoint and resumed from it with the flag (training unchanged; at most 50 steps repeated). Epochs 2 and 3 will be kept.
- **The narrating driver's text paths (desktop job 510d, 29.4 h of training, ended 15:16; read 15:20; record `docs/navsim_eval/results/narrating_driver_text_2026-12-06.json`): the reasoner's lines do not help.**

  | navdev_all (1,990 scenes), the 0.8B's own text paths | PDMS | Collision scenes | Off-road | dev-v2 ADE |
  |---|---|---|---|---|
  | With the reasoner's lines | 84.11 | 40 | 131 | 0.793 m |
  | Without lines | 84.21 | 35 | 135 | 0.729 m |

  - **Lines minus no lines, paired (95% drive interval):** PDMS -0.09 (-0.59 to +0.37), collision scenes +5 (-1 to +12).
  - With its line, the driver's paths are further from the human's on dev (ADE +0.06 m).
  - The reasoner's lines are often wrong about motion (section 6's reasoner result). The driver either ignores them or follows their noise, as the learned branches of iterations 1-4 did with perfect lines.
  - **Reference:** H1's text paths have ADE 0.771 m on its 1,000-sample dev check. The narration data did not harm the driver's paths without lines.
  - The path writer and RL comparison (amendment 6, job 511n) runs as registered. It measures the same question through the path writer.
  6. **The path writer and RL, made like for like (2026-12-06 09:50, before those runs):** the default's own path writer comes from a long lineage (a soup of several RL runs, then step B), which cannot be replayed quickly. So the comparison uses one of H1's recipes, as D2 registered, run on the narrating driver's features and set against H1's own run of it.
     - **Features:** `cache_features.py` with the driver's final adapter, layers 12/18/24, on its view's train split (236,133 rows, the `Instructor:` lines on the labelled 10%). Its dev splits: `dev` with the reasoner's lines and `dev_nolines`.
     - **Path writer:** C6, H1's `c-r152-l12-18-24` recipe (`train_head.py --kind flow --layers 12,18,24 --epochs 20 --seed 0 --time-sampling beta`).
     - **RL:** RL6 from its `epoch_10`, H1's `c-r152-l12-18-24-rlfull6` recipe (v1-nt-p12's scenes, 2 steps, scale 2, lr 1e-5, g 8 x 32, `--adv dr --bc-balance 1 --lp-sd-floor 0.1`, seed 0, 5,000 updates), then the average of saves 3,000-5,000.
     - **Compared on navdev_all at 94%:** the new chain with the reasoner's lines and without them, against H1's `c-r152-l12-18-24-rlfull6` `avg_3000_5000` at 94% (same recipe, H1's features). Paired 95% drive intervals; PDMS and collision scenes. The default (88.07 / 40) is shown for reference.
     - **NAVSIM test:** only if the new chain with lines beats H1's like-for-like run on navdev_all (more PDMS with no more collision scenes, or fewer collision scenes with PDMS within 0.1). It needs the reasoner's lines on navtest first (about 2 h on the 4090, with iteration 10's earlier frames).
  7. **Disk (2026-12-06 09:51):** a training-split feature cache is about 600 GB, and the desktop has 106 GB free. H1's training split (567 GB, rebuildable from H1's adapter in about 1.2 h) is copied to Anvil scratch first. After the copy is checked (sizes, and checksums of `meta.jsonl`, `lengths.i32` and 1 GB samples of each feature file), it is removed from the desktop to make room for the narrating driver's cache. It is copied back when a later step needs it.
  8. **The "why" by N1's masking test, specified (2026-12-06 21:51, before its run; `pilot_sft/heads/narr_why_mask.py`):**
     - **Scenes:** dev-v2 scenes whose answer names a car ahead as the reason and whose N1 object list has the cue rule's car ahead with a mask rectangle.
     - **Per scene, two line settings:** the reasoner's own line, and "nothing notable." (so the reason cannot come from the line).
     - **Three fresh answers per setting:** the frame unchanged; the car ahead masked (N1's fill); its control rectangle masked.
     - **Measures:** how often the answer still names a car ahead, and the change of the path's 4-s distance.
     - **Reading, fixed now:** the "why" refers to the car in the picture if masking the car removes the reason clearly more often than masking the control does (at least twice the drop).
- **The "why" result (desktop job 513w, 21:51-22:0x; read 21:55; record `docs/navsim_eval/results/narrating_driver_why_mask_2026-12-06.json`): the reason is the car in the picture.** 97 dev-v2 scenes.

  | Answers naming a car ahead as the reason | Frame unchanged | Car ahead masked | Its control masked |
  |---|---|---|---|
  | With the reasoner's own line | 95 of 97 | 6 | 93 |
  | Line set to "nothing notable." | 80 of 97 | 1 | 79 |
  | The path's 4-s distance against the unchanged frame | | +2.24 m (58 longer by over 1 m) | +0.12 m (4) |

  - Masking the car removes the reason in 89 of 95 answers. Masking an equal patch elsewhere removes it in 2. The path lengthens by 2.2 m when the car is gone and stays put when the control is masked.
  - **By the reading fixed before the run, the narration's "why" refers to the car in the picture.** It follows what the driver sees, even against its line: with its own line saying a car ahead is stopped or braking, the reason still disappears with the car.
  - **Section 6's registered measures are complete:**
    - The narration is faithful: its "what" matches its own path in 92.5% of answers, and its "why" is causal for the car ahead.
    - The reasoner's lines do not improve driving: text paths -0.09 PDMS, and the path writer's chain -0.48 against H1's like for like.
    - One flaw: it narrates only when given a line.
- **"Use" measured, specified (2026-12-06 21:56, before its run; `pilot_sft/heads/narr_forced.py`):** section 6's "Use" puts the path writer's path into the answer and lets the 0.8B decode the narration after it.
  - **Setup:** the default system's 94% dev-v2 paths (`context_1202/p0`, 88.07 / 40) are written into the narrating driver's answer (with the reasoner's line), and its narration is decoded greedily.
  - **Measure:** the share of narrations whose "what" matches `narr_what.describe` of that forced path, against the 92.5% it reaches on its own text paths.
  - **What it would give:** the default system's driving with a faithful narration on top, the product section 6 aims at.
- **"Use" result (desktop job 514f, 21:57-21:59; read 21:59; record `docs/navsim_eval/results/narrating_driver_forced_default_2026-12-06.json`): it carries over.** With the default system's own 94% paths written into its answer, the narrating driver's "what" matches the forced path in 87.0% of the 2,000 dev-v2 items (longitudinal 90.1%, lateral 96.8%; 92.5% on its own paths). It gives a reason in 279. So the default system (91.43 / 156 on the NAVSIM test) can keep its driving and get a narration from this 0.8B, at the cost of a second 0.8B pass per step (prefill plus about 10 tokens).
- **The line's use (desktop job 512e, 21:21-21:44; read 21:49; record `docs/navsim_eval/results/narrating_driver_line_edit_2026-12-06.json`): the driver reads the line, weakly.** Every dev-v2 line was replaced, and the paths compared with those under the reasoner's own lines.

  | Every line replaced by | Mean change of the 4-s distance | Paths changed by more than 1 m | Narration "what" changed | Narration "why" changed |
  |---|---|---|---|---|
  | "nothing notable." | +0.04 m | 53 of 1,999 (36 longer, 17 shorter) | 73 | 105 |
  | "car ahead braking." | -0.45 m | 218 (210 shorter, 8 longer) | 161 | 117 |

  - In the 388 scenes whose own line said a car ahead is braking or stopped, "nothing notable" lengthens the path by only 0.24 m on average (by more than 1 m in 29). The line moves the path a little; the image decides most of it.
  - Its reasons partly come from the image, not only the line: told "nothing notable", it still names a car ahead stopped (73) or braking (62) as the reason.
  - This is consistent with the score: the lines change about 3-10% of paths by more than a metre and do not change PDMS or collisions measurably (above).
- **The narration's "what" against the executed path (CPU, from the stored dev answers; read 21:20; record `docs/navsim_eval/results/narrating_driver_narration_what_2026-12-06.json`): faithful to the driver's own path.**
  - **With the reasoner's line (the deployed setting):** 1,999 of 2,000 answers narrate.
    - The "what" matches `narr_what.describe` of the driver's own path in 92.5% of answers (longitudinal 95.6%, lateral 96.7%). It matches the logged human path in only 64.8%, so it describes what this driver does, not what a human would do.
    - The main errors are "slow down" or "speed up" said where its own path holds speed (26 each).
    - A reason is given in 303 answers: 169 repeat the instructor's line, 134 name something else.
  - **Without a line it never narrates** (0 of 2,000). Training paired narration with the `Instructor:` line, since only the labelled 10% had both. A narrator that works without the reasoner needs narration on samples without a line too.
  - Still registered: the "why" by N1's masking test, and the line-editing test (change "car ahead braking" to "nothing notable" and measure the path's change). Both need the GPU, which is free.
- **The like-for-like path writer result (desktop job 511n, 15:16-21:08; read 21:19; record `docs/navsim_eval/results/narrating_driver_chain_2026-12-06.json`): no better than H1's, so no NAVSIM test.**

  | navdev_all at 94%, H1's C6 + RL6 recipe (`avg_3000_5000`) | PDMS | Collision scenes | Against H1's own run (paired, 95% drive interval) |
  |---|---|---|---|
  | On H1's features | 85.78 | 50 | |
  | On the narrating driver's features, with the reasoner's lines | 85.30 | 61 | -0.48 (-2.02 to +0.89); +11 collision scenes (-3 to +27) |
  | The same, without lines | 85.20 | 62 | -0.57 (-2.00 to +0.82); +12 (-2 to +27) |
  | The default (reference: a longer lineage) | 88.07 | 40 | |

  - Lines minus no lines: +0.09 PDMS (-0.17 to +0.39), one fewer collision scene.
  - The C6 path writer on the driver's features also fits dev slightly worse (ADE 0.763 against 0.739 m at epoch 10).
  - **Reading:** adding the reasoner's lines and narration to 10% of the training data did not give the driver better features for driving, and the lines themselves add nothing at test time. The reasoner sees what one frame shows, and the driver already sees that.
  - **What remains of section 6:** the narration itself, how accurate it is (registered: its "what" against the executed path, and its "why" by masking). That is separate from the score.

