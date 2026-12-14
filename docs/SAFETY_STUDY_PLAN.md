# Safety study: do single-camera planners avoid collisions only by slowing down? [agreed, 2026-12-12]

**Approved by the researcher 2026-12-12 ("I approve the plan").** Order: WP4c (the probe) first, as §8 says; WP1 and WP2 beside it; WP3 after WP4c. §7's questions remain open; until answered, the plan's defaults hold (released weights only; NAVSIM v1 primary, v2 where reported; explainability separate).

The research direction after the explainability work (paused 2026-12-11; report: local
`navsim_demo_renders/explainability_report_2026-12-11.html`, plans `docs/NARRATION_PLAN.md` N1-N16).

It answers Jiaru's question of 2026-12-08: "Almost everything that cut collisions did it by slowing down ... Is this indicating an inevitable trade-off between the safety with efficiency ...? Is this a common issue of current autonomous driving systems? If yes, can we avoid this issue by some further design?"

His reply (`correspondence/2026-12-11_jiaru_inline_reply_to_dec8.txt`): "there are indeed some existing empirical papers that claim their safety by some additional loss functions (or other heuristic designs) without solid analysis and proof. Therefore, if we can start from the current hypothesis and finally prove that all current methods (and any methods with the same paradigm, e.g., using only one camera with no lidar) are essentially slowing down everywhere, I believe this will be a valuable contribution. After that, if we can develop some methods (it can be simple but aligns well with the analysis), we will have a complete storyline."

**What "any methods with the same paradigm" requires:** an empirical sample cannot cover every method. The general part has to be an argument about **information**: what a planner cannot observe, no loss or reward can make it react to. WP4 carries it, and the empirical set (WP2-WP3) tests it.

**The paradigm must be drawn by information, not by camera count.** The top one-camera model, AR-WAM (94.0, V), reads 4 past frames, from which the car ahead's motion is observable in principle. So the precise claim is about planners that cannot observe the car ahead's motion (one frame, or history they fail to use).

Models with history are then the decisive test in WP3. Either they also sit on the curve, so the information is there but unused, or they leave it, which supports the cause. Both outcomes are publishable.

His suggested sequence is the frame: targeted literature survey → deeper analysis of the problem → better solution → targeted experimental verification.

Evidence marks as everywhere: **V** verified (our committed records or a primary source), **R** reported or snippet only, **D** derived.

## 1. The claim, in one paragraph

On NAVSIM, a single-camera planner's safety methods (extra losses, rewards, rules) reduce collisions mostly by driving slower everywhere, not by slowing where it is risky.
- **Test:** compare each method with its own base model slowed down uniformly to the same collision count. Almost none beats that.
- **Reason:** from one frame the model cannot tell whether the car ahead is braking or how fast the gap is closing. Under that uncertainty, hedging by slowing everywhere is the best plan for the score.
- **Fix:** giving the planner the car ahead's motion moves it off the slowing curve. We show this with oracle motion (done) and then try to recover that motion from the camera alone.

## 2. What we already have (our runs, NAVSIM test unless noted)

| Evidence | Result | Where | Mark |
|---|---|---|---|
| The slowing curve of the default system | 100% → 94% speed: 218 → 156 collision scenes, PDMS 90.94 → 91.43 (B0); the full curve on Anvil | `docs/navsim_eval/results/default_speed_curve_anvil_2026-12-03.json`, `docs/CONTEXT_PLAN.md` | V |
| Collision-aware RL (step B) | below the curve at matched collision counts: B2 −0.23 (−0.48 to +0.04) at 142 scenes, −0.33 (−0.61 to −0.05) at 120; B1 −0.31 to −0.53 | `docs/RL_PLAN.md` step B, STATUS Dec 2 | V |
| Collision-first RL (step E) | learns to slow down; E3 123 scenes at 90.58, 104 at 90.26 — on the curve, not above | `docs/RL_PLAN.md` step E | V |
| Past frames (D2), the small CNN over frames (step H), camera probes | no gain, or on the curve | `docs/RL_PLAN.md` steps D2/H, `docs/CONTEXT_PLAN.md` | V |
| Lidar car-ahead guard (it14), given the car ahead's motion | **off the curve:** 98 scenes at 91.64; at about 110 scenes 91.35 against the speed step's 118 at 90.93 | `docs/CONTEXT_PLAN.md` iterations 12-14 | V |
| Where the default collides | mostly the car ahead in our lane, late in the plan (2.8-3.9 s), closing on a slower or stopped vehicle | `docs/RL_PLAN.md` | V |
| A hand-cued branch on navdev | its slowing beat blanket slowing at matched collisions (18-20 against 35 at 90%), but it read the cue as "slow down" (shuffled control) | `docs/CONTEXT_PLAN.md` iteration 3 | V |

The method to measure "off the curve" (matched collision counts, paired drive-bootstrap intervals) exists: `navtest_summary.py`, RL_PLAN's matched comparison.

## 3. Definitions (fixed before any new run)

- **Slowing curve of a model:** its own plans time-scaled to s = 100, 97, 94, 91, 88, 85, 80% (`speed_pick.slow_path`: same path, slower), each scored on navtest. It gives a curve of (collision scenes, PDMS, ego progress).
- **Matched gap:** method M against its base B slowed to M's collision count, interpolated on B's curve. Measured as ΔPDMS and Δprogress, with a paired 95% drive-bootstrap interval.
  - M is **above the curve** if the ΔPDMS interval is above 0; **on the curve** if it contains 0; **below** otherwise.
- **Targeting index (the second measure):** does M slow where it is risky, or everywhere? Per scene, the slowdown is 1 − progress(M) / progress(B) along the plan.
  - Scenes are split by risk from the recordings (used only to measure):
    - **risky:** the car ahead brakes or the gap closes within 4 s (time to contact under 4 s at any point);
    - **calm:** no road user within the planned path's corridor.
  - Index = mean slowdown in risky scenes / mean slowdown in calm scenes. Uniform slowing scores 1. The lidar guard is the reference for a method that knows the risk.
- **Representative set:** "all methods" cannot be proven. The claim covers the methods whose weights are released, plus ours, with the selection rule written down (§4).

## 4. Work packages

**WP1. Survey (1 week; literature, no GPU).**
- **Scope:** NAVSIM (v1 navtest, v2 where relevant) methods that claim fewer collisions or better safety sub-scores (NC, TTC, DAC) through an extra loss, reward, rule or post-processing.
- **For each:** base model and safety component; reported NC/EP/PDMS with and without it (their own ablation); camera only or not; weights and code released.
- **Candidates (AUGUstus 2610.16985 and DriveIK 2605.21061 verified in our Dec 4 survey; weights not yet checked):** AUGUstus (2B VLA, 3 cameras x 4 frames, GRPO), DriveIK (0.5B, 3 cameras), ReCogDrive (diffusion planner and its RL stage), AutoVLA (SFT and RL), AR-WAM (one camera, 4 past frames, RL on PDMS), and NAVSIM's camera-only baseline (Latent TransFuser).
  - Others to check: Hydra-MDP (rule-scored selection), DiffusionDrive, WoTE, the PDM-Closed rule planner as a non-learned reference.
- **Selection rule:** released weights that run on navtest from the front camera or their native sensors. Pairs where both the base and the safety version are released come first.
- **Deliverable:** `docs/SAFETY_SURVEY.md` (table with V/R marks) and the run list.

**WP2. The test on our models (2-3 days; scoring on Anvil CPU, data exist).**
- Slowing curves and matched gaps for every safety variant we trained (steps B, E, H, D2) and for the lidar guard. Targeting index for each.
- **Expected (D):** all on the curve with index near 1, except the guard (above, index well above 1).
- **Deliverable:** the first figure of the study: PDMS against collision scenes, curve and points.

**WP3. The test on published models (2-3 weeks; Anvil GPUs for inference).**
- Run each selected checkpoint on navtest. Build its own slowing curve by time-scaling its plans, the same post-processing for every model.
- For base/safety pairs: the matched gap. For single checkpoints: the slope of their own curve (how many PDMS points one collision scene costs) and their targeting index against a slowed copy of themselves.
- **Risks:** environments and weights may not reproduce their reported scores; we report reproduced against reported.
- **Deliverable:** the main table of the study.

**WP4. Why it happens (1-2 weeks; mostly analysis; its probe (c) runs first, see §8).**
- **(a) An information ladder with oracle inputs (recordings, measurement only).** The car-ahead guard is given progressively more:
  - position only (what one frame shows);
  - + speed;
  - + acceleration (braking);
  - + its future (perfect prediction).
  - Each gets its slowing curve and targeting index.
  - **Prediction (D):** position alone stays on the curve; speed and braking leave it. This shows the missing piece is motion, not perception.
- **(b) A toy model:** an expected-score argument for a plan under unknown lead braking (the score's collision penalty and progress term). It shows uniform slowing is optimal when braking is unobserved, and targeted slowing when it is observed.
- **(c) The single-frame ceiling:** a probe from the 0.8B's features predicting the car ahead's speed and braking (labels from the recordings). Measured on navdev against chance and against two frames.

**WP5. A camera-only method that fits the analysis (3-4 weeks; the risky step).**
- Recover the car ahead's motion from the camera frames NAVSIM gives the agent (current plus up to 3 past, at 2 Hz). Then use it as the guard uses lidar.
- **First candidate, with no learning:** time to contact from looming. Use the car ahead's detected box (RT-DETR, from N7) in the current and past frames. TTC ≈ box scale / rate of scale change; with the ground position from the fitted homography, the closing speed.
  - It needs no training, so it does not share the failure of learned past frames (D2, step H). Detection and homography exist from N7-N8.
- **Second candidate:** a small learned estimator of the closing speed from the two boxes and crops, trained with labels from the recordings.
- **Use:** the guard caps the plan behind the car ahead when TTC is short, as it14 does with lidar.
- **Test:** WP2's measures. Above the slowing curve, with a targeting index above 1, camera only.
- **Risk, stated now:** inside NAVSIM there is no re-planning, and late braking by the car ahead may not be visible 1.5 s before. The method may recover only part of the guard's gain; report that fraction.

**WP6. Write-up (2 weeks).**
- **Storyline:** the trade-off (WP2 and WP3); the cause (WP4); a design that escapes it (WP5); the limits (no re-planning, one camera, oracle against camera).

## 5. Decision points

1. **After WP1:** at least 4 methods with runnable released weights? If fewer, the claim narrows to "methods we could run". Say so in the title.
2. **After WP2-WP3:** does the representative set mostly sit on the curve? If some published methods sit clearly above it, the story becomes "which designs escape the trade-off, and why". It is still a contribution, with WP4 explaining the difference.
3. **After WP4(a):** if position-only information already leaves the curve, the explanation is not motion. Revisit before WP5.
4. **After WP5:** report the fraction of the oracle's gain recovered from the camera. A null result with WP4 still supports the main storyline.

## 6. Compute and data

- Scoring: Anvil CPU (cis220051), as now; slowing curves are post-processing plus scoring.
- Published-model inference: Anvil GPUs (navtest, about 12k frames per model). The 4090 for development.
- Recordings (boxes, speeds, accelerations) are used only to label risk and for the oracle ladder, never as inputs of the final camera method.
- Never train on navtest (NAVSIM rule).

## 8. Rigor: what can be proven, and how (added 2026-12-11, the researcher: "I'm not entirely sure if we are able to actually get the scientific rigor we need")

"All methods are essentially slowing down everywhere" cannot be shown by running methods. It can be proven as a **conditional statement**, plus a measured quantity, plus a pre-registered empirical test. There are three levels, each standing on its own.

**Level 1: our models (certain; mostly done).** Pre-registered matched comparisons with paired drive-bootstrap intervals (§2). This is descriptive evidence, not proof.

**Level 2: a statement that holds for every method in the paradigm (the core of the rigor).**
- **The argument:** a planner's plan is a function of its input I. Take two scenes that give the same I but differ in risk (in one the car ahead will brake, in the other it will not). Every method gives them the same plan. A method that cuts collisions in the risky one must therefore slow the calm one by exactly as much.
  - Within a set of scenes the input cannot tell apart, safety can only be bought by slowing all of them. This holds for any loss, reward or rule, because it is a property of the input, not the training.
- **Making it quantitative:** inputs rarely make scenes exactly identical, so measure how well the input can tell risky scenes from calm ones.
  - Train the best classifier we can for "will the gap to the car ahead close dangerously within 4 s" (labels from the recordings).
  - One version reads one frame, one reads four frames, one reads the oracle state. Each is evaluated on navtest; its AUROC is the input's **risk discriminability**.
  - Derive the bound: a planner whose risk discriminability is A can concentrate its slowing on risky scenes at most as much as a classifier with AUROC A allows. So the targeting index has a ceiling g(A); the derivation is part of WP4(b).
- **The falsifiable prediction:**
  - every single-frame method's targeting index lies below g(A_single);
  - methods with four frames may reach up to g(A_four);
  - the oracle guard is near g(A_oracle).
  - If a single-frame method beats its bound, the argument is wrong. It is a real test.
- **Limits:**
  - g depends on the best classifier we can train. A better one raises the ceiling, so the bound is "at least as tight as our best probe allows". It is stated with that caveat and checked with several probe architectures.
  - The bound is on targeting. The PDMS cost then follows from the scorer's trade between collisions and progress.

**Level 3: published methods (as complete as released weights allow).** The same measures on the checkpoints we can run (WP3). They test the prediction across designs, rather than define the claim.

**Threats to validity, and the answer to each:**

| Threat | Why it matters | Answer |
|---|---|---|
| The scorer, not the planner | NAVSIM v1 replays other agents without reaction and scores one plan, so slowing may pay because the log's car ahead brakes regardless | Scope the claim to NAVSIM's protocol; repeat on v2 (EPDMS) where models report it; state it as "under open-loop, non-reactive scoring" |
| How "slowing" is defined | time-scaling keeps the path; a method might shorten it differently | the matched curve is built from each model's own plans; report path-geometry change separately |
| Risk labels | thresholds for "dangerous closing" are arbitrary | pre-register one definition; report a sensitivity sweep (TTC 2, 3, 4 s; braking 1, 2, 3 m/s²) |
| Reproduction of published models | checkpoints may not reach their reported scores | report reproduced against reported; include only those within 1 PDMS, or flag them |
| Power | collisions are 1-2% of scenes (about 150-250 on navtest) | drive-level bootstrap as before; past intervals were about +-0.25 PDMS at matched collisions, enough to separate the lidar guard (+0.4) from the curve; a power check per model before running |
| Many comparisons | many models and measures | two primary endpoints fixed now (matched ΔPDMS; targeting index), the rest secondary |
| History models | the paradigm's boundary | defined by information (§1), tested directly by D4 (our four-frame model) and AR-WAM |

**Verdict on feasibility:** Level 1 is done. Level 3 depends on which weights are released (WP1 answers this in a week). Level 2 is the part that answers Jiaru's "any methods with the same paradigm", and it is feasible: a short derivation plus three probes on data we have. Its strength depends on how low single-frame risk discriminability turns out. If one frame already predicts the risk well (AUROC near 1), the argument has no force, and the study's claim becomes "methods do not use information they have". That is still testable, but a different paper. **So the probe (WP4c) runs first, before WP3's expensive runs:** it decides which storyline the data support.

## 9. WP4c registration: the single-frame ceiling probe (registered 2026-12-12, before any probe result)

**Risk label** (`pilot_sft/heads/risk_labels.py`, tests `tests/data/test_head_risk_labels.py`; recordings only, never an input).
- **Setup:**
  - The ego "keeps going": its speed at t = 0, held, along its logged path (the path extended straight beyond 4 s).
  - The car ahead at each 0.5-s step of 0-4 s: the nearest vehicle whose centre is within 1.8 m of that path and 0-40 m ahead of the keep-going ego. A cut-in counts.
- **Risky:** its time to contact falls under 4 s, or it brakes at ≥ 2 m/s² over some 1-s window.
- **Calm:** no vehicle, bicycle or pedestrian in that corridor during 0-4 s.
- **Sensitivity:** the raw minimum TTC and peak braking are stored per scene, for the sweep (TTC 2, 3 and 4 s; braking 1, 2 and 3 m/s²).
- **Check on 300 navdev_all scenes:** 35 risky (11.7%), 183 calm. 12 of the 35 risky have a stopped car ahead at t = 0.

**Readers** (`pilot_sft/heads/risk_probe.py`, tests `tests/data/test_head_risk_probe.py`). All are trained on iteration 4's pool: 24,000 training scenes outside the 0.8B's training view, with held-out logs used to choose the save. **None is trained on navtest.**
1. **One frame:** H1's stored features (layers 12/18/24) plus the ego vector, with `lead_probe.py`'s attention-pooled network.
2. **Three frames:** the current frame plus 0.5 s and 1.0 s earlier, each run through the 0.8B on its own (layer 18; iteration 10's features), plus the ego vector. Its control is one frame on the same layer.
3. **Four frames (D4):** D4's own features, once D4's chain has built them.
4. **Ego only:** the ego vector alone, with gradient-boosted trees (control: what needs no camera).
5. **Oracle state:** the ego vector plus the recorded car ahead at t ≤ 0 (present, distance, speed, acceleration), with gradient-boosted trees.

**Measures:**
- **Primary:** navtest AUROC of each reader for the risk label, with the drive-level bootstrap 95% interval; each reader minus one frame, paired. navdev_all is secondary.
- **Kept per scene:** each reader's probabilities, for the g(A) bound (WP4b) and the targeting index (WP2).
- **Interpretation, fixed now (D, for §8):**
  - One-frame AUROC ≤ 0.80 with the oracle state ≥ 0.90: the information argument has force. The input limits targeting, and the study proceeds as planned.
  - One-frame AUROC ≥ 0.90: one frame already separates risk. The claim becomes "methods do not use information they have" (§8), and the researcher is told before WP3.
  - In between: reported as measured, with the bound computed.
- **Caveat:** "the best reader we can train" is a lower bound on what the input holds. The plan's answer: more than one architecture per input (attention probe; a probe on another layer), with the highest AUROC taken.

### 9.1 WP4c result (2026-12-12 04:55, desktop job 549a)
Labels: navtest 12,146 scenes, 3,830 risky (31.5%), 5,471 calm. Probe pool 22,638 scenes (labelled on Anvil CPU: the desktop holds only 37 of the pool's logs), 1,403 risky (6.2%). navdev_all 1,990 scenes, 239 risky (12.0%). Results file: `docs/navsim_eval/results/safety_wp4c_navtest_2026-12-12.json` (V, measured; drive bootstrap, 1,000 resamples).

| Reader | navtest AUROC | 95% interval | minus one frame (paired) |
|---|---|---|---|
| One frame (H1 L12/18/24 + ego) | **0.878** | 0.853-0.898 | - |
| One frame, layer 18 (control) | 0.851 | 0.825-0.874 | -0.027 (-0.035 to -0.020) |
| Three frames, layer 18 | 0.847 | 0.821-0.867 | -0.031 (-0.041 to -0.023) |
| Ego only (trees) | 0.789 | 0.771-0.805 | -0.089 (-0.110 to -0.063) |
| Oracle state (ego + recorded car ahead, trees) | 0.852 | 0.832-0.866 | -0.026 (-0.047 to -0.004) |

Reading against the registration:
- **One frame lands "in between" (0.878, interval below 0.90).** By the registered rule it is reported as measured. It is not ≥ 0.90, so the rule does not require stopping before WP3.
- **The registered "force" condition fails on the oracle side:** the oracle state reaches 0.852, below one frame, not ≥ 0.90. So the recorded present state of the car ahead is not a ceiling over what one camera frame gives. What the readers miss (AUROC 1 - 0.88) is mostly what happens after t = 0 (braking, cut-ins), which no reader of the present can see. (D)
- **Three frames add nothing at layer 18** (0.847 vs one frame at layer 18, 0.851; that pair was not bootstrapped directly). This is iteration 10's per-frame features, not D4; D4's own reader is still to run.
- **Ego only already reaches 0.789.** The label leans on the ego's own speed (time to contact uses it). Camera information adds about 0.09 on top. (D)
- Not yet done (registered): the second probe architecture, the label sensitivity sweep (TTC 2/3/4 s, braking 1/2/3), D4's four-frame reader, the g(A) bound.

### 9.2 WP4c follow-ups (2026-12-12 08:05, desktop job 549b; registered in §9)
Results file: `docs/navsim_eval/results/safety_wp4c_followups_2026-12-12.json` (V, measured; drive bootstrap, 1,000 resamples).

**Second probe design** (each input's tokens mean-pooled, then an MLP; the registered rule takes the higher of the two designs per input):

| Input | Attention probe | Mean-pooled probe | Best |
|---|---|---|---|
| One frame, layers 12/18/24 | 0.878 (0.853-0.898) | **0.894 (0.871-0.912)** | 0.894 |
| One frame, layer 18 | 0.851 | 0.877 (0.852-0.898) | 0.877 |
| Three frames, layer 18 | 0.847 | 0.887 (0.861-0.906) | 0.887 |

- Three frames minus one frame, same layer, paired: attention -0.004 (-0.014 to 0.004); mean-pooled **+0.010 (+0.003 to +0.016)**. Past frames add at most about 0.01 AUROC.
- The best one-frame reader is 0.894; its interval reaches 0.912. By the registered point rule it is still "in between", but at the edge of "≥ 0.90".

**Label sweep** (one frame = attention probe; each label retrained on the pool; navtest risky counts 3,327-4,056 of 12,146):

| TTC < | braking ≥ | one frame | ego only | oracle state |
|---|---|---|---|---|
| 2 s | 1 | 0.871 | 0.744 | 0.817 |
| 2 s | 2 | 0.817 | 0.705 | 0.832 |
| 2 s | 3 | 0.777 | 0.725 | 0.824 |
| 3 s | 1 | 0.868 | 0.758 | 0.833 |
| 3 s | 2 | 0.864 | 0.709 | 0.823 |
| 3 s | 3 | 0.858 | 0.737 | 0.822 |
| 4 s | 1 | 0.857 | 0.764 | 0.841 |
| 4 s | 2 (registered) | 0.878 | 0.789 | 0.852 |
| 4 s | 3 | 0.871 | 0.794 | 0.864 |

- The oracle state stays below 0.90 for every label (0.817-0.864), so the registered "force" condition fails everywhere.
- One frame beats the oracle in 7 of 9 labels. The oracle is ahead only for the strictest contact labels (TTC < 2 s with braking ≥ 2 or 3), by 0.015 and 0.047.
- Reading (D): what one frame cannot see is not the present state of the car ahead; it is what happens after t = 0. The input-limit argument of §8 level 2 does not hold in the registered form. The one-frame input already separates risk about as well as a reader of the recorded present state.

### 9.3 WP2, first measure: the targeting index of our own variants (2026-12-12 ~10:00, interim)
`pilot_sft/heads/targeting_index.py`; results `docs/navsim_eval/results/safety_wp2_targeting_2026-12-12.json` (V, measured). Slowdown = 1 - plan length / base plan length; risky/calm = the WP4c label (§9; it uses the logged path's corridor, not the planned path's as §3 wrote: noted here, the label is the registered one). 12,112 navtest scenes (base plans under 1 m left out). Drive-bootstrap 95% intervals.

| Model | Base | Slowdown risky | Slowdown calm | Index |
|---|---|---|---|---|
| B0 at 94% (uniform, check) | B0 100% | 6.2% | 6.1% | 1.03 (1.02-1.03) |
| B0 at 90% (uniform, check) | B0 100% | 10.2% | 10.1% | 1.01 |
| Step B, B1 | B0 100% | 2.9% | 12.1% | **0.24** (0.20-0.31) |
| Step B, B2 | B0 100% | 6.6% | 12.6% | 0.52 (0.46-0.62) |
| Step E, E3 | B0 100% | 5.6% | 11.4% | 0.49 (0.44-0.55) |
| Step E, E1 / E2 | B0 100% | 0.1% / -0.5% | -0.5% / 3.2% | not defined (calm slowdown near 0) |
| Step H (CNN gate) | B0 94% | 1.8% | 0.1% | 13 (8-21) |
| Lidar guard it14 | B0 94% | 2.2% | 1.6% | 1.39 (0.84-2.56) |

Reading, interim (D):
- The RL safety rewards (B1, B2, E3) slow calm scenes about twice as much as risky ones: index well below 1. A caveat applies: in many risky scenes B0 already plans short (a stopped or slow car ahead), so there is less left to slow. A fix is in the next step: the same index on scenes where B0's own plan is not already short.
- Step H slows almost only in risky scenes (index 13), but its total slowing is small (1.8% in risky scenes).
- The lidar guard's index is not clearly above 1 (interval 0.84-2.56): its slowing reaches scenes our label calls calm. The guard reacts to objects the logged-path corridor does not include.
**Slowing curve of the base (B0, uniform time-scaling of its own plans; navtest, all 12,146 scenes; V):**

| Speed | 100% | 97% | 94% | 91% | 90% | 88% | 85% | 80% |
|---|---|---|---|---|---|---|---|---|
| Collision scenes | 220 | 182 | 156 | 142 | 136 | 129 | 118 | 104 |
| PDMS | 90.98 | 91.31 | 91.43 | 91.32 | 91.28 | 91.17 | 90.93 | 90.26 |
| Ego progress | 87.80 | 87.40 | 86.74 | 85.82 | 85.51 | 84.81 | 83.69 | 81.55 |

**Matched gaps** (`pilot_sft/heads/matched_gap.py`; each model against B0 slowed to its own collision count, a per-scene mix of the two neighbouring curve points; drive-bootstrap 95% intervals; `docs/navsim_eval/results/safety_wp2_matched_gap_2026-12-12.json`, V):

| Model | Collision scenes | PDMS | Matched B0 PDMS | Gap PDMS | Gap progress | Place |
|---|---|---|---|---|---|---|
| Step B, B1 | 159 | 90.72 | 91.41 | -0.69 (-1.0 to -0.4) | -2.27 | **below** |
| Step B, B2 | 141 | 90.96 | 91.31 | -0.36 (-0.6 to -0.1) | -1.42 | **below** |
| Step E, E3 | 152 | 90.81 | 91.40 | -0.59 (-0.8 to -0.4) | -1.59 | **below** |
| Step E, E1 | 205 | 91.27 | 91.11 | +0.15 (0.0 to 0.3) | +0.23 | on |
| Step E, E2 | 224 | 90.71 | - | - | - | more collisions than B0 at 100% |
| Step H (CNN gate) | 155 | 91.30 | 91.42 | -0.11 (-0.3 to 0.0) | -0.37 | on |
| B1 with the 94% step | 116 | 90.53 | 90.83 | -0.30 (-0.5 to -0.1) | -0.59 | **below** |
| B2 with the 94% step | 120 | 90.51 | 90.97 | -0.46 (-0.7 to -0.2) | -1.46 | **below** |
| E3 with the 94% step | 123 | 90.58 | 91.04 | -0.46 (-0.7 to -0.3) | -1.12 | **below** |
| Lidar guard it14 | 98 | 91.64 | (beyond 80%; 75% and 70% scoring, Anvil job 22673605) | | | above the curve's end |

Reading (D): every RL safety-reward variant buys its collision cut at a worse price than slowing the base uniformly. Each is below the curve, losing 0.3-0.7 PDMS and 0.6-2.3 progress against a slowed copy of B0 with the same collision count. Step H is no better than uniform slowing. Only the lidar guard, which knows where the car ahead is, beats the curve.
- Still to do: the guard's bracket (75/70%), and D2, which has no navtest predictions (GPU inference needed).

## 10. Stitched re-planning replay (requested by the researcher 2026-12-12 ~10:30; registered before any result)
**Question:** does the slowing that NAVSIM rewards stand in for re-planning? NAVSIM v1 scores one 4-s plan made at t = 0. Here the planner is asked again every k seconds, and only the first k seconds of each plan are driven.

**Loop (per scene; `pilot_sft/heads/replan_stitch.py`):**
1. At t = 0 the model gets its normal input and returns its 4-s plan (with its own speed step, e.g. 94%).
2. NAVSIM's own simulator (LQR tracker + bicycle model, `default_scoring_parameters.yaml`) drives the trajectory executed so far plus the current plan; the ego state at t = k is read from it.
3. At t = k the model is asked again:
   - the logged front-camera frame at t = k;
   - ego speed and acceleration from the simulation, not the log;
   - the four past poses: logged before t = 0, simulated after;
   - the logged driving command at t = k.
   The new plan is anchored at the simulated pose.
4. Repeat until 4 s. The executed pieces (the first k seconds of each plan) join into one 4-s trajectory, scored by the unchanged NAVSIM v1.1 scorer.

**Data limit (measured):** NAVSIM's test camera release holds images only around navtest scenes. 58% of the future slots at 0.5-3.5 s have a front image. **4,242 scenes (35%) have all seven**; this is the analysis set for every run. The full-navtest files keep each other scene's t = 0 plan, so the full-set number is diluted and is secondary.

**Runs:**
- **R0 (sanity):** k = 4 s, i.e. no re-plan. The stitched files must reproduce the existing navtest scores exactly.
- **R0b (input check):** re-query at t = 0 with the simulator's initial state in place of the logged status. Plans must match the original within a few cm.
- **R1:** the default (B0 with the 94% step on every plan) at k = 1.0 s and 0.5 s, and the base B0 at 100% at k = 0.5 s.
- **R2 (control):** k = 0.5 s with the t = 0 image fed again at every re-query (simulated status as in R1), for the default and B0 at 100%. This separates "new images help" from "re-planning from the new state helps".
- **R3 (after R1/R2):** the slowing curve under re-planning (each sub-plan time-scaled: 100/94/88%), then the variants and guard.

**Measures:** on the 4,242 scenes, collision scenes first (no at-fault-collision sub-score 0, as in all our reports; amended before any result), then PDMS and ego progress. Each run is paired against the same model's single t = 0 plan on the same scenes, with drive-bootstrap 95% intervals.

**Image drift:** at every re-query, the gap between the logged and the simulated ego (position, heading, speed) is stored. The primary analysis covers all 4,242 scenes. The secondary analysis keeps scenes whose gap stays under 2 m and 2 m/s, with the excluded count reported. Direction of the bias: a slowed ego is behind its logged pose, so the image shows the car ahead closer than it is, which pushes towards braking.

**Interpretation, fixed now (D):**
- **B0 at 100% re-planned every 0.5 s has collision scenes ≤ the default's single plan on the same scenes, at higher progress:** re-planning does the work the slowing did. This supports "single-plan scoring rewards slowing".
- **R1 ≈ R2:** the gain comes from re-planning from a new state, not from new images (one frame's information, consistent with §9.2).
- **Re-planning does not cut collisions:** the slowing is not explained by single commitment.

**Known limits:**
- Replayed traffic does not react; NAVSIM's not-at-fault rule still applies to rear-end hits.
- Images are from the logged pose.
- The scorer re-simulates the stitched trajectory from t = 0, so the junctions carry small tracking differences (logged per scene).

**Amendment, 2026-12-12 ~12:15 (before any valid result): where a re-query's plan is anchored.**
- **The first runs are invalid.** They anchored every re-query at the simulated pose, as registered (desktop job 550a; scores `replan-def94-k10/-k05`, `replan-b0-k05`, `-stale`; kept in `exp/heads/replan/anchor_sim_invalid`). They scored PDMS 54-58 at k = 0.5 s, against about 91 single-plan.
- **A model-free test** (300 analysis scenes, k = 0.5 s, NAVSIM's scorer) shows this is the machinery, not the model:

  | Plan at each re-query | Stitched PDMS | Single-plan PDMS |
  |---|---|---|
  | (a) The t = 0 plan, re-expressed | 91.62 | 91.62 |
  | (c) The logged human future, anchored where it lies in the world | 91.80 | 91.80 |
  | (b) The logged human future as the camera at t sees it, **anchored at the simulated pose** | **51.45** | 91.80 |
  | (f) The same, at the simulated position with the logged heading | 66.72 | 91.80 |
  | (d) The same, with the **hybrid anchor** | 89.80 | 91.80 |

  The camera shows the logged pose, so a plan is relative to that pose. Anchoring it at the simulated pose turns tracking errors the image cannot show (mostly heading) into a rotated path, compounding over 8 re-plans. The stitching and simulator themselves are exact (a, c).
- **New anchor** (`replan_stitch.hybrid_anchor`): the logged pose's heading and lateral position, moved along its heading to the simulated along-track position. The simulated speed (a slowed ego) carries over; lateral and heading drift do not.
- **Its remaining cost**, measured with human plans (d): about 2 PDMS, all in the time-to-collision sub-score (0.94 vs 0.997); collisions, drivable area and progress match. `replan_oracle.py` measures this floor on all 4,242 scenes at 100% and 94% (Anvil job 22675265).
- **Reporting:** each stitched model result is reported next to that floor, as stitched minus single for the model against stitched minus single for the human plan.
- **Model reruns:** desktop job 550b.

**Method checks, 2026-12-13 (model-free, the logged human's own future as the plan):**
- **Scoring the driven path instead of the stitched plan fails.** NAVSIM's scorer runs its own tracker on whatever it is given. The human plan driven once from t = 0 (no re-planning) and its driven poses scored: 80.6 against 90.7 (100 scenes). Restarting the simulator mid-way is sound: driving the human path in eight pieces gives 81.7 against 80.6 in one. So the scored trajectory must be the stitched plan pieces (`replan_stitch.py`, loop "reference").
- **The replay's own cost (floor) with the hybrid anchor**, all 4,242 analysis scenes (`replan_oracle.py`):

  | Re-plan every | Speed | Human single PDMS | Human stitched PDMS | Collision scenes, single / stitched |
  |---|---|---|---|---|
  | 0.5 s | 100% | 90.61 | 88.54 | 2 / 8 |
  | 0.5 s | 94% | 89.54 | 87.63 | 0 / 14 |
  | 1.0 s | 100% | 90.61 | 89.58 | 2 / 3 |
  | 1.0 s | 94% | 89.54 | 88.50 | 0 / 3 |

### 10.1 Results (2026-12-13; hybrid anchor, stitched-plan loop; `docs/navsim_eval/results/safety_replan_stitched_2026-12-13.json`, V)
Each run is compared with the same model's single t = 0 plan on the 4,242 analysis scenes. "Floor-adjusted" subtracts, per scene, the human plan's own stitched-minus-single change at the same interval and speed. Drive-bootstrap 95% intervals.

| Run | Collision scenes, run / single | PDMS, run / single | Floor-adjusted d PDMS | Floor-adjusted d collision scenes | Floor-adjusted d progress |
|---|---|---|---|---|---|
| Default (94%), re-plan every 1.0 s | **18 / 36** | 90.25 / 90.85 | **+0.44 (-1.0 to 2.1)** | **-21** (-0.9 to -0.0 % of scenes) | -3.4 |
| Default (94%), every 0.5 s | 50 / 36 | 86.49 / 90.85 | -2.45 (-3.8 to -1.1) | 0 (-0.6 to 0.6 %) | -7.1 |
| **B0 at 100%, every 1.0 s** (added Dec 13, 21:50) | **30 / 60** | 89.65 / 90.11 | **+0.57 (-0.6 to 2.0)** | **-31** (-1.2 to -0.3 %) | -1.6 |
| Default, every 1.0 s, stale t = 0 image (added Dec 13) | 178 / 36 | 80.13 / 90.85 | -9.68 (-11.7 to -8.0) | +139 | -9.4 |
| B0 at 100%, every 0.5 s | 54 / 60 | 85.83 / 90.11 | -2.21 (-3.4 to -0.8) | -12 (-0.8 to 0.3 %) | -4.1 |
| Default, every 0.5 s, stale t = 0 image | 278 / 36 | 79.32 / 90.85 | -9.62 (-12.3 to -7.3) | +228 | -11.5 |
| B0 at 100%, every 0.5 s, stale image | 388 / 60 | 74.31 / 90.11 | -13.73 (-16.4 to -11.5) | +322 | -12.0 |

Both re-planned (raw, no floor needed):
- **Live minus stale image, 0.5 s:** default +7.17 PDMS (5.1 to 9.6) and 50 vs 278 collision scenes; B0 +11.52 (9.2 to 14.1) and 54 vs 388.
- **B0 at 100% minus the default at 94%, both every 0.5 s:** collision scenes 54 vs 50, PDMS -0.66 (-1.2 to 0.0), progress +2.6. With single plans the same 6% slowing buys 24 collision scenes on these scenes (60 vs 36); re-planned, it buys 4.

**The registered key test, at 1.0 s (added 2026-12-13 21:50; `docs/navsim_eval/results/safety_replan_k10_2026-12-13.json`, V):** B0 at 100% re-planned every 1.0 s against the default's single plan (94%) on the same scenes. Collision scenes 30 vs 36: floor-adjusted -7 (-0.7 to 0.4 % of scenes, includes 0). PDMS floor-adjusted -0.17 (-1.3 to 1.0); progress -0.3 (raw 85.34 vs 85.46). So at full speed, re-planning matches the slowed single plan on collisions, PDMS and progress. On collisions it falls short of "≤" only within noise, and "higher progress" is not met.
- **Live minus stale image, 1.0 s:** default 18 vs 178 collision scenes, PDMS +10.13 (8.6 to 12.0).
- **The 94% step under 1-s re-planning:** default 18 vs B0 at 100% 30 collision scenes (raw PDMS 90.25 vs 89.65). Single plans: 36 vs 60. At 1.0 s the slowing still buys 12 scenes, half of its single-plan effect; at 0.5 s it bought 4.
- **Full navtest (subset re-planned, other scenes keep the t = 0 plan):** B0 100% re-planned 190 collision scenes / 90.82 PDMS, against the default's 156 / 91.43.
- Low drift (2,778 scenes): B0 100% re-planned 9 vs the default's single 11 collision scenes, PDMS +0.40 (-0.9 to 1.6).

Secondary (low drift: logged-vs-simulated gap under 2 m and 2 m/s at every re-query). At 1.0 s, 3,036 scenes: collision scenes 7 vs 21, PDMS 91.12 vs 91.08. At 0.5 s, 2,396 scenes: 19 vs 15, -3.98 PDMS. Same direction as the primary.

Reading (D), against the registration:
- **Re-planning every second halves the default's collisions at unchanged PDMS** (floor-adjusted -21 scenes, interval excluding 0). Progress is 3.4 lower. A single committed plan leaves collisions that a re-plan one second later avoids.
- **The slowing matters far less once the model re-plans:** at 0.5 s, the 6% speed cut buys 4 collision scenes instead of 24. This supports the claim that slowing stands in for re-planning. The registered key test (B0 at 100% re-planned against the default's single plan) is still open: at 0.5 s B0 re-planned has 54 vs 36, so not met there, but 0.5 s carries the largest replay cost (+6 to +14 artifact collision scenes, -2 PDMS). B0 at 100% re-planned every 1.0 s runs next (desktop job 548a5, with the 1.0 s stale-image control).
- **New images carry the benefit** (R2): re-planning from the new state with the old image is far worse than not re-planning at all. The gain is not "re-planning from a new state" alone. This contrasts with §9.2, where one frame already separated risk about as well as the recorded state: the new frames show what happened after t = 0, which §9.2 found is what the readers miss.
- **Every 0.5 s is worse than every 1.0 s**, beyond the replay's measured cost: progress drops 7 points. A likely cause (D, untested) is the image-pose mismatch along the road. A slowed ego is behind its logged pose, so the image shows the car ahead closer than it is, which pushes towards braking; more re-queries compound it.

## 7. Open questions for the researcher

- Is the representative set (released weights only) acceptable as the scope of the claim?
- NAVSIM v1 only, or also v2 (EPDMS) where the published models report it?
- Should the explainability results (the driver's own reasons, verified in post) appear as a side section ("the planner names the car ahead it slows for"), or stay separate?
