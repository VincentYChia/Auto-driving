# Next ideas: progress and collisions (logged 2026-12-15)

Three ideas from the researcher, with what the data says about each. **Nothing here has been trained.** Numbers come from [human_progress_v1hard_2026-12-15.json](navsim_eval/results/human_progress_v1hard_2026-12-15.json) unless another source is linked. "Expectation" marks a guess.

**Why progress.** The default system (91.43 PDMS on navtest) loses 8.6 points:

| Cause | Points lost |
|---|---|
| Progress | **4.3** |
| Scenes at zero (collision or off-road) | **2.9** |
| Time to collision | 1.4 |

## Summary

| Idea | Verdict | Next step |
|---|---|---|
| 1. Train only on high-progress frames | Enough data, but it removes the scenes that teach waiting | Test dropping *failed* recordings instead |
| 2. RL for progress, collisions disqualify | Close to what the reward already does | Only worth it together with idea 3 |
| 3. A learned front-collision warning | **Highest ceiling; do first** | Predict when *our own plan* will fail, then slow only there |

## Idea 1. Train on the high-progress frames only

### The breakdown
Progress of the recorded human path on the v1-hard training frames. 222,392 of 236,133 frames could be scored; the other 13,741 have no NAVSIM scoring cache.

| Progress at least | All frames | Share | Safe, and not a trivially short scene* | From navtrain | From our extra hard frames |
|---|---|---|---|---|---|
| 50 | 199,579 | 90% | 172,367 | 96,319 | 103,260 |
| 60 | 191,304 | 86% | 164,178 | 92,388 | 98,916 |
| 70 | 177,738 | 80% | 150,759 | 84,669 | 93,069 |
| 80 | 152,120 | 68% | 125,404 | 69,785 | 82,335 |
| 85 | 134,208 | 60% | 107,707 | 60,256 | 73,952 |
| **90** | **115,694** | 52% | **89,438** | 50,737 | 64,957 |
| **95** | **99,539** | 45% | **73,549** | 43,216 | 56,323 |
| 99 | 88,837 | 40% | 63,011 | 38,535 | 50,302 |
| 100 | 86,481 | 39% | 60,705 | 37,557 | 48,924 |

*No collision, on the road, time to collision passed, and NAVSIM's reference drives more than 5 m. Below 5 m NAVSIM gives any safe plan 100.

Mean progress: 81.7 overall, 87.9 in navtrain, 76.9 in the extra hard frames.

### What it means
- **There is enough data.** Progress of 90 or more leaves 89,438 useful frames, close to navtrain's size.
- **High progress is mostly a property of the scene, not of good driving.** Frames at 100 have a median speed of 3.4 m/s, and the reference drives only 12 m in them.
- **Low-progress frames are often the human waiting:** for a car, a turn or a crossing. Our remaining collisions are in such scenes; 18 of 40 on the dev set start below 1 m/s. Removing them would remove the examples of yielding.
- **The model already out-drives the human there.** On navtest scenes where the human's progress is 60-70, the model averages 72.
- **Expectation:** more speed, more collisions, no PDMS gain.

### A better version: remove the failed recordings
In 23% of the extra hard frames the recorded path itself scores under 80 (navtrain: 0.1%). It leaves the mapped road in 8.4% and collides in 1.6%. NAVSIM's authors drop such frames, mainly as labelling errors. We trained on all 29,000 or so.

- **1a. Drop them and repeat the supervised run.** One change, same recipe, about 13% fewer frames. Compare at equal updates.
- **1b. Better targets instead of fewer frames.** Keep each frame, but use the best-scoring of the human path at 100, 105, 110 and 120% speed. On frames that pass NAVSIM's filter this lifts the target from 95.0 to 97.3 PDMS. The cheapest place to try it is RL's imitation term, which now pulls towards the plain human path.
- **Caution for 1b:** the best speed is chosen with knowledge of the future. The model can only learn the part that is visible in the image.

## Idea 2. RL for progress, with collisions as disqualifiers

### What has been tried
- **The current reward already does this.** PDMS = no-collision x on-road x (5 time-to-collision + 5 progress + 2 comfort) / 12. A collision with a moving road user scores 0.
- **Stronger disqualification was tried three times** (B1, B2, E3; [report 05](reports/05_rl_speed_and_past_frames.md)). All three scored 0.4-0.7 PDMS *below* simply slowing the plain model to the same number of collisions. They slowed calm scenes more than risky ones ([report 08](reports/08_safety_study_and_replanning.md)).
- **More plain RL made the model faster, not better on new scenes.** B0 at full speed had 58 dev collision scenes, against 43 before.

### Why pushing progress alone should fail
- **A small speed-up is a bad trade, even for the human path.** At 105% speed, 59% of scenes improve a little and 1.3% get worse, yet the average falls from 95.04 to 94.94. At 120% it falls to 92.86.
- **RL rarely sees its own mistakes.** It trains on scenes the model has already learned: 185 collisions in 101,466 scenes (0.2%), against about 1.3% on navtest.

### The version worth running
- **2a. Run RL on scenes the model has not seen,** so that collisions happen during training. About 250,000 frames of the trainval pool are outside v1-hard. They need scoring caches (CPU) and stored features (GPU). They are also easier on average, so they should be screened for failures first.
- **2b. Raise the progress weight only for a system that has idea 3's warning.** The warning supplies the caution, and RL supplies the speed.
- **Stop rule:** it must beat the plain model's slowing curve at the same collision count. Otherwise it has only changed the speed.

## Idea 3. A learned front-collision warning from past frames and telemetry

### The ceiling is high
B0's existing navtest scores at ten speeds, choosing the best speed per scene **with the answer known** (post hoc, description only):

| | PDMS | Progress | Collision scenes | Off-road scenes |
|---|---|---|---|---|
| Default: 94% everywhere | 91.43 | 86.74 | 156 | 193 |
| Perfect choice between 100% and 80% | **93.89** | 89.38 | 92 | 128 |
| Perfect choice among ten speeds | **94.68** | 89.93 | 67 | 90 |

- **Full speed is already best, or tied, in 11,232 of 12,146 scenes.** We slow all of them to protect about 900.
- **The trade is very uneven.** Slowing to 80% helps in 641 scenes, by 55 points on average. It hurts in 8,457, by 5 points. A warning can therefore be wrong often and still pay.

| A warning that catches | and falsely slows | Estimated PDMS |
|---|---|---|
| 30% of the scenes that need it | 2% of the others | 91.8 |
| 50% | 5% | **92.3** |
| 50% | 10% | 92.1 |
| 70% | 10% | **92.7** |

These estimates assume that misses and false alarms fall at random. In practice the worst scenes are probably the hardest to catch.

### What has been tried
- **A small network on three past frames plus the ego state (step H)** is very close to this idea. It copied a rule based on the recorded road users. Its holds were 58% right and caught 45% of the rule's. On navtest it changed nothing: 155 collision scenes against 156.
- **Measuring the car ahead's speed from the camera** reached about 1 m/s error. The rule needs about 0.3 m/s.
- **But one frame does separate risky scenes well:** AUROC 0.89 on navtest.

### The version worth running
**Do not imitate lidar, and do not estimate speeds. Predict directly: "will this plan fail, and would slowing fix it?"**

- **Label:** NAVSIM's own score of our plan at 100% and at 80%. This also covers off-road and near-collision cases, which a front-collision detector would miss.
- **Input:** the model's stored features, the ego state and past poses, and the plan itself. Add past frames as a second arm; they have added little so far.
- **Training scenes:** frames the model was *not* trained on. On its own training scenes it almost never fails.
- **Use:** drive at 100%, and drop to 80% only when the warning fires.
- **Checks, in order:**
  1. *Recall at 5% false alarms on held-out drives.* Below about 30%, stop.
  2. *The dev split against the fixed 94%.*
  3. *navtest, once.* Step H passed the dev split and still failed navtest, so the dev result alone is not enough.
- **Main risk:** the warning reads the same image as the planner, so it may miss the same things. Check 1 tests this cheaply.

## Recommended order

| Order | Run | Why |
|---|---|---|
| 1 | Idea 3, check 1 | Highest ceiling; a small network; can fail early |
| 2 | Idea 1a: drop failed recordings | One clean change; also a publishable data result |
| 3 | Idea 1b: better targets in RL's imitation term | Cheap, and reuses the existing RL recipe |
| 4 | Idea 2: more progress in the reward | Only if idea 3 works |

**How they fit together:** drive at full speed by default, and slow down only when there is a reason. Idea 3 gives the reason; ideas 1 and 2 raise the default. It also links to explainability, because a warning that fires is a reason the system can state.

## Method notes
- Tools: [human_progress.py](../pilot_sft/heads/human_progress.py) (scores), [human_progress_summary.py](../pilot_sft/heads/human_progress_summary.py) (tables). The per-frame scores are on the cluster under `~/xv/human_progress/train.jsonl`.
- Each path is scored alone with NAVSIM v1.1's own scorer. Check: in navtrain, which NAVSIM already filtered, 99.8% of frames pass the filter again and no recorded path collides.
- The navtest oracle must not be used to choose anything. Thresholds come from held-out training drives.
