# 02. Training data and evaluation protocol

**Scope.** This report describes the data used to train the 0.8B and 2B driving models (where it comes from, how samples are selected and cleaned, every set that was built, the exact prompt and target text) and how every model was scored (NAVSIM v1.1, the held-out dev splits, confidence intervals, sanity checks, leakage checks). Training results are in [03_supervised_finetuning.md](03_supervised_finetuning.md).

**Status.** Finished. The sample-ID lists of every set are committed. The images and per-frame tables are not in the repository.

**Number format.** PDMS is shown x100. ADE / FDE are the mean / final displacement error in metres over 8 points, 0.5 to 4.0 s after the current frame.

## 1. Key facts

| Item | Value |
|---|---|
| Source | nuPlan, through OpenScene v1.1 (2 Hz), `trainval` part only; 1,310 logs, 100.3 h, 4 cities |
| Frames in the source / with a complete 5.5 s window | 723,019 / 701,570 |
| Set that trained the final supervised model (H1) | v1-hard: 236,133 samples, 1,268 logs, 158 drives |
| Largest set trained on | v1-full-thin: 489,771 samples |
| Model input | one front image (640 x 360), ego speed / acceleration / yaw rate, past positions or poses, route command |
| Model target | text: 8 "(x, y)" positions, 0.5 s apart, 4 s |
| Reported test | NAVSIM v1.1 PDMS on navtest: 12,146 scenes, 136 logs, 44 drives |
| Held-out split for choices | navdev: 743 scenes, 11 drives (navdev_all: 1,990 scored scenes) |
| Drives shared between training data and the dev split or navtest | 0 |
| Scorer sanity check | constant velocity 20.65 (published 20.6); human path 94.55 (published 94.8) |
| Workstation scorer vs cluster scorer | identical PDMS on H1 (85.6069 both); largest per-scene difference 1.3e-11 |

**H1** is the final supervised model: Qwen3.5-0.8B, LoRA rank 32 on the language model, vision encoder fully trained, v1-hard data, 4 epochs, path written as text, 85.61 PDMS.

Sources: [audit report](../../data/pretrain/v1.0-pilot/audit/report.md), [hard.json](../../data/pretrain/v1.0-full/splits/hard.json), [derived.json](../../data/pretrain/v1.0-full/splits/derived.json), [leakage audit](../navsim_eval/results/heads_leakage_audit_2026-11-19.json), [cv](../navsim_eval/results/cv_navtest_v1.json), [human](../navsim_eval/results/human_navtest_v1.json); scorer agreement from [STATUS.md](../archive/STATUS.md) and the [study history](../archive/STUDY_HISTORY_2026-11-19_to_30.md).

## 2. Definitions

| Term | Meaning |
|---|---|
| **Log** | One continuous OpenScene recording segment, named `<date>.<time>_<vehicle>_<start>_<end>`. |
| **Drive** | The `<date>.<time>_<vehicle>` part of a log name. One drive can hold several logs. Scenes of one drive are correlated. |
| **Anchor / sample** | One frame at time t, with 1.5 s of past and 4 s of future ego path. |
| **Token** | The 16-hex-digit OpenScene frame ID. NAVSIM identifies a scene by the token of its current frame. |
| **navtrain** | NAVSIM's official training scene list: 103,288 tokens, 1,192 logs, filtered by NAVSIM to non-trivial scenes. |
| **navtest** | NAVSIM's official test list: 12,146 scenes. Never used for training. |
| **Warm-up split** | `warmup_test_e2e`, a NAVSIM v1.1 challenge split: 563 tokens, 62 logs. |
| **View** | A training-ready folder cut from the stored record: `train.jsonl`, `dev.jsonl`, downscaled images. The prompt version is a property of the view (suffix `-p12` = pilot_v1.2). |
| **Standstill anchor** | Speed under 0.3 m/s and under 0.5 m of movement over the window. |
| **Cruise** | Rule label "keep speed" and "straight". |
| **Constant-velocity endpoint error** | Distance at 4 s between the human's position and a car that keeps the anchor's speed and heading. Used as a difficulty measure. |
| **Scene-level / drive-level bootstrap** | 95% percentile interval that resamples single scenes / whole drives. |

## 3. Source data

| | Logs |
|---|---|
| Las Vegas | 818 (62.4%) |
| Boston | 255 (19.5%) |
| Pittsburgh | 140 (10.7%) |
| Singapore (left-hand traffic) | 97 (7.4%) |
| nuPlan train / val logs | 1,085 / 225 |

- **Metadata:** `openscene_metadata_trainval.tgz` (6.6 GB), one pickle per log. Loaded with a restricted unpickler ([safe_pickle.py](../../data_pipeline/v1/safe_pickle.py)).
- **Images:** 200 camera archives, 1,242 GB in total, public on Hugging Face. Only the front camera (`CAM_F0`, 1920 x 1080) is kept. Images are native (distorted, not rectified).
- **Ego path:** rear-axle poses at 2 Hz, stored in the frame of the anchor: x forward, y left, heading in radians.
- **Route command:** OpenScene's one-hot (left, forward, right, unknown), based on the route 20 m ahead.
- **Objects and traffic lights** in OpenScene come from nuPlan's offline perception, not from human annotation. They are stored in a separate "privileged" table and are not used by the supervised models.
- **Terms:** CC BY-NC-SA 4.0 plus nuPlan's non-commercial terms. Images, per-frame tables and pages that show images are kept out of the repository; only ID lists and aggregates are committed. The terms on sharing derived data were not checked in full.

Other public driving datasets were surveyed ([DATASETS.md](../training_data/DATASETS.md), [DATA_ATLAS.md](../training_data/DATA_ATLAS.md)). None was used for training.

Sources: [audit report](../../data/pretrain/v1.0-pilot/audit/report.md), [PRETRAIN_V1_PLAN.md](../training_data/PRETRAIN_V1_PLAN.md).

## 4. The v1 pipeline

`data_pipeline/v1/` is the pipeline that was used. The top-level modules of `data_pipeline/` are an earlier prototype that produced no training data.

| Step | Code | Output |
|---|---|---|
| 1-2. Index every log, apply the window rule, label each anchor | [openscene_index.py](../../data_pipeline/v1/openscene_index.py), [audit.py](../../data_pipeline/v1/audit.py) | `index/candidates.parquet` (701,570 rows), audit report |
| 3. Select anchors, order the archives, extract and checksum the images | [selection.py](../../data_pipeline/v1/selection.py), [token_sets.py](../../data_pipeline/v1/token_sets.py), [scene_exclusion.py](../../data_pipeline/v1/scene_exclusion.py), [openscene_images.py](../../data_pipeline/v1/openscene_images.py) | `splits/*_tokens_{train,dev}.txt`, `splits/manifest.json`, image packs |
| 4. Canonical record: continuous poses, calibration, privileged table, rule labels | [canonical.py](../../data_pipeline/v1/canonical.py), [qa_report.py](../../data_pipeline/v1/qa_report.py) | `frames.parquet`, `privileged.parquet`, `labels/`, `canonical.json` |
| Derived sets (no new images) | [derived_sets.py](../../data_pipeline/v1/derived_sets.py) | token files, `derived.json`, `hard.json` |
| 7. View: prompt, target text, 640 px images | [pilot_view.py](../../data_pipeline/v1/pilot_view.py), [subset_view.py](../../data_pipeline/v1/subset_view.py) | `train.jsonl`, `dev.jsonl`, `images.zip`, `view.json` |

Nothing is tokenized or rounded in the stored record. Rounding happens only in the view's text.

### 4.1 Filters

| # | Rule | Value | Effect on this source |
|---|---|---|---|
| 1 | Complete window −1.5 to +4.0 s | each gap 0.5 ± 0.05 s | 723,019 frames to 701,570 (14,410 lost at log ends, 7,039 to timing gaps) |
| 2 | `CAM_F0` path present and JPEG decodes | | 0 dropped by the path check |
| 3 | Pose sanity | no 0.5 s step over 25 m, no turn over 0.5 rad | 0 dropped; 10 rows flagged for inconsistent speed |
| 4 | Split by log | nuPlan train logs to train, nuPlan val logs to dev (changed for v1.0-full, section 6) | 604,071 train / 97,499 dev anchors |
| 5 | No log or token of any guarded NAVSIM evaluation split | | 0 dropped |
| 6 | Standstill thinning | at most one standstill anchor per 5 s per log (v1-hard: 20 s) | 701,570 to 511,161 |
| 7 | Spacing between anchors of one log | 2 s (v1-pilot, v1-large), 1 s (smoke, v1-xl), none (later sets) | |
| 8 | Balance | cruise capped at 40% of the drawn set; train drawn with weight n^−0.5, n = pool anchors with the same city and lateral label | smoke, v1-pilot, v1-large, v1-xl only |
| 9 | Flag only, keep | unknown route command, window crossing a nuPlan scene boundary, frame is in navtrain | |

Source: [audit report](../../data/pretrain/v1.0-pilot/audit/report.md); rules in [PRETRAIN_V1_PLAN.md](../training_data/PRETRAIN_V1_PLAN.md) section 3.

### 4.2 Near-duplicate removal (v1-xl-nd only)

An added Las Vegas row is dropped when a kept row of the same log within 1.5 s meets all of these:
- the same longitudinal and lateral label;
- a speed within 0.5 m/s and a heading within 2 degrees;
- a 4 s target on average under 0.6 m away.

This removed 23,648 of v1-xl's 200,000 rows. Code: [novelty.py](../../data_pipeline/v1/novelty.py). The later sets do not use it: 96.0% of v1-all's rows have another row of the set 0.5 s away.

### 4.3 Warm-up exclusion

NAVSIM v1.1's warm-up split is not in the NAVSIM main branch, which the evaluation-split guard (rule 5) was read from. This was found after v1-pilot and v1-large were built.

- **Rule from v1-xl on:** no training anchor within ±7.0 s of a warm-up scene in the same log. Our sample window and a NAVSIM scene window can overlap only for offsets from −5.5 to +6.5 s.
- **Not excluded:** other frames of the logs that contain warm-up scenes.

| Set | Warm-up tokens in train | Train rows within 7 s | Train rows in a log that has a warm-up scene |
|---|---|---|---|
| v1-pilot | 36 | 909 (a) | 2,537 |
| v1-large | 57 | 1,727 | 5,708 |
| v1-xl / v1-xl-nd | 0 | 0 | 7,899 / 6,641 |
| v1-nt | 0 | 0 | 1,377 |
| v1-full-thin | 0 | 0 | 17,896 |
| v1-hard | 0 | 0 | 6,311 (47 logs) |

(a) Counted from index rows only; 6 warm-up frames that are not index rows are not included.

Models trained on v1-pilot or v1-large therefore saw some warm-up scenes. navtest is not affected.

Sources: [PRETRAIN_V1_PLAN.md](../training_data/PRETRAIN_V1_PLAN.md) sections 10 to 12. The v1-pilot 7 s count and the last column for v1-pilot, v1-large, v1-full-thin and v1-hard were computed for this report from the committed token files and the local index (`index/candidates.parquet`); the same count reproduces the documented values for v1-xl, v1-xl-nd, v1-nt and v1-full ([verify/leakage.json](../../data/pretrain/v1.0-full/verify/leakage.json): 27,750 rows, 47 logs).

### 4.4 Canonical checks

- **Checked:** unique frames; no evaluation log or token; no log in both train and dev; path valid from −1.5 to +4.0 s and (0, 0, 0) at the anchor; path times on the 0.5 s grid (99th percentile error 2.3 to 2.4 ms); one image size; finite calibration; LiDAR frame equal to ego frame; every JPEG matches its SHA-256.
- **Result:** all pass for v1-pilot and v1-large ([v1.0-pilot](../../data/pretrain/v1.0-pilot/canonical.json), [v1.0-large](../../data/pretrain/v1.0-large/canonical.json)). The v1.0-full build passed 93 of 93 checks ([plan, section 12](../training_data/PRETRAIN_V1_PLAN.md)).
- **Camera and pose conventions:** on the smoke set, 99.1% of the projected 1 to 4 s path points of moving frames lie below the horizon (52,080 points). 12 of the 50 path-overlay images made for visual inspection are recorded as inspected.

## 5. Training sets

Five build folders exist under `data/pretrain/`. A build extracts images once; the sets are token lists inside it.

| Set | Build folder | Train samples | Logs | Dev set | Rule | Trained on? |
|---|---|---|---|---|---|---|
| smoke | v1.0-pilot | 10,000 | 98 | smoke dev | first 20 archives, 1 s spacing, balanced draw | yes (pipeline test) |
| **v1-pilot** | v1.0-pilot | 45,000 | 1,083 | dev-v1 | 2 s spacing, balanced draw | yes |
| **v1-large** | v1.0-large | 100,000 | 1,085 | dev-v1 | v1-pilot's rules, larger target | yes |
| v1-xl | v1.0-xl | 200,000 | 1,085 | dev-v1 | v1-large minus its 1,727 rows near warm-up scenes, plus rows at 1 s spacing | no |
| **v1-xl-nd** | v1.0-xl | 176,352 | 1,085 | dev-v1 | v1-xl without added Las Vegas near-duplicates | yes |
| **v1-nt** | v1.0-pool | 80,626 | 975 | dev-v1 | navtrain scenes only, minus dev logs and the warm-up window | yes (also the RL scenes) |
| v1-xl-mix | v1.0-pool | 238,034 | 1,084 | dev-v1 | v1-xl-nd, plus all moving rows outside Las Vegas, plus Las Vegas turns, shifts and brakes; stay-stopped thinned to 1% | no |
| v1-nt-mix | v1.0-pool | 259,929 | 1,084 | dev-v1 | union of v1-nt and v1-xl-mix | no |
| v1-all | v1.0-pool | 426,694 | 1,085 | dev-v1 | every eligible 0.5 s anchor of the train logs, standstill-thinned | no |
| v1-full | v1.0-full | 675,701 | 1,270 | dev-v2 | every eligible anchor of the train logs and 185 released val logs, nothing thinned | no |
| **v1-full-thin** ("490k") | v1.0-full | 489,771 | 1,270 | dev-v2 | v1-full, standstill anchors one per 5 s, all navtrain rows kept | yes |
| **v1-hard** | v1.0-full | **236,133** | 1,268 | dev-v2 | see 5.1 | yes (H1, H2 and later models) |

"Trained on?" is whether [MODELS.md](../../pilot_sft/MODELS.md) lists an adapter for the set.

- **Nesting:** v1-hard is inside v1-full-thin, which is inside v1-full. v1-all is inside v1-full-thin. All 80,626 v1-nt rows are inside v1-hard.
- **Ceiling of this source:** v1-full adds only 185,930 standstill rows to v1-full-thin. So v1-full-thin holds every usable moving frame at 0.5 s.

Sources: manifests [v1.0-pilot](../../data/pretrain/v1.0-pilot/splits/manifest.json), [v1.0-large](../../data/pretrain/v1.0-large/splits/manifest.json), [v1.0-xl](../../data/pretrain/v1.0-xl/splits/manifest.json), [v1.0-pool](../../data/pretrain/v1.0-pool/splits/manifest.json), [v1.0-full](../../data/pretrain/v1.0-full/splits/manifest.json); [derived.json](../../data/pretrain/v1.0-full/splits/derived.json); [hard.json](../../data/pretrain/v1.0-full/splits/hard.json).

### 5.1 v1-hard, the set behind H1

Cut from v1-full-thin's 489,771 rows:

| Part | Rows | Share of v1-hard |
|---|---|---|
| (a) every navtrain row | 96,353 | 40.8% |
| (b) moving rows, not navtrain, with constant-velocity endpoint error ≥ 3.877 m | 132,344 | 56.0% |
| (c) standstill rows, not navtrain, thinned to one per 20 s per log | 7,436 | 3.1% |
| **Total** | **236,133** | |
| Dropped: moving rows below the cut | 238,158 | |
| Dropped: standstill rows | 15,480 | |

- **The cut** (3.877 m) is the 25th percentile of the same error over the navtrain rows. It stands in for NAVSIM's own filter, which uses the PDMS of the constant-velocity path.
- **navtrain coverage:** 96,353 of navtrain's 103,288 tokens are in the set. The others lack a complete window, lie in held-out logs or lie in the warm-up window.
- **Train token file SHA-256:** `51f0d56a9504fbcb76988d5441e3c1bdee5fa3a8e52a3472e937ee8e491228ca`.

Source: [hard.json](../../data/pretrain/v1.0-full/splits/hard.json); code `hard_rows` in [derived_sets.py](../../data_pipeline/v1/derived_sets.py).

### 5.2 Composition (% of samples)

| | navtest | v1-pilot | v1-large | v1-xl-nd | v1-nt | v1-full-thin | **v1-hard** |
|---|---|---|---|---|---|---|---|
| Las Vegas | 33.5 | 63.5 | 76.1 | 72.3 | 73.6 | 69.6 | 65.7 |
| Boston | 30.7 | 16.2 | 11.2 | 13.0 | 11.1 | 13.2 | 13.6 |
| Pittsburgh | 20.1 | 14.1 | 9.3 | 10.8 | 9.3 | 10.6 | 12.6 |
| Singapore | 15.8 | 6.3 | 3.4 | 3.9 | 5.9 | 6.6 | 8.2 |
| Turn left | 16.2 | 9.5 | 6.5 | 8.1 | 18.9 | 7.7 | 14.2 |
| Turn right | 9.7 | 5.8 | 3.3 | 4.2 | 7.8 | 4.2 | 8.0 |
| Sideways shift | 13.2 | 6.4 | 3.9 | 4.2 | 8.2 | 4.5 | 6.9 |
| Brake to a stop | 6.7 | 2.3 | 2.6 | 3.4 | 6.8 | 3.3 | 6.7 |
| Start from a stop | 5.5 | 4.8 | 5.3 | 6.0 | 7.3 | 5.8 | 5.7 |
| Stay stopped | 0.1 | 10.5 | 19.8 | 13.5 | 0.1 | 7.5 | 3.2 |
| Keep going | 48.6 | 60.7 | 58.5 | 60.6 | 50.9 | 67.1 | 55.4 |

Maneuver labels come from the recorded 4 s path ([maneuvers.py](../../navsim_tools/maneuvers.py)):
- turn: heading change over 0.35 rad (about 20 degrees);
- sideways shift: over 2 m lateral;
- brake to a stop: from at least 2 m/s to under 0.5 m/s;
- start from a stop / stay stopped: under 0.5 m/s now, then at least / less than 1 m travelled.

Sources: navtest, v1-pilot, v1-large and v1-xl-nd from [failure_analysis_navtest_v1.json](../navsim_eval/results/failure_analysis_navtest_v1.json) (`mix`); the others from the manifests above.

### 5.3 Past-frame views

Two views add earlier front images to v1-hard, for the experiments in [05_rl_speed_and_past_frames.md](05_rl_speed_and_past_frames.md). Samples, targets and dev set are v1-hard's. Only the first prompt line changes: it names the frame times.

| View | Extra frames |
|---|---|
| `v1-hard-pf-p12` | −1.0 and −0.5 s |
| `v1-hard-pf4-p12` | −1.5, −1.0 and −0.5 s |

- **Missing frames** are stored as null and replaced by the current image. In `v1-hard-pf4-p12` none of the 708,399 past training frames is missing.
- **On navtest,** 10,375 of 12,146 scenes have all three earlier frames; 1,713 lack the −1.5 s image, 29 have only the −0.5 s one, 29 have none. In 40 of the 1,713 that were checked, the frame is in the log but its image is not in NAVSIM's test images.

Code: [past_frames.py](../../pilot_sft/heads/past_frames.py). Source: [RL_PLAN.md](../archive/RL_PLAN.md), sections D2 and D4.

## 6. Dev splits

| Split | Size | Origin | Used for |
|---|---|---|---|
| smoke dev | 1,000 | 32 nuPlan val logs | the two pipeline-test models |
| **dev-v1** | 2,000 | 221 of the 225 nuPlan val logs, 2 s spacing, natural mix | ADE for every set from v1-pilot to v1-nt |
| **dev-v2** | 2,000 | 40 held-out val logs = 13 whole drives; the anchors come from 34 logs in 11 drives | ADE for v1-full-thin and v1-hard models |
| **navdev_all** | 2,000 listed, **1,990** scored | dev-v2 as a NAVSIM scene filter | PDMS and collision counts on dev |
| **navdev** | **743** | navdev_all after navtest's difficulty filter | PDMS for choices, from 2026-11-19 on |

- **Why dev was re-split.** dev-v1 touches 221 val logs, so the log-level split kept 97,499 anchors (18,048 of them navtrain scenes) out of training. dev-v2 holds out only 40 logs. The other 185 went to training.
- **dev-v2's logs** follow navtest's city mix (Las Vegas 14, Boston 12, Pittsburgh 8, Singapore 6). Within a city, whole drives with the fewest navtrain rows were chosen.
- **dev-v2's anchors:** 669 / 613 / 402 / 316 by city, at least 1 s apart. navtrain tokens were taken first (743), then other rows with a known route command.
- **Isolation is by drive.** Twelve of the 13 held-out drives share a vehicle and a day with a drive released to training.
- **dev-v1 and dev-v2 numbers are not comparable.** 1,670 of dev-v1's rows are training rows of v1-full.
- **navdev's filter** keeps a scene if constant velocity scores PDMS ≤ 80 and the human path scores ≥ 80. Applied to navtest it keeps 12,129 of 12,146 scenes (99.86%). On navdev_all it finds 1,071 near-trivial scenes and 217 noisy ones (a scene can be both) and leaves 743. Of these, 741 are navtrain tokens.
- **Naming:** some plan documents and the leakage audit file use "navdev" for all 2,000 dev-v2 scenes.

| Reference on navdev (743 scenes) | PDMS | 95% interval (drives resampled) |
|---|---|---|
| H1 text output | 82.40 | 80.59 to 86.00 |
| Constant velocity | 19.82 | 13.80 to 29.17 |

Sources: [v1.0-full manifest](../../data/pretrain/v1.0-full/splits/manifest.json), [navdev_split.py](../../navsim_eval/navdev_split.py), [navdev.yaml](../../navsim_eval/navsim_configs/train_test_split/scene_filter/navdev.yaml), [heads_aggregate_2026-11-20.json](../navsim_eval/results/heads_aggregate_2026-11-20.json), [STATUS.md](../archive/STATUS.md), [PRETRAIN_V1_PLAN.md](../training_data/PRETRAIN_V1_PLAN.md) section 12.

## 7. Prompt and target format

The system message is always `You are the motion planner of a self-driving car.` The user message is the image followed by the prompt. Thinking mode is off in the chat template.

**pilot_v1.1** (runs on v1-pilot and v1-xl-nd, and two on v1-large):

```
Front camera image (CAM_F0).
Ego state: speed 4.8 m/s, acceleration -0.2 m/s², yaw rate -0.43 rad/s.
Past positions (x forward, y left, metres) at -1.5, -1.0, -0.5 s: (-7.1, -2.1) (-4.7, -1.0) (-2.4, -0.2).
Route command: turn right.
Predict the path for the next 4 seconds: 8 positions (x, y) in metres, one every 0.5 s.
```

**pilot_v1.2** (two other v1-large runs, and every run on v1-nt, v1-full-thin and v1-hard, including H1). Only the third line differs:

```
Front camera image (CAM_F0).
Ego state: speed 4.8 m/s, acceleration -0.2 m/s², yaw rate -0.43 rad/s.
Past poses (x forward and y left in metres, heading in radians) at -1.5, -1.0, -0.5 and 0 s: (-7.07, -2.12, 0.51) (-4.73, -0.98, 0.39) (-2.36, -0.25, 0.22) (0.00, 0.00, 0.00).
Route command: turn right.
Predict the path for the next 4 seconds: 8 positions (x, y) in metres, one every 0.5 s.
```

**Target** (assistant message, followed by the end-of-turn token):

```
(2.3, -0.3) (4.4, -1.1) (6.4, -2.4) (8.2, -4.2) (9.9, -6.3) (11.5, -8.6) (13.2, -11.0) (14.9, -13.6)
```

The three blocks are one real v1-hard training sample, rendered with `pilot_view.sample`.

| Detail | Value |
|---|---|
| Coordinates | metres, rear-axle frame at t, x forward, y left |
| Precision | target 1 decimal; v1.2 past poses 2 decimals; speed and acceleration 1; yaw rate 2 |
| Yaw rate | (heading now − heading 0.5 s ago) / 0.5 s |
| Command text | `turn left`, `go straight`, `turn right`, `none given` |
| Image | 640 x 360, bilinear, JPEG quality 90; 220 visual tokens for Qwen3.5 |
| Tokens per sample | 472, image included, measured with the first prompt version (v1.0) |
| With ego dropout (training only) | the ego line becomes `Ego state: not available.`, the past line `Past positions: not available.` or `Past poses: not available.`; image and command stay |

- **pilot_v1.0 leaked 0.5 s of future.** Its yaw rate was a central difference through the +0.5 s pose. Only the two smoke-set models used it. On the 2,000 dev-v1 samples, removing the leak moved the no-image MLP baseline from 0.73 to 0.78 m ADE.
- **At test time** the same text is built from NAVSIM's `AgentInput` only (4 ego poses, velocity, acceleration, command, current image): [predict_navsim.py](../../pilot_sft/predict_navsim.py). It reads the prompt version from the training run's `run.json`.

Sources: [pilot_view.py](../../data_pipeline/v1/pilot_view.py), [train_lora.py](../../pilot_sft/train_lora.py), [pilot_sft/README.md](../archive/PILOT_SFT_LOG.md).

## 8. NAVSIM evaluation

### 8.1 Metric

Scores come from NAVSIM's own `run_pdm_score.py` (v1.1 devkit, commit `3e8291bf`) with the default scorer configuration. Only the agent is replaced: [precomputed_agent.py](../../navsim_eval/precomputed_agent.py) returns the saved waypoints, with headings from the direction of travel. NAVSIM drives the plan with its LQR controller for 4 s. Other road users replay their recording.

**PDMS = NC × DAC × (5 TTC + 5 EP + 2 C) / 12**

| Sub-score | Meaning | Values |
|---|---|---|
| NC | no at-fault collision | 0 (with a road user), 0.5 (with another object), 1 |
| DAC | drivable-area compliance | 0, 1 |
| TTC | time to collision within bound | 0, 1 |
| EP | ego progress | 0 to 1 |
| C | comfort | 0, 1 |
| DDC | driving-direction compliance; reported, but weight 0 in v1.1 | 0, 0.5, 1 |

The formula was checked on one navtest score file and equals the official score on all 12,146 scenes ([HEADS_PLAN.md](../archive/HEADS_PLAN.md), R14).

- **Collision scenes** = scenes with NC exactly 0. **Off-road scenes** = scenes with DAC 0. Both are defined in [navtest_summary.py](../../pilot_sft/heads/navtest_summary.py). Scenes with NC 0.5 are not counted.
- **Acceptance:** 12,146 scenes predicted once each, 0 failed, fallbacks reported. A text answer without 8 "(x, y)" pairs is replaced by the constant-velocity path and counted as a fallback. The scored supervised runs have 0 fallbacks, except one run with 1.

### 8.2 Confidence intervals

| | Used in | Method |
|---|---|---|
| Scene-level | supervised runs (report 03) | 5,000 resamples of scenes, seed 0; differences paired by scene ([paired.py](../../scripts/anvil/helpers/paired.py)) |
| Drive-level | path generators, RL, quantization (from 2026-11-19 on) | 10,000 resamples of whole drives, seed 0; differences paired by scene ([navtest_summary.py](../../pilot_sft/heads/navtest_summary.py), [summarize.py](../../pilot_sft/heads/summarize.py)) |

The choice matters. For H1's own navtest score, 85.61, the scene-level interval is 85.13 to 86.07 and the drive-level interval is 84.41 to 86.90 ([H1 JSON](../navsim_eval/results/qwen35-0.8b-v1hard-p12-visfull-ep4_navtest_v1.json), [aggregate](../navsim_eval/results/heads_aggregate_2026-11-20.json)). Neither covers training randomness; that needs seeds.

### 8.3 Reference scores on navtest

| Agent | PDMS (95%, scenes) | NC | DAC | TTC | C | EP | DDC | Scenes scoring 0 |
|---|---|---|---|---|---|---|---|---|
| Human path (NAVSIM's human agent) | 94.55 (94.45 to 94.65) | 100.00 | 100.00 | 100.00 | 99.90 | 86.96 | 98.83 | 0.0% |
| MVLAD-AD 8B, official weights, zero-shot | 36.16 (35.46 to 36.85) | 76.44 | 65.21 | 60.93 | 75.05 | 34.37 | 82.86 | 51.1% |
| Constant velocity (NAVSIM's agent) | 20.65 | 68.02 | 57.84 | 50.03 | 100.00 | 19.44 | 79.91 | 66.9% |

Sources: [human](../navsim_eval/results/human_navtest_v1.json), [MVLAD-AD](../navsim_eval/results/mvlad_navtest_v1.json), [constant velocity](../navsim_eval/results/cv_navtest_v1.json); its zero share from the [failure analysis](../navsim_eval/results/failure_analysis_navtest_v1.json).

- **Constant velocity** matches the NAVSIM paper to rounding: published NC 68.0, DAC 57.8, TTC 50.0, C 100, EP 19.4, PDMS 20.6.
- **The human agent** scores 94.55 against 94.8 published. The difference of 0.25 was not investigated.
- **MVLAD-AD** is the published masked-diffusion model this repository started from. It ran with its nuScenes-trained adapter, no route command, and history padded from 1.5 s to 5 s at constant velocity. It is not a like-for-like comparison with models trained on nuPlan data. Details: [RUNBOOK.md](../navsim_eval/RUNBOOK.md) section 2.

### 8.4 Workstation scorer against cluster scorer

- **navtest:** both machines use the same devkit commit and pinned package versions ([setup_navsim_env.sh](../../scripts/desk/setup_navsim_env.sh)). H1's 12,146 predictions were scored on both. PDMS is 85.6069 on both; the largest per-scene difference is 1.3e-11.
- **RL reward server:** compared with NAVSIM's official scores on 200 navtest scenes; the largest difference is 0.0 in every sub-score.
- **Sources:** [STATUS.md](../archive/STATUS.md), [study history](../archive/STUDY_HISTORY_2026-11-19_to_30.md), [HEADS_PLAN.md](../archive/HEADS_PLAN.md). No JSON record of either check exists.
- **Predictions are not bit-identical across GPUs.** On one shard predicted on both an A100 and the RTX 4090, 70% of the answers were identical. The answers differ by a median of 0 m and at most 4.0 m ([pilot_sft/README.md](../archive/PILOT_SFT_LOG.md)).

### 8.5 Leakage audit

Script: [leakage_audit.py](../../pilot_sft/heads/leakage_audit.py). Result: [heads_leakage_audit_2026-11-19.json](../navsim_eval/results/heads_leakage_audit_2026-11-19.json).

| Split | Scenes | Logs | Drives |
|---|---|---|---|
| Training (v1-hard) | 236,133 | 1,268 | 158 |
| RL scenes (v1-nt) | 80,626 | 975 | 101 |
| Dev (dev-v2) | 2,000 | 34 | 11 |
| navtest | 12,146 | 136 | 44 |

| Must be zero | Found |
|---|---|
| Drives shared: dev and training; dev and RL; navtest and training; navtest and RL; dev and navtest | 0 in each |
| RL scenes outside the training set | 0 |
| Warm-up scenes in training, RL or dev | 0 |

- **Cannot be audited:** the pre-training data of the Qwen3.5 base model.
- **One information field in the audit file disagrees with the data.** It reports 0 warm-up *logs* shared with training. Counting the committed v1-hard tokens against the index gives 47 such logs with 6,311 rows. The field is not a pass criterion: no warm-up scene, and no row within 7 s of one, is in the set (section 4.3).
- **Guarded lists:** the v1.0-full build was checked against both devkits' evaluation lists (v1.1: 1,349 logs, 14,146 tokens). There are 0 hits ([verify/leakage.json](../../data/pretrain/v1.0-full/verify/leakage.json)).

## 9. What did not work

| Item | Result |
|---|---|
| Using dev ADE to choose between models | It orders sets and epochs differently from PDMS. The v1-nt model had dev ADE 0.776 m against 0.604 m for the v1-xl-nd model, but PDMS 82.85 against 80.72 (report 03, section 5.7) |
| More samples from the same source, uniformly drawn | At 4 epochs, v1-full-thin (489,771) scores 84.67 and v1-hard (236,133) 85.61 (report 03) |
| First evaluation-split guard | Read NAVSIM main's lists, which lack `warmup_test_e2e`; v1-pilot and v1-large contain 36 and 57 warm-up scenes |
| First prompt version (v1.0) | Leaked 0.5 s of future through the yaw rate; used only by two pipeline-test models |
| Balance weights at 200,000 samples | v1-xl takes almost every anchor the 1 s spacing allows, so the weights barely changed the city mix (75.6% Las Vegas) |

## 10. Caveats

- **One source.** Four cities. Las Vegas is 64 to 76% of every training set that was used, against 33.5% of navtest (the smoke set: 35%).
- **Correlated samples.** Neighbouring anchors in the later sets are 0.5 s apart.
- **navdev has 11 drives.** Its intervals are wide, and choices made on it are noisy.
- **Supervised runs were compared on navtest itself.** navdev did not exist until 2026-11-19. H1 was chosen among about 15 supervised runs by its navtest score, so 85.61 carries a selection effect ([HEADS_PLAN.md](../archive/HEADS_PLAN.md), R9).
- **Open-loop metric.** NAVSIM v1.1 scores one 4 s plan per scene. Other road users do not react.
- **Dropped-frame scenes.** 915 navtrain scenes have a timing gap in our window and are excluded, although NAVSIM keeps them.
- **No formal release step.** `release.py` supports only smoke and v1-pilot; the later sets were used as built.

## 11. How to reproduce

Token lists for every set are committed in `data/pretrain/*/splits/`, so the selection does not need to be re-run. Environment variables are set in [scripts/anvil/config.sh](../../scripts/anvil/config.sh). Cluster jobs need an account (`SBATCH_ACCOUNT`) and a CPU partition (`sbatch -p <partition> --gpus-per-node=0`).

**Index and audit** (CPU; 6.6 GB download):
```bash
python3 -m pip install numpy pyarrow pyyaml
bash scripts/local/pretrain_v1_index.sh --full     # data/pretrain/v1.0-pilot/{index,audit}/
```

**The v1.0-full build** (reads all 200 camera archives, 1,242 GB; about 218 GB of output, estimated):
```bash
bash scripts/anvil/data_pipeline/build_v1_full.sh setup        # copies and checks index and splits
sbatch scripts/anvil/data_pipeline/build_v1_full.sbatch        # repeat until it prints "done"
```
- The scripts expect the earlier builds to exist: v1.0-large (index, archive map), v1.0-pool (its image records and v1-all view, used for cross-checks) and the downloaded camera archives. The script headers list the variables (`LARGE`, `XL`, `POOL`, `V1XL_SRC`). A fresh installation has to run those builds first or remove the cross-checks.
- Do not run `build_v1_large.sbatch` on a folder whose archives are still needed: it deletes them after reading.

**The derived sets and the H1 view:**
```bash
python -m data_pipeline.v1.derived_sets --out data/pretrain/v1.0-full                 # v1-full-thin, dev-v2
python -m data_pipeline.v1.derived_sets --out data/pretrain/v1.0-full --set v1-hard
sbatch scripts/anvil/data_pipeline/build_derived_views.sbatch                         # v1-full-thin-p12, dev-v2, dev-v2-p12
python -m data_pipeline.v1.subset_view --parent $TRAINING_DATA_ROOT/pilot_v1/v1-full-thin-p12 \
    --tokens data/pretrain/v1.0-full/splits/v1-hard --out $TRAINING_DATA_ROOT/pilot_v1/v1-hard-p12
```

**Scoring** (NAVSIM environment, CPU; setup in [RUNBOOK.md](../navsim_eval/RUNBOOK.md)):
```bash
sbatch scripts/anvil/navsim_eval/navsim_export.sbatch                    # navtest inputs
STEP=cache sbatch scripts/anvil/navsim_eval/navsim_score.sbatch          # metric cache, once per split
STEP=cv    sbatch scripts/anvil/navsim_eval/navsim_score.sbatch          # sanity check: expect 20.65
STEP=human sbatch scripts/anvil/navsim_eval/navsim_score.sbatch          # expect 94.55
RUN_DIR=$NAVSIM_EXP_ROOT/pilot_sft/<run> sbatch --array=0-3 scripts/anvil/pilot_sft/predict_navsim.sbatch   # GPU
STEP=pilot PREDICTIONS=$NAVSIM_EXP_ROOT/pilot_sft/<run>/navtest_predictions NAME=<run> \
    sbatch scripts/anvil/navsim_eval/navsim_score.sbatch
```
`SPLIT=navdev` or `SPLIT=navdev_all` with [score_many.sbatch](../../scripts/anvil/navsim_eval/score_many.sbatch) scores the dev splits; their metric caches must exist.

**Tests:** `tests/data/test_v1_*.py`, `tests/data/test_derived_sets.py`, `tests/data/test_subset_view.py`, `tests/data/test_pilot_navsim_prompt.py`, `tests/eval/`, `tests/shared/`.

## 12. Not done / open

- No training data from outside nuPlan. No mirroring or other augmentation.
- No model was trained on v1-xl, v1-xl-mix, v1-nt-mix, v1-all or v1-full.
- Whether whole warm-up logs should be removed (6,311 v1-hard rows) was left open.
- Runs on v1-pilot and v1-large were not repeated without their warm-up rows.
- Earlier adapters were to be re-evaluated on dev-v2; no such results were found in the repository.
- The 0.25-point gap between our human-agent score and the published one is unexplained.
- None of these models was scored with NAVSIM v2 (EPDMS).
