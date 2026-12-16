# Workstream B: training data. Design before build

**Status (2026-10-22): Phase 1 (requirements) for the two small models.** Draft: `P1_REQUIREMENTS.md`. What the raw data looks like in each source, and how it becomes training samples: `DATA_ATLAS.md`. **Execution plan for the first pretraining build (OpenScene, 10k → 50k samples), with gates: `PRETRAIN_V1_PLAN.md`.** Its steps 1–2 (metadata index and Gate 0 audit) are coded in `data_pipeline/v1/`. They run on your own computer (`bash scripts/local/pretrain_v1_index.sh`) and write to `data/pretrain/` in the repo. **2026-10-31:** steps 1–2 ran on all 1,310 logs; at Gate 0 the researcher chose ~10 GB locally with more variety: v1-pilot = 45k + 2k samples from every log, all 200 camera archives streamed [agreed]. Step 3 (`openscene_images.py`) is coded; its smoke run (20 archives) comes first. Multi-frame and motion data are deferred [agreed]. **2026-11-01:** researcher asked to get to training-ready. Steps 4 (canonical record + Gate 1 QA report) and 7 (pilot view) ran on the smoke set; the full fetch (step 5) is running; step 6 (release) is coded. Gate 1 awaits your look at `qa/report.html`. Fine-tuning a first test model: `docs/archive/PILOT_SFT_LOG.md` (platforms and costs). **2026-11-03/04:** v1-large (v1-pilot's rules, 100k train + v1-pilot's 2k dev) built on Anvil; every canonical check passes (V); not released. **2026-11-08:** the researcher approved v1-xl [agreed]: train anchors ≥ 1.0 s apart, 200k train containing all of v1-large, the same rules and dev, images packed into archive files for Anvil's file quota. A nested subset without Las Vegas near-duplicates (v1-xl-nd, 176k) and a label-conflict list are [proposed]. **2026-11-09:** NAVSIM v1.1's warm-up split (`warmup_test_e2e`, which our guard did not know) is now kept out of v1-xl's train: no train anchor within 7 s of a warm-up scene [proposed]. v1-xl leaves out 1,727 v1-large rows for this; dev is unchanged (V). Plan, build job and checks: `PRETRAIN_V1_PLAN.md` §10. **2026-11-09 (later):** the researcher: "I like the navtrain data. I mean any extra data will always boost performance. So we should aim to collect lots of data" [agreed]. Proposed: one v1.0-pool build that extracts the whole 0.5 s train pool once (426,694 train + the pinned 2,000 dev) and gives four views of it: v1-nt (navtrain minus dev logs minus the warm-up window, 80,626), v1-xl-mix (238,034), v1-nt-mix (259,929) and v1-all (V). The plan is committed; the build has not run yet. `PRETRAIN_V1_PLAN.md` §11. **2026-11-10:** the researcher: "actively building the dataset in as large steps as possible. Its a safe assumption to think that more data will do better, so long as it meets quality standards. Additionally its much faster to trim data then it is to get new data. Try to max out the available data first then train." [agreed]; and, on re-splitting dev, "If it does not harm the integrity of training go for it" [agreed]: dev was re-split for this build. Proposed: one v1.0-full build that extracts every frame passing the rules outside the warm-up window once (690,529), with a new log-level dev, dev-v2 (2,000 anchors from 40 held-out val logs in 13 whole drives, navtest's city mix), so the other 185 val logs go to training: v1-full = 675,701 train, unthinned (V). The old dev is kept as dev-v1 for the record; dev scores before and after are comparable only by re-evaluating earlier adapters on dev-v2. The plan is committed; the build has not run yet. `PRETRAIN_V1_PLAN.md` §12. Gates 1 and 2 are still open.
- The top-level modules of `data_pipeline/` are a **prototype (v0.1)**. It was built to explore a format, has only been run on synthetic logs, and must **not** be used to produce data for experiments. `data_pipeline/v1/` follows the agreed plan instead.
- Prototype format: `PROTOTYPE_v0.1_SCHEMA.md`.
- This workstream is independent of NAVSIM scoring (`docs/navsim_eval/`). Both share only the read-only NAVSIM access layer, `navsim_tools/`.

**Why slow down here:**
- Months of experiments will be trained and model-selected on this data: pilot and reasoner fine-tuning, the C1 and C2 comparisons, dev-set scores.
- A wrong frame convention, a leaky split or a bad label set would silently invalidate all of them.
- Reasoning labels are expensive to regenerate.
- So: agree on requirements, check the data itself, decide the design explicitly, then freeze versioned releases.

Status markers follow `docs/archive/RESEARCH_DIRECTION.md`: [agreed] / [proposed] / [open].

---

## 1. What the data must support [proposed; confirm in Phase 1]

| # | Consumer | Needs |
|---|---|---|
| a | **Pilot SFT** (Qwen3.5, ~2B). **Priority now [agreed]** | Current front image (± other cameras); ego state, history and route command; optional decision token. Target: 8 future poses at 0.5 s. Object-motion context deferred |
| b | **Reasoner SFT** (Gemma 4 E2B/E4B). **Priority now [agreed]** | Image, ego state and command. Target: narration, reasoning, decision. Object motion deferred |
| c | **C1 ablations**. **Deferred [agreed]** | The *same* samples rendered with different temporal context: image only; ground-truth motion; tracker motion; multi-frame images. Matched token budgets |
| d | **C2 tokenizer study** | All training trajectories (continuous) for fitting codebooks and measuring rounding error vs score |
| e | **Motion encoder / tracker work**. **Deferred [agreed]** | Ground-truth tracks over history; paths to past sensor frames |
| f | **Model selection without navtest** | A frozen dev split from navtrain, scorable with NAVSIM's PDM score |
| g | **MVLAD-AD comparability** (optional) | nuScenes (+ Nu-X reasoning text) in the same format |
| h | **Compute accounting** (C3: lower compute in general) | Token count of every input view |

## 2. Principles [proposed]
1. **Layers:**
   - **raw:** NAVSIM logs, never modified;
   - **canonical:** lossless, versioned, validated;
   - **views:** regenerable; they carry research choices such as prompts, filters, tokenization and windows;
   - **labels:** versioned by model + prompt.
2. **The canonical layer is lossless.** Range filters, rounding, history length and prompt formats are view choices, not storage choices.
3. **Test-time-visible information is separated physically** from targets and privileged information (other agents' futures, map, route). A loader then cannot leak it by accident.
4. **Splits are by log and frozen.** NAVSIM test splits are never used for training or selection.
5. **Every convention is checked on real data**, with statistics *and* visual checks, before anything is frozen.
6. **Releases are immutable:** version, manifest with checksums, data card. Any change means a new version, and every experiment records the dataset version it used.

## 3. Why the v0.1 prototype is not the foundation
| # | Limitation | Consequence |
|---|---|---|
| L1 | Each record is a self-contained NAVSIM window (4 history + 10 future). navtrain uses `frame_interval: 1` (V, `scene_filter/navtrain.yaml`), so neighbouring records share most frames | Each frame is stored up to 14×, and the window shape is baked in. Other history/horizon lengths need a re-extraction |
| L2 | Lossy at the canonical layer: 100 m range filter, rounding, only the 4 frames NAVSIM shows at test time | Some research questions (longer history, far objects) need a re-extraction |
| L3 | No train/dev split | A random split would leak (overlapping windows, same-log correlation); model selection would fall back to navtest |
| L4 | Conventions checked only against NAVSIM's *code* and synthetic logs, not real data: box/velocity frames, track persistence, timing regularity, sensor sync, origin (rear axle vs LiDAR). **Found 2026-10-22 (V, OpenScene generator):** `gt_velocity_3d` is stored in the LiDAR frame, not the ego frame that `navsim_tools/raw_frames.py` assumes. `sensor2lidar_*` is filled from nuPlan camera-to-ego values. CAM_F0 images are distorted (k1 ≈ −0.36). Image–pose skew is up to 50 ms and not recorded | An undetected convention error would corrupt every motion feature |
| L5 | Privileged data lives in the same record as inputs, separated only by a key name | A loader bug could leak the future into training inputs |
| L6 | Labels uncalibrated: meta-action thresholds hand-picked, class balance unknown, teacher prompt untried. Hindsight labels may teach the reasoner to "know" the future | Label noise or bias would enter both pilot and reasoner training |
| L7 | No QA tooling: no BEV or camera-overlay visualisation, no real-data checks | Errors would only show up as unexplained training results |
| L8 | No release discipline: no per-file checksums, data card or licence review | Results can't be traced reliably to the exact data used |

Worth keeping from the prototype (tested, and likely to carry into v1):
- the SE(2) geometry and raw-log readers in `navsim_tools/`, cross-checked against the devkit;
- the privileged/test-time distinction;
- the view idea, including C1 variants on identical samples;
- provenance stamping.

## 4. Plan: phases with review points [proposed]

| Phase | Output | Exit criterion (your review) |
|---|---|---|
| **P1 Requirements** | Table of consumers (a–h + yours): inputs, targets, horizons, sensors, scale, priority for the next 3 months. Draft for a and b: `P1_REQUIREMENTS.md` | You agree the table |
| **P2 Real-data audit** | Script + report on a small real subset (see below) | You've seen the plots and agree on conventions; issue list written |
| **P3 Design v1** | Design doc: decisions D1–D11 below, storage layout, validation checks, versioning | Signed off |
| **P4 Build + validate v1** | Extraction + validators. Run on a dev subset, then a visual spot-check of ~50 random samples, then the full run | Release v1.0 frozen: manifest, checksums, data card |
| **P5 Labels v1** | Meta-action rules calibrated on real distributions; teacher pilot (~200 samples, 2 teachers and/or 2 prompt styles) with rubric-based human rating | Choice of teacher and prompt, then labels v1 released separately |

**P2 audit contents** (on ~10–20 navtrain logs; images only for the visual checks):
- **Coverage:** fields, types and missing values; timestamp spacing; overlap between windows.
- **Conventions:**
  - project ground-truth boxes into CAM_F0 with the stored calibration;
  - bird's-eye-view plots of tracks over the history after ego-motion compensation (static objects must stay put);
  - provided velocity vs finite differences of positions (nuPlan's velocities are network estimates that "may be inconsistent with future positions", V);
  - whether track IDs persist across frames.
- **Distributions:**
  - speed, route command and curvature;
  - object counts by class and range;
  - meta-action class frequencies under the current thresholds;
  - motion-text token counts vs image token counts.

## 5. Decisions for P3 [open]: options and my current recommendation
| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Storage granularity | (a) self-contained windows (v0.1); (b) per-log frame tables + a window index | **(b)**: each frame stored once; any window or horizon later; natural log-level splits |
| D2 | Splits | Log-level dev split from navtrain (size %, stratified by city/map?) | **Yes**, frozen ID lists. Also a dev metric cache so PDMS can be computed without navtest (feasibility to verify in P2) |
| D3 | What the canonical layer keeps | All objects, full precision, whole logs vs filtered | **Keep everything**; filter in views |
| D4 | Privileged separation | Key inside the record vs separate stores | **Separate stores**: observations / targets / privileged |
| D5 | Format | Parquet (columnar, partial reads) vs gzipped JSONL | **Parquet** for canonical, **JSONL** for training views. `pyarrow` is already in NAVSIM's requirements (V) |
| D6 | Sources in v1 | navtrain only, or several datasets. Table: `DATASETS.md` | **Several datasets [agreed 2026-10-20]**, with navtrain as the target domain for fine-tuning and evaluation. Shortlist and mixing rules [proposed]: `P1_REQUIREMENTS.md` §3. **First build [agreed 2026-10-27]:** OpenScene trainval only, 10k–100k samples (`PRETRAIN_V1_PLAN.md`). **Changed [agreed 2026-11-08]:** still OpenScene only, now v1-large (100k) and v1-xl (200k, anchors ≥ 1.0 s), built on Anvil (`PRETRAIN_V1_PLAN.md` §10). **Changed [agreed 2026-11-09]:** "aim to collect lots of data", navtrain's included. Proposed: the v1.0-pool build, the whole 0.5 s train pool with four views, v1-nt, v1-xl-mix, v1-nt-mix and v1-all (`PRETRAIN_V1_PLAN.md` §11). **Changed [agreed 2026-11-10]:** "Try to max out the available data first then train", and dev re-split ("If it does not harm the integrity of training go for it"). Proposed: the v1.0-full build, every frame that passes the rules (690,529), dev-v2 from 40 held-out val logs, v1-full = 675,701 train (`PRETRAIN_V1_PLAN.md` §12) |
| D7 | Sensors referenced | Front camera only vs all 8 cameras + LiDAR + calibration | **Front camera images only [agreed 2026-10-27]**, native, not rectified. The other cameras' paths are recorded but not downloaded |
| D8 | Decision vocabulary | Rule-based meta-actions vs teacher-defined | **Rule-based**: deterministic and checkable; calibrate in P2 |
| D9 | Reasoning labels | Teacher model; hindsight (sees the future) vs causal prompting; review protocol; budget | **Decide from the P5 pilot**, not upfront. Include ReCogDrive's released navtrain QA as a comparison arm (`DATASETS.md` §1g) |
| D10 | Licences / terms | OpenScene / nuPlan dataset terms; teacher model output terms | **Verify before generating or sharing derived data.** First pass in `DATASETS.md` §3; the full licence texts are not yet read |
| D11 | Versioning | Release policy | Semantic versions, immutable releases; experiments log the dataset version |
| D12 | Instructor cues (context for the 0.8B) | Automated from the logs (rules) or a large vision model, vs hand annotation | **Hand annotation first, iteratively, with documentation [agreed 2026-12-03]:** "feel free to change the training data. It is important however to do so iteratively with good documentation. This should not yet be fully automated data annotation yet, to do so we will probably use a larger model vision model honestly. But for now just annotate a couple hundred or so yourself and we will use that." Cues v0: about 200 training scenes and about 100 dev-v2 scenes for measuring, hand-written by the session in the reasoner's style; guide, versions and files in `docs/training_data/cues_v0/` |

## 6. What I need from you
1. **Process:** agree or change the principles (§2) and the phases (§4).
2. ~~**Priorities**~~ **Answered 2026-10-20:** a and b first; c and e deferred.
3. **P2 data:** OK to download the navtrain logs on Anvil (`trainval-logs`, ~14 GB, one archive) plus one of the 32 `navtrain-current` camera chunks for the visual checks? I'll write the audit script only after P1 is agreed.
4. **P1 sign-off:** agree or change `P1_REQUIREMENTS.md`.

## Using the prototype meanwhile
Only for environment smoke tests on a few logs:
```bash
MAX_LOGS=5 sbatch --partition=gpu-debug --time=00:30:00 scripts/anvil/data_pipeline/extract_navtrain.sbatch
```
Don't run the full extraction or any teacher labelling until the v1 design is agreed.
