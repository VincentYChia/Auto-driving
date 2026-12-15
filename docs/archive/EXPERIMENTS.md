# Pilot experiment design: which data and training give the best pilot [proposed 2026-11-11]

The researcher's direction (2026-11-11):
- More epochs, the 4-past-poses prompt (pilot_v1.2) and more data all look like they help, so keep going, and design the runs so we can say which data and training give the best results.
- Then, the same day: "176k should always work better than 100k so we should not run 100k when we can run 176k. The larger the better." The goal is the best capability, as fast as possible, while still knowing what made it best.

- And, later that day: "We are assuming more data in the dataset is better and 4 past poses is better (although blinding can be tested)." Blinding (ego dropout) and epochs are the factors to push, finding where each stops helping. The 490k result is wanted before the Nov 16 outage if possible, without skipping or weakening any comparison.

So every new run uses at least the 176k set and the v1.2 prompt, and the factors are tested there: blinding, epochs, vision encoder and seed. Blinding so far: 0.8 lost to 0.5 on NAVSIM at 45k (−0.010, CI −0.014 to −0.006). 0 against 0.5 was only compared on dev, on the 11k smoke set, where 0.5 cost 0.05 m on full input. So the levels bracket 0.5: 0.25 and 0.7. The 490k set carries the best-capability runs. Runs on 100k are only the ones already finished or nearly finished. This file is the plan and its status. Results land in `README.md` (tables) and `results/`.

## Base recipe and what varies
- **Fixed for every new run:** Qwen3.5-0.8B LoRA rank 32, lr 2e-4 cosine with 3% warm-up, ego dropout 0.5 (training batches only: dev and NAVSIM always see the ego state and the past poses), vision encoder frozen, batch 4 × accumulation 4 on the lab RTX 4090, per-epoch snapshots, prompt pilot_v1.2, seed 0.
- **Factors:**
  - Distinct samples: 100k (v1-large), 176k (v1-xl-nd), 490k (v1-full-thin).
  - Epochs: 3, 4 or 6.
  - Prompt: v1.1 or v1.2.
  - Composition: uniform draw, NAVSIM's navtrain scenes, or a navtrain-rich mix.
  - Vision encoder: frozen or trained.
  - Model: 0.8B or 2B.
- **Confound to keep in mind:** the sets differ in mix as well as size. Las Vegas is 72% of v1-xl-nd and 70% of v1-full-thin. Stay-stopped samples are 13.5% and 7.5%. Size comparisons are of the sets as built.

## Measurements (the same for every run)
1. **NAVSIM PDMS** on all 12,146 navtest scenes (v1.1 devkit), paired against the comparison run on the same scenes, with a 95% bootstrap CI over scenes. This is the decision metric.
2. **dev-v2 ADE** on the same seeded 1,000 of dev-v2's 2,000 samples for every run, old and new: the prediction job runs it (`eval_dev_v2.json`). The old dev (dev-v1) stays in `eval.json` for runs whose view carries it.
3. **Train ADE** on 1,000 of the run's own training samples, overall and per epoch: the fit and memorization check behind the instinctual-layer target.

**Dev is not NAVSIM (V, 2026-11-11):** v1-nt has the worst dev ADE and the best PDMS. Our dev draws from all frames, while navtest keeps only NAVSIM's non-trivial scenes. So compare dev only between runs on the same training mix. The 743 navtrain tokens inside dev-v2's 2,000 could make a NAVSIM-matched dev subset [proposed].

**Decision rule:** a level wins when its paired CI excludes 0 and the gain is larger than the seed-to-seed difference (run N1), with dev-v2 agreeing in direction. One seed per run otherwise; the paired CI covers scene sampling, not training noise, which is why N1 exists.

## Schedule from 2026-11-11 evening [agreed]
The researcher: "Ok keep going I want to see how far we get with just this. Then we will introduce things like action heads and RL. As well as narrators I think." Two datasets, both with prompt v1.2: the 490k set (v1-full-thin) and **v1-hard** (236,133: every navtrain frame 96,353, the moving frames at least as hard as navtrain's easiest quarter 132,344, standstills thinned to one per 20 s 7,436; `data_pipeline/v1/derived_sets.py`, view cut from the 490k view by `subset_view.py`). The 176k set is no longer one of them, so P2 is parked (checkpoint kept) and its factor runs are replaced by minis.

**Revised 2026-11-11 ~19:50 [agreed]:**
- **Researcher's words:** "The prompt is fine. I like its minimal. Go for 7 minis... Right after that we should train the 490k versions. We should also test of Navsim the results of the minis as we get them."
- **Prompt:** v1.2 stays.
- **Minis (7 of the 18):** 4 references, on both sets at seeds 0 and 1, give the dataset answer and the noise floor. 3 settings run on v1-hard only: ego dropout 0.25, ego dropout 0, and the vision encoder trained.
- **Why the rest were cut:**
  - At 2,500 steps the learning-rate minis favour the higher rate whatever is true for a full run.
  - Rank 64 is the setting least likely to matter at this size.
  - Running every setting on both sets doubled the cost.
- **Win rule:** a setting wins when its paired NAVSIM gain over `mini-hard-base-s0` is larger than the seed-to-seed gap. That gap is hard-s1 vs hard-s0, with thin-s1 vs thin-s0 as a second estimate.
- **Full runs right after the minis, one per queue:** the 490k set (S3) and v1-hard (H1), both 4 epochs.
  - Each starts at the standard recipe as soon as its queue frees, so the GPU doesn't idle while the mini scores come in. On queue 1 that is S1 resuming at its checkpoint.
  - If a setting wins, both restart with it. If none does, S1 *is* S3.
- **After them:** F1 (the 490k adapter + 1 epoch of v1-nt), then H2 (v1-hard, 8 epochs).
- **Every mini is scored on NAVSIM as it lands.**

| Queue | Order (2026-11-11 19:50) |
|---|---|
| 1 | mini-hard-base-s0 (running), mini-hard-base-s1, mini-hard-visfull, then the full 490k run (`v1fullthin-p12-ep4`, provisional standard recipe) + predictions, then F1 + predictions |
| 2 | mini-thin-base-s0 (running), mini-thin-base-s1, mini-hard-drop25, mini-hard-drop0, older adapters' dev-v2 evals, then H1 (`v1hard-p12-ep4`, provisional standard recipe) + predictions |

### Mini results (2026-11-12, V)
NAVSIM v1.1 PDMS on all 12,146 navtest scenes (0 failed, 0 fallbacks, 12,146 unique predictions each). Each mini: 0.8B, prompt v1.2, 2,500 steps (40,000 samples). Paired differences use a 95% bootstrap CI over scenes; aggregates are in `../docs/navsim_eval/results/qwen35-0.8b-mini-*`. Dev and train ADE come from 200 samples (dev = dev-v2, drawn from all frames).

| Mini | PDMS (95% CI) | Paired vs `hard-base-s0` | Scenes scoring 0 | Dev ADE | Train ADE |
|---|---|---|---|---|---|
| hard, vision encoder trained | **0.769 (0.762–0.775)** | **+0.036 (+0.031 to +0.041)**; vs hard-s1 +0.044 | 15.5% | 0.792 | 0.736 |
| hard, standard, seed 0 | 0.733 (0.726–0.739) | — | 18.8% | 0.821 | 0.742 |
| hard, standard, seed 1 | 0.725 (0.718–0.732) | −0.007 (−0.012 to −0.003): the seed gap | 19.4% | 0.850 | 0.804 |
| hard, ego dropout 0.25 | 0.725 (0.718–0.731) | −0.008 (−0.013 to −0.003); vs hard-s1 −0.000 | 19.6% | 0.852 | 0.809 |
| hard, ego dropout 0 (never blinded) | 0.716 (0.710–0.723) | −0.016 (−0.022 to −0.011); vs hard-s1 −0.009 | 20.3% | 0.848 | 0.785 |
| 490k, standard, seed 0 | 0.697 (0.690–0.704) | −0.036 (−0.041 to −0.031) | 21.6% | 0.740 | 0.700 |
| 490k, standard, seed 1 | 0.688 (0.681–0.695) | vs hard-s1: −0.037 (−0.042 to −0.032); vs thin-s0: −0.009 (−0.014 to −0.004) | 22.5% | 0.784 | 0.715 |

- **Dataset (D):** at equal compute (40,000 samples), v1-hard beats the 490k set by 0.036 at seed 0 and 0.037 at seed 1. The seed-to-seed gap is 0.007 (hard) and 0.009 (490k), so the dataset effect is about 4–5× the noise.
  - Dev ADE ranks the sets the other way (490k 0.74–0.78, v1-hard 0.82–0.85), because dev is drawn from all frames, like the 490k set. As before, dev ADE only compares runs within one training mix.
  - Caveat: in 40k samples the v1-hard draw holds ~41% navtrain against ~20% for the 490k draw, so this measures composition at a fixed budget. The full runs (4 epochs each, and H2 at equal compute) test it at length.
- **Settings:**
  - **Vision encoder trained wins:** +0.036 vs seed 0 and +0.044 vs seed 1, 4–6× the seed gap, with every sub-score up (NC 0.966 vs 0.956, DAC 0.872 vs 0.845, EP 0.716 vs 0.682). It trains 122M parameters instead of 22M and is only 5–8% slower.
  - **Ego dropout 0.25 does not win:** within the seed gap.
  - **Never blinding (ego dropout 0) loses:** −0.016 vs seed 0, about 2× the seed gap. Some blinding helps; 0.25 vs 0.5 makes no difference, so 0.5 stays.
- **Decision (agreed rule):** both full runs restart with the vision encoder trained (2026-11-12 09:05).
  - S1 (the standard recipe) is parked at step 7,285 with its checkpoint kept.
  - S3 = `v1fullthin-p12-visfull-ep4` (queue 1) and H1 = `v1hard-p12-visfull-ep4` (queue 2, after the last mini and the dev-v2 evals).
  - Each trains (`TRAIN_ONLY=1`), then predicts navtest, then runs the remaining evals, so the NAVSIM score comes first.
  - F1 now starts from S3's adapter.
  - If ego dropout 0 also wins, both restart with it too. (It lost; 0.5 stays.)
- **Researcher, 2026-11-12 ~10:00:** "We run the full complete training on v1 hard I think. Then we run full training on full 490k. Make sense? Once we get one trained we should test it." Also: "You can train one at a time that is fine. It should train a bit faster if it fits too."
  - One GPU job at a time on queue 1 (E-cores 16-31). Queue 2 stays empty.
  - **Order:** H1 train (310, started 10:23) → H1 navtest predictions + dev-v2 (311) → S3 train (320, resumes at its step-2,300 checkpoint) → S3 predictions (321) → the long evals of both (330/331) → older adapters' dev-v2 evals (340).
  - F1 and H2 are parked until these two results are in.
  - **2026-11-13:** H2 (`v1hard-p12-visfull-ep8`: H1's recipe for 8 epochs, equal compute to S3) queued after 340 so the GPU trains through the Anvil outage (researcher: "sure we can just queue that. no harm there, we can always change"): 350 train (~59 h at 0.56 steps/s), 351 navtest predictions + dev-v2 eval + replay drives, 352 evals (reusing H1's baselines). F1 stays parked.
  - **H1 result (2026-11-13, V):** NAVSIM 0.856 (0.851–0.861), the new best. Paired vs v1-nt +0.027 (+0.023 to +0.032), vs `mini-hard-visfull` +0.088; 0 failed, 0 fallbacks; zeros 7.3%. The H100 twin of the 176k run, `xlnd-visfull-ep4s` (vision trained, prompt v1.1), scored 0.832: +0.025 (+0.020 to +0.029) over the same run frozen, so the minis' vision result holds at full length. Details in README.md. S3 (490k) resumed at 18:12 from its step-2,300 checkpoint, ~0.56 steps/s, ~122,000 steps: ends ~Mon Nov 16 06:00, inside the Anvil outage, so its score comes Wed Nov 18.
  - **S3 result (2026-11-18, V):** NAVSIM 0.847 (0.842–0.851): H1 stays the best. Paired S3 − H1 −0.009 (−0.013 to −0.006), every sub-score slightly lower. Against v1-nt +0.018 (+0.013 to +0.023), against `xlnd-visfull-ep4s` +0.015 (+0.011 to +0.019). 0 failed, 0 fallbacks; zeros 7.9%. At full length v1-hard still beats the 490k set, by 0.009 instead of the minis' 0.036, with half the samples seen. S3's training finished Mon Nov 16 07:04 (62 h). Its score job ran after the outage, as the autopilot's first pull at 08:38. H2 started Mon 17:04 and ends ~Thu Nov 19 05:00. Details in README.md.
  - **H2 result (2026-11-19, V):** NAVSIM 0.856 (0.852–0.861): a tie with H1. Paired H2 − H1 +0.000 (−0.004 to +0.004); TTC −0.005 (−0.008 to −0.002), other sub-scores within noise. Against S3 at equal compute +0.010 (+0.006 to +0.013), against v1-nt +0.028. 0 failed, 0 fallbacks; zeros 7.3%. Training ended Thu Nov 19 ~04:15 (59 h). Dev ADE 0.821 vs H1 0.771 and dev loss climbing from epoch 5 (0.19 → 0.34): epochs 5–8 memorize without hurting NAVSIM. So v1-hard wins per GPU-hour as well as per epoch, and 4 epochs is enough; H1 stays the reference. The score waited 3 h 25 min in shared and debug, then ran on `wide` (14 min wait, 1:51 run). Details in README.md.
  - **S3 epoch snapshots (2026-11-19, V):** researcher: NAVSIM scores for the trained 490k models not yet tested. Desktop job 353 predicted S3's `epoch_1`–`epoch_3` adapters (10:09–13:25); the autopilot pulled each and the scores ran on `wide` and `debug`. PDMS by epoch 0.773 / 0.819 / 0.845 / 0.847 (epoch 3 → 4 +0.002, −0.001 to +0.005, a tie) while dev ADE is best after epoch 2 (0.600 m): dev ADE picks the wrong epoch, so checkpoint choice uses NAVSIM. The cosine schedule spans all 4 epochs, so a snapshot is not an equal-length shorter run. This fills the epoch test the plan gave to S1's snapshots. H1's epoch 1–3 and H2's epoch 1–7 snapshots are still unscored. Details in README.md.
  - **NAVSIM scoring stays the standard test (researcher, 2026-11-13: "the Navsim test being comparable so our scores can be compared 1 to 1"):** every PDMS here is NAVSIM's own `run_pdm_score.py` (v1.1 devkit, 3e8291b) on the full official navtest split (12,146 scenes, the devkit's `navtest` scene filter), the default scorer config, only the agent swapped for our precomputed paths; each result requires 0 failed scenes and reports fallbacks. Checks: NAVSIM's constant-velocity agent 0.2065 vs the published 20.6, its human agent 0.946 vs the published 94.8 (V). Subsets (hard scenes, demo drives, failure analysis) are analysis only, never a headline score.

The plan before this revision:

| ID | Run | Queue | What it answers | Est. scored |
|---|---|---|---|---|
| S1 | `v1fullthin-p12-ep4` (490k, standard recipe, 4 epochs, snapshots) | 1 | the 490k set; its epoch snapshots give an epochs curve | Sat Nov 14 |
| m* | 18 minis (below) | 2 | which settings win, on both sets | Wed–Fri, as each lands |
| F1 | S1's adapter + 1 epoch of v1-nt (`INIT_ADAPTER`) | 1, after S1 | big set first, then navtrain (the WAM-Diff / WAM-Flow / DriveVLA-W0 recipe) vs either alone | Sat Nov 14 |
| H1 | v1-hard, winning settings, 4 epochs | 2, after the minis | v1-hard at its best settings | Sun Nov 15 |
| S3 | 490k, winning settings, 4 epochs | 1, after F1 | the 490k set at its best settings: against H1 at equal epochs | Wed Nov 18 (after the outage) |
| H2 | v1-hard, winning settings, 8 epochs | 2, after H1 | equal compute to S3 (1.89M vs 1.96M samples seen): which data per GPU-hour; and v1-hard's epochs | Wed–Thu Nov 18–19 |

**Minis:** 2,500 optimizer steps (40,000 samples, a random draw of the set; the cosine schedule ends at the mini's last step, `MAX_STEPS`), small post-training evals (`EVAL_SAMPLES=200`), then all 12,146 navtest scenes and the same 1,000 dev-v2 samples. About 2.4 h each on one queue. Every setting runs on both sets, in this order: the standard recipe with seeds 0 and 1 (the noise floor, and a first dataset hint); ego dropout 0.25, 0.7 and 0 (standard 0.5); vision encoder trained; learning rate 1e-4 and 4e-4 (standard 2e-4); LoRA rank 64 (alpha 128, the same alpha/rank ratio). A setting wins when its paired NAVSIM gain over the seed-0 mini is larger than the seed-to-seed gap, on both sets. If the gap is too large to separate settings, the minis get longer. Minis cannot test epochs: S1's snapshots and H1 vs H2 do. A small effect at mini length may not hold at full length; the full runs check the winners.

**Applied on the desktop 2026-11-11 18:12** (after it hung ~14:31–14:54 and was rebooted at 17:44): queue 1 runs P1's remaining predictions, then S1, then F1 (`qwen35-0.8b-v1fullthin-p12-ep4-then-nt-ep1`, standard recipe from S1's adapter). Queue 2 runs the 18 minis as `qwen35-0.8b-mini-{thin,hard}-{base-s0, base-s1, drop25, drop70, drop0, visfull, lr1e-4, lr4e-4, rank64}`, each setting on the 490k set, then on v1-hard, then the older adapters' dev-v2 evals. The v1-hard view was cut on the desktop from its 490k view; its train and dev files match Anvil's sha256. P2 and its prediction job are parked with the step-11,000 checkpoint. The 176k factor runs and S2 are set aside, not deleted. First mini: ~0.55 steps/s while sharing the GPU with a prediction job.

## Earlier runs

| ID | Run | Distinct samples | Epochs | Prompt | Answers | Against | Status (2026-11-11) |
|---|---|---|---|---|---|---|---|
| B0 | `v1pilot-egodrop50` | 45k | 2 | v1.1 | baseline | | 0.752 |
| B1 | `large-ep3` | 100k | 3 | v1.1 | | | 0.779 |
| B2 | `xlnd-ep4s` | 176k | 4 | v1.1 | | B1: +0.028 (+0.024 to +0.033) | **0.807** |
| P0 | `v1large-p12-unmasked-ep3` | 100k | 3 | v1.2, poses never blinded | variant | B1: +0.005 (+0.001 to +0.010) | 0.784 |
| P1 | `v1large-p12-ep3` | 100k | 3 | v1.2 | prompt at 100k | B1 | **0.786**; B1: +0.007 (+0.003 to +0.012); P0: +0.002 (−0.003 to +0.006), so blinding the poses line makes no difference. Predictions resumed after the desktop hang |
| C1 | `v1nt-p12-ep3` | 81k navtrain | 3 | v1.2 | composition: NAVSIM's own scenes | P1 | **0.829, best**; +0.021 vs B2 (+0.017 to +0.026) with half the data. Dev ADE ranked it worst |
| **P2** | `xlnd-p12-ep4` | 176k | 4 | v1.2 | prompt at 176k; the frozen 176k reference | B2 | parked 2026-11-11 evening (176k is no longer one of the two sets); checkpoint kept, so it resumes exactly if wanted |
| **S1** | `v1fullthin-p12-ep4` | 490k | 4 | v1.2 | size 176k → 490k; best-capability candidate | P2 | queue 1, after P1's predictions (~19:00 2026-11-11); ~122k steps at ~0.5/s, predictions ~Sat afternoon, scored before the outage |
| VX, E1, D25, N1, D70 | `xlnd-p12-*` (vision, 6 epochs, dropout 0.25 / 0.7, seed 1) | 176k | | | | P2 | dropped 2026-11-11 evening: the same questions now run as minis on the 490k set and v1-hard |
| S2, M2 | 490k with vision trained; 2B on 176k | | | | | | dropped: S3 takes the winning settings; 2B waits for a dataset winner |
| V2 | `xlnd-visfull-ep4s` (H100) | 176k | 4 | v1.1, vision trained | vision encoder at v1.1 | B2 | Anvil `ai`, over half done; continuation queued |
| — | dropped 2026-11-11 (100k) | | | | | | `v1large-p12-visfull-ep3` stopped at 14%; the 100k seed replicate, v1-large 6 epochs, v1-nt-mix and 2B on 100k (4090 and H100) never started |

## How the pairs combine
- **Every factor against P2.** P2 (176k, 4 epochs, v1.2, ego dropout 0.5, frozen, seed 0) is the reference. VX changes only the vision encoder, E1 only the epochs, D25 and D70 only the blinding rate, N1 only the seed, S1 only the set (490k), M2 only the model.
- **Blinding:** D25, P2 and D70 give three points (0.25, 0.5, 0.7). If 0.25 wins, 0 comes next. If both neighbours lose, 0.5 is near the best. P0 against P1 (tonight) also shows what blinding the poses line adds at 100k: P0 blinds only the ego state, P1 blinds both. P2 against B2 is the prompt at 176k, and P1 against B1 the prompt at 100k.
- **Noise:** N1 against P2 is the seed-to-seed difference. A factor's gain counts only above it.
- **Best capability:** S1 is the expected best. Its successor S2 combines the winners: vision trained if VX beats P2, otherwise the epochs E1 points to.
- **Per-epoch curves:** dev and train curves come free from the snapshots. An epoch-k snapshot of a longer run is not the same as a k-epoch run, because its learning rate has not decayed. So snapshots show trends, and only final adapters are scored on NAVSIM.
- **Distinct data vs repetition at matched samples seen:** S1's epoch-2 snapshot (980k samples seen) against E1 (1.06M). Score that snapshot on NAVSIM if the dev curves leave it open.
- **2B** stays at key points: M2 on the 176k set, not 100k.

## Can the data grow past 490k?
**Within nuPlan, no.** v1-full-thin (490k) is every usable front-camera frame of OpenScene's trainval logs at 0.5 s, with long standstills thinned. v1-full (676k) adds back 186k standstill frames, which repeat the same image and path. Beyond that, the options are (sizes and terms from `docs/training_data/DATASETS.md`; [proposed], each needs the researcher's sign-off before any download or build):

| Source | What it adds | Size | Cost and risk |
|---|---|---|---|
| Mirror augmentation | — | — | **Ruled out by the researcher (2026-11-11):** "Avoid mirroring I don't really want to deal with anything that adds in" |
| nuReasoning (Motional, Sep 2026) | NAVSIM-like inputs (8 cameras, ego, route commands, map), the nuPlan maker's data | 20k × 20 s = 105 h at 10 Hz (V); at 0.5 s, with 1.5 s of history and 4 s of future inside each clip, about 29 anchors per clip, so roughly 580k samples (D) | Overlap with nuPlan logs, and so with navtest, is unknown and must be checked before any use. Rig differs (D). Non-commercial terms (V) |
| nuPlan sensor blobs at 10 Hz | Frames between our 0.5 s anchors, same drives | 5× the frames; 19 TB (V) | Mostly near-duplicates of frames we have. Worth it only if S1 shows denser sampling helps |
| L2D (Yaak) | 6 cameras, GPS, IMU, CAN, route waypoints | 100k episodes, 500+ h (V) | Germany, a different rig, some learner drivers (V); licence Apache-2.0 (R) |
| CoVLA, ZOD, Waymo, WOD-E2E, Argoverse 2, nuScenes | Front camera + ego path | 30k to ~600k frames each (R/D) | New rigs and cities, left-hand traffic (CoVLA), a converter per dataset |

### What the 490k set is made of (2026-11-11)
One source: nuPlan through OpenScene's 2 Hz release, 1,270 training logs in 4 cities. Every one of the 489,771 rows carries four real past poses (−1.5 … 0 s; the build requires the whole −1.5 … +4.0 s window with no timing gap), and so does every dev-v2 row and every navtest scene. The rows by difficulty, where "hard" means a constant-speed, constant-heading path ends at least 3.9 m from the human's at 4 s (navtrain's 25th percentile; a proxy for NAVSIM's filter, which uses the score of that path; counts V, categories D):

| | Rows | Share | Las Vegas |
|---|---|---|---|
| navtrain (NAVSIM's non-trivial scenes; 96,353 of its 103,288) | 96,353 | 19.7% | 66% |
| Hard, not in navtrain (≥ 3.9 m) | 132,112 | 27.0% | 65% |
| Medium (1–3.9 m) | 168,240 | 34.4% | 72% |
| Easy, moving (< 1 m) | 60,125 | 12.3% | 74% |
| Standing still (path under 0.5 m; thinned to one per 5 s per log) | 32,941 | 6.7% | 79% |

v1-full (676k) holds the same moving rows plus 186k more standstill frames. Standstill frames stay in every set, thinned, never removed (researcher, 2026-11-11).

## Order and compute
- Each 4090 queue trains about 8.4 samples/s (0.8B, both queues sharing the GPU), so roughly 0.73M samples a day per queue.
- Anvil (and with it the only route to the 4090) is down from Nov 16 04:00 to Nov 18 06:00. The queues run on their own through it. Scoring and copies wait until it is back.

## Path-generator heads: the week of 2026-11-19 [agreed: researcher approved the head plan 2026-11-19]

> **2026-11-19 20:50: superseded, pending the researcher's review, by `docs/archive/HEADS_PLAN.md`.** That plan adds a held-out validation split (navdev) for every choice, a layer test for every method, a regression control, leave-one-out runs, 3 seeds, and matched RL with seeds. The definitions below still apply.

The test plan is `docs/research/heads/head_test_plan.html`, with the research behind it in `docs/research/heads/`. The code is in `pilot_sft/heads/`. Every model is kept (`MODELS.md`), and results go into `docs/archive/GAPS.md` under its strict rule. The current state is always in `docs/archive/STATUS.md`, and notes from other computers go in `docs/archive/INBOX.md`.

### Definitions (used in this file, `docs/archive/STATUS.md` and all reports)

| Term | Meaning |
|---|---|
| **H1 (the backbone)** | Qwen3.5-0.8B vision-language model, LoRA-fine-tuned (its vision encoder too) on the 236,133 v1-hard training samples to write the future path as text. Input: one front-camera image (640 px wide), speed, acceleration, yaw rate, 4 past poses (x, y, heading) and the route command. Output: 8 waypoints (x, y), 0.5 s apart, 4 s ahead. NAVSIM PDMS 85.6. Its weights are frozen (not changed) throughout this work. |
| **Path generator** (the "action head" of the papers) | A separate neural network, 41M parameters (12 transformer blocks, width 384), that replaces H1's text output. It reads H1's stored features and outputs the 8 waypoints directly as numbers, and can output several candidate paths per scene. |
| **Stored features** | H1's internal vectors after decoder layers 12, 18 and 24 (of 24): 1,024 numbers per token, 416–420 tokens per scene (220 image tokens, plus the vision-start and vision-end markers, the prompt text and the start of the answer). Computed once for every training, dev and navtest scene and saved on the desktop (about 650 GB), so path generators train without re-running H1. |
| **Generation method** | How a path generator turns "no path yet" into a path. **A**: masked discrete diffusion over 16 path tokens. **B**: continuous Gaussian diffusion (DDIM) on the coordinates. **C**: flow matching from a narrow random start. **D**: anchored diffusion, which refines 20 typical paths and scores each. |
| **Path token, bin** (method A) | Each of the 16 numbers of a path (x and y of 8 waypoints) is rounded to a grid. With 0.1 m bins, x has 951 possible values (−5 to 90 m) and y has 901 (−45 to 45 m). |
| **Generation steps** | How many times the path generator is applied to refine a path, from blank tokens (A), noise (B, C) or noised typical paths (D). Fewer steps is faster. |
| **Configuration** | A generation method plus all its settings: the stored layers read, bin size, label type, losses, steps. Named A0–A4, A-0.25m, A-0.05m, B, C, D. |
| **Training run** | One complete supervised (imitation) training of one configuration from a random start. The model learns to reproduce the human driver's recorded path: 20 epochs over the 236,133 training scenes, one saved weight file per epoch. About 40 min (one stored layer read) to an estimated 2 h (three) on the RTX 4090. |
| **Epoch** | One pass through all 236,133 training scenes. |
| **Seed** | The random starting point of a training run. A second seed means the same configuration retrained from a different start, which measures run-to-run variation. |
| **Layer test** (the "layer probe") | Two training runs of configuration A1 that differ only in the stored layers read: layer 24 alone, against layers 12, 18 and 24. The result fixes which layers every later configuration reads. |
| **Continuity series** (A's "ladder") | Configurations of method A that each add exactly one feature making the discrete tokens behave more like continuous numbers. **A0**: plain bins, with no notion of distance. **A1**: bin embeddings that encode each bin's position in metres. **A2**: adds soft labels (neighbouring bins get partial credit). **A3**: adds a position-error loss, and reads each coordinate as the probability-weighted average of the bins around the chosen one. **A4**: adds a continuous offset within the chosen bin. **A-0.25m and A-0.05m**: A1 with 0.25 m or 0.05 m bins. |
| **Single-path PDMS** | The headline metric: NAVSIM v1.1 PDM score (0–100) of one path per scene, averaged over all 12,146 navtest scenes with NAVSIM's own scorer, as in published papers. The path is the generator's own top choice (A, D), or one path from a fixed random seed (B, C). |
| **Best-of-6 (oracle)** | Generate 6 candidate paths per scene, score every one with NAVSIM, keep each scene's best, and average. It cannot be used while driving, since scoring needs the recorded future; it measures how much a learned selector could gain. |
| **Diversity** | Mean distance in metres between the endpoints of the 6 candidates, and their mean pairwise average displacement. |
| **Dev ADE** | Average distance (m) between the predicted and the recorded path on 2,000 held-out dev scenes. A quick training check, never used for decisions, because it ranked S3's epochs wrongly. |
| **Sanity check** | Before more training runs are queued, the first configuration must score clearly above constant velocity (20.7 PDMS) and reach a dev ADE near H1's text output (0.77 m). Otherwise there is a bug. |
| **Metric cache** | NAVSIM's precomputed data per scene (other road users' future boxes, the map's drivable area, the reference route), needed to score any path on that scene. navtest's exists; navtrain's (NAVSIM's navtrain split lists 103,288 scenes; 80,626 of them are in our training data, the v1-nt set) is being built on Anvil for RL. |
| **RL stage** (reinforcement learning, GRPO) | After imitation training, the path generator is trained to raise NAVSIM's score directly. For each training scene it samples 8 candidate paths, NAVSIM scores each, and the update makes the higher-scoring candidates more likely. **Matched**: the same number of updates, scenes, candidates per scene and learning rate for every method. **Short**: about half a pass over navtrain per method, for the comparison. **Full**: 1–2 passes, only for the chosen method. |
| **RL recipe** (RL0–RL7) | One fixed set of RL settings: learning rate, KL strength, candidates per scene × scenes per update, advantage form, BC term, SD floor. `docs/archive/HEADS_PLAN.md` R12 and R13 list them. A **recipe run** is 500 updates of one recipe on A or D (seed 0), used only to choose the recipe for phase 4. |
| **Advantage** (GRPO, Dr. GRPO) | How much an update favours each candidate. **GRPO:** its score minus the mean of its scene's 8 candidates, divided by their standard deviation (SD). **Dr. GRPO:** the score minus the mean, with no division, so near-equal candidates are not pushed apart as if they differed a lot. |
| **BC term** | Behaviour cloning: the method's own imitation-training loss on the logged paths, added to the RL loss with a weight set at the start so its gradient is as large as the RL term's. It ties the policy to the logged driving. |
| **SD floor** | For methods whose steps are Gaussian (B, C, D), the SD used inside the RL log-probability is at least 0.1, so a near-deterministic step (D's last refinement step has SD 0.01) cannot dominate the gradient. Sampling is unchanged. A's steps are not Gaussian, so it has none. |
| **Selector** | A third small network that, given a scene's stored features and K candidate paths from the chosen generator, predicts each candidate's PDM score and picks one. It is the usable version of best-of-K. |
| **Decision rule** | Fixed in advance. After the short RL stage, keep A if its single-path PDMS is within run-to-run noise of D's and its best-of-6 is equal or higher at 4 steps or fewer; switch to D if D is ahead by more than the noise. Noise is the measured seed-to-seed difference. |

The researcher's choices (2026-11-19):
- Explore all four head types, whatever the gain.
- File no GitHub issues.
- Run only what a comprehensive comparison needs; don't fill spare GPU time with extra runs ("don't just flood the computer with more work").
- Continue past the choice of method when the decision rule gives a clear winner.
- Keep the feature cache all week, and ask before deleting it.
- Commit everything allowed, and keep the repo text current and descriptive.

Order. The 4090 runs one job at a time, scoring uses the CPUs, and the RL code is written while the GPU trains.
1. **Store H1's features** (job 360): layers 12, 18 and 24 from the image on, for v1-hard train, dev, navtest and replay_v2. Done 2026-11-19 ~19:45.
2. **NAVSIM scoring on the desktop:**
   - Install the same unmodified v1.1 devkit and copy navtest's metric cache.
   - Re-score H1's predictions. Use the desktop only if all 12,146 per-scene scores equal Anvil's.
   - Otherwise, batch the scores into Anvil CPU jobs.
3. **Layer test** (jobs 361, 362): two training runs of configuration A1, reading layer 24 alone against layers 12, 18 and 24.
   - **Sanity gate before anything else is queued:** the first configuration must clearly beat constant velocity, and its dev ADE must be within reach of the text pilot's 0.77 m. Otherwise debug first.
   - **Choice:** higher single-path PDMS. Under 0.5 apart, the higher best-of-6. Still tied, the last layer alone (a third of the reading).
4. **A's continuity series** on the chosen layers, one training run per configuration:
   - A0: plain bins, with no notion of distance. This is the pure-discrete end of the scale, so A1's distance-aware embeddings are measured too;
   - A2: A1 plus soft labels;
   - A3: A2 plus the position-error loss and the averaged readout;
   - A4: A3 plus the continuous offset within the bin;
   - side arms at 0.25 m and 0.05 m bins.
5. **D (anchored, 20 anchors, 2 steps), B (DiT, predicting the path), C (flow, start σ 0.1)**, on the same body and layers.
6. **A second seed** of the best A configuration and of D: our own run-to-run noise for the decision rule.
7. **RL, a short matched stage** (same group size, updates and scorer budget):
   - A and D first; B and C if cheap.
   - Needs the navtrain metric cache (Anvil wide job 22320518), copied to the desktop.
8. **The choice of generation method** (plan step 7), by the decision rule:
   - keep A if it matches D within noise after RL and holds an equal or better best-of-6 at 4 steps or fewer;
   - switch to D if D wins by more than noise.

   Report it in `docs/archive/STATUS.md`, the README and an HTML report. With a clear winner, continue to the selector and full RL (researcher, 2026-11-19: "Continue if clear"). Plan those first, in this file, with the reason for each run. On a tie, stop and wait for the researcher.

Measured for every configuration:
- single-path PDMS at 1, 2, 4 and 8 steps, from the same weights;
- best-of-6 and a diversity measure;
- epoch 10 against final;
- dev ADE;
- generation time on the 4090.

A path generator that beats 85.6 gets the 20 s replay demo.

### Compute plan to Monday 2026-11-30 [proposed 2026-11-19]

**Goal:**
1. A controlled answer to "which kind of diffusion head, and how continuous": the same backbone, data and network body, scored on the full navtest before and after a matched RL stage. No paper has published this; it fills gaps H1–H10 in `docs/archive/GAPS.md`.
2. Then the instinctual layer's best single-path score with head + RL + selector, against 85.6 today. The published pattern suggests about 88–90; that is an extrapolation, not a promise.

**Speeds measured 2026-11-19:**
- Feature cache: 53 rows/s.
- A training run reading one stored layer: about 2 min per epoch, 41 min for 20 epochs (job 361).
- One NAVSIM score of all 12,146 navtest scenes on the desktop: 220 s on 12 threads, so about 1 h of CPU per training run (17 scores).

| Days | 4090 (one GPU job at a time) | Desktop CPU | Anvil CPU (<cpu-allocation>) | Why |
|---|---|---|---|---|
| Thu 19 – Fri 20 morning | Layer test: A1 reading layer 24 (job 361, trained; predictions in job 363) and A1 reading layers 12/18/24 (job 362, training) | Score both | navtrain metric cache (wide, est. Fri 19:05) | Settle the layers once, before the four heads are compared |
| Fri 20 | Continuity series A0, A2, A3, A4, A-0.25m and A-0.05m (6 training runs, about 5–12 h) | Score each | | "How continuous", one piece at a time |
| Fri 20 – Sat 21 (code) | RL code, tested on CPU, then a short trial on the layer test's A1 | Scorer throughput test | | RL is the riskiest and least-measured step; start it early, in parallel |
| Sat 21 | Configurations D, B and C (3 training runs); a second seed of the best A configuration and of D (2 training runs) | Score each; copy the navtrain cache (~55 GB) | | Complete the four types; measure our own run-to-run noise for the tie rule |
| Sun 22 – Mon 23 | Matched short RL: A and D, then B and C if the code carries over | RL rewards (PDM score per sampled path) | | The scores after RL decide; one recipe, budget and group size for all |
| Tue 24 | navtest paths from the RL-trained path generators | Score them | | The choice of method by the decision rule; report |
| Wed 25 – Thu 26 | If clear: 16 candidate paths per navtrain scene from the chosen path generator; train the selector (about 1–2 h) | Score candidates | Bulk-score candidates on `wide` | The selector learns to pick the best of K (published gain about +1) |
| Fri 27 – Sat 28 | Full RL stage of the chosen path generator (1–2 passes over navtrain, 10–20 h, limited by scoring speed) | RL rewards | | The larger published gains come from RL |
| Sun 29 | Final navtest score: path generator after full RL, plus the selector; the 20 s replay if it is a new best | Score | | The week's headline number |
| Mon 30 | Report: HTML on the home PC; numbers in `docs/archive/STATUS.md`, the README and `docs/archive/GAPS.md` | | | |

**Budget:**
- **4090:** about 45–70 GPU-hours of the ~260 available. The rest is left idle on purpose ("don't flood").
- **Desktop CPU:** the real limit (scoring and RL rewards on 16 E-cores), about 60–80 core-hours.
- **Anvil:** CPU only. The navtrain cache needs about 2 h on 128 cores; selector candidates about 2–4 h on 128 cores if the desktop's CPUs are busy.

**Not this week** (for the researcher to decide afterwards): unfreezing H1 and training it together with the path generator, RL on the backbone itself, and a 2B backbone. Each takes 1–2 days of GPU. They matter only if H1's frozen features turn out to cap every path generator.
