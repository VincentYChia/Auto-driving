# RL plan: the highest score, collisions first (from 2026-12-02)

**The researcher, 2026-12-02 ~09:25:** "You may continue with the RL plan. ... Same goal, increase the score as much as
you can. Avoiding collisions on the actual Navsim is a priority. Plan this out, research if you need, be inspired by
other works and RL/LLM principles." Earlier the same morning: "Try not to spend overly long on the RL for the 0.8B
model. I am curious if it helps."

- **Product:** one set of weights (R28's rule). Choices on navdev; navtest once per pick, collisions reported first.
- **Architecture:** inputs → 0.8B pilot → path generator → one path, with RL on the NAVSIM score; no K plans or
  selector (researcher, 2026-12-02; `docs/archive/RESEARCH_DIRECTION.md`).
- **Evidence:** three literature notes of 2026-12-02 in `docs/research/heads/notes/` (copies of the outer
  `research_notes/RL whole model and collisions/`): `collision_results_of_rl.md` (33 NAVSIM papers),
  `information_for_collisions.md`, `rl_llm_principles.md`. Tags: V verified in the source, R self-reported or snippet,
  D derived.

## 1. Where the points go

The single model (R28) on navtest, from NAVSIM's per-scene file (V). Each scene's loss is split exactly: a scene at 0
loses everything to its cause; otherwise TTC, progress and comfort lose their weighted share.

| Lost points | Single model (90.94) | H1, text output (85.61) |
|---|---|---|
| Collisions (scene at 0, plus 0.04 from half-scored static-object hits) | **1.83** | 1.69 |
| Time to collision under 1 s | **1.56** | 1.60 |
| Off the drivable area (scene at 0) | 1.92 | 5.67 |
| Progress | 3.70 | 5.39 |
| Comfort | 0.00 | 0.00 |
| **Total** | **9.06** | 14.39 |

- **Getting too close to other road users costs 3.4 points, and RL has not touched it since H1.** It cut off-road and
  progress losses instead. The logged human driver loses only progress (5.44).
- **Correction:** NAVSIM v1.1's PDMS has no driving-direction term. score = NC × DAC × (5 TTC + 5 EP + 2 C) / 12 is
  exact on all 12,146 rows; with DDC as a factor it is off by up to 1.0, and 162 of the 187 DDC = 0 scenes score above
  0 (V). Earlier write-ups that listed DDC as a gate were wrong; the reports are corrected.
- **Rivals:** the RL-trained single-sample models at 90–92 PDMS have a median NC of 98.6; ours, 98.10, is
  second-lowest. One NC point is about 121 scenes, worth about +0.9 PDMS (collision note, D).

## 2. Why RL has not moved collisions

**Measured** (desktop `exp/heads/diag_train_1201`, RL logs of seed 2's runs):
- On 4,000 of its own RL scenes the generator's deterministic path collides in **0.54%** of scenes before RL and
  **0.15%** after (NC 99.46 → 99.85). On navdev it is 1.9–2.2%, on navtest 1.8%.
- During RL, 1.6% of sampled paths collide at the start and 0.9–1.0% at the end. Groups whose 8 rewards are all equal
  (no gradient) rise from 23% to 38–41%.
- Every RL scene was in supervised training (v1-hard). The model has seen how each one ends, so on these scenes it
  rarely meets a collision it could learn from; RL raised its progress there (EP 82.6 → 92.2) where it knows speed is
  safe. On new scenes the same habits close on the car ahead, whose speed one image cannot show.

**Why a fixed collision penalty could not work (R29):** with group-centred advantages a penalty changes the gradient
only in mixed groups, where some of the 8 paths collide and some do not; in all-or-none groups it is a constant that
centring removes. At about 1% colliding samples few groups are mixed, and those are collisions on memorized scenes,
not the held-out kind (principles note, D).

**The literature agrees** (collision note):
- RL on a head with the VLM frozen moves NC by −0.2 to +0.4 (median −0.05, 6 papers). No paper shows a scalar
  collision penalty helping.
- What helped, each +0.3 to +1.1 NC: credit assignment (DiffusionDriveV2: colliding samples get advantage −1, the rest
  clamped at ≥ 0; AMPT: feasibility first), safety preference pairs (DriveDPO), a clearance reward (DIVER), a guided
  sample in all-fail groups (ELF-VLA), hard-case focus (R2SE), RL on the whole VLM (median +0.3 from NC ≥ 98; WAM-Diff,
  single frame, +1.1).
- The largest gains come from information: one past frame 1 s back, NC 96.6 → 98.3 and TTC 91.2 → 94.2 (DriveVLA-W0,
  from a model without ego history, so less for us); the true goal as an oracle, NC 98.4 → 99.8 (GoalFlow).

## 3. Steps

One GPU job at a time on the desktop. Each step answers one question and has its rule written before its runs.

### Step A. Diagnostics (Dec 2, CPU and one short GPU job)
- **A1. Caution curve** (done, see §4): the single model's navdev paths driven slower along the same shape (speed ×
  0.97, 0.94, 0.92, 0.90, 0.88, 0.85), re-scored on navdev and navdev_all. Question: does uniform caution remove the collisions, and at what cost in progress?
- **A2. Are safe paths in the policy's own samples?** 8 samples per navdev scene from the single model at its RL
  sampling setting; on the scenes where its deterministic path collides, how many have at least one safe sample. If
  most do, RL can shift probability toward them; if few do, the fix needs information, not reward.
- **A3. The human's margin.** How often the logged human path fails a 2-s time-to-collision check on the RL scenes,
  to set the margin reward of B2 so that it never asks for more caution than people show.

### Step B. Collision-aware RL on the path generator (cheap; overnight Dec 2–3)
Writer-only RL from the single model's weights (soup), 5,000 updates per arm (about 2.5 h each), Dr. GRPO + BC as now.
Every arm, and the soup itself, is also scored at the speeds of A1 (see §4): a slower setting that wins becomes part of
the one model by distilling the slower paths into the weights, checked on navdev before it counts.
- **B0, control:** the current recipe, continued. Exact settings (queued 2026-12-02 10:16 as GPU job `506b0_c-r152-l12-18-24-s2-soup-b0`, by `rl_screen.py step-b --arms b0`): from `heads/c-r152-l12-18-24-s2-soup/soup.pt`, R27's scenes (navtrain plus the new scenes passing navtest's filter), seed 2's BC weight, lr 1e-5, SDE a 0.7, 2 steps, 8 × 32 per update, RL seed 2, 5,000 updates, saves every 500, the average of saves 3,000–5,000, and navdev paths for every save. It runs after A2 (`0_a2_sample_safety`, `sample_safety.py --k 8`).
- **B1, safety-first credit** (DiffusionDriveV2, AMPT): a sample that collides (NC < 1) or leaves the road (DAC = 0)
  gets advantage −1; the other samples keep their Dr. GRPO advantage clamped at ≥ 0, so a group where every sample
  fails still gets a direction. Plus failure replay (R2SE, ELF-VLA): a quarter of each update's 32 scenes comes from
  a buffer of scenes where any sample failed a gate in earlier updates. Exact settings: B0's, plus
  `--adv safety --replay-frac 0.25` (`rl_head.py`, tested; GPU job `506b1_c-r152-l12-18-24-s2-soup-b1`, after B0).
  Every run now also logs the share of mixed and all-collide groups.
- **B2, margin reward** (DIVER, SafeAlign-VLA, Safe RLHF): B1 plus a penalty λ × [the path fails a 2-s
  time-to-collision check that the logged human path passes on that scene]. The check is NAVSIM v1.1's own TTC test
  with the ego projected 2 s ahead instead of 1 s (`pdm_server.py serve --ttc2 2`, `ttc_ok`); the logged path is
  scored as a ninth candidate. λ is a Lagrange multiplier, not a fixed weight: it starts at 0.5, and after 50 updates
  ln λ moves by 0.02 × the relative excess of the moving violation rate over half the first 50 updates' rate (at
  most 1 per update, λ in [0.01, 2]). Dense: it applies wherever a vehicle is close ahead, memorized scene or not.
  Exact settings: B1's plus `--margin-lambda 0.5 --margin-target 0.5 --margin-lr 0.02`, server `--ttc2 2` (tested;
  GPU job `506b2_c-r152-l12-18-24-s2-soup-b2`). **Queued only after** `pdm_server.py check` shows that the replica
  at 1 s equals NAVSIM's own TTC sub-score on every checked navdev scene.
- **Measure:** collision scenes on navdev_all (2,000 scenes, more power) and navdev; PDMS on navdev; TTC; EP.
- **Rule (registered with the code, before any run):** an arm is adopted if its navdev_all collision scenes are lower
  than B0's by 25% or more and its navdev PDMS is at least B0's − 0.2; among adopted arms, the fewer collisions win.
  Otherwise B0's recipe stays.

### Step C. RL on the whole fast model (bounded: build 1 day, run 1 night)
- **What:** the 0.8B pilot and the path generator trained together. LoRA rank 16 on every linear layer of the language
  model (attention and MLP), the vision tower frozen; learning rates 3e-5 for the LoRA and 1e-5 for the generator; the
  BC term kept as the anchor; KL to H1 logged on held-out scenes. Features are computed on the fly with gradients, so
  no feature cache is needed. Expected about 3 s per update on the 4090 (D).
- **Recipe:** Step B's winner (or B0), 3,000 updates from the soup and H1.
- **Control:** the writer-only run of the same recipe and length.
- **Rule:** kept only if navdev PDMS is at least the control's + 0.3 with the drive interval above 0, or its
  collision scenes are lower by 25% with PDMS not lower. Otherwise it stops, and the result is recorded.
- **Expectation (literature):** NC +0.3 (median from NC ≥ 98 starts; WAM-Diff +1.1). Why it may add little here: the
  2B pilot gave no gain over the 0.8B, and the RL scenes are ones the pilot already learned.
- **Code (14:18):** `rl_whole.py` (tested parts: the RL scenes, the live features' layout) and `rl_screen.py step-c` / `step-c-smoke`. The pilot: H1's adapter merged, then a new LoRA (rank 16, alpha 32) on every language-model
  linear layer, vision frozen, gradient checkpointing; its features are recomputed each update exactly as the stored
  ones (hidden states 12/18/24 from the image start). Run `c-r152-l12-18-24-s2-soup-c<arm>`, saves every 500 with the
  LoRA; the final save gets navdev features from the trained pilot (`cache_features.py --extra-adapter`), paths
  and `b_eval.py`. The control is the same arm's writer-only run (B) at the same update count.
- **The full run (queued 18:53 behind B2):** arm b0 (B0's recipe; the NAVSIM test favoured it over B1, section 4),
  3,000 updates, GPU job `506c0_c-r152-l12-18-24-s2-soup-c0`. Its final save gets navdev and navtest features from the
  trained pilot and paths; the NAVSIM test (Anvil) compares it, at full speed and at 94/90% speed, with B0 at 3,000
  updates and the same speeds (the writer-only control). Smoke test passed 16:25: 10.8M LoRA parameters, peak GPU
  3.3 GB at 4 scenes, about 1 s per update.
- **Smoke test first:** `0_506c0_...-c0-smoke` (3 updates of 4 scenes, no scoring) runs after B1 to measure memory
  and time per update before the full run is queued.
- **Fallback algorithm** if the gradient through the flow head's log-probability is unstable: DiffusionNFT (no
  likelihood, an SFT-like loss that reaches the LoRA directly; untested at 2 steps).

### Step F. Pick among several optimized models' paths (registered 2026-12-04 15:10, before its runs)
The researcher, ~15:10 Dec 4: "Given our generation time we could comfortable generate 3-5 per scene and pick from there right? Did we ever try doing that with optimized models? ... queue this in where it fits."
- **What is already known:**
  - Several paths from one model plus a learned selector helped before RL (+3.5) but not after: neither phase-6 contender adopted its selector (HEADS_PLAN R14, R20). That is why K plans and the selector left the target system on Dec 2.
  - Sampling more paths from the single RL'd model cannot fix its collisions: in 11 of its 14 navdev collision scenes, all 8 samples collide (A2).
  - Averaged ensembles of 3-7 RL'd models score like the single model (90.89 and 91.03 against 90.94).
  - The high best-of numbers (92.9-98.6) are oracles that pick with the recorded future.
- **What is new here:** candidates from different optimized models, whose mistakes differ, picked without the future and aimed at collisions. Each candidate comes from a different RL'd path writer on the same 0.8B features: one prefill and four writers at 2 steps, which fits the 2 Hz budget.
- **Candidates:** the default (B0, 94%) and step E's three arms at 94%; D2's models join when they exist.
- **navdev_all:**
  1. The oracle best-of-4, an upper bound only.
  2. Two no-future rules:
     - **Consensus:** the candidate closest on average to the others.
     - **Caution:** when the candidates' 4-s points spread more than 2 m, the candidate that travels least; otherwise the default's.
  3. If the oracle has at least 20% fewer collision scenes or at least 1 PDMS more than the default, a learned selector (R14's design, trained on the RL scenes' candidates with collisions first) follows.
- **Pick and test:** among the rules and the default, the fewest navdev_all collision scenes with PDMS no lower than the default's. Its NAVSIM test (Anvil) runs once.
- **When:** after step E's runs (tonight); its scoring is CPU only.

- **E1 and E2 on the NAVSIM test (2026-12-04 21:04; Anvil job 22561140): heavy collision weighting does not lower collisions.**

  | Speed | Default (B0): PDMS / collision scenes | E1 (penalty 2) | E2 (penalty 10) |
  |---|---|---|---|
  | 100% | 90.98 / 220 | 91.27 / 205 | 90.71 / 224 |
  | 97% | 91.31 / 182 | 91.44 / 180 | 91.06 / 186 |
  | 94% | 91.43 / 156 | 91.43 / 154 (-0.02 pp, -0.11 to +0.08) | 91.14 / 165 (-0.28 PDMS, -0.47 to -0.10) |
  | 90% | 91.28 / 136 | 91.35 / 134 | 91.06 / 140 |

  - E1 follows the default's speed curve, and E2 lies below it. A heavier penalty makes things worse, not safer.
  - On navdev_all, E1 at 94% scored 87.82 PDMS with 42 collision scenes (default 88.07, 40).
  - As on Dec 2, collisions follow the speed, not the reward weighting. E3 (penalty 10 plus the safety credit) is still running.

- **Result, all three arms (2026-12-04 21:58; Anvil jobs 22561140, 22561461; record `docs/navsim_eval/results/rl_step_e_navtest_2026-12-04.json`): collision-first RL learns to slow down, and plain slowing does as well or better.**

  | Speed | E3 (penalty 10 + safety credit): PDMS / collision scenes / off-road | The default at a matching collision count |
  |---|---|---|
  | 100% | 90.81 / 152 / 165 | 94%: 91.43 / 156 / 193 |
  | 97% | 90.79 / 139 / 148 | 90%: 91.28 / 136 / 174 |
  | 94% | 90.58 / 123 / 132 | 85%: 90.93 / 118 / 151 |
  | 90% | 90.26 / 104 / 121 | 80%: 90.26 / 104 / 137 |

  - E3 moves along the default's speed curve and sits below it. At 90% it matches the default at 80% exactly (90.26 / 104).
  - It leaves the road less often (fewer off-road scenes at every point), but that does not raise the score.
  - **On navdev_all:**
    - E1 at 94%: 87.82 / 42.
    - E2: 87.66 / 45.
    - E3: 86.68 / 30.
    - The default: 88.07 / 40.
  - **How low collisions go at PDMS ≥ 90:** about 104 collision scenes (0.86%), whether by the speed step (80%) or by E3 at 90%. Below that the score falls under 90.
  - **The answer to the researcher's question:** weighting collisions in the RL reward does not find safer driving than slowing down. The model cannot see what it would need to avoid them (A2: in its collision scenes, nearly all of its samples collide). This is the case for D2 (past frames) and the reasoner.

- **Step F, navdev_all result (2026-12-04 22:19; desktop; record `docs/navsim_eval/results/rl_step_f_dev094_2026-12-04.json`):**

  | Candidates and picks, 94% (1,990 scenes) | PDMS | Collision scenes |
  |---|---|---|
  | Default (B0) | 88.07 | 40 |
  | E1 / E2 / E3 | 87.82 / 87.66 / 86.68 | 42 / 45 / 30 |
  | **Oracle best-of-4 (uses the future)** | **89.89** | **27** |
  | Consensus rule | 87.85 | 40 |
  | Caution rule | 86.65 | 38 |

  - Consensus mostly took the default (picks: {'default': 995, 'e1': 327, 'e2': 600, 'e3': 78}); caution took E3 where the paths disagree (picks: {'default': 761, 'e1': 0, 'e2': 3, 'e3': 1236}).
  - **By the rule:** neither rule has PDMS at least the default's, so neither goes to navtest.
  - The oracle gap (+1.82 PDMS, 13 fewer collision scenes, 32%) passes the registered trigger, so a learned selector follows. It uses R14's design (per-candidate sub-score heads on the stored features). It is trained on the four models' candidates for the RL scenes, where all four were RL-trained (R9's in-fold setting, the only one available: every filter-passing training scene is an RL scene).
  - **Honest prior:** R14's selectors never beat their own generator after RL, and the selector sees the same single-frame features that cannot show the car ahead's motion.

- **Step F's learned selector (registered 2026-12-04 22:25, before its runs):**
  - **Candidates:** the default (B0) as the own pick plus E1, E2 and E3, all at 94% (`candidate_layout.py`: `single`, `sample_0..2`).
    - Training: their paths on the 101,466 RL scenes (`rl_tokens_filtered.txt`), scored with the PDM scoring service on the RL metric caches. This runs on the desktop's CPU (job 510f), next to D2's minis.
    - Every writer was RL-trained on these scenes (in-fold for all four alike).
  - **Selector:** R14's defaults with `train_selector.py`:
    - Width 256, depth 4, sub-score targets, 20 epochs.
    - The generator statistics are B0's.
    - The epoch and own-pick margin are chosen on 10 held-out training drives, with no navdev.
    - GPU job 508s runs after D2's three minis and before the reasoner (about an hour; 2.8 GB of GPU memory).
  - **navdev_all:** `apply_selector.py` picks among step F's four navdev_all folders, and NAVSIM's scorer scores the picks.
  - **Adoption (step F's rule):** the fewest navdev_all collision scenes, with PDMS no lower than the default's 88.07.
    - If it qualifies, its NAVSIM test runs once on the four writers' navtest paths at 94% (features from H1's navtest cache).
    - If not, step F ends: picking among these four models does not beat the default without the future.

- **Step F's selector data (2026-12-05 01:19; desktop job 510f; 101,466 RL scenes, 4 candidates each, 0 scoring errors):**

  | Candidate at 94% (in-fold: all four were RL-trained on these scenes) | PDMS | Collision scenes |
  |---|---|---|
  | Default (own pick) | 95.50 | 185 |
  | E1 / E2 / E3 | 95.50 / 95.39 / 94.16 | 137 / 120 / 95 |
  | Oracle best-of-4 | 96.30 | 50 |

  - In-fold, the four writers are near their ceiling. The oracle's gap is +0.8 PDMS here against +1.8 on navdev_all. The selector learns from a thin slice of the scenes, where the candidates differ in outcome.
  - The selector trains on the GPU after D2's 3-frame mini (job 508s).

- **The learned selector's result (desktop job 508s, 02:52-03:52; read 03:52; record `docs/navsim_eval/results/rl_step_f_selector_2026-12-05.json`): not adopted, so step F ends.**
  - On navdev_all: 87.88 PDMS with 45 collision scenes, against the default's 88.07 and 40. It is worse on both.
  - Its picks: default 1,216, E1 476, E2 221, E3 87.
  - On its held-out training drives it chose epoch 14 with margin 0.005, scoring 96.24 against the default's in-fold 95.50. That gain did not carry to unseen scenes.
  - As with R14's selectors after RL, the selector's scores fit the in-fold candidates but do not know when another model's path is safer on new scenes.
  - **Answer to the researcher's question:** picking among several optimized models' paths at 2 Hz does not beat the default without the future. The oracle's +1.8 PDMS stays out of reach.

### Step G. What kind of collisions remain (registered 2026-12-05 03:21, before its runs; analysis only)
The researcher, Dec 4: "after the multiple past frames, if that still doesn't help, then we can look into the exact type of collision. For example if its from the side, front, etc. I could train a small CNN or something to look for braking with past images." D2 did not help (above), so this follows.
- **What is known:**
  - Dec 2 (14 navdev scenes, the R28 single model): every collision was with a vehicle, late in the plan (2.8-3.9 s), the ego closing on a slower or stopped vehicle ahead.
  - NARRATION_PLAN N1 (the default's 40 dev-v2 collisions at 94%): about a quarter involve objects the front camera could not see at planning time.
- **New here:**
  - NAVSIM's own collision type (`get_collision_type`: front, lateral, rear, stopped ego, stopped object) for every at-fault collision.
  - What was hit, its speed, its heading relative to ours (same direction, crossing, oncoming), where it was, when the collision happens and the ego's speed.
  - The logged human path in the same scenes.
  - The default against E3 (collision-first RL): which kinds RL removed.
- **Scenes:**
  - (1) navdev_all (1,990): the default and E3 at 94%, step F's folders.
  - (2) The RL scenes (101,466): the default at 94%, step F's selector data. These are in-fold (the default trained on them), but there are 185 collisions instead of 40.
  - Never navtest (`collision_study.py`'s rule).
- **Tool:** `collision_study.py` on the desktop's CPU, with its description extended by the object's relative heading.
- **What follows, decided now:**
  - If at least 60% of the default's navdev_all collisions are front collisions with a vehicle moving our way (relative heading under 30 degrees), a detector of the car ahead's closing and braking from two frames is the target. That is the researcher's small CNN. Its accuracy goal comes from CONTEXT_PLAN iteration 8 (speed about 0.3 m/s, braking about 1 m/s^2). Its plan is registered after this result.
  - Otherwise the largest other class sets the next target (cut-ins, crossing road users, objects outside the front camera).

- **Result (desktop job 511g, 03:23-03:26; read 03:27; record `docs/navsim_eval/results/rl_step_g_collision_types_2026-12-05.json`):**

  | Collisions at 94% | Default, navdev_all | E3, navdev_all | Default, RL scenes (in-fold) |
  |---|---|---|---|
  | Collision scenes | 40 | 30 | 185 |
  | NAVSIM type: front / stopped object / lateral / rear | 23 / 13 / 4 / 0 | 18 / 7 / 5 / 0 | 85 / 81 / 18 / 1 |
  | Object: vehicle / pedestrian / bicycle / other | 37 / 2 / 1 / 0 | 28 / 1 / 1 / 0 | 148 / 27 / 8 / 2 |
  | Its heading: same direction / crossing / oncoming | 22 / 11 / 7 | 15 / 8 / 7 | 91 / 47 / 47 |
  | Where: ahead in our lane / beside / behind | 33 / 7 / 0 | 24 / 5 / 1 | 100 / 71 / 14 |
  | Hit object stopped / slow / moving | 13 / 14 / 13 | 7 / 8 / 15 | 91 / 44 / 50 |
  | Collision at 3-4 s of the plan | 30 | 22 | 153 |
  | Ego starts at a standstill or crawl (under 1 m/s) | 18 | 12 | 50 |
  | The logged human path also collides | 8 | 6 | 0 |

  - **By the registered rule:** front collisions with a same-direction vehicle are 22 of 40 (55%), under the 60% line. So the largest other class, crossing road users (11 of 40), sets the next target, not a car-ahead braking detector alone.
  - **E3 against the default:** the two collide in 26 common scenes. E3 removes 14 of the default's collisions, mostly stopped and slow vehicles ahead (stopped-object type 13 to 7), and adds 4.
  - **Post hoc (read after the result, descriptive):**
    - The common thread across classes is pulling away. 18 of the 40 start at a standstill or crawl; the human waits in 17 of them.
    - Of those 17: 10 run into a car ahead that is barely moving (≤ 1.7 m/s), and 7 into crossing traffic or pedestrians at intersections.
    - Collisions happen late: 30 of 40 at 3-4 s.
    - The default's moving collisions are oncoming vehicles passed about 2 m to the side at 5-12 m/s (7), and stopped or slower vehicles ahead (about 9).
    - A speed step keyed to the current speed was tried on Dec 2 and removed nothing (above, "A speed step that depends on the scene"). The pull-away needs to know whether the scene ahead is moving and clear.

### Step H. The researcher's small CNN: when to hold back, from the last three camera frames (registered 2026-12-05 03:29, before its runs)
The researcher, Dec 4: "I could train a small CNN or something to look for braking with past images (if past images maybe causes latency issues as well)." Step G sets the target: the default's remaining collisions are mostly pull-aways and late closings on vehicles ahead or crossing (step G), the situations where the recordings-fed guards (CONTEXT_PLAN iterations 5 and 16) hold the plan back. Those guards, with perfect knowledge of every road user at t <= 0, take navdev_all from 88.07 / 40 to 89.15 / 17. Camera only: the CNN learns to imitate their decision from pixels.
- **Teacher (labels, from the recordings at t <= 0 only):**
  - Iteration 5's car-ahead guard (tau 0.5), then iteration 16's overlap guard (every road user, constant velocity), applied to the default's own plan at 94%.
  - The target is the held-back fraction of the plan's distance at each of the 8 waypoint times (1 where nothing is held).
  - Auxiliary targets: iteration 9's car-ahead facts (present in our lane; distance, speed, braking). They give the "braking detector" reading of the researcher's idea.
- **Data:**
  - The 101,466 RL scenes, with the default's 94% plans (step F's selector data) and the front camera at -1.0, -0.5 and 0 s (D2's view; a missing past frame repeats the current one).
  - Road users' states from the trainval logs (`lead_guard.py states`, on Anvil's CPU).
  - 10 drives are held out to choose the save. dev-v2 (navdev_all) is the test bed. Never navtest for training or choosing.
- **Model:**
  - ResNet-18 (ImageNet weights; first convolution widened to the 3 stacked frames) at 320 x 180 per frame.
  - The ego vector (speed, acceleration, yaw rate, 4 past poses, route command) and the plan's 8 waypoints join after pooling.
  - Heads: 8 held-back fractions (sigmoid, L1), car-ahead presence (BCE), and distance, speed and acceleration where present (L1).
  - AdamW, lr 3e-4 (backbone 1e-4), 6 epochs, batch 64, on the 4090 after the reasoner.
- **Use:** the plan's distance at each time is multiplied by the predicted fraction (kept non-decreasing, path geometry kept). Two variants, fixed now:
  - (a) Always applied.
  - (b) Applied only where the predicted 4-s fraction is below 0.9.
- **Rule (iteration 9's):** a variant is a deployable candidate if, on navdev_all against the default at 94%, it has fewer collision scenes with PDMS not lower by more than 0.1.
  - The better candidate (fewer collision scenes, then higher PDMS) gets its NAVSIM test once (Anvil, navtest frames from iteration 10).
  - Accuracy against iteration 8's specification is reported alongside: speed to about 0.3 m/s, braking to about 1 m/s^2.
- **Amendment (2026-12-05 03:32, before any training):**
  - Held scenes (any fraction under 0.99) are rare, so they carry as much total weight in the fraction loss as the other scenes. Plain L1 would learn to hold nothing.
  - The loss is fractions + 0.2 x presence + 0.2 x car-ahead facts. The best save is the epoch with the lowest weighted held-out fraction loss.
  - Tool: `pilot_sft/heads/hold_cnn.py` (labels, train, predict).
- **The teacher's ceiling (desktop, read 03:52):** on navdev_all the teacher's own guarded paths score 89.18 PDMS with 17 collision scenes, against the default's 88.07 and 40. This matches iteration 16's 89.15 and 17. The teacher holds back 226 of the 1,990 plans, and 10,803 of the 101,466 RL scenes (10.6%). The CNN (job 509h) started at 03:52.
- **Result on navdev_all (desktop job 509h, 03:52-04:03; read 04:22): a deployable candidate by the rule.**

  | navdev_all, 94% (1,990 scenes) | PDMS | Collision scenes | Against the default (88.07 / 40), paired, 95% drive interval |
  |---|---|---|---|
  | **The CNN, always applied (386 plans changed)** | **88.95** | **30** | +0.89 PDMS (+0.11 to +2.04); -10 collision scenes (-26 to 0): 10 removed, none added |
  | The CNN, only where the 4-s fraction is below 0.9 (161 changed) | 88.95 | 30 | the same (-0.0006 PDMS) |
  | The teacher (recordings, the ceiling) | 89.18 | 17 | +1.11 (+0.22 to +2.38); -23 (-42 to -8) |

  - **Training:** 93,240 scenes, with 8,226 on 10 held-out drives; the best save is epoch 3 of 6. On the held-out drives, its 4-s holds are right 73% of the time (precision) and catch 41% of the teacher's (recall).
  - **Its car-ahead facts:** speed error 0.82 m/s (iteration 10's frozen-feature probe: 0.77 on its held-out logs, 1.51 on navtest), braking 0.43 m/s^2, distance 1.38 m.
  - **Choice by the rule:** "always applied" has the higher PDMS (by 0.0006), so it goes to the NAVSIM test once.
- **Amendment (04:22, before the NAVSIM test):**
  - The navtest prediction runs on the desktop's CPU (float32), because the GPU is training the reasoner. The navdev_all results above came from the GPU (bfloat16).
  - The same job first repeats the navdev_all prediction on the CPU and scores it, so any difference is measured.
  - Inputs: navtest's raw CAM_F0, resized as the views are; iteration 10's earlier frames; ego vectors from the navtest feature cache; the default's 94% navtest paths (`rlb-b0-speed094`, 91.43 / 156).
  - The guarded paths are scored on Anvil, as in iterations 5-10.
- **NAVSIM test (Anvil job 22563507, 04:33-04:37; read 04:38; record `docs/navsim_eval/results/rl_step_h_cnn_navtest_2026-12-05.json`): the gain does not carry over, so it is not a candidate.**

  | NAVSIM test, 94% | PDMS | Collision scenes | Off-road | Against the default (paired, 95% drive interval) |
  |---|---|---|---|---|
  | Default | 91.43 | 156 | 193 | |
  | **The CNN-guarded default** | **91.30** | **155** | 190 | -0.12 PDMS (-0.28 to +0.03); collisions -0.01 pp (-0.13 to +0.10) |
  | The teacher (recordings; reference only) | 91.38 | 88 | 200 | -0.05 (-0.32 to +0.24); -0.56 pp (-0.84 to -0.31) |
  | Iteration 5's car-ahead guard alone (recordings) | 91.71 | 121 | 191 | +0.28 (+0.11 to +0.48) |
  | Iteration 10's frozen-feature probe guard | 90.27 | 205 | 193 | -1.16 |

  - **Why:** the CNN imitates the teacher about equally well on both splits.
    - Its 4-s holds are right 54% of the time on navdev_all and 58% on navtest, and catch 57% and 45% of the teacher's holds.
    - Its car-ahead speed error is 1.16 and 0.95 m/s, against iteration 8's need of about 0.3 m/s.
    - Half of its holds are false (they cost progress), and it misses half of the needed ones. On navdev_all's 11 drives, that happened to remove 10 collisions (interval -26 to 0). On navtest's 12,146 scenes it removes one.
  - **The teacher itself:**
    - Holding back for every road user (iteration 16's overlap guard on top of iteration 5's) cuts collision scenes from 156 to 88 on navtest, but costs as much progress and off-road as it gains. PDMS is -0.05, below iteration 5's car-ahead guard alone (+0.28).
    - So even perfect knowledge gives at most about +0.3 PDMS through a hold-back rule. Most of the collision gain costs score.
  - **Reading:**
    - The researcher's idea works partly: a small camera-only CNN does learn when to hold back, and it is far better than iteration 10's frozen-feature probe (which added 49 collision scenes).
    - Three frames 0.5 s apart from one camera give speeds to about 1 m/s. That is not enough for a hold-back rule to pay.
    - Closing that gap would take more of the past (a tracked history), a larger view or a stronger detector. Its payoff is bounded by the teacher's: 88 collision scenes at the same PDMS.

- **Expectation, written now:** better than iteration 10's frozen-feature probe (whose noise added collisions), because the CNN sees raw pixel motion and learns the decision rather than the states. Far from the oracle's 17, because a 0.5-s, 640-px baseline limits speed estimates. Its cost (one ResNet-18 on three small frames, a few ms) fits the 2 Hz loop.

### D2 now: past camera frames (registered 2026-12-04 14:48, before its runs)
The researcher, ~14:30 Dec 4: "Add in past photos, two frames, maybe 3? See if it boosts, take these to RL as well." Camera only. No model had been trained with past frames before; CONTEXT_PLAN iteration 10 only probed H1 run frame by frame.
- **Data:** view `v1-hard-pf-p12`.
  - It is v1-hard (236,133 training scenes, dev-v2's 2,000) with each scene's frames 1.0 s and 0.5 s earlier (`past_frames.py view-plan` and `view`).
  - Most come from v1-full's images. The rest (dev logs are not in any view) are extracted from the trainval camera archives and resized as views are.
  - A frame the log lacks is null; training then repeats the current image.
  - Navtest's earlier frames are those built in iteration 10.
- **Model input:** N frames, oldest first, then the prompt, whose first line names the frames' times. N = 1 is H1's input. N = 2 is the frame 1.0 s earlier plus now (the larger motion baseline, as D2 proposed). N = 3 adds the frame 0.5 s earlier. Everything else is H1's recipe.
- **Mini runs at equal compute** (40,000 samples each, seed 0): N = 1 (control), 2 and 3. Measures:
  - dev-v2 ADE.
  - navdev_all PDMS and collision scenes of the text paths (NAVSIM).
- **Pick:** the N with the fewest navdev_all collision scenes among the minis whose PDMS is within 0.3 of the best. If N = 1 wins, D2 stops.
- **Then:**
  1. The pick at H1's full length (4 epochs).
  2. Its features: tokens from the current frame on, the same size as H1's.
  3. One of H1's path-writer recipes (C6 + RL6), run on the new features and compared with H1's own run of that recipe.
  4. Step B's RL and the 94% step.
  5. navdev_all, then the NAVSIM test once against the default.

- **Mini results (record `docs/navsim_eval/results/d2_minis_2026-12-04.json`; text paths at 100%, no path writer):**

  | Mini | dev-v2 ADE / FDE (m) | navdev_all PDMS | Collision scenes | Off-road scenes |
  |---|---|---|---|---|
  | N = 1 (control; 2026-12-04 22:59) | 0.819 / 2.144 | 80.14 | 44 | 205 |
  | N = 2 (2026-12-05 00:45) | 0.787 / 2.051 | 79.80 | 39 | 219 |
  | N = 3 (2026-12-05 02:51) | 0.802 / 2.084 | 79.43 | 44 | 221 |

  - **N = 2 against the control:** paths 4% closer on dev-v2 (ADE 0.787 m against 0.819 m), 5 fewer collision scenes (39 against 44), but 0.34 PDMS lower (more off-road scenes, 219 against 205). That is just outside the rule's 0.3-PDMS window, so N = 2 does not qualify yet. N = 3 decides.

- **D2's outcome (2026-12-05 03:20): past frames do not help at mini scale, so by the rule D2 stops.**
  - Paired against N = 1 (95% drive-level bootstrap over navdev_all's 11 drives):
    - N = 2: PDMS -0.35 (-0.73 to +0.14), collision scenes -5 (-17 to +3).
    - N = 3: PDMS -0.72 (-0.97 to -0.26), collision scenes 0 (-4 to +4).
  - Only N = 1 lies within 0.3 PDMS of the best, so N = 1 wins. No full run, path writer or RL follows for past frames.
  - N = 2's collision trend (-5) sits inside the noise, and both past-frame minis leave the road more often (219 and 221 off-road scenes against 205).
  - **Caveat:** each mini saw 40,000 samples (17% of one epoch of H1's 4). Whether more training would let the model use the motion cue is untested.
  - **Next, by the researcher's fallback (Dec 4):** "if that still doesn't help, then we can look into the exact type of collision (side, front, etc.)". That analysis runs on the CPU. The reasoner and selector jobs keep the GPU.

### D4. H1's full recipe with four camera frames (registered 2026-12-11 09:51, before its runs)
The researcher, 2026-12-11: "try training a new model, in basically the exact same way we trained the 0.8B but have four past frames as well, just like AR-WAM. This might take a bit, but we can run it concurrently."
- **Why:**
  - The best one-camera model on NAVSIM, AR-WAM (94.0), reads 4 past frames. D2 tested past frames only in minis, at 17% of one epoch, and with at most 3 frames.
  - It is also the safety study's test: with history, the car ahead's motion is observable. Does a model that sees it leave the slowing curve (`docs/archive/SAFETY_STUDY_PLAN.md`)?
- **Data:** view `v1-hard-pf4-p12`. It is v1-hard (236,133 training scenes, dev-v2's 2,000) with each scene's frames 1.5, 1.0 and 0.5 s earlier (`past_frames.py --steps 3`, built as D2's).
  - These are the frames NAVSIM gives an agent (4 frames at 2 Hz). A frame the log lacks repeats the current one.
- **Model:** H1's recipe exactly: Qwen3.5-0.8B, LoRA rank 32 / alpha 64, full vision at lr 2e-5, lr 2e-4, batch 4 x 4, ego dropout 0.5, 4 epochs, seed 0, epoch snapshots.
  - Input: four frames, oldest first (`train_lora.py --frames 4`); the prompt's first line names their times.
  - Desktop 4090, about 2.5 days (H1: 29 h at 8.96 samples/s; the 3-frame mini ran at 5.9).
- **Measures after the training, against H1:** dev-v2 ADE/FDE; navdev_all PDMS and collision scenes of the text paths (D2's measures), with paired drive intervals.
- **Then (registered when the training ends):** its features, H1's path-writer recipe and RL, the speed step, the NAVSIM test. For the safety study: its slowing curve and targeting index.
- **The chain after training (registered 2026-12-11 12:10, before any D4 result).** The researcher, 2026-12-11: "After training finishes, flow straight into RL flow matching and other post finetuning steps we did for the final best performing 0.8B model. All that straight into a NavSIM score on Anvil." So D4 gets the default system's whole recipe, with every choice fixed as the default ended up (no screens, no navdev picks redone):
  1. **Features:** D4's epoch-4 adapter, hidden states at layers 12, 18 and 24, four frames, for the path writer's training rows, R24's RL rows (v1-hard), navdev and navtest. The four-frame navdev and navtest views are built on Anvil (CPU) while D4 trains.
  2. **Path writer:** `c-r152`'s recipe (flow matching, Beta time sampling), seed 2; epoch 10 is the start of RL, as for the default.
  3. **RL6:** 15,000 updates (seed 2's three rounds), then the average of saves 13,000-15,000 (the R22 member).
  4. **Four branches from that member, fixed lengths, RL seed 2:** R23 (informative scenes, 5,000; average 3,000-5,000), R24 (more scenes, 10,000; average 8,000-10,000), R27 (R24's scenes passing navtest's filter, 10,000), R29 (R27 with collision penalty 0.5, 10,000).
  5. **Soup:** the uniform average of the member and the four branch averages (the default's `soup.json` has exactly these five).
  6. **B0:** 5,000 updates from the soup on R27's scenes, the average of saves 3,000-5,000.
  7. **Speed step 94%,** the default's.
  8. **NAVSIM test on Anvil (CPU, full navtest)** at 100%, 94% and 90% speed, paired with the default (91.43, 156 collision scenes at 94%) by drive. Collision scenes first, then PDMS.
- **The H100 hedge (researcher, 2026-12-11: "Proceed, monitor it to ensure it runs properly and they do not slow each other down").** The Anvil GPU queues estimate weeks (H100 Dec 27, A100 Jan 16), so D4 keeps training on the 4090 while a continuation waits on the H100 queue (job 22653905, `ai`, 48 h, `--time-min` 4 h; `scripts/anvil/pilot_sft/train_lora.sbatch` with D4's exact flags and `FRAMES=4`). A gpu-debug test (22653904) first resumes a copy to step 1,700 to check the Anvil environment and measure the speed.
  - **Same run, one place at a time:** while 22653905 is pending, the desktop's checkpoint is copied to Anvil every 30 min (only while the job is still pending; the copy takes about 8 s of reads on the desktop). The checkpoint stores the data order, so the resume draws exactly what the 4090 would have.
  - **If the H100 job starts first:** the desktop training is stopped at once (its later steps are redone on the H100, at most about 30 min), the 4090 goes to the safety study, and D4's chain runs wherever a GPU is free first.
  - **If the 4090 finishes first:** 22653905 is cancelled.
  - **Handover, 22:00 Dec 11:** 22653905 started on an H100 (node h001) at 22:00, after 10.3 h in the queue.
  - **Training finished, 22:27 Dec 12** (H100 job 22653905, 24.5 h; 59,036 steps).
    - Final dev loss 0.244. It rose in epoch 4 from 0.198, as H1's did (0.192 to 0.218) but more. Epochs 1-3 are kept.
    - The chain was due to start at once but started only at 09:05 Dec 13: my session was down overnight (about 10.5 h lost).
    - The run was copied to the desktop (md5-verified; the desktop's stale step-12,733 branch moved to `stale_desktop_branch_step12733/`) and added to `pilot_sft/MODELS.md`.
    - Desktop jobs 548a-c were released at 09:05 Dec 13. 548a: four-frame features (frees rn_l12-18-24, which has a verified Anvil copy). 548b: the path writer. 548c: RL6, which queues the branches, soup, B0 and navtest.
    - **548a, features, done 12:18 Dec 13** (236,133 training rows, dev, navtest; 641 GB). The desktop disk then filled and 548b-c failed at once; with the researcher's OK, `it4_unseen` and `it10_past` (verified Anvil copies) were removed and the jobs requeued at 16:50 (GPU idle 4.5 h).
    - **548b, path writer, done 19:26 Dec 13** (`d4-c-r152-l12-18-24-s2`, 2 h 23 min). Dev ADE 0.721 m and FDE 1.872 m against the one-frame writer's 0.726 / 1.916 (dev loss 0.0158 vs 0.0142). Copied to Anvil, weights SHA-256 matched; in `pilot_sft/MODELS.md`.
    - **548c, RL6, started 19:26 Dec 13** from epoch 10: update 2,600 of 15,000 at 20:36, mean reward 0.90, no scorer errors; about 5.5 h left.
    - **548c, RL6, done 02:08 Dec 14** (6 h 42 min; 15,000 updates, no scorer errors; last-update reward 0.95). Member `avg_13000_15000.pt` (`91a6ab1868c57a43`). Copied to Anvil, all 30 saves' SHA-256 matched; in `pilot_sft/MODELS.md`. The branches started at once (548d R23 at 02:08).
    - **548d, R23 branch, done 04:21 Dec 14** (2 h 13 min, 5,000 updates). `avg_3000_5000.pt` (`41a64f21678292f4`); copied to Anvil, hashes matched; in `pilot_sft/MODELS.md`. 548e (R24, 10,000 updates) started 04:21.
    - **548e, R24 branch, done 08:49 Dec 14** (4 h 28 min, 10,000 updates). `avg_8000_10000.pt` (`4dce3b61caf4758f`); copied to Anvil, hashes matched; in `pilot_sft/MODELS.md`. 548f (R27) started 08:49.
    - **548f, R27 branch, done 13:15 Dec 14** (4 h 26 min, 10,000 updates). `avg_8000_10000.pt` (`54d1b003bd934e37`); copied to Anvil at 15:48, hashes matched (recorded 2.5 h late: no session heartbeat in between); in `pilot_sft/MODELS.md`. 548g (R29, collision penalty) started 13:15.
    - **548g, R29 branch, done 17:41 Dec 14** (4 h 25 min). `avg_8000_10000.pt` (`1fdb55652f7fe198`). **Soup** made 17:41 from the five registered members (`soup.pt` `5770fcbb392c0aca`). Both copied to Anvil at 18:48, hashes matched; in `pilot_sft/MODELS.md`. 548h (B0, 5,000 updates from the soup) started 17:41.
    - **548h, B0, and 548i, navtest paths, done 19:54 Dec 14.** B0 `avg_3000_5000.pt` (`eae835987086e4d5`), copied to Anvil, hashes matched; in `pilot_sft/MODELS.md`. Paths at 100/94/90% (12,146 lines each) copied; full navtest scoring on Anvil CPU, job 22751726 (submitted 19:59).
    - **Desktop preview at 94% (NAVSIM's scorer, desktop; Anvil's official job 22751726 still queued):** D4 91.42 PDMS / 148 collision scenes vs the default's 91.43 / 156. Paired by drive: PDMS 0.00 (-0.53 to 0.49), collision rate -0.07 pp (-0.31 to 0.18). Off-road 243 vs 193, progress 87.40 vs 86.74. `docs/navsim_eval/results/d4_desk_preview_2026-12-14.json`.
    - **Fairness audit (21:04 Dec 14, researcher's request):**
      - LoRA run configs identical except `--frames 4` and the view (and the H100 resume at step 12,150). Prompt rows identical except the first line naming the frame times; +690 tokens per sample (three more frames). Training: 0 missing past frames of 708,399.
      - Writer, RL6, branches, soup, B0: identical settings; the BC weight is measured per run by R13's rule (D4 10.69, default 12.07); SDE noise 0.7 in both (class default since Nov 19).
      - Against D4: the recipe was tuned on one frame; D4's dev loss rose more in epoch 4 (0.244 vs 0.218; both best 0.182 at step 27,400) and epoch 4 is used.
      - **Navtest gap:** in 1,771 scenes NAVSIM's test images lack the -1.5 s frame; that slot held the current image (never seen in training). D4 there 89.93 vs default 90.55. Filling the gap with the nearest earlier frame is worse (88.67; 37 vs 23 collision scenes; `d4_fill_desk_2026-12-14.json`), so the original handling stands.
      - **Complete-history scenes (10,375):** D4 91.68 vs 91.58, +0.10 PDMS (-0.43 to 0.59); collision rate -0.08 pp (-0.31 to 0.16).
      - **D4 uses its history heavily:** with all three past frames replaced by the current image, 74.34 PDMS and 1,266 collision scenes (-17.1, -15.7 to -18.5); paths move a median 3.2 m at the endpoint (`d4_nohist_desk_2026-12-14.json`). Reading (D): D4 relies on its frames (likely for its own motion, which the prompt's ego state already gives), but gains nothing over one frame.
    - **Official NAVSIM test (Anvil job 22751726, ran 21:26-21:32 Dec 14 after 1 h 27 min in the queue; identical to the desktop preview at 94%):** `docs/navsim_eval/results/d4_navtest_final_2026-12-14.json`, `d4_same090/100_2026-12-14.json`.

      | Speed | D4 collision scenes / PDMS | Default at the same speed | Paired d PDMS | Paired d collision rate |
      |---|---|---|---|---|
      | 100% | 213 / 90.90 | 220 / 90.98 | -0.08 (-0.63 to 0.49) | -0.06 pp (-0.35 to 0.22) |
      | **94% (registered)** | **148 / 91.42** | **156 / 91.43** | **0.00 (-0.53 to 0.49)** | **-0.07 pp (-0.31 to 0.18)** |
      | 90% | 123 / 91.51 | 136 / 91.28 | +0.23 (-0.19 to 0.66) | -0.11 pp (-0.35 to 0.14) |

      No speed shows a difference; D4 makes a little more progress and leaves the road more often at every speed. D4 at 90% against the default (94%): 123 vs 156 collision scenes (-0.27 pp, -0.52 to -0.03), PDMS +0.09 (-0.39 to 0.54); a post hoc speed choice, not the registered test.
    - **Replay page (21:50 Dec 14, local only):** `navsim_demo_renders/replay_v2_d4_vs_default094.html`, D4 against the default, both at 94%, on the 10 replay drives (past frames from NAVSIM's test logs; 383 of 410 re-plans have all three). D4's plans sit closer to the human's on 8 of 10 drives (mean distance 0.41-2.21 m vs 0.46-2.40 m). The D4 chain is complete.
    - It resumed exactly from the checkpoint copied at 21:51 (step 12,150), with the same data order.
    - The desktop training was stopped at 22:22 (step 12,733; its later steps are redone on the H100). The chain jobs 548a-c were parked first.
    - No checkpoint was copied after the start.
    - The H100 runs at 8.5 samples/s (the 4090: 4.64), so the training should end about Dec 12 22:45, well inside the job's 48 h.
    - Then the run comes back to the desktop (two copies) and the chain runs there. The 4090 is free meanwhile; the safety study waits for the researcher's confirmation.
- **Chain preparation (2026-12-11):**
  - Navtest's four-frame inputs: `past_frames.py navtest --steps 3` (Anvil job 22654635, 1.5 min; `exp/heads/d4_past/navtest`, 1.9 GB). Of 12,146 scenes, 10,375 have all three earlier frames, 1,713 lack the 1.5-s one, 29 have only the 0.5-s one and 29 none. Checked on 40 of the 1,713: the frame is in the log but its camera image is not in NAVSIM's test sensor data, so a NAVSIM agent gets three frames there too. D4 repeats the current image for it, as in training.
  - `cache_features.py --frames N` (tests `tests/data/test_head_cache_features_frames.py`): the N-frame input as trained; stored tokens start at the current (last) image, so the rows have H1's layout and the path writer reads them unchanged. Not yet run on a GPU (the 4090 trains D4); the chain's first step runs a short `--limit` extraction first, and the script's own token-count checks stop it at the first batch if the layout is wrong.
  - **The chain as desktop jobs (`pilot_sft/heads/d4_chain.py`, tests `tests/data/test_head_d4_chain.py`; queued 18:50 Dec 11 behind 547d):**
    - 548a: features (a 64-row smoke first, then dev-v2, navtest, the training rows).
    - 548b: the path writer, 20 epochs.
    - 548c: RL6. At its end it queues 548d-g (the four branches, with RL6's own measured BC weight, as the default's branches used its member's), 548h (soup, then B0) and 548i (navtest paths at 100/94/90%).
    - Each job carries the default's flags, read from its runs' `run.json`; the tests check them. They run on D4's features (`head_cache/d4_l12-18-24`).
    - The path writer trains on the same 236,133 rows: the D4 view's ids equal v1-hard's in order, and all 80,626 RL6 scenes are among them.
  - **Disk plan:** D4's training-row features need about 570 GB (H1's: 567 GB); the desktop has 41 GB free.
    - Finished feature folders are being copied to Anvil scratch and checked the Dec 6 way (sizes; md5 of small files and of 1 GiB samples at the start, middle and end of each feature file); `~/xv/d4_move_feats.sh`, started 18:45. They are the narrating driver's `rn_l12-18-24` (598 GB) and the cue study's `it4_unseen` and `it10_past`.
    - 548a frees a desktop folder only if it carries its verified-copy marker (its small files stay in `<folder>_on_anvil`). It stops if less than 600 GB would be free. No model is touched.
    - Navtest's four-frame inputs are on the desktop (`heads/d4_past/navtest`, copy checked).
- **Caveat:** the default's choices (RL levels, round counts, which branches) were picked on navdev for H1's features. D4 inherits them untuned, which can only disadvantage it.
- **Cost (D):** RL about 1.8 s per update on the 4090 (B0: 5,000 in about 2.5 h), so about 55,000 updates is about 28 h; plus features and the path writer. About 2 days after the training ends. The desktop disk had 41 GB free on Dec 11; features may need old feature folders moved to Anvil first (copies checked, never deleted without two copies).

### Step E. Collision-first RL on the default (registered 2026-12-04 14:31, before its runs)
The researcher, ~14:40 Dec 4: "On the default, redo the RL for minimizing collisions" (camera only; no lidar, same day).
- **Why:** R29's penalty (0.5) changed nothing, and step B's safety rewards mostly taught a slow-down. The question now is how low collisions go when they are weighted heavily, and at what cost.
- **Arms:** B0's exact recipe (from R28's soup, R27's scenes, seed 2's BC weight, lr 1e-5, SDE a 0.7, 2 steps, 8 x 32 per update, 5,000 updates, the average of saves 3,000-5,000), with one change each:
  - **E1:** collision penalty 2 (an at-fault collision scores -2).
  - **E2:** collision penalty 10.
  - **E3:** collision penalty 10 plus B1's safety-first credit and failure replay.
  - B0 itself is the control.
  - Desktop jobs 507e1-507e3, by `rl_screen.py step-b --arms e1,e2,e3`.
- **Measures:**
  - navdev_all: PDMS and collision scenes at 100%, 94% and 90% speed for each arm and B0.
  - Then the NAVSIM test (Anvil) for each arm at 94% and at its lowest-collision speed. These give a collisions-against-PDMS curve, compared with the default's plain speed curve (94%: 91.43 / 156; 80%: 90.26 / 104).
  - The headline: the fewest navtest collision scenes at PDMS ≥ 90, and whether any arm beats plain slowing at the same collision count.
  - No adoption rule: the researcher decides.

### Step D. Information for collisions (needs the researcher's sign-off: new inputs or labels)
- **D1. An oracle-advice test.** The path generator gets the true gap to the vehicle ahead and its speed, from the
  logs, as extra conditioning; BC + short RL on the cached features, about one day. If navdev collisions fall sharply,
  advice is worth building (the slow loop); if not, advice is not the fix. It also says which advice matters.
- **D2. One past camera frame, 1 s back,** as a second image for the 0.8B (with past-pose dropout against copying its
  own motion). DriveVLA-W0: +1.7 NC from a model without ego history. Costs a pilot retrain and a new feature cache
  (about 2 days).

### R31. A speed-calibrated single model (registered 2026-12-02 09:52 in 5495d10, before any navdev_all score of a slowed path and before any navtest score of one)
It is post hoc: A1's navdev curve prompted it.
- **Candidates:** the single model (R28's soup, 2-step deterministic path) driven at speed f ∈ {1.00, 0.97, 0.94,
  0.92, 0.90, 0.88, 0.85}: each waypoint moves to the fraction f of its arc length, so the path keeps its shape.
- **Pick (collisions first, no score lost):** among the speeds whose navdev PDMS is at least the model's own (89.46),
  the fewest collision scenes on navdev_all (2,000 scenes, more power than navdev's 14 collision scenes); a tie goes to
  the higher navdev PDMS.
- **Then navtest once** for the pick: collision scenes first, then PDMS, each paired with R28's single model (drive
  intervals).
- **What it is:** one model plus a fixed output step (a time scaling of its path, no extra network or information).
  If it is kept, the step is distilled into the generator's weights (BC on its own slowed paths) and the distilled
  model is checked on navdev before it replaces the step.
- **Disclosure:** chosen after seeing A1's navdev curve; no slowed path has a navtest score.

### R31's distillation: the speed step trained into the weights (registered 2026-12-02 13:15, before its run)
- **Teacher:** the single model's deterministic 2-step path on every stored training row (236,133), driven at 85%
  speed along the same shape. **Student:** starts from the same soup, R30's settings (4 epochs, batch 256, lr 2e-5,
  200 warm-up steps, seed 0); run `c-r152-l12-18-24-s2-soup-s085`, GPU job `506b1z_r31_distill_...` after B1 and
  before B2 (`distill.py queue-speed --speed 0.85`).
- **It replaces the output step** if its navdev PDMS is at least 89.41 (the output step's 89.61 − 0.2) and its
  navdev_all collision scenes are at most 30 (the output step's 27 + 3). Then it is the product, one network: its
  navtest is scored once and reported; no choice depends on that score.

**Parked 15:38 (the researcher: "I think we shouldn't bake the 85% speed into the model. I would rather a post
processing"):** the distillation job is in `~/queue/parked/`, not run. Speed changes stay a fixed step after the network.

### R32. The post-processing study (registered 2026-12-02 15:38, before any of its results)
The researcher's three questions: which speed reduction is best; what it does to turns and lane changes; and whether
to change only the forward motion, the whole path, or the speed in other ways. `postprocess.py`, CPU only:
- **Families** on the single model's navdev paths (x forward, y left, ego frame):
  - `speed f` (R31's step): the same curve driven slower, each waypoint at the fraction f of its distance along the
    path; f = 1.00, 0.99, ..., 0.84, 0.82, 0.80 (19 values).
  - `forward f`: x × f, y unchanged, so lane changes keep their full sideways move (sharper); f = 0.95, 0.90, 0.85, 0.80.
  - `whole f`: x × f and y × f, the whole path shrunk toward the car; f = 0.95, 0.90, 0.85.
  - `accel k`: keep the current speed and every braking; only the planned speed-up beyond the current speed is
    scaled by k; k = 0.75, 0.50, 0.25, 0.
- **Measures:** navdev PDMS, collision and off-road scenes, progress, TTC; navdev_all collision scenes. Then
  `maneuvers`: navdev_all split by the model's own path (straight, lane change or curve, turn of 30 degrees or more),
  each variant's change in score, progress, off-road and collision scenes, and the share of the sideways move reached
  at 4 s.
- **Pick (collisions first, then score):** among the variants with at most R31's 27 navdev_all collision scenes, the
  highest navdev PDMS; within 0.20 of it, the fewest navdev_all collision scenes, then the smaller change. **Then
  navtest once**, paired with the single model. 30 variants on navdev make the winner's navdev score optimistic;
  navtest is the honest number.

### Step E. Pick and test
The single model with the most score at the fewest collisions on navdev (R28's tie rule); navtest once, collisions
first.

## 4. Results
- **Step C, RL on the whole fast model, on the NAVSIM test (Anvil job 22533582, 23:04-23:10; its paths were predicted
  with features from its own trained pilot):** at full speed **90.65 PDMS with 264 collision scenes (2.17%)**; at 94%
  91.16 with 200; at 90% 91.22 with 165. Paired with its control (B0's save at update 3,000; drive intervals):
  −0.33 (−0.71 to −0.02) and +0.30 pp collisions (+0.09 to +0.52) at full speed, −0.14 (−0.36 to +0.07) and +0.25 pp
  (+0.14 to +0.36) at 94%, +0.11 (−0.12 to +0.33) and +0.14 pp (+0.03 to +0.25) at 90%. Against B0's average at 94%:
  −0.27 (−0.54 to −0.02), +0.36 pp. Sub-scores at full speed, C against its control: progress 88.17 / 87.38, TTC
  93.23 / 94.25, off-road scenes 273 / 223. Run copied to Anvil (SHA-256 of 25 weight files match); `pilot_sft/MODELS.md`.
- **The strict acceleration-only variants (`accel_steps`, Anvil job 22533056, 23:01-23:09):** 75% 90.43 with 196
  collision scenes, 50% 88.88 with 212, 25% 86.40 with 291, 0% 83.46 with 422 (the distance-based version: 90.43 /
  196, 88.88 / 215, 86.37 / 293, 83.71 / 386). The definition matters only at 0%, where the strict version is worse;
  the family stays below the plain speed cut at every setting. Record: `~/xv/accelv_navtest_summary.json` on Anvil,
  `docs/navsim_eval/results/heads_accelv_navtest_2026-12-02.json`.
- **Step C's control, B0's save at update 3,000 (one save, not the average), on the NAVSIM test (Anvil job 22532486,
  21:32-21:38):** at full speed 90.98 (+0.03) with 228 collision scenes; at 94% **91.29** (+0.35, +0.10 to +0.62) with
  170 (1.40%); at 90% 91.11 (+0.17) with 148. Against B0's average of saves 3,000-5,000 at 94% (91.43, 156): −0.13
  (−0.28 to +0.02) and +0.12 pp collisions (0.00 to +0.25), so averaging saves helps a little. Step C's final save
  (update 3,000, one save) is compared with this control.
- **R32's 30 navtest path files re-checked against their definitions (21:44, every scene, `pilot_sft/heads/check_r32_geometry.py`):**
  29 of 30 are exact to the files' 3-decimal rounding (speed: on the original path at f times each waypoint's
  distance; forward: x × f, y kept; whole: x and y × f). **The acceleration-only family is defined by distance:** at
  each waypoint the car is never farther along than at its current speed, but a plan that starts slower than the
  current speed can catch up with a step faster than it (accel000: 3,013 scenes, up to 0.93 m per 0.5 s; in 2,094
  the plan is first below and then above the current-speed line). That is not "never faster than the current
  speed". The per-step version, `accel_steps` (kind `accelv`, tested), never exceeds the current speed in any step
  (checked: worst 1 mm, never ahead of the original); accelv075/050/025/000 were written on Anvil and scored by job
  22533056 (wide; first submitted to debug as 22532883 and moved). Result in the entry above.
- **Where the remaining collisions are (NAVSIM test, 21:23; `pilot_sft/heads/speed_rule_cv.py`, record
  `docs/navsim_eval/results/heads_speed_rule_cv_2026-12-02.json`):** collision scenes by the car's current speed.
  | Current speed | Scenes | Single model 100% | Single model 94% | B0 94% |
  |---|---|---|---|---|
  | below 2 m/s | 2,539 | 54 (2.13%) | 46 (1.81%) | 45 |
  | 2–6 m/s | 4,754 | 96 (2.02%) | 75 (1.58%) | 72 |
  | 6–10 m/s | 3,885 | 57 (1.47%) | 28 (0.72%) | 31 |
  | 10 m/s and above | 968 | 11 (1.14%) | 7 (0.72%) | 8 |
  - The speed cut halves collisions at 6–10 m/s but barely moves them below 2 m/s. At 94%, 121 of the 156 collision
    scenes (78%) are below 6 m/s and 99 are on paths that go straight (command straight: 104 of 8,070 scenes; left
    28 of 2,501; right 24 of 1,575). Most remaining collisions happen while moving off or creeping in slow traffic:
    in the 46 below 2 m/s (median 0.95 m/s) the path plans a mean speed 2.4 times the current one (median 9.5 m in
    4 s); in the 75 at 2–6 m/s it keeps the current speed (ratio 1.00). One image cannot show whether the car ahead
    is moving: the case for D1 (the gap to and speed of the car ahead, as oracle advice) and D2 (one past frame).
- **A speed step that depends on the scene (exploratory, 21:23; not adopted):** each scene takes one of the already
  scored speeds by one feature known at planning time (current speed, the path's mean speed minus the current
  speed, or the path's length): two speeds and a threshold, chosen on one half of navtest's drives and measured on
  the other (R32's folds; the fixed-speed baseline reproduces R32's held-out +0.13/+0.38). Nothing is rescored: each
  scene's PDMS depends only on its own path.
  - Score-first, against the fixed speed on the held-out halves: single model +0.20 and +0.14, B0 +0.14 and −0.07,
    with as many or more collision scenes (single model, half 0: 70 vs 61). The chosen rule slows paths that do not
    speed up (to 90–91%) and leaves speeding-up paths alone.
  - Collisions-first: no gain (single model −0.22 and −0.07; B0 +0.07 and −0.01).
  - The fixed speed stays: it is simpler, and the scene rule cuts no collisions.
- **B2 on the NAVSIM test (Anvil job 22531841, 20:05-20:12; added to `docs/navsim_eval/results/heads_rlb_b0_b1_navtest_2026-12-02.json`):** at full speed **90.96 PDMS (+0.01, −0.38 to
  +0.43) with 141 collision scenes (1.16%, −0.63 pp)**, off-road 138 (237), progress 84.34. At 97/94/90% speed:
  90.83 with 132, 90.51 with 120, 90.19 with 104.
  - **The margin reward cuts collisions by 35% without losing PDMS** (B1: 27% at −0.22). B2 at full speed drives about
    as slowly as the single model at 89–90% speed (progress 84.3 vs 84.6–85.0).
  - **Matched comparison (20:24, paired, 95% drive-bootstrap intervals; the single model slowed until its collision
    count matches):** learned caution loses to the speed cut at every matched point.
    - B2 at 100%, 141 collision scenes, vs the single model at 91% (142): **−0.23** (−0.48 to +0.04).
    - B2 at 97% (132) vs single at 90% (134): **−0.33** (−0.57 to −0.07). B2 at 94% (120) vs single at 86% (120):
      **−0.33** (−0.61 to −0.05).
    - B1 at 100% (159) vs single at 94% (156): **−0.53** (−0.77 to −0.34); B1 at 97% vs single at 90%: −0.44
      (−0.66 to −0.26); B1 at 94% (116) vs single at 86% (120): −0.31 (−0.52 to −0.11).
    - B0 vs the single model at the same speed (same collision counts): **+0.17** at 94% (−0.02 to +0.36), **+0.12**
      at 90% (−0.07 to +0.30). Small and within noise.
    - So the safety-shaped rewards (B1's gate penalty, B2's margin) taught the writer mostly to slow down, and a fixed
      slow-down after the writer does that job better. Records: `~/xv/rlb_navtest_vs_post_1202-speed0{94,90,91,86}.json`
      on Anvil; the rows above in `docs/navsim_eval/results/heads_rlb_matched_2026-12-02.json`.
  - **Best so far, one network plus a fixed speed step:** score-first, B0 at 94% speed (91.43, 1.28% collision
    scenes) or the single model at 94% (91.25, the same 156 collision scenes); collisions-first with PDMS above the
    unchanged model, B0 at 90% (91.28, 1.12%) or the single model at 89% (91.07, 1.05%). Chosen on the NAVSIM test
    among many candidates, so these are optimistic by a few tenths (the cross-validated R32 estimate: +0.13 to +0.38).
- **B2, B1 plus the 2-s margin penalty (2026-12-02 16:25-19:17; quick check 19:4x):** λ rose to its cap (2.0) and the
  moving violation rate stayed above target (0.039 at the end; the target is half the first 50 updates' rate). At full
  speed: navdev 89.37 with 8 collision scenes, navdev_all 32, much like B1 (89.53, 8; 29). NAVSIM test: Anvil job
  22531841 (100/97/94/90% speed).
- **B0 and B1 on the NAVSIM test (Anvil job 22530990, 18:35-18:51; `docs/navsim_eval/results/heads_rlb_b0_b1_navtest_2026-12-02.json`).** Paired with the unchanged single model (90.94,
  218 collision scenes); the single model's own rows reproduce:

  | Run at speed | PDMS | change | collision scenes | progress |
  |---|---|---|---|---|
  | B0 100% | 90.98 | +0.04 (−0.32 to +0.38) | 220 (1.81%) | 87.80 |
  | B0 97% | 91.31 | +0.37 (+0.13 to +0.59) | 182 | 87.40 |
  | **B0 94%** | **91.43** | **+0.48 (+0.25 to +0.72)** | 156 (1.28%) | 86.74 |
  | **B0 90%** | 91.28 | +0.33 (+0.05 to +0.63) | **136 (1.12%)** | 85.51 |
  | B1 100% | 90.72 | −0.22 (−0.51 to +0.05) | 159 (1.31%) | 84.54 |
  | B1 97% | 90.72 | −0.23 | 136 | 83.75 |
  | B1 94% | 90.53 | −0.41 | 116 (0.96%) | 82.79 |
  | B1 90% | 90.11 | −0.83 | 102 (0.84%) | 81.33 |

  - **The quick check misled about B0:** it showed B0 worse (navdev 88.83 vs 89.46; navdev_all 58 vs 43 collision
    scenes); on the NAVSIM test B0 equals the single model at full speed and beats it slightly once slowed.
  - **B1 learned caution** (27% fewer collisions at full speed, progress 84.5 against 87.4), but the plain speed cut
    buys the same collision cut for less: B1 at 100% has 159 collision scenes and 90.72 PDMS; B0 at 94% has 156 and
    91.43. Step B's quick-check rule would adopt B1; by the NAVSIM test (the official measure since 15:45), **B0's
    recipe plus the speed cut is better**, and step C uses B0's recipe.
- **B1, safety-first credit and failure replay (2026-12-02 14:03-16:2x; quick check 17:0x):** the average of saves
  3,000-5,000 at full speed: navdev 89.53 with 8 collision scenes (soup 89.46 with 14; B0 88.83 with 18); navdev_all 29
  collision scenes (43; 58), PDMS 87.95 (88.14). Slowing it further only costs PDMS (92%: 88.97; 88%: 88.50). So the
  credit change itself taught caution, on the quick check. The NAVSIM test decides: B0's and B1's navtest paths are
  being predicted on the desktop's CPU (queue2, 17:20), then scored on Anvil at 100/97/94/90% speed.
- **R32 on the NAVSIM test (all 30 variants, Anvil, jobs 22528672-74, 16:33-16:53; `docs/navsim_eval/results/heads_r32_navtest_all_2026-12-02.json`).** Checks pass: unchanged = the single model (90.94, 218 collision scenes, as on the desktop), 85% = R31 (90.67, 121), progress falls steadily with speed (87.38 → 81.03), forward-only off-road rises as the maneuver split predicts. Paired with the unchanged model, drive intervals:

  | Speed along the same curve | PDMS | change | collision scenes | change (pp) |
  |---|---|---|---|---|
  | 100% (unchanged) | 90.94 | | 218 (1.79%) | |
  | 98% | 91.13 | +0.18 (+0.07 to +0.33) | 194 | −0.20 |
  | 96% | 91.20 | +0.26 (+0.10 to +0.43) | 174 | −0.36 |
  | **94%** | **91.25** | **+0.31 (+0.09 to +0.54)** | 156 (1.28%) | −0.51 (−0.63 to −0.40) |
  | 92% | 91.18 | +0.24 (−0.03 to +0.51) | 146 | −0.59 |
  | **90%** | **91.16** | +0.22 (−0.08 to +0.52) | **134 (1.10%)** | −0.69 (−0.90 to −0.53) |
  | 89% | 91.07 | +0.12 (−0.20 to +0.45) | 127 (1.05%) | −0.75 |
  | 85% (R31) | 90.67 | −0.27 (−0.67 to +0.14) | 121 (1.00%) | −0.80 |
  | 80% | 90.03 | −0.91 | 99 (0.82%) | −0.98 |

  - **A mild speed cut raises the score and cuts collisions together**; the score peaks near 94% and stays above the
    unchanged model down to about 88%, while collisions keep falling.
  - **Forward-only fails** (85%: 84.61, off-road 830 scenes): keeping the sideways move makes turns too sharp.
    **Whole path** is worse than the speed cut at the same factor (85%: 89.59). **Acceleration-only** helps a little at
    75% (196 collisions, −0.51 PDMS) and harms below it (0%: 386 collisions): a car that never speeds up gets stuck.
  - **The quick check misled here:** it ranked acceleration-only 75% first (navdev 8 collision scenes, navdev_all 24);
    the NAVSIM test ranks it below every speed cut from 98% to 85%. Its paths were checked by hand: every current
    speed found (12,146 of 12,146), never faster than the original, the scored file equal to a fresh transform.
  - **Honest estimates (choosing on the NAVSIM test makes the chosen score optimistic; 2-fold drive cross-validation):**
    the highest-PDMS rule picks 94% on all of navtest; chosen on one half and measured on the other it gains +0.13 and
    +0.38 PDMS with 61 vs 92 and 101 vs 126 collision scenes. The fewest-collisions rule (PDMS at least the unchanged
    model's) picks 89% on all; on the halves it picks 84% (−0.79 PDMS, 50 vs 92 collisions) and 91% (+0.45, 85 vs 126):
    the collision cut is robust, the score change is not.
- **R32's quick-check pick (acceleration-only 75%) on the desktop's NAVSIM test:** 90.43, collisions 1.61% (196),
  as on Anvil.
- **R32's maneuver split (quick check, navdev_all):** the share of the sideways move reached by 4 s is 0.77 for the 85%
  speed cut, exactly 1.0 for forward-only and exactly 0.85 for the whole path at 85%. Forward-only at 85% adds 24
  off-road scenes in lane changes and curves and 25 in turns; the speed cut at 85% removes 11 in lane changes and curves.
- **B0, the control (2026-12-02 11:47-14:03; measured 14:19, `b_eval.py`):** R27's recipe continued from the single
  model for 5,000 updates, the average of saves 3,000-5,000. **It got worse, by getting faster:** navdev 88.83 against
  the soup's 89.46, collision scenes 18 against 14 on navdev and **58 against 43 on navdev_all**. Driven at 85% speed
  it returns to the soup's calibrated level (navdev 89.64, 6 collision scenes; navdev_all 29 against 27). More
  practice on memorized scenes mostly adds speed, which is §2's diagnosis. Speeds 92/88/85%: navdev 89.69/89.67/89.64,
  collision scenes on navdev_all 39/34/29.
- **A2, safe paths in the model's own samples (2026-12-02 11:43-11:47, navdev, `sample_safety.py`):** 8 sampled
  paths per scene from the single model. Of its 14 collision scenes only **3 have at least one collision-free
  sample**; on average 7.7 of 8 samples collide there, and best-of-8 still collides in 11. Over all scenes 2.19% of
  samples collide. **The model is consistently wrong in these scenes:** sampling rarely finds a safe path, so reward
  and credit changes have little to push toward there. This points to information (step D) and to the speed level
  (A1), more than to RL credit alone. On the training scenes only 0.39% of B0's sampled paths fail a gate.
- **B2's gate (2026-12-02 11:44 and 12:13):** the 1-s replica of NAVSIM's TTC check first differed from NAVSIM on 21
  of 743 navdev scenes (it followed a later NAVSIM that stops at 4 s minus the horizon); after the fix (7b623c6) it
  matched on all 743, and B2 was queued.
- **A1, the caution curve (Dec 2 09:42-09:50, navdev, desktop `exp/heads/diag_caution_1202`; analysis only).** The
  single model's paths driven slower along the same shape (each waypoint moved to the same fraction of its arc length),
  scored by NAVSIM v1.1 (V). Lost points by cause:

  | Speed | PDMS | Collision scenes | Off-road scenes | Lost: collisions | off-road | TTC | progress |
  |---|---|---|---|---|---|---|---|
  | 100% (the model) | 89.46 | 14 (1.88%) | 23 | 1.92 | 3.10 | 1.26 | 4.23 |
  | 97% | 89.41 | 14 | 21 | 1.92 | 2.83 | 1.09 | 4.72 |
  | 94% | 89.91 | 12 | 17 | 1.65 | 2.29 | 0.87 | 5.25 |
  | 92% | **90.01** | 10 | 16 | 1.39 | 2.15 | 0.81 | 5.61 |
  | 90% | 89.76 | 10 | 16 | 1.39 | 2.15 | 0.70 | 5.98 |
  | 88% | 89.63 | **7** | 15 | 0.98 | 2.02 | 0.98 | 6.36 |
  | 85% | 89.61 | 7 | 12 | 0.94 | 1.62 | 0.84 | 6.99 |

  - **The model is too fast for scenes it has not seen.** Driving 8% slower raises navdev PDMS by 0.55; driving 12%
    slower halves the collision scenes (14 → 7) and still scores 0.17 above the model. Off-road scenes fall too (23 →
    15). This is what RL on memorized scenes predicts (§2).
  - **Caution alone does not remove them all:** 7 of 14 remain even at 85%, and progress pays for every step.
  - So two things to fix: the speed level (cheap: calibrate it, or teach margins), and the remaining collisions
    (selective caution or information). navdev has only 14 collision scenes, so the 2,000-scene navdev_all set is scored
    too:

  | Speed | navdev_all PDMS | Collision scenes (of 1,990) | Off-road scenes |
  |---|---|---|---|
  | 100% | 88.14 | 43 (2.16%) | 83 |
  | 94% | 88.09 | 40 | 74 |
  | 92% | 87.94 | 36 | 73 |
  | 90% | 87.68 | 36 | 72 |
  | 88% | 87.57 | 32 | 70 |
  | 85% | 87.50 | **27 (1.36%)** | 67 |

  - Collisions fall steadily with speed (−37% at 85%). PDMS falls on navdev_all but rises on navdev: the 1,247 extra
    scenes are mostly ones navtest's filter removes (near-trivial or noisy), where slowing only costs progress.
    navtest keeps 99.86% of its scenes under that filter, so navdev is the PDMS proxy, as R31 registered.
- **R31's pick (09:57, by rule):** speed **85%**: navdev PDMS 89.61 (≥ 89.46) with 7 collision scenes; navdev_all 27
  collision scenes, the fewest. Record: desktop `heads/choices/r31_speed_pick.json`.
- **R31 on navtest (scored once, 10:02):** collision scenes **1.00%** (121 of 12,146) against the single model's 1.79%: -0.80 pp (-1.05 to -0.59). PDMS **90.67** (89.58 to 91.88), -0.27 against the single model (-0.67 to 0.14). Record: `docs/navsim_eval/results/heads_r31_speed_pick_2026-12-02.json`.

## 5. Where RL stopped (2026-12-02 ~21:50, the researcher's call)

**The researcher:** "Okay let's stop and recollect here it seems unlikely RL on the 0.8B model will actually noticeably
help. So write up reports and documentation. Then I want to discuss the next steps in more detail." No further RL runs
are queued. Step C's run, already at update 2,828 of 3,000 when this was said, finishes and is scored on the NAVSIM test
so that the question "does RL on the 0.8B help?" has a measured answer.

**What RL did, on the NAVSIM test** (navtest, 12,146 scenes, Anvil; PDMS / collision scenes):

| One network | Full speed | 94% speed | 90% speed |
|---|---|---|---|
| Single model (R28's soup, no further RL) | 90.94 / 218 | 91.25 / 156 | 91.16 / 134 |
| B0: plain RL, 5,000 more updates (path writer only), average of saves 3,000–5,000 | 90.98 / 220 | **91.43 / 156** | 91.28 / 136 |
| B0's one save at update 3,000 (step C's control) | 90.98 / 228 | 91.29 / 170 | 91.11 / 148 |
| B1: safety-first credit + failure replay | 90.72 / 159 | 90.53 / 116 | 90.11 / 102 |
| B2: B1 + the 2-s margin reward | 90.96 / 141 | 90.51 / 120 | 90.19 / 104 |
| C: the whole fast model (new LoRA on the 0.8B + the path writer), 3,000 updates | 90.65 / 264 | 91.16 / 200 | 91.22 / 165 |

**Conclusions** (details in section 4):
1. **The fixed speed step is the largest collision lever found:** 6% slower along the same path gives +0.31 PDMS
   (+0.09 to +0.54) and 29% fewer collision scenes, with no training and one network. Forward-only, whole-path and
   acceleration-only steps are all worse (R32).
2. **More RL on the path writer adds little:** B0 against the single model at the same speed, +0.17 (−0.02 to +0.36) at
   94% and +0.12 at 90%.
3. **Collision-aware RL taught the writer to slow down,** and the fixed step does that better: at matched collision
   counts it scores 0.2–0.5 more than B1 or B2. Reward and credit changes cannot supply what the inputs lack: on navdev
   only 3 of the 14 collision scenes have a safe path among 8 samples (A2).
4. **The remaining collisions are in slow traffic:** at 94% speed, 121 of 156 are below 6 m/s, mostly on straight paths
   (moving off, or creeping behind other cars), where one image cannot show whether the car ahead is moving. This points
   to information (D1 oracle advice, D2 one past frame) and the slow loop's advice, not to more RL.
5. **RL on the whole fast model (step C) does not help: it adds collisions.** Against its control (B0's save at
   update 3,000: the same scenes, reward and length, the 0.8B frozen), at full speed −0.33 PDMS (−0.71 to −0.02) and
   +0.30 pp collision scenes (+0.09 to +0.52), 264 against 228; at 94% −0.14 and +0.25 pp; at 90% +0.11 and +0.14 pp.
   It drives faster and less carefully (progress 88.17 against 87.38, TTC 93.23 against 94.25, off-road 273 against
   223): with the 0.8B free to change, RL fits its memorized scenes more, which is section 2's diagnosis at a larger
   scale. The researcher's expectation holds. B0 stays the default system's path writer.

**Open for the researcher:** the product (the single model or B0; 94% speed for score, about 90% for fewer collisions);
D1 and D2 sign-off. **Parked:** R27 seed 1 (`~/queue/parked`), R31's distillation (speed stays post-processing). Step D
needs sign-off; step E is replaced by the product decision above.
