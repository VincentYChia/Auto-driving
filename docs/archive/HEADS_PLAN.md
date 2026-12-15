# Path-generator study: plan to Mon 2026-11-30, with the reasoning behind each step

**From 2026-12-02, the next stage (RL for the highest score, collisions first) is planned in `docs/archive/RL_PLAN.md`; its rules continue the numbering from R31.**

Revision 2 (2026-11-19 21:10), after the researcher's review, **approved 2026-11-19 ~21:00** with two clarifications. They take precedence over anything below. Revision 1 is in git history.

**Clarification 1, equal tuning until a clear winner:** "Equal tuning means they should just both proceed till a clear winner is shown."
- There is no fixed decision date. Every generating method that is not clearly beaten keeps going through the same stages, with the same treatment: seeds, the RL stage, and each RL improvement.
- A method drops out only when it is clearly behind the leader on navdev: the drive-bootstrap interval of leader minus method excludes 0 (R3), seed-averaged where seeds exist.
- The repeated looks are choices on navdev. navtest's confirmatory tests (R4) run once, at the end, so the repeated looks don't inflate them.

**Clarification 2, quality over schedule:** "I would rather come back to comprehensive high quality work that is behind schedule then behind schedule work that is messy and unusable."
- The dates below are a guide.
- When the RL stage can be improved round after round (more updates, a better recipe, starting the next round from the last round's best checkpoint), it is, past the schedule if need be.
- Every RL improvement goes to every method still in contention, under the same settings, and is measured on navdev.
- Work is reported when it is right, not when the calendar says.

The two running layer-test runs (jobs 362, 363) are part of phase 1. They match the phase-1 rules exactly: seed 0, 20 epochs, every epoch's weights saved, the shared optimiser settings below. Terms are defined in `docs/archive/EXPERIMENTS.md`, "Definitions".

**Goal:** the best single-path NAVSIM score we can reach, without breaking scientific integrity. Integrity means:
- every choice is made on data the final number is not measured on;
- every method gets the same tuning budget;
- the statistics are fixed before the results;
- every result is reported, including R or H1's text output being good enough.

## Rules (committed at the end of phase 0, before any result they decide)

**R1. Choices on navdev, results on navtest.**
- navdev is the 2,000 dev-v2 scenes from 11 nuPlan drives. Checked 2026-11-19: none of the 158 drives of v1-hard appear in it, and v1-hard is H1's own fine-tuning data and every path generator's training data.
- navdev gets the same metric as navtest: NAVSIM v1.1 PDMS, the same scorer code and default config.
- It also gets navtest's difficulty filter, taken from NAVSIM's paper and code. The filter is checked by applying it to navtest, where it must keep at least 99% of scenes.
- navtest is used only to report and for the pre-specified confirmatory tests (R4). It is reported for every configuration.
- Choosing on navdev never biases the navtest number; navdev's noise only makes a choice less reliable.

**R2. The same tuning budget for every method.**
- The method decision uses each method's **phase-1 configuration** only: two layer settings each, an epoch chosen from 4, steps chosen from that method's grid, and one sampling setting chosen from a 3-point grid.
- Phase 2 (A's continuity series) is **analysis only** and does not change A's entry in the decision.
- After the decision, the winning method gets a bounded tuning budget for the final system (phase 6), labelled as post-decision tuning.

**R3. Statistics.**
- The unit is the per-scene PDMS.
- Intervals are paired, and **cluster-bootstrapped by drive**: resample drives with replacement, keeping all their scenes; 10,000 resamples, seed 0, 95% percentile interval.
  - navdev has 11 drives. navtest's scenes are grouped by drive, the date-and-vehicle part of the log name.
  - Scene-level intervals are also given, to compare with earlier results.
- Across seeds, a hierarchical bootstrap: each resample also redraws every method's seeds with replacement.
  - A method with one seed (B and C after RL) gets an added normal draw whose SD is the larger of A's and D's measured between-seed SDs. That is a conservative stand-in for the seed noise it lacks.
- **Choices** (layers, epoch, steps, sampling setting, RL checkpoint) take the navdev point estimate. **Claims** need the interval to exclude 0.
- navdev's resolution is measured in phase 0, as the drive-bootstrap interval width of a paired comparison, and reported before any choice. With 11 drives it will be wider than the "about 1 point" first guessed.

**R4. Confirmatory comparisons, named in advance and Holm-corrected at family-wise α = 0.05 on navtest.** Everything else (layer × method, the continuity series, bin sizes, B against C, steps, sampling settings) is exploratory: intervals reported, no significance claimed.
- C1 (primary): A against D, single-path PDMS after the RL stage.
- C2: the navdev-chosen method after RL against H1's text output.
- C3: the navdev-chosen generating method before RL against regression R: does generation help?
- C4: the chosen method before against after RL: does RL help?
- **Implementation** (added 2026-11-21 09:44, before any phase-4 run had started; `pilot_sft/heads/confirmatory.py`). R16 came after R4 and made phase 4 run two recipes and R5 report only, so the wording is fixed here:
  - All four use navtest's single-path PDMS and R3's hierarchical bootstrap: drives with all their scenes, and each method's seeds; a one-seed path generator gets the larger of A's and D's between-seed SDs as an added draw.
  - "After the RL stage" is phase 4 under the registered recipe, RL4, each RL seed at its R11 checkpoint (update 0 allowed). RL6's results are reported beside them, not tested.
  - "The navdev-chosen method" is R5's leader under RL4 (`choices/decision_phase5.json`), computed as registered although R16 no longer lets it decide the final system.
  - C2's H1 is one fixed model, so it gets no seed draw. C3 compares phase 3's seeds with R's. C4 pairs each RL seed with the supervised seed it started from.
  - Each p-value is two-sided: twice the smaller bootstrap tail at 0 (10,000 resamples, so a resolution of 1e-4). Holm's step-down procedure holds the family-wise error at 0.05. Each test's 95% interval is reported beside its p-value.

**R5. Method decision** (navdev, single-path PDMS after the RL stage, seed-averaged). Clarification 1 governs: contenders continue, with the same treatment, until this rule shows a clear winner. A tie means more of the same work for every contender, not an early stop.
- The method with the highest point estimate continues automatically only if its interval against every other generating method excludes 0.
- Otherwise it is a tie: **no automatic preference for A**. I report, and the researcher decides.
- My recommendation then uses, in this order: best-of-6 after RL on navdev, then generation time per scene.

**R6. Leakage audit, scripted, before any score counts.** Drives in each split:
- navdev and navtest against H1's fine-tuning data (v1-hard) and against every path generator's training data;
- navdev and navtest against the RL scenes;
- NAVSIM warm-up scenes against training.

The pre-training data of the Qwen3.5 base model cannot be audited; that is stated.

**R7. The same definitions for every method.**
- Single path is the deterministic best guess: A, most-confident tokens without sampling; D, the top-scored refined anchor; B and C, generation from the zero-noise start. B and C's random-sample path is also reported.
- Best-of-6 uses each method's sampling, with its one sampling setting chosen on navdev by best-of-6 from a 3-point grid:
  - A: temperature 0.5 / 1.0 / 1.5;
  - B: start-noise scale 0.5 / 1.0 / 1.5;
  - C: start-noise scale 0.5 / 1 / 2 times its training value;
  - D: starting noise of the anchors 0.5 / 1 / 2 times its training value.
- Diversity is reported with every best-of-6.

**R8.** Every model is kept (`pilot_sft/MODELS.md`), and every number comes from a committed aggregate file.

**R9. Known biases, stated:**
- H1 was chosen on navtest among about 15 supervised runs.
- navdev has only 11 drives.
- The selector's training candidates come from scenes the generator saw. Phase 6 measures this.

**R10. Choice procedure, fixed before any navdev score exists** (committed 2026-11-19 ~21:45; `pilot_sft/heads/driver.py` runs it).
- **navdev:** navdev_all is the 2,000 dev-v2 scenes, which share one metric cache. navdev is the navdev_all scenes passing navtest's filter: constant velocity scores PDMS ≤ 0.8 and the human path scores ≥ 0.8. On navtest's own scores this filter keeps 12,129 of 12,146 scenes (99.86%).
- **Drives:** navdev's 2,000 scenes come from 11 drives, and navtest's 12,146 from 44. A drive is the date-and-vehicle part of the log name.
- **Per training run, in this order, on navdev:**
  1. **Epoch:** the single path at the method's default steps, at epochs 5, 10, 15 and 20. Highest PDMS wins; a tie goes to the earlier epoch.
  2. **Steps:** at that epoch, the single path over the method's step grid. Highest wins; a tie goes to fewer steps.
  3. **Sampling setting:** at that epoch and steps, best-of-6 over the method's 3 settings. Highest wins; a tie goes to the training setting (1). R has no sampling and skips this step.
- **Per method:** the layer setting whose run has the higher navdev single-path PDMS at its own choices. A tie (equal to 4 decimals) goes to layer 24 alone, the cheaper setting.
- **Seeds 1 and 2** (phase 3) reuse seed 0's epoch, steps and sampling setting. Nothing is re-chosen per seed.
- **Phase-2 settings:**
  - A0 = A1 without distance-aware embeddings;
  - A2 = A1 plus soft labels (Gaussian, σ = 1 bin, cut at 3σ);
  - A3 = A2 plus an L1 loss, weight 1.0 in metres, on the local expectation (±3 bins around the arg-max), with the same averaged readout at inference;
  - A4 = A3 plus the deterministic sub-bin offset.
  - Leave-one-out from the series' best removes each of its added features once. A configuration that already exists is not retrained.
  - The bin sizes 0.25 m and 0.05 m are run on the series' best.
  - Every phase-2 run uses the same choice procedure.
- **navtest** (reporting) is scored per run at its navdev choices: the single path at every step count, and 6 samples at the chosen steps and setting.

## Phase 0 — groundwork (Fri Nov 20, CPU only)

- **navdev scoring:**
  - Extract only navdev's 40 log files from the OpenScene trainval archive already on Anvil. No need to wait for the navtrain-cache job's full unpack.
  - Build navdev's metric cache with NAVSIM v1.1 (Anvil CPU, `<cpu-allocation>`) and copy it to the desktop.
  - Apply the difficulty filter, checked on navtest as in R1.
- **References on navdev:** constant velocity, H1's text output, and A1 from the layer test.
- **Statistics:** measure navdev's resolution (R3), and run the leakage audit (R6).
- **Code before phase 1's B, C, D and R runs:** regression R; B and C's zero-noise start; scoring and the drive bootstrap for navdev.
- **Commit R1–R9 and the phase-4 settings.** The commit hash goes in `docs/archive/STATUS.md`.

## Phase 1 — each method at its own best layers, plus regression (Fri 20 – Sat 21, 10 training runs)

**Runs:** A1, B, C, D and R, each reading stored layer 24 only and layers 12, 18 and 24.
- **Shared settings:** seed 0; 236,133 training scenes; 20 epochs; batch 256; AdamW, learning rate 1e-4, betas (0.9, 0.95), weight decay 0.01, 1,000 warm-up steps then cosine to 0; gradient clip 1.0; bf16; every epoch saved; 12 blocks × 384 wide.
- **A1:** masked diffusion; 0.1 m bins (x 951, y 901 values); distance-aware bin embeddings; hard labels.
- **B:** Gaussian diffusion predicting the clean path, cosine schedule, DDIM.
- **C:** rectified flow from a start of standard deviation 0.1 (in normalised units), Euler steps.
- **D:** 20 anchors (k-means of 50,000 training paths), truncated diffusion up to t = 0.05, scored per anchor.
- **R:** 8 query tokens, L1 loss on normalised coordinates, one path.

**Choices on navdev**, by point estimate (R3):
- the epoch, from 5, 10, 15 and 20;
- the steps: A {1, 2, 4, 8}, B {1, 2, 5, 10}, C {1, 2, 5}, D {1, 2};
- the sampling setting (R7);
- the layer setting.

Every run's navtest scores are reported.

**Why:**
- The best layers may depend on the method, so each method keeps its own.
- R tests whether generation is needed at all. One paper found plain regression ahead of flow (88.4 against 87.2).

**What it might reveal:**
- an interaction between method and layer;
- whether H1's text-tuned last layer already holds what's needed;
- whether any path generator matches H1's text output before RL.

## Phase 2 — how continuous: analysis only (Sun 22, about 9 training runs, A at its phase-1 layers)

- **Runs:**
  - the cumulative series A0, A2, A3, A4 (A1 exists);
  - leave-one-out from the series' best (each added feature removed once);
  - 0.25 m and 0.05 m bins on the series' best.
- **Why:** the cumulative order confounds the effects; leave-one-out measures each feature's own contribution.
- **Not used** in the method decision (R2). If A wins in phase 5, the series' best becomes A's candidate for post-decision tuning in phase 6.

**R17. Reading phase 2 against seed noise** (committed 2026-11-20 23:12, before any continuity-series run had started).
- **The scale of seed noise.** A's three phase-1 seeds measure the training noise of one configuration. The between-seed SD is 0.50 on navtest single path and 0.44 on navdev (A1, phase 3).
- **The threshold.** A difference between two single-seed runs therefore carries a seed SD of about sqrt(2) x 0.50 = 0.71 on navtest [D]. A continuity-series effect is each run against A1, paired on navtest with its drive interval. It is called a measured effect only if its point estimate exceeds 1.4 points (about two seed SDs of the difference) and its drive interval excludes 0. Smaller effects are reported as within seed noise.
- **Extra seeds for the series' best.** If the series' best configuration is not A1, it gets seeds 1 and 2, with the same settings at its own R10 choices. A1 and the best are then compared over three seeds each with R5's hierarchical bootstrap. These are jobs `43{s}_`, after the series' leave-one-out and bin runs.
- **Cost** [D]: two training runs, about 2 h each.

## Phase 3 — seed spread (Mon 23, 10 training runs)

- **Runs:** seeds 1 and 2 of each method's phase-1 configuration (A1, B, C, D, R at their chosen layers, epochs and settings).
- **Gives:** the seed SDs used in R3 and R5, and the first published seed spread for a masked-diffusion planner.

## Phase 4 — matched short RL stage (Tue 24 – Wed 25)

**Settings, identical for every method:**

| Setting | Value |
|---|---|
| Algorithm | group-relative policy gradient (GRPO-style); on-policy, one gradient step per batch, so no ratio clipping; no value network; no KL or imitation term |
| Starting point | each method's phase-1 configuration, seed s, at its navdev best-of-6 epoch (MD-Drive: an over-fitted start gains much less from RL) |
| Scenes | the 80,626 navtrain scenes in our training data (v1-nt, part of v1-hard by construction; NAVSIM's navtrain lists 103,288; all on training drives, audited), shuffled once with seed 0, the same order for every method |
| Budget | 1,500 updates × 32 scenes = 48,000 scenes, about 0.6 of a pass over the 80,626 |
| Candidates | 8 per scene, sampled at the method's R7 setting |
| Reward | NAVSIM v1.1 PDMS of each candidate, the same code and config as evaluation, from the navtrain metric cache |
| Advantage | (reward − group mean) / (group SD + 1e-4); scenes whose 8 rewards are equal give no gradient, and are counted |
| Optimiser | AdamW, learning rate 1e-5, betas (0.9, 0.95), weight decay 0, 50 warm-up steps then constant, gradient clip 1.0, bf16 |
| Checkpoints | every 250 updates; the navdev-best of the 6 is chosen by the same rule for every method |

**Seeds:** A and D, 3 runs each (RL seed s starts from supervised seed s, so the spread covers both); B and C, 1 run each.

**Log-probability of a candidate** (method-specific by nature):
- A: the exact sum of log-probabilities of each token at the step it was committed.
- D: log-probability of the anchor choice, plus the Gaussian log-density of each stochastic refinement step (DDPM, η = 1).
- B: the Gaussian log-density of each stochastic DDPM step (η = 1), as in DiffGRPO/DDPO.
- C: the Gaussian log-density of each step of Flow-GRPO's SDE sampler. Its noise level is to be read from Flow-GRPO's code and committed in phase 0.

**Before any comparison run:** a 200-update trial on A1 seed 0 measures scorer speed and checks that the reward rises. The settings may change once, before phase 4, and the change is committed. The trial is in no comparison.

**Measured:**
- single-path PDMS and best-of-6 on navdev (choice) and navtest (report);
- every sub-score: a higher total with more collisions or more off-road driving is reward hacking, and is reported;
- the deterministic single path, checked separately, since RL trains sampled paths.

**Compute:** 384,000 scored paths per run, about 2 h at the measured 55 paths/s; 8 runs ≈ 16 h.

**R11. Phase-4 procedure, fixed before any RL comparison result** (committed 2026-11-19 ~22:15; the 200-update trial on a1-l24 is in no comparison).
- **Starting checkpoint:** per method, the epoch with the highest navdev best-of-6, at the chosen steps and sampling setting, on seed 0's run, among epochs 5, 10, 15 and 20. A tie goes to the earlier epoch. Seeds 1 and 2 start from the same epoch of their own runs.
- **RL runs:**
  - A and D: RL seed s from supervised seed s, for s = 0, 1, 2.
  - B and C: s = 0, once their policies exist: B, stochastic DDPM steps with the noise SD floored at 0.01 as for D; C, Flow-GRPO's SDE, its noise level read from the Flow-GRPO paper and code first.
  - R: no RL, since it has no stochastic policy. It stays a supervised control.
- **Evaluation:** each RL run saves checkpoints at 250, 500, …, 1,500 updates, and each is scored on navdev: the single path (temperature 0) and best-of-6 at the chosen setting.
- **B's and C's RL samplers** (fixed 2026-11-19 ~23:10, before any RL result):
  - **B:** stochastic DDIM (eta 1) from `scale` × unit noise, with the per-step noise SD floored at 0.01 as for D. The log-density is that of every step.
  - **C:** Flow-GRPO's SDE (arXiv 2505.05470; read 2026-11-19 from its paper and its code `sde_step_with_logprob`), with noise level a = 0.7, the code default (paper §5.3: "a=0.7"). Two adaptations, both needed for our flow:
    - Our start noise has SD c = 0.1, not 1. The score becomes −(z − τv)/(c²(1 − τ)), and σ_t = a·c·√(t/(1−t)), which keeps the SDE scale-equivariant. Here t = 1 − τ is Flow-GRPO's time, with 1 = noise.
    - σ and the drift's coefficient are taken at each step's midpoint, since σ_t is infinite at the noise end (Flow-GRPO's code avoids that point too).
  - Evaluation for both uses the deterministic samplers (DDIM eta 0, Euler), as in Flow-GRPO.
- **The RL checkpoint** is the one with the highest navdev single-path PDMS; a tie goes to the earlier checkpoint.
- **The decision** (R5) uses each method's seed-averaged navdev single-path PDMS at its RL checkpoint. navtest scores are reported for every checkpoint used.
- **Measured:** the RL scoring service equals NAVSIM's official per-scene scores, with a maximum difference of 0.0 on 200 navtest scenes. It scores 71.8 paths/s with 4 workers at 8 candidates per scene, so a 1,500-update run needs about 1 h of scoring.

**R12. Choosing the RL recipe** (committed 2026-11-19 ~23:30, after the trial and before any recipe run; this is the one change R11 allows before phase 4).

**What the trial found:** 200 updates on a1-l24, over the 2,662 RL scenes of 3 training drives, recipe as registered.
- On its own scenes, the second pass's reward (0.825) was no better than the first's (0.82).
- The policy became more aggressive: no-collision 0.964 → 0.915, time-to-collision 0.887 → 0.782, progress 0.828 → 0.871.
- It lost diversity: best-of-8 0.953 → 0.906, and scenes whose 8 rewards are all equal rose from 26% to 52%.
- **On navdev**, the single path fell from 81.18 to 75.58 after 100 updates (paired −5.6, drive interval −11.5 to −1.8) and to 73.97 after 200 (−7.2, −13.3 to −2.6). Collisions, drivable area and time-to-collision all got worse.
- The 3-drive scene set may explain part of this, but the reward did not improve even on the scenes it trained on.

**The candidate recipes**, the same for every method:

| Recipe | Learning rate | KL to the starting policy | Candidates × scenes per update |
|---|---|---|---|
| RL0 (as registered) | 1e-5 | none | 8 × 32 |
| RL1 | 1e-5 | β = 0.04 | 8 × 32 |
| RL2 | 3e-6 | β = 0.04 | 8 × 32 |
| RL3 | 3e-6 | β = 0.04 | 16 × 16 (the same 256 scored paths) |

- **The KL term** is exact along each sampled path, not estimated: for A, the categorical KL of each committed token's distribution at its commit step; for D, the anchor-choice categorical plus the Gaussian KL of each refinement step; for B and C, the Gaussian KL of each step. With an equal SD, the Gaussian KL is ‖μ_θ − μ_ref‖² / (2σ²).
- **Each recipe is run on A and on D:** their phase-1 configurations, seed 0, from their R11 starting epochs, 500 updates on the full navtrain cache.
- **Each run is scored on navdev** at 0, 250 and 500 updates, single path and best-of-6.

**The choice:**
- The recipe whose better checkpoint (250 or 500) gives the highest navdev single-path change from the start, averaged over A and D. A tie goes to the earlier recipe in the table.
- If every recipe lowers both methods' navdev single path, that is reported as a result in its own right: short RL did not help these path generators under our budget.
- The recipe runs are in no method comparison. Phase 4 then runs the chosen recipe afresh: A and D with 3 seeds each, B and C with 1.

**Change to R11:** the RL checkpoints considered are 0 (the starting point, no RL), 250, 500, …, 1,500. A method that RL only hurts keeps its supervised path generator, and how often that happens is reported.

**R13. A second recipe round, from the published RL methods** (committed 2026-11-20 07:02: after reading R12's RL0 and RL1 navdev scores, before reading any RL2 or RL3 navdev score, and before any R13 run).

**What R12 had shown when this was written** (navdev single-path PDMS, start → 250 → 500 updates):
- **A** (start: epoch 20, 81.43):
  - RL0 75.72 → 77.19; RL1 77.58 → 78.76.
  - Under RL0, progress rose (73.5 → 78.3) while time-to-collision (93.9 → 84.4), no-collision (97.5 → 92.3) and drivable area (91.8 → 88.7) fell.
  - The best-of-6 candidates' end points went from 6.4 m apart to 2.0 m.
- **D** (start: epoch 5, 77.10):
  - RL0 60.93 → 64.23; RL1 75.27 → 75.28.
  - Under RL0, every sub-score fell (at 250: drivable area −13.2, time-to-collision −13.1, progress −7.3).
- **On the training scenes,** A's sampled reward rose under RL2 and RL3 (0.79 → 0.85), while best-of-8 fell and equal-reward groups rose: the policy sharpened.

**Three likely causes, each with a published remedy:**
1. **The group SD.** Dividing by it turns tiny progress differences between safe candidates into full-size advantages, which pushes progress up and safety down: the pattern A shows.
   - Remedy: subtract the group mean only ("Dr. GRPO").
   - Evidence: NoRD, navtest, discrete path tokens: supervised 76.66 → GRPO 77.18 → Dr. GRPO 85.62. DriveFine also leaves the SD out.
2. **No tie to the logged driving.**
   - Remedy: an imitation (behaviour-cloning, BC) term next to the RL term.
   - Evidence: every published RL stage on a separate NAVSIM path generator has one: ReCogDrive, DiffusionDriveV2 (weight 0.1), DriveWLA (0.1), TrajHF (0.01), EponaV2.
3. **D's last refinement step.** It ends at noise level 0, so its SD is always the 0.01 floor, and its log-density gradient is about 100 times that of the anchor choice. D's gradient norm was 300–550, against 21–33 for A.
   - Remedy: a larger SD inside the log-probability only.
   - Evidence: DiffusionDriveV2 floors the SD at 0.1 inside log π "to avoid large-magnitude gradients"; ReCogDrive's minimum log-variance SD is 0.10.

**The candidate recipes.** Each starts from RL0 (learning rate 1e-5, no KL, 8 candidates × 32 scenes, 500 updates) and changes only what the table says:

| Recipe | Advantage | BC term |
|---|---|---|
| RL4 | reward − group mean | none |
| RL5 | (reward − group mean) / (group SD + 1e-4), as RL0 | yes |
| RL6 | reward − group mean | yes |
| RL7 | as RL0 | none |

- **SD floor (all four recipes):** in the log-probability (and KL) of every Gaussian step, the SD is max(SD, 0.1) in normalised path units. Sampling is unchanged.
  - This applies to D, B and C.
  - A has no Gaussian steps, so for A, RL7 is RL0 and is not run again.
- **BC term:**
  - It is the method's own supervised training loss, the phase-1 loss, on the logged paths of the update's 32 scenes.
  - Its weight λ is fixed per run so that, at the starting weights, its gradient norm equals the RL term's. Each norm is the mean over the first 4 batches, measured before any update and with a separate noise seed, so the first update's candidates are the same as in the other recipes. λ is logged.
- **Runs:**
  - A: RL4, RL5 and RL6.
  - D: RL4 to RL7.
  - Starts, seed, scene order and navdev scoring are the same as in R12.

**The choice:**
- R12's rule over all eight recipes, RL0 to RL7: the highest navdev single-path change from the start (the better of 250 and 500 updates), averaged over A and D. A tie goes to the earlier recipe.
- If every recipe lowers both methods' navdev single path, phase 4 does not start. The result is reported, and the next step goes to the researcher.
- Phase 4 then runs the chosen recipe afresh, as in R12. For B and C, the SD floor applies when the chosen recipe has it.

**Also measured** (analysis only, in no decision):
- For A, the 2 × 2 of advantage form × BC: RL0, RL4, RL5, RL6.
- For D, the SD floor alone (RL7 against RL0), and the same 2 × 2 with the floor on: RL7, RL4, RL5, RL6.

## Phase 5 — choice of method (Thu 26)

R5 on navdev, then C1–C4 on navtest (R4). With a clear winner, phase 6; on a tie, the researcher decides.

## Phase 6 — final system (Fri 27 – Sun 29, only with a clear winner)

- **Post-decision tuning** of the winning method, labelled as such:
  - if A, the phase-2 best;
  - if D, B or C, the same number of runs over its own main settings.
- **Full RL stage:** the phase-4 settings with 5,000 updates (160,000 scenes, about 2 passes over the 80,626).
- **Selector, cross-fitted:**
  - Split the training drives into 2 halves (by drive, seed 0) and train the chosen configuration on each half. Each half's generator makes candidates for the other half's navtrain scenes.
  - The selector is trained on these out-of-fold candidates. A second selector trained on in-fold candidates measures the caveat in R9, both on navdev.
  - The selector is adopted only if it beats the generator's own top choice on navdev.
- **Final number:** one navtest evaluation of the final system, reported with the list of every choice behind it.

**R15. Post-decision tuning and the full RL stage, specified** (committed 2026-11-20 13:25, before any phase-4 result, so the runs cannot be fitted to the winner; it fills in the two phase-6 lines above).
- **The 4 tuning runs per method.** A's phase-2 series has 4 runs beyond A1 (A0, A2, A3, A4), so every method gets 4 runs over the settings our research notes give as decisive for its family (`docs/research/heads/head_research_report.md`, `notes/continuous_diffusion_navsim.md`). All are at the method's chosen layers, seed 0, with the phase-1 recipe and navdev grid:
  - **A:** the phase-2 series as run (no new runs).
  - **B (DDIM; phase 1: clean-path target, cosine schedule):** noise target with the cosine schedule; v target with the cosine schedule; clean-path target with DDPM's linear schedule (β from 1e-4 to 0.02); noise target with the linear schedule, close to the published VLA diffusion planners: ReCogDrive and DiffAdapterVLA predict the noise with DDPM [V]; their schedule is not checked. The target matters on driving: DiffE2E, CARLA, 82.9 with the clean-path target against 20.1 with the noise target [V].
  - **C (flow matching; phase 1: start noise SD 0.1, uniform time):** start noise SD 0.3; start noise SD 1.0, the standard Gaussian used by π0 and GR00T [R]; π0's time sampling, a Beta(1.5, 1) weighted toward the noisy end [R], at SD 0.1; SD3's logit-normal(0, 1) time sampling [R], at SD 0.1.
  - **D (anchored; phase 1: 20 anchors, truncation 0.05):** 10 anchors; 40 anchors; truncation 0.02; truncation 0.1. DiffusionDrive uses 20 anchors and DiffVLA 32 [V]; DiffusionDrive trains on the first 50 of 1,000 noise steps [V].
- **The tuned configuration:** each run's choices by R10, then the configuration with the highest navdev single-path PDMS among the phase-1 configuration and its 4 runs. A tie goes to the phase-1 configuration. It is reported as post-decision tuning, never as part of the method comparison.
- **Full RL stage:** from the tuned configuration's R11 starting epoch, with phase 4's recipe (RL4 unless the researcher switches), seed 0, 5,000 updates, saved every 500. The checkpoint is chosen among update 0 and the 10 saves by navdev single-path PDMS, a tie going to the earlier one (R11's rule). The chosen checkpoint is the deployed path generator; the driver then writes its selector spec (R14).
- **Code:** the B, C and D settings above need new training flags. They are written only for the method that wins, before its runs. The rule fixes what they are now.
- **Cost** [D]: 4 training runs (about 2 h each at three stored layers) and their navdev grids; the full RL stage about 3.5 h on the GPU, plus about 35 min of navdev scoring for its 10 saves.

**R16. Both RL recipes, and the final system chosen with its selector** (committed 2026-11-20 13:51 at the researcher's direction, before any phase-4 run had started). The researcher, 13:45: "keep RL4 as registered and also run RL6 on every method with the same seeds and 1,500 updates ... so neither recipe is dropped on single-path score alone. Then take at least A and D under both recipes into phase 6, build the cross-fitted selector for each, and choose the final system by its generator-plus-selector score on navdev, with R5's single-path ranking reported but no longer deciding." It overrides R5's role and phase 6's "only with a clear winner".
- **Phase 4 runs RL4 and RL6 on every method**, with the same seeds (A and D: 0, 1, 2; B and C: 0) and the same settings. That is 1,500 updates saved every 250, with each run's checkpoint chosen by R11's rule (update 0 allowed). RL6 is R13's Dr. GRPO plus the BC term, weighted to the RL term's gradient norm at the start, with the 0.1 SD floor.
- **R5 is reported, not deciding.** Its single-path ranking after RL (navdev, the hierarchical bootstrap) is computed for each recipe and reported.
- **Phase 6 contenders:**
  - A and D, each under RL4 and under RL6: four path generators.
  - B and C join, under both recipes, if after phase 4 either is not clearly below the best of A and D under its better recipe (by point estimate). The test is navdev single path or best-of-6: the paired drive interval of the difference must reach 0 or above. They queue after A's and D's.
- **Amendment (21:42, before any phase-4 run had started): the B and C gate uses every phase-4 seed.**
  - It uses R5's hierarchical bootstrap, resampling drives and seeds; a single-seed method gets the larger of A's and D's between-seed SDs as an added normal draw.
  - It is computed on navdev single path and best-of-6, at each run's chosen checkpoint, under each method's better recipe (point estimate).
  - B or C joins if the interval of (the best of A and D) minus it includes 0 on either measure, or if it leads.
  - Reason: A1's three seeds differ by up to 1.0 point on navtest (measured 19:11), so a seed-0-only comparison could admit or exclude a method on seed luck.
- **Each contender gets:**
  - R15's post-decision tuning of its method, shared by its two recipes;
  - the full RL stage with its own recipe (5,000 updates, saved every 500, R11's checkpoint rule);
  - R14's cross-fitted selector, whose half generators use the same recipe and updates, with the in-fold control, seed 1 and the ablations.
- **The final system:** the contender with the highest navdev PDMS of its system path. The system path is the selected path where its selector is adopted (R14), otherwise its own pick. The choice is the point estimate, as in R10. Every contender's interval against it is reported, and an exact tie goes to the researcher. The choice is recorded before any phase-6 navtest score.
- **navtest:** each contender's system path is then scored once on navtest. The final system's score is the headline; the others are reported beside it.
- **Cost** [D]:
  - Phase 4 grows from 8 to 16 RL runs, about 10 more GPU hours.
  - Each phase-6 contender takes about 16 GPU hours: about 3.5 h for the full RL stage, about 4.5 h for each half generator, and about 4 h for the selectors. That is about 64 h for A and D, and about 64 h more if B and C join.
  - The researcher: "we have excess in the week".

**R18. The full RL stage continues while navdev still rises** (committed 2026-11-21 07:44, before any full RL stage or phase-4 run had started). The researcher, 2026-11-19: "if we are doing RL and we can recursively improve then we should do so even if [it breaks the] schedule"; the standing direction since: quality over schedule, iterate RL past the dates. R15's full RL stage stops at 5,000 updates even when its last save is its best, which would leave a still-rising RL stage unfinished.
- **Rounds.** The full RL stage runs in rounds of 5,000 updates, saved every 500. After each round, R11's rule chooses among update 0 and every save so far, by navdev single-path PDMS, a tie going to the earlier one.
  - If the choice is the round's last save, the stage continues from it for another round: the same recipe, settings, seed and scene order (`rl_head.py --resume`; jobs `47{m}{r}r{k}_`).
  - Otherwise, or after 4 rounds (20,000 updates), the stage ends, and the choice is the deployed path generator.
- **Equal treatment.** Every contender follows the rule on its own navdev curve. Its selector chain's half generators then run its deployed update count (R16).
- **Phase 4 is unchanged.** Its 1,500 updates are the matched comparison between methods.
- **Selection noise.** More saves make the navdev maximum more optimistic. navtest stays untouched until the final system is chosen (R16), so the headline number is not biased by it.
- **Cost** [D]: each extra round is about 3.1 h of RL for the contender plus 10 navdev path sets, and about 2 × 3.1 h more for its two half generators: about 9 GPU hours. At most 3 extra rounds per contender, about 28 h.

**R19. When RL improves no save of the tuned configuration** (committed 2026-11-24 05:16, before any navdev score of B's, C's or D's full RL stages; prompted by B's training reward under RL4, below). The standing direction: judge contenders by the final system's measure, and never let a pre-RL measure drop one.
- **Trigger.** A contender's full RL stage ends (R18) with R11 choosing update 0: no save beats the start on navdev's single path. It can only happen where R15's tuned configuration is not the method's phase-1 configuration.
- **Then** the method's phase-1 configuration gets the same full RL stage: the same recipe, R18's rounds, from its own R11 starting epoch (phase 4's), as jobs `47{m}{r}_rlfull{r}-<phase-1 run>`.
- **The contender's deployed path generator** is the higher of the two R11 choices by navdev single path; a tie stays with the tuned configuration. Its decisive chain (R14) runs on that one. Both stages are reported.
- **Equal treatment.** It applies to every contender. A4 and A6 chose RL saves, so it cannot change them.
- **Why.** R15 picks the tuned configuration by navdev single path before RL, but R16 judges the system after RL. Without R19, a configuration that RL cannot improve would stand in for its method because of a pre-RL difference. B's tuned configuration (noise target, linear schedule) won R15 by 0.37 points (81.77 against 81.40). Under RL4 its training reward fell from 0.843 (updates 1-100) to 0.502 (updates 1,001-1,073); best of 8 fell from 0.941 to 0.638 and NC from 0.981 to 0.717. B's phase-1 configuration, under the same recipe in phase 4, rose from 0.897 to 0.926. B's navdev scores, which decide, were not made when this was written.
- **Cost** [D]: about 3.4 h of GPU per triggered stage at B's measured 2.4 s per update (one round; more under R18). The chain still runs once per contender.

**R20. Seeds 1 and 2 of the final system and of the navtest leader** (committed 2026-11-27 23:01, before any of its runs; reporting only). It was proposed in `docs/archive/STATUS.md` at 22:49 on Nov 27 and runs unless the researcher stops it. It is post hoc: C6's navtest lead prompted it, so it is not one of R4's confirmatory tests.
- **Why.** R16 chose A4 on navdev (88.09 against C6's 87.43), and A4 is the headline: 88.83 on navtest. C6 scores 89.50 there, 0.67 higher (+0.08 to +1.25). Each is one seed of its pipeline, and that interval resamples drives only. In phase 4, A's three RL4 seeds spread over 1.78 points on navtest (87.27 to 89.05), and its three RL6 seeds over 0.68 (88.24 to 88.92).
- **Runs.** For each of A4 and C6, seeds 1 and 2 of the whole pipeline, as phase 4 seeded its runs:
  - the tuned configuration (R15) trained with seed s. A3's two seeds are R17's runs (`z_431`, `z_432`, with the same flags). C's `c-r152-l12-18-24` gets two new training runs (jobs `z_44c{s}_`);
  - the full RL stage from seed 0's R11 starting epoch (A3: epoch 5; `c-r152`: epoch 10), with the contender's recipe and RL seed s. The RL seed sets the sampling noise; the scene order stays seed 0's. R18's rounds apply (jobs `z_47{m}{r}s{s}_`);
  - R11's checkpoint rule on navdev single path, with update 0 allowed. R19 does not apply, because nothing is deployed;
  - no selector. Neither contender adopted its selector (R14), so its system path is its own pick.
- **Measures, reported only:**
  - each seed's navdev and navtest single path at its chosen checkpoint. navtest is scored once per seed, after its navdev choice;
  - C6 − A4 over three seeds each, on navtest and on navdev, by R5's hierarchical bootstrap (drives and seeds resampled, 10,000 draws, seed 0);
  - each contender's between-seed SD after the full RL stage.
- **What it changes.** No choice: the final system (A4, seed 0) and its headline stand. The report gives the three-seed means beside the headline. The method answer then reads:
  - C6 leads A4 beyond seed noise if the navtest interval of C6 − A4 excludes 0;
  - otherwise the two are within seed noise.
- **Order and cost** [D]: its jobs queue after every other job.
  - Two training runs of about 2 h 12 min each (`c-r152`'s time).
  - Four RL stages of about 2 h 25 min each; the seed-0 stages took 2 h 22 min to 2 h 27 min.
  - That is about 14 GPU hours, more if a stage needs R18's second round.
- **Amended 2026-11-28 02:20 (scheduling only, before any R20 result).** R20's jobs now run ahead of phase 2's three remaining follow-up runs (A3 without soft labels, and the 0.05 m and 0.25 m bins). Those wait in the desktop's `~/queue/parked` under their own names until nothing else waits, and then return to the queue by themselves. Reason: R20 bears on the method answer in Monday's report, and those runs feed no choice. No rule, run or measure changes.

**R21. The RL screen on flow matching** (committed 2026-11-30 00:29, before any of its runs; the salvage plan's track 2, approved by the researcher at 00:01 Nov 30). Code: `pilot_sft/heads/rl_screen.py`; the new `rl_head.py` options are off by default.
- **Why.** RL settings had 2% of the study's GPU time (5.1 of 232.7 h), all on A and D on Nov 20, and C6 runs the RL6 settings fixed then. C6 seed 2 kept improving through 15,000 updates: training reward 0.889 → 0.930, EP 0.854 → 0.905, DAC 0.957 → 0.982 (means over updates 1–2,500 and 12,501–15,000). Two measured limits:
  - groups of 8 equal rewards give no gradient, and their share rose from 27% to 38.5% over those updates. In the deployed C6's 7 candidates per RL scene (R14's in-fold set), 34.3% of the 80,626 scenes are all 1.0 and 0.4% all 0;
  - the PDM scorer takes 84–86% of each update (1.35–1.68 s of about 1.6–2.0 s).
- **Start.** C6 seed 0's save at 5,000 updates (`c-r152-l12-18-24-rlfull6` rl_5000), the end of its first R18 round. Each run starts a fresh optimizer (50 warm-up updates), with RL seed 0 and the same scene-order rule, and runs 2,500 updates (about one pass over the RL scenes), saved every 500.
- **Factors** (−1 is RL6 as C6 ran it):
  - learning rate, 1e-5 or 3e-5: the rise at 1e-5 is slow;
  - BC weight, 11.74 (seed 0's measured weight, R13) or a quarter of it: the BC term holds paths near the logged ones, and progress (EP) is the largest loss outside the zero-score scenes;
  - C's SDE noise a, 0.7 (Flow-GRPO's default) or 1.0: more spread within a group gives more groups a gradient;
  - RL scenes, all 80,626 or the 65.7% where the deployed C6's 7 candidates do not all score 1 (an offline form of DAPO's dynamic sampling).
- **Design.** 2^(4−1), with scenes = lr × BC × a (resolution IV: no main effect is aliased with a two-factor interaction). Runs `c-r152-l12-18-24-rlfull6-scr1` to `-scr8` (jobs `501scr<n>_`); run 1 is the plain continuation.
- **Response.** navdev single path (2 steps) of each run's weight average over its saves 1,500–2,500.
- **Adoption.** A factor's change is adopted if its main effect (4 runs against 4) is at least +0.5 points and larger in size than each of the three two-factor contrasts, which measure the noise. Drive intervals are reported with every effect.
- **Then.** If any change is adopted, the adopted settings continue each C6 seed from its latest save for 5,000 updates: seed 0 from 15,000, seed 1 from 5,000 and seed 2 from 15,000 (jobs `502conf<s>_`). Their weight averages join R22's candidates.
- **Stop rule.** If nothing is adopted, no confirmation runs. Seed 1's plain continuation runs instead (parked until then), and R22 picks among the plain runs.
- **Cost** [D]: 20,000 updates at the measured 1.64 s per update, about 9.1 GPU hours, plus about 2 minutes of navdev predictions per run. The confirmation is 15,000 updates, about 6.8 hours. The screen queues after seed 0's running continuation (to about 05:00 Nov 30).
- **Amended 2026-11-30 05:01, before any R21 result** (screen run 1 started at 04:39 and has no save yet).
  - Seed 1's confirmation runs 10,000 updates instead of 5,000, so that, like seeds 0 and 2, it ends past 15,000 updates in all: from 5,000 to 15,000.
  - Reason: seed 0's plain continuation (05:00) replicated seed 2's gain from long RL. Weights averaged over the last 2,000 updates scored 88.15 at 15,000 updates, against 86.89 at 5,000 (+1.26 navdev). Seed 2's mean of five saves rose from 86.85 to 88.00 over the same span.
  - Otherwise the ensemble's seed-1 member would lag the others by RL length alone. The cost rises by about 2.3 GPU hours, to about 9.1 hours for the confirmation.
- **Amended 2026-11-30 08:35, before the adoption is read.** Runs 1-3 of 8 have navdev scores; the adoption is read only after run 8. The researcher suggested this at 08:32: "what if you used the seed of flow matching that scored 90+ to start your search".
  - **Order:** the confirmation runs seed 2 first, then seed 0, then seed 1 (jobs `502conf1s2_`, `502conf2s0_`, `502conf3s1_`).
  - **Starts:** each seed starts from its weight average, not its last save: seeds 2 and 0 from saves 13,000-15,000 (R22's candidates, navdev 88.58 and 88.15), seed 1 from saves 3,000-5,000 (86.82).
  - **Navdev alone justifies seed 2:** it leads every navdev measure, with a best save of 88.89 and an average of 88.58. So the choice does not rest on its navtest score (90.43 at rl_13500, R20).
  - **Settings per seed:** each seed keeps its own measured BC weight (R13), times a quarter if that change is adopted, and its own RL seed. The informative-scene list is the one from seed 0's candidates (the only seed with in-fold candidates).
  - **The screen keeps its start** (seed 0's rl_5000): three of its runs have finished, and its effects need a common start.
  - Code: `rl_screen.py confirm`.
- **Result (2026-11-30 13:47; the desktop's watcher applied the rule, `heads/rl_screen/r21_screen.json`): nothing adopted.**
  - Run 8 collapsed: it had all four changes at once. Its saves scored 86.20, 83.78, 82.05, 79.50 and 85.27, and its average 84.11.
  - The run averages (navdev, saves 1,500-2,500), runs 1-8: 86.79, 87.69, 87.88, 86.99, 87.38, 87.11, 86.98, 84.11.
  - Main effects: learning rate −0.78 (−1.68 to +0.54), BC −0.75 (−2.37 to +0.07), SDE a −0.94 (−1.61 to −0.37), scenes −0.20 (−1.06 to +1.43).
  - The two-factor contrasts, which measure the noise, are −1.10, −0.79 and −0.95.
  - By the stop rule, seed 1's plain continuation was queued at 13:47.

**R23. The informative scenes alone** (committed 2026-11-30 13:50, before any of its runs). It is post hoc: R21's runs prompted it.
- **Why.** Each of R21's runs that paired the informative scenes with one other change beat the plain run: runs 2, 3 and 5, by +0.90, +1.09 and +0.59. The four all-scene runs stayed within 0.32 of it, and the one run with all four changes collapsed.
  - R21's design never ran the informative scenes alone, so this reading is post hoc. R23 tests it directly.
  - The mechanism was measured: groups of equal rewards fell from 34.7% (run 1) to 8.5–14.6% in those runs.
- **Runs.** Each C6 seed continues from its weight average over saves 13,000-15,000 for 5,000 updates (jobs `503scn<k>s<s>_`, runs `<seed run>-scn`), seed 2 first. Seed 1 runs after its plain continuation.
  - Settings: RL6 as each seed ran it (learning rate 1e-5, its own BC weight, a 0.7), with the 27,629 all-perfect scenes of seed 0's list skipped. Each uses its own RL seed and saves every 500 updates.
- **Measure (reported):** each run's weight average over its last 5 saves against the seed's plain average over 13,000-15,000, paired on navdev scenes with drive intervals, and the mean over the three seeds.
- **Its runs join R22's candidates** (R22 amended below).
- **Cost** [D]: 15,000 updates, about 6.8 GPU hours plus navdev predictions. With seed 1's continuation first, it ends about 01:30 on Dec 1.
- Code: `rl_screen.py followup`.

**R22. The final pick** (committed 2026-11-30 00:29). It is fixed before any R21 run and before any navdev score of seeds 0 and 1 beyond 5,000 updates. Track 1's navdev scores were already known: C6 seed 2's weight averages 88.55 (saves 9,000–15,000) and 88.58 (13,000–15,000), seeds 0 and 1 86.89 and 86.82 (3,000–5,000), and its seed ensemble.
- **Candidates:**
  - each C6 RL run's weight average over its last 5 saves (the last 2,000 updates), for every run trained to its end by the cut-off: seeds 0 and 1 (plain RL6 continuations to 15,000 updates; seed 1 only if its continuation runs), seed 2 (`avg_13000_15000`), and R21's confirmation runs;
  - one path ensemble: the per-scene mean of the waypoints of the three seeds' candidates with the most RL updates.
  - Not candidates: single saves (spikes), R21's screen runs (they decide only), and any method other than C.
- **Pick.** The highest navdev single path (2 steps). A tie within 0.10 goes to a single model over the ensemble, then to fewer RL updates.
- **Then navtest once,** with the official scorer on all 12,146 scenes: the headline. No other candidate is scored on navtest before it. Any later navtest score of another candidate is labelled post hoc.
- **Disclosure.** The method (C6) and the long RL were chosen after R20's navtest results. There, seed 2's save at 13,500 updates scored 90.43. A seed-2 pick is therefore not independent of a navtest score already seen, and the report says so.
- **Cut-off.** When the last run R21 calls for has its navdev scores, and at the latest 12:00 on Dec 2.
- **Amended 2026-11-30 13:50, with R23.** This comes before any R23 run and before seed 1's 15,000-update candidate exists; seeds 0 and 2 each have one candidate so far.
  - R23's runs are candidates.
  - The ensemble takes each seed's candidate with the highest navdev, a tie going to fewer RL updates, instead of the one with the most RL updates. A worse follow-up cannot then displace a better plain member.
  - The cut-off is when R23's last run has its navdev scores (about 01:30 Dec 1), and still at the latest 12:00 on Dec 2.
- **Result (2026-12-01 01:35):** the pick is the ensemble (navdev 89.08), and it scored 90.89 (89.93 to 91.99) on navtest, once. Record: `docs/navsim_eval/results/heads_r22_final_pick_2026-12-01.json`.

**R24. RL on more scenes** (committed 2026-12-01 12:40, before any of its runs; the researcher at about 12:10: "continue pushing the RL. See if we can't get it as high as possible"). It is post hoc: R22's result and the diagnostic below prompted it.
- **Why.** The diagnostic used C6 seed 2's deterministic 2-step paths on 4,000 of its own 80,626 RL scenes, scored with the navtrain cache (`exp/heads/diag_train_1201`).
  - PDMS on the training scenes: 88.51 before RL, 94.39 at 2,500 updates, 95.48 at 7,500, 95.68 at 15,000, and 95.91 for the average of saves 13,000-15,000. 0.60% of those scenes score 0.
  - navdev over the same saves: 87.09 at 2,500 and 87.73 at 7,500. Means of five saves: 88.09 at 9,000-11,000 and 88.00 at 13,000-15,000. The weight average scores 88.58.
  - So RL has nearly solved its training scenes, about 7 points above navdev, after 5.95 passes over them. More passes over the same scenes added nothing (R23: −0.17, +0.09, −0.02).
  - The path generator's stored features cover all 236,133 v1-hard training scenes, but only navtrain's 80,626 had a metric cache.
- **Data:** NAVSIM v1.1 metric caches for the v1-hard training scenes outside navtrain.
  - Built from `navsim_eval/rl_split.py`, in two parts of whole logs, by `scripts/anvil/helpers/rl_extra_cache.sbatch` on Anvil's CPU account, then copied to the desktop. Scenes NAVSIM cannot build (no route, under 5 s of future) are left out.
  - Leakage: R6's audit holds, since v1-hard holds no warm-up scene and no navdev or navtest drive. `rl_split.py` checks the navdev drives again.
  - The training data is unchanged: v1-hard already trained H1 and every path generator. Nothing is extracted or labelled anew.
- **Runs.** Each C6 seed continues from its R22 member's weights:
  - seed 2 from `c-r152-l12-18-24-s2-rlfull6` avg_13000_15000;
  - seed 0 from `c-r152-l12-18-24-rlfull6-scn` avg_3000_5000;
  - seed 1 from `c-r152-l12-18-24-s1-rlfull6` avg_13000_15000.
  - Each runs 10,000 updates over all RL scenes (navtrain's and the new ones; about 1.4 passes), seed 2 first, with RL6 as the seed ran it: learning rate 1e-5, its own BC weight, a 0.7, 8 candidates × 32 scenes, a fresh optimizer with 50 warm-up updates, saves every 500 and its own RL seed. Run names: `<member run>-xs`.
- **Measure.** Each run's weight average over its last 5 saves (8,000-10,000), navdev single path at 2 steps, paired against its R22 member with drive intervals. Then the 3-seed path ensemble against R22's pick (89.08).
- **Stop rule.** If seed 2's average is less than +0.3 above its member (88.58), seeds 0 and 1 do not run, and R24 ends.
- **Cost** [D]: 10,000 updates at the measured 1.65 s are about 4.6 GPU hours per seed, 13.8 for all three. The cache build is CPU only; navtrain's took 1 h 16 min on one 128-CPU node.
- **Result (2026-12-01 20:26): seed 2 does not gain, so seeds 0 and 1 do not run, and R24 ends.**
  - **Data:** NAVSIM cached 141,766 of the 155,507 new scenes (part a 71,721, part b 70,045), so the RL used 222,392 scenes. Run `c-r152-l12-18-24-s2-rlfull6-xs`, 15:26-19:57: 0 scorer errors, and the training reward rose from 0.886 to 0.905.
  - **navdev:** its average of saves 8,000-10,000 scores **88.00**, against 88.58 for its member. That is −0.58 (−1.39 to +0.61). Scenes at 0 rose from 5.52% to 6.33%.
  - **Its saves:** 88.91, 86.00, 88.98, 87.00, 87.47, 87.62, 87.77, 86.23, 87.43, 86.84, 86.32, 87.73, 88.27, 88.01, 87.75, 87.35, 87.95, 87.78, 86.75, 86.64.
  - **Reported only:** the 3-seed ensemble with this run in place of seed 2's member scores 89.19, against R22's pick at 89.08.
- **R25's outcome (20:26):** seed 2's best candidate is still its plain average (88.58), so the pick is R22's ensemble again, and no new navtest score is taken.

**R26. The ensemble of every C6 candidate** (committed 2026-12-01 20:38 in 1d4a10d, before its navdev score). It is post hoc: R24's reported ensemble prompted it, which scored 89.19 with the weaker R24 run in place of seed 2's member, against 89.08.
- **Members:** every C6 RL run trained to its end, each its weight average over its last 5 saves (7 in all):
  - seed 0: plain 13,000-15,000 and R23 3,000-5,000;
  - seed 1: plain 13,000-15,000 and R23 3,000-5,000;
  - seed 2: plain 13,000-15,000, R23 3,000-5,000 and R24 8,000-10,000.
  - Nothing else selects them.
- **Weights:** each seed's members are averaged first (the per-scene mean of their waypoints), then the three seeds' means, so each seed weighs the same.
- **Pick:** R26's ensemble replaces R25's pick (R22's ensemble, navdev 89.08) only if its navdev single path is higher by more than 0.10.
- **Then navtest once,** only if it wins. The report lists every final pick in order, R22's 90.89 first.
- **Result:**
  - **navdev (20:57):** 89.32, against R22's pick at 89.08: +0.24 (−0.34 to +1.02). It wins.
  - **navtest (21:20, once):** **91.03** (90.11 to 92.08), with 3.68% of scenes at 0. That is +0.13 (+0.01 to +0.25) over R22's pick and +5.42 (+4.57 to +6.26) over H1, paired by scene with drive intervals.
  - R26's ensemble is the current final pick. Its record is `docs/navsim_eval/results/heads_r26_final_pick_2026-12-01.json`.

**R27. RL on more scenes, with navtest's own scene filter** (committed 2026-12-01 20:38 in 1d4a10d, before the filter's result). It is post hoc: R24's result prompted it.
- **Why.** navtest keeps a scene only if constant velocity scores PDMS ≤ 0.8 (not near-trivial) and the human path ≥ 0.8 (not a noisy label). navdev uses the same filter (`navsim_eval/navdev_split.py`), and it kept 743 of 1,990 dev-v2 scenes. R24's new scenes were never filtered this way, so noisy ones (the logged path scores under 0.8) reward the wrong behaviour, and the BC term pulls toward a path the scorer fails.
- **Filter run** (`exp/heads/rl_more/filter_scores.jsonl`, CPU only): the PDMS of the logged path and of a constant-velocity path (current speed, straight ahead) on every new RL scene and on 10,000 navtrain scenes for reference.
- **Run, only if at least 10% of the new scenes fail the filter:** R24's seed 2 run again, from the same member and with the same settings, on navtrain's scenes plus the new scenes that pass the filter. The run is named `c-r152-l12-18-24-s2-rlfull6-xf`.
- **Measure and stop rule:** as R24. Seeds 0 and 1 run only if seed 2's average gains at least +0.3 over its member (88.58). Its runs join R25's candidates, with R25's pick rule.
- **Filter result (21:16, `exp/heads/rl_more/filter_summary.json`): R27 runs.**
  - Of the 141,766 new scenes, 20.94% have a logged path under 0.8, and in 71.00% constant velocity scores over 0.8. Only 14.70% pass both, and 85.3% fail.
  - Of 10,000 navtrain scenes, 94.38% pass (4.61% and 1.04%). So navtrain was filtered this way, and R24's new scenes were not.
  - The R27 scenes are 101,466: navtrain's 80,626 and the 20,840 new scenes that pass. Seed 2 was queued at 21:27 (job 505xf2).
- **Result, seed 2 (2026-12-02 02:13): it gains, so seeds 0 and 1 run** (queued 02:24 as 505xf0 and 505xf1, after R29). They show whether the recipe holds across seeds; they do not change R28's pick.
  - Run `c-r152-l12-18-24-s2-rlfull6-xf`, 21:28-01:58, with 0 scorer errors. Its training reward rose from 0.927 to 0.937.
  - **navdev:** its average of saves 8,000-10,000 scores **89.06** against its member's 88.58: **+0.47 (+0.03 to +1.33)**. Collision scenes fell from 2.15% to 1.88%, and scenes at 0 from 5.52% to 5.38%.
  - **Its saves:** 87.84, 89.44, 88.18, 87.58, 88.66, 88.44, 88.48, 87.35, 88.58, 86.98, 87.85, 88.43, 87.48, 89.46, 88.13, 89.81, 87.78, 87.99, 87.69, 87.68.
  - Unfiltered (R24), the new scenes cost −0.58. Filtered by navtest's own rule, they gain +0.47.
  - **Reported only** (R28 decides now): R26's members plus this run score 89.47 as an ensemble, against 89.32.
- **Result, seed 0 (2026-12-02 12:15; consistency, no choice depends on it):** run `c-r152-l12-18-24-rlfull6-scn-xf` (505xf0, 10,000 updates, 0 scorer errors). navdev: its average of saves 8,000-10,000 scores **88.58** against its R22 member's 88.23 (`avg_3000_5000`): **+0.34 (−0.55 to +1.23)**; collision scenes 2.29% against 2.56%. The same direction as seed 2 (+0.47; collisions 2.15% → 1.88%). Seed 1 (505xf1) is parked until after `docs/archive/RL_PLAN.md` step B.
- **Amended 21:28 (6cd8c65), before any R27 result:** R26 is now the final pick, so R27's run averages join R26's member list. That ensemble (each seed's members averaged first) replaces R26's pick only if its navdev beats 89.32 by more than 0.10. Then navtest is scored once.

**R28. The final pick is one model** (committed 2026-12-02 00:35 in fd33d4f, before R27's result and before any R29 run). The researcher, about 00:30 Dec 2:
> "the goal is a single consistent best model ... I personally care most about the collision score compared to any other score"
> "I don't mind how you score during the work or if you batch train and test. But the most usable product from this stage will be a single best model"
- **The product is one set of weights.** Ensembles of separately trained models (R22, R26) stay as references and working tools; they are not the product.
- **Candidates:**
  - every C6 RL run trained to its end, as its weight average over its last 5 saves: the plain runs at 15,000 updates and the runs of R23 (`-scn`), R24 (`-xs`), R27 (`-xf`) and R29 (`-nc`);
  - the seed-2 soup: the uniform weight average of seed 2's plain average (saves 13,000-15,000) and of every finished seed-2 run that starts from it. All of these descend from that one save, so the soup is one model.
- **Measure:** navdev single path at 2 steps, both the PDMS and the share of scenes with an at-fault collision.
- **Pick:** the highest PDMS. Every candidate within 0.20 of it ties, and among those the fewest collision scenes wins, then fewer RL updates.
- **Then navtest once** for the pick. The report gives its collision rate first, then PDMS. R26's and R22's ensembles, A4 and H1 are the references.
- **Cut-off:** when R29's seed-2 run has its navdev scores (about 07:00 Dec 2). If R27's stop rule calls for seeds 0 and 1, they run after that to show whether the recipe holds across seeds; they do not change this pick.
- **This rule decides**, in place of R27's amended ensemble pick (21:28). R26's ensemble stays the best reported ensemble.
- **Disclosure:** as R22's and R26's. Code: `pilot_sft/heads/single_pick.py` (status, soup, pick, navtest).
- **Result (2026-12-02, picked 07:07-07:11 on navdev, navtest once at 07:11): the seed-2 soup.** It is the uniform weight average of seed 2's plain, R23, R24, R27 and R29 averages, one model. Record: `docs/navsim_eval/results/heads_r28_single_pick_2026-12-02.json`.
  - **navdev:** 89.46 with 1.88% collision scenes, the highest PDMS and the lowest collision share (tied with R27 at 1.88%). Next were R30's student (89.27, 2.29%) and R27 (89.06, 1.88%).
  - **navtest, collisions first:** **1.79%** collision scenes. That is level with R26's ensemble (−0.07 pp, −0.25 to +0.09), A4 (+0.02, −0.23 to +0.28) and H1 (+0.13, −0.24 to +0.49). Collisions have stayed at 1.7-1.9% through every step since H1.
  - **navtest PDMS: 90.94** (90.00 to 92.02), with 3.71% of scenes at 0. That is level with R26's 7-model ensemble (−0.08, −0.30 to +0.13), +2.11 (+1.35 to +2.82) over A4 and +5.34 (+4.50 to +6.19) over H1.

**R30. One model trained to copy R26's ensemble (distillation)** (committed 2026-12-02 00:44 in f116d2e, before any of its runs). The researcher agreed at about 00:40: "compressing the 7-model ensemble into one model" fits the single-model product.
- **Why.** R26's 7-model ensemble beats the best single model by about 0.7 on navdev (89.32 against 88.58). Distillation can carry much of that into one set of weights.
- **Teacher:** R26's members' deterministic 2-step paths on all 236,133 stored training rows, averaged as in R26 (each seed's members first, then the seeds). They are computed in one pass over the features (`pilot_sft/heads/distill.py teacher`).
- **Student:** seed 2's R22 member, trained on the teacher's paths with its own supervised loss (`train_head.py --init --targets`):
  - 4 epochs, batch 256, lr 2e-5 (200 warm-up steps, then cosine to 0), weight decay 0.01, seed 0;
  - no RL after it in this rule;
  - run `c-r152-l12-18-24-s2-distill`, job 504a, after R27's seed 2 and before R29.
- **Candidate:** its last epoch (epoch 4). That is the end of the schedule, so no epoch is chosen.
- **Measure (reported):** navdev PDMS and collision share, against its start (88.58) and R26's ensemble (89.32).
- **R28 amended with it** (before any R28 result): R30's student is an R28 candidate. The cut-off stays R29's navdev scores, and R30 runs before R29.
- **Result (2026-12-02 02:43): one model keeps the ensemble's PDMS, but not R27's lower collision rate.**
  - The teacher's paths cover all 236,133 rows. They end 2.46 m from the logged paths on average.
  - The student trained 01:58-02:36, about 7 minutes per epoch. Its dev ADE against the logged paths went 1.85, 1.74, 1.73 and 1.73 m over the 4 epochs.
  - **navdev:** epoch 4 scores **89.27**, with 2.29% collision scenes and 5.38% scenes at 0.
    - Against its start (88.58, 2.15% collisions): +0.68 (−0.01 to +1.99).
    - Against R27 seed 2 (89.06, 1.88%): +0.21 (−0.75 to +1.55).
    - Against the teacher, R26's ensemble (89.32, 2.29%): −0.06 (−0.59 to +0.83).

**R29. A collision penalty in the RL reward** (committed with R28, before any of its runs).
- **Why.** Collisions are the researcher's first concern. PDMS scores a collision 0, the same as leaving the road, so within a group RL does not rank a collision below the other failures.
- **Run:** R27's seed-2 run with one change. Each candidate's reward is PDMS − 0.5 × (1 − the no-at-fault-collision sub-score), so a collision scores −0.5.
  - Everything else matches R27: the start (seed 2's member), the scenes (R27's 101,466), the settings and the length (10,000 updates).
  - Run `c-r152-l12-18-24-s2-rlfull6-nc`, job 504nc2. It runs right after R27's seed 2 and before any R27 seeds 0 and 1. Option: `rl_head.py --nc-penalty`.
- **Measure:** its average of saves 8,000-10,000 against R27's, paired on navdev: the collision-scene share and PDMS, with drive intervals.
- It is an R28 candidate.
- **Result (2026-12-02 07:07, navdev): the penalty does not lower collisions.** The average of saves 8,000-10,000 scores 88.86, with 2.02% collision scenes. Against R27 (89.06, 1.88%), that is −0.19 PDMS (−0.60 to +0.28) and +0.13 pp collision scenes (0.00 to +0.45). In training, its no-collision sub-score matched R27's (0.991-0.992).

**R25. The final pick after R24** (committed with R24, before any of its runs). R22's rule, with R24's runs added.
- **Candidates:** R22's candidates and each R24 run's weight average over its last 5 saves.
- **Ensemble:** each seed's highest-navdev candidate, a tie going to fewer RL updates.
- **Pick:** the highest navdev single path, a tie within 0.10 going to a single model, then to fewer RL updates.
- **Then navtest once,** only if the pick differs from R22's. The report shows both final picks in order, and R22's 90.89 stays the first score. Any other navtest score is labelled post hoc.
- **Cut-off:** when the last R24 run has its navdev scores, or when R24 stops.
- **Disclosure:** R22's disclosure holds, and R24 was designed after R22's navtest score was known.

**R14. The selector's design** (committed 2026-11-20 11:38, before any selector result and before its code runs on real data). Evidence: `docs/research/heads/notes/selector_design.md`, a review of about 25 published NAVSIM selectors.
- **The score it predicts, checked on our files:** NAVSIM v1.1's PDMS is NC × DAC × (5·TTC + 5·EP + 2·C)/12.
  - On one of our navtest score files (12,146 scenes), this formula equals the official score exactly.
  - Driving-direction compliance has weight 0: 392 scenes have it below 1, with no effect on the score.
  - EP is 0 wherever NC × DAC is 0 [V, ours].
- **Inputs:**
  - the stored features of the layers the chosen path generator reads, each projected to width 256 with a layer embedding, read by cross-attention;
  - the ego state (the path generator's 19 numbers) through AdaLN;
  - each candidate's decoded path only, never the path generator's hidden states. DrivoR: a separate scorer with stop-gradient 90.0, against a shared branch 84.7 (navval) [V].
- **Network:** the path generator's block design, 4 blocks of width 256, about 5M parameters [D]. Published selectors add 6–8M [V].
  - One token per candidate: the 8 (x, y) waypoints normalised with the generator's statistics, plus the heading, speed and acceleration derived per step, through Fourier features and a 2-layer MLP.
  - No attention across candidates, so a candidate's score does not depend on which others are present. DrNMT's set-level reranker equals its per-hypothesis one [V].
  - Training: AdamW, learning rate 1e-4, weight decay 0.01, dropout 0.1, up to 20 epochs. The epoch with the best selected-path PDMS on the held-out training drives (below) is kept.
- **Targets and loss:**
  - One output per sub-score: NC, DAC, TTC, EP, C. Each candidate is scored alone with its scene's PDM-Closed reference, as `pdm_server.py` does: EP is relative to that reference, so scoring candidates together would change it.
  - BCE with soft targets: NC's ½ for a static object stays ½. The EP term is left out where NC × DAC = 0.
  - The selection score is the v1.1 formula over the predicted sub-scores, with the official weights.
  - Evidence: the two published ablations favour predicting sub-scores over predicting the PDMS directly: Hydra-MDP 83.0 against 80.2, and DrivoR 90.0 against 88.2 (navval) [V].
- **Candidates:** exactly the deployed sampler's. The own pick (temperature 0) plus 6 samples at the method's chosen sampling setting: 7 per scene. The own pick carries no flag.
- **Own-pick margin δ:** take the candidate with the highest predicted score, but keep the own pick unless that candidate is predicted to be more than δ higher. δ ≥ 0 is chosen on the held-out training drives.
- **Cross-fitting** (as approved above, now specified):
  - **Halves:** `drive_map.drive_halves` over all 236,133 training scenes, seed 0.
  - **Each half's generator:** the chosen configuration with its chosen settings (`train_head.py --drive-half`), then the same RL recipe and number of updates as the deployed generator, on that half's RL scenes only. The deployed generator is RL-trained, and RL changes the candidates: A's end points went from 6.4 m apart to 0.8 m under RL4.
  - **Candidates:** each half's generator makes the 7 candidates for the other half's RL scenes (`predict_head.py --only-tokens`), and `score_candidates.py` scores them.
  - **Held-out training drives:** 10 of the 101 RL drives (seed 0) stay out of the selector's training. They choose the epoch, δ and the ablations below. No selector setting uses navdev.
- **In-fold control (R9):** a second selector, trained the same way on the deployed generator's own candidates for the RL scenes.
- **Adoption, on navdev:**
  - The measure is the paired single-path difference, selected path minus own pick, with its drive interval.
  - The selector is adopted if the point estimate is above 0 (R10's convention: choices take the point estimate). A gain is claimed only if the interval excludes 0.
  - Then comes one navtest evaluation.
  - The base selector trains with 2 seeds: seed 0 is the one adopted, and seed 1 gives the spread.
- **Measured:**
  - best-of-7, a random pick and the mean candidate;
  - the share of the best-of-7 gap the selector closes;
  - the sub-score changes;
  - the switch rate, with wins, losses and ties;
  - picks that fail NC or DAC;
  - exact and tie-aware top-1 accuracy;
  - calibration per sub-score;
  - the gain by bins of candidate spread;
  - in-fold against cross-fitted, on navdev;
  - the half generators against the deployed one, on navdev.
- **Ablations,** one run each, judged on the held-out training drives:
  - a direct PDMS target;
  - an added listwise term (weight 0.25);
  - an imitation term;
  - 4 boundary paths per training scene: perturbations of the logged path across the DAC and NC boundaries. In Versatile Samples (arXiv 2609.01799, WACV 2027) these add +0.2 PDMS on v1 over the plain scorer [V].
- **If a runner-up's selector is also built** (the question in `docs/archive/STATUS.md`), it uses this same design.
- **Implementation** (fixed 2026-11-20 13:06 with the code, `pilot_sft/heads/selector.py`, `train_selector.py`, `apply_selector.py`, before any run on real data):
  - **Size, measured:** 7.2M parameters with three stored layers: 5.8M in the 4 blocks, 0.9M for the stored-layer inputs, 0.2M for the candidate token. The estimate above (about 5M) left out the AdaLN modulation, 0.4M per block. The design is unchanged.
  - **Candidate token:** per step, the normalised x and y, the heading of the step (0 below 0.1 m), the speed, and the acceleration (from the ego speed at the first step). Each goes through 8-frequency Fourier features, then the 2-layer MLP.
  - **Training:** 128 scenes per step; 1,000 warm-up steps, then a cosine decay, as for the path generators; dropout 0.1 on the candidate token and on each block's update; gradient clip 1.0.
  - **Margins tried:** δ in {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1}. The (epoch, δ) with the highest mean true PDMS of the selected paths on the held-out training drives is kept. A tie goes to the earlier epoch, then the larger δ.
  - **Unscorable candidates** (NAVSIM error) are left out of the loss and count as PDMS 0 when picked.
  - **Ablation definitions:**
    - direct target: BCE on the PDMS;
    - listwise: KL between softmaxes over the scene's candidates of the min-max-normalised true and predicted PDMS at temperature 0.5, weight 0.25;
    - imitation: a sixth output trained by soft cross-entropy towards softmax(−ADE to the logged path / 1 m) over the scene's candidates, entering selection as predicted PDMS × q^0.1 (WoTE's weight).
    - boundary paths (`boundary_paths.py`, fixed 13:13, before any run on real data): 16 perturbations of each RL scene's logged path. Twelve are lateral, an offset along each waypoint's left normal that grows linearly to d at 4 s, d in {±0.5, ±1, ±1.5, ±2, ±3, ±4} m. Four are longitudinal, each waypoint moved to 0.6, 0.8, 1.2 or 1.4 times its distance along the path. All are scored by the PDM scoring service. On each lateral side and each longitudinal direction, the scorer finds the first perturbation that fails NC or DAC. Per scene, 4 are kept: the last passing and the first failing perturbation on the lateral side that fails first, and the same pair in the longitudinal direction that fails first. Without a failure, the outermost are kept. They are training-only candidates (`train_selector.py --extra-candidates`); selection never sees them. Cost [D]: 80,626 × 16 = 1.29M scored paths, about 1.8 h of desktop CPU at 200 paths/s.
- **Cost** [D]:
  - Each candidate set is about 80,626 × 7 = 564k paths, about 50 min at the 190–210 paths/s measured in our RL runs.
  - The two half generators add about 2 × 4 h of GPU time: about 1 h of training on half the data, and about 3 h for 5,000 RL updates (the recipe runs took 17–20 min per 500).
- **Rehearsal of the chain** (added 2026-11-21 05:55, before any selector chain had run):
  - **What:** one run of the chain on A's phase-1 configuration (seed 0) without RL, deployed at its R11 starting epoch, with two of the variants above: the cross-fitted seed-0 selector and the boundary ablation (`pilot_sft/heads/rehearsal_spec.py`).
  - **Why:** in queue order, the first contender's chain would run only after phases 2–4 and the R15 tuning runs, about two days from now. The rehearsal checks every job of the chain on real data at full scale: both half generators, out-of-fold candidates for every RL scene, their PDM scores, the shared boundary set, selector training and navdev evaluation. The CPU smoke test (Nov 20) checked only 1,000 scenes.
  - **Cost [D]:** about 4 GPU-hours and 3–4 CPU-hours. Its jobs go ahead of each queue: their files are named `0_<name>.sh`, which the runners take first.
  - **Role:** it is no contender (R16 reads only the contenders' specs), and its numbers are used for no choice. No selector setting changes because of them. A failure it finds is fixed in the code for every chain. Its boundary set is the shared one that every later chain uses.

## Mon 30 — report

- An HTML report on the home PC.
- Every number in `docs/archive/PILOT_SFT_LOG.md`, `docs/archive/STATUS.md` and `docs/archive/GAPS.md`.

## Schedule risks, and what goes first

- **Phase 4** is the tightest: 8 RL runs share the desktop's 16 CPU cores. If behind, drop C's RL run first, then B's; they are reported without RL.
- **Further cuts, in order:** phase 2's bin-size runs; then phase 6 moves to the next week. It is not shortened.
- **Dependencies:**
  - navdev's cache: phase 0, extract only its 40 logs.
  - The navtrain cache for phase 4: Anvil wide job 22320518, estimated start Nov 20 18:13.
  - Code for R and for B and C's zero-noise start: before Friday's B, C and R runs. D's code exists.

## Compute

- **Phases 1–3:** about 29 training runs: 41 min each reading one stored layer, about 2.3 h reading three (measured). That is 28–59 GPU-hours on the 4090.
- **Phase 4:** about 16 h, limited by scoring.
- **Phase 6:** about 1.5 days.
- **Scoring:** navtest takes 220 s per path set; navdev about 40 s.
