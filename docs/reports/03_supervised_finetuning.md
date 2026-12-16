# 03. Supervised fine-tuning of the driving model

**Scope.** Every supervised fine-tuning run of the one-camera driving model that writes its path as text: Qwen3.5-0.8B and Qwen3.5-2B, with different data sets, data sizes, epochs, prompts, ego dropout rates, LoRA sizes and vision-encoder settings. It also covers where these models fail on NAVSIM and a quantization benchmark. The final model of this stage is **H1** (85.61 PDMS). Data sets, prompt text and the scoring protocol are defined in [02_data_and_evaluation.md](02_data_and_evaluation.md).

**Status.** Finished for the 0.8B and 2B (runs from 2026-11-01 to 2026-11-19, quantization 2026-12-02). One run with H1's recipe on Qwen3.5-4B was queued at the close and has no result here ([01_system_and_reproduction.md](01_system_and_reproduction.md), section 5).

**Not covered.** Models with past camera frames (D2, D4) are in [05_rl_speed_and_past_frames.md](05_rl_speed_and_past_frames.md). The path generator that replaces H1's text output is in [04_path_generators.md](04_path_generators.md).

## 1. Key results

NAVSIM v1.1, navtest, 12,146 scenes. Differences are paired by scene. Intervals are 95% and resample **scenes**, not drives. One seed per full-length run.

| Question | Comparison | PDMS | Difference (95%) | Outcome |
|---|---|---|---|---|
| Best supervised model | H1 | 85.61 | | v1-hard, vision encoder trained, 4 epochs |
| Harder data or more data | v1-hard (236,133) − v1-full-thin (489,771), 4 epochs each | 85.61 vs 84.67 | +0.94 (+0.6 to +1.3) | v1-hard higher |
| The same at equal compute | v1-hard, 8 epochs − v1-full-thin, 4 epochs | 85.62 vs 84.67 | +0.95 (+0.6 to +1.3) | v1-hard higher |
| 8 epochs or 4 | H2 − H1 | 85.62 vs 85.61 | +0.01 (−0.4 to +0.4) | no clear difference |
| Vision encoder trained or frozen | v1-xl-nd, 4 epochs | 83.17 vs 80.72 | +2.45 (+2.0 to +2.9) | trained higher |
| Prompt with 4 past poses or 3 past positions | v1-large, 3 epochs | 78.62 vs 77.90 | +0.72 (+0.3 to +1.2) | poses higher |
| 2B or 0.8B | v1-pilot, 2 epochs | 75.13 vs 75.24 | −0.11 (−0.6 to +0.4) | no clear difference |
| Ego dropout 0.8 or 0.5 | v1-pilot, 2 epochs | 74.22 vs 75.24 | −1.02 (−1.4 to −0.6) | 0.8 lower |
| 8-bit weights or bf16 (default system) | int8 − bf16 at 94% speed | 91.37 vs 91.43 | −0.06 (−0.13 to +0.01), drives | no clear difference |

Sources: scores from [docs/navsim_eval/results/](../navsim_eval/results/) (`qwen35-*_navtest_v1.json`, [quant_bench_2026-12-02.json](../navsim_eval/results/quant_bench_2026-12-02.json)); paired intervals of the supervised runs from [pilot_sft/README.md](../archive/PILOT_SFT_LOG.md) and [EXPERIMENTS.md](../archive/EXPERIMENTS.md). Those intervals were recorded with one decimal (on the x100 scale) and have no JSON record.

## 2. Definitions

| Term | Meaning |
|---|---|
| **H1** | Qwen3.5-0.8B, LoRA rank 32 on the language model, vision encoder fully trained, v1-hard, prompt v1.2, 4 epochs. Run `qwen35-0.8b-v1hard-p12-visfull-ep4`. |
| **H2** | H1's recipe for 8 epochs. |
| **S3** | H1's recipe on v1-full-thin ("the 490k set") instead of v1-hard. |
| **Mini** | A short run: 2,500 optimizer steps = 40,000 samples, with the learning-rate schedule ending at the last step. |
| **Ego dropout p** | On a share p of the training samples, the ego-state line and the past-positions line are replaced by "not available". The image and the route command stay. Never applied on dev or navtest. |
| **Vision encoder frozen / trained** | Frozen: only LoRA weights of the language model are trained. Trained: every vision weight is trained too, at its own learning rate. |
| **Epoch snapshot** | The adapter saved at the end of an epoch inside a longer run. Its learning rate has not finished decaying, so it is not the same as a shorter run. |
| **ADE / FDE** | Mean / final distance in metres between the predicted and the recorded path over 8 points (0.5 to 4.0 s). |
| **dev-v1 / dev-v2** | The old and new 2,000-sample dev sets. Their ADE values are not comparable. |
| **Off-road / collision scenes** | Scenes with drivable-area compliance 0 / no-at-fault-collision 0. |

## 3. Method

### 3.1 Training

Code: [train_lora.py](../../pilot_sft/train_lora.py); batching in [batch_stream.py](../../pilot_sft/batch_stream.py); cluster job [train_lora.sbatch](../../scripts/anvil/pilot_sft/train_lora.sbatch).

- **Task:** the image and prompt go in; the model writes 8 "(x, y)" pairs with one decimal. The cross-entropy loss covers the answer and the end-of-turn token only.
- **LoRA:** on every linear layer of the language model (186 layers), not on the output layer. 21.6M trainable parameters for the 0.8B, 33.6M for the 2B.
- **Decoding:** greedy, at most 128 new tokens. Every scored run gave 8 valid pairs on all navtest scenes, except one scene in one run.

### 3.2 Common settings

These apply to every run unless a table says otherwise.

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 0, gradient norm clipped at 1.0 |
| Learning rate | 2e-4, linear warm-up over 3% of the steps, then cosine to 0 |
| LoRA | rank 32, alpha 64, dropout 0.05 |
| Effective batch | 16 (8 x 2 accumulation on the A100 runs, 4 x 4 on the RTX 4090 and RTX 3050 runs) |
| Precision | bf16, gradient checkpointing on |
| Ego dropout | 0.5 |
| Vision encoder | frozen |
| Seed | 0 |

### 3.3 How choices were made

- **navtest PDMS was the decision metric** for the supervised runs. There was no held-out NAVSIM split until 2026-11-19. The supervised recipe was therefore chosen on the test split it is reported on.
- **Rule for the minis, fixed before any of them was scored:** a setting wins when its paired gain over the seed-0 reference mini is larger than the seed-to-seed gap. The winner goes into both full-length runs.
- **Dev ADE** was a check, not a decision metric, once it was seen to disagree with PDMS (section 5.7).

## 4. All runs

PDMS with its 95% scene-level interval. "Samples seen" = optimizer steps x 16. "Zero" = share of scenes that score 0. Collision and off-road counts are out of 12,146, derived from the shares in the JSON files (±1).

### 4.1 Full-length runs scored on navtest

| Label | Model | Train set (samples) | Epochs | Samples seen | Prompt | Ego dropout | Vision | Hardware | **PDMS** | 95% (scenes) | Zero | Collision scenes | Off-road scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **H1** | 0.8B | v1-hard (236,133) | 4 | 944,576 | v1.2 | 0.5 | trained | RTX 4090 | **85.61** | 85.13–86.07 | 7.3% | 202 | 695 |
| **H2** | 0.8B | v1-hard (236,133) | 8 | 1,889,152 | v1.2 | 0.5 | trained | RTX 4090 | **85.62** | 85.15–86.07 | 7.3% | 222 | 670 |
| **S3** | 0.8B | v1-full-thin (489,771) | 4 | 1,959,104 | v1.2 | 0.5 | trained | RTX 4090 | **84.67** | 84.21–85.14 | 7.9% | 238 | 732 |
| S3, epoch 3 | 0.8B | v1-full-thin | 3 of 4 | 1,469,328 | v1.2 | 0.5 | trained | RTX 4090 | 84.51 | 84.01–84.99 | 7.9% | 215 | 749 |
| S3, epoch 2 | 0.8B | v1-full-thin | 2 of 4 | 979,552 | v1.2 | 0.5 | trained | RTX 4090 | 81.90 | 81.37–82.42 | 10.3% | 251 | 1,009 |
| S3, epoch 1 | 0.8B | v1-full-thin | 1 of 4 | 489,776 | v1.2 | 0.5 | trained | RTX 4090 | 77.34 | 76.74–77.94 | 14.4% | 368 | 1,395 |
| XV | 0.8B | v1-xl-nd (176,352) | 4 | 705,408 | v1.1 | 0.5 | trained | H100 | 83.17 | 82.66–83.68 | 9.1% | 256 | 859 |
| NT | 0.8B | v1-nt (80,626) | 3 | 241,920 | v1.2 | 0.5 | frozen | RTX 4090 | 82.85 | 82.33–83.37 | 10.1% | 206 | 1,032 |
| X | 0.8B | v1-xl-nd (176,352) | 4 | 705,408 | v1.1 | 0.5 | frozen | RTX 4090 | 80.72 | 80.15–81.28 | 11.5% | 280 | 1,122 |
| P1 | 0.8B | v1-large (100,000) | 3 | 300,000 | v1.2 | 0.5 | frozen | RTX 4090 | 78.62 | 78.04–79.19 | 13.2% | 331 | 1,295 |
| P0 | 0.8B | v1-large (100,000) | 3 | 300,000 | v1.2 | 0.5 (a) | frozen | RTX 4090 | 78.44 | 77.87–79.04 | 13.4% | 336 | 1,315 |
| L3 | 0.8B | v1-large (100,000) | 3 | 300,000 | v1.1 | 0.5 | frozen | A100 | 77.90 | 77.32–78.50 | 14.0% | 331 | 1,397 |
| B | 0.8B | v1-pilot (45,000) | 2 | 90,016 | v1.1 | 0.5 | frozen | A100 | 75.24 | 74.61–75.86 | 16.2% | 417 | 1,585 |
| 2B-B | 2B | v1-pilot (45,000) | 2 | 90,016 | v1.1 | 0.5 | frozen | A100 | 75.13 | 74.50–75.74 | 16.1% | 415 | 1,569 |
| 2B-L | 2B | v1-large (100,000) | 1 | 100,000 | v1.1 | 0.5 | frozen | A100 | 74.78 | 74.13–75.43 | 16.8% | 401 | 1,672 |
| B-80 | 0.8B | v1-pilot (45,000) | 2 | 90,016 | v1.1 | 0.8 | frozen | A100 | 74.22 | 73.57–74.87 | 17.2% | 453 | 1,678 |

(a) In P0 the dropout hid the ego-state line but never the past-poses line. P0 has one scene where the answer did not parse and constant velocity was used.

Sub-scores (x100) of the same runs:

| Label | NC | DAC | TTC | Comfort | Progress | Direction |
|---|---|---|---|---|---|---|
| **H1** | 98.25 | 94.28 | 93.93 | 100.00 | 79.70 | 98.13 |
| **H2** | 98.07 | 94.48 | 93.43 | 99.98 | 79.90 | 98.13 |
| **S3** | 97.96 | 93.97 | 93.14 | 99.98 | 78.67 | 98.18 |
| S3, epoch 3 | 98.14 | 93.83 | 93.56 | 99.99 | 78.04 | 98.16 |
| S3, epoch 2 | 97.83 | 91.69 | 92.15 | 99.99 | 76.09 | 97.90 |
| S3, epoch 1 | 96.72 | 88.51 | 88.97 | 99.98 | 72.64 | 97.44 |
| XV | 97.76 | 92.93 | 92.47 | 99.99 | 77.12 | 97.81 |
| NT | 98.14 | 91.50 | 93.31 | 99.99 | 77.20 | 97.61 |
| X | 97.52 | 90.76 | 91.79 | 99.98 | 74.91 | 97.84 |
| P1 | 97.06 | 89.34 | 90.75 | 99.98 | 72.88 | 97.34 |
| P0 | 96.97 | 89.17 | 90.69 | 99.98 | 72.77 | 97.22 |
| L3 | 97.03 | 88.50 | 90.75 | 99.98 | 72.01 | 97.20 |
| B | 96.20 | 86.95 | 88.57 | 99.98 | 69.97 | 96.78 |
| 2B-B | 96.19 | 87.08 | 88.43 | 100.00 | 69.73 | 96.81 |
| 2B-L | 96.38 | 86.23 | 89.00 | 99.99 | 69.38 | 96.68 |
| B-80 | 95.92 | 86.18 | 88.34 | 99.98 | 68.93 | 96.63 |

Run names, for finding the weights in [MODELS.md](../../pilot_sft/MODELS.md) and the scores in `docs/navsim_eval/results/<name>_navtest_v1.json`. Where the two differ, the weights name is in brackets.

| Label | Name | Label | Name |
|---|---|---|---|
| H1 | `qwen35-0.8b-v1hard-p12-visfull-ep4` | P1 | `qwen35-0.8b-v1large-p12-ep3` |
| H2 | `qwen35-0.8b-v1hard-p12-visfull-ep8` | P0 | `qwen35-0.8b-v1large-p12-unmasked-ep3` |
| S3 | `qwen35-0.8b-v1fullthin-p12-visfull-ep4` (`-e1` to `-e3` = folders `epoch_1` to `epoch_3`) | L3 | `qwen35-0.8b-large-ep3` |
| XV | `qwen35-0.8b-xlnd-visfull-ep4s` | B | `qwen35-0.8b-v1pilot-egodrop50` |
| NT | `qwen35-0.8b-v1nt-p12-ep3` | 2B-B | `qwen35-2b-v1pilot-egodrop50` |
| X | `qwen35-0.8b-xlnd-ep4s` | 2B-L | `qwen35-2b-v1large-egodrop50` (`Qwen3.5-2B-v1-large-21928579`) |
| | | B-80 | `qwen35-0.8b-v1pilot-egodrop80` (`qwen35-0.8b-drop80`) |

### 4.2 Minis scored on navtest

Qwen3.5-0.8B, prompt v1.2, 2,500 steps (40,000 samples), RTX 4090. The table gives what differs from the standard recipe (ego dropout 0.5, vision frozen).

| Mini | Train set | Differs | Seed | **PDMS** | 95% (scenes) | Difference to `hard-base-s0` (95%) | Zero | Collision scenes | Off-road scenes | dev-v2 ADE | Train ADE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hard-visfull` | v1-hard | vision trained | 0 | **76.86** | 76.24–77.48 | **+3.61 (+3.1 to +4.1)** | 15.5% | 365 | 1,556 | 0.792 | 0.736 |
| `hard-base-s0` | v1-hard | none (reference) | 0 | 73.25 | 72.59–73.91 | | 18.8% | 475 | 1,883 | 0.821 | 0.742 |
| `hard-base-s1` | v1-hard | seed | 1 | 72.50 | 71.83–73.17 | −0.75 (−1.2 to −0.3) | 19.4% | 481 | 1,932 | 0.850 | 0.804 |
| `hard-drop25` | v1-hard | ego dropout 0.25 | 0 | 72.47 | 71.80–73.13 | −0.78 (−1.3 to −0.3) | 19.6% | 489 | 1,972 | 0.852 | 0.809 |
| `hard-drop0` | v1-hard | no ego dropout | 0 | 71.61 | 70.95–72.27 | −1.64 (−2.2 to −1.1) | 20.3% | 485 | 2,067 | 0.848 | 0.785 |
| `thin-base-s0` | v1-full-thin | data set | 0 | 69.69 | 68.98–70.37 | −3.56 (−4.1 to −3.1) | 21.6% | 546 | 2,159 | 0.740 | 0.700 |
| `thin-base-s1` | v1-full-thin | data set, seed | 1 | 68.78 | 68.08–69.51 | (b) | 22.5% | 563 | 2,260 | 0.784 | 0.715 |

(b) Against `hard-base-s1`: −3.72 (−4.2 to −3.2). Against `thin-base-s0`: −0.91 (−1.4 to −0.4).

ADE of the minis is on 200 samples. Full names: `qwen35-0.8b-mini-<mini>`.

### 4.3 Runs without a navtest score

| Run | Setting | Result |
|---|---|---|
| `smoke-e1` (RTX 3050) | 0.8B, smoke set (10,000), 1 epoch, prompt v1.0, no ego dropout | section 5.1 |
| `smoke-egodrop50` (RTX 3050) | the same with ego dropout 0.5 | section 5.1 |
| `qwen35-0.8b-ep6` | run B with 6 epochs | section 5.4 |
| `qwen35-0.8b-rank128` | run B with LoRA rank 128, alpha 256 (86.6M trainable) | section 5.6 |
| `qwen35-0.8b-lr5e4` | run B with learning rate 5e-4 | section 5.6 |
| v1-full-thin, frozen vision, 4 epochs | stopped at step 7,285 when the minis favoured a trained vision encoder; replaced by S3 | none |
| v1-xl-nd, prompt v1.2, 4 epochs | parked at step 11,000 | none |
| v1-large, prompt v1.2, vision trained, 3 epochs | stopped at 14% | none |

Sources for section 4: [docs/navsim_eval/results/](../navsim_eval/results/) `qwen35-*_navtest_v1.json`; [pilot_sft/results/](../../pilot_sft/results/); [EXPERIMENTS.md](../archive/EXPERIMENTS.md) (mini ADE, paired intervals, stopped runs).

## 5. Experiments

### 5.1 Does the model use the image? (no navtest score)

**Question.** With ego speed and acceleration in the prompt, does the model need the camera?

**Setup.** Each model is scored on dev with the full input, with a grey image, with the ego lines hidden, and with both. The comparison is a set of baselines that never see the image ([baselines.py](../../pilot_sft/baselines.py), [probes.py](../../pilot_sft/probes.py)).

Smoke set, 1 epoch, 500 smoke-dev samples, ADE in metres:

| Input | No ego dropout | Ego dropout 0.5 |
|---|---|---|
| Full | 0.969 | 1.019 |
| Image blanked | 1.006 | 1.102 |
| Ego lines hidden | 8.237 | 4.190 |
| Best no-image baseline (MLP on the prompt's numbers) | 0.822 | 0.822 |

v1-pilot and v1-large, 1,000 dev-v1 samples, ADE in metres:

| Input | B | B-80 | 6 epochs | Rank 128 | L3 | 2B-B | 2B-L |
|---|---|---|---|---|---|---|---|
| Full | 0.661 | 0.705 | 0.689 | 0.668 | **0.629** | 0.655 | 0.657 |
| Image blanked | 0.937 | 0.964 | 1.244 | 0.924 | 0.973 | 0.885 | 0.876 |
| Ego lines hidden | 2.910 | 2.825 | 2.689 | 2.970 | 2.762 | 2.950 | 2.950 |
| Both hidden | 13.096 | 13.096 | 12.898 | 13.096 | 13.096 | 13.096 | 13.096 |

| No-image baseline, same 1,000 samples | ADE | FDE |
|---|---|---|
| Constant velocity | 1.890 | 4.509 |
| Constant acceleration and yaw rate | 1.164 | 3.084 |
| Linear regression (trained on v1-pilot) | 0.925 | 2.492 |
| MLP (trained on v1-pilot) | 0.781 | 2.118 |
| Mean training path per command (trained on v1-pilot) | 6.419 | 11.548 |

**Outcome.** On 10,000 samples the model barely used the image and lost to the MLP. On 45,000 samples or more it beats the MLP on the full input, and blanking the image costs 0.22 to 0.56 m. The past positions stay unused in every model tested: an artificial sideways drift in them carries into the prediction at −0.07 to +0.01 (1 = fully followed).

Sources: [pilot_sft/results/](../../pilot_sft/results/) (`baselines_no_image`, `probes`).

### 5.2 Data size

**Question.** Does more data from the same source raise PDMS?

| Comparison (higher − lower) | What differs | Difference (95%, scenes) |
|---|---|---|
| L3 − B | 100,000 x 3 epochs against 45,000 x 2 | +2.66 (+2.2 to +3.2) |
| 2B-L − 2B-B | 100,000 x 1 against 45,000 x 2 (about equal steps) | −0.35 (−0.8 to +0.1) |
| X − L3 | 176,352 x 4 against 100,000 x 3 | +2.82 (+2.4 to +3.3) |
| S3 − XV | 489,771 x 4, prompt v1.2, against 176,352 x 4, prompt v1.1 (both vision trained) | +1.50 (+1.1 to +1.9) |

**Outcome.** PDMS rose with each larger set when it also got more training steps. With equal steps, 2.2 times more distinct samples gave no clear difference. The sets differ in mix as well as size, and the epochs differ, so these comparisons do not isolate size.

### 5.3 Data composition

**Question.** Is it better to train on NAVSIM-like (harder) scenes than on a larger uniform draw?

| Comparison | What differs | Difference (95%, scenes) |
|---|---|---|
| NT − P0 | 80,626 navtrain scenes against 100,000 uniform; same prompt and epochs; P0's dropout never hid the past poses | +4.41 (+3.9 to +4.9) |
| NT − P1 | the same against the run with standard dropout | +4.23 (+3.7 to +4.7) |
| NT − X | 80,626 navtrain x 3 epochs, v1.2, against 176,352 x 4, v1.1 | +2.13 (+1.7 to +2.6) |
| Minis, v1-hard − v1-full-thin, seed 0 / seed 1 | data only, 40,000 samples | +3.56 (+3.1 to +4.1) / +3.72 (+3.2 to +4.2) |
| H1 − S3 | data only, 4 epochs each; H1 sees half the samples | +0.94 (+0.6 to +1.3) |
| H2 − S3 | data at equal compute (1.89M against 1.96M samples seen) | +0.95 (+0.6 to +1.3) |
| H1 − NT | v1-hard x 4 epochs, vision trained, against navtrain x 3, frozen | +2.76 (+2.3 to +3.2) |
| H1 − XV | v1-hard, v1.2, against v1-xl-nd, v1.1 (both 4 epochs, vision trained) | +2.44 (+2.0 to +2.9) |

**Outcome.** Sets richer in hard scenes scored higher than larger uniform sets, at mini length and at full length. The gap between v1-hard and v1-full-thin shrank from about 3.6 to 0.9 with full training. The seed-to-seed gap was 0.75 and 0.91 at mini length; it was not measured at full length.

### 5.4 Epochs

**S3's snapshots** (v1-full-thin, vision trained):

| After epoch | PDMS | Change from the previous epoch (95%, scenes) | dev-v2 ADE | Train ADE | Learning rate, % of peak |
|---|---|---|---|---|---|
| 1 | 77.34 | | 0.630 | 0.581 | 85 |
| 2 | 81.90 | +4.56 (+4.0 to +5.1) | **0.600** | 0.491 | 50 |
| 3 | 84.51 | +2.61 (+2.2 to +3.0) | 0.604 | 0.370 | 15 |
| 4 | **84.67** | +0.16 (−0.1 to +0.5) | 0.636 | 0.310 | 0 |

**H1 and H2** (v1-hard; only the final adapters were scored on navtest):

| After epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| H1, dev-v2 ADE | 0.838 | 0.738 | 0.748 | 0.771 | | | | |
| H1, train ADE | 0.644 | 0.516 | 0.392 | 0.323 | | | | |
| H2, dev-v2 ADE | 0.865 | 0.740 | 0.742 | 0.754 | 0.754 | 0.770 | 0.809 | 0.821 |
| H2, train ADE | 0.661 | 0.586 | 0.499 | 0.472 | 0.359 | 0.281 | 0.242 | 0.227 |

| H2 − H1 on navtest | Difference (95%, scenes) |
|---|---|
| PDMS | +0.01 (−0.4 to +0.4) |
| Time to collision | −0.50 (−0.8 to −0.2) |
| No at-fault collision | −0.2 (−0.4 to 0.0) |
| Drivable area | +0.2 (−0.1 to +0.5) |
| Progress | +0.2 (−0.2 to +0.6) |

**Repeating a small set** (v1-pilot, 45,000 samples; no navtest score):

| | 2 epochs (B) | 6 epochs |
|---|---|---|
| Train ADE | 0.621 | 0.367 |
| dev-v1 ADE | 0.661 | 0.689 (+0.028, −0.000 to +0.057) |
| Dev loss, final (best) | 0.190 (0.190) | 0.240 (0.191) |

**Outcome.** Four more epochs on v1-hard gave no clear PDMS difference, a lower time-to-collision score, a higher dev ADE and a lower train ADE. On the 490k set, most of the gain came in the first three epochs. Six epochs on 45,000 samples lowered train error and did not lower dev error.

Sources: PDMS from the JSON files; ADE by epoch and paired intervals from [pilot_sft/README.md](../archive/PILOT_SFT_LOG.md); v1-pilot from [pilot_sft/results/](../../pilot_sft/results/).

### 5.5 Vision encoder

**Question.** Should the image encoder be trained or kept frozen? "Trained" means all its weights, learning rate 2e-5, weights saved inside the adapter.

| Comparison | PDMS | Difference (95%, scenes) |
|---|---|---|
| Mini on v1-hard: trained − frozen, seed 0 | 76.86 vs 73.25 | +3.61 (+3.1 to +4.1) |
| v1-xl-nd, 4 epochs: trained (XV) − frozen (X) | 83.17 vs 80.72 | +2.45 (+2.0 to +2.9) |

- **Sub-scores, XV − X:** drivable area +2.2, progress +2.2, time to collision +0.7, no collision +0.2 (0.0 to +0.5).
- **Fit, XV:** dev-v1 ADE 0.594 against 0.604 frozen; train ADE 0.383 against 0.410.
- **Cost in the minis:** 122M trainable parameters instead of 22M, 5 to 8% slower.
- **Confound:** XV ran on an H100 and X on the RTX 4090.

**Outcome.** Training the vision encoder scored higher in both tests, by more than the minis' seed gap. It was then used for S3, H1 and H2.

### 5.6 Other training settings

| Setting | Comparison | Result |
|---|---|---|
| **Ego dropout 0.8** | B-80 − B | PDMS −1.02 (−1.4 to −0.6); dev-v1 ADE +0.043 m (+0.024 to +0.062) |
| **Ego dropout 0.25** | mini − `hard-base-s0` / `hard-base-s1` | PDMS −0.78 (−1.3 to −0.3) / −0.03. Does not win by the rule; about the size of the seed gap |
| **No ego dropout** | mini − `hard-base-s0` / `hard-base-s1` | PDMS −1.64 (−2.2 to −1.1) / −0.89. Below both reference seeds |
| **Prompt v1.2 (4 past poses with heading)** | P1 − L3 | PDMS +0.72 (+0.3 to +1.2). P1 ran on the RTX 4090, L3 on an A100 |
| **Hiding the past poses in dropout** | P1 − P0 | PDMS +0.18 (−0.3 to +0.6). No clear difference |
| **LoRA rank 128** | against B (rank 32) | dev-v1 ADE +0.007 m (−0.011 to +0.025). No clear difference; not scored on navtest |
| **Learning rate 5e-4** | against B (2e-4) | dev-v1 ADE 0.719 against 0.661 m; not scored on navtest |
| **2B instead of 0.8B** | 2B-B − B | PDMS −0.11 (−0.6 to +0.4); dev-v1 ADE −0.007 m (−0.028 to +0.014). No clear difference |

The 2B was tested only on v1-pilot and v1-large, with the vision encoder frozen, prompt v1.1 and at most about 100,000 samples seen. H1's recipe was not run on it.

### 5.7 Fit, and dev ADE as a predictor of PDMS

1,000 training samples and 1,000 dev samples per run, full input, ADE in metres.

| Run | Train | Dev | Dev set | PDMS |
|---|---|---|---|---|
| B-80 | 0.648 | 0.705 | dev-v1 | 74.22 |
| 2B-L | 0.544 | 0.657 | dev-v1 | 74.78 |
| 2B-B | 0.607 | 0.655 | dev-v1 | 75.13 |
| B | 0.621 | 0.661 | dev-v1 | 75.24 |
| L3 | 0.456 | 0.629 | dev-v1 | 77.90 |
| P0 | 0.449 | 0.629 | dev-v1 | 78.44 |
| P1 | 0.444 | 0.612 | dev-v1 | 78.62 |
| X | 0.410 | 0.604 | dev-v1 | 80.72 |
| **NT** | 0.427 | **0.776** | dev-v1 | **82.85** |
| XV | 0.383 | 0.594 | dev-v1 | 83.17 |
| S3 | 0.310 | 0.636 | dev-v2 | 84.67 |
| **H1** | 0.323 | **0.771** | dev-v2 | **85.61** |
| H2 | 0.227 | 0.821 | dev-v2 | 85.62 |

**Outcome.** Among runs on uniformly drawn data, lower dev ADE mostly went with higher PDMS. It failed in two cases:
- **Across data mixes:** the runs on hard data (NT, H1) have higher dev ADE and higher PDMS than the runs on uniform data.
- **Across epochs:** S3's best dev ADE is after epoch 2, where its PDMS is 2.8 below the final model.

Interpretation (not tested): the dev sets are drawn from all frames, while navtest keeps only non-trivial scenes.

Sources: [train_fit.json](../../pilot_sft/results/train_fit.json); P1, XV, S3, H1 and H2 from [pilot_sft/README.md](../archive/PILOT_SFT_LOG.md).

## 6. Where the models fail on navtest

**Scope of the analysis.** [failure_analysis.py](../../navsim_eval/failure_analysis.py) was run on B, 2B-B, 2B-L, L3, MVLAD-AD and constant velocity. It was not re-run for H1. For H1 only the split by route command exists.

**Causes of a zero score** (share of 12,146 scenes):

| Model | Zero | Collision only | Off-road only | Both |
|---|---|---|---|---|
| B | 16.15% | 3.10% | 12.71% | 0.34% |
| 2B-B | 16.06% | 3.15% | 12.64% | 0.28% |
| 2B-L | 16.76% | 2.99% | 13.46% | 0.31% |
| L3 | 13.96% | 2.46% | 11.24% | 0.26% |
| Constant velocity | 66.94% | 24.77% | 37.64% | 4.52% |

**By what the human did in the next 4 s** (PDMS, and share of scenes scoring 0):

| Group | Scenes | B | 2B-B | L3 |
|---|---|---|---|---|
| Turn left | 1,971 | 73.27 (19.1%) | 73.86 (18.1%) | 74.52 (18.2%) |
| Turn right | 1,177 | 67.74 (21.9%) | 65.59 (24.1%) | 67.22 (22.9%) |
| Sideways shift | 1,605 | 69.81 (23.4%) | 70.62 (22.3%) | 74.51 (19.0%) |
| Brake to a stop | 815 | 82.20 (11.2%) | 80.99 (12.0%) | 84.57 (8.1%) |
| Start from a stop | 668 | 83.12 (1.1%) | 81.83 (1.5%) | 83.45 (1.8%) |
| Keep going | 5,902 | 76.98 (14.5%) | 77.09 (14.3%) | 80.52 (11.6%) |
| Stay stopped | 8 | 100.00 (0%) | 87.50 (12.5%) | 87.50 (12.5%) |

**By city:**

| City | Scenes | B | 2B-B | L3 |
|---|---|---|---|---|
| Las Vegas | 4,064 | 83.28 (9.8%) | 82.83 (10.3%) | 85.71 (8.1%) |
| Boston | 3,731 | 73.84 (16.7%) | 73.78 (16.5%) | 76.66 (14.4%) |
| Pittsburgh | 2,437 | 68.79 (22.7%) | 69.14 (21.8%) | 71.56 (20.4%) |
| Singapore | 1,914 | 69.08 (20.3%) | 69.00 (20.3%) | 71.84 (17.2%) |

**H1 by route command:**

| Command | Scenes | PDMS | Off-road | Collision | Progress |
|---|---|---|---|---|---|
| Go straight | 8,070 | 87.86 | 3.56% | 1.90% | 82.45 |
| Turn left | 2,501 | 82.22 | 9.60% | 1.08% | 76.06 |
| Turn right | 1,575 | 79.46 | 10.67% | 1.40% | 71.36 |

**Findings.**
- **Most zeros are off-road.** In B, 81% of the zero scenes leave the drivable area.
- **They are mostly lateral errors.** In B's zero scenes, 38.5% of plans end more than 1 m to the side of the human path at 4 s, against 15.4% in the other scenes. The mean absolute along-track error is 1.91 m against 1.69 m.
- **The human path never scores 0** on navtest.
- **Failures are partly shared.** 74.7% of B's zero scenes are also zeros for 2B-B, and 93.4% are zeros for constant velocity.
- **More data helped least on turns.** L3 − B is +1.25 on left turns and −0.52 on right turns, against +4.70 on sideways shifts and +3.54 on keep-going scenes (point estimates).
- **The training mix moved scores between cities.** 2B-L against 2B-B: Las Vegas +1.5 (+0.9 to +2.1), Pittsburgh −1.3 (−2.4 to −0.1), Singapore −3.7 (−5.0 to −2.4).

Sources: [failure_analysis_navtest_v1.json](../navsim_eval/results/failure_analysis_navtest_v1.json); H1 from [heads_by_command_2026-11-20.json](../navsim_eval/results/heads_by_command_2026-11-20.json); the city intervals from [pilot_sft/README.md](../archive/PILOT_SFT_LOG.md).

## 7. Quantization benchmark

**Question.** What do 8-bit and 4-bit weights cost in score, and do they speed up planning?

**Setup.** The benchmark uses the **default system**: H1 frozen, plus the flow-matching path generator trained with RL (checkpoint B0, 2 generation steps), plus a speed step that moves each waypoint to 94% of its distance. Only the linear layers of H1's language model are quantized, after merging the LoRA weights. The vision encoder and the path generator stay in bf16. Nothing is retrained.

| Format | Library setting |
|---|---|
| int8 | torchao `Int8WeightOnlyConfig` |
| int4 | torchao `Int4WeightOnlyConfig`, group size 128 |
| FP8 | torchao `Float8DynamicActivationFloat8WeightConfig` |
| NF4 | bitsandbytes `Linear4bit` nf4, bf16 compute |

**Score** (navtest, 12,146 scenes; differences paired by scene with bf16 at the same speed; 95% intervals resample **drives**):

| Speed | Format | PDMS | Difference | Collision scenes | Collision rate difference (points) | Off-road scenes |
|---|---|---|---|---|---|---|
| **94%** | bf16 | 91.43 | | 156 | | 193 |
| | int8 | 91.37 | −0.06 (−0.13 to +0.01) | 154 | −0.02 (−0.06 to +0.02) | 201 |
| | FP8 | 91.43 | +0.01 (−0.10 to +0.10) | 155 | −0.01 (−0.04 to +0.02) | 192 |
| | int4 | 91.41 | −0.02 (−0.20 to +0.13) | 162 | +0.05 (−0.04 to +0.15) | 214 |
| | NF4 | 91.27 | **−0.15 (−0.30 to −0.00)** | 174 | **+0.15 (+0.04 to +0.26)** | 196 |
| **100%** | bf16 | 90.98 | | 220 | | 240 |
| | int8 | 91.00 | +0.02 (−0.07 to +0.10) | 217 | −0.02 (−0.09 to +0.04) | 240 |
| | FP8 | 91.01 | +0.02 (−0.08 to +0.14) | 219 | −0.01 (−0.08 to +0.06) | 240 |
| | int4 | 90.93 | −0.06 (−0.29 to +0.15) | 221 | +0.01 (−0.14 to +0.15) | 262 |
| | NF4 | 90.87 | −0.11 (−0.30 to +0.09) | 238 | **+0.15 (+0.02 to +0.28)** | 239 |
| **90%** | bf16 | 91.28 | | 136 | | 174 |
| | int8 | 91.27 | −0.01 (−0.06 to +0.04) | 139 | +0.02 (−0.02 to +0.07) | 175 |
| | FP8 | 91.29 | +0.01 (−0.08 to +0.08) | 138 | +0.02 (−0.02 to +0.06) | 172 |
| | int4 | 91.31 | +0.03 (−0.12 to +0.17) | 137 | +0.01 (−0.09 to +0.10) | 186 |
| | NF4 | 91.18 | −0.10 (−0.25 to +0.06) | 143 | +0.06 (−0.01 to +0.13) | 180 |

Bold differences have an interval that excludes 0.

**Time per plan** (RTX 4090, one scene at a time, PyTorch without compilation, 200 plans after 20 warm-up plans; reading the image from disk is not included):

| Format | Whole plan, median (95th percentile), ms | Input preparation, ms | H1 forward pass, ms | Path generator, ms | Plans per second | Peak GPU memory, GB |
|---|---|---|---|---|---|---|
| **bf16** | **69.9** (70.5) | 3.6 | 45.9 | 20.5 | **14.3** | 1.98 |
| int8 | 80.2 (80.6) | 3.5 | 56.2 | 20.6 | 12.5 | 1.48 |
| int4 | 78.2 (78.6) | 3.5 | 53.9 | 20.8 | 12.8 | 1.25 |
| FP8 | 142.5 (143.2) | 3.6 | 118.4 | 20.7 | 7.0 | 1.48 |
| NF4 | 124.8 (172.6) | 6.1 | 65.6 | 21.1 | 8.0 | 1.24 |

**Outcome.**
- **8-bit** (int8, FP8): no clear difference in PDMS or collisions; 25% less peak memory.
- **int4:** no clear PDMS difference; 12 to 22 more off-road scenes than bf16 (no interval was computed for off-road).
- **NF4:** lower PDMS at 94% speed and more collisions at 94% and 100%.
- **No format was faster than bf16** in this setup. Qwen3.5's linear-attention layers ran a slow reference implementation in all formats, because `causal_conv1d` was not installed. Compiled kernels were not tried.

Sources: [quant_bench_2026-12-02.json](../navsim_eval/results/quant_bench_2026-12-02.json), [QUANT_BENCH.md](../archive/QUANT_BENCH.md). Code: [quant.py](../../pilot_sft/heads/quant.py), [fast_loop_timing.py](../../pilot_sft/heads/fast_loop_timing.py).

## 8. What did not work

| Tried | Result |
|---|---|
| Twice as many epochs on v1-hard (H2) | +0.01 PDMS (−0.4 to +0.4); time to collision −0.5 |
| Twice as many samples, uniformly drawn (S3 against H1) | −0.94 PDMS (−1.3 to −0.6) |
| The 2B model on 45,000 samples | −0.11 PDMS (−0.6 to +0.4) |
| 100,000 samples for one epoch instead of 45,000 for two (2B) | −0.35 PDMS (−0.8 to +0.1) |
| Ego dropout 0.8 | −1.02 PDMS (−1.4 to −0.6) |
| No ego dropout (mini) | −1.64 PDMS (−2.2 to −1.1) |
| Ego dropout 0.25 (mini) | −0.78 PDMS (−1.3 to −0.3), about the seed gap |
| LoRA rank 128 | dev ADE +0.007 m (−0.011 to +0.025) |
| Learning rate 5e-4 on v1-pilot | dev ADE 0.719 against 0.661 m |
| 6 epochs on 45,000 samples | dev ADE +0.028 m (−0.000 to +0.057), train ADE 0.621 to 0.367 |
| 4-bit NF4 weights | −0.15 PDMS (−0.30 to −0.00), 18 more collision scenes |
| Quantization for speed | every format slower than bf16 |

## 9. Caveats

- **Selected on navtest.** The data set, the vision setting and H1 itself were chosen by navtest PDMS, among about 15 supervised runs by then ([HEADS_PLAN.md](../archive/HEADS_PLAN.md), R9). H1's 85.61 is therefore optimistic by an unknown amount. On the held-out navdev split it scores 82.40 (80.59 to 86.00, drives; 743 scenes).
- **One seed at full length.** Seeds were repeated only for two minis (gaps 0.75 and 0.91 PDMS). A full-length difference below about 1 PDMS, such as H1 − S3, could be training noise. The paired intervals do not cover this.
- **Scene-level intervals are too narrow,** because scenes of one drive are correlated. For H1's own score the drive-level interval (84.41 to 86.90) is 2.6 times as wide as the scene-level one.
- **Warm-up scenes.** v1-pilot and v1-large contain 36 and 57 scenes of NAVSIM's warm-up split. This affects runs B, B-80, 2B-B, 2B-L, L3, P0 and P1, but not navtest itself.
- **Confounded comparisons.** Where prompt, epochs, data and hardware change together, the tables say so.
- **Missing records.** The training `run.json` of H1, H2, S3 and the minis is in the run folders, not in the repository. Paired intervals and ADE by epoch for these runs exist only as text in the plan documents.

## 10. How to reproduce H1, or apply the recipe to another model

### 10.1 Exact settings of H1

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3.5-0.8B` |
| Data view | `v1-hard-p12`: 236,133 train samples, dev-v2 as dev, prompt pilot_v1.2 |
| Input | one `CAM_F0` image, 640 x 360 (220 visual tokens), plus the prompt |
| Target | 8 "(x, y)" pairs, 1 decimal, plus the end-of-turn token; loss on these tokens only |
| LoRA | rank 32, alpha 64, dropout 0.05, every linear layer of the language model |
| Vision encoder | all weights trained (`--vision full`), learning rate 2e-5 |
| Language-model LoRA learning rate | 2e-4 |
| Schedule | linear warm-up over 3% of the steps (1,771), then cosine to 0 over all 4 epochs; both learning rates |
| Optimizer | AdamW, weight decay 0, gradient norm clipped at 1.0 |
| Batch | 4 x 4 accumulation = 16 |
| Epochs / optimizer steps | 4 / 59,036 (14,759 per epoch) |
| Ego dropout | 0.5 (ego-state and past-poses lines hidden together) |
| Precision | bf16, gradient checkpointing |
| Seed | 0 |
| Weights used | the final adapter (end of epoch 4) |
| Cost | 29.3 h on one RTX 4090, 9.4 GB peak GPU memory |
| Weights | `pilot_sft/qwen35-0.8b-v1hard-p12-visfull-ep4/adapter`, SHA-256 starts `873ab2a451d13802` |

Sources: [train_lora.py](../../pilot_sft/train_lora.py) (fixed values and defaults), [RL_PLAN.md](../archive/RL_PLAN.md) section D4 ("H1's recipe exactly"), [hard.json](../../data/pretrain/v1.0-full/splits/hard.json), [MODELS.md](../../pilot_sft/MODELS.md); time and memory from [01_system_and_reproduction.md](01_system_and_reproduction.md). The warm-up length is computed from the settings.

### 10.2 Commands

Environment: Python 3.11, PyTorch with CUDA, then `pip install -r pilot_sft/requirements.txt` ([setup_env.sh](../../scripts/anvil/pilot_sft/setup_env.sh)). The view is built as described in [report 02, section 11](02_data_and_evaluation.md).

```bash
# train (one GPU); --resume continues from <out>/checkpoint.pt after an interruption
python pilot_sft/train_lora.py --view $TRAINING_DATA_ROOT/pilot_v1/v1-hard-p12 --model Qwen/Qwen3.5-0.8B \
    --out $NAVSIM_EXP_ROOT/pilot_sft/<run> --epochs 4 --batch 4 --accum 4 --lr 2e-4 --rank 32 --alpha 64 \
    --ego-dropout 0.5 --vision full --vision-lr 2e-5 --seed 0 --snapshot-epochs --resume

# predict navtest (needs the exported inputs, report 02)
python pilot_sft/predict_navsim.py --inputs $NAVSIM_EXP_ROOT/mvlad/navtest_inputs.json --model Qwen/Qwen3.5-0.8B \
    --adapter $NAVSIM_EXP_ROOT/pilot_sft/<run>/adapter --out $NAVSIM_EXP_ROOT/pilot_sft/<run>/navtest_predictions

# score (NAVSIM environment, CPU)
STEP=pilot PREDICTIONS=$NAVSIM_EXP_ROOT/pilot_sft/<run>/navtest_predictions NAME=<run> \
    sbatch scripts/anvil/navsim_eval/navsim_score.sbatch

# optional: dev and train ADE, baselines, probes
python pilot_sft/evaluate.py --view <view> --model Qwen/Qwen3.5-0.8B --adapter <run>/adapter --samples 1000 --out <run>/eval.json
python pilot_sft/evaluate.py --view <view> --split train --model Qwen/Qwen3.5-0.8B --adapter <run>/adapter --samples 1000 --out <run>/eval_train.json
python pilot_sft/baselines.py --view <view> --samples 1000 --out <run>/baselines.json
python pilot_sft/probes.py --view <view> --model Qwen/Qwen3.5-0.8B --adapter <run>/adapter --samples 1000 --out <run>/probes.json
```

- **The defaults are not H1's.** `train_lora.py` defaults to the 2B model, 2 epochs, ego dropout 0 and a frozen vision encoder. `train_lora.sbatch` has the same defaults, with batch 8 x 2.
- **Data loading:** `--workers N` builds batches ahead in threads and does not change the samples.
- **Timing check:** `--max-steps 200` gives a short run that measures speed.

### 10.3 Using another base model

| Check | Where it matters |
|---|---|
| It loads with `AutoModelForImageTextToText` and `AutoProcessor`, and its chat template accepts an image | `main`, `prompt_text` in `train_lora.py` |
| Its vision modules have `visual`, `vision`, `merger` or `multi_modal_projector` in their names. Otherwise LoRA is also placed on the vision encoder | `VISION_KEYS`, `language_linear_layers` |
| For `--vision full`, the vision module is called `visual` or `vision_tower` | `vision_tower_names` |
| The answer ends with `<\|im_end\|>`, or the tokenizer's end-of-sequence token is correct | `answer_end` |
| The number of visual tokens for a 640 x 360 image | 220 for Qwen3.5; depends on the image processor |
| The prompt version at prediction time | read from `run.json` beside the adapter |

**Order used here for choosing a recipe:** reference minis with two seeds, then one changed setting per mini, then the full run with the settings that beat the seed gap. The comparison point for another model trained with this recipe is H1's 85.61.

## 11. Not done / open

- H1's recipe on the 2B. The 4B run was queued at the close.
- A second seed of H1, S3 or any other full-length run.
- navtest scores for H1's epochs 1 to 3 and H2's epochs 1 to 7. The snapshots are saved.
- Training on v1-full-thin first and then on navtrain scenes for one epoch. It was planned and not run.
- Planned minis that were cut: ego dropout 0.7, learning rates 1e-4 and 4e-4, LoRA rank 64, and the vision, 0.25 and 0 settings on v1-full-thin.
- LoRA on the vision encoder (`--vision lora`). It is implemented; no scored run used it.
- The failure analysis of section 6 for H1.
- Quantization-aware training, compiled kernels, and quantizing the vision encoder or the path generator.
