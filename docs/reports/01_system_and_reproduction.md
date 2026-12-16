# 01. The default system and how to reproduce it

**Scope.** The driving system in use when the project closed (2026-12-15): what it takes in, what it puts out, how each part was trained, and the commands that rebuild it.

**Status.** Finished. NAVSIM v1.1 navtest, 12,146 scenes: **91.43 PDMS, 156 collision scenes (1.28%), 193 off-road scenes, progress 86.74, TTC 95.43.** Source: [default_speed_curve_anvil_2026-12-03.json](../navsim_eval/results/default_speed_curve_anvil_2026-12-03.json), set `rlb-b0-speed094`.

## 1. Definitions

| Term | Meaning |
|---|---|
| NAVSIM, navtest | An open driving benchmark on nuPlan logs, and its standard test split: 12,146 scenes |
| PDMS | NAVSIM v1.1's score, 0–100. Two pass/fail checks (no at-fault collision, stays on the road) multiply a weighted mean of progress (weight 5), time to collision (TTC, 5) and comfort (2). Driving direction is reported but has weight 0 in v1.1 |
| Collision scene | A scene whose `no_at_fault_collisions` value is 0 |
| Off-road scene | A scene whose `drivable_area_compliance` value is 0 |
| H1 | The fine-tuned vision-language model (part 1 below) |
| Path generator | The small network that turns H1's hidden states into a path (part 2) |
| B0 | The weights of the path generator in use |
| Speed step | The fixed slow-down applied after the network (part 3) |
| Drive-level bootstrap | 95% intervals from resampling whole drives, because scenes from one drive are not independent |

## 2. The system

```
front camera image (640 px wide) + ego state + 4 past poses + route command
      │
      ▼
H1: Qwen3.5-0.8B, fine-tuned, frozen. One forward pass; no text is generated
      │  hidden states after layers 12, 18 and 24
      ▼
Path generator: 41.0M parameters, flow matching, 2 Euler steps
      │  8 waypoints (x, y), one every 0.5 s, over 4 s
      ▼
Speed step: each waypoint moves to 94% of its distance along the path
      │
      ▼
Path scored by NAVSIM
```

| Part | Detail |
|---|---|
| Camera | One front camera (`CAM_F0`), current frame only. No lidar, map or other camera |
| Other inputs | Speed, acceleration, yaw rate, 4 past poses (−1.5 to 0 s), route command (left, straight, right, unknown) |
| Output | 8 waypoints at 2 Hz. Headings come from the direction of travel |
| Sampling | Deterministic: one path per scene, no selector, no ensemble |
| Parameters | 975.2M in H1 as trained, including 122.2M trainable ones (LoRA and the image encoder); 40,977,794 in the path generator |

### Part 1: H1, the fine-tuned vision-language model
- **Base:** `Qwen/Qwen3.5-0.8B` (Apache-2.0).
- **Trained:** LoRA rank 32, alpha 64 on every linear layer of the language model (186 layers), plus the whole image encoder.
- **Task:** write the 8 waypoints as text. The path generator later replaces this text output.
- **Data:** v1-hard, 236,133 samples, 4 epochs, 59,036 optimizer steps.
- **Score on its own (text output):** 85.61 PDMS.
- Full settings and all comparisons: [03_supervised_finetuning.md](03_supervised_finetuning.md).

### Part 2: the path generator
- **Network:** 12 blocks, width 384, 6 attention heads. Eight waypoint tokens attend to H1's stored hidden states; the ego state and the generation time enter through adaptive layer normalization.
- **Method:** rectified flow from narrow Gaussian noise (standard deviation 0.1 in normalised units), 2 steps.
- **Training:** supervised first, then reinforcement learning (RL) whose reward is the PDM score on training scenes. Five RL runs were weight-averaged into one model, then trained for 5,000 more updates.
- Method comparison and RL details: [04_path_generators.md](04_path_generators.md).

### Part 3: the speed step
- Every waypoint moves to 94% of its distance along the same path. The shape does not change; the car is slower on it.
- **The 94% value was chosen after the navtest speed curve was seen.** Treat 91.43 as slightly optimistic for that reason.
- At 100% speed the same network scores 90.98 PDMS with 220 collision scenes.

| Speed | PDMS | Collision scenes | Off-road scenes | Progress | TTC |
|---|---|---|---|---|---|
| 100% | 90.98 | 220 | 240 | 87.80 | 94.02 |
| 97% | 91.31 | 182 | 214 | 87.40 | 94.86 |
| **94%** | **91.43** | **156** | **193** | **86.74** | **95.43** |
| 90% | 91.28 | 136 | 174 | 85.51 | 96.04 |
| 85% | 90.93 | 118 | 151 | 83.69 | 96.71 |
| 80% | 90.26 | 104 | 137 | 81.55 | 97.04 |

Source: [default_speed_curve_anvil_2026-12-03.json](../navsim_eval/results/default_speed_curve_anvil_2026-12-03.json).

## 3. Weights

All under `$NAVSIM_EXP_ROOT`, on both the workstation and the cluster. Hashes are the first 16 digits of SHA-256. The full list of every trained model is [MODELS.md](../../pilot_sft/MODELS.md).

| Part | Path | SHA-256 (16) |
|---|---|---|
| H1 | `pilot_sft/qwen35-0.8b-v1hard-p12-visfull-ep4/adapter/adapter_model.safetensors` | `873ab2a451d13802` |
| Averaged model before B0 | `heads/c-r152-l12-18-24-s2-soup/soup.pt` | `87847cec4f1166bc` |
| **B0 (in use)** | `heads/c-r152-l12-18-24-s2-soup-b0/avg_3000_5000.pt` | `12b36f494196d88b` |

**Running the system needs only H1's adapter and B0**, plus the public Qwen3.5-0.8B weights.

## 4. Rebuild it from scratch

[`pilot_sft/heads/d4_chain.py`](../../pilot_sft/heads/d4_chain.py) holds this whole recipe as code. It was written for the four-camera-frame variant (D4), so its constants name D4's runs; the settings are the default system's. `$C` is the feature folder, `$H` is `$NAVSIM_EXP_ROOT/heads`.

### Step 1: fine-tune the vision-language model
```bash
SET=v1-hard-p12 MODEL=Qwen/Qwen3.5-0.8B EPOCHS=4 BATCH=4 ACCUM=4 LR=2e-4 LORA_RANK=32 LORA_ALPHA=64 \
EGO_DROPOUT=0.5 VISION=full VISION_LR=2e-5 SNAPSHOTS=1 WORKERS=2 PREFETCH=4 TRAIN_ONLY=1 \
RUN_DIR=$NAVSIM_EXP_ROOT/pilot_sft/<run> sbatch scripts/anvil/pilot_sft/train_lora.sbatch
```
Measured on the RTX 4090: 105,481 s (29.3 h), 8.96 samples/s, 9.4 GB peak GPU memory.

### Step 2: store its hidden states
```bash
python pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter <run>/adapter --layers 12,18,24 \
    --view <v1-hard-p12 view> --split train --out $C/train     # 236,133 rows; repeat with --split dev --out $C/dev
python pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter <run>/adapter --layers 12,18,24 \
    --navtest $NAVSIM_EXP_ROOT/mvlad/navtest_inputs.json --out $C/navtest
```
The training rows take several hundred GB. Check free space first: the files are sized up front, so `df` does not show the final size while they fill.

### Step 3: train the path generator
```bash
python pilot_sft/heads/train_head.py --cache $C --kind flow --layers 12,18,24 --time-sampling beta \
    --epochs 20 --seed 2 --out $H/<writer> --resume
```
Defaults used: batch 256, learning rate 1e-4, weight decay 0.01, 1,000 warm-up steps. Measured: 12,110 s (3.4 h) on the RTX 4090, 13.2 GB. RL starts from **epoch 10**, not the last epoch.

### Step 4: RL on the PDM score
The reward server runs in the NAVSIM environment, the trainer in the model environment:
```bash
python pilot_sft/heads/pdm_server.py serve --cache <navtrain metric cache> --workers 12 --port 47411 &
python pilot_sft/heads/rl_head.py --run $H/<writer> --weights epoch_10 --out $H/<rl6> --cache $C/train \
    --rl-scenes <v1-nt-p12 view> --steps 2 --scale 2 --lr 1e-5 --kl-beta 0 --g 8 --scenes-per-update 32 \
    --adv dr --bc-balance 1 --lp-sd-floor 0.1 --seed 2 --updates 15000 --save-every 500 --resume
python pilot_sft/heads/rl_screen.py average --run $H/<rl6> --lo 13000 --hi 15000
```
`--bc-balance 1` measures the weight of the imitation term at the start. It came out at 12.0718 for the default system; the later stages reuse that number through `--bc-weight`.

### Step 5: four branches, the average, and B0
All start from step 4's averaged weights, with the same RL settings, RL seed 2 and the measured imitation weight.

| Run (suffix) | Updates | Training scenes | Extra | Average taken |
|---|---|---|---|---|
| `-scn` | 5,000 | 52,997: navtrain, without the 27,629 scenes where all seven stored candidate paths already scored 1 | — | 3,000–5,000 |
| `-xs` | 10,000 | 222,392: every v1-hard row with a metric cache | — | 8,000–10,000 |
| `-xf` | 10,000 | 101,466: the same, after NAVSIM's scene filter on the new scenes | — | 8,000–10,000 |
| `-nc` | 10,000 | 101,466 (as `-xf`) | collision penalty | 8,000–10,000 |

1. **Average:** the uniform mean of five files: step 4's average and these four.
2. **B0:** 5,000 more RL updates from that average on the 101,466 scenes. The mean of saves 3,000–5,000 is the model in use.

### Step 6: predict, slow down, score
```bash
python pilot_sft/heads/predict_head.py --run $H/<b0> --weights avg_3000_5000 --split navtest --cache $C/navtest --steps 2 --k 0
cd pilot_sft/heads && python -c "import b_eval; print(b_eval.slowed_folder('<navtest paths>/steps2/single', 0.94))"
# in the NAVSIM v1.1 environment; the list file holds "<name> <folder>" lines
LIST=<list file> sbatch -A <cpu allocation> -p <partition> scripts/anvil/navsim_eval/score_many.sbatch
python pilot_sft/heads/navtest_summary.py --exp $NAVSIM_EXP_ROOT --names <file of names> --ref <reference name> \
    --drives <drives_navtest.json> --out <result>.json
```

### Expected spread
The path-generator results vary by training seed; see the three-seed results in [04_path_generators.md](04_path_generators.md). The default uses seed 2, whose RL run scored highest of three on navtest. The full chain was run twice: once for the default system and once for D4, which scored 91.42 with four camera frames ([05_rl_speed_and_past_frames.md](05_rl_speed_and_past_frames.md)).

## 5. Applying the recipe to another base model

The supervised step needs only `MODEL` and `RUN_DIR` changed, provided that:
- the model loads through `AutoModelForImageTextToText` and its processor accepts images;
- its image encoder module is named `visual` or `vision_tower` (`vision_tower_names` in [`train_lora.py`](../../pilot_sft/train_lora.py)).

**For the path generator:**
- **Layers:** Qwen3.5-0.8B has 24 language layers, and 12, 18 and 24 are read. Qwen3.5-4B has 32, so its layers must be chosen again. This has not been tested.
- **Feature width:** 1,024 for the 0.8B, 2,560 for the 4B. Stored features grow in proportion: about 2.5 times the disk space for the same scenes and number of layers.
- **Checkpoints:** set `SAVE_EVERY` higher for larger models, because each resume checkpoint is several GB.

**Queued at the close (2026-12-15), no result yet:** H1's exact supervised recipe on Qwen3.5-4B, run name `qwen35-4b-v1hard-p12-visfull-ep4`. Its chain trains, predicts navtest from the text output and scores it. The like-for-like comparison is H1's 85.61.

## 6. Caveats
- The 94% speed was chosen after navtest scores were seen (section 2, part 3).
- The average, B0 and the speed step were built on seed 2, which also had the highest navtest score of the three seeds.
- NAVSIM scores one plan per scene against a recording. It is not closed-loop driving: other road users do not react.
- All results come from nuPlan logs; no other dataset was tested.
