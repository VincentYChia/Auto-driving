# 09. Operations and handoff

**Scope.** What a new owner needs to run this project: environments, where data and models live, how jobs are run, storage rules, known traps and open items. State as of 2026-12-15.

**This repository is public.** Never commit passwords, keys, tokens, host addresses, account names or camera images. nuPlan images may not be redistributed, so replay pages and reports that embed them stay off GitHub.

## 1. Where to start
1. [RESULTS_SUMMARY.md](../RESULTS_SUMMARY.md): what was measured.
2. [01_system_and_reproduction.md](01_system_and_reproduction.md): the system in use and how to rebuild it.
3. This file: how to run things.
4. [reports/README.md](README.md): the index of detailed reports.

## 2. Repository map

| Folder | What it holds | State |
|---|---|---|
| `pilot_sft/` | Supervised fine-tuning, evaluation, NAVSIM prediction | In use |
| `pilot_sft/heads/` | Path generators, RL, speed step, guards, narration, safety analysis | In use |
| `pilot_sft/MODELS.md` | Every trained model with its hash | Reference |
| `data_pipeline/v1/` | Builds the training sets | In use |
| `data_pipeline/*.py` (top level) | Prototype v0.1 of the data pipeline | Superseded by `v1/` |
| `navsim_eval/` | NAVSIM input export, the replay agent for scoring, the replay page | In use |
| `navsim_tools/` | Shared read-only access to NAVSIM data | In use |
| `scripts/anvil/` | Cluster jobs (Slurm); `common.sh` and `config.sh` set the paths | In use |
| `scripts/desk/` | Workstation job queue and scoring | In use |
| `scripts/local/` | Small data builds on a laptop or PC | In use |
| `docs/navsim_eval/results/` | One JSON per result: the source of every reported number | Reference |
| `docs/reports/` | Close-out reports | Reference |
| `docs/archive/` | Plans and logs written during the work | History |
| `train/`, `tokenizer/`, `inference/`, `eval/`, `data_prep/`, `weights/` | The original MVLAD-AD code this fork started from | Not used by the final system |

## 3. Machines

| Machine | Used for | Notes |
|---|---|---|
| Cluster (Anvil) | NAVSIM scoring, data builds, metric caches, H100/A100 training | Slurm. Separate CPU, GPU (A100) and AI (H100) allocations |
| Training workstation (RTX 4090 24 GB, Ubuntu 22.04) | Most training, RL, prediction | Shared lab machine, reached through the cluster |
| Laptop or PC | Editing, small data builds, viewing reports | No GPU needed |

**Getting access.** Ask the lab for an account on the cluster and the workstation. Addresses and credentials are kept outside this repository. `scripts/access/desk.sh` runs one command on the workstation; it reads the address and password from two private files named in its header.

### Workstation rules
- **Pin every job to CPU cores 16–31** (`taskset -c 16-31`). One of the performance cores (CPUs 0–1) is faulty, and the machine crashed when jobs used the performance cores.
- **One login at a time, one password try.** Its SSH server locks everyone out when half-open logins pile up.
- **Two job queues:** `~/queue` for GPU jobs and `~/queue2` for CPU scoring. Each runs the scripts in its `pending/` folder in name order, one at a time. Logs are in `logs/`, the history in `history.log`. The runner is [`scripts/desk/queue_runner.sh`](../../scripts/desk/queue_runner.sh).
- **A failed job moves to `failed/`.** Most jobs skip finished steps, so moving one back to `pending/` resumes it.

### Cluster rules
- Set the allocation on the command line: `sbatch -A <allocation> ...`. `mybalance` lists them.
- **Scratch files are deleted after 30 days without access.** Scratch holds the second copy of every model, so after a pause of a month it can no longer be relied on.
- Scratch also has a file-count limit (1 million; 911,800 used on 2026-12-15).
- CPU scoring of one path set on navtest takes about two minutes on a 128-core node.
- Training jobs resume from `checkpoint.pt`, so resubmitting a timed-out job is safe.

## 4. Environments

| Name | Used for | Versions |
|---|---|---|
| `pilot` | Training, prediction, path generators, RL trainer, narration | Python 3.11 on the workstation, torch 2.14.1, transformers 5.22.1, peft 0.21.2 (versions read on the cluster) |
| `navsim` | NAVSIM scoring, metric caches, the RL reward server | Python 3.9, NAVSIM v1.1 (commit 3e8291b), numpy 1.23.4 |
| `mvlad` | The original MVLAD-AD model only | transformers 4.39.3 |

Setup scripts: [`scripts/anvil/pilot_sft/setup_env.sh`](../../scripts/anvil/pilot_sft/setup_env.sh), [`scripts/desk/setup_navsim_env.sh`](../../scripts/desk/setup_navsim_env.sh), [`docs/navsim_eval/RUNBOOK.md`](../navsim_eval/RUNBOOK.md). Copy `scripts/anvil/config.sh` to `config.local.sh` (git-ignored) and edit the paths there.

**Tests:** `python -m pytest tests` with Python 3.12, numpy, pyarrow, Pillow, PyYAML and pytest. Tests that need NAVSIM skip themselves when it is not installed.

## 5. Data and storage layout

Both machines use the same layout under one data root (`$DATA_HOME`):

| Path | Content | Can it be rebuilt? |
|---|---|---|
| `training_data/pilot_v1/<view>/` | Training sets as the trainer reads them | Yes, from nuPlan/OpenScene downloads; slow |
| `dataset/` | NAVSIM logs, maps and images | Yes, by download |
| `exp/pilot_sft/<run>/` | Fine-tuned models, logs, predictions | **No. Keep** |
| `exp/heads/<run>/` | Path generators, RL runs, predictions | **No. Keep** |
| `exp/metric_cache_*` | NAVSIM's precomputed scoring data | Yes, CPU time |
| `exp/<name>_<split>_v1/` | Score tables, one row per scene | Yes, from predictions |
| `head_cache/<model>_l<layers>/` | Stored hidden states (`*.u16`) | Yes, from the model; GPU time |

**Where the large rebuildable files are (2026-12-15)**

| Files | Size | Location |
|---|---|---|
| H1's stored hidden states, training rows | 567 GB | Cluster scratch only |
| The same for the narrating variant of H1 | 598 GB | Cluster scratch only |
| Stored hidden states used by the camera probes | 92 GB | Cluster scratch only |
| H1's stored hidden states, navtest and dev | 36 GB | Workstation |
| Metric caches for RL (navtrain and two extra parts) | 86 GB on the workstation, about 120 GB on the cluster | Both |
| Lidar archives (guard experiments) | 909 GB | Cluster scratch only; can be downloaded again |

All 3,490 model files on the workstation were hashed on 2026-12-15, and every hash in MODELS.md for a model file matches one of them.

**Removed from the workstation on 2026-12-15:** 57 stored hidden-state files (812 GB), mostly the four-frame model's. No model, prediction or score was removed. Each folder keeps its settings in `cache.removed.json`, and `REMOVED.txt` says how to rebuild the files. Free space went from 33 GB to 789 GB.

**Storage traps**
- Stored hidden states are by far the largest files: the four-frame model's training rows alone take 598 GB on disk.
- The feature writer creates its files at full size at the start, so `df` looks fine until the disk suddenly fills. This stopped a run on 2026-12-13. Work out the space first: rows × tokens × width × 2 bytes × layers.
- Keep models in two places and record each new one in [MODELS.md](../../pilot_sft/MODELS.md).

## 6. Evaluation rules used throughout
- Never train on navtest, navhard or the warm-up splits.
- Choices are made on the development splits; navtest is scored once per decided candidate. Exceptions are labelled post hoc in the reports.
- Compare two systems scene by scene and give a drive-level bootstrap interval (`pilot_sft/heads/navtest_summary.py`).
- For any change that lowers collisions, compare it with simply driving the reference slower to the same collision count. Slowing down alone reduces collisions.
- One seed is not enough to rank two training methods: seed-to-seed differences reached several points on navdev. The main path-generator comparison uses three seeds; many later runs have one, and the reports say so.

## 7. Known traps
- **Past-frame order:** `past_map.json` stores past frames newest first (0.5, 1.0, 1.5 s ago). The feature script reverses them to oldest first.
- **Missing past frames:** 1,771 of the 12,146 navtest scenes lack at least one past frame up to 1.5 s back in NAVSIM's test images, mostly the oldest one.
- **`replan_summary.py --floor`** matches on the run name and also adjusts run-against-run pairs, where it should not. Use the raw numbers for those pairs.
- **Dev loss and dev error do not pick the best checkpoint.** In the 490k supervised run, dev error was lowest after epoch 2, while PDMS was highest after epoch 4.
- **The base repository's LFS weights** (`weights/`, `tokenizer/tokenizer_model.pth`) are pointer files here. `scripts/download_mvlad_weights.sh` fetches the real ones; only the original MVLAD-AD code needs them.

## 8. Running at the close

| Job | What it does | State on 2026-12-15 |
|---|---|---|
| Qwen3.5-4B fine-tune | H1's exact recipe on a 4B model, then navtest predictions and scoring. Run `qwen35-4b-v1hard-p12-visfull-ep4` | Queued on the cluster's H100 partition |
| Gemma 4 E2B fine-tune | The same recipe on `google/gemma-4-E2B-it` (2.3B effective parameters, 5.1B in total), then navtest predictions and scoring. Run `gemma4-e2b-v1hard-p12-visfull-ep4` | Queued on the cluster's H100 partition; smoke test queued |
| Storage inventory | Folder sizes and hashes of every model on the cluster | Queued |

Both runs use frozen copies of the code (`~/run_snapshots/qwen4b-sft` and `gemma4e2b-sft` on the cluster), so repository changes do not affect them. Differences from the 0.8B's recipe: resume checkpoints every 1,000 steps, and for Gemma its own image tokens (about 560 tokens per sample against about 517 for Qwen) and end-of-answer token.

## 9. Open items

| Item | State |
|---|---|
| RL and a path generator on the 4B model | Not started. Needs the fine-tuned 4B model, a choice of layers, and about 2.5 times the 0.8B's feature storage |
| RL and a path generator on Gemma 4 E2B | Not started. Gemma 3 was not used: its 270M and 1B models are text-only |
| Safety study: survey re-check, tests on published models, a camera-only method | Not done ([08_safety_study_and_replanning.md](08_safety_study_and_replanning.md)) |
| How much slowing is needed when re-planning every second | Not measured |
| Four-frame model at 90% speed against the default at 94% | Seen only after the scores were known; needs a planned test to count |
