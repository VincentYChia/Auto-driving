# Notes for Claude sessions in this repo

A fork of MVLAD-AD that became a single-camera driving system on Qwen3.5-0.8B, evaluated on **NAVSIM**. The first phase closed on 2026-12-15. Three registered studies (`docs/STUDY_PLAN_2026-12-15.md`) and two larger models are running.

## Read first
0. `docs/CURRENT_WORK.md`: what is running now, what to do when it ends, and how to connect from a new computer.
1. `docs/RESULTS_SUMMARY.md`: what was measured.
2. `docs/reports/09_operations_and_handoff.md`: machines, environments, storage rules, traps, open items.
3. `docs/reports/01_system_and_reproduction.md`: the system and the full recipe.
4. The report for the topic at hand (`docs/reports/README.md`).

`docs/archive/` holds the plans and logs written during the work. They are history: where they disagree with a report or a result file, the result file is right.

## Rules
- **Never train on navtest, navhard or the warm-up splits.**
- **This repository is public.** No names, account or allocation ids, host addresses, passwords, tokens, or camera images. Scripts take these from `$SCRATCH`, `$CPU_ALLOCATION`, `$DESK_HOME` and private files in `~/.ssh`.
- **Never delete a trained model.** Keep two copies and add a row to `pilot_sft/MODELS.md`.
- **Every reported number needs a result file** in `docs/navsim_eval/results/`. Mark evidence **V** (verified against a primary source), **R** (reported or snippet only) or **D** (derived). Never present an estimate as a measurement.
- **Compare safety changes with plain slowing** at the same collision count (`pilot_sft/heads/matched_gap.py`).
- **Say when a choice was made after seeing navtest scores.**
- **Training data is deliberate.** Propose changes to the data schema, filters or sets before building them. `docs/training_data/README.md` has the process.
- Onboard and edge compute are not goals.

## Code layout
| | Evaluation | Training data | Models |
|---|---|---|---|
| Code | `navsim_eval/` | `data_pipeline/v1/` (top-level modules are prototype v0.1) | `pilot_sft/`, `pilot_sft/heads/` |
| Jobs | `scripts/anvil/navsim_eval/` | `scripts/local/`, `scripts/anvil/data_pipeline/` | `scripts/anvil/pilot_sft/`, `scripts/desk/` |
| Tests | `tests/eval/` | `tests/data/` | `tests/data/test_head_*`, `test_pilot_*` |

- `navsim_eval/` and `data_pipeline/` do not import each other. Both use `navsim_tools/`.
- `python -m pytest tests` runs the pure tests anywhere. Integration tests need `navsim` and `nuplan` (Python 3.9) and skip themselves otherwise.

## Pitfalls
- The Git LFS weights of the original project are pointer files here. `scripts/download_mvlad_weights.sh` fetches the real ones; only the original code needs them.
- `train/scripts/stage*.sh` call `llava.train.train_mem`, which does not exist.
- Stored hidden-state files are created at full size, so `df` misleads until the disk fills.
- Cluster scratch is purged after 30 days without access.
