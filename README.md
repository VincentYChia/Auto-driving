# Single-camera driving with a small vision-language model

A driving model of about 1 billion parameters that plans from one front camera. It scores **91.43 PDMS** on the NAVSIM v1.1 navtest benchmark (12,146 scenes).

**State (2026-12-15):** the 0.8B work is finished and documented. Fine-tunes of Qwen3.5-4B and Gemma 4 E2B with the same recipe are queued.

## Start here

| If you want to | Read |
|---|---|
| See what was measured | [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) |
| Understand or rebuild the system | [docs/reports/01_system_and_reproduction.md](docs/reports/01_system_and_reproduction.md) |
| Take over the project | [docs/reports/09_operations_and_handoff.md](docs/reports/09_operations_and_handoff.md) |
| Read a topic in full | [docs/reports/README.md](docs/reports/README.md) |
| Find a trained model | [pilot_sft/MODELS.md](pilot_sft/MODELS.md) |

## How it works
1. **Vision-language model.** Qwen3.5-0.8B, fine-tuned on 236,133 nuPlan samples, reads one image, the car's motion and the route command.
2. **Path generator.** A 41M-parameter flow-matching network reads the model's hidden states and writes a 4-second path in 2 steps. It is trained on human paths, then with reinforcement learning on the NAVSIM score.
3. **Speed step.** The path is driven at 94% of its planned speed.

| System | PDMS | Collision scenes of 12,146 |
|---|---|---|
| Fine-tuned model alone, path written as text | 85.61 | 202 |
| With the path generator, full speed | 90.98 | 220 |
| **With the 94% speed step** | **91.43** | **156** |

The 94% speed was chosen after navtest scores had been seen.

## Repository

| Folder | Content |
|---|---|
| `pilot_sft/` | Fine-tuning, evaluation and prediction; `heads/` holds path generators, RL, guards, narration and analysis |
| `data_pipeline/v1/` | Builds the training sets |
| `navsim_eval/`, `navsim_tools/` | NAVSIM export, scoring and the replay page |
| `scripts/` | Cluster jobs, workstation queue, local builds |
| `docs/` | Summary, reports, result files, and an archive of plans and logs |
| `tests/` | `python -m pytest tests` |
| `train/`, `tokenizer/`, `inference/`, `eval/`, `data_prep/`, `weights/`, `assets/` | Original MVLAD-AD code |

Model weights and camera images are not in this repository.

## Origin
This repository is a fork of [MVLAD-AD](https://arxiv.org/abs/2602.20577), *Efficient and Explainable End-to-End Autonomous Driving via Masked Vision-Language-Action Diffusion*. The final system does not use its model. The original instructions are in [docs/archive/UPSTREAM_MVLAD_AD_README.md](docs/archive/UPSTREAM_MVLAD_AD_README.md).
