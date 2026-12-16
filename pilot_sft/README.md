# Fine-tuning, path generators and analysis

| File | Purpose |
|---|---|
| `train_lora.py` | Fine-tunes a vision-language model to write the path as text |
| `evaluate.py`, `probes.py`, `baselines.py` | Development-set error, input probes, no-image baselines |
| `predict_navsim.py`, `predict_view.py` | Paths for NAVSIM scenes or a training view |
| `view_images.py`, `batch_stream.py` | Image access and batch building |
| `reasoner.py` | Fine-tunes the larger advice model (not in the final system) |
| `heads/` | Everything that runs on the model's stored hidden states |
| `results/` | Development-set scores of the first runs |
| [`MODELS.md`](MODELS.md) | Every trained model, with hashes |

**Main files in `heads/`**

| Task | Files |
|---|---|
| Store hidden states | `cache_features.py`, `features.py` |
| Train and run a path generator | `model.py`, `train_head.py`, `predict_head.py` |
| Reinforcement learning | `rl_head.py`, `pdm_server.py`, `pdm_client.py`, `rl_screen.py`; `rl_whole.py` for the whole model |
| Full recipe as one chain | `d4_chain.py` |
| Speed step and other path edits | `postprocess.py`, `b_eval.py` |
| Compare scores | `navtest_summary.py`, `matched_gap.py` |
| Past camera frames | `past_frames.py` |
| Guards and advice | `lead_guard.py`, `lidar_lead.py`, `cue*.py` |
| Narration | `narr_*.py`, `n6_*.py` |
| Safety study and re-planning | `risk_*.py`, `targeting_index.py`, `replan_*.py` |

**Documentation:** [system and reproduction](../docs/reports/01_system_and_reproduction.md), [fine-tuning](../docs/reports/03_supervised_finetuning.md), [all reports](../docs/reports/README.md). Rule numbers in code comments (R1–R32, N1–N16, steps A–H) refer to the plans in [`docs/archive/`](../docs/archive/README.md).

**Environment:** `scripts/anvil/pilot_sft/setup_env.sh` and `requirements.txt`.
