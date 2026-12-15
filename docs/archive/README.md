# Archive: plans and logs

Working documents from October to December 2026, kept for their detail: registered rules, per-run settings and dated entries. **They are not maintained.** Some statements were later corrected. Where they disagree with a [report](../reports/README.md) or a [result file](../navsim_eval/results/), use the report or the result file.

| File | What it was | Covered by |
|---|---|---|
| `STATUS.md` | Running log of the work, newest first | All reports |
| `EXPERIMENTS.md` | Design and schedule of the fine-tuning runs; definitions | [03](../reports/03_supervised_finetuning.md), [04](../reports/04_path_generators.md) |
| `PILOT_SFT_LOG.md` | Fine-tuning results as they arrived, with setup notes | [03](../reports/03_supervised_finetuning.md) |
| `HEADS_PLAN.md` | Path-generator study: rules R1–R30 and results | [04](../reports/04_path_generators.md) |
| `STUDY_HISTORY_2026-11-19_to_30.md` | Day-by-day table of that study | [04](../reports/04_path_generators.md) |
| `RL_PLAN.md` | RL, speed step, past frames | [05](../reports/05_rl_speed_and_past_frames.md) |
| `CONTEXT_PLAN.md` | Text advice, guards, reasoner | [06](../reports/06_context_and_collision_guards.md) |
| `NARRATION_PLAN.md` | Narrators N1–N16 | [07](../reports/07_narration.md) |
| `SAFETY_STUDY_PLAN.md` | Safety study and re-planning replay | [08](../reports/08_safety_study_and_replanning.md) |
| `QUANT_BENCH.md` | Quantization benchmark | [03](../reports/03_supervised_finetuning.md) |
| `GAPS.md` | Comparison with claims in published work | — |
| `RESEARCH_DIRECTION.md` | Original direction, novelty notes, decision log | — |
| `ROADMAP.md` | October work plan for the original model | — |
| `NAVSIM_TAILORING.md`, `OBJECT_MOTION.md` | Design notes not carried into the final system | — |
| `CHAT.md`, `INBOX.md` | Unused message files | — |
| `UPSTREAM_MVLAD_AD_README.md` | README of the original project | — |

**Known corrections**
- PDMS in NAVSIM v1.1 gives driving direction a weight of 0. Some entries list it as a cause of zero scores.
- "Hand-annotated" advice lines were written by an AI model.
- The re-planning results in `SAFETY_STUDY_PLAN.md` do not mention that off-road scenes rose in every re-planned run.
- "D4" names two different things: the four-camera-frame model (December) and a path-generator contender (November).
