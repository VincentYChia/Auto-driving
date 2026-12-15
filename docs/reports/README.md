# Reports

Close-out reports of the 0.8B single-camera driving work, 2026-12-15. For the short version, read the [results summary](../RESULTS_SUMMARY.md).

| Report | Content |
|---|---|
| [01 System and reproduction](01_system_and_reproduction.md) | The system in use, its weights, and the commands that rebuild it |
| [02 Data and evaluation](02_data_and_evaluation.md) | Training sets, prompt format, splits, the NAVSIM protocol and its checks |
| [03 Supervised fine-tuning](03_supervised_finetuning.md) | Every fine-tuning run of the 0.8B and 2B models; quantization |
| [04 Path generators](04_path_generators.md) | Masked diffusion, DDIM, flow matching, anchored diffusion, regression; RL; selectors; averaging |
| [05 RL, speed and past frames](05_rl_speed_and_past_frames.md) | The 94% speed step, collision-aware RL, RL on the whole model, four camera frames |
| [06 Context and collision guards](06_context_and_collision_guards.md) | Text advice, camera probes, the lidar guard, the reasoner |
| [07 Narration](07_narration.md) | Explaining the plan, and testing whether the stated reason is true |
| [08 Safety study and re-planning](08_safety_study_and_replanning.md) | Slowing test, risk probe, re-planning replay, literature survey |
| [09 Operations and handoff](09_operations_and_handoff.md) | Machines, environments, storage, traps, open items |

**Where numbers come from:** one JSON per result in [`../navsim_eval/results/`](../navsim_eval/results/). A number marked † has no result file and comes from a plan or log in the archive.

**Other references**
- [Every trained model](../../pilot_sft/MODELS.md), with hashes
- [NAVSIM runbook](../navsim_eval/RUNBOOK.md)
- [Training-data documents](../training_data/README.md)
- [Literature notes](../research/) and the [safety survey](../research/SAFETY_SURVEY.md)
- [Archive](../archive/README.md) of plans and logs
