# WP1 survey draft: NAVSIM methods with a safety component (2026-12-12)

> **Status (2026-12-12): first draft of WP1 (`docs/archive/SAFETY_STUDY_PLAN.md` §4).** It was compiled from papers, READMEs and Hugging Face pages; some pages were read through a summarising fetcher.
> - **Checked again on Hugging Face's API (2026-12-12), V:** AUGUstus (`yuki-hahaha/AUGUstus`: `SFT/`, `RL/stage1_94.0`, `RL/stage2_94.6`); ReCogDrive (`owl10/ReCogDrive-2B-IL`, `-2B-RL`, `-8B-IL`, `-8B-RL`); DiffusionDriveV2 (`diffusiondrivev2_rl.ckpt`, `_sel.ckpt`); GTRS (`Zzxxxxxxxx/gtrs`: `gtrs_dp`, `gtrs_dense_vov`, `gtrs_aug_vov`, `hydra_mdp_vov`); the DriveIK and WAM-Flow repos exist.
> - **Not yet re-read:** the table numbers in rows 24-40. Re-read them before any number is quoted.
> - No checkpoint has been run yet (WP3).


Draft for `docs/research/SAFETY_SURVEY.md`. Public sources only: arXiv, GitHub, Hugging Face (HF), project pages.

## How to read this

- **Marks.**
  - **V:** read in the paper's table or text, or in the repository or HF file listing.
  - **R:** snippet, abstract or secondary source only.
  - **nf:** not found.
  - One mark covers every number in its cell.
- **Where the numbers come from.**
  - The tables were read by four survey passes from arxiv.org/html pages, PDFs, READMEs and HF pages.
  - Some passes went through a page fetcher that summarises the page, so a transcription error is possible.
  - I re-checked three things myself:
    - BeyondDrive Tables 1 and 7;
    - the HF file lists of GTRS and DiffusionDriveV2;
    - the BeyondDrive model zoo.
  - Re-read each row's table before the final `docs/research/SAFETY_SURVEY.md`.
- **Number format:** NC / DAC / TTC / EP / PDMS, on NAVSIM v1 navtest, unless the cell says otherwise. Some papers print EP before TTC; their rows were reordered.
- **"Without":** the paper's own control, i.e. the same model without the safety component. "With": the model with it.
- **Sensors:** cameras / past image frames / lidar. "C" means camera only.

## 1. Main table

| # | Method (arXiv) | Base model | Safety component added | Sensors | Without | With | Table, split | Code | Weights (base / safety) | License | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AUGUstus (2610.16985) | Qwen3.5-2B VLA, flow head, SFT | GRPO. Stage I reward: PDMS. Stage II reward: endpoint + r_safe = mean(TTC, DAC), set to 0 unless NC, DAC, TTC and EP are all > 0 | 3 cams / 4 frames over 2 s / no lidar | SFT 99.0/97.9/96.4/84.2/90.6 V | Stage I 98.6/98.7/96.6/91.4/94.0 V; Stage II 98.9/98.9/97.1/91.9/94.6 V | T7, v1 navtest (T9 says full navtest) | Yes, github.com/haha-yuki-haha/AUGUstus | All 3 stages on huggingface.co/yuki-hahaha/AUGUstus: `SFT/`, `RL/stage1_94.0/`, `RL/stage2_94.6/` (V) | Code Apache-2.0. Weights "other"; the paper says non-commercial academic use (V) | Trained on an in-house 318K h corpus; only evaluation is reproducible. Stage II needs `NUM_INFERENCE_STEPS=3`. The authors say a pure PDMS reward "trades NC/TTC for EP" (V) |
| 2 | DriveIK (2605.21061) | Qwen2.5-0.5B, DINOv3, IK net, SFT | GRPO with PDMS rewards. The terms are not given | 3 cams / image frames nf (4 past ego poses) / no lidar | SFT 99.1/96.2/99.0/83.4/90.3 V; v2 EPDMS 89.3 V (HF) | RFT 99.1/97.8/99.1/85.4/92.2 V; v2 EPDMS 90.6 V (HF) | T1, v1 navtest | Repo github.com/engineerJPark/DriveIK **temporarily closed** (bug notice 2026-12-09, V) | huggingface.co/engineerJPark/DriveIK: `DriveIK_NAVSIM_sft`, `DriveIK_NAVSIM_rft` (V) | Apache-2.0 (V) | SFT EP is 83.4 in T1 but 87.60 in T9. DINOv3 is gated. Running it needs the code back |
| 3 | AR-WAM (2611.21851) | Causal video diffusion transformer (OmniDreams init), SFT | Flow-GRPO with a v1 PDMS reward, or a v2 EPDMS reward | **1 cam / 4 past frames / no lidar** | SFT 99.4/98.2/98.0/84.5/91.5 V | RL-PDMS 99.0/99.3/96.1/90.7/94.0 V; RL-EPDMS 99.3/99.3/97.1/86.6/92.7 V | T2, v1 navtest (also v2 and navhard columns) | No (V) | None | Paper CC BY 4.0 | The text says SFT 91.6, the table 91.5. Cannot be run |
| 4 | AutoVLA (2506.13757) | Qwen2.5-VL-3B, action tokens, SFT | GRPO RFT, reward = PDMS − 0.3·CoT length | 3 cams / 4 frames at 2 Hz / no lidar | SFT 96.89/92.42/88.06/75.82/80.54 V | RFT 98.41/95.64/98.04/81.87/89.11 V | T1, navtest | Yes, github.com/ucla-mobility/AutoVLA | RFT only: huggingface.co/Zewei-Zhou/AutoVLA `AutoVLA_PDMS_89.ckpt` (16.3 GB). **No SFT checkpoint** (V) | Academic Software License (repo badge) | Issue #48: a user got 83.69 with the released checkpoint; the maintainer says CoT must be on. Issue #54 open: checkpoint always uses fast thinking |
| 5 | ReCogDrive (2506.08052) | InternVL3 (2B/8B) + 35M diffusion planner (IL) | DiffGRPO on the planner, PDMS reward, BC term | Front camera at eval (`cam_type=single`, V) / frames nf / no lidar | Text waypoints 97.6/93.1/92.7/79.1/84.1 V; IL planner 98.1/94.7/94.2/80.9/86.5 V | RL 97.9/97.3/94.9/87.3/90.8 V | T3, navtest | Yes, github.com/xiaomi-research/recogdrive | huggingface.co/owl10: ReCogDrive-VLM-2B, -2B-IL, -2B-RL; same for 8B (V) | Apache-2.0 (V) | 1–2 TB hidden-state cache; 8 GPUs for inference; NumPy ≥ 1.26.4. Default `grpo_bc_coeff` 0.1, paper's best 0.001 |
| 6 | Latent TransFuser, LTF (2406.15349) | TransFuser without lidar | Auxiliary detection (frontal ±80°) and BEV-semantic losses (V, code) | 3 cams stitched (l0, f0, r0) / current frame / no lidar | No LTF ablation | 97.4/92.8/92.4/79.0/83.8 V | T1, navtest | Yes, autonomousvision/navsim (branch v1.1) | huggingface.co/autonomousvision/navsim_baselines `ltf/ltf_seed_{0,1,2}.ckpt` (V) | Apache-2.0 | Reference model; seed spread about ±0.5 |
| 7 | TransFuser (2406.15349) | TransFuser | Same auxiliary losses | 3 cams + lidar / current frame | No BEV seg 97.4/90.5/92.2/77.1/81.6 V; no detection 97.8/92.7/92.9/79.2/84.0 V | 97.7/92.8/92.8/79.2/84.0 V | T2, navtest (PDF table garbled; rows mapped in order) | Yes | navsim_baselines `transfuser_seed_{0,1,2}` (V); no ablation checkpoints | Apache-2.0 | One 60° camera (C1): PDMS 80.3 V. navsim issue #35: retraining gave 80.0 |
| 8 | PDM-Closed | Rule planner with ground-truth perception | Not learned (reference) | Privileged | — | 94.6/99.8/86.9/89.9/89.1 V (from Hydra-MDP T1) | Hydra-MDP T1 | In the devkit as the scorer's planner, not as an agent | No weights needed | Apache-2.0 | Hydra-MDP notes possible inconsistent braking in the official implementation |
| 9 | Hydra-MDP (2406.06978) | TransFuser perception + 8192-trajectory vocabulary (imitation) | Distilled PDM sub-score heads + weighted selection | 3 cams + lidar | Imitation only 97.2/89.1/91.6/76.0/80.9 V | Final (W-EP) 98.3/96.0/94.6/78.7/86.5 V | T1, navtest | No official code (NVlabs/Hydra-MDP README only) | Unofficial image-only V2-99 checkpoint in GTRS HF `hydra_mdp_vov.ckpt` (V); no base | Not stated | Distilling only the total PDMS: 80.2 V |
| 10 | Hydra-MDP++ (2503.12820) | ResNet-34 | Rule heads (NC, DAC, TTC, EP, C, TL, DDC, LK) + weighted selection | 3 cams / 2 past frames / no lidar | Without weighting 97.5/92.0/91.8/80.4/85.0 V | With weighting 97.4/96.0/92.8/81.0/86.5 V | T3, navtest | No | None | — | The "without" row's selection is not described |
| 11 | Hydra-NeXt (2503.12030) | TransFuser R34, cam + lidar | Rule teachers, grid-searched weights | 3 cams + lidar | No grid search 98.4/95.9/94.8/80.6/87.2 V | Grid search 98.1/97.7/94.6/81.8/88.6 V | T9 (matches navtest) | github.com/woxihuanjiangguo/Hydra-NeXt | Bench2Drive only; no NAVSIM checkpoint | License file, type nf | — |
| 12 | DiffusionDrive (2411.15139) | TransFuser + truncated diffusion | None explicit (learned confidence head, inherited auxiliary losses) | 3 cams + lidar / current frame | TransFuser 97.7/92.8/92.8/79.2/84.0 V | 98.2/96.2/94.7/82.2/88.1 V | T2, navtest | Yes, hustvl/DiffusionDrive (MIT) | huggingface.co/hustvl/DiffusionDrive `diffusiondrive_navsim_88p1_PDMS` (V) | MIT code; HF metadata Apache-2.0 vs card "non-commercial" (conflict) | Issue #81 open: key mismatch when loading. Retrains give 87.3–87.7 |
| 13 | DiffusionDriveV2 (2512.07745) | DiffusionDrive | Truncated GRPO (collision gives −1 in the advantage) + learned mode selector | 3 cams + lidar | DiffusionDrive 98.2/96.2/94.7/82.2/88.1 V | 98.3/97.9/94.8/87.5/91.2 V | T1, navtest | Yes, hustvl/DiffusionDriveV2 | Base: DiffusionDrive HF. Safety: huggingface.co/hustvl/DiffusionDriveV2 `diffusiondrivev2_rl.ckpt`, `diffusiondrivev2_sel.ckpt` (V, listing checked) | MIT vs Apache-2.0 (conflict) | DiffusionDrive + V2 selector: TTC 92.2, EP 86.8, PDMS 89.1 (T9, V) |
| 14 | WoTE (2504.01941) | TransFuser + 256 anchors | BEV world model + reward model (imitation + 5 PDM sub-scores) for selection | 3 cams + lidar / current frame | No evaluator 96.4/91.5/90.3/76.2/81.0 V (20-epoch ablation) | Full 98.0/94.7/93.4/79.9/85.6 V (20 ep); main 98.5/96.8/94.9/81.9/88.3 V | T3/T4 ablation; T1 main | Yes (Apache-2.0) | Full model only, Google Drive folder 1dIHK8nXkzhIhGCRQOpKibaizwH-7fHqs (V) | Apache-2.0 | Simulation rewards only: NC 96.5, TTC 90.1. Issue #25: EP lower than reported. Issue #27: anchor mismatch. The text says 87.1, the table 88.3 |
| 15 | GoalFlow (2503.05689) | Rectified flow on TransFuser-style fusion (V2-99) | Goal points scored for DAC + trajectory scorer + shadow fallback | 3 cams + lidar / current frame | M0 97.9/94.2/94.2/79.9/85.6 V | M3 98.4/98.3/94.6/85.0/90.3 V | T2, navtest | Yes (Apache-2.0) | Full model only, Google Drive folder 1iWsPwpqM4WaUVVRZU3xIMPdOaJVB2Kub (V) | Apache-2.0 | The goal-score files are needed, or it silently uses dummy goals. Issue #4: retraining gives about 60 |
| 16 | DriveSuprim (2506.06659) | Hydra-MDP++-style scorer | Multi-stage refinement, rotation augmentation, self-distillation | 3 cams / nf / no lidar | v2 EPDMS: base R34 97.2/97.5/96.5/83.1/81.4 V | v2 EPDMS: full R34 97.5/96.5/96.6/88.4/83.1 V | T5, **v2** navtest. v1 full only (T2): R34 89.9, V2-99 92.1, ViT-L 93.5 V | Yes (Apache-2.0) | Full only: huggingface.co/alkaid-2000/DriveSuprim r34/vov/vit (V) | Apache-2.0 | Checkpoints are the v2 models; reaching the v1 numbers is unverified |
| 17 | iPad (2505.15111) | Own (ProFormer, iterative proposals) | Scorer trained on PDM sub-scores + at-fault-agent prediction | 4 cams incl. back / no history (V) / no lidar | No "without scorer" row | Full 98.6/98.3/94.9/88.0/91.7 V | T4 | Yes (Apache-2.0) | Full only, Google Drive folder 1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu | Apache-2.0 | No local scoring script seen (leaderboard pickle) |
| 18 | TrajHF (2503.10434) | Diffusion policy | RLHF (DPGRPO); PDMS reward on NAVSIM | Front images + lidar | No NAVSIM ablation | Single sample 96.3/96.0/91.5/83.1/86.4 V (v2 paper T1) | v2 T1 | No | None | Paper CC BY 4.0 | v1's 94.0 looks like oracle PDMS selection |
| 19 | DIVER (2507.04049) | TransFuser_mmt | GRPO with diversity + safety (obstacle distance) reward | Cam + lidar / nf | Baseline 96.2/95.4/90.7/80.7/85.1 V; no RL 97.6/93.2/92.1/82.1/86.7 V | GRPO 98.5/96.5/94.9/82.6/88.3 V | T7/T10, navtest | No NAVSIM code | None | nf | The safety reward is not isolated from the diversity reward |
| 20 | ZTRS (2510.24108) | GTRS-style scorer, RL only | EPDMS reward (rules as factors) | 1 stitched front image / nf / no lidar | v2: safety-only rewards 98.6/99.3/96.3/**63.3**/EPDMS 72.0 V | v2: full rewards 97.8/99.4/97.0/84.1/EPDMS 85.3 V | T8, **v2 only** | Yes (Apache-2.0) | huggingface.co/Zzxxxxxxxx/ZTRS `ztrs_vov.ckpt` (navhard model) | Apache-2.0 | Clearest "safety reward = slow down" ablation, but on v2 |
| 21 | GTRS (2506.06664) | Diffusion-policy proposals | Rule-distilled scorer selecting among proposals | Scorer: 1 stitched front image; generator also uses back views / no lidar | navhard EPDMS: diffusion policy, random pick 25.6 V | GTRS-Dense 36.7; + vocabulary 43.4 V | T1, **navhard** EPDMS only | Yes, NVlabs/GTRS (Apache-2.0) | huggingface.co/Zzxxxxxxxx/gtrs: `gtrs_dp.ckpt` (base), `gtrs_dense_vov.ckpt`, `gtrs_aug_vov.ckpt`, `hydra_mdp_vov.ckpt` (V, listing checked) | Apache-2.0 | NAVSIM v2 codebase; v1 navtest run untested |
| 22 | DriveDPO (2509.17940) | TransFuser-style + anchors | PDMS-weighted distillation + iterative Safety DPO | 3 cams + lidar / 1.5 s history | Without DPO 97.9/97.3/93.6/84.0/88.8 V | Full 98.5/98.1/94.8/84.3/90.0 V | T4, navtest | No | None | Paper CC BY 4.0 | T3: rule-only supervision 95.3/97.3/88.7/85.9/87.2 V |
| 23 | TISA + MO-DPO (2509.20938) | Autoregressive R34 | Multi-objective DPO with collision/DAC/TTC losers | 3 cams + lidar | 98.0/95.5/93.8/81.1/86.8 V | 98.4/97.6/94.7/84.8/89.8 V | T III, navtest | No | None | — | T II gives EP 84.6 for the same model |
| 24 | SafeDrive (2602.18887) | BEVFormer-M + ProposalNet | Safety evaluation, SWNet, FRNet with safety losses | 3 cams + lidar / 2 past frames | No safety evaluation 98.9/97.1/95.1/83.2/89.1 V | Full 99.5/99.0/97.2/84.3/91.6 V | T4, navtest | Yes, SPA-junghokim/SafeDrive (MIT) | Google Drive phases 1–3; phase 3 = full (V). Whether phase 1/2 = "without" is nf | MIT | 61 collisions out of 12,146 scenes (V) |
| 25 | FIRE-Drive (2611.22297) | DiffusionDrive-style | Risk-aware scorer + bounded refiner | 3 cams stitched + lidar / single frame | + candidate supervision 97.7/97.6/93.0/87.5/90.3 V | Full 98.9/97.5/95.8/87.6/91.5 V | T III, navtest | Yes, Latte00/FIRE-drive (MIT) | Full only, Git LFS checkpoint (V); base = public DiffusionDrive (different training) | MIT | — |
| 26 | ReflectDrive (2509.20109) | LLaDA-V | Inference-time safety-guided reflection (post-processing) | 3 cams / none / no lidar | 96.9/95.4/92.2/79.0/84.8 V | Safety reflection only 98.1/98.9/94.8/84.1/90.3 V | T2, navtest | Repo 404 (V, 2026-12-12) | None | CC BY 4.0 | — |
| 27 | ReflectDrive-2 (2605.04647) | 0.7B masked-diffusion LM (proprietary init) | RL on PDMS (+ AutoEdit, DAC field loss) | 3 cams × 2 frames / no lidar | SFT 97.8/96.7/93.6/82.2/87.7 V | RL 96.3/97.9/88.9/89.3/89.1 V | T6, navtest | No | None | — | RL lowers NC and TTC and raises EP |
| 28 | RefineDrive (2609.35078) | Qwen3.5-4B SFT | GRPO with a "safety-layered" reward | Front cam + ego history / lidar nf | No RL 98.7/96.4/95.9/82.0/88.6 V; PDMS reward 98.2/97.8/94.9/87.2/91.1 V | Safety-layered 98.7/98.2/95.9/87.2/91.7 V | T4, navtest | None found (R) | None | — | Best published control (PDMS reward against safety reward), but cannot be run |
| 29 | AdaThinkDrive (2509.13769) | InternVL3-8B | GRPO: PDMS + endpoint + adaptive-think | Front cam / 3 past poses / no lidar | SFT 98.5/94.4/94.9/79.9/86.2 V; PDMS + format 96.7/95.2/90.7/87.8/88.1 V | Full 98.4/97.8/95.2/84.4/90.3 V | T V, T VI | None found (R) | None | — | — |
| 30 | ELF-VLA (2603.01063) | InternVL3-8B | GRPO (PDMS) + teacher failure feedback | Front cam / 3 past poses | SFT 98.5/95.5/95.3/81.3/87.4 V; GRPO 98.5/96.7/95.4/83.2/89.0 V | 98.9/98.1/96.0/85.3/91.0 V | T3 | README only (V) | None | Apache-2.0 | — |
| 31 | WAM-Diff (2512.11872) | LLaDA-V + LoRA MoE (8.4B) | GSPO with PDMS reward | Front cam / none / no lidar | SFT 98.0/95.5/94.2/80.7/86.6 V | 99.1/98.3/96.5/84.4/91.0 V | T5 | Inference + SFT code; NAVSIM eval and RL "TBD" | huggingface.co/fudan-generative-ai/WAM-Diff; stage not labelled (V) | Not stated | — |
| 32 | WAM-Flow (2512.06112) | Janus-1.5B discrete flow | GRPO, reward NC × DAC × (EP, TTC, C at 5:5:2) | 1 cam / none / no lidar | Without GRPO 98.5/95.1/94.4/81.8/86.7 V | With 99.2/98.3/97.0/82.3/90.3 V; TTC weight raised 99.5/98.3/97.9/80.1/89.7 V | T2, T3 | SFT, inference and eval code; RL "TBD" | huggingface.co/fudan-generative-ai/WAM-Flow; stage not labelled (V) | Apache-2.0 | Raising the TTC weight lowers EP |
| 33 | BeyondDrive / LTFv7 (2605.19771) | LTF* (LTF with tuned training) | Flow-generated hard negatives + repulsive distance loss | Camera only (T1 "C") / frames nf | LTF* 98.2/97.0/94.6/83.0/88.7 V | LTFv7 98.4/97.9/95.0/83.7/89.7 V | T1 navtest (rechecked); T7 S4 vs S6 | Yes, wjl2244/BeyondDrive (Apache-2.0) | Both on Google Drive: LTF* (file 1t49K8OJ…), LTFv7 (1ctVDgZf…); also DiffusionDrive + BD (89.2), WoTE + BD (89.2), MeanFuser + BD (90.3) (V, README) | Code Apache-2.0; paper CC BY-NC-SA | Plug-in gains (T4): DiffusionDrive 88.1 → 89.2, WoTE 88.3 → 89.2 V |
| 34 | READ (2609.12371) | TransFuser, DiffusionDrive, Drive-JEPA | Risk-field loss + post-hoc refinement | Multi-view or front cam / nf | DiffusionDrive 98.15/96.27/94.77/81.19/88.08 V | + READ refinement 98.16/96.51/95.10/82.41/88.43 V | T VI | None found (R) | None | — | Drive-JEPA 89.1 → 90.0 (T I, V) |
| 35 | FeaXDrive2 (2611.34658) | Flow-DiT on Alpamayo 1.5 | Footprint grounding + safety fine-tuning | 3 cams / no lidar | PDMS 86.99, 181 at-fault collisions V | PDMS 88.79, 115 collisions V; final 99.1/96.1/96.3/82.4/88.8 V | Fig. 4 text | None found | None | — | Reports collision counts directly |
| 36 | FeaXDrive (2604.12656) | — | Drivable-area guidance + feasibility GRPO | nf | IL 98.1/97.5/93.6/83.3/88.7 V | RL 98.2/98.3/94.7/84.2/90.0 V | — | None found | None | — | Aimed at DAC |
| 37 | DriveFine (2602.14577) | LaViDa / LLaDA-8B | GRPO + refinement expert | Front cam | SFT 98.0/95.2/94.9/81.6/86.7 V | GRPO 98.3/96.9/95.1/85.1/89.6 V; full 98.6/97.9/95.2/85.5/90.8 V | T4 | README only (V) | None | None | — |
| 38 | Coarse-to-Refine, C2R (2612.04922) | Qwen3-VL-4B | Self-refinement + RLVR on the score | Front cam | SFT EPDMS 88.28 V | RL EPDMS 90.4 V; final 98.8/97.9/95.4/89.0/92.1 V | — (no sub-score ablation found) | Yes (Apache-2.0) | RL only: huggingface.co/MashiroLn/Coarse2Refine `navtrain/`, `simscale/` (V) | Apache-2.0 | No SFT checkpoint |
| 39 | WorldRFT (2512.19133) | — | RFT with a collision reward | Camera only | 97.5/96.0/94.0/80.9/87.0 V | 97.8/96.8/94.0/81.7/87.8 V | — | "Coming soon" (V) | None | — | — |
| 40 | SpanVLA (2604.19710) | 3B VLA | RFT | 3 cams × 4 frames | PDMS 82.1 V | PDMS 90.8 V | — | No | None | — | No sub-scores found |

### What the ablations show (from the table)

- **Explicit safety modules raise NC/TTC and EP together.** These are scorers, refiners, auxiliary losses and DPO: rows 9–17, 22–26, 33, 34. By EP, none shows the slow-everywhere signature. EP is relative to PDM-Closed and is not raw speed, so the slowing curve (WP3) is still needed.
- **RL on a plain PDMS reward often buys EP at the cost of NC and TTC.** Examples: AUGUstus Stage I, AR-WAM RL-PDMS, ReflectDrive-2, RefineDrive (PDMS reward), AdaThinkDrive (PDMS + format).
- **Safety-weighted rewards win back NC/TTC.** Examples: AUGUstus Stage II, AR-WAM RL-EPDMS, RefineDrive (safety-layered). In AR-WAM this costs EP (90.7 → 86.6).
- **Direct slowing evidence:**
  - ZTRS safety-only rewards: EP 63.3 (v2).
  - WAM-Flow with the TTC weight raised: EP 82.3 → 80.1.
  - AR-WAM: the EPDMS reward has lower EP than the PDMS reward.

## 2. Run list

**Selection rule (plan §4):** released weights that run on navtest from the front camera or the model's native sensors. Pairs where both the base and the safety version are released come first.

### A. Base/safety pairs, both weights released

| Pair | Base checkpoint → safety checkpoint | Sensors | Reported gap (V) | Readiness |
|---|---|---|---|---|
| P1 AUGUstus | `SFT/` → `RL/stage1_94.0/` (PDMS reward) → `RL/stage2_94.6/` (safety reward) | 3 cams × 4 frames, C | 90.6 → 94.0 → 94.6 | Code and weights out; a history model (tests the paradigm boundary) |
| P2 ReCogDrive | `-2B-IL` → `-2B-RL` (and 8B: `-8B-IL` → `-8B-RL`); text-waypoint VLM as a third point | Front camera, C | 86.5 → 90.8 (2B) | Code and weights out; large cache (1–2 TB) |
| P3 BeyondDrive (LTF) | LTF* → LTFv7 | Camera only | 88.7 → 89.7 | Code and weights out (Google Drive) |
| P4 DiffusionDrive → V2 | `diffusiondrive_navsim_88p1_PDMS` → `diffusiondrivev2_rl` / `_sel` | 3 cams + lidar (native) | 88.1 → 91.2 | Code and weights out; DiffusionDrive load-key issue #81 |
| P5 GTRS | `gtrs_dp` (no scorer) → `gtrs_dense_vov` / `gtrs_aug_vov` | Camera only (scorer); generator uses more views | navhard EPDMS 25.6 → 41.7 / 42.1 | v2 codebase; models built for navhard; v1 navtest run unverified |
| P6 DriveIK | `DriveIK_NAVSIM_sft` → `DriveIK_NAVSIM_rft` | 3 cams, C | 90.3 → 92.2 | **Blocked:** code repo closed for a bug fix since 2026-12-09 |

Cross-release pairs: the base comes from the original authors, the safety version from another group.
- P7: DiffusionDrive → DiffusionDrive + BeyondDrive (88.1 → 89.2).
- P8: WoTE → WoTE + BeyondDrive (88.3 → 89.2).
- Weaker: DiffusionDrive → FIRE-Drive (91.5). FIRE-Drive is retrained, not fine-tuned from the released checkpoint.

### B. Single checkpoints

Each gets its own slowing curve and targeting index against a slowed copy of itself.
- AutoVLA RFT (3 cams × 4 frames, C).
- WoTE (cams + lidar).
- GoalFlow (cams + lidar).
- iPad (4 cams, C).
- SafeDrive (cams + lidar, 2 past frames).
- FIRE-Drive (cams + lidar).
- DriveSuprim R34 / V2-99 / ViT-L (C, v2 models).
- ZTRS (C, navhard model).
- Hydra-MDP image-only (C, from the GTRS HF repo).
- WAM-Flow (1 cam, C).
- WAM-Diff (1 cam, C; NAVSIM eval code TBD).
- C2R (front cam, C; RL only).
- MeanFuser + BeyondDrive (90.3).

### C. References

- LTF and TransFuser, 3 seeds each, from navsim_baselines.
- Ego-status MLP.
- PDM-Closed: rule planner, privileged perception, runs in the devkit.

### Counts

- **Weights released:** 21 of the 40 methods (excluding PDM-Closed, which needs no weights).
  - 14 of them are camera only.
  - 4 run from a single front camera: ReCogDrive, WAM-Flow, WAM-Diff, C2R.
- **Pairs with both weights released:**
  - 6 within one release (P1–P6); P6 is blocked until DriveIK's code returns.
  - 2 more across releases (P7, P8).
- **Decision point 1 (plan §5, at least 4 runnable methods):** met.

## 3. Could not be verified

- **Weights.** No Google Drive checkpoint was downloaded or run; only the README links were seen. Nothing here confirms that any checkpoint reproduces its reported score on our navtest setup; that is WP3.
- **Code and weights.** These were not found and may exist elsewhere:
  - AR-WAM: no code or weights; the paper links none.
  - None found: RefineDrive, AdaThinkDrive, READ, TrajHF, DriveDPO, TISA, FeaXDrive 1/2, WorldRFT, SpanVLA.
  - DIVER: none for NAVSIM.
  - ReflectDrive: repo 404.
  - ELF-VLA and DriveFine: README only.
  - Hydra-MDP and Hydra-MDP++: no official release.
- **WAM-Flow and WAM-Diff:** the HF weights do not say whether they are the SFT or the RL stage.
- **GTRS, DriveSuprim and ZTRS:** these checkpoints are NAVSIM v2 / navhard models. Whether they run and score as expected on v1 navtest is untested.
- **SafeDrive:** whether its phase 1/2 checkpoints are a usable "without safety" model is nf.
- **Past image frames:** nf for DriveIK, ReCogDrive, DriveSuprim, ZTRS, GTRS, DIVER, TrajHF, BeyondDrive LTF*, READ.
- **Camera counts:** nf for DIVER, TrajHF and FeaXDrive.
- **In-paper inconsistencies:**
  - DriveIK: SFT EP 83.4 vs 87.60.
  - AR-WAM: SFT 91.5 vs 91.6.
  - WoTE: 88.3 vs 87.1.
  - TISA: EP 84.8 vs 84.6.
  - ReCogDrive: SFT 82.4 vs 83.3.
  - AUGUstus: SFT TTC 96.4 vs 96.5.
- **NAVSIM TransFuser auxiliary-loss ablation (T2):** read from a garbled PDF table; the row mapping is inferred.
- **Hydra-MDP:** that the imitation-only row uses the same backbone is inferred, not stated.
- **Licenses:** missing for Hydra-MDP, DIVER, WAM-Diff and the AutoVLA HF card. DiffusionDrive and DiffusionDriveV2 state conflicting licenses.
- **Not checked:** FSDrive, Poutine, DriveAgent-R1, AlphaDrive.
- **Not found:** TrajGRPO, ReAL-AD, World4RL.
- **Re-read before quoting:** rows from the summarised fetches (rows 24–40 especially). I re-checked only BeyondDrive Tables 1 and 7.
