# How RL and preference optimization change collisions (NC) on NAVSIM (state 2026-12-02)

**Tags.**
- **V**: read in the paper's own table or text, in the arXiv HTML version named below. Everything was read this session, or in the two earlier local notes (`rivals_after_rl_2026-11-26.md`, `rl_for_diffusion_heads.md`).
- **R**: abstract or search snippet only.
- **D**: derived here, with the arithmetic shown.

**Conventions.**
- PDMS means NAVSIM v1 navtest unless a line says otherwise. "Single sample" means one output, with no best-of-N, oracle or external scorer.
- NC is a per-scene multiplier with values {0, ½, 1}; ½ is a static-object collision ([SafeDrive Tab. 7](https://arxiv.org/html/2602.18887v2), V). So 100 − NC slightly overstates the share of scenes with NC = 0.
- navtest has 12,146 scenes ([SafeDrive abstract](https://arxiv.org/html/2602.18887v2); [AMPT Tab. 11](https://arxiv.org/html/2608.30122v1), V), so 1 NC point ≈ 121 scenes (D: 12,146 × 0.01).

## Takeaway

1. **RL raises PDMS mainly through EP and DAC; NC is the stickiest sub-score.** In the 16 VLA models of table sections A and B, the RL stage moved NC by −0.5 to +2.1 (final methods; D). Plain PDMS-reward RL often leaves NC flat or lower (ReCogDrive −0.2, AdaThinkDrive −0.5, DriveWLA −0.1, EponaV2 0.0). Our flat NC fits this pattern.
2. **Head-only RL on a frozen VLM moves NC by −0.2 to +0.4** (median −0.05, n = 6: ReCogDrive, AMPT, Qwen-Drive-1.0, DriveWLA, EponaV2, SafeAlign-VLA; D).
   - Whole-model RL, where the VLM emits the actions, moves NC by −0.5 to +2.1 (median +0.55, n = 10; D).
   - The large whole-model gains all start from weak SFT NC: AutoVLA 96.89 → 98.41, SpanVLA 97.5 → 99.6, NoRD 96.45 → 97.56.
   - From SFT NC ≥ 98.0, whole-model RL has a median of only +0.3 (n = 7; D).
   - No paper compares VLM-RL against head-RL on one model, so this is cross-paper evidence and confounded.
3. **Collision-specific reward edits give small, ablated NC gains (+0.3 to +0.9).**
   - A collision-only reward: +0.3 in WorldRFT, 0.0 in CoIRL-AD.
   - "Collision → advantage −1, other advantages clamped ≥ 0" (DiffusionDriveV2): +0.4.
   - Feasibility-first credit (AMPT): +0.3/+0.4. Against scalar GRPO it nets 26 repaired scenes out of 165 collision-only failures.
   - Safety DPO (DriveDPO): +0.6.
   - Clearance-based safety reward (DIVER): +0.9 from 97.6.
   - Every positive case changes **credit assignment or pairs**. No paper shows that a scalar collision penalty added to PDMS helps, which fits our null result.
4. **Algorithm and reward choices can lower NC sharply.**
   - Std-normalized GRPO: NC 96.45 → 91.89 (−4.56). Dr. GRPO on the same model gives +1.11 (NoRD).
   - PDMS + format reward only: NC 98.9 → 96.7 (−2.2). Adding an endpoint-to-GT reward restores it to 98.3 (AdaThinkDrive).
   - PPO against a learned reward model: −1.4 on navhard (IRL-VLA).
   - RL-only training with no imitation: −0.7 against imitation (ZTRS).
5. **NC at the top, single sample, ~90–92 PDMS.**
   - Highest NC: SpanVLA 99.6 (90.8), WAM-Flow 99.2, DriveWLA, WAM-Diff and DriveWorld-VLA 99.1, R2SE 99.0.
   - The 16 RL/PO-trained single-sample models at 90–92 PDMS have a median NC of 98.6 (D). **Our 98.10 would rank second-lowest**; only ReCogDrive is lower at 97.9.
   - Best non-RL: SafeDrive 99.5, with 61 of 12,146 scenes colliding (0.5%). It uses an explicit pairwise ego–agent collision scorer and LiDAR.
6. **What closing the gap is worth.** Going from 98.1 to 99.1 NC means ~121 fewer collision scenes. That is ≈ +0.9 PDMS if the repaired scenes score at our average. D: 90.94 × 99.1/98.1 = 91.87. This is an upper-ish estimate, because repaired scenes are hard ones.
7. **TTC is the sub-score that tracks longitudinal (rear-end) caution.**
   - Whole-model RL raised TTC by up to +10.0 (AutoVLA) and +4.4 (SpanVLA); the median is +1.6.
   - Head-only RL raised TTC by −0.3 to +1.8 (median +0.55).
   - At a matched start (SFT NC ≥ 98) the whole-model median is +0.7, so this difference is mostly a starting-point effect (D).

## Evidence table: NC (and DAC/EP/TTC) before → after the RL/PO stage, navtest, single sample

Δ = after − before (D). "Scope" is what RL or preference training updates.

| Method (arXiv, version read) | Scope of RL/PO | Algorithm | Reward / collision technique | PDMS before → after | **NC before → after (Δ)** | DAC | EP | TTC | Extras at test time | Tag |
|---|---|---|---|---|---|---|---|---|---|---|
| **A. Whole model: VLM emits actions** | | | | | | | | | | |
| AutoVLA 2506.13757v3 | Qwen2.5-VL-3B, LoRA r=8, vision frozen | GRPO (GRFT), KL 0.04 | PDMS − CoT-length penalty | 80.54 → 89.11 | 96.89 → 98.41 (**+1.52**) | 92.42 → 95.64 | 75.82 → 81.87 | 88.06 → 98.04 (+9.98) | none (best-of-N 92.12, NC 99.14) | V |
| SpanVLA 2604.19710v2 | VLM token policy (LoRA, G=64) | NR-RFT = GRPO + advantage correction | PDMS (positive-only data on NAVSIM) | 82.1 → 90.8 | 97.5 → 99.6 (**+2.1**) | 90.8 → 99.1 | 76.9 → 81.1 | 93.7 → 98.1 (+4.4) | none (best-of-6 93.3, NC 99.8) | V |
| WAM-Diff 2512.11872v1 | whole 8.4B masked-diffusion VLA | GSPO, G=3 | PDMS-type; ablations keep one weighted term | 86.6 → 91.0 | 98.0 → 99.1 (**+1.1**) | 95.5 → 98.3 | 80.7 → 84.4 | 94.2 → 96.5 (+2.3) | CFG on before and after | V |
| WAM-Flow 2512.06112v2 | whole Janus-1.5B discrete-flow VLA | GRPO, G=3 | (NC×DAC) × EP:TTC:C at 5:5:2 | 86.7 → 90.3 | 98.5 → 99.2 (**+0.7**) | 95.1 → 98.3 | 81.8 → 82.3 | 94.4 → 97.0 (+2.6) | none | V |
| DriveFine 2602.14577v1 | 8B dLLM generation expert | GRPO (mean-only advantage, clip, KL) | PDMS | 86.7 → 89.6 | 98.0 → 98.3 (**+0.3**) | 95.2 → 96.9 | 81.6 → 85.1 | 94.9 → 95.1 | none (with RL refiner: NC 98.6, PDMS 90.8) | V¹ |
| Curious-VLA 2603.06049v1 | Qwen2.5-VL-3B, text waypoints (full vs LoRA not stated) | GRPO, G=8, ADAS sampling | focal-rescaled PDMS (SDR) | 87.6 → 90.3 | 98.3 → 98.4 (**+0.1**) | 95.1 → 96.9 | 86.5 → 88.5 | 97.6 → 97.9 | none | V |
| AdaThinkDrive 2509.13769v2 | InternVL3-8B, text (scope not stated) | GRPO | PDMS + format + endpoint + adaptive-think | 87.5 → 90.3 | 98.9 → 98.4 (**−0.5**) | 95.3 → 97.8 | 80.6 → 84.4 | 96.0 → 95.2 | none | V |
| ELF-VLA 2603.01063v1 | InternVL3-8B (no LoRA stated) | GRPO + teacher-corrected samples injected (Qwen3-VL-32B) | PDMS + format | 87.4 → 91.0 | 98.5 → 98.9 (**+0.4**); plain GRPO 98.5 (0.0) | 95.5 → 98.1 | 81.3 → 85.3 | 95.3 → 96.0 | none stated | V |
| NoRD 2602.21172v2 | Qwen2.5-VL-3B, token codebook | Dr. GRPO vs GRPO, G=8 | PDMS | 76.66 → 85.62 | 96.45 → 97.56 (**+1.11**); GRPO: 91.89 (**−4.56**) | 86.37 → 94.92 | 71.58 → 79.30 | 90.37 → 93.53 (GRPO: 80.13) | none | V |
| ExploreVLA 2604.02714v1 | VLA (scope not checked) | GRPO | PDMS (+ world-model uncertainty bonus, "safety-gated") | 88.50 → 90.36 | 98.74 → 98.81 (**+0.07**); PDMS-only 98.82 | 96.25 → 97.88 | 82.27 → 83.53 | 95.67 → 96.66 | none (best-of-6: NC 99.4) | V |
| **B. Head only: VLM or backbone frozen** | | | | | | | | | | |
| ReCogDrive 2506.08052v2 | DiT planner (VLM frozen: inferred) | DiffGRPO + BC | plain PDMS | 86.5 → 90.8 | 98.1 → 97.9 (**−0.2**) | 94.7 → 97.3 | 80.9 → 87.3 | 94.2 → 94.9 | none | V (scope R) |
| AMPT 2608.30122v1 | ReCogDrive-2B diffusion planner; InternVL3-2B fixed | FF-PGRPO (feasibility-first Pareto GRPO), 16 rollouts/scene | infeasible: −λ_unsafe + min(Â,0); positive only if feasible, on the Pareto front and not regressing vs scene reference | 86.5 → 91.0 (full 91.4) | 98.1 → 98.4 (**+0.3**); full 98.53 (+0.43) | 94.7 → 98.0 | 80.9 → 85.93 | 94.2 → 95.8 | none (task-vector merge; single policy) | V |
| Qwen-Drive-1.0 2609.00111v1 | 32-layer DiT planning expert; Qwen3.5-4B frozen | group-relative PG (std-normalized), G=8 | PDMS (EP:TTC:C at 6:4:2) + 2 × ADE term | 88.2 → 90.7 | 98.4 → 98.6 (**+0.2**) | 96.6 → 98.2 | 82.4 → 84.8 | 94.7 → 95.9 | none (best-of-6 NC 98.8) | V |
| DriveWLA 2610.17903v1 | action-branch LoRA r16; VLM and world expert frozen | Flow-GRPO, factorized advantage | NC/DAC/EP/TTC/C standardized in group, weights 2/2/5/5/2 | 90.8 → 92.3 | 99.2 → 99.1 (**−0.1**) | 97.7 → 98.8 | 84.0 → 86.4 | 97.2 → 97.0 | none | V |
| EponaV2 2605.14696v1 | planner only | Flow-GRPO-style | rollout-vs-GT discrepancy (no PDMS) | 89.4 → 90.4 | 98.6 → 98.6 (**0.0**) | 97.3 → 97.9 | 83.6 → 84.8 | 95.3 → 95.7 | none | V |
| SafeAlign-VLA 2605.19524v1 | attention-pool + MLP action head; ViT and LLM frozen | anchor-based GRPO + failure feedback | positive/negative anchors from CSP (negatives: TTC_min < 2.0 s) | 88.3 → 89.1 (from 87.8 base SFT) | after CSP-SFT 98.8 → 98.6 (**−0.2**); vs base SFT 98.2 → 98.6 (+0.4) | 96.8 → 97.2 | 80.4 → 81.7 | 98.4 → 98.1 | none | V |
| **C. Planners without a VLM** | | | | | | | | | | |
| DiffusionDriveV2 2512.07745v1 | truncated-diffusion planner (ResNet-34) | intra-anchor + inter-anchor truncated GRPO | **collision → A = −1; other A clamped to max(0, A)** | 89.1 → 91.2 (both with selector) | 97.2 → 98.3 (**+1.1**); vs DiffusionDrive without selector 98.2 (+0.1); truncation ablation 97.7 → 98.1 (+0.4) | 97.0 → 97.9 | 86.8 → 87.5 | 92.2 → 94.8 | learned mode selector | V |
| DriveDPO 2509.17940v1 | anchor-softmax policy (8,192 anchors) | **Safety DPO**, β=0.1 | rejected = anchor near human with PDMS < 0.3 | 88.8 → 90.0 | 97.9 → 98.5 (**+0.6**); vanilla pairs 98.4, distance pairs 98.1 | 97.3 → 98.1 | 84.0 → 84.3 | 93.6 → 94.8 | none | V |
| R2SE 2506.09800v1 | Hydra-MDP scorer model + adapters | GRPO-Cost + GRPO-RL on hard cases + expansion | hard-case allocation (details not read) | 87.0 → 91.6 | 98.1 → 99.0 (**+0.9**); GRPO-Cost alone 98.7 (+0.6) | 95.3 → 97.9 | 81.8 → 86.8 | 93.9 → 96.4 | internal scorer selection | V (method R) |
| DIVER 2507.04049v4 | diffusion planner (TransFuser-mmt) | GRPO (vs PPO) | **clearance safety reward** (−fraction of points with D_safe < d_thresh) + diversity | 86.7 → 88.3 | 97.6 → 98.5 (**+0.9**); PPO 98.1; adding a PDMS term gives 98.9 | 93.2 → 96.5 | 82.1 → 82.6 | 92.1 → 94.9 | none | V |
| WorldRFT 2512.19133v1 | latent world-model planner | GRPO | **collision-only reward**: −1 if collision, else 0 | 87.0 → 87.8 | 97.5 → 97.8 (**+0.3**) | 96.0 → 96.8 | 80.9 → 81.7 | 94.0 → 94.0 | none | V |
| CoIRL-AD 2510.12560v1 | WoTE + RL actor in latent world model | competitive IL/RL actors | r_imi + **r_col = 1 − collision** | 87.9 → 88.2 | 98.6 → 98.6 (**0.0**) | 96.4 → 96.8 | 81.1 → 81.0 | 95.3 → 95.5 | none | V |
| PaIR-Drive 2603.13842v1 | RL sampler running in parallel with an IL head | GRPO, G=15 | PDMS | 84.0 → 89.7 (TransFuser) | 97.7 → 99.1 (+1.4) **with learned reward-model selection**; sequential IL→GRPO: 98.0 (+0.3) | 92.8 → 96.1 | 79.2 → 88.1 | 92.8 → 98.2 | reward-model selection; Comfort 100 → 93.1 | V |
| ZTRS 2510.24108v1 (v2 metrics) | whole scorer model, RL only | likelihood PG, EPDMS − baseline | EPDMS | EPDMS 86.2 (IL) vs 85.3 (RL) | 98.5 (IL) vs 97.8 (RL) (**−0.7**) | 98.7 vs 99.4 | 88.5 vs 84.1 | 98.2 vs 97.0 | none | V |
| IRL-VLA 2508.06571v3 (navhard, one-stage) | VLA with diffusion planner | PPO against learned reward world model | predicted EPDMS sub-scores | EPDMS 74.4 → 74.9 | 98.3 → 96.9 (**−1.4**) | 92.4 → 91.3 | 83.9 → 96.2 | 97.1 → 96.2 | none | V |
| TrajHF 2503.10434v2 | DDPM diffusion policy | GRPO-RLHF | human-preference reward model | no pre-RL row → 86.4 | 96.3 after (no before) | 96.0 | 83.1 | 91.5 | none | V |
| **D. Test-time or non-RL safety references** | | | | | | | | | | |
| ReflectDrive 2509.20109v1 | none (inference only) | – | **safety-guided regeneration** (rule check, constant-velocity agents) | 84.8 → 90.3 (safety only) / 91.1 | 96.9 → 98.1 (**+1.2**); full 97.7; GT agents 99.7 | 95.4 → 98.9 | 79.0 → 84.1 | 92.2 → 94.8 | yes (≤10 rounds) | V |
| SafeDrive 2602.18887v2 | not RL | – | sparse-world agents + **pairwise ego–agent NC prediction** | 88.6 (DiffusionDrive head) → 91.6 | 98.8 → 99.5 (**+0.7**); pairwise NC alone 99.2 → 99.5 | 96.3 → 99.0 | 82.3 → 84.3 | 95.8 → 97.2 | proposal scoring inside the model; camera + LiDAR | V |
| NegWAM 2611.08111v1 (v2.2 navtest) | not RL: offline near-expert negatives | flow matching + repulsion loss | repulsive anchors + rider tokens | EPDMS 92.2 → 93.3 | 98.4 → 98.1 (**−0.3**) | 96.7 → 98.4 | – | – | none | V |
| MTDrive 2601.22930v1 | whole VLM (mtGRPO) | multi-turn GRPO | PDM feedback per turn | – → 91.1 | 97.5 (constant-velocity feedback setting) | 98.2 | 90.6 | 91.8 | yes (multi-turn simulator feedback) | V |

¹ DriveFine Tab. 4 has no parsed header. The column order (NC, DAC, TTC, C, EP) is inferred because its final row matches DriveFine's Tab. 1 row.

Group arithmetic (D):
- **Whole-model ΔNC** (A, final method vs its SFT): +1.52, +2.1, +1.1, +0.7, +0.3, +0.1, −0.5, +0.4, +1.11, +0.07. Mean +0.69, median +0.55.
  - Subset with SFT NC ≥ 98.0 (WAM-Diff, WAM-Flow, DriveFine, Curious, AdaThink, ELF, ExploreVLA): median +0.3.
- **Head-only ΔNC** (B): −0.2, +0.43, +0.2, −0.1, 0.0, −0.2. Mean +0.02, median −0.05. All six start at NC ≥ 98.1.
- **ΔTTC**: whole-model median +1.6 (10 values) against head-only median +0.55 (6 values: +0.7, +1.8, +1.2, −0.2, +0.4, −0.3). For the matched-start whole-model subset the median is +0.7.

### Strongest single-sample models (~90–92 PDMS, navtest v1): NC

| Model | PDMS | NC | DAC | TTC | RL? | Source, tag |
|---|---|---|---|---|---|---|
| DriveWLA | 92.3 | 99.1 | 98.8 | 97.0 | head (Flow-GRPO) | [2610.17903v1 Tab. 1](https://arxiv.org/html/2610.17903v1) V |
| SafeDrive (camera + LiDAR) | 91.6 | 99.5 | 99.0 | 97.2 | no | [2602.18887v2 Tab. 1](https://arxiv.org/html/2602.18887v2) V |
| R2SE | 91.6 | 99.0 | 97.9 | 96.4 | yes (scorer model) | [2506.09800v1 Tab. I](https://arxiv.org/html/2506.09800v1) V |
| SimWAM | 91.5 | 98.4 | 98.7 | 95.5 | not checked | DriveWLA Tab. 1, V (as listed there) |
| AMPT | 91.4 | 98.5 | 98.0 | 96.0 | head | [2608.30122v1](https://arxiv.org/html/2608.30122v1) V |
| DriveWorld-VLA | 91.3 | 99.1 | 98.2 | 96.1 | not checked | DriveWLA Tab. 1, V (as listed there) |
| DiffusionDriveV2 | 91.2 | 98.3 | 97.9 | 94.8 | yes, plus selector | V |
| SGDrive | 91.1 | 98.6 | 97.8 | 96.2 | not checked | DriveWLA Tab. 1, V (as listed there) |
| WAM-Diff (with CFG) | 91.0 | 99.1 | 98.3 | 96.5 | whole | V |
| ELF-VLA | 91.0 | 98.9 | 98.1 | 96.0 | whole | V |
| **Ours** | **90.94** | **98.10** | – | – | head (Dr. GRPO + BC) | (context) |
| SpanVLA v2 | 90.8 | **99.6** | 99.1 | 98.1 | whole | V |
| ReCogDrive | 90.8 | 97.9 | 97.3 | 94.9 | head | V |
| DriveFine (with refiner) | 90.7 | 98.6 | 97.9 | 95.2 | whole | V |
| Qwen-Drive-1.0-RL | 90.7 | 98.6 | 98.2 | 95.9 | head | V |
| ExploreVLA / EponaV2 | 90.4 / 90.4 | 98.8 / 98.6 | 98.4 / 97.9 | 96.5 / 95.7 | whole? / head | V |
| ReWorld | 90.4 | 99.1 | 98.2 | 97.7 | no (R: abstract says no post-training) | DriveWLA Tab. 1, V; [snippet](https://arxiv.org/abs/2606.27504) R |
| WAM-Flow / AdaThinkDrive / Curious-VLA | 90.3 each | 99.2 / 98.4 / 98.4 | 98.3 / 97.8 / 96.9 | 97.0 / 95.2 / 97.9 | whole | V |
| DriveVLA-W0 (anchors) | 90.2 | 98.7 | 99.1 | 95.3 | no | V |
| DriveDPO | 90.0 | 98.5 | 98.1 | 94.8 | DPO | V |

The median NC of the 16 RL/PO-trained rows (excluding the "not checked" and no-RL rows) is 98.6 (D, sorted list: 97.9, 98.3, 98.4, 98.4, 98.5, 98.5, 98.6 ×3, 98.8, 98.9, 99.0, 99.1, 99.1, 99.2, 99.6). Oracle best-of-6 NC reaches 99.1–99.8: AutoVLA 99.14, AdaThinkDrive 99.1, DriveFine 99.3, ExploreVLA 99.4, SpanVLA 99.8 (V). So better candidates almost always exist.

### NAVSIM v2 (EPDMS) and navhard NC where reported

- **navtest, EPDMS metric, before → after RL:**
  - SpanVLA 96.4 → 97.4 (+1.0).
  - PaIR-Drive table, TransFuser 97.2 → sequential GRPO 98.0 (+0.8); → PaIR with reward-model selection 99.1.
  - DiffusionDriveV2 97.7, against its baseline DiffusionDrive at 98.2 (−0.5, RL + selector). Its own paper gives EPDMS 85.5; later tables using the corrected evaluator give 87.5.
  - All V: [SpanVLA Tab. S2](https://arxiv.org/html/2604.19710v2), [PaIR-Drive Tab. 4](https://arxiv.org/html/2603.13842v1), [DiffusionDriveV2 Tab. 2](https://arxiv.org/html/2512.07745v1), [DriveWLA Tab. 2](https://arxiv.org/html/2610.17903v1).
- **navtest, EPDMS metric, after RL only:** DriveFine 98.7, WAM-Diff 99.0, ELF-VLA 98.9, ExploreVLA 98.8, Curious-VLA 98.4, ZTRS 97.8 (V2-99) / 98.2 (ViT-L) (V).
- **navhard two-stage, stage 1 / stage 2 NC (EPDMS):**
  - ZTRS V2-99: 98.9 / 91.1 (45.5).
  - SpanVLA post-RFT: 98.4 / 86.9 (40.1); with NR data: 99.1 / 89.8 (40.8).
  - DriveFine: 97.6 / 82.1 (41.0). ReCogDrive: 97.1 / 78.2 (37.8).
  - EponaV2: 97.3 / 83.6 (36.1). DIVER: 96.4 / 86.4 (26.8).
  - NegWAM (not RL): stage-2 NC 79.5 → 79.2, EPDMS 37.7 → 40.4.
  - All V. **No paper reports navhard NC before and after RL.**

## Per-paper notes

### A. Whole-model RL

- **AutoVLA** ([2506.13757v3](https://arxiv.org/html/2506.13757v3), V).
  - GRFT is GRPO with KL β = 0.04, lr 3e-5 and 6,000 steps; LoRA r = 8 with the vision encoder frozen.
  - Reward: PDMS − 0.3 × CoT-length penalty. The 89.11 is the "best-performing" checkpoint.
  - Table 1 calls NC "Collision". RL's largest sub-score jump is TTC, +9.98 (D), which is the longitudinal-caution signal.
- **SpanVLA** ([2604.19710v2](https://arxiv.org/html/2604.19710v2), V).
  - RL "update[s] the VLM token policy". NAVSIM uses positive-only data. A flow-matching action bridge decodes actions.
  - It has the highest single-sample NC found (99.6), from the weakest SFT start (97.5).
  - v1 (Apr 2026) reported NC 99.1 at 90.3 (as listed in [Qwen-Drive Tab. 6](https://arxiv.org/html/2609.00111v1), V).
- **WAM-Diff** ([2512.11872v1](https://arxiv.org/html/2512.11872v1), V).
  - Reward ablation (Tab. 6): keeping only the TTC term gives NC 99.1 and PDMS 90.7; only Comfort gives 99.0 and 90.6; only EP gives **98.6** and 90.3; the full reward gives 99.1 and 91.0.
  - So an EP-only reward costs 0.5 NC (D).
  - G = 2 gives NC 98.4 and G = 3 gives 99.1. CFG is on throughout.
  - The nuScenes open-loop collision rate is 0.11%.
- **WAM-Flow** ([2512.06112v2](https://arxiv.org/html/2512.06112v2), V).
  - EP:TTC:C weight ablation: **5:20:2 gives NC 99.5 and TTC 97.9, but EP 80.1 and PDMS 89.7**; 5:5:2 gives 99.2, 97.0, 82.3 and 90.3. Up-weighting TTC 4× buys +0.3 NC at −2.2 EP and −0.6 PDMS (D).
  - G = 2 gives NC 99.4 but PDMS 89.2.
- **DriveFine** ([2602.14577v1](https://arxiv.org/html/2602.14577v1), V): GRPO gives +0.3 NC. The RL-trained refiner adds +0.3 more (98.6). The score-based-RFT variant DriveFine* reaches NC 98.8 at 91.8, and best-of-6 reaches 99.3.
- **Curious-VLA** ([2603.06049v1](https://arxiv.org/html/2603.06049v1), V).
  - The diversity-oriented SFT (DE+CoT+SN) already lifts NC 97.7 → 98.3. RL adds only +0.1.
  - The "Human Difficulty" sampling ablation collapses to NC 73.9 / PDMS 35.2, a failure case for difficulty-based sampling.
- **AdaThinkDrive** ([2509.13769v2](https://arxiv.org/html/2509.13769v2), V).
  - Tab. VII, reward ablation, all RL: PDMS + format only gives **NC 96.7, TTC 90.7, EP 87.8** (PDMS 88.1). Adding the endpoint reward gives NC 98.3; adding the adaptive-think reward gives 98.4.
  - So a GT-anchored endpoint term was what kept the PDMS-reward RL from trading collisions for progress (+1.6 NC, D).
  - Pre-RL NC was 98.9, so even the final model loses 0.5.
- **ELF-VLA** ([2603.01063v1](https://arxiv.org/html/2603.01063v1), V).
  - Targets groups where "all explored actions yield a zero-value driving score". Rollouts below a threshold s = 0.8 get structured teacher feedback, and the corrected samples are injected into the GRPO batch.
  - Tab. 3 NC by method: SFT 98.5, GRPO 98.5, GT-GRPO 98.1, Rule-GRPO 98.3, ELF 98.9.
  - Curated 24k RL data gives NC 98.9; all 85k gives 98.5; random 24k gives 98.4.
  - GRPO settings: lr 2e-6, 8 generations, temperature 1.2, 32 × H20.
- **NoRD** ([2602.21172v2](https://arxiv.org/html/2602.21172v2), V).
  - Same model, same data: GRPO lowers NC −4.56 and TTC −10.24 while raising EP +8.48 (D). Dr. GRPO, which only subtracts the group mean, raises NC +1.11 and TTC +3.16.
  - The authors attribute the difference to std normalization mis-scaling groups with very low or very high variance.
- **ExploreVLA** ([2604.02714v1](https://arxiv.org/html/2604.02714v1), V).
  - The reward ablation (Tab. 4) gives NC 98.74 → 98.82 with the PDMS reward. The image/uncertainty reward adds nothing to NC.
  - Conflict: DAC is 98.4 in Tab. 1 but 97.88 in the Tab. 4 full row.
  - The "safety-gated reward" definition was not read.
- **MTDrive** ([2601.22930v1](https://arxiv.org/html/2601.22930v1), V).
  - 91.1 needs multi-turn refinement with PDM feedback at test time. Future agents come from a constant-velocity model.
  - NC 97.5 in that setting; oracle-agent feedback gives 100.0. Not comparable to single sample.

### B. Head-only RL (frozen VLM): the class our setup belongs to

- **ReCogDrive** ([2506.08052v2](https://arxiv.org/html/2506.08052v2), V).
  - Plain PDMS reward: NC −0.2 while EP +6.4.
  - Ablations show that hyperparameters trade NC against EP:
    - BC weight 0.1 gives NC 97.6 (PDMS 89.3); 0.001 gives 97.9 (90.8).
    - Minimum sampling std 0.01 gives **NC 98.2** but EP 82.8 (PDMS 89.5); 0.02 gives 97.9 and 87.3 (90.8).
    - Discount 0.8 gives NC 98.0.
- **AMPT** ([2608.30122v1](https://arxiv.org/html/2608.30122v1), V).
  - Set-up: ReCogDrive interface with an InternVL3-2B "kept fixed throughout"; only the diffusion planner trains.
  - It starts from the same 98.1 / 86.5 point as ReCogDrive's no-RL row, so it is the closest like-for-like comparison: **scalar DiffGRPO (ReCogDrive) −0.2 NC vs feasibility-first GRPO +0.3/+0.43 NC**.
  - Advantage rule: A = max(Â, 0) on the feasible Pareto front; min(Â, 0) if feasible but off the front; −λ_unsafe + min(Â, 0) if infeasible.
  - Fully infeasible groups get only non-positive credit plus weak diffusion supervision toward a safe scene reference.
  - Hard 658-scene subset: recovery 55.8% (scalar GRPO) → 66.9%. Paired transitions: 93 repairs and 20 regressions.
  - Collision-only failures: 165 scenes, 32 repairs, 6 regressions, **net +26** (D: 16% of them).
  - Score-based or Pareto-based multi-trajectory SFT targets degrade after GRPO (87.2 → 85.8 and 87.5 → 86.7 PDMS); policy-compatible targets do not.
- **Qwen-Drive-1.0** ([2609.00111v1](https://arxiv.org/html/2609.00111v1), V).
  - Closest architecture to ours: a Qwen3.5-4B VLM frozen during RL plus a 32-layer DiT planning expert.
  - The frozen VLM samples G = 8 reasoning traces; their cached KV conditions the planner rollouts.
  - Reward: PDMS (EP:TTC:C at 6:4:2) + 2 × ADE term. Advantages are std-normalized.
  - NC +0.2, TTC +1.2. Best-of-6 after RL reaches only NC 98.8.
- **DriveWLA** ([2610.17903v1](https://arxiv.org/html/2610.17903v1), V).
  - The factorized sub-score advantage (NC weight 2) does not raise NC (99.2 → 99.1). The high NC (99.2) was already there after imitation with a trainable world expert; a frozen world expert gave 98.5.
  - RL samples only scenes where the IL policy scores PDMS < 90.
- **EponaV2** ([2605.14696v1](https://arxiv.org/html/2605.14696v1), V): its reward ignores PDMS (rollout-vs-GT discrepancy), and NC is unchanged at 98.6.
- **SafeAlign-VLA** ([2605.19524v1](https://arxiv.org/html/2605.19524v1), V).
  - Qwen2.5-VL with LoRA in SFT; 3 cameras.
  - CSP labels negatives where the expert's future TTC_min < 2.0 s, "motivated by forward collision warning", and builds counterfactual safe alternatives. CSP SFT gives NC +0.6 and TTC +3.2.
  - The RL stage freezes ViT and LLM, trains the attention-pool and MLP head, and explores by adding Gaussian noise to the pooled feature.
  - Plain RL drops NC to 98.4; with anchors and feedback it recovers to 98.6. So **head-only GRPO did not keep the safety data's NC gain**.
  - The method targets negatives at TTC < 2 s, the same longitudinal failure class as our rear-end cases.

### C. Planners without a VLM (collision-targeted techniques)

- **DiffusionDriveV2** ([2512.07745v1](https://arxiv.org/html/2512.07745v1), V).
  - Eq. 10: collision → advantage −1; otherwise max(0, A).
  - Ablation: truncation off gives NC 97.7 / TTC 93.6; on gives 98.1 / 94.5. Intra-anchor grouping off gives 97.9.
  - Note that the pre-RL selector *lowered* NC (98.2 → 97.2) and RL recovered it. The net change vs plain DiffusionDrive is +0.1 on v1 and −0.5 on v2.
- **DriveDPO** ([2509.17940v1](https://arxiv.org/html/2509.17940v1), V).
  - Safety DPO over an 8,192-anchor softmax. The rejected sample is an imitation-close but unsafe anchor (PDMS < 0.3), K = 1,024 candidates.
  - Pair choice moves NC 98.1–98.5.
- **R2SE** ([2506.09800v1](https://arxiv.org/html/2506.09800v1), V for numbers).
  - Hydra-MDP base 98.1 → R2SE 99.0. Hard-case threshold ε = 1.0 is best (NC 99.0); ε = 0.45 (PDMS = 0 cases only) gives 98.9.
  - Test-time training gives 98.9. Rejection sampling ×5 with the PDMS oracle gives 99.7 (not deployable).
  - What "GRPO-Cost" optimizes was not read (R).
- **DIVER** ([2507.04049v4](https://arxiv.org/html/2507.04049v4), V): Eq. 16 is a clearance reward, r_safe = −(1/T) Σ 𝕀[D_safe(x_t) < d_thresh]. GRPO beats PPO by +0.4 NC (98.5 vs 98.1).
- **WorldRFT** ([2512.19133v1](https://arxiv.org/html/2512.19133v1), V).
  - Pure collision reward (Eq. 18). nuScenes open-loop collision falls 0.15% → 0.05% (SFT 0.10 vs RFT 0.05 in Tab. 11).
  - **On NAVSIM NC moves only +0.3.**
- **CoIRL-AD** ([2510.12560v1](https://arxiv.org/html/2510.12560v1), V).
  - Collision reward 1 − CollisionDetection in latent imagination. nuScenes collision with LAW 0.22 → 0.20, with SSR 0.48 → 0.15.
  - **On NAVSIM NC is unchanged (98.6).**
  - Pure RL on nuScenes collapses: collision 4.93%.
- **PaIR-Drive** ([2603.13842v1](https://arxiv.org/html/2603.13842v1), V).
  - The final plan is selected from a trajectory tree by a learned reward world model, so it is not single sample.
  - Comfort drops 100 → 93.1 (v1) and EC 87.7 → 74.2 (v2).
- **ZTRS** ([2510.24108v1](https://arxiv.org/html/2510.24108v1), V): RL-only training is worse on navtest NC than imitation (−0.7). It is best on navhard (45.5).
- **IRL-VLA** ([2508.06571v3](https://arxiv.org/html/2508.06571v3), V).
  - PPO against a learned reward world model raises EP 83.9 → 96.2 while NC falls 98.3 → 96.9. This looks like reward-model exploitation.
  - IL weight 1.0 gives NC 97.0; 0.1 gives 96.7.
- **TrajHF** ([2503.10434v2](https://arxiv.org/html/2503.10434v2), V): single-sample NC is 96.3, below most baselines. There is no pre-RL row.
- **EvaDrive** ([2508.09158v2](https://arxiv.org/html/2508.09158v2), V numbers, not comparable).
  - Preference weights trade NC against EP. Conservative (safety 0.4) gives NC 99.1 / EP 87.2 / PDMS 93.5; aggressive gives NC 98.7 / EP 93.3 / PDMS 94.9.
  - Conflict: Tab. 1 lists aggressive NC as 98.9.
  - EP is above the human 87.5 and the inference protocol was not verified, so these are excluded from comparisons.

### D. Test-time and non-RL safety references

- **ReflectDrive** ([2509.20109v1](https://arxiv.org/html/2509.20109v1), V): safety-guided regeneration alone gives +1.2 NC. Goal conditioning alone *lowers* NC (96.6). Combined, NC is 97.7.
- **SafeDrive** ([2602.18887v2](https://arxiv.org/html/2602.18887v2), V).
  - "61 collisions out of 12,146 scenarios (0.5%)". Collision-avoidance variants: scene-level NC 99.2, conflict filtering 99.3, pairwise NC 99.5.
  - Uses camera + LiDAR, a BEVFormer backbone and no RL. It is the NC ceiling for a deployable single plan found here.
- **NegWAM** ([2611.08111v1](https://arxiv.org/html/2611.08111v1), V): near-expert negative trajectories used as repulsive anchors. Navhard EPDMS improves, while navtest NC falls 0.3.

## Gaps

- **No controlled VLM-RL vs head-RL comparison exists.** No paper trains RL on the VLM, on the head, and on both for one model and reports NC. The head-vs-whole contrast above is cross-paper and confounded by start NC, sensors, scorer version and reward. DriveFine's claim that loosely coupled planners reward-hack under PDMS RL still has no numbers (see `rl_for_diffusion_heads.md`).
- **No collision-type or collision-time breakdown before and after RL.** No paper reports rear-end vs other collision types or the collision time within the 4 s horizon. AMPT's failure-type table (collision-only vs DAC) is the only collision-specific repair count found.
- **No constrained or Lagrangian safe RL on NAVSIM was found.**
  - Search found only non-NAVSIM work. Plan-R1 (nuPlan; [2505.17659v3](https://arxiv.org/html/2505.17659v3)) proposes VD-GRPO (centering with fixed scaling), which the snippet says keeps safety-critical signals from being diluted (R, not read).
  - CLAP-AD ([2610.36079v1](https://arxiv.org/html/2610.36079v1)) does imitation-free speed scoring with a collision head. A snippet says it gains NC and TTC on navhard at an EP cost, but those NAVSIM numbers were not extracted (R).
  - DriveSafer ([2605.16737v1](https://arxiv.org/html/2605.16737v1)) uses non-RL safety losses; its NC row was not extracted.
- **No paper reports navhard NC before and after RL.**
- **Scope unverified for some RL-trained models.** Curious-VLA, AdaThinkDrive, ELF-VLA, NoRD and ExploreVLA do not state full vs LoRA, or I did not find it. ReCogDrive's VLM status during RL is inferred, not stated.
- **NC values only seen in another paper's table.** SGDrive, DriveWorld-VLA, SimWAM and ReWorld were read only in DriveWLA's Tab. 1, not in their own papers, and their RL status was not checked (ReWorld: no RL per abstract, R).
- **Inconsistencies noted but not resolved:**
  - ExploreVLA DAC (98.4 vs 97.88).
  - EvaDrive NC (98.9 vs 98.7).
  - DiffusionDriveV2 EPDMS (85.5 in its own paper vs 87.5 in the corrected-evaluator tables).
  - DriveFine Tab. 4 header (inferred).
- The public NAVSIM leaderboard pages were not consulted. All numbers are from the papers' own tables.
