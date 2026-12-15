# Research direction (living document)

This document is how we stay aligned between sessions. It records **what we are trying to show and why**.
- `docs/archive/ROADMAP.md` covers the how: plans, compute and order of work.

When the direction changes, edit the relevant section and add a dated entry to the **Decision log** at the bottom.

Status markers:
- **[agreed]**: the researcher has confirmed it.
- **[proposed]**: a suggestion from research, not yet confirmed.
- **[open]**: undecided.

Evidence markers:
- **V**: checked against a primary source (code, README, vendor benchmark file).
- **R**: self-reported by a paper or repo, or seen only in an abstract or snippet. Not independently checked.
- **D**: derived by us from cited numbers.

---

## 1. The researcher's thought process (as stated, 2026-10-16)

### Target system [agreed]

```
Sensors ──► perception + tracker ──► object-motion tokens ─┐
front image + ego status + driving command ─────────────────┤
                                                             ▼
   FAST LOOP:  VLM quick pilot (Qwen3.5) ──► masked-diffusion action head ──► action
               (re-plans continuously: produces paths but does not execute all of
                them; keeps refreshing the path)
                                                             │ same inputs
                                                             ▼
   SLOW LOOP:  VLM reasoner (Gemma 4) ──► reasoning (fed into the next fast-loop context)
                                      └─► narration (interpretability / tracking model ability)
```

Constraint: **the whole stack runs on an in-vehicle edge computer.** It is meant as an edge piloting system, not a cheap server-based alternative.

> **Update 2026-11-19 [agreed]: dropped.** The researcher: onboard compute "is not part of our plan" and "not a goal". There is no in-vehicle or edge-computer constraint and no on-device timing. Claim 3 and §2.3 stay below only as background; they do not drive plans or reports.

> **Update 2026-10-20 [agreed]:** multi-frame and object-motion context are on the back burner. For now the pilot uses a single frame without previous motion context, so the perception + tracker → motion-token branch is deferred. See §2.2 (Claim 1) and `docs/archive/OBJECT_MOTION.md`.

### Claimed contributions, as originally stated

Novel:
1. Feed the **past motion of surrounding objects** into the model's context **instead of past images**.
2. Use a **diffusion architecture with more discrete action tokens** than previous work (baseline MVLAD-AD uses 256).
3. ~~Run **entirely on the edge**.~~ *Clarified 2026-10-20 [agreed]:* the goal is to **lower compute in general**, not to meet a set compute limit. *Dropped 2026-11-19 [agreed]:* onboard compute is not a goal.

Supporting, not novel:

4. Prompt engineering and quantization. Quantization was expected to matter only if we hit time problems.
5. Fine-tuning.
6. Model architecture choices.

### Next step [agreed]
**Collect the dataset and define its schema.** This step underpins claims 1 and 2, so it has to be done carefully.

---

## 2. Research assessment (2026-10-16) [proposed]

### 2.1 Bottom line
- **Each claim, as worded, has direct prior work.** None is defensible alone (§2.2).
- **Together they make one defensible question:**

  > Under a fixed on-vehicle latency budget, how should a masked-diffusion driving VLA spend its tokens?
  > - **Inputs:** tracked object motion instead of visual history.
  > - **Outputs:** more precision per action token at a fixed token count.
  > - Every result is measured on real edge hardware.

  The novelty moves from "we did X" to "we show the trade-off, under realistic conditions, that nobody has measured".
- **Quantization is mandatory for claim 3, not optional.**
  - Orin-class chips only run INT8/INT4.
  - On Thor, NVFP4 prefill is 3.5–5× faster than INT4 (V).
  - Without it the fast loop does not reach 10 Hz.
- **Reference sizes for one Thor-class vehicle computer** (reference points, not a target; see C3):
  - Fast pilot: about 2B (4B at most).
  - On-device reasoner: about 2–4B.
  - Plus a light action head and perception.
  - **Gemma-4-12B is not viable on the device today.** It runs FP16 only in NVIDIA's edge runtime, at about 10 tokens/s (V). Use it offline as a labeller or teacher.
- **NAVSIM v1 cannot validate claim 1.**
  - It is saturated: the best reported score is 95.6, above the human 94.8.
  - A model with no cameras reaches 91.1 (R).
  - Use **navhard two-stage EPDMS (NAVSIM v2) as the primary metric** and report the collision (NC) and time-to-collision (TTC) sub-scores.

### 2.2 Novelty check

#### Claim 1: object motion instead of images
**Closest prior work:**
- **Tracking-Meets-LMMs** (Mar 2025, BMVC'25). Feeds 3D track embeddings into a multimodal LLM, explicitly to avoid processing long video. Evaluated on DriveLM question answering, not planning. No latency numbers. (R)
- **DriveVLM-Dual** (Feb 2024). Feeds tracked objects' past trajectories to a VLM as text, alongside images. 410 ms on Orin-X. (R)
- **ORION** (Mar 2025) and **MindVLA-U1** (May 2026). Replace stacked frames with memory tokens. (R)
- **GPT-Driver / Agent-Driver** (2023). Text object states plus predicted futures. (V, code)
- **Driving on Memory** (Aug 2026): 91.1 PDMS with no cameras. **DriveZero** (Sep 2026): a teacher on ground-truth symbolic inputs scores 95.8, distilled into a 94.8 camera student. Another source gives the student 95.3 PDMS and 57.1 navhard EPDMS. (R)

**Counter-evidence to address:**
- Explicit tracking and motion modules (UniAD 83.4, PARA-Drive 84.0) did not beat single-frame TransFuser (84.0) on NAVSIM v1 (R).
- "Not All History Helps" (Aug 2026): stale history hurts planning (R).

**Verdict:** not novel as stated.

**What nobody has shown:** a controlled study on NAVSIM where track tokens replace multi-frame images at the **same token budget**:
- with a **deployable tracker**, not ground-truth tracks;
- with **edge latency measured end to end**;
- inside a **masked-diffusion VLA**.

**Defensible version (C1):**
> Tracker-derived, ego-motion-compensated motion tokens with geometry-aware embeddings match or beat multi-frame visual history at a fraction of the tokens and latency. The gain is measured on navhard EPDMS and NC/TTC, with ground-truth vs. predicted tracks, plus a robustness curve against tracker quality.

**Update 2026-10-20** (details in `docs/archive/OBJECT_MOTION.md`):
- **Motion can be obtained on NAVSIM itself.** navtrain labels every frame, history included, with boxes, velocity and track IDs at 2 Hz (V). 2 Hz camera trackers are standard on nuScenes (R).
- **Anything scored on navhard must be camera-only.** The 2025 challenge's test frames came without LiDAR (V, maintainers).
- **No leading NAVSIM method feeds in other agents' motion.** History adds +0.1 to +2.7 PDMS on v1 (R). There is no navhard evidence either way.
- **Motion tokens are cheap:** about 0.4–4 ms on Thor, vs about 17–27 ms per extra image frame (D).
- **Proposed gate [proposed]:** an oracle-motion experiment, about 1 week to build, decides whether C1 is worth a tracker.
- **Status [agreed 2026-10-20]:** C1 is on the back burner. The next work is training data for the two small models.

#### Claim 2: more discrete action tokens
**Closest prior work** (all masked/discrete diffusion, all on NAVSIM; V via code or paper text unless noted):
- **WAM-Diff** (Dec 2025): 20,001 numeric tokens, 0.01 m resolution, separate x and y. 91.0 PDMS.
- **WAM-Flow** (Dec 2025, CVPR'26): 20,001 tokens with metric-aligned embeddings. Ablation: text tokens 76.2 → numeric 81.1 → metric-aligned 83.4.
- **DriveFine** (Feb 2026): 4,000 position bins at 0.05 m plus 1,800 heading bins.
- **ReflectDrive** (Sep 2025): separate x and y codebook.
- **E0** (robotics, Nov 2025): swept 128–8,192 bins and saw saturation around 2,048.

MVLAD-AD's 256 joint (x,y) tokens is the **smallest** vocabulary in this family.

**Verdict:** not novel as stated. Vocabulary size has already been scaled by 16–78×.

**What remains open** (none found in our search, which was budget-limited):
- hierarchical **joint-2D** coarse+fine tokens under masked diffusion;
- a **token plus continuous residual** inside a diffusion-LLM driving VLA;
- a controlled **vocabulary-structure scaling study**.

**Defensible version (C2):**
> More precision per action token at a fixed token count and step count. Hierarchical joint-2D tokens with geometry-aware embeddings at both levels, decoded coarse-first (± a continuous residual), beat separate-axis numeric tokens and the flat 256 codebook. Report quantization error → L2 / PDMS / EPDMS → latency.

This ties to claim 3 because **latency scales with tokens × steps, not vocabulary size**: MVLAD-AD uses 10 tokens × 10 steps; WAM-Diff uses 32 tokens × 32 steps.

**Rounding-error floor of joint codebooks** (D):

| Codebook | Mean error at 1 s | Notes |
|---|---|---|
| **256 centres (shipped, measured 2026-10-18, V)** | **0.54 m** (median 0.35, p95 1.39); 0.56 m at 2 s; 0.61 m at 3 s | The real `tokenizer_model.pth` from the official repo, checked against the shipped 1/2/3 s nuScenes waypoints. Centres span x −1.4…54.6 m and y −10.1…11.7 m, so farther waypoints are clipped. Only 52 of 256 centres lie within 10 m of the car |
| 1,024 centres (shipped) | ≈0.05 m | |
| 2,048 centres (shipped) | ≈0.04 m | |
| Separate-axis designs | ≤0.005–0.025 m per coordinate | |

**Drop option E (whole-trajectory vocabularies) as a standalone idea.** With one token per trajectory, masked diffusion reduces to classification. That is Hydra-MDP (8,192), GTRS (16,384) and SparseDriveV2 (up to 16,384) (V). Keep E only as a coarse anchor level inside C2.

#### Claim 3: entirely on the edge [dropped 2026-11-19: not a goal; background only]
**Closest prior work:**
- Li Auto VLA: ~4B mixture-of-experts at ~10 Hz on Thor-U, in production (R, media).
- Li Auto: 2.2B VLM at ~300 ms on Orin-X (R).
- **AUGUstus:** Qwen3.5-2B, 94.6 PDMS, 12 Hz on a real vehicle (V, README; chip not stated).
- **ReflectDrive-2:** masked discrete diffusion, ~30 ms on Thor (R).
- **GR00T N1.7:** VLM + diffusion action head, 40 ms (25 Hz) on Jetson AGX Thor (V).

**Verdict:** not novel by itself. On-vehicle VLAs exist in production, and a masked-diffusion driving planner has already been timed on Thor.

**What is still open:** the **full fast/slow stack** (perception + tracker + pilot + masked-diffusion head + asynchronous reasoner) running concurrently on **one** edge SoC, with end-to-end latency/accuracy Pareto curves. Ideally also an Orin-class data point, since Orin-X is what most current cars have.

**Defensible version (C3), updated 2026-10-20:**
- **[agreed]** Lower the compute of the whole stack as far as possible at equal driving quality. Compute here means latency, memory and energy per decision. There is no fixed budget.
- **[proposed]** Report accuracy-vs-compute curves. Measure on physical edge hardware (Jetson AGX Thor; Orin as a second point), used as reference platforms rather than targets.

#### The closest rivals: performance, architecture, training data (checked 2026-10-22)
A collaborator named these four as the strongest work in this space. All scores are R. Paper details came from third-party copies, because arXiv was blocked.

| Study | navtest PDMS / EPDMS (single sample) | PDMS before RL or test-time extras (checked 2026-11-16) | Model | Action output (tokens × steps) | Extra at test time | Training data | Explanation output | Latency | Released |
|---|---|---|---|---|---|---|---|---|---|
| **WAM-Diff** (Dec 2025) | 91.0 / 89.7 | 82.3 strict SFT; 86.6 with guidance + MoE | LLaDA-V 8B + SigLIP2; 64-expert LoRA-MoE | 20,001 numeric bins (0.01 m), x and y separate: 32 tokens × 32 steps | Classifier-free guidance; reverse-causal order | nuPlan 668k trajectories (split not stated) + 800k VQA + navtrain 103k; GSPO RL | None | Not reported | Inference + SFT code; weights (V) |
| **DriveFine** (Feb 2026; ECCV'26) | 90.7 / 89.7 (fixed evaluator). navhard stage 1 / 2: 74.4 / 41.0 | 86.7 | LaViDa (LLaDA-8B), ~9B with its refiner | 4,000 position bins + 1,800 heading bins; 12 steps + 1 refinement pass | Refinement expert | ReCogDrive QA + navtrain; GRPO + refiner RL | None | 207 ms at 4 steps (90.5 PDMS); hardware not stated | README only (V) |
| **ReflectDrive** (Sep 2025; ICLR'26) | 84.8 model alone; 91.1 with reflection | 84.8 (no RL) | LLaDA-V ~8B | Per-axis codebook: 16 tokens | Goal candidates + rule-based safety scorer (constant-velocity agents) + inpainting, 1–3 rounds | Not found; no RL | None | Not reported | README + MIT licence (V) |
| **ReflectDrive-2** (May 2026) | 91.0 | Not found | Proprietary 0.7B masked-diffusion LM + 0.1B ViT | Goal token + 16 coordinate tokens + 1 AutoEdit pass | Same model edits its own draft | navtrain only: perturbation-recovery SFT + RL | None | ~31.8 ms on "Thor", averaged over full and lite frames | Nothing |

**Also: WAM-Diff2** (Aug 2026), the same team on Qwen3-VL-2B. 88.3 PDMS / 88.6 EPDMS single sample; 91.1 / 90.7 with score-based selection (R). Apache-2.0 code (V). It is the open ~2B rival.

**Compare our pilot with scores before RL or test-time extras** [agreed 2026-11-16]. Our pilot is SFT-only, one pass, one front camera. The headline numbers above (89–91) stack RL, guidance, reflection or selection. The table's third column and the list below are the like-for-like reference. All are navtest PDMS, NAVSIM v1, read from each paper's arXiv tables (R):
- ReCogDrive (8B): 86.5 (v2) / 86.8 (v1); 90.8 after RL.
- DriveVLA-W0 (8B): 85.6 without its action expert; 88.4 with it; no RL.
- AdaThinkDrive (8B): 83.3 without thinking; 86.2 thinking; 87.5 with QA pretraining.
- Curious-VLA (3B): 83.9; 87.6 with its extras.
- AutoVLA (3B, 3 cameras × 4 frames): 80.5 before RL fine-tuning; 89.1 after.
- SpanVLA (3B): 82.1 before RL; 90.8 after.
- WAM-Diff2 (2B, distilled from 8B): 88.3; no RL.

In these papers RL adds about 3–5 points (D).

**Checked against the papers' own tables, 2026-11-26 (V):** `docs/research/heads/notes/rivals_after_rl_2026-11-26.md`. **After RL, one sample, no test-time extras:**
- AdaThinkDrive (8B, 1 camera) 90.3; Curious-VLA (3B, 1 camera) 90.3.
- SpanVLA (3B, 3 cameras × 4 frames) 90.8 (v2; v1 90.3); AutoVLA (3B, 3 cameras × 4 frames) 89.1.
- DriveFine (about 9B) 89.6 without its refinement pass.
- ReCogDrive 90.8 (v2). The paper does not name the size; the authors' README gives 90.8 for the 2B model and 90.4 for the 8B [R].
- WAM-Diff reports no number after RL without guidance. WAM-Diff2, DriveVLA-W0 and ReflectDrive have no RL stage.

**Corrections to the list above:**
- WAM-Diff's 82.3 already includes its reverse-causal decoding order; with nothing added it scores 80.3.
- ReflectDrive's 84.8 already has CFG on.
- DriveFine's 90.7 includes a refinement pass.
- ReCogDrive's plain SFT baseline is 82.4 in v2's Table 3 (83.3 in v1).

**What this leaves open (D):**
- **None of the five outputs an explanation.**
- **Latency** is unreported, or comes from closed weights with unclear hardware.
- **Headline numbers stack extras:** guidance, scorers and oracle best-of-N. Report score per forward pass.
- **RL seems needed to pass ~90.**
- **Image tokens (~2.2k into an 8B model) dominate the cost,** not action tokens.

### 2.3 Edge compute: what "edge" means, and reference budgets [background only; not a goal since 2026-11-19]

> **Update 2026-10-20 [agreed]:** there is no fixed compute target; the goal is to lower compute in general (C3). The tiers, budgets and size limits below are reference points for measurement, not constraints.

**Define edge by memory bandwidth and supported number formats, not TOPS.** Generating each token reads every weight once, so it is bandwidth-bound. Prompt processing (prefill) and image encoding are compute-bound.

| Tier | In cars | Dev proxy we would measure on | Key specs |
|---|---|---|---|
| Orin-class (current fleet) | DRIVE Orin-X: 254 INT8 TOPS, ~205 GB/s; Li Auto, NIO, … | Jetson AGX Orin 64 GB: 275 sparse INT8 TOPS, 204.8 GB/s, 15–60 W | **No FP8/FP4.** NVIDIA's edge runtime (TensorRT Edge-LLM): "Jetson Orin does not run FP8 or FP4 model engines" (V) |
| Thor-class (current generation) | DRIVE Thor: 1,000 INT8 TOPS / 2,000 FP4 TFLOPS sparse, 273 GB/s. Thor-U: 700 TOPS (Li Auto i8) | Jetson AGX Thor T5000: 2,070 FP4 TFLOPS sparse, 128 GB, 273 GB/s, 40–130 W | NVFP4 / FP8. Edge-LLM officially supports DRIVE Thor on DriveOS 7.2 (V) |

Other automotive chips (Horizon J6P, Qualcomm Ride Elite, XPeng Turing, NIO NX9031, Tesla AI5) lack open toolchains for this kind of research. They are context only.

**Measured on-device speed, one request at a time** (TensorRT Edge-LLM v0.10.0, JetPack 7.2) (V):
- Single-image column: image-encoder time + prefill for a ~296-token request (≈265 image tokens).
- Thor runs the language model in NVFP4; Orin in INT4-AWQ (4-bit weights, FP16 maths).

| Model | Thor: single image | Thor: 2,048-token prefill | Thor: decode | Orin: single image | Orin: 2,048-token prefill | Orin: decode |
|---|---|---|---|---|---|---|
| Qwen3.5-2B | 10.9 + 18.2 ms | 43 ms | 122 tok/s (8.2 ms/step) | 34.3 + 106.7 ms | 721 ms | 82 tok/s (12 ms) |
| Qwen3.5-4B | 10.9 + 31.6 ms | 96 ms | 68 tok/s (15 ms) | 34.3 + 197.5 ms | 1,370 ms | 46 tok/s (22 ms) |
| Qwen3.5-9B | 14.5 + 44.0 ms | 135 ms | 40 tok/s (25 ms) | 49.7 + 275.3 ms | 2,017 ms | 28 tok/s (36 ms) |
| Qwen3-VL-2B | 11.4 + 12.7 ms | 28 ms | 136 tok/s | 36.2 + 45.7 ms | 298 ms | 89 tok/s |
| Gemma-4-E4B | 16.6 + 36.1 ms | – | 59 tok/s (96 with multi-token prediction) | not benchmarked | | |
| Gemma-4-12B | FP16 only: 1.1 + 146.8 ms | 623 ms | **10 tok/s** (25 with multi-token prediction) | not benchmarked | | |

**Measured VLM + diffusion action head on Jetson AGX Thor** (V): GR00T N1.7.
- Configuration: a 2B Qwen3-VL-type backbone (16 of its 28 layers kept), a 32-layer diffusion-transformer head, 4 denoising steps, one camera.
- Timing: backbone 13.6 ms + head 17.2 ms = **~40 ms (25 Hz)** in mixed NVFP4. The head's attention stays FP8. "No measurable loss in task success."
- How they got there:
  - the head's cross-attention keys and values are computed **once** and reused across denoising steps;
  - timestep constants are precomputed;
  - the whole head runs as one CUDA graph.

**Budgets** (D, from the rows above):

| Component | Thor-class (primary target) | Orin-class (stretch) |
|---|---|---|
| Fast pilot VLM | **Qwen3.5-2B NVFP4** with ≤ ~500 input tokens: ~30–45 ms. 4B: ~45–65 ms. 9B only with a separate head and few tokens, and it takes over the GPU | ≤2B INT4 with ≤ ~256 visual tokens: ~80–140 ms. The VLM cannot run every 100 ms cycle |
| Action head | Separate light masked-diffusion head reading cached VLM states, ~5–20 ms (GR00T's 4-step head: 17 ms). Running diffusion inside the LLM costs ~8 ms **per step** at 2B | ~12 ms per step for diffusion inside the LLM, so a separate head is mandatory |
| Reasoner | **Gemma-4-E2B/E4B NVFP4**: about 40–60 output tokens per 1 s cycle, *if it had the GPU to itself*. Sharing with the pilot cuts this further | Needs a second chip (DriveVLM-Dual used 2× Orin-X) |
| Perception + tracker | Camera-only for navhard, which has no LiDAR on its test frames (V). Camera 3D trackers on Orin: PETRv2 55.8 ms, UniAD-tiny 39 ms (V). With LiDAR (v1 or deployment): CenterPoint 35.7–40 ms, PointPillars 6.8 ms on Orin (V). Thor not measured | Same, slower |
| Memory | Not the constraint. Weights at 4-bit: 2B ≈ 1.1 GB, 4B ≈ 2.2 GB, 9B ≈ 5 GB (D) | Same |

- **Reference size on one Thor-class SoC:** pilot ~2B (4B at most) + reasoner ~2–4B + head + perception, roughly 6–7B parameters in 4-bit in total.
- **Industry cross-check:** Li Auto ships ~4B MoE at 10 Hz on Thor-U. NVIDIA positions 10B Alpamayo as a teacher and distils it for DRIVE Thor.
- **Visual tokens are the biggest lever.** Each extra 1,000 visual tokens adds ~60–125 ms on Thor and 0.3–1.2 s on Orin (D).
  - MVLAD-AD's tiled image mode (~3.6k tokens per frame, from reading the code) is not viable on the edge.
  - Use one ≤512-token view, or pruning: cutting 75–90% of visual tokens gives 3.7–6.4× faster prefill at ≤3–6% accuracy loss (R).

### 2.4 Architecture implications (supporting) [proposed]
1. **Separate light masked-diffusion head conditioned on the VLM's cached states.** This replaces MVLAD-AD's design, where every denoising step is a full LLM pass. It is the GR00T / Alpamayo action-expert pattern, but with discrete masked diffusion.
   - We found no discrete masked-diffusion action head sitting on a standard left-to-right VLM. Verify before claiming it.
   - It also makes base models swappable (roadmap plan 1).
2. **Multi-rate loop.**
   - The VLM refreshes its features at ~5–10 Hz; the head re-plans at 10–20 Hz from the newest ego state and tracker tokens. This is the user's "keep refreshing" design.
   - Prior work: "Think at 5 Hz, Act at 20 Hz" (Jul 2026: a frozen 7B VLM refreshes a cache at 5 Hz, a light expert acts every tick, trained on randomly aged caches; CARLA route completion 37 → 94% vs frame-skipping) (R). Also ASSCG (60% lower latency, 91.4 PDMS) and Slow Brain/Fast Planner (R).
3. **Reasoner output to the pilot** as a short decision token or latent slots, not free text.
   - Train with random staleness and random null-drop.
   - Trigger reasoning on uncertainty, not at a fixed rate: DualDriveVLA calls its VLM in 15% of scenes and reaches 91.0 PDMS at 3.2× throughput (R).
4. **No chain-of-thought in the pilot.** AUGUstus generates the action before any reasoning: Qwen3.5-2B, 94.0 PDMS with one decoding step, 73.6 ms (V). Each reasoning token costs ~8 ms (Thor) or ~12 ms (Orin) at 2B.
5. **Refreshing the plan by inpainting.**
   - Keep the tokens of the previous plan that execute during compute latency (Physical Intelligence's real-time chunking) and regenerate the rest.
   - ReflectDrive raised PDMS 84.8 → 91.1 with candidate selection plus safety-guided inpainting, both driven by external rule-based scorers (R; corrected 2026-10-22).
   - ReflectDrive-2 alternates a full and a lite edit pass (~41 / 19 ms on Thor) (R).
   - Measure temporal consistency with MomAD's TPC metric.

### 2.5 Supporting work packages [proposed]

**Prompt engineering**

Established:
- Ego-state text carries most of the nuScenes open-loop signal. AD-MLP reaches 0.29 m average L2 with no images.
- In DriveBench, removing images barely changes planning scores.
- So every prompt ablation must be run **with and without ego status** and evaluated on NAVSIM v2.

The output head matters more than the prompt: in ReCogDrive (2B), text waypoints 84.1 → diffusion planner 86.5 → plus RL 90.8 PDMS (V).

Open territory (no controlled driving studies found): coordinate format and precision, system prompts, few-shot examples, structured vs. free-text scene fields. A small, honest supporting study is possible here.

MVLAD-AD's prompt problems to fix:
- It says "sequence of images" and "rationale" but provides one image and no rationale.
- Training and inference use different instruction wording.
- It spends ~200 tokens on 2-decimal history coordinates.
- It omits velocity, acceleration and the driving command (WAM-Diff's prompt includes them).

**Quantization** (required)

| Target | Format |
|---|---|
| Thor | NVFP4 backbone, FP8 for sensitive layers, head attention ≥ FP8 |
| Orin | INT4-AWQ (W4A16) or INT8 |

Evidence:
- FP8 / W8A8 is near-lossless for VLMs, VLAs and diffusion LMs (R).
- W4A16 on the LLM: +3.5–4.7% L2 (OmniDrive deployment, V).
- Quantizing the diffusion-transformer attention dropped LIBERO success 97.6 → 84.0 (QuantVLA, R).
- Diffusion LMs accumulate quantization error across denoising steps. Calibrate across timesteps and mask ratios (DLLMQuant recovers >10 points at W4A4, R).

**Fine-tuning**

SFT → RL with the PDM score as reward (GRPO/GSPO) is standard and adds about 3–4 PDMS (R; corrected 2026-10-22):
- DriveFine: SFT 86.7 → GRPO 89.6 → refiner RL 90.8. Its 91.8 comes from an extra trained scorer.
- WAM-Diff: GSPO adds +4.4.
- ReCogDrive: 86.5 → 90.8.

Distillation from a privileged teacher fits C1 directly: train a teacher on ground-truth tracks, then a student on tracker tokens (DriveZero pattern).

### 2.6 Evaluation protocol implications [proposed]
- **Objective [agreed 2026-10-22]:** as a starting point, the highest NAVSIM score under constrained compute. Inputs and outputs are tailored to NAVSIM, including the output rate (Hz) and smoothing. How NAVSIM scores a plan, and what follows from it: `docs/archive/NAVSIM_TAILORING.md`.
- **Primary: navhard two-stage EPDMS (v2).**
  - Best reported non-VLM: 58.1 (FPD-Drive-Pro). Best VLA: 47.0 (DriveVLA-M0) (R).
  - The ~11-point gap is where object-motion context could plausibly help.
- **Secondary:** navtest PDMS (v1), for comparability; nuScenes L2, for comparability with MVLAD-AD.
- **Always report:** NC and TTC sub-scores; token counts; on-device latency per component; Pareto curves at matched token budgets.
- **Temporal consistency and refresh** cannot be measured in NAVSIM: it runs at 2 Hz and its pseudo-simulation is non-sequential. Use TPC on consecutive frames offline, and a closed-loop simulator (Bench2Drive / nuPlan) if those become claims.
- **On-device latency** must be measured on a physical Jetson. Anvil's A100/H100 GPUs are not a proxy.

### 2.7 Ideas worth borrowing (ranked)
1. Action-first pilot, no chain-of-thought (AUGUstus).
2. Multi-rate cached-feature fast/slow loop, trained on stale features (Think@5Hz/Act@20Hz, ASSCG).
3. Masked-diffusion self-editing and inpainting for refresh and safety (ReflectDrive / -2, real-time chunking).
4. GR00T's head engineering: cross-attention K/V hoisting, precomputed timesteps, CUDA graphs, mixed NVFP4/FP8.
5. RL against the PDM score (GRPO), after SFT.
6. Teacher on symbolic ground-truth object tokens → student on tracker tokens (DriveZero).
7. Metric-aligned action-token embeddings (WAM-Flow) and decoding order (WAM-Diff: reverse-causal 91.0 vs causal 88.9) for C2.
8. Generate-and-score with sub-score heads plus test-time search (DrivoR / TOAD: +1.7 navhard EPDMS); synthetic data (SimScale: +5 to +8.6 navhard EPDMS) (R).

### 2.8 What the dataset and schema must support (next step)

> **Update 2026-10-18:** training data is now its own deliberate workstream. `docs/training_data/README.md` is authoritative for its requirements, process and decisions; this section is the original input to it.
**Source: NAVSIM navtrain** (OpenScene / nuPlan logs). Verified in `navsim/common/dataclasses.py` (V):

| Field | Content |
|---|---|
| Object boxes | x, y, z, length, width, height, heading. Auto-labels from nuPlan's offline perception, not human annotation (V, `nuplan_schema.md`) |
| Object metadata | class names, 3D velocity (a network estimate), instance and track tokens (consistent across frames) |
| Ego | pose, velocity, acceleration, driving command |
| Timing | 2 Hz; default scenes are 4 history + 10 future frames |
| Planning target | 8 poses over 4 s |
| Test-time history | 1.5 s span |

**Other sources:** tabulated in `docs/training_data/DATASETS.md` (2026-10-20). Proposed next source: the raw nuPlan DBs for the same logs (20 Hz). nuScenes plus Nu-X remain an option for MVLAD-AD comparability.

**Requirements:**
- Store **raw continuous** ego and object states. Keep tokenized views as versioned derivatives, so the C2 variants can be generated from the same data.
- Store motion inputs from **both** ground-truth tracks and the **deployable tracker** run on the same sensors. Record provenance and tracker-quality metrics, for C1 and its robustness curve.
- Keep explicit frame and coordinate conventions, ego-motion compensation and timestamps.
- Store references for the multi-frame image baseline at matched token budgets, plus token-count accounting.
- Released reasoning text for navtrain exists only as model-written, hindsight QA (ReCogDrive, 752k QA; V). Generate our own labels offline with a large model (e.g. Gemma-4-31B), version the model and prompt, and compare against ReCogDrive in the P5 pilot.
- **Never train on navtest / navhard / warmup** (NAVSIM rule).

### 2.9 Risks and blockers
- **MVLAD-AD weights:** resolved 2026-10-18. The fork's Git LFS store returns 404, but the official repo's media URLs serve every object, with sizes and sha256 matching the pointers (V). `scripts/download_mvlad_weights.sh` fetches and verifies them.
- **Claim 3 needs physical hardware:** a Jetson AGX Thor dev kit (DRIVE Thor proxy), ideally plus a Jetson AGX Orin.
- **Data scale gap:** AUGUstus's 94.6 PDMS used 512 H800 GPUs, 318K h of video and 513B tokens (V). Our results must be framed as controlled comparisons, not leaderboard chasing.
- Several NAVSIM and architecture numbers are self-reported (R), and the official leaderboards were unreachable from this environment.
- **No LiDAR on navhard / v2 test frames:** for the 2025 challenge, none was given for "any test frames (real or synthetic)" (V, NAVSIM issue #63). Any perception scored on navhard must be camera-only.

---

## 3. Open decisions for the researcher [open]
1. Accept the reframed claims (C1–C3 under the token-budget thesis)?
2. ~~Fix "the edge device" as one Jetson AGX Thor?~~ **Answered 2026-10-20:** no fixed compute limit; lower compute in general. Which hardware to measure on stays open (item 6).
3. On-device reasoner = **Gemma-4-E2B/E4B**, with 12B/31B used only offline as labeller or teacher?
4. Action head = **separate light masked-diffusion head** on cached VLM states, instead of MVLAD-style diffusion inside the LLM?
5. Primary metric = **navhard EPDMS**?
6. Hardware access: can we get a Jetson AGX Thor?
7. ~~Single-frame pilot without motion context?~~ **Answered 2026-10-20:** yes for now. Multi-frame and motion data are on the back burner; the oracle gate (`docs/archive/OBJECT_MOTION.md` §5) is the way back in.

## Key sources (accessed 2026-10-16)
- NVIDIA TensorRT Edge-LLM benchmarks (v0.10.0) and support matrix: https://github.com/NVIDIA/TensorRT-Edge-LLM (`docs/source/user_guide/performance/performance-benchmarks.md`, `.../getting_started/support-matrix.md`)
- GR00T N1.7 on Jetson Thor: https://github.com/NVIDIA-AI-IOT/jetson-ai-lab/blob/main/src/content/tutorials/vla/groot_n17_on_thor.md
- AUGUstus: https://github.com/haha-yuki-haha/AUGUstus · ReflectDrive: https://github.com/pixeli99/ReflectDrive · WAM-Diff: https://github.com/fudan-generative-vision/WAM-Diff · WAM-Flow: https://github.com/fudan-generative-vision/WAM-Flow · DriveFine: https://arxiv.org/abs/2602.14577 · ReflectDrive-2: https://arxiv.org/abs/2605.04647 · E0: https://arxiv.org/abs/2511.21542
- Tracking-Meets-LMMs: https://github.com/mbzuai-oryx/TrackingMeetsLMM · DriveVLM: https://arxiv.org/abs/2402.12289 · ORION: https://arxiv.org/abs/2503.19755 · Driving on Memory: https://arxiv.org/abs/2608.31029 · DriveZero: https://github.com/XiaomiAutoL3/DriveZero
- Think at 5 Hz, Act at 20 Hz: https://arxiv.org/abs/2607.15621 · ASSCG: https://arxiv.org/abs/2606.25509 · DualDriveVLA: https://arxiv.org/abs/2602.10719 · Real-time chunking: https://www.physicalintelligence.company/research/real_time_chunking · MomAD: https://arxiv.org/abs/2503.03125
- NAVSIM SOTA: FPD-Drive https://github.com/CountNemoChan/FPD-Drive · DriveVLA-M0 https://github.com/ZebinX/DriveVLA-M0 · NAVSIM dataclasses https://github.com/autonomousvision/navsim/blob/main/navsim/common/dataclasses.py
- Quantization: OmniDrive deploy https://github.com/NVlabs/OmniDrive/blob/main/deploy/README.md · QuantVLA https://arxiv.org/abs/2602.20309 · DLLMQuant https://arxiv.org/abs/2508.14090 · Quantization meets dLLMs https://arxiv.org/abs/2508.14896
- Token pruning: FastDriveVLA https://arxiv.org/abs/2507.23318 · Prune2Drive https://arxiv.org/abs/2508.13305 · ETA-VLA https://arxiv.org/abs/2603.25766
- Prompt evidence: AD-MLP https://github.com/E2E-AD/AD-MLP · Is Ego Status All You Need https://arxiv.org/abs/2312.03031 · DriveBench https://github.com/drive-bench/toolkit · ReCogDrive https://github.com/xiaomi-research/recogdrive
- Edge perception: CUDA-CenterPoint https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-CenterPoint · CUDA-PointPillars https://github.com/NVIDIA-AI-IOT/CUDA-PointPillars

---

## Decision log

| Date | Decision / change | Status |
|---|---|---|
| 2026-10-16 | Initial direction recorded (system, claims 1–3, supporting 4–6, next step = dataset + schema). Qwen3.5 = fast pilot, Gemma 4 = slow reasoner. Prompt engineering and quantization added as work packages. | agreed |
| 2026-10-16 | Research assessment added (§2). Proposed: reframe claims as C1–C3 under the token-budget thesis; quantization mandatory; on-device size limits; drop whole-trajectory vocabularies as standalone; navhard EPDMS primary; separate light diffusion head; open decisions listed in §3. | proposed |
| 2026-10-18 | Researcher chose the first work items: (1) a quick MVLAD-AD baseline on NAVSIM; (2) start the training data for the Qwen pilot and Gemma reasoner. The §3 decisions are still unanswered. | agreed |
| 2026-10-18 | Built the NAVSIM bridge (`navsim_tools/`, `inference/predict_navsim.py`), the data pipeline (`data_pipeline/`, schema v0.1 in `docs/DATASET_SCHEMA.md`), Anvil job scripts (`scripts/anvil/`) and the runbook (`docs/RUNBOOK_NAVSIM.md`). The Python tests pass against the real NAVSIM v1.1 and v2 devkits on synthetic logs. GPU inference and the Slurm scripts are not yet run on Anvil. | done |
| 2026-10-18 | Measured MVLAD-AD's shipped 256-token codebook: 0.54 m mean rounding error at 1 s; centres stop at 54.6 m ahead (§2.2). | done |
| 2026-10-18 | Researcher: separate the two workstreams. (A) NAVSIM evaluation: deterministic, lower priority. (B) Training data: the foundation for months of research, so do it deliberately. The data code is now **prototype v0.1** (not for experiments); the design process, prototype limitations and open decisions D1–D11 are in `docs/training_data/README.md`. Code, tests, jobs and docs split by workstream (`navsim_eval/`, `data_pipeline/`, shared `navsim_tools/`). | agreed |
| 2026-10-20 | Surveyed other open datasets (now `docs/training_data/DATASETS.md`). Found: NAVSIM's object boxes are nuPlan offline-perception auto-labels (V); released navtrain reasoning text exists (ReCogDrive, model-written; V). Proposed: the raw nuPlan DBs for the same logs as the next source (D6); ReCogDrive as a comparison arm in the P5 pilot (D9). | proposed |
| 2026-10-20 | Researcher is leaning (not final) towards a single-frame pilot without previous motion context, if feasible, and accepts that this weakens the claims. Researched ways to obtain object motion (`docs/archive/OBJECT_MOTION.md`) and tabulated every surveyed dataset (`docs/training_data/DATASETS.md`). Proposed: keep C1 open behind an oracle-motion gate; any tracker scored on navhard must be camera-only. | open |
| 2026-10-20 | Researcher: C3's idea stands, but the goal is to **lower compute in general**, not to meet a set compute limit. Edge tiers and budgets become reference points. | agreed |
| 2026-10-20 | Researcher: multi-frame and object-motion data go on the back burner (C1 deferred). Next: training data for the two small models (fast pilot, reasoner). P1 requirements drafted in `docs/training_data/P1_REQUIREMENTS.md`. | agreed |
| 2026-10-20 | Researcher: single-frame training data should come from several datasets, for quality and quantity, not navtrain alone. Proposed: navtrain stays the target for fine-tuning and evaluation; shortlist, mixing rules and training stages in `docs/training_data/P1_REQUIREMENTS.md` §3. | agreed (principle) |
| 2026-10-22 | Researcher: the starting objective is the highest NAVSIM score under constrained compute, with inputs and outputs tailored to NAVSIM, including output rate (Hz) and smoothing. A collaborator's suggestions (focus on efficiency and explainability; smoothing post-processing; frequency-domain trajectories) are recorded as context only. Analysis and proposed experiments: `docs/archive/NAVSIM_TAILORING.md`. | agreed (objective) |
| 2026-10-22 | Researcher: planning comes first; build less aggressively. For now, gather frames with their recorded driving pattern, plus reasoning text where it exists, and write our own where it doesn't. The raw data of each candidate source and the path to training samples are laid out in `docs/training_data/DATA_ATLAS.md`. | agreed |
| 2026-10-27 | Researcher, for the first pretraining build: OpenScene trainval only, until access to other sources is confirmed; **native images, not rectified** (the aim is a general-purpose model that learns every camera, which the researcher sees as a stronger paper claim; rectify only if results are poor); front camera only; a small first test of 10k–100k samples. Execution plan with gates: `docs/training_data/PRETRAIN_V1_PLAN.md`. | agreed |
| 2026-10-27 | Researcher: no persistent storage for now; the small first build is saved locally inside the repo (`data/pretrain/`). Proposed: because the repo is public and nuPlan's terms on sharing derived data are not yet checked, only ID lists, manifests and aggregate statistics are committed; images and per-frame tables stay git-ignored (`PRETRAIN_V1_PLAN.md` §5). Code for steps 1–2 (metadata index, Gate 0 audit) written and tested on synthetic logs. | agreed (local storage); proposed (what is committed) |
| 2026-10-29 | Researcher: at this small scale the data build runs locally, on the researcher's own computer, not on Anvil; cloud compute for fine-tuning, maybe. Local runner: `scripts/local/pretrain_v1_index.sh`. | agreed (local build); open (fine-tuning compute) |
| 2026-10-30 | Researcher: keep the route command as a model input for now (NAVSIM provides it in every test sample; it is the route-based kind, not derived from the future path). Later, possibly perturb or drop commands in training (e.g. random dropout to "unknown") to test how much the model leans on them; relevant mainly if we move beyond NAVSIM. Done in the training loader, so the stored data does not change. | agreed (keep); open (perturbation) |
| 2026-10-31 | Gate 0 (archive choice). Researcher: about 10 GB of training data on the local computer, and more variety. Chosen: option A of the archive simulation — stream all 200 camera archives (1,242 GB downloaded, nothing but the selected JPEGs kept) and draw v1-pilot (45k train + 2k dev, ~9.9 GB, D) from every log, with the train split balanced over city × lateral manoeuvre. Proposed: the balance strength (α = 0.5), the archive order (most variety per GB first) and a smoke set from the first 20 archives (10k + 1k, 83.5 GB). `PRETRAIN_V1_PLAN.md` §1–§3, §6. | agreed (size, all archives, balanced train); proposed (parameters) |
| 2026-11-01 | Researcher: "keep going until we are completely ready to train"; a first test model will likely be fine-tuned on Together.ai, perhaps also Anvil, with Ollama mentioned; wants a cost estimate. Done: steps 4 and 7 run on the smoke set (all checks pass; Gate 1 report written, renders checked by Claude); step 5's full fetch started before the researcher's Gate 1 look, because the selection was fixed at Gate 0; step 6 coded. Fine-tuning code for a Qwen3.5 pilot (LoRA, path as text) in `pilot_sft/`, with platforms and costs in its README. Facts that shape the choice (V, 2026-11-01): Together.ai fine-tunes vision models only from Qwen3.5-4B up (not 2B) and cannot take LLaDA-V; Ollama cannot fine-tune; Anvil charges 1 SU per GPU-hour. Proposed: first test = Qwen3.5-2B on Anvil (or Qwen3.5-4B on Together.ai), text waypoints, scored by open-loop ADE/FDE against the constant-velocity baseline. | agreed (go ahead to training-ready); proposed (test-model setup); open (Gate 1 look, platform) |
| 2026-11-03 | v1-large: v1-pilot's rules and seed with n_train 100,000 (2.0 s spacing caps train at 103,382, V) and v1-pilot's 2,000 dev samples (byte-identical, V); built on Anvil in its own folder; canonical checks pass (V, 2026-11-04); not released. Researcher, 2026-11-03: "if we can store on Anvil then I would be okay with putting a larger training set on Anvil". `PRETRAIN_V1_PLAN.md` §10. | agreed (larger set, Anvil); proposed (parameters); open (Gate 1 look, Gate 2) |
| 2026-11-08 | Researcher: "This seems about right to me"; "work on expanding and improving the dataset ... do your best to stay true to what I have defined so far". v1-xl = v1-large's rules with train anchors ≥ 1.0 s apart, 200,000 train (V), containing all of v1-large, dev = v1-pilot's 2,000 pinned by token; CAM_F0 images packed into uncompressed archive files (Anvil file quota), built on Anvil scratch with nothing deleted. Proposed: superset/pinning mechanics; v1-xl-nd, a 176,232-row subset without Las Vegas near-duplicates (near-duplicates ≤ 1 s 23.9% vs 42.2%, V) for an A/B; label-conflict list (report only). `PRETRAIN_V1_PLAN.md` §3 rule 7, §9, §10. | agreed (v1-xl at 1.0 s, about 2×, same rules and dev, packing); proposed (mechanics, v1-xl-nd, pack format); open (Gate 1 look, Gate 2, NAVSIM-mix tilt, unknown-command rows, standstill depth, dev–navtrain overlap, where to keep a copy after the Nov 16 scratch flush) |
| 2026-11-09 | Finding (V, 2026-11-08, Anvil): NAVSIM v1.1's scene filter `warmup_test_e2e` (the 2024 challenge warm-up split; 563 tokens in the 62 navmini logs; NAVSIM's navtrain holds 446 of the tokens) is missing from NAVSIM main, which our guard reads, so the index did not guard it. Our train sets hold warm-up tokens: v1-pilot 36, v1-large 57, and 148 in the first v1-xl plan (V). `CLAUDE.md`: never train on warm-up. Lead's decision: from v1-xl on, no TRAIN anchor whose sample window could overlap a warm-up scene's. Proposed: scene-level, ±7.0 s in the same log (the windows overlap up to 6.5 s apart), with the scenes placed from the index and OpenScene's metadata. v1-xl is re-planned: 200,000 train with 0 rows within 7 s; it leaves out 1,727 v1-large rows, so it holds "v1-large minus the warm-up window"; v1-xl-nd 176,352 (V). Dev is unchanged (byte-identical; it holds 3 warm-up tokens, reported). Earlier sets and runs are unchanged and flagged (rows within 5 s: v1-pilot 692, v1-large 1,312, V). `PRETRAIN_V1_PLAN.md` §10. | proposed (±7 s scene-level window; new v1-xl and v1-xl-nd token files); open (log-level instead of scene-level? retrain or flag the v1-pilot and v1-large runs? add NAVSIM v1.1's filters to the index guard?) |
| 2026-11-09 | Researcher: "I like the navtrain data. I mean any extra data will always boost performance. So we should aim to collect lots of data" (with 2026-11-08's "curate for quality and variety, no overly repetitive data"). Proposed: one v1.0-pool build on Anvil that extracts the whole 0.5 s train pool once (v1-all: 426,694 train and v1-xl's pinned 2,000 dev, 428,694 frames, fresh packs) and four views of it: v1-nt = navtrain minus dev logs minus the ±7 s warm-up window (80,626); v1-xl-mix = v1-xl-nd plus the pool's rows outside Las Vegas and its Las Vegas turns, sideways shifts and brakes, stay-stopped thinned to 1% by a pinned draw (238,034); v1-nt-mix = their union (259,929); v1-all (V: the plan and an independent recount agree on every count and SHA-256). Maneuver labels moved to `navsim_tools/maneuvers.py`, shared with the failure analysis. The warm-up rule stays scene-level ±7 s [proposed]: whole-log guarding would hit 41–43 warm-up logs with 1,377–16,444 train rows (V). `PRETRAIN_V1_PLAN.md` §11. | agreed (collect lots of data, navtrain's included); proposed (the four sets, their rules, the build); open (scene- or log-level warm-up, navtrain's 18,048 rows in dev logs, density of v1-nt and v1-all) |
| 2026-11-09 | Researcher, on the architecture page: the macro plan (Qwen3.5 pilot → light head on its hidden states → K plans → selector; RL on the PDM score; reasoner in the slow loop) is "right on the macro level"; build the **masked-diffusion head first, then the DiT**; add **4 past poses** as ReCogDrive gives its VLM ("not exactly, but incorporating that specific aspect"). Done: prompt `pilot_v1.2` replaces the 3 past (x, y) positions with 4 poses (x, y, heading) at −1.5, −1.0, −0.5 and 0 s, 2 decimals, in our wording; the rest of the prompt is unchanged. v1.1 stays the default; v1.2 views are built next to it (`views/pilot_v1.2/<set>`, linked `<set>-p12`); each run records its prompt version and NAVSIM prediction follows it. Architecture work itself waits for the researcher's go. | agreed (macro plan, head order, 4 past poses); proposed (the v1.2 wording and mechanics) |
| 2026-11-10 | Researcher: "actively building the dataset in as large steps as possible. Its a safe assumption to think that more data will do better, so long as it meets quality standards. Additionally its much faster to trim data then it is to get new data. Try to max out the available data first then train." On re-splitting dev (lead's proposal): "If it does not harm the integrity of training go for it." Dev was re-split for this build. Proposed: one v1.0-full build that extracts every frame passing the quality rules outside the ±7 s warm-up window once (690,529 frames, 261,884 not in v1.0-pool); dev-v2 = 2,000 anchors from 40 held-out nuPlan val logs in 13 whole drives (navtest's city mix, the fewest navtrain rows; navtrain tokens first, then rows with a known command, ≥ 1.0 s apart, pinned draw); v1-full = every such row of the TRAIN logs and the 185 released val logs, unthinned (675,701 train; 594,978 with the old dev); the held-out logs' 14,828 rows are extracted, in no view. The old dev (dev-v1) is kept for the record: 1,670 of its rows are now training rows, so dev scores before and after are comparable only by re-evaluating earlier adapters on dev-v2 (clean: no earlier set trained on a val log). nuPlan's train/val split is by drive (V), and dev-v2 keeps whole drives out. `PRETRAIN_V1_PLAN.md` §12. | agreed (max out the data first; re-split dev); proposed (dev-v2's rule and draw, the known-command fill, the sets, the build); open (stay-stopped is 32.9% of v1-full's train; vehicle-day isolation; scene- or log-level warm-up) |
| 2026-11-11 | Researcher, after v1-nt (navtrain only, 80,626) scored 0.829 PDMS, ahead of the 176k set (0.807): test two things, which dataset type is best (assume more is better within a type) and training parameters, with short "mini" runs allowed for screening; "the best results come from showing a variety of harder data. This is crucial because we can save compute"; standstill frames "are important, you should thin them so we don't waste compute but they should not be omitted"; no mirroring ("I don't really want to deal with anything that adds in"). Then: "Ok keep going I want to see how far we get with just this. Then we will introduce things like action heads and RL. As well as narrators I think." So the pilot is pushed on data and SFT settings alone first: the 490k set (v1-full-thin) against **v1-hard** (236,133 = every navtrain frame, the moving frames at least as hard as navtrain's easiest quarter by the constant-velocity endpoint error, and standstills thinned to one per 20 s; `data_pipeline/v1/derived_sets.py`), parameter minis on both, a 490k → navtrain staged fine-tune, then each set at the winning settings (schedule in `docs/archive/EXPERIMENTS.md`). Action heads, RL and narrators come after. | agreed (direction); v1-hard rule proposed |
| 2026-11-11 (evening) | Researcher, on demo v4 (best model + human path, 12 hard scenes): "for future demos I think it would be better if we could get a longer form bird eye's view. Also on Navsim make sure we aren't just getting a single run in but actuall updating the path during the entire 4s or drive time. There are a couple scenarios where it changes after 4s, the car ahead stops, more vision is unblocked, etc. I want to know how the model is able to react to that as well." Also: "just continue the work for now. I don't see any trajectory changes necessary until more results come in." **Fact (V, NAVSIM v1.1):** PDMS scores one plan made at t=0, tracked for 4 s, while the other agents replay the log. It never re-plans. **Proposed:** (1) a re-planning replay for the demo and for analysis. Over a ~20 s window of a navtest log, the model re-plans every 0.5 s from that frame's logged CAM_F0 image and ego state; the bird's-eye view shows each new plan with the road users and the human path. Anvil has every navtest log's CAM_F0 at 2 Hz (147 logs), so no new data is needed. Limit: the car stays on the human's path, so this shows how the plan reacts (a car ahead stops, a view opens up) but not where the model's own driving would lead. (2) True closed loop, where the model's plan moves the car and the camera view follows, needs novel-view rendering: NAVSIM v2's two-stage pseudo-simulation with synthetic views, or a simulator. That waits for the researcher's go. | Training plan unchanged. (1) is built alongside the runs (code + tests; a few minutes of GPU inference between queue jobs) and shown with the next key result. (2) [proposed] |
| 2026-11-11 (~19:50) | Researcher, after reading the v1.2 prompt: "The prompt is fine. I like its minimal. Go for 7 minis. I like this. Right after that we should train the 490k versions. We should also test of Navsim the results of the minis as we get them. Lastly, once we get all our 490k we can start playing around with the rest of the architecture and modifying the 490k models themselves (prompting, context, swapping vision encoders, RL, diffusion, etc)." Prompt v1.2 confirmed. 7 minis instead of 18: both sets × seeds 0/1, plus ego dropout 0.25 and 0 and vision trained on v1-hard. Full 4-epoch runs on the 490k set and v1-hard start right after, provisional at the standard recipe and restarted if a setting wins. | [agreed] (details in `docs/archive/EXPERIMENTS.md`). Architecture work (prompting, context, vision encoders, RL, diffusion) starts on the 490k models once their full runs are scored |
| 2026-11-12 | Minis scored on all 12,146 navtest scenes (V). At equal compute (40k samples), v1-hard beats the 490k set by +0.036 and +0.037 PDMS at seeds 0 and 1. The seed-to-seed gap is 0.007–0.009. Training the vision encoder beats v1-hard seed 0 by +0.036 (CI +0.031 to +0.041); ego dropout 0.25 is within noise; ego dropout 0 is pending. By the agreed rule, both full runs (490k and v1-hard, 4 epochs) restart with the vision encoder trained. The standard-recipe 490k run is parked with its checkpoint. Each full run now predicts NAVSIM before its long evals (`TRAIN_ONLY=1`). | [agreed rule applied]; table in `docs/archive/EXPERIMENTS.md` |
| 2026-11-16 | Researcher, on a progress report that set our pilot beside the rivals' headline scores: "The context is wrong, give me the numbers before their RL or anything else." Done: the rivals table (§2.2) gains a column with each score before RL or test-time extras, plus a list of other SFT-only navtest scores (R). Our SFT-only, single-pass pilot is compared with those; RL headlines only once we have RL. | agreed |
| 2026-11-19 | Researcher, on the final report: onboard compute (Jetson AGX Thor timing, on-device latency, in-vehicle compute) "is not part of our plan" and "not a goal". Removed from the reports and from the plan; Claim 3 and §2.3 are background only. The report's last next step is now "other improvements" (quantization, prompt engineering and similar). The fast loop keeps its 5 Hz target. | agreed |
| 2026-12-02 | Researcher, on the overnight results: "the goal is a single consistent best model ... I personally care most about the collision score" and "the most usable product from this stage will be a single best model". The product is one set of weights: the single-model pick (docs/archive/HEADS_PLAN.md R28) scores navtest PDMS 90.94 with 1.79% collision scenes (`docs/navsim_eval/results/heads_r28_single_pick_2026-12-02.json`). The collision study (navdev) found the remaining collisions late in the 4-s plan, behind slower or stopped vehicles; the researcher: this "informs us greatly about what we might need in the slow loop" (waiting at a red light, keeping distance). Asked for the next stage, the researcher: "You should have been doing RL on 0.8B already". All RL so far trained only the 41M path generator on the frozen 0.8B. **Next stage [agreed]: RL on the whole fast model (the 0.8B reader and the path generator together), then the slow loop's advice.** |
| 2026-12-02 | Researcher, after asking for a stock-take: "for future reference and work though going forward it is best to remove the K plans and Selector from the architecture diagrams. Same goal, increase the score as much as you can. Avoiding collisions on the actual Navsim is a priority. Plan this out, research if you need, be inspired by other works and RL/LLM principles"; on RL of the 0.8B: "Try not to spend overly long". **The target system no longer has K plans or a learned selector [agreed]**: they helped only without RL (docs/archive/HEADS_PLAN.md R14 and phase 6; those results stay on record). The fast loop is inputs → 0.8B pilot → path generator → one path, with RL on the NAVSIM score; the slow loop (a reasoner over several frames, advice into the fast loop's inputs, narration) is unchanged. The plain final report is now a live report built around this planned system (local, `navsim_demo_renders/`). Next: an RL plan for PDMS and navtest collisions, with a literature pass (`docs/archive/RL_PLAN.md`). | agreed (architecture, goal); proposed (the plan) |
| 2026-12-02 | Researcher: "NAVSIM on Anvil is the gold standard for reported numbers. The 743 scenes are very useful for quick testing but in reports and more official decisions we should be using Anvil NAVSIM"; and score many variants on the full navtest, since "RL seems to have shown some memorization to local tests and data". **[agreed]** Two names from now on: the **NAVSIM test** (navtest, all 12,146 scenes, NAVSIM v1.1's official scorer, run on Anvil): every reported number and every official decision; and the **quick check** (navdev, 743 held-back scenes from 11 drives; navdev_all, its 2,000-scene superset, is the wide quick check): fast screening only, never a reported result. When several candidates are compared on the NAVSIM test, the chosen one's own score is optimistic, so the report adds the 2-fold drive cross-validation estimate (`navtest_summary.py`). Desktop navtest scores use the same scorer and matched Anvil exactly (H1, 2026-11-19); R32's batch re-scores R28 and R31 on Anvil as a check. | agreed |
| 2026-12-02 | Researcher, ~21:50: "let's stop and recollect here it seems unlikely RL on the 0.8B model will actually noticeably help. So write up reports and documentation. Then I want to discuss the next steps in more detail." **[agreed]** The RL push stops: no new RL runs. Measured on the NAVSIM test (`docs/archive/RL_PLAN.md` section 5): a fixed speed step after the network (6% slower: 91.25 PDMS, 156 collision scenes against 90.94 and 218) beats every collision-aware RL arm at matched collision counts (by 0.2–0.5); more RL on the path writer adds +0.12 to +0.17 at matched speed (within noise); the remaining collisions are mostly below 6 m/s (moving off, slow traffic). Step C (RL on the whole fast model, already at update 2,828 of 3,000) finishes and is scored so the question has a measured answer. Open: the product's speed (94% or about 90%) and weights (single model or B0); D1/D2 sign-off; the next stage's details (the researcher's order: quantization and prompt engineering first, the reasoner and narration last). |
| 2026-12-02 | Researcher, ~22:20–22:35, the next stage: quantization first as a quick benchmark with timing ("the max regular Hz"); then "the real problem ... is a problem of managing context": simulate a neutral reasoner before collisions to find what context helps, then get it automatically; everything builds on the best model (no path-writer retraining on the side); a full 0.8B retrain or post-training with advice data is likely; the reasoner is a slower, "very chill hands off driving instructor" giving general cues ("car ahead braking", "bike on right", "upcoming left turn"); narration runs at the fast loop's rate and is a separate track; perfect advice is fine to look for, never a goal; strong candidates go to the full NAVSIM test without hesitation, the goal is the highest score with emphasis on no collisions. **[agreed]** Plan and registered rules: `docs/archive/CONTEXT_PLAN.md`. |
| 2026-12-03 | Researcher, ~10:30: "I think I want 90% speed to be the default." **[agreed]** The default system is H1's 0.8B + B0's path writer + the fixed 90% speed step (NAVSIM test 91.28 PDMS, 136 collision scenes, 1.12%). And: "Yes, feel free to change the training data. It is important however to do so iteratively with good documentation. This should not yet be fully automated data annotation yet, to do so we will probably use a larger model vision model honestly. But for now just annotate a couple hundred or so yourself and we will use that." **[agreed]** Instructor cues v0 are hand-annotated (`docs/training_data/README.md` D12, `docs/training_data/cues_v0/`). |
| 2026-12-03 | Researcher, 20:04, after the default system's full speed curve on Anvil's NAVSIM test (100% 90.98 PDMS / 220 collision scenes, 97% 91.31 / 182, 94% 91.43 / 156, 90% 91.28 / 136, 85% 90.93 / 118, 80% 90.26 / 104; `docs/navsim_eval/results/default_speed_curve_anvil_2026-12-03.json`): "Let's actually go with 94% as the default. We can try to tackle collisions in another way, since collisions don't converge on a single speed it seems." **[agreed]** The default system is H1's 0.8B + B0's path writer + the fixed 94% speed step (91.43 PDMS, 156 collision scenes, 1.28%). Context study iteration 3 (the instructor-cue branch) tied plain slowing on the NAVSIM test, confirmed on Anvil (`docs/archive/CONTEXT_PLAN.md` section 4). Also on narration: "You have to be careful because even if we use the same model, it might not necessarily say what it does. Even more so if we just tack on another model." Narration must be shown to match what the driver does and why; proposal (open): an intervention test bed. | agreed (speed); open (narration) |
| 2026-12-03 | Researcher, ~20:08: "Go, keep going till I stop you ... Autonomously go through and work on narration and advice integration"; ~20:10: "We can go for 2hz too btw, but that is the slowest possible." Results the same night (registered before each run): **narration** (`docs/archive/NARRATION_PLAN.md`): masking each road user out of the camera and re-running the default system shows its plan depends mostly on the car ahead (84% when stopped, 62% moving) and rarely on pedestrians (2%) or bikes (5%); language-model narrators (a separate Qwen3.5-2B 25%, the driver's own 0.8B 13%) name causes the driver did not react to, confirming the researcher's concern; live masking costs 111-314 ms per step (fits 2 Hz) and keeps the why honest, but naming road users needs object proposals (a tracker). **Advice** (`docs/archive/CONTEXT_PLAN.md` section 5): a simulated line on every training scene is still ignored by a learned branch (iteration 4); the car ahead's state applied as a rule after the network (the car-ahead guard, recordings at t <= 0) gives 91.71 PDMS with 121 collision scenes against the default's 91.43 and 156 on the Anvil NAVSIM test (iteration 5), needs that car's speed and braking measured well (iteration 6), and extending it to every road user over-brakes (iteration 7). Open for the researcher: the deployable source of the car ahead's state (a probe of the 0.8B's features, past frames, or a tracker). | proposed (next step) |
| 2026-12-04 | Researcher, ~09:05: "Yes. I approve. Go, autonosmously. We are at a stage where you have freedom" (past frames, RL_PLAN D2). **[agreed]** Results the same morning (`docs/archive/CONTEXT_PLAN.md` section 5, each registered before its runs):
- **Camera probes fail:** a probe of the 0.8B's features does not know the car ahead's motion (iteration 9: guard 91.41 / 156, no change). With its two previous steps' features (iteration 10) it is unbiased but noisy, and the guard gets worse (90.27 / 205).
- **Lidar tracker works:** a geometric tracker with no learning, on the lidar a NAVSIM agent receives (iteration 11), tracks the first obstacle along the plan's path to 0.5 m and 0.35 m/s. The guard fed by it has **96 collision scenes against the default's 156**, at 91.32 PDMS (-0.11, -0.40 to +0.18).
- **Open:** this adds lidar as an input to the system (for the guard only). Iteration 12 tests speed with the lidar guard. | proposed (lidar as an input) |
| 2026-12-04 | Iterations 12-14 (`docs/archive/CONTEXT_PLAN.md` section 5; settings chosen on navdev_all, navtest scored once): the lidar guard that skips objects hanging above the road gives the default system **91.64 PDMS with 98 collision scenes (0.81%)** against 91.43 and 156 (1.28%), a deployable candidate by the registered rule. Proposed: adopt default system + lidar guard as the new default (adds lidar as an input; the researcher's call). | proposed |
| 2026-12-07 | Researcher, ~09:00, after the Dec 4-6 results (none beats the default; the narration is faithful): the system becomes **"default with narrator"**: the default drives, a narrator explains each path. Train a 0.8B narrator without the reasoner on the 4090, and explore larger narrators trained on Anvil. Camera-only collision work is on hold. Keep the Anvil scratch data prudently. Make a new report. **[agreed]** Plan: `docs/archive/NARRATION_PLAN.md` N5. |
| 2026-12-08 | Researcher, ~10:00: "I want to shift towards focusing on explainability ... expand the capability". Priorities: explain what the driver reacts to (as much as possible), then more kinds of reasons, then verification of each reason offline ("not live, verify in post"). "Ideally we aim for single model." **[agreed]** Plan: `docs/archive/NARRATION_PLAN.md` N6 (single model: H1 frozen, one reading of the frame, a narration LoRA on the answer tokens; labels from masking road users in the default's own input). |
| 2026-12-08 | Researcher, ~21:55: "Improvements are good, but my goal is much higher. Something closer to a 90% faithful narration. I want a narrator module of the driving system essentially ... I would rather have a model more faithful to the driver than to the scenario. For example, if no car is seen and then there is a collision this is preferred over a car being mentioned." Target: about 90% driver-faithful (N2a's measure: against the driver's own masked re-runs, never the scene). Next: NARRATION_PLAN N7, the driver explains itself (live self-masking of camera detections). [agreed: the goal; N7 is proposed] |
| 2026-12-11 | Researcher: "Let's pause. I think we should stop here and report the work. Then we will start working on more of a research approach". Explainability paused (narrator in use: N14 + gate; report `navsim_demo_renders/explainability_report_2026-12-11.html`). Next direction: "single-camera planners avoid collisions only by slowing down", designed in `docs/archive/SAFETY_STUDY_PLAN.md`. [agreed: pause and direction; the plan is proposed] |
| 2026-12-12 | Researcher: "I approve the plan": the safety study `docs/archive/SAFETY_STUDY_PLAN.md` is agreed as written. Order per its §8: the single-frame ceiling probe (WP4c) first, the survey (WP1) and the test on our own models (WP2, Anvil CPU) beside it; WP3 after WP4c. The 4090 does safety work while D4 trains on Anvil's H100; D4's chain takes it back when that training ends. §7's three questions stay open; meanwhile the plan's own defaults apply: released weights only, NAVSIM v1 primary with v2 where models report it, explainability kept separate. | [agreed] |
