# Quantization benchmark of the default system (2026-12-02/03)

**Why:** the researcher, 2026-12-02: "I would start with quantization since that is easy, get a quick benchmark ...
Just quantize maybe on 4-5 times, not very essential. Should get time benchmarks as well to test the max regular Hz."
Plan: `docs/archive/CONTEXT_PLAN.md` section 1. Record: `docs/navsim_eval/results/quant_bench_2026-12-02.json`.

**What:** the default system (H1 0.8B pilot, B0 path writer `avg_3000_5000`, 2 flow steps, the fixed speed step).
Only the 0.8B's language-model linear layers are quantized, after the adapters are merged (`pilot_sft/heads/quant.py`);
the vision tower and the writer stay bf16. Nothing is retrained. NAVSIM test on Anvil (navtest, 12,146 scenes, v1.1
scorer), paired by scene with bf16, 95% intervals that resample drives. Timing on the desktop's RTX 4090: one plan at a
time (batch 1), eager PyTorch without compilation, 200 plans after 20 warm-up (`pilot_sft/heads/fast_loop_timing.py`).

## Score at the default 94% speed step

| 0.8B weights | PDMS | vs bf16 (95% CI) | Collision scenes | vs bf16 (pp) | Off-road scenes |
|---|---|---|---|---|---|
| bf16 (today) | 91.43 | — | 156 (1.28%) | — | 193 |
| int8 (torchao, weight-only) | 91.37 | −0.06 (−0.13, +0.01) | 154 | −0.02 | 201 |
| FP8 (torchao, dynamic activations) | 91.43 | +0.01 (−0.10, +0.10) | 155 | −0.01 | 192 |
| int4 (torchao, group 128) | 91.41 | −0.02 (−0.20, +0.13) | 162 | +0.05 (−0.04, +0.15) | 214 |
| NF4 (bitsandbytes) | 91.27 | **−0.15 (−0.30, −0.00)** | **174** | **+0.15 (+0.04, +0.26)** | 196 |

At full speed and at 90% the picture is the same: int8 and FP8 within ±0.03 PDMS and ±3 collision scenes of bf16;
int4 adds off-road scenes (262 against 240 at full speed); NF4 adds collision scenes (238 against 220 at full speed,
+0.15 pp, +0.02 to +0.28).

## Time per plan (batch 1, RTX 4090, eager)

| 0.8B weights | Whole plan, median (p95) | Prepare input | 0.8B read (prefill) | Path writer | Plans per second | Peak GPU memory |
|---|---|---|---|---|---|---|
| bf16 | **69.9 ms** (70.5) | 3.6 ms | 45.9 ms | 20.5 ms | **14.3** | 1.98 GB |
| int8 | 80.2 ms (80.6) | 3.5 ms | 56.2 ms | 20.6 ms | 12.5 | 1.48 GB |
| int4 | 78.2 ms (78.6) | 3.5 ms | 53.9 ms | 20.8 ms | 12.8 | 1.25 GB |
| FP8 | 142.5 ms (143.2) | 3.6 ms | 118.4 ms | 20.7 ms | 7.0 | 1.48 GB |
| NF4 | 124.8 ms (172.6) | 6.1 ms | 65.6 ms | 21.1 ms | 8.0 | 1.24 GB |

## Reading
- **The default fast loop already runs at about 14 plans per second** on the 4090 (bf16), almost three times the
  5 Hz target. The image is read from disk before the clock starts (a camera hands it over in memory).
- **8-bit costs nothing in score or collisions** (int8 and FP8), and saves a quarter of the memory. **4-bit costs
  something:** NF4 adds collision scenes (+18 at 94%, significant); int4 keeps PDMS but adds off-road scenes.
- **Quantization does not make it faster here.** Without compiled kernels, dequantizing the weights at batch 1 costs
  more than the smaller weights save; FP8's dynamic activation scaling costs the most. bf16 stays the fastest.
- **Where the time goes:** the 0.8B's read (46 ms) and the path writer (20 ms for two flow steps of a 41M network, mostly
  per-call overhead in eager mode). Untried speed-ups: compiling or CUDA-graphing the writer, and installing
  `causal_conv1d` (the linear-attention layers now run its slow reference implementation: transformers warns
  "`causal_conv1d_fn` is falling back to its reference PyTorch implementation").
- **To repeat on the final system**, as the researcher expects a larger change once advice or reasoning is fed in
  (longer prompts, a second image).
