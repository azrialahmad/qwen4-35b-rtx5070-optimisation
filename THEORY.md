# Theoretical Ceilings — Qwen4-35B-A3B (`UD-IQ4_XS`) on RTX 5070 12 GB + Ryzen 7 5700X3D + 32 GB DDR4-2666

Generated: 2026-12-07

## 1. Measured Hardware Inventory
Measured via `scripts/hw_probe.py` (no spec-sheet estimates):
- **GPU:** NVIDIA GeForce RTX 5070 (12,199 MiB total, ~11,036 MiB free at idle, PCIe 4.0 x16, Driver 617.14 / CUDA 13.5 runtime)
  - **Measured D2D VRAM copy bandwidth:** **620.81 GB/s** (92.4% of 672 GB/s spec)
  - **Measured FP16 Tensor Core GEMM (FP32 accum):** **62.08 TFLOPS** (4096³), **64.87 TFLOPS** (8192³) at 2842 MHz / 41°C
- **CPU:** AMD Ryzen 7 5700X3D (8C / 16T, 96 MB L3 3D V-Cache)
- **Host RAM:** 32 GB DDR4 (`16GF2X08QFHH36-135-K`, DDR4-3200 low-CL XMP kit, currently running 2666 MT/s JEDEC)
  - **Measured copy bandwidth (512 MiB buffer > L3):** **35.82 GB/s** (1T) / **33.66 GB/s** (8T)
  - *Note:* Enabling DOCP/XMP to 3200 MT/s in BIOS would raise host RAM bandwidth by ~20% (~43 GB/s).
- **Storage:** `K7000-2TB` NVMe SSD (PCIe 4.0) — hosts model + lazy-mmap'd Engram table.

## 2. Exact Checkpoint Tensor Breakdown (`Qwen4-35B-A3B-UD-IQ4_XS`)
Extracted directly from `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf`:
- **Architecture:** `qwen4exp` — 40 main blocks (`blk.0`..`blk.39`: 30 GDN linear-attention + 10 sparse full-attention, interval 4) + 1 MTP block (`blk.40.nextn.*` + `blk.40.*`)
- **MoE:** 256 routed experts, top-8 active (`8/256 = 3.125%` per token), 1 shared expert
- **Full-attention KV geometry:** 10 KV layers, 2 KV heads, `head_dim = 256`
  - **FP16 KV:** `10 × 2 × 2 × 256 × 2 = 20,480 B/token` (**0.67 GB** @ 32K, **1.34 GB** @ 64K, **2.68 GB** @ 128K)
  - **Q8_0 KV:** `~10,880 B/token` (**0.36 GB** @ 32K, **0.71 GB** @ 64K)

| Component | Exact Size (GB / GiB) | Placement Target | Bytes Read / Target Token (c1, k=0) |
|---|---:|---|---:|
| Dense Attn + SSM + Shared + Router (41 blks) | 1.723 GB (1.60 GiB) | **100% GPU** | 1.681 GB (40 blks) |
| LM Head (`output.weight`) | 0.417 GB (0.39 GiB) | **100% GPU** | 0.417 GB |
| Token Embedding (`token_embd.weight`) | 0.350 GB (0.33 GiB) | GPU / CPU | ~0.000 GB (1 row) |
| Routed Experts (41 blks, ~0.439 GB/blk) | 18.002 GB (16.77 GiB) | **Split: ~15 GPU / ~26 CPU** | 0.549 GB total (0.205 GPU + 0.343 CPU) |
| Engram Table (`per_layer_token_embd`) | 11.520 GB (10.73 GiB) | **CPU + lazy mmap (NVMe)** | ~0.001 GB (sparse O(1) lookup) |
| MTP Projection (`blk.40.nextn.*`) | 0.009 GB (0.01 GiB) | **100% GPU** | Only during draft step |
| **Active Non-Engram Footprint** | **20.50 GB (19.09 GiB)** | **~9.8 GiB VRAM + ~10.6 GiB RAM** | **2.65 GB / token** |

## 3. Theoretical Ceilings (Split GPU/CPU Physics)
Assuming ~15 routed-expert layers (including `blk.40` MTP!) fit on the RTX 5070 alongside all dense weights + 32K–64K KV cache, and ~26 routed-expert layers stay in DDR4-2666 RAM (`35.8 GB/s`):

| Mode | GPU Time / step | CPU Expert Time / step | Total / step | Theoretical Ceiling |
|---|---:|---:|---:|---:|
| **No MTP (`k=0`), 26 CPU MoE layers** | 3.7 ms | 9.9 ms (`0.356 GB / 35.8`) | 13.6 ms | **~73 tok/s** |
| **No MTP (`k=0`), 22 CPU MoE layers** | 3.8 ms | 8.4 ms (`0.302 GB / 35.8`) | 12.2 ms | **~82 tok/s** |
| **MTP `k=1` (est. `a=1.75`), 26 CPU MoE** | 4.8 ms | 19.6 ms (union `1.97×`) | 24.4 ms | **~72 tok/s** *(beats k=0 only if `a > 1.8`)* |
| **MTP `k=2` (est. `a=2.40`), 26 CPU MoE** | 5.7 ms | 28.9 ms (union `2.91×`) | 34.6 ms | **~69 tok/s** *(beats k=0 only if `a > 2.6`, e.g., code)* |
| **If DOCP 3200 enabled (~43 GB/s RAM), 22 CPU MoE** | 3.8 ms | 7.0 ms | 10.8 ms | **~92 tok/s** |

### Key Physics Insights Before Touching Any Flag
1. **CPU MoE layer count (`--n-cpu-moe`) is the #1 lever:** Every MoE layer moved from DDR4-2666 to RTX 5070 GDDR7 saves **~0.38 ms/token** (~3–4% speedup per layer!). We want `--n-cpu-moe` as *low* as safely fits in 12 GB VRAM (~10.5–11.0 GiB ceiling with safe Windows headroom).
2. **Keep `blk.40` (MTP layer) on GPU:** `--n-cpu-moe N` puts the *first* `N` layers (`blk.0..blk.(N-1)`) on CPU and keeps the remaining layers (including `blk.40`) on GPU.
3. **MTP on hybrid CPU/GPU MoE is non-obvious:** Verifying `k+1` tokens expands the sparse expert union on slow CPU RAM by ~`1.97×` (`k=1`) to `2.91×` (`k=2`). We MUST A/B test `k=0`, `k=1`, `k=2`, `k=3` on our fixed panel instead of assuming MTP always wins!
4. **KV cache dtype trade:** Qwen4 has only 10 KV layers (0.67 GB @ 32K FP16). Quantizing KV to `q8_0` only frees ~0.3–0.6 GB (~1 extra MoE layer on GPU) and may hurt attention speed (`gotchas.md`) — must A/B test!
5. **Prefill ceiling (GPU dense + CPU MoE):** GPU FP16 peak is ~64.9 TFLOPS (~32.4 TFLOPS at 50% MFU), while CPU MoE layers run AVX2 on 5700X3D (~0.4–0.6 TFLOPS) — so prefill speed will be bounded by CPU MoE compute & batch size (`-b`/`-ub`) + thread count (`-tb`).

## 4. Strata Per-Expert Cache Theoretical Ceiling (`UD-IQ4_XS` on RTX 5070 12 GB + DDR4-2666)
Unlike `llama.cpp` (whole-layer offload: 18/41 = 44% GPU), Strata caches the **hottest individual experts across all 40 layers** in VRAM (~3,342 experts in 5.30 GiB → **~86% hit rate** out of the box), dynamically streaming misses across **both** PCIe 4.0 x16 (~25 GB/s) and CPU DDR4-2666 (35.8 GB/s) in parallel (~55–60 GB/s combined miss path).

| Mode (Strata on `UD-IQ4_XS`) | GPU Bytes / step | Miss Bytes / step (CPU+PCIe) | Step Time Floor | Theoretical Ceiling |
|---|---:|---:|---:|---:|
| **No MTP (`k=0`), 86% hit rate** | 2.57 GB (`4.14 ms`) | 0.077 GB (`~1.4 ms` overlapped) | ~4.6 ms | **~217 tok/s** |
| **MTP `k=3` (`a ≈ 3.2`), 86% hit rate** | ~4.9 GB verify + ~1.5 GB draft (`10.3 ms`) | ~0.28 GB (`~5.1 ms` overlapped) | ~13–15 ms | **~215–245 tok/s** |
| **MTP `k=4` (`a ≈ 3.7`), 90% hit rate** | ~5.4 GB verify + ~2.0 GB draft (`11.9 ms`) | ~0.25 GB (`~4.5 ms` overlapped) | ~14–16 ms | **~230–265 tok/s** |

- **Stock Strata baseline (`22-strata-iq4xs`):** **143.97 tok/s** median (**~60–65% of practical ceiling**), `2,825–2,934 tok/s` 4K prefill, `3,965 tok/s` 28K prefill.
- **Top expected levers:**
  1. More VRAM expert cache slots (`--vram-reserve-mib 256`, `--kv-grow`, `--kv fp8` / `k8v4`, `--mtp-q4 proj`) — raises hit rate from 86% → 90%+.
  2. MTP depth & confidence (`qwen4_mtp_spec` 4/5, `spec_min_p` 0.3–0.6, `--coupled-draft`, `--lookup-chain`).
  3. PCIe/CPU miss split (`pcie_frac`) + Windows interrupt isolation (`--host-core last/sibling`, `--aux-cpus auto`, `--adapt-async 1`).
  4. Prefill chunking (`--prefill auto` vs `4096`).

