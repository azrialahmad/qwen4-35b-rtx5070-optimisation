# Qwen4-35B-A3B Inference Optimisation on an RTX 5070 12 GB Gaming PC

Systematic, noise-controlled hill-climbing of **Alibaba's `Qwen4-35B-A3B` (`UD-IQ4_XS`, ~57B total stored params incl. 20B Engram table & 2B MTP)** on a single consumer **RTX 5070 (12 GB VRAM) + Ryzen 7 5700X3D + 32 GB DDR4-2666** Windows gaming PC — comparing tuned **`llama.cpp`** vs tuned **`Strata`** back-to-back on **identical GGUF weights**.

> **Headline result:** Pushing single-user decode from **40.1 tok/s** (`llama.cpp` auto-fit baseline) → **54.4–56.1 tok/s** (tuned `llama.cpp`) → **144.0–147.7 tok/s** (stock `Strata`) → **151.9–157.7 tok/s median** (**162–169.5 tok/s on Python/Bash code**) and **4,176 tok/s cold prefill at 27.6K context** with **3/3 exact needle retrieval** — while leaving 1-command start/stop scripts to free 100% of VRAM before gaming.

![Hill-Climb Progression](results/charts/hillclimb_decode.png)

![Head-to-Head llama.cpp vs Strata](results/charts/head_to_head.png)

---

## Executive Summary (Same PC, Same Day, Identical `UD-IQ4_XS` Weights)

| Metric | `llama.cpp` Baseline (`01-ctl-autofit`) | Tuned `llama.cpp` (`21-champion`) | Stock `Strata` (`22-strata-iq4xs`) | **Tuned `Strata` (`s18-vram-res128`)** | Measurement Method |
|---|---:|---:|---:|---:|---|
| **Single-user decode (`c1` median)** | 40.05 tok/s | 54.41–56.08 tok/s *(+36–40%)* | 143.97–147.70 tok/s | **151.90–157.72 tok/s** *(+280–294%)* | Median of 6 fixed prompts, server `usage`, `temp=0.6`, thinking off |
| **Code prompt peak (Python / Bash)** | 41.63 tok/s | 62.79–65.72 tok/s | 158.83–162.71 tok/s | **161.99–169.47 tok/s** | Best of 6-prompt panel (LRU cache / bash backup script) |
| **Cold prefill (`~4K`, 2,810 tok)** | 501.5 tok/s | 951.2–989.6 tok/s *(+90–97%)* | 2,824.6–2,933.5 tok/s | **2,817.7–3,037.1 tok/s** | Unique cold prompt, `temp=0.0`, real server `prompt_tokens` |
| **15.2K cold prefill (TTFT)** | — | 1,339.7 tok/s (11.3 s) | 3,858.6 tok/s (3.9 s) | **4,032.5 tok/s (`3.8 s`)** | Cold needle-in-a-haystack document (15,179 real tokens) |
| **27.6K cold prefill (TTFT)** | — | 1,452.1 tok/s (19.0 s) | 3,964.7 tok/s (7.0 s) | **4,176.2 tok/s (`6.6 s`)** | Cold needle-in-a-haystack document (27,626 real tokens) |
| **216.6K cold prefill (256K ctx)** | — | — | — | **3,056.8 tok/s (`70.9 s`)** | Cold needle doc at 256K (`--max-context 262144 --kv-grow`), decode **32.0 tok/s**, **3/3 needles!** |
| **Long-ctx decode (`15.2K` / `27.6K`)** | — | 59.25 / 54.11 tok/s | 99.57 / 128.59 tok/s | **99.76 / 129.49 tok/s** | Generation immediately following cold long-context prefill |
| **Needle retrieval (`15.2K` & `27.6K`)** | — | **3/3 & 3/3** | **3/3 & 3/3** | **3/3 & 3/3** | Exact match on 3 random 8-char codes at 25% / 50% / 75% depth |
| **Short prompt TTFT** | 362 ms | 366–389 ms | 215–228 ms | **235–246 ms** | Warm short completion |
| **Startup time** | 9.6 s | **6.6 s** | 25.8–39.6 s | 24.4–28.4 s *(warm OS cache)* | Launch to `/v1/models` healthy |
| **GPU expert placement** | 15/41 layers | 18/41 layers (44%) | 3,342 experts (~86% hit) | **3,892 experts (`90.5–94.7%` hit)** | Server startup & per-request logs |
| **Live VRAM used / free (12 GB)** | 11,138 / 807 MiB | 11,484 / 461 MiB | 10,758 / 1,187 MiB | **11,659 / 286 MiB** *(or `~500+` free @ `res256`)* | `nvidia-smi` at idle after load |
| **System RAM footprint** | ~13 GiB | ~12.8 GiB private | ~16.25 GiB arena | ~16.25 GiB arena | Windows `PrivateMemorySize64` / engine arena log |

---

## Measured Hardware & Pinned Software Stack

Never trust spec sheets — real memory bandwidth and FP16 GEMM throughput were measured directly via [`scripts/hw_probe.py`](scripts/hw_probe.py) before computing theoretical ceilings in [`THEORY.md`](THEORY.md).

### Hardware (Measured)
- **GPU:** NVIDIA GeForce **RTX 5070 12 GB** (Blackwell `sm_120`, PCIe 4.0 x16, Driver `617.14`, CUDA UMD `13.4`)
  - **Measured D2D VRAM copy bandwidth:** **620.81 GB/s** (92.4% of 672 GB/s spec)
  - **Measured FP16 Tensor Core GEMM (FP32 accum):** **62.08 TFLOPS** (`4096³`), **64.87 TFLOPS** (`8192³`) @ 2,842 MHz / 41°C
- **CPU:** AMD **Ryzen 7 5700X3D** (8C / 16T, 96 MB L3 3D V-Cache, AVX2)
- **RAM:** **32 GB DDR4-2666** (`2×16 GB`, kit `16GF2X08QFHH36-135-K`, DDR4-3200 low-CL XMP kit currently running at 2666 JEDEC)
  - **Measured copy bandwidth (512 MiB buffer > L3):** **35.82 GB/s** (1T) / **33.66 GB/s** (8T)
- **Storage:** **K7000-2TB NVMe SSD** (PCIe 4.0 — hosts model + lazy/direct-I/O 10.73 GiB Engram table)
- **OS:** Windows 10/11 x64 (AC desktop power, idle host, single GPU job at a time)

### Pinned Versions & Model Checksums
- **Model:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`) @ HF revision `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`
  - Shard 1 (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, 19.11 GiB): `SHA-256: 9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`
  - Shard 2 / Engram PLE (`Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, 10.73 GiB): `SHA-256: 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- **`llama.cpp`:** Release [`b13045`](https://github.com/ggml-org/llama.cpp/releases/tag/b13045) (`version: 1.1.1-dev`, commit `330e9e899`, Windows x64 CUDA 13.5)
- **`Strata`:** Release [`v0.2.28`](https://github.com/Niko1221/Strata/releases/tag/v0.2.28) (`strata-control 0.1.75.2`, `strata-q4-lite 0.1.75.1` Windows x64 CUDA 13)

---

## Why Strata Beat `llama.cpp` by `2.8×` on Identical Weights

Exact tensor extraction from the `UD-IQ4_XS` GGUF ([`scripts/inspect_gguf.py`](scripts/inspect_gguf.py)):
- **Dense weights (attention + GDN linear-attention + shared experts + routers + LM head):** only **2.14 GB** (fits 100% on GPU)
- **Routed MoE experts (41 blocks × 256 experts, top-8 active):** **18.00 GB** (~439 MB/layer)
- **Engram / PLE n-gram table (`per_layer_token_embd.weight`):** **11.52 GB** (10.73 GiB — sparse O(1) lookup streamed from NVMe, 0 VRAM)

The architectural difference on a 12 GB GPU is night and day:
1. **`llama.cpp` offloads whole layers:** At most **18 of 41 MoE layers (44%)** fit in 12 GB VRAM alongside dense weights + Q8_0 KV + MTP. The remaining **23 layers (56%)** are permanently forced onto DDR4-2666 RAM (`35.8 GB/s`), capping theoretical decode around **~75 tok/s** (we reached **54.4–56.1 tok/s**, ~75% of ceiling).
2. **`Strata` caches individual hot experts across all 40 layers:** With `--vram-reserve-mib 128 --kv-grow`, Strata packs the **3,892 hottest individual experts** into **6.18 GiB of VRAM**, achieving a **90.5%–94.7% GPU expert hit rate**. The remaining ~5–9% cache misses are split dynamically across PCIe 4.0 x16 and the CPU DDR4 pool, unlocking deep MTP speculation (`--spec 3 --spec-min-p 0.5`, **77–78% acceptance**) and pushing decode to **152–158 tok/s** (**~70% of Strata's ~225 tok/s theoretical ceiling**).

---

## Key Levers: What Won vs What Failed (40 A/B Experiments)

Every experiment changed **one variable at a time**, bracketed by controls (`control → candidates → control`). Full data lives in [`PLAN.md`](PLAN.md) and [`results/ledger.jsonl`](results/ledger.jsonl).

### `llama.cpp` Hill-Climb (21 runs: `40.05 → 56.08 tok/s`, prefill `501 → 990 tok/s`)
| Lever | Result | Verdict & Why |
|---|---|---|
| Remove conflicting `-ot per_layer_token_embd=CPU` | `7.4 → 40.05 tok/s` | **Critical gotcha:** `-ot` aborted `--fit on`, spilling ~9 GiB over PCIe into Windows Shared GPU Memory; `--lazy-mode on` already offloads Engram automatically |
| Native MTP (`--spec-type draft-mtp --spec-draft-n-max 2`) | `40.05 → 49.56 tok/s` | **Accepted:** `k=2` beat `k=1` (46.5) and `k=3` (47.1, prose dropped to 37.6 from CPU expert union) |
| Deterministic `--fit off -ngl 99 --n-cpu-moe 23` + `-ctk q8_0 -ctv q8_0` | `49.56 → 55.04 tok/s`, startup `10.6 → 6.6 s` | **Accepted:** Eliminated `--fit` VRAM drift, packed +1 extra GPU MoE layer, cut startup 4 s |
| Slim draft buffers (`--spec-draft-n-ubatch 64 -ctkd q8_0 -ctvd q8_0`) + `-ub 1024 -b 4096` | Prefill `705 → 951–990 tok/s` (+35%) | **Accepted:** Reclaimed ~140 MiB wasted draft VRAM so larger prefill ubatch ran with 0% decode loss |
| `-t 7 -tb 7` (7 physical cores on 8C 5700X3D) | `53.9–56.0 → 56.08 tok/s` (+3.6% step rate) | **Accepted:** Beat `-t 8` and kept 1 physical core free for Windows/CUDA driver |
| `--load-mode none` (attempted `CPU_REPACK`) | **36.2 GiB** RAM+VRAM, ~0% step gain | **Rejected:** Loaded 10.7 GiB Engram into RAM for zero step-rate gain on `IQ4_XS` |
| SMT threads (`-t 12 -tb 16` or `-t 8 -tb 16`) | `-10%` to `-15%` decode | **Rejected:** SMT hurts Zen 3 MoE GEMV; MTP verify batches run on `-tb` |

### `Strata` Hill-Climb (19 runs: `144.0 → 157.7 tok/s`, 28K prefill `3,965 → 4,176 tok/s`)
| Lever | Result | Verdict & Why |
|---|---|---|
| `--kv-grow` (lends unused 32K KV VRAM to expert cache) | `147.3 → 154.37 tok/s` (+4.8%, lossless) | **Accepted:** Expanded GPU cache `3,342 → 3,653` experts (`92.7–94.4%` hit rate) |
| `--vram-reserve-mib 128` (vs `512` default / `256`) | `151.5 → 157.72 tok/s` (+4.1% further, lossless) | **Accepted:** Expanded GPU cache to **3,892 experts** (`90.5–94.7%` hit); passed 3/3 needles at 27.6K |
| `--ple-io mmap` (vs default `direct`) | **Prefill `3,036 → 504 tok/s` (-83%!)** | **Rejected (major trap):** Synchronous Windows `mmap` page faults killed cold prefill; async direct NVMe I/O is `6×` faster |
| `--kv fp8` / `--kv k8v4` | `-4.6%` decode / `-6.8%` to `-19%` prefill | **Rejected:** `--kv-grow` on `int8` KV beat both losslessly |
| `--adapt-async 1` | `-7.7%` decode, `-18%` prefill | **Rejected:** Strata's default adaptive swap scheduler was faster |
| MTP overrides (`spec 4/5`, `min-p 0.3`, `--mtp-q4 proj`, `--coupled-draft`) | `147.7–152.9` vs `155.4` control | **Rejected:** Strata's defaults (`spec 3`, `min-p 0.5`) already hit 77–78% acceptance cleanly |
| `pcie_frac` (`1.0`, `0.8`, `0.3`) & `--host-core sibling --aux-cpus auto` | `146.8–152.9` vs `155.5` control | **Rejected:** Default `0.55` hybrid PCIe/CPU split beat all overrides |

---

## Quick Start & Gaming-Friendly On/Off Scripts

All scripts are Windows PowerShell scripts designed to coexist cleanly with gaming — **one command frees 100% of VRAM and RAM**.

### 1. Download Engines & Model
1. **Model (`UD-IQ4_XS`, 29.84 GiB):**
   ```powershell
   uvx --from "huggingface_hub[hf_xet]" hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir .\models\Qwen4-35B-A3B-UD-IQ4_XS
   ```
2. **Strata (Recommended — ~152–169 tok/s):** Download `strata-q4-lite-0.1.75.1-windows-x86_64-cuda-cuda13.tar.gz` and `strata-control-0.1.75.2-windows-x86_64.zip` from [`Niko1221/Strata` v0.2.28](https://github.com/Niko1221/Strata/releases/tag/v0.2.28) into `.\bin\strata\`, run `setup.py --family qwen4-35b-a3b --model UD-IQ4_XS --gguf-dir .\models\Qwen4-35B-A3B-UD-IQ4_XS\UD-IQ4_XS --data-dir .\strata-data --context 32768 --kv int8 --vision no --mtp on --yes --no-start`, then copy [`configs/templates/strata-champion-profile.json`](configs/templates/strata-champion-profile.json) to `configs/strata-profiles/best-strata.json` (replacing `<REPO_ROOT>` with your repo path).
3. **`llama.cpp` (Fast 6.6 s boot / lighter RAM):** Extract `llama-b13045-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` from [`ggml-org/llama.cpp` b13045](https://github.com/ggml-org/llama.cpp/releases/tag/b13045) into `.\bin\llama-b13045\`.

### 2. Daily Use & Gaming Toggle
```powershell
# Recommended: Start tuned Strata (~155 tok/s, Web UI + OpenAI /v1 + Anthropic /v1/messages)
.\start-strata.ps1
.\stop-strata.ps1      # Frees 100% of VRAM and RAM before gaming

# Alternative: Start tuned llama.cpp (~55 tok/s, 6.6 s boot, built-in 10-min auto-sleep)
.\start-qwen4.ps1
.\stop-qwen4.ps1       # Frees 100% of VRAM and RAM before gaming

# Check which engine is running + live RTX 5070 VRAM & system RAM
.\status-qwen4.ps1
```

> **Desktop multitasking tip:** `best-strata.json` (`--vram-reserve-mib 128`) leaves ~286 MiB free VRAM for maximum speed. If you run heavy GPU-accelerated apps alongside Strata, bump `--vram-reserve-mib` to `256` (`~500+ MiB` free VRAM, still **151–158 tok/s**).

---

## Remaining Headroom & Limitations
- **Free BIOS upgrade (not yet applied):** This PC's DDR4-3200 low-CL XMP kit (`16GF2X08QFHH36-135-K`) ran at stock **2666 MT/s** throughout all tests. Enabling **DOCP / XMP** (`2666 → 3200 MT/s`, +20% host RAM bandwidth + tighter timings) should add another **~15–20%** to `llama.cpp` (~63–67 tok/s) and a small boost to Strata's remaining CPU misses.
- **Not verified:** Multi-user concurrency (`cN > 1`), multimodal image/video inputs (`--vision`), and thinking-enabled long reasoning chains.
- **Methodology credit:** Optimization workflow, ceiling calculations, noise-controlled A/B brackets, and qualification gates followed [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

## Repository Layout
- [`README.md`](README.md) — Overview, head-to-head results, charts, and quick start
- [`THEORY.md`](THEORY.md) — Measured hardware probes, GGUF tensor byte breakdown, and theoretical ceilings
- [`PLAN.md`](PLAN.md) — Complete 40-run timestamped experiment log with accepted & rejected levers
- [`results/ledger.jsonl`](results/ledger.jsonl) — Raw machine-readable JSONL benchmark records for every run
- [`results/charts/`](results/charts/) — Benchmark progression and head-to-head PNG charts
- [`scripts/`](scripts/) — Windows-ready [`bench.py`](scripts/bench.py), [`hw_probe.py`](scripts/hw_probe.py), [`mem_probe.py`](scripts/mem_probe.py), [`inspect_gguf.py`](scripts/inspect_gguf.py), [`make_charts.py`](scripts/make_charts.py)
- [`configs/templates/`](configs/templates/) — Portable champion configs for both `llama.cpp` and `Strata`
- `start-strata.ps1` / `stop-strata.ps1` / `start-qwen4.ps1` / `stop-qwen4.ps1` / `status-qwen4.ps1` — 1-command gaming-friendly launchers
