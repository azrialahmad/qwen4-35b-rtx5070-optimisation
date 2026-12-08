# Inference Optimisation Plan & Experiment Log — Qwen4-35B-A3B (`UD-IQ4_XS`)

## Targets & Constraints
- **User goal:** Maximize interactive usability and single-user decode tok/s (`c1_decode`) while keeping the PC responsive for everyday use and easy on/off switching for gaming.
- **Metrics:** `c1_decode` (primary, median of 6 fixed prompts, server usage tokens), `prefill_4096` (cold), `ttft_short_ms`, `startup_s`, `mem_peak_gib` (Private RAM + GPU VRAM).
- **Engine:** `llama.cpp b13045` (`version: 1.1.1-dev`, commit `330e9e899`, CUDA 13.5 x64).
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 2-shard with `IQ4_NL` Engram).
- **Hardware:** RTX 5070 12 GB (620.8 GB/s measured D2D, 64.9 TFLOPS FP16) + Ryzen 7 5700X3D + 32 GB DDR4-2666 (35.8 GB/s measured; DDR4-3200 low-CL XMP kit) + K7000-2TB NVMe.
- **Thinking mode:** `enable_thinking: false`, `temperature: 0.6` for A/B hill-climb; `temperature: 0.0` for cold prefill and long-context needle retrieval gates.

## Experiment Ledger
| Run | Change vs Parent | c1_decode (tok/s) | prefill_4096 (tok/s) | TTFT (ms) | Startup (s) | Peak Mem (GiB) | MTP Acc | Verdict & Reason |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `00-baseline` | Naive `--fit on` + `-ot per_layer_token_embd=CPU` | ~7.4 | ~45 | 1,649 | 48.7 | 21.9 RAM + 11.5 VRAM | — | **REJECTED (gotcha)** — `-ot` aborted `--fit`, spilling ~9 GiB over PCIe into Windows Shared GPU Memory |
| `01-ctl-autofit` (open) | Removed `-ot`; `--fit on --fit-target 1024 --lazy-mode on` | 40.05 | 501.5 | 362.0 | 9.6 | 24.58 | — | **Baseline** — clean auto-fit + automatic lazy Engram prefetch |
| `02-mtp-k1` | + `--spec-type draft-mtp --spec-draft-n-max 1` | 46.53 | 492.7 | 423.2 | 10.6 | 25.68 | 0.754 | Beats open+close controls (+16%) |
| `03-mtp-k2` | `--spec-draft-n-max 2` | 49.56 | 489.9 | 428.2 | 10.6 | 25.68 | 0.612 | **ACCEPTED** — best MTP depth (code up to 56.7 tok/s) |
| `04-mtp-k3` | `--spec-draft-n-max 3` | 47.05 | 508.5 | 401.6 | 10.6 | 25.81 | 0.537 | Rejected — prose dropped to 37.6 due to CPU MoE expert union |
| `01-ctl-autofit` (close) | Closing control | 45.25 | 672.8 | 373.4 | 9.6 | 24.37 | — | **Diagnostic catch:** `--fit on` drifted layer count with Windows free VRAM! Switched to explicit `--fit off -ngl 99 --n-cpu-moe` |
| `05-ctl-ncmoe26-mtp2` | Deterministic `--fit off -ngl 99 --n-cpu-moe 26` + MTP k=2 (open / close) | 48.88 / 51.90 | 590 / 666 | 411 / 395 | **6.6** | 25.08 / 24.78 | 0.605 / 0.648 | **ACCEPTED** — deterministic & saves 4 s startup |
| `06-ncmoe25-mtp2` | `--n-cpu-moe 25` (+1 GPU MoE layer) | 53.11 | 692.5 | 396.8 | 6.6 | 25.79 | 0.642 | Beat both controls (+2.9% step rate) |
| `07-ncmoe24-mtp2` | `--n-cpu-moe 24` (+2 GPU MoE layers) (open / close) | 53.48 / 51.56 | 651 / 734 | 384 / 404 | 6.6 | 26.29 / 26.34 | 0.617 / 0.607 | **ACCEPTED** — +5.9% step rate over ncmoe26 |
| `08-ncmoe24-q8kv-mtp2` | + `-ctk q8_0 -ctv q8_0` (lossy KV quant, ~320 MiB freed) | 52.83 | 707.7 | 441.2 | 6.6 | 25.76 | 0.627 | Kept as enabler for `ncmoe23` (freed 0.53 GiB VRAM, no speed loss) |
| `09-ncmoe23-q8kv-mtp2` | `--n-cpu-moe 23` + `q8_0` KV (3 runs: R3, R5 open/close) | **55.04 / 56.04 / 53.92** | 662 / 716 / 705 | 394–407 | 6.6 | 26.40–26.43 | 0.615–0.640 | **ACCEPTED** — beat both controls; leaves 436 MiB safe VRAM headroom |
| `10-loadmode-none-repack` | `--load-mode none` (attempts `CPU_REPACK`) | ~54 (est.) | — | 716.8 | 11.6 | **36.19** | — | **REJECTED** — tripped 36 GiB cap (loads 10.7 GiB Engram into RAM), ~0% step gain |
| `11-threads-12-tb16` | `-t 12 -tb 16` | 45.48 | 647.2 | 390.4 | 7.6 | 26.32 | 0.626 | **REJECTED** (-15% — SMT hurts Zen 3 MoE GEMV) |
| `12-threads-6-tb12` | `-t 6 -tb 12` | 52.97 | 707.9 | 391.1 | 6.6 | 26.41 | 0.656 | **REJECTED** (lower step rate than 8/7 threads) |
| `13-poll100-prio2` | `--poll 100 --prio 2` (on ncmoe24) | 54.11 | 690.6 | 396.0 | 6.6 | 26.34 | 0.631 | Tested in combo (`14`) -> noise/slight regression on ncmoe23, dropped |
| `14-combo-poll100-prio2` | `09` + `--poll 100 --prio 2` (open / close) | 53.62 / 52.72 | 683 / 691 | 383 / 425 | 6.6 | 26.41 | 0.620 / 0.611 | **REJECTED** — inside/below `09` without `--prio 2` |
| `15-ub1024-b4096` | `14` + `-ub 1024 -b 4096` | 51.41 | **878.0** | 396.4 | 6.6 | 26.78 | 0.627 | Big prefill win (+28%), but crowded VRAM without slimming draft |
| `16-t8-tb16` | `14` + `-t 8 -tb 16` | 48.40 | 719.2 | 387.8 | 6.6 | 26.47 | 0.619 | **REJECTED** (-10% — MTP verify batches use `-tb`) |
| `17-mtp2-pmin02` | `14` + `--spec-draft-p-min 0.2` | 52.09 | 746.0 | 414.4 | 6.6 | 26.40 | 0.621 | **REJECTED** (inside noise) |
| `18-mtp3-pmin02` | `14` + `k=3 --spec-draft-p-min 0.2` | 48.52 | 678.4 | 384.4 | 6.6 | 26.42 | 0.504 | **REJECTED** — code peaked 64.7, prose dropped to 37.9 |
| `19-draft-slim-ub1024` | `09` + `--spec-draft-n-ubatch 64 -ctkd q8_0 -ctvd q8_0 -ub 1024 -b 4096` | **55.53** | **939.4** | **366.4** | 6.6 | 26.63 | 0.635 | **ACCEPTED** — +32% prefill, 0% decode loss, fastest TTFT |
| `20-t7-tb7` | `09` + `-t 7 -tb 7` | **56.08** | 754.9 | 395.2 | 6.6 | 26.42 | 0.611 | **ACCEPTED** — +3.6% step rate, +6.3% prefill, leaves 1 physical core free for Windows |
| **`21-champion` (`best-config.json`)** | **`19` + `20` combined + Long-Context Qualification** | **54.41** (code **62.8–65.7**, long **54.1–59.3**) | **951–990** (15K: **1,340**, 28K: **1,452**) | 389 | **6.6** | **25.8–27.0** | 0.618 | **QUALIFIED `llama.cpp` WINNER** — 3/3 needles at 15K & 28K, zero flags |
| **`22-strata-iq4xs`** | **Strata `v0.2.28` (`0.1.75.1` CUDA 13) stock on identical `UD-IQ4_XS`** | **143.97** *(range 136.8–158.8)* | **2,825–2,934** *(15K: 3,859, 28K: 3,965)* | **220–228** | 39.6 | ~16.3 RAM + 10.8 VRAM | 0.740–0.843 | Stock Strata baseline (3,342 experts in VRAM, 86% hit) |
| `s00-ctl-stock` | Strata Round 1 control (open / close) | 146.99 / 147.70 | 2,914 / 2,831 | 215 | 41.6 / 25.8 | 40.7* | 0.750 / 0.746 | Ultra-clean control (0.5% drift) |
| `s01-vram-res256` | `--vram-reserve-mib 256` (vs 512) | **152.19** | 2,863 | 212 | 38.0 | 41.2* | 0.764 | **ACCEPTED** (+3.3% lossless; more GPU experts) |
| `s02-kv-grow` | + `--kv-grow` (lends unused KV VRAM to expert cache) | **154.37** | 2,882 | 219 | 25.4 | 41.0* | 0.767 | **ACCEPTED** (+4.8% lossless; 3,653 experts, 92.7–94.4% hit) |
| `s03-kv-fp8` | `--kv fp8` | 140.51 | 2,328 | 204 | 24.3 | 40.8* | 0.762 | **REJECTED** (-4.6% decode, -19% prefill) |
| `s04-kv-k8v4` | `--kv k8v4` | 152.24 | 2,677 | 233 | 24.3 | 40.7* | 0.758 | **REJECTED** (lossy V + -6.8% prefill; `--kv-grow` beat it losslessly) |
| `s05-ctl-r1win` | Combined `--vram-reserve-mib 256 --kv-grow` (R2–R4 controls) | **151.4–158.4** | **2,795–3,037** | 205–258 | 24.4–28.9 | 41.3–42.0* | 0.737–0.775 | **ACCEPTED** R1 combined control |
| `s06-spec4` / `s07-spec5` | `qwen4_mtp_spec: 4` / `5` | 150.04 / 147.69 | 2,998 / 2,888 | 230 / 209 | 29.4 / 30.4 | 41.6* | 0.723 / 0.693 | **REJECTED** (lower acceptance; default `spec 3` wins) |
| `s08-minp03` | `spec_min_p = 0.3` (vs 0.5) | 152.89 | 2,968 | 206 | 30.4 | 41.7* | 0.656 | **REJECTED** (did not beat closing control `155.36`) |
| `s09-mtp-q4-proj` | `--mtp-q4 proj` | 148.23 | 2,648 | 221 | 27.9 | 41.4* | 0.764 | **REJECTED** (-13% prefill, slower decode) |
| `s10-coupled-draft` | `--coupled-draft` | 149.87 | 2,977 | 237 | 28.9 | 41.3* | 0.692 | **REJECTED** (dropped acceptance to 0.692) |
| `s11-pcie-100` / `s12-pcie-080` | `pcie_frac = 1.0` / `0.8` | 146.81 / 152.89 | 2,927 / 2,603 | 212 / 211 | 28.4 / 27.4 | 41.4* | 0.769 / 0.772 | **REJECTED** (overloaded PCIe vs default hybrid `0.55`) |
| `s14-host-sibling-aux` | `--host-core sibling --aux-cpus auto` | 150.81 | 2,902 | 255 | 27.4 | 41.4* | 0.763 | **REJECTED** (below default layout) |
| `s15-adapt-async` | `--adapt-async 1` | 143.50 | 2,467 | 263 | 27.4 | 41.5* | 0.730 | **REJECTED** (-7.7% decode, -18% prefill) |
| `s16-prefill-auto` | `--prefill auto` | 154.31 | 2,929 | 261 | 27.4 | 41.5* | 0.778 | **REJECTED** (inside noise vs `4096`) |
| `s17-ple-mmap` | `--ple-io mmap` (vs default `direct`) | 154.66 | **504.3** | 269 | 26.4 | 41.9* | 0.769 | **REJECTED (trap)** — -83% cold prefill regression! Keep `direct` |
| `s19-pcie-030` | `pcie_frac = 0.30` | 152.92 | 2,890 | 259 | 25.4 | 42.0* | 0.760 | **REJECTED** (+1% borderline noise vs default `0.55`) |
| **`s18-vram-res128` (`best-strata-config.json`)** | **`--vram-reserve-mib 128 --kv-grow` + Full Qualification** | **151.9–157.7** *(code **162.0–169.5**)* | **2,818–2,926** *(15K: **4,033**, 28K: **4,176**)* | 235–246 | **24.4–28.4** | ~16.3 RAM + ~11.1 VRAM | **0.771–0.781** | **QUALIFIED STRATA CHAMPION (32K)** — 3,892 experts in VRAM (**90.5–94.7% hit!**), **3/3** needles at 15.2K & 27.6K! |
| **`s20-strata-256k`** | **`best-strata.json` bumped to `--max-context 262144` (256K)** | 136.3 *(1 rep)* / **32.0 @ 217K** | 2,682 *(217K: **3,057** in 70.9 s)* | 223.6 | 28.0 | ~16.3 RAM + ~11.6 VRAM | 0.829 | **QUALIFIED 256K PROFILE** — 3,599 experts in VRAM (87%+ hit), **3/3** exact needles at **216,629** tokens! |

*\*Note: Windows `mem_probe.py` `PrivateMemorySize64 + nvidia-smi` double-counts ~11 GiB CUDA commit (~41 GiB reported = ~16.3 GiB actual RAM + ~11 GiB actual VRAM).*

## STATUS — Strata Plateau Reached
- **Full Journey (`UD-IQ4_XS` on RTX 5070 12 GB + Ryzen 7 5700X3D + DDR4-2666):**
  - `llama.cpp` baseline → tuned `llama.cpp` → stock Strata → **tuned Strata (`best-strata.json`)**:
  - `c1_decode`: `40.05` → `54.4–56.1` → `144.0–147.7` → **`151.9–157.7 tok/s`** median (**`162.0–169.5 tok/s`** on code! **3.9×** initial baseline, **~70% of Strata's ~225 tok/s theoretical ceiling!**)
  - Long-context cold prefill: `1,340 / 1,452` (`llama.cpp`) → `3,859 / 3,965` (stock Strata) → **`4,033 / 4,176 tok/s`** (tuned Strata — **6.6 s** for 27,626 tokens, **3/3 exact needles!**)
- **What limits further gains:**
  1. **12 GB VRAM cap:** At `--vram-reserve-mib 128 --kv-grow`, 3,892 of 10,240 experts sit in 6.18 GiB VRAM (90.5–94.7% hit rate). The remaining ~5–9% cache misses traverse DDR4-2666 + PCIe 4.0 x16.
  2. **Host RAM bandwidth (DDR4-2666 = 35.8 GB/s):** Enabling BIOS **DOCP 3200** (+20% bandwidth + tighter CL) remains the top free hardware lever (~+15–20% on `llama.cpp`, small boost on Strata's remaining ~5–9% CPU misses).
  3. **Model format:** Switching from `UD-IQ4_XS` GGUF to Strata's native `Compact.strata` (10.7 GiB, 2.13 bpw QAT — fits ~100% of experts in 12 GB VRAM) would push even higher tok/s at a quality trade (89.3% vs ~96%+ match).

## STATUS — Plateau Reached
- **Best vs Baseline vs Ceiling:**
  - `c1_decode`: **40.05 → 54.4–56.1 tok/s** median (**+36%–40%**, up to **65.7 tok/s** on code; ~75% of the ~75 tok/s DDR4-2666 split-bandwidth theoretical ceiling!)
  - `prefill_4096` (cold, 2,810 real tokens): **501.5 → 951–990 tok/s** (**+90%–97%**)
  - Long-context cold prefill: **1,340 tok/s** @ 15.2K tokens, **1,452 tok/s** @ 27.6K tokens (**3/3** exact needle retrieval at both depths!)
  - `startup_s`: **9.6 s → 6.6 s** (**-31%**)
  - `mem_peak_gib`: **25.8–27.0 GiB** (~11.5 GiB VRAM + ~14.5–15.5 GiB private RAM; ~400+ MiB VRAM headroom & ~16 GiB RAM free for daily use)
- **What limits further gains (with evidence):**
  1. **Host RAM bandwidth (DDR4-2666 = 35.8 GB/s measured):** 23 of 41 MoE layers sit in system RAM. Every MTP verify step reads ~0.62 GB of routed experts across DDR4-2666 (~17.3 ms/step bandwidth floor).
  2. **12 GB VRAM cap:** Moving more than 18 MoE layers onto the RTX 5070 leaves <300 MiB for Windows DWM and triggers WDDM Shared GPU Memory spill over PCIe.
- **Ranked remaining levers (out of software-config scope):**
  1. **Enable DOCP / XMP in BIOS (DDR4-2666 → DDR4-3200 low-CL):** Your RAM (`16GF2X08QFHH36-135-K`) is a DDR4-3200 low-CL XMP kit currently running at 2666 JEDEC. Expected payoff: **+15–20% decode tok/s** on `llama.cpp` (~63–67 tok/s median) at zero cost.
  2. **Lower quant (`UD-Q3_K_XL` or `UD-Q2_K_XL`):** Fits 2–5 more MoE layers onto the RTX 5070 for +10–20% speed, trading coding/reasoning quality.
