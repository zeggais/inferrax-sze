# inferrax Benchmarks

All numbers below were measured directly on Apple Silicon hardware using release builds (`cargo build --release --locked --offline`), greedy decoding, and macOS Mach kernel physical memory footprint (`task_vm_info.phys_footprint` / `/usr/bin/time -l peak memory footprint`), with zero Python or MLX runtime dependencies inside `inferrax`.

## Test Hardware & Software

- **Machine**: Apple M5 Max — 40-core GPU, 18-core CPU, 64 GiB unified memory
- **OS / GPU**: macOS 27.3, Metal 4.1 (NAX `tensor_ops::matmul2d` enabled)
- **inferrax**: v0.1.0, Rust + native Metal Shading Language + Objective-C bridge
- **Apple MLX**: `mlx 0.32.5`, `mlx-vlm 0.8.3`, `mlx-lm 0.32.3.dev9`, `omlx 0.8.8`
- **llama.cpp**: `2.89.0` (commit `b4db4eb`, Apple Metal + AdvSIMD) — see [llama.cpp comparison](#llamacpp-comparison)

Reproduce with [`benchmarks/compare.py`](benchmarks/compare.py).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.gif">
    <img src="docs/speedup-light.gif" alt="Inferrax vs Apple MLX Animated Benchmark Comparison" width="740">
  </picture>
</p>

<p align="center">
  <img src="assets/benchmark_throughput.svg" alt="Inferrax vs Apple MLX Decode Throughput" width="100%"/>
</p>

---

## Model 1: Qwen4-35B-A3B (4-bit MoE — 35B total / 3B active)

- **Checkpoint**: `Qwen4-35B-A3B-MLX-4bit` (affine 4-bit group-64, BF16 scales/biases, 40 layers, hybrid GatedDeltaNet + GQA + hyperconnections + PLE)
- **Draft model (speculative rows)**: `Qwen4-35B-A3B-Dflash2`, quantized on-load to **MXFP4** (`135.9 MiB` weights), adaptive Dinkelbach depth sizing, **100% bit-exact greedy parity** verified against ordinary `inferrax` (`0` replayed positions)
- **Workloads**: Realistic 41-token Python coding prompt and 54-token conversational prompt, **128 generated tokens** each, warm weights with fresh KV/recurrent state per trial.

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Peak Phys Footprint | vs Apple MLX (Coding) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple MLX** (`mlx 0.32.5`, greedy, full model) | 81.5 tok/s *(79.6–83.4)* | 55.4 ms | 84.9 tok/s *(83.3–86.5)* | 65.4 ms | **19.72 GiB** | 1.00× |
| **inferrax** (ordinary greedy, bounded MoE cache) | **178.3–182.8 tok/s** | 71.0–73.0 ms | **177.9–181.1 tok/s** | 88.2–89.3 ms | **11.03–12.51 GiB** | **2.21× faster**, **37–44% less RAM** |
| **inferrax + DFlash2** (`mxfp4`, adaptive depth) | **274.9 tok/s** *(68.9% acc)* | 74.3 ms | **227.5 tok/s** *(63.5% acc)* | 92.7 ms | **12.51 GiB** | **3.37× faster**, **37% less RAM** |

*Reference point*: LM Studio 0.4.31 Splash 1.8.0 + DFlash2 on the same machine and 128-token coding workload measured **258.4 tok/s** median (242–286 tok/s range); `inferrax + DFlash2` reaches **274.9 tok/s** warm while holding **12.51 GiB** peak footprint.

### Key observations on Qwen4-35B-A3B
- **2.2× faster than Apple MLX with zero speculation**: single-command-buffer GPU-resident layer execution, fused hyperconnection/SwiGLU/attention pipelines, GPU greedy vocabulary reduction, and Metal 4.1 4-row SIMD quantized GEMV eliminate per-op synchronization overhead.
- **37–44% lower memory footprint**: `inferrax` never loads unselected MoE experts (`1.23 GiB` shared weights + `8.8–10.3 GiB` selectively resident experts vs `19.72 GiB` full-model MLX footprint).

---

## Model 2: Mistral 5 95B-A7B (MoE + MTP — 95B total / 7B active)

- **Checkpoint**: Mistral Large 5 architecture (`mistral_large5`, 40 layers, 512 routed experts/layer, 10 active/token, hybrid multi-step GDP + sparse-indexer MQA + 3-stream wide residual + native MTP head), **46.55 GiB on disk** (`1,753` tensors)
- **Workload**: Realistic Python Dijkstra algorithm coding prompt (`max_tokens=128`, greedy decoding, OpenAI SSE streaming via `inferrax serve` vs direct `omlx` / `mlx 0.32.5` generation)

| Engine & Memory Profile | Warm Decode | Warm TTFT | Cold TTFT / Load | MTP Acc | Peak Phys Footprint | macOS Swap Delta | Fits on M5 Pro (32–36 GiB)? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Apple MLX** (`mlx 0.32.5` + `omlx 0.8.8`, full model) | 58.8 tok/s *(57.4–60.1)* | 72.5–82.0 ms | 33.3 s / 10.95 s | — | **42.62 GiB** | **+5.20 GiB** *(on 64G Mac!)* | **No** *(exceeds GPU budget)* |
| **inferrax** `MXFP4` + MTP (`12 GiB` expert cap) | 25.5 tok/s | 572 ms | 0.98 s / 3.0 s | 61.4% | **16.08 GiB** | **0.00 GiB** | Yes *(even 24 GiB Mac)* |
| **inferrax** `MXFP4` + MTP (`16 GiB` expert cap) | 52.8 tok/s | 253 ms | 1.60 s / 3.0 s | 61.2% | **20.32 GiB** | **0.00 GiB** | Yes *(24–32 GiB Mac)* |
| **inferrax** `MXFP4` + MTP (`19 GiB` expert cap — **~23 GiB profile**) | **91.1 tok/s** *(89.6–91.1)* | 166 ms | 1.62 s / 3.0 s | 66.4% | **23.19 GiB** | **0.00 GiB** | **Yes (32–36 GiB M5 Pro)** |
| **inferrax** `MXFP4` + MTP (`28 GiB` cap — fully warm working set) | **160.1 tok/s** *(158.0–160.1)* | 105 ms | 1.57 s / 3.0 s | 61.3% | **24.95 GiB** *(21.0G experts)* | **0.00 GiB** | **Yes (36 GiB M5 Pro)** |
| **inferrax** `NVFP4` + MTP (`28 GiB` cap — fully warm working set) | **145.8 tok/s** *(145.0–145.8)* | 112 ms | 1.74 s / 3.4 s | 56.0% | **24.96 GiB** *(21.0G experts)* | **0.00 GiB** | **Yes (36 GiB M5 Pro)** |

### On-load Quantization Scaling (Mistral 5 95B-A7B, warm target bench, `quant_target_bench`)

<p align="center">
  <img src="assets/quant_scaling.svg" alt="On-load Metal 4.1 Weight Quantization Scaling" width="100%"/>
</p>

Re-quantizing dense/shared projections (`--quant`) on load yields real hardware bandwidth speedups on Apple Silicon rather than scalar fallback overhead:

| Shared Weight Format (`--quant`) | Shared Weight RAM | Ordinary Decode (`lookahead=0`) | MTP Decode (`lookahead=3`) |
| --- | ---: | ---: | ---: |
| `bf16` | ~9.0 GiB | 42.7 tok/s | 103.7 tok/s |
| `native` (checkpoint Q8/Q4) | 4.31 GiB | 72.6 tok/s | 140.8 tok/s |
| `nvfp4` | 2.39 GiB | 106.4 tok/s | 171.1 tok/s *(80% acc)* |
| `mxfp4` | 2.27–2.67 GiB *(2.67 w/ native `lm_head`)* | 111.3 tok/s | 160.1–171 tok/s |
| `int4-row` | 2.15–2.57 GiB *(2.57 w/ native `lm_head`)* | **117.5 tok/s** | **175.0 tok/s** |

### Shared-Weight Quantization Quality (Full-Vocabulary KL Divergence & Perplexity)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-dark.gif">
    <img src="docs/kld-light.gif" alt="Animated full-vocabulary KL divergence, top-5/top-1 agreement, and shared weight footprint across quantization formats on Mistral 5 95B-A7B." width="800">
  </picture>
</p>

Measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 245 next-token full-vocabulary distributions on Mistral 5 95B-A7B (`expert_cache=16384 MiB`), compared against the unmodified `native` checkpoint (`--quant` omitted). By default, tiny routers/gates, wide-residual `mix_weight`, `.mtp.` layers, routed `.switch_mlp.` experts, and `lm_head` (under 4-bit formats) remain at native precision:

| Format (`--quant`) | Shared RAM | Mean KLD | p95 KLD | Max KLD | Top-1 Match | Top-5 Match | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` *(default)* | 4.31 GiB | `0.00000` | `0.00000` | `0.00000` | 100.0% | 100.0% | 8.031 |
| `bf16` | 7.92 GiB | `0.00170` | `0.00794` | `0.03089` | 98.4% | 100.0% | 8.048 |
| `int8-row` | 4.08 GiB | `0.00259` | `0.01031` | `0.02350` | 98.0% | 100.0% | 8.025 |
| `mxfp8` | 4.19 GiB | `0.00718` | `0.02540` | `0.11765` | 95.5% | 100.0% | 7.948 |
| `nvfp4` *(native `lm_head`)* | 2.76 GiB | `0.07640` | `0.34146` | `1.41778` | 83.3% | 99.2% | 8.382 |
| `mxfp4` *(native `lm_head`)* | 2.67 GiB | `0.07791` | `0.27879` | `0.68770` | 86.5% | 100.0% | 8.704 |
| `int4-row` *(native `lm_head`)* | 2.57 GiB | `0.21265` | `0.65144` | `1.37979` | 76.7% | 97.1% | 8.217 |

Reproduce on any supported checkpoint:

```sh
cargo run --release --locked --example quant_kld -- \
  /path/to/checkpoint native,bf16,int8-row,mxfp8,nvfp4,mxfp4,int4-row 16384
```

*(Microbenchmark DRAM-ring `examples/quant_ratio`: 4-bit formats achieve **3.3×–4.5×** speedup over FP16 at `M=1` at `430–473 GB/s` effective bandwidth, and **1.4×–1.6×** over FP16 at `M=512` via Metal 4.1 NAX `128×64` kernels at `76–92 TFLOPS`.)*

---

## Muse Glimmer 1.5 30B

Follow the [Muse setup](README.md#muse-glimmer-15-on-an-m3-pro-with-36-gib) for the MLX 4-bit checkpoint. From the repository root, run

```sh
cargo build --release --locked --example muse_bench
python3 benchmarks/compare.py muse --model scratch/Muse-Glimmer-1.5 --trials 3 --max-tokens 128
```

The benchmark uses the Qwen4 chat workload with Muse's own template and low reasoning effort. Override the user message with `--prompt`. Inferrax keeps the weights loaded with a 14 GiB shared cache and starts each request with a fresh FP32 KV cache. Without a draft, the warmup includes lazy weight loading. Each measured request must reproduce its token IDs.

To compare with the [Muse assistant](README.md#optional-dflash-2-decoding-for-muse), use the same prompt and output budget.

```sh
python3 benchmarks/compare.py muse --model scratch/Muse-Glimmer-1.5 --trials 3 --max-tokens 128 --draft scratch/Muse-assistant --draft-format int4 --lookahead 3
```

With a draft, a separate untimed greedy request loads the target weights and supplies the reference token IDs. The speculative warmup and every measured trial must reproduce all of them. Medians exclude the warmup in both modes. Compare warm requests across modes. The draft setup time includes quantization. The first speculative tick includes draft context ingestion. `accept_rate` is the number of accepted proposals divided by the number verified. `decode_rounds` counts target steps after the first token. `draft_total_ms` includes the draft model and candidate selection.

Timing starts after prompt formatting. `ttft_ms` measures the first generated token, including private reasoning. `first_text_ms` measures the first visible answer and stays `null` if none appears within the budget. `elapsed_ms` covers the full request. `decode_tok_s` counts all generated tokens after the first, including EOS if reached, divided by the time after TTFT. It is `null` for a single token. `peak_phys_gib` is the peak physical footprint of the Inferrax process.

---

## How `inferrax` Hosts a ~100B MoE Model in ~23 GiB (M5 Pro / 32–36 GiB Macs)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.png">
    <img src="docs/memory-light.png" alt="95B-A7B MoE Memory Residency Breakdown vs 36 GiB M5 Pro GPU Ceiling" width="840">
  </picture>
</p>

A 95B-parameter MoE checkpoint takes **46.55 GiB** on disk. Conventional engines (Apple MLX, `llama.cpp`) map or materialize the entire model into unified memory (`42.62 GiB` peak in MLX above, forcing `+5.2 GiB` of macOS swap even on a 64 GiB M5 Max and completely failing to fit on 24–36 GiB Macs).

`inferrax` runs the exact same 95B model in **23.19 GiB** (or **20.32 GiB** in tight mode) with **zero swap** via four architectural mechanisms working together:

1. **Bounded Selective MoE Expert Residency (SLRU Slab Pool)**:
   - SafeTensors shards are memory-mapped read-only without eagerly loading any routed expert.
   - During routing, Metal evaluates the router and returns only the `top_k` selected expert IDs (`10 / 512` per layer = `1.95%`).
   - Only missing selected expert planes are read from storage into a fixed-size, lock-free-addressed GPU slab pool governed by an **SLRU (Segmented LRU)** policy that protects hot experts from one-off prefill scans.
   - In real coding/chat sessions, expert routing is heavily power-law skewed: only **~19–21 GiB** of the 46.55 GiB model is ever active across a session, leaving **>50% of the checkpoint cold on SSD**.
2. **Overlapped Selected-Only Prefetch During Prefill**:
   - In prefill, `inferrax` splits each MoE layer into a fast (~0.8 ms) route-only dispatch, kicks off multi-threaded storage reads for only the missing selected experts, and overlaps that I/O with GPU attention + shared FFN execution.
3. **On-Load Micro-Scaling Quantization (`--quant mxfp4` / `nvfp4` / `int8-row`)**:
   - Non-routed shared projections (attention projections and shared experts; routers, wide-residual `mix_weight`, `.mtp.`, and `lm_head` stay native by default under 4-bit formats) shrink from **4.31 GiB** (native) / **7.92 GiB** (BF16) down to **~2.67 GiB** in `MXFP4`, while also accelerating GEMV decode by **~1.5×–2.6×**. Users prioritizing near-zero KLD (`0.0026`) can use `--quant native` (default) or `--quant int8-row`.
4. **FP16 KV Cache + Bounded Multi-Checkpoint Prefix Snapshots**:
   - Full-attention MQA KV caches use FP16 (`--kv-cache fp16`), and rolling prefix-cache snapshots clone only fixed-size recurrent GDP states (`~32 MiB`/snapshot, capped across the cache).

**Exact 23.19 GiB Memory Breakdown (`--quant mxfp4 --expert-cache-mib 19456`):**

| Component | Resident Memory |
| --- | ---: |
| Shared weights (`MXFP4`) + tiny native MTP layer | 2.27 GiB |
| Bounded SLRU MoE expert slab pool (hard cap) | 19.00 GiB |
| FP16 KV cache + GDP recurrent states + Metal arenas + runtime | 1.92 GiB |
| **Total Peak Physical Footprint** | **23.19 GiB** *(0 B swap)* |

```sh
# Recommended M5 Pro (32–36 GiB) command for a 95B-A7B MoE model:
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 \
  --expert-cache-mib 19456 \
  --max-model-len 131072 \
  --cc 4
```

---

## `llama.cpp` Comparison

Why `llama.cpp` (`2.89.0`, commit `b4db4eb`) is not directly timed in the two tables above:
1. **Checkpoint format**: `llama.cpp` requires GGUF checkpoints and cannot execute MLX SafeTensors checkpoints natively; our local test checkpoints are MLX SafeTensors.
2. **Architecture coverage**: `llama.cpp` `b4db4eb` supports `qwen4exp` (GGUF only) and does not yet include `mistral_large5` (`Mistral 5 95B-A7B`).
3. **Architectural trade-off**: `llama.cpp` relies on OS `mmap` / full-model residency rather than a bounded SLRU GPU expert cache with selective plane loading, so hosting a 46+ GiB MoE model on a 32–36 GiB Mac relies on macOS virtual memory paging rather than deterministic GPU slab residency.

If you have a matching GGUF conversion of a supported model, [`benchmarks/compare.py`](benchmarks/compare.py) includes a built-in `llama` subcommand that benchmarks `llama-server` over the exact same OpenAI SSE loop and measures `/usr/bin/time -l` peak physical memory footprint:

```sh
python3 benchmarks/compare.py llama \
  --llama-server /path/to/llama-server \
  --gguf /path/to/model.gguf
```

### Feature & Architecture Matrix

| Capability | `inferrax` | Apple MLX (`mlx-lm` / `omlx`) | `llama.cpp` (Metal) |
| --- | --- | --- | --- |
| Runtime language / deps | Pure Rust + Metal 4.1 (zero Python) | Python + C++ / Metal | C++ / Metal |
| Checkpoint format | MLX SafeTensors (mmap, read-only) | MLX SafeTensors | GGUF |
| Bounded selective MoE GPU cache | **Yes (SLRU slab pool + overlap I/O)** | No (full model loaded) | No (mmap / OS paging) |
| Metal 4.1 NAX `matmul2d` kernels | **Yes (12 formats + dynamic act quant)** | Partial (select formats) | No |
| On-load weight requantization | **Yes (`mxfp4`, `nvfp4`, `int4-row`, etc.)** | Offline conversion | Offline conversion |
| Built-in speculation | **DFlash2 (MXFP4) + native MTP** | Draft model / oMLX MTP | Draft model |
| Multi-checkpoint rolling prefix cache | **Yes (survives tool/multimodal edits)** | Exact prefix KV cache | Slot prompt cache |
| OpenAI + Anthropic HTTP/SSE + TUI HUD | **Built-in (`inferrax serve`)** | Separate servers (`omlx` / LM Studio) | Built-in `llama-server` |
