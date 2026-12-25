<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="Inferrax" width="360">
  </picture>
</p>

# Inferrax: Native Rust & Metal 4.1 LLM Engine for Apple Silicon

**Inferrax is an inference-only LLM engine and OpenAI/Anthropic server built from scratch in Rust and Metal 4.1. It reads MLX SafeTensors checkpoints directly via read-only mmap — without Python, the MLX runtime, or `llama.cpp` — and hosts 95B-A7B MoE models in ~23 GiB of unified memory.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.gif">
    <img src="docs/speedup-light.gif" alt="Animated benchmark comparison on Apple M5 Max comparing Inferrax against Apple MLX across Qwen4-35B-A3B, Mistral 5 95B-A7B throughput, peak memory footprint, and on-load quantization." width="740">
  </picture>
  <br><sub>Apple M5 Max (40-core GPU, 64 GiB, macOS 27.3, Metal 4.1). Greedy decoding, 128 output tokens, Mach <code>phys_footprint</code> peak memory. Full methodology and reproduction script in <a href="BENCHMARKS.md">BENCHMARKS.md</a>.</sub>
</p>

> [!NOTE]
> Apple Silicon macOS only. Metal 4.1 NAX `tensor_ops::matmul2d` kernels activate automatically on M5 and fall back cleanly on Metal 3+. Inference-only; text-only runtime (multimodal attachments are normalized to deterministic placeholders so prefix caching stays intact).

```bash
cargo build --release --locked

# Host a 95B-A7B MoE (46.55 GiB on disk) in ~23 GiB RAM on a 32–36 GiB M5 Pro:
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 --expert-cache-mib 19456 --max-model-len 131072 --cc 4 --port 8085

# Serve Qwen4-35B-A3B with MXFP4 DFlash2 speculative decoding (275 tok/s, exact greedy parity):
./target/release/inferrax serve /path/to/Qwen4-35B-A3B-MLX-4bit \
  --draft /path/to/Qwen4-35B-A3B-Dflash2 --draft-format mxfp4 --cc 4 --port 8080
```

Point any OpenAI SDK or **Claude Code** straight at it:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=local claude
```

---

## Muse Glimmer 1.5 on an M3 Pro with 36 GiB

Use the [MLX 4-bit checkpoint](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607) and the Hugging Face CLI (`hf`). The four SafeTensors files take about 19.5 GB on disk. The link under `scratch` points to the local download.

```bash
cargo build --release --locked
hf download mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit --revision 1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607
mkdir -p scratch
ln -s "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--mlx-community--Muse-Glimmer-1.5-30B-MLX-4bit/snapshots/1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607" scratch/Muse-Glimmer-1.5

./target/release/inferrax chat scratch/Muse-Glimmer-1.5 --shared-cache-mib 14336 --expert-cache-mib 0 --thinking low
```

For the local OpenAI-compatible API, run this command in place of `chat`.

```bash
./target/release/inferrax serve scratch/Muse-Glimmer-1.5 --shared-cache-mib 14336 --expert-cache-mib 0 --thinking low --kv-cache fp32 --cc 1 --port 18086 --plain
```

With the settings above, Inferrax loads the 4-bit text projections directly into shared Metal buffers on the first request. Keep the process running to reuse the weights. For an initial prompt of at least 64 tokens, Metal processes four layers at a time while Inferrax reads the next weights. Once loaded, all 52 layers run in one command buffer per batch of up to 192 tokens. Batches of 16 or more tokens use FP16 inputs and FP32 accumulation for projections. Rounding can change the selected token when scores are close.

The default context is 8,192 tokens. Global layers retain the full prefix and local layers attend to the last 2,048 tokens. The FP32 KV cache can reuse a matching prefix while all required positions remain available. In chat, `/clear` resets the history and KV cache while keeping the weights loaded.

The fast path requires the native 4-bit checkpoint above, at least 14 GiB of shared cache, supported Metal kernels and a context limit of at most 8,192. Other configurations use Rust attention with Metal projections. To compare the two paths on the local checkpoint, run `cargo test --release --locked --lib muse_glimmer::tests::resident_matches_reference -- --ignored --nocapture`.

This implementation supports greedy text inference. It follows the [Muse 1.5 chat template](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/blob/1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607/chat_template.jinja) and returns the final user-facing message. The token budget includes reasoning. Both `--thinking low` and `--thinking off` select the lowest strength. Use `generate` for raw completions. Image, video and tool calls are unsupported for Muse.

### Optional DFlash-2 decoding for Muse

Use the [Meta BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) with the resident 4-bit target described above. The assistant download adds 5.54 GB. Inferrax converts the assistant matrices to INT4 in memory at startup with the following options.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c config.json model.safetensors
ln -s "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--meta-models--Muse-Glimmer-1.5-30B-assistant/snapshots/f8417c127ef82fd30337acd210ea2a89c9f9f65c" scratch/Muse-assistant
./target/release/inferrax chat scratch/Muse-Glimmer-1.5 --shared-cache-mib 14336 --expert-cache-mib 0 --thinking low --draft scratch/Muse-assistant --draft-format int4 --lookahead 3
```

The same three draft options work with `serve`. The assistant reads the outputs of target layers 1, 13, 25, 37 and 49. Its training block has 16 positions. The Metal draft kernels run shorter blocks with one anchor and up to seven proposals. `--lookahead` sets an upper bound and the scheduler adjusts the depth using observed timings and acceptance.

Muse checks the proposed sequence in one causal target pass, keeps the matching prefix and emits the target's next greedy token. Subsequent steps overwrite rejected KV positions. With DFlash-2, a cached conversation can resume when the request extends the stored prefix exactly. If formatting removes earlier reasoning, Inferrax may need to prefill the conversation again. Omit the draft options for ordinary greedy decoding.

Run the [Muse benchmark](BENCHMARKS.md#muse-glimmer-15-30b) with the checkpoint above to measure time to first token, time to first visible text, decode speed and peak memory.

```bash
cargo build --release --locked --example muse_bench
python3 benchmarks/compare.py muse
```

## The idea: bounded selective MoE residency + Metal 4.1

Conventional local runtimes load or `mmap`-fault the entire model into unified memory. On a 95B-A7B MoE checkpoint (`46.55 GiB` on disk, 512 routed experts per layer), full-model loading takes **42.6 GiB** in Apple MLX — overflowing 32–36 GiB Pro Macs and adding **+5.2 GiB** of macOS swap even on a 64 GiB M5 Max.

Yet each token only activates **10 / 512 experts (`1.95%`)**, and real sessions follow a heavily skewed working set where >50% of the checkpoint never needs to leave SSD.

1. **Zero eager expert loads**: SafeTensors shards are memory-mapped read-only; non-routed shared weights are requantized on load to `MXFP4` / `NVFP4` (`4.31 GiB → 2.27 GiB`).
2. **Route-only prefill + overlapped I/O**: a ~0.8 ms Metal router dispatch selects the exact `top_k` expert IDs, launching multi-threaded storage reads for only missing experts while GPU attention and shared FFNs run in parallel.
3. **Hard-bounded SLRU GPU slab pool**: hot routed experts stay pinned in fixed-size Metal slabs; one-off prefill scans evict cleanly without touching macOS swap (`0 B` swap across all runs).
4. **Fused Metal 4.1 NAX + verified speculation**: `quant_nax_hyb_128x64` prefill, 4-row SIMD `quant_simt_q512` decode, and target-verified **DFlash2** or native **MTP** speculation with zero-wait deferred state rollback.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
    <img src="docs/pipeline-light.png" alt="Inferrax execution pipeline from read-only SafeTensors mmap through route-only prefill, bounded SLRU GPU slab residency, and fused Metal 4.1 NAX + DFlash2/MTP speculative verification." width="880">
  </picture>
</p>

---

## Hosting a 95B-A7B MoE in ~23 GiB on an M5 Pro

With `--quant mxfp4 --expert-cache-mib 19456`, total Mach peak physical footprint stays at **23.19 GiB** (`2.27 GiB` shared + `19.00 GiB` SLRU slab pool + `1.92 GiB` FP16 KV/GDP/arenas) — comfortably below the ~27 GiB default GPU wired ceiling of a 36 GiB M5 Pro while still running **1.55× faster than full-RAM Apple MLX**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.png">
    <img src="docs/memory-light.png" alt="Peak physical memory comparison for Mistral 5 95B-A7B showing Apple MLX at 42.6 GiB vs Inferrax bounded SLRU profiles from 16.1 GiB to 25.0 GiB against the 36 GiB M5 Pro GPU ceiling." width="840">
  </picture>
</p>

Tighter caps degrade smoothly instead of OOMing or thrashing system swap (`--expert-cache-mib 16384` → **20.3 GiB** @ `52.8 tok/s`; `--expert-cache-mib 12288` → **16.1 GiB** @ `25.5 tok/s`).

---

## Live terminal telemetry deck

`inferrax serve` ships with a zero-dependency OpenAI + Anthropic HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/health`), streaming reasoning & tool-call parsers, **multi-checkpoint rolling prefix caching** (survives edited messages, reformatted tool JSON, and stop-sequence aborts), and a live 24-bit TrueColor Braille telemetry HUD (`--plain` for scrolling logs):

<p align="center">
  <img src="docs/hud-dark.gif" alt="Animated preview of inferrax serve live Cyberpunk Neural Telemetry Deck showing throughput waveform, unified memory chart, subsystem gauges, and live streaming requests." width="820">
</p>

Other CLI commands:

```bash
./target/release/inferrax chat /path/to/model --thinking high       # Interactive chat + /stats Braille HUD
./target/release/inferrax inspect /path/to/model                    # Checkpoint scanner + dtype footprint chart
./target/release/inferrax generate /path/to/model "Hello" 32        # Direct greedy text generation
./target/release/inferrax bench                                     # Verified resident Metal MoE microbenchmark
```

---

## Benchmarks

All timings measured on an **Apple M5 Max** (40-core GPU, 18-core CPU, 64 GiB unified memory, macOS 27.3, Metal 4.1), release builds, greedy decoding, 128 generated tokens, warm weights with fresh KV/recurrent state. See **[BENCHMARKS.md](BENCHMARKS.md)** and [`benchmarks/compare.py`](benchmarks/compare.py) to reproduce.

### Model 1 — Qwen4-35B-A3B (4-bit MoE, 35B total / 3B active)

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Peak Phys Footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5`, full load) | 81.5 tok/s | 55.4 ms | 84.9 tok/s | 65.4 ms | 19.72 GiB |
| **inferrax** (ordinary greedy) | **182.8 tok/s** *(2.2×)* | 71.0 ms | **181.1 tok/s** *(2.1×)* | 88.2 ms | **11.0–12.5 GiB** |
| **inferrax + DFlash2** (`mxfp4`, exact parity) | **274.9 tok/s** *(3.37×)* | 74.3 ms | **227.5 tok/s** *(2.68×)* | 92.7 ms | **12.51 GiB** |

### Model 2 — Mistral 5 95B-A7B (MoE + MTP, 46.55 GiB on disk)

| Engine & Memory Profile | Warm Decode | Warm TTFT | MTP Acc | Peak Phys Footprint | Swap Added |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5` + `omlx 0.8.8`, full load) | 58.8 tok/s | 72–82 ms | — | 42.62 GiB | +5.20 GiB |
| **inferrax** `mxfp4` + MTP (`12 GiB` cap) | 25.5 tok/s | 572 ms | 61.4% | **16.08 GiB** | **0.00 GiB** |
| **inferrax** `mxfp4` + MTP (`16 GiB` cap) | 52.8 tok/s | 253 ms | 61.2% | **20.32 GiB** | **0.00 GiB** |
| **inferrax** `mxfp4` + MTP (`19 GiB` cap — *M5 Pro*) | **91.1 tok/s** *(1.55×)* | 166 ms | 66.4% | **23.19 GiB** | **0.00 GiB** |
| **inferrax** `mxfp4` + MTP (`28 GiB` cap — *full warm*) | **160.1 tok/s** *(2.72×)* | 105 ms | 61.3% | **24.95 GiB** | **0.00 GiB** |

### On-load shared weight quantization (`--quant`, Mistral 5 95B-A7B)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-dark.gif">
    <img src="docs/kld-light.gif" alt="Animated full-vocabulary KL divergence, top-5/top-1 token agreement, and shared weight footprint across --quant formats on Mistral 5 95B-A7B." width="780">
  </picture>
</p>

By default, tiny routers/gates, wide-residual `mix_weight`, `.mtp.` layers, routed experts, and `lm_head` (under 4-bit formats) remain at native precision. Full-vocabulary KLD measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 245 steps against unmodified `native`:

| Format | Shared RAM | Mean KLD | Top-1 / Top-5 | Ordinary (`lookahead=0`) | Built-in MTP (`lookahead=3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `native` *(default)* | 4.31 GiB | `0.00000` | 100.0% / 100.0% | 72.6 tok/s | 140.8 tok/s |
| `bf16` | 7.92 GiB | `0.00170` | 98.4% / 100.0% | 42.7 tok/s | 103.7 tok/s |
| `int8-row` | 4.08 GiB | `0.00259` | 98.0% / 100.0% | — | — |
| `mxfp8` | 4.19 GiB | `0.00718` | 95.5% / 100.0% | — | — |
| `nvfp4` | 2.76 GiB | `0.07640` | 83.3% / 99.2% | 106.4 tok/s | 171.1 tok/s |
| `mxfp4` | 2.67 GiB | `0.07791` | 86.5% / 100.0% | 111.3 tok/s | 160.1 tok/s |
| `int4-row` | 2.57 GiB | `0.21265` | 76.7% / 97.1% | **117.5 tok/s** | **175.0 tok/s** |

*(About `llama.cpp`: `llama.cpp 2.89.0` requires GGUF rather than MLX SafeTensors and does not yet include `mistral_large5`; `benchmarks/compare.py llama` includes a drop-in OpenAI SSE runner for GGUF users — see [BENCHMARKS.md](BENCHMARKS.md#llamacpp-comparison).)*

---

## Supported architectures

| Architecture | Execution path | Context & speculation |
| --- | --- | --- |
| **Muse Glimmer 1.5 30B** (`muse_glimmer_text`) | Dense SwiGLU, gated grouped-query attention, MLX 4-bit | 8,192 tokens by default, greedy text decoding with optional DFlash-2 |
| **Mistral Large 5** (`mistral_large5`) | Metal 4.1 NAX prefill & decode: 3-stream wide residual, multi-step GDP, sparse-indexer MQA, clamped squared-ReLU shortcut MoE | Up to **131,072** tokens (DSA sparse indexer); native **MTP** |
| **Qwen4 MoE** (`qwen4_moe_text`) | 4-stream hyperconnections, sharded n-gram PLE, hybrid GatedDeltaNet + GQA, routed/shared MoE | Up to **65,536+** tokens; **DFlash2** (`mxfp4`/`int4`/`int8`/`bf16`) |
| **Qwen3.5 / Qwen3-Next** (`qwen3_5*`, `qwen3_next`) | Metal 4.1 single-CB execution + Walsh-Hadamard 2-bit NAX prefill (Prism Bonsai 27B) | 64-layer dense 2-bit & hybrid MoE fixtures |

## Repository layout

- `src/quant.rs`, `native/quant.{metal,inc}` — 12-format weight quantization + dynamic activation quant + Metal 4.1 NAX & 4-row SIMD kernels (shared across all models).
- `src/experts.rs`, `src/checkpoint.rs` — zero-copy mmap SafeTensors loader, on-load requantization, and bounded SLRU GPU expert slab pool.
- `src/scheduler.rs`, `vendor/surgecore/` — eSurge continuous batching, multi-checkpoint rolling prefix cache with rollback, and speculative verification.
- `src/dflash2.rs`, `native/dflash2.{metal,inc}` — independent Rust/Metal DFlash2 draft model runtime with adaptive Dinkelbach depth sizing.
- `src/server.rs`, `src/ui.rs` — zero-dependency OpenAI/Anthropic HTTP/SSE server, tool/thinking parsers, and live terminal telemetry deck.
- `src/mistral5.rs`, `src/qwen4.rs`, `src/qwen35.rs`, `src/decoder.rs` — per-model execution graphs.

## Build & test

```bash
cargo test --release --locked -p surgecore        # 52 scheduler core tests
cargo test --release --locked --lib --tests       # 213 Rust + Metal GPU tests
```

## License

`inferrax` is licensed under the **[MIT License](LICENSE)** (see [`vendor/surgecore`](vendor/surgecore/README.md) for the vendored scheduler crate's license).
