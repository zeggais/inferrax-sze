#!/usr/bin/env python3
"""
Reproducible Apple Silicon benchmark harness comparing:
  1. inferrax   (Rust + Native Metal 4.1, bounded selective MoE residency, DFlash2 / MTP)
  2. Apple MLX  (mlx-vlm / mlx-lm / omlx full-model load)
  3. llama.cpp  (optional: llama-server on a matching GGUF checkpoint)

Examples:
  # Qwen4-35B-A3B: inferrax (ordinary + DFlash2) vs Apple MLX
  python3 benchmarks/compare.py qwen4 \
      --model /path/to/Qwen4-35B-A3B-MLX-4bit \
      --draft /path/to/Qwen4-35B-A3B-Dflash2 \
      --mlx-python /path/to/mlx/python3

  # Mistral 5 95B-A7B: inferrax (20/23/25 GiB bounded residency) vs Apple MLX
  python3 benchmarks/compare.py mistral5 \
      --model /path/to/Mistral-Large-5-95B-A7B-MLX \
      --mlx-python /path/to/omlx/python3

  # Muse Glimmer 1.5: native greedy chat, one warmup then three measured requests
  cargo build --release --locked --example muse_bench
  python3 benchmarks/compare.py muse --model scratch/Muse-Glimmer-1.5
  python3 benchmarks/compare.py muse --draft /path/to/Muse-DFlash2 --draft-format int4 --lookahead 5

  # Optional llama.cpp GGUF comparison (any OpenAI-compatible llama-server build)
  python3 benchmarks/compare.py llama \
      --llama-server /path/to/llama-server \
      --gguf /path/to/model.gguf
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

CODE_PROMPT_QWEN4 = (
    "Write a Python function that merges two sorted lists and explain its time complexity.\n\n"
    "```python\n"
)
CHAT_PROMPT = (
    "I keep putting off difficult tasks until the last minute. How can I change this habit "
    "without planning every hour of my day? Give an example for tomorrow morning."
)
CODE_PROMPT_MISTRAL5 = (
    "Write a fast, clean Python implementation of Dijkstra shortest path using heapq, "
    "explain its time and space complexity, and include a concise example."
)


def read_sysctl(name: str) -> str | None:
    # Restricted processes may lack access to system-wide memory counters.
    result = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def swap_used_mib() -> float | None:
    # macOS sysctl uses the current locale's decimal separator.
    out = read_sysctl("vm.swapusage") or ""
    used = re.search(r"\bused\s*=\s*(\d+(?:[.,]\d+)?)\s*M\b", out)
    return float(used.group(1).replace(",", ".")) if used else None


def vm_pressure() -> int | None:
    out = read_sysctl("kern.memorystatus_vm_pressure_level")
    return int(out) if out else None


def muse_summary(result: dict) -> dict:
    warm = [row for row in result["trials"] if row["phase"] == "warm"]
    metrics = ["ttft_ms", "first_text_ms", "elapsed_ms", "decode_tok_s"]
    if "draft_format" in result:
        metrics.extend(("decode_rounds", "draft_calls", "draft_total_ms", "avg_draft_ms",
                        "drafted_tokens", "ingest_tokens", "verified", "accepted", "accept_rate", "replayed"))
    for metric in metrics:
        values = [row[metric] for row in warm if row[metric] is not None]
        digits = 4 if metric == "accept_rate" else 1
        result[f"median_{metric}"] = round(median(values), digits) if values else None
    return result


def parse_peak_footprint_gib(stderr_text: str) -> float:
    for line in stderr_text.splitlines():
        if "peak memory footprint" in line:
            return round(int(line.strip().split()[0]) / (1 << 30), 2)
    return 0.0


def run_inferrax_serve_bench(
    inferrax_bin: str,
    model_dir: str,
    prompt: str,
    extra_args: list[str],
    port: int,
    trials: int,
    max_tokens: int,
) -> dict:
    cmd = [
        inferrax_bin,
        "serve",
        model_dir,
        "--port",
        str(port),
        "--plain",
        "--max-model-len",
        "16384",
        "--cc",
        "2",
        "--prefix-cache-entries",
        "0",
        "--thinking",
        "off",
        *extra_args,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 120:
            if proc.poll() is not None:
                raise RuntimeError(f"inferrax serve exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("timed out waiting for inferrax /health")
        load_s = round(time.perf_counter() - t0, 2)

        rows = []
        last_health = {}
        for t in range(trials + 1):  # trial 0 = cold warmup
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as hr0:
                m0 = json.loads(hr0.read())["expert_cache"]["misses"]
            body = json.dumps(
                {
                    "model": "bench",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            ts = time.perf_counter()
            first = None
            out_toks = 0
            in_toks = 0
            with urllib.request.urlopen(req, timeout=240) as resp:
                for raw in resp:
                    if raw.startswith(b"data: ") and raw.strip() != b"data: [DONE]":
                        obj = json.loads(raw[6:])
                        if obj.get("usage"):
                            in_toks = obj["usage"]["prompt_tokens"]
                            out_toks = obj["usage"]["completion_tokens"]
                        choices = obj.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            if delta.get("content") or delta.get("reasoning_content"):
                                if first is None:
                                    first = time.perf_counter()
            end = time.perf_counter()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as hr:
                last_health = json.loads(hr.read())
            dm = last_health["expert_cache"]["misses"] - m0
            ttft_ms = (first - ts) * 1000.0 if first else (end - ts) * 1000.0
            dec_s = (end - first) if first else (end - ts)
            rows.append(
                {
                    "trial": t,
                    "phase": "warmup" if t == 0 else "warm",
                    "prompt_tokens": in_toks,
                    "output_tokens": out_toks,
                    "ttft_ms": round(ttft_ms, 1),
                    "decode_tok_s": round(max(0, out_toks - 1) / max(dec_s, 1e-6), 1),
                    "expert_misses": dm,
                }
            )
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=15)
        warm = [r for r in rows if r["phase"] == "warm"]
        spec = last_health.get("speculative", {})
        acc = (
            round(100.0 * spec["accepted"] / spec["verified"], 1)
            if spec.get("verified")
            else 0.0
        )
        return {
            "engine": "inferrax",
            "args": extra_args,
            "load_s": load_s,
            "median_ttft_ms": round(median(r["ttft_ms"] for r in warm), 1),
            "median_decode_tok_s": round(median(r["decode_tok_s"] for r in warm), 1),
            "spec_acc_pct": acc,
            "shared_gib": round(last_health["memory"]["shared_cache_bytes"] / (1 << 30), 2),
            "expert_resident_gib": round(last_health["expert_cache"]["resident_bytes"] / (1 << 30), 2),
            "peak_phys_gib": round(last_health["memory"]["phys_footprint_peak_bytes"] / (1 << 30), 2),
            "trials": rows,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def run_llama_server_bench(
    llama_server: str,
    gguf_path: str,
    prompt: str,
    port: int,
    trials: int,
    max_tokens: int,
    n_gpu_layers: int,
) -> dict:
    cmd = [
        "/usr/bin/time",
        "-l",
        llama_server,
        "-m",
        gguf_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(n_gpu_layers),
        "-c",
        "16384",
        "--temp",
        "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 120:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError("timed out waiting for llama-server /health")
        load_s = round(time.perf_counter() - t0, 2)

        rows = []
        for t in range(trials + 1):
            body = json.dumps(
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            ts = time.perf_counter()
            first = None
            out_toks = 0
            with urllib.request.urlopen(req, timeout=240) as resp:
                for raw in resp:
                    if raw.startswith(b"data: ") and raw.strip() != b"data: [DONE]":
                        obj = json.loads(raw[6:])
                        choices = obj.get("choices", [])
                        if choices:
                            d = choices[0].get("delta", {})
                            if d.get("content") or d.get("reasoning_content"):
                                if first is None:
                                    first = time.perf_counter()
                                out_toks += 1
            end = time.perf_counter()
            ttft_ms = (first - ts) * 1000.0 if first else (end - ts) * 1000.0
            dec_s = (end - first) if first else (end - ts)
            rows.append(
                {
                    "trial": t,
                    "phase": "warmup" if t == 0 else "warm",
                    "output_tokens": out_toks,
                    "ttft_ms": round(ttft_ms, 1),
                    "decode_tok_s": round(max(0, out_toks - 1) / max(dec_s, 1e-6), 1),
                }
            )
        proc.terminate()
        _, err = proc.communicate(timeout=15)
        warm = [r for r in rows if r["phase"] == "warm"]
        return {
            "engine": "llama.cpp",
            "gguf": gguf_path,
            "load_s": load_s,
            "median_ttft_ms": round(median(r["ttft_ms"] for r in warm), 1),
            "median_decode_tok_s": round(median(r["decode_tok_s"] for r in warm), 1),
            "peak_phys_gib": parse_peak_footprint_gib(err),
            "trials": rows,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def run_mlx_qwen4(mlx_python: str, model_dir: str, trials: int, max_tokens: int) -> dict:
    snippet = f"""
import json, time
from pathlib import Path
from tempfile import TemporaryDirectory
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_vlm.utils import load_model
from mlx_vlm.models.qwen4_exp import ple_storage as store
from mlx_lm.models.cache import make_prompt_cache
from transformers import AutoTokenizer

p = Path({model_dir!r})
tok = AutoTokenizer.from_pretrained(str(p))
PREFIX = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198]
SUFFIX = [248046, 198, 248045, 74455, 198, 248068]
tasks = {{'code': {CODE_PROMPT_QWEN4!r}, 'chat': {CHAT_PROMPT!r}}}
store._QUANTIZATION_LAYOUTS[4, 64, 'affine'] = (('weight', 'U32'), ('scales', 'BF16'), ('biases', 'BF16'))
mx.set_cache_limit(256 << 20)
out_rows = []
with TemporaryDirectory(prefix='mlx-q4-') as d:
    view = Path(d) / 'view'
    t0 = time.perf_counter()
    store.prepare_external_ple_model(p, view, cache_rows=0)
    m = load_model(view, lazy=True, trust_remote_code=False)
    lm = m.language_model
    params = tree_flatten(lm.parameters())
    for j in range(0, len(params), 128):
        mx.eval([v for _, v in params[j:j+128]])
    mx.synchronize()
    load_s = round(time.perf_counter() - t0, 2)
    for name, text in tasks.items():
        ids = PREFIX + tok.encode(text, add_special_tokens=False) + SUFFIX
        for trial in range({trials + 1}):
            c = make_prompt_cache(lm)
            x = mx.array([ids], dtype=mx.int32)
            mx.eval(x); mx.synchronize()
            gen = []
            ts = time.perf_counter()
            for step in range({max_tokens}):
                y = lm(x, cache=c)
                x = mx.argmax(y.logits[:, -1, :], axis=-1, keepdims=True)
                mx.eval(x)
                tid = int(x.item())
                gen.append(tid)
                if step == 0:
                    first = time.perf_counter()
                if tid in (248046, 248044):
                    break
            mx.synchronize()
            end = time.perf_counter()
            out_rows.append({{
                'task': name, 'trial': trial, 'phase': 'warmup' if trial == 0 else 'warm',
                'prompt_tokens': len(ids), 'output_tokens': len(gen),
                'ttft_ms': round((first - ts) * 1000, 1),
                'decode_tok_s': round((len(gen) - 1) / max(end - first, 1e-6), 1),
            }})
print(json.dumps({{'engine': 'mlx', 'load_s': load_s, 'peak_mlx_gib': round(mx.get_peak_memory() / (1<<30), 2), 'trials': out_rows}}))
"""
    res = subprocess.run(
        ["/usr/bin/time", "-l", mlx_python, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout.strip().splitlines()[-1])
    data["peak_phys_gib"] = parse_peak_footprint_gib(res.stderr)
    return data


def run_mlx_mistral5(mlx_python: str, model_dir: str, trials: int, max_tokens: int) -> dict:
    snippet = f"""
import json, time
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mistral_large5.loading import load

mx.set_cache_limit(256 << 20)
t0 = time.perf_counter()
model, proc = load(Path({model_dir!r}), load_vision=False, load_mtp=False)
lm = model.language_model
mx.synchronize()
load_s = round(time.perf_counter() - t0, 2)
tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
ids = [1, 3] + tok.encode({CODE_PROMPT_MISTRAL5!r}, add_special_tokens=False) + [4]
out_rows = []
for trial in range({trials + 1}):
    c = lm.make_cache() if hasattr(lm, 'make_cache') else make_prompt_cache(lm)
    x = mx.array([ids], dtype=mx.int32)
    mx.eval(x); mx.synchronize()
    gen = []
    ts = time.perf_counter()
    for step in range({max_tokens}):
        y = lm(x, cache=c)
        logits = y.logits if hasattr(y, 'logits') else y
        x = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(x)
        tid = int(x.item())
        gen.append(tid)
        if step == 0:
            first = time.perf_counter()
        if tid == 2:
            break
    mx.synchronize()
    end = time.perf_counter()
    out_rows.append({{
        'trial': trial, 'phase': 'warmup' if trial == 0 else 'warm',
        'prompt_tokens': len(ids), 'output_tokens': len(gen),
        'ttft_ms': round((first - ts) * 1000, 1),
        'decode_tok_s': round((len(gen) - 1) / max(end - first, 1e-6), 1),
    }})
print(json.dumps({{'engine': 'mlx_omlx', 'load_s': load_s, 'peak_mlx_gib': round(mx.get_peak_memory() / (1<<30), 2), 'trials': out_rows}}))
"""
    res = subprocess.run(
        ["/usr/bin/time", "-l", mlx_python, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout.strip().splitlines()[-1])
    data["peak_phys_gib"] = parse_peak_footprint_gib(res.stderr)
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="inferrax vs Apple MLX vs llama.cpp benchmark suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_q4 = sub.add_parser("qwen4", help="Benchmark Qwen4-35B-A3B (inferrax + DFlash2 vs MLX)")
    p_q4.add_argument("--model", required=True)
    p_q4.add_argument("--draft", required=True)
    p_q4.add_argument("--qwen4-bin", default="./target/release/examples/qwen4_dflash2")
    p_q4.add_argument("--mlx-python", default=None)
    p_q4.add_argument("--trials", type=int, default=2)

    p_m5 = sub.add_parser("mistral5", help="Benchmark Mistral 5 95B-A7B (bounded-residency profiles vs MLX)")
    p_m5.add_argument("--model", required=True)
    p_m5.add_argument("--inferrax-bin", default="./target/release/inferrax")
    p_m5.add_argument("--mlx-python", default=None)
    p_m5.add_argument("--trials", type=int, default=3)
    p_m5.add_argument("--max-tokens", type=int, default=128)

    p_muse = sub.add_parser("muse", help="Benchmark Muse Glimmer 1.5 30B (inferrax chat)")
    p_muse.add_argument("--model", default="scratch/Muse-Glimmer-1.5")
    p_muse.add_argument("--muse-bin", default="./target/release/examples/muse_bench")
    p_muse.add_argument("--prompt", default=CHAT_PROMPT)
    p_muse.add_argument("--trials", type=int, default=3, help="measured requests after one warmup")
    p_muse.add_argument("--max-tokens", type=int, default=128, help="output budget including reasoning")
    p_muse.add_argument("--draft", help="DFlash2 checkpoint to verify against greedy Muse output")
    p_muse.add_argument("--draft-format", help="DFlash2 weight format (default: int4)")
    p_muse.add_argument("--lookahead", type=int, help="maximum draft tokens per step (default: up to 5)")

    p_ll = sub.add_parser("llama", help="Benchmark llama.cpp llama-server on a GGUF checkpoint")
    p_ll.add_argument("--llama-server", required=True)
    p_ll.add_argument("--gguf", required=True)
    p_ll.add_argument("--prompt", default=CODE_PROMPT_MISTRAL5)
    p_ll.add_argument("--port", type=int, default=18099)
    p_ll.add_argument("--trials", type=int, default=2)
    p_ll.add_argument("--max-tokens", type=int, default=128)
    p_ll.add_argument("--ngl", type=int, default=999)

    args = ap.parse_args()
    out = {"swap_before_mib": swap_used_mib(), "vm_pressure_before": vm_pressure(), "results": []}

    if args.cmd == "qwen4":
        for task in ("code", "chat"):
            res = subprocess.run(
                ["/usr/bin/time", "-l", args.qwen4_bin, "--draft-format", "mxfp4", args.model, args.draft, task, "0,7", str(args.trials), "-1"],
                capture_output=True,
                text=True,
                check=True,
            )
            rows = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
            out["results"].append({"engine": "inferrax", "task": task, "peak_phys_gib": parse_peak_footprint_gib(res.stderr), "rows": rows})
        if args.mlx_python:
            out["results"].append(run_mlx_qwen4(args.mlx_python, args.model, args.trials, 128))

    elif args.cmd == "mistral5":
        profiles = [
            (18091, ["--quant", "mxfp4", "--expert-cache-mib", "16384", "--lookahead", "3"]),
            (18092, ["--quant", "mxfp4", "--expert-cache-mib", "19456", "--lookahead", "3"]),
            (18093, ["--quant", "mxfp4", "--expert-cache-mib", "28672", "--lookahead", "3"]),
        ]
        for port, extra in profiles:
            out["results"].append(
                run_inferrax_serve_bench(
                    args.inferrax_bin,
                    args.model,
                    CODE_PROMPT_MISTRAL5,
                    extra,
                    port,
                    args.trials,
                    args.max_tokens,
                )
            )
        if args.mlx_python:
            out["results"].append(run_mlx_mistral5(args.mlx_python, args.model, max(2, args.trials - 1), args.max_tokens))

    elif args.cmd == "muse":
        if args.trials < 1 or args.max_tokens < 1:
            p_muse.error("--trials and --max-tokens must be positive")
        if args.draft is None and (args.draft_format is not None or args.lookahead is not None):
            p_muse.error("--draft-format and --lookahead require --draft")
        if args.lookahead is not None and not 1 <= args.lookahead <= 7:
            p_muse.error("--lookahead must be between 1 and 7")
        if not Path(args.muse_bin).is_file():
            p_muse.error(f"{args.muse_bin} missing. Run cargo build --release --locked --example muse_bench")
        cmd = [args.muse_bin, args.model, str(args.trials), str(args.max_tokens), args.prompt]
        if args.draft is not None:
            cmd.extend(["--draft", args.draft, "--draft-format", args.draft_format or "int4"])
            if args.lookahead is not None:
                cmd.extend(["--lookahead", str(args.lookahead)])
        res = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        if res.returncode:
            return res.returncode
        out["results"].append(muse_summary(json.loads(res.stdout)))

    elif args.cmd == "llama":
        out["results"].append(
            run_llama_server_bench(
                args.llama_server,
                args.gguf,
                args.prompt,
                args.port,
                args.trials,
                args.max_tokens,
                args.ngl,
            )
        )

    out["swap_after_mib"] = swap_used_mib()
    out["vm_pressure_after"] = vm_pressure()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
