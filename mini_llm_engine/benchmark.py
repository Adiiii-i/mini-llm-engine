from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import tracemalloc
from collections.abc import Sequence
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from mini_llm_engine.generator import (
    GenerationConfig,
    manual_generate_with_kv,
    select_device,
    synchronize_device,
)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_latencies(latencies_s: Sequence[float], tokens: int) -> dict[str, float]:
    ordered = sorted(float(x) for x in latencies_s)
    p50 = _percentile(ordered, 50)
    p95 = _percentile(ordered, 95)
    p99 = _percentile(ordered, 99)
    mean = statistics.fmean(ordered) if ordered else 0.0
    return {
        "runs": len(ordered),
        "p50_s": round(p50, 4),
        "p95_s": round(p95, 4),
        "p99_s": round(p99, 4),
        "mean_s": round(mean, 4),
        "p50_tok_per_s": round(tokens / p50, 2) if p50 > 0 else 0.0,
    }


def collect_system_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": device,
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["accelerator"] = props.name
        info["vram_mb"] = round(props.total_memory / 1e6, 1)
    elif device == "mps":
        info["accelerator"] = "Apple Silicon MPS"
    else:
        info["accelerator"] = platform.processor() or platform.machine()
    return info


def _measure_peak_memory_mb(fn, device: str) -> tuple[Any, float]:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        synchronize_device(device)
        return out, round(torch.cuda.max_memory_allocated() / 1e6, 2)

    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        out = fn()
        synchronize_device(device)
        return out, round(torch.mps.current_allocated_memory() / 1e6, 2)

    tracemalloc.start()
    try:
        out = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, round(peak_bytes / 1e6, 2)


def benchmark_kv_cache(
    model: Any,
    tokenizer: Any,
    prompt: str,
    lengths: Sequence[int],
    device: str,
    warmup: int = 1,
    repeats: int = 3,
) -> list[dict[str, Any]]:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _run_once(max_new_tokens: int, use_cache: bool) -> float:
        synchronize_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                use_cache=use_cache,
                do_sample=False,
                pad_token_id=pad_id,
            )
        synchronize_device(device)
        return time.perf_counter() - t0

    for _ in range(max(0, warmup)):
        _run_once(min(16, max(lengths)), use_cache=True)

    rows: list[dict[str, Any]] = []
    for n in lengths:
        no_cache = [_run_once(n, use_cache=False) for _ in range(repeats)]
        with_cache = [_run_once(n, use_cache=True) for _ in range(repeats)]
        no_stats = summarize_latencies(no_cache, n)
        yes_stats = summarize_latencies(with_cache, n)
        speedup = (
            round(no_stats["p50_s"] / yes_stats["p50_s"], 2)
            if yes_stats["p50_s"] > 0
            else 0.0
        )
        rows.append(
            {
                "max_new_tokens": n,
                "no_cache": no_stats,
                "with_cache": yes_stats,
                "p50_speedup": speedup,
            }
        )
    return rows


def benchmark_manual_prefill_decode(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    device: str,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, stop_on_eos=False)
    for _ in range(max(0, warmup)):
        manual_generate_with_kv(model, tokenizer, prompt, config=cfg, device=device)

    ttfts: list[float] = []
    totals: list[float] = []
    tpots: list[float] = []
    for _ in range(repeats):
        res = manual_generate_with_kv(model, tokenizer, prompt, config=cfg, device=device)
        ttfts.append(res.ttft_s)
        totals.append(res.total_s)
        if res.generated_tokens > 1:
            tpots.append(res.decode_s / (res.generated_tokens - 1))

    return {
        "max_new_tokens": max_new_tokens,
        "ttft_p50_ms": round(_percentile(sorted(ttfts), 50) * 1000, 2),
        "tpot_p50_ms": round(_percentile(sorted(tpots), 50) * 1000, 2) if tpots else 0.0,
        "total": summarize_latencies(totals, max_new_tokens),
    }


def benchmark_batch(
    model: Any,
    tokenizer: Any,
    batch_sizes: Sequence[int],
    max_new_tokens: int,
    device: str,
    warmup: int = 1,
    repeats: int = 3,
) -> list[dict[str, Any]]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    rows: list[dict[str, Any]] = []
    try:
        for b in batch_sizes:
            prompts = ["In distributed LLM inference systems, batching helps because"] * b
            batch_inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

            def _once(inp=batch_inputs):
                synchronize_device(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    model.generate(
                        **inp,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=max_new_tokens,
                        use_cache=True,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                synchronize_device(device)
                return time.perf_counter() - t0

            for _ in range(max(0, warmup)):
                _once()

            latencies: list[float] = []
            peak_mem = 0.0
            for _ in range(repeats):
                elapsed, mem_mb = _measure_peak_memory_mb(_once, device)
                latencies.append(elapsed)
                peak_mem = max(peak_mem, mem_mb)

            stats = summarize_latencies(latencies, b * max_new_tokens)
            rows.append(
                {
                    "batch_size": b,
                    "max_new_tokens": max_new_tokens,
                    **stats,
                    "peak_traced_or_device_mb": peak_mem,
                }
            )
    finally:
        tokenizer.padding_side = prev_side
    return rows


class _ByteTokenizer:
    """Minimal offline byte-level tokenizer for --dry-run-tiny and unit tests."""

    eos_token_id = 0
    eos_token = "<eos>"
    pad_token_id = 0
    pad_token = "<eos>"
    padding_side = "right"

    def __call__(self, texts: str | Sequence[str], return_tensors: str = "pt", padding: bool = False):
        items = [texts] if isinstance(texts, str) else list(texts)
        encoded = [[min(255, max(1, b)) for b in t.encode("utf-8")] for t in items]
        max_len = max(len(x) for x in encoded)
        padded = []
        masks = []
        for x in encoded:
            pad_n = max_len - len(x)
            if self.padding_side == "left":
                padded.append([self.pad_token_id] * pad_n + x)
                masks.append([0] * pad_n + [1] * len(x))
            else:
                padded.append(x + [self.pad_token_id] * pad_n)
                masks.append([1] * len(x) + [0] * pad_n)
        return _BatchEncoding(
            {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        )

    def decode(self, ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        raw = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        if skip_special_tokens:
            raw = [i for i in raw if i != self.eos_token_id]
        return bytes(max(1, min(255, int(i))) for i in raw).decode("utf-8", errors="replace")


class _BatchEncoding(dict):
    def to(self, device: str) -> _BatchEncoding:
        return _BatchEncoding({k: v.to(device) for k, v in self.items()})


def build_tiny_model_and_tokenizer(device: str):
    cfg = GPT2Config(
        vocab_size=256,
        n_positions=256,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    torch.manual_seed(42)
    model = GPT2LMHeadModel(cfg).to(device).eval()
    return model, _ByteTokenizer()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark LLM KV-cache and batch scaling.")
    parser.add_argument("--model", default="gpt2", help="HuggingFace model ID (ignored with --dry-run-tiny)")
    parser.add_argument("--device", default=None, choices=["cpu", "mps", "cuda"])
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--batch-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dry-run-tiny", action="store_true", help="Use an offline random tiny GPT-2 config")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON benchmark report")
    args = parser.parse_args(argv)

    device = select_device(args.device)
    if args.dry_run_tiny:
        model, tokenizer = build_tiny_model_and_tokenizer(device)
        model_label = "tiny-gpt2-offline"
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
        model_label = args.model

    prompt = "In distributed LLM inference systems, KV caching is important because"
    report = {
        "system": collect_system_info(device),
        "model": model_label,
        "kv_cache": benchmark_kv_cache(
            model, tokenizer, prompt, args.lengths, device, warmup=args.warmup, repeats=args.repeats
        ),
        "manual_prefill_decode": benchmark_manual_prefill_decode(
            model, tokenizer, prompt, max(args.lengths), device, warmup=args.warmup, repeats=args.repeats
        ),
        "batch_scaling": benchmark_batch(
            model, tokenizer, args.batches, args.batch_tokens, device, warmup=args.warmup, repeats=args.repeats
        ),
    }

    print(json.dumps(report, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
