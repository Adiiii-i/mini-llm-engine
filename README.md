# mini-llm-engine

Autoregressive KV-cache inference loop, prefill/decode timing breakdown, and batched throughput benchmarking for causal language models.

## Components

- **`mini_llm_engine/generator.py`**:
  - `manual_generate_with_kv`: explicit two-phase prefill (full prompt -> initial `past_key_values`, measures TTFT) and single-token decode loop (incremental token + attention mask + KV cache, measures decode latency), supporting greedy and temperature/top-k sampling.
  - `generate_batch_with_kv`: left-padded batched greedy decoding with `attention_mask` alignment.
- **`mini_llm_engine/benchmark.py`**:
  - Reproducible CLI measuring P50/P95/P99 latency, throughput (`tok/s`), and peak memory (`cuda.max_memory_allocated`, `mps.current_allocated_memory`, or CPU `tracemalloc`) across sequence lengths and batch sizes with configurable warmup and repeat counts.
- **`engine/engine.ipynb`**:
  - Original Google Colab notebook with preserved **NVIDIA Tesla T4 (15,360 MiB VRAM)** outputs and plots (`plots/`).

## Correctness Guarantees & Known Limitations

- **Verified invariants** (tested offline in `tests/test_generator.py` against a tiny `GPT2LMHeadModel`):
  - Single-prompt `manual_generate_with_kv` produces identical token IDs and logits (`atol=1e-5`) to full-sequence recomputation (`use_cache=False`) and `model.generate(use_cache=True, do_sample=False)`.
  - KV-cache sequence length grows strictly by 1 per decode step (`prompt_len + step`).
  - Left-padded batched greedy decoding matches single-prompt continuations.
- **Known limitations**:
  - Single-node PyTorch execution only; does **not** implement PagedAttention, continuous batching, speculative decoding, or tensor parallelism.
  - Uses HuggingFace's dense KV-cache representation (`DynamicCache` / `past_key_values`), so memory scales linearly with `batch_size * max_seq_len`.

## Preserved Tesla T4 GPU Notebook Results (`gpt2`, FP32, single run)

Recorded in [`engine/engine.ipynb`](engine/engine.ipynb) on an NVIDIA Tesla T4 (`15,360 MiB` VRAM):

### KV Cache vs. Full Recomputation (`max_new_tokens` sweep, 1 warmup of 16 tokens)

| Generated Tokens | No KV Cache | With KV Cache | Speedup |
| --- | --- | --- | --- |
| 32 | 0.312s | 0.299s | 1.04x |
| 64 | 0.627s | 0.631s | 0.99x |
| 128 | 1.232s | 1.459s | 0.84x |
| 256 | 3.331s | 2.452s | 1.36x |
| 512 | 9.441s | 4.987s | 1.89x |

*(Note: At short lengths `<=128` on small models like `gpt2`, Python/cache overhead rivals recomputation in a single unrepeated run; `mini_llm_engine/benchmark.py` adds multi-run P50/P95/P99 reporting to separate variance from scaling.)*

![GPT-2 Inference Latency: KV Cache vs No KV Cache](plots/kv_cache_benchmark.png)

### Batched Inference: Throughput vs. Peak VRAM (`gpt2`, `max_new_tokens=128`)

| Batch Size | Latency | Throughput | Peak VRAM |
| --- | --- | --- | --- |
| 1 | 1.23s | 104.0 tok/s | 518.8 MB |
| 2 | 1.44s | 178.1 tok/s | 529.6 MB |
| 4 | 1.80s | 284.6 tok/s | 557.7 MB |
| 8 | 1.54s | 666.7 tok/s | 598.3 MB |
| 16 | 1.29s | 1592.7 tok/s | 687.1 MB |

![GPT-2 Batched Inference: Throughput vs Peak VRAM](plots/batch_benchmark.png)

## Local Setup & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run tests and linter (zero model-weight downloads required):

```bash
ruff check mini_llm_engine tests
pytest -v
```

Run an offline sanity benchmark (in-memory tiny GPT-2 config):

```bash
python -m mini_llm_engine.benchmark --dry-run-tiny --device cpu --lengths 32 64 128 --batches 1 2 4 --repeats 5
```

Reproduce full `gpt2` benchmarks on CUDA / MPS / CPU:

```bash
python -m mini_llm_engine.benchmark --model gpt2 --lengths 32 64 128 256 512 --batches 1 2 4 8 16 --batch-tokens 128 --warmup 2 --repeats 5 --json-out benchmark_results.json
```

## License

MIT License — see [LICENSE](LICENSE).
