# mini-llm-engine

Autoregressive KV-cache inference loop and benchmarking CLI for causal language models, alongside the original Google Colab Tesla T4 notebook (`engine/engine.ipynb`).

`mini_llm_engine/generator.py` implements an explicit two-phase prefill + decode loop (`manual_generate_with_kv`) that measures TTFT separately from per-token decode latency, plus left-padded batched decoding (`generate_batch_with_kv`). `mini_llm_engine/benchmark.py` runs warmup + repeated iterations and reports P50/P95/P99 latency, throughput (`tok/s`), and peak memory.

### Scope

- Single-node PyTorch execution on dense HuggingFace KV caches (`DynamicCache` / `past_key_values`). Does not implement PagedAttention, continuous batching, or tensor parallelism.
- `tests/test_generator.py` verifies exact logits/token equivalence (`atol=1e-5`) against full recomputation (`use_cache=False`) and `model.generate(do_sample=False)`, KV-cache sequence-length growth (`prompt_len + step`), EOS stopping, top-k sampling, and left-padded batch equivalence on an offline tiny GPT-2 config.

### Tesla T4 Notebook Measurements (`gpt2`, FP32, single run)

Recorded in [`engine/engine.ipynb`](engine/engine.ipynb) on a Tesla T4 (`15,360 MiB` VRAM):

| Generated Tokens | No KV Cache | With KV Cache | Speedup |
| --- | --- | --- | --- |
| 32 | 0.312s | 0.299s | 1.04x |
| 64 | 0.627s | 0.631s | 0.99x |
| 128 | 1.232s | 1.459s | 0.84x |
| 256 | 3.331s | 2.452s | 1.36x |
| 512 | 9.441s | 4.987s | 1.89x |

*(At `<=128` tokens on `gpt2`, cache bookkeeping rivals recomputation in an unrepeated single run; use `mini_llm_engine.benchmark --repeats 5` for P50/P95/P99 distributions.)*

Batched inference (`gpt2`, `max_new_tokens=128`, left-padded):

| Batch Size | Latency | Throughput | Peak VRAM |
| --- | --- | --- | --- |
| 1 | 1.23s | 104.0 tok/s | 518.8 MB |
| 2 | 1.44s | 178.1 tok/s | 529.6 MB |
| 4 | 1.80s | 284.6 tok/s | 557.7 MB |
| 8 | 1.54s | 666.7 tok/s | 598.3 MB |
| 16 | 1.29s | 1592.7 tok/s | 687.1 MB |

### Run Tests & Benchmarks

```bash
pip install -e ".[dev]"
ruff check mini_llm_engine tests
pytest -v

# Offline sanity benchmark (no model weights downloaded)
python -m mini_llm_engine.benchmark --dry-run-tiny --device cpu --lengths 32 64 128 --batches 1 2 4 --repeats 5

# Full gpt2 benchmark on CUDA / MPS / CPU
python -m mini_llm_engine.benchmark --model gpt2 --lengths 32 64 128 256 512 --batches 1 2 4 8 16 --batch-tokens 128 --warmup 2 --repeats 5
```
