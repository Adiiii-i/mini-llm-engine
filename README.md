# mini-llm-engine

Hands-on LLM inference benchmarking with GPT-2 on an NVIDIA Tesla T4 (15,360 MiB VRAM), measuring KV-cache latency scaling, manual prefill/decode execution, and batched throughput vs. peak memory usage.

## What's Inside

All experiments live in [`engine/engine.ipynb`](engine/engine.ipynb) with outputs preserved:

1. **Model & Tokenization Baseline**  
   Loads `gpt2` in `eval()` mode on CUDA (`498.6 MB` VRAM allocated with inputs) and verifies token IDs and subword splits on the test prompt.

2. **KV Cache vs. Full Recomputation (`bench_kv_cache`)**  
   Compares `model.generate(..., use_cache=False)` against `use_cache=True` using greedy decoding (`do_sample=False`) and CUDA event synchronization.  
   - At `max_new_tokens=128`: `2.187s` (`58.5 tok/s`) without cache vs. `1.589s` (`80.5 tok/s`) with cache (`1.38x` speedup).
   - Sweeping sequence lengths from `32` to `512` tokens (after warmup):

   | Generated Tokens | No KV Cache | With KV Cache | Speedup |
   | --- | --- | --- | --- |
   | 32 | 0.312s | 0.299s | 1.04x |
   | 64 | 0.627s | 0.631s | 0.99x |
   | 128 | 1.232s | 1.459s | 0.84x |
   | 256 | 3.331s | 2.452s | 1.36x |
   | 512 | 9.441s | 4.987s | 1.89x |

   At short generation lengths (`<=128`), caching overhead roughly balances recomputation on GPT-2. Beyond `256` tokens, avoiding quadratic recomputation pulls ahead cleanly (`1.89x` faster at `512` tokens).

   ![GPT-2 Inference Latency: KV Cache vs No KV Cache](plots/kv_cache_benchmark.png)

3. **Manual Prefill + Decode Loop (`manual_generate_with_kv`)**  
   Replaces `model.generate()` with an explicit autoregressive loop:
   - **Prefill (`step == 0`)**: processes the full prompt once and stores `out.past_key_values`.
   - **Decode (`step > 0`)**: passes only the single last token alongside `past_key_values`, selects the next token via greedy `argmax`, and stops on `eos_token_id`.

4. **Batched Inference: Throughput vs. Peak VRAM (`bench_batch`)**  
   Benchmarks `batch_size` across `[1, 2, 4, 8, 16]` for `max_new_tokens=128` using left-padding (`tokenizer.padding_side = "left"`) and `use_cache=True`:

   | Batch Size | Latency | Throughput | Peak VRAM |
   | --- | --- | --- | --- |
   | 1 | 1.23s | 104.0 tok/s | 518.8 MB |
   | 2 | 1.44s | 178.1 tok/s | 529.6 MB |
   | 4 | 1.80s | 284.6 tok/s | 557.7 MB |
   | 8 | 1.54s | 666.7 tok/s | 598.3 MB |
   | 16 | 1.29s | 1592.7 tok/s | 687.1 MB |

   Single-request autoregressive decoding is memory-bandwidth bound on the T4, so wall-clock latency stays nearly flat (`1.23s` to `1.80s`) while throughput scales **~15.3x** (`104.0` to `1592.7 tok/s`) for only `+168.3 MB` of additional peak VRAM.

   ![GPT-2 Batched Inference: Throughput vs Peak VRAM](plots/batch_benchmark.png)

## Repository Structure

```text
mini-llm-engine/
├── engine/
│   └── engine.ipynb        # Colab notebook with saved cell outputs and plots
├── plots/
│   ├── kv_cache_benchmark.png
│   └── batch_benchmark.png
├── requirements.txt
└── README.md
```

## Setup

Run directly in Google Colab on a T4 GPU, or install dependencies locally in a CUDA environment:

```bash
pip install -r requirements.txt
```

Then open [`engine/engine.ipynb`](engine/engine.ipynb) and run the cells sequentially.
