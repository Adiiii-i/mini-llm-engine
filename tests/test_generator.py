import pytest
import torch

from mini_llm_engine.benchmark import build_tiny_model_and_tokenizer
from mini_llm_engine.generator import (
    GenerationConfig,
    _cache_kwarg_name,
    generate_batch_with_kv,
    manual_generate_with_kv,
)


def _naive_greedy_no_cache(model, tokenizer, prompt: str, max_new_tokens: int) -> list[int]:
    encoded = tokenizer(prompt, return_tensors="pt")
    ids = encoded["input_ids"]
    mask = encoded["attention_mask"]
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
            if int(nxt.item()) == tokenizer.eos_token_id:
                break
    return ids[0].tolist()


def test_manual_kv_matches_full_recompute_and_hf_generate():
    model, tok = build_tiny_model_and_tokenizer("cpu")
    prompt = "KV cache equivalence check"
    cfg = GenerationConfig(max_new_tokens=16, do_sample=False, stop_on_eos=False)

    manual_res = manual_generate_with_kv(model, tok, prompt, config=cfg, device="cpu")

    # Compare against uncached naive recomputation
    encoded = tok(prompt, return_tensors="pt")
    ids = encoded["input_ids"]
    mask = encoded["attention_mask"]
    with torch.no_grad():
        for _ in range(16):
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
    naive_ids = ids[0].tolist()

    # Compare against HuggingFace model.generate
    with torch.no_grad():
        hf_out = model.generate(
            **encoded,
            max_new_tokens=16,
            min_new_tokens=16,
            use_cache=True,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )

    assert manual_res.token_ids == naive_ids
    assert manual_res.token_ids == hf_out[0].tolist()
    assert manual_res.generated_tokens == 16
    assert manual_res.ttft_s >= 0.0
    assert manual_res.total_s >= manual_res.ttft_s


def test_kv_cache_logits_and_seq_len_invariant():
    model, tok = build_tiny_model_and_tokenizer("cpu")
    encoded = tok("Cache invariant", return_tensors="pt")
    ids = encoded["input_ids"]
    mask = encoded["attention_mask"]
    prompt_len = ids.shape[1]

    cache_kw = _cache_kwarg_name(model)
    with torch.no_grad():
        prefill = model(input_ids=ids, attention_mask=mask, use_cache=True)
        past = prefill.past_key_values
        assert past.get_seq_length() == prompt_len

        nxt = torch.argmax(prefill.logits[:, -1, :], dim=-1, keepdim=True)
        mask_step1 = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        cached_step1 = model(
            input_ids=nxt, attention_mask=mask_step1, **{cache_kw: past}, use_cache=True
        )
        full_step1 = model(
            input_ids=torch.cat([ids, nxt], dim=1), attention_mask=mask_step1, use_cache=False
        )

    assert cached_step1.past_key_values.get_seq_length() == prompt_len + 1
    assert torch.allclose(cached_step1.logits[:, -1, :], full_step1.logits[:, -1, :], atol=1e-5)


def test_edge_cases_and_validation():
    model, tok = build_tiny_model_and_tokenizer("cpu")

    res_zero = manual_generate_with_kv(
        model, tok, "hello", config=GenerationConfig(max_new_tokens=0), device="cpu"
    )
    assert res_zero.generated_tokens == 0
    assert res_zero.text == "hello"

    with pytest.raises(ValueError):
        manual_generate_with_kv(model, tok, "", device="cpu")

    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=-1).validate()

    with pytest.raises(ValueError):
        GenerationConfig(temperature=0.0).validate()


def test_top_k_sampling_and_eos_early_stop(monkeypatch):
    model, tok = build_tiny_model_and_tokenizer("cpu")
    torch.manual_seed(0)
    sampled = manual_generate_with_kv(
        model,
        tok,
        "Sampling check",
        config=GenerationConfig(max_new_tokens=6, do_sample=True, temperature=0.8, top_k=5, stop_on_eos=False),
        device="cpu",
    )
    assert sampled.generated_tokens == 6

    # Force argmax to emit eos_token_id (0) on step 1 -> must stop immediately at 1 token
    class _EosOnFirstStep(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def parameters(self, recurse=True):
            return self.base.parameters(recurse=recurse)

        def forward(self, input_ids, attention_mask=None, use_cache=True, **kwargs):
            out = self.base(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache, **kwargs)
            out.logits[:, -1, :] = -100.0
            out.logits[:, -1, tok.eos_token_id] = 100.0
            return out

    eos_res = manual_generate_with_kv(
        _EosOnFirstStep(model),
        tok,
        "Stop early",
        config=GenerationConfig(max_new_tokens=10, do_sample=False, stop_on_eos=True),
        device="cpu",
    )
    assert eos_res.generated_tokens == 1
    assert eos_res.token_ids[-1] == tok.eos_token_id


def test_batched_left_padding_matches_single_prompt():
    model, tok = build_tiny_model_and_tokenizer("cpu")
    prompts = ["short", "a somewhat longer prompt for padding check"]

    batched = generate_batch_with_kv(model, tok, prompts, max_new_tokens=8, device="cpu")
    assert len(batched) == 2

    # With left padding, unpadded tail tokens of each batch row must match single greedy decode
    for prompt, batch_row in zip(prompts, batched):
        single = _naive_greedy_no_cache(model, tok, prompt, max_new_tokens=8)
        # Strip leading pad tokens (id 0) from batch_row
        stripped = [tid for tid in batch_row if tid != tok.pad_token_id]
        # Note: EOS=0 could stop early; verify generated suffix before any EOS matches
        assert stripped[: len(single)] == single[: len(stripped)]
