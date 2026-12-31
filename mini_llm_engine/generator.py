from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any

import torch


def _cache_kwarg_name(model: Any) -> str:
    try:
        params = inspect.signature(model.forward).parameters
        if "cache" in params:
            return "cache"
    except (TypeError, ValueError):
        pass
    return "past_key_values"


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for autoregressive decoding."""

    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 0
    stop_on_eos: bool = True

    def validate(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")


@dataclass
class GenerationResult:
    """Output and timing breakdown from a single generation run."""

    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    decode_s: float
    total_s: float

    @property
    def tok_per_s(self) -> float:
        if self.total_s <= 0 or self.generated_tokens == 0:
            return 0.0
        return self.generated_tokens / self.total_s


def select_device(preferred: str | None = None) -> str:
    """Select CUDA, MPS, or CPU based on availability or explicit preference."""
    if preferred:
        if preferred == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if preferred == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
        return preferred

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize_device(device: str) -> None:
    """Synchronize asynchronous device execution for accurate wall-clock timing."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _select_next_token(logits: torch.Tensor, config: GenerationConfig) -> torch.Tensor:
    if not config.do_sample:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits / config.temperature
    if config.top_k > 0:
        k = min(config.top_k, scaled.size(-1))
        top_vals, _ = torch.topk(scaled, k, dim=-1)
        cutoff = top_vals[:, -1].unsqueeze(-1)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def manual_generate_with_kv(
    model: Any,
    tokenizer: Any,
    prompt: str,
    config: GenerationConfig | None = None,
    device: str | None = None,
) -> GenerationResult:
    """Run an explicit two-phase prefill + KV-cached decode loop.

    Phase 1 (prefill) evaluates the entire prompt once and captures
    ``past_key_values``. Phase 2 (decode) feeds one token at a time together
    with the accumulated cache and extended attention mask.
    """
    if not prompt:
        raise ValueError("prompt must be non-empty")

    cfg = config or GenerationConfig()
    cfg.validate()

    target_device = device or str(next(model.parameters()).device)
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(target_device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(target_device)

    prompt_len = int(input_ids.shape[1])
    if cfg.max_new_tokens == 0:
        return GenerationResult(
            text=tokenizer.decode(input_ids[0], skip_special_tokens=True),
            token_ids=input_ids[0].tolist(),
            prompt_tokens=prompt_len,
            generated_tokens=0,
            ttft_s=0.0,
            decode_s=0.0,
            total_s=0.0,
        )

    generated = input_ids.clone()
    past_kv = None
    eos_id = getattr(tokenizer, "eos_token_id", None)

    synchronize_device(target_device)
    t0 = time.perf_counter()
    ttft_s = 0.0

    with torch.no_grad():
        next_token: torch.Tensor | None = None
        cache_kwarg = _cache_kwarg_name(model)
        for step in range(cfg.max_new_tokens):
            if step == 0:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
            else:
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            dtype=attention_mask.dtype,
                            device=target_device,
                        ),
                    ],
                    dim=1,
                )
                out = model(
                    input_ids=next_token,
                    attention_mask=attention_mask,
                    **{cache_kwarg: past_kv},
                    use_cache=True,
                )

            past_kv = out.past_key_values
            next_token = _select_next_token(out.logits[:, -1, :], cfg)
            generated = torch.cat([generated, next_token], dim=1)

            if step == 0:
                synchronize_device(target_device)
                ttft_s = time.perf_counter() - t0

            if cfg.stop_on_eos and eos_id is not None and int(next_token.item()) == eos_id:
                break

    synchronize_device(target_device)
    total_s = time.perf_counter() - t0
    decode_s = max(0.0, total_s - ttft_s)
    gen_tokens = int(generated.shape[1]) - prompt_len

    return GenerationResult(
        text=tokenizer.decode(generated[0], skip_special_tokens=True),
        token_ids=generated[0].tolist(),
        prompt_tokens=prompt_len,
        generated_tokens=gen_tokens,
        ttft_s=ttft_s,
        decode_s=decode_s,
        total_s=total_s,
    )


def generate_batch_with_kv(
    model: Any,
    tokenizer: Any,
    prompts: list[str] | tuple[str, ...],
    max_new_tokens: int = 64,
    device: str | None = None,
) -> list[list[int]]:
    """Run left-padded greedy batched decoding with KV caching."""
    if not prompts:
        raise ValueError("prompts must not be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    try:
        target_device = device or str(next(model.parameters()).device)
        batch_inputs = tokenizer(list(prompts), return_tensors="pt", padding=True).to(
            target_device
        )
        with torch.no_grad():
            outputs = model.generate(
                **batch_inputs,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        return [row.tolist() for row in outputs]
    finally:
        tokenizer.padding_side = prev_side
