from mini_llm_engine.benchmark import (
    benchmark_batch,
    benchmark_kv_cache,
    benchmark_manual_prefill_decode,
    build_tiny_model_and_tokenizer,
    collect_system_info,
    main,
    summarize_latencies,
)


def test_summarize_latencies_percentiles():
    stats = summarize_latencies([0.1, 0.2, 0.3, 0.4, 0.5], tokens=100)
    assert stats["runs"] == 5
    assert stats["p50_s"] <= stats["p95_s"] <= stats["p99_s"]
    assert stats["p50_s"] == 0.3
    assert stats["p50_tok_per_s"] > 0


def test_offline_benchmark_suite_invariants(tmp_path):
    model, tok = build_tiny_model_and_tokenizer("cpu")
    info = collect_system_info("cpu")
    assert info["device"] == "cpu"

    kv_rows = benchmark_kv_cache(
        model, tok, "bench prompt", lengths=[4, 8], device="cpu", warmup=1, repeats=2
    )
    assert len(kv_rows) == 2
    for row in kv_rows:
        assert row["no_cache"]["p50_s"] <= row["no_cache"]["p95_s"]
        assert row["with_cache"]["p50_s"] <= row["with_cache"]["p95_s"]

    pd_stats = benchmark_manual_prefill_decode(
        model, tok, "bench prompt", max_new_tokens=8, device="cpu", warmup=1, repeats=2
    )
    assert pd_stats["ttft_p50_ms"] >= 0
    assert pd_stats["tpot_p50_ms"] >= 0

    batch_rows = benchmark_batch(
        model, tok, batch_sizes=[1, 2], max_new_tokens=8, device="cpu", warmup=1, repeats=2
    )
    assert [r["batch_size"] for r in batch_rows] == [1, 2]

    out_json = tmp_path / "bench.json"
    rc = main(["--dry-run-tiny", "--device", "cpu", "--lengths", "4", "--batches", "1", "2", "--batch-tokens", "4", "--repeats", "2", "--json-out", str(out_json)])
    assert rc == 0
    assert out_json.exists()
