"""Spec for the CPU parts of bench/serve_bench.py (the load test itself needs a server)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from serve_bench import percentile, summarize_level  # noqa: E402


def test_percentile_nearest_rank():
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(data, 50) == 5
    assert percentile(data, 95) == 10
    assert percentile([], 50) is None


def test_summary_excludes_errors_and_computes_rates():
    ok = {"error": None, "latency": 2.0, "ttft": 0.5, "tokens": 101, "text": "x"}
    bad = {"error": "boom", "latency": 0.1, "ttft": None, "tokens": 0, "text": ""}
    s = summarize_level([ok, ok, bad], wall=4.0)
    assert s["n"] == 3 and s["errors"] == 1
    assert s["requests_per_s"] == 0.5               # 2 successful / 4 s
    assert s["output_tokens_per_s"] == 50.5         # 202 tokens / 4 s
    assert s["ttft_ms"]["p50"] == 500.0
    assert s["tpot_ms"]["p50"] == 15.0              # (2.0 - 0.5) / 100 tokens
