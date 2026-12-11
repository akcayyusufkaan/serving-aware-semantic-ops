"""Counters and latency histograms from vLLM's /metrics endpoint.

Everything is cumulative, so per-run values are the difference between two snapshots.
Latency histograms give, per run and model, the summed seconds and the number of requests; their
ratio is the mean per request. TTFT is queue time plus prefill time; TPOT is the decode time per
output token after the first. Metric names follow vLLM's production metrics docs; a name the
server does not expose stays at 0.
"""
import requests

COUNTERS = ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
            "vllm:prompt_tokens", "vllm:generation_tokens")
HISTOGRAMS = {
    "ttft": "vllm:time_to_first_token_seconds",
    "tpot": "vllm:request_time_per_output_token_seconds",
    "queue": "vllm:request_queue_time_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "decode": "vllm:request_decode_time_seconds",
    "inference": "vllm:request_inference_time_seconds",
    "e2e": "vllm:e2e_request_latency_seconds",
}
PREFIX_CACHE = COUNTERS[:2]


def snapshot(url):
    text = requests.get(url + "/metrics", timeout=10).text
    keys = list(COUNTERS) + [h + s for h in HISTOGRAMS.values() for s in ("_sum", "_count")]
    out = {k: 0.0 for k in keys}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{")[0].split(" ")[0]
        if name.endswith("_total"):   # Prometheus may expose counters with a _total suffix
            name = name[: -len("_total")]
        if name in out:
            out[name] += float(line.rsplit(" ", 1)[1])
    return out


def delta(before, after, keys=PREFIX_CACHE):
    return {k: after[k] - before[k] for k in keys}


def latency(before, after):
    """{ttft: {sum_s, count, mean_s}, ...} for one server between two snapshots."""
    out = {}
    for short, h in HISTOGRAMS.items():
        s = after[h + "_sum"] - before[h + "_sum"]
        n = after[h + "_count"] - before[h + "_count"]
        out[short] = {"sum_s": s, "count": n, "mean_s": s / n if n else None}
    out["prompt_tokens"] = after["vllm:prompt_tokens"] - before["vllm:prompt_tokens"]
    out["generation_tokens"] = after["vllm:generation_tokens"] - before["vllm:generation_tokens"]
    return out
