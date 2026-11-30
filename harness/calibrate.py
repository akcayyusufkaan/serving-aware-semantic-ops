"""Serving-aware token prices: what an input and an output token cost on our GPU.

Abacus prices a plan as input_tokens * usd_per_input_token + output_tokens * usd_per_output_token.
With API prices these are list prices. Self-hosted, the bill is GPU time, so a token costs the GPU
price per second times the GPU time the token takes. That time depends on how the model is served
(KV-cache size, requests in flight), so it is measured on the setup that runs the experiment.

For each model, awake alone on the GPU and with as many requests in flight as Palimpzest sends
(optimizer.max_workers), one extraction prompt per sampled train chunk is sent twice:
1. prefill pass, max_tokens 1: the time is (almost) all prompt processing;
2. full pass, max_tokens as in the experiment.
    usd_per_input_token  = usd_per_s * t_prefill / prompt_tokens
    usd_per_output_token = usd_per_s * (t_full - t_prefill) / completion_tokens
The prefix cache is reset before each pass, so both passes process the prompts from scratch.
Splitting t_full this way assumes prefill and decode time add up, which is an approximation when
vLLM batches them together. Model switches are not priced: Abacus's cost model has no term for them.
Only train chunks are used, so the prices carry no information about the test set.
"""
import time
from concurrent.futures import ThreadPoolExecutor

from . import cuad, plans

PROMPT = (
    "You are reviewing an excerpt of a legal contract. For each category below, quote verbatim every "
    "span of the excerpt that belongs to it. Use an empty list when there is none. Do not summarize "
    "or paraphrase.\n\nCategories:\n"
    + "\n".join(f"- {name}: {desc}" for name, desc in cuad.CATEGORIES)
    + "\n\nAnswer with one JSON object whose keys are exactly the category names above and whose "
    "values are lists of strings. Output nothing else.\n\nExcerpt:\n"
)


def sample(records, n):
    """n records spread evenly over the file, so they come from many contracts."""
    if n >= len(records):
        return list(records)
    step = len(records) / n
    return [records[int(i * step)] for i in range(n)]


def _pass(pool, name, prompts, max_tokens, workers):
    pool.reset_cache()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda p: plans.chat(pool.url(name), name, p, max_tokens), prompts))
    return time.perf_counter() - t0, sum(r[1] for r in res), sum(r[2] for r in res)


def measure(pool, models, records, ccfg, max_tokens, workers):
    """Returns {model: {usd_per_input_token, usd_per_output_token, measured: {...}}}."""
    usd_per_s = ccfg["gpu_usd_per_hour"] / 3600
    prompts = [PROMPT + r["text"] for r in sample(records, ccfg.get("n_chunks", 40))]
    prices = {}
    for name in models:
        pool.activate(name)
        plans.chat(pool.url(name), name, "Hello", 8)   # first request after a wake-up is not timed
        t_pre, p_pre, _ = _pass(pool, name, prompts, 1, workers)
        t_full, p_full, c_full = _pass(pool, name, prompts, max_tokens, workers)
        if t_full <= t_pre or not p_pre or not c_full:
            raise RuntimeError(f"calibration of {name} failed: prefill {t_pre:.1f} s, full {t_full:.1f} s, "
                               f"{p_pre} prompt and {c_full} completion tokens")
        prices[name] = {
            "usd_per_input_token": usd_per_s * t_pre / p_pre,
            "usd_per_output_token": usd_per_s * (t_full - t_pre) / c_full,
            "measured": {"n_chunks": len(prompts), "workers": workers, "max_tokens": max_tokens,
                         "prefill_s": t_pre, "full_s": t_full, "prompt_tokens": p_full,
                         "completion_tokens": c_full, "gpu_usd_per_hour": ccfg["gpu_usd_per_hour"]},
        }
        print(f"calibration {name}: prefill {t_pre:.1f} s, full {t_full:.1f} s, "
              f"{prices[name]['usd_per_input_token'] * 1e6:.3f} / "
              f"{prices[name]['usd_per_output_token'] * 1e6:.3f} USD per 1M input / output tokens", flush=True)
    return prices
