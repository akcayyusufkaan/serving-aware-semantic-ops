"""Colocated pool against the stub vLLM: both servers stay awake, the proxy forwards at once.

Run from the repository root: PATH=$PWD/tests/stub_vllm:$PATH python3 tests/test_colocate.py
The stub answers 409 to a completion sent while asleep, so any sleep in colocate mode shows up as a failure.
"""
import os
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, ".")
from harness import metrics  # noqa: E402
from harness.config import run_matrix  # noqa: E402
from harness.proxy import SwitchingProxy  # noqa: E402
from harness.servers import ServerPool  # noqa: E402

cfg = {"models": {"a": {"hf_id": "x", "port": 8111, "gpu_memory_utilization": 0.45},
                  "b": {"hf_id": "y", "port": 8112, "gpu_memory_utilization": 0.45}},
       "vllm": {"colocate": True, "gpu_memory_utilization": 0.85, "max_model_len": 512}}
tmp = tempfile.mkdtemp()
pool = ServerPool(cfg, tmp)
assert "--enable-sleep-mode" not in pool._cmd("a") and "0.45" in pool._cmd("a")
assert "--kv-cache-memory-bytes" not in pool._cmd("a")
cfg["models"]["b"]["kv_cache_memory_bytes"] = 1184890880
assert pool._cmd("b")[pool._cmd("b").index("--kv-cache-memory-bytes") + 1] == "1184890880"
pool.start_all()
proxy = SwitchingProxy(pool, 8110)
proxy.start()
try:
    before = {n: metrics.snapshot(pool.url(n)) for n in cfg["models"]}
    pool.activate("a")
    pool.reset_cache()
    random.seed(0)
    models = [random.choice("ab") for _ in range(200)]
    with ThreadPoolExecutor(max_workers=32) as ex:
        codes = list(ex.map(lambda m: requests.post(proxy.url() + "/v1/chat/completions", json={
            "model": m, "messages": [{"role": "user", "content": "hi"}]}).status_code, models))
    after = {n: metrics.snapshot(pool.url(n)) for n in cfg["models"]}
    lat = {n: metrics.latency(before[n], after[n]) for n in cfg["models"]}
    print(f"{len(codes)} requests, {sum(c != 200 for c in codes)} failed, {pool.n_switches} switches;",
          "ttft count", {n: lat[n]["ttft"]["count"] for n in lat}, "mean", lat["a"]["ttft"]["mean_s"])
    assert all(c == 200 for c in codes) and pool.n_switches == 0 and pool.awake is None
    assert lat["a"]["ttft"]["count"] + lat["b"]["ttft"]["count"] == 200 and abs(lat["a"]["ttft"]["mean_s"] - 0.01) < 1e-9
    reps = run_matrix({"experiment": "t", "_hash": "h", "plans": {"p": [], "q": []},
                       "strategies": ["batched", "naive"], "repeats": {"batched": 3, "naive": 1}})
    assert [(r.plan, r.strategy, r.repeat) for r in reps][:4] == [("p", "batched", 0), ("p", "batched", 1),
                                                                  ("p", "batched", 2), ("p", "naive", 0)]
    assert len(reps) == 8
    print("OK")
finally:
    proxy.stop()
    pool.stop_all()
