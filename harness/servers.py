"""Manages one vLLM server per model.

Default (one L4): exactly one server is awake. Sleeping servers use level 1 sleep: weights are
offloaded to CPU memory and the KV cache is dropped.

`vllm.colocate: true`: every server stays awake, as behind an API, and there are no model switches.
Each model then needs its own `gpu_memory_utilization` (a share of one large GPU) or its own `gpu`
(an index into the VM's GPUs); per-model values override the `vllm` section.

`kv_cache_memory_bytes` (per model or in `vllm`) fixes the KV cache size in bytes; vLLM then
ignores gpu_memory_utilization for that server. Used to give a large GPU the KV cache of a small one.
"""
import os
import subprocess
import time

import requests


class ServerPool:
    def __init__(self, cfg, log_dir):
        self.cfg = cfg
        self.log_dir = log_dir
        self.procs = {}
        self.colocate = bool(cfg["vllm"].get("colocate"))
        self.awake = None
        self.n_switches = 0
        self.switch_time_s = 0.0
        self.switch_log = []   # (wall-clock start, duration) of each switch

    def url(self, name):
        return f'http://127.0.0.1:{self.cfg["models"][name]["port"]}'

    def _cmd(self, name):
        m = self.cfg["models"][name]
        v = self.cfg["vllm"]
        cmd = [
            "vllm", "serve", m["hf_id"],
            "--port", str(m["port"]),
            "--served-model-name", name,
            "--enable-prompt-tokens-details",  # adds cached_tokens to the usage block
            "--gpu-memory-utilization", str(m.get("gpu_memory_utilization", v["gpu_memory_utilization"])),
            "--max-model-len", str(v["max_model_len"]),
        ]
        kv_bytes = m.get("kv_cache_memory_bytes", v.get("kv_cache_memory_bytes"))
        if kv_bytes:
            cmd += ["--kv-cache-memory-bytes", str(int(kv_bytes))]
        if not self.colocate:
            cmd.append("--enable-sleep-mode")
        if v.get("enforce_eager"):
            cmd.append("--enforce-eager")
        if v.get("kv_cache_dtype"):
            cmd += ["--kv-cache-dtype", v["kv_cache_dtype"]]
        return cmd

    def _post(self, name, path, timeout=600):
        r = requests.post(self.url(name) + path, timeout=timeout)
        r.raise_for_status()

    def _wait_healthy(self, name, timeout=1800):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.procs[name].poll() is not None:
                raise RuntimeError(f"server {name} exited, see {self.log_dir}/vllm_{name}.log")
            try:
                if requests.get(self.url(name) + "/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError(f"server {name} not healthy after {timeout} s")

    def start_all(self):
        # vLLM checks free GPU memory at startup, so servers start one after another. Without
        # colocate, each is put to sleep before the next one starts and the last one stays awake.
        base = {**os.environ, "VLLM_SERVER_DEV_MODE": "1"}
        base.update({k: str(v) for k, v in self.cfg["vllm"].get("env", {}).items()})
        names = list(self.cfg["models"])
        for i, name in enumerate(names):
            env = dict(base)
            if "gpu" in self.cfg["models"][name]:
                env["CUDA_VISIBLE_DEVICES"] = str(self.cfg["models"][name]["gpu"])
            log = open(os.path.join(self.log_dir, f"vllm_{name}.log"), "a")
            self.procs[name] = subprocess.Popen(self._cmd(name), env=env, stdout=log, stderr=subprocess.STDOUT)
            self._wait_healthy(name)
            if not self.colocate and i < len(names) - 1:
                self._post(name, "/sleep?level=1")
        self.awake = None if self.colocate else names[-1]

    def activate(self, name):
        """Wake `name`, putting the currently awake server to sleep first. Timed as a model switch."""
        if self.colocate or self.awake == name:
            return
        started, t0 = time.time(), time.perf_counter()
        if self.awake is not None:
            self._post(self.awake, "/sleep?level=1")
        self._post(name, "/wake_up")
        took = time.perf_counter() - t0
        self.switch_time_s += took
        self.switch_log.append((started, took))
        self.n_switches += 1
        self.awake = name

    def reset_cache(self):
        # Only awake servers hold a KV cache.
        for name in (self.cfg["models"] if self.colocate else [self.awake]):
            self._post(name, "/reset_prefix_cache")

    def reset_counters(self):
        self.n_switches = 0
        self.switch_time_s = 0.0
        self.switch_log = []

    def stop_all(self):
        for p in self.procs.values():
            p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
