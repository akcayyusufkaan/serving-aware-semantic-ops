"""Tables and figures from all result files: python3 scripts/analyze.py [--results results] [--out results/analysis]

Every number in the final report comes from here. Costs:
- GPU cost: run time x the VM price (configs/cuad_pz_gpu.yaml, calibration.gpu_usd_per_hour).
  For Abacus runs, the execution phase only (time_s.execution), unless stated otherwise.
- API cost of a control run: its tokens at the list prices in configs/cuad_pz.yaml, every prompt
  token at the input price (no cache discount, as for these two models on Together AI).
- API cost of an Abacus run: Palimpzest's own estimate at the prices it was given (api_cost_usd).
  For cuad-25-pz-gpu these are the measured GPU prices, not list prices.
Control runs of cuad-25 and cuad-25-repeats have the same settings and are pooled.
Control plans use the harness's own prompts (two operators of about 20 categories), Abacus plans
Palimpzest's (one operator for all 41), so F1 across the two groups is not a like-for-like comparison.
cuad-25-pz (the first Abacus run, 358 timeouts) is left out.
"""
import argparse
import csv
import glob
import itertools
import json
import os
import re
import statistics

import yaml

CONTROL = {"cuad-25": "bf16", "cuad-25-repeats": "bf16", "cuad-25-fp8": "fp8"}
ABACUS = {"cuad-25-pz-full": "API prices", "cuad-25-pz-gpu": "GPU prices", "cuad-25-pz-pilot": "API prices, 20 chunks"}


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def kendall_tau(a, b):
    """Tau-a between two score lists over the same items."""
    pairs = list(itertools.combinations(range(len(a)), 2))
    s = sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in pairs) - sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i, j in pairs)
    return s / len(pairs)


def plan_label(plan_text):
    """Short name for a Palimpzest plan, e.g. 'MoA llama+qwen -> qwen' or 'single llama'."""
    t = plan_text[0] if isinstance(plan_text, list) else plan_text
    m = re.search(r"Proposer Models: \[([^\]]*)\]", t)
    if m:
        props = "+".join(p.strip().split("/")[-1] for p in m.group(1).split(","))
        agg = re.search(r"Aggregator Model: (\S+)", t).group(1).split("/")[-1]
        return f"MoA {props} -> {agg}"
    m = re.search(r"Model: (\S+)", t)
    return f"single {m.group(1).split('/')[-1]}" if m else "?"


def pareto(points):
    """Indices of points not dominated in (lower cost, higher f1)."""
    keep = []
    for i, (c, f) in enumerate(points):
        if not any((c2 <= c and f2 >= f) and (c2 < c or f2 > f) for c2, f2 in points):
            keep.append(i)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gpu_per_s = yaml.safe_load(open(os.path.join(root, "configs/cuad_pz_gpu.yaml")))["palimpzest"]["calibration"]["gpu_usd_per_hour"] / 3600
    list_prices = yaml.safe_load(open(os.path.join(root, "configs/cuad_pz.yaml")))["palimpzest"]["prices"]
    md = [f"# Results summary\n\nGPU price {gpu_per_s * 3600:.4f} USD/h; list prices per 1M tokens: "
          + ", ".join(f"{m} {p['usd_per_input_token'] * 1e6:.2f}" for m, p in list_prices.items()) + "\n"]

    # Control experiment
    groups = {}
    for exp, variant in CONTROL.items():
        for r in load(os.path.join(args.results, exp, "runs.jsonl")):
            api = sum(u["prompt_tokens"] * list_prices[m]["usd_per_input_token"]
                      + u["completion_tokens"] * list_prices[m]["usd_per_output_token"] for m, u in r["usage"].items())
            pc = r["prefix_cache"]
            hits = sum(v["vllm:prefix_cache_hits"] for v in pc.values())
            queries = sum(v["vllm:prefix_cache_queries"] for v in pc.values())
            groups.setdefault((variant, r["plan"], r["strategy"]), []).append({
                "time": r["wall_time_s"], "gpu": r["wall_time_s"] * gpu_per_s, "api": api, "f1": r["quality"]["f1"],
                "switches": r["n_model_switches"], "switch_s": r["switch_time_s"],
                "hit": hits / queries if queries else 0.0})
    rows = []
    for (variant, plan, strategy), runs in sorted(groups.items()):
        t, t_sd = mean_sd([x["time"] for x in runs])
        rows.append({"kv_cache": variant, "plan": plan, "strategy": strategy, "n": len(runs),
                     "time_s": t, "time_sd": t_sd, "gpu_usd": t * gpu_per_s,
                     "api_usd": statistics.mean(x["api"] for x in runs),
                     "f1": statistics.mean(x["f1"] for x in runs), "f1_sd": mean_sd([x["f1"] for x in runs])[1],
                     "switches": statistics.mean(x["switches"] for x in runs),
                     "cache_hit": statistics.mean(x["hit"] for x in runs)})
    with open(os.path.join(args.out, "control.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md.append("## Control experiment (results/cuad-25*, runs.jsonl)\n")
    md.append("| KV cache | Plan | Strategy | n | Time (s) | GPU (USD) | API (USD) | GPU/API | F1 | Switches | Cache hits |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sd = f" ± {r['time_sd']:.0f}" if r["n"] > 1 else ""
        md.append(f"| {r['kv_cache']} | {r['plan']} | {r['strategy']} | {r['n']} | {r['time_s']:.0f}{sd} | {r['gpu_usd']:.3f} | "
                  f"{r['api_usd']:.3f} | {r['gpu_usd'] / r['api_usd']:.2f} | {r['f1']:.3f} | {r['switches']:.0f} | {r['cache_hit']:.0%} |")
    for variant, strategy in sorted({(r["kv_cache"], r["strategy"]) for r in rows}):
        sel = [r for r in rows if r["kv_cache"] == variant and r["strategy"] == strategy]
        if len(sel) > 2:
            tau = kendall_tau([r["api_usd"] for r in sel], [r["gpu_usd"] for r in sel])
            md.append(f"\nKendall tau, API vs GPU cost, {variant} {strategy}: {tau:.2f} over {len(sel)} plans")

    # Abacus
    arows = []
    for exp, prices in ABACUS.items():
        for r in load(os.path.join(args.results, exp, "pz_runs.jsonl")):
            arows.append({"experiment": exp, "prices": prices, "policy": r["policy"]["kind"], "plan": plan_label(r["plan"]),
                          "n_chunks": r["n_test_chunks"],
                          "cost_at_given_prices_usd": r["api_cost_usd"]["execution"],
                          "gpu_usd": r["time_s"]["execution"] * gpu_per_s,
                          "gpu_usd_optimization": r["time_s"]["optimization"] * gpu_per_s,
                          "exec_time_s": r["time_s"]["execution"], "opt_time_s": r["time_s"]["optimization"],
                          "f1": r["quality"]["f1"], "parse_errors": r.get("parse_errors"),
                          "truncated": r.get("responses_truncated")})
    if arows:
        with open(os.path.join(args.out, "abacus.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(arows[0]))
            w.writeheader()
            w.writerows(arows)
        md.append("\n## Abacus (results/cuad-25-pz-*, pz_runs.jsonl), execution phase\n")
        md.append("| Experiment | Policy | Plan | Chunks | Cost at given prices (USD) | GPU (USD) | Ratio | F1 | Opt. GPU (USD) | Parse errors |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in arows:
            md.append(f"| {r['experiment']} | {r['policy']} | {r['plan']} | {r['n_chunks']} | {r['cost_at_given_prices_usd']:.3f} | "
                      f"{r['gpu_usd']:.3f} | {r['gpu_usd'] / r['cost_at_given_prices_usd']:.2f} | {r['f1']:.3f} | "
                      f"{r['gpu_usd_optimization']:.3f} | {r['parse_errors']} |")

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = [r for r in rows if r["kv_cache"] == "bf16" and r["strategy"] == "batched"]
    if sel:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.errorbar([r["api_usd"] for r in sel], [r["gpu_usd"] for r in sel],
                    yerr=[r["time_sd"] * gpu_per_s for r in sel], fmt="o", color="#1f5fa8", capsize=3)
        for r in sel:
            ax.annotate(r["plan"], (r["api_usd"], r["gpu_usd"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xlabel("API cost at list prices (USD)")
        ax.set_ylabel("GPU cost (USD)")
        ax.set_title("Control plans, batched (160 chunks)", fontsize=9)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out, f"control_api_vs_gpu.{ext}"), dpi=200)

    pts = [(r["gpu_usd"], r["f1"], f"{r['plan']} (control)") for r in sel]
    pts += [(r["gpu_usd"], r["f1"], f"{r['policy']}: {r['plan']}") for r in arows
            if r["experiment"] in ("cuad-25-pz-full", "cuad-25-pz-gpu")]
    if pts:
        front = pareto([(c, f) for c, f, _ in pts])
        fig, ax = plt.subplots(figsize=(5, 3.4))
        span_x = max(c for c, _, _ in pts) - min(c for c, _, _ in pts) or 1
        span_y = max(f for _, f, _ in pts) - min(f for _, f, _ in pts) or 1
        placed = []   # (x, label y): labels of nearby points are pushed down so they do not overlap
        for i in sorted(range(len(pts)), key=lambda k: -pts[k][1]):
            c, f, name = pts[i]
            ax.plot(c, f, "s" if "(control)" in name else "o", color="#1f5fa8" if i in front else "#9aa4b2")
            y = f
            for x0, y0 in placed:
                if abs(x0 - c) < 0.25 * span_x and y0 - y < 0.06 * span_y:
                    y = y0 - 0.06 * span_y
            placed.append((c, y))
            ax.annotate(name, (c, f), xytext=(c + 0.02 * span_x, y), fontsize=7, va="center")
        fr = sorted(pts[i] for i in front)
        ax.plot([p[0] for p in fr], [p[1] for p in fr], "-", color="#1f5fa8", lw=1)
        ax.set_xlabel("GPU cost of execution (USD)")
        ax.set_ylabel("F1")
        ax.set_title("GPU cost vs. quality (squares: control prompts, circles: Abacus plans)\n"
                     "line: Pareto frontier", fontsize=8)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out, f"pareto_gpu.{ext}"), dpi=200)

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten to {args.out}: " + ", ".join(sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.out, '*')))))


if __name__ == "__main__":
    main()
