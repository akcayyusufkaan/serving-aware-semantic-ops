"""Tables and figures from all result files: python3 scripts/analyze.py [--results results] [--out results/analysis]

Every number in the final report comes from here. Costs:
- GPU cost: run time x the on-demand price of the VM type the run used (MACHINES below).
  For Abacus runs, the execution phase only (time_s.execution), unless stated otherwise.
- API cost of a control run: its tokens at the list prices in configs/cuad_pz.yaml, every prompt
  token at the input price (no cache discount, as for these two models on Together AI).
- API cost of an Abacus run: Palimpzest's own estimate at the prices it was given (api_cost_usd).
  For cuad-25-pz-gpu these are the measured GPU prices, not list prices.
Setups: "L4, one model awake" (two servers share one L4 through sleep mode), "L4, Llama alone"
(KV cache test) and "RTX PRO 6000, both awake" (colocated: no sleep mode, no model switches).
Two checks on why the Llama/Qwen gap shrinks on the large GPU: "L4, one model awake, re-run"
(same L4 setup with the harness that records TTFT/TPOT) and "RTX PRO 6000, both awake, L4-size
KV cache" (the large GPU with each KV cache fixed to its L4 size).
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

L4, L4_FP8, L4_SOLO, BIG = ("L4, one model awake", "L4, one model awake, FP8 KV cache", "L4, Llama alone",
                            "RTX PRO 6000, both awake")
L4_RERUN, BIG_KV = "L4, one model awake, re-run", "RTX PRO 6000, both awake, L4-size KV cache"
SETUP_ORDER = [L4, L4_RERUN, L4_FP8, L4_SOLO, BIG, BIG_KV]
CONTROL = {"cuad-25": L4, "cuad-25-repeats": L4, "cuad-25-l4-metrics": L4_RERUN, "cuad-25-fp8": L4_FP8,
           "cuad-25-llama-solo": L4_SOLO, "cuad-25-colocated": BIG, "cuad-25-colocated-kvlimit": BIG_KV}
ABACUS = {"cuad-25-pz-full": (L4, "API prices"), "cuad-25-pz-gpu": (L4, "GPU prices"),
          "cuad-25-pz-pilot": (L4, "API prices, 20 chunks"), "cuad-25-pz-colocated": (BIG, "API prices")}
# On-demand USD per hour in us-central1. g2-standard-16 is read from configs/cuad_pz_gpu.yaml.
# g4-standard-48: sparecores.com/server/gcp/g4-standard-48, observed 2026-12-04. The colocated runs
# used a spot VM in europe-west4 (quota); on-demand prices keep the setups comparable.
MACHINES = {"g4-standard-48": 4.5}
DEFAULT_MACHINE = "g2-standard-16"   # runs before 2026-12-11 did not record the machine type
LAT = ("ttft", "tpot", "queue", "prefill", "decode")
NAVY, LIGHT, GRAY, INK = "#01498F", "#79CAEE", "#9aa4b2", "#1b2430"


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


def kv_cache_tokens(results, exp):
    """{model: tokens} from the 'GPU KV cache size' line of each vLLM log (last start)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(results, exp, "vllm_*.log"))):
        m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", open(p, errors="ignore").read())
        if m:
            out[os.path.basename(p)[5:-4]] = int(m[-1].replace(",", ""))
    return out


def usd_per_s(row):
    return MACHINES[row.get("machine_type") or DEFAULT_MACHINE] / 3600


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)


def pareto_fig(plt, pts, out, name, setup):
    front = pareto([(c, f) for c, f, _ in pts])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    span_x = max(c for c, _, _ in pts) - min(c for c, _, _ in pts) or 1
    span_y = max(f for _, f, _ in pts) - min(f for _, f, _ in pts) or 1
    placed = []   # (x, label y): labels of nearby points are pushed down so they do not overlap
    for i in sorted(range(len(pts)), key=lambda k: -pts[k][1]):
        c, f, label = pts[i]
        ax.plot(c, f, "s" if "(control)" in label else "o", color=NAVY if i in front else GRAY)
        y = f
        for x0, y0 in placed:
            if abs(x0 - c) < 0.25 * span_x and y0 - y < 0.06 * span_y:
                y = y0 - 0.06 * span_y
        placed.append((c, y))
        ax.annotate(label, (c, f), xytext=(c + 0.02 * span_x, y), fontsize=7, va="center", color=INK)
    fr = sorted(pts[i] for i in front)
    ax.plot([p[0] for p in fr], [p[1] for p in fr], "-", color=NAVY, lw=1)
    ax.set_xlim(right=max(c for c, _, _ in pts) + 0.45 * span_x)
    ax.set_xlabel("GPU cost of execution (USD)")
    ax.set_ylabel("F1")
    ax.set_title(f"{setup}: GPU cost vs. quality\n(squares: control prompts, circles: Abacus plans; line: Pareto frontier)",
                 fontsize=8)
    save(fig, out, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MACHINES[DEFAULT_MACHINE] = yaml.safe_load(open(os.path.join(root, "configs/cuad_pz_gpu.yaml")))["palimpzest"]["calibration"]["gpu_usd_per_hour"]
    list_prices = yaml.safe_load(open(os.path.join(root, "configs/cuad_pz.yaml")))["palimpzest"]["prices"]
    md = ["# Results summary\n\nOn-demand VM prices (USD/h): " + ", ".join(f"{m} {p:.3f}" for m, p in sorted(MACHINES.items()))
          + "; list prices per 1M tokens: "
          + ", ".join(f"{m} {p['usd_per_input_token'] * 1e6:.2f}" for m, p in list_prices.items()) + "\n"]

    # Control experiment
    groups, lat, caches = {}, {}, {}
    for exp, setup in CONTROL.items():
        runs = load(os.path.join(args.results, exp, "runs.jsonl"))
        if runs:
            caches.setdefault(setup, {}).update(kv_cache_tokens(args.results, exp))
        for r in runs:
            api = sum(u["prompt_tokens"] * list_prices[m]["usd_per_input_token"]
                      + u["completion_tokens"] * list_prices[m]["usd_per_output_token"] for m, u in r["usage"].items())
            pc = r["prefix_cache"]
            hits = sum(v["vllm:prefix_cache_hits"] for v in pc.values())
            queries = sum(v["vllm:prefix_cache_queries"] for v in pc.values())
            key = (setup, r["plan"], r["strategy"])
            groups.setdefault(key, []).append({
                "time": r["wall_time_s"], "gpu": r["wall_time_s"] * usd_per_s(r), "api": api, "f1": r["quality"]["f1"],
                "switches": r["n_model_switches"], "hit": hits / queries if queries else 0.0,
                "machine": r.get("machine_type") or DEFAULT_MACHINE,
                "out_tokens": sum(u["completion_tokens"] for u in r["usage"].values())})
            for m, v in (r.get("latency") or {}).items():
                if v["e2e"]["count"]:
                    acc = lat.setdefault(key + (m,), {k: [0.0, 0.0] for k in LAT})
                    for k in LAT:
                        acc[k][0] += v[k]["sum_s"]
                        acc[k][1] += v[k]["count"]
    rows = []
    for (setup, plan, strategy), runs in sorted(groups.items(), key=lambda kv: (SETUP_ORDER.index(kv[0][0]), kv[0][1:])):
        t, t_sd = mean_sd([x["time"] for x in runs])
        g, g_sd = mean_sd([x["gpu"] for x in runs])
        rows.append({"setup": setup, "machine": runs[0]["machine"], "plan": plan, "strategy": strategy, "n": len(runs),
                     "time_s": t, "time_sd": t_sd, "gpu_usd": g, "gpu_sd": g_sd,
                     "api_usd": statistics.mean(x["api"] for x in runs),
                     "f1": statistics.mean(x["f1"] for x in runs), "f1_sd": mean_sd([x["f1"] for x in runs])[1],
                     "switches": statistics.mean(x["switches"] for x in runs),
                     "cache_hit": statistics.mean(x["hit"] for x in runs),
                     "output_tokens": statistics.mean(x["out_tokens"] for x in runs)})
    with open(os.path.join(args.out, "control.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md.append("## Control experiment (results/cuad-25*, runs.jsonl)\n")
    md.append("| Setup | Plan | Strategy | n | Time (s) | GPU (USD) | API (USD) | GPU/API | F1 | Switches | Cache hits |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sd = f" ± {r['time_sd']:.0f}" if r["n"] > 1 else ""
        md.append(f"| {r['setup']} | {r['plan']} | {r['strategy']} | {r['n']} | {r['time_s']:.0f}{sd} | {r['gpu_usd']:.3f} | "
                  f"{r['api_usd']:.3f} | {r['gpu_usd'] / r['api_usd']:.2f} | {r['f1']:.3f} | {r['switches']:.0f} | {r['cache_hit']:.0%} |")
    md.append("")
    for setup, strategy in sorted({(r["setup"], r["strategy"]) for r in rows}, key=lambda k: (SETUP_ORDER.index(k[0]), k[1])):
        sel = [r for r in rows if r["setup"] == setup and r["strategy"] == strategy]
        if len(sel) > 2 and setup != L4_FP8:   # FP8 broke Qwen's answers (F1 0), so its plan costs are not comparable
            tau = kendall_tau([r["api_usd"] for r in sel], [r["gpu_usd"] for r in sel])
            md.append(f"Kendall tau, API vs GPU cost, {setup}, {strategy}: {tau:.2f} over {len(sel)} plans  ")
    md.append("\nKV cache (tokens, vLLM logs): " + "; ".join(
        f"{s}: " + ", ".join(f"{m} {n:,}" for m, n in sorted(c.items())) for s, c in caches.items() if c))

    def row(setup, plan, strategy="batched"):
        return next((r for r in rows if (r["setup"], r["plan"], r["strategy"]) == (setup, plan, strategy)), None)

    plans = [p for p in ("all_qwen", "mixed", "all_llama", "moa") if row(L4, p) and row(BIG, p)]
    ratios = []
    if plans:
        md.append(f"\n## Two setups, batched: {L4} vs. {BIG}\n")
        md.append("| Plan | API (USD) | L4 time (s) | L4 GPU (USD) | RTX time (s) | RTX GPU (USD) | Speed-up | RTX naive/batched |")
        md.append("|---|---|---|---|---|---|---|---|")
        for p in plans:
            a, b, nv = row(L4, p), row(BIG, p), row(BIG, p, "naive")
            md.append(f"| {p} | {a['api_usd']:.3f} | {a['time_s']:.0f} | {a['gpu_usd']:.3f} | {b['time_s']:.1f} | {b['gpu_usd']:.3f} | "
                      f"{a['time_s'] / b['time_s']:.1f}x | " + (f"{nv['time_s'] / b['time_s']:.1f}x |" if nv else "- |"))
        if "all_llama" in plans and "all_qwen" in plans:
            ratios = [("API list price", row(L4, "all_llama")["api_usd"] / row(L4, "all_qwen")["api_usd"])]
            ratios += [(s, row(s, "all_llama")["gpu_usd"] / row(s, "all_qwen")["gpu_usd"]) for s in SETUP_ORDER
                       if s != L4_FP8 and row(s, "all_llama") and row(s, "all_qwen")]
            md.append("\nCost of the Llama-only plan divided by the Qwen-only plan: "
                      + "; ".join(f"{n} {v:.2f}" for n, v in ratios))

    lrows = []
    for (setup, plan, strategy, model), acc in sorted(lat.items(), key=lambda kv: (SETUP_ORDER.index(kv[0][0]), kv[0][1:])):
        lrows.append({"setup": setup, "plan": plan, "strategy": strategy, "model": model, "requests": int(acc["ttft"][1]),
                      **{f"{k}_s": (acc[k][0] / acc[k][1] if acc[k][1] else None) for k in LAT}})
    if lrows:
        with open(os.path.join(args.out, "latency.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lrows[0]))
            w.writeheader()
            w.writerows(lrows)
        md.append("\n## Latency per request, from vLLM /metrics (mean over requests; runs that recorded it)\n")
        md.append("| Setup | Plan | Strategy | Model | Requests | TTFT (ms) | TPOT (ms) | Queue (ms) | Prefill (ms) | Decode (s) |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in lrows:
            md.append(f"| {r['setup']} | {r['plan']} | {r['strategy']} | {r['model']} | {r['requests']} | {r['ttft_s'] * 1e3:.0f} | "
                      f"{r['tpot_s'] * 1e3:.1f} | {r['queue_s'] * 1e3:.1f} | {r['prefill_s'] * 1e3:.0f} | {r['decode_s']:.2f} |")

    # Abacus
    arows = []
    for exp, (setup, prices) in ABACUS.items():
        for r in load(os.path.join(args.results, exp, "pz_runs.jsonl")):
            per_s = usd_per_s(r)
            arows.append({"experiment": exp, "setup": setup, "prices": prices, "policy": r["policy"]["kind"],
                          "plan": plan_label(r["plan"]), "n_chunks": r["n_test_chunks"],
                          "cost_at_given_prices_usd": r["api_cost_usd"]["execution"],
                          "gpu_usd": r["time_s"]["execution"] * per_s,
                          "gpu_usd_optimization": r["time_s"]["optimization"] * per_s,
                          "exec_time_s": r["time_s"]["execution"], "opt_time_s": r["time_s"]["optimization"],
                          "f1": r["quality"]["f1"], "output_tokens": r["tokens"]["output"],
                          "parse_errors": r.get("parse_errors"), "truncated": r.get("responses_truncated")})
    deltas = []
    if arows:
        with open(os.path.join(args.out, "abacus.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(arows[0]))
            w.writeheader()
            w.writerows(arows)
        md.append("\n## Abacus (results/cuad-25-pz-*, pz_runs.jsonl), execution phase\n")
        md.append("| Experiment | Setup | Policy | Plan | Chunks | Cost at given prices (USD) | Time (s) | GPU (USD) | Ratio | F1 | Output tokens | Truncated | Parse errors |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in arows:
            md.append(f"| {r['experiment']} | {r['setup']} | {r['policy']} | {r['plan']} | {r['n_chunks']} | {r['cost_at_given_prices_usd']:.3f} | "
                      f"{r['exec_time_s']:.0f} | {r['gpu_usd']:.3f} | {r['gpu_usd'] / r['cost_at_given_prices_usd']:.2f} | {r['f1']:.3f} | "
                      f"{r['output_tokens']:.0f} | {r['truncated']} | {r['parse_errors']} |")
        md.append("\nMinCost plan relative to the MaxQuality plan (same experiment, API prices):\n")
        md.append("| Setup | API cost | GPU cost | F1 MinCost | F1 MaxQuality |")
        md.append("|---|---|---|---|---|")
        for exp, (setup, prices) in ABACUS.items():
            by = {r["policy"]: r for r in arows if r["experiment"] == exp}
            if prices == "API prices" and {"mincost", "maxquality"} <= set(by):
                a, b = by["mincost"], by["maxquality"]
                deltas.append((setup, a["cost_at_given_prices_usd"] / b["cost_at_given_prices_usd"] - 1,
                               a["gpu_usd"] / b["gpu_usd"] - 1))
                md.append(f"| {setup} | {deltas[-1][1]:+.0%} | {deltas[-1][2]:+.0%} | {a['f1']:.3f} | {b['f1']:.3f} |")

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK})

    panels = [(s, [r for r in rows if r["setup"] == s and r["strategy"] == "batched"]) for s in (L4, BIG)]
    panels = [(s, sel) for s, sel in panels if len(sel) > 2]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.3), squeeze=False)
        for ax, (setup, sel) in zip(axes[0], panels):
            hi = max(max(r["api_usd"] for r in sel), max(r["gpu_usd"] for r in sel)) * 1.15
            ax.plot([0, hi], [0, hi], "--", color=GRAY, lw=1)
            ax.annotate("GPU = API", (hi * 0.80, hi * 0.80), textcoords="offset points", xytext=(4, -10), fontsize=7, color=GRAY)
            ax.errorbar([r["api_usd"] for r in sel], [r["gpu_usd"] for r in sel], yerr=[r["gpu_sd"] for r in sel],
                        fmt="o", color=NAVY, capsize=3)
            for r in sel:
                above = r["plan"] == "all_llama"   # its neighbours' labels sit to the right
                ax.annotate(r["plan"], (r["api_usd"], r["gpu_usd"]), textcoords="offset points",
                            xytext=(0, 7) if above else (6, 4), ha="center" if above else "left", fontsize=8)
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_xlabel("API cost at list prices (USD)")
            ax.set_ylabel("GPU cost (USD)")
            ax.set_title(f"{setup}\ncontrol plans, batched, 160 chunks", fontsize=9)
        save(fig, args.out, "control_api_vs_gpu")

    for setup, name, exps in ((L4, "pareto_gpu", ("cuad-25-pz-full", "cuad-25-pz-gpu")),
                              (BIG, "pareto_gpu_colocated", ("cuad-25-pz-colocated",))):
        pts = [(r["gpu_usd"], r["f1"], f"{r['plan']} (control)") for r in rows if r["setup"] == setup and r["strategy"] == "batched"]
        pts += [(r["gpu_usd"], r["f1"], f"{r['policy']}: {r['plan']}") for r in arows if r["experiment"] in exps]
        if pts:
            pareto_fig(plt, pts, args.out, name, setup)

    if ratios:
        fig, ax = plt.subplots(figsize=(1.5 * len(ratios) + 0.4, 3.3))
        xs = range(len(ratios))
        ax.bar(xs, [v for _, v in ratios], width=0.5, color=NAVY)
        ax.axhline(1, ls="--", color=GRAY, lw=1)
        ax.annotate("equal cost", (len(ratios) - 0.55, 1), textcoords="offset points", xytext=(0, 3), fontsize=7, color=GRAY, ha="right")
        for x, (_, v) in zip(xs, ratios):
            ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
        ax.set_xticks(list(xs), [n.replace(", ", ",\n") for n, _ in ratios], fontsize=8)
        ax.set_ylim(0, max(v for _, v in ratios) * 1.2)
        ax.set_ylabel("Llama-only cost / Qwen-only cost")
        ax.set_title("Same two plans, by how they are paid for and served (batched)", fontsize=9)
        save(fig, args.out, "cost_ratio_llama_qwen")

    if deltas:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        w = 0.34
        for k, (label, color, edge) in enumerate((("API cost (list prices)", NAVY, NAVY), ("GPU cost (measured)", LIGHT, NAVY))):
            xs = [i + (k - 0.5) * (w + 0.04) for i in range(len(deltas))]
            vals = [d[1 + k] * 100 for d in deltas]
            ax.bar(xs, vals, width=w, color=color, edgecolor=edge, linewidth=0.8, label=label)
            for x, v in zip(xs, vals):
                ax.annotate(f"{v:+.0f}%", (x, v), textcoords="offset points", xytext=(0, 3 if v >= 0 else -10), ha="center", fontsize=9)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(deltas)), [d[0].replace(", ", ",\n") for d in deltas], fontsize=8)
        lo, hi = min(min(d[1:]) for d in deltas) * 100, max(max(d[1:]) for d in deltas) * 100
        ax.set_ylim(min(lo, 0) - 12, max(hi, 0) + 12)
        ax.set_ylabel("MinCost plan vs. MaxQuality plan (%)")
        ax.set_title("What Abacus's MinCost plan saves: predicted vs. on the GPU", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        save(fig, args.out, "abacus_mincost_vs_maxquality")

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten to {args.out}: " + ", ".join(sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.out, '*')))))


if __name__ == "__main__":
    main()
