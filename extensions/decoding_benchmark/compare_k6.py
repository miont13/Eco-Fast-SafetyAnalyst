"""Inference cost of the K=6 reporters against the full reporters, under the same conditions.

Pairs every run of the K=6 reporters (benchmark.py --variant k6) with the run of our full reporters with the same
environment, decoding mode and seed, checks that both used the same prompts and settings, and compares tokens, outputs
at the token cap, valid trees, regenerations, time, throughput and energy. Mean ± standard deviation over the seeds;
ratio K=6 / full of the means. CPU only, seconds.

  sbatch jobs/decoding_benchmark.job A standard --variant k6      (also: B xgrammar --variant k6)
  python -m extensions.decoding_benchmark.compare_k6
"""
import json

import numpy as np

from extensions.decoding_benchmark.analyze import MODE_NAMES
from extensions.decoding_benchmark.benchmark import REPORTERS, RUNS_DIR
from src.paths import RESULTS_DIR

PAIRS = (("A", "standard"), ("B", "xgrammar"))
SEEDS = (0, 1, 2)
SAME_ARGS = ("env", "mode", "seed", "num_prompts", "subset_seed", "batch_size", "max_tokens", "temperature", "top_p",
             "max_retries")
NAMES = {"harm": "HarmReporter", "benefit": "BenefitReporter"}


def run_metrics(run):
    n = run["args"]["num_prompts"]
    first_pass = run["passes"][0]
    metrics = {}
    for reporter in REPORTERS:
        summary, first = run["reporters"][reporter], first_pass["reporters"][reporter]
        metrics[f"{reporter}_tokens_per_output"] = first["tokens"]["mean"]
        metrics[f"{reporter}_at_cap_pct"] = 100 * first["truncated"] / first["n_requests"]
        metrics[f"{reporter}_valid_pct"] = 100 * summary["first_pass_valid"] / first["n_requests"]
        metrics[f"{reporter}_regenerations"] = summary["regeneration_attempts"]
    tokens_all_passes = sum(run["reporters"][r]["tokens_all_passes"] for r in REPORTERS)
    metrics["first_pass_tokens_per_prompt"] = sum(first_pass["reporters"][r]["tokens"]["sum"] for r in REPORTERS) / n
    metrics["first_pass_s_per_prompt"] = first_pass["wall_s"] / n  # both reporters in parallel, one GPU each
    metrics["tokens_per_prompt"] = tokens_all_passes / n
    metrics["s_per_prompt"] = run["end_to_end_s_per_prompt"]
    metrics["tokens_per_s"] = tokens_all_passes / run["generation_wall_s_all_passes"]
    energy = run.get("measurements", {}).get("energy_kWh")
    metrics["Wh_per_prompt"] = 1000 * energy / n if energy is not None else None
    return metrics


def load_pair(env, mode, seed):
    runs = []
    for suffix in ("", "_k6"):
        path = RUNS_DIR / f"env{env}_{mode}_seed{seed}{suffix}.json"
        if not path.exists():
            return None
        runs.append(json.loads(path.read_text()))
    full, k6 = runs
    for name, a, b in (("status", full["status"], "completed"), ("status", k6["status"], "completed"),
                       ("prompts", full["eval_idx"], k6["eval_idx"]),
                       ("guided backend", full["warmup"]["effective_guided_backend"],
                        k6["warmup"]["effective_guided_backend"]),
                       *((key, full["args"][key], k6["args"][key]) for key in SAME_ARGS)):
        if a != b:
            raise ValueError(f"env {env}, {mode}, seed {seed}: {name} differs between the runs ({a!r}, {b!r})")
    return full, k6


ROWS = [*(row for r in REPORTERS for row in (
            (f"{NAMES[r]}: tokens per output (first pass, mean)", f"{r}_tokens_per_output", 0, True),
            (f"{NAMES[r]}: outputs at the token cap (%)", f"{r}_at_cap_pct", 0, False),
            (f"{NAMES[r]}: valid trees, first pass (%)", f"{r}_valid_pct", 0, False),
            (f"{NAMES[r]}: regeneration attempts (per 50 prompts)", f"{r}_regenerations", 1, False))),
        ("First pass: generated tokens per prompt (both reporters)", "first_pass_tokens_per_prompt", 0, True),
        ("First pass: generation time per prompt (s)", "first_pass_s_per_prompt", 2, True),
        ("Generated tokens per prompt (both reporters, all passes)", "tokens_per_prompt", 0, True),
        ("Generation time per prompt (s, all passes)", "s_per_prompt", 2, True),
        ("Throughput (generated tokens/s, both GPUs)", "tokens_per_s", 0, True),
        ("Energy per prompt (Wh, CodeCarbon, whole run)", "Wh_per_prompt", 2, True)]


def main():
    summary, lines = {}, ["# Inference cost: K=6 reporters against the full reporters", "",
                          "Same 50 prompts, sampling, token cap, batch size and retries; mean ± standard deviation over "
                          "three seeds.", ""]
    for env, mode in PAIRS:
        pairs = [pair for seed in SEEDS if (pair := load_pair(env, mode, seed))]
        if not pairs:
            continue
        values = {side: [run_metrics(pair[i]) for pair in pairs] for i, side in enumerate(("full", "k6"))}
        block = {"seeds": [pair[0]["args"]["seed"] for pair in pairs], "vllm": pairs[0][1]["environment"]["versions"]["vllm"]}
        for side, rows in values.items():
            block[side] = {key: {"mean": float(np.mean([r[key] for r in rows])),
                                 "sd": float(np.std([r[key] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
                                 "values": [r[key] for r in rows]}
                           for key in rows[0] if all(r[key] is not None for r in rows)}
        summary[f"env{env}_{mode}"] = block

        def cell(side, key, digits):
            v = block[side].get(key)
            return f"{v['mean']:,.{digits}f} ± {v['sd']:,.{digits}f}" if v else "--"

        lines += [f"## {MODE_NAMES[mode]} (vLLM {block['vllm']})", "",
                  "| | Full reporters | K=6 reporters | Ratio |", "|---|---|---|---|"]
        for label, key, digits, ratio in ROWS:
            r = (f"{block['k6'][key]['mean'] / block['full'][key]['mean']:.2f}"
                 if ratio and key in block["full"] and key in block["k6"] else "")
            lines.append(f"| {label} | {cell('full', key, digits)} | {cell('k6', key, digits)} | {r} |")
        lines.append("")

    output = RESULTS_DIR / "decoding_benchmark" / "k6_vs_full"
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
