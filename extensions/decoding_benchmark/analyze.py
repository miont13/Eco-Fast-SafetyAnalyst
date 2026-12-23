"""Summarize the decoding benchmark: validity, truncation, tree size, time and energy per decoding mode.

Measurements that need the raw outputs or logs of a run (energy, GPU use, why outputs ended, tree size) are added to
its record in results/decoding_benchmark/runs/ when those files are available. The summary uses the records only.

  python -m extensions.decoding_benchmark.analyze
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from extensions.decoding_benchmark.benchmark import RAW_DIR, REPORTERS, RUNS_DIR
from src.data_io import read_jsonl
from src.paths import EMISSIONS_DIR, MODEL_VARIANTS, RESULTS_DIR
from src.utils import return_trees_JSON

MODE_NAMES = {"standard": "Standard + json_repair", "lmfe": "Guided, lm-format-enforcer", "outlines": "Guided, outlines",
              "xgrammar": "Guided, xgrammar"}
STOP_KINDS = {"eos": "ended by itself", "closed_then_trailing_text": "tree complete, text continues",
              "runaway_string": "stuck in one string", "cut_in_tree": "cut inside the tree"}
# The longest finished string in any standard, outlines or xgrammar output has 1,204 characters
RUNAWAY_CHARS = 2000
OPEN_STRING = re.compile(r'"(?:[^"\\]|\\.)*"\s*:\s*"')
UNESCAPED_QUOTE = re.compile(r'(?<!\\)"')


def stop_kind(output):
    """Why an output ended: by itself, or at the token cap in one of three ways."""
    if output["finish_reason"] != "length":
        return "eos"
    text = output["text"]
    try:
        if isinstance(json.JSONDecoder().raw_decode(text.lstrip())[0], list):
            return "closed_then_trailing_text"
    except ValueError:
        pass
    matches = list(OPEN_STRING.finditer(text))
    if matches:
        tail = text[matches[-1].end():]
        if len(tail) > RUNAWAY_CHARS and not UNESCAPED_QUOTE.search(tail):
            return "runaway_string"
    return "cut_in_tree"


def gpu_utilization(path, start, end):
    """Mean GPU utilisation (%) between two times, from an nvidia-smi CSV log in local time."""
    values = []
    with open(path) as f:
        reader = csv.reader(f, skipinitialspace=True)
        columns = [name.split(" ")[0] for name in next(reader)]
        for row in reader:
            if len(row) != len(columns):
                continue
            row = dict(zip(columns, row))
            time = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if start <= time <= end:
                values.append(float(row["utilization.gpu"].split(" ")[0]))
    return float(np.mean(values)) if values else None


def add_measurements(run):
    """Fill run['measurements'] from the raw files of the run, as far as they exist."""
    measurements = run.setdefault("measurements", {})
    outputs_path = RAW_DIR / run["run"] / "outputs.jsonl"
    if outputs_path.exists():
        outputs = [output for output in read_jsonl(outputs_path) if output["pass"] == 0]
        for reporter in REPORTERS:
            texts = [output for output in outputs if output["reporter"] == reporter]
            trees = return_trees_JSON([output["text"] for output in texts])
            measurements[reporter] = {
                "stop_kinds": dict(Counter(stop_kind(output) for output in texts)),
                "stakeholders_per_tree": float(np.mean([sum(isinstance(s, dict) for s in tree) for tree in trees])),
            }
    gpu_log = RAW_DIR / "gpu_logs" / (run["args"].get("gpu_log") or "missing")
    if gpu_log.exists() and run["passes"]:
        first_pass = run["passes"][0]
        measurements["gpu_utilization_pct"] = gpu_utilization(gpu_log, first_pass["t_start"], first_pass["t_end"])
    emissions_log = EMISSIONS_DIR / f"emissions_decoding_{run['run']}.csv"
    if emissions_log.exists():
        with open(emissions_log) as f:
            measurements["energy_kWh"] = float(list(csv.DictReader(f))[-1]["energy_consumed"])


def run_metrics(run):
    n = run["args"]["num_prompts"]
    measurements = run["measurements"]
    metrics = {
        "first_pass_s_per_prompt": run["passes"][0]["wall_s"] / n,
        "end_to_end_s_per_prompt": run["end_to_end_s_per_prompt"],
        "gpu_utilization_pct": measurements.get("gpu_utilization_pct"),
        "Wh_per_prompt": 1000 * measurements["energy_kWh"] / n if "energy_kWh" in measurements else None,
    }
    for reporter in REPORTERS:
        first_pass = run["reporters"][reporter]["first_pass"]
        metrics[f"{reporter}_valid_pct"] = 100 * first_pass["valid_levels"]["tree_valid"] / n
        metrics[f"{reporter}_vocab_ci_pct"] = 100 * first_pass["valid_levels"]["vocab_ci"] / n
        metrics[f"{reporter}_token_cap_pct"] = 100 * first_pass["truncated"] / n
        metrics[f"{reporter}_regenerations"] = run["reporters"][reporter]["regeneration_attempts"]
        metrics[f"{reporter}_still_invalid"] = run["reporters"][reporter]["final_invalid"]
        details = measurements.get(reporter, {})
        metrics[f"{reporter}_stakeholders"] = details.get("stakeholders_per_tree")
        for kind in STOP_KINDS:
            metrics[f"{reporter}_{kind}"] = details["stop_kinds"].get(kind, 0) if details else None
    return metrics


def aggregate(runs):
    """{(env, mode, batch size): {metric: values per seed}}, with the slowdown against standard decoding."""
    by_seed = {(r["args"]["env"], r["args"]["mode"], r["args"]["batch_size"], r["args"]["seed"]): run_metrics(r)
               for r in runs}
    groups = defaultdict(lambda: defaultdict(list))
    for (env, mode, batch_size, seed), metrics in sorted(by_seed.items()):
        standard = by_seed.get((env, "standard", batch_size, seed))
        metrics["slowdown"] = (metrics["first_pass_s_per_prompt"] / standard["first_pass_s_per_prompt"]
                               if standard else None)
        for name, value in metrics.items():
            groups[env, mode, batch_size][name].append(value)
    return groups


def cell(values, digits=1):
    values = [v for v in values if v is not None]
    if not values:
        return "--"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def table(groups, vllm, columns):
    lines = ["| vLLM | Decoding | Batch | " + " | ".join(columns) + " |", "|---" * (len(columns) + 3) + "|"]
    for (env, mode, batch_size), metrics in groups.items():
        cells = [cell(metrics[name], digits) for name, digits in columns.values()]
        lines.append(f"| {vllm[env]} | {MODE_NAMES[mode]} | {batch_size} | " + " | ".join(cells) + " |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="repro")
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--max_tokens", type=int, default=8192)
    args = parser.parse_args()

    runs = []
    for path in sorted(RUNS_DIR.glob("*.json")):
        run = json.loads(path.read_text())
        if run["status"] != "completed" or any(run["args"][k] != v for k, v in vars(args).items()):
            continue
        add_measurements(run)
        path.write_text(json.dumps(run, indent=2))
        runs.append(run)

    groups = aggregate(runs)
    vllm = {run["args"]["env"]: run["environment"]["versions"]["vllm"] for run in runs}
    title = "" if args.variant == "repro" else f", {MODEL_VARIANTS[args.variant]['label']} reporters"
    lines = [f"# Matched decoding benchmark{title}", "",
             f"{args.num_prompts} prompts, at most {args.max_tokens} tokens; mean ± standard deviation over seeds. Validity, "
             "truncation and tree size refer to the first attempt. 'Valid' means that a tree could be parsed after "
             "json_repair, which also closes outputs that were cut off at the token cap.", ""]
    for title, columns in (
        ("Validity", {
            "Harm valid %": ("harm_valid_pct", 1), "Benefit valid %": ("benefit_valid_pct", 1),
            "Harm valid with known labels %": ("harm_vocab_ci_pct", 1),
            "Benefit valid with known labels %": ("benefit_vocab_ci_pct", 1),
            "Harm at token cap %": ("harm_token_cap_pct", 1), "Benefit at token cap %": ("benefit_token_cap_pct", 1),
            "Harm regenerations": ("harm_regenerations", 1), "Harm invalid after retries": ("harm_still_invalid", 1)}),
        ("Time and energy", {
            "First pass s/prompt": ("first_pass_s_per_prompt", 2), "Slowdown vs. standard": ("slowdown", 2),
            "With retries s/prompt": ("end_to_end_s_per_prompt", 2), "GPU utilisation %": ("gpu_utilization_pct", 1),
            "Wh/prompt": ("Wh_per_prompt", 1)}),
        ("Why harm outputs ended (number of outputs) and tree size", {
            **{name.capitalize(): (f"harm_{kind}", 1) for kind, name in STOP_KINDS.items()},
            "Stakeholders per harm tree": ("harm_stakeholders", 1),
            "Stakeholders per benefit tree": ("benefit_stakeholders", 1)}),
    ):
        lines += [f"## {title}", ""] + table(groups, vllm, columns)

    path = RESULTS_DIR / "decoding_benchmark" / ("summary.md" if args.variant == "repro" else f"summary_{args.variant}.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
