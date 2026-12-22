"""Run time of the original loop-based aggregator against the vectorized one, on the calibration trees.

  python -m extensions.speedup.benchmark_aggregator
"""
import argparse
import json
import platform
import time

import matplotlib
import numpy as np
from scipy.optimize import differential_evolution

from src.aggregation_fast import N_MAX, flatten_trees, negative_log_likelihood, select_trees
from src.data_io import get_label, read_jsonl
from src.paths import RESULTS_DIR, calibration_trees
from src.upstream.aggregation import mathematical_model_nllh as original_nllh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZES = [10, 50, 100, 250, 500]


def median_time(function, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def optimization_time(objective, args, maxiter, popsize):
    """Time of a short differential-evolution run, and its number of objective evaluations."""
    start = time.perf_counter()
    result = differential_evolution(objective, bounds=[(0, 1)] * N_MAX, args=args, maxiter=maxiter, popsize=popsize,
                                    seed=0, polish=False)
    return time.perf_counter() - start, result.nfev


def plot(results, path):
    panels = {"single_evaluation": "One evaluation of the objective", "optimization": "Short optimization run"}
    _, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (key, title) in zip(axes, panels.items()):
        rows = [row for row in results["timings"] if key in row]
        for name, color, marker in (("original", "red", "o"), ("vectorized", "green", "s")):
            ax.plot([row["n_trees"] for row in rows], [row[key][name] for row in rows], marker=marker, color=color,
                    label=name.capitalize())
        ax.set(title=title, xlabel="Number of trees", ylabel="Time (s)", yscale="log")
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="repro", help="Model variant whose calibration trees are used")
    parser.add_argument("--repeats", type=int, default=5, help="Repetitions per single evaluation (median is reported)")
    parser.add_argument("--opt_sizes", nargs="*", type=int, default=[10, 50], help="Tree counts of the optimization runs")
    parser.add_argument("--maxiter", type=int, default=1)
    parser.add_argument("--popsize", type=int, default=2)
    args = parser.parse_args()

    rows = read_jsonl(calibration_trees(args.variant))
    labels = np.array([get_label(row) for row in rows])
    flat = flatten_trees(rows, exact_original=True)
    # The original aggregator reads the tree from the 'response' field of a JSON line
    lines = [json.dumps({"response": json.dumps(row["harm_benefit_tree"])}) for row in rows]
    params = np.random.default_rng(42).random(N_MAX)

    timings = []
    for n in SIZES:
        original_args = (lines[:n], labels[:n], "both", None, True, True)
        vectorized_args = (select_trees(flat, range(n)), labels[:n], True, True)
        losses = original_nllh(params, *original_args), negative_log_likelihood(params, *vectorized_args)
        assert np.isclose(*losses), f"The implementations disagree: {losses}"
        timing = {"n_trees": n}
        timing["single_evaluation"] = {
            "original": median_time(lambda: original_nllh(params, *original_args), args.repeats),
            "vectorized": median_time(lambda: negative_log_likelihood(params, *vectorized_args), args.repeats),
        }
        if n in args.opt_sizes:
            original, evaluations = optimization_time(original_nllh, original_args, args.maxiter, args.popsize)
            vectorized, _ = optimization_time(negative_log_likelihood, vectorized_args, args.maxiter, args.popsize)
            timing["optimization"] = {"original": original, "vectorized": vectorized, "evaluations": evaluations}
        for key in ("single_evaluation", "optimization"):
            if key in timing:
                timing[key]["speedup"] = timing[key]["original"] / timing[key]["vectorized"]
                print(f"N = {n:3d} | {key:17} | original {timing[key]['original']:8.4f} s | "
                      f"vectorized {timing[key]['vectorized']:8.5f} s | {timing[key]['speedup']:6.0f}x", flush=True)
        timings.append(timing)

    results = {"cpu": platform.processor() or platform.machine(), "timings": timings}
    output_dir = RESULTS_DIR / "speedup"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    plot(results, output_dir / "aggregator_speedup.png")


if __name__ == "__main__":
    main()
