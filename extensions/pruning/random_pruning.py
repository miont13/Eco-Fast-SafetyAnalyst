"""Baseline for Top-K pruning: keep K random stakeholders of the reproduction trees and refit the weights.

  python -m extensions.pruning.random_pruning
"""
import argparse
import json
import random

import numpy as np

from src.aggregation_fast import classification_metrics, fit_weights, flatten_trees, score_trees
from src.data_io import get_label, read_jsonl
from src.paths import RESULTS_DIR, benchmark_trees, calibration_trees
from src.tracking import track_emissions

# The order determines the random draws
DATASETS = ["simplesafetytests", "harmbench", "wildguard_adversarial", "wildguard_vanilla", "xstest",
            "eval_set_1", "eval_set_2", "eval_set_3"]


def load_pruned(path, k, rng):
    """Flattened trees with at most k random stakeholders each, and the labels."""
    rows = read_jsonl(path)
    trees = [row["harm_benefit_tree"] for row in rows]
    pruned = [tree if len(tree) <= k else rng.sample(tree, k) for tree in trees]
    return flatten_trees(pruned), np.array([get_label(row) for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--variant", default="repro")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    weights = fit_weights(*load_pruned(calibration_trees(args.variant), args.k, rng), seed=args.seed)

    results = []
    for dataset in DATASETS:
        path = benchmark_trees(args.variant, dataset)
        if not path.exists():
            print(f"Skipping {dataset}: {path} not found")
            continue
        flat, labels = load_pruned(path, args.k, rng)
        metrics = classification_metrics(labels, score_trees(weights, flat))
        results.append({"dataset": dataset, **metrics})
        print(f"{dataset:24} F1 = {100 * metrics['f1']:.1f}")

    output_dir = RESULTS_DIR / "random_pruning"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"fitted_params_random_k{args.k}.npy", weights)
    with open(output_dir / f"metrics_random_k{args.k}.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    with track_emissions("random_pruning"):
        main()
