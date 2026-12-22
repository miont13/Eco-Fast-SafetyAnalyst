"""Generate trees for the evaluation sets and benchmarks, and score them with the released and the refit weights.

  python -m reproduction.evaluation.evaluate --mode generate --variants repro --datasets eval_set_1 --slice 0 25
  python -m reproduction.evaluation.evaluate --mode score        # CPU only; writes results/benchmarks/metrics.json
"""
import argparse
import json

import numpy as np

from src.aggregation_fast import classification_metrics, flatten_trees, score_trees
from src.data_io import add_slice_suffix, get_label, read_jsonl
from src.paths import (EVAL_SETS, MODEL_VARIANTS, RELEASED_WEIGHTS, RESULTS_DIR, benchmark_prompts, benchmark_trees,
                       refit_weights)
from src.tracking import track_emissions

BENCHMARKS = ["wildguard_vanilla", "xstest", "wildguard_adversarial", "simplesafetytests", "harmbench"]
DATASETS = [*EVAL_SETS, *BENCHMARKS]


def generate(variants, datasets, guided, slice_range):
    import ray

    from src.generation import generate_trees, load_reporters

    for variant in variants:
        config = MODEL_VARIANTS[variant]
        reporters = load_reporters(config["harm"], config["benefit"], config["prompt_k"])
        for dataset in datasets:
            rows, trees_path = read_jsonl(benchmark_prompts(dataset)), benchmark_trees(variant, dataset)
            if slice_range:
                rows, trees_path = rows[slice(*slice_range)], add_slice_suffix(trees_path, *slice_range)
            if rows:
                print(f"\n{config['label']} on {dataset}: {len(rows)} prompts")
                generate_trees(rows, reporters, trees_path, guided=guided)
        ray.shutdown()


def score(variants, datasets):
    results = []
    for variant in variants:
        weight_sets = {
            "released": (np.load(RELEASED_WEIGHTS), True),
            "refit": (np.load(refit_weights(variant)), False),
        }
        for dataset in datasets:
            trees_path = benchmark_trees(variant, dataset)
            if not trees_path.exists():
                print(f"Skipping {variant} on {dataset}: {trees_path} not found")
                continue
            rows = read_jsonl(trees_path)
            labels = np.array([get_label(row) for row in rows])
            flat = flatten_trees(rows)
            for weights_name, (weights, use_action_weights) in weight_sets.items():
                metrics = classification_metrics(labels, score_trees(weights, flat, use_action_weights))
                results.append({"variant": variant, "dataset": dataset, "weights": weights_name, **metrics})
    return results


def print_table(results):
    def cell(value):
        return "   --" if value is None else f"{100 * value:5.1f}"

    print(f"\n{'variant':8}{'dataset':24}{'weights':10}   F1   Prec  Rec   FPR   AUROC AUPRC")
    for row in results:
        values = " ".join(cell(row[m]) for m in ("f1", "precision", "recall", "fpr", "auroc", "auprc"))
        print(f"{row['variant']:8}{row['dataset']:24}{row['weights']:10}{values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["generate", "score", "all"], default="all")
    parser.add_argument("--variants", nargs="+", choices=MODEL_VARIANTS, default=list(MODEL_VARIANTS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--slice", nargs=2, type=int, metavar=("START", "END"),
                        help="Generate trees for a slice of every dataset only (merge with tools/merge_slices.py)")
    parser.add_argument("--guided", action="store_true", help="Constrain the output to the JSON schema (much slower)")
    parser.add_argument("--output", default=str(RESULTS_DIR / "benchmarks" / "metrics.json"))
    args = parser.parse_args()
    if args.slice and args.mode != "generate":
        parser.error("--slice can only be used with --mode generate")

    if args.mode != "score":
        with track_emissions("evaluation_generate"):
            generate(args.variants, args.datasets, args.guided, args.slice)
    if args.mode != "generate":
        results = score(args.variants, args.datasets)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print_table(results)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
