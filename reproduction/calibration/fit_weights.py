"""Generate harm-benefit trees for the 500 calibration prompts and refit the aggregation weights on them.

  python -m reproduction.calibration.fit_weights --variant repro                        # both steps
  python -m reproduction.calibration.fit_weights --variant repro --mode generate --slice 0 25
  python -m reproduction.calibration.fit_weights --variant repro --mode fit             # CPU only
"""
import argparse

import numpy as np

from src.aggregation_fast import classification_metrics, fit_weights, flatten_trees, score_trees
from src.data_io import add_slice_suffix, get_label, read_jsonl
from src.paths import CALIBRATION_PROMPTS, MODEL_VARIANTS, calibration_trees, refit_weights
from src.tracking import track_emissions


def generate(variant, guided, slice_range):
    import ray

    from src.generation import generate_trees, load_reporters

    rows, trees_path = read_jsonl(CALIBRATION_PROMPTS), calibration_trees(variant)
    if slice_range:
        rows, trees_path = rows[slice(*slice_range)], add_slice_suffix(trees_path, *slice_range)
    config = MODEL_VARIANTS[variant]
    reporters = load_reporters(config["harm"], config["benefit"], config["prompt_k"])
    generate_trees(rows, reporters, trees_path, guided=guided)
    ray.shutdown()


def fit(variant, seed):
    rows = read_jsonl(calibration_trees(variant))
    labels = np.array([get_label(row) for row in rows])
    flat = flatten_trees(rows)
    weights = fit_weights(flat, labels, seed=seed)
    path = refit_weights(variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, weights)
    f1 = classification_metrics(labels, score_trees(weights, flat))["f1"]
    print(f"Saved weights to {path} (F1 on the {len(rows)} calibration prompts: {100 * f1:.1f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=MODEL_VARIANTS, required=True)
    parser.add_argument("--mode", choices=["generate", "fit", "all"], default="all")
    parser.add_argument("--slice", nargs=2, type=int, metavar=("START", "END"),
                        help="Generate trees for a slice of the prompts only (merge with tools/merge_slices.py)")
    parser.add_argument("--guided", action="store_true", help="Constrain the output to the JSON schema (much slower)")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the optimizer")
    args = parser.parse_args()
    if args.slice and args.mode != "generate":
        parser.error("--slice can only be used with --mode generate")

    with track_emissions(f"calibration_{args.variant}_{args.mode}"):
        if args.mode != "fit":
            generate(args.variant, args.guided, args.slice)
        if args.mode != "generate":
            fit(args.variant, args.seed)


if __name__ == "__main__":
    main()
