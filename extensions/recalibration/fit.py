"""Refit the aggregation weights with and without action-category weights, on the same calibration trees.

The released weights have 29 parameters and our refits 13. Refitting both layouts separates the effect of
recalibration from the effect of the parameterization. CPU only.

  python -m extensions.recalibration.fit --variant repro --n_params 29 --seed 0
  python -m extensions.recalibration.fit --task_id 0          # one of the 18 fits: 3 variants x 2 layouts x 3 seeds
"""
import argparse
import itertools
import json
import time

import numpy as np
from scipy.optimize import differential_evolution

from src.aggregation_fast import (N_CORE, N_RELEASED, classification_metrics, flatten_trees, negative_log_likelihood,
                                  score_trees)
from src.data_io import get_label, read_jsonl
from src.paths import RESULTS_DIR, calibration_trees
from src.tracking import track_emissions

VARIANTS = ("repro", "hf", "k6")
GRID = list(itertools.product(VARIANTS, (N_CORE, N_RELEASED), (0, 1, 2)))
FITS_DIR = RESULTS_DIR / "recalibration" / "fits"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, default="repro")
    parser.add_argument("--n_params", type=int, choices=(N_CORE, N_RELEASED), default=N_CORE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task_id", type=int, choices=range(len(GRID)), help="Overrides the options above")
    args = parser.parse_args()
    if args.task_id is not None:
        args.variant, args.n_params, args.seed = GRID[args.task_id]

    rows = read_jsonl(calibration_trees(args.variant))
    labels = np.array([get_label(row) for row in rows])
    flat = flatten_trees(rows, exact_original=True)
    use_action_weights = args.n_params == N_RELEASED

    start = time.time()
    with track_emissions("recalibration"):
        result = differential_evolution(negative_log_likelihood, bounds=[(0, 1)] * args.n_params,
                                        args=(flat, labels, use_action_weights), seed=args.seed, popsize=15,
                                        maxiter=1000, tol=0.01, updating="deferred")
    metrics = classification_metrics(labels, score_trees(result.x, flat, use_action_weights))

    FITS_DIR.mkdir(parents=True, exist_ok=True)
    path = FITS_DIR / f"{args.variant}_{args.n_params}params_seed{args.seed}"
    np.save(path.with_suffix(".npy"), result.x)
    with open(path.with_suffix(".json"), "w") as f:
        json.dump({"variant": args.variant, "n_params": args.n_params, "seed": args.seed, "nll": float(result.fun),
                   "iterations": int(result.nit), "converged": bool(result.success),
                   "seconds": round(time.time() - start, 1), "calibration_metrics": metrics}, f, indent=2)
    print(f"Saved {path}.npy (calibration F1 {100 * metrics['f1']:.1f})")


if __name__ == "__main__":
    main()
