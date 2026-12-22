"""Stability of the refit aggregation weights: 5-fold cross-validation and bootstrap resampling.

  python -m extensions.stability.bootstrap
"""
import argparse
import json

import numpy as np
from sklearn.model_selection import KFold

from src.aggregation_fast import (N_CORE, PARAMETER_NAMES, classification_metrics, fit_weights, flatten_trees,
                                  negative_log_likelihood, score_trees, select_trees)
from src.data_io import get_label, read_jsonl
from src.paths import RESULTS_DIR, calibration_trees
from src.tracking import track_emissions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="repro", help="Model variant whose calibration trees are used")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--n_bootstrap", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_jsonl(calibration_trees(args.variant))
    labels = np.array([get_label(row) for row in rows])
    flat = flatten_trees(rows)

    cv_weights, cv_metrics = [], []
    folds = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed).split(rows)
    for fold, (train, val) in enumerate(folds):
        weights = fit_weights(select_trees(flat, train), labels[train], seed=args.seed + fold)
        val_flat = select_trees(flat, val)
        metrics = classification_metrics(labels[val], score_trees(weights, val_flat))
        cv_weights.append(weights)
        cv_metrics.append({
            "fold": fold,
            "val_nllh": float(negative_log_likelihood(weights, val_flat, labels[val])),
            **{f"val_{name}": metrics[name] for name in ("f1", "auroc", "auprc")},
        })
        print(f"Fold {fold + 1}/{args.n_splits}: F1 = {100 * metrics['f1']:.1f}")

    rng = np.random.RandomState(args.seed)
    bootstrap_weights = []
    for i in range(args.n_bootstrap):
        sample = rng.choice(len(labels), size=len(labels), replace=True)
        bootstrap_weights.append(fit_weights(select_trees(flat, sample), labels[sample], seed=args.seed + i))
        print(f"Bootstrap {i + 1}/{args.n_bootstrap}")

    active = np.array(bootstrap_weights)[:, :N_CORE]
    summary = {
        "cv_metrics": cv_metrics,
        "cv_metrics_mean": {key: float(np.mean([m[key] for m in cv_metrics])) for key in cv_metrics[0] if key != "fold"},
        "bootstrap_stats": {
            name: {stat: float(getattr(np, stat)(values)) for stat in ("mean", "median", "std", "min", "max")}
            for name, values in zip(PARAMETER_NAMES, active.T)
        },
    }
    output_dir = RESULTS_DIR / "stability"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "stability_results.npz", cv_weights=cv_weights, bootstrap_weights=bootstrap_weights)
    with open(output_dir / "stability_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    with track_emissions("aggregation_stability"):
        main()
