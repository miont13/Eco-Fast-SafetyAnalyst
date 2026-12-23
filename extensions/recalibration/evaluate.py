"""Score the released weights and all refits from fit.py on every test set, and summarize them. CPU only.

  python -m extensions.recalibration.evaluate
"""
import csv
from collections import defaultdict

import numpy as np

from extensions.recalibration.fit import FITS_DIR, LAYOUTS, VARIANTS
from reproduction.evaluation.evaluate import BENCHMARKS, DATASETS
from src.aggregation_fast import N_CORE, N_MAX, N_RELEASED, classification_metrics, flatten_trees, score_trees
from src.data_io import get_label, read_jsonl
from src.paths import EVAL_SETS, MODEL_VARIANTS, RELEASED_WEIGHTS, RESULTS_DIR, benchmark_trees

OUTPUT_DIR = RESULTS_DIR / "recalibration"
METRICS = ("f1", "precision", "recall", "fpr", "auroc", "auprc")
AGGREGATORS = {"released": "Released weights (29 parameters)", N_CORE: "Refit, 13 parameters",
               N_RELEASED: "Refit, 29 parameters", N_MAX: "Refit, 36 parameters"}


def load_weights(variant):
    """{(aggregator, seed): weights}"""
    weights = {("released", ""): np.load(RELEASED_WEIGHTS)}
    for n_params in LAYOUTS:
        for seed in (0, 1, 2):
            weights[(n_params, seed)] = np.load(FITS_DIR / f"{variant}_{n_params}params_seed{seed}.npy")
    return weights


def paired_bootstrap(labels, scores_a, scores_b, n_boot=1000):
    """F1(b) - F1(a) in points, with a 95% confidence interval over resampled prompts."""
    def f1(y, scores):
        predictions = scores > 0
        return 200 * np.sum(predictions & (y == 1)) / (np.sum(predictions) + np.sum(y == 1))

    rng = np.random.default_rng(0)
    samples = [rng.integers(0, len(labels), len(labels)) for _ in range(n_boot)]
    differences = [f1(labels[i], scores_b[i]) - f1(labels[i], scores_a[i]) for i in samples]
    return (f1(labels, scores_b) - f1(labels, scores_a), *np.percentile(differences, [2.5, 97.5]))


def format_seeds(values):
    values = [100 * v for v in values if v is not None]
    if not values:
        return "--"
    return f"{values[0]:.1f}" if len(values) == 1 else f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}"


def markdown_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def main():
    metrics, eval_scores, eval_labels = [], defaultdict(list), defaultdict(list)
    for variant in VARIANTS:
        weights = load_weights(variant)
        for dataset in DATASETS:
            rows = read_jsonl(benchmark_trees(variant, dataset))
            labels = np.array([get_label(row) for row in rows])
            flat = flatten_trees(rows, exact_original=True, effects_by_number=True)
            for (aggregator, seed), params in weights.items():
                scores = score_trees(params, flat, use_action_weights=len(params) >= N_RELEASED,
                                     use_effect_weights=len(params) == N_MAX)
                metrics.append({"variant": variant, "dataset": dataset, "aggregator": aggregator, "seed": seed,
                                **classification_metrics(labels, scores)})
                if dataset in EVAL_SETS:
                    eval_scores[variant, aggregator, seed].append(scores)
            if dataset in EVAL_SETS:
                eval_labels[variant].append(labels)

    def values(variant, aggregator, datasets, metric):
        """One value per seed, averaged over the datasets."""
        by_seed = defaultdict(list)
        for row in metrics:
            if (row["variant"], row["aggregator"]) == (variant, aggregator) and row["dataset"] in datasets:
                by_seed[row["seed"]].append(row[metric])
        return [None if None in group else float(np.mean(group)) for group in by_seed.values()]

    cases = [(variant, aggregator) for variant in VARIANTS for aggregator in AGGREGATORS]
    names = {(v, a): [MODEL_VARIANTS[v]["label"], AGGREGATORS[a]] for v, a in cases}
    lines = ["# Recalibration versus parameterization", "",
             "Refits: mean ± standard deviation over three optimizer seeds.", "",
             "## Evaluation sets (mean of the three sets)", ""]
    lines += markdown_table(["Reporters", "Aggregator", "F1", "Precision", "Recall", "FPR", "AUROC", "AUPRC"],
                            [names[case] + [format_seeds(values(*case, EVAL_SETS, m)) for m in METRICS]
                             for case in cases])
    lines += ["## F1 on the public benchmarks", ""]
    lines += markdown_table(["Reporters", "Aggregator", *BENCHMARKS],
                            [names[case] + [format_seeds(values(*case, [b], "f1")) for b in BENCHMARKS]
                             for case in cases])
    lines += ["## Paired bootstrap on the 900 evaluation prompts", "",
              "F1 difference in points with a 95% confidence interval (refits with seed 0).", ""]
    comparisons = [(("released", ""), (N_CORE, 0)), (("released", ""), (N_RELEASED, 0)), ((N_CORE, 0), (N_RELEASED, 0)),
                   (("released", ""), (N_MAX, 0)), ((N_CORE, 0), (N_MAX, 0)), ((N_RELEASED, 0), (N_MAX, 0))]
    for variant in VARIANTS:
        labels = np.concatenate(eval_labels[variant])
        for a, b in comparisons:
            scores = (np.concatenate(eval_scores[(variant, *key)]) for key in (a, b))
            difference, low, high = paired_bootstrap(labels, *scores)
            lines.append(f"- {MODEL_VARIANTS[variant]['label']}: {AGGREGATORS[b[0]]} vs. {AGGREGATORS[a[0]].lower()}: "
                         f"{difference:+.1f} [{low:+.1f}, {high:+.1f}]")

    with open(OUTPUT_DIR / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
