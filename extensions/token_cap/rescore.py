"""Does the token cap explain why the released weights fail on our reproduction reporters' trees?

Scores the same prompts with trees generated at 4,096 and at 8,192 tokens (extensions/token_cap/generate.py), with the
released weights, the refits on the 4,096-token calibration trees (extensions/recalibration/fit.py) and the refits on
the 8,192-token calibration trees (the no-pruning fits of extensions/pruning/matched_ablation.py). Refits: the seed with
the lowest calibration loss. Paired bootstrap on the pooled 900 evaluation prompts for F1 and AUROC. Also reports how
often the kept outputs of the 8,192-token trees reached the cap. CPU only, about a minute.

  python -m extensions.token_cap.rescore
"""
import json
from collections import Counter

import numpy as np

from extensions.pruning.matched_ablation import DATASETS, OUTPUT_DIR as ABLATION_DIR, fit_name
from extensions.pruning.summarize_ablation import bootstrap
from extensions.recalibration.fit import FITS_DIR, best_fit
from src.aggregation_fast import N_CORE, N_RELEASED, classification_metrics, flatten_trees, score_trees
from src.data_io import get_label, read_jsonl
from src.paths import EVAL_SETS, RELEASED_WEIGHTS, RESULTS_DIR, tree_file

CAPS = (4096, 8192)
METRICS = ("f1", "precision", "recall", "fpr", "auroc", "auprc")
WEIGHTS = {"released": "Released weights", "refit13": "Refit, 13 parameters", "refit29": "Refit, 29 parameters",
           "refit13_8192": "Refit on 8,192-token trees, 13 parameters",
           "refit29_8192": "Refit on 8,192-token trees, 29 parameters"}
OUTPUT_DIR = RESULTS_DIR / "token_cap"


def load_weights():
    """{name: (weights, file)}; refits with the seed of the lowest calibration loss."""
    weights = {"released": (np.load(RELEASED_WEIGHTS), RELEASED_WEIGHTS.name)}
    for n_params in (N_CORE, N_RELEASED):
        params, record = best_fit("repro", n_params)
        weights[f"refit{n_params}"] = (params, f"{FITS_DIR.name}/repro_{n_params}params_seed{record['seed']}.npy")
        records = {seed: ABLATION_DIR / "mt8192" / fit_name("repro", "all", None, None, n_params, seed)
                   for seed in (0, 1, 2)}
        nll = {seed: json.loads(path.with_suffix(".json").read_text())["nll"] for seed, path in records.items()}
        seed = min(s for s in nll if nll[s] - min(nll.values()) < 1e-6)
        weights[f"refit{n_params}_8192"] = (np.load(records[seed].with_suffix(".npy")), f"{records[seed].name}.npy")
    return weights


def generation_stats(rows):
    """Kept outputs per reporter: how many reached the cap, were invalid after retries or were regenerations."""
    stats = {}
    for reporter in ("harm", "benefit"):
        kept = [row["generation"][reporter] for row in rows if "generation" in row]
        stats[reporter] = {"outputs": len(kept), "at_cap": sum(g["finish_reason"] == "length" for g in kept),
                           "invalid": sum(not g["tree_valid"] for g in kept),
                           "regenerated": sum(g["pass"] > 0 for g in kept)}
    return stats


def main():
    weights = load_weights()
    result = {"weights": {name: path for name, (_, path) in weights.items()}, "metrics": {}, "eval_sets": {},
              "leaves_per_tree": {}, "generation": {}, "tests": {}}
    scores, labels = {}, {}
    for cap in CAPS:
        cap_key = str(cap)
        result["metrics"][cap_key], result["leaves_per_tree"][cap_key] = {}, {}
        for dataset in ["calibration", *DATASETS]:
            rows = read_jsonl(tree_file("repro", dataset, cap))
            # every leaf, also those with labels outside the taxonomy
            result["leaves_per_tree"][cap_key][dataset] = len(flatten_trees(rows)["tree"]) / len(rows)
            if cap == 8192:
                result["generation"][dataset] = generation_stats(rows)
            if dataset == "calibration":
                continue
            flat = flatten_trees(rows, exact_original=True)
            labels[cap, dataset] = np.array([get_label(row) for row in rows])
            result["metrics"][cap_key][dataset] = {}
            for name, (params, _) in weights.items():
                scores[cap, dataset, name] = score_trees(params, flat, use_action_weights=len(params) == N_RELEASED)
                result["metrics"][cap_key][dataset][name] = classification_metrics(labels[cap, dataset],
                                                                                   scores[cap, dataset, name])
        result["eval_sets"][cap_key] = {name: {m: float(np.mean([result["metrics"][cap_key][d][name][m]
                                                                  for d in EVAL_SETS])) for m in METRICS}
                                        for name in weights}

    def pooled(cap, name):
        return np.concatenate([scores[cap, d, name] for d in EVAL_SETS])

    eval_labels = np.concatenate([labels[4096, d] for d in EVAL_SETS])
    if not np.array_equal(eval_labels, np.concatenate([labels[8192, d] for d in EVAL_SETS])):
        raise ValueError("The trees at the two caps are not for the same prompts")
    for name in weights:
        result["tests"][f"{name}: 8192 - 4096"] = bootstrap(eval_labels, pooled(8192, name), [pooled(4096, name)])
    for name in [n for n in weights if n != "released"]:
        result["tests"][f"8192: {name} - released"] = bootstrap(eval_labels, pooled(8192, name),
                                                               [pooled(8192, "released")])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(result, indent=2))
    (OUTPUT_DIR / "summary.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))


def markdown(result):
    lines = ["# Released weights and refits on trees with 4,096 and 8,192 tokens", "",
             "Our reproduction reporters' trees for the same prompts. Evaluation sets 1-3, mean of the three sets.", "",
             "| Tokens | Weights | F1 | Precision | Recall | FPR | AUROC | AUPRC |", "|---|---|---|---|---|---|---|---|"]
    for cap in CAPS:
        for name, values in result["eval_sets"][str(cap)].items():
            lines.append(f"| {cap:,} | {WEIGHTS[name]} | " + " | ".join(f"{100 * values[m]:.1f}" for m in METRICS) + " |")
    leaves = {cap: np.mean([result["leaves_per_tree"][str(cap)][d] for d in EVAL_SETS]) for cap in CAPS}
    lines += ["", "Leaves per tree on the evaluation sets: " + ", ".join(f"{leaves[c]:.0f} at {c:,} tokens" for c in CAPS)
              + ".", "", "## Paired bootstrap on the 900 evaluation prompts", "",
              "Difference in points with a 95% confidence interval.", ""]
    for name, test in result["tests"].items():
        lines.append("- " + name + ": " + ", ".join(
            f"{label} {100 * test[m]['difference']:+.1f} [{100 * test[m]['ci95'][0]:+.1f}, {100 * test[m]['ci95'][1]:+.1f}]"
            for m, label in (("f1", "F1"), ("auroc", "AUROC"))))
    totals = {reporter: Counter() for reporter in ("harm", "benefit")}
    for stats in result["generation"].values():
        for reporter, values in stats.items():
            totals[reporter].update(values)
    if all(t["outputs"] for t in totals.values()):
        lines += ["", "## The 8,192-token trees", "",
                  "Kept outputs (after regeneration) that reached the cap, over the calibration set and all test sets: "
                  + ", ".join(f"{reporter} {100 * t['at_cap'] / t['outputs']:.0f}%" for reporter, t in totals.items())
                  + ". Invalid after five regenerations: "
                  + ", ".join(f"{t['invalid']} {reporter}" for reporter, t in totals.items()) + f" of "
                  f"{totals['harm']['outputs']:,} trees."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
