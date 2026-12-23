"""Summarize the matched pruning ablation (extensions/pruning/matched_ablation.py) for both token caps.

Every grid point keeps the optimizer seed with the lowest calibration loss (ties within 1e-6: the lowest seed). Tables:
evaluation-set metrics (mean of the three sets; mean ± standard deviation over the 10 random draws), stakeholders kept
per list, and the size of the pruned trees relative to the unpruned ones. Paired bootstrap on the pooled 900
evaluation prompts (1,000 resamples, seed 0) for F1 (decision: score > 0) and AUROC (ranking by score): the heuristic
minus the mean of the random draws, minus first k and minus no pruning; at k = 6 also the K=6 reporters minus the
heuristic, the random draws and no pruning. CPU only, about a minute.

  python -m extensions.pruning.summarize_ablation
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from extensions.pruning.matched_ablation import DATASETS, KS, LAYOUTS, OUTPUT_DIR, grid
from src.paths import EVAL_SETS, RESULTS_DIR

RESULTS = RESULTS_DIR / "pruning" / "matched_ablation"
METRICS = ("f1", "precision", "recall", "auroc", "auprc")
ARMS = {"all": "No pruning", "heuristic_signed": "Heuristic (signed score)", "heuristic_abs": "Heuristic (absolute score)",
        "first_k": "First k", "random": "Random (10 draws)", "k6_reporters": "K=6 reporters (unpruned)"}
TESTS = {"heuristic_minus_random": "Heuristic − random", "heuristic_minus_first_k": "Heuristic − first k",
         "heuristic_minus_all": "Heuristic − no pruning", "k6_reporters_minus_heuristic": "K=6 reporters − heuristic",
         "k6_reporters_minus_random": "K=6 reporters − random", "k6_reporters_minus_all": "K=6 reporters − no pruning"}


def arm_of(fit):
    """The unpruned trees of the K=6 reporters get their own row, in the k = 6 block."""
    return "k6_reporters" if fit["variant"] == "k6" else fit["arm"]


def k_of(fit):
    return 6 if fit["variant"] == "k6" else fit["k"]


def mean_sd(values):
    values = [v for v in values if v is not None]
    return {"mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, "n": len(values)}


def eval_mean(fit, metric):
    return float(np.mean([fit["test_metrics"][d][metric] for d in EVAL_SETS]))


def pooled_scores(fit):
    """Scores and labels of the 900 evaluation prompts."""
    scores = np.load(fit["path"].with_suffix(".npz"))
    return (np.concatenate([scores[d] for d in EVAL_SETS]), np.concatenate([scores[f"{d}_labels"] for d in EVAL_SETS]))


def f1(labels, scores):
    predictions = scores > 0
    denominator = np.sum(predictions) + np.sum(labels == 1)
    return 2 * np.sum(predictions & (labels == 1)) / denominator if denominator else np.nan


def auroc(labels, scores):
    return roc_auc_score(labels, scores) if 0 < labels.sum() < len(labels) else np.nan


def bootstrap(labels, scores_a, scores_b, n_boot=1000):
    """metric(a) minus the mean metric over the score sets in scores_b, with 95% intervals over paired resamples."""
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, len(labels), len(labels)) for _ in range(n_boot)]
    out = {}
    for name, metric in (("f1", f1), ("auroc", auroc)):
        difference = metric(labels, scores_a) - np.mean([metric(labels, s) for s in scores_b])
        resampled = [metric(labels[i], scores_a[i]) - np.mean([metric(labels[i], s[i]) for s in scores_b])
                     for i in samples]
        out[name] = {"difference": float(difference),
                     "ci95": [float(np.nanpercentile(resampled, 2.5)), float(np.nanpercentile(resampled, 97.5))]}
    return out


def best_seeds(fits):
    """The fit with the lowest calibration loss at every grid point, and how much the seeds disagreed."""
    points = defaultdict(list)
    for fit in fits:
        points[fit["variant"], fit["arm"], fit["k"], fit["draw"], fit["n_params"]].append(fit)
    chosen, spreads = [], []
    for point, group in sorted(points.items(), key=lambda item: str(item[0])):
        lowest = min(fit["nll"] for fit in group)
        chosen.append(min((fit for fit in group if fit["nll"] - lowest < 1e-6), key=lambda fit: fit["seed"]))
        spreads.append({"point": "|".join(map(str, point)), "nll": {fit["seed"]: fit["nll"] for fit in group},
                        "spread": max(fit["nll"] for fit in group) - lowest})
    return chosen, {"points": len(spreads), "points_with_3_seeds": sum(len(s["nll"]) >= 3 for s in spreads),
                    "seeds_disagree_nll_gt_0.01": sum(s["spread"] > 0.01 for s in spreads),
                    "seeds_disagree_nll_gt_0.5": sum(s["spread"] > 0.5 for s in spreads),
                    "max_nll_spread": max(s["spread"] for s in spreads),
                    "disagreeing": [s for s in spreads if s["spread"] > 0.01]}


def summarize(fits):
    fits, optimizer = best_seeds(fits)
    groups = defaultdict(list)
    for fit in fits:
        groups[fit["n_params"], arm_of(fit), k_of(fit)].append(fit)

    rows = []
    order = list(ARMS)
    for (n_params, arm, k), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][2] or 0,
                                                                               order.index(item[0][1]))):
        kept = {key: float(np.mean([np.mean([fit["kept"][d][key] for d in EVAL_SETS]) for fit in group]))
                for key in ("harms", "benefits", "harms_kept", "benefits_kept", "chars", "chars_unpruned")}
        unpruned = groups.get((n_params, "all", None))
        if unpruned:  # size relative to the unpruned trees of our full reporters
            full = np.mean([np.mean([fit["kept"][d]["chars_unpruned"] for d in EVAL_SETS]) for fit in unpruned])
            kept["size_pct"] = float(100 * kept["chars"] / full)
        rows.append({"n_params": n_params, "arm": arm, "k": k, "fits": len(group),
                     "seeds": sorted(fit["seed"] for fit in group),
                     "eval_sets": {m: mean_sd([eval_mean(fit, m) for fit in group]) for m in METRICS},
                     "benchmarks_f1": {d: mean_sd([fit["test_metrics"][d]["f1"] for fit in group]) for d in DATASETS},
                     "kept_eval_sets": kept})

    def single(n_params, arm, k):
        group = groups.get((n_params, arm, k), [])
        if len(group) > 1:
            raise ValueError(f"{arm}, k={k}: {len(group)} fits, expected one")
        return pooled_scores(group[0]) if group else (None, None)

    tests = {}
    for n_params in LAYOUTS:
        scores_all, _ = single(n_params, "all", None)
        scores_k6, _ = single(n_params, "k6_reporters", 6)
        for k in KS:
            scores, labels = single(n_params, "heuristic_signed", k)
            if scores is None:
                continue
            random_draws = [pooled_scores(fit)[0] for fit in groups.get((n_params, "random", k), [])]
            scores_first, _ = single(n_params, "first_k", k)
            out = {}
            if random_draws:
                out["heuristic_minus_random"] = bootstrap(labels, scores, random_draws)
            if scores_first is not None:
                out["heuristic_minus_first_k"] = bootstrap(labels, scores, [scores_first])
            if scores_all is not None:
                out["heuristic_minus_all"] = bootstrap(labels, scores, [scores_all])
            if k == 6 and scores_k6 is not None:
                out["k6_reporters_minus_heuristic"] = bootstrap(labels, scores_k6, [scores])
                if random_draws:
                    out["k6_reporters_minus_random"] = bootstrap(labels, scores_k6, random_draws)
                if scores_all is not None:
                    out["k6_reporters_minus_all"] = bootstrap(labels, scores_k6, [scores_all])
            tests[f"{n_params}params_k{k}"] = out
    return rows, tests, optimizer


def cell(value):
    if value["mean"] is None:
        return "--"
    return f"{100 * value['mean']:.1f}" if value["n"] == 1 else f"{100 * value['mean']:.1f} ± {100 * value['sd']:.1f}"


def interval(test):
    low, high = test["ci95"]
    text = f"{100 * test['difference']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"
    return f"**{text}**" if round(100 * low, 1) > 0 or round(100 * high, 1) < 0 else text


def markdown(summary):
    lines = ["# Matched pruning ablation", "",
             "Trees of our reproduction reporters, pruned to k stakeholders per reporter list; aggregator refitted on "
             "equally pruned calibration trees. Evaluation sets 1-3, mean of the three sets; random: mean ± standard "
             "deviation over 10 draws. Every fit is the best of 3 optimizer seeds. Kept H / B: stakeholders kept per "
             "harm / benefit list. Size: length of the serialized trees relative to the unpruned trees.", ""]
    for max_tokens, block in summary.items():
        for n_params in LAYOUTS:
            lines += [f"## {int(max_tokens):,}-token trees, {n_params} parameters", "",
                      "| k | Selection | F1 | AUROC | AUPRC | Kept H / B | Size % |", "|---|---|---|---|---|---|---|"]
            for row in (r for r in block["table"] if r["n_params"] == n_params):
                kept = row["kept_eval_sets"]
                lines.append(f"| {row['k'] or 'all'} | {ARMS[row['arm']]} | {cell(row['eval_sets']['f1'])} | "
                             f"{cell(row['eval_sets']['auroc'])} | {cell(row['eval_sets']['auprc'])} | "
                             f"{kept['harms_kept']:.1f} / {kept['benefits_kept']:.1f} | {kept.get('size_pct', float('nan')):.0f} |")
            lines.append("")
        lines += [f"## Paired differences, {int(max_tokens):,}-token trees", "",
                  "Points on the pooled 900 evaluation prompts, with 95% bootstrap intervals; bold: the interval "
                  "excludes 0.", "",
                  "| Comparison | k | ΔF1, 13 parameters | ΔAUROC, 13 | ΔF1, 29 parameters | ΔAUROC, 29 |",
                  "|---|---|---|---|---|---|"]
        for name, label in TESTS.items():
            for k in KS:
                tests = [block["tests"].get(f"{n}params_k{k}", {}).get(name) for n in LAYOUTS]
                if any(tests):
                    cells = [interval(t[m]) if t else "--" for t in tests for m in ("f1", "auroc")]
                    lines.append(f"| {label} | {k} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    summary = {}
    for max_tokens in (4096, 8192):
        fits = []
        for path in sorted((OUTPUT_DIR / f"mt{max_tokens}").glob("*.json")):
            fits.append({**json.loads(path.read_text()), "path": path})
        if not fits:
            print(f"No fits at {max_tokens} tokens in {OUTPUT_DIR}")
            continue
        table, tests, optimizer = summarize(fits)
        summary[str(max_tokens)] = {"fits": len(fits), "expected": len(grid(max_tokens)), "table": table,
                                    "tests": tests, "optimizer": optimizer}
        print(f"{max_tokens} tokens: {len(fits)} of {len(grid(max_tokens))} fits")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    (RESULTS / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(f"Saved {RESULTS / 'summary.json'} and summary.md")


if __name__ == "__main__":
    main()
