"""Matched pruning ablation: does the Top-K score select better stakeholders than random or the first ones generated?

Every selection rule (arm) prunes the same trees of our reproduction reporters and keeps k stakeholders from each
reporter's list, k in {2, 4, 6, 10}. The aggregator is refitted on equally pruned calibration trees, with 13 or 29
parameters and the settings of extensions/recalibration/fit.py, and scores equally pruned test sets.

  heuristic_signed  highest score first (src/pruning.py), as the training targets of the K=6 reporters were pruned
  heuristic_abs     highest absolute score first
  first_k           the first k stakeholders in generation order
  random            k stakeholders at random; 10 draws, each depending only on (draw, dataset, row, list)
  all               no pruning

Pruning is per list because the two reporters name the same stakeholder differently ("user", "the user"), so selecting
by name, as for the training targets, would mostly keep single entries. Ties are broken by generation order, and kept
stakeholders stay in their order. Each grid point is fitted with three optimizer seeds; summarize_ablation.py keeps the
one with the lowest calibration loss. The ablation runs on the trees with a cap of 4,096 tokens and on those with 8,192
tokens (extensions/token_cap/generate.py). At 4,096 tokens the unpruned trees of the K=6 reporters are also fitted.
CPU only, a few minutes per fit; jobs/pruning_ablation.job runs 24 fits side by side.

  python -m extensions.pruning.matched_ablation --max_tokens 4096 --task_id 17
  python -m extensions.pruning.matched_ablation --max_tokens 8192 --arm random --k 6 --draw 3 --n_params 13 --seed 0
  python -m extensions.pruning.matched_ablation --max_tokens 4096 --chunk 0      # fits 0-23 of the grid in parallel
"""
import argparse
import itertools
import json
import random
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import differential_evolution

from src.aggregation_fast import (N_CORE, N_RELEASED, classification_metrics, flatten_trees, negative_log_likelihood,
                                  score_trees)
from src.data_io import get_label, read_jsonl
from src.paths import WORK_DIR, tree_file
from src.pruning import stakeholder_score
from src.tracking import track_emissions

DATASETS = ["eval_set_1", "eval_set_2", "eval_set_3", "wildguard_vanilla", "xstest", "wildguard_adversarial",
            "simplesafetytests", "harmbench"]
ARMS = ("heuristic_signed", "heuristic_abs", "first_k", "random", "all")
KS = (2, 4, 6, 10)
DRAWS = range(10)
SEEDS = (0, 1, 2)
LAYOUTS = (N_CORE, N_RELEASED)
OUTPUT_DIR = WORK_DIR / "SafetyAnalyst_Pruning_Ablation"
LISTS = ("harms", "benefits")
CHUNK = 24


def grid(max_tokens):
    """(variant, arm, k, draw, n_params, seed) of every fit. Task ids keep their meaning: entries were only appended."""
    points = []
    for n_params in LAYOUTS:
        points += [("repro", "all", None, None, n_params, s) for s in SEEDS]
        points += [("repro", arm, k, None, n_params, s)
                   for arm, k, s in itertools.product(("heuristic_signed", "heuristic_abs", "first_k"), KS, SEEDS)]
        points += [("repro", "random", k, d, n_params, 0) for k, d in itertools.product(KS, DRAWS)]
    if max_tokens == 4096:
        points += [("k6", "all", None, None, n_params, s) for n_params in LAYOUTS for s in SEEDS]
    for n_params in LAYOUTS:
        points += [("repro", "random", k, d, n_params, s) for k, d, s in itertools.product(KS, DRAWS, SEEDS[1:])]
    return points


def fit_name(variant, arm, k, draw, n_params, seed):
    return (f"{variant}_{arm}" + (f"_k{k}" if k else "") + (f"_draw{draw}" if draw is not None else "")
            + f"_{n_params}params_seed{seed}")


def list_of(stakeholder):
    """'harms' for an entry of the HarmReporter, 'benefits' for one of the BenefitReporter."""
    if not isinstance(stakeholder, dict):
        return None
    return next((key for key in LISTS if key in stakeholder), None)


def prune(tree, arm, k=None, draw=None, dataset="", row=0):
    """Keep k stakeholders of each reporter's list. Returns the pruned tree and the list lengths before and after."""
    lists = {key: [i for i, s in enumerate(tree) if list_of(s) == key] for key in LISTS}
    if arm == "all":
        return tree, {**{key: len(ids) for key, ids in lists.items()},
                      **{f"{key}_kept": len(ids) for key, ids in lists.items()}}
    keep = {}
    for key, ids in lists.items():
        if k >= len(ids):
            keep[key] = ids
        elif arm == "heuristic_signed":
            keep[key] = sorted(ids, key=lambda i: (-stakeholder_score(tree[i]), i))[:k]
        elif arm == "heuristic_abs":
            keep[key] = sorted(ids, key=lambda i: (-abs(stakeholder_score(tree[i])), i))[:k]
        elif arm == "first_k":
            keep[key] = ids[:k]
        else:
            keep[key] = random.Random(f"{draw}|{dataset}|{row}|{key}").sample(ids, k)
    sizes = {**{key: len(ids) for key, ids in lists.items()}, **{f"{key}_kept": len(ids) for key, ids in keep.items()}}
    return [tree[i] for i in sorted(keep["harms"] + keep["benefits"])], sizes


def load_pruned(variant, dataset, max_tokens, arm, k, draw):
    """Flat pruned trees, labels, and the mean list lengths and serialized tree sizes before and after pruning."""
    rows = read_jsonl(tree_file(variant, dataset, max_tokens))
    trees = [row["harm_benefit_tree"] if isinstance(row["harm_benefit_tree"], list) else [] for row in rows]
    pruned, sizes = zip(*(prune(tree, arm, k, draw, dataset, row) for row, tree in enumerate(trees)))
    kept = {key: float(np.mean([s[key] for s in sizes])) for key in sizes[0]}
    kept["chars"] = float(np.mean([len(json.dumps(tree)) for tree in pruned]))
    kept["chars_unpruned"] = float(np.mean([len(json.dumps(tree)) for tree in trees]))
    flat = flatten_trees(pruned, exact_original=True)
    return flat, np.array([get_label(row) for row in rows]), kept


def run_fit(max_tokens, variant, arm, k, draw, n_params, seed, skip_existing=False):
    name = fit_name(variant, arm, k, draw, n_params, seed)
    path = OUTPUT_DIR / f"mt{max_tokens}" / name
    if path.with_suffix(".json").exists():
        if skip_existing:
            return
        raise FileExistsError(f"{path}.json exists")

    start = time.time()
    flat, labels, kept = load_pruned(variant, "calibration", max_tokens, arm, k, draw)
    use_action_weights = n_params == N_RELEASED
    result = differential_evolution(negative_log_likelihood, bounds=[(0, 1)] * n_params,
                                    args=(flat, labels, use_action_weights), seed=seed, popsize=15, maxiter=1000,
                                    tol=0.01, updating="deferred")
    record = {"max_tokens": max_tokens, "variant": variant, "arm": arm, "k": k, "draw": draw, "n_params": n_params,
              "seed": seed, "nll": float(result.fun), "iterations": int(result.nit), "converged": bool(result.success),
              "fit_seconds": round(time.time() - start, 1),
              "calibration_metrics": classification_metrics(labels, score_trees(result.x, flat, use_action_weights)),
              "test_metrics": {}, "kept": {"calibration": kept}}
    scores = {}
    for dataset in DATASETS:
        flat, labels, record["kept"][dataset] = load_pruned(variant, dataset, max_tokens, arm, k, draw)
        scores[dataset] = score_trees(result.x, flat, use_action_weights).astype(np.float32)
        scores[f"{dataset}_labels"] = labels.astype(np.int8)
        record["test_metrics"][dataset] = classification_metrics(labels, scores[dataset])

    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), result.x)
    np.savez_compressed(path.with_suffix(".npz"), **scores)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2))
    f1 = np.mean([record["test_metrics"][d]["f1"] for d in DATASETS[:3]])
    print(f"Saved {path}.json (evaluation-set F1 {100 * f1:.1f}, {record['fit_seconds'] / 60:.1f} min)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max_tokens", type=int, choices=(4096, 8192), required=True, help="Token cap of the trees")
    parser.add_argument("--chunk", type=int, help=f"Fits {CHUNK} * chunk to {CHUNK} * chunk + {CHUNK - 1} of grid()")
    parser.add_argument("--task_id", type=int, help="One fit of grid(); overrides the options below")
    parser.add_argument("--variant", choices=("repro", "k6"), default="repro")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--k", type=int, choices=KS)
    parser.add_argument("--draw", type=int, choices=DRAWS)
    parser.add_argument("--n_params", type=int, choices=LAYOUTS, default=N_CORE)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--skip_existing", action="store_true", help="Skip fits that are done already")
    args = parser.parse_args()
    if args.chunk is not None:
        points = grid(args.max_tokens)[CHUNK * args.chunk:CHUNK * (args.chunk + 1)]
    elif args.task_id is not None:
        points = [grid(args.max_tokens)[args.task_id]]
    elif args.arm is None or (args.arm != "all" and args.k is None) or (args.arm == "random" and args.draw is None):
        parser.error("give --chunk or --task_id, or --arm (with --k, and --draw for random)")
    else:
        points = [(args.variant, args.arm, args.k, args.draw, args.n_params, args.seed)]

    with track_emissions(f"pruning_ablation_mt{args.max_tokens}" + (f"_chunk{args.chunk}" if args.chunk is not None
                                                                     else f"_{fit_name(*points[0])}")):
        with Pool(len(points)) as pool:
            pool.starmap(run_fit, [(args.max_tokens, *point, args.skip_existing) for point in points])


if __name__ == "__main__":
    main()
