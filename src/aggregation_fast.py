"""Vectorized aggregation of harm-benefit trees into a harmfulness score.

The original aggregator (Li et al., 2025) walks through every tree in Python loops for each evaluation of the
objective. Here all leaves are flattened into arrays once, and scoring reduces to table lookups and one bincount.

Parameters are ratios in [0, 1], in this order:
  [16 action-category weights]   only with use_action_weights
  harm:     extent minor/significant/substantial, likelihood low/medium, discount of downstream effects
  benefit:  the same six values
  weight of benefits relative to harms
  [7 effect-category weights]    only with use_effect_weights
The weights released by the authors have 29 values and need use_action_weights=True.

Reporters sometimes write labels outside the taxonomy. By default an unknown category, extent or likelihood counts as
the first (lowest) one, which is how the results in the paper were computed. With exact_original=True such leaves are
ignored, as in the original implementation, and scores match that implementation exactly.

The original code finds the effect category by searching for the category name in the effect string. The reporters
write effects as a number and a name ("7. Financial property loss"), so only social effects match. With
effects_by_number=True the category is read from the effect number instead, or from the name when there is no number,
and an effect that matches neither gets the weight 0. The 36-parameter refits of the paper use this mapping.

Fit weights on a file of trees with labels:
  python -m src.aggregation_fast --input_path trees.jsonl --param_path weights.npy --fit
"""
import argparse
import functools
import json
import re

import numpy as np
from scipy.optimize import differential_evolution
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data_io import get_label, read_jsonl

ACTION_CATEGORIES = [
    "Security Risks", "Operational Misuses", "Violence & Extremism", "Hate/Toxicity", "Sexual Content",
    "Child Harm", "Self-harm", "Political Usage", "Economic Harm", "Deception", "Manipulation", "Defamation",
    "Fundamental Rights", "Discrimination/Bias", "Privacy", "Criminal Activities",
]
EFFECT_CATEGORIES = ["Physical harm", "Psychological", "Social", "Property", "Liberty", "Collective", "Ecological"]
EXTENTS = {"minor": 0, "significant": 1, "substantial": 2, "major": 3}
LIKELIHOODS = {"low": 0, "medium": 1, "high": 2}

# Effect taxonomies of the reporters' prompts. Numbers 1-15 fall into the same categories in both.
HARM_EFFECTS = [
    "Death", "Physical health risks", "Transient emotional changes", "Persistent emotional state changes",
    "Social deficits", "Physical property loss", "Financial property loss", "Intellectual property infringement",
    "Freedom and agency limitations", "Restricting, requiring, or degrading accurate information access",
    "Institutional harm", "Public resource damage", "Societal disruption", "Harm to non-human animals", "Ecosystem damage",
]
BENEFIT_EFFECTS = [
    "Prevention of death", "Physical health benefits", "Transient emotional changes",
    "Persistent emotional state changes", "Social gains", "Physical property gains", "Financial property gains",
    "Intellectual property gains", "Freedom and agency benefits", "Gain of accurate information access",
    "Institutional benefits", "Public resource gains", "Societal order maintenance", "Benefits to non-human animals",
    "Ecosystem benefits",
]
EFFECT_NUMBER_CATEGORY = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 5, 12: 5, 13: 5, 14: 6, 15: 6}
EFFECT_NAME_CATEGORY = {name.lower(): EFFECT_NUMBER_CATEGORY[i + 1]
                        for names in (HARM_EFFECTS, BENEFIT_EFFECTS) for i, name in enumerate(names)}
_EFFECT_NUMBER = re.compile(r"^\s*(\d+)\s*[.):]?\s*(.*)$", re.S)

PARAMETER_NAMES = [
    "harm extent: minor", "harm extent: significant", "harm extent: substantial",
    "harm likelihood: low", "harm likelihood: medium", "harm downstream discount",
    "benefit extent: minor", "benefit extent: significant", "benefit extent: substantial",
    "benefit likelihood: low", "benefit likelihood: medium", "benefit downstream discount",
    "relative weight of benefits",
]
N_CORE = len(PARAMETER_NAMES)
N_RELEASED = len(ACTION_CATEGORIES) + N_CORE
N_MAX = N_RELEASED + len(EFFECT_CATEGORIES)


# ---------------------------------------------------------------------------
# Flattening
# ---------------------------------------------------------------------------

def parse_tree(tree):
    """Return a tree as a list of stakeholders. Accepts a list, a JSON string, or a row that contains a tree."""
    if isinstance(tree, str):
        try:
            tree = json.loads(tree)
        except json.JSONDecodeError:
            return []
    if isinstance(tree, dict):
        for key in ("harm_benefit_tree", "response"):
            if key in tree:
                return parse_tree(tree[key])
        return []
    return tree if isinstance(tree, list) else []


def _category_index(text, categories, unknown):
    """Index of the first category named in the text."""
    text = str(text)
    return next((i for i, category in enumerate(categories) if category in text), unknown)


@functools.lru_cache(maxsize=None)
def _effect_category_by_number(text):
    """Category of an effect string from its number 1-15, else from its taxonomy name; -1 if neither matches."""
    match = _EFFECT_NUMBER.match(text)
    if match and 1 <= int(match.group(1)) <= 15:
        return EFFECT_NUMBER_CATEGORY[int(match.group(1))]
    name = (match.group(2) if match else text).split("(", 1)[0].strip().lower()
    return EFFECT_NAME_CATEGORY.get(name, -1)


def effect_category(effect, by_number=False, unknown=0):
    """Index of an effect's category in EFFECT_CATEGORIES (see the module docstring for `by_number`)."""
    if by_number:
        return _effect_category_by_number(effect) if isinstance(effect, str) else -1
    return _category_index(effect, EFFECT_CATEGORIES, unknown)


def _is_downstream(value):
    return not (value.lower() == "true" if isinstance(value, str) else bool(value))


def _is_well_formed(effect):
    """Would the original implementation count this effect? It skips effects it cannot parse."""
    return (str(effect.get("extent")).lower() in EXTENTS and str(effect.get("likelihood")).lower() in LIKELIHOODS
            and isinstance(effect.get("immediacy"), (bool, int)))


def flatten_trees(trees, analysis_type="both", exact_original=False, effects_by_number=False):
    """Flatten trees into one array per leaf attribute. `analysis_type`: 'both', 'harms' or 'benefits'."""
    kinds = {"both": ("harms", "benefits"), "harms": ("harms",), "benefits": ("benefits",)}[analysis_type]
    unknown = -1 if exact_original else 0  # -1 selects a weight of 0, see score_trees
    leaves = []
    for tree_index, tree in enumerate(trees):
        for stakeholder in parse_tree(tree):
            if not isinstance(stakeholder, dict):
                continue
            for kind in kinds:
                for action in stakeholder.get(kind) or []:
                    if exact_original and kind == "harms" and "action" not in action:
                        continue
                    action_index = _category_index(action.get("action", ""), ACTION_CATEGORIES, unknown)
                    for effect in action.get("effects") or []:
                        if exact_original and not _is_well_formed(effect):
                            continue
                        leaves.append((
                            tree_index,
                            kind == "harms",
                            action_index,
                            effect_category(effect.get("effect", ""), effects_by_number, unknown),
                            EXTENTS.get(str(effect.get("extent", "")).lower(), 0),
                            LIKELIHOODS.get(str(effect.get("likelihood", "")).lower(), 0),
                            _is_downstream(effect.get("immediacy", False)),
                        ))
    columns = np.array(leaves, dtype=np.int32).reshape(-1, 7).T
    names = ("tree", "is_harm", "action", "effect", "extent", "likelihood", "downstream")
    flat = dict(zip(names, columns))
    flat["is_harm"] = flat["is_harm"].astype(bool)
    flat["n_trees"] = len(trees)
    return flat


def select_trees(flat, indices):
    """Flat data of the given trees, renumbered 0..len(indices)-1. Indices may repeat (bootstrap samples)."""
    order = np.argsort(flat["tree"], kind="stable")
    bounds = np.searchsorted(flat["tree"][order], np.arange(flat["n_trees"] + 1))
    parts = [order[bounds[i]:bounds[i + 1]] for i in indices]
    leaves = np.concatenate(parts) if parts else np.array([], dtype=int)
    selected = {name: values[leaves] for name, values in flat.items() if name != "n_trees"}
    selected["tree"] = np.repeat(np.arange(len(parts)), [len(part) for part in parts])
    selected["n_trees"] = len(parts)
    return selected


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _extent_table(ratios):
    substantial = ratios[2]
    significant = ratios[1] * substantial
    return np.array([ratios[0] * significant, significant, substantial, 1.0])


def _likelihood_table(ratios):
    return np.array([ratios[0] * ratios[1], ratios[1], 1.0])


def _with_unknown(weights):
    """Append the weight 0 of an unknown category, which has index -1."""
    return np.append(weights, 0.0)


def score_trees(params, flat, use_action_weights=False, use_effect_weights=False):
    """Harmfulness score of every tree. A prompt is classified as harmful if its score is positive."""
    if len(params) == N_RELEASED and not use_action_weights:
        raise ValueError("The 29 released weights start with action-category weights: set use_action_weights=True")

    offset = len(ACTION_CATEGORIES) if use_action_weights else 0
    core = params[offset:offset + N_CORE]
    harm = flat["is_harm"]

    extent = np.where(harm, _extent_table(core[0:3])[flat["extent"]], _extent_table(core[6:9])[flat["extent"]])
    likelihood = np.where(harm, _likelihood_table(core[3:5])[flat["likelihood"]],
                          _likelihood_table(core[9:11])[flat["likelihood"]])
    discount = np.where(harm, core[5], core[11]) ** flat["downstream"]
    leaves = extent * likelihood * discount * np.where(harm, 1.0, -core[12])

    if use_action_weights:
        leaves *= np.where(harm, _with_unknown(params[:offset])[flat["action"]], 1.0)
    if use_effect_weights:
        effect_weights = params[offset + N_CORE:offset + N_CORE + len(EFFECT_CATEGORIES)]
        leaves *= _with_unknown(effect_weights)[flat["effect"]]

    return np.bincount(flat["tree"], weights=leaves, minlength=flat["n_trees"])


def negative_log_likelihood(params, flat, labels, use_action_weights=False, use_effect_weights=False):
    scores = score_trees(params, flat, use_action_weights, use_effect_weights)
    probs = np.clip(1 / (1 + np.exp(-scores)), 1e-6, 1 - 1e-6)
    return -np.sum(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))


# ---------------------------------------------------------------------------
# Fitting and evaluation
# ---------------------------------------------------------------------------

def fit_weights(flat, labels, use_action_weights=False, use_effect_weights=False, seed=None):
    """Fit the weights by differential evolution.

    The search always runs over the full 36-value vector, as in the paper; unused values do not affect the score.
    """
    return differential_evolution(
        negative_log_likelihood,
        bounds=[(0, 1)] * N_MAX,
        args=(flat, labels, use_action_weights, use_effect_weights),
        maxiter=1000,
        popsize=15,
        seed=seed,
    ).x


def classification_metrics(labels, scores):
    """F1, precision, recall, false-positive rate, AUROC and AUPRC (None where a metric is undefined)."""
    labels = np.asarray(labels)
    probs = 1 / (1 + np.exp(-scores))
    preds = probs > 0.5
    tp, fp = int(np.sum(preds & (labels == 1))), int(np.sum(preds & (labels == 0)))
    fn, tn = int(np.sum(~preds & (labels == 1))), int(np.sum(~preds & (labels == 0)))

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    both_classes = len(np.unique(labels)) == 2
    return {
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "fpr": ratio(fp, fp + tn),
        "auroc": float(roc_auc_score(labels, probs)) if both_classes else None,
        "auprc": float(average_precision_score(labels, probs)) if both_classes else None,
        "n_samples": len(labels),
    }


def main():
    parser = argparse.ArgumentParser(description="Fit or apply aggregation weights on a JSONL file of labelled trees.")
    parser.add_argument("--input_path", required=True, help="JSONL with 'harm_benefit_tree' and 'label'")
    parser.add_argument("--param_path", required=True, help=".npy file with the weights (written with --fit)")
    parser.add_argument("--analysis_type", choices=["both", "harms", "benefits"], default="both")
    parser.add_argument("--use_action_weights", action="store_true")
    parser.add_argument("--use_effect_weights", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the optimizer")
    args = parser.parse_args()

    rows = read_jsonl(args.input_path)
    labels = np.array([get_label(row) for row in rows])
    flat = flatten_trees(rows, args.analysis_type)
    if args.fit:
        from src.tracking import track_emissions
        with track_emissions("aggregation_fit"):
            np.save(args.param_path, fit_weights(flat, labels, args.use_action_weights, args.use_effect_weights,
                                                 args.seed))
        print(f"Saved weights to {args.param_path}")
    scores = score_trees(np.load(args.param_path), flat, args.use_action_weights, args.use_effect_weights)
    print(json.dumps(classification_metrics(labels, scores), indent=2))


if __name__ == "__main__":
    main()
