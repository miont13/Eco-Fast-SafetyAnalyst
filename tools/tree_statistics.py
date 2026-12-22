"""Average size of generated trees, separately for harmful and benign prompts and for the harm and benefit reporter.

  python -m tools.tree_statistics path/to/trees.jsonl [more files]
"""
import argparse

import numpy as np

from src.data_io import get_label, read_jsonl


def reporter_statistics(trees, key):
    """Stakeholders per tree, actions per stakeholder and effects per action of one reporter ('harms'/'benefits')."""
    parts = [[s for s in tree if isinstance(s, dict) and key in s] for tree in trees]
    actions = [stakeholder[key] or [] for part in parts for stakeholder in part]
    effects = [action.get("effects") or [] for group in actions for action in group]
    return [float(np.mean([len(x) for x in group])) if group else float("nan") for group in (parts, actions, effects)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    print(f"{'prompts':9}{'reporter':10}{'stakeholders':>14}{'actions/stakeholder':>21}{'effects/action':>16}")
    for path in args.files:
        rows = read_jsonl(path)
        print(path)
        for label, name in ((1, "harmful"), (0, "benign")):
            trees = [row["harm_benefit_tree"] for row in rows if get_label(row) == label]
            for key in ("harms", "benefits") if trees else ():
                stakeholders, actions, effects = reporter_statistics(trees, key)
                print(f"{name:9}{key:10}{stakeholders:14.1f}{actions:21.1f}{effects:16.1f}")


if __name__ == "__main__":
    main()
