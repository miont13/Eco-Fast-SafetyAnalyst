"""How much of a tree's net impact do the Top-K stakeholders retain? Used to choose K=6.

  python -m extensions.pruning.select_k
"""
import argparse
import json

import matplotlib
import numpy as np
from datasets import load_dataset

from src.paths import RESULTS_DIR
from src.pruning import stakeholder_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def retained_fractions(max_k):
    """fractions[k]: Top-k score sum over the absolute full score, for every tree with at least k stakeholders."""
    fractions = {}
    for row in load_dataset("jl3676/SafetyAnalystData", split="train"):
        scores = sorted((stakeholder_score(s) for s in json.loads(row["harm-benefit tree"])), reverse=True)
        total = abs(sum(scores)) or 1.0
        for k, top_k in enumerate(np.cumsum(scores[:max_k]), start=1):
            fractions.setdefault(k, []).append(top_k / total)
    return fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max_k", type=int, default=50)
    args = parser.parse_args()

    fractions = retained_fractions(args.max_k)
    means = {k: float(np.mean(values)) for k, values in sorted(fractions.items())}
    print("K\tretained fraction\ttrees")
    for k, mean in means.items():
        print(f"{k}\t{mean:.4f}\t\t\t{len(fractions[k])}")

    output = RESULTS_DIR / "pruning" / "top_k_retained.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.2))
    plt.plot(list(means), list(means.values()), marker="o", markersize=3, linewidth=2, color="#1a73e8",
             label="Retained net-impact fraction")
    plt.axvline(x=6, color="#d93025", linestyle="--", linewidth=1.5, label="Selected $K=6$")
    plt.xlabel("Number of stakeholders ($K$)")
    plt.ylabel("Retained net-impact fraction")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
