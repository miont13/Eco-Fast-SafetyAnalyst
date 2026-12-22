"""Plot the bootstrap distribution and the correlations of the aggregation weights.

  python -m extensions.stability.plot
"""
import matplotlib
import numpy as np

from src.aggregation_fast import N_CORE, PARAMETER_NAMES
from src.paths import RESULTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = [name.capitalize() for name in PARAMETER_NAMES]


def plot_distribution(weights, path):
    color = "#0f5132"
    plt.figure(figsize=(10, 6))
    plt.boxplot(weights, vert=False, patch_artist=True, boxprops={"facecolor": "#d1e7dd", "color": color},
                medianprops={"color": color, "linewidth": 2}, whiskerprops={"color": color}, capprops={"color": color})
    plt.yticks(np.arange(1, len(LABELS) + 1), LABELS)
    plt.title(f"Aggregation weights over {len(weights)} bootstrap samples")
    plt.xlabel("Value")
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_correlations(weights, path):
    correlations = np.nan_to_num(np.corrcoef(weights, rowvar=False))
    ticks = np.arange(len(LABELS))
    plt.figure(figsize=(10, 8))
    plt.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Pearson correlation")
    plt.xticks(ticks, LABELS, rotation=90)
    plt.yticks(ticks, LABELS)
    for i in ticks:
        for j in ticks:
            value = correlations[i, j]
            plt.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                     color="black" if abs(value) < 0.5 else "white")
    plt.title("Correlation of the aggregation weights over bootstrap samples")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    output_dir = RESULTS_DIR / "stability"
    weights = np.load(output_dir / "stability_results.npz")["bootstrap_weights"][:, :N_CORE]
    plot_distribution(weights, output_dir / "stability_barplot.png")
    plot_correlations(weights, output_dir / "stability_heatmap.png")
    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
