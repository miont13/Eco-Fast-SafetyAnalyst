"""Bar chart of the refit aggregation weights of the three model variants.

  python -m tools.plot_aggregation_weights
"""
import matplotlib
import numpy as np

from src.aggregation_fast import N_CORE, PARAMETER_NAMES
from src.paths import MODEL_VARIANTS, RESULTS_DIR, refit_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    x = np.arange(N_CORE)
    plt.figure(figsize=(12, 5))
    for i, (variant, config) in enumerate(MODEL_VARIANTS.items()):
        plt.bar(x + (i - 1) * 0.27, np.load(refit_weights(variant))[:N_CORE], 0.27, label=config["label"])
    plt.xticks(x, [name.capitalize() for name in PARAMETER_NAMES], rotation=40, ha="right")
    plt.ylabel("Weight")
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    plt.tight_layout()
    path = RESULTS_DIR / "calibration" / "refit_weights.png"
    plt.savefig(path, dpi=300)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
