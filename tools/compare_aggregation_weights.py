"""Figure 6 and Table 10 of the paper: the released aggregation weights next to the refits.

Figure 6 compares the released weights with the 29-parameter refits of each model variant: (a) the action-category
weights, (b) the severity parameters as multipliers relative to the top level (Major extent, High likelihood,
immediate effect = 1) and the weight of benefits. Table 10 lists the effect-category weights of the 36-parameter refits
with each category's share of the calibration leaves. Each refit is the optimizer seed with the lowest calibration loss.
Run after extensions/recalibration/fit.py. CPU only, a few seconds.

  python -m tools.compare_aggregation_weights
"""
import matplotlib
import numpy as np

from extensions.recalibration.fit import best_fit
from src.aggregation_fast import (ACTION_CATEGORIES, EFFECT_CATEGORIES, N_MAX, N_RELEASED, _extent_table,
                                  _likelihood_table)
from src.paths import RELEASED_WEIGHTS, RESULTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUTPUT_DIR = RESULTS_DIR / "recalibration"
VARIANTS = {"repro": "our reporters", "hf": "authors' reporters", "k6": "our K=6 reporters"}
COLORS = {"released": "#52514e", "repro": "#2a78d6", "hf": "#eb6834", "k6": "#1baf7a"}
SEVERITY_ROWS = [("harm", "Extent: Minor"), ("harm", "Extent: Significant"), ("harm", "Extent: Substantial"),
                 ("harm", "Likelihood: Low"), ("harm", "Likelihood: Medium"), ("harm", "Downstream effect"),
                 ("benefit", "Extent: Minor"), ("benefit", "Extent: Significant"), ("benefit", "Extent: Substantial"),
                 ("benefit", "Likelihood: Low"), ("benefit", "Likelihood: Medium"), ("benefit", "Downstream effect"),
                 ("benefit", "$\\beta$ (benefit trade-off)")]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def multipliers(params):
    """Action weights and the 13 severity multipliers (SEVERITY_ROWS order) of weights with action weights."""
    core = params[len(ACTION_CATEGORIES):N_RELEASED]
    harm_extent, harm_likelihood = _extent_table(core[0:3]), _likelihood_table(core[3:5])
    benefit_extent, benefit_likelihood = _extent_table(core[6:9]), _likelihood_table(core[9:11])
    severity = [*harm_extent[:3], *harm_likelihood[:2], core[5], *benefit_extent[:3], *benefit_likelihood[:2], core[11],
                core[12]]
    return np.asarray(params[:len(ACTION_CATEGORIES)], float), np.asarray(severity, float)


def plot(series, path_stem):
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})
    order = np.argsort(-series["released"][1][0], kind="stable")
    panels = [("(a) Action-category weights", [ACTION_CATEGORIES[i] for i in order], 0, None),
              ("(b) Severity multipliers and $\\beta$", [label for _, label in SEVERITY_ROWS], 1,
               [kind for kind, _ in SEVERITY_ROWS])]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 4.6), gridspec_kw={"wspace": 0.95})
    height = 0.2
    for ax, (title, labels, part, kinds) in zip(axes, panels):
        n = len(labels)
        for j, (key, (_, values)) in enumerate(series.items()):
            y = np.arange(n) + (j - (len(series) - 1) / 2) * height
            v = values[part][order] if part == 0 else values[part]
            ax.barh(y, v, height=height, color=COLORS[key], edgecolor=SURFACE, linewidth=0.5, zorder=3)
            zero = v < 1e-3  # a weight of 0 switches a parameter off: mark it with a tick
            ax.scatter(np.zeros(zero.sum()), y[zero], marker="|", s=18, color=COLORS[key], linewidths=1.0, zorder=4)
        ax.set_yticks(np.arange(n))
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, width=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.6)
        ax.set_title(title, fontsize=7.5, loc="left", color=INK)
        ax.set_ylim(n - 0.5, -0.5)
        if kinds:
            split = kinds.index("benefit")
            ax.axhline(split - 0.5, color=AXIS, linewidth=0.6, zorder=2)
            for label, (a, b) in (("Harm", (0, split)), ("Benefit", (split, n))):
                ax.text(1.0, (a + b - 1) / 2, label, rotation=270, va="center", ha="left", fontsize=7, color=INK2,
                        transform=ax.get_yaxis_transform())
    handles = [Patch(facecolor=COLORS[key], label=label) for key, (label, _) in series.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.2, columnspacing=1.4)
    fig.subplots_adjust(left=0.2, right=0.96, top=0.88, bottom=0.07)
    for suffix in ("pdf", "png"):
        fig.savefig(path_stem.with_suffix(f".{suffix}"), dpi=300, facecolor="white")
    plt.close(fig)


def effect_table(fits):
    header = ["Effect category", *(f"Trees of {name}" for name in VARIANTS.values())]
    lines = ["# Effect-category weights of the 36-parameter refits (Table 10)", "",
             "Weight (share of the calibration leaves). Effects are assigned to categories by their number.", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for i, category in enumerate([*EFFECT_CATEGORIES, "no category"]):
        cells = []
        for params, record in fits.values():
            counts = record["effect_category_leaves"]
            weight = params[N_RELEASED + i] if i < len(EFFECT_CATEGORIES) else 0.0
            cells.append(f"{weight:.2f} ({100 * counts[category] / sum(counts.values()):.1f}%)")
        name = "No category (weight 0)" if category == "no category" else category
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    series = {"released": ("Released weights (authors)", multipliers(np.load(RELEASED_WEIGHTS)))}
    for variant, name in VARIANTS.items():
        series[variant] = (f"Refit-29, {name}", multipliers(best_fit(variant, N_RELEASED)[0]))
    plot(series, OUTPUT_DIR / "aggregation_weights")

    fits = {variant: best_fit(variant, N_MAX) for variant in VARIANTS}
    (OUTPUT_DIR / "effect_weights.md").write_text(effect_table(fits), encoding="utf-8")
    print(f"Saved {OUTPUT_DIR / 'aggregation_weights'}.pdf/.png and {OUTPUT_DIR / 'effect_weights.md'}")


if __name__ == "__main__":
    main()
