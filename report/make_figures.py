"""Draw the report's Results figures from the summary tables in results/.

Run from the repository root: `uv run python report/make_figures.py`; the PDFs go to report/figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent.parent / "results"
FIGURES = Path(__file__).parent / "figures"

BLUE, ORANGE, GREY = "#045a9c", "#c8502b", "#c8c8c8"  # the slides' colours
RULES = ["plurality", "borda", "veto", "copeland"]
RULE_LABELS = ["plurality", "Borda", "antiplurality", "Copeland"]
COLUMN = 3.3  # inches, one IJCAI column

# mean rounds per weight from notebook 20's run of 13 Dec; results/constant_weights.csv has no rounds
CONSTANT_WEIGHT_ROUNDS = {0.25: 35.2, 0.5: 15.7, 0.75: 8.6, 1.0: 4.2}


def full_vs_partial() -> None:
    """Converged runs and changed winners, full information against our baseline (notebooks 30, 32)."""
    full = pd.read_csv(RESULTS / "full_information.csv", index_col="rule")
    order = pd.read_csv(RESULTS / "update_order.csv")
    partial = order[order["update"] == "sequential"].groupby("rule").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.6), sharey=True)
    x = np.arange(len(RULES))
    for ax, (measure, title) in zip(
        axes, [("converged", "converged"), ("winner_changed", "winner $\\neq$ truthful")]
    ):
        for offset, table, colour, label in [
            (-0.2, full, BLUE, "full information"),
            (0.2, partial, ORANGE, "our model"),
        ]:
            bars = ax.bar(
                x + offset, 100 * table.loc[RULES, measure], 0.4, color=colour, label=label
            )
            ax.bar_label(bars, fmt="%.0f", fontsize=6, padding=1)
        ax.set_title(title, fontsize=8)
        ax.set_xticks(x, RULE_LABELS, fontsize=6, rotation=25)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("% of runs")
    axes[1].legend(fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "full_vs_partial.pdf")


def weights() -> None:
    """Rounds and share strategic against the constant weight w on the paper's graphs (notebook 20)."""
    table = pd.read_csv(RESULTS / "constant_weights.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.5))
    rounds = pd.Series(CONSTANT_WEIGHT_ROUNDS)
    left.plot(rounds.index, rounds.to_numpy(), "o-", color=BLUE, markersize=3)
    left.set_ylabel("mean rounds")
    for graph, marker in [("ER", "o"), ("BA", "s"), ("hER", "^"), ("hBA", "v")]:
        rows = table[(table["m"] == 4) & (table["graph"] == graph)]
        right.plot(
            rows["p"], 100 * rows["frac_strategic"], marker=marker, markersize=3, label=graph
        )
    right.set_ylabel("% strategic ($m=4$)")
    right.set_ylim(12, 29)
    right.legend(fontsize=6, ncol=4, loc="lower center", handlelength=1.2, columnspacing=0.6)
    for ax in (left, right):
        ax.set_xlabel("weight $w$")
        ax.set_xticks([0.25, 0.5, 0.75, 1], ["0.25", "0.5", "0.75", "1"])
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "weights.pdf")


def variance_split() -> None:
    """Share of each output's variance due to the parameters, the electorate and the rest (notebook 60)."""
    split = pd.read_csv(RESULTS / "sa" / "sa_full_variance_split.csv", index_col="output")
    outputs = ["rounds", "last_change", "frac_strategic", "winner_changed"]
    labels = ["rounds", "last change", "share strategic", "winner changed"]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.3))
    left = np.zeros(len(outputs))
    for column, colour, label in [
        ("parameters", BLUE, "parameters"),
        ("seeds", ORANGE, "electorate"),
        ("rest", GREY, "rest"),
    ]:
        values = 100 * split.loc[outputs, column].to_numpy()
        ax.barh(labels, values, left=left, color=colour, label=label)
        left += values
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of variance")
    ax.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "variance_split.pdf")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    FIGURES.mkdir(exist_ok=True)
    full_vs_partial()
    weights()
    variance_split()
