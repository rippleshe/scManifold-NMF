"""Stage-wise missing-regime generalization across all 13 synthetic and real holdouts."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "results" / "study"
NAME = "holdout_3regimes_5s.csv"
COL_2 = 15.0 / 2.54

LABELS = {
    "sim_hier_tree": "Tree",
    "sim_cycle_exit": "Cycle",
    "sim_swiss_roll": "Swiss roll",
    "pancreas": "Pancreas",
    "gse132188": "GSE132188",
    "embryoid_body": "Embryoid",
}
METHODS = {
    "scResNMF": ("scResNMF", "#1D4ED8", "o"),
    "scPNMF": ("scPNMF", "#D97706", "^"),
    "scHPF": ("scHPF", "#7C3AED", "v"),
    "GNMF": ("GNMF", "#B91C1C", "s"),
    "PCA": ("PCA", "#0F766E", "D"),
}

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    base = pd.read_csv(ROOT / NAME)
    df = base[base.model.isin(METHODS)]
    stats = df.groupby(["dataset", "regime", "model"], sort=False).gap_train_demap.agg(["mean", "std"])
    stats.to_csv(ROOT / "gap_comparison.csv", float_format="%.6f")

    fig, axes = plt.subplots(1, 2, figsize=(COL_2, 10.2 / 2.54), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.175, right=0.985, bottom=0.135, top=0.835, wspace=0.58)

    offsets = [-0.24, -0.12, 0.0, 0.12, 0.24]
    for panel, ax in enumerate(axes):
        subset = df[df.dataset.str.startswith("sim_") == (panel == 0)]
        pairs = subset[["dataset", "regime"]].drop_duplicates()
        labels = []
        ax.axvline(0.0, ls="--", color="#64748B", lw=0.75)
        for i, (ds, regimen) in enumerate(pairs.itertuples(index=False, name=None)):
            label = regimen.split("_")[-1].replace("Day12_15", "Day 12-15")
            if ds == "embryoid_body":
                label = "Day 12-15"
            labels.append(f"{LABELS[ds]} {label}")
            for j, (method, (_, color, mark)) in enumerate(METHODS.items()):
                row = stats.loc[(ds, regimen, method)]
                is_o = method == "scResNMF"
                ax.errorbar(
                    float(row["mean"]),
                    i + offsets[j],
                    xerr=float(row["std"]),
                    fmt=mark,
                    color=color,
                    markersize=4.6 if is_o else 3.8,
                    markeredgecolor="#0F172A" if is_o else "white",
                    markeredgewidth=0.5,
                    capsize=1.5,
                    linewidth=0.75,
                    zorder=5 if is_o else 3,
                )
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(-0.22, 1.05)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.set_xlabel("Query-to-training DEMaP", labelpad=3.0)
        ax.grid(axis="y", color="#CBD5E1", lw=0.5, ls="--", alpha=0.8)
        ax.set_axisbelow(True)
        ax.set_title(
            ["(a) Synthetic holdouts (7 tasks)", "(b) Real holdouts (6 tasks)"][panel],
            fontweight="bold",
            pad=4.5,
        )

    handles = [
        Line2D([], [], color=c, marker=m, lw=0, markersize=5.2, markeredgecolor="#0F172A" if k == "scResNMF" else "white", markeredgewidth=0.5, label=l)
        for k, (l, c, m) in METHODS.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.985),
        ncol=5,
        columnspacing=1.0,
        handletextpad=0.25,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS6_stage_transfer.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
