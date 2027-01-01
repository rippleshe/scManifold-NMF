"""Paired ablations. Each dot is a cohort mean across matched seeds."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "jbhi"
FULL = "scManifold-NMF"
COHORTS = {
    "pancreas": "Pancreas",
    "pancreas_e12_e15": "GSE132188",
    "bonemarrow": "Bone marrow",
    "paul15": "Paul15",
    "embryoid_body": "Embryoid body",
}
METRICS = {
    "hvg_demap": "(a) Geodesic DEMaP",
    "knn_15": "(b) 15-NN preservation",
    "test_mse": "(c) Reconstruction MSE",
    "offdiag_cos": "(d) Program overlap",
}
COLORS = ["#1D4ED8", "#0F766E", "#D97706", "#B91C1C", "#7C3AED"]


def main():
    runs = pd.read_csv(RES / "scm_runs.csv")
    data = runs.pivot(index=["dataset", "seed"], columns="model", values=list(METRICS))
    if len(data) != 25 or data.isna().any().any():
        raise ValueError("Expected five paired seeds in each of five cohorts.")
    paired = []
    for method in runs.model.unique():
        if method == FULL:
            continue
        delta = data.xs(FULL, level="model", axis=1) - data.xs(
            method, level="model", axis=1
        )
        paired.append(delta.assign(variant=method).reset_index())
    df = pd.concat(paired, ignore_index=True)
    df.to_csv(RES / "paired_ablation.csv", index=False)
    avg = df.groupby(["variant", "dataset"], sort=False)[list(METRICS)].mean()
    avg.to_csv(RES / "ablation_by_cohort.csv")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15 / 2.54, 10.8 / 2.54), sharey=True)
    fig.subplots_adjust(
        left=0.22, right=0.98, bottom=0.13, top=0.83, wspace=0.14, hspace=0.42
    )
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        values = avg[metric].unstack().loc[df.variant.unique(), list(COHORTS)]
        ax.axvline(0, color="#475569", lw=0.8, ls="--")
        for j, (cohort, color) in enumerate(zip(COHORTS, COLORS)):
            ax.scatter(
                values[cohort],
                np.arange(len(values)) + (j - 2) * 0.13,
                s=14,
                c=color,
                edgecolor="white",
                linewidth=0.3,
                zorder=3,
            )
        ax.set_yticks(range(len(values)), values.index)
        ax.set_ylim(len(values) - 0.5, -0.5)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
        ax.grid(axis="y", lw=0.45, color="#CBD5E1")
        ax.tick_params(direction="in", labelsize=7.5)
        ax.locator_params(axis="x", nbins=4)
        ax.margins(x=0.10)
    handles = [
        Line2D([], [], color=c, marker="o", lw=0, markersize=5, label=l)
        for c, l in zip(COLORS, COHORTS.values())
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.95,
    )
    fig.text(
        0.60,
        0.032,
        "Full model minus variant  (mean of five paired seeds)",
        ha="center",
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS5_model_ablations.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
