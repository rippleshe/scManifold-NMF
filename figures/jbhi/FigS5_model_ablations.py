"""Paired ablations. Each dot is a cohort mean across matched seeds."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "study"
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
    "rare_recall": "(d) Rare-cell recall",
}
COLORS = ["#1D4ED8", "#0F766E", "#D97706", "#B91C1C", "#7C3AED"]


def main():
    runs = pd.read_csv(RES / "scm_runs.csv")
    data = runs.pivot(index=["dataset", "seed"], columns="model", values=list(METRICS))
    if len(data) != 25 or data.hvg_demap.isna().any().any():
        raise ValueError("Expected five paired seeds in each of five cohorts.")
    delta = data.xs(FULL, level="model", axis=1) - data.xs("No alignment", level="model", axis=1)
    delta.to_csv(RES / "paired_ablation.csv")
    avg = delta.groupby(level="dataset",sort=False).mean().loc[list(COHORTS)]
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
    fig, axes = plt.subplots(2, 2, figsize=(15/2.54, 9.2/2.54), sharey=True)
    fig.subplots_adjust(left=.20, right=.97, bottom=.15, top=.91, wspace=.21, hspace=.48)
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        ax.axvline(0, color="#475569", lw=.8, ls="--")
        for j, cohort in enumerate(COHORTS):
            values = delta.loc[cohort, metric].dropna()
            if values.empty:
                ax.text(.5, j, "No cell-type labels", color="#64748B", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7)
                continue
            ax.hlines(j,values.min(),values.max(),color="#94A3B8",lw=1.0)
            ax.scatter(values, np.full(len(values),j),s=13, color="#94A3B8")
            ax.scatter(values.mean(),j,s=32,color="#1D4ED8",marker="D",edgecolors="white",linewidth=.5,zorder=4)
        ax.set_yticks(range(5),list(COHORTS.values()))
        ax.set_ylim(4.5,-.5)
        ax.set_title(title, loc="left",fontweight="bold",fontsize=8.5)
        ax.grid(axis="y",lw=.45,color="#E2E8F0")
        ax.tick_params(direction="in",labelsize=7.5)
        ax.locator_params(axis="x",nbins=4)
        ax.margins(x=.13)
    fig.text(.58,.036,"SCM minus reconstruction only   |   Dots: paired seeds   Diamonds: cohort means",ha="center",fontsize=7.5)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS5_model_ablations.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
