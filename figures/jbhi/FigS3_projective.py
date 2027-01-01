"""Compare tied projection to v2.0 with paired seeds on the same held-out cells."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "jbhi"
METRICS = {
    "hvg_demap": "(a) Geodesic DEMaP",
    "knn_15": "(b) 15-NN preservation",
    "offdiag_cos": "(c) Program overlap",
    "test_mse": "(d) Reconstruction MSE",
}
LABELS = {
    "scManifold-NMF": "Original",
    "Projective": "Tied + learned basal",
    "Projective fixed mean": "Tied + fixed mean",
    "Projective without alignment": "Learned, no alignment",
    "Projective fixed mean without alignment": "Fixed, no alignment",
}
COLORS = ["#475569", "#1D4ED8", "#0F766E", "#B91C1C", "#D97706"]


def main():
    runs = pd.read_csv(RES / "scm_runs.csv")
    screen = pd.read_csv(RES / "projective_learned_runs.csv")
    df = pd.concat([runs[runs.model == "scManifold-NMF"], screen], ignore_index=True)
    paired = df.pivot(index=["dataset", "seed"], columns="model", values=list(METRICS))
    if len(paired) != 25 or paired.isna().any().any():
        raise ValueError("Incomplete paired comparison")
    metrics = [*METRICS, "phate_demap", "day_r2", "ridge_r2", "marker_share", "hoyer"]
    avg = df.groupby(["dataset", "model"])[metrics].mean()
    avg.to_csv(RES / "simplification_by_cohort.csv", float_format="%.6f")
    avg.groupby("model").mean().to_csv(
        RES / "simplification_means.csv", float_format="%.6f"
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15 / 2.54, 11.2 / 2.54), sharey=True)
    fig.subplots_adjust(
        left=0.26, right=0.98, bottom=0.14, top=0.90, wspace=0.17, hspace=0.46
    )
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        vals = avg[metric].unstack().loc[:, list(LABELS)]
        for _, cohort in vals.iterrows():
            ax.plot(cohort, range(len(LABELS)), color="#CBD5E1", lw=0.65, zorder=1)
        for i, (_, cohort) in enumerate(vals.items()):
            ax.scatter(
                cohort,
                np.full(len(cohort), i),
                color=COLORS[i],
                s=18,
                alpha=0.74,
                linewidth=0.4,
                edgecolor="white",
                zorder=2,
            )
            ax.scatter(
                cohort.mean(),
                i,
                color=COLORS[i],
                s=38,
                marker="D",
                edgecolor="#0F172A",
                linewidth=0.55,
                zorder=3,
            )
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
        ax.set_yticks(range(len(LABELS)), LABELS.values())
        ax.set_ylim(len(LABELS) - 0.5, -0.5)
        ax.tick_params(direction="in", labelsize=7.5)
        ax.grid(axis="x", color="#CBD5E1", linestyle=":", lw=0.55)
        ax.locator_params(axis="x", nbins=4)
        ax.margins(x=0.09)
    fig.text(
        0.60,
        0.03,
        "Circles show cohort means over five seeds. Diamonds show the five-cohort mean.",
        ha="center",
        fontsize=7.4,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS3_projective.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
