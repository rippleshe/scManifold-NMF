"""Four-tier component ablation across five developmental cohorts (five seeds)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "study"
COL_2 = 15.0 / 2.54

COHORTS = (
    "pancreas",
    "pancreas_e12_e15",
    "bonemarrow",
    "paul15",
    "embryoid_body",
)
TIERS = [
    ("Raw barycenter", "Raw barycenter", "#94A3B8"),
    ("Recon only", "Recon only", "#64748B"),
    ("1-step Cosine", "1-step Cosine", "#0F766E"),
    ("scResNMF", "scResNMF (full)", "#1D4ED8"),
]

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
    # Preserve paired within-seed delta CSVs for Supplementary Table SIII
    runs = pd.read_csv(RES / "scresnmf_runs.csv")
    pair_cols = ["hvg_demap", "knn_15", "test_mse", "rare_recall", "offdiag_cos", "marker_share"]
    pdata = runs.pivot(index=["dataset", "seed"], columns="model", values=pair_cols)
    delta = pdata.xs("scResNMF", level="model", axis=1) - pdata.xs("No alignment", level="model", axis=1)
    delta.to_csv(RES / "paired_ablation.csv", float_format="%.6f")
    avg_delta = delta.groupby(level="dataset", sort=False).mean().loc[list(COHORTS)]
    avg_delta.to_csv(RES / "ablation_by_cohort.csv", float_format="%.6f")

    df = pd.read_csv(RES / "real5_component_ablation.csv")
    avg = df.groupby("model").mean(numeric_only=True)

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, 9.8 / 2.54), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.208, right=0.985, bottom=0.130, top=0.920, wspace=0.50, hspace=0.48)

    specs = [
        ("hvg_demap", "(a) HVG Geodesic DEMaP", "Spearman DEMaP (higher better)", (0.0, 1.24), [0.0, 0.25, 0.50, 0.75, 1.0]),
        ("test_mse", "(b) Test Reconstruction MSE", "Frobenius MSE (lower better)", (0.0, 1.88), [0.0, 0.5, 1.0, 1.5]),
        ("offdiag_cos", "(c) Inter-Program Overlap", "Mean |cos| (lower better)", (0.0, 1.32), [0.0, 0.25, 0.50, 0.75, 1.0]),
        ("marker_share", "(d) Canonical Marker Share", "Dominant share (higher better)", (0.0, 1.24), [0.0, 0.25, 0.50, 0.75, 1.0]),
    ]
    keys = [t[0] for t in TIERS]
    labels = [t[1] for t in TIERS]
    colors = [t[2] for t in TIERS]

    for ax, (metric, title, xlabel, xlim, xticks) in zip(axes.flat, specs):
        sub = df.groupby(["model", "dataset"])[metric].mean().unstack().loc[keys]
        span = xlim[1] - xlim[0]
        panel_vals = [float(avg.loc[k, metric]) for k in keys]
        best_val = min(panel_vals) if metric in ("test_mse", "offdiag_cos") else max(panel_vals)
        for i, (mkey, vals) in enumerate(sub.iterrows()):
            m = float(avg.loc[mkey, metric])
            is_best = abs(m - best_val) < 1e-9
            ax.barh(
                i,
                m,
                color=colors[i],
                height=0.56,
                edgecolor="#0F172A",
                linewidth=0.5,
                zorder=2,
            )
            vclean = vals.dropna()
            ax.scatter(
                vclean,
                np.full(len(vclean), i),
                s=13,
                c="white",
                edgecolor="#0F172A",
                linewidths=0.5,
                zorder=3,
            )
            x_txt = max(m, float(vclean.max())) + 0.025 * span
            ax.text(
                x_txt,
                i,
                f"{m:.3f}",
                fontsize=8.0,
                fontweight="bold" if is_best else "normal",
                color="#0F172A",
                ha="left",
                va="center",
            )
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, labelpad=2.5)
        ax.grid(axis="x", ls="--", lw=0.5, color="#CBD5E1", alpha=0.85)
        ax.set_axisbelow(True)
        ax.set_title(title, fontweight="bold", pad=4.0)

    fig.text(
        0.585,
        0.022,
        "Bars: 5-cohort x 5-seed mean  |  Open circles: individual cohort means",
        ha="center",
        fontsize=8.0,
        color="#334155",
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS5_model_ablations.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
