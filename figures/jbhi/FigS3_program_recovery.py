"""Paired gene-program recovery across 60 simulated conditions (no legacy drafts)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "study"
COL_2 = 15.0 / 2.54

METHODS = {
    "scPNMF": ("scPNMF", "#D97706"),
    "Raw barycenter": ("Raw barycenter", "#64748B"),
    "Recon only": ("Recon only", "#0F766E"),
    "Repeated mean": ("Repeated mean", "#94A3B8"),
    "scResNMF": ("scResNMF", "#1D4ED8"),
    "Oracle training": ("Oracle activities", "#475569"),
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
    df = pd.read_csv(RES / "program_diagnostics.csv")
    avg = df.drop(columns="seed").groupby("model").mean(numeric_only=True)
    avg.to_csv(RES / "program_summary.csv", float_format="%.6f")

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, 10.6 / 2.54), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.125, top=0.920, wspace=0.44, hspace=0.46)

    specs = [
        ("offdiag_cos", "(a) Between-program cosine", "Mean |cos| (lower better)"),
        ("cos_mean", "(b) Full-profile match", "Matched cosine"),
        ("expression_ap", "(c) Expression-ranked marker AP", "Average precision"),
        ("marker_ap", "(d) Specificity-ranked marker AP", "Average precision"),
    ]
    labels = [METHODS[k][0] for k in METHODS]
    colors = [METHODS[k][1] for k in METHODS]
    keys = list(METHODS.keys())

    for ax, (metric, title, xlabel) in zip(axes.flat, specs):
        sub = df.groupby(["model", "dataset"])[metric].mean().unstack().loc[keys]
        unsup_keys = [k for k in keys if k != "Oracle training"]
        unsup_vals = [float(avg.loc[k, metric]) for k in unsup_keys]
        best_val = min(unsup_vals) if metric == "offdiag_cos" else max(unsup_vals)
        for i, (method, values) in enumerate(sub.iterrows()):
            m = float(avg.loc[method, metric])
            is_best = (method != "Oracle training") and (abs(m - best_val) < 1e-9)
            ax.barh(
                i,
                m,
                color=colors[i],
                height=0.56,
                edgecolor="#0F172A",
                linewidth=0.5,
                zorder=2,
            )
            ax.scatter(
                values,
                np.full(len(values), i),
                s=11,
                c="white",
                edgecolor="#0F172A",
                linewidths=0.5,
                zorder=3,
            )
            ax.text(
                max(m, float(values.max())) + 0.03,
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
        ax.set_xlim(0.0, 1.32)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.set_xlabel(xlabel, labelpad=2.5)
        ax.grid(axis="x", ls="--", lw=0.5, color="#CBD5E1", alpha=0.85)
        ax.set_axisbelow(True)
        ax.set_title(title, fontweight="bold", pad=4.0)

    fig.text(
        0.585,
        0.022,
        "Bars: 60-run mean (4 topologies x 3 noise levels x 5 seeds)  |  Open circles: per-topology means",
        ha="center",
        fontsize=8.0,
        color="#334155",
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"FigS3_program_recovery.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
