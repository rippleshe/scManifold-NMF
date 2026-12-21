"""Supp Fig S4: Ground-truth factor recovery and geodesic fidelity across four NB synthetic benchmarks."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "Graph-KKT-MU": "#0072B2",
    "cNMF": "#E69F00",
    "GNMF": "#009E73",
    "LinearSCVI": "#CC79A7",
    "scPNMF": "#D55E00",
    "NMF-CD": "#56B4E9",
    "NNDSVD-Ortho": "#334155",
    "NN-AE-Ortho": "#8C564B",
    "PCA": "#94A3B8",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.85,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    df = pd.read_csv(here.parent / "results" / "sim_manifolds_by_seed.csv")
    clean_ds = ("sim_bifurcation", "sim_cycle", "trajectory_corr")
    sub = df[(df["dataset"].isin(clean_ds)) & (df["model"] != "DiffusionMap")]
    models = ["Graph-KKT-MU", "cNMF", "GNMF", "NMF-CD", "NNDSVD-Ortho", "NN-AE-Ortho", "scPNMF", "PCA", "LinearSCVI"]
    agg_m = sub.groupby("model")[["cos_mean", "geodesic_r", "collapsed"]].mean().reindex(models)
    agg_s = sub.groupby("model")[["cos_mean", "geodesic_r", "collapsed"]].std().reindex(models).fillna(0.0)

    y = np.arange(len(models))[::-1]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 3.25))

    for idx_m, m in enumerate(models):
        yi = y[idx_m]
        col = PALETTE[m]
        mk = "*" if m == "Graph-KKT-MU" else "o"
        ms = 8.5 if m == "Graph-KKT-MU" else 5.2
        ax1.errorbar(agg_m.loc[m, "cos_mean"], yi, xerr=agg_s.loc[m, "cos_mean"], fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.2, ms=ms, mec="#0F172A", mew=0.6)
        ax2.errorbar(agg_m.loc[m, "geodesic_r"], yi, xerr=agg_s.loc[m, "geodesic_r"], fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.2, ms=ms, mec="#0F172A", mew=0.6)
        c_pct = float(agg_m.loc[m, "collapsed"]) * 100.0
        ax3.hlines(yi, 0.0, c_pct, color=col, lw=1.8)
        ax3.scatter([c_pct], [yi], color=col, marker=mk, s=75 if m == "Graph-KKT-MU" else 36, edgecolor="#0F172A", lw=0.6, zorder=4)

    ax1.set_yticks(y); ax1.set_yticklabels(models)
    ax1.set_xlim(0.45, 1.08)
    ax1.set_title("(a) Mean Program Cos", pad=6)
    ax1.set_xlabel(r"Mean $\cos(H^\star, \hat{H})\uparrow$")

    ax2.set_yticks(y); ax2.set_yticklabels(["" for _ in models])
    ax2.set_xlim(0.68, 0.92)
    ax2.set_title("(b) Geodesic Fidelity", pad=6)
    ax2.set_xlabel(r"Geodesic $r\uparrow$")

    ax3.set_yticks(y); ax3.set_yticklabels(["" for _ in models])
    ax3.set_xlim(-4.0, 92.0)
    ax3.set_title("(c) Collapse Rate", pad=6)
    ax3.set_xlabel("Collapse Rate (%)$\\downarrow$")

    for ax in (ax1, ax2, ax3):
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.16, right=0.985, top=0.89, bottom=0.18, wspace=0.18)
    out_pdf = here / "FigS4_sim_program_recovery.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
