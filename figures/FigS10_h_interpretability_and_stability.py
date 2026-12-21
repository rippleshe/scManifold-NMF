"""Supp Fig S10: Biological dictionary quality (ORA pathways, stability J50, and crosstalk)."""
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
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    df_seed = pd.read_csv(here.parent / "results" / "real_trajectories_by_seed.csv")
    df_sum = pd.read_csv(here.parent / "results" / "real_trajectories_summary.csv")
    sub = df_seed[df_seed["model"] != "DiffusionMap"]
    models = ["Graph-KKT-MU", "NNDSVD-Ortho", "NN-AE-Ortho", "GNMF", "scPNMF", "NMF-CD", "PCA", "cNMF", "LinearSCVI"]
    agg_m = sub.groupby("model")[["ora_uniq", "offdiag_cos"]].mean().reindex(models)
    agg_s = sub.groupby("model")[["ora_uniq", "offdiag_cos"]].std().reindex(models).fillna(0.0)
    j50_m = df_sum[df_sum["model"] != "DiffusionMap"].groupby("model")["j50"].mean().reindex(models)

    y = np.arange(len(models))[::-1]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 3.25))

    for idx_m, m in enumerate(models):
        yi = y[idx_m]
        col = PALETTE[m]
        mk = "*" if m == "Graph-KKT-MU" else "o"
        ms = 8.5 if m == "Graph-KKT-MU" else 5.2
        ax1.errorbar(agg_m.loc[m, "ora_uniq"], yi, xerr=agg_s.loc[m, "ora_uniq"], fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.2, ms=ms, mec="#0F172A", mew=0.6)
        jv = float(j50_m.loc[m])
        ax2.hlines(yi, 0.0, jv, color=col, lw=1.8)
        ax2.scatter([jv], [yi], color=col, marker=mk, s=75 if m == "Graph-KKT-MU" else 36, edgecolor="#0F172A", lw=0.6, zorder=4)
        ax3.errorbar(agg_m.loc[m, "offdiag_cos"], yi, xerr=agg_s.loc[m, "offdiag_cos"], fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.2, ms=ms, mec="#0F172A", mew=0.6)

    ax1.set_yticks(y); ax1.set_yticklabels(models)
    ax1.set_xlim(0.0, 420.0)
    ax1.set_title("(a) Unique Enriched Terms", pad=6)
    ax1.set_xlabel(r"Mean $\mathrm{ORA}_{\mathrm{uniq}}\uparrow$")

    ax2.set_yticks(y); ax2.set_yticklabels(["" for _ in models])
    ax2.set_xlim(0.0, 1.12)
    ax2.set_title("(b) Cross-Seed Stability", pad=6)
    ax2.set_xlabel(r"Mean $\mathrm{Jaccard}_{50}\uparrow$")

    ax3.set_yticks(y); ax3.set_yticklabels(["" for _ in models])
    ax3.set_xlim(0.0, 0.62)
    ax3.set_title("(c) Program Crosstalk", pad=6)
    ax3.set_xlabel(r"Mean $\mathrm{OffCos}\downarrow$")

    for ax in (ax1, ax2, ax3):
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.16, right=0.985, top=0.89, bottom=0.18, wspace=0.18)
    out_pdf = here / "FigS10_h_interpretability_and_stability.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
