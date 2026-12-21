"""Supp Fig S5: Correlated-factor tracking error (Trajectory-Corr) and 200x Housekeeping stress (Sim-RealSpan-HK)."""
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
    df = pd.read_csv(here.parent / "results" / "sim_manifolds_summary.csv")
    df_seed = pd.read_csv(here.parent / "results" / "sim_manifolds_by_seed.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 3.00))

    # Panel (a): Trajectory-Corr factor correlation error rho_abs_err (mean +/- SD across 5 seeds)
    tc = df_seed[(df_seed["dataset"] == "trajectory_corr") & (df_seed["rho_abs_err"].notna())]
    c_mean = tc.groupby("model")["rho_abs_err"].mean().sort_values()
    c_std = tc.groupby("model")["rho_abs_err"].std().reindex(c_mean.index).fillna(0.0)
    y = np.arange(len(c_mean))
    ax1.errorbar(c_mean.values, y, xerr=c_std.values, fmt="none", ecolor="#334155", elinewidth=1.1, capsize=2.5, zorder=2)
    ax1.barh(y, c_mean.values, color=[PALETTE.get(m, "#334155") for m in c_mean.index], edgecolor="#0F172A", lw=0.5, height=0.60, zorder=1)
    ax1.set_yticks(y); ax1.set_yticklabels(c_mean.index.values)
    ax1.set_xlim(0.0, 0.43)
    ax1.set_xlabel(r"Correlated Program Error $|\rho^\star - \hat{\rho}|\downarrow$")
    ax1.set_title("(a) Trajectory-Corr Recovery", pad=6)
    ax1.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.45)

    # Panel (b): Sim-RealSpan-HK (200x dynamic range + housekeeping floor)
    hk_sub = df[(df["dataset"] == "sim_realspan_hk") & (df["model"] != "DiffusionMap")].copy()
    ax2.set_xlim(0.32, 0.99)
    ax2.set_ylim(0.67, 0.83)
    for _, r in hk_sub.iterrows():
        m = r["model"]
        ours = m == "Graph-KKT-MU"
        ax2.scatter(r["cos_mean"], r["geodesic_r"], s=145 if ours else 50, marker="*" if ours else "o", color=PALETTE.get(m, "#334155"), edgecolors="#0F172A" if ours else "#FFFFFF", lw=0.8 if ours else 0.5, zorder=5 if ours else 3)
        if m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "scPNMF", "NMF-CD", "PCA"):
            offs = {"Graph-KKT-MU": (-26, 6), "cNMF": (-26, 6), "LinearSCVI": (6, 4), "scPNMF": (-38, -11), "NMF-CD": (-30, -11), "PCA": (6, -9)}
            dx, dy = offs.get(m, (4, 4))
            ax2.annotate("Ours" if ours else m, (r["cos_mean"], r["geodesic_r"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.1, fontweight="bold" if ours else "normal", color=PALETTE.get(m))
    ax2.set_xlabel(r"Dynamic Program Cosine$\uparrow$")
    ax2.set_ylabel(r"Geodesic $r\uparrow$")
    ax2.set_title("(b) Sim-RealSpan-HK Stress", pad=6)
    ax2.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.145, right=0.98, top=0.88, bottom=0.18, wspace=0.34)
    out_pdf = here / "FigS5_sim_correlated_and_realspan.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
