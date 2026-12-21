"""Supp Fig S11: Cell-cycle S/G2M regression (Pancreas) and pseudotime trajectory smoothness."""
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
    "DiffusionMap": "#64748B",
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
    df = pd.read_csv(here.parent / "results" / "real_trajectories_summary.csv")
    df_seed = pd.read_csv(here.parent / "results" / "real_trajectories_by_seed.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 3.30))

    # Panel (a): Pancreas S & G2M phase R2 (mean +/- SD dot-whisker)
    pan_s = df_seed[df_seed["dataset"] == "pancreas"]
    pm = pan_s.groupby("model")[["cycle_s_r2", "cycle_g2m_r2"]].mean()
    ps = pan_s.groupby("model")[["cycle_s_r2", "cycle_g2m_r2"]].std().fillna(0.0)
    mods = ["Graph-KKT-MU", "GNMF", "NNDSVD-Ortho", "NN-AE-Ortho", "PCA", "LinearSCVI", "NMF-CD", "cNMF", "scPNMF", "DiffusionMap"]
    y = np.arange(len(mods))[::-1]
    ax1.errorbar(pm.loc[mods, "cycle_s_r2"], y + 0.14, xerr=ps.loc[mods, "cycle_s_r2"], fmt="o", ms=5.0, color="#0072B2", ecolor="#0072B2", elinewidth=1.1, capsize=2.2, label=r"S-Phase $R^2$")
    ax1.errorbar(pm.loc[mods, "cycle_g2m_r2"], y - 0.14, xerr=ps.loc[mods, "cycle_g2m_r2"], fmt="s", ms=4.8, color="#009E73", ecolor="#009E73", elinewidth=1.1, capsize=2.2, label=r"G2/M-Phase $R^2$")
    ax1.set_yticks(y); ax1.set_yticklabels(mods)
    ax1.set_ylim(-0.6, len(mods) - 0.4)
    ax1.set_xlim(0.70, 0.99)
    ax1.set_xlabel(r"Held-out kNN Regression $R^2\uparrow$")
    ax1.set_title("(a) Pancreas Cell-Cycle Fidelity", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, columnspacing=1.0)
    ax1.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.45)

    # Panel (b): Mean Trajectory Jump vs Mean DPT Pseudotime rho across 3 trajectories
    agg = df.groupby("model", as_index=False)[["traj_jump", "c_dpt_rho"]].mean()
    ax2.set_xlim(0.62, 1.03)
    ax2.set_ylim(0.77, 0.96)
    for _, r in agg.iterrows():
        m = r["model"]
        ours = m == "Graph-KKT-MU"
        ax2.scatter(r["traj_jump"], r["c_dpt_rho"], s=145 if ours else 50, marker="*" if ours else "o", color=PALETTE.get(m, "#334155"), edgecolors="#0F172A" if ours else "#FFFFFF", lw=0.8 if ours else 0.5, zorder=5 if ours else 3)
        if m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "scPNMF", "DiffusionMap", "PCA"):
            offs = {"Graph-KKT-MU": (6, -9), "cNMF": (6, 4), "LinearSCVI": (-32, 8), "scPNMF": (5, 5), "DiffusionMap": (-45, -10), "PCA": (-30, 5)}
            dx, dy = offs.get(m, (4, 4))
            ax2.annotate("Ours" if ours else m, (r["traj_jump"], r["c_dpt_rho"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.1, fontweight="bold" if ours else "normal", color=PALETTE.get(m))
    ax2.set_xlabel(r"Mean Trajectory Step Jump$\downarrow$")
    ax2.set_ylabel(r"Geodesic Pseudotime $\rho\uparrow$")
    ax2.set_title("(b) Trajectory Continuity (3-Dataset Avg)", pad=6)
    ax2.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.145, right=0.985, top=0.89, bottom=0.25, wspace=0.32)
    out_pdf = here / "FigS11_cellcycle_and_traj_smoothness.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
