"""Main Fig 5: Out-of-distribution generalization across unseen donors and unseen double perturbations."""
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
        "legend.fontsize": 8.3,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    res = here.parent / "results"
    df_b = pd.read_csv(res / "real_baron_summary.csv")
    df_h = pd.read_csv(res / "real_hca_summary.csv")
    df_kd = pd.read_csv(res / "real_kang_donor_summary.csv")
    df_nu = pd.read_csv(res / "real_norman_unseen_summary.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 2.95))

    # Panel (a): Cross-donor HCA Heart Geodesic r vs Off-diag Cosine
    sub_h = df_h[df_h["model"] != "DiffusionMap"].copy()
    ax1.set_xlim(0.0, 0.36)
    ax1.set_ylim(0.64, 0.89)
    for _, r in sub_h.iterrows():
        m = r["model"]
        ours = m == "Graph-KKT-MU"
        ax1.scatter(
            r["offdiag_cos"], r["geodesic_r"],
            s=140 if ours else 48, marker="*" if ours else "o",
            color=PALETTE.get(m, "#334155"), edgecolors="#0F172A" if ours else "#FFFFFF",
            linewidths=0.8 if ours else 0.5, zorder=5 if ours else 3, label=m,
        )
        if m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "NMF-CD", "scPNMF", "PCA"):
            offs = {"Graph-KKT-MU": (6, 5), "cNMF": (5, -8), "LinearSCVI": (-42, -10), "NMF-CD": (5, -8), "scPNMF": (6, 4), "PCA": (-26, -4)}
            dx, dy = offs.get(m, (4, 4))
            ax1.annotate("Ours" if ours else m, (r["offdiag_cos"], r["geodesic_r"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold" if ours else "normal", color=PALETTE.get(m))
    ax1.set_title("(a) HCA Cross-Donor", pad=6)
    ax1.set_xlabel(r"Program Overlap ($\mathrm{OffCos}\downarrow$)")
    ax1.set_ylabel(r"Geodesic $r\uparrow$")
    ax1.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    # Panel (b): Kang2018-Donor Leave-Donors-Out IFN Decoupling
    sub_kd = df_kd[df_kd["ifn_auc"].notna()].copy()
    ax2.set_xlim(-0.06, 0.72)
    ax2.set_ylim(0.956, 1.006)
    for _, r in sub_kd.iterrows():
        m = r["model"]
        ours = m == "Graph-KKT-MU"
        ax2.scatter(
            r["ifn_ct_eta2"], r["ifn_auc"],
            s=140 if ours else 48, marker="*" if ours else "o",
            color=PALETTE.get(m, "#334155"), edgecolors="#0F172A" if ours else "#FFFFFF",
            linewidths=0.8 if ours else 0.5, zorder=5 if ours else 3,
        )
        if m in ("Graph-KKT-MU", "cNMF", "NMF-CD", "scPNMF", "GNMF"):
            offs = {"Graph-KKT-MU": (7, 5), "cNMF": (-28, -9), "NMF-CD": (-36, 6), "scPNMF": (6, -5), "GNMF": (7, -10)}
            dx, dy = offs.get(m, (4, 4))
            ax2.annotate("Ours" if ours else m, (r["ifn_ct_eta2"], r["ifn_auc"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold" if ours else "normal", color=PALETTE.get(m))
    ax2.set_title("(b) Kang Leave-Donors-Out", pad=6)
    ax2.set_xlabel(r"Cell-Type Leakage $\eta^2\downarrow$")
    ax2.set_ylabel(r"IFN Stimulus AUC$\uparrow$")
    ax2.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    # Panel (c): Norman2019 Zero-Shot Unseen Double Perturbations
    sub_nu = df_nu[df_nu["model"] != "DiffusionMap"].copy()
    ax3.set_xlim(60, 645)
    ax3.set_ylim(0.896, 0.954)
    for _, r in sub_nu.iterrows():
        m = r["model"]
        ours = m == "Graph-KKT-MU"
        ax3.scatter(
            r["ora_uniq"], r["combo_cos"],
            s=140 if ours else 48, marker="*" if ours else "o",
            color=PALETTE.get(m, "#334155"), edgecolors="#0F172A" if ours else "#FFFFFF",
            linewidths=0.8 if ours else 0.5, zorder=5 if ours else 3,
        )
        if m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "PCA", "GNMF"):
            offs = {"Graph-KKT-MU": (8, -10), "cNMF": (-22, -10), "LinearSCVI": (-6, -13), "PCA": (6, -3), "GNMF": (-34, 4)}
            dx, dy = offs.get(m, (4, 4))
            ax3.annotate("Ours" if ours else m, (r["ora_uniq"], r["combo_cos"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold" if ours else "normal", color=PALETTE.get(m))
    ax3.set_title("(c) Norman Unseen Combos", pad=6)
    ax3.set_xlabel(r"Unique ORA Pathways$\uparrow$")
    ax3.set_ylabel(r"Unseen Combo Cosine$\uparrow$")
    ax3.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=0.9)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.28, wspace=0.36)
    out_pdf = here / "Fig5_inductive_donors_and_combos.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
