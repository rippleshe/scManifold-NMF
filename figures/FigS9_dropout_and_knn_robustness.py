"""Supp Fig S9: Extra technical dropout stress and graph neighborhood k_NN invariance."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

PALETTE = {
    "Graph-KKT-MU": ("#0072B2", "o", "-"),
    "cNMF": ("#E69F00", "s", "--"),
    "GNMF": ("#009E73", "^", "-."),
    "NMF-CD": ("#56B4E9", "P", ":"),
    "LinearSCVI": ("#CC79A7", "D", "--"),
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
    res = here.parent / "results"
    df_dr = pd.read_csv(res / "dropout_stress.csv")
    df_kn = pd.read_csv(res / "knn_sensitivity.csv")

    agg_m = df_dr.groupby(["model", "dropout"], as_index=False)[["geodesic_r", "cos_mean"]].mean()
    agg_s = df_dr.groupby(["model", "dropout"], as_index=False)[["geodesic_r", "cos_mean"]].std().fillna(0.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 3.25))

    for m, (col, mk, ls) in PALETTE.items():
        sub = agg_m[agg_m["model"] == m].sort_values("dropout")
        sd = agg_s[agg_s["model"] == m].sort_values("dropout")
        xv = sub["dropout"].values * 100.0
        yv = sub["geodesic_r"].values
        sv = sd["geodesic_r"].values
        ax1.fill_between(xv, yv - sv, yv + sv, color=col, alpha=0.14, linewidth=0.0)
        ax1.plot(xv, yv, color=col, marker=mk, ms=4.8, lw=1.8 if m == "Graph-KKT-MU" else 1.25, ls=ls, label="Ours" if m == "Graph-KKT-MU" else m)
    ax1.set_xticks([0, 20, 40])
    ax1.set_xlabel("Extra Technical Dropout (%)")
    ax1.set_ylabel(r"Geodesic $r\uparrow$")
    ax1.set_title("(a) Dropout Stress (Sim-Bif)", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, columnspacing=0.8)
    ax1.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    ds_colors = [("paul15", "Paul15", "#0072B2"), ("pancreas", "Pancreas E15.5", "#009E73"), ("bonemarrow", "BoneMarrow", "#D55E00")]
    for ds, lbl, col in ds_colors:
        sub = df_kn[df_kn["dataset"] == ds].sort_values("k_nbr")
        ax2.plot(sub["k_nbr"], sub["geodesic_r"], color=col, marker="o", ms=4.6, lw=1.5, ls="-", label=f"{lbl} (Geod.)")
        ax2.plot(sub["k_nbr"], sub["knn_pres"], color=col, marker="s", ms=4.2, lw=1.2, ls="--", label=f"{lbl} (kNN)")
    ax2.axvline(15, color="#64748B", linestyle=":", linewidth=1.0)
    ax2.set_xticks([5, 10, 15, 25, 40])
    ax2.set_ylim(0.40, 0.90)
    ax2.set_xlabel(r"Graph Neighborhood Size $k_{\mathrm{NN}}$")
    ax2.set_ylabel(r"Metric Score$\uparrow$")
    ax2.set_title(r"(b) $k_{\mathrm{NN}}$ Stability (Real Trajectories)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, columnspacing=0.7, handlelength=1.6)
    ax2.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.095, right=0.985, top=0.89, bottom=0.335, wspace=0.28)
    out_pdf = here / "FigS9_dropout_and_knn_robustness.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
