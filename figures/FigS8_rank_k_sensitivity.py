"""Supp Fig S8: Multi-rank K sensitivity across three real developmental trajectories."""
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
        "legend.fontsize": 8.3,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    df = pd.read_csv(here.parent / "results" / "rank_sweep.csv")
    agg_m = df.groupby(["model", "K"], as_index=False)[["geodesic_r", "offdiag_cos", "ora_uniq"]].mean()
    agg_se = df.groupby(["model", "K"], as_index=False)[["geodesic_r", "offdiag_cos", "ora_uniq"]].sem().fillna(0.0)
    ranks = [8, 12, 16, 24]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 2.85))
    for m, (col, mk, ls) in PALETTE.items():
        sub = agg_m[agg_m["model"] == m].sort_values("K")
        se = agg_se[agg_se["model"] == m].sort_values("K")
        lw = 1.8 if m == "Graph-KKT-MU" else 1.25
        lbl = "Graph-KKT-MU (Ours)" if m == "Graph-KKT-MU" else m
        for ax, metric, add_lbl in ((ax1, "geodesic_r", True), (ax2, "offdiag_cos", False), (ax3, "ora_uniq", False)):
            mu = sub[metric].values
            sd = se[metric].values
            ax.fill_between(sub["K"], mu - sd, mu + sd, color=col, alpha=0.14, linewidth=0.0)
            ax.plot(sub["K"], mu, color=col, marker=mk, ms=4.8, lw=lw, ls=ls, label=lbl if add_lbl else None)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(ranks)
        ax.set_xlabel("Latent Rank K")
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    ax1.set_title("(a) Mean Geodesic r", pad=6)
    ax1.set_ylabel(r"Geodesic $r\uparrow$")
    ax2.set_title("(b) Program Crosstalk", pad=6)
    ax2.set_ylabel(r"$\mathrm{OffCos}\downarrow$")
    ax3.set_title("(c) Non-Redundant Pathways", pad=6)
    ax3.set_ylabel(r"Unique ORA Terms$\uparrow$")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), columnspacing=0.9)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.28, wspace=0.38)
    out_pdf = here / "FigS8_rank_k_sensitivity.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
