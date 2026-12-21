"""Main Fig 3: Quantitative manifold geometry trade-off across three real developmental trajectories."""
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

MARKERS = {
    "Graph-KKT-MU": "*",
    "cNMF": "s",
    "GNMF": "^",
    "LinearSCVI": "D",
    "scPNMF": "v",
    "NMF-CD": "P",
    "NNDSVD-Ortho": "X",
    "NN-AE-Ortho": "p",
    "PCA": "o",
    "DiffusionMap": "h",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.9,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    root = here.parent
    df = pd.read_csv(root / "results" / "real_trajectories_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.008, 2.95))
    datasets = [
        ("paul15", "Paul15 (Hematopoiesis)"),
        ("pancreas", "Pancreas E15.5"),
        ("bonemarrow", "BoneMarrow CD34+"),
    ]
    offsets = {
        "Graph-KKT-MU": (-12, 8),
        "cNMF": (5, 4),
        "LinearSCVI": (5, -9),
        "GNMF": (5, -8),
        "scPNMF": (-38, 6),
        "NMF-CD": (5, 4),
        "PCA": (-24, -10),
        "DiffusionMap": (5, 5),
        "NNDSVD-Ortho": (5, -8),
        "NN-AE-Ortho": (-18, -10),
    }

    for ax, (ds, title) in zip(axes, datasets):
        sub = df[df["dataset"] == ds]
        xmin, xmax = float(sub["knn_pres"].min()), float(sub["knn_pres"].max())
        ymin, ymax = float(sub["geodesic_r"].min()), float(sub["geodesic_r"].max())
        xspan = max(xmax - xmin, 0.05)
        yspan = max(ymax - ymin, 0.05)
        ax.set_xlim(xmin - 0.14 * xspan, xmax + 0.18 * xspan)
        ax.set_ylim(ymin - 0.10 * yspan, ymax + 0.14 * yspan)

        ds_offsets = {
            "Graph-KKT-MU": (7, 5) if ds == "bonemarrow" else ((7, 6) if ds == "paul15" else (-26, -14)),
            "cNMF": (-10, 7),
            "LinearSCVI": (6, -9),
            "scPNMF": (-16, -15) if ds == "bonemarrow" else ((-26, 8) if ds == "paul15" else (6, -4)),
            "PCA": (-26, -11),
            "DiffusionMap": (6, 4),
        }
        for _, row in sub.iterrows():
            m = row["model"]
            is_ours = m == "Graph-KKT-MU"
            msize = 155 if is_ours else 50
            ax.scatter(
                row["knn_pres"],
                row["geodesic_r"],
                s=msize,
                marker=MARKERS.get(m, "o"),
                color=PALETTE.get(m, "#334155"),
                edgecolors="#0F172A" if is_ours else "#FFFFFF",
                linewidths=0.9 if is_ours else 0.5,
                zorder=5 if is_ours else 3,
                label=m,
            )
            if m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "PCA", "scPNMF", "DiffusionMap"):
                dx, dy = ds_offsets.get(m, (5, 4))
                ax.annotate(
                    "Ours" if is_ours else m,
                    (row["knn_pres"], row["geodesic_r"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold" if is_ours else "normal",
                    color=PALETTE.get(m, "#1E293B"),
                )
        ax.set_title(title, pad=8)
        ax.set_xlabel("kNN Preservation (OOS)")
        ax.set_ylabel("Geodesic Correlation r")
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.02),
        handletextpad=0.3,
        columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.28, wspace=0.32)
    out_pdf = here / "Fig3_traj_quantitative_frontier.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
