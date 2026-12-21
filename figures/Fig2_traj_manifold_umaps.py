"""Main Fig 2: Held-out OOS developmental trajectory UMAPs across Pancreas E15.5 and BoneMarrow CD34+."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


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
    uc = np.load(here.parent / "results" / "umap_cache.npz", allow_pickle=True)

    rows = [
        ("pancreas", "Pancreas E15.5\n(UMAP 2)"),
        ("bonemarrow", "BoneMarrow CD34+\n(UMAP 2)"),
    ]
    cols = [
        ("Graph_KKT_MU", "Graph-KKT-MU (Ours)"),
        ("cNMF", "cNMF (R=20)"),
        ("LinearSCVI", "LinearSCVI (scvi-tools)"),
        ("GNMF", "GNMF (NNLS OOS)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(7.008, 4.15))
    sc_last = None
    for r, (ds, ylab) in enumerate(rows):
        t_val = uc[f"{ds}_t_te"]
        t_norm = (t_val - t_val.min()) / max(float(t_val.max() - t_val.min()), 1e-8)
        for c, (mkey, mtitle) in enumerate(cols):
            ax = axes[r, c]
            emb = uc[f"{ds}_{mkey}_umap"]
            sc_last = ax.scatter(emb[:, 0], emb[:, 1], c=t_norm, cmap="viridis", s=5.5, alpha=0.88, linewidths=0.0, rasterized=True)
            ax.locator_params(axis="both", nbins=3)
            if r == 0:
                ax.set_title(mtitle, pad=5)
            if c == 0:
                ax.set_ylabel(ylab)
            if r == 1:
                ax.set_xlabel("UMAP 1")
            x0, x1 = float(emb[:, 0].min()), float(emb[:, 0].max())
            y0, y1 = float(emb[:, 1].min()), float(emb[:, 1].max())
            dx = max(x1 - x0, 1.0) * 0.08
            dy = max(y1 - y0, 1.0) * 0.08
            ax.set_xlim(x0 - dx, x1 + dx)
            ax.set_ylim(y0 - dy, y1 + dy)

    cbar_ax = fig.add_axes([0.30, 0.095, 0.42, 0.024])
    cb = fig.colorbar(sc_last, cax=cbar_ax, orientation="horizontal")
    cb.set_label("Normalized Developmental Pseudotime (Root 0 -> Terminal 1)", fontsize=9.0, fontweight="bold")
    cb.ax.tick_params(labelsize=8.4, direction="in")

    fig.subplots_adjust(left=0.095, right=0.985, top=0.92, bottom=0.225, wspace=0.30, hspace=0.28)
    out_pdf = here / "Fig2_traj_manifold_umaps.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
