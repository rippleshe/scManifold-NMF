"""Supp Fig S3: Synthetic held-out OOS 2D UMAPs on Sim-Bifurcation and Sim-Cycle."""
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
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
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
        ("sim_bifurcation", "Sim-Bifurcation\n(UMAP 2)", "t_te", "viridis"),
        ("sim_cycle", "Sim-Cycle\n(UMAP 2)", "theta_te", "twilight"),
    ]
    cols = [
        ("Graph_KKT_MU", "Graph-KKT-MU (Ours)"),
        ("cNMF", "cNMF (R=20)"),
        ("LinearSCVI", "LinearSCVI"),
        ("scPNMF", "scPNMF"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(7.008, 4.10))
    scs = []
    for r, (ds, ylab, col_key, cmap) in enumerate(rows):
        c_val = uc[f"{ds}_{col_key}"]
        c_norm = c_val / (2.0 * np.pi) if col_key == "theta_te" else c_val
        for c, (mkey, mtitle) in enumerate(cols):
            ax = axes[r, c]
            emb = uc[f"{ds}_{mkey}_umap"]
            sc = ax.scatter(emb[:, 0], emb[:, 1], c=c_norm, cmap=cmap, s=6.0, alpha=0.88, linewidths=0.0, rasterized=True)
            if c == 0:
                scs.append(sc)
                ax.set_ylabel(ylab)
            if r == 0:
                ax.set_title(mtitle, pad=5)
            if r == 1:
                ax.set_xlabel("UMAP 1")
            ax.locator_params(axis="both", nbins=3)
            x0, x1 = float(emb[:, 0].min()), float(emb[:, 0].max())
            y0, y1 = float(emb[:, 1].min()), float(emb[:, 1].max())
            dx, dy = max(x1 - x0, 1.0) * 0.08, max(y1 - y0, 1.0) * 0.08
            ax.set_xlim(x0 - dx, x1 + dx)
            ax.set_ylim(y0 - dy, y1 + dy)

    cb1 = fig.colorbar(scs[0], ax=axes[0, :], fraction=0.02, pad=0.02)
    cb1.set_label("Pseudotime", fontsize=8.4, fontweight="bold")
    cb1.ax.tick_params(labelsize=8.0, direction="in")
    cb2 = fig.colorbar(scs[1], ax=axes[1, :], fraction=0.02, pad=0.02)
    cb2.set_label(r"Cycle Phase $\theta / 2\pi$", fontsize=8.4, fontweight="bold")
    cb2.ax.tick_params(labelsize=8.0, direction="in")

    fig.subplots_adjust(left=0.095, right=0.885, top=0.92, bottom=0.11, wspace=0.30, hspace=0.28)
    out_pdf = here / "FigS3_sim_umap_gallery.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
