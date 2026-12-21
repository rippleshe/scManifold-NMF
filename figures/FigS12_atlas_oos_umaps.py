"""Supp Fig S12: Graph-KKT-MU unseen-donor and IFN stimulus OOS 2D UMAP atlases."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
    "#334155", "#F0E442", "#8C564B", "#64748B", "#047857", "#B91C1C", "#1D4ED8", "#94A3B8",
]


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 9.5,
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
        "legend.frameon": False,
        "legend.fontsize": 8.2,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    uc = np.load(here.parent / "results" / "umap_cache.npz", allow_pickle=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 3.05))
    panels = [
        (ax1, "baron2016", "y_te", "(a) Baron2016 (Donor human4)"),
        (ax2, "hca", "y_te", "(b) HCA Heart (3 Unseen Donors)"),
        (ax3, "kang2018", "stim_te", "(c) Kang2018 (IFN Condition)"),
    ]

    for ax, ds, lbl_k, title in panels:
        emb = uc[f"{ds}_Graph_KKT_MU_umap"]
        lbl = uc[f"{ds}_{lbl_k}"].astype(str)
        uniq = sorted(np.unique(lbl).tolist())
        # Keep legend readable by showing top 6 classes for multi-type atlases
        if len(uniq) > 6:
            counts = {u: int((lbl == u).sum()) for u in uniq}
            show = sorted(uniq, key=lambda u: counts[u], reverse=True)[:5]
            other = lbl.copy()
            for u in uniq:
                if u not in show:
                    other[lbl == u] = "Other"
            cats = [*show, "Other"]
            lbl_use = other
        else:
            cats = uniq
            lbl_use = lbl
        abbr = {
            "Ventricular_Cardiomyocyte": "Ventr. Cardiom.",
            "Atrial_Cardiomyocyte": "Atrial Cardiom.",
        }
        for i, cat in enumerate(cats):
            mask = lbl_use == cat
            short = abbr.get(str(cat), str(cat)[:15])
            ax.scatter(emb[mask, 0], emb[mask, 1], s=4.5, alpha=0.82, linewidths=0.0, color=OKABE_ITO[i % len(OKABE_ITO)], label=short, rasterized=True)
        ax.set_title(title, pad=6)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.locator_params(axis="both", nbins=3)
        x0, x1 = float(emb[:, 0].min()), float(emb[:, 0].max())
        y0, y1 = float(emb[:, 1].min()), float(emb[:, 1].max())
        dx, dy = max(x1 - x0, 1.0) * 0.08, max(y1 - y0, 1.0) * 0.10
        ax.set_xlim(x0 - dx, x1 + dx)
        ax.set_ylim(y0 - dy, y1 + dy * 2.2)
        ax.legend(loc="upper center", ncol=2, markerscale=2.2, bbox_to_anchor=(0.5, -0.22), columnspacing=0.6, handletextpad=0.25)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.34, wspace=0.35)
    out_pdf = here / "FigS12_atlas_oos_umaps.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
