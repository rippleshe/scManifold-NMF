"""Fig2: Low-Dimensional Cell Manifold (C) Comparison Across Methods (OOS UMAP Gallery).

Displays held-out out-of-sample (OOS) UMAP embeddings computed identically from each method's
learned cell representation C across 5 representative model families (scManifold-NMF, GNMF,
scPNMF, cNMF, LDVAE) on 3 complementary zero-leakage benchmarks:
  Row (a): Pancreas E15.5 endocrinogenesis (741 OOS cells, colored by 8 developmental stages)
  Row (b): BoneMarrow CD34+ hematopoiesis (1,156 OOS cells, colored by Palantir pseudotime)
  Row (c): Kang2018 unseen human donors 101 & 107 (3,066 OOS cells, colored by immune lineage;
           IFN-beta vs Ctrl separation visible across every lineage)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
CACHE_NPZ = OUT.parent / "results" / "case_studies" / "viz_cache_all_methods.npz"
CACHE_JSON = OUT.parent / "results" / "case_studies" / "viz_cache_summary.json"
COL_2 = 17.8 / 2.54  # 178 mm Oxford Bioinformatics double-column width

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

METHODS_MAIN = [
    ("scManifold-NMF", "ours", "scManifold-NMF"),
    ("GNMF", "gnmf", "GNMF"),
    ("scPNMF", "scpnmf", "scPNMF"),
    ("cNMF", "cnmf", "cNMF"),
    ("LDVAE", "ldvae", "LDVAE"),
]

# Ordered developmental palette (Ductal -> Ngn3 EP -> Pre-endo -> mature endocrine)
PAN_STAGES = [
    ("Ductal", "Ductal", "#1B4F72"),
    ("Ngn3 low EP", "Ngn3 low", "#2E86C1"),
    ("Ngn3 high EP", "Ngn3 high", "#48C9B0"),
    ("Pre-endocrine", "Pre-endo", "#F4D03F"),
    ("Epsilon", "Epsilon", "#EB984E"),
    ("Delta", "Delta", "#E74C3C"),
    ("Alpha", "Alpha", "#8E44AD"),
    ("Beta", "Beta", "#27AE60"),
]

# High-contrast colorblind-friendly immune lineage palette for Kang2018
KANG_CTS = [
    ("CD4 T cells", "CD4 T", "#2B6CB0"),
    ("CD8 T cells", "CD8 T", "#4FD1C5"),
    ("NK cells", "NK", "#805AD5"),
    ("B cells", "B", "#D69E2E"),
    ("CD14+ Monocytes", "CD14 Mono", "#E53E3E"),
    ("FCGR3A+ Monocytes", "CD16 Mono", "#DD6B20"),
    ("Dendritic cells", "DC", "#38A169"),
    ("Megakaryocytes", "Mega", "#718096"),
]


def _style_umap_ax(ax: plt.Axes, xy: np.ndarray, highlight: bool = False) -> None:
    x_min, x_max = float(xy[:, 0].min()), float(xy[:, 0].max())
    y_min, y_max = float(xy[:, 1].min()), float(xy[:, 1].max())
    xr = max(x_max - x_min, 1e-3)
    yr = max(y_max - y_min, 1e-3)
    ax.set_xlim(x_min - 0.06 * xr, x_max + 0.06 * xr)
    ax.set_ylim(y_min - 0.06 * yr, y_max + 0.21 * yr)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.15 if highlight else 0.70)
        sp.set_color("#0F2C59" if highlight else "#4A5568")


def _badge(ax: plt.Axes, text: str, highlight: bool = False) -> None:
    ax.text(
        0.50, 0.968, text,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=8.0,
        fontweight=("bold" if highlight else "normal"),
        color=("#0F2C59" if highlight else "#2D3748"),
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
    )


def main() -> None:
    d = np.load(CACHE_NPZ, allow_pickle=False)
    summ = json.loads(CACHE_JSON.read_text(encoding="utf-8"))

    pan_y = d["pancreas_y_te"]
    bm_pt = d["bonemarrow_palantir_pt"]
    kang_y = d["kang_y_te"]
    kang_stim = d["kang_stim_te"]

    fig = plt.figure(figsize=(COL_2, COL_2 * 0.86))
    # 3 rows of UMAPs + dedicated slim legend/colorbar strip below each row
    gs = GridSpec(
        6, 5, figure=fig,
        height_ratios=[1.0, 0.20, 1.0, 0.21, 1.0, 0.20],
        hspace=0.08, wspace=0.08,
        left=0.062, right=0.988, top=0.945, bottom=0.015,
    )

    # ---- Row (a): Pancreas E15.5 OOS Developmental Trajectory ----
    pan_cmap = {raw: col for raw, _, col in PAN_STAGES}
    pan_colors = np.asarray([pan_cmap.get(str(lbl), "#A0AEC0") for lbl in pan_y])
    for col_i, (mname, mk, title) in enumerate(METHODS_MAIN):
        ax = fig.add_subplot(gs[0, col_i])
        xy = d[f"pancreas_{mk}_umap"]
        hi = (mname == "scManifold-NMF")
        ax.scatter(xy[:, 0], xy[:, 1], c=pan_colors, s=3.6, alpha=0.86, linewidths=0.0, rasterized=True)
        _style_umap_ax(ax, xy, highlight=hi)
        rec = summ["pancreas"][mname]
        _badge(ax, rf"$r_{{\mathrm{{geo}}}}={rec['geodesic_r']:.2f},\,R^2={rec['G2M_r2']:.2f}$", highlight=hi)
        ax.set_title(title, fontsize=9.0, fontweight=("bold" if hi else "normal"),
                     color=("#0F2C59" if hi else "#1A202C"), pad=4.5)
        if col_i == 0:
            ax.set_ylabel("Pancreas E15.5\n(OOS n=741)", fontsize=8.3, fontweight="bold", labelpad=4)
            ax.text(-0.34, 1.02, "(a)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # Legend for Row (a)
    ax_leg_a = fig.add_subplot(gs[1, :])
    ax_leg_a.axis("off")
    handles_a = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8,
               markerfacecolor=col, markeredgecolor="none", label=short)
        for _, short, col in PAN_STAGES
    ]
    ax_leg_a.legend(handles=handles_a, loc="center", ncol=8, columnspacing=0.9, handletextpad=0.25, fontsize=8.0)

    # ---- Row (b): BoneMarrow CD34+ OOS Branching Hematopoiesis ----
    bm_order = np.argsort(bm_pt)
    sc_bm_ref = None
    for col_i, (mname, mk, _) in enumerate(METHODS_MAIN):
        ax = fig.add_subplot(gs[2, col_i])
        xy = d[f"bonemarrow_{mk}_umap"]
        hi = (mname == "scManifold-NMF")
        sc_bm_ref = ax.scatter(
            xy[bm_order, 0], xy[bm_order, 1],
            c=bm_pt[bm_order], cmap="viridis", vmin=0.0, vmax=1.0,
            s=2.6, alpha=0.85, linewidths=0.0, rasterized=True,
        )
        _style_umap_ax(ax, xy, highlight=hi)
        rec = summ["bonemarrow"][mname]
        _badge(ax, rf"$r_{{\mathrm{{geo}}}}={rec['geodesic_r']:.2f},\,R^2={rec['palantir_pt_r2']:.2f}$", highlight=hi)
        if col_i == 0:
            ax.set_ylabel("BoneMarrow\n(OOS n=1,156)", fontsize=8.3, fontweight="bold", labelpad=4)
            ax.text(-0.34, 1.02, "(b)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # Horizontal colorbar for Row (b)
    ax_cb_b = fig.add_subplot(gs[3, 1:4])
    ax_cb_b.axis("off")
    cax_b = ax_cb_b.inset_axes([0.22, 0.50, 0.62, 0.30])
    cbar_b = fig.colorbar(sc_bm_ref, cax=cax_b, orientation="horizontal")
    cbar_b.set_ticks([0.0, 0.5, 1.0])
    cbar_b.ax.tick_params(labelsize=8.0, length=2.5, pad=1.5, direction="in")
    ax_cb_b.text(0.19, 0.64, "Palantir Pseudotime", transform=ax_cb_b.transAxes,
                 ha="right", va="center", fontsize=8.0, fontweight="bold", color="#1A202C")

    # ---- Row (c): Kang2018 Unseen Donors 101 & 107 (Immune Lineage + IFN shift) ----
    kang_cmap = {raw: col for raw, _, col in KANG_CTS}
    kang_colors = np.asarray([kang_cmap.get(str(lbl), "#A0AEC0") for lbl in kang_y])
    is_stim = (kang_stim == "stim")
    is_ctrl = ~is_stim
    for col_i, (mname, mk, _) in enumerate(METHODS_MAIN):
        ax = fig.add_subplot(gs[4, col_i])
        xy = d[f"kang_{mk}_umap"]
        hi = (mname == "scManifold-NMF")
        # Draw Ctrl lightly and IFN-beta saturated with slight edge contrast so condition split reads clearly
        ax.scatter(xy[is_ctrl, 0], xy[is_ctrl, 1], c=kang_colors[is_ctrl],
                   s=1.8, alpha=0.45, linewidths=0.0, rasterized=True)
        ax.scatter(xy[is_stim, 0], xy[is_stim, 1], c=kang_colors[is_stim],
                   s=2.0, alpha=0.90, linewidths=0.0, rasterized=True)
        _style_umap_ax(ax, xy, highlight=hi)
        rec = summ["kang2018_donor"][mname]
        _badge(ax, rf"$r_{{\mathrm{{geo}}}}={rec['geodesic_r']:.2f},\,\eta^2={rec['ifn_eta2']:.2f}$", highlight=hi)
        if col_i == 0:
            ax.set_ylabel("Kang2018 Unseen\n(n=3,066)", fontsize=8.3, fontweight="bold", labelpad=4)
            ax.text(-0.34, 1.02, "(c)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # Legend for Row (c)
    ax_leg_c = fig.add_subplot(gs[5, :])
    ax_leg_c.axis("off")
    handles_c = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8,
               markerfacecolor=col, markeredgecolor="none", label=short)
        for _, short, col in KANG_CTS
    ]
    ax_leg_c.legend(handles=handles_c, loc="center", ncol=8, columnspacing=0.75, handletextpad=0.22, fontsize=8.0)

    fig.savefig(OUT / "Fig2_manifold_umap_comparison.pdf")
    fig.savefig(OUT / "Fig2_manifold_umap_comparison.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
