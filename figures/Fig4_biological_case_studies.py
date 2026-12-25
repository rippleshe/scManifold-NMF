"""Fig4: Biological Program Activity Waves on the Learned OOS Manifold (C) & Cross-Donor Decoupling.

Couples the learned gene programs H directly back onto scManifold-NMF's out-of-sample cell manifold C:
  (a) Pancreas E15.5 OOS UMAP feature-plot grid (4 continuous waves: P8 S-phase, P3 G2/M cycling loop,
      P2 Neurog3+ endocrine progenitor bridge, and P4 mature Beta cell branch).
  (b) Pancreas E15.5 developmental stage x 10-program relative activity diagonal matrix.
  (c) Kang2018 unseen donors 101 & 107 OOS UMAP feature-plot grid contrasting pan-lineage IFN-alpha/beta
      stimulation (P1, uniformly active across all stimulated immune types) against invariant lineage
      modules (P10 CD4 T, P4 B/MHC-II, P2 CD14 Mono).
  (d) Kang2018 condition x lineage decoupling matrix (14 cell states x 8 major programs).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

OUT = Path(__file__).resolve().parent
CACHE_NPZ = OUT.parent / "results" / "case_studies" / "viz_cache_all_methods.npz"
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


def _plot_wave_umap(
    ax: plt.Axes,
    xy: np.ndarray,
    vals: np.ndarray,
    title: str,
    cmap: str = "YlOrRd",
    s: float = 3.0,
    highlight_title: bool = False,
) -> mpl.collections.PathCollection:
    vmax = max(float(np.quantile(vals, 0.985)), 1e-6)
    v_norm = np.clip(vals / vmax, 0.0, 1.0)
    order = np.argsort(v_norm)
    sc = ax.scatter(
        xy[order, 0], xy[order, 1],
        c=v_norm[order], cmap=cmap, vmin=0.0, vmax=1.0,
        s=s, alpha=0.88, linewidths=0.0, rasterized=True,
    )
    x_min, x_max = float(xy[:, 0].min()), float(xy[:, 0].max())
    y_min, y_max = float(xy[:, 1].min()), float(xy[:, 1].max())
    xr, yr = max(x_max - x_min, 1e-3), max(y_max - y_min, 1e-3)
    ax.set_xlim(x_min - 0.06 * xr, x_max + 0.06 * xr)
    ax.set_ylim(y_min - 0.06 * yr, y_max + 0.06 * yr)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        title,
        fontsize=8.2,
        fontweight=("bold" if highlight_title else "normal"),
        color=("#9C4221" if highlight_title else "#1A202C"),
        pad=3.0,
    )
    for sp in ax.spines.values():
        sp.set_linewidth(1.05 if highlight_title else 0.70)
        sp.set_color("#9C4221" if highlight_title else "#4A5568")
    return sc


def main() -> None:
    d = np.load(CACHE_NPZ, allow_pickle=False)

    pan_xy = d["pancreas_ours_umap"]
    pan_stage = d["pancreas_y_te"]
    pan_c = d["pancreas_ours_c_prop"]

    kang_xy = d["kang_ours_umap"]
    kang_stim = d["kang_stim_te"]
    kang_ct = d["kang_y_te"]
    kang_c = d["kang_ours_c_prop"]

    fig = plt.figure(figsize=(COL_2, COL_2 * 0.90))
    outer = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.02, 1.05],
        height_ratios=[1.0, 1.12],
        wspace=0.34, hspace=0.34,
        left=0.045, right=0.925, top=0.945, bottom=0.090,
    )

    # ==================== (a) Pancreas 2x2 Continuous Program Waves on C ====================
    gs_a = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 0], wspace=0.08, hspace=0.26)
    pan_waves = [
        (8, "P8 S-phase (Pcna)", "YlGnBu", False),
        (3, "P3 G2/M (Top2a)", "YlGnBu", False),
        (2, "P2 Ngn3+ EP (Neurog3)", "YlGnBu", False),
        (4, "P4 Beta (Ins1/Iapp)", "YlGnBu", False),
    ]
    sc_wave_ref = None
    for idx, (pid, ttl, cm, hi) in enumerate(pan_waves):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs_a[r, c])
        sc_wave_ref = _plot_wave_umap(ax, pan_xy, pan_c[:, pid], ttl, cmap=cm, s=3.6, highlight_title=hi)
        if idx == 0:
            ax.text(-0.18, 1.08, "(a)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # ==================== (b) Pancreas Stage x Program Specificity Matrix ====================
    ax_b = fig.add_subplot(outer[0, 1])
    pan_stages = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Pre-endocrine", "Epsilon", "Alpha", "Delta", "Beta"]
    pan_stage_lbls = ["Ductal", "Ngn3 low", "Ngn3 high", "Pre-endo", "Epsilon", "Alpha", "Delta", "Beta"]
    pan_prog_order = [0, 8, 3, 9, 6, 2, 1, 7, 5, 4]
    pan_prog_lbls = [
        "P0 Duct", "P8 S", "P3 G2/M", "P9 Met*", "P6 EP",
        "P2 Ngn3", "P1 Pre", "P7 Eps", "P5 Alpha", "P4 Beta",
    ]
    mat_pan = np.vstack([pan_c[pan_stage == s].mean(axis=0)[pan_prog_order] for s in pan_stages])
    mat_pan_norm = mat_pan / np.maximum(mat_pan.max(axis=0, keepdims=True), 1e-8)

    im_b = ax_b.imshow(mat_pan_norm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_b.set_xticks(np.arange(len(pan_prog_lbls)))
    ax_b.set_xticklabels(pan_prog_lbls, rotation=38, ha="right", fontsize=8.0)
    ax_b.set_yticks(np.arange(len(pan_stage_lbls)))
    ax_b.set_yticklabels(pan_stage_lbls, fontsize=8.0)
    ax_b.set_xlabel("Gene Program", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_b.set_ylabel("Developmental Stage", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_b.set_title("Pancreas Stage–Program Specificity", fontsize=8.8, fontweight="bold", pad=5)
    ax_b.text(-0.26, 1.04, "(b)", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # ==================== (c) Kang2018 2x2 IFN vs Lineage Waves on C ====================
    gs_c = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, 0], wspace=0.08, hspace=0.26)
    kang_waves = [
        (1, "P1 Pan-IFN (ISG15)", "YlOrRd", True),
        (10, "P10 CD4 T (CCR7)", "YlGnBu", False),
        (4, "P4 B/MHC (HLA-DR)", "YlGnBu", False),
        (2, "P2 CD14 (S100A8)", "YlGnBu", False),
    ]
    sc_ifn_ref = None
    for idx, (pid, ttl, cm, hi) in enumerate(kang_waves):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs_c[r, c])
        sc_cur = _plot_wave_umap(ax, kang_xy, kang_c[:, pid], ttl, cmap=cm, s=1.8, highlight_title=hi)
        if hi:
            sc_ifn_ref = sc_cur
        if idx == 0:
            ax.text(-0.18, 1.08, "(c)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # ==================== (d) Kang2018 Condition x Lineage Decoupling Matrix ====================
    ax_d = fig.add_subplot(outer[1, 1])
    kang_cts = [
        "CD4 T cells", "CD8 T cells", "NK cells", "B cells",
        "CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells",
    ]
    ct_short = ["CD4 T", "CD8 T", "NK", "B", "CD14 M", "CD16 M", "DC"]
    kang_prog_order = [1, 5, 0, 10, 3, 4, 2, 7]
    kang_prog_lbls = [
        "P1 IFN", "P5 Chem", "P0 MyIFN", "P10 CD4",
        "P3 NK/8", "P4 B/MHC", "P2 CD14", "P7 CD16",
    ]
    rows_k, row_lbls = [], []
    for cond, prefix in (("ctrl", "Ctrl"), ("stim", "IFN")):
        for ct, sh in zip(kang_cts, ct_short):
            mask = (kang_ct == ct) & (kang_stim == cond)
            rows_k.append(kang_c[mask].mean(axis=0)[kang_prog_order])
            row_lbls.append(f"{prefix}: {sh}")
    mat_k = np.vstack(rows_k)
    mat_k_norm = mat_k / np.maximum(mat_k.max(axis=0, keepdims=True), 1e-8)

    ax_d.imshow(mat_k_norm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_d.axhline(6.5, color="#FFFFFF", linewidth=1.3)
    ax_d.axvline(2.5, color="#FFFFFF", linestyle=":", linewidth=1.0)
    ax_d.set_xticks(np.arange(len(kang_prog_lbls)))
    ax_d.set_xticklabels(kang_prog_lbls, rotation=38, ha="right", fontsize=8.0)
    ax_d.set_yticks(np.arange(len(row_lbls)))
    ax_d.set_yticklabels(row_lbls, fontsize=8.0)
    ax_d.set_xlabel("Gene Program (8/12 Major)", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_d.set_ylabel("Condition & Lineage", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_d.set_title("Kang2018 Unseen-Donor Decoupling", fontsize=8.8, fontweight="bold", pad=5)
    ax_d.text(-0.28, 1.04, "(d)", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # Shared compact colorbars on dedicated right margin (x=0.940)
    cax_act = fig.add_axes([0.938, 0.575, 0.014, 0.33])
    cb_act = fig.colorbar(im_b, cax=cax_act)
    cb_act.set_ticks([0.0, 0.5, 1.0])
    cb_act.set_label("Rel. Activity", fontsize=8.0, fontweight="bold", labelpad=3)
    cb_act.ax.tick_params(labelsize=8.0, length=2.2, direction="in")

    cax_ifn = fig.add_axes([0.938, 0.145, 0.014, 0.28])
    cb_ifn = fig.colorbar(sc_ifn_ref, cax=cax_ifn)
    cb_ifn.set_ticks([0.0, 0.5, 1.0])
    cb_ifn.set_label("Rel. P1 IFN", fontsize=8.0, fontweight="bold", color="#9C4221", labelpad=3)
    cb_ifn.ax.tick_params(labelsize=8.0, length=2.2, direction="in")

    fig.savefig(OUT / "Fig4_biological_case_studies.pdf")
    fig.savefig(OUT / "Fig4_biological_case_studies.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
