"""Fig5: Single-Cell Biological Case Studies — Pancreas E15.5 Developmental Manifold & Kang2018 Cross-Donor IFN Decoupling."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
CASE_NPZ = OUT.parent / "results" / "case_studies" / "case_study_embeddings.npz"
COL_2 = 17.8 / 2.54  # 178 mm Bioinformatics double-column width

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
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


def main() -> None:
    d = np.load(CASE_NPZ, allow_pickle=False)
    pan_umap = d["pan_umap"]
    pan_dpt = d["pan_dpt"]
    pan_stage = d["pan_stage"]
    pan_c = d["pan_c_prop"]

    kang_umap = d["kang_umap"]
    kang_stim = d["kang_stim"]
    kang_ct = d["kang_ct"]
    kang_c = d["kang_c_prop"]
    ifn_idx = int(d["kang_ifn_idx"])

    fig, axes = plt.subplots(
        2, 2, figsize=(COL_2, COL_2 * 0.86),
        gridspec_kw={"width_ratios": [1.0, 1.05], "height_ratios": [1.0, 1.16]},
    )

    # Panel (a): Pancreas E15.5 OOS Learned Manifold colored by DPT pseudotime
    ax = axes[0, 0]
    order_p = np.argsort(pan_dpt)
    sc_a = ax.scatter(
        pan_umap[order_p, 0], pan_umap[order_p, 1],
        c=pan_dpt[order_p], cmap="viridis", vmin=0.0, vmax=1.0,
        s=7.0, alpha=0.88, linewidths=0.0,
    )
    cbar_a = fig.colorbar(sc_a, ax=ax, fraction=0.048, pad=0.03)
    cbar_a.set_label("Pseudotime", fontsize=8.0, fontweight="bold")
    cbar_a.ax.tick_params(labelsize=8.0, direction="in")
    cbar_a.set_ticks([0.0, 0.5, 1.0])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Pancreas E15.5 OOS Manifold")
    ax.text(-0.16, 1.05, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)

    # Panel (b): Pancreas E15.5 Stage-by-Program Activity Heatmap (column-max normalized)
    ax = axes[0, 1]
    pan_stages = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Pre-endocrine", "Epsilon", "Alpha", "Delta", "Beta"]
    pan_stage_lbls = ["Ductal", "Ngn3 low", "Ngn3 high", "Pre-endo", "Epsilon", "Alpha", "Delta", "Beta"]
    pan_prog_order = [0, 8, 3, 9, 6, 2, 1, 7, 5, 4]
    pan_prog_lbls = [
        "P0 Duct", "P8 S", "P3 G2/M", "P9 Met", "P6 EP",
        "P2 Ngn3", "P1 Pre", "P7 Eps", "P5 Alpha", "P4 Beta",
    ]
    mat_pan = np.vstack([pan_c[pan_stage == s].mean(axis=0)[pan_prog_order] for s in pan_stages])
    mat_pan_norm = mat_pan / np.maximum(mat_pan.max(axis=0, keepdims=True), 1e-8)

    im_b = ax.imshow(mat_pan_norm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0, interpolation="nearest")
    cbar_b = fig.colorbar(im_b, ax=ax, fraction=0.048, pad=0.03)
    cbar_b.set_label("Rel. Activity", fontsize=8.0, fontweight="bold")
    cbar_b.ax.tick_params(labelsize=8.0, direction="in")
    cbar_b.set_ticks([0.0, 0.5, 1.0])
    ax.set_xticks(np.arange(len(pan_prog_lbls)))
    ax.set_xticklabels(pan_prog_lbls, rotation=38, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(pan_stage_lbls)))
    ax.set_yticklabels(pan_stage_lbls, fontsize=8.0)
    ax.set_xlabel("Gene Program")
    ax.set_ylabel("Developmental Stage")
    ax.set_title("Pancreas Stage-Program Specificity")
    ax.text(-0.24, 1.05, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    # Panel (c): Kang2018 Unseen-Donor OOS Manifold colored by Pan-Lineage IFN Program P1 Usage
    ax = axes[1, 0]
    p1_vals = kang_c[:, ifn_idx]
    vmax_p1 = 0.35
    order_k = np.argsort(p1_vals)
    sc_c = ax.scatter(
        kang_umap[order_k, 0], kang_umap[order_k, 1],
        c=p1_vals[order_k], cmap="YlOrRd", vmin=0.0, vmax=vmax_p1,
        s=3.2, alpha=0.85, linewidths=0.0,
    )
    cbar_c = fig.colorbar(sc_c, ax=ax, fraction=0.048, pad=0.03, extend="max")
    cbar_c.set_label("P1 (IFN) Usage", fontsize=8.0, fontweight="bold")
    cbar_c.ax.tick_params(labelsize=8.0, direction="in")
    cbar_c.set_ticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Kang2018 Unseen Donors (101 & 107)")
    ax.text(-0.16, 1.05, "(c)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)

    # Panel (d): Kang2018 Cross-Donor Condition x Lineage Decoupling Heatmap
    ax = axes[1, 1]
    kang_cts = [
        "CD4 T cells", "CD8 T cells", "NK cells", "B cells",
        "CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells",
    ]
    ct_short = ["CD4 T", "CD8 T", "NK", "B", "CD14 M", "CD16 M", "DC"]
    kang_prog_order = [1, 5, 0, 11, 3, 4, 2, 7]
    kang_prog_lbls = [
        "P1 IFN", "P5 Chem", "P0 MyIFN", "P11 CD4",
        "P3 NK/8", "P4 B/MHC", "P2 CD14", "P7 CD16",
    ]
    rows_k = []
    row_lbls = []
    for cond, prefix in (("ctrl", "Ctrl"), ("stim", "IFN")):
        for ct, sh in zip(kang_cts, ct_short):
            mask = (kang_ct == ct) & (kang_stim == cond)
            rows_k.append(kang_c[mask].mean(axis=0)[kang_prog_order])
            row_lbls.append(f"{prefix}: {sh}")
    mat_k = np.vstack(rows_k)
    mat_k_norm = mat_k / np.maximum(mat_k.max(axis=0, keepdims=True), 1e-8)

    im_d = ax.imshow(mat_k_norm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.axhline(6.5, color="#FFFFFF", linewidth=1.25)
    cbar_d = fig.colorbar(im_d, ax=ax, fraction=0.048, pad=0.03)
    cbar_d.set_label("Rel. Activity", fontsize=8.0, fontweight="bold")
    cbar_d.ax.tick_params(labelsize=8.0, direction="in")
    cbar_d.set_ticks([0.0, 0.5, 1.0])
    ax.set_xticks(np.arange(len(kang_prog_lbls)))
    ax.set_xticklabels(kang_prog_lbls, rotation=38, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(row_lbls)))
    ax.set_yticklabels(row_lbls, fontsize=8.0)
    ax.set_xlabel("Gene Program")
    ax.set_ylabel("Condition & Lineage")
    ax.set_title("Kang2018 IFN vs Lineage Decoupling")
    ax.text(-0.28, 1.05, "(d)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    fig.subplots_adjust(left=0.08, right=0.945, top=0.93, bottom=0.12, wspace=0.62, hspace=0.46)
    fig.savefig(OUT / "Fig5_biological_case_studies.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
