"""Fig3: Block-Diagonal Gene Program Dictionary (H), Basal Separation (b), and Program Orthogonality (|H H^T|).

Showcases the structural geometry of learned gene-program dictionaries H (unit-L2 normalized rows):
  (a) Pancreas E15.5 (K=10): scManifold-NMF block-diagonal Gene x Program matrix H alongside its
      aligned constitutive/ambient basal offset strip b (bottom 10 exocrine ambient + ribosomal HK genes
      captured cleanly in b while foreground H stays sparse and diagonal).
  (b) Unbiased Pancreas cross-method contrast: cNMF, NMF-CD, and LDVAE each sorted by their OWN
      top exclusive markers per program + the identical bottom 10 ambient/HK genes on the same scale.
  (c) Kang2018 unseen-donor (K=12): scManifold-NMF block-diagonal H + basal b strip cleanly separating
      pan-lineage IFN-alpha/beta response, chemokines, and immune lineages from FTH1/FTL/ACTB/HBB.
  (d) Kang2018 K x K program cosine similarity matrices |H H^T| across scManifold-NMF, GNMF, cNMF,
      and LDVAE highlighting near-diagonal orthogonality vs off-diagonal crosstalk.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.optimize import linear_sum_assignment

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


def _unit_l2_rows(h: np.ndarray) -> np.ndarray:
    return (h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _select_self_block_genes(
    h_u: np.ndarray,
    exclude_idx: set[int],
    n_per_prog: int,
) -> tuple[np.ndarray, float]:
    """Select each method's OWN top exclusive markers per program (zero reference bias)."""
    k_prog = h_u.shape[0]
    assign = np.argmax(h_u, axis=0)
    sel: list[int] = []
    used: set[int] = set(exclude_idx)
    for p in range(k_prog):
        cands = [int(i) for i in np.argsort(h_u[p])[::-1] if assign[i] == p and int(i) not in used]
        if len(cands) < n_per_prog:
            extra = [int(i) for i in np.argsort(h_u[p])[::-1] if int(i) not in used and int(i) not in cands]
            cands.extend(extra)
        chosen = cands[:n_per_prog]
        sel.extend(chosen)
        used.update(chosen)
    sel_arr = np.asarray(sel, dtype=np.int64)
    sub = h_u[:, sel_arr]
    diag_vals, off_vals = [], []
    for p in range(k_prog):
        sl = slice(p * n_per_prog, (p + 1) * n_per_prog)
        diag_vals.append(float(sub[p, sl].mean()))
        mask = np.ones(sub.shape[1], dtype=bool)
        mask[sl] = False
        off_vals.append(float(sub[p, mask].mean()))
    ratio = float(np.mean(diag_vals)) / max(float(np.mean(off_vals)), 1e-8)
    return sel_arr, ratio


def _align_to_ref(h_ref_u: np.ndarray, h_cmp_u: np.ndarray) -> np.ndarray:
    ri, ci = linear_sum_assignment(-(h_ref_u @ h_cmp_u.T))
    return h_cmp_u[ci[np.argsort(ri)]]


def main() -> None:
    d = np.load(CACHE_NPZ, allow_pickle=False)

    # ---------- Pancreas E15.5 Data ----------
    pan_genes = d["pancreas_genes"]
    pan_b = d["pancreas_b_basal"]
    pan_order = [0, 8, 3, 9, 6, 2, 1, 7, 5, 4]
    pan_lbls = ["P0 Duct", "P8 S", "P3 G2/M", "P9 Met", "P6 EP", "P2 Ngn3", "P1 Pre", "P7 Eps", "P5 Alpha", "P4 Beta"]
    pan_block_tags = [
        "Spp1, Sox9",
        "Pcna, Mcm5",
        "Top2a, Cdk1",
        "Tpi1, Gapdh",
        "Mpzl1, Cdkn1a",
        "Neurog3, Sox4",
        "Chgb, Chga",
        "Ghrl, Arx",
        "Pyy, Gcg",
        "Iapp, Ins1",
    ]
    pan_hu_ours = _unit_l2_rows(d["pancreas_ours_h_bar"][pan_order])
    pan_basal_idx = np.argsort(pan_b)[::-1][:10]
    pan_n_per = 7
    pan_fg_ours, pan_ratio_ours = _select_self_block_genes(pan_hu_ours, set(pan_basal_idx.tolist()), pan_n_per)
    pan_rows_ours = np.concatenate([pan_fg_ours, pan_basal_idx])
    pan_mat_ours = pan_hu_ours[:, pan_rows_ours].T  # (80, 10)
    pan_b_strip = (pan_b[pan_rows_ours] / max(float(pan_b.max()), 1e-8))[:, None]

    # ---------- Kang2018 Data ----------
    kang_genes = d["kang_genes"]
    kang_b = d["kang_b_basal"]
    kang_order = [1, 5, 11, 6, 9, 8, 3, 4, 0, 7, 2, 10]
    kang_lbls = [
        "P1 IFN-α", "P5 Chem", "P11 NF-κB", "P6 Stress",
        "P9 CD4", "P8 T-act", "P3 NK/8", "P4 B/MHC",
        "P0 CD14", "P7 CD16", "P2 Cyto", "P10 Lymph",
    ]
    kang_block_tags = [
        "ISG15, IFIT1",
        "CXCL10, CCL8",
        "NFKBIA, CCL3",
        "HSPA8, HSP90",
        "CCR7, LTB",
        "ANXA1, TRAT1",
        "NKG7, GNLY",
        "CD74, HLA-DR",
        "CD63, TYROBP",
        "FCGR3A, MS4A7",
        "ACTB, VIM",
        "SEC61B, LSP1",
    ]
    kang_hu_ours = _unit_l2_rows(d["kang_ours_h_bar"][kang_order])
    kang_gmap = {str(g): i for i, g in enumerate(kang_genes)}
    kang_basal_names = ["FTH1", "FTL", "JUNB", "ANXA5", "PSAP", "CLIC1", "ATP6V0B", "GLRX"]
    kang_basal_idx = np.asarray([kang_gmap[g] for g in kang_basal_names if g in kang_gmap], dtype=np.int64)
    kang_n_per = 6
    kang_fg_ours, kang_ratio_ours = _select_self_block_genes(kang_hu_ours, set(kang_basal_idx.tolist()), kang_n_per)
    kang_rows_ours = np.concatenate([kang_fg_ours, kang_basal_idx])
    kang_mat_ours = kang_hu_ours[:, kang_rows_ours].T
    # Log-compressed basal strip so both FTH1 (4.82) and ACTB/PFN1/ATP6V1F read clearly
    kb_vals = np.log1p(kang_b[kang_rows_ours])
    kang_b_strip = (kb_vals / max(float(np.log1p(kang_b.max())), 1e-8))[:, None]

    # ---------- Figure Grid ----------
    fig = plt.figure(figsize=(COL_2, COL_2 * 0.98))
    outer = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.16, 1.0],
        height_ratios=[1.0, 1.04],
        wspace=0.22, hspace=0.36,
        left=0.145, right=0.892, top=0.925, bottom=0.075,
    )

    VMAX_H = 0.24
    CMAP_H = "YlGnBu"
    CMAP_B = "OrRd"

    # ==================== (a) Pancreas scManifold-NMF H + Basal b ====================
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[10.0, 1.15], wspace=0.07)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_ab = fig.add_subplot(gs_a[0, 1])

    im_a = ax_a.imshow(pan_mat_ours, cmap=CMAP_H, vmin=0.0, vmax=VMAX_H, aspect="auto", interpolation="nearest")
    ax_a.axhline(len(pan_fg_ours) - 0.5, color="#C53030", linestyle="--", linewidth=0.95)
    ax_a.set_xticks(np.arange(len(pan_lbls)))
    ax_a.set_xticklabels(pan_lbls, rotation=40, ha="right", fontsize=8.0)
    # Block-center y-ticks with representative genes
    pan_yt = [p * pan_n_per + (pan_n_per - 1) / 2.0 for p in range(len(pan_lbls))] + [
        len(pan_fg_ours) + (len(pan_basal_idx) - 1) / 2.0
    ]
    pan_yl = pan_block_tags + ["Ctrb1, Clps,\nRps12 (Basal)"]
    ax_a.set_yticks(pan_yt)
    ax_a.set_yticklabels(pan_yl, fontsize=8.0)
    ax_a.tick_params(axis="y", length=2.2)
    ax_a.set_title(rf"Pancreas $\hat{{H}}$ (scManifold-NMF, {pan_ratio_ours:.1f}$\times$)", fontsize=8.6, fontweight="bold", color="#0F2C59", pad=6)
    ax_a.text(-0.44, 1.05, "(a)", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    im_ab = ax_ab.imshow(pan_b_strip, cmap=CMAP_B, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    ax_ab.axhline(len(pan_fg_ours) - 0.5, color="#C53030", linestyle="--", linewidth=0.95)
    ax_ab.set_xticks([0])
    ax_ab.set_xticklabels([r"$b$"], fontsize=8.2, fontweight="bold", color="#9C4221")
    ax_ab.set_yticks([])
    ax_ab.set_title("Basal", fontsize=8.4, fontweight="bold", color="#9C4221", pad=6)

    # ==================== (b) Pancreas Self-Sorted Baseline Contrast ====================
    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0, 1], wspace=0.14)
    cmp_specs = [
        ("cNMF", "cnmf"),
        ("NMF-CD", "nmfcd"),
        ("LDVAE", "ldvae"),
    ]
    for ci, (cname, cmk) in enumerate(cmp_specs):
        ax = fig.add_subplot(gs_b[0, ci])
        hm_u = _align_to_ref(pan_hu_ours, _unit_l2_rows(d[f"pancreas_{cmk}_h_bar"]))
        fg_c, ratio_c = _select_self_block_genes(hm_u, set(pan_basal_idx.tolist()), pan_n_per)
        rows_c = np.concatenate([fg_c, pan_basal_idx])
        mat_c = hm_u[:, rows_c].T
        ax.imshow(mat_c, cmap=CMAP_H, vmin=0.0, vmax=VMAX_H, aspect="auto", interpolation="nearest")
        ax.axhline(len(fg_c) - 0.5, color="#C53030", linestyle="--", linewidth=0.95)
        ax.set_xticks([0, 4, 9])
        ax.set_xticklabels(["1", "5", "10"], fontsize=8.0)
        ax.set_yticks([])
        ax.set_title(f"{cname}\n({ratio_c:.1f}" + r"$\times$)", fontsize=8.2, pad=4)
        if ci == 1:
            ax.set_xlabel("Matched Program Index", fontsize=8.2, fontweight="bold", labelpad=5)
        if ci == 0:
            ax.text(-0.24, 1.07, "(b)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    # Shared compact colorbars cleanly inside the dedicated right margin (x >= 0.908)
    cax_h = fig.add_axes([0.908, 0.670, 0.014, 0.235])
    cb_h = fig.colorbar(im_a, cax=cax_h)
    cb_h.set_ticks([0.0, 0.12, 0.24])
    cb_h.set_label(r"Unit-L2 $\hat{H}_{kg}$", fontsize=8.0, fontweight="bold", labelpad=3)
    cb_h.ax.tick_params(labelsize=8.0, length=2.2, direction="in")

    cax_b = fig.add_axes([0.908, 0.542, 0.014, 0.088])
    cb_b = fig.colorbar(im_ab, cax=cax_b)
    cb_b.set_ticks([0.0, 1.0])
    cb_b.set_label(r"Rel. $b_g$", fontsize=8.0, fontweight="bold", color="#9C4221", labelpad=3)
    cb_b.ax.tick_params(labelsize=8.0, length=2.2, direction="in")

    # ==================== (c) Kang2018 scManifold-NMF H + Basal b ====================
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], width_ratios=[12.0, 1.25], wspace=0.07)
    ax_c = fig.add_subplot(gs_c[0, 0])
    ax_cb = fig.add_subplot(gs_c[0, 1])

    ax_c.imshow(kang_mat_ours, cmap=CMAP_H, vmin=0.0, vmax=VMAX_H, aspect="auto", interpolation="nearest")
    ax_c.axhline(len(kang_fg_ours) - 0.5, color="#C53030", linestyle="--", linewidth=0.95)
    # Subtle vertical divider between perturbation/stress programs (first 4) and lineage/state programs (last 8)
    ax_c.axvline(3.5, color="#2D3748", linestyle=":", linewidth=0.85)
    ax_c.set_xticks(np.arange(len(kang_lbls)))
    ax_c.set_xticklabels(kang_lbls, rotation=42, ha="right", fontsize=8.0)
    kang_yt = [p * kang_n_per + (kang_n_per - 1) / 2.0 for p in range(len(kang_lbls))] + [
        len(kang_fg_ours) + (len(kang_basal_idx) - 1) / 2.0
    ]
    kang_yl = kang_block_tags + ["FTH1, FTL,\nPSAP (Basal)"]
    ax_c.set_yticks(kang_yt)
    ax_c.set_yticklabels(kang_yl, fontsize=8.0)
    ax_c.tick_params(axis="y", length=2.2)
    ax_c.set_title(rf"Kang2018 $\hat{{H}}$ (scManifold-NMF, {kang_ratio_ours:.1f}$\times$)", fontsize=8.6, fontweight="bold", color="#0F2C59", pad=6)
    ax_c.text(-0.44, 1.05, "(c)", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    ax_cb.imshow(kang_b_strip, cmap=CMAP_B, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    ax_cb.axhline(len(kang_fg_ours) - 0.5, color="#C53030", linestyle="--", linewidth=0.95)
    ax_cb.set_xticks([0])
    ax_cb.set_xticklabels([r"$b$"], fontsize=8.2, fontweight="bold", color="#9C4221")
    ax_cb.set_yticks([])
    ax_cb.set_title("Basal", fontsize=8.4, fontweight="bold", color="#9C4221", pad=6)

    # ==================== (d) Kang2018 K x K Cosine Orthogonality |H H^T| ====================
    gs_d = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, 1], wspace=0.28, hspace=0.38)
    gram_specs = [
        ("scManifold-NMF", "ours", True),
        ("GNMF", "gnmf", False),
        ("cNMF", "cnmf", False),
        ("LDVAE", "ldvae", False),
    ]
    im_g_ref = None
    for gi, (gname, gmk, is_ours) in enumerate(gram_specs):
        r, c = divmod(gi, 2)
        ax = fig.add_subplot(gs_d[r, c])
        hm_u = _unit_l2_rows(d[f"kang_{gmk}_h_bar"])
        if gmk == "ours":
            hm_u = hm_u[kang_order]
        else:
            hm_u = _align_to_ref(kang_hu_ours, hm_u)
        gram = np.abs(hm_u @ hm_u.T)
        off_cos = float(gram[~np.eye(gram.shape[0], dtype=bool)].mean())
        im_g_ref = ax.imshow(gram, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        ax.set_xticks([0, 5, 11])
        ax.set_xticklabels(["1", "6", "12"], fontsize=8.0)
        ax.set_yticks([0, 5, 11])
        ax.set_yticklabels(["1", "6", "12"], fontsize=8.0)
        ax.set_title(
            f"{gname} ({off_cos:.2f})",
            fontsize=8.2,
            fontweight=("bold" if is_ours else "normal"),
            color=("#0F2C59" if is_ours else "#1A202C"),
            pad=4.0,
        )
        for sp in ax.spines.values():
            sp.set_linewidth(1.1 if is_ours else 0.70)
            sp.set_color("#0F2C59" if is_ours else "#4A5568")
        if gi == 0:
            ax.text(-0.27, 1.12, "(d)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    cax_g = fig.add_axes([0.908, 0.120, 0.014, 0.29])
    cb_g = fig.colorbar(im_g_ref, cax=cax_g)
    cb_g.set_ticks([0.0, 0.5, 1.0])
    cb_g.set_label(r"$|\hat{H}\hat{H}^\top|$ Cosine", fontsize=8.0, fontweight="bold", labelpad=3)
    cb_g.ax.tick_params(labelsize=8.0, length=2.2, direction="in")

    fig.savefig(OUT / "Fig3_program_dictionary_H.pdf")
    fig.savefig(OUT / "Fig3_program_dictionary_H.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
