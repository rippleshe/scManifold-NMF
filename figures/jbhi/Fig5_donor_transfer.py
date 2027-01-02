"""Cross-donor PBMC transfer, immune program cascade, Pareto frontier, and atlas CSR scaling."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "study"
VIZ = RES / "viz_cache"
DONOR_CACHE = VIZ / "fig5_donor_1256_cache.npz"
PBMC68K_CACHE = VIZ / "fig5_pbmc68k_cache.npz"
DONOR_CSV = RES / "audit_kang8donor_lodo_by_donor.csv"
PBMC68K_CSV = RES / "audit_pbmc68k_5s.csv"
PBMC68K_BASE_CSV = RES / "audit_pbmc68k_baselines.csv"
COL_2 = 15.0 / 2.54

PBMC_CANON = {
    "PPBP", "PF4", "GP9", "GNG11", "FCER1A", "CST3", "CD74", "HLA-DQA1", "HLA-DRA",
    "FCGR3A", "MS4A7", "LST1", "IFITM2", "CD14", "LYZ", "TYROBP", "FCER1G", "CCL2",
    "S100A8", "S100A9", "MS4A1", "CD79A", "CD79B", "GNLY", "NKG7", "PRF1", "GZMB",
    "CCL5", "CD8A", "IL7R", "CCR7", "LTB",
}

CELL_ORDER = (
    "CD4 T cells",
    "CD8 T cells",
    "NK cells",
    "B cells",
    "CD14+ Monocytes",
    "FCGR3A+ Monocytes",
    "Dendritic cells",
    "Megakaryocytes",
)

CELL_PAL = {
    "CD4 T cells": "#60A5FA",
    "CD8 T cells": "#1D4ED8",
    "NK cells": "#0F766E",
    "B cells": "#7C3AED",
    "CD14+ Monocytes": "#E9A93B",
    "FCGR3A+ Monocytes": "#64748B",
    "Dendritic cells": "#D55E00",
    "Megakaryocytes": "#9D174D",
}

PBMC68K_GROUP = {
    "CD4+/CD25 T Reg": "CD4 T cells",
    "CD4+/CD45RO+ Memory": "CD4 T cells",
    "CD4+/CD45RA+/CD25- Naive T": "CD4 T cells",
    "CD4+ T Helper2": "CD4 T cells",
    "CD8+ Cytotoxic T": "CD8 T cells",
    "CD8+/CD45RA+ Naive Cytotoxic": "CD8 T cells",
    "CD56+ NK": "NK cells",
    "CD19+ B": "B cells",
    "CD14+ Monocyte": "CD14+ Monocytes",
    "Dendritic": "Dendritic cells",
    "CD34+": "Megakaryocytes",
}

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 8.0,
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


def _plot_umap_panel(
    ax: plt.Axes,
    xy: np.ndarray,
    labels: np.ndarray,
    rare_types: tuple[str, ...],
    title: str,
    badge: str,
    highlight: bool = False,
    large_atlas: bool = False,
) -> None:
    for ct in CELL_ORDER:
        m = labels == ct
        if not np.any(m):
            continue
        is_rare = ct in rare_types
        if large_atlas:
            sz = 5.0 if is_rare else 0.75
            al = 0.92 if is_rare else 0.42
            ew = 0.5 if is_rare else 0.0
            ec = "#0F172A" if is_rare else "none"
        else:
            sz = 9.0 if is_rare else 3.2
            al = 0.95 if is_rare else 0.78
            ew = 0.5 if is_rare else 0.0
            ec = "#0F172A" if is_rare else "none"
        zo = 6 if is_rare else 2
        ax.scatter(
            xy[m, 0],
            xy[m, 1],
            s=sz,
            c=CELL_PAL[ct],
            alpha=al,
            edgecolors=ec,
            linewidths=ew,
            zorder=zo,
            rasterized=False,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    px = 0.07 * max(float(np.ptp(xy[:, 0])), 1e-4)
    py = 0.14 * max(float(np.ptp(xy[:, 1])), 1e-4)
    ax.set_xlim(float(xy[:, 0].min()) - px, float(xy[:, 0].max()) + px)
    ax.set_ylim(float(xy[:, 1].min()) - py * 1.65, float(xy[:, 1].max()) + py)
    ax.set_title(title, fontsize=8.2, fontweight="bold", color="#0F172A", pad=3.5)
    ax.text(
        0.04,
        0.04,
        badge,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="normal",
        color="#334155",
        bbox=dict(
            boxstyle="round,pad=0.14",
            facecolor="white",
            edgecolor="#CBD5E1",
            alpha=0.92,
            lw=0.5,
        ),
    )
    for sp in ax.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.75)


def _immune_cascade(h_bar: np.ndarray, c_te: np.ndarray, y_te: np.ndarray, genes: np.ndarray, per_prog: int = 3):
    """Order 12 PBMC programs by dominant immune lineage and build normalized cascade matrix."""
    k_prog = h_bar.shape[0]
    lineage_rank = {ct: i for i, ct in enumerate(reversed(CELL_ORDER))}
    prog_scores = []
    for p in range(k_prog):
        w = c_te[:, p]
        best_ct = max(CELL_ORDER, key=lambda ct: float(w[y_te == ct].mean()) if np.any(y_te == ct) else -1.0)
        prog_scores.append((lineage_rank[best_ct], -float(w[y_te == best_ct].mean())))
    order_p = np.argsort([s[0] * 10.0 + s[1] for s in prog_scores])
    h_ord = h_bar[order_p]
    col_ord = h_ord / np.maximum(h_ord.max(axis=0, keepdims=True), 1e-12)

    sel_g: list[int] = []
    sel_s: set[int] = set()
    bnds: list[int] = [0]
    for p in range(k_prog):
        top30 = np.argsort(h_ord[p])[-30:][::-1]
        picked: list[int] = []
        for gi in top30:
            if genes[gi].upper() in PBMC_CANON and int(np.argmax(h_ord[:, gi])) == p and int(gi) not in sel_s:
                picked.append(int(gi))
                sel_s.add(int(gi))
                if len(picked) >= per_prog:
                    break
        for gi in top30:
            if len(picked) >= per_prog:
                break
            if int(np.argmax(h_ord[:, gi])) == p and int(gi) not in sel_s:
                picked.append(int(gi))
                sel_s.add(int(gi))
        for gi in np.argsort(h_ord[p])[-60:][::-1]:
            if len(picked) >= per_prog:
                break
            if int(gi) not in sel_s:
                picked.append(int(gi))
                sel_s.add(int(gi))
        sel_g.extend(picked)
        bnds.append(len(sel_g))

    sub = col_ord[:, sel_g]
    dv, ov = [], []
    for p in range(k_prog):
        s0, s1 = bnds[p], bnds[p + 1]
        dv.append(sub[p, s0:s1])
        mo = np.ones(sub.shape[1], dtype=bool)
        mo[s0:s1] = False
        ov.append(sub[p, mo])
    ctr = float(np.mean(np.concatenate(dv)) / max(float(np.mean(np.concatenate(ov))), 1e-8))
    return sub, sel_g, bnds, ctr


def main() -> None:
    df = pd.read_csv(DONOR_CSV)
    df["heldout_donor"] = df["heldout_donor"].astype(str)
    pb_df = pd.read_csv(PBMC68K_CSV)
    pb_base = pd.read_csv(PBMC68K_BASE_CSV)

    # Preserve paired scResNMF - scPNMF CSV summary for downstream checks
    paired = df[df.model.isin(["scResNMF", "scPNMF"])].pivot(
        index=["regime", "heldout_donor"],
        columns="model",
        values=["rare_f1", "rare_recall", "hvg_demap", "pca30_demap", "celltype_macro_f1"],
    )
    delta = paired.xs("scResNMF", level=1, axis=1) - paired.xs("scPNMF", level=1, axis=1)
    delta.to_csv(RES / "donor_deltas.csv", float_format="%.6f")

    dc = np.load(DONOR_CACHE, allow_pickle=True)
    pc = np.load(PBMC68K_CACHE, allow_pickle=True)

    fig = plt.figure(figsize=(COL_2, COL_2), dpi=300, facecolor="white")
    gs_top = GridSpec(1, 4, figure=fig, left=0.022, right=0.985, top=0.960, bottom=0.750, wspace=0.075)
    gs_mid_l = GridSpec(1, 1, figure=fig, left=0.122, right=0.465, top=0.652, bottom=0.395)
    gs_mid_r = GridSpec(1, 1, figure=fig, left=0.625, right=0.905, top=0.652, bottom=0.395)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.278, bottom=0.072, wspace=0.30)

    # =========================================================================
    # TIER 1 (a-d): Unseen Donor 1256 (scResNMF / scPNMF / GNMF) + 50k Zheng 68k
    # =========================================================================
    d1256 = df[(df["regime"] == "Kang2018_Ctrl_LODO") & (df["heldout_donor"] == "1256")].set_index("model")
    y_1256 = np.asarray(dc["donor1256__y_te"]).astype(str)
    umap_specs = [
        ("(a) scResNMF (Donor 1256)", dc["donor1256__scResNMF__umap2d"], "scResNMF", True),
        ("(b) scPNMF (Donor 1256)", dc["donor1256__scPNMF__umap2d"], "scPNMF", False),
        ("(c) GNMF (Donor 1256)", dc["donor1256__GNMF__umap2d"], "GNMF", False),
    ]
    for ci, (ttl, xy, mn, is_o) in enumerate(umap_specs):
        ax = fig.add_subplot(gs_top[0, ci])
        rf1 = float(d1256.loc[mn, "rare_f1"])
        dm = float(d1256.loc[mn, "pca30_demap"])
        _plot_umap_panel(
            ax,
            xy,
            y_1256,
            rare_types=("Dendritic cells", "Megakaryocytes"),
            title=ttl,
            badge=f"Rare F1 {rf1:.2f} | DEMaP {dm:.2f}",
            highlight=is_o,
            large_atlas=False,
        )

    ax_68k = fig.add_subplot(gs_top[0, 3])
    y_68k_raw = np.asarray(pc["pbmc68k__y_te"]).astype(str)
    y_68k_grp = np.asarray([PBMC68K_GROUP.get(v, "CD4 T cells") for v in y_68k_raw], dtype=object)
    dm_68k = float(pb_df["pca30_demap"].mean())
    # Deterministic stratified subsample for crisp vector PDF rendering while keeping all rare CD34+ and Dendritic cells
    rng_v = np.random.default_rng(42)
    is_cd34 = y_68k_raw == "CD34+"
    is_dc = y_68k_raw == "Dendritic"
    idx_rare = np.where(is_cd34 | is_dc)[0]
    idx_abun = np.where(~(is_cd34 | is_dc))[0]
    take_abun = rng_v.choice(idx_abun, size=min(6500, len(idx_abun)), replace=False)
    keep_68k = np.sort(np.concatenate([idx_rare, take_abun]))
    _plot_umap_panel(
        ax_68k,
        pc["pbmc68k__scResNMF__umap2d"][keep_68k],
        y_68k_grp[keep_68k],
        rare_types=("Megakaryocytes",),
        title="(d) scResNMF (Zheng 68k)",
        badge=f"50k unseen | DEMaP {dm_68k:.2f}",
        highlight=True,
        large_atlas=True,
    )

    leg_items = [
        ("CD4 T", CELL_PAL["CD4 T cells"], False),
        ("CD8 T", CELL_PAL["CD8 T cells"], False),
        ("NK", CELL_PAL["NK cells"], False),
        ("B cell", CELL_PAL["B cells"], False),
        ("CD14+ Mono", CELL_PAL["CD14+ Monocytes"], False),
        ("FCGR3A+ Mono", CELL_PAL["FCGR3A+ Monocytes"], False),
        ("Dendritic*", CELL_PAL["Dendritic cells"], True),
        ("Megakaryocyte / CD34+*", CELL_PAL["Megakaryocytes"], True),
    ]
    handles_u = [
        Line2D(
            [0], [0], marker="o", ls="", markersize=5.0 if rare else 4.2,
            markerfacecolor=col,
            markeredgecolor="#0F172A" if rare else "none",
            markeredgewidth=0.5 if rare else 0.0,
            label=lbl,
        )
        for lbl, col, rare in leg_items
    ]
    fig.legend(
        handles=handles_u,
        loc="center",
        bbox_to_anchor=(0.505, 0.712),
        ncol=4,
        columnspacing=1.15,
        handletextpad=0.30,
        fontsize=8.0,
    )

    # =========================================================================
    # TIER 2 (e): 8-Donor x 7-Method PCA-30 DEMaP Matrix (Ctrl+Stim LODO, 8/8)
    # =========================================================================
    ax_mat = fig.add_subplot(gs_mid_l[0, 0])
    cs_df = df[df["regime"] == "Kang2018_CtrlStim_LODO"]
    donors_ord = ["101", "107", "1015", "1016", "1039", "1244", "1256", "1488"]
    piv = cs_df.pivot(index="model", columns="heldout_donor", values="pca30_demap")[donors_ord]
    piv["Mean"] = piv.mean(axis=1)
    model_ord = ["scResNMF"] + sorted([m for m in piv.index if m != "scResNMF"], key=lambda m: -float(piv.loc[m, "Mean"]))
    piv = piv.loc[model_ord]
    mat = piv.to_numpy(dtype=np.float32)

    ax_mat.imshow(mat, cmap="Blues", vmin=0.45, vmax=0.92, aspect="auto", interpolation="nearest")
    ax_mat.axvline(7.5, color="#0F172A", lw=0.9)
    col_max = mat.max(axis=0)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = float(mat[r, c])
            txt = f"{v:.2f}".lstrip("0")
            is_col_best = v >= float(col_max[c]) - 1e-6
            ax_mat.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold" if is_col_best else "normal",
                color="white" if v >= 0.74 else "#0F172A",
            )
    ax_mat.set_xticks(range(len(piv.columns)))
    ax_mat.set_xticklabels(donors_ord + ["Mean"], rotation=35, ha="right", fontsize=8.0)
    ax_mat.set_yticks(range(len(model_ord)))
    ax_mat.set_yticklabels(model_ord, fontsize=8.0)
    ax_mat.set_xlabel("Held-out PBMC donor", labelpad=2.0)
    ax_mat.set_ylabel("Factorization model")
    ax_mat.set_title("(e) PCA-30 DEMaP across 8 donors (Ctrl+Stim)", loc="left", fontsize=8.2, fontweight="bold", pad=4.0)
    ax_mat.tick_params(direction="in", length=1.5, pad=3.0)

    # =========================================================================
    # TIER 2 (f): scResNMF Deconvolved PBMC Immune Program Cascade (H*)
    # =========================================================================
    ax_h = fig.add_subplot(gs_mid_r[0, 0])
    h_1256 = dc["donor1256__scResNMF__h_bar"].astype(np.float32)
    c_1256 = dc["donor1256__scResNMF__c_te"].astype(np.float32)
    g_1256 = np.asarray(dc["donor1256__genes"]).astype(str)
    sub_h, sel_g, bnds, ctr = _immune_cascade(h_1256, c_1256, y_1256, g_1256, per_prog=3)
    im_h = ax_h.imshow(sub_h.T, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0, interpolation="nearest")
    for b in bnds[1:-1]:
        ax_h.axhline(b - 0.5, color="#334155", lw=0.5, alpha=0.55)
    for p in range(1, h_1256.shape[0]):
        ax_h.axvline(p - 0.5, color="#334155", lw=0.5, alpha=0.35)
    ax_h.set_xticks([0, 5, 11])
    ax_h.set_xticklabels(["P1", "P6", "P12"])
    ax_h.set_xlabel("Ordered PBMC programs", labelpad=2.0)
    tpos, tlbl, tcan = [], [], []
    for p in range(h_1256.shape[0]):
        s0, s1 = bnds[p], bnds[p + 1]
        ch = [idx for idx in range(s0, s1) if g_1256[sel_g[idx]].upper() in PBMC_CANON]
        pi = ch[0] if ch else s0
        tpos.append(pi)
        gn = g_1256[sel_g[pi]]
        ic = gn.upper() in PBMC_CANON
        tlbl.append(f"{gn}*" if ic else gn)
        tcan.append(ic)
    ax_h.set_yticks(tpos)
    ax_h.set_yticklabels(tlbl, fontsize=8.0)
    for lo, ic in zip(ax_h.get_yticklabels(), tcan):
        if ic:
            lo.set_fontweight("bold")
            lo.set_color("#0F172A")
        else:
            lo.set_color("#334155")
    ax_h.set_ylabel("Immune markers", labelpad=3.0)
    ax_h.set_title(rf"(f) scResNMF dictionary ({ctr:.1f}$\times$)", loc="left", fontsize=8.2, fontweight="bold", pad=4.0)
    for sp in ax_h.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.75)

    pos_h = ax_h.get_position()
    cax_h = fig.add_axes([pos_h.x1 + 0.012, pos_h.y0, 0.014, pos_h.height])
    cb_h = fig.colorbar(im_h, cax=cax_h, orientation="vertical")
    cb_h.set_ticks([0.0, 0.5, 1.0])
    cb_h.set_label("Norm. loading", fontsize=8.0, fontweight="bold", labelpad=2.5)

    # =========================================================================
    # TIER 3 (g): Dual-Regime Geometry vs Rare-Type Pareto Frontier
    # =========================================================================
    ax_fr = fig.add_subplot(gs_bot[0, 0])
    ax_fr.grid(True, ls="--", lw=0.5, color="#CBD5E1", alpha=0.85)
    ax_fr.set_axisbelow(True)
    reg_m = df.groupby(["regime", "model"])[["pca30_demap", "rare_f1"]].mean()

    # (marker, size, color, anchor_regime, (dx, dy), ha, use_arrow)
    f_styles = {
        "scResNMF": ("*", 115, "#1D4ED8", "cs", (-6, 12), "center", False),
        "cNMF": ("s", 34, "#B91C1C", "ctrl", (8, 0), "left", False),
        "LDVAE": ("h", 38, "#7C3AED", "ctrl", (8, 0), "left", False),
        "GNMF": ("o", 34, "#0F766E", "ctrl", (-8, 12), "right", True),
        "scPNMF": ("^", 36, "#D97706", "cs", (-6, -15), "right", True),
        "PCA": ("D", 30, "#0284C7", "cs", (8, -12), "left", True),
        "NMF-CD": ("P", 36, "#475569", "ctrl", (-14, 15), "right", True),
    }
    for mn, (mk, sz, col, anch, (dx, dy), ha_m, use_arr) in f_styles.items():
        xc = float(reg_m.loc[("Kang2018_Ctrl_LODO", mn), "pca30_demap"])
        yc = float(reg_m.loc[("Kang2018_Ctrl_LODO", mn), "rare_f1"])
        xs = float(reg_m.loc[("Kang2018_CtrlStim_LODO", mn), "pca30_demap"])
        ys = float(reg_m.loc[("Kang2018_CtrlStim_LODO", mn), "rare_f1"])
        ax_fr.plot([xc, xs], [yc, ys], color=col, lw=0.75, alpha=0.65, zorder=2)
        ax_fr.scatter(xc, yc, s=sz, marker=mk, facecolors=col, edgecolors="#0F172A", linewidths=0.5, zorder=5)
        ax_fr.scatter(xs, ys, s=sz * 0.72, marker=mk, facecolors="white", edgecolors=col, linewidths=0.75, zorder=4)
        ax_pt = (xc, yc) if anch == "ctrl" else (xs, ys)
        arrow_kw = dict(arrowstyle="-", color="#64748B", lw=0.5, shrinkA=0, shrinkB=2) if use_arr else None
        ax_fr.annotate(
            mn,
            ax_pt,
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_m,
            va="center",
            fontsize=8.0,
            fontweight="bold" if mn == "scResNMF" else "normal",
            color="#0F172A" if mn == "scResNMF" else "#334155",
            arrowprops=arrow_kw,
        )
    ax_fr.set_xlim(0.59, 0.915)
    ax_fr.set_ylim(0.38, 0.70)
    ax_fr.set_xticks([0.60, 0.70, 0.80, 0.90])
    ax_fr.set_yticks([0.40, 0.50, 0.60, 0.70])
    ax_fr.set_xlabel("PCA-30 DEMaP (8-donor mean)")
    ax_fr.set_ylabel("Rare-type macro F1")
    ax_fr.set_title("(g) Donor transfer frontier", loc="left", fontsize=8.2, fontweight="bold", pad=4.0)
    leg_fr = [
        Line2D([0], [0], marker="o", ls="", markersize=4.5, markerfacecolor="#334155", markeredgecolor="#0F172A", markeredgewidth=0.5, label="Control"),
        Line2D([0], [0], marker="o", ls="", markersize=4.5, markerfacecolor="white", markeredgecolor="#334155", markeredgewidth=0.75, label="Ctrl+Stim"),
    ]
    ax_fr.legend(handles=leg_fr, loc="lower left", fontsize=8.0, handletextpad=0.25, borderaxespad=0.3)

    # =========================================================================
    # TIER 3 (h): 50k Unseen Zheng 68k CPU Query Latency vs PCA-30 DEMaP
    # =========================================================================
    ax_lat = fig.add_subplot(gs_bot[0, 1])
    ax_lat.grid(True, which="major", ls="--", lw=0.5, color="#CBD5E1", alpha=0.85)
    ax_lat.set_axisbelow(True)
    pb_m = pb_base.groupby("model")[["query_50k_cpu_ms", "pca30_demap", "celltype_acc"]].mean()

    lat_styles = {
        "scResNMF": ("*", 118, "#1D4ED8", (6, 8), "left"),
        "scPNMF": ("^", 40, "#D97706", (6, -8), "left"),
        "PCA": ("D", 34, "#0284C7", (-6, 5), "right"),
        "NMF-CD": ("P", 42, "#475569", (-6, 8), "right"),
        "GNMF": ("o", 38, "#0F766E", (-6, -8), "right"),
    }
    for mn, (mk, sz, col, (dx, dy), ha_m) in lat_styles.items():
        if mn not in pb_m.index:
            continue
        xms = float(pb_m.loc[mn, "query_50k_cpu_ms"])
        ydm = float(pb_m.loc[mn, "pca30_demap"])
        is_o = mn == "scResNMF"
        ax_lat.scatter(
            xms,
            ydm,
            s=sz,
            marker=mk,
            facecolors=col,
            edgecolors="#0F172A",
            linewidths=0.5,
            zorder=5 if is_o else 4,
        )
        lbl = f"{mn} ({xms:.0f} ms)" if xms >= 20 else f"{mn} ({xms:.1f} ms)"
        ax_lat.annotate(
            lbl,
            (xms, ydm),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_m,
            va="center",
            fontsize=8.0,
            fontweight="bold" if is_o else "normal",
            color="#0F172A" if is_o else "#334155",
        )
    ax_lat.set_xscale("log")
    ax_lat.set_xlim(5.0, 520.0)
    ax_lat.set_ylim(0.675, 0.785)
    ax_lat.set_xticks([10.0, 100.0])
    ax_lat.set_xticklabels(["10", "100"])
    ax_lat.set_yticks([0.68, 0.72, 0.76])
    ax_lat.set_xlabel("50k CPU query latency (ms)")
    ax_lat.set_ylabel("PCA-30 DEMaP (50k test)")
    ax_lat.set_title("(h) 50k atlas speed vs geometry", loc="left", fontsize=8.2, fontweight="bold", pad=4.0)

    fig.savefig(OUT / "Fig5_donor_transfer.pdf")
    fig.savefig(OUT / "Fig5_donor_transfer.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
