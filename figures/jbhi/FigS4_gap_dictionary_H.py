"""Adapted from scCavNMF. See benchmarks/jbhi/LICENSE."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES_DIR = OUT.parents[1] / "results" / "study"
H_CACHE = RES_DIR / "viz_cache" / "fig4_dictionary_H_cache.npz"
HGAP_CACHE = RES_DIR / "viz_cache" / "figS3_h_gap_cache.npz"
HGAP_CSV = RES_DIR / "dictionary_gap_fidelity_5s.csv"
COL_2 = 15.0 / 2.54

EB_CANON = {"POU5F1", "NANOG", "MKI67", "SOX2", "PAX6", "SOX10", "MPZ", "SOX17", "FOXA2", "T", "HAND1", "KDR", "CDH5", "TNNT2"}

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 8.1,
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


def _cascade_eb(h: np.ndarray, c_te: np.ndarray, t_te: np.ndarray, genes: np.ndarray, per_prog: int = 4):
    k_prog = h.shape[0]
    # Full profiles contain common genes. Rank relative excess for every method.
    h = np.maximum(h - h.mean(axis=0, keepdims=True), 0)
    col_norm = h / np.maximum(h.max(axis=0, keepdims=True), 1e-12)
    order_p = np.argsort((c_te.T @ t_te) / np.maximum(c_te.sum(axis=0), 1e-8))
    h_ord = h[order_p]; col_ord = col_norm[order_p]
    sel_g, sel_s, bnds = [], set(), [0]
    for p in range(k_prog):
        top30 = np.argsort(h_ord[p])[-30:][::-1]
        picked = []
        for gi in top30:
            if genes[gi].upper() in EB_CANON and int(np.argmax(h_ord[:, gi])) == p and int(gi) not in sel_s:
                picked.append(int(gi)); sel_s.add(int(gi))
        for gi in top30:
            if len(picked) >= per_prog:
                break
            if int(np.argmax(h_ord[:, gi])) == p and int(gi) not in sel_s:
                picked.append(int(gi)); sel_s.add(int(gi))
        for gi in np.argsort(h_ord[p])[-60:][::-1]:
            if len(picked) >= per_prog:
                break
            if int(gi) not in sel_s:
                picked.append(int(gi)); sel_s.add(int(gi))
        sel_g.extend(picked); bnds.append(len(sel_g))
    sub = col_ord[:, sel_g]
    dv, ov = [], []
    for p in range(k_prog):
        s0, s1 = bnds[p], bnds[p + 1]
        dv.append(sub[p, s0:s1])
        mo = np.ones(sub.shape[1], dtype=bool); mo[s0:s1] = False
        ov.append(sub[p, mo])
    ctr = float(np.mean(np.concatenate(dv)) / max(float(np.mean(np.concatenate(ov))), 1e-8))
    return sub, sel_g, bnds, ctr


def main() -> None:
    hc = np.load(H_CACHE, allow_pickle=True)
    hg = np.load(HGAP_CACHE, allow_pickle=True)
    df_hg = pd.read_csv(HGAP_CSV)

    genes_e = np.asarray(hc["embryoid_body__genes"]).astype(str)
    t_e = hc["embryoid_body__t_te"].astype(np.float32)

    fig = plt.figure(figsize=(COL_2, 14.2 / 2.54), dpi=300, facecolor="white")
    gs_top = GridSpec(1, 3, figure=fig, left=0.140, right=0.905, top=0.945, bottom=0.475, wspace=0.58)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.072, right=0.470, top=0.362, bottom=0.082, wspace=0.26)
    gs_fr = GridSpec(1, 1, figure=fig, left=0.690, right=0.985, top=0.362, bottom=0.082)

    im_top = None
    for ci, (lbl_p, mname, is_o) in enumerate([("(a) SCM", "scManifold-NMF", True), ("(b) NMF-CD", "NMF-CD", False), ("(c) cNMF", "cNMF", False)]):
        ax = fig.add_subplot(gs_top[0, ci])
        h_m = hc[f"embryoid_body__{mname}__h_bar"].astype(np.float32)
        c_m = hc[f"embryoid_body__{mname}__c_te_bar"].astype(np.float32)
        sub, sel_g, bnds, ctr = _cascade_eb(h_m, c_m, t_e, genes_e, per_prog=4)
        im_top = ax.imshow(sub.T, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0, interpolation="nearest")
        for b in bnds[1:-1]:
            ax.axhline(b - 0.5, color="#334155", lw=0.4, alpha=0.45)
        for p in range(1, h_m.shape[0]):
            ax.axvline(p - 0.5, color="#334155", lw=0.35, alpha=0.35)
        ax.set_xticks([0, 6, 13]); ax.set_xticklabels(["P1", "P7", "P14"])
        ax.set_xlabel("Day-Ordered Programs")
        tpos, tlbl, tcan = [], [], []
        for p in range(h_m.shape[0]):
            s0, s1 = bnds[p], bnds[p + 1]
            ch = [idx for idx in range(s0, s1) if genes_e[sel_g[idx]].upper() in EB_CANON]
            if ch or (p % 2 == 0):
                pi = ch[0] if ch else s0
                tpos.append(pi)
                gn = genes_e[sel_g[pi]]
                ic = gn.upper() in EB_CANON
                tlbl.append(f"{gn}*" if ic else gn)
                tcan.append(ic)
        ax.set_yticks(tpos); ax.set_yticklabels(tlbl, fontsize=8.0)
        for lo, ic in zip(ax.get_yticklabels(), tcan):
            if ic:
                lo.set_fontweight("bold"); lo.set_color("#0F172A")
            else:
                lo.set_color("#334155")
        ax.set_title(rf"{lbl_p} ({ctr:.1f}$\times$)", loc="left", fontweight="bold", color="#0F172A", pad=4.5)
        if ci == 0:
            ax.set_ylabel("Representative Program Genes")
        for sp in ax.spines.values():
            sp.set_edgecolor("#0F172A" if is_o else "#94A3B8")
            sp.set_linewidth(1.15 if is_o else 0.65)

    cax_top = fig.add_axes([0.922, 0.475, 0.014, 0.470])
    cb_top = fig.colorbar(im_top, cax=cax_top, orientation="vertical")
    cb_top.set_ticks([0.0, 0.5, 1.0])
    cb_top.set_label("Relative Excess", fontsize=8.0, fontweight="bold", labelpad=3.0)

    e13_s = df_hg[df_hg["scenario"] == "GSE132188_HideE13.5"].groupby("model").mean(numeric_only=True)
    im_bot = None
    ax_e = None
    for ci, (lbl_p, mname, is_o) in enumerate([("(d) SCM", "scManifold-NMF", True), ("(e) NMF-CD", "NMF-CD", False)]):
        ax = fig.add_subplot(gs_bot[0, ci])
        ax_e = ax
        mat = hg[f"GSE132188_HideE13.5__{mname}__sim"]
        im_bot = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        ax.set_xticks([0, 5, 11]); ax.set_xticklabels(["1", "6", "12"])
        ax.set_yticks([0, 5, 11]); ax.set_yticklabels(["1", "6", "12"])
        ax.set_xlabel(r"$H_{\mathrm{gap}}$")
        if ci == 0:
            ax.set_ylabel(r"$H_{\mathrm{full}}$")
        else:
            ax.set_yticklabels([])
        ctr = float(e13_s.loc[mname, "diag_offdiag_ratio"])
        ax.set_title(rf"{lbl_p} ({ctr:.1f}$\times$)", loc="left", fontweight="bold", color="#0F172A", pad=4.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#0F172A" if is_o else "#94A3B8")
            sp.set_linewidth(1.15 if is_o else 0.65)

    pos_e = ax_e.get_position()
    cax_bot = fig.add_axes([pos_e.x1 + 0.012, pos_e.y0, 0.013, pos_e.height])
    cb_bot = fig.colorbar(im_bot, cax=cax_bot, orientation="vertical")
    cb_bot.set_ticks([0.0, 0.5, 1.0])
    cb_bot.set_label("Cosine Similarity", fontsize=8.0, fontweight="bold", labelpad=2.0)

    ax_f = fig.add_subplot(gs_fr[0, 0])
    scens = [("GSE132188_HideE13.5", "GSE132188\nHide E13.5"), ("HierTree_MidBridge", "Hierarchical Tree\nHide Mid Bridge")]
    m_ord = [("scManifold-NMF", "SCM", "#1D4ED8"), ("NMF-CD", "NMF-CD", "#64748B"), ("cNMF", "cNMF", "#B91C1C")]
    xp = np.arange(len(scens), dtype=float)
    w = 0.24
    for mi, (mn, disp, col) in enumerate(m_ord):
        vals = [float(df_hg[(df_hg["scenario"] == sk) & (df_hg["model"] == mn)]["diag_offdiag_ratio"].mean()) for sk, _ in scens]
        errs = [float(df_hg[(df_hg["scenario"] == sk) & (df_hg["model"] == mn)]["diag_offdiag_ratio"].std()) for sk, _ in scens]
        bars = ax_f.bar(xp + (mi - 1) * w, vals, width=w, yerr=errs, capsize=2.0, color=col, edgecolor="#0F172A", lw=0.5, label=disp)
        for r, er in zip(bars, errs):
            h = r.get_height()
            ax_f.text(r.get_x() + r.get_width() / 2, h + er + 0.30, rf"{h:.1f}$\times$", ha="center", va="bottom", fontsize=8.0)
    ax_f.set_xticks(xp); ax_f.set_xticklabels([lbl for _, lbl in scens])
    ax_f.set_ylim(0, max(11., 1.5*df_hg.diag_offdiag_ratio.max()))
    ax_f.set_yticks([0, 2, 4, 6, 8, 10])
    ax_f.set_ylabel("Block-Diagonal Contrast")
    ax_f.set_title("(f) Missing-Stage Contrast", loc="left", fontweight="bold", pad=4.5)
    ax_f.legend(loc="upper center", bbox_to_anchor=(0.50, 1.01), ncol=3, columnspacing=0.45, handlelength=0.9, handletextpad=0.25, fontsize=7.5)
    ax_f.grid(True, axis="y", ls="--", lw=0.5, color="#CBD5E1", alpha=0.8); ax_f.set_axisbelow(True)

    fig.savefig(OUT / "FigS4_gap_dictionary_H.pdf")
    fig.savefig(OUT / "FigS4_gap_dictionary_H.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
