"""Adapted from scCavNMF, Fig4_dictionary_H under the source project license."""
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
REAL5_CSV = RES_DIR / "real5_full_5s.csv"
STAB_CSV = RES_DIR / "real5_stability_5s.csv"
COL_2 = 15.0 / 2.54

PAN_CANON = {"NEUROG3", "PDX1", "INS1", "INS2", "GCG", "SST", "GHRL", "TOP2A", "MKI67", "SOX9"}
PRIMARY_REAL4 = ("embryoid_body", "pancreas_e12_e15", "pancreas", "bonemarrow")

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


def _cos_mat(h: np.ndarray) -> np.ndarray:
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return np.abs(hn @ hn.T)


def _cascade_matrix(h: np.ndarray, c_te: np.ndarray, t_te: np.ndarray, genes: np.ndarray, per_prog: int = 5):
    k_prog = h.shape[0]
    # Full profiles contain common genes. Rank relative excess for every method.
    h = np.maximum(h - h.mean(axis=0, keepdims=True), 0)
    col_norm = h / np.maximum(h.max(axis=0, keepdims=True), 1e-12)
    order_p = np.argsort((c_te.T @ t_te) / np.maximum(c_te.sum(axis=0), 1e-8))
    h_ord = h[order_p]
    col_ord = col_norm[order_p]
    sel_g: list[int] = []
    sel_s: set[int] = set()
    bnds: list[int] = [0]
    for p in range(k_prog):
        top30 = np.argsort(h_ord[p])[-30:][::-1]
        picked: list[int] = []
        for gi in top30:
            if genes[gi].upper() in PAN_CANON and int(np.argmax(h_ord[:, gi])) == p and int(gi) not in sel_s:
                picked.append(int(gi))
                sel_s.add(int(gi))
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
    return sub, sel_g, bnds, ctr, h_ord


def main() -> None:
    hc = np.load(H_CACHE, allow_pickle=True)
    real_df = pd.read_csv(REAL5_CSV)
    stab_df = pd.read_csv(STAB_CSV)

    r4_dm = real_df[real_df["dataset"].isin(PRIMARY_REAL4)].groupby("model")["hvg_demap"].mean()
    r4_j50 = stab_df[stab_df["dataset"].isin(PRIMARY_REAL4)].groupby("model")["j50"].mean()

    genes_p = np.asarray(hc["pancreas__genes"]).astype(str)
    t_p = hc["pancreas__t_te"].astype(np.float32)

    fig = plt.figure(figsize=(COL_2, 14.0 / 2.54), dpi=300, facecolor="white")
    gs_top = GridSpec(1, 3, figure=fig, left=0.140, right=0.905, top=0.945, bottom=0.495, wspace=0.46)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.068, right=0.488, top=0.372, bottom=0.085, wspace=0.26)
    gs_fr = GridSpec(1, 1, figure=fig, left=0.678, right=0.988, top=0.372, bottom=0.085)

    # Top Row (a-c): Side-by-side Pancreas E15.5 Block-Diagonal Cascades
    top_specs = [("(a) SCM", "scManifold-NMF", True), ("(b) NMF-CD", "NMF-CD", False), ("(c) cNMF", "cNMF", False)]
    im_top = None
    for ci, (lbl_p, mname, is_o) in enumerate(top_specs):
        ax = fig.add_subplot(gs_top[0, ci])
        h_m = hc[f"pancreas__{mname}__h_bar"].astype(np.float32)
        c_m = hc[f"pancreas__{mname}__c_te_bar"].astype(np.float32)
        sub, sel_g, bnds, ctr, _ = _cascade_matrix(h_m, c_m, t_p, genes_p, per_prog=5)
        im_top = ax.imshow(sub.T, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0, interpolation="nearest")
        for b in bnds[1:-1]:
            ax.axhline(b - 0.5, color="#334155", lw=0.45, alpha=0.50)
        for p in range(1, h_m.shape[0]):
            ax.axvline(p - 0.5, color="#334155", lw=0.35, alpha=0.35)
        ax.set_xticks([0, 4, 9])
        ax.set_xticklabels(["P1", "P5", "P10"])
        ax.set_xlabel("Ordered Programs")
        tpos, tlbl, tcan = [], [], []
        for p in range(h_m.shape[0]):
            s0, s1 = bnds[p], bnds[p + 1]
            ch = [idx for idx in range(s0, s1) if genes_p[sel_g[idx]].upper() in PAN_CANON]
            if ch:
                pi = ch[0]
            else:
                short_hits = [idx for idx in range(s0, s1) if len(genes_p[sel_g[idx]]) <= 9]
                pi = short_hits[0] if short_hits else s0
            tpos.append(pi)
            gn = genes_p[sel_g[pi]]
            ic = gn.upper() in PAN_CANON
            tlbl.append(f"{gn}*" if ic else gn)
            tcan.append(ic)
        ax.set_yticks(tpos)
        ax.set_yticklabels(tlbl, fontsize=8.0)
        for lo, ic in zip(ax.get_yticklabels(), tcan):
            if ic:
                lo.set_fontweight("bold")
                lo.set_color("#0F172A")
            else:
                lo.set_color("#334155")
        ax.set_title(rf"{lbl_p} ({ctr:.1f}$\times$)", loc="left", fontweight="bold",
                     color="#0F172A", pad=4.5)
        if ci == 0:
            ax.set_ylabel("Representative Program Genes")
        for sp in ax.spines.values():
            sp.set_edgecolor("#0F172A" if is_o else "#94A3B8")
            sp.set_linewidth(1.15 if is_o else 0.65)

    cax_top = fig.add_axes([0.922, 0.495, 0.014, 0.450])
    cb_top = fig.colorbar(im_top, cax=cax_top, orientation="vertical")
    cb_top.set_ticks([0.0, 0.5, 1.0])
    cb_top.set_label("Relative Excess", fontsize=8.0, fontweight="bold", labelpad=3.0)

    # Bottom-Left & Middle (d-e): Human Embryoid Body Program Crosstalk |cos(H_i, H_j)|
    im_bot = None
    ax_e = None
    for ci, (lbl_p, mname, is_o) in enumerate([("(d) SCM", "scManifold-NMF", True), ("(e) cNMF", "cNMF", False)]):
        ax = fig.add_subplot(gs_bot[0, ci])
        ax_e = ax
        h_eb = hc[f"embryoid_body__{mname}__h_bar"].astype(np.float32)
        c_eb = hc[f"embryoid_body__{mname}__c_te_bar"].astype(np.float32)
        t_eb = hc["embryoid_body__t_te"].astype(np.float32)
        ord_e = np.argsort((c_eb.T @ t_eb) / np.maximum(c_eb.sum(axis=0), 1e-8))
        smat = _cos_mat(h_eb[ord_e])
        off_v = float(smat[~np.eye(smat.shape[0], dtype=bool)].mean())
        im_bot = ax.imshow(smat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        k_e = smat.shape[0]
        ax.set_xticks([0, 6, k_e - 1])
        ax.set_xticklabels(["1", "7", str(k_e)])
        ax.set_yticks([0, 6, k_e - 1])
        ax.set_yticklabels(["1", "7", str(k_e)])
        ax.set_xlabel("Program")
        if ci == 0:
            ax.set_ylabel("Program")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{lbl_p}\n(Off-Cos = {off_v:.2f})", loc="left", fontsize=8.0, fontweight="bold",
                     color="#0F172A", pad=4.0)
        for sp in ax.spines.values():
            sp.set_edgecolor("#0F172A" if is_o else "#94A3B8")
            sp.set_linewidth(1.15 if is_o else 0.65)

    pos_e = ax_e.get_position()
    cax_bot = fig.add_axes([pos_e.x1 + 0.012, pos_e.y0, 0.013, pos_e.height])
    cb_bot = fig.colorbar(im_bot, cax=cax_bot, orientation="vertical")
    cb_bot.set_ticks([0.0, 0.5, 1.0])
    cb_bot.set_label(r"$|\cos(\bar{H}_i, \bar{H}_j)|$", fontsize=8.0, fontweight="bold", labelpad=2.0)

    # Bottom-Right (f): Dual-Axis Frontier across 4 Primary Real Cohorts
    ax_f = fig.add_subplot(gs_fr[0, 0])
    ax_f.grid(True, ls="--", lw=0.5, color="#CBD5E1", alpha=0.8)
    ax_f.set_axisbelow(True)

    # (marker, size, facecolor, edgecolor, lw, zorder, (dx, dy), label, ha, use_arrow)
    m_styles = {
        "scManifold-NMF": ("*", 115, "#1D4ED8", "#0F172A", 0.55, 5, (1, 9), "SCM", "center", False),
        "scCavNMF": ("D", 32, "#B91C1C", "#0F172A", .55, 5, (-6, -15), "scCavNMF", "right", True),
        "scPNMF": ("^", 38, "#D97706", "#0F172A", 0.50, 4, (9, -15), "scPNMF", "left", True),
        "NMF-CD": ("+", 50, "#475569", "#475569", 1.10, 4, (9, 14), "NMF-CD", "left", True),
        "GNMF": ("o", 34, "#64748B", "#0F172A", 0.50, 4, (-10, 1), "GNMF", "right", True),
        "cNMF": ("s", 34, "#94A3B8", "#0F172A", 0.50, 4, (-6, -14), "cNMF", "right", False),
        "scHPF": ("v", 36, "#94A3B8", "#0F172A", 0.50, 4, (7, -3), "scHPF", "left", False),
        "LDVAE": ("h", 40, "#7C3AED", "#0F172A", 0.50, 4, (7, -3), "LDVAE", "left", False),
    }

    for mname, (mk, sz, fcol, ecol, mlw, zo, (dx, dy), lbl, ha_mode, use_arr) in m_styles.items():
        if mname not in r4_dm.index or mname not in r4_j50.index:
            continue
        xv = float(r4_dm.loc[mname])
        yv = float(r4_j50.loc[mname])
        is_o = mname == "scManifold-NMF"
        if mk == "+":
            ax_f.scatter(xv, yv, s=sz, marker=mk, color=fcol, linewidths=mlw, zorder=zo)
        else:
            ax_f.scatter(xv, yv, s=sz, marker=mk, facecolors=fcol, edgecolors=ecol, linewidths=mlw, zorder=zo)
        arrow_kw = dict(arrowstyle="-", color="#64748B", lw=0.55, shrinkA=0, shrinkB=2) if use_arr else None
        ax_f.annotate(
            lbl, (xv, yv), xytext=(dx, dy), textcoords="offset points", ha=ha_mode, va="center",
            fontsize=7.3, fontweight="bold" if is_o else "normal",
            color="#0F172A" if is_o else "#334155",
            linespacing=1.02, arrowprops=arrow_kw,
        )

    ax_f.set_xlim(r4_dm[list(m_styles)].min() - 0.09, r4_dm[list(m_styles)].max() + 0.06)
    ax_f.set_ylim(-0.04, 1.22)
    ax_f.set_xticks([0.60, 0.70, 0.80])
    ax_f.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_f.set_xlabel(r"Mean DEMaP ($\tilde{C}$, 4 Cohorts)")
    ax_f.set_ylabel(r"Cross-Seed $J_{50}$ ($\bar{H}$)")
    ax_f.set_title("(f) Geometry and Stability", loc="left", fontweight="bold", pad=4.5)

    fig.savefig(OUT / "Fig4_dictionary_H.pdf")
    fig.savefig(OUT / "Fig4_dictionary_H.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
