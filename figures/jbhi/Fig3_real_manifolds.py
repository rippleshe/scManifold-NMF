"""Adapted from scCavNMF, Fig3_real_manifolds under the source project license."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES_DIR = OUT.parents[1] / "results" / "study"
DIST_CACHE = RES_DIR / "viz_cache" / "fig3_real_dist_cache.npz"
PCA_CACHE = RES_DIR / "viz_cache" / "fig3_real_pca_cache.npz"
REAL5_CSV = RES_DIR / "real5_full_5s.csv"
COL_2 = 15.0 / 2.54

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


def main() -> None:
    dist_d = np.load(DIST_CACHE, allow_pickle=True)
    pca_d = np.load(PCA_CACHE, allow_pickle=True)
    real_df = pd.read_csv(REAL5_CSV)

    fig = plt.figure(figsize=(COL_2, 16.5 / 2.54), dpi=300, facecolor="white")
    gs_top = GridSpec(1, 4, figure=fig, left=0.085, right=0.988, top=0.908, bottom=0.702, wspace=0.24)
    gs_mid = GridSpec(1, 5, figure=fig, left=0.085, right=0.988, top=0.595, bottom=0.415, wspace=0.10)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.085, right=0.988, top=0.242, bottom=0.062, width_ratios=[1, 1], wspace=0.18)

    # =========================================================================
    # TIER 1 (a-d): Exact Empirical Binned Quantile Geodesic Distance Curves
    # =========================================================================
    ds_specs = [
        (r"(a) Embryoid Body ($K$=14)", "embryoid_body"),
        (r"(b) GSE132188 ($K$=12)", "pancreas_e12_e15"),
        (r"(c) Pancreas E15.5 ($K$=10)", "pancreas"),
        (r"(d) Bone Marrow ($K$=12)", "bonemarrow"),
    ]
    curve_styles = [
        ("scManifold-NMF", "SCM", "#1D4ED8", "-", 2.0, 6),
        ("scPNMF", "scPNMF", "#D97706", "--", 1.15, 4),
        ("GNMF", "GNMF", "#0F766E", "-.", 1.15, 4),
        ("NMF-CD", "NMF-CD", "#475569", ":", 1.35, 3),
        ("scCavNMF", "scCavNMF", "#DC2626", "--", 1.15, 3),
    ]
    axes_top = []
    for ci, (ttl, dsn) in enumerate(ds_specs):
        ax = fig.add_subplot(gs_top[0, ci])
        axes_top.append(ax)
        ax.plot([0.0, 1.0], [0.0, 1.0], ls="--", lw=0.95, color="#0F172A", alpha=0.55,
                label=r"Ideal ($y = x$)" if ci == 0 else None, zorder=1)
        for mn, disp, col, ls, lw, zo in curve_styles:
            bx = dist_d[f"{dsn}__{mn}__bx"]
            by = dist_d[f"{dsn}__{mn}__by"]
            b25 = dist_d[f"{dsn}__{mn}__b25"]
            b75 = dist_d[f"{dsn}__{mn}__b75"]
            if mn == "scManifold-NMF":
                ax.fill_between(bx, b25, b75, color="#93C5FD", alpha=0.30, zorder=2)
            ax.plot(bx, by, color=col, ls=ls, lw=lw, zorder=zo, label=disp if ci == 0 else None)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.04)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0.0, 0.5, 1.0])
        if ci == 0:
            ax.set_yticklabels(["0", "0.5", "1"])
            ax.set_ylabel("Norm. Latent Dist.", labelpad=3.0)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Norm. Geodesic Dist.", labelpad=2.5)
        ax.set_title(ttl, loc="left", fontsize=8.0, fontweight="bold", pad=4.5)
        ax.grid(True, ls=":", lw=0.5, color="#CBD5E1", alpha=0.85)
        ax.set_axisbelow(True)

    h_top, l_top = axes_top[0].get_legend_handles_labels()
    fig.legend(h_top, l_top, loc="upper center", bbox_to_anchor=(0.535, 0.992),
               ncol=6, columnspacing=0.90, handlelength=1.6, handletextpad=0.35)

    # =========================================================================
    # TIER 2 (e): Pancreas E15.5 Pure 2D Linear PCA Cellular Manifold
    # =========================================================================
    fig.text(
        0.085, 0.630,
        r"(e) Pancreas E15.5 Unseen Cells (2D PCA of Unit-Sphere $\tilde{C}$)",
        ha="left", va="center", fontsize=8.2, fontweight="bold", color="#0F172A",
    )
    mid_methods = ("scManifold-NMF", "GNMF", "scPNMF", "scCavNMF", "NMF-CD")
    tv_p = pca_d["pancreas__t_te"].astype(np.float32)
    sc_last = None
    for ci, mname in enumerate(mid_methods):
        is_o = mname == "scManifold-NMF"
        ax = fig.add_subplot(gs_mid[0, ci])
        xy = pca_d[f"pancreas__{mname}__pca2d"]
        sc_last = ax.scatter(xy[:, 0], xy[:, 1], s=3.4, c=tv_p, cmap="viridis", alpha=0.88, linewidths=0)
        ax.set_xticks([])
        ax.set_yticks([])
        px = 0.08 * max(float(np.ptp(xy[:, 0])), 1e-4)
        py = 0.14 * max(float(np.ptp(xy[:, 1])), 1e-4)
        ax.set_xlim(float(xy[:, 0].min()) - px, float(xy[:, 0].max()) + px)
        ax.set_ylim(float(xy[:, 1].min()) - py * 1.25, float(xy[:, 1].max()) + py)
        for sp in ax.spines.values():
            sp.set_edgecolor("#0F172A" if is_o else "#94A3B8")
            sp.set_linewidth(1.15 if is_o else 0.65)
        ax.set_title("SCM" if is_o else mname, fontweight="bold", color="#0F172A", pad=3.5)

    cax = fig.add_axes([0.36, 0.386, 0.35, 0.011])
    cb = fig.colorbar(sc_last, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["Early (0.0)", "0.5", "Late (1.0)"])
    cb.set_label("Developmental Pseudotime", fontsize=8.0, fontweight="bold", labelpad=2.0)
    cb.ax.tick_params(labelsize=8.0, pad=1.5)

    # =========================================================================
    # TIER 3 (f-g): Side-by-Side 5-Seed Mean +/- SD Grouped Bar Charts
    # =========================================================================
    bar_colors = {
        "scManifold-NMF": "#1D4ED8",
        "scPNMF": "#E9A93B",
        "GNMF": "#0F766E",
        "NMF-CD": "#64748B",
        "scCavNMF": "#B91C1C",
    }
    f_methods = ("scManifold-NMF", "scPNMF", "GNMF", "NMF-CD", "scCavNMF")

    # (f) Geodesic DEMaP (with genuine 5-seed SD error bars)
    ax_f = fig.add_subplot(gs_bot[0, 0])
    f_cohorts = [
        ("embryoid_body", "Embryoid\nBody"),
        ("pancreas_e12_e15", "GSE132188\n(4-Day)"),
        ("pancreas", "Pancreas\nE15.5"),
        ("bonemarrow", "Bone Marrow\nCD34+"),
    ]
    xf = np.arange(len(f_cohorts), dtype=float)
    wf = 0.155
    for mi, mn in enumerate(f_methods):
        vals, errs = [], []
        for dk, _ in f_cohorts:
            sub = real_df[(real_df["dataset"] == dk) & (real_df["model"] == mn)]["hvg_demap"]
            vals.append(float(sub.mean()))
            errs.append(float(sub.std()))
        pos = xf + (mi - (len(f_methods) - 1) / 2.0) * wf
        ax_f.bar(
            pos, vals, width=wf * 0.92, yerr=errs, capsize=1.6,
            error_kw=dict(lw=0.6, ecolor="#0F172A"),
            color=bar_colors[mn], edgecolor="#0F172A", lw=0.45, label=mn,
        )
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([lbl for _, lbl in f_cohorts])
    ax_f.set_xlim(-0.56, 3.56)
    ax_f.set_ylim(0.0, 1.04)
    ax_f.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_f.set_ylabel("Mean ± SD", labelpad=3.0)
    ax_f.set_title("(f) Geodesic DEMaP", loc="left", fontweight="bold", pad=4.5)
    ax_f.grid(True, axis="y", ls="--", lw=0.5, color="#CBD5E1", alpha=0.8)
    ax_f.set_axisbelow(True)

    # Four cohorts with cell-type labels.
    ax_g = fig.add_subplot(gs_bot[0, 1])
    g_tasks = [f_cohorts[0], ("paul15", "Paul15"), *f_cohorts[2:]]
    xg = np.arange(len(g_tasks), dtype=float)
    wg = 0.155
    for mi, mn in enumerate(f_methods):
        vals, errs = [], []
        for dk, _ in g_tasks:
            sub = real_df[(real_df["dataset"] == dk) & (real_df["model"] == mn)]["rare_recall"]
            vals.append(float(sub.mean()))
            errs.append(float(sub.std()))
        pos = xg + (mi - (len(f_methods) - 1) / 2.0) * wg
        ax_g.bar(
            pos, vals, width=wg * 0.92, yerr=errs, capsize=1.6,
            error_kw=dict(lw=0.6, ecolor="#0F172A"),
            color=bar_colors[mn], edgecolor="#0F172A", lw=0.45,
        )
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([lbl for _, lbl in g_tasks])
    ax_g.set_xlim(-0.56, 3.56)
    ax_g.set_ylim(0, 1.04)
    ax_g.set_yticks([0, .25, .50, .75, 1.00])
    ax_g.tick_params(axis="y", labelsize=7)
    ax_g.set_title("(g) Rare Cell Type Recall", loc="left", fontweight="bold", pad=4.5)
    ax_g.grid(True, axis="y", ls="--", lw=0.5, color="#CBD5E1", alpha=0.8)
    ax_g.set_axisbelow(True)

    # Shared compact legend cleanly sitting above panels f-g
    h_bot, l_bot = ax_f.get_legend_handles_labels()
    fig.legend(h_bot, l_bot, loc="center", bbox_to_anchor=(0.535, 0.292),
               ncol=5, columnspacing=1.10, handlelength=1.25, handletextpad=0.35)

    fig.savefig(OUT / "Fig3_real_manifolds.pdf")
    fig.savefig(OUT / "Fig3_real_manifolds.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
