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
SYN_CACHE = RES_DIR / "viz_cache" / "fig2_sandwich_gap_cache.npz"
HOLD_CSV = RES_DIR / "holdout_3regimes_5s.csv"
COL_2 = 15.0 / 2.54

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


def _draw_sandwich(ax: plt.Axes, xy: np.ndarray, role: np.ndarray, highlight: bool = False, badge: str = "") -> None:
    for rcode, col, sz, al, zo in [
        (0, "#CBD5E1", 2.3, 0.55, 1),
        (1, "#2563EB", 3.3, 0.80, 2),
        (2, "#F59E0B", 3.3, 0.80, 2),
        (3, "#DC2626", 4.5, 0.94, 4),
    ]:
        m = role == rcode
        if np.any(m):
            ax.scatter(xy[m, 0], xy[m, 1], s=sz, c=col, alpha=al, linewidths=0, zorder=zo)
    ax.set_xticks([]); ax.set_yticks([])
    px = 0.08 * max(float(np.ptp(xy[:, 0])), 1e-4)
    py = 0.14 * max(float(np.ptp(xy[:, 1])), 1e-4)
    ax.set_xlim(float(xy[:, 0].min()) - px, float(xy[:, 0].max()) + px)
    ax.set_ylim(float(xy[:, 1].min()) - py * 1.55, float(xy[:, 1].max()) + py)
    for sp in ax.spines.values():
        sp.set_edgecolor("#0F172A" if highlight else "#94A3B8")
        sp.set_linewidth(1.15 if highlight else 0.65)
    if badge:
        ax.text(
            0.04, 0.04, badge, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.0, fontweight="bold" if highlight else "normal",
            color="#0F172A" if highlight else "#334155",
            bbox=dict(boxstyle="round,pad=0.11", facecolor="white",
                      edgecolor="#64748B" if highlight else "#CBD5E1", alpha=0.92, lw=0.5),
        )


def main() -> None:
    syn_data = np.load(SYN_CACHE, allow_pickle=True)
    df = pd.read_csv(HOLD_CSV)
    m_mean = df.groupby(["dataset", "regime", "model"]).mean(numeric_only=True)

    vis_methods = ("scManifold-NMF", "scCavNMF", "scPNMF", "GNMF", "NMF-CD")
    cols = ("GT",) + vis_methods

    fig = plt.figure(figsize=(COL_2, 9.0 / 2.54), dpi=300, facecolor="white")
    gs = GridSpec(3, 6, figure=fig, left=0.105, right=0.990, top=0.840, bottom=0.025, wspace=0.11, hspace=0.16)

    leg_h = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#2563EB", markersize=5.2, label="Before Gap (Train)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#DC2626", markersize=5.6, label="Held-Out Gap (Unseen)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#F59E0B", markersize=5.2, label="After Gap (Train)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#CBD5E1", markersize=4.8, label="Other Branch"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.545, 0.990), ncol=4, handletextpad=0.25, columnspacing=0.85)

    syn_specs = [
        ("sim_hier_tree", "gap_mid", "Hierarchical Tree\n(Mid Bridge)"),
        ("sim_cycle_exit", "gap_mid", "Cell Cycle + Exit\n(Exit Bridge)"),
        ("sim_swiss_roll", "gap_mid", "Swiss Roll\n(Mid Slice)"),
    ]
    for ri, (ds_name, reg_key, rlbl) in enumerate(syn_specs):
        role = syn_data[f"{ds_name}__{reg_key}__role"]
        for ci, col_m in enumerate(cols):
            ax = fig.add_subplot(gs[ri, ci])
            is_o = col_m == "scManifold-NMF"
            xy = syn_data[f"{ds_name}__{reg_key}__gt"] if col_m == "GT" else syn_data[f"{ds_name}__{reg_key}__{col_m}__mds2d"]
            badge = "" if col_m == "GT" else f"{float(m_mean.loc[(ds_name, reg_key, col_m), 'gap_train_demap']):.3f}"
            _draw_sandwich(ax, xy, role, highlight=is_o, badge=badge)
            if ri == 0:
                t_s = "Ground\nTruth" if col_m == "GT" else ("SCM" if is_o else col_m)
                ax.set_title(t_s, fontweight="bold", color="#0F172A", pad=4.5)
            if ci == 0:
                ax.set_ylabel(rlbl, labelpad=4.0)

    fig.savefig(OUT / "Fig2_gap_generalization.pdf")
    fig.savefig(OUT / "Fig2_gap_generalization.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
