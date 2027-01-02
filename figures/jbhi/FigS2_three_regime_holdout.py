"""Three-regime missing-stage holdout across tree and Swiss-roll topologies."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES_DIR = OUT.parents[1] / "results" / "study"
CACHE_NPZ = RES_DIR / "viz_cache" / "fig2_sandwich_gap_cache.npz"
HOLD_CSV = RES_DIR / "holdout_3regimes_5s.csv"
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
    data = np.load(CACHE_NPZ, allow_pickle=True)
    df = pd.read_csv(HOLD_CSV)
    m_mean = df.groupby(["dataset", "regime", "model"]).mean(numeric_only=True)

    vis_methods = ("scResNMF", "scPNMF", "GNMF", "cNMF", "NMF-CD")
    cols = ("GT",) + vis_methods

    fig = plt.figure(figsize=(COL_2, 15.4 / 2.54), dpi=300, facecolor="white")
    gs = GridSpec(6, 6, figure=fig, left=0.095, right=0.988, top=0.910, bottom=0.015, wspace=0.11, hspace=0.14)

    leg_top = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#2563EB", markersize=5.0, label="Before Gap (Train)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#DC2626", markersize=5.4, label="Held-Out Gap (Unseen)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#F59E0B", markersize=5.0, label="After Gap (Train)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#CBD5E1", markersize=4.6, label="Other Branch"),
    ]
    fig.legend(handles=leg_top, loc="upper center", bbox_to_anchor=(0.545, 0.992), ncol=4, handletextpad=0.25, columnspacing=0.85)

    grid_specs = [
        ("sim_hier_tree", "gap_start", "Tree\nStart Root"),
        ("sim_hier_tree", "gap_mid", "Tree\nMid Bridge"),
        ("sim_hier_tree", "gap_end", "Tree\nEnd Leaf"),
        ("sim_swiss_roll", "gap_start", "Swiss Roll\nStart Slice"),
        ("sim_swiss_roll", "gap_mid", "Swiss Roll\nMid Slice"),
        ("sim_swiss_roll", "gap_end", "Swiss Roll\nEnd Slice"),
    ]

    for ri, (ds_name, reg_key, rlbl) in enumerate(grid_specs):
        role = data[f"{ds_name}__{reg_key}__role"]
        row_vals = {m: float(m_mean.loc[(ds_name, reg_key, m), "gap_train_demap"]) for m in vis_methods}
        row_max = max(row_vals.values())
        for ci, col_m in enumerate(cols):
            ax = fig.add_subplot(gs[ri, ci])
            xy = data[f"{ds_name}__{reg_key}__gt"] if col_m == "GT" else data[f"{ds_name}__{reg_key}__{col_m}__mds2d"]
            for rcode, col, sz, al, zo in [(0, "#CBD5E1", 2.1, 0.50, 1), (1, "#2563EB", 3.1, 0.78, 2), (2, "#F59E0B", 3.1, 0.78, 2), (3, "#DC2626", 4.3, 0.92, 4)]:
                m = role == rcode
                if np.any(m):
                    ax.scatter(xy[m, 0], xy[m, 1], s=sz, c=col, alpha=al, linewidths=0, zorder=zo)
            ax.set_xticks([]); ax.set_yticks([])
            px = 0.08 * max(float(np.ptp(xy[:, 0])), 1e-4)
            py = 0.14 * max(float(np.ptp(xy[:, 1])), 1e-4)
            ax.set_xlim(float(xy[:, 0].min()) - px, float(xy[:, 0].max()) + px)
            ax.set_ylim(float(xy[:, 1].min()) - py * 1.55, float(xy[:, 1].max()) + py)
            for sp in ax.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.75)
            if ri == 0:
                t_s = "Ground\nTruth" if col_m == "GT" else col_m
                ax.set_title(t_s, fontweight="bold", color="#0F172A", pad=4.0)
            if ci == 0:
                ax.set_ylabel(rlbl, labelpad=4.0)
            if col_m != "GT":
                v = row_vals[col_m]
                is_best = v >= row_max - 1e-9
                ax.text(0.04, 0.04, f"{v:.3f}", transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=8.0, fontweight="bold" if is_best else "normal",
                        color="#0F172A" if is_best else "#334155",
                        bbox=dict(boxstyle="round,pad=0.10", facecolor="white",
                                  edgecolor="#CBD5E1", alpha=0.92, lw=0.5))

    fig.savefig(OUT / "FigS2_three_regime_holdout.pdf")
    fig.savefig(OUT / "FigS2_three_regime_holdout.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
