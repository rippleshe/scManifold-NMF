"""Consolidated curved-manifold unfolding and missing-stage gap generalization."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES_DIR = OUT.parents[1] / "results" / "study"
SYN_MDS_CACHE = RES_DIR / "viz_cache" / "fig1_synth_mds_cache.npz"
SYN_GAP_CACHE = RES_DIR / "viz_cache" / "fig2_sandwich_gap_cache.npz"
SIM_CSV = RES_DIR / "sim4_clean_and_noise_5s.csv"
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


def _style_2d(ax: plt.Axes, pts: np.ndarray) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    px = 0.09 * max(float(np.ptp(pts[:, 0])), 1e-4)
    py = 0.15 * max(float(np.ptp(pts[:, 1])), 1e-4)
    ax.set_xlim(float(pts[:, 0].min()) - px, float(pts[:, 0].max()) + px)
    ax.set_ylim(float(pts[:, 1].min()) - py * 1.65, float(pts[:, 1].max()) + py)
    for sp in ax.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.75)


def _badge(ax: plt.Axes, text: str, is_best: bool) -> None:
    ax.text(
        0.04, 0.04, text,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=8.0, fontweight="bold" if is_best else "normal",
        color="#0F172A" if is_best else "#334155",
        bbox=dict(
            boxstyle="round,pad=0.10", facecolor="white",
            edgecolor="#CBD5E1", alpha=0.92, lw=0.5,
        ),
    )


def _colors_unfold(data, ds_name: str):
    t_te = data[f"{ds_name}__t_te"].astype(np.float32)
    if ds_name == "sim_swiss_roll":
        return plt.cm.viridis(t_te)
    is_arm = data[f"{ds_name}__is_arm_te"].astype(bool)
    th = data[f"{ds_name}__th_te"].astype(np.float32)
    s_arm = data[f"{ds_name}__s_arm_te"].astype(np.float32)
    cols = np.zeros((len(is_arm), 4), dtype=np.float32)
    cols[~is_arm] = plt.cm.twilight_shifted(np.clip(th[~is_arm] / (2.0 * np.pi), 0.0, 1.0))
    cols[is_arm] = plt.cm.autumn(1.0 - np.clip(s_arm[is_arm] / 1.8, 0.0, 1.0))
    return cols


def _draw_gap(ax: plt.Axes, xy: np.ndarray, role: np.ndarray) -> None:
    for rcode, col, sz, al, zo in [
        (0, "#CBD5E1", 2.0, 0.55, 1),
        (1, "#2563EB", 2.9, 0.80, 2),
        (2, "#F59E0B", 2.9, 0.80, 2),
        (3, "#DC2626", 4.0, 0.94, 4),
    ]:
        m = role == rcode
        if np.any(m):
            ax.scatter(xy[m, 0], xy[m, 1], s=sz, c=col, alpha=al, linewidths=0, zorder=zo)
    _style_2d(ax, xy)


def main() -> None:
    mds_data = np.load(SYN_MDS_CACHE, allow_pickle=True)
    gap_data = np.load(SYN_GAP_CACHE, allow_pickle=True)
    sim_df = pd.read_csv(SIM_CSV)
    hold_df = pd.read_csv(HOLD_CSV)

    clean_5s = sim_df[sim_df["noise"] == "L0_Clean"].groupby(["dataset", "model"])["demap"].mean()
    hold_5s = hold_df.groupby(["dataset", "regime", "model"])["gap_train_demap"].mean()

    vis_methods = ("scResNMF", "scPNMF", "GNMF", "cNMF", "NMF-CD")
    cols = ("GT",) + vis_methods

    fig = plt.figure(figsize=(COL_2, 10.6 / 2.54), dpi=300, facecolor="white")
    # Two vertical GridSpecs cleanly separated so (a) Unfolding and (b) Missing-Stage Bridges read distinctly
    gs_top = GridSpec(2, 6, figure=fig, left=0.112, right=0.990, top=0.905, bottom=0.598, wspace=0.09, hspace=0.13)
    gs_bot = GridSpec(3, 6, figure=fig, left=0.112, right=0.990, top=0.474, bottom=0.018, wspace=0.09, hspace=0.13)

    fig.text(0.012, 0.968, "(a) Curved-Manifold Unfolding (Clean Unseen Test Cells)", ha="left", va="top", fontsize=8.4, fontweight="bold", color="#0F172A")
    fig.text(0.012, 0.568, "(b) Missing-Stage Interpolation & Disconnection Boundary", ha="left", va="top", fontsize=8.4, fontweight="bold", color="#0F172A")

    # Legend for (b) placed neatly right above the bottom grid with clean padding
    leg_h = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#2563EB", markeredgecolor="none", markersize=5.0, label="Before Gap (Train)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#DC2626", markeredgecolor="none", markersize=5.4, label="Held-Out Gap (Unseen)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#F59E0B", markeredgecolor="none", markersize=5.0, label="After Gap (Train)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#CBD5E1", markeredgecolor="none", markersize=4.8, label="Other Branch"),
    ]
    fig.legend(
        handles=leg_h, loc="upper center", bbox_to_anchor=(0.56, 0.536),
        ncol=4, handletextpad=0.20, columnspacing=0.80, fontsize=8.0,
    )

    # Top block (a): 2 curved topologies
    top_specs = [
        ("sim_cycle_exit", "Cell Cycle\n+ Exit Arm"),
        ("sim_swiss_roll", "3D Swiss\nRoll"),
    ]
    for ri, (ds_name, rlbl) in enumerate(top_specs):
        colors = _colors_unfold(mds_data, ds_name)
        row_vals = {m: float(clean_5s.loc[(ds_name, m)]) for m in vis_methods}
        row_max = max(row_vals.values())

        for ci, col_m in enumerate(cols):
            if ds_name == "sim_swiss_roll" and col_m == "GT":
                ax = fig.add_subplot(gs_top[ri, ci], projection="3d")
                p3 = mds_data[f"{ds_name}__p3d_te"]
                ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2], c=colors, s=3.0, alpha=0.88, depthshade=True, linewidths=0)
                ax.view_init(elev=16, azim=-72)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
                for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                    pane.fill = False
                    pane.set_edgecolor("#94A3B8")
                    pane.set_linewidth(0.75)
                ax.grid(False)
                ax.text2D(
                    -0.34, 0.50, rlbl, transform=ax.transAxes,
                    fontsize=8.0, fontweight="bold", rotation=90, va="center", ha="center", color="#0F172A",
                )
                ax.text2D(
                    0.02, 0.02, "3D Input", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.0, color="#334155",
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="#CBD5E1", alpha=0.90, lw=0.45),
                )
                continue

            ax = fig.add_subplot(gs_top[ri, ci])
            xy = mds_data[f"{ds_name}__g_te"] if col_m == "GT" else mds_data[f"{ds_name}__L0_Clean__{col_m}__mds2d"]
            ax.scatter(xy[:, 0], xy[:, 1], s=3.0, c=colors, alpha=0.88, linewidths=0)
            _style_2d(ax, xy)
            if col_m != "GT":
                v = row_vals[col_m]
                _badge(ax, f"{v:.3f}", v >= row_max - 1e-9)
            if ri == 0:
                t_s = "Ground Truth" if col_m == "GT" else col_m
                ax.set_title(t_s, fontweight="bold", color="#0F172A", pad=4.0)
            if ci == 0:
                ax.set_ylabel(rlbl, labelpad=4.0)

    # Bottom block (b): 3 interior missing-stage holdouts (connected vs severed boundary)
    bot_specs = [
        ("sim_cycle_exit", "gap_mid", "Cell Cycle\n(Exit Bridge)"),
        ("sim_swiss_roll", "gap_mid", "Swiss Roll\n(Mid Slice)"),
        ("sim_hier_tree", "gap_mid", "Hier. Tree\n(Mid Bridge)"),
    ]
    for ri, (ds_name, reg_key, rlbl) in enumerate(bot_specs):
        role = gap_data[f"{ds_name}__{reg_key}__role"]
        row_vals = {m: float(hold_5s.loc[(ds_name, reg_key, m)]) for m in vis_methods}
        row_max = max(row_vals.values())

        for ci, col_m in enumerate(cols):
            ax = fig.add_subplot(gs_bot[ri, ci])
            xy = gap_data[f"{ds_name}__{reg_key}__gt"] if col_m == "GT" else gap_data[f"{ds_name}__{reg_key}__{col_m}__mds2d"]
            _draw_gap(ax, xy, role)
            if col_m != "GT":
                v = row_vals[col_m]
                _badge(ax, f"{v:.3f}", v >= row_max - 1e-9)
            if ci == 0:
                ax.set_ylabel(rlbl, labelpad=4.0)

    fig.savefig(OUT / "Fig2_manifold_and_gap.pdf")
    fig.savefig(OUT / "Fig2_manifold_and_gap.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
