"""Adapted from scCavNMF, Fig1_synthetic_manifolds under the source project license."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES_DIR = OUT.parents[1] / "results" / "study"
CACHE_NPZ = RES_DIR / "viz_cache" / "fig1_synth_mds_cache.npz"
METRICS_CSV = RES_DIR / "sim4_clean_and_noise_5s.csv"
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


def _style_2d(ax: plt.Axes, pts: np.ndarray, highlight: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    px = 0.09 * max(float(np.ptp(pts[:, 0])), 1e-4)
    py = 0.15 * max(float(np.ptp(pts[:, 1])), 1e-4)
    ax.set_xlim(float(pts[:, 0].min()) - px, float(pts[:, 0].max()) + px)
    ax.set_ylim(float(pts[:, 1].min()) - py * 1.65, float(pts[:, 1].max()) + py)
    for sp in ax.spines.values():
        sp.set_edgecolor("#0F172A" if highlight else "#94A3B8")
        sp.set_linewidth(1.15 if highlight else 0.65)


def _get_colors(data, ds_name: str, branch_pal: dict[str, str]):
    t_te = data[f"{ds_name}__t_te"].astype(np.float32)
    if ds_name == "sim_swiss_roll":
        return plt.cm.viridis(t_te)
    if ds_name == "sim_cycle_exit":
        is_arm = data[f"{ds_name}__is_arm_te"].astype(bool)
        th = data[f"{ds_name}__th_te"].astype(np.float32)
        s_arm = data[f"{ds_name}__s_arm_te"].astype(np.float32)
        cols = np.zeros((len(is_arm), 4), dtype=np.float32)
        cols[~is_arm] = plt.cm.twilight_shifted(np.clip(th[~is_arm] / (2.0 * np.pi), 0.0, 1.0))
        cols[is_arm] = plt.cm.autumn(1.0 - np.clip(s_arm[is_arm] / 1.8, 0.0, 1.0))
        return cols
    br = data[f"{ds_name}__branch_te"].astype(str)
    return [branch_pal.get(b, "#334155") for b in br]


def main() -> None:
    data = np.load(CACHE_NPZ, allow_pickle=True)
    df = pd.read_csv(METRICS_CSV)
    clean_5s = df[df["noise"] == "L0_Clean"].groupby(["dataset", "model"])["demap"].mean()

    datasets = ("sim_trifurcation", "sim_hier_tree", "sim_cycle_exit", "sim_swiss_roll")
    cols = ("GT", "scManifold-NMF", "scCavNMF", "scPNMF", "GNMF", "NMF-CD")
    row_labels = {
        "sim_trifurcation": "Trifurcation\n" + r"(1$\to$3 Tree)",
        "sim_hier_tree": "Hierarchical\n" + r"Tree (1$\to$2$\to$4)",
        "sim_cycle_exit": "Cell Cycle\n+ Exit Arm",
        "sim_swiss_roll": "Swiss Roll",
    }
    branch_pal = {
        "Stem": "#1D3557", "Branch_A": "#2A9D8F", "Branch_B": "#E76F51", "Branch_C": "#C0392B",
        "Mid_1": "#2A9D8F", "Mid_2": "#E76F51",
        "Leaf_1A": "#10B981", "Leaf_1B": "#0284C7", "Leaf_2A": "#F59E0B", "Leaf_2B": "#DC2626",
    }

    fig = plt.figure(figsize=(COL_2, 10.9 / 2.54), dpi=300, facecolor="white")
    gs = GridSpec(
        4, 6, figure=fig,
        left=0.105, right=0.990, top=0.910, bottom=0.020,
        wspace=0.10, hspace=0.14,
    )

    for ri, ds_name in enumerate(datasets):
        colors = _get_colors(data, ds_name, branch_pal)

        for ci, col_m in enumerate(cols):
            is_ours = col_m == "scManifold-NMF"
            is_3d_gt = (ds_name == "sim_swiss_roll" and col_m == "GT")

            if is_3d_gt:
                ax = fig.add_subplot(gs[ri, ci], projection="3d")
                p3 = data[f"{ds_name}__p3d_te"]
                ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2], c=colors, s=3.6, alpha=0.88, depthshade=True, linewidths=0)
                ax.view_init(elev=16, azim=-72)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
                for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                    pane.fill = False
                    pane.set_edgecolor("#94A3B8")
                    pane.set_linewidth(0.75)
                ax.grid(False)
                ax.text2D(
                    -0.31, 0.50, row_labels[ds_name],
                    transform=ax.transAxes, fontsize=8.1, fontweight="bold",
                    rotation=90, va="center", ha="center", color="#0F172A",
                )
                ax.text2D(
                    0.02, 0.01, "3D Input",
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.0, color="#334155",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#CBD5E1", alpha=0.90, lw=0.45),
                )
                continue

            ax = fig.add_subplot(gs[ri, ci])
            xy = data[f"{ds_name}__g_te"] if col_m == "GT" else data[f"{ds_name}__L0_Clean__{col_m}__mds2d"]
            ax.scatter(xy[:, 0], xy[:, 1], s=3.6, c=colors, alpha=0.88, linewidths=0)
            _style_2d(ax, xy, highlight=is_ours)

            if col_m != "GT":
                v = float(clean_5s.loc[(ds_name, col_m)])
                ax.text(
                    0.04, 0.04, f"{v:.3f}",
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.0, fontweight="bold" if is_ours else "normal",
                    color="#0F172A" if is_ours else "#334155",
                    bbox=dict(
                        boxstyle="round,pad=0.11", facecolor="white",
                        edgecolor="#64748B" if is_ours else "#CBD5E1", alpha=0.92, lw=0.5,
                    ),
                )

            if ri == 0:
                t_str = "Ground\nTruth" if col_m == "GT" else ("SCM" if is_ours else col_m)
                ax.set_title(t_str, fontweight="bold", color="#0F172A", pad=4.5)
            if ci == 0:
                ax.set_ylabel(row_labels[ds_name], labelpad=4.0)

    fig.savefig(OUT / "Fig1_synthetic_manifolds.pdf")
    fig.savefig(OUT / "Fig1_synthetic_manifolds.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
