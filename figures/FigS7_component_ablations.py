"""Supp Fig S7: Controlled single-component ablation matrix across six benchmarks."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.85,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    df = pd.read_csv(here.parent / "results" / "ablation_summary.csv")

    ds_list = [
        ("sim_bifurcation", "Sim-Bif"),
        ("sim_cycle", "Sim-Cyc"),
        ("paul15", "Paul15"),
        ("pancreas", "Pancreas"),
        ("bonemarrow", "BoneMarrow"),
        ("baron2016", "Baron2016"),
    ]
    mods = ["Graph-KKT-MU", "KKT-1step", "NoKKT-Graph", "NoGraph-KKT", "Tied-Graph-KKT", "LogAB-Graph-KKT", "RandInit-Graph-KKT"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 3.10))
    for ax, metric, title in [(ax1, "knn_pres", r"(a) $\Delta\ \mathrm{kNN\_Pres}$ vs Full"), (ax2, "geodesic_r", r"(b) $\Delta\ \mathrm{Geodesic}\ r$ vs Full")]:
        mat = np.zeros((len(mods), len(ds_list)), dtype=np.float32)
        for j, (ds, _) in enumerate(ds_list):
            sub = df[df["dataset"] == ds].set_index("model")
            base_val = float(sub.loc["Graph-KKT-MU", metric])
            for i, m in enumerate(mods):
                mat[i, j] = float(sub.loc[m, metric]) - base_val
        vlim = max(0.06, float(np.abs(mat).max()))
        im = ax.imshow(mat, cmap="RdBu", vmin=-vlim, vmax=vlim, aspect="auto")
        ax.set_xticks(np.arange(len(ds_list)))
        ax.set_xticklabels([d[1] for d in ds_list], rotation=28, ha="right")
        ax.set_yticks(np.arange(len(mods)))
        ax.set_yticklabels(mods if ax is ax1 else ["" for _ in mods])
        ax.set_title(title, pad=6)
        for i in range(len(mods)):
            for j in range(len(ds_list)):
                val = mat[i, j]
                txt = "0" if i == 0 else f"{val:+.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.2, color="#FFFFFF" if abs(val) > 0.55 * vlim else "#0F172A")
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.ax.tick_params(labelsize=8.0, direction="in")

    fig.subplots_adjust(left=0.18, right=0.925, top=0.88, bottom=0.22, wspace=0.34)
    out_pdf = here / "FigS7_component_ablations.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
