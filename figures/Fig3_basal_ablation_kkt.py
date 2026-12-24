"""Fig3: Unsupervised Basal Background Isolation, 4-Row Structural Ablation & Prox-KKT Depth Convergence."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent / "results"
COL_2 = 17.8 / 2.54  # 178 mm Bioinformatics double-column width

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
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

EXOCRINE_AMBIENT = {"Ctrb1", "Clps", "Pnliprp1"}
ABL_VARIANTS = ["scManifold-NMF (Full)", "w/o Prox-KKT", "w/o Manifold", "w/o Ortho", "w/o Basal"]
ABL_SHORT = ["Full", "-KKT", "-Man", "-Orth", "-Basal"]


def main() -> None:
    # 1. Load pancreas top-12 basal offset genes
    genes, b_weights, is_exo = [], [], []
    with (RESULTS / "case_studies" / "pancreas_basal_top20.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["rank"]) <= 12:
                g = row["gene"]
                genes.append(g)
                b_weights.append(float(row["b_weight"]))
                is_exo.append(g in EXOCRINE_AMBIENT)

    # 2. Load 4-row ablation (mean ± SD across 3 seeds) on paul15 (kNN, Geo), pancreas (Crosstalk), and HK-Sim (cos)
    abl_vals: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with (RESULTS / "ablation_by_seed.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["variant"])
            for col in ("knn_pres", "geodesic_r", "offdiag_cos", "cos_mean"):
                v = row.get(col, "")
                if v != "" and v.lower() != "nan":
                    abl_vals[key][col].append(float(v))

    # 3. Load T-depth test_mse sensitivity
    t_data: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    with (RESULTS / "kkt_depth_T_sensitivity.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            t_data[ds][0].append(int(row["T_kkt"]))
            t_data[ds][1].append(float(row["test_mse"]))

    fig, axes = plt.subplots(
        1, 3, figsize=(COL_2, COL_2 * 0.46),
        gridspec_kw={"width_ratios": [0.95, 1.32, 0.98]},
    )

    # Panel (a): Top-12 Basal Offset Genes on Pancreas E15.5 (horizontal bars from 0, sorted descending)
    ax = axes[0]
    y_pos = np.arange(len(genes))
    bar_colors = ["#D95F02" if e else "#2B6CB0" for e in is_exo]
    ax.barh(y_pos, b_weights, height=0.70, color=bar_colors, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(genes)
    ax.set_ylim(14.8, -0.8)
    ax.set_xlabel(r"Basal Weight ($b_g$)")
    ax.set_ylabel("Gene Symbol")
    ax.set_title("Pancreas Basal Top-12")
    ax.text(-0.26, 1.05, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(0.0, 0.96)
    exo_patch = mpl.patches.Patch(facecolor="#D95F02", edgecolor="#222222", linewidth=0.5, label="Exocrine ambient")
    hk_patch = mpl.patches.Patch(facecolor="#2B6CB0", edgecolor="#222222", linewidth=0.5, label="Constitutive/Ribo")
    ax.legend(handles=[exo_patch, hk_patch], loc="lower right", handlelength=1.1, handletextpad=0.35)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (b): Structural Ablation covering all 4 modules (kNN, Geo, HK-Sim cos, Pancreas Crosstalk)
    ax = axes[1]
    xv = np.arange(len(ABL_VARIANTS), dtype=np.float64)
    w = 0.19
    metrics_cfg = [
        ("paul15", "knn_pres", r"Paul15 $k$NN ($\uparrow$)", "#0B3C5D", -1.5 * w),
        ("paul15", "geodesic_r", r"Paul15 Geo ($\uparrow$)", "#1B9E77", -0.5 * w),
        ("sim_realspan_hk", "cos_mean", r"HK-Sim $\overline{\cos}$ ($\uparrow$)", "#D95F02", 0.5 * w),
        ("pancreas", "offdiag_cos", r"Pan. Crosstalk ($\downarrow$)", "#E7298A", 1.5 * w),
    ]
    for ds, col, lbl, clr, off in metrics_cfg:
        ms = [float(np.mean(abl_vals[(ds, v)][col])) for v in ABL_VARIANTS]
        sds = [float(np.std(abl_vals[(ds, v)][col], ddof=1)) for v in ABL_VARIANTS]
        ax.bar(xv + off, ms, width=w, yerr=sds, capsize=1.3, error_kw={"elinewidth": 0.75},
               color=clr, edgecolor="#222222", linewidth=0.5, label=lbl)
    ax.set_xticks(xv)
    ax.set_xticklabels(ABL_SHORT)
    ax.set_xlabel("Model Variant")
    ax.set_ylabel("Metric Value")
    ax.set_title("4-Row Structural Ablation")
    ax.text(-0.14, 1.05, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.0, 1.34)
    ax.legend(loc="upper center", ncol=2, columnspacing=0.65, handlelength=0.95, handletextpad=0.25, fontsize=8.0)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (c): Prox-KKT Unrolling Depth T vs Test Reconstruction MSE (ordered axis -> line plot)
    ax = axes[2]
    ds_styles = [
        ("paul15", "Paul15", "#0B3C5D", "o"),
        ("bonemarrow", "BoneMarrow", "#1B9E77", "^"),
        ("sim_realspan_hk", "HK-Sim", "#D95F02", "s"),
        ("pancreas", "Pancreas", "#7570B3", "D"),
    ]
    for ds, lbl, clr, mk in ds_styles:
        ts, mses = t_data[ds]
        ax.plot(ts, mses, marker=mk, markersize=4.5, linewidth=1.0, color=clr, label=lbl)
    ax.set_xticks([0, 1, 2, 4, 6])
    ax.set_xlabel(r"Unrolling Depth ($T$ steps)")
    ax.set_ylabel("OOS Test MSE")
    ax.set_title("Prox-KKT Depth Convergence")
    ax.text(-0.18, 1.05, "(c)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.50, 1.12)
    ax.legend(loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.2, handletextpad=0.3)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    fig.subplots_adjust(left=0.11, right=0.985, top=0.88, bottom=0.19, wspace=0.30)
    fig.savefig(OUT / "Fig3_basal_ablation_kkt.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
