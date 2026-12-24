"""Fig1: Dual-Axis C (Cell Manifold) vs H (Gene Program) Pareto Frontier on Real Single-Cell Benchmarks."""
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
    "legend.fontsize": 8.5,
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

MODEL_ORDER = ["scManifold-NMF", "NMF-CD", "GNMF", "scPNMF", "cNMF", "scHPF", "PCA"]
STYLE = {
    "scManifold-NMF": ("#0B3C5D", "o", 7.0),
    "NMF-CD":         ("#D95F02", "s", 5.5),
    "GNMF":           ("#1B9E77", "^", 6.0),
    "scPNMF":         ("#7570B3", "D", 5.5),
    "cNMF":           ("#E7298A", "v", 6.0),
    "scHPF":          ("#A6761D", "P", 6.0),
    "PCA":            ("#555555", "*", 7.5),
}
TRAJ_SETS = {"paul15", "pancreas", "bonemarrow"}


def _load_real_seed_means(datasets_filter: set[str] | None = None) -> dict[str, dict[str, tuple[float, float]]]:
    """Compute per-seed dataset macro means, then mean and sample SD across the 3 seeds (42, 43, 44)."""
    by_ms: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with (RESULTS / "real_by_seed.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if datasets_filter is not None and row["dataset"] not in datasets_filter:
                continue
            key = (row["model"], row["seed"])
            by_ms[key]["knn_pres"].append(float(row["knn_pres"]))
            by_ms[key]["geodesic_r"].append(float(row["geodesic_r"]))
            by_ms[key]["ortho"].append(1.0 - float(row["offdiag_cos"]))
            by_ms[key]["ora_uniq"].append(float(row["ora_uniq"]))

    per_model: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (model, _seed), metrics in by_ms.items():
        for m, vals in metrics.items():
            per_model[model][m].append(float(np.mean(vals)))

    out: dict[str, dict[str, tuple[float, float]]] = {}
    for model, metrics in per_model.items():
        out[model] = {}
        for m, vals in metrics.items():
            arr = np.asarray(vals, dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            out[model][m] = (float(np.mean(arr)), sd)
    return out


def main() -> None:
    traj = _load_real_seed_means(TRAJ_SETS)
    all5 = _load_real_seed_means(None)

    fig, axes = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.44))

    # Panel 1: 3 Continuous Developmental Trajectories (Orthogonality vs Global Geodesic)
    ax = axes[0]
    for m in MODEL_ORDER:
        c, mk, ms = STYLE[m]
        xm, xs = traj[m]["ortho"]
        ym, ys = traj[m]["geodesic_r"]
        lbl = f"{m} (Ref)" if m == "PCA" else m
        z = 5 if m == "scManifold-NMF" else 3
        ax.errorbar(
            xm, ym, xerr=xs, yerr=ys, fmt=mk, color=c, markersize=ms,
            elinewidth=0.75, capsize=2.0, markeredgecolor="white", markeredgewidth=0.4,
            label=lbl, zorder=z,
        )
    ax.set_xlabel(r"Program Orthogonality ($1 - \overline{|\cos|}$)")
    ax.set_ylabel(r"Global Geodesic Correlation ($r_{\mathrm{geo}}$)")
    ax.set_title("Developmental Trajectories (3-Dataset Mean)")
    ax.text(-0.12, 1.07, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(0.46, 1.01)
    ax.set_ylim(0.69, 0.845)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 2: All 5 Core Real Benchmarks (Local kNN Preservation vs Pathway Richness)
    ax = axes[1]
    for m in MODEL_ORDER:
        c, mk, ms = STYLE[m]
        xm, xs = all5[m]["knn_pres"]
        ym, ys = all5[m]["ora_uniq"]
        lbl = f"{m} (Ref)" if m == "PCA" else m
        z = 5 if m == "scManifold-NMF" else 3
        ax.errorbar(
            xm, ym, xerr=xs, yerr=ys, fmt=mk, color=c, markersize=ms,
            elinewidth=0.75, capsize=2.0, markeredgecolor="white", markeredgewidth=0.4,
            label=lbl, zorder=z,
        )
    ax.set_xlabel(r"Local $k$NN Preservation")
    ax.set_ylabel("Unique Enriched Pathways")
    ax.set_title("All 5 Real Benchmarks (5-Dataset Mean)")
    ax.text(-0.12, 1.07, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(0.24, 0.60)
    ax.set_ylim(195.0, 315.0)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4,
        bbox_to_anchor=(0.5, 0.01), columnspacing=1.1, handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.86, bottom=0.28, wspace=0.30)
    fig.savefig(OUT / "Fig1_pareto_dual_axis.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
