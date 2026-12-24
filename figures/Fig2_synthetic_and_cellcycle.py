"""Fig2: Synthetic Continuous Manifolds, PCA-Free Pancreas Cell-Cycle Validation & Kang2018 Cross-Donor Decoupling."""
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

NMF_ORDER = ["scManifold-NMF", "NMF-CD", "GNMF", "scPNMF", "cNMF", "scHPF"]
ALL_ORDER = NMF_ORDER + ["PCA"]
STYLE = {
    "scManifold-NMF": ("#0B3C5D", "o"),
    "NMF-CD":         ("#D95F02", "s"),
    "GNMF":           ("#1B9E77", "^"),
    "scPNMF":         ("#7570B3", "D"),
    "cNMF":           ("#E7298A", "v"),
    "scHPF":          ("#A6761D", "P"),
    "PCA":            ("#555555", "*"),
}
SIM_SETS = ["sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"]
SIM_LABELS = ["Bifurc.", "Cycle", "Traj-Corr", "RealSpan-HK"]


def _agg_by_seed(path: Path, key_cols: tuple[str, ...], val_cols: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, tuple[float, float]]]:
    buckets: dict[tuple[str, ...], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in key_cols)
            for vc in val_cols:
                v = row.get(vc, "")
                if v != "" and v.lower() != "nan":
                    buckets[key][vc].append(float(v))
    out: dict[tuple[str, ...], dict[str, tuple[float, float]]] = {}
    for k, md in buckets.items():
        out[k] = {}
        for vc, vals in md.items():
            arr = np.asarray(vals, dtype=np.float64)
            out[k][vc] = (float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)
    return out


def main() -> None:
    sim = _agg_by_seed(RESULTS / "sim_by_seed.csv", ("dataset", "model"), ("geodesic_r", "cos_mean"))
    cc = _agg_by_seed(RESULTS / "pancreas_cellcycle_by_seed.csv", ("model",), ("cycle_s_r2", "cycle_g2m_r2"))
    kang = _agg_by_seed(RESULTS / "real_by_seed.csv", ("dataset", "model"), ("ifn_auc", "ifn_ct_eta2"))

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, COL_2 * 0.74))
    x_sim = np.arange(len(SIM_SETS), dtype=np.float64)
    offsets = np.linspace(-0.30, 0.30, len(NMF_ORDER))

    # Panel 1: Synthetic Global Geodesic Correlation (mean ± SD, n=3 seeds)
    ax = axes[0, 0]
    for j, m in enumerate(NMF_ORDER):
        c, mk = STYLE[m]
        ys = [sim[(ds, m)]["geodesic_r"][0] for ds in SIM_SETS]
        es = [sim[(ds, m)]["geodesic_r"][1] for ds in SIM_SETS]
        ax.errorbar(
            x_sim + offsets[j], ys, yerr=es, fmt=mk, color=c,
            markersize=(5.5 if m == "scManifold-NMF" else 4.5),
            elinewidth=0.75, capsize=1.8, label=m,
        )
    ax.set_xticks(x_sim)
    ax.set_xticklabels(SIM_LABELS)
    ax.set_xlabel("NB Synthetic Benchmark")
    ax.set_ylabel(r"Geodesic Correlation ($r_{\mathrm{geo}}$)")
    ax.set_title("Synthetic Manifold Geodesic Fidelity")
    ax.text(-0.14, 1.05, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.38, 0.92)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 2: Synthetic Ground-Truth Dictionary Recovery cos_mean (mean ± SD, n=3 seeds)
    ax = axes[0, 1]
    for j, m in enumerate(NMF_ORDER):
        c, mk = STYLE[m]
        ys = [sim[(ds, m)]["cos_mean"][0] for ds in SIM_SETS]
        es = [sim[(ds, m)]["cos_mean"][1] for ds in SIM_SETS]
        ax.errorbar(
            x_sim + offsets[j], ys, yerr=es, fmt=mk, color=c,
            markersize=(5.5 if m == "scManifold-NMF" else 4.5),
            elinewidth=0.75, capsize=1.8, label=m,
        )
    ax.set_xticks(x_sim)
    ax.set_xticklabels(SIM_LABELS)
    ax.set_xlabel("NB Synthetic Benchmark")
    ax.set_ylabel(r"Program Cosine ($\overline{\cos}$)")
    ax.set_title("Synthetic Ground-Truth Program Recovery")
    ax.text(-0.14, 1.06, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.66, 1.02)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 3: PCA-Free Pancreas E15.5 Cell-Cycle OOS R^2 (bars from 0, mean ± SD, n=3 seeds)
    ax = axes[1, 0]
    xm = np.arange(len(ALL_ORDER), dtype=np.float64)
    w = 0.36
    s_m = [cc[(m,)]["cycle_s_r2"][0] for m in ALL_ORDER]
    s_e = [cc[(m,)]["cycle_s_r2"][1] for m in ALL_ORDER]
    g_m = [cc[(m,)]["cycle_g2m_r2"][0] for m in ALL_ORDER]
    g_e = [cc[(m,)]["cycle_g2m_r2"][1] for m in ALL_ORDER]
    ax.bar(xm - w / 2, s_m, width=w, yerr=s_e, capsize=1.8, error_kw={"elinewidth": 0.75},
           color="#1F78B4", edgecolor="#0B3C5D", linewidth=0.5, label="S-phase score")
    ax.bar(xm + w / 2, g_m, width=w, yerr=g_e, capsize=1.8, error_kw={"elinewidth": 0.75},
           color="#A6CEE3", edgecolor="#0B3C5D", linewidth=0.5, label="G2/M-phase score")
    ax.set_xticks(xm)
    ax.set_xticklabels(["Ours", "NMF-CD", "GNMF", "scPNMF", "cNMF", "scHPF", "PCA"], rotation=22, ha="right")
    ax.set_xlabel("Method")
    ax.set_ylabel(r"OOS 15-NN Prediction ($R^2$)")
    ax.set_title("Pancreas E15.5 Cell-Cycle (PCA-Free)")
    ax.text(-0.14, 1.05, "(c)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.0, 1.22)
    ax.legend(loc="upper center", ncol=2, columnspacing=0.9, handletextpad=0.35)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 4: Kang2018 Cross-Donor IFN-beta Decoupling (AUC vs Lineage Leakage eta^2)
    ax = axes[1, 1]
    for m in NMF_ORDER:
        c, mk = STYLE[m]
        xm_v, xs_v = kang[("kang2018_donor", m)]["ifn_auc"]
        ym_v, ys_v = kang[("kang2018_donor", m)]["ifn_ct_eta2"]
        ax.errorbar(
            xm_v, ym_v, xerr=xs_v, yerr=ys_v, fmt=mk, color=c,
            markersize=(6.5 if m == "scManifold-NMF" else 5.5),
            elinewidth=0.75, capsize=2.0, markeredgecolor="white", markeredgewidth=0.4,
            label=m, zorder=(5 if m == "scManifold-NMF" else 3),
        )
    ax.set_xlabel("Unseen-Donor IFN Detection (AUC)")
    ax.set_ylabel(r"Lineage Leakage Variance ($\eta^2$)")
    ax.set_title("Kang2018 Cross-Donor IFN Decoupling")
    ax.text(-0.14, 1.05, "(d)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(0.958, 1.004)
    ax.set_ylim(-0.02, 0.72)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=6,
        bbox_to_anchor=(0.5, 0.01), columnspacing=0.9, handletextpad=0.3,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.16, wspace=0.28, hspace=0.50)
    fig.savefig(OUT / "Fig2_synthetic_and_cellcycle.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
