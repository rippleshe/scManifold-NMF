"""FigS1 (Supplementary): Hyperparameter Sensitivity, Unsupervised Rank K Guide, K+1 Fairness & 4-Dataset Dual-Protocol Audit."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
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

DEFAULTS = {"lambda_geo": 0.15, "ortho_beta": 0.05}


def main() -> None:
    # 1. Load regularization-weight sensitivity (3-trajectory mean: geodesic_r & knn_pres)
    hp_geo: dict[tuple[str, float], list[float]] = defaultdict(list)
    hp_knn: dict[tuple[str, float], list[float]] = defaultdict(list)
    with (RESULTS / "hyperparam_sensitivity.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row["param"]
            if p not in DEFAULTS:
                continue
            mult = round(float(row["value"]) / DEFAULTS[p], 4)
            hp_geo[(p, mult)].append(float(row["geodesic_r"]))
            hp_knn[(p, mult)].append(float(row["knn_pres"]))

    # 2. Load 5-seed unsupervised rank K guide (all 4 datasets: j50_5seed + val_mse_mean)
    k_data: dict[str, tuple[list[int], list[float], list[float]]] = defaultdict(lambda: ([], [], []))
    with (RESULTS / "e7_rank_k_5seed_guide.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k_data[row["dataset"]][0].append(int(row["K"]))
            k_data[row["dataset"]][1].append(float(row["j50_5seed"]))
            k_data[row["dataset"]][2].append(float(row["val_mse_mean"]))

    # 3. Load K+1 extra-rank fairness audit on sim_realspan_hk (mean ± SD across 3 seeds)
    k1_order = [
        "scManifold-NMF (K)", "cNMF (K+1)", "scHPF (K+1)",
        "scPNMF (K+1)", "GNMF (K+1)", "NMF-CD (K+1)",
    ]
    k1_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with (RESULTS / "fairness_kplus1_by_seed.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "sim_realspan_hk":
                k1_buckets[row["model"]]["cos_mean"].append(float(row["cos_mean"]))
                k1_buckets[row["model"]]["geodesic_r"].append(float(row["geodesic_r"]))

    # 4. Load dual-protocol coordinate fairness audit averaged across ALL 4 datasets
    dual_buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    with (RESULTS / "fairness_dual_protocol_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            dual_buckets[(row["model"], row["protocol"])].append(float(row["geodesic_r"]))

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, COL_2 * 0.76))

    # Panel (a): Regularization-Weight Sensitivity on Geodesic & kNN (0x ablation to 4x plateau)
    ax = axes[0, 0]
    param_specs = [
        ("lambda_geo", r"$\lambda$ (vMF-KL, def. 0.15)", "#0B3C5D", "o"),
        ("ortho_beta", r"$\beta$ (Soft-Ortho., def. 0.05)", "#1B9E77", "^"),
    ]
    for p, lbl, clr, mk in param_specs:
        mults = sorted({m for (pp, m) in hp_geo if pp == p})
        yg = [float(np.mean(hp_geo[(p, m)])) for m in mults]
        yk = [float(np.mean(hp_knn[(p, m)])) for m in mults]
        ax.plot(mults, yg, marker=mk, markersize=4.5, linewidth=1.1, color=clr, label=lbl)
        ax.plot(mults, yk, marker=mk, markersize=4.0, linewidth=0.95, linestyle="--", color=clr)
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=0.85)
    ax.text(2.25, 0.875, r"Solid: $r_{\mathrm{geo}}$   |   Dashed: $k$NN", fontsize=8.0, color="#333333", ha="center")
    ax.set_xticks([0.0, 0.5, 1.0, 2.0, 3.0, 4.0])
    ax.set_xticklabels(["0×", "0.5×", "1×", "2×", "3×", "4×"])
    ax.set_xlim(-0.15, 4.20)
    ax.set_xlabel("Multiplier Relative to Default")
    ax.set_ylabel("3-Trajectory Mean Score")
    ax.set_title(r"Regularization Weight Sensitivity ($\lambda$, $\beta$)")
    ax.text(-0.14, 1.06, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.42, 0.94)
    ax.legend(loc="center right", ncol=1, handletextpad=0.3, fontsize=7.6)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (b): 5-Seed Unsupervised Rank K Selection Guide (4 datasets: J_50 solid + val_mse dashed)
    ax = axes[0, 1]
    ax_r = ax.twinx()
    for ds, lbl, clr, mk in (
        ("paul15", "Paul15", "#0B3C5D", "o"),
        ("pancreas", "Pancreas", "#7570B3", "D"),
        ("bonemarrow", "BoneMarrow", "#1B9E77", "^"),
        ("kang2018_donor", "Kang2018", "#D95F02", "s"),
    ):
        ks, j50s, mses = k_data[ds]
        ax.plot(ks, j50s, marker=mk, markersize=4.3, linewidth=1.0, color=clr, label=lbl)
        ax_r.plot(ks, mses, marker=mk, markersize=3.0, linewidth=0.8, linestyle="--", alpha=0.65, color=clr)
    ax.axhline(0.85, color="#666666", linestyle=":", linewidth=0.8, label=r"$J_{50} = 0.85$")
    ax.set_xticks([6, 8, 10, 12, 16, 20])
    ax.set_xlabel(r"Factor Rank ($K$)")
    ax.set_ylabel(r"5-Seed $J_{50}$ (Solid)")
    ax_r.set_ylabel("Val. MSE (Dashed)", fontsize=8.5, fontweight="bold")
    ax_r.tick_params(labelsize=8.0, direction="in")
    ax.set_title("5-Seed Unsupervised Rank Selection Guide")
    ax.text(-0.14, 1.05, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.38, 1.05)
    ax_r.set_ylim(0.20, 0.90)
    h_b, l_b = ax.get_legend_handles_labels()
    leg_b = ax_r.legend(h_b, l_b, loc="lower left", ncol=3, columnspacing=0.45, handletextpad=0.25, fontsize=7.0, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    leg_b.set_zorder(10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (c): K+1 Extra-Rank Fairness on sim_realspan_hk (mean ± SD across 3 seeds)
    ax = axes[1, 0]
    short_k1 = ["Ours\n(K)", "cNMF\n(K+1)", "scHPF\n(K+1)", "scPNMF\n(K+1)", "GNMF\n(K+1)", "NMF-CD\n(K+1)"]
    xk = np.arange(len(k1_order), dtype=np.float64)
    w = 0.36
    cos_m = [float(np.mean(k1_buckets[m]["cos_mean"])) for m in k1_order]
    cos_s = [float(np.std(k1_buckets[m]["cos_mean"], ddof=1)) for m in k1_order]
    geo_m = [float(np.mean(k1_buckets[m]["geodesic_r"])) for m in k1_order]
    geo_s = [float(np.std(k1_buckets[m]["geodesic_r"], ddof=1)) for m in k1_order]
    ax.bar(xk - w / 2, cos_m, width=w, yerr=cos_s, capsize=1.8, error_kw={"elinewidth": 0.75},
           color="#0B3C5D", edgecolor="#222222", linewidth=0.5, label=r"Program $\overline{\cos}$")
    ax.bar(xk + w / 2, geo_m, width=w, yerr=geo_s, capsize=1.8, error_kw={"elinewidth": 0.75},
           color="#66C2A5", edgecolor="#222222", linewidth=0.5, label=r"Geodesic $r_{\mathrm{geo}}$")
    ax.set_xticks(xk)
    ax.set_xticklabels(short_k1, fontsize=8.0)
    ax.set_xlabel("Method and Rank Budget")
    ax.set_ylabel("Score")
    ax.set_title(r"$K+1$ Extra-Rank Fairness (HK-Sim)")
    ax.text(-0.14, 1.05, "(c)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.0, 1.24)
    ax.legend(loc="upper center", ncol=2, columnspacing=0.9, handlelength=1.1, handletextpad=0.3, fontsize=8.0)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (d): Dual-Protocol Coordinate Fairness Audit averaged across ALL 4 benchmark datasets
    ax = axes[1, 1]
    dual_models = ["scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA"]
    dual_short = ["Ours", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA"]
    xd = np.arange(len(dual_models), dtype=np.float64)
    w = 0.36
    sph = [float(np.mean(dual_buckets[(m, "Spherical_L2")])) for m in dual_models]
    nat = [float(np.mean(dual_buckets[(m, "Native_Raw")])) for m in dual_models]
    ax.bar(xd - w / 2, sph, width=w, color="#2B6CB0", edgecolor="#222222", linewidth=0.5, label=r"Spherical $L_2$")
    ax.bar(xd + w / 2, nat, width=w, color="#E69F00", edgecolor="#222222", linewidth=0.5, label="Native Raw")
    ax.set_xticks(xd)
    ax.set_xticklabels(dual_short, rotation=22, ha="right", fontsize=8.0)
    ax.set_xlabel("Method")
    ax.set_ylabel(r"4-Dataset Mean $r_{\mathrm{geo}}$")
    ax.set_title("Dual-Protocol Fairness (4-Dataset Mean)")
    ax.text(-0.14, 1.05, "(d)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="upper center", ncol=2, columnspacing=1.0, handletextpad=0.35)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    fig.subplots_adjust(left=0.09, right=0.92, top=0.92, bottom=0.13, wspace=0.32, hspace=0.50)
    fig.savefig(OUT / "FigS1_sensitivity_and_fairness.pdf")
    fig.savefig(OUT / "FigS1_sensitivity_and_fairness.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
