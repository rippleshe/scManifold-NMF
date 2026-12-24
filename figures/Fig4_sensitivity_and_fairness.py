"""Fig4: Hyperparameter Sensitivity, Unsupervised Rank K Guide, K+1 Fairness & Dual-Protocol Fairness Audit."""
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

DEFAULTS = {"lambda_man": 1.0, "ortho_beta": 0.25, "lambda_b": 1.0}


def main() -> None:
    # 1. Load 3-hyperparameter sensitivity (3-trajectory mean)
    hp_buckets: dict[tuple[str, float], list[float]] = defaultdict(list)
    with (RESULTS / "hyperparam_sensitivity.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row["param"]
            mult = round(float(row["value"]) / DEFAULTS[p], 4)
            hp_buckets[(p, mult)].append(float(row["ora_uniq"]))

    # 2. Load unsupervised rank K stability guide
    k_data: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    with (RESULTS / "rank_selection_K_guide.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k_data[row["dataset"]][0].append(int(row["K"]))
            k_data[row["dataset"]][1].append(float(row["j50_stability"]))

    # 3. Load K+1 extra-rank fairness audit on sim_realspan_hk
    k1_rows: list[tuple[str, float, float]] = []
    with (RESULTS / "fairness_kplus1_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "sim_realspan_hk":
                k1_rows.append((row["model"], float(row["cos_mean"]), float(row["geodesic_r"])))

    # 4. Load dual-protocol coordinate fairness audit (bonemarrow geodesic_r)
    dual: dict[tuple[str, str], float] = {}
    with (RESULTS / "fairness_dual_protocol_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "bonemarrow":
                dual[(row["model"], row["protocol"])] = float(row["geodesic_r"])

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, COL_2 * 0.74))

    # Panel 1: 3-Hyperparameter 1-Factor Sensitivity (ora_uniq over 0.25x..4x multiplier)
    ax = axes[0, 0]
    mults = [0.25, 0.5, 1.0, 2.0, 4.0]
    x_idx = np.arange(len(mults))
    param_specs = [
        ("lambda_man", r"$\lambda_{\mathrm{man}}$", "#0B3C5D", "o"),
        ("ortho_beta", r"$\beta$", "#1B9E77", "^"),
        ("lambda_b", r"$\lambda_b$", "#D95F02", "s"),
    ]
    for p, lbl, clr, mk in param_specs:
        ys = [float(np.mean(hp_buckets[(p, m)])) for m in mults]
        ax.plot(x_idx, ys, marker=mk, markersize=4.5, linewidth=1.0, color=clr, label=lbl)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["0.25×", "0.5×", "1×", "2×", "4×"])
    ax.set_xlabel("Multiplier Relative to Default")
    ax.set_ylabel("Mean Enriched Pathways (ora_uniq)")
    ax.set_title("3-Hyperparameter Sensitivity (3-Traj Mean)")
    ax.set_ylim(242, 336)
    ax.legend(loc="upper center", ncol=3, columnspacing=0.9, handletextpad=0.3)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 2: Unsupervised Rank K Selection Guide (cross-seed j50 stability)
    ax = axes[0, 1]
    for ds, lbl, clr, mk in (
        ("paul15", "Paul15", "#0B3C5D", "o"),
        ("pancreas", "Pancreas", "#7570B3", "D"),
        ("bonemarrow", "BoneMarrow", "#1B9E77", "^"),
    ):
        ks, j50s = k_data[ds]
        ax.plot(ks, j50s, marker=mk, markersize=4.5, linewidth=1.0, color=clr, label=lbl)
    ax.axhline(0.90, color="#666666", linestyle="--", linewidth=0.75, label="j50 = 0.90")
    ax.set_xticks([6, 8, 10, 12, 16, 20, 24])
    ax.set_xlabel("Factor Rank (K)")
    ax.set_ylabel("Cross-Seed Stability (j50)")
    ax.set_title("Unsupervised Rank Selection Guide")
    ax.set_ylim(0.46, 1.05)
    ax.legend(loc="lower left", ncol=2, columnspacing=0.8, handletextpad=0.3)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 3: K+1 Extra-Rank Fairness on sim_realspan_hk (bars from 0)
    ax = axes[1, 0]
    short_k1 = ["Ours\n(K)", "cNMF\n(K+1)", "scHPF\n(K+1)", "scPNMF\n(K+1)", "GNMF\n(K+1)", "NMF-CD\n(K+1)"]
    xk = np.arange(len(k1_rows), dtype=np.float64)
    w = 0.36
    ax.bar(xk - w / 2, [r[1] for r in k1_rows], width=w, color="#0B3C5D", edgecolor="#222222", linewidth=0.5, label="cos_mean")
    ax.bar(xk + w / 2, [r[2] for r in k1_rows], width=w, color="#66C2A5", edgecolor="#222222", linewidth=0.5, label="geodesic_r")
    ax.set_xticks(xk)
    ax.set_xticklabels(short_k1, fontsize=8.0)
    ax.set_xlabel("Method and Rank Budget")
    ax.set_ylabel("Score")
    ax.set_title("K+1 Extra-Rank Fairness (HK-Sim)")
    ax.set_ylim(0.0, 1.18)
    ax.legend(loc="upper center", ncol=2, columnspacing=1.0, handletextpad=0.35)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel 4: Dual-Protocol Coordinate Fairness Audit on BoneMarrow (bars from 0)
    ax = axes[1, 1]
    dual_models = ["scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "PCA"]
    dual_short = ["Ours", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "PCA"]
    xd = np.arange(len(dual_models), dtype=np.float64)
    w = 0.36
    sph = [dual[(m, "Spherical_L2")] for m in dual_models]
    nat = [dual[(m, "Native_Raw")] for m in dual_models]
    ax.bar(xd - w / 2, sph, width=w, color="#2B6CB0", edgecolor="#222222", linewidth=0.5, label="Spherical L2")
    ax.bar(xd + w / 2, nat, width=w, color="#E69F00", edgecolor="#222222", linewidth=0.5, label="Native Raw")
    ax.set_xticks(xd)
    ax.set_xticklabels(dual_short, rotation=22, ha="right", fontsize=8.0)
    ax.set_xlabel("Method")
    ax.set_ylabel("Geodesic Correlation (geodesic_r)")
    ax.set_title("Dual-Protocol Fairness (BoneMarrow)")
    ax.set_ylim(0.0, 1.14)
    ax.legend(loc="upper center", ncol=2, columnspacing=1.0, handletextpad=0.35)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.13, wspace=0.26, hspace=0.48)
    fig.savefig(OUT / "Fig4_sensitivity_and_fairness.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
