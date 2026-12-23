"""Generate publication-ready Supplementary Figures (Fig S1-S3) from verified results_v5/ CSVs.

Outputs both 300 DPI PNG and vector PDF to figures/:
  - FigS1_v5_ablation_and_T_depth.{png,pdf}
  - FigS2_v5_rank_K_selection.{png,pdf}
  - FigS3_v5_dual_protocol_fairness_and_schpf.{png,pdf}
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_v5"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "scManifold-NMF-v5": "#1B4F72",
    "scHPF": "#C0392B",
    "cNMF": "#D35400",
    "scPNMF": "#2E86C1",
    "NMF-CD": "#7D3C98",
    "PCA": "#5D6D7E",
    "DiffusionMap": "#95A5A6",
}


def plot_fig_s1() -> None:
    """Fig S1: 5-row structural ablation (top) + Unrolled KKT depth T sensitivity (bottom)."""
    abl = pd.read_csv(RES_DIR / "ablation_v5_summary.csv")
    tsw = pd.read_csv(RES_DIR / "kkt_depth_T_sensitivity.csv")

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.42, wspace=0.28)

    variants = ["v5 (Full)", "w/o KKT", "w/o Manifold", "w/o Ortho", "w/o Basal", "w/o SPA"]
    var_colors = ["#1B4F72", "#C0392B", "#E67E22", "#8E44AD", "#16A085", "#7F8C8D"]
    real_ds = [("paul15", "Paul15 (Hematopoiesis)"), ("pancreas", "Pancreas (E15.5)"), ("bonemarrow", "BoneMarrow (Human)")]

    # Row 1: Ablation deltas on key metrics (knn_pres, geodesic_r, ora_uniq normalized, offdiag_cos)
    metrics_spec = [
        ("knn_pres", "Local kNN Preservation (↑)"),
        ("geodesic_r", "Geodesic Fidelity r (↑)"),
        ("offdiag_cos", "Program Crosstalk offdiag_cos (↓)"),
    ]
    x = np.arange(len(real_ds))
    w = 0.13

    for idx, (mcol, mtitle) in enumerate(metrics_spec):
        ax = fig.add_subplot(gs[0, idx])
        for vi, (vname, col) in enumerate(zip(variants, var_colors)):
            vals = []
            for dkey, _ in real_ds:
                sub = abl[(abl["dataset"] == dkey) & (abl["variant"] == vname)]
                vals.append(float(sub[mcol].iloc[0]) if len(sub) else np.nan)
            offset = (vi - (len(variants) - 1) / 2.0) * w
            bars = ax.bar(x + offset, vals, width=w * 0.92, label=vname, color=col, edgecolor="white", linewidth=0.5)
            if vname == "v5 (Full)":
                for b in bars:
                    b.set_edgecolor("#0B2545")
                    b.set_linewidth(1.1)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in real_ds], fontsize=8.5)
        ax.set_title(f"A{idx+1}. {mtitle}", loc="left")
        if mcol == "offdiag_cos":
            ax.set_ylim(0, 0.23)
        elif mcol == "geodesic_r":
            ax.set_ylim(0.55, 0.96)
        else:
            ax.set_ylim(0.30, 0.60)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if idx == 0:
            ax.legend(ncol=3, fontsize=7.8, loc="upper left", bbox_to_anchor=(0.0, 1.02))

    # Row 2: Unrolled KKT Depth T in {0, 1, 2, 4, 6}
    gs_bot = gs[1, :].subgridspec(1, 2, wspace=0.24)
    ax_mse = fig.add_subplot(gs_bot[0, 0])
    ax_knn = fig.add_subplot(gs_bot[0, 1])

    ds_styles = {
        "paul15": ("Paul15", "#1B4F72", "o"),
        "pancreas": ("Pancreas", "#C0392B", "s"),
        "bonemarrow": ("BoneMarrow", "#16A085", "^"),
        "sim_realspan_hk": ("NB Sim (22% HK)", "#8E44AD", "D"),
    }

    for dkey, (dlbl, col, mk) in ds_styles.items():
        sub = tsw[tsw["dataset"] == dkey].sort_values("T_kkt")
        t_vals = sub["T_kkt"].values
        ax_mse.plot(t_vals, sub["test_mse"].values, marker=mk, linewidth=2.0, markersize=6, color=col, label=dlbl)
        ax_knn.plot(t_vals, sub["knn_pres"].values, marker=mk, linewidth=2.0, markersize=6, color=col, label=dlbl)

    for ax, ttl, ylbl in [
        (ax_mse, "B1. Monotonic OOS Reconstruction Error vs. KKT Depth T (↓)", "Held-out Test MSE"),
        (ax_knn, "B2. Monotonic Local Manifold Preservation vs. KKT Depth T (↑)", "OOS kNN Preservation"),
    ]:
        ax.axvline(4, color="#2C3E50", linestyle="--", linewidth=1.2, alpha=0.75)
        ax.text(4.08, ax.get_ylim()[0] + 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "Default T=4\n(>95% gain)", fontsize=8.2, color="#2C3E50", fontweight="bold")
        ax.set_xticks([0, 1, 2, 4, 6])
        ax.set_xlabel("Unrolled Proximal-KKT Depth T")
        ax.set_ylabel(ylbl)
        ax.set_title(ttl, loc="left")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8.3, loc="best")

    fig.suptitle("Supplementary Figure S1 | Structural Component Ablation & Unrolled KKT Depth Sensitivity (v5)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "FigS1_v5_ablation_and_T_depth.png")
    fig.savefig(FIG_DIR / "FigS1_v5_ablation_and_T_depth.pdf")
    plt.close(fig)


def plot_fig_s2() -> None:
    """Fig S2: Unsupervised Rank K Selection Guide (cross-seed j50 cliff + val_mse elbow)."""
    rk = pd.read_csv(RES_DIR / "rank_selection_K_guide.csv")
    specs = [
        ("paul15", "A. Paul15 (Selected K = 12)", 12),
        ("pancreas", "B. Pancreas E15.5 (Selected K = 10)", 10),
        ("bonemarrow", "C. BoneMarrow (Selected K = 12)", 12),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharex=True)
    for ax, (dkey, title, k_sel) in zip(axes, specs):
        sub = rk[rk["dataset"] == dkey].sort_values("K")
        ks = sub["K"].values
        j50 = sub["j50_stability"].values
        mse = sub["val_mse"].values

        l1 = ax.plot(ks, j50, color="#1B4F72", marker="o", linewidth=2.2, markersize=6.5, label="Cross-seed J50 stability (↑)")
        ax.axhline(0.90, color="#C0392B", linestyle=":", linewidth=1.3, alpha=0.85, label="Stability threshold (0.90)")
        ax.axvspan(k_sel - 0.8, k_sel + 0.8, color="#27AE60", alpha=0.14)
        ax.axvline(k_sel, color="#27AE60", linestyle="--", linewidth=1.3)

        ax.set_ylim(0.40, 1.04)
        ax.set_xticks(ks)
        ax.set_xlabel("Factorization Rank K")
        ax.set_ylabel("Cross-Seed Program Stability (J50)", color="#1B4F72")
        ax.tick_params(axis="y", labelcolor="#1B4F72")
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.22, linestyle="--")

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l2 = ax2.plot(ks, mse, color="#D35400", marker="s", linestyle="--", linewidth=1.8, markersize=5.5, label="Held-out Val MSE (↓)")
        ax2.set_ylabel("Held-Out Validation MSE", color="#D35400")
        ax2.tick_params(axis="y", labelcolor="#D35400")

        if dkey == "paul15":
            lines = l1 + l2
            labels = [ln.get_label() for ln in lines]
            ax.legend(lines, labels, loc="lower left", fontsize=8.0)

    fig.suptitle("Supplementary Figure S2 | Unsupervised Rank Selection via Cross-Seed J50 Stability Cliff & Validation MSE Elbow", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "FigS2_v5_rank_K_selection.png")
    fig.savefig(FIG_DIR / "FigS2_v5_rank_K_selection.pdf")
    plt.close(fig)


def plot_fig_s3() -> None:
    """Fig S3: Dual-Protocol Fairness Audit (Spherical vs Native) + 7-Dataset v5 vs scHPF Summary."""
    fair = pd.read_csv(RES_DIR / "fairness_dual_protocol_audit.csv")
    real = pd.read_csv(RES_DIR / "real_v5_summary.csv")

    fig = plt.figure(figsize=(13.8, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.25)

    # Panel A: Dual-protocol geodesic_r & knn_pres averaged across 4 datasets (pancreas, paul15, bonemarrow, sim_bifurcation)
    models_ord = ["scManifold-NMF-v5", "scPNMF", "NMF-CD", "cNMF", "scHPF", "PCA", "DiffusionMap"]
    agg_f = fair.groupby(["model", "protocol"], as_index=False)[["knn_pres", "geodesic_r"]].mean()

    x = np.arange(len(models_ord))
    bw = 0.36
    for idx, (col, ttl) in enumerate([
        ("geodesic_r", "A1. Dual-Protocol Geodesic Fidelity r (4-Dataset Mean, ↑)"),
        ("knn_pres", "A2. Dual-Protocol Local kNN Preservation (4-Dataset Mean, ↑)"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        sph_vals = [float(agg_f[(agg_f["model"] == m) & (agg_f["protocol"] == "Spherical_L2")][col].iloc[0]) for m in models_ord]
        nat_vals = [float(agg_f[(agg_f["model"] == m) & (agg_f["protocol"] == "Native_Raw")][col].iloc[0]) for m in models_ord]

        b1 = ax.bar(x - bw / 2, sph_vals, width=bw, color="#2E86C1", label="Protocol A: Unified Spherical L2")
        b2 = ax.bar(x + bw / 2, nat_vals, width=bw, color="#E67E22", label="Protocol B: Native Raw Coords")
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3)
        ax.set_xticks(x)
        ax.set_xticklabels(["v5\n(Ours)", "scPNMF", "NMF-CD", "cNMF", "scHPF", "PCA\n(Uncon.)", "DiffMap\n(Uncon.)"], fontsize=8.3)
        ax.set_ylim(0, 0.96 if col == "geodesic_r" else 0.72)
        ax.set_title(ttl, loc="left")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if idx == 0:
            ax.legend(fontsize=8.3, loc="upper right")

    # Panel B: 7-Dataset Real Benchmark Summary (v5 vs scHPF vs cNMF vs scPNMF)
    ds_ord = ["paul15", "pancreas", "bonemarrow", "baron2016", "hca", "kang2018_donor", "pbmc68k"]
    ds_lbl = ["Paul15", "Pancreas", "BoneMarrow", "Baron16", "HCA", "Kang18\n(Donor)", "PBMC68k"]
    comp_models = ["scManifold-NMF-v5", "scHPF", "cNMF", "scPNMF"]

    x2 = np.arange(len(ds_ord))
    w2 = 0.20
    for idx, (col, ttl, ylim) in enumerate([
        ("knn_pres", "B1. 7 Real Benchmarks: OOS kNN Preservation (3-Seed Mean, ↑)", (0, 0.62)),
        ("offdiag_cos", "B2. 7 Real Benchmarks: Program Crosstalk offdiag_cos (↓)", (0, 0.56)),
    ]):
        ax = fig.add_subplot(gs[1, idx])
        for mi, m in enumerate(comp_models):
            vals = []
            for d in ds_ord:
                sub = real[(real["dataset"] == d) & (real["model"] == m)]
                vals.append(float(sub[col].iloc[0]) if len(sub) else np.nan)
            off = (mi - (len(comp_models) - 1) / 2.0) * w2
            lbl = "scManifold-NMF (v5)" if m == "scManifold-NMF-v5" else m
            ax.bar(x2 + off, vals, width=w2 * 0.92, color=PALETTE[m], label=lbl, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x2)
        ax.set_xticklabels(ds_lbl, fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_title(ttl, loc="left")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    fig.suptitle("Supplementary Figure S3 | Dual-Protocol Coordinate Fairness Audit & 7-Dataset Comparison Against Native-Count scHPF", fontsize=12.2, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "FigS3_v5_dual_protocol_fairness_and_schpf.png")
    fig.savefig(FIG_DIR / "FigS3_v5_dual_protocol_fairness_and_schpf.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig_s1()
    plot_fig_s2()
    plot_fig_s3()
    print("[OK] Generated FigS1, FigS2, FigS3 (PNG + PDF) -> figures/")
