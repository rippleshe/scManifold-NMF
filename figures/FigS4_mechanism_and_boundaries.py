"""FigS4 (Supplementary): Basal Offset Mechanism Validation and Empirical Applicability Boundaries (E3–E6).

Displays the four stress-test and raw-UMI-count validation panels at 178 mm Bioinformatics double-column width:
  (a) E3 Constitutive Background Sweep (alpha = 0%..50%, 5 seeds): Closed-Form b* vs MU b vs w/o Basal & baselines.
  (b) E4 Cell-to-Cell Heterogeneous Contamination & Lineage-Skew Boundary (mean rho = 0.22, 5 seeds):
      safe regime (CV <= 0.50, 3x skew) vs breakdown regime (CV = 0.75..1.00, 10x skew).
  (c) E5c Real-Data Assumption Boundary on Kang2018: Dynamic Ctrl+Stim vs Spatially Constant Stim-Only IFN genes.
  (d) E6a Raw-UMI Physical Ambient Soup Spike-In (Pancreas rho = 0%..30%, 3 seeds): monotonic basal response
      (b_sum) and downstream S-phase R^2 protection under raw-count ambient mixing.
"""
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
COL_2 = 17.8 / 2.54  # 178 mm Oxford Bioinformatics double-column width

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.5,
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
    # 1. Load E3 alpha background sweep summary
    e3: dict[str, dict[float, tuple[float, float]]] = defaultdict(dict)
    with (RESULTS / "e3_alpha_bg_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            e3[row["model"]][round(float(row["alpha_bg"]), 2)] = (float(row["cos_mean"]), float(row["collapsed"]))

    # 2. Load E4 heterogeneous contamination summary
    e4: dict[tuple[str, str], tuple[float, float]] = {}
    with (RESULTS / "e4_heterogeneous_contam_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            e4[(row["regime"], row["model"])] = (float(row["cos_mean"]), float(row["collapsed"]))

    # 3. Load E5c Kang2018 Ctrl+Stim vs Stim-Only boundary
    e5c: dict[str, dict[str, float]] = {}
    with (RESULTS / "e5c_kang_stimonly_boundary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mean_b = float(row["ifn_mean_b_val"])
            mean_x = max(float(row["ifn_mean_x_val"]), 1e-8)
            e5c[row["cohort"]] = {
                "r_disp": float(row["ifn_median_r_disp"]),
                "absorb": mean_b / mean_x,
                "fg_share": float(row["ifn_max_h_mass_single_prog"]),
            }

    # 4. Load E6a raw-UMI spike-in summary (Pancreas)
    e6a: dict[str, dict[float, tuple[float, float]]] = defaultdict(dict)
    with (RESULTS / "e6a_rawcount_spikein_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "pancreas":
                b_s = float(row["b_sum"]) if row["b_sum"] not in ("", "nan", "NaN") else float("nan")
                e6a[row["model"]][round(float(row["rho_ambient"]), 2)] = (float(row["bio_metric_1"]), b_s)

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, COL_2 * 0.80))

    # ==================== Panel (a): E3 Background Strength Sweep ====================
    ax = axes[0, 0]
    alphas = [0.00, 0.05, 0.10, 0.22, 0.35, 0.50]
    ax_pct = [int(round(a * 100)) for a in alphas]
    e3_specs = [
        ("scManifold-NMF (Closed-Form b*)", "Ours (Closed-Form)", "#0B3C5D", "o", "-", 1.5),
        ("scManifold-NMF (MU b)", "Ours (MU Basal)", "#3182BD", "s", "--", 1.1),
        ("scManifold-NMF (w/o Basal)", "Ours (w/o Basal)", "#D95F02", "^", "-", 1.2),
        ("GNMF", "GNMF", "#1B9E77", "v", "-", 1.1),
        ("NMF-CD", "NMF-CD", "#7570B3", "D", ":", 1.1),
        ("cNMF", "cNMF", "#E7298A", "x", "-.", 1.1),
    ]
    for mkey, lbl, clr, mk, ls, lw in e3_specs:
        ys = [e3[mkey][a][0] for a in alphas]
        ax.plot(ax_pct, ys, marker=mk, markersize=4.3, linestyle=ls, linewidth=lw, color=clr, label=lbl)
    ax.set_xticks(ax_pct)
    ax.set_xticklabels([f"{p}%" for p in ax_pct])
    ax.set_xlabel(r"Constitutive Background Fraction ($\alpha$)")
    ax.set_ylabel(r"True Dictionary Recovery ($\overline{\cos}$)")
    ax.set_title(r"E3: Background Strength Sweep (5 Seeds)")
    ax.text(-0.15, 1.06, "(a)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.71, 0.99)
    ax.legend(loc="lower left", ncol=2, columnspacing=0.6, handletextpad=0.3, fontsize=7.0,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # ==================== Panel (b): E4 Heterogeneous Contamination Boundary ====================
    ax = axes[0, 1]
    regimes = [
        ("Uniform (CV=0.00)", "CV 0"),
        ("Beta_Het (CV=0.25)", "CV 0.25"),
        ("Beta_Het (CV=0.50)", "CV 0.50"),
        ("Lineage_Skew (3x)", "Skew 3×"),
        ("Beta_Het (CV=0.75)", "CV 0.75"),
        ("Beta_Het (CV=1.00)", "CV 1.0"),
        ("Lineage_Skew (10x)", "Skew 10×"),
    ]
    xr = np.arange(len(regimes), dtype=np.float64)
    w = 0.24
    # Subtle vertical divider marking safe operating zone (left) vs degradation/breakdown boundary (right)
    ax.axvspan(2.5, 6.55, color="#FDE8E8", alpha=0.45, zorder=0)
    ax.axvline(2.5, color="#C53030", linestyle="--", linewidth=0.85, zorder=1)
    ax.text(1.0, 1.002, "0% Collapse", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#0B3C5D")
    ax.text(4.5, 1.002, "Degradation / Breakdown", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#9B2C2C")

    e4_models = [
        ("scManifold-NMF (Full)", "Ours (Full)", "#0B3C5D"),
        ("scManifold-NMF (w/o Basal)", "w/o Basal", "#D95F02"),
        ("GNMF", "GNMF", "#1B9E77"),
    ]
    for mi, (mk, lbl, clr) in enumerate(e4_models):
        vals = [e4[(r, mk)][0] for r, _ in regimes]
        colls = [e4[(r, mk)][1] for r, _ in regimes]
        pos = xr + (mi - 1) * w
        ax.bar(pos, vals, width=w, color=clr, edgecolor="#222222", linewidth=0.45, label=lbl, zorder=3)
        if mk == "scManifold-NMF (Full)":
            for px, py, cr in zip(pos, vals, colls):
                if cr > 0:
                    ax.text(px + 0.14, py + 0.006, f"{int(round(cr*100))}%", ha="center", va="bottom", fontsize=6.8, color="#9B2C2C", fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes], rotation=24, ha="right", fontsize=7.6)
    ax.set_xlabel(r"Contamination Heterogeneity (Mean $\rho = 0.22$)")
    ax.set_ylabel(r"True Dictionary Recovery ($\overline{\cos}$)")
    ax.set_title("E4: Heterogeneous Contamination Boundary")
    ax.text(-0.15, 1.06, "(b)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.75, 1.015)
    ax.legend(loc="lower center", ncol=3, columnspacing=0.65, handletextpad=0.25, fontsize=7.0,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35, zorder=0)

    # ==================== Panel (c): E5c Kang2018 Dynamic vs Constant IFN Boundary ====================
    ax = axes[1, 0]
    cohorts = ["Ctrl+Stim (Dynamic IFN)", "Stim-Only (Ubiquitous Constant IFN)"]
    metrics_c = [
        ("r_disp", r"Median $r_g$"),
        ("absorb", r"Mean $b_g/\bar{x}_g$"),
        ("fg_share", r"Max Prog. Share"),
    ]
    xc = np.arange(len(metrics_c), dtype=np.float64)
    w_c = 0.34
    v_dyn = [e5c[cohorts[0]][k] for k, _ in metrics_c]
    v_con = [e5c[cohorts[1]][k] for k, _ in metrics_c]
    b1 = ax.bar(xc - w_c / 2, v_dyn, width=w_c, color="#0B3C5D", edgecolor="#222222", linewidth=0.5, label="Ctrl+Stim (Dynamic IFN)")
    b2 = ax.bar(xc + w_c / 2, v_con, width=w_c, color="#E69F00", edgecolor="#222222", linewidth=0.5, label="Stim-Only (Constant IFN)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in metrics_c], fontsize=8.0)
    ax.set_xlabel("IFN-Target Gene Metric (Kang2018)")
    ax.set_ylabel("Metric Value")
    ax.set_title("E5c: Low-Dispersion Assumption Boundary")
    ax.text(-0.15, 1.06, "(c)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.0, 0.62)
    ax.legend(loc="upper left", ncol=1, handletextpad=0.35, fontsize=7.3,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # ==================== Panel (d): E6a Raw-UMI Ambient Soup Spike-In ====================
    ax = axes[1, 1]
    ax_r = ax.twinx()
    rhos = [0.00, 0.05, 0.10, 0.20, 0.30]
    rho_pct = [int(round(r * 100)) for r in rhos]
    e6_specs = [
        ("scManifold-NMF (Closed-Form b*)", r"Ours ($b^\star$) S-$R^2$", "#0B3C5D", "o", "-", 1.5),
        ("scManifold-NMF (w/o Basal)", r"w/o Basal S-$R^2$", "#D95F02", "^", "-", 1.2),
        ("GNMF", r"GNMF S-$R^2$", "#1B9E77", "v", "-", 1.1),
    ]
    lines_l = []
    for mkey, lbl, clr, mk, ls, lw in e6_specs:
        ys = [e6a[mkey][r][0] for r in rhos]
        ln, = ax.plot(rho_pct, ys, marker=mk, markersize=4.3, linestyle=ls, linewidth=lw, color=clr, label=lbl)
        lines_l.append(ln)
    bs_cf = [e6a["scManifold-NMF (Closed-Form b*)"][r][1] for r in rhos]
    ln_b, = ax_r.plot(rho_pct, bs_cf, marker="s", markersize=4.0, linestyle="--", linewidth=1.2, color="#9C4221", label=r"Basal $\sum b_g^\star$ (Right)")
    ax.set_xticks(rho_pct)
    ax.set_xticklabels([f"{p}%" for p in rho_pct])
    ax.set_xlabel(r"Raw-UMI Soup Spike-In Fraction ($\rho$)")
    ax.set_ylabel(r"Pancreas S-Phase $R^2$ (Solid)")
    ax_r.set_ylabel(r"Total Basal $\sum b_g^\star$ (Dashed)", fontsize=8.2, fontweight="bold", color="#9C4221")
    ax_r.tick_params(labelsize=8.0, direction="in", colors="#9C4221")
    ax.set_title("E6a: Raw-UMI Soup Spike-In (Pancreas)")
    ax.text(-0.15, 1.06, "(d)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.62, 0.92)
    ax_r.set_ylim(75.0, 185.0)
    all_ln = lines_l + [ln_b]
    ax_r.legend(all_ln, [l.get_label() for l in all_ln], loc="lower center", ncol=2, columnspacing=0.60, handletextpad=0.28, fontsize=6.8,
                frameon=True, facecolor="white", edgecolor="none", framealpha=0.94)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    fig.subplots_adjust(left=0.095, right=0.915, top=0.92, bottom=0.14, wspace=0.33, hspace=0.52)
    fig.savefig(OUT / "FigS4_mechanism_and_boundaries.pdf")
    fig.savefig(OUT / "FigS4_mechanism_and_boundaries.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
