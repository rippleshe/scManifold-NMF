"""FigS2 (Supplementary): Secondary Constant Flatness, GNMF Same-Graph Isolation,
GO-DAG Collapsed / Rank-Free Enrichment Guardrails & Standard Euclidean PCA-30 Fairness."""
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
    "axes.labelsize": 8.8,
    "axes.titlesize": 9,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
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
    sec_geo: dict[tuple[str, float], list[float]] = defaultdict(list)
    sec_knn: dict[tuple[str, float], list[float]] = defaultdict(list)
    with (RESULTS / "secondary_hyperparam_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p, v = row["param"], float(row["value"])
            sec_geo[(p, v)].append(float(row["geodesic_r"]))
            sec_knn[(p, v)].append(float(row["knn_pres"]))

    gnmf_geo: dict[str, list[float]] = defaultdict(list)
    gnmf_knn: dict[str, list[float]] = defaultdict(list)
    with (RESULTS / "fairness_gnmf_isolation.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gnmf_geo[row["variant"]].append(float(row["geodesic_r"]))
            gnmf_knn[row["variant"]].append(float(row["knn_pres"]))

    enr_theme: dict[str, list[float]] = defaultdict(list)
    enr_rf: dict[str, list[float]] = defaultdict(list)
    with (RESULTS / "fairness_enrichment_guardrails.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            enr_theme[row["model"]].append(float(row["ora_theme_uniq"]))
            enr_rf[row["model"]].append(float(row["rankfree_theme_uniq"]))

    euc_geo: dict[str, list[float]] = defaultdict(list)
    euc_knn: dict[str, list[float]] = defaultdict(list)
    with (RESULTS / "fairness_ref_space_matrix.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["dataset"] in ("paul15", "pancreas", "bonemarrow")
                and row["ref_space"] == "Euclidean_PCA30"
                and row["coord_protocol"] == "Native_Raw"
            ):
                euc_geo[row["model"]].append(float(row["geodesic_r"]))
                euc_knn[row["model"]].append(float(row["knn_pres"]))

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, COL_2 * 0.80))

    # Panel (a): Secondary Structural & Schedule Flatness (legend parked cleanly in empty center band)
    ax = axes[0, 0]
    sec_specs = [
        ("gamma_prox", r"$\gamma$ (0.05–1.0)", [0.05, 0.10, 0.25, 0.50, 1.00], 0.25),
        ("k_nbr", r"$k_{\mathrm{nbr}}$ (10–30)", [10.0, 15.0, 25.0, 30.0], 15.0),
        ("hb_stop_frac", "Freeze (0.5–1.0)", [0.50, 0.65, 0.80, 1.00], 0.65),
        ("steps", "Steps (200–400)", [200.0, 280.0, 400.0], 280.0),
        ("init_ortho", r"$\beta_{\mathrm{init}}$ (0 vs 0.08)", [0.0, 0.08], 0.08),
    ]
    y_pos = np.arange(len(sec_specs), dtype=np.float64)
    for idx, (pkey, _, vals, def_v) in enumerate(sec_specs):
        geos = [float(np.mean(sec_geo[(pkey, v)])) for v in vals]
        knns = [float(np.mean(sec_knn[(pkey, v)])) for v in vals]
        g_def = float(np.mean(sec_geo[(pkey, def_v)]))
        k_def = float(np.mean(sec_knn[(pkey, def_v)]))
        ax.plot([min(geos), max(geos)], [idx, idx], color="#0B3C5D", linewidth=2.4)
        ax.scatter(geos, [idx] * len(geos), s=20, color="#6BAED6", edgecolor="#0B3C5D", linewidth=0.5, zorder=3)
        ax.scatter([g_def], [idx], s=40, color="#0B3C5D", marker="D", zorder=4,
                   label=(r"Default ($r_{\mathrm{geo}}$)" if idx == 0 else None))

        ax.plot([min(knns), max(knns)], [idx, idx], color="#D95F02", linewidth=2.4)
        ax.scatter(knns, [idx] * len(knns), s=20, color="#FDAE6B", edgecolor="#D95F02", linewidth=0.5, zorder=3)
        ax.scatter([k_def], [idx], s=40, color="#D95F02", marker="s", zorder=4,
                   label=(r"Default ($k$NN)" if idx == 0 else None))
    def_geo_ref = float(np.mean(sec_geo[("gamma_prox", 0.25)]))
    def_knn_ref = float(np.mean(sec_knn[("gamma_prox", 0.25)]))
    ax.axvline(def_geo_ref, color="#0B3C5D", linestyle=":", linewidth=0.75, alpha=0.6)
    ax.axvline(def_knn_ref, color="#D95F02", linestyle=":", linewidth=0.75, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[1] for s in sec_specs])
    ax.set_ylim(4.55, -0.55)
    ax.set_xlim(0.44, 0.88)
    ax.set_xlabel("3-Trajectory Mean Score (Full Sweep)")
    ax.set_title("Secondary Structural & Schedule Flatness")
    ax.text(-0.26, 1.06, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.50), ncol=1, handletextpad=0.35,
              frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (b): GNMF Graph-Gamma Sweep & Same Zero-PCA 2-Pass Graph Isolation (legend parked in empty middle band)
    ax = axes[0, 1]
    gammas = [0.05, 0.10, 0.20, 0.50, 1.00, 2.00]
    xg = np.arange(len(gammas), dtype=np.float64)
    g_pca_geo = [float(np.mean(gnmf_geo[f"GNMF (PCA-50, gamma={g:.2f}{', default' if g == 0.20 else ''})"])) for g in gammas]
    g_pca_knn = [float(np.mean(gnmf_knn[f"GNMF (PCA-50, gamma={g:.2f}{', default' if g == 0.20 else ''})"])) for g in gammas]
    ours_geo = float(np.mean(gnmf_geo["scManifold-NMF (2-Pass Graph)"]))
    ours_knn = float(np.mean(gnmf_knn["scManifold-NMF (2-Pass Graph)"]))
    g_2p_02 = float(np.mean(gnmf_geo["GNMF (Same 2-Pass Graph, gamma=0.20)"]))
    g_2p_10 = float(np.mean(gnmf_geo["GNMF (Same 2-Pass Graph, gamma=1.00)"]))

    ax.axhline(ours_geo, color="#0B3C5D", linestyle="-", linewidth=1.35, label=rf"Ours $r_{{\mathrm{{geo}}}}$ ({ours_geo:.3f})")
    ax.plot(xg, g_pca_geo, marker="o", markersize=4.5, linewidth=1.0, color="#1B9E77", label=r"GNMF (PCA-50) $r_{\mathrm{geo}}$")
    ax.scatter([2, 4], [g_2p_02, g_2p_10], s=52, marker="^", color="#E7298A", edgecolor="#440022", linewidth=0.5,
               zorder=6, label=r"GNMF (Same 2-Pass) $r_{\mathrm{geo}}$")
    ax.axhline(ours_knn, color="#0B3C5D", linestyle="--", linewidth=0.95, alpha=0.80, label=rf"Ours $k$NN ({ours_knn:.3f})")
    ax.plot(xg, g_pca_knn, marker="s", markersize=4.0, linewidth=0.9, linestyle="--", color="#1B9E77", alpha=0.85,
            label=r"GNMF (PCA-50) $k$NN")
    ax.annotate(f"{g_2p_02:.3f}", xy=(2, g_2p_02), xytext=(2.0, g_2p_02 + 0.025), fontsize=7.5, color="#B01060", ha="center", fontweight="bold")
    ax.annotate(f"{g_2p_10:.3f}", xy=(4, g_2p_10), xytext=(4.0, g_2p_10 + 0.025), fontsize=7.5, color="#B01060", ha="center", fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels(["0.05", "0.10", "0.20", "0.50", "1.00", "2.00"])
    ax.set_xlabel(r"GNMF Graph Weight ($\gamma_{\mathrm{graph}}$)")
    ax.set_ylabel("3-Trajectory Mean Score")
    ax.set_title("GNMF Sweep & Same 2-Pass Graph Isolation")
    ax.text(-0.16, 1.06, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.43, 0.88)
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.42), ncol=2, columnspacing=0.65, handletextpad=0.3,
              fontsize=6.5, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (c): GO-DAG Collapsed Themes vs Threshold-Free Rank-Free MWU Themes (5-Dataset Mean)
    ax = axes[1, 0]
    enr_specs = [
        ("scManifold-NMF (Physical H)", "Ours"),
        ("cNMF (Native h_sc)", "cNMF (Nat.)"),
        ("cNMF (Physical H)", "cNMF (Phys.)"),
        ("scHPF (Native gene_score)", "scHPF (Nat.)"),
        ("scPNMF (Physical H)", "scPNMF"),
        ("GNMF (Physical H)", "GNMF"),
        ("NMF-CD (Physical H)", "NMF-CD"),
        ("LDVAE (Pos H)", "LDVAE"),
    ]
    xe = np.arange(len(enr_specs), dtype=np.float64)
    w = 0.36
    t_vals = [float(np.mean(enr_theme[k])) for k, _ in enr_specs]
    r_vals = [float(np.mean(enr_rf[k])) for k, _ in enr_specs]
    ax_r = ax.twinx()
    b1 = ax.bar(xe - w / 2, t_vals, width=w, color="#0B3C5D", edgecolor="#222222", linewidth=0.5, label="ORA Themes (Left)")
    b2 = ax_r.bar(xe + w / 2, r_vals, width=w, color="#66C2A5", edgecolor="#222222", linewidth=0.5, label="Rank-Free MWU (Right)")
    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, lbl in enr_specs], rotation=28, ha="right", fontsize=7.2)
    ax.set_ylabel("ORA Collapsed Themes")
    ax_r.set_ylabel("Rank-Free MWU Themes", fontsize=8.3, fontweight="bold")
    ax_r.tick_params(labelsize=7.6, direction="in")
    ax.set_ylim(0, 56)
    ax_r.set_ylim(0, 152)
    ax.set_title("GO-DAG Theme Collapse & Rank-Free Enrichment")
    ax.text(-0.18, 1.06, "(c)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax_r.legend([b1, b2], ["ORA Themes (Left)", "Rank-Free MWU (Right)"],
                loc="upper right", fontsize=7.0, handletextpad=0.35, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    # Panel (d): Standard Un-Normalized Euclidean PCA-30 Fairness (Native Raw, 3-Trajectory Mean)
    ax = axes[1, 1]
    e_models = ["scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA"]
    e_short = ["Ours", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA"]
    xd = np.arange(len(e_models), dtype=np.float64)
    g_vals = [float(np.mean(euc_geo[m])) for m in e_models]
    k_vals = [float(np.mean(euc_knn[m])) for m in e_models]
    ax.bar(xd - w / 2, g_vals, width=w, color="#2B6CB0", edgecolor="#222222", linewidth=0.5, label=r"Geodesic $r_{\mathrm{geo}}$")
    ax.bar(xd + w / 2, k_vals, width=w, color="#E69F00", edgecolor="#222222", linewidth=0.5, label=r"Local $k$NN Pres.")
    ax.set_xticks(xd)
    ax.set_xticklabels(e_short, rotation=24, ha="right", fontsize=7.4)
    ax.set_xlabel("Method (Un-Normalized Native Coordinates)")
    ax.set_ylabel("3-Trajectory Mean Score")
    ax.set_title("Standard Euclidean PCA-30 Fairness (Raw)")
    ax.text(-0.16, 1.06, "(d)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.set_ylim(0.0, 1.08)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.3, fontsize=7.4, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)

    fig.subplots_adjust(left=0.13, right=0.95, top=0.92, bottom=0.15, wspace=0.42, hspace=0.52)
    fig.savefig(OUT / "FigS2_fairness_and_guardrails.pdf")
    fig.savefig(OUT / "FigS2_fairness_and_guardrails.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
