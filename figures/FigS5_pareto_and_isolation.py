"""FigS5 (Supplementary): 5-Seed Pareto Frontier, Basal & Encoder Isolation, and External Biological Validation.

Displays the four isolation, fairness, and external raw-UMI validation panels at 178 mm double-column width:
  (a) 5-seed Pareto trade-off frontier (program crosstalk vs unseen-cell geodesic r on 3 trajectories)
      sweeping beta, gamma, and T alongside classical non-negative baselines.
  (b) P0-B 4-way basal necessity isolation (w/o Basal, Free Intercept, Uniform Ridge, Dispersion Ridge):
      HK-Sim recovery and 3-trajectory geodesic r against real-data basal absorption.
  (c) P0-E matched-capacity inductive encoder controls (scManifold-NMF, NN-AE T=0, 2-layer NN-MLP-AE,
      Unrolled-NMF, Inductive GNMF, Transductive GNMF) across kNN preservation, 5-seed J50 stability,
      HK-Sim recovery, and Kang2018 8-donor decoupling (1 - eta^2).
  (d) P1 external raw-UMI biological validations across 7 methods: Pancreas E12.5-E15.5 real embryonic
      day R^2, Haber2017 intestinal infection zero-PCA HVG geodesic r, and Szabo2019 cross-donor T-cell
      activation AUC.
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


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    # 1. Load P0-P Pareto frontier + 5-seed classical baselines (3-traj mean)
    pareto_rows = _load_csv(RESULTS / "p0p_pareto_frontier_5s.csv")
    sweeps: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in pareto_rows:
        sweeps[r["sweep"]].append(r)

    real5_rows = _load_csv(RESULTS / "real_by_seed_5s.csv")
    traj3 = {"paul15", "pancreas", "bonemarrow"}
    base_geo: dict[str, list[float]] = defaultdict(list)
    base_off: dict[str, list[float]] = defaultdict(list)
    for r in real5_rows:
        if r["dataset"] in traj3:
            m = r["model"]
            if m in {"cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD"}:
                base_geo[m].append(float(r["geodesic_r"]))
                base_off[m].append(float(r["offdiag_cos"]))

    # 2. Load P0-B 4-way basal isolation
    p0b_rows = _load_csv(RESULTS / "p0b_basal_4way_summary.csv")
    p0b_real_geo: dict[str, list[float]] = defaultdict(list)
    p0b_real_abs: dict[str, list[float]] = defaultdict(list)
    p0b_hk: dict[str, dict[str, str]] = {}
    for r in p0b_rows:
        if r["dataset"] in traj3:
            p0b_real_geo[r["variant"]].append(float(r["pca_geodesic_r"]))
            p0b_real_abs[r["variant"]].append(float(r["b_mean_absorb"]))
        elif r["dataset"] == "sim_realspan_hk":
            p0b_hk[r["variant"]] = r

    # 3. Load P0-E matched-capacity inductive controls
    p0e_rows = _load_csv(RESULTS / "p0e_inductive_controls_summary.csv")
    p0e_real_knn: dict[str, list[float]] = defaultdict(list)
    p0e_real_j50: dict[str, list[float]] = defaultdict(list)
    p0e_hk: dict[str, dict[str, str]] = {}
    for r in p0e_rows:
        if r["dataset"] in traj3:
            p0e_real_knn[r["variant"]].append(float(r["knn_pres"]))
            p0e_real_j50[r["variant"]].append(float(r["j50_5seed"]))
        elif r["dataset"] == "sim_realspan_hk":
            p0e_hk[r["variant"]] = r
    p0e_k8_rows = _load_csv(RESULTS / "p0e_inductive_controls_kang8donor_stats.csv")
    p0e_k8_eta2 = {
        r["variant"]: float(r["donor_mean"])
        for r in p0e_k8_rows if r["metric"] == "ifn_ct_eta2"
    }

    # 4. Load P1 external raw-UMI biological validations
    p1_pan = {r["model"]: r for r in _load_csv(RESULTS / "p1_pancreas_e12_e15_summary.csv")}
    p1_hab = {r["model"]: r for r in _load_csv(RESULTS / "p1_haber2017_summary.csv")}
    p1_sza = {r["model"]: r for r in _load_csv(RESULTS / "p1_szabo2019_summary.csv")}

    fig, axes = plt.subplots(2, 2, figsize=(COL_2, COL_2 * 0.84))

    # ==================== Panel (a): 5-Seed Pareto Frontier ====================
    ax = axes[0, 0]
    sweep_cfg = [
        ("beta_sweep", r"$\beta$ sweep (0 to 0.2)", "#0B3C5D", "o", "-", 1.5),
        ("gamma_sweep", r"$\gamma$ sweep (0 to 1)", "#1B9E77", "s", "--", 1.1),
        ("T_sweep", r"$T$ sweep (0 to 16)", "#D95F02", "^", ":", 1.1),
    ]
    default_xy = None
    for skey, lbl, clr, mk, ls, lw in sweep_cfg:
        xs = [float(r["offdiag_cos"]) for r in sweeps[skey]]
        ys = [float(r["pca_geodesic_r"]) for r in sweeps[skey]]
        ax.plot(xs, ys, marker=mk, markersize=4.0, linestyle=ls, linewidth=lw, color=clr, label=lbl)
        if skey == "beta_sweep":
            for r in sweeps[skey]:
                if r["label"] == "beta=0.05":
                    default_xy = (float(r["offdiag_cos"]), float(r["pca_geodesic_r"]))
    if default_xy is not None:
        ax.scatter(
            [default_xy[0]], [default_xy[1]],
            marker="*", s=95, color="#B2182B", edgecolor="#FFFFFF",
            linewidth=0.5, zorder=6, label="Default config",
        )

    base_markers = {
        "scPNMF": ("D", "#636363", (-8, -14)),
        "GNMF": ("v", "#636363", (6, -3)),
        "NMF-CD": ("P", "#636363", (-32, 7)),
        "scHPF": ("X", "#636363", (-24, 7)),
        "cNMF": ("p", "#636363", (-16, -12)),
    }
    for m, (mk, clr, offset) in base_markers.items():
        bx = float(np.mean(base_off[m]))
        by = float(np.mean(base_geo[m]))
        ax.scatter([bx], [by], marker=mk, s=34, facecolor="#FFFFFF", edgecolor=clr, linewidth=0.95, zorder=5)
        ax.annotate(
            m, (bx, by), xytext=offset, textcoords="offset points",
            fontsize=8.0, color="#333333",
        )

    ax.set_xlim(0.0, 0.54)
    ax.set_ylim(0.70, 0.87)
    ax.set_xlabel("Program Crosstalk (Off-Diag. Cosine)")
    ax.set_ylabel(r"Unseen-Cell Geodesic $r$")
    ax.set_title("5-Seed Pareto Frontier (3 Trajectories)")
    ax.legend(loc="upper right", handlelength=1.7, labelspacing=0.25, borderaxespad=0.35)
    ax.text(-0.16, 1.05, "(a)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # ==================== Panel (b): P0-B 4-Way Basal Isolation ====================
    ax = axes[0, 1]
    b_order = [
        ("w/o Basal", "w/o\nBasal"),
        ("Free Intercept (r_g=0)", "Free\nIntercept"),
        ("Uniform Ridge (r_g=1)", "Uniform\nRidge"),
        ("Dispersion Ridge (Ours, r_g^2)", "Disp.\nRidge"),
    ]
    x = np.arange(len(b_order))
    w = 0.28
    hk_cos = [float(p0b_hk[k]["cos_mean"]) for k, _ in b_order]
    geo_r = [float(np.mean(p0b_real_geo[k])) for k, _ in b_order]
    b_abs = [float(np.mean(p0b_real_abs[k])) * 100.0 for k, _ in b_order]

    b1 = ax.bar(x - w / 2, hk_cos, width=w, color="#0B3C5D", edgecolor="#1A202C", linewidth=0.5, label=r"HK-Sim $\overline{\cos}$")
    b2 = ax.bar(x + w / 2, geo_r, width=w, color="#6BAED6", edgecolor="#1A202C", linewidth=0.5, label=r"3-Traj Geodesic $r$")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in b_order])
    ax.set_ylim(0.72, 1.09)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel("Basal Parameterization Variant")
    ax.set_ylabel("Recovery / Geodesic Score")
    ax.set_title("4-Way Basal Isolation (5 Seeds)")

    ax_r = ax.twinx()
    l1 = ax_r.plot(
        x, b_abs, color="#B2182B", marker="D", markersize=4.5,
        linewidth=1.2, linestyle="-", label=r"Real $\bar{b}$ ($\times 10^{-2}$)",
    )
    ax_r.set_ylim(-0.3, 5.2)
    ax_r.set_ylabel(r"Real-Data Mean $b$ ($\times 10^{-2}$)", color="#B2182B")
    ax_r.tick_params(axis="y", colors="#B2182B")
    ax_r.spines["right"].set_color("#B2182B")
    ax_r.spines["right"].set_linewidth(0.75)

    handles = [b1, b2, l1[0]]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="upper right", handlelength=1.3, labelspacing=0.20, borderaxespad=0.25)
    ax.text(-0.16, 1.05, "(b)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # ==================== Panel (c): P0-E Matched-Capacity Inductive Controls ====================
    ax = axes[1, 0]
    e_order = [
        ("scManifold-NMF (Ours)", "Ours"),
        ("NN-AE (Matched Linear, T=0)", "NN-AE\n(T=0)"),
        ("NN-MLP-AE (2-Layer 128h)", "MLP-AE"),
        ("Unrolled-NMF (w/o vMF-KL & b)", "Unroll.\nNMF"),
        ("Inductive GNMF (Train Ridge)", "Ind.\nGNMF"),
        ("GNMF (Transductive NNLS)", "GNMF"),
    ]
    xe = np.arange(len(e_order))
    we = 0.20
    m_knn = [float(np.mean(p0e_real_knn[k])) for k, _ in e_order]
    m_j50 = [float(np.mean(p0e_real_j50[k])) for k, _ in e_order]
    m_hk = [float(p0e_hk[k]["cos_mean"]) for k, _ in e_order]
    m_dec = [1.0 - p0e_k8_eta2[k] for k, _ in e_order]

    ax.bar(xe - 1.5 * we, m_knn, width=we, color="#0B3C5D", edgecolor="#1A202C", linewidth=0.45, label="3-Traj kNN")
    ax.bar(xe - 0.5 * we, m_j50, width=we, color="#3182BD", edgecolor="#1A202C", linewidth=0.45, label=r"5-Seed $J_{50}$")
    ax.bar(xe + 0.5 * we, m_hk, width=we, color="#1B9E77", edgecolor="#1A202C", linewidth=0.45, label=r"HK-Sim $\overline{\cos}$")
    ax.bar(xe + 1.5 * we, m_dec, width=we, color="#E6AB02", edgecolor="#1A202C", linewidth=0.45, label=r"Kang8 $1-\eta^2$")

    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, lbl in e_order])
    ax.set_ylim(0.0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Inductive Encoder Control Variant")
    ax.set_ylabel("Normalized Score")
    ax.set_title("Matched-Capacity Inductive Controls (5 Seeds)")
    ax.legend(loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.2, labelspacing=0.22, borderaxespad=0.25)
    ax.text(-0.16, 1.05, "(c)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # ==================== Panel (d): P1 External Raw-UMI Biological Validation ====================
    ax = axes[1, 1]
    p1_order = [
        ("scManifold-NMF", "Ours"),
        ("scPNMF", "scPNMF"),
        ("GNMF", "GNMF"),
        ("NMF-CD", "NMF-CD"),
        ("scHPF", "scHPF"),
        ("cNMF", "cNMF"),
        ("LDVAE", "LDVAE"),
    ]
    xp = np.arange(len(p1_order))
    wp = 0.25
    v_day = [float(p1_pan[k]["day_r2_mean"]) for k, _ in p1_order]
    v_hab = [float(p1_hab[k]["hvg_geodesic_r_mean"]) for k, _ in p1_order]
    v_sza = [float(p1_sza[k]["act_auc_mean"]) for k, _ in p1_order]

    ax.bar(xp - wp, v_day, width=wp, color="#0B3C5D", edgecolor="#1A202C", linewidth=0.45, label=r"Pancreas Day $R^2$")
    ax.bar(xp, v_hab, width=wp, color="#1B9E77", edgecolor="#1A202C", linewidth=0.45, label=r"Haber Geodesic $r$")
    ax.bar(xp + wp, v_sza, width=wp, color="#D95F02", edgecolor="#1A202C", linewidth=0.45, label="Szabo Act. AUC")

    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in p1_order], rotation=18, ha="right")
    ax.set_ylim(0.55, 1.13)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Method")
    ax.set_ylabel("Out-of-Sample Performance")
    ax.set_title("External Raw-UMI Biological Validations")
    ax.legend(loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.2, labelspacing=0.20, borderaxespad=0.25)
    ax.text(-0.16, 1.05, "(d)", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    fig.subplots_adjust(left=0.085, right=0.925, top=0.935, bottom=0.115, wspace=0.33, hspace=0.40)
    fig.savefig(OUT / "FigS5_pareto_and_isolation.pdf")
    fig.savefig(OUT / "FigS5_pareto_and_isolation.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
