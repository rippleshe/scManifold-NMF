"""Render all CSV outputs in results/ into a publication-ready Markdown summary document.

Includes:
  - Table 0: Macro aggregate across 5 Core Real, 3 Developmental Trajectories, and 4 NB Synthetic benchmarks
  - Mean ± sample SD across seeds for every multi-seed table (including Kang2018 IFN decoupling)
  - PCA-free biological transfer & pancreas cell-cycle R^2 tables
  - 3-hyperparameter sensitivity, K+1 extra-rank fairness, T-depth, K-guide, dual-protocol & CPU CSR timing
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_MD = RES_DIR / "SUMMARY_TABLES.md"

TRAIN_HW = {
    "scManifold-NMF": "GPU",
    "scHPF": "GPU",
    "scPNMF": "GPU",
    "GNMF": "GPU",
    "cNMF": "CPU",
    "NMF-CD": "CPU",
    "PCA": "CPU",
}


def _fmt_md(df: pd.DataFrame, cols: list[str], title: str) -> str:
    keep = [c for c in cols if c in df.columns]
    if not keep or len(df) == 0:
        return f"## {title}\n\n*(Pending)*\n"
    sub = df[keep].copy()
    for c in sub.columns:
        if pd.api.types.is_float_dtype(sub[c]):
            sub[c] = sub[c].apply(lambda x: "—" if pd.isna(x) else f"{x:.4f}")
        else:
            sub[c] = sub[c].apply(lambda x: "—" if pd.isna(x) else str(x))
    header = "| " + " | ".join(sub.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
    rows = ["| " + " | ".join(r) + " |" for r in sub.itertuples(index=False, name=None)]
    return f"## {title}\n\n" + "\n".join([header, sep] + rows) + "\n"


def _fmt_mean_std_table(
    df: pd.DataFrame | None,
    group_cols: list[str],
    metric_cols: list[str],
    title: str,
    extra_merge: pd.DataFrame | None = None,
    extra_cols: list[str] | None = None,
    add_hw_col: bool = False,
) -> str:
    if df is None or len(df) == 0:
        return f"## {title}\n\n*(Pending)*\n"
    keep_m = [c for c in metric_cols if c in df.columns]
    grouped = df.groupby(group_cols, sort=False)
    means = grouped[keep_m].mean()
    stds = grouped[keep_m].std(ddof=1).fillna(0.0)

    out = means.index.to_frame(index=False)
    if add_hw_col and "model" in out.columns:
        out["hw"] = out["model"].map(TRAIN_HW).fillna("-")
    for col in keep_m:
        vals = []
        for m, s in zip(means[col].values, stds[col].values):
            if np.isnan(m):
                vals.append("—")
            elif col in ("ora_uniq",):
                vals.append(f"{m:.1f} ± {s:.1f}")
            elif col in ("hk_contam_ge4", "train_s"):
                vals.append(f"{m:.2f} ± {s:.2f}")
            else:
                vals.append(f"{m:.4f} ± {s:.4f}")
        out[col] = vals

    if extra_merge is not None and extra_cols:
        ex_keep = [c for c in extra_cols if c in extra_merge.columns]
        if ex_keep:
            out = out.merge(extra_merge[group_cols + ex_keep], on=group_cols, how="left")
            for c in ex_keep:
                out[c] = out[c].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "—")

    return _fmt_md(out, list(out.columns), title)


def _macro_summary_section() -> str:
    blocks = []
    real_p = RES_DIR / "real_summary.csv"
    sim_p = RES_DIR / "sim_summary.csv"
    if real_p.exists():
        r = pd.read_csv(real_p)
        rt = r[r["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        agg_t = rt.groupby("model", sort=False)[
            ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "j50", "cos_stab", "train_s"]
        ].mean().reset_index()
        agg_t.insert(1, "hw", agg_t["model"].map(TRAIN_HW))
        blocks.append(_fmt_md(agg_t, list(agg_t.columns), "0a. Macro Mean — 3 Continuous Developmental Trajectories (paul15, pancreas, bonemarrow)"))

        agg_r = r.groupby("model", sort=False)[
            ["knn_pres", "geodesic_r", "oos_knn_acc", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "j50", "cos_stab", "train_s"]
        ].mean().reset_index()
        agg_r.insert(1, "hw", agg_r["model"].map(TRAIN_HW))
        blocks.append(_fmt_md(agg_r, list(agg_r.columns), "0b. Macro Mean — All 5 Core Real Single-Cell Benchmarks"))

    if sim_p.exists():
        s = pd.read_csv(sim_p)
        agg_s = s.groupby("model", sort=False)[
            ["knn_pres", "geodesic_r", "cos_mean", "cos_min", "collapsed", "train_s"]
        ].mean().reset_index()
        agg_s.insert(1, "hw", agg_s["model"].map(TRAIN_HW))
        blocks.append(_fmt_md(agg_s, list(agg_s.columns), "0c. Macro Mean — All 4 NB Synthetic Continuous-Manifold Benchmarks"))
    return "\n".join(blocks)


def main() -> None:
    sections: list[str] = [
        "# `scManifold-NMF` — Unified Benchmark & Reviewer-Audit Summary Tables\n",
        "> All multi-seed tables report **mean ± sample SD** across identical splits and seeds (`100, 101, 102` for NB synthetic; `42, 43, 44` for real datasets). Training hardware is explicitly tagged (`GPU` vs `CPU`).\n",
    ]

    sections.append(_macro_summary_section())

    sim_seed = pd.read_csv(RES_DIR / "sim_by_seed.csv") if (RES_DIR / "sim_by_seed.csv").exists() else None
    real_seed = pd.read_csv(RES_DIR / "real_by_seed.csv") if (RES_DIR / "real_by_seed.csv").exists() else None
    real_sum = pd.read_csv(RES_DIR / "real_summary.csv") if (RES_DIR / "real_summary.csv").exists() else None
    abl_seed = pd.read_csv(RES_DIR / "ablation_by_seed.csv") if (RES_DIR / "ablation_by_seed.csv").exists() else None
    cc_seed = pd.read_csv(RES_DIR / "pancreas_cellcycle_by_seed.csv") if (RES_DIR / "pancreas_cellcycle_by_seed.csv").exists() else None

    # 1. Synthetic mean ± std
    sections.append(_fmt_mean_std_table(
        sim_seed, ["dataset", "model"],
        ["knn_pres", "geodesic_r", "knn_t_r2", "cos_mean", "cos_min", "collapsed"],
        "1. 4 NB Synthetic Continuous-Manifold Benchmarks (3 Seeds, mean ± SD)",
    ))

    # 2a. Real dual-axis main metrics
    sections.append(_fmt_mean_std_table(
        real_seed, ["dataset", "model"],
        ["knn_pres", "geodesic_r", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "train_s"],
        "2a. 5 Core Real Single-Cell Benchmarks — Dual-Axis C & H (3 Seeds, mean ± SD)",
        extra_merge=real_sum, extra_cols=["j50", "cos_stab"], add_hw_col=True,
    ))

    # 2b. PCA-free biological transfer metrics
    sections.append(_fmt_mean_std_table(
        real_seed, ["dataset", "model"],
        ["c_dpt_rho", "oos_t_rho", "oos_knn_acc", "knn_stage_acc", "ora_dup"],
        "2b. PCA-Free Biological & Out-of-Sample Transfer Metrics (3 Seeds, mean ± SD)",
    ))

    # 3. Kang2018 cross-donor decoupling (mean ± SD!)
    if real_seed is not None and "ifn_auc" in real_seed.columns:
        kang_seed = real_seed[(real_seed["dataset"] == "kang2018_donor") & (real_seed["model"] != "PCA")].copy()
        sections.append(_fmt_mean_std_table(
            kang_seed, ["dataset", "model"],
            ["ifn_auc", "ifn_ct_eta2", "knn_pres", "geodesic_r", "offdiag_cos", "ora_uniq", "train_s"],
            "3. Kang2018 Cross-Donor IFN-beta Decoupling (Unseen Donors 101 & 107, 3 Seeds, mean ± SD)",
            add_hw_col=True,
        ))

    # 4. Pancreas cell-cycle OOS R^2 (PCA-free)
    sections.append(_fmt_mean_std_table(
        cc_seed, ["dataset", "model"],
        ["cycle_s_r2", "cycle_g2m_r2", "cycle_s_rho", "cycle_g2m_rho"],
        "4. PCA-Free Pancreas E15.5 Cell-Cycle OOS Validation (3 Seeds, mean ± SD)",
    ))

    # 5. Clean 4-Row Structural Ablation
    sections.append(_fmt_mean_std_table(
        abl_seed, ["dataset", "variant"],
        ["knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "cos_mean", "collapsed"],
        "5. Clean 4-Row Structural Ablation (3 Seeds, mean ± SD)",
    ))

    # 6. 3-Hyperparameter Sensitivity
    hp_path = RES_DIR / "hyperparam_sensitivity.csv"
    if hp_path.exists():
        hp = pd.read_csv(hp_path)
        hp_agg = hp.groupby(["param", "value"], sort=False)[
            ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq"]
        ].mean().reset_index()
        sections.append(_fmt_md(
            hp_agg,
            ["param", "value", "knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq"],
            "6. 3-Hyperparameter 1-Factor Sensitivity (3-Trajectory Mean: paul15, pancreas, bonemarrow; seed=42)",
        ))

    # 7. K+1 Extra-Rank Fairness Audit
    k1_seed_path = RES_DIR / "fairness_kplus1_by_seed.csv"
    k1_path = RES_DIR / "fairness_kplus1_audit.csv"
    if k1_seed_path.exists():
        k1_df = pd.read_csv(k1_seed_path)
        sections.append(_fmt_mean_std_table(
            k1_df, ["dataset", "model", "rank_used"],
            ["knn_pres", "geodesic_r", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "cos_mean", "cos_min", "collapsed"],
            "7. K+1 Extra-Rank Fairness Audit (scManifold-NMF K+b vs Competitors K+1; 3 Seeds mean ± SD, pbmc68k seed=42)",
        ))
    elif k1_path.exists():
        sections.append(_fmt_md(
            pd.read_csv(k1_path),
            ["dataset", "model", "rank_used", "knn_pres", "geodesic_r", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "cos_mean", "cos_min", "collapsed"],
            "7. K+1 Extra-Rank Fairness Audit (scManifold-NMF K+b vs Competitors K+1)",
        ))

    # 8. Prox-KKT Depth T Sensitivity
    if (RES_DIR / "kkt_depth_T_sensitivity.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "kkt_depth_T_sensitivity.csv"),
            ["dataset", "T_kkt", "knn_pres", "geodesic_r", "c_dpt_rho", "test_mse", "offdiag_cos", "ora_uniq", "cos_mean", "train_s"],
            "8. Unrolled Prox-KKT Depth Sensitivity (T in {0, 1, 2, 4, 6}; seed=42 / sim seed=100)",
        ))

    # 9. Unsupervised Rank K Selection Guide
    if (RES_DIR / "rank_selection_K_guide.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "rank_selection_K_guide.csv"),
            ["dataset", "K", "val_mse", "j50_stability", "cos_stability", "offdiag_cos", "ora_dup", "knn_pres", "ora_uniq"],
            "9. Unsupervised Rank K Selection Guide (seeds 42 & 43)",
        ))

    # 10. Dual-Protocol Coordinate Fairness Audit
    if (RES_DIR / "fairness_dual_protocol_audit.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "fairness_dual_protocol_audit.csv"),
            ["dataset", "protocol", "model", "knn_pres", "trust", "geodesic_r", "c_dpt_rho"],
            "10. Dual-Protocol Coordinate Fairness Audit (Spherical_L2 vs Native_Raw; seed=42 / sim seed=100)",
        ))

    # 11. Single-Thread CPU CSR Scalability (Engineering Property)
    if (RES_DIR / "scalability_csr_cpu.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "scalability_csr_cpu.csv"),
            ["model", "n_50k_median_s", "n_50k_iqr_s", "n_1m_median_s", "n_1m_iqr_s", "speedup_vs_ours"],
            "11. Inductive Engineering Property — Single-Thread CPU Sparse CSR OOS Timing (pbmc68k)",
        ))

    OUT_MD.write_text("\n".join(sections), encoding="utf-8")
    print(f"[OK] Rendered publication summary tables -> {OUT_MD}")


if __name__ == "__main__":
    main()
