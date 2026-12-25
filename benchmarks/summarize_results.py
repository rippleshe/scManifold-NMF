"""Render all active CSV outputs in results/ into one unified, conflict-free SUMMARY_TABLES.md.

Table Layout (Tables 1-23; zero runtime-speed hype, zero 3-seed vs 5-seed conflict):
  Part I   (Tables 1-4):   Core 5-seed benchmarks, stage-block bootstrap bio validation & 8-donor CV (E7-E8)
  Part II  (Tables 5-10):  First-principles mechanism & boundary audits (E1-E6, 10-seed & 5-seed)
  Part III (Tables 11-17): Zero-PCA HVG geometry, 2x2 fairness, H-axis & TF/marker specificity,
                           sensitivity, 5-seed rank-K guide & baseline fairness controls.
  Part IV  (Tables 18-23): P0 Mechanism Isolation & Fairness Controls (4-way basal, NN-AE/MLP-AE/Inductive GNMF,
                           5-seed Pareto frontier, rotation-invariant subspace recovery, 5-seed zero-PCA HVG)
                           & P1 External Biological Validation (Szabo 2019, Haber 2017, Pancreas E12.5-E15.5).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_MD = RES_DIR / "SUMMARY_TABLES.md"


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
) -> str:
    if df is None or len(df) == 0:
        return f"## {title}\n\n*(Pending)*\n"
    keep_m = [c for c in metric_cols if c in df.columns]
    grouped = df.groupby(group_cols, sort=False)
    means = grouped[keep_m].mean()
    stds = grouped[keep_m].std(ddof=1).fillna(0.0)

    out = means.index.to_frame(index=False)
    for col in keep_m:
        vals = []
        for m, s in zip(means[col].values, stds[col].values):
            if np.isnan(m):
                vals.append("—")
            elif col in ("ora_uniq", "ora_fix_uniq", "ora_theme_uniq"):
                vals.append(f"{m:.1f} ± {s:.1f}")
            elif col in ("hk_contam_ge4",):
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


def main() -> None:
    sections: list[str] = [
        "# `scManifold-NMF` — Unified Benchmark & First-Principles Audit Tables\n",
        "> Canonical multi-seed summary (5 seeds `42–46` real / `100–104` synthetic; 10 seeds for E1–E2 mechanisms; 8 independent donors for E8 Kang2018 CV). All models train strictly on training splits with zero validation/test leakage.\n",
    ]

    r5 = pd.read_csv(RES_DIR / "real_by_seed_5s.csv") if (RES_DIR / "real_by_seed_5s.csv").exists() else None
    r3_sum = pd.read_csv(RES_DIR / "real_summary.csv") if (RES_DIR / "real_summary.csv").exists() else None
    s5 = pd.read_csv(RES_DIR / "sim_by_seed_5s.csv") if (RES_DIR / "sim_by_seed_5s.csv").exists() else None

    # =========================================================================
    # PART I: CORE 5-SEED BENCHMARKS & 8-DONOR STRATIFIED CV (Tables 1-4)
    # =========================================================================
    if r5 is not None:
        rt5 = r5[r5["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        t3_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_fix_uniq"]
        t3_m = rt5.groupby(["dataset", "model"], sort=False)[t3_cols].mean().groupby("model", sort=False).mean().reset_index()
        if r3_sum is not None:
            st_t3 = r3_sum[r3_sum["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby("model", sort=False)[["j50", "cos_stab"]].mean().reset_index()
            st_t3 = st_t3.rename(columns={"j50": "j50_3s", "cos_stab": "cos_stab_3s"})
            t3_m = t3_m.merge(st_t3, on="model", how="left")
        sections.append(_fmt_md(t3_m, list(t3_m.columns), "1a. 5-Seed Macro Mean — 3 Continuous Developmental Trajectories (paul15, pancreas, bonemarrow; seeds 42–46)"))

        a5_cols = ["knn_pres", "geodesic_r", "oos_knn_acc", "offdiag_cos", "hk_contam_ge4", "ora_fix_uniq"]
        a5_m = r5.groupby(["dataset", "model"], sort=False)[a5_cols].mean().groupby("model", sort=False).mean().reset_index()
        if r3_sum is not None:
            st_a5 = r3_sum.groupby("model", sort=False)[["j50", "cos_stab"]].mean().reset_index()
            st_a5 = st_a5.rename(columns={"j50": "j50_3s", "cos_stab": "cos_stab_3s"})
            a5_m = a5_m.merge(st_a5, on="model", how="left")
        sections.append(_fmt_md(a5_m, list(a5_m.columns), "1b. 5-Seed Macro Mean — All 5 Core Real Single-Cell Benchmarks (seeds 42–46)"))

    if s5 is not None:
        s5_cols = ["knn_pres", "geodesic_r", "cos_mean", "cos_min", "collapsed"]
        s5_m = s5.groupby(["dataset", "model"], sort=False)[s5_cols].mean().groupby("model", sort=False).mean().reset_index()
        sections.append(_fmt_md(s5_m, list(s5_m.columns), "1c. 5-Seed Macro Mean — All 4 NB Synthetic Continuous-Manifold Benchmarks (seeds 100–104)"))

        sections.append(_fmt_mean_std_table(
            s5, ["dataset", "model"],
            ["knn_pres", "geodesic_r", "knn_t_r2", "cos_mean", "cos_min", "collapsed"],
            "2a. 4 NB Synthetic Continuous-Manifold Benchmarks — Per-Dataset Breakdown (5 Seeds, mean ± SD)",
        ))

    if r5 is not None:
        sections.append(_fmt_mean_std_table(
            r5, ["dataset", "model"],
            ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_knn_acc", "offdiag_cos", "hk_contam_ge4", "ora_fix_uniq"],
            "2b. 5 Core Real Single-Cell Benchmarks — Per-Dataset Breakdown (5 Seeds, mean ± SD)",
        ))

    if (RES_DIR / "bio_5seed_cluster_block_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "bio_5seed_cluster_block_summary.csv"),
            ["task", "model", "r2_mean", "r2_std", "cluster_block_ci_lo_mean", "cluster_block_ci_hi_mean", "spearman_rho_mean"],
            "3. PCA-Free Biological Validation with Stage/Cluster-Level Block Bootstrap 95% CI (5 Seeds: Pancreas S/G2M & BoneMarrow Palantir)",
        ))

    if (RES_DIR / "e8_kang_8donor_stats_summary.csv").exists():
        df_d8 = pd.read_csv(RES_DIR / "e8_kang_8donor_stats_summary.csv").copy()
        for pc in ("donor_wilcoxon_p_vs_ours", "donor_wilcoxon_q_vs_ours"):
            if pc in df_d8.columns:
                df_d8[pc] = df_d8[pc].apply(lambda x: "—" if pd.isna(x) else f"{float(x):.4f}")
        sections.append(_fmt_md(
            df_d8,
            ["metric", "model", "n_donors", "donor_mean", "donor_sd", "donor_median", "donor_iqr", "donor_boot_ci_lo", "donor_boot_ci_hi", "donor_wilcoxon_p_vs_ours", "donor_wilcoxon_q_vs_ours"],
            "4a. E8 Kang2018 4-Fold Leave-Two-Donors-Out CV (All 8 Independent Biological Donors, Zero HVG Leakage)",
        ))

    if r5 is not None and "ifn_auc" in r5.columns:
        kang5 = r5[(r5["dataset"] == "kang2018_donor") & (r5["model"] != "PCA")]
        sections.append(_fmt_mean_std_table(
            kang5, ["model"],
            ["ifn_auc", "ifn_ct_eta2", "knn_pres", "geodesic_r", "offdiag_cos", "ora_fix_uniq"],
            "4b. Kang2018 Main Holdout Split (Unseen Donors 101 & 107, 5 Seeds, mean ± SD)",
        ))

    # =========================================================================
    # PART II: FIRST-PRINCIPLES MECHANISM & BOUNDARY AUDITS (Tables 5-10)
    # =========================================================================
    if (RES_DIR / "e1a_fixed_decoder_by_seed.csv").exists():
        df_e1a = pd.read_csv(RES_DIR / "e1a_fixed_decoder_by_seed.csv")
        t3_e1a = df_e1a[df_e1a["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        sections.append(_fmt_mean_std_table(
            t3_e1a, ["projection"],
            ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "test_mse"],
            "5a. E1a Fixed-Decoder Projection Control — 3-Trajectory Macro Mean (10 Seeds, exact same H & b)",
        ))
        sections.append(_fmt_mean_std_table(
            df_e1a, ["dataset", "projection"],
            ["knn_pres", "geodesic_r", "c_dpt_rho", "test_mse"],
            "5b. E1a Fixed-Decoder Projection Control — Per-Dataset Breakdown (10 Seeds, mean ± SD)",
        ))

    if (RES_DIR / "e1_e2_ablation_10seeds_summary.csv").exists():
        df_e12s = pd.read_csv(RES_DIR / "e1_e2_ablation_10seeds_summary.csv")
        t3_12 = df_e12s[df_e12s["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        cols_12 = ["knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq", "test_mse", "j50_10seed", "cos_stab_10seed"]
        agg_12 = t3_12.groupby("variant", sort=False)[[c for c in cols_12 if c in t3_12.columns]].mean().reset_index()
        hk_12 = df_e12s[df_e12s["dataset"] == "sim_realspan_hk"][["variant", "cos_mean", "cos_min", "collapsed"]]
        agg_12 = agg_12.merge(hk_12, on="variant", how="left")
        sections.append(_fmt_md(
            agg_12, list(agg_12.columns),
            "6a. E1b & E2 10-Seed Mechanism Disentanglement & Structural Ablation — 3-Trajectory Mean + High-HK Synthetic",
        ))
        kang_e2 = df_e12s[df_e12s["dataset"] == "kang2018_donor"]
        if len(kang_e2):
            sections.append(_fmt_md(
                kang_e2,
                ["variant", "knn_pres", "geodesic_r", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq", "ifn_auc", "ifn_ct_eta2", "ambient_h_mass_frac", "test_mse"],
                "6b. E2 Kang2018 Cross-Donor Basal Comparison (Closed-Form b* Default vs MU Basal vs w/o Basal, 5 Seeds)",
            ))

    if (RES_DIR / "e2_basal_mu_vs_closedform_detail.csv").exists():
        df_e2d = pd.read_csv(RES_DIR / "e2_basal_mu_vs_closedform_detail.csv")
        e2d_agg = df_e2d.groupby("dataset", sort=False)[
            ["b_cos_mu_vs_cf", "b_rel_l2_diff", "h_cos_mu_vs_cf", "b_zero_frac_cf", "basal_obj_mu", "basal_obj_cf"]
        ].mean().reset_index()
        sections.append(_fmt_md(
            e2d_agg, list(e2d_agg.columns),
            "6c. E2 Direct Alignment Between Multiplicative Update (b_mu) and Exact Closed-Form Ridge Solution (b*)",
        ))

    if (RES_DIR / "e3_alpha_bg_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e3_alpha_bg_summary.csv"),
            ["alpha_bg", "model", "cos_mean", "cos_min", "collapsed", "geodesic_r", "h_hk_mass", "b_hk_mass", "b_hk_spearman"],
            "7. E3 Constitutive Background Strength Sweep (alpha in {0.00..0.50}, 5 Seeds)",
        ))

    if (RES_DIR / "e4_heterogeneous_contam_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e4_heterogeneous_contam_summary.csv"),
            ["regime", "realized_rho_cv", "model", "cos_mean", "cos_min", "collapsed", "geodesic_r", "h_hk_mass"],
            "8. E4 Cell-to-Cell Heterogeneous Contamination & Lineage-Skew Stress Test (mean rho=0.22, 5 Seeds)",
        ))

    if (RES_DIR / "e5a_low_dispersion_synthetic_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e5a_low_dispersion_synthetic_summary.csv"),
            ["broad_floor", "config", "p9_median_r_disp", "p9_b_absorb_ratio", "p9_h_cos", "p9_dyn_spearman", "all_cos_mean", "collapsed"],
            "9a. E5a Synthetic Broad/Low-Dispersion Real Biological Program Stress Test (5 Seeds)",
        ))
    if (RES_DIR / "e5b_real_basal_composition_audit.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e5b_real_basal_composition_audit.csv"),
            ["dataset", "top50_b_hk_or_oxphos_cnt", "top50_b_ectopic_ambient_cnt", "top50_b_other_broad_bio_cnt", "top50_b_median_r_disp", "top50_b_median_absorb_ratio", "top50_other_fg_dyn_r2_median", "top50_all_fg_dyn_r2_median"],
            "9b. E5b Real-Data Top-50 Basal Gene Composition & Foreground Dynamic Variance Retention",
        ))
    if (RES_DIR / "e5c_kang_stimonly_boundary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e5c_kang_stimonly_boundary.csv"),
            ["cohort", "n_cells", "ifn_median_r_disp", "ifn_median_b_absorb_ratio", "ifn_mean_b_val", "ifn_mean_x_val", "ifn_max_h_mass_single_prog"],
            "9c. E5c Real-Data Assumption Boundary: Kang2018 Ctrl+Stim (Dynamic IFN) vs Stim-Only (Spatially Constant IFN)",
        ))

    if (RES_DIR / "e6a_rawcount_spikein_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e6a_rawcount_spikein_summary.csv"),
            ["dataset", "rho_ambient", "model", "h_cos_vs_clean", "b_sum", "delta_b_sum", "b_vs_raw_soup_spearman", "delta_b_vs_logsoup_pearson", "bio_metric_1", "bio_metric_2"],
            "10a. E6a Physical Raw-UMI Ambient Soup Spike-In (Pancreas S/G2M R^2 & Kang2018 IFN AUC/eta^2, 3 Seeds)",
        ))
    if (RES_DIR / "e6b_real_basal_decomposition.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e6b_real_basal_decomposition.csv"),
            ["dataset", "b_vs_raw_soup_spearman_all2000", "b_vs_raw_soup_spearman_low_r", "b_mass_frac_hk_ribosomal_oxphos", "b_mass_frac_known_ectopic_ambient", "b_mass_frac_other_low_disp_genes"],
            "10b. E6b Zero-Spike-In Real-Data Basal Mass Decomposition (Housekeeping vs Ectopic Ambient vs Other Low-Dispersion)",
        ))

    # =========================================================================
    # PART III: GEOMETRY, FAIRNESS, REGULATORY QUALITY & SENSITIVITY (Tables 11-17)
    # =========================================================================
    if (RES_DIR / "nonpca_hvg_geometry.csv").exists():
        df_np = pd.read_csv(RES_DIR / "nonpca_hvg_geometry.csv")
        np_t3 = df_np[df_np["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby(["model", "coord_protocol"], sort=False)[["hvg_knn_pres", "hvg_geodesic_r"]].mean().reset_index()
        sections.append(_fmt_md(np_t3, list(np_t3.columns), "11a. Zero-PCA Full-2000-HVG Cosine Manifold Geometry — 3-Trajectory Mean (seed=42)"))
        sections.append(_fmt_md(df_np, ["dataset", "model", "coord_protocol", "hvg_knn_pres", "hvg_geodesic_r"], "11b. Zero-PCA Full-2000-HVG Cosine Manifold Geometry — Per-Dataset Breakdown"))

    if (RES_DIR / "fairness_ref_space_matrix.csv").exists():
        df_rm = pd.read_csv(RES_DIR / "fairness_ref_space_matrix.csv")
        rm_cols = ["knn_pres", "trust", "geodesic_r", "c_dpt_rho"]
        rm_t3 = df_rm[df_rm["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby(["ref_space", "coord_protocol", "model"], sort=False)[rm_cols].mean().reset_index()
        sections.append(_fmt_md(rm_t3, ["ref_space", "coord_protocol", "model"] + rm_cols, "12a. 2x2 Reference-Space x Coordinate-Protocol Fairness Matrix — 3-Trajectory Mean"))
        rm_k = df_rm[df_rm["dataset"] == "kang2018_donor"]
        if len(rm_k):
            sections.append(_fmt_md(rm_k, ["ref_space", "coord_protocol", "model", "knn_pres", "trust", "geodesic_r"], "12b. 2x2 Reference-Space x Coordinate-Protocol Fairness Matrix — Kang2018"))
    if (RES_DIR / "oos_macro_f1_all5.csv").exists():
        df_f1 = pd.read_csv(RES_DIR / "oos_macro_f1_all5.csv")
        f1_agg = df_f1.groupby(["model", "coord_protocol"], sort=False)[["oos_knn_acc", "oos_macro_f1"]].mean().reset_index()
        sections.append(_fmt_md(f1_agg, ["model", "coord_protocol", "oos_knn_acc", "oos_macro_f1"], "12c. Out-of-Sample Accuracy & Macro-F1 (All 5 Real Datasets Mean, seed=42)"))

    if (RES_DIR / "fairness_h_axis_by_seed_5s.csv").exists():
        h5 = pd.read_csv(RES_DIR / "fairness_h_axis_by_seed_5s.csv")
        hc = ["offdiag_cos", "hk_contam_ge4", "ora_uniq", "ora_fix_uniq", "ora_fix_dup"]
        h5_t3 = h5[h5["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby(["dataset", "model"], sort=False)[hc].mean().groupby("model", sort=False).mean().reset_index()
        sections.append(_fmt_md(h5_t3, ["model"] + hc, "13a. 5-Seed H-Axis Dual-Protocol Audit — 3-Trajectory Mean (Physical vs Native Scores)"))
        h5_a5 = h5.groupby(["dataset", "model"], sort=False)[hc].mean().groupby("model", sort=False).mean().reset_index()
        sections.append(_fmt_md(h5_a5, ["model"] + hc, "13b. 5-Seed H-Axis Dual-Protocol Audit — All 5 Real Datasets Mean"))

    if (RES_DIR / "fairness_enrichment_guardrails.csv").exists():
        df_enr = pd.read_csv(RES_DIR / "fairness_enrichment_guardrails.csv")
        e_cols = ["ora_fix_uniq", "ora_strict_uniq", "ora_theme_uniq", "ora_strict_theme_uniq", "rankfree_uniq", "rankfree_theme_uniq"]
        enr_a5 = df_enr.groupby("model", sort=False)[e_cols].mean().reset_index()
        sections.append(_fmt_md(enr_a5, ["model"] + e_cols, "13c. Enrichment Redundancy Collapse & Rank-Free Sensitivity — All 5 Real Datasets Mean (GO-DAG Themes & MWU)"))
    if (RES_DIR / "pathway_background_coverage.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "pathway_background_coverage.csv"),
            ["dataset", "n_hvg", "GO_BP_cov_frac", "Reactome_cov_frac", "Hallmark_cov_frac", "union_pw_cov_frac", "CollecTRI_cov_frac"],
            "13d. Pathway & Regulon Background Universe Mapping Coverage (2,000 HVGs per Dataset)",
        ))

    if (RES_DIR / "case_studies" / "collectri_tf_all_human.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "case_studies" / "collectri_tf_all_human.csv"),
            ["dataset", "model", "tf_uniq", "tf_dup", "top_tfs"],
            "14a. Independent CollecTRI Master-TF Regulon Validation Across All 3 Human Datasets",
        ))
    if (RES_DIR / "canonical_marker_specificity.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "canonical_marker_specificity.csv"),
            ["dataset", "model", "markers_found", "markers_in_top30", "unique_1to1_markers", "mean_max_share"],
            "14b. Canonical Lineage & Cycle Marker 1-to-1 Program Specificity (Pancreas & Paul15)",
        ))

    if (RES_DIR / "hyperparam_sensitivity.csv").exists():
        hp = pd.read_csv(RES_DIR / "hyperparam_sensitivity.csv")
        hp_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_fix_uniq"]
        hp_agg = hp.groupby(["param", "value"], sort=False)[hp_cols].mean().reset_index()
        sections.append(_fmt_md(hp_agg, ["param", "value"] + hp_cols, "15a. Core 3-Hyperparameter 16x Sensitivity (3-Trajectory Mean, seed=42)"))
    if (RES_DIR / "secondary_hyperparam_audit.csv").exists():
        sec = pd.read_csv(RES_DIR / "secondary_hyperparam_audit.csv")
        sec_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq"]
        sec_agg = sec.groupby(["param", "value"], sort=False)[sec_cols].mean().reset_index()
        sections.append(_fmt_md(sec_agg, ["param", "value"] + sec_cols, "15b. Secondary Structural & Schedule Constants Sensitivity (3-Trajectory Mean, seed=42)"))

    if (RES_DIR / "e7_rank_k_5seed_guide.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e7_rank_k_5seed_guide.csv"),
            ["dataset", "K", "val_mse_mean", "val_mse_sd", "j50_5seed", "cos_stab_5seed", "offdiag_cos_mean", "knn_pres_mean", "geodesic_r_mean"],
            "16a. 5-Seed Unsupervised Rank K Selection Guide (Paul15, Pancreas, BoneMarrow, Kang2018)",
        ))
    if (RES_DIR / "e7_rank_k_method_robustness.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e7_rank_k_method_robustness.csv"),
            ["dataset", "K", "model", "knn_pres", "geodesic_r", "offdiag_cos", "ora_theme_uniq"],
            "16b. Multi-Rank Comparison Stability Across K in {8, 10, 12, 16}",
        ))

    if (RES_DIR / "fairness_kplus1_by_seed.csv").exists():
        sections.append(_fmt_mean_std_table(
            pd.read_csv(RES_DIR / "fairness_kplus1_by_seed.csv"), ["dataset", "model", "rank_used"],
            ["knn_pres", "geodesic_r", "offdiag_cos", "hk_contam_ge4", "ora_fix_uniq", "cos_mean", "collapsed"],
            "17a. K+1 Extra-Rank Fairness Check (scManifold-NMF K+b vs Competitors K+1)",
        ))
    if (RES_DIR / "fairness_gnmf_isolation.csv").exists():
        df_gi = pd.read_csv(RES_DIR / "fairness_gnmf_isolation.csv")
        gi_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq"]
        sections.append(_fmt_md(df_gi.groupby("variant", sort=False)[gi_cols].mean().reset_index(), ["variant"] + gi_cols, "17b. GNMF Graph-Weight Sweep & Same Zero-PCA 2-Pass Graph Isolation"))
    if (RES_DIR / "fairness_budget_convergence.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "fairness_budget_convergence.csv"),
            ["dataset", "model", "n_iters_or_epochs", "converged", "coord_protocol", "knn_pres", "geodesic_r", "offdiag_cos", "ora_theme_uniq", "ifn_auc", "ifn_ct_eta2"],
            "17c. Baseline Training-Budget & Convergence Parity (LDVAE 250 vs 400 Epochs & scHPF max_iter=500)",
        ))
    if (RES_DIR / "fairness_scpnmf_init_by_seed.csv").exists():
        sections.append(_fmt_mean_std_table(
            pd.read_csv(RES_DIR / "fairness_scpnmf_init_by_seed.csv"), ["dataset", "init_method"],
            ["knn_pres", "geodesic_r", "cos_mean", "cos_min", "collapsed"],
            "17d. Euclidean PNMF Initialization Sensitivity on 4 Synthetic Benchmarks",
        ))
    if (RES_DIR / "graph_twopass_by_seed.csv").exists():
        sections.append(_fmt_mean_std_table(
            pd.read_csv(RES_DIR / "graph_twopass_by_seed.csv"), ["dataset", "graph_variant"],
            ["knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "ora_fix_uniq"],
            "17e. Zero-PCA Graph 1-Pass vs 2-Pass Self-Denoising Micro-Ablation",
        ))
    if (RES_DIR / "kkt_depth_T_sensitivity.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "kkt_depth_T_sensitivity.csv"),
            ["dataset", "T_kkt", "knn_pres", "geodesic_r", "c_dpt_rho", "test_mse", "offdiag_cos", "ora_fix_uniq", "cos_mean"],
            "17f. Unrolled Prox-KKT Depth T Sensitivity (T in {0, 1, 2, 4, 6})",
        ))

    # =========================================================================
    # PART IV: P0 ISOLATION/FAIRNESS & P1 EXTERNAL BIOLOGICAL VALIDATION (Tables 18-23)
    # =========================================================================
    if (RES_DIR / "p0b_basal_4way_summary.csv").exists():
        p0b = pd.read_csv(RES_DIR / "p0b_basal_4way_summary.csv")
        t3b = p0b[p0b["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        b_cols = ["knn_pres", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq", "b_hk_mass_frac", "b_zero_frac", "b_mean_absorb", "test_mse"]
        sections.append(_fmt_md(
            t3b.groupby("variant", sort=False)[b_cols].mean().reset_index(),
            ["variant"] + b_cols,
            "18a. P0-B 4-Way Basal Necessity Isolation — 3-Trajectory Mean (5 Seeds)",
        ))
        sections.append(_fmt_md(
            p0b[p0b["dataset"] == "sim_realspan_hk"],
            ["variant", "knn_pres", "pca_geodesic_r", "cos_mean", "cos_min", "collapsed", "b_zero_frac", "b_mean_absorb", "test_mse"],
            "18b. P0-B 4-Way Basal Necessity Isolation — High-HK Synthetic (5 Seeds)",
        ))
    if (RES_DIR / "p0b_basal_4way_kang8donor_stats.csv").exists():
        p0bk = pd.read_csv(RES_DIR / "p0b_basal_4way_kang8donor_stats.csv")
        sections.append(_fmt_md(
            p0bk,
            ["metric", "variant", "donor_mean", "donor_sd", "donor_median", "donor_boot_ci_lo", "donor_boot_ci_hi", "wilcoxon_p_vs_ours", "wilcoxon_q_vs_ours"],
            "18c. P0-B 4-Way Basal Necessity Isolation — Kang2018 8-Donor Cross-Validation",
        ))

    if (RES_DIR / "p0e_inductive_controls_summary.csv").exists():
        p0e = pd.read_csv(RES_DIR / "p0e_inductive_controls_summary.csv")
        t3e = p0e[p0e["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        e_cols = ["knn_pres", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos", "ora_theme_uniq", "test_mse", "j50_5seed", "cos_stab_5seed"]
        sections.append(_fmt_md(
            t3e.groupby("variant", sort=False)[e_cols].mean().reset_index(),
            ["variant"] + e_cols,
            "19a. P0-E Matched-Capacity NN-AE, 2-Layer NN-MLP-AE, Unrolled-NMF & Inductive GNMF — 3-Trajectory Mean (5 Seeds)",
        ))
        sections.append(_fmt_md(
            p0e[p0e["dataset"] == "sim_realspan_hk"],
            ["variant", "knn_pres", "pca_geodesic_r", "cos_mean", "cos_min", "collapsed", "test_mse"],
            "19b. P0-E Inductive Encoder Controls — High-HK Synthetic (5 Seeds)",
        ))
    if (RES_DIR / "p0e_inductive_controls_kang8donor_stats.csv").exists():
        p0ek = pd.read_csv(RES_DIR / "p0e_inductive_controls_kang8donor_stats.csv")
        sections.append(_fmt_md(
            p0ek,
            ["metric", "variant", "donor_mean", "donor_sd", "donor_median", "wilcoxon_p_vs_ours", "wilcoxon_q_vs_ours"],
            "19c. P0-E Inductive Encoder Controls — Kang2018 8-Donor Cross-Validation",
        ))

    if (RES_DIR / "p0p_pareto_frontier_5s.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "p0p_pareto_frontier_5s.csv"),
            ["sweep", "label", "knn_pres", "pca_geodesic_r", "hvg_geodesic_r", "offdiag_cos", "test_mse", "j50_5seed", "cos_stab_5seed"],
            "20. P0-P 5-Seed Pareto Trade-Off Frontier Across gamma, T, and beta (3-Trajectory Mean)",
        ))

    if (RES_DIR / "p0f_synthetic_subspace_fairness_5s.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "p0f_synthetic_subspace_fairness_5s.csv"),
            ["model", "nonneg_cos_mean", "nonneg_unaligned", "subspace_r2_c", "subspace_cca_c", "signed_h_corr_mean", "signed_h_corr_min"],
            "21a. P0-F1 Synthetic Fairness: Non-Negative Part Identifiability vs Rotation-Invariant Subspace Recovery (4 Synthetics x 5 Seeds)",
        ))
    if (RES_DIR / "p0f_nonpca_hvg_geometry_by_seed_5s.csv").exists():
        df_h5 = pd.read_csv(RES_DIR / "p0f_nonpca_hvg_geometry_by_seed_5s.csv")
        t3_h5 = df_h5[df_h5["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        h5_agg = t3_h5.groupby(["dataset", "model", "coord_protocol"], sort=False)[["hvg_knn_pres", "hvg_geodesic_r"]].mean().groupby(["model", "coord_protocol"], sort=False).mean().reset_index()
        sections.append(_fmt_md(
            h5_agg,
            ["model", "coord_protocol", "hvg_knn_pres", "hvg_geodesic_r"],
            "21b. P0-F2 5-Seed Zero-PCA Full-2000-HVG Geodesic Geometry — 3-Trajectory Macro Mean",
        ))
        sections.append(_fmt_mean_std_table(
            df_h5, ["dataset", "model", "coord_protocol"],
            ["hvg_knn_pres", "hvg_geodesic_r"],
            "21c. P0-F2 5-Seed Zero-PCA Full-2000-HVG Geodesic Geometry — Per-Dataset Breakdown (mean ± SD)",
        ))

    if (RES_DIR / "p1_szabo2019_by_fold_seed.csv").exists():
        df_sz = pd.read_csv(RES_DIR / "p1_szabo2019_by_fold_seed.csv")
        sections.append(_fmt_mean_std_table(
            df_sz, ["model"],
            ["act_auc", "act_tissue_eta2_4org", "act_tissue_eta2_3org_single_donor", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos", "oos_tissue_macro_f1"],
            "22a. P1-1 External Validation — GSE126030 (Szabo 2019, 4 Donors x 4 Organs x anti-CD3/CD28, 2-Fold CV x 3 Seeds)",
        ))
    if (RES_DIR / "p1_haber2017_by_seed.csv").exists():
        df_hb = pd.read_csv(RES_DIR / "p1_haber2017_by_seed.csv")
        sections.append(_fmt_mean_std_table(
            df_hb, ["model"],
            ["infect_auc", "infect_lineage_eta2", "salm_auc", "salm_lineage_eta2", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos", "oos_lineage_macro_f1"],
            "22b. P1-2 External Validation — GSE92332 (Haber 2017, Mouse Intestinal Epithelium Pathogen Infection, Mouse-Batch Holdout, 5 Seeds)",
        ))
    if (RES_DIR / "p1_pancreas_e12_e15_by_seed.csv").exists():
        df_pe = pd.read_csv(RES_DIR / "p1_pancreas_e12_e15_by_seed.csv")
        sections.append(_fmt_mean_std_table(
            df_pe, ["model"],
            ["day_r2", "day_spearman", "day_mae", "day_macro_f1", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos"],
            "23. P1-3 External Validation — GSE132188 Real Physical Embryonic Days (E12.5–E15.5, Zero Pseudotime Circularity, 5 Seeds)",
        ))

    OUT_MD.write_text("\n".join(sections), encoding="utf-8")
    print(f"[OK] Rendered unified conflict-free summary tables -> {OUT_MD}")


if __name__ == "__main__":
    main()
