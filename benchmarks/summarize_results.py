"""将 results/ 下全部实测 CSV 汇总渲染为统一、纯中文、无口径冲突的 docs/05_全量实验结果汇总.md。

布局（表 1–23；零运行速度宣传，统一五种子统计口径，无 3 种子/单种子混用）：
  第一部分（表 1–4）：统一五种子核心真实与合成基准、分层测试细胞自助生物外推、Kang2018 八供体四折交叉验证
  第二部分（表 5–10）：第一性原理机制拆解与本底边界压力测试（E1–E6，十种子消融统一采用池化 BH 去冗余主题）
  第三部分（表 11–17）：零 PCA 全 HVG 几何、参考空间公平矩阵、双口径字典、CollecTRI 调控子、五种子连续标志、敏感性与无监督选秩
  第四部分（表 18–23）：P0 机制隔离与 Pareto 前沿、P1 三套官方 NCBI GEO 原始计数外部队列（含 GSE132188 线性岭探针与分层 CI）
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_MD = ROOT / "docs" / "05_全量实验结果汇总.md"

MODEL_ORDER_CORE = [
    "scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD",
    "LDVAE", "LDVAE (Spherical_L2)", "PCA", "PCA (Spherical_L2)",
]


def _order_models(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    if col not in df.columns:
        return df
    rank = {m: i for i, m in enumerate(MODEL_ORDER_CORE)}
    out = df.copy()
    out["_ord"] = out[col].map(lambda x: rank.get(str(x), 999))
    return out.sort_values("_ord", kind="stable").drop(columns=["_ord"]).reset_index(drop=True)


def _fmt_md(df: pd.DataFrame, cols: list[str], title: str, rename: dict[str, str] | None = None) -> str:
    keep = [c for c in cols if c in df.columns]
    if not keep or len(df) == 0:
        return f"## {title}\n\n*（暂无数据）*\n"
    sub = df[keep].copy()
    for c in sub.columns:
        if pd.api.types.is_float_dtype(sub[c]):
            if c in ("ora_theme_uniq", "ora_or_uniq", "ora_fix_uniq", "ora_uniq", "dead_factors"):
                sub[c] = sub[c].apply(lambda x: "—" if pd.isna(x) else f"{x:.1f}" if c != "dead_factors" else f"{x:.2f}")
            else:
                sub[c] = sub[c].apply(lambda x: "—" if pd.isna(x) else f"{x:.4f}")
        else:
            sub[c] = sub[c].apply(lambda x: "—" if pd.isna(x) else str(x))
    if rename:
        sub = sub.rename(columns={k: v for k, v in rename.items() if k in sub.columns})
    header = "| " + " | ".join(sub.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
    rows = ["| " + " | ".join(r) + " |" for r in sub.itertuples(index=False, name=None)]
    return f"## {title}\n\n" + "\n".join([header, sep] + rows) + "\n"


def _fmt_mean_std_table(
    df: pd.DataFrame | None,
    group_cols: list[str],
    metric_cols: list[str],
    title: str,
    rename: dict[str, str] | None = None,
) -> str:
    if df is None or len(df) == 0:
        return f"## {title}\n\n*（暂无数据）*\n"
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
            elif col in ("ora_uniq", "ora_fix_uniq", "ora_theme_uniq", "ora_or_uniq"):
                vals.append(f"{m:.1f} ± {s:.1f}")
            elif col in ("hk_contam_ge4", "dead_factors"):
                vals.append(f"{m:.2f} ± {s:.2f}")
            else:
                vals.append(f"{m:.4f} ± {s:.4f}")
        out[col] = vals
    return _fmt_md(out, list(out.columns), title, rename=rename)


def main() -> None:
    sections: list[str] = [
        "# 05：全量实验结果汇总（统一五种子与机制审计表 1–23）\n",
        "> 本文件由 [summarize_results.py](../benchmarks/summarize_results.py) 直接从 `results/` 实测 CSV 自动渲染。全部核心真实基准与合成基准统一运行五组随机种子（真实 42–46，合成 100–104），结构消融运行十组种子（42–51 / 100–109），Kang2018 交叉验证覆盖全部 8 位留出供体。全部指标定义与文献溯源见 [04_双轴评估指标体系与文献溯源.md](04_双轴评估指标体系与文献溯源.md)。\n",
    ]

    v21_r = pd.read_csv(RES_DIR / "v21_real_5s.csv") if (RES_DIR / "v21_real_5s.csv").exists() else None
    v21_nat = pd.read_csv(RES_DIR / "v21_real_native_ora_5s.csv") if (RES_DIR / "v21_real_native_ora_5s.csv").exists() else None
    v21_st = pd.read_csv(RES_DIR / "v21_stability_5s.csv") if (RES_DIR / "v21_stability_5s.csv").exists() else None
    v21_syn_sum = pd.read_csv(RES_DIR / "v21_synthetic_summary_5s.csv") if (RES_DIR / "v21_synthetic_summary_5s.csv").exists() else None
    v21_syn_all = pd.read_csv(RES_DIR / "v21_synthetic_multithreshold_5s.csv") if (RES_DIR / "v21_synthetic_multithreshold_5s.csv").exists() else None
    r5_old = pd.read_csv(RES_DIR / "real_by_seed_5s.csv") if (RES_DIR / "real_by_seed_5s.csv").exists() else None

    # =========================================================================
    # 第一部分：统一五种子核心基准、分层生物外推与八供体交叉验证（表 1–4）
    # =========================================================================
    if v21_r is not None:
        mcols_1 = ["hvg_geodesic_r", "hvg_geo_spearman", "hvg_knn_pres", "hvg_trust", "knn_pres", "geodesic_r", "offdiag_cos", "ora_theme_uniq", "ora_prog_cov"]
        for lbl, dsets in (
            ("1a. 三条发育轨迹统一五种子宏观均值（Paul15、Pancreas、BoneMarrow；种子 42–46）", ["paul15", "pancreas", "bonemarrow"]),
            ("1b. 五套核心真实基准统一五种子宏观均值（另含 Kang2018 跨供体、PBMC68k；种子 42–46）", ["paul15", "pancreas", "bonemarrow", "kang2018_donor", "pbmc68k"]),
        ):
            sub = v21_r[v21_r["dataset"].isin(dsets)]
            agg = sub.groupby(["dataset", "model"], sort=False)[mcols_1].mean().groupby("model", sort=False).mean().reset_index()
            if v21_st is not None:
                st_m = v21_st[v21_st["dataset"].isin(dsets)].groupby("model", sort=False)[["j50", "cos_stab"]].mean().reset_index()
                agg = agg.merge(st_m, on="model", how="left")
            agg = _order_models(agg)
            sections.append(_fmt_md(
                agg, list(agg.columns), lbl,
                rename={
                    "model": "方法", "hvg_geodesic_r": "HVG 测地 r", "hvg_geo_spearman": "HVG 测地 ρ",
                    "hvg_knn_pres": "HVG 15-NN", "hvg_trust": "HVG Trust", "knn_pres": "PCA 15-NN",
                    "geodesic_r": "PCA 测地 r", "offdiag_cos": "平均串扰", "ora_theme_uniq": "去冗余主题",
                    "ora_prog_cov": "程序覆盖率", "j50": "五种子 J50", "cos_stab": "五种子余弦",
                },
            ))

        if v21_nat is not None:
            nat_rows = []
            for scope_lbl, dsets in (("三条发育轨迹", ["paul15", "pancreas", "bonemarrow"]), ("五套核心真实", ["paul15", "pancreas", "bonemarrow", "kang2018_donor", "pbmc68k"])):
                sub_n = v21_nat[v21_nat["dataset"].isin(dsets)]
                g_n = sub_n.groupby(["dataset", "model"], sort=False)[["offdiag_cos", "ora_theme_uniq", "ora_prog_cov", "ora_or_uniq"]].mean().groupby("model", sort=False).mean().reset_index()
                g_n.insert(0, "范围", scope_lbl)
                nat_rows.append(g_n)
            sections.append(_fmt_md(
                pd.concat(nat_rows, ignore_index=True),
                ["范围", "model", "offdiag_cos", "ora_theme_uniq", "ora_prog_cov", "ora_or_uniq"],
                "1b-附. cNMF 与 scHPF 原生基因得分统一五种子池化 BH 主题对照",
                rename={"model": "原生评分口径", "offdiag_cos": "平均串扰", "ora_theme_uniq": "去冗余主题", "ora_prog_cov": "程序覆盖率", "ora_or_uniq": "OR≥2 唯一通路"},
            ))

    if v21_syn_sum is not None:
        syn_macro = v21_syn_sum[v21_syn_sum["dataset"] == "ALL_4_SYNTH_MACRO"].copy()
        sections.append(_fmt_md(
            syn_macro,
            ["model", "knn_pres", "geodesic_r", "cos_mean", "cos_min", "dead_factors", "subspace_r2_c", "subspace_cca_c", "rec_ge_70", "rec_ge_75", "rec_ge_80", "rec_ge_85", "rec_ge_90"],
            "1c. 四套负二项合成流形五种子宏观均值、连续子空间恢复与多阈值恢复敏感性（种子 100–104）",
            rename={
                "model": "方法", "knn_pres": "局部近邻", "geodesic_r": "全局测地",
                "cos_mean": "字典均值 Cos", "cos_min": "最弱程序 Cos_min", "dead_factors": "死因子数",
                "subspace_r2_c": "子空间 R²", "subspace_cca_c": "SVD-CCA",
                "rec_ge_70": "τ≥0.70", "rec_ge_75": "τ≥0.75", "rec_ge_80": "τ≥0.80", "rec_ge_85": "τ≥0.85", "rec_ge_90": "τ≥0.90",
            },
        ))

    if v21_r is not None and v21_st is not None:
        mk_cols = ["hvg_knn_5", "hvg_knn_pres", "hvg_knn_30", "hvg_knn_50"]
        mk_df = v21_r.groupby(["dataset", "model"], sort=False)[mk_cols].mean().groupby("model", sort=False).mean().reset_index()
        st_df = v21_st.groupby("model", sort=False)[["j20", "j50", "j100", "cos_stab"]].mean().reset_index()
        mk_df = _order_models(mk_df.merge(st_df, on="model", how="left"))
        sections.append(_fmt_md(
            mk_df, ["model"] + mk_cols + ["j20", "j50", "j100", "cos_stab"],
            "1d. 五套核心真实基准多尺度 HVG k-NN（k=5/15/30/50）与多截断五种子稳定性（J20/J50/J100）",
            rename={"model": "方法", "hvg_knn_5": "5-NN", "hvg_knn_pres": "15-NN", "hvg_knn_30": "30-NN", "hvg_knn_50": "50-NN", "cos_stab": "余弦稳定度"},
        ))

    if v21_syn_all is not None:
        sections.append(_fmt_mean_std_table(
            v21_syn_all, ["dataset", "model"],
            ["knn_pres", "geodesic_r", "knn_t_r2", "cos_mean", "cos_min", "subspace_r2_c", "dead_factors"],
            "2a. 四套负二项合成流形逐数据集五种子明细（均值 ± SD）",
            rename={"dataset": "数据集", "model": "方法", "knn_pres": "局部近邻", "geodesic_r": "全局测地", "knn_t_r2": "伪时间 R²", "cos_mean": "Cos_mean", "cos_min": "Cos_min", "subspace_r2_c": "子空间 R²", "dead_factors": "死因子"},
        ))

    if v21_r is not None:
        base_only = v21_r[~v21_r["model"].str.contains("Spherical", na=False)]
        sections.append(_fmt_mean_std_table(
            base_only, ["dataset", "model"],
            ["hvg_geodesic_r", "hvg_trust", "knn_pres", "geodesic_r", "oos_knn_acc", "offdiag_cos", "ora_theme_uniq", "ora_prog_cov"],
            "2b. 五套核心真实单细胞基准逐数据集统一五种子明细（均值 ± SD）",
            rename={"dataset": "数据集", "model": "方法", "hvg_geodesic_r": "HVG 测地", "hvg_trust": "HVG Trust", "knn_pres": "PCA 15-NN", "geodesic_r": "PCA 测地", "oos_knn_acc": "外推准确率", "offdiag_cos": "平均串扰", "ora_theme_uniq": "去冗余主题", "ora_prog_cov": "覆盖率"},
        ))

    if (RES_DIR / "v21_bio_stratified_5s.csv").exists():
        bio = pd.read_csv(RES_DIR / "v21_bio_stratified_5s.csv")
        g = bio.groupby(["task", "model"], sort=False)
        b_out = g[["r2", "spearman_rho", "mae", "strat_ci_lo", "strat_ci_hi"]].mean().reset_index()
        b_sd = g["r2"].std(ddof=1).fillna(0.0).reset_index().rename(columns={"r2": "r2_sd"})
        b_out = b_out.merge(b_sd, on=["task", "model"])
        b_out["五种子 R² (均值 ± SD)"] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(b_out["r2"], b_out["r2_sd"])]
        b_out["分层自助 95% CI"] = [f"[{lo:.4f}, {hi:.4f}]" for lo, hi in zip(b_out["strat_ci_lo"], b_out["strat_ci_hi"])]
        sections.append(_fmt_md(
            b_out, ["task", "model", "五种子 R² (均值 ± SD)", "分层自助 95% CI", "spearman_rho", "mae"],
            "3. 样本内独立生物表型外推与分层测试细胞自助 95% 置信区间（五种子 42–46；仅刻画测试集有限样本抽样误差）",
            rename={"task": "生物任务", "model": "方法", "spearman_rho": "Spearman ρ", "mae": "MAE"},
        ))

    if (RES_DIR / "e8_kang_8donor_stats_summary.csv").exists():
        df_d8 = pd.read_csv(RES_DIR / "e8_kang_8donor_stats_summary.csv").copy()
        for pc in ("donor_wilcoxon_p_vs_ours", "donor_wilcoxon_q_vs_ours"):
            if pc in df_d8.columns:
                df_d8[pc] = df_d8[pc].apply(lambda x: "—" if pd.isna(x) else f"{float(x):.4f}")
        sections.append(_fmt_md(
            df_d8,
            ["metric", "model", "n_donors", "donor_mean", "donor_sd", "donor_median", "donor_iqr", "donor_boot_ci_lo", "donor_boot_ci_hi", "donor_wilcoxon_p_vs_ours", "donor_wilcoxon_q_vs_ours"],
            "4a. E8 Kang2018 四折留二供体交叉验证（全部 8 位留出供体；因折间训练集重叠，供体级检验作描述性折汇总统计）",
            rename={"metric": "指标", "model": "方法", "n_donors": "供体数", "donor_mean": "供体均值", "donor_sd": "SD", "donor_median": "中位数", "donor_iqr": "IQR", "donor_boot_ci_lo": "CI 下界", "donor_boot_ci_hi": "CI 上界", "donor_wilcoxon_p_vs_ours": "配对 p", "donor_wilcoxon_q_vs_ours": "BH q"},
        ))

    if r5_old is not None and "ifn_auc" in r5_old.columns:
        kang5 = r5_old[(r5_old["dataset"] == "kang2018_donor") & (r5_old["model"] != "PCA")]
        sections.append(_fmt_mean_std_table(
            kang5, ["model"],
            ["ifn_auc", "ifn_ct_eta2", "knn_pres", "geodesic_r", "offdiag_cos"],
            "4b. Kang2018 主切分未见供体 101 与 107 五种子明细（均值 ± SD）",
            rename={"model": "方法", "ifn_auc": "IFN AUC", "ifn_ct_eta2": "谱系泄漏 η²", "knn_pres": "PCA 15-NN", "geodesic_r": "PCA 测地", "offdiag_cos": "平均串扰"},
        ))

    # =========================================================================
    # 第二部分：第一性原理机制拆解与本底边界压力测试（表 5–10）
    # =========================================================================
    if (RES_DIR / "e1a_fixed_decoder_by_seed.csv").exists():
        df_e1a = pd.read_csv(RES_DIR / "e1a_fixed_decoder_by_seed.csv")
        t3_e1a = df_e1a[df_e1a["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        sections.append(_fmt_mean_std_table(
            t3_e1a, ["projection"], ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "test_mse"],
            "5a. E1a 固定解码器投影对照——三条发育轨迹十种子宏观均值（冻结同一组 H 与 b*）",
            rename={"projection": "投影映射", "knn_pres": "PCA 15-NN", "geodesic_r": "PCA 测地", "c_dpt_rho": "图伪时间 ρ", "oos_t_rho": "外推伪时间 ρ", "test_mse": "测试 MSE"},
        ))
        sections.append(_fmt_mean_std_table(
            df_e1a, ["dataset", "projection"], ["knn_pres", "geodesic_r", "c_dpt_rho", "test_mse"],
            "5b. E1a 固定解码器投影对照——逐数据集十种子明细（均值 ± SD）",
            rename={"dataset": "数据集", "projection": "投影映射", "knn_pres": "PCA 15-NN", "geodesic_r": "PCA 测地", "c_dpt_rho": "图伪时间 ρ", "test_mse": "测试 MSE"},
        ))

    if (RES_DIR / "v21_e1_e2_ablation_10s_summary.csv").exists():
        ab_v21 = pd.read_csv(RES_DIR / "v21_e1_e2_ablation_10s_summary.csv")
        ab_m = ab_v21[ab_v21["dataset"] == "ALL_3_TRAJ_MACRO"].copy()
        if (RES_DIR / "e1_e2_ablation_10seeds_summary.csv").exists():
            ab_old = pd.read_csv(RES_DIR / "e1_e2_ablation_10seeds_summary.csv")
            hk_12 = ab_old[ab_old["dataset"] == "sim_realspan_hk"][["variant", "cos_mean", "cos_min", "collapsed"]]
            ab_m = ab_m.merge(hk_12, on="variant", how="left")
        sections.append(_fmt_md(
            ab_m,
            ["variant", "knn_pres", "geodesic_r", "hvg_geodesic_r", "hvg_trust", "test_mse", "offdiag_cos", "ora_theme_uniq", "ora_prog_cov", "j50_10seed", "cos_mean", "cos_min", "collapsed"],
            "6a. E1b & E2 十种子端到端核心消融（统一池化 BH + OR≥2.0 去冗余主题与程序覆盖率 + 高看家合成）",
            rename={
                "variant": "消融变体", "knn_pres": "PCA 15-NN", "geodesic_r": "PCA 测地",
                "hvg_geodesic_r": "HVG 测地", "hvg_trust": "HVG Trust", "test_mse": "测试 MSE",
                "offdiag_cos": "平均串扰", "ora_theme_uniq": "去冗余主题", "ora_prog_cov": "覆盖率",
                "j50_10seed": "十种子 J50", "cos_mean": "高看家 Cos", "cos_min": "高看家 Cos_min", "collapsed": "塌缩率",
            },
        ))
    if (RES_DIR / "e1_e2_ablation_10seeds_summary.csv").exists():
        kang_e2 = pd.read_csv(RES_DIR / "e1_e2_ablation_10seeds_summary.csv")
        kang_e2 = kang_e2[kang_e2["dataset"] == "kang2018_donor"]
        if len(kang_e2):
            sections.append(_fmt_md(
                kang_e2,
                ["variant", "knn_pres", "geodesic_r", "offdiag_cos", "ifn_auc", "ifn_ct_eta2", "ambient_h_mass_frac", "test_mse"],
                "6b. E2 Kang2018 跨供体本底更新模式对比（默认闭式 b* 对比乘性 b_mu 与无本底，五种子）",
                rename={"variant": "本底模式", "knn_pres": "PCA 15-NN", "geodesic_r": "PCA 测地", "offdiag_cos": "平均串扰", "ifn_auc": "IFN AUC", "ifn_ct_eta2": "泄漏 η²", "ambient_h_mass_frac": "前景环境占比", "test_mse": "测试 MSE"},
            ))
    if (RES_DIR / "e2_basal_mu_vs_closedform_detail.csv").exists():
        df_e2d = pd.read_csv(RES_DIR / "e2_basal_mu_vs_closedform_detail.csv")
        e2d_agg = df_e2d.groupby("dataset", sort=False)[
            ["b_cos_mu_vs_cf", "b_rel_l2_diff", "h_cos_mu_vs_cf", "b_zero_frac_cf", "basal_obj_mu", "basal_obj_cf"]
        ].mean().reset_index()
        sections.append(_fmt_md(
            e2d_agg, list(e2d_agg.columns),
            "6c. E2 乘性本底（b_mu）与精确闭式岭本底（b*）直接对齐明细",
            rename={"dataset": "数据集", "b_cos_mu_vs_cf": "本底余弦", "b_rel_l2_diff": "本底相对 L2 差", "h_cos_mu_vs_cf": "字典匹配余弦", "b_zero_frac_cf": "b* 归零比例", "basal_obj_mu": "岭目标(MU)", "basal_obj_cf": "岭目标(闭式)"},
        ))

    if (RES_DIR / "e3_alpha_bg_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e3_alpha_bg_summary.csv"),
            ["alpha_bg", "model", "cos_mean", "cos_min", "collapsed", "geodesic_r", "h_hk_mass", "b_hk_mass", "b_hk_spearman"],
            "7. E3 组成型背景强度扫描（α ∈ {0.00..0.50}，五种子）",
        ))
    if (RES_DIR / "e4_heterogeneous_contam_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e4_heterogeneous_contam_summary.csv"),
            ["regime", "realized_rho_cv", "model", "cos_mean", "cos_min", "collapsed", "geodesic_r", "h_hk_mass"],
            "8. E4 细胞间异质污染与谱系偏斜压力测试（平均 ρ=0.22，五种子）",
        ))
    if (RES_DIR / "e5a_low_dispersion_synthetic_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e5a_low_dispersion_synthetic_summary.csv"),
            ["broad_floor", "config", "p9_median_r_disp", "p9_b_absorb_ratio", "p9_h_cos", "p9_dyn_spearman", "all_cos_mean", "collapsed"],
            "9a. E5a 合成低离散度广泛激活生物程序压力测试（五种子）",
        ))
    if (RES_DIR / "e5b_real_basal_composition_audit.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e5b_real_basal_composition_audit.csv"),
            ["dataset", "top50_b_hk_or_oxphos_cnt", "top50_b_ectopic_ambient_cnt", "top50_b_other_broad_bio_cnt", "top50_b_median_r_disp", "top50_b_median_absorb_ratio", "top50_other_fg_dyn_r2_median", "top50_all_fg_dyn_r2_median"],
            "9b. E5b 真实数据 Top-50 本底基因构成与前景动态方差保留",
        ))
    if (RES_DIR / "e5c_kang_stimonly_boundary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e5c_kang_stimonly_boundary.csv"),
            ["cohort", "n_cells", "ifn_median_r_disp", "ifn_median_b_absorb_ratio", "ifn_mean_b_val", "ifn_mean_x_val", "ifn_max_h_mass_single_prog"],
            "9c. E5c 真实数据假设边界：Kang2018 对照+刺激（动态 IFN）对比仅刺激子集（全群恒定 IFN）",
        ))
    if (RES_DIR / "e6a_rawcount_spikein_summary.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e6a_rawcount_spikein_summary.csv"),
            ["dataset", "rho_ambient", "model", "h_cos_vs_clean", "b_sum", "delta_b_sum", "b_vs_raw_soup_spearman", "delta_b_vs_logsoup_pearson", "bio_metric_1", "bio_metric_2"],
            "10a. E6a 原始 UMI 计数环境汤物理注入（Pancreas S/G2M 与 Kang2018 IFN，三种子）",
        ))
    if (RES_DIR / "e6b_real_basal_decomposition.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e6b_real_basal_decomposition.csv"),
            ["dataset", "b_vs_raw_soup_spearman_all2000", "b_vs_raw_soup_spearman_low_r", "b_mass_frac_hk_ribosomal_oxphos", "b_mass_frac_known_ectopic_ambient", "b_mass_frac_other_low_disp_genes"],
            "10b. E6b 零注入真实闭式本底质量拆解（看家、异位环境游离酶与其他低离散度基因）",
        ))

    # =========================================================================
    # 第三部分：零 PCA 几何、参考空间公平、调控子、五种子连续标志与敏感性（表 11–17）
    # =========================================================================
    if v21_r is not None:
        sections.append(_fmt_mean_std_table(
            v21_r, ["dataset", "model"],
            ["hvg_knn_pres", "hvg_trust", "hvg_geodesic_r", "hvg_geo_spearman"],
            "11. 零 PCA 全 2,000 HVG 余弦空间几何逐数据集五种子明细（含原生与球面坐标）",
            rename={"dataset": "数据集", "model": "方法与坐标口径", "hvg_knn_pres": "HVG 15-NN", "hvg_trust": "HVG Trust", "hvg_geodesic_r": "HVG 测地 r", "hvg_geo_spearman": "HVG 测地 ρ"},
        ))

    if (RES_DIR / "fairness_ref_space_matrix.csv").exists():
        df_rm = pd.read_csv(RES_DIR / "fairness_ref_space_matrix.csv")
        rm_cols = ["knn_pres", "trust", "geodesic_r", "c_dpt_rho"]
        rm_t3 = df_rm[df_rm["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby(["ref_space", "coord_protocol", "model"], sort=False)[rm_cols].mean().reset_index()
        sections.append(_fmt_md(rm_t3, ["ref_space", "coord_protocol", "model"] + rm_cols, "12a. 2×2 参考空间 × 坐标口径公平性矩阵——三条发育轨迹均值"))
        rm_k = df_rm[df_rm["dataset"] == "kang2018_donor"]
        if len(rm_k):
            sections.append(_fmt_md(rm_k, ["ref_space", "coord_protocol", "model", "knn_pres", "trust", "geodesic_r"], "12b. 2×2 参考空间 × 坐标口径公平性矩阵——Kang2018"))
    if v21_r is not None:
        f1_agg = _order_models(v21_r.groupby(["dataset", "model"], sort=False)[["oos_knn_acc", "oos_macro_f1"]].mean().groupby("model", sort=False).mean().reset_index())
        sections.append(_fmt_md(f1_agg, ["model", "oos_knn_acc", "oos_macro_f1"], "12c. 全部五套核心真实基准五种子外推准确率与宏平均 F1", rename={"model": "方法与坐标", "oos_knn_acc": "外推准确率", "oos_macro_f1": "宏平均 F1"}))

    if (RES_DIR / "fairness_enrichment_guardrails.csv").exists():
        df_enr = pd.read_csv(RES_DIR / "fairness_enrichment_guardrails.csv")
        e_cols = ["ora_fix_uniq", "ora_strict_uniq", "ora_theme_uniq", "ora_strict_theme_uniq", "rankfree_uniq", "rankfree_theme_uniq"]
        sections.append(_fmt_md(df_enr.groupby("model", sort=False)[e_cols].mean().reset_index(), ["model"] + e_cols, "13a. 通路富集去冗余与无截断全基因秩富集（MWU）敏感性对照（种子 42，五套真实均值）"))
    if (RES_DIR / "pathway_background_coverage.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "pathway_background_coverage.csv"),
            ["dataset", "n_hvg", "GO_BP_cov_frac", "Reactome_cov_frac", "Hallmark_cov_frac", "union_pw_cov_frac", "CollecTRI_cov_frac"],
            "13b. 2,000 高变基因背景集在各通路与调控子库中的符号映射覆盖率",
        ))

    if (RES_DIR / "case_studies" / "collectri_tf_all_human.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "case_studies" / "collectri_tf_all_human.csv"),
            ["dataset", "model", "tf_uniq", "tf_dup", "top_tfs"],
            "14a. 三套核心人类基准 CollecTRI 主调控子富集验证（固定分母 BH-FDR）",
        ))
    if (RES_DIR / "v21_markers_5s.csv").exists():
        mk5 = pd.read_csv(RES_DIR / "v21_markers_5s.csv")
        sections.append(_fmt_mean_std_table(
            mk5, ["dataset", "model"],
            ["mean_max_share", "mean_tau", "median_rank_pct"],
            "14b. 五种子无截断连续经典标志基因特异性（Pancreas 与 Paul15 十经典标志：主程序份额、Yanai Tau 与中位秩百分位）",
            rename={"dataset": "数据集", "model": "方法", "mean_max_share": "主程序平均份额", "mean_tau": "Yanai Tau 指数", "median_rank_pct": "中位秩百分位"},
        ))

    if (RES_DIR / "hyperparam_sensitivity.csv").exists():
        hp = pd.read_csv(RES_DIR / "hyperparam_sensitivity.csv")
        hp_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4"]
        sections.append(_fmt_md(hp.groupby(["param", "value"], sort=False)[hp_cols].mean().reset_index(), ["param", "value"] + hp_cols, "15a. 两项核心正则权重（λ, β）敏感性扫描（三条轨迹均值，种子 42）"))
    if (RES_DIR / "secondary_hyperparam_audit.csv").exists():
        sec = pd.read_csv(RES_DIR / "secondary_hyperparam_audit.csv")
        sec_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "ora_theme_uniq"]
        sections.append(_fmt_md(sec.groupby(["param", "value"], sort=False)[sec_cols].mean().reset_index(), ["param", "value"] + sec_cols, "15b. 固定设计参数（τ, γ, batch_size, steps, lr）宽区间敏感性（三条轨迹均值，种子 42）"))

    if (RES_DIR / "e7_rank_k_5seed_guide.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e7_rank_k_5seed_guide.csv"),
            ["dataset", "K", "val_mse_mean", "val_mse_sd", "j50_5seed", "cos_stab_5seed", "offdiag_cos_mean", "knn_pres_mean", "geodesic_r_mean"],
            "16a. 五种子无监督选秩 K 指南（Paul15、Pancreas、BoneMarrow、Kang2018）",
        ))
    if (RES_DIR / "e7_rank_k_method_robustness.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "e7_rank_k_method_robustness.csv"),
            ["dataset", "K", "model", "knn_pres", "geodesic_r", "offdiag_cos", "ora_theme_uniq"],
            "16b. 多秩对比稳健性（K ∈ {8, 10, 12, 16}）",
        ))

    if (RES_DIR / "fairness_kplus1_by_seed.csv").exists():
        sections.append(_fmt_mean_std_table(
            pd.read_csv(RES_DIR / "fairness_kplus1_by_seed.csv"), ["dataset", "model", "rank_used"],
            ["knn_pres", "geodesic_r", "offdiag_cos", "hk_contam_ge4", "cos_mean", "collapsed"],
            "17a. K+1 额外秩公平对照（scManifold-NMF K+b 对比竞品 K+1）",
        ))
    if (RES_DIR / "fairness_gnmf_isolation.csv").exists():
        df_gi = pd.read_csv(RES_DIR / "fairness_gnmf_isolation.csv")
        gi_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "ora_theme_uniq"]
        sections.append(_fmt_md(df_gi.groupby("variant", sort=False)[gi_cols].mean().reset_index(), ["variant"] + gi_cols, "17b. GNMF 40 倍图权重扫描对比免预构图 scManifold-NMF"))
    if (RES_DIR / "fairness_budget_convergence.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "fairness_budget_convergence.csv"),
            ["dataset", "model", "n_iters_or_epochs", "converged", "coord_protocol", "knn_pres", "geodesic_r", "offdiag_cos", "ora_theme_uniq", "ifn_auc", "ifn_ct_eta2"],
            "17c. 基线训练预算与收敛对等核验（LDVAE 250 对比 400 轮与 scHPF 500 轮）",
        ))
    if (RES_DIR / "fairness_scpnmf_init_by_seed.csv").exists():
        sections.append(_fmt_mean_std_table(
            pd.read_csv(RES_DIR / "fairness_scpnmf_init_by_seed.csv"), ["dataset", "init_method"],
            ["knn_pres", "geodesic_r", "cos_mean", "cos_min", "collapsed"],
            "17d. 欧氏投影核心 scPNMF 初始化敏感性（四套合成流形）",
        ))
    if (RES_DIR / "kkt_depth_T_sensitivity.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "kkt_depth_T_sensitivity.csv"),
            ["dataset", "T_kkt", "knn_pres", "geodesic_r", "c_dpt_rho", "test_mse", "offdiag_cos", "cos_mean"],
            "17e. 近端 KKT 展开深度 T 敏感性（T ∈ {0, 1, 2, 4, 8, 16}）",
        ))

    # =========================================================================
    # 第四部分：P0 机制隔离与 Pareto 前沿 + P1 外部生物验证队列（表 18–23）
    # =========================================================================
    if (RES_DIR / "p0b_basal_4way_summary.csv").exists():
        p0b = pd.read_csv(RES_DIR / "p0b_basal_4way_summary.csv")
        t3b = p0b[p0b["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        b_cols = ["knn_pres", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos", "ora_theme_uniq", "b_hk_mass_frac", "b_zero_frac", "b_mean_absorb", "test_mse"]
        sections.append(_fmt_md(t3b.groupby("variant", sort=False)[b_cols].mean().reset_index(), ["variant"] + b_cols, "18a. P0-B 四向本底隔离对照——三条发育轨迹五种子均值"))
        sections.append(_fmt_md(p0b[p0b["dataset"] == "sim_realspan_hk"], ["variant", "knn_pres", "pca_geodesic_r", "cos_mean", "cos_min", "collapsed", "b_zero_frac", "b_mean_absorb", "test_mse"], "18b. P0-B 四向本底隔离对照——高看家合成五种子"))
    if (RES_DIR / "p0b_basal_4way_kang8donor_stats.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "p0b_basal_4way_kang8donor_stats.csv"),
            ["metric", "variant", "donor_mean", "donor_sd", "donor_median", "donor_boot_ci_lo", "donor_boot_ci_hi", "wilcoxon_p_vs_ours", "wilcoxon_q_vs_ours"],
            "18c. P0-B 四向本底隔离对照——Kang2018 八供体交叉验证",
        ))

    if (RES_DIR / "p0e_inductive_controls_summary.csv").exists():
        p0e = pd.read_csv(RES_DIR / "p0e_inductive_controls_summary.csv")
        t3e = p0e[p0e["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
        e_cols = ["knn_pres", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos", "ora_theme_uniq", "test_mse", "j50_5seed", "cos_stab_5seed"]
        sections.append(_fmt_md(t3e.groupby("variant", sort=False)[e_cols].mean().reset_index(), ["variant"] + e_cols, "19a. P0-E 匹配容量归纳编码对照（NN-AE、两层 NN-MLP-AE、Unrolled-NMF 与归纳式 GNMF）——三条轨迹五种子"))
        sections.append(_fmt_md(p0e[p0e["dataset"] == "sim_realspan_hk"], ["variant", "knn_pres", "pca_geodesic_r", "cos_mean", "cos_min", "collapsed", "test_mse"], "19b. P0-E 匹配容量归纳编码对照——高看家合成五种子"))
    if (RES_DIR / "p0e_inductive_controls_kang8donor_stats.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "p0e_inductive_controls_kang8donor_stats.csv"),
            ["metric", "variant", "donor_mean", "donor_sd", "donor_median", "wilcoxon_p_vs_ours", "wilcoxon_q_vs_ours"],
            "19c. P0-E 匹配容量归纳编码对照——Kang2018 八供体交叉验证",
        ))

    if (RES_DIR / "p0p_pareto_frontier_5s.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "p0p_pareto_frontier_5s.csv"),
            ["sweep", "label", "knn_pres", "pca_geodesic_r", "hvg_geodesic_r", "offdiag_cos", "test_mse", "j50_5seed", "cos_stab_5seed"],
            "20. P0-P 五种子 Pareto 权衡前沿（沿 γ、T 与 β 扫描，三条发育轨迹均值）",
        ))

    if (RES_DIR / "p0f_synthetic_subspace_fairness_5s.csv").exists():
        sections.append(_fmt_md(
            pd.read_csv(RES_DIR / "p0f_synthetic_subspace_fairness_5s.csv"),
            ["model", "nonneg_cos_mean", "nonneg_unaligned", "subspace_r2_c", "subspace_cca_c", "signed_h_corr_mean", "signed_h_corr_min"],
            "21. P0-F 合成流形双口径恢复：非负一对一可辨识性对比旋转不变子空间恢复（四合成 × 五种子）",
        ))

    if (RES_DIR / "p1_szabo2019_by_fold_seed.csv").exists():
        df_sz = pd.read_csv(RES_DIR / "p1_szabo2019_by_fold_seed.csv")
        sections.append(_fmt_mean_std_table(
            df_sz, ["model"],
            ["act_auc", "act_tissue_eta2_4org", "act_tissue_eta2_3org_single_donor", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos", "oos_tissue_macro_f1"],
            "22a. P1-1 外部验证——Szabo2019（GSE126030，4 供体 × 4 器官 T 细胞活化，两折 × 三种子）",
        ))
    if (RES_DIR / "p1_haber2017_by_seed.csv").exists():
        df_hb = pd.read_csv(RES_DIR / "p1_haber2017_by_seed.csv")
        sections.append(_fmt_mean_std_table(
            df_hb, ["model"],
            ["infect_auc", "infect_lineage_eta2", "salm_auc", "salm_lineage_eta2", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos", "oos_lineage_macro_f1"],
            "22b. P1-2 外部验证——Haber2017（GSE92332，小鼠肠道上皮病原感染，按小鼠批次留出，五种子）",
        ))
    if (RES_DIR / "v21_e12_5s.csv").exists():
        df_pe = pd.read_csv(RES_DIR / "v21_e12_5s.csv")
        g_e = df_pe.groupby("model", sort=False)
        e_out = g_e[["day_r2", "day_spearman", "day_mae", "day_strat_ci_lo", "day_strat_ci_hi", "day_ridge_r2", "day_macro_f1", "hvg_trust", "hvg_geodesic_r", "hvg_geo_spearman", "offdiag_cos"]].mean().reset_index()
        e_out = _order_models(e_out)
        e_out["分层自助 95% CI"] = [f"[{lo:.4f}, {hi:.4f}]" for lo, hi in zip(e_out["day_strat_ci_lo"], e_out["day_strat_ci_hi"])]
        sections.append(_fmt_md(
            e_out,
            ["model", "day_r2", "分层自助 95% CI", "day_ridge_r2", "day_spearman", "day_mae", "day_macro_f1", "hvg_trust", "hvg_geodesic_r", "hvg_geo_spearman", "offdiag_cos"],
            "23. P1-3 外部验证——Pancreas E12.5–E15.5（GSE132188 真实物理胚胎日，五种子；含分层自助 CI 与 RidgeCV 线性探针）",
            rename={"model": "方法", "day_r2": "15-NN R²", "day_ridge_r2": "RidgeCV R²", "day_spearman": "Spearman ρ", "day_mae": "MAE(天)", "day_macro_f1": "宏平均 F1", "hvg_trust": "HVG Trust", "hvg_geodesic_r": "HVG 测地 r", "hvg_geo_spearman": "HVG 测地 ρ", "offdiag_cos": "平均串扰"},
        ))

    OUT_MD.write_text("\n".join(sections), encoding="utf-8")
    print(f"[OK] Rendered unified pure-Chinese summary tables -> {OUT_MD}")


if __name__ == "__main__":
    main()
