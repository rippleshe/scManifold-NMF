"""Round 1 Reviewer-Hardening Audits (Zero Plotting, Strictly Train-Only).

Directly addresses the 3 sharpest ISMB/ECCB reviewer objections:
  1. 3-Hyperparameter 1-factor-at-a-time sensitivity (lambda_man, ortho_beta, lambda_b)
     across paul15, pancreas, and bonemarrow -> results/hyperparam_sensitivity.csv
  2. K+1 extra-rank fairness audit giving all 5 NMF baselines rank K+1 (matching scManifold-NMF's
     K programs + 1 basal vector b) on sim_realspan_hk (3 seeds), pancreas (3 seeds),
     bonemarrow (3 seeds), and pbmc68k (seed 42) -> results/fairness_kplus1_audit.csv
  3. PCA-free biological validation: OOS 15-NN prediction of author S_score & G2M_score
     on pancreas across all 7 methods (3 seeds) -> results/pancreas_cellcycle_r2.csv
"""
from __future__ import annotations

import gc
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos, l1_normalize_ch
from benchmarks.baselines import (
    fit_cnmf_baseline,
    fit_gnmf_baseline,
    fit_ldvae_baseline,
    fit_nmf_cd_baseline,
    fit_pca_baseline,
    fit_schpf_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_ldvae_oos,
    infer_nmf_cd_oos,
    infer_pca_oos,
    infer_schpf_oos,
    infer_scpnmf_oos,
)
from benchmarks.data import generate_manifold_sim, load_real_dataset
from benchmarks.metrics import (
    bootstrap_r2_and_paired_wilcoxon,
    cosine_matrix,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    prepare_manifold_repr,
    reference_pca_coords,
    run_traceable_ora,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)


def _fit_infer_method(mname: str, x_tr, x_te, cnt_tr, cnt_te, k: int, seed: int, bnd=None) -> tuple[dict, dict, bool]:
    if mname == "scManifold-NMF":
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=seed, device=DEV, **BASE_PARAMS)
        return fit, infer_oos(fit, x_te, device=DEV), False
    if mname == "cNMF":
        fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device=DEV)
        return fit, infer_cnmf_oos(fit, cnt_te, steps=500), False
    if mname == "scHPF":
        fit = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=seed, device=DEV)
        return fit, infer_schpf_oos(fit, cnt_te, seed=seed), False
    if mname == "scPNMF":
        fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device=DEV)
        return fit, infer_scpnmf_oos(fit, x_te), False
    if mname == "GNMF":
        fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=seed, device=DEV)
        return fit, infer_gnmf_oos(fit, x_te, steps=300), False
    if mname == "NMF-CD":
        fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed)
        return fit, infer_nmf_cd_oos(fit, x_te), False
    if mname == "LDVAE":
        fit = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=seed, device=DEV)
        return fit, infer_ldvae_oos(fit, cnt_te), True
    if mname == "PCA":
        fit = fit_pca_baseline(x_tr, latent_dim=k, seed=seed)
        return fit, infer_pca_oos(fit, x_te), True
    raise ValueError(f"Unknown model: {mname}")


def _align_rectangular_synthetic(c_te: np.ndarray, h_est: np.ndarray, h_star: np.ndarray) -> dict:
    """Generous K-of-(K+1) Hungarian alignment: picks the best K factors matching H* (free background slot)."""
    _, h_bar, dead = l1_normalize_ch(c_te, h_est)
    _, h_ref, _ = l1_normalize_ch(np.ones((1, h_star.shape[0]), dtype=np.float32), h_star)
    sim = cosine_matrix(h_ref, h_bar)  # shape (K, K_est) where K_est >= K
    ri, ci = linear_sum_assignment(-sim)
    order = ci[np.argsort(ri)]
    diag_cos = np.diag(cosine_matrix(h_ref, h_bar[order]))
    cos_min = float(diag_cos.min())
    return {
        "cos_mean": round(float(diag_cos.mean()), 4),
        "cos_min": round(cos_min, 4),
        "collapsed": int(cos_min < 0.80 or dead > 0),
    }


# =============================================================================
# 1. 3-Hyperparameter 1-Factor-at-a-Time Sensitivity
# =============================================================================
def run_hyperparam_sensitivity() -> pd.DataFrame:
    print("\n=== [Audit 1/3] 3-Hyperparameter Sensitivity (lambda_man, ortho_beta, lambda_b) ===", flush=True)
    sweeps = [
        ("lambda_man", (0.25, 0.5, 1.0, 2.0, 4.0)),
        ("ortho_beta", (0.0625, 0.125, 0.25, 0.5, 1.0)),
        ("lambda_b", (0.25, 0.5, 1.0, 2.0, 4.0)),
    ]
    rows = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        cache: dict[tuple[float, float, float], dict] = {}
        for pname, vals in sweeps:
            for v in vals:
                cfg = dict(BASE_PARAMS)
                cfg[pname] = v
                key = (cfg["lambda_man"], cfg["ortho_beta"], cfg["lambda_b"])
                if key not in cache:
                    fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **cfg)
                    inf = infer_oos(fit, x_te, device=DEV)
                    c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
                    c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                    g = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=42)
                    o = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
                    hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                    hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                    ora = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
                    ora_fix = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                    cache[key] = {
                        **g, **o, **hi, **hk, **ora,
                        "ora_fix_uniq": ora_fix["ora_uniq"],
                        "ora_fix_dup": ora_fix["ora_dup"],
                        "train_s": fit["elapsed_seconds"],
                    }
                rows.append({
                    "dataset": rnm,
                    "param": pname,
                    "value": v,
                    "is_default": int(v == BASE_PARAMS[pname]),
                    **cache[key],
                })
        print(f"  [SENS] {rnm} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "hyperparam_sensitivity.csv", index=False, encoding="utf-8-sig")
    agg = df.groupby(["param", "value"], sort=False)[["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq"]].mean().round(4)
    print(agg.to_string())
    return df


# =============================================================================
# 2. K+1 Extra-Rank Fairness Audit
# =============================================================================
def run_kplus1_fairness_audit() -> pd.DataFrame:
    print("\n=== [Audit 2/3] K+1 Extra-Rank Fairness Audit (Ours: K+b vs Competitors: K+1) ===", flush=True)
    nmf_methods = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD")
    raw_rows = []

    # 2a. sim_realspan_hk (3 seeds: 100, 101, 102)
    for sd in (100, 101, 102):
        ds = generate_manifold_sim("sim_realspan_hk", seed=sd)
        bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
        for mname in nmf_methods:
            k_use = ds["k_true"] if mname == "scManifold-NMF" else ds["k_true"] + 1
            fit, inf, _ = _fit_infer_method(mname, ds["x_tr"], ds["x_te"], ds["cnt_tr"], ds["cnt_te"], k=k_use, seed=sd, bnd=bnd)
            c_te_r = prepare_manifold_repr(inf["c_bar"], False)
            g = evaluate_manifold_geometry(c_te_r, ds["geom_te"], t_ref=ds["t_te"], labels_ref=ds["y_te"], seed=sd)
            syn = _align_rectangular_synthetic(inf["c_bar"], fit["h_raw"], ds["h_star"])
            raw_rows.append({
                "dataset": "sim_realspan_hk",
                "model": f"{mname} (K)" if mname == "scManifold-NMF" else f"{mname} (K+1)",
                "rank_used": k_use,
                "seed": sd,
                "knn_pres": g["knn_pres"],
                "geodesic_r": g["geodesic_r"],
                "offdiag_cos": float("nan"),
                "hk_contam_ge4": float("nan"),
                "ora_uniq": float("nan"),
                "ora_fix_uniq": float("nan"),
                "cos_mean": syn["cos_mean"],
                "cos_min": syn["cos_min"],
                "collapsed": syn["collapsed"],
            })
    print("  [K+1] sim_realspan_hk (3 seeds) done.", flush=True)

    # 2b. Real datasets: pancreas (3 seeds), bonemarrow (3 seeds), pbmc68k (seed 42)
    real_k1_specs = [
        ("pancreas", 10, (42, 43, 44)),
        ("bonemarrow", 12, (42, 43, 44)),
        ("pbmc68k", 16, (42,)),
    ]
    for rnm, k_base, seeds in real_k1_specs:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_te = ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for sd in seeds:
            for mname in nmf_methods:
                k_use = k_base if mname == "scManifold-NMF" else k_base + 1
                fit, inf, _ = _fit_infer_method(mname, x_tr, x_te, cnt_tr, cnt_te, k=k_use, seed=sd, bnd=bnd)
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                g = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                ora = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
                ora_fix = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                raw_rows.append({
                    "dataset": rnm,
                    "model": f"{mname} (K)" if mname == "scManifold-NMF" else f"{mname} (K+1)",
                    "rank_used": k_use,
                    "seed": sd,
                    "knn_pres": g["knn_pres"],
                    "geodesic_r": g["geodesic_r"],
                    "offdiag_cos": hi["offdiag_cos"],
                    "hk_contam_ge4": hk["hk_contam_ge4"],
                    "ora_uniq": ora["ora_uniq"],
                    "ora_fix_uniq": ora_fix["ora_uniq"],
                    "cos_mean": float("nan"),
                    "cos_min": float("nan"),
                    "collapsed": float("nan"),
                })
        print(f"  [K+1] {rnm} ({len(seeds)} seed(s)) done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(OUT_DIR / "fairness_kplus1_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df_raw.columns if c not in ("dataset", "model", "seed")]
    summ = df_raw.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ["rank_used"] = summ["rank_used"].astype(int)
    summ.to_csv(OUT_DIR / "fairness_kplus1_audit.csv", index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))
    return summ


# =============================================================================
# 3. PCA-Free Biological Validation: Pancreas Cell-Cycle & BoneMarrow Palantir + Paired Stats
# =============================================================================
def run_pancreas_cellcycle_validation() -> pd.DataFrame:
    print("\n=== [Audit 3/4] PCA-Free Pancreas Cell-Cycle OOS Validation (S_score & G2M_score, 3 seeds + Paired Stats) ===", flush=True)
    ds = load_real_dataset("pancreas", load_counts=True)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
    cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
    s_tr = ds["labels_df"]["S_score"].values[tr].astype(np.float32)
    s_te = ds["labels_df"]["S_score"].values[te].astype(np.float32)
    g2m_tr = ds["labels_df"]["G2M_score"].values[tr].astype(np.float32)
    g2m_te = ds["labels_df"]["G2M_score"].values[te].astype(np.float32)
    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

    models = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA")
    rows = []
    s_preds_s42: dict[str, np.ndarray] = {}
    g2m_preds_s42: dict[str, np.ndarray] = {}

    for sd in (42, 43, 44):
        for mname in models:
            fit, inf, is_unc = _fit_infer_method(mname, x_tr, x_te, cnt_tr, cnt_te, k=10, seed=sd, bnd=bnd)
            c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
            c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
            c_tr_r = prepare_manifold_repr(c_tr_raw, is_unconstrained=is_unc)
            c_te_r = prepare_manifold_repr(c_te_raw, is_unconstrained=is_unc)
            nn = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(c_tr_r)
            _, idx = nn.kneighbors(c_te_r)
            s_pred = s_tr[idx].mean(axis=1)
            g2m_pred = g2m_tr[idx].mean(axis=1)
            if sd == 42:
                s_preds_s42[mname] = s_pred
                g2m_preds_s42[mname] = g2m_pred
            s_r2 = 1.0 - float(np.mean((s_te - s_pred) ** 2) / max(np.var(s_te), 1e-10))
            g2m_r2 = 1.0 - float(np.mean((g2m_te - g2m_pred) ** 2) / max(np.var(g2m_te), 1e-10))
            s_rho = float(spearmanr(s_te, s_pred).statistic)
            g2m_rho = float(spearmanr(g2m_te, g2m_pred).statistic)
            rows.append({
                "dataset": "pancreas",
                "model": mname,
                "seed": sd,
                "cycle_s_r2": round(s_r2, 4),
                "cycle_g2m_r2": round(g2m_r2, 4),
                "cycle_s_rho": round(s_rho, 4),
                "cycle_g2m_rho": round(g2m_rho, 4),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "pancreas_cellcycle_by_seed.csv", index=False, encoding="utf-8-sig")
    summ = df.groupby(["dataset", "model"], sort=False)[["cycle_s_r2", "cycle_g2m_r2", "cycle_s_rho", "cycle_g2m_rho"]].mean().reset_index()
    summ.to_csv(OUT_DIR / "pancreas_cellcycle_r2.csv", index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))

    # Paired per-cell bootstrap 95% CI & Wilcoxon test on Pancreas S/G2M + BoneMarrow Palantir (seed 42)
    stat_rows: list[dict] = []
    for target_lbl, y_vec, p_dict in (
        ("pancreas:S_score", s_te, s_preds_s42),
        ("pancreas:G2M_score", g2m_te, g2m_preds_s42),
    ):
        for r in bootstrap_r2_and_paired_wilcoxon(y_vec, p_dict, ref_model="scManifold-NMF", n_boot=1000, seed=42):
            stat_rows.append({"task": target_lbl, **r})

    print("\n=== [Audit 4/4] PCA-Free BoneMarrow Palantir Pseudotime & Diff-Potential Paired Stats (seed=42) ===", flush=True)
    ds_bm = load_real_dataset("bonemarrow", load_counts=True)
    tr_b, te_b = ds_bm["split"] == "train", ds_bm["split"] == "test"
    xb_tr, xb_te = ds_bm["x_log1p"][tr_b], ds_bm["x_log1p"][te_b]
    cb_tr, cb_te = ds_bm["counts"][tr_b], ds_bm["counts"][te_b]
    pt_tr = ds_bm["labels_df"]["palantir_pseudotime"].values[tr_b].astype(np.float32)
    pt_te = ds_bm["labels_df"]["palantir_pseudotime"].values[te_b].astype(np.float32)
    dp_tr = ds_bm["labels_df"]["palantir_diff_potential"].values[tr_b].astype(np.float32)
    dp_te = ds_bm["labels_df"]["palantir_diff_potential"].values[te_b].astype(np.float32)
    bnd_b = build_manifold_graph(xb_tr, k_nbr=15, two_pass=True, device=DEV)

    pt_preds, dp_preds = {}, {}
    for mname in models:
        fit, inf, is_unc = _fit_infer_method(mname, xb_tr, xb_te, cb_tr, cb_te, k=12, seed=42, bnd=bnd_b)
        c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
        c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
        c_tr_r = prepare_manifold_repr(c_tr_raw, is_unconstrained=is_unc)
        c_te_r = prepare_manifold_repr(c_te_raw, is_unconstrained=is_unc)
        _, idx_b = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(c_tr_r).kneighbors(c_te_r)
        pt_preds[mname] = pt_tr[idx_b].mean(axis=1)
        dp_preds[mname] = dp_tr[idx_b].mean(axis=1)

    for target_lbl, y_vec, p_dict in (
        ("bonemarrow:palantir_pseudotime", pt_te, pt_preds),
        ("bonemarrow:palantir_diff_potential", dp_te, dp_preds),
    ):
        for r in bootstrap_r2_and_paired_wilcoxon(y_vec, p_dict, ref_model="scManifold-NMF", n_boot=1000, seed=42):
            stat_rows.append({"task": target_lbl, **r})

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(OUT_DIR / "bio_paired_stats.csv", index=False, encoding="utf-8-sig")
    print(df_stats.to_string(index=False))
    return summ


if __name__ == "__main__":
    if "--only-bio" in sys.argv:
        run_pancreas_cellcycle_validation()
    else:
        run_hyperparam_sensitivity()
        run_kplus1_fairness_audit()
        run_pancreas_cellcycle_validation()
    print("\n[DONE] All Round 1 reviewer audits saved to results/", flush=True)
