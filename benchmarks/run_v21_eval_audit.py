"""Unified 5-Seed Statistical Evaluation Audit for scManifold-NMF v2.1.

Eliminates all evaluation-framework inconsistencies without modifying src/scmanifold_nmf/:
  1. Stage `synth`: Multi-threshold synthetic recovery (tau in {0.70..0.90}) + continuous Cos_min
     + zero-leakage train-fitted RidgeCV Subspace R^2 & exact SVD-CCA from existing 5-seed CSVs.
  2. Stage `traj3_e12`: Unified 5-seed (42-46) metrics across paul15, pancreas, bonemarrow, and
     GSE132188 pancreas_e12_e15 — HVG Trustworthiness, HVG Geodesic Pearson+Spearman, multi-scale
     HVG k-NN (5/15/30/50), pooled fixed-denominator BH-FDR ORA (OR>=2.0, Enrichment Map themes &
     program coverage, both physical H and native cNMF/scHPF scores), 5-seed J20/J50/J100 & cosine
     stability, 5-seed threshold-free canonical markers (dominant share, Yanai Tau, median rank pct),
     stratified test-cell bootstrap 95% CIs (replacing invalid single-sample cluster block CIs),
     and GSE132188 train-fitted RidgeCV linear probe.
  3. Stage `ablation10`: 10-seed (42-51) pooled-BH ORA themes/coverage + HVG geometry across all
     8 E1b/E2 structural ablation variants on paul15, pancreas, bonemarrow (replacing raw uncollapsed
     ORA counts in Main Table 3).
  4. Stage `large_fast`: 5-seed (42-46) unified metrics across kang2018_donor and pbmc68k for
     scManifold-NMF, cNMF, scHPF, scPNMF, GNMF, PCA, and NMF-CD (5-worker CPU pool on pbmc68k).
  5. Stage `large_ldvae`: 5-seed (42-46) unified metrics across kang2018_donor and pbmc68k for
     LDVAE (native + Spherical_L2), strictly single-GPU sequential.
  6. Stage `merge`: Validates row counts and combines stage partials into canonical v2.1 CSVs.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

from scmanifold_nmf import fit_scmanifold_nmf, infer_oos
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
from benchmarks.data import DATA_DIR, load_real_dataset
from benchmarks.metrics import (
    CANONICAL_MARKERS,
    CachedManifoldEvaluator,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    hvg_cosine_ref,
    linear_ridge_probe_r2,
    load_pathway_libraries,
    marker_specificity_continuous,
    prepare_manifold_repr,
    reference_pca_coords,
    row_l2,
    run_unified_ora,
    stability_multik,
    stratified_bootstrap_r2,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V17_LOCKED_DIR = ROOT.parent / "ConcaveMU-NMF" / "results" / "baselines_locked"

SEEDS_5 = (42, 43, 44, 45, 46)
SEEDS_10 = tuple(range(42, 52))
MAIN_PARAMS = dict(lambda_geo=0.15, ortho_beta=0.05, tau_vmf=20.0, kkt_steps=4, basal_mode="closed_form")
REUSE_MODELS_3TRAJ = ("GNMF", "NMF-CD", "scPNMF", "PCA", "LDVAE")
REUSE_MODELS_E12 = ("GNMF", "NMF-CD", "scPNMF", "PCA", "cNMF", "LDVAE")


def _to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32, copy=False)
    return np.asarray(mat, dtype=np.float32)


def _fit_and_infer(
    mname: str,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    cnt_tr: np.ndarray,
    cnt_te: np.ndarray,
    k: int,
    seed: int,
) -> tuple[dict, dict, bool]:
    if mname == "scManifold-NMF":
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, seed=seed, device=DEV, **MAIN_PARAMS)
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


def _nmf_cd_worker_pbmc(args: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-CPU worker for NMF-CD on pbmc68k (zero GPU usage, bit-for-bit identical to sequential)."""
    seed, k = args
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ds = load_real_dataset("pbmc68k", load_counts=False)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    fit = fit_nmf_cd_baseline(ds["x_log1p"][tr], latent_dim=k, seed=seed)
    inf = infer_nmf_cd_oos(fit, ds["x_log1p"][te])
    return seed, fit["c_bar"], inf["c_bar"], fit["h_bar"]


def _eval_one_real(
    dataset: str,
    seed: int,
    mname: str,
    c_tr_repr: np.ndarray,
    c_te_repr: np.ndarray,
    h_bar: np.ndarray | None,
    ev_hvg: CachedManifoldEvaluator,
    ev_pca: CachedManifoldEvaluator,
    t_tr: np.ndarray | None,
    t_te: np.ndarray | None,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    gene_names: np.ndarray,
    libs: dict,
    b_basal: np.ndarray | None = None,
) -> dict:
    g_hvg = ev_hvg.evaluate(c_te_repr, compute_trust=True, compute_spearman=True, compute_multi_k=True)
    g_pca = ev_pca.evaluate(c_te_repr, compute_trust=True, compute_spearman=False, compute_multi_k=False)
    oos = evaluate_oos_manifold_transfer(c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)

    rec = {
        "dataset": dataset,
        "seed": seed,
        "model": mname,
        "hvg_knn_5": g_hvg.get("knn_5", float("nan")),
        "hvg_knn_pres": g_hvg["knn_pres"],
        "hvg_knn_30": g_hvg.get("knn_30", float("nan")),
        "hvg_knn_50": g_hvg.get("knn_50", float("nan")),
        "hvg_trust": g_hvg["trust"],
        "hvg_geodesic_r": g_hvg["geodesic_r"],
        "hvg_geo_spearman": g_hvg["geodesic_spearman"],
        "knn_pres": g_pca["knn_pres"],
        "pca_trust": g_pca["trust"],
        "geodesic_r": g_pca["geodesic_r"],
        "c_dpt_rho": g_pca["c_dpt_rho"],
        "oos_t_rho": oos.get("oos_t_rho", float("nan")),
        "oos_knn_acc": oos.get("oos_knn_acc", float("nan")),
        "oos_macro_f1": oos.get("oos_macro_f1", float("nan")),
    }
    if h_bar is not None:
        hi = h_intrinsic_summary(h_bar, gene_names)
        hk = strict_hk_audit(h_bar, gene_names, b_basal=b_basal)
        rec["offdiag_cos"] = hi["offdiag_cos"]
        rec["hoyer"] = hi["hoyer"]
        rec["hk_contam_ge4"] = hk["hk_contam_ge4"]
        if not mname.startswith("PCA"):
            ora = run_unified_ora(h_bar, libs, top_l=50, q_thresh=0.05, min_or=2.0, overlap_collapse_thresh=0.50)
            rec["ora_theme_uniq"] = ora["ora_theme_uniq"]
            rec["ora_prog_cov"] = ora["ora_prog_cov"]
            rec["ora_or_uniq"] = ora["ora_or_uniq"]
        else:
            rec["ora_theme_uniq"] = float("nan")
            rec["ora_prog_cov"] = float("nan")
            rec["ora_or_uniq"] = float("nan")
    else:
        for k_na in ("offdiag_cos", "hoyer", "hk_contam_ge4", "ora_theme_uniq", "ora_prog_cov", "ora_or_uniq"):
            rec[k_na] = float("nan")
    return rec


# =============================================================================
# Stage 1: Zero-GPU Synthetic Multi-Threshold + Continuous Subspace Summary
# =============================================================================
def run_stage_synth() -> None:
    print("\n=== [Stage 1: synth] Multi-Threshold Recovery & Continuous Subspace Summary (0 GPU) ===", flush=True)
    sim5 = pd.read_csv(OUT_DIR / "sim_by_seed_5s.csv")
    sub5 = pd.read_csv(OUT_DIR / "p0f_synthetic_subspace_by_seed.csv")

    merged = sim5.merge(
        sub5[["dataset", "model", "seed", "subspace_r2_c", "subspace_cca_c", "signed_h_corr_mean", "signed_h_corr_min"]],
        on=["dataset", "model", "seed"],
        how="left",
    )
    for tau_pct in (70, 75, 80, 85, 90):
        merged[f"rec_ge_{tau_pct}"] = (
            (merged["cos_min"] >= (tau_pct / 100.0)) & (merged["dead_factors"] == 0)
        ).astype(int)

    keep_cols = [
        "dataset", "model", "seed",
        "knn_pres", "geodesic_r", "knn_t_r2",
        "cos_mean", "cos_min", "dead_factors",
        "subspace_r2_c", "subspace_cca_c", "signed_h_corr_mean", "signed_h_corr_min",
        "rec_ge_70", "rec_ge_75", "rec_ge_80", "rec_ge_85", "rec_ge_90",
    ]
    merged[keep_cols].to_csv(OUT_DIR / "v21_synthetic_multithreshold_5s.csv", index=False, encoding="utf-8-sig")

    num_cols = [c for c in keep_cols if c not in ("dataset", "model", "seed")]
    # Macro mean over 4 datasets (each dataset averaged across 5 seeds)
    by_ds = merged.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    macro = by_ds.groupby("model", sort=False)[num_cols].mean().reset_index()
    macro.insert(0, "dataset", "ALL_4_SYNTH_MACRO")
    summary = pd.concat([macro, by_ds], ignore_index=True)
    summary.to_csv(OUT_DIR / "v21_synthetic_summary_5s.csv", index=False, encoding="utf-8-sig")
    print(macro[["model", "geodesic_r", "cos_mean", "cos_min", "dead_factors", "subspace_r2_c", "subspace_cca_c", "rec_ge_70", "rec_ge_80", "rec_ge_85", "rec_ge_90"]].round(4).to_string(index=False))


# =============================================================================
# Stage 2: 3 Trajectories + GSE132188 (Reuse exact-parity v1.7 baselines + run remaining)
# =============================================================================
def run_stage_traj3_e12() -> None:
    print("\n=== [Stage 2: traj3_e12] Unified 5-Seed Evaluation on 3 Trajectories & GSE132188 ===", flush=True)
    t0 = time.perf_counter()

    # Load verified exact-parity v1.7 locked baseline CSVs (excluding NN-MLP-AE (Signed))
    v17_3t = pd.read_csv(V17_LOCKED_DIR / "unified_3traj_5s_v17.csv")
    v17_3t = v17_3t[v17_3t["model"].isin(REUSE_MODELS_3TRAJ)].copy()
    v17_stab = pd.read_csv(V17_LOCKED_DIR / "unified_stability_5s_v17.csv")
    v17_stab = v17_stab[
        v17_stab["model"].isin(REUSE_MODELS_3TRAJ)
        & v17_stab["dataset"].isin(("paul15", "pancreas", "bonemarrow"))
    ].copy()
    v17_bio = pd.read_csv(V17_LOCKED_DIR / "unified_bio_stratified_5s_v17.csv")
    v17_bio = v17_bio[v17_bio["model"].isin(REUSE_MODELS_3TRAJ)].copy()
    v17_mk = pd.read_csv(V17_LOCKED_DIR / "unified_markers_5s_v17.csv")
    v17_mk = v17_mk[v17_mk["model"].isin(REUSE_MODELS_3TRAJ)].copy()
    v17_e12 = pd.read_csv(V17_LOCKED_DIR / "unified_e12_5s_v17.csv")
    v17_e12 = v17_e12[v17_e12["model"].isin(REUSE_MODELS_E12)].copy()

    real_rows: list[dict] = v17_3t.to_dict(orient="records")
    native_ora_rows: list[dict] = []
    stab_rows: list[dict] = v17_stab.to_dict(orient="records")
    bio_rows: list[dict] = v17_bio.to_dict(orient="records")
    mk_rows: list[dict] = v17_mk.to_dict(orient="records")

    # Run models not in REUSE_MODELS_3TRAJ + spherical coordinate protocols for LDVAE & PCA + native ORA for cNMF & scHPF
    run_models_3t = ("scManifold-NMF", "cNMF", "scHPF", "LDVAE", "PCA")
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_te = hvg_cosine_ref(x_tr, x_te)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        lbl_df = ds["labels_df"]

        h_runs: dict[str, list[np.ndarray]] = {m: [] for m in ("scManifold-NMF", "cNMF", "scHPF")}

        for sd in SEEDS_5:
            ev_hvg = CachedManifoldEvaluator(hvg_te, t_ref=t_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd)
            ev_pca = CachedManifoldEvaluator(z_te, t_ref=t_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd)

            for mname in run_models_3t:
                fit, inf, is_unc = _fit_and_infer(mname, x_tr, x_te, cnt_tr, cnt_te, k=k, seed=sd)
                c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
                c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]

                if mname in ("scManifold-NMF", "cNMF", "scHPF"):
                    h_runs[mname].append(fit["h_bar"].copy())
                    c_tr_r = prepare_manifold_repr(c_tr_raw, False)
                    c_te_r = prepare_manifold_repr(c_te_raw, False)
                    rec = _eval_one_real(
                        rnm, sd, mname, c_tr_r, c_te_r, fit["h_bar"],
                        ev_hvg, ev_pca, t_tr, t_te, y_tr, y_te, ds["gene_names"], libs, b_basal=fit.get("b_basal"),
                    )
                    real_rows.append(rec)

                    if mname == "cNMF":
                        o_nat = run_unified_ora(fit["h_sc_bar"], libs, top_l=50, q_thresh=0.05, min_or=2.0)
                        hi_nat = h_intrinsic_summary(fit["h_sc_bar"], ds["gene_names"])
                        native_ora_rows.append({
                            "dataset": rnm, "seed": sd, "model": "cNMF (Native h_sc)",
                            "offdiag_cos": hi_nat["offdiag_cos"], **o_nat,
                        })
                    elif mname == "scHPF":
                        o_nat = run_unified_ora(fit["h_gene_score"], libs, top_l=50, q_thresh=0.05, min_or=2.0)
                        hi_nat = h_intrinsic_summary(fit["h_gene_score"], ds["gene_names"])
                        native_ora_rows.append({
                            "dataset": rnm, "seed": sd, "model": "scHPF (Native gene_score)",
                            "offdiag_cos": hi_nat["offdiag_cos"], **o_nat,
                        })

                    if rnm in CANONICAL_MARKERS:
                        mk = marker_specificity_continuous(fit["h_bar"], ds["gene_names"], rnm)
                        mk_rows.append({"dataset": rnm, "seed": sd, "model": mname, **mk})
                        if mname == "cNMF":
                            mk_n = marker_specificity_continuous(fit["h_sc_bar"], ds["gene_names"], rnm)
                            mk_rows.append({"dataset": rnm, "seed": sd, "model": "cNMF (Native h_sc)", **mk_n})

                    if rnm in ("pancreas", "bonemarrow"):
                        targets = (
                            [("pancreas:S_score", lbl_df["S_score"].values), ("pancreas:G2M_score", lbl_df["G2M_score"].values)]
                            if rnm == "pancreas"
                            else [("bonemarrow:Palantir_PT", lbl_df["palantir_pseudotime"].values), ("bonemarrow:Palantir_DP", lbl_df["palantir_diff_potential"].values)]
                        )
                        for tname, y_vec in targets:
                            sb = stratified_bootstrap_r2(c_tr_r, c_te_r, y_vec[tr], y_vec[te], y_te, n_boot=1000, seed=sd)
                            bio_rows.append({"task": tname, "seed": sd, "model": mname, **sb})

                else:
                    # Spherical_L2 variant for LDVAE & PCA (native already in v17_3t / v17_bio)
                    c_tr_sp, c_te_sp = row_l2(c_tr_raw), row_l2(c_te_raw)
                    rec_sp = _eval_one_real(
                        rnm, sd, f"{mname} (Spherical_L2)", c_tr_sp, c_te_sp, fit.get("h_bar"),
                        ev_hvg, ev_pca, t_tr, t_te, y_tr, y_te, ds["gene_names"], libs,
                    )
                    real_rows.append(rec_sp)
                    if mname == "LDVAE" and rnm in ("pancreas", "bonemarrow"):
                        targets = (
                            [("pancreas:S_score", lbl_df["S_score"].values), ("pancreas:G2M_score", lbl_df["G2M_score"].values)]
                            if rnm == "pancreas"
                            else [("bonemarrow:Palantir_PT", lbl_df["palantir_pseudotime"].values), ("bonemarrow:Palantir_DP", lbl_df["palantir_diff_potential"].values)]
                        )
                        for tname, y_vec in targets:
                            sb = stratified_bootstrap_r2(c_tr_sp, c_te_sp, y_vec[tr], y_vec[te], y_te, n_boot=1000, seed=sd)
                            bio_rows.append({"task": tname, "seed": sd, "model": "LDVAE (Spherical_L2)", **sb})

            torch.cuda.empty_cache()

        for mname in ("scManifold-NMF", "cNMF", "scHPF"):
            st = stability_multik(h_runs[mname], ks=(20, 50, 100))
            stab_rows.append({"dataset": rnm, "model": mname, **st})
        print(f"  [traj3] {rnm} done ({(time.perf_counter()-t0)/60.0:.1f} min).", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te
        gc.collect()
        torch.cuda.empty_cache()

    # --- GSE132188 pancreas_e12_e15 ---
    ds_dir = DATA_DIR / "pancreas_e12_e15"
    adata = ad.read_h5ad(ds_dir / "model_input.h5ad")
    lbl_df = pd.read_csv(ds_dir / "labels_for_evaluation.csv")
    split = np.asarray(lbl_df["split"].astype(str).tolist(), dtype=np.str_)
    tr, te = split == "train", split == "test"
    x_all = _to_dense_f32(adata.X)
    cnt_all = _to_dense_f32(adata.layers["counts"])
    x_tr, x_te = x_all[tr], x_all[te]
    cnt_tr, cnt_te = cnt_all[tr], cnt_all[te]
    day_tr = lbl_df["embryonic_day"].values[tr].astype(np.float64)
    day_te = lbl_df["embryonic_day"].values[te].astype(np.float64)
    day_str_tr = np.asarray(lbl_df["embryonic_day_str"].astype(str).tolist(), dtype=np.str_)[tr]
    day_str_te = np.asarray(lbl_df["embryonic_day_str"].astype(str).tolist(), dtype=np.str_)[te]
    genes = np.asarray(adata.var_names.astype(str).tolist(), dtype=np.str_)
    hvg_te = hvg_cosine_ref(x_tr, x_te)

    e12_rows: list[dict] = v17_e12.to_dict(orient="records")
    for sd in SEEDS_5:
        ev_hvg = CachedManifoldEvaluator(hvg_te, t_ref=day_te, labels_ref=day_str_te, k_nbr=15, max_sub=1500, seed=sd)
        for mname in ("scManifold-NMF", "scHPF", "LDVAE"):
            fit, inf, is_unc = _fit_and_infer(mname, x_tr, x_te, cnt_tr, cnt_te, k=12, seed=sd)
            c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
            c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
            if mname == "LDVAE":
                # Native LDVAE already in v17_e12; add Spherical_L2
                mlbl, ctr_m, cte_m = "LDVAE (Spherical_L2)", row_l2(c_tr_raw), row_l2(c_te_raw)
            else:
                mlbl = mname
                ctr_m, cte_m = prepare_manifold_repr(c_tr_raw, False), prepare_manifold_repr(c_te_raw, False)

            sb = stratified_bootstrap_r2(ctr_m, cte_m, day_tr, day_te, day_str_te, n_boot=1000, seed=sd)
            rp = linear_ridge_probe_r2(ctr_m, cte_m, day_tr, day_te)
            clf = KNeighborsClassifier(n_neighbors=15).fit(ctr_m, day_str_tr)
            day_f1 = float(f1_score(day_str_te, clf.predict(cte_m), average="macro", zero_division=0))
            gh = ev_hvg.evaluate(cte_m, compute_trust=True, compute_spearman=True, compute_multi_k=False)
            hi = h_intrinsic_summary(fit["h_bar"], genes)
            e12_rows.append({
                "seed": sd, "model": mlbl,
                "day_r2": sb["r2"], "day_spearman": sb["spearman_rho"], "day_mae": sb["mae"],
                "day_strat_ci_lo": sb["strat_ci_lo"], "day_strat_ci_hi": sb["strat_ci_hi"],
                "day_ridge_r2": rp["ridge_r2"], "day_ridge_mae": rp["ridge_mae"],
                "day_macro_f1": round(day_f1, 4),
                "hvg_knn_pres": gh["knn_pres"], "hvg_trust": gh["trust"],
                "hvg_geodesic_r": gh["geodesic_r"], "hvg_geo_spearman": gh["geodesic_spearman"],
                "offdiag_cos": hi["offdiag_cos"],
            })
        torch.cuda.empty_cache()

    pd.DataFrame(real_rows).to_csv(OUT_DIR / "v21_part_traj3_real.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(native_ora_rows).to_csv(OUT_DIR / "v21_part_traj3_native_ora.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stab_rows).to_csv(OUT_DIR / "v21_part_traj3_stability.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bio_rows).to_csv(OUT_DIR / "v21_bio_stratified_5s.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mk_rows).to_csv(OUT_DIR / "v21_markers_5s.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(e12_rows).to_csv(OUT_DIR / "v21_e12_5s.csv", index=False, encoding="utf-8-sig")
    print(f"[DONE stage traj3_e12] finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


# =============================================================================
# Stage 3: 10-Seed E1b/E2 Ablation Pooled-BH ORA Themes + HVG Geometry
# =============================================================================
def run_stage_ablation10() -> None:
    print("\n=== [Stage 3: ablation10] 10-Seed E1b/E2 Pooled-BH ORA Themes & HVG Geometry ===", flush=True)
    t0 = time.perf_counter()
    variants = [
        ("Full (Closed-Form b*)", dict(basal_mode="closed_form")),
        ("MU Basal (b_mu)", dict(basal_mode="mu")),
        ("Deep Prox (T=16)", dict(kkt_steps=16)),
        ("w/o vMF-KL (lambda_geo=0)", dict(lambda_geo=0.0)),
        ("Linear (T=0)", dict(kkt_steps=0)),
        ("Unanchored (gamma=0, T=4)", dict(gamma_prox=0.0, kkt_steps=4)),
        ("w/o Stiefel Ortho (beta=0)", dict(ortho_beta=0.0)),
        ("w/o Basal (no b)", dict(use_bias=False)),
    ]

    rows: list[dict] = []
    stab_map: dict[tuple[str, str], dict] = {}
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=False)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_te = hvg_cosine_ref(x_tr, x_te)
        libs = load_pathway_libraries(ds["gene_names"])
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_te = ds["y_all"][te]
        h_runs: dict[str, list[np.ndarray]] = {v: [] for v, _ in variants}

        for sd in SEEDS_10:
            ev_hvg = CachedManifoldEvaluator(hvg_te, t_ref=t_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd)
            ev_pca = CachedManifoldEvaluator(z_te, t_ref=t_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd)
            for vname, ov in variants:
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, seed=sd, device=DEV, **{**MAIN_PARAMS, **ov})
                inf = infer_oos(fit, x_te, device=DEV)
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                gh = ev_hvg.evaluate(c_te_r, compute_trust=True, compute_spearman=True, compute_multi_k=False)
                gp = ev_pca.evaluate(c_te_r, compute_trust=True, compute_spearman=False, compute_multi_k=False)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                ora = run_unified_ora(fit["h_bar"], libs, top_l=50, q_thresh=0.05, min_or=2.0)
                recon = inf["c_bar"] @ fit["h_bar"]
                if fit.get("b_basal") is not None:
                    recon = recon + fit["b_basal"].reshape(1, -1)
                tmse = round(float(np.mean((x_te - recon) ** 2, dtype=np.float64)), 6)
                h_runs[vname].append(fit["h_bar"].copy())
                rows.append({
                    "dataset": rnm, "variant": vname, "seed": sd,
                    "hvg_knn_pres": gh["knn_pres"], "hvg_trust": gh["trust"],
                    "hvg_geodesic_r": gh["geodesic_r"], "hvg_geo_spearman": gh["geodesic_spearman"],
                    "knn_pres": gp["knn_pres"], "geodesic_r": gp["geodesic_r"],
                    "offdiag_cos": hi["offdiag_cos"], "test_mse": tmse,
                    "ora_theme_uniq": ora["ora_theme_uniq"],
                    "ora_prog_cov": ora["ora_prog_cov"],
                    "ora_or_uniq": ora["ora_or_uniq"],
                })
        for vname, _ in variants:
            stab_map[(rnm, vname)] = stability_multik(h_runs[vname], ks=(20, 50, 100))
        print(f"  [ablation10] {rnm} done ({(time.perf_counter()-t0)/60.0:.1f} min).", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v21_e1_e2_ablation_10s_by_seed.csv", index=False, encoding="utf-8-sig")
    num_c = [c for c in df.columns if c not in ("dataset", "variant", "seed")]
    by_ds = df.groupby(["dataset", "variant"], sort=False)[num_c].mean().reset_index()
    for col in ("cos_stab", "j20", "j50", "j100"):
        by_ds[f"{col}_10seed"] = [stab_map[(r.dataset, r.variant)][col] for r in by_ds.itertuples(index=False)]
    macro = by_ds.groupby("variant", sort=False)[[c for c in by_ds.columns if c not in ("dataset", "variant")]].mean().reset_index()
    macro.insert(0, "dataset", "ALL_3_TRAJ_MACRO")
    pd.concat([macro, by_ds], ignore_index=True).to_csv(
        OUT_DIR / "v21_e1_e2_ablation_10s_summary.csv", index=False, encoding="utf-8-sig"
    )
    print(macro[["variant", "knn_pres", "geodesic_r", "hvg_geodesic_r", "hvg_trust", "test_mse", "offdiag_cos", "ora_theme_uniq", "ora_prog_cov", "j50_10seed"]].round(4).to_string(index=False))
    print(f"[DONE stage ablation10] finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


# =============================================================================
# Stage 4: Large Benchmarks (kang2018_donor & pbmc68k) — All 7 Non-LDVAE Methods x 5 Seeds
# =============================================================================
def run_stage_large_fast() -> None:
    print("\n=== [Stage 4: large_fast] 5-Seed Unified Audit on kang2018_donor & pbmc68k (7 Non-LDVAE Methods) ===", flush=True)
    t0 = time.perf_counter()
    real_rows: list[dict] = []
    native_ora_rows: list[dict] = []
    stab_rows: list[dict] = []

    for rnm, k in (("kang2018_donor", 12), ("pbmc68k", 16)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_te = hvg_cosine_ref(x_tr, x_te)
        libs = load_pathway_libraries(ds["gene_names"])
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        evs_hvg = {sd: CachedManifoldEvaluator(hvg_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd) for sd in SEEDS_5}
        evs_pca = {sd: CachedManifoldEvaluator(z_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd) for sd in SEEDS_5}

        # Fast GPU / CPU models sequentially
        seq_models = ("scManifold-NMF", "scHPF", "scPNMF", "PCA", "cNMF", "GNMF")
        if rnm == "kang2018_donor":
            seq_models = seq_models + ("NMF-CD",)

        for mname in seq_models:
            h_runs: list[np.ndarray] = []
            for sd in SEEDS_5:
                fit, inf, is_unc = _fit_and_infer(mname, x_tr, x_te, cnt_tr, cnt_te, k=k, seed=sd)
                h_runs.append(fit["h_bar"].copy())
                c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
                c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
                c_tr_r = prepare_manifold_repr(c_tr_raw, is_unc)
                c_te_r = prepare_manifold_repr(c_te_raw, is_unc)
                real_rows.append(_eval_one_real(
                    rnm, sd, mname, c_tr_r, c_te_r, fit["h_bar"],
                    evs_hvg[sd], evs_pca[sd], None, None, y_tr, y_te, ds["gene_names"], libs, b_basal=fit.get("b_basal"),
                ))
                if mname == "PCA":
                    real_rows.append(_eval_one_real(
                        rnm, sd, "PCA (Spherical_L2)", row_l2(c_tr_raw), row_l2(c_te_raw), fit["h_bar"],
                        evs_hvg[sd], evs_pca[sd], None, None, y_tr, y_te, ds["gene_names"], libs,
                    ))
                elif mname == "cNMF":
                    o_nat = run_unified_ora(fit["h_sc_bar"], libs, top_l=50, q_thresh=0.05, min_or=2.0)
                    hi_nat = h_intrinsic_summary(fit["h_sc_bar"], ds["gene_names"])
                    native_ora_rows.append({
                        "dataset": rnm, "seed": sd, "model": "cNMF (Native h_sc)",
                        "offdiag_cos": hi_nat["offdiag_cos"], **o_nat,
                    })
                elif mname == "scHPF":
                    o_nat = run_unified_ora(fit["h_gene_score"], libs, top_l=50, q_thresh=0.05, min_or=2.0)
                    hi_nat = h_intrinsic_summary(fit["h_gene_score"], ds["gene_names"])
                    native_ora_rows.append({
                        "dataset": rnm, "seed": sd, "model": "scHPF (Native gene_score)",
                        "offdiag_cos": hi_nat["offdiag_cos"], **o_nat,
                    })
            st = stability_multik(h_runs, ks=(20, 50, 100))
            stab_rows.append({"dataset": rnm, "model": mname, **st})
            print(f"  [large_fast] {rnm} / {mname} (5 seeds) done ({(time.perf_counter()-t0)/60.0:.1f} min).", flush=True)
            torch.cuda.empty_cache()

        # Parallelize pure-CPU NMF-CD across 5 seeds on pbmc68k (~5.5 min instead of 26 min; zero GPU!)
        if rnm == "pbmc68k":
            print("  [large_fast] pbmc68k / NMF-CD running 5 seeds in parallel on CPU (0 GPU VRAM)...", flush=True)
            with ProcessPoolExecutor(max_workers=5) as ex:
                nmf_res = list(ex.map(_nmf_cd_worker_pbmc, [(sd, k) for sd in SEEDS_5]))
            h_runs_nmf: list[np.ndarray] = []
            for sd, c_tr_bar, c_te_bar, h_bar in nmf_res:
                h_runs_nmf.append(h_bar)
                real_rows.append(_eval_one_real(
                    rnm, sd, "NMF-CD", prepare_manifold_repr(c_tr_bar, False), prepare_manifold_repr(c_te_bar, False),
                    h_bar, evs_hvg[sd], evs_pca[sd], None, None, y_tr, y_te, ds["gene_names"], libs,
                ))
            st_nmf = stability_multik(h_runs_nmf, ks=(20, 50, 100))
            stab_rows.append({"dataset": rnm, "model": "NMF-CD", **st_nmf})
            print(f"  [large_fast] pbmc68k / NMF-CD (5 seeds) done ({(time.perf_counter()-t0)/60.0:.1f} min).", flush=True)

        del ds, x_tr, x_te, cnt_tr, cnt_te, hvg_te, evs_hvg, evs_pca
        gc.collect()
        torch.cuda.empty_cache()

    pd.DataFrame(real_rows).to_csv(OUT_DIR / "v21_part_large_fast_real.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(native_ora_rows).to_csv(OUT_DIR / "v21_part_large_fast_native_ora.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stab_rows).to_csv(OUT_DIR / "v21_part_large_fast_stability.csv", index=False, encoding="utf-8-sig")
    print(f"[DONE stage large_fast] finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


# =============================================================================
# Stage 5: Large Benchmarks — LDVAE (Native + Spherical) x 5 Seeds (Sequential GPU)
# =============================================================================
def run_stage_large_ldvae() -> None:
    print("\n=== [Stage 5: large_ldvae] 5-Seed LDVAE Audit on kang2018_donor & pbmc68k (Single GPU) ===", flush=True)
    t0 = time.perf_counter()
    real_rows: list[dict] = []
    stab_rows: list[dict] = []

    for rnm, k in (("kang2018_donor", 12), ("pbmc68k", 16)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_te = hvg_cosine_ref(x_tr, x_te)
        libs = load_pathway_libraries(ds["gene_names"])
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        h_runs: list[np.ndarray] = []
        for sd in SEEDS_5:
            ev_hvg = CachedManifoldEvaluator(hvg_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd)
            ev_pca = CachedManifoldEvaluator(z_te, labels_ref=y_te, k_nbr=15, max_sub=1500, seed=sd)
            fit, inf, _ = _fit_and_infer("LDVAE", x_tr, x_te, cnt_tr, cnt_te, k=k, seed=sd)
            h_runs.append(fit["h_bar"].copy())
            c_tr_raw, c_te_raw = fit["c_manifold_tr"], inf["c_manifold"]
            real_rows.append(_eval_one_real(
                rnm, sd, "LDVAE", c_tr_raw, c_te_raw, fit["h_bar"],
                ev_hvg, ev_pca, None, None, y_tr, y_te, ds["gene_names"], libs,
            ))
            real_rows.append(_eval_one_real(
                rnm, sd, "LDVAE (Spherical_L2)", row_l2(c_tr_raw), row_l2(c_te_raw), fit["h_bar"],
                ev_hvg, ev_pca, None, None, y_tr, y_te, ds["gene_names"], libs,
            ))
            print(f"  [large_ldvae] {rnm} seed={sd} done ({(time.perf_counter()-t0)/60.0:.1f} min).", flush=True)
            torch.cuda.empty_cache()

        st = stability_multik(h_runs, ks=(20, 50, 100))
        stab_rows.append({"dataset": rnm, "model": "LDVAE", **st})

        # Checkpoint after each dataset
        pd.DataFrame(real_rows).to_csv(OUT_DIR / "v21_part_large_ldvae_real.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(stab_rows).to_csv(OUT_DIR / "v21_part_large_ldvae_stability.csv", index=False, encoding="utf-8-sig")
        del ds, x_tr, x_te, cnt_tr, cnt_te, hvg_te
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[DONE stage large_ldvae] finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


# =============================================================================
# Stage 6: Merge & Validate Canonical v2.1 CSVs
# =============================================================================
def run_stage_merge() -> None:
    print("\n=== [Stage 6: merge] Validating & Merging Canonical v2.1 5-Seed CSVs ===", flush=True)
    real_parts = [
        pd.read_csv(OUT_DIR / "v21_part_traj3_real.csv"),
        pd.read_csv(OUT_DIR / "v21_part_large_fast_real.csv"),
        pd.read_csv(OUT_DIR / "v21_part_large_ldvae_real.csv"),
    ]
    real_all = pd.concat(real_parts, ignore_index=True).drop_duplicates(subset=["dataset", "seed", "model"], keep="last")

    nat_parts = [
        pd.read_csv(OUT_DIR / "v21_part_traj3_native_ora.csv"),
        pd.read_csv(OUT_DIR / "v21_part_large_fast_native_ora.csv"),
    ]
    nat_all = pd.concat(nat_parts, ignore_index=True).drop_duplicates(subset=["dataset", "seed", "model"], keep="last")

    stab_parts = [
        pd.read_csv(OUT_DIR / "v21_part_traj3_stability.csv"),
        pd.read_csv(OUT_DIR / "v21_part_large_fast_stability.csv"),
        pd.read_csv(OUT_DIR / "v21_part_large_ldvae_stability.csv"),
    ]
    stab_all = pd.concat(stab_parts, ignore_index=True).drop_duplicates(subset=["dataset", "model"], keep="last")
    stab_all = stab_all[stab_all["dataset"].isin(("paul15", "pancreas", "bonemarrow", "kang2018_donor", "pbmc68k"))].copy()

    # Sanity checks: 5 datasets x 10 models (8 + 2 spherical) x 5 seeds = 250 rows; stability = 5 x 8 = 40 rows; native ORA = 5 x 2 x 5 = 50 rows
    assert len(real_all) == 250, f"Expected 250 rows in v21_real_5s.csv, got {len(real_all)}"
    assert len(stab_all) == 40, f"Expected 40 rows in v21_stability_5s.csv, got {len(stab_all)}"
    assert len(nat_all) == 50, f"Expected 50 rows in v21_real_native_ora_5s.csv, got {len(nat_all)}"

    real_all.to_csv(OUT_DIR / "v21_real_5s.csv", index=False, encoding="utf-8-sig")
    nat_all.to_csv(OUT_DIR / "v21_real_native_ora_5s.csv", index=False, encoding="utf-8-sig")
    stab_all.to_csv(OUT_DIR / "v21_stability_5s.csv", index=False, encoding="utf-8-sig")

    # Print crisp 3-trajectory & 5-dataset macro means
    for label, dsets in (
        ("3-Trajectory Macro Mean (5 Seeds)", ["paul15", "pancreas", "bonemarrow"]),
        ("All 5 Core Real Macro Mean (5 Seeds)", ["paul15", "pancreas", "bonemarrow", "kang2018_donor", "pbmc68k"]),
    ):
        sub = real_all[real_all["dataset"].isin(dsets)]
        cols = ["hvg_geodesic_r", "hvg_trust", "knn_pres", "geodesic_r", "offdiag_cos", "ora_theme_uniq", "ora_prog_cov"]
        m_df = sub.groupby(["dataset", "model"], sort=False)[cols].mean().groupby("model", sort=False).mean().reset_index()
        st_sub = stab_all[stab_all["dataset"].isin(dsets)].groupby("model", sort=False)[["cos_stab", "j20", "j50", "j100"]].mean().reset_index()
        m_df = m_df.merge(st_sub, on="model", how="left")
        print(f"\n--- {label} ---")
        print(m_df.round(4).to_string(index=False))

    # Clean temporary partial CSVs after successful validation
    for p in OUT_DIR.glob("v21_part_*.csv"):
        p.unlink()
    print("\n[OK] Merged canonical v2.1 CSVs and removed temporary v21_part_*.csv files.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("synth", "traj3_e12", "ablation10", "large_fast", "large_ldvae", "merge", "all"),
        default="all",
    )
    args = parser.parse_args()
    if args.stage in ("synth", "all"):
        run_stage_synth()
    if args.stage in ("traj3_e12", "all"):
        run_stage_traj3_e12()
    if args.stage in ("ablation10", "all"):
        run_stage_ablation10()
    if args.stage in ("large_fast", "all"):
        run_stage_large_fast()
    if args.stage in ("large_ldvae", "all"):
        run_stage_large_ldvae()
    if args.stage in ("merge", "all"):
        run_stage_merge()


if __name__ == "__main__":
    main()
