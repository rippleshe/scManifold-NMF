"""P1 Independent External Biological Validation Benchmarks (Zero Leakage, Raw UMI Counts).

Evaluates scManifold-NMF + all 6 baselines (cNMF, scHPF, scPNMF, GNMF, NMF-CD, LDVAE) + PCA ref on:
  1. szabo2019_tcell   (GSE126030, Nature Communications 2019):
     2-fold cross-donor CV across 4 independent human donors x 4 physical organs (Lung, BM, LN, Blood)
     x paired Resting vs anti-CD3/CD28 activation (fold-wise train-donor-only 2000 HVGs, 3 seeds/fold).
  2. haber2017_salmhelm (GSE92332, Nature 2017):
     Cross-species, cross-organ mouse intestinal epithelium pathogen infection (Control vs Salmonella /
     H. polygyrus) across 8 original author epithelial cell lineages (5 seeds, K=10).
  3. pancreas_e12_e15  (GSE132188, Development 2019):
     Full 4 real physical embryonic sampling days (E12.5, E13.5, E14.5, E15.5) for physical wall-clock
     developmental time extrapolation (zero expression-derived pseudotime circularity, 5 seeds, K=12).
"""
from __future__ import annotations

import gc
import os
import sys
import time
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

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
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
from benchmarks.metrics import (
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    h_intrinsic_summary,
    load_collectri_regulons,
    prepare_manifold_repr,
    run_collectri_tf_audit,
)
from benchmarks.run_stats_and_donor_audit import _hvg_cosine_ref, _row_l2

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4, basal_mode="closed_form")
MODELS_7 = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE")
MODELS_8 = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA")


def _to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32, copy=False)
    return np.asarray(mat, dtype=np.float32)


def _fit_infer(mname: str, x_tr: np.ndarray, x_te: np.ndarray, cnt_tr: np.ndarray, cnt_te: np.ndarray, k: int, seed: int, bnd) -> tuple[dict, dict, bool]:
    if mname == "scManifold-NMF":
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=seed, device=DEV, **MAIN_PARAMS)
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
    raise ValueError(mname)


# =============================================================================
# 1. GSE126030 (Szabo 2019): 2-Fold Cross-Donor x 4-Organ anti-CD3/CD28 Decoupling
# =============================================================================
def run_szabo2019_cross_donor() -> None:
    print("\n=== [P1-1] GSE126030 (Szabo 2019) Cross-Donor x 4-Organ anti-CD3/CD28 Decoupling ===", flush=True)
    adata_full = ad.read_h5ad(DATA_DIR / "szabo2019_tcell" / "full_raw_counts.h5ad")
    donors_all = np.asarray(adata_full.obs["donor"].astype(str).tolist(), dtype=np.str_)
    tissues_all = np.asarray(adata_full.obs["tissue"].astype(str).tolist(), dtype=np.str_)
    stims_all = np.asarray(adata_full.obs["stim"].astype(str).tolist(), dtype=np.str_)
    lib_full = np.maximum(np.asarray(adata_full.X.sum(axis=1), dtype=np.float64).ravel(), 1.0)

    folds = [
        ("Fold1_Test_D2_B", ("Tissue donor 2", "Blood donor B")),
        ("Fold2_Test_D1_A", ("Tissue donor 1", "Blood donor A")),
    ]
    rows: list[dict] = []
    tf_rows: list[dict] = []

    for fname, te_donors in folds:
        te_mask = np.isin(donors_all, te_donors)
        tr_mask = ~te_mask

        # Strict fold-wise train-donor-only gene filter + Seurat v3 top-2000 HVG
        ad_tr = adata_full[tr_mask].copy()
        sc.pp.filter_genes(ad_tr, min_cells=3)
        sc.pp.highly_variable_genes(ad_tr, flavor="seurat_v3", n_top_genes=2000, subset=False)
        hvgs = ad_tr.var_names[ad_tr.var["highly_variable"].values].tolist()
        del ad_tr

        ad_sub = adata_full[:, hvgs].copy()
        cnt_all = _to_dense_f32(ad_sub.X)
        x_all = np.log1p(cnt_all * (1e4 / lib_full[:, None])).astype(np.float32)
        genes_fold = np.asarray(hvgs, dtype=np.str_)

        x_tr, x_te = x_all[tr_mask], x_all[te_mask]
        cnt_tr, cnt_te = cnt_all[tr_mask], cnt_all[te_mask]
        lib_tr, lib_te = lib_full[tr_mask], lib_full[te_mask]
        y_tr, y_te = tissues_all[tr_mask], tissues_all[te_mask]
        s_tr, s_te = stims_all[tr_mask], stims_all[te_mask]
        d_te = donors_all[te_mask]

        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        tf_sets = load_collectri_regulons(genes_fold)

        for sd in (42, 43, 44):
            for mname in MODELS_7:
                fit, inf, is_unc = _fit_infer(mname, x_tr, x_te, cnt_tr, cnt_te, k=12, seed=sd, bnd=bnd)
                c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
                c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
                c_tr_r = prepare_manifold_repr(c_tr_raw, is_unc)
                c_te_r = prepare_manifold_repr(c_te_raw, is_unc)

                is_cnt = mname in ("cNMF", "scHPF")
                # Measure anti-CD3/CD28 activation AUC vs physical organ-of-origin leakage eta^2
                dec = evaluate_kang_ifn_decoupling(
                    fit["c_bar"], s_tr, inf["c_bar"], y_te, s_te,
                    lib_tr=(lib_tr if is_cnt else None), lib_te=(lib_te if is_cnt else None),
                    allow_signed=(mname == "LDVAE"),
                )
                # Also compute tissue leakage strictly within the single multi-organ held-out donor (3 organs: Lung, BM, LN)
                td_name = [d for d in te_donors if "Tissue" in d][0]
                td_m = d_te == td_name
                dec_3org = evaluate_kang_ifn_decoupling(
                    fit["c_bar"], s_tr, inf["c_bar"][td_m], y_te[td_m], s_te[td_m],
                    lib_tr=(lib_tr if is_cnt else None), lib_te=(lib_te[td_m] if is_cnt else None),
                    allow_signed=(mname == "LDVAE"),
                )
                g_hvg = evaluate_manifold_geometry(c_te_r, hvg_ref_te, labels_ref=y_te, seed=sd)
                hi = h_intrinsic_summary(fit["h_bar"], genes_fold)
                clf = KNeighborsClassifier(n_neighbors=15).fit(c_tr_r, y_tr)
                oos_f1 = float(f1_score(y_te, clf.predict(c_te_r), average="macro", zero_division=0))

                rows.append({
                    "fold": fname, "seed": sd, "model": mname,
                    "act_auc": dec["ifn_auc"],
                    "act_tissue_eta2_4org": dec["ifn_ct_eta2"],
                    "act_tissue_eta2_3org_single_donor": dec_3org["ifn_ct_eta2"],
                    "hvg_knn_pres": g_hvg["knn_pres"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"],
                    "offdiag_cos": hi["offdiag_cos"],
                    "oos_tissue_macro_f1": round(oos_f1, 4),
                })
                if sd == 42 and fname.startswith("Fold1") and tf_sets:
                    tf_r = run_collectri_tf_audit(fit["h_bar"], genes_fold, tf_sets, top_l=50, q_thresh=0.05)
                    tf_rows.append({"dataset": "szabo2019_tcell", "model": mname, **tf_r})
        print(f"  [Szabo2019] {fname} (3 seeds x 7 methods) done.", flush=True)
        del ad_sub, cnt_all, x_all, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "p1_szabo2019_by_fold_seed.csv", index=False, encoding="utf-8-sig")
    num_c = ["act_auc", "act_tissue_eta2_4org", "act_tissue_eta2_3org_single_donor", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos", "oos_tissue_macro_f1"]
    summ = df.groupby("model", sort=False)[num_c].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(c).rstrip("_") for c in summ.columns]
    summ.to_csv(OUT_DIR / "p1_szabo2019_summary.csv", index=False, encoding="utf-8-sig")
    if tf_rows:
        pd.DataFrame(tf_rows).to_csv(OUT_DIR / "case_studies" / "p1_szabo2019_collectri.csv", index=False, encoding="utf-8-sig")
    print("\n--- P1-1 Szabo2019 Cross-Donor Summary (2 Folds x 3 Seeds = 6 Runs) ---")
    print(df.groupby("model", sort=False)[num_c].mean().round(4).to_string())


# =============================================================================
# 2. GSE92332_SalmHelm (Haber 2017): Intestinal Epithelium Infection Decoupling
# =============================================================================
def run_haber2017_infection() -> None:
    print("\n=== [P1-2] GSE92332_SalmHelm (Haber 2017) Epithelial Pathogen Infection vs 8 Lineages ===", flush=True)
    ds_dir = DATA_DIR / "haber2017_salmhelm"
    adata = ad.read_h5ad(ds_dir / "model_input.h5ad")
    lbl_df = pd.read_csv(ds_dir / "labels_for_evaluation.csv")
    split = np.asarray(lbl_df["split"].astype(str).tolist(), dtype=np.str_)
    tr, te = split == "train", split == "test"

    x_all = _to_dense_f32(adata.X)
    cnt_all = _to_dense_f32(adata.layers["counts"])
    x_tr, x_te = x_all[tr], x_all[te]
    cnt_tr, cnt_te = cnt_all[tr], cnt_all[te]
    # Full transcriptome lib size from full_raw_counts for exact scale alignment
    ad_full = ad.read_h5ad(ds_dir / "full_raw_counts.h5ad")
    lib_full = np.maximum(np.asarray(ad_full.X.sum(axis=1), dtype=np.float64).ravel(), 1.0)
    del ad_full
    lib_tr, lib_te = lib_full[tr], lib_full[te]

    y_tr = np.asarray(lbl_df["cell_type"].astype(str).tolist(), dtype=np.str_)[tr]
    y_te = np.asarray(lbl_df["cell_type"].astype(str).tolist(), dtype=np.str_)[te]
    s_tr = np.asarray(lbl_df["stim"].astype(str).tolist(), dtype=np.str_)[tr]
    s_te = np.asarray(lbl_df["stim"].astype(str).tolist(), dtype=np.str_)[te]
    cond_tr = np.asarray(lbl_df["condition"].astype(str).tolist(), dtype=np.str_)[tr]
    cond_te = np.asarray(lbl_df["condition"].astype(str).tolist(), dtype=np.str_)[te]
    genes = np.asarray(adata.var_names.astype(str).tolist(), dtype=np.str_)

    hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

    rows: list[dict] = []
    for sd in (42, 43, 44, 45, 46):
        for mname in MODELS_7:
            fit, inf, is_unc = _fit_infer(mname, x_tr, x_te, cnt_tr, cnt_te, k=10, seed=sd, bnd=bnd)
            c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
            c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
            c_tr_r = prepare_manifold_repr(c_tr_raw, is_unc)
            c_te_r = prepare_manifold_repr(c_te_raw, is_unc)

            is_cnt = mname in ("cNMF", "scHPF")
            # Overall infection (Salmonella + H. polygyrus vs Control)
            dec_all = evaluate_kang_ifn_decoupling(
                fit["c_bar"], s_tr, inf["c_bar"], y_te, s_te,
                lib_tr=(lib_tr if is_cnt else None), lib_te=(lib_te if is_cnt else None),
                allow_signed=(mname == "LDVAE"),
            )
            # Salmonella vs Control specifically (strong antimicrobial program across epithelial lineages!)
            salm_tr_m = np.isin(cond_tr, ["Control", "Salmonella"])
            salm_te_m = np.isin(cond_te, ["Control", "Salmonella"])
            s_salm_tr = np.where(cond_tr[salm_tr_m] == "Salmonella", "stim", "ctrl")
            s_salm_te = np.where(cond_te[salm_te_m] == "Salmonella", "stim", "ctrl")
            dec_salm = evaluate_kang_ifn_decoupling(
                fit["c_bar"][salm_tr_m], s_salm_tr, inf["c_bar"][salm_te_m], y_te[salm_te_m], s_salm_te,
                lib_tr=(lib_tr[salm_tr_m] if is_cnt else None), lib_te=(lib_te[salm_te_m] if is_cnt else None),
                allow_signed=(mname == "LDVAE"),
            )
            g_hvg = evaluate_manifold_geometry(c_te_r, hvg_ref_te, labels_ref=y_te, seed=sd)
            hi = h_intrinsic_summary(fit["h_bar"], genes)
            clf = KNeighborsClassifier(n_neighbors=15).fit(c_tr_r, y_tr)
            oos_f1 = float(f1_score(y_te, clf.predict(c_te_r), average="macro", zero_division=0))

            rows.append({
                "seed": sd, "model": mname,
                "infect_auc": dec_all["ifn_auc"],
                "infect_lineage_eta2": dec_all["ifn_ct_eta2"],
                "salm_auc": dec_salm["ifn_auc"],
                "salm_lineage_eta2": dec_salm["ifn_ct_eta2"],
                "hvg_knn_pres": g_hvg["knn_pres"],
                "hvg_geodesic_r": g_hvg["geodesic_r"],
                "offdiag_cos": hi["offdiag_cos"],
                "oos_lineage_macro_f1": round(oos_f1, 4),
            })
        print(f"  [Haber2017] seed={sd} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "p1_haber2017_by_seed.csv", index=False, encoding="utf-8-sig")
    num_c = ["infect_auc", "infect_lineage_eta2", "salm_auc", "salm_lineage_eta2", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos", "oos_lineage_macro_f1"]
    summ = df.groupby("model", sort=False)[num_c].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(c).rstrip("_") for c in summ.columns]
    summ.to_csv(OUT_DIR / "p1_haber2017_summary.csv", index=False, encoding="utf-8-sig")
    print("\n--- P1-2 Haber2017 Epithelial Infection Summary (5 Seeds) ---")
    print(df.groupby("model", sort=False)[num_c].mean().round(4).to_string())


# =============================================================================
# 3. GSE132188 (Pancreas E12.5–E15.5): Physical Experimental Embryonic Day Extrapolation
# =============================================================================
def run_pancreas_e12_e15_realtime() -> None:
    print("\n=== [P1-3] GSE132188 Real Physical Embryonic Days (E12.5, E13.5, E14.5, E15.5) ===", flush=True)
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

    hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
    var_day = max(float(np.var(day_te)), 1e-10)

    rows: list[dict] = []
    for sd in (42, 43, 44, 45, 46):
        for mname in MODELS_8:
            fit, inf, is_unc = _fit_infer(mname, x_tr, x_te, cnt_tr, cnt_te, k=12, seed=sd, bnd=bnd)
            c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
            c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]

            eval_entries = [(mname, prepare_manifold_repr(c_tr_raw, is_unc), prepare_manifold_repr(c_te_raw, is_unc))]
            if mname == "LDVAE":
                eval_entries.append(("LDVAE (Spherical_L2)", _row_l2(c_tr_raw), _row_l2(c_te_raw)))

            hi = h_intrinsic_summary(fit["h_bar"], genes) if mname != "PCA" else {"offdiag_cos": float("nan")}
            for mlbl, ctr_m, cte_m in eval_entries:
                nn_m = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(ctr_m)
                _, idx_m = nn_m.kneighbors(cte_m)
                pred_day = day_tr[idx_m].mean(axis=1)
                day_r2 = 1.0 - float(np.mean((day_te - pred_day) ** 2) / var_day)
                day_rho = float(spearmanr(day_te, pred_day).statistic)
                day_mae = float(np.mean(np.abs(day_te - pred_day)))
                clf = KNeighborsClassifier(n_neighbors=15).fit(ctr_m, day_str_tr)
                day_f1 = float(f1_score(day_str_te, clf.predict(cte_m), average="macro", zero_division=0))
                g_hvg = evaluate_manifold_geometry(cte_m, hvg_ref_te, t_ref=day_te, labels_ref=day_str_te, seed=sd)

                rows.append({
                    "seed": sd, "model": mlbl,
                    "day_r2": round(day_r2, 4),
                    "day_spearman": round(day_rho, 4),
                    "day_mae": round(day_mae, 4),
                    "day_macro_f1": round(day_f1, 4),
                    "hvg_knn_pres": g_hvg["knn_pres"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"],
                    "offdiag_cos": hi["offdiag_cos"],
                })
        print(f"  [Pancreas E12.5-E15.5] seed={sd} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "p1_pancreas_e12_e15_by_seed.csv", index=False, encoding="utf-8-sig")
    num_c = ["day_r2", "day_spearman", "day_mae", "day_macro_f1", "hvg_knn_pres", "hvg_geodesic_r", "offdiag_cos"]
    summ = df.groupby("model", sort=False)[num_c].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(c).rstrip("_") for c in summ.columns]
    summ.to_csv(OUT_DIR / "p1_pancreas_e12_e15_summary.csv", index=False, encoding="utf-8-sig")
    print("\n--- P1-3 Pancreas E12.5–E15.5 Real Embryonic Day Extrapolation (5 Seeds) ---")
    print(df.groupby("model", sort=False)[num_c].mean().round(4).to_string())


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_szabo2019_cross_donor()
    run_haber2017_infection()
    run_pancreas_e12_e15_realtime()
    print(f"\n[DONE] All 3 P1 external biological validation benchmarks finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)
