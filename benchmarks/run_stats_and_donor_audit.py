"""Stage 4 Statistical Rigor, 5-Seed Extension (E7), 8-Donor Stratified CV (E8),
Non-PCA Geometry, Independent TF/Marker Specificity & 5-Seed Rank K Guide.

Strictly zero plotting; runs sequentially on a single 6 GB VRAM GPU.
"""
from __future__ import annotations

import gc
import gzip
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
from scipy import io as sio
from scipy import sparse
from scipy.stats import spearmanr, wilcoxon
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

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
from benchmarks.data import DATA_DIR, REAL_DATASET_SPECS, SYNTHETIC_DATASETS, generate_manifold_sim, load_real_dataset
from benchmarks.metrics import (
    align_and_score_synthetic,
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_collectri_regulons,
    load_pathway_libraries,
    prepare_manifold_repr,
    reference_pca_coords,
    run_collectri_tf_audit,
    run_traceable_ora,
    stability_j50,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
MODELS_8 = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA")
MODELS_7 = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE")

CANONICAL_MARKERS: dict[str, tuple[str, ...]] = {
    "pancreas": ("Neurog3", "Pdx1", "Ins1", "Ins2", "Gcg", "Sst", "Ghrl", "Top2a", "Mki67", "Sox9"),
    "paul15": ("Gata1", "Klf1", "Car2", "Cebpa", "Mpo", "Elane", "Irf8", "Prss34", "Gata2", "Pf4"),
}


def _row_l2(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def _hvg_cosine_ref(x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Zero-PCA full-2000-HVG Pearson-cosine reference coordinates (fitted strictly on train mean)."""
    mu = x_train.mean(axis=0, keepdims=True)
    xc = x_test - mu
    return (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _marker_specificity_audit(h_bar: np.ndarray, gene_names: np.ndarray, markers: tuple[str, ...], top_l: int = 30) -> dict:
    """Measure canonical marker recovery and 1-to-1 program specificity (not smeared across programs)."""
    g_map = {str(g).upper(): i for i, g in enumerate(gene_names)}
    k_prog = h_bar.shape[0]
    top_sets = [set(np.argsort(h_bar[p])[-top_l:].tolist()) for p in range(k_prog)]
    present = [g_map[m.upper()] for m in markers if m.upper() in g_map]
    if not present:
        return {"markers_found": 0, "markers_in_top30": 0, "unique_1to1_markers": 0, "mean_gini_conc": float("nan")}
    in_any = 0
    unique_1to1 = 0
    concs = []
    for gi in present:
        hits = sum(1 for s in top_sets if gi in s)
        if hits >= 1:
            in_any += 1
        if hits == 1:
            unique_1to1 += 1
        col = h_bar[:, gi]
        concs.append(float(col.max() / max(float(col.sum()), 1e-12)))
    return {
        "markers_found": len(present),
        "markers_in_top30": in_any,
        "unique_1to1_markers": unique_1to1,
        "mean_max_share": round(float(np.mean(concs)), 4),
    }


def _fit_and_infer_one(
    mname: str, x_tr: np.ndarray, x_te: np.ndarray, cnt_tr: np.ndarray, cnt_te: np.ndarray,
    k: int, seed: int, bnd=None, graph_s: float = 0.0,
) -> tuple[dict, dict, bool]:
    if mname == "scManifold-NMF":
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=seed, device=DEV, **MAIN_PARAMS)
        fit["graph_s"] = round(float(graph_s), 3)
        fit["elapsed_seconds"] = round(float(fit["elapsed_seconds"]) + float(graph_s), 3)
        inf = infer_oos(fit, x_te, device=DEV)
        return fit, inf, False
    if mname == "cNMF":
        fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device=DEV)
        inf = infer_cnmf_oos(fit, cnt_te, steps=500)
        return fit, inf, False
    if mname == "scHPF":
        fit = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_schpf_oos(fit, cnt_te, seed=seed)
        return fit, inf, False
    if mname == "scPNMF":
        fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_scpnmf_oos(fit, x_te)
        return fit, inf, False
    if mname == "GNMF":
        fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=seed, device=DEV)
        inf = infer_gnmf_oos(fit, x_te, steps=300)
        return fit, inf, False
    if mname == "NMF-CD":
        fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_nmf_cd_oos(fit, x_te)
        return fit, inf, False
    if mname == "LDVAE":
        fit = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=seed, device=DEV)
        inf = infer_ldvae_oos(fit, cnt_te)
        return fit, inf, True
    if mname == "PCA":
        fit = fit_pca_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_pca_oos(fit, x_te)
        return fit, inf, True
    raise ValueError(mname)


# =============================================================================
# 1. E7: Extend Synthetic (100..104) & Real (42..46) to 5 Identical Seeds + Non-PCA HVG Geo
#        + Cluster-Block Bootstrap on Pancreas/BoneMarrow + All-Human CollecTRI + Marker Spec
# =============================================================================
def run_e7_five_seed_and_bio_audits() -> None:
    print("\n=== [E7] 5-Seed Extension (All 8 Methods), Non-PCA HVG Geo, Stage-Block Bootstrap & TF/Marker Audits ===", flush=True)

    # --- A. Extend Synthetic from 3 seeds (100..102) -> 5 seeds (100..104) ---
    sim_old = pd.read_csv(OUT_DIR / "sim_by_seed.csv")
    sim_new_rows: list[dict] = []
    for sname in SYNTHETIC_DATASETS:
        for sd in (103, 104):
            ds = generate_manifold_sim(sname, seed=sd)
            ref_tr = prepare_manifold_repr(ds["c_star_tr"], False) if sname == "trajectory_corr" else ds["geom_tr"]
            ref_te = prepare_manifold_repr(ds["c_star_te"], False) if sname == "trajectory_corr" else ds["geom_te"]
            if DEV == "cuda":
                torch.cuda.synchronize()
            tg0 = time.perf_counter()
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            if DEV == "cuda":
                torch.cuda.synchronize()
            graph_s = time.perf_counter() - tg0
            for mname in MODELS_8:
                fit, inf, is_unc = _fit_and_infer_one(mname, ds["x_tr"], ds["x_te"], ds["cnt_tr"], ds["cnt_te"], ds["k_true"], sd, bnd, graph_s)
                c_tr_r = prepare_manifold_repr(fit["c_manifold_tr"] if is_unc else fit["c_bar"], is_unc)
                c_te_r = prepare_manifold_repr(inf["c_manifold"] if is_unc else inf["c_bar"], is_unc)
                g_te = evaluate_manifold_geometry(c_te_r, ref_te, t_ref=ds["t_te"], labels_ref=ds["y_te"], theta_ref=ds.get("theta_te"), seed=sd)
                oos = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=ds["t_tr"], t_te=ds["t_te"], y_tr=ds["y_tr"], y_te=ds["y_te"], theta_tr=ds.get("theta_tr"), theta_te=ds.get("theta_te"))
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                rec = {
                    **g_te, **oos,
                    "train_s": fit["elapsed_seconds"],
                    "infer_s": inf.get("infer_seconds", inf.get("elapsed_seconds", float("nan"))),
                    "cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "e_h": syn["e_h"],
                    "e_c_oos": syn["e_c_oos"], "collapsed": syn["collapsed"], "dead_factors": syn["dead_factors"],
                    "dataset": sname, "model": mname, "seed": sd,
                }
                if mname == "scManifold-NMF":
                    rec["graph_s"] = fit.get("graph_s", 0.0)
                if sname == "trajectory_corr":
                    c_al = syn["c_aligned"]
                    rho_t = float(np.corrcoef(ds["c_star_te"][:, 6], ds["c_star_te"][:, 7])[0, 1])
                    rho_e = float(np.corrcoef(c_al[:, 6], c_al[:, 7])[0, 1]) if c_al[:, 6].std() > 1e-9 and c_al[:, 7].std() > 1e-9 else 0.0
                    rec["rho_abs_err"] = round(abs(rho_t - rho_e), 4)
                sim_new_rows.append(rec)
        print(f"  [E7-SIM] {sname} seeds 103-104 done.", flush=True)
        torch.cuda.empty_cache()

    sim_5 = pd.concat([sim_old, pd.DataFrame(sim_new_rows)], ignore_index=True)
    sim_5 = sim_5.drop_duplicates(subset=["dataset", "model", "seed"], keep="last")
    sim_5.to_csv(OUT_DIR / "sim_by_seed_5s.csv", index=False, encoding="utf-8-sig")
    sim_5_sum = sim_5.groupby(["dataset", "model"], sort=False)[["knn_pres", "geodesic_r", "cos_mean", "cos_min", "collapsed"]].agg(["mean", "std", "median"]).reset_index()
    sim_5_sum.columns = ["_".join(c).rstrip("_") for c in sim_5_sum.columns]
    sim_5_sum.to_csv(OUT_DIR / "sim_summary_5s.csv", index=False, encoding="utf-8-sig")

    # --- B. Extend Real from 3 seeds (42..44) -> 5 seeds (42..46) + Non-PCA HVG Geo + TF + Marker Spec + Stage-Block Bootstrap ---
    real_old = pd.read_csv(OUT_DIR / "real_by_seed.csv")
    h_dual_old = pd.read_csv(OUT_DIR / "fairness_h_axis_by_seed.csv")
    real_new_rows: list[dict] = []
    h_dual_new_rows: list[dict] = []
    nonpca_rows: list[dict] = []
    tf_all_rows: list[dict] = []
    marker_spec_rows: list[dict] = []
    bio_block_rows: list[dict] = []
    bio_per_stage_rows: list[dict] = []

    for rnm, k in REAL_DATASET_SPECS:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        lib_tr, lib_te = cnt_tr.sum(axis=1), cnt_te.sum(axis=1)
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te) if rnm != "pbmc68k" else None
        libs = load_pathway_libraries(ds["gene_names"])
        tf_sets = load_collectri_regulons(ds["gene_names"]) if rnm in ("bonemarrow", "kang2018_donor", "pbmc68k") else {}
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        donors_te = ds["batch_key"][te] if ds["batch_key"] is not None else None

        if DEV == "cuda":
            torch.cuda.synchronize()
        tg0 = time.perf_counter()
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        if DEV == "cuda":
            torch.cuda.synchronize()
        graph_s = time.perf_counter() - tg0

        # Run seed 42 (for non-PCA HVG geo, CollecTRI all-human, marker spec, stage-block bootstrap) + new seeds 45 & 46
        # For pancreas & bonemarrow, run all 5 seeds (42..46) for unified 5-seed stage-block bootstrap
        run_seeds = (42, 43, 44, 45, 46) if rnm in ("pancreas", "bonemarrow") else (42, 45, 46)
        h_5s: dict[str, list[np.ndarray]] = {m: [] for m in MODELS_8}

        for sd in run_seeds:
            preds_bio: dict[str, dict[str, np.ndarray]] = {}
            for mname in MODELS_8:
                fit, inf, is_unc = _fit_and_infer_one(mname, x_tr, x_te, cnt_tr, cnt_te, k, sd, bnd, graph_s)
                if sd in (42, 43, 44, 45, 46):
                    h_5s[mname].append(fit["h_bar"].copy())

                c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
                c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
                c_tr_r = prepare_manifold_repr(c_tr_raw, is_unc)
                c_te_r = prepare_manifold_repr(c_te_raw, is_unc)

                # Non-PCA full-2000-HVG cosine geometry (seed 42 & 45 & 46)
                if hvg_ref_te is not None and sd == 42:
                    g_hvg = evaluate_manifold_geometry(c_te_r, hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                    nonpca_rows.append({
                        "dataset": rnm, "model": mname, "coord_protocol": ("Native_Raw" if is_unc else "Spherical_L2"),
                        "hvg_knn_pres": g_hvg["knn_pres"], "hvg_geodesic_r": g_hvg["geodesic_r"],
                    })
                    if is_unc:
                        g_hvg_s = evaluate_manifold_geometry(_row_l2(c_te_raw), hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                        nonpca_rows.append({
                            "dataset": rnm, "model": f"{mname} (Spherical_L2)", "coord_protocol": "Spherical_L2",
                            "hvg_knn_pres": g_hvg_s["knn_pres"], "hvg_geodesic_r": g_hvg_s["geodesic_r"],
                        })

                # CollecTRI across all 3 human datasets (seed 42)
                if sd == 42 and tf_sets and mname != "PCA":
                    h_list = [("LDVAE (Pos H)", fit["h_bar"])] if mname == "LDVAE" else [(f"{mname} (Physical H)", fit["h_bar"])]
                    if mname == "cNMF":
                        h_list.append(("cNMF (Native h_sc)", fit["h_sc_bar"]))
                    elif mname == "scHPF":
                        h_list.append(("scHPF (Native gene_score)", fit["h_gene_score"]))
                    for hlbl, hmat in h_list:
                        tf_res = run_collectri_tf_audit(hmat, ds["gene_names"], tf_sets, top_l=50, q_thresh=0.05)
                        tf_all_rows.append({"dataset": rnm, "model": hlbl, **tf_res})

                # Canonical marker 1-to-1 specificity (pancreas & paul15, seed 42)
                if sd == 42 and rnm in CANONICAL_MARKERS and mname != "PCA":
                    h_list = [("LDVAE (Pos H)", fit["h_bar"])] if mname == "LDVAE" else [(mname, fit["h_bar"])]
                    if mname == "cNMF":
                        h_list.append(("cNMF (Native h_sc)", fit["h_sc_bar"]))
                    for hlbl, hmat in h_list:
                        ms = _marker_specificity_audit(hmat, ds["gene_names"], CANONICAL_MARKERS[rnm], top_l=30)
                        marker_spec_rows.append({"dataset": rnm, "model": hlbl, **ms})

                # PCA-free bio predictions (pancreas & bonemarrow, all 5 seeds)
                if rnm in ("pancreas", "bonemarrow"):
                    lbl_df = ds["labels_df"]
                    targets = (
                        [("pancreas:S_score", lbl_df["S_score"].values), ("pancreas:G2M_score", lbl_df["G2M_score"].values)]
                        if rnm == "pancreas"
                        else [("bonemarrow:Palantir_PT", lbl_df["palantir_pseudotime"].values), ("bonemarrow:Palantir_DP", lbl_df["palantir_diff_potential"].values)]
                    )
                    pairs = [(mname, c_tr_r, c_te_r)]
                    if mname == "LDVAE":
                        pairs.append(("LDVAE (Spherical_L2)", _row_l2(c_tr_raw), _row_l2(c_te_raw)))
                    for mlbl, ctr_m, cte_m in pairs:
                        nn_b = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(ctr_m)
                        _, idx_b = nn_b.kneighbors(cte_m)
                        for tname, y_vec in targets:
                            preds_bio.setdefault(tname, {})[mlbl] = y_vec[tr][idx_b].mean(axis=1).astype(np.float64)

                # Save seeds 45 & 46 to extend real_by_seed & fairness_h_axis_by_seed to 5 seeds
                if sd in (45, 46):
                    g_te = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                    oos = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
                    hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                    hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                    o_std = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
                    o_fix = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                    ev = {
                        **g_te, **oos, **hi, **hk,
                        "train_s": fit["elapsed_seconds"],
                        "infer_s": inf.get("infer_seconds", inf.get("elapsed_seconds", float("nan"))),
                        "ora_uniq": o_std["ora_uniq"], "ora_dup": o_std["ora_dup"],
                        "ora_fix_uniq": o_fix["ora_uniq"], "ora_fix_dup": o_fix["ora_dup"],
                        "ora_theme_uniq": o_fix["ora_theme_uniq"],
                        "dataset": rnm, "model": mname, "seed": sd,
                    }
                    if mname == "scManifold-NMF":
                        ev["graph_s"] = fit.get("graph_s", 0.0)
                    if rnm == "kang2018_donor" and mname != "PCA":
                        is_cnt = mname in ("cNMF", "scHPF")
                        kd = evaluate_kang_ifn_decoupling(
                            fit["c_bar"], ds["stim"][tr], inf["c_bar"], y_te, ds["stim"][te],
                            lib_tr=(lib_tr if is_cnt else None), lib_te=(lib_te if is_cnt else None),
                            allow_signed=(mname == "LDVAE"), donors_te=donors_te,
                        )
                        ev["ifn_auc"] = kd["ifn_auc"]
                        ev["ifn_ct_eta2"] = kd["ifn_ct_eta2"]
                        ev["ifn_ct_eta2_raw"] = kd["ifn_ct_eta2_raw"]
                    real_new_rows.append(ev)

                    if mname != "PCA":
                        h_entries = (
                            [("LDVAE (Pos H)", fit["h_bar"], None), ("LDVAE (Abs |W|)", fit["h_abs_bar"], None)]
                            if mname == "LDVAE"
                            else [(f"{mname} (Physical H)", fit["h_bar"], fit.get("b_basal"))]
                            + ([("cNMF (Native h_sc)", fit["h_sc_bar"], None)] if mname == "cNMF" else [])
                            + ([("scHPF (Native gene_score)", fit["h_gene_score"], None)] if mname == "scHPF" else [])
                        )
                        for hlbl, hmat, bvec in h_entries:
                            hi_e = h_intrinsic_summary(hmat, ds["gene_names"])
                            hk_e = strict_hk_audit(hmat, ds["gene_names"], b_basal=bvec)
                            os_e = run_traceable_ora(hmat, ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
                            of_e = run_traceable_ora(hmat, ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                            h_dual_new_rows.append({
                                "dataset": rnm, "model": hlbl, "seed": sd,
                                "offdiag_cos": hi_e["offdiag_cos"], "hk_contam_ge4": hk_e["hk_contam_ge4"],
                                "ora_uniq": os_e["ora_uniq"], "ora_dup": os_e["ora_dup"],
                                "ora_fix_uniq": of_e["ora_uniq"], "ora_fix_dup": of_e["ora_dup"],
                                "ora_theme_uniq": of_e["ora_theme_uniq"],
                            })

            # Stage/cluster-level block bootstrap on pancreas & bonemarrow (removes cell-level pseudoreplication)
            if rnm in ("pancreas", "bonemarrow"):
                lbl_df = ds["labels_df"]
                clusters_te = y_te
                uniq_cl = np.unique(clusters_te)
                rng_b = np.random.default_rng(sd + 900)
                cl_indices = {c: np.where(clusters_te == c)[0] for c in uniq_cl}
                n_boot = 1000
                boot_cl_draws = rng_b.choice(len(uniq_cl), size=(n_boot, len(uniq_cl)), replace=True)

                for tname, pdict in preds_bio.items():
                    col = {"pancreas:S_score": "S_score", "pancreas:G2M_score": "G2M_score",
                           "bonemarrow:Palantir_PT": "palantir_pseudotime", "bonemarrow:Palantir_DP": "palantir_diff_potential"}[tname]
                    y_true = lbl_df[col].values[te].astype(np.float64)
                    var_y = max(float(np.var(y_true)), 1e-10)
                    for mlbl, pred in pdict.items():
                        se = (y_true - pred) ** 2
                        r2_pt = 1.0 - float(np.mean(se) / var_y)
                        # Cluster-block bootstrap: resample whole developmental stages / clusters with replacement
                        r2_b = np.empty(n_boot, dtype=np.float64)
                        for bi in range(n_boot):
                            sel = np.concatenate([cl_indices[uniq_cl[ci]] for ci in boot_cl_draws[bi]])
                            vb = max(float(np.var(y_true[sel])), 1e-10)
                            r2_b[bi] = 1.0 - float(np.mean(se[sel]) / vb)
                        bio_block_rows.append({
                            "task": tname, "seed": sd, "model": mlbl,
                            "r2": round(r2_pt, 4),
                            "cluster_block_ci_lo": round(float(np.quantile(r2_b, 0.025)), 4),
                            "cluster_block_ci_hi": round(float(np.quantile(r2_b, 0.975)), 4),
                            "spearman_rho": round(float(spearmanr(y_true, pred).statistic), 4),
                        })
                        if sd == 42:
                            for c_val in uniq_cl:
                                cm = clusters_te == c_val
                                if int(cm.sum()) >= 20 and np.var(y_true[cm]) > 1e-8:
                                    r2_c = 1.0 - float(np.mean(se[cm]) / np.var(y_true[cm]))
                                    bio_per_stage_rows.append({
                                        "task": tname, "stage_or_cluster": str(c_val), "n_cells": int(cm.sum()),
                                        "model": mlbl, "within_stage_r2": round(r2_c, 4),
                                        "within_stage_rmse": round(float(np.sqrt(np.mean(se[cm]))), 4),
                                    })

        print(f"  [E7-REAL] {rnm} extended to 5 seeds + audits done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    real_5 = pd.concat([real_old, pd.DataFrame(real_new_rows)], ignore_index=True)
    real_5 = real_5.drop_duplicates(subset=["dataset", "model", "seed"], keep="last")
    real_5.to_csv(OUT_DIR / "real_by_seed_5s.csv", index=False, encoding="utf-8-sig")

    h_dual_5 = pd.concat([h_dual_old, pd.DataFrame(h_dual_new_rows)], ignore_index=True)
    h_dual_5 = h_dual_5.drop_duplicates(subset=["dataset", "model", "seed"], keep="last")
    h_dual_5.to_csv(OUT_DIR / "fairness_h_axis_by_seed_5s.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(nonpca_rows).to_csv(OUT_DIR / "nonpca_hvg_geometry.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tf_all_rows).to_csv(OUT_DIR / "case_studies" / "collectri_tf_all_human.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(marker_spec_rows).to_csv(OUT_DIR / "canonical_marker_specificity.csv", index=False, encoding="utf-8-sig")
    df_bb = pd.DataFrame(bio_block_rows)
    df_bb.to_csv(OUT_DIR / "bio_5seed_cluster_block_by_seed.csv", index=False, encoding="utf-8-sig")
    bb_sum = df_bb.groupby(["task", "model"], sort=False)[["r2", "cluster_block_ci_lo", "cluster_block_ci_hi", "spearman_rho"]].agg(["mean", "std"]).reset_index()
    bb_sum.columns = ["_".join(c).rstrip("_") for c in bb_sum.columns]
    bb_sum.to_csv(OUT_DIR / "bio_5seed_cluster_block_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bio_per_stage_rows).to_csv(OUT_DIR / "bio_per_stage_rmse_r2.csv", index=False, encoding="utf-8-sig")

    print("\n--- E7 5-Seed 3-Traj Macro Mean (Real) ---")
    t3 = real_5[real_5["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    print(t3.groupby("model", sort=False)[["knn_pres", "geodesic_r", "offdiag_cos", "ora_fix_uniq"]].agg(["mean", "std"]).round(4).to_string())
    print("\n--- Non-PCA Full-2000-HVG Cosine Geometry (3-Traj Mean) ---")
    df_np = pd.DataFrame(nonpca_rows)
    print(df_np[df_np["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby("model", sort=False)[["hvg_knn_pres", "hvg_geodesic_r"]].mean().round(4).to_string())


# =============================================================================
# 2. E8: 4-Fold Leave-Two-Donors-Out CV Covering ALL 8 Real Human Donors (Kang2018)
#        Strictly Train-Donor-Only HVG Selection per Fold -> True N=8 Donor Inference!
# =============================================================================
def _load_kang2018_full_raw_counts() -> ad.AnnData:
    cache_dir = DATA_DIR / "_cache" / "gse96583_batch2"
    ref_lbl = pd.read_csv(DATA_DIR / "kang2018_donor_strict" / "labels_for_evaluation.csv")

    def _read_lines(p: Path) -> list[str]:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def _read_mtx(p: Path) -> sparse.csr_matrix:
        with gzip.open(p, "rb") as f:
            return sio.mmread(f).T.tocsr().astype(np.float32)

    genes_raw = [line.split("\t") for line in _read_lines(cache_dir / "GSE96583_batch2.genes.tsv.gz")]
    gene_symbols = [parts[1] if len(parts) > 1 else parts[0] for parts in genes_raw]
    bc_ctrl = _read_lines(cache_dir / "GSM2560248_barcodes.tsv.gz")
    bc_stim = _read_lines(cache_dir / "GSM2560249_barcodes.tsv.gz")
    x_all = sparse.vstack([
        _read_mtx(cache_dir / "GSM2560248_2.1.mtx.gz"),
        _read_mtx(cache_dir / "GSM2560249_2.2.mtx.gz"),
    ], format="csr")
    obs_barcodes = bc_ctrl + bc_stim
    obs_stim = ["ctrl"] * len(bc_ctrl) + ["stim"] * len(bc_stim)
    key_to_pos = {(b, s): i for i, (b, s) in enumerate(zip(obs_barcodes, obs_stim))}

    # Match barcodes (strip scanpy dedup suffix '-1' if appended by obs_names_make_unique)
    matched = []
    for row in ref_lbl.itertuples(index=False):
        cid = str(row.cell_id)
        st = str(row.stim)
        pos = key_to_pos.get((cid, st))
        if pos is None and "-" in cid:
            # try stripping trailing '-1' duplicate suffix from obs_names_make_unique
            base_cid = cid.rsplit("-", 1)[0]
            pos = key_to_pos.get((base_cid, st))
        if pos is None:
            raise RuntimeError(f"Could not match barcode {(cid, st)} in raw GEO cache")
        matched.append(pos)

    adata = ad.AnnData(
        X=x_all[matched].tocsr(),
        obs=pd.DataFrame({
            "cell_type": ref_lbl["cell_type"].astype(str).values,
            "stim": ref_lbl["stim"].astype(str).values,
            "donor": ref_lbl["donor"].astype(str).values,
        }, index=ref_lbl["cell_id"].astype(str).values),
        var=pd.DataFrame(index=pd.Index(gene_symbols, name="gene")),
    )
    adata.var_names_make_unique()
    return adata


def run_e8_kang_8donor_cv() -> None:
    print("\n=== [E8] Kang2018 4-Fold Leave-Two-Donors-Out CV (All 8 Independent Donors, Zero HVG Leakage) ===", flush=True)
    adata_full = _load_kang2018_full_raw_counts()
    donors_all = np.asarray(adata_full.obs["donor"].astype(str).tolist(), dtype=np.str_)
    y_all = np.asarray(adata_full.obs["cell_type"].astype(str).tolist(), dtype=np.str_)
    stim_all = np.asarray(adata_full.obs["stim"].astype(str).tolist(), dtype=np.str_)

    folds = [
        ("Fold1", ("101", "107")),
        ("Fold2", ("1015", "1039")),
        ("Fold3", ("1016", "1244")),
        ("Fold4", ("1256", "1488")),
    ]
    amb_genes = ("HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4")
    donor_rows: list[dict] = []

    for fname, te_donors in folds:
        te_mask = np.isin(donors_all, te_donors)
        tr_mask = ~te_mask

        # Strict zero-leakage gene filter + Seurat v3 top-2000 HVG fitted ONLY on the 6 training donors
        ad_tr = adata_full[tr_mask].copy()
        sc.pp.filter_genes(ad_tr, min_cells=3)
        sc.pp.highly_variable_genes(ad_tr, flavor="seurat_v3", n_top_genes=2000, subset=False)
        hvgs = ad_tr.var_names[ad_tr.var["highly_variable"].values].tolist()
        del ad_tr

        ad_sub = adata_full[:, hvgs].copy()
        cnt_all = ad_sub.X.toarray().astype(np.float32)
        lib_all = np.maximum(cnt_all.sum(axis=1, keepdims=True), 1.0)
        x_all = np.log1p(cnt_all * (1e4 / lib_all)).astype(np.float32)
        genes_fold = np.asarray(hvgs, dtype=np.str_)

        x_tr, x_te = x_all[tr_mask], x_all[te_mask]
        cnt_tr, cnt_te = cnt_all[tr_mask], cnt_all[te_mask]
        lib_tr, lib_te = cnt_tr.sum(axis=1), cnt_te.sum(axis=1)
        y_tr, y_te = y_all[tr_mask], y_all[te_mask]
        s_tr, s_te = stim_all[tr_mask], stim_all[te_mask]
        d_te = donors_all[te_mask]

        z_cos_tr, z_cos_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for mname in MODELS_7:
            fit, inf, is_unc = _fit_and_infer_one(mname, x_tr, x_te, cnt_tr, cnt_te, k=12, seed=42, bnd=bnd)
            c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
            c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
            c_tr_r = prepare_manifold_repr(c_tr_raw, is_unc)
            c_te_r = prepare_manifold_repr(c_te_raw, is_unc)

            is_cnt = mname in ("cNMF", "scHPF")
            dec = evaluate_kang_ifn_decoupling(
                fit["c_bar"], s_tr, inf["c_bar"], y_te, s_te,
                lib_tr=(lib_tr if is_cnt else None), lib_te=(lib_te if is_cnt else None),
                allow_signed=(mname == "LDVAE"), donors_te=d_te,
            )
            hi = h_intrinsic_summary(fit["h_bar"], genes_fold)
            hk = strict_hk_audit(fit["h_bar"], genes_fold, b_basal=fit.get("b_basal"), ambient_genes=amb_genes)

            # Evaluate each held-out donor independently -> 8 independent biological donor observations
            for d_id in te_donors:
                dm = d_te == d_id
                g_hvg = evaluate_manifold_geometry(c_te_r[dm], hvg_ref_te[dm], labels_ref=y_te[dm], seed=42)
                g_pca = evaluate_manifold_geometry(c_te_r[dm], z_cos_te[dm], labels_ref=y_te[dm], seed=42)
                oos_d = evaluate_oos_manifold_transfer(c_tr_r, c_te_r[dm], y_tr=y_tr, y_te=y_te[dm])
                donor_rows.append({
                    "fold": fname, "donor": d_id, "n_donor_cells": int(dm.sum()), "model": mname,
                    "ifn_auc": dec["per_donor"][d_id]["ifn_auc"],
                    "ifn_ct_eta2": dec["per_donor"][d_id]["ifn_ct_eta2"],
                    "oos_macro_f1": oos_d.get("oos_macro_f1", float("nan")),
                    "oos_knn_acc": oos_d.get("oos_knn_acc", float("nan")),
                    "hvg_knn_pres": g_hvg["knn_pres"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"],
                    "pca_geodesic_r": g_pca["geodesic_r"],
                    "offdiag_cos": hi["offdiag_cos"],
                    "ambient_h_mass_frac": hk.get("ambient_h_mass_frac", float("nan")),
                })
        print(f"  [E8] {fname} (held-out donors {te_donors}) done.", flush=True)
        del ad_sub, cnt_all, x_all, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df_d = pd.DataFrame(donor_rows)
    df_d.to_csv(OUT_DIR / "e8_kang_8donor_cv_by_donor.csv", index=False, encoding="utf-8-sig")

    # Donor-level hierarchical bootstrap (resampling the 8 independent donors, 10,000 draws) & paired Wilcoxon (n=8)
    rng_d = np.random.default_rng(2027)
    n_boot = 10000
    donors_ordered = sorted(df_d["donor"].unique().tolist())
    n_don = len(donors_ordered)
    boot_idx = rng_d.integers(0, n_don, size=(n_boot, n_don))

    stats_rows = []
    for metric in ("ifn_auc", "ifn_ct_eta2", "oos_macro_f1", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos"):
        ours_vals = df_d[df_d["model"] == "scManifold-NMF"].set_index("donor").loc[donors_ordered, metric].values.astype(np.float64)
        p_raw = []
        row_ids = []
        for mname in MODELS_7:
            vals = df_d[df_d["model"] == mname].set_index("donor").loc[donors_ordered, metric].values.astype(np.float64)
            b_means = vals[boot_idx].mean(axis=1)
            pval = float("nan")
            if mname != "scManifold-NMF":
                diff = vals - ours_vals
                pval = float(wilcoxon(ours_vals, vals, alternative="two-sided").pvalue) if float(np.max(np.abs(diff))) > 1e-12 else 1.0
                p_raw.append(pval)
                row_ids.append(len(stats_rows))
            stats_rows.append({
                "metric": metric, "model": mname, "n_donors": n_don,
                "donor_mean": round(float(np.mean(vals)), 4),
                "donor_sd": round(float(np.std(vals, ddof=1)), 4),
                "donor_median": round(float(np.median(vals)), 4),
                "donor_iqr": round(float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)), 4),
                "donor_boot_ci_lo": round(float(np.quantile(b_means, 0.025)), 4),
                "donor_boot_ci_hi": round(float(np.quantile(b_means, 0.975)), 4),
                "donor_wilcoxon_p_vs_ours": pval,
                "donor_wilcoxon_q_vs_ours": float("nan"),
            })
        if p_raw:
            qv = multipletests(p_raw, method="fdr_bh")[1]
            for ri, q in zip(row_ids, qv):
                stats_rows[ri]["donor_wilcoxon_q_vs_ours"] = round(float(q), 4)

    df_st = pd.DataFrame(stats_rows)
    df_st.to_csv(OUT_DIR / "e8_kang_8donor_stats_summary.csv", index=False, encoding="utf-8-sig")
    print("\n--- E8 8-Donor Stratified CV Summary (n=8 Independent Donors) ---")
    print(df_st[df_st["metric"].isin(["ifn_auc", "ifn_ct_eta2", "hvg_geodesic_r", "oos_macro_f1"])][
        ["metric", "model", "donor_mean", "donor_sd", "donor_boot_ci_lo", "donor_boot_ci_hi", "donor_wilcoxon_p_vs_ours"]
    ].to_string(index=False))


# =============================================================================
# 3. Issue 18: 5-Seed Unsupervised Rank K Selection Guide + Multi-Rank Method Robustness
# =============================================================================
def run_rank_k_5seed_audit() -> None:
    print("\n=== [Issue 18] 5-Seed Unsupervised Rank K Selection Guide & Multi-Rank Method Robustness ===", flush=True)
    guide_rows = []
    for rnm in ("paul15", "pancreas", "bonemarrow", "kang2018_donor"):
        ds = load_real_dataset(rnm)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for k_val in (6, 8, 10, 12, 16, 20):
            h_runs = []
            va_mses, off_coss, geos, knns = [], [], [], []
            for sd in range(42, 47):
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k_val, bundle=bnd, seed=sd, device=DEV, **MAIN_PARAMS)
                inf_va = infer_oos(fit, x_va, device=DEV)
                inf_te = infer_oos(fit, x_te, device=DEV)
                rec_va = inf_va["c_bar"] @ fit["h_bar"] + fit["b_basal"].reshape(1, -1)
                va_mses.append(float(np.mean((x_va - rec_va) ** 2, dtype=np.float64)))
                off_coss.append(h_intrinsic_summary(fit["h_bar"], ds["gene_names"])["offdiag_cos"])
                g = evaluate_manifold_geometry(prepare_manifold_repr(inf_te["c_bar"], False), z_te, seed=sd)
                geos.append(g["geodesic_r"])
                knns.append(g["knn_pres"])
                h_runs.append(fit["h_bar"].copy())
            st = stability_j50(h_runs)
            guide_rows.append({
                "dataset": rnm, "K": k_val,
                "val_mse_mean": round(float(np.mean(va_mses)), 6),
                "val_mse_sd": round(float(np.std(va_mses, ddof=1)), 6),
                "j50_5seed": st["j50"],
                "cos_stab_5seed": st["cos_stab"],
                "offdiag_cos_mean": round(float(np.mean(off_coss)), 4),
                "knn_pres_mean": round(float(np.mean(knns)), 4),
                "geodesic_r_mean": round(float(np.mean(geos)), 4),
            })
        print(f"  [Rank-K] {rnm} (6 ranks x 5 seeds) done.", flush=True)
        torch.cuda.empty_cache()

    df_k = pd.DataFrame(guide_rows)
    df_k.to_csv(OUT_DIR / "e7_rank_k_5seed_guide.csv", index=False, encoding="utf-8-sig")

    # Multi-rank method comparison stability on pancreas K in {8, 10, 12, 16} & paul15 K in {8, 12, 16}
    rob_rows = []
    for rnm, ks in (("pancreas", (8, 10, 12, 16)), ("paul15", (8, 12, 16))):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        libs = load_pathway_libraries(ds["gene_names"])
        for k_val in ks:
            for mname in ("scManifold-NMF", "GNMF", "cNMF", "scPNMF", "NMF-CD"):
                fit, inf, is_unc = _fit_and_infer_one(mname, x_tr, x_te, cnt_tr, cnt_te, k=k_val, seed=42, bnd=bnd)
                g = evaluate_manifold_geometry(prepare_manifold_repr(inf["c_bar"], is_unc), z_te, seed=42)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                of = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                rob_rows.append({
                    "dataset": rnm, "K": k_val, "model": mname,
                    "knn_pres": g["knn_pres"], "geodesic_r": g["geodesic_r"],
                    "offdiag_cos": hi["offdiag_cos"], "ora_theme_uniq": of["ora_theme_uniq"],
                })
        print(f"  [Rank-K Robustness] {rnm} done.", flush=True)
        torch.cuda.empty_cache()
    pd.DataFrame(rob_rows).to_csv(OUT_DIR / "e7_rank_k_method_robustness.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    t0 = time.perf_counter()
    if "--skip-e7" not in sys.argv:
        run_e7_five_seed_and_bio_audits()
    if "--skip-e8" not in sys.argv:
        run_e8_kang_8donor_cv()
    if "--skip-rank" not in sys.argv:
        run_rank_k_5seed_audit()
    print(f"\n[DONE] All Stage 4 statistical, 5-seed, 8-donor & rank-K audits finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)
