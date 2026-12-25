"""Skill-Driven Comprehensive Fairness, Hyperparameter & Enrichment Guardrail Audits.

Addresses six rigorous computational-biology referee checks sequentially on a single GPU:
  1. Secondary structural & schedule sensitivity (`gamma_prox`, `k_nbr`, `hb_stop_frac`,
     `steps`, `init_ortho`) across 3 developmental trajectories -> secondary_hyperparam_audit.csv
  2. Unified 5-dataset pass (all 8 methods, seed 42):
     - Full 2x2 reference-space x coordinate-protocol matrix (Cosine vs Euclidean PCA-30 x
       Spherical_L2 vs Native_Raw) + rare-cell OOS Macro-F1 -> fairness_ref_space_matrix.csv,
       oos_macro_f1_all5.csv
     - Enrichment guardrails: GO-DAG overlap-collapsed biological themes, strict effect-size
       gate (overlap>=3, fold>=2.0), top_l in {30, 50, 100}, threshold-free full-gene
       Mann-Whitney U enrichment, cross-species coverage & ambient RNA mass ->
       fairness_enrichment_guardrails.csv, pathway_background_coverage.csv, ambient_basal_audit.csv
     - Convergence & budget parity check: LDVAE 250 vs official 400 epochs & scHPF 500-iter
       convergence verification -> fairness_budget_convergence.csv
  3. GNMF graph-weight sweep (graph_gamma in {0.05..2.0}) + same Zero-PCA 2-pass graph
     isolation -> fairness_gnmf_isolation.csv
  4. Multi-seed (42, 43, 44) PCA-free paired per-cell bootstrap 95% CI & BH-Wilcoxon tests
     on Pancreas cell-cycle & BoneMarrow Palantir (incl. both LDVAE Raw & Spherical_L2) ->
     bio_paired_stats_3seeds.csv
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

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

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
from benchmarks.data import REAL_DATASET_SPECS, load_real_dataset
from benchmarks.metrics import (
    bootstrap_r2_and_paired_wilcoxon,
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    pathway_background_coverage,
    prepare_manifold_repr,
    reference_pca_coords,
    run_rankfree_enrichment,
    run_traceable_ora,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
MODELS = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA")

AMBIENT_MARKERS: dict[str, tuple[str, ...]] = {
    "pancreas": ("Ctrb1", "Clps", "Pnliprp1", "Cela3b", "Cpa1", "Prss2", "Try5", "Pnlip", "Ctrl", "Cela2a"),
    "paul15": ("Hba-a2", "Hba-a1", "Hbb-b1", "Hbb-b2", "Hbb-bt", "Hbb-bs", "Car2"),
    "bonemarrow": ("HBB", "HBA1", "HBA2", "HBD", "HBG1", "HBG2"),
    "kang2018_donor": ("HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4"),
    "pbmc68k": ("HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4"),
}


def _row_l2(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


# =============================================================================
# 1. Secondary Structural & Optimization Schedule Sensitivity Audit
# =============================================================================
def run_secondary_hyperparam_audit() -> pd.DataFrame:
    print("\n=== [Audit 1/4] Secondary Structural & Schedule Sensitivity (3 Trajectories, seed=42) ===", flush=True)
    sweeps = [
        ("gamma_prox", (0.05, 0.10, 0.25, 0.50, 1.00), 0.25),
        ("k_nbr", (10, 15, 25, 30), 15),
        ("hb_stop_frac", (0.50, 0.65, 0.80, 1.00), 0.65),
        ("steps", (200, 280, 400), 280),
        ("init_ortho", (0.0, 0.08), 0.08),
    ]
    rows = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        bnd_cache: dict[int, object] = {}
        run_cache: dict[tuple, dict] = {}

        for pname, vals, default_v in sweeps:
            for v in vals:
                cfg = dict(
                    gamma_prox=0.25,
                    k_nbr=15,
                    hb_stop_frac=0.65,
                    steps=280,
                    init_ortho=0.08,
                )
                cfg[pname] = v
                key = (cfg["gamma_prox"], cfg["k_nbr"], cfg["hb_stop_frac"], cfg["steps"], cfg["init_ortho"])
                if key not in run_cache:
                    kn = int(cfg["k_nbr"])
                    if kn not in bnd_cache:
                        bnd_cache[kn] = build_manifold_graph(x_tr, k_nbr=kn, two_pass=True, device=DEV)
                    fit = fit_scmanifold_nmf(
                        x_tr, latent_dim=k, bundle=bnd_cache[kn], seed=42, device=DEV,
                        **BASE_PARAMS,
                        gamma_prox=float(cfg["gamma_prox"]),
                        k_nbr=kn,
                        hb_stop_frac=float(cfg["hb_stop_frac"]),
                        steps=int(cfg["steps"]),
                        init_ortho=float(cfg["init_ortho"]),
                    )
                    inf = infer_oos(fit, x_te, device=DEV)
                    c_tr_r = _row_l2(fit["c_bar"])
                    c_te_r = _row_l2(inf["c_bar"])
                    g = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=42)
                    o = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
                    hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                    hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                    ora_fix = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                    run_cache[key] = {
                        "knn_pres": g["knn_pres"],
                        "geodesic_r": g["geodesic_r"],
                        "c_dpt_rho": g["c_dpt_rho"],
                        "oos_t_rho": o["oos_t_rho"],
                        "oos_macro_f1": o.get("oos_macro_f1", float("nan")),
                        "offdiag_cos": hi["offdiag_cos"],
                        "hk_contam_ge4": hk["hk_contam_ge4"],
                        "ora_fix_uniq": ora_fix["ora_uniq"],
                        "ora_strict_uniq": ora_fix["ora_strict_uniq"],
                        "ora_theme_uniq": ora_fix["ora_theme_uniq"],
                        "train_s": fit["elapsed_seconds"],
                    }
                rows.append({
                    "dataset": rnm,
                    "param": pname,
                    "value": v,
                    "is_default": int(v == default_v),
                    **run_cache[key],
                })
        print(f"  [SEC-HP] {rnm} done.", flush=True)
        del ds, x_tr, x_te, bnd_cache
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "secondary_hyperparam_audit.csv", index=False, encoding="utf-8-sig")
    agg = df.groupby(["param", "value"], sort=False)[
        ["knn_pres", "geodesic_r", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq", "train_s"]
    ].mean().round(4)
    print(agg.to_string(), flush=True)
    return df


# =============================================================================
# 2. Unified 5-Dataset Pass: Ref-Space Matrix, Enrichment Guardrails & Budget Parity
# =============================================================================
def run_unified_fairness_and_enrichment_audit() -> None:
    print("\n=== [Audit 2/4] Unified Ref-Space Matrix, Enrichment Guardrails, Coverage, Ambient & Budget Parity ===", flush=True)
    ref_matrix_rows: list[dict] = []
    macro_f1_rows: list[dict] = []
    enr_rows: list[dict] = []
    cov_rows: list[dict] = []
    amb_rows: list[dict] = []
    budget_rows: list[dict] = []

    for rnm, k in REAL_DATASET_SPECS:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        lib_tr = cnt_tr.sum(axis=1)
        lib_te = cnt_te.sum(axis=1)
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        genes = ds["gene_names"]
        libs = load_pathway_libraries(genes)
        amb_genes = AMBIENT_MARKERS.get(rnm, ())

        # Background coverage audit
        cov = pathway_background_coverage(genes)
        cov_rows.append({"dataset": rnm, **cov})

        # Reference spaces: Cosine_PCA30 (L2-norm) AND Euclidean_PCA30 (un-normalized)
        z_cos_tr, z_cos_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        z_euc_tr, z_euc_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=False)

        if DEV == "cuda":
            torch.cuda.synchronize()
        tg0 = time.perf_counter()
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        if DEV == "cuda":
            torch.cuda.synchronize()
        graph_s = time.perf_counter() - tg0

        for mname in MODELS:
            if mname == "scManifold-NMF":
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **BASE_PARAMS)
                fit["elapsed_seconds"] = round(float(fit["elapsed_seconds"]) + float(graph_s), 3)
                inf = infer_oos(fit, x_te, device=DEV)
                is_unc = False
            elif mname == "cNMF":
                fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=42, device=DEV)
                inf = infer_cnmf_oos(fit, cnt_te, steps=500)
                is_unc = False
            elif mname == "scHPF":
                fit = fit_schpf_baseline(cnt_tr, latent_dim=k, max_iter=500, seed=42, device=DEV)
                inf = infer_schpf_oos(fit, cnt_te, seed=42)
                is_unc = False
            elif mname == "scPNMF":
                fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=42, device=DEV)
                inf = infer_scpnmf_oos(fit, x_te)
                is_unc = False
            elif mname == "GNMF":
                fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=42, device=DEV)
                inf = infer_gnmf_oos(fit, x_te, steps=300)
                is_unc = False
            elif mname == "NMF-CD":
                fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=42)
                inf = infer_nmf_cd_oos(fit, x_te)
                is_unc = False
            elif mname == "LDVAE":
                fit = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=42, device=DEV)
                inf = infer_ldvae_oos(fit, cnt_te)
                is_unc = True
            elif mname == "PCA":
                fit = fit_pca_baseline(x_tr, latent_dim=k, seed=42)
                inf = infer_pca_oos(fit, x_te)
                is_unc = True
            else:
                raise ValueError(mname)

            c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
            c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
            c_tr_sph, c_te_sph = _row_l2(c_tr_raw), _row_l2(c_te_raw)

            # 1) OOS Macro-F1 & Accuracy across all 5 datasets (primary + Spherical_L2 for unconstrained)
            oos_main = evaluate_oos_manifold_transfer(
                prepare_manifold_repr(c_tr_raw, is_unc), prepare_manifold_repr(c_te_raw, is_unc),
                t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te,
            )
            macro_f1_rows.append({
                "dataset": rnm, "model": mname, "coord_protocol": ("Native_Raw" if is_unc else "Spherical_L2"),
                "oos_knn_acc": oos_main.get("oos_knn_acc", float("nan")),
                "oos_macro_f1": oos_main.get("oos_macro_f1", float("nan")),
            })
            if is_unc:
                oos_sph = evaluate_oos_manifold_transfer(
                    c_tr_sph, c_te_sph, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te,
                )
                macro_f1_rows.append({
                    "dataset": rnm, "model": f"{mname} (Spherical_L2)", "coord_protocol": "Spherical_L2",
                    "oos_knn_acc": oos_sph.get("oos_knn_acc", float("nan")),
                    "oos_macro_f1": oos_sph.get("oos_macro_f1", float("nan")),
                })

            # 2) 2x2 Reference-Space x Coordinate-Protocol Matrix (on 3 trajectories + kang2018_donor)
            if rnm != "pbmc68k":
                for ref_lbl, ref_te_mat in (("Cosine_PCA30", z_cos_te), ("Euclidean_PCA30", z_euc_te)):
                    for coord_lbl, ctr_m, cte_m in (("Spherical_L2", c_tr_sph, c_te_sph), ("Native_Raw", c_tr_raw, c_te_raw)):
                        g_m = evaluate_manifold_geometry(cte_m, ref_te_mat, t_ref=t_te, labels_ref=y_te, seed=42)
                        ref_matrix_rows.append({
                            "dataset": rnm, "ref_space": ref_lbl, "coord_protocol": coord_lbl, "model": mname,
                            "knn_pres": g_m["knn_pres"], "trust": g_m["trust"],
                            "geodesic_r": g_m["geodesic_r"], "c_dpt_rho": g_m["c_dpt_rho"],
                        })

            # 3) Enrichment Guardrails (GO-DAG collapsed themes, strict fold/overlap, top30/50/100, rank-free MWU)
            if mname != "PCA":
                if mname == "LDVAE":
                    h_entries = [("LDVAE (Pos H)", fit["h_bar"], None), ("LDVAE (Abs |W|)", fit["h_abs_bar"], None)]
                else:
                    h_entries = [(f"{mname} (Physical H)", fit["h_bar"], fit.get("b_basal"))]
                    if mname == "cNMF":
                        h_entries.append(("cNMF (Native h_sc)", fit["h_sc_bar"], None))
                    elif mname == "scHPF":
                        h_entries.append(("scHPF (Native gene_score)", fit["h_gene_score"], None))

                for h_lbl, h_mat, b_vec in h_entries:
                    o50 = run_traceable_ora(h_mat, genes, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                    o30 = run_traceable_ora(h_mat, genes, libs, top_l=30, q_thresh=0.05, fixed_denom=True)
                    o100 = run_traceable_ora(h_mat, genes, libs, top_l=100, q_thresh=0.05, fixed_denom=True)
                    rf = run_rankfree_enrichment(h_mat, genes, libs, q_thresh=0.05, min_auroc=0.60)
                    enr_rows.append({
                        "dataset": rnm, "model": h_lbl,
                        "ora_fix_uniq": o50["ora_uniq"],
                        "ora_strict_uniq": o50["ora_strict_uniq"],
                        "ora_theme_uniq": o50["ora_theme_uniq"],
                        "ora_strict_theme_uniq": o50["ora_strict_theme_uniq"],
                        "ora_fix_top30": o30["ora_uniq"],
                        "ora_theme_top30": o30["ora_theme_uniq"],
                        "ora_fix_top100": o100["ora_uniq"],
                        "ora_theme_top100": o100["ora_theme_uniq"],
                        "rankfree_uniq": rf["rankfree_uniq"],
                        "rankfree_theme_uniq": rf["rankfree_theme_uniq"],
                        "rankfree_dup": rf["rankfree_dup"],
                    })

                # Ambient & HK mass audit (physical H + basal offset)
                hk_a = strict_hk_audit(fit["h_bar"], genes, b_basal=fit.get("b_basal"), ambient_genes=amb_genes)
                amb_rows.append({"dataset": rnm, "model": mname, **hk_a})

            # 4) Convergence & budget verification (scHPF 500-iter + LDVAE 250 vs 400 epochs)
            if rnm != "pbmc68k" and mname == "scHPF":
                g_sp = evaluate_manifold_geometry(c_te_sph, z_cos_te, t_ref=t_te, labels_ref=y_te, seed=42)
                o_sp = run_traceable_ora(fit["h_bar"], genes, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                b_rec = {
                    "dataset": rnm, "model": "scHPF (max_iter=500)", "n_iters_or_epochs": fit["n_iters"],
                    "converged": int(fit["converged"]), "coord_protocol": "Spherical_L2",
                    "knn_pres": g_sp["knn_pres"], "geodesic_r": g_sp["geodesic_r"],
                    "offdiag_cos": h_intrinsic_summary(fit["h_bar"], genes)["offdiag_cos"],
                    "ora_fix_uniq": o_sp["ora_uniq"], "ora_theme_uniq": o_sp["ora_theme_uniq"],
                    "ifn_auc": float("nan"), "ifn_ct_eta2": float("nan"),
                    "train_s": fit["elapsed_seconds"],
                }
                if rnm == "kang2018_donor":
                    kd = evaluate_kang_ifn_decoupling(
                        fit["c_bar"], ds["stim"][tr], inf["c_bar"], y_te, ds["stim"][te],
                        lib_tr=lib_tr, lib_te=lib_te,
                    )
                    b_rec["ifn_auc"], b_rec["ifn_ct_eta2"] = kd["ifn_auc"], kd["ifn_ct_eta2"]
                budget_rows.append(b_rec)

            if rnm != "pbmc68k" and mname == "LDVAE":
                # Record 250-epoch fit + run official 400-epoch fit
                for ep_lbl, ep_n, f_ld, i_ld in [
                    ("LDVAE (250 epochs)", 250, fit, inf),
                ]:
                    o_ld = run_traceable_ora(f_ld["h_bar"], genes, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                    hi_ld = h_intrinsic_summary(f_ld["h_bar"], genes)
                    kd_auc, kd_eta = float("nan"), float("nan")
                    if rnm == "kang2018_donor":
                        kd = evaluate_kang_ifn_decoupling(
                            f_ld["c_bar"], ds["stim"][tr], i_ld["c_bar"], y_te, ds["stim"][te], allow_signed=True,
                        )
                        kd_auc, kd_eta = kd["ifn_auc"], kd["ifn_ct_eta2"]
                    for cp_lbl, cte_ld in (("Native_Raw", i_ld["c_manifold"]), ("Spherical_L2", _row_l2(i_ld["c_manifold"]))):
                        g_ld = evaluate_manifold_geometry(cte_ld, z_cos_te, t_ref=t_te, labels_ref=y_te, seed=42)
                        budget_rows.append({
                            "dataset": rnm, "model": ep_lbl, "n_iters_or_epochs": ep_n,
                            "converged": 1, "coord_protocol": cp_lbl,
                            "knn_pres": g_ld["knn_pres"], "geodesic_r": g_ld["geodesic_r"],
                            "offdiag_cos": hi_ld["offdiag_cos"],
                            "ora_fix_uniq": o_ld["ora_uniq"], "ora_theme_uniq": o_ld["ora_theme_uniq"],
                            "ifn_auc": kd_auc, "ifn_ct_eta2": kd_eta,
                            "train_s": f_ld["elapsed_seconds"],
                        })

                fit400 = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=400, batch_size=256, seed=42, device=DEV)
                inf400 = infer_ldvae_oos(fit400, cnt_te)
                o400 = run_traceable_ora(fit400["h_bar"], genes, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                hi400 = h_intrinsic_summary(fit400["h_bar"], genes)
                kd_auc4, kd_eta4 = float("nan"), float("nan")
                if rnm == "kang2018_donor":
                    kd4 = evaluate_kang_ifn_decoupling(
                        fit400["c_bar"], ds["stim"][tr], inf400["c_bar"], y_te, ds["stim"][te], allow_signed=True,
                    )
                    kd_auc4, kd_eta4 = kd4["ifn_auc"], kd4["ifn_ct_eta2"]
                for cp_lbl, cte_ld in (("Native_Raw", inf400["c_manifold"]), ("Spherical_L2", _row_l2(inf400["c_manifold"]))):
                    g400 = evaluate_manifold_geometry(cte_ld, z_cos_te, t_ref=t_te, labels_ref=y_te, seed=42)
                    budget_rows.append({
                        "dataset": rnm, "model": "LDVAE (400 epochs, scvi default)", "n_iters_or_epochs": 400,
                        "converged": 1, "coord_protocol": cp_lbl,
                        "knn_pres": g400["knn_pres"], "geodesic_r": g400["geodesic_r"],
                        "offdiag_cos": hi400["offdiag_cos"],
                        "ora_fix_uniq": o400["ora_uniq"], "ora_theme_uniq": o400["ora_theme_uniq"],
                        "ifn_auc": kd_auc4, "ifn_ct_eta2": kd_eta4,
                        "train_s": fit400["elapsed_seconds"],
                    })
                del fit400, inf400

        print(f"  [UNIFIED] {rnm} done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    pd.DataFrame(ref_matrix_rows).to_csv(OUT_DIR / "fairness_ref_space_matrix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(macro_f1_rows).to_csv(OUT_DIR / "oos_macro_f1_all5.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(enr_rows).to_csv(OUT_DIR / "fairness_enrichment_guardrails.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cov_rows).to_csv(OUT_DIR / "pathway_background_coverage.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(amb_rows).to_csv(OUT_DIR / "ambient_basal_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(budget_rows).to_csv(OUT_DIR / "fairness_budget_convergence.csv", index=False, encoding="utf-8-sig")
    print("  [UNIFIED] All 6 CSV tables written.", flush=True)


# =============================================================================
# 3. GNMF Graph-Weight Sweep & Same Zero-PCA 2-Pass Graph Isolation Audit
# =============================================================================
def run_gnmf_isolation_audit() -> pd.DataFrame:
    print("\n=== [Audit 3/4] GNMF Graph-Gamma Sweep & Zero-PCA 2-Pass Graph Isolation (3 Trajectories) ===", flush=True)
    rows = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        custom_g = {"s_hat": bnd.s_hat, "d_hat": np.ones(x_tr.shape[0], dtype=np.float32)}

        configs = [
            ("scManifold-NMF (2-Pass Graph)", "ours", None, None),
            ("GNMF (PCA-50, gamma=0.05)", "gnmf", 0.05, None),
            ("GNMF (PCA-50, gamma=0.10)", "gnmf", 0.10, None),
            ("GNMF (PCA-50, gamma=0.20, default)", "gnmf", 0.20, None),
            ("GNMF (PCA-50, gamma=0.50)", "gnmf", 0.50, None),
            ("GNMF (PCA-50, gamma=1.00)", "gnmf", 1.00, None),
            ("GNMF (PCA-50, gamma=2.00)", "gnmf", 2.00, None),
            ("GNMF (Same 2-Pass Graph, gamma=0.20)", "gnmf", 0.20, custom_g),
            ("GNMF (Same 2-Pass Graph, gamma=1.00)", "gnmf", 1.00, custom_g),
        ]
        for lbl, kind, gg, cg in configs:
            if kind == "ours":
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **BASE_PARAMS)
                inf = infer_oos(fit, x_te, device=DEV)
            else:
                fit = fit_gnmf_baseline(
                    x_tr, latent_dim=k, graph_gamma=float(gg), ortho_beta=0.25, custom_graph=cg, seed=42, device=DEV,
                )
                inf = infer_gnmf_oos(fit, x_te, steps=300)
            c_tr_r, c_te_r = _row_l2(fit["c_bar"]), _row_l2(inf["c_bar"])
            g = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=42)
            o = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
            hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
            ora_f = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
            rows.append({
                "dataset": rnm, "variant": lbl,
                "knn_pres": g["knn_pres"], "geodesic_r": g["geodesic_r"],
                "c_dpt_rho": g["c_dpt_rho"], "oos_t_rho": o["oos_t_rho"],
                "offdiag_cos": hi["offdiag_cos"],
                "ora_fix_uniq": ora_f["ora_uniq"], "ora_theme_uniq": ora_f["ora_theme_uniq"],
                "train_s": fit["elapsed_seconds"],
            })
        print(f"  [GNMF-ISO] {rnm} done.", flush=True)
        del ds, x_tr, x_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "fairness_gnmf_isolation.csv", index=False, encoding="utf-8-sig")
    agg = df.groupby("variant", sort=False)[["knn_pres", "geodesic_r", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq"]].mean().round(4)
    print(agg.to_string(), flush=True)
    return df


# =============================================================================
# 4. Multi-Seed (42, 43, 44) PCA-Free Paired Per-Cell Bootstrap & Wilcoxon Stats
# =============================================================================
def run_multiseed_bio_paired_stats() -> pd.DataFrame:
    print("\n=== [Audit 4/4] Multi-Seed (42, 43, 44) PCA-Free Paired Bootstrap 95% CI & Wilcoxon Tests ===", flush=True)
    stat_rows: list[dict] = []

    specs = [
        ("pancreas", 10, [("pancreas:S_score", "S_score"), ("pancreas:G2M_score", "G2M_score")]),
        ("bonemarrow", 12, [("bonemarrow:palantir_pseudotime", "palantir_pseudotime"),
                            ("bonemarrow:palantir_diff_potential", "palantir_diff_potential")]),
    ]
    for rnm, k, target_cols in specs:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for sd in (42, 43, 44):
            preds_by_target: dict[str, dict[str, np.ndarray]] = {tlbl: {} for tlbl, _ in target_cols}
            for mname in MODELS:
                if mname == "scManifold-NMF":
                    fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS)
                    inf = infer_oos(fit, x_te, device=DEV)
                    is_unc = False
                elif mname == "cNMF":
                    fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV)
                    inf = infer_cnmf_oos(fit, cnt_te, steps=500)
                    is_unc = False
                elif mname == "scHPF":
                    fit = fit_schpf_baseline(cnt_tr, latent_dim=k, max_iter=500, seed=sd, device=DEV)
                    inf = infer_schpf_oos(fit, cnt_te, seed=sd)
                    is_unc = False
                elif mname == "scPNMF":
                    fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=sd, device=DEV)
                    inf = infer_scpnmf_oos(fit, x_te)
                    is_unc = False
                elif mname == "GNMF":
                    fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
                    inf = infer_gnmf_oos(fit, x_te, steps=300)
                    is_unc = False
                elif mname == "NMF-CD":
                    fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd)
                    inf = infer_nmf_cd_oos(fit, x_te)
                    is_unc = False
                elif mname == "LDVAE":
                    fit = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=sd, device=DEV)
                    inf = infer_ldvae_oos(fit, cnt_te)
                    is_unc = True
                else:
                    fit = fit_pca_baseline(x_tr, latent_dim=k, seed=sd)
                    inf = infer_pca_oos(fit, x_te)
                    is_unc = True

                c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
                c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
                c_tr_r = prepare_manifold_repr(c_tr_raw, is_unconstrained=is_unc)
                c_te_r = prepare_manifold_repr(c_te_raw, is_unconstrained=is_unc)
                _, idx = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(c_tr_r).kneighbors(c_te_r)
                for tlbl, col in target_cols:
                    y_tr_v = ds["labels_df"][col].values[tr].astype(np.float32)
                    preds_by_target[tlbl][mname] = y_tr_v[idx].mean(axis=1)

                # Also evaluate LDVAE on Spherical_L2 so coordinate normalization never confounds bio stats
                if mname == "LDVAE":
                    _, idx_s = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(_row_l2(c_tr_raw)).kneighbors(_row_l2(c_te_raw))
                    for tlbl, col in target_cols:
                        y_tr_v = ds["labels_df"][col].values[tr].astype(np.float32)
                        preds_by_target[tlbl]["LDVAE (Spherical_L2)"] = y_tr_v[idx_s].mean(axis=1)

            for tlbl, col in target_cols:
                y_te_v = ds["labels_df"][col].values[te].astype(np.float32)
                for r in bootstrap_r2_and_paired_wilcoxon(y_te_v, preds_by_target[tlbl], ref_model="scManifold-NMF", n_boot=1000, seed=sd):
                    stat_rows.append({"task": tlbl, "seed": sd, **r})
            print(f"  [BIO-3S] {rnm} seed={sd} done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(stat_rows)
    df.to_csv(OUT_DIR / "bio_paired_stats_3seeds.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    only = set(sys.argv[1:])
    if not only or "--secondary" in only:
        run_secondary_hyperparam_audit()
    if not only or "--unified" in only:
        run_unified_fairness_and_enrichment_audit()
    if not only or "--gnmf" in only:
        run_gnmf_isolation_audit()
    if not only or "--bio3s" in only:
        run_multiseed_bio_paired_stats()
    print("\n[DONE] All skill-driven audits saved to results/", flush=True)
