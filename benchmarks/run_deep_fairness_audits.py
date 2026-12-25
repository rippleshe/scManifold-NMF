"""Deep Reviewer-Fairness Audits (Zero Plotting, Strictly Train-Only, Sequential Single-GPU).

Generates 3 targeted reviewer-hardening tables:
  1. H-Axis Dual-Protocol Fairness & Strict Fixed-Denominator BH-FDR Audit (5 real datasets x 3 seeds):
     Evaluates all 6 NMF methods under Physical H plus cNMF (Native h_sc_bar) and scHPF (Native gene_score
     = E[beta] * E[eta]) under BOTH overlap>=2 ORA and strict fixed-denominator K*|DB| BH-FDR.
     -> results/fairness_h_axis_by_seed.csv & results/fairness_h_axis_dual_protocol.csv
  2. Zero-PCA Graph 1-Pass vs 2-Pass Self-Denoising Micro-Ablation (3 developmental trajectories x 3 seeds):
     -> results/graph_twopass_by_seed.csv & results/graph_twopass_ablation.csv
  3. Independent CollecTRI Master-TF Regulon Validation (native human bonemarrow & kang2018_donor, seed 42):
     -> results/case_studies/collectri_tf_audit.csv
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

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
from benchmarks.baselines import (
    fit_cnmf_baseline,
    fit_gnmf_baseline,
    fit_ldvae_baseline,
    fit_nmf_cd_baseline,
    fit_schpf_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_ldvae_oos,
    infer_nmf_cd_oos,
    infer_schpf_oos,
    infer_scpnmf_oos,
)
from benchmarks.data import REAL_DATASET_SPECS, SYNTHETIC_DATASETS, generate_manifold_sim, load_real_dataset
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
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
CASE_DIR = OUT_DIR / "case_studies"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CASE_DIR.mkdir(parents=True, exist_ok=True)

REAL_SEEDS = (42, 43, 44)
MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)


def _score_h(
    dataset: str,
    model_label: str,
    seed: int,
    h_mat: np.ndarray,
    gene_names: np.ndarray,
    libs: dict,
    b_basal: np.ndarray | None = None,
) -> dict:
    hi = h_intrinsic_summary(h_mat, gene_names)
    hk = strict_hk_audit(h_mat, gene_names, b_basal=b_basal)
    ora_std = run_traceable_ora(h_mat, gene_names, libs, top_l=50, q_thresh=0.05, fixed_denom=False)
    ora_fix = run_traceable_ora(h_mat, gene_names, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
    return {
        "dataset": dataset,
        "model": model_label,
        "seed": seed,
        "offdiag_cos": hi["offdiag_cos"],
        "hk_contam_ge4": hk["hk_contam_ge4"],
        "ora_uniq": ora_std["ora_uniq"],
        "ora_dup": ora_std["ora_dup"],
        "ora_fix_uniq": ora_fix["ora_uniq"],
        "ora_fix_dup": ora_fix["ora_dup"],
    }


def run_h_axis_and_collectri_audits() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [Audit 1/2] H-Axis Dual-Protocol (Native Gene Scores) + Strict Fixed-Denom BH-FDR + CollecTRI ===", flush=True)
    h_rows: list[dict] = []
    tf_rows: list[dict] = []

    for rnm, k in REAL_DATASET_SPECS:
        ds = load_real_dataset(rnm, load_counts=True)
        tr = ds["split"] == "train"
        x_tr = ds["x_log1p"][tr]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        gene_names = ds["gene_names"]
        libs = load_pathway_libraries(gene_names)
        tf_sets = load_collectri_regulons(gene_names) if rnm in ("bonemarrow", "kang2018_donor") else {}
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for sd in REAL_SEEDS:
            fits = {
                "scManifold-NMF": fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **MAIN_PARAMS),
                "cNMF": fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV),
                "scHPF": fit_schpf_baseline(cnt_tr, latent_dim=k, seed=sd, device=DEV),
                "scPNMF": fit_scpnmf_baseline(x_tr, latent_dim=k, seed=sd, device=DEV),
                "GNMF": fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV),
                "NMF-CD": fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd),
            }

            entries = [
                ("scManifold-NMF (Physical H)", fits["scManifold-NMF"]["h_bar"], fits["scManifold-NMF"].get("b_basal")),
                ("cNMF (Physical H)", fits["cNMF"]["h_bar"], None),
                ("cNMF (Native h_sc)", fits["cNMF"]["h_sc_bar"], None),
                ("scHPF (Physical H)", fits["scHPF"]["h_bar"], None),
                ("scHPF (Native gene_score)", fits["scHPF"]["h_gene_score"], None),
                ("scPNMF (Physical H)", fits["scPNMF"]["h_bar"], None),
                ("GNMF (Physical H)", fits["GNMF"]["h_bar"], None),
                ("NMF-CD (Physical H)", fits["NMF-CD"]["h_bar"], None),
            ]
            for lbl, h_mat, b_vec in entries:
                h_rows.append(_score_h(rnm, lbl, sd, h_mat, gene_names, libs, b_basal=b_vec))
                if sd == 42 and tf_sets:
                    tf_res = run_collectri_tf_audit(h_mat, gene_names, tf_sets, top_l=50, q_thresh=0.05)
                    tf_rows.append({"dataset": rnm, "model": lbl, **tf_res})

        print(f"  [H-DUAL] {rnm} (3 seeds x 8 protocols) done.", flush=True)
        del ds, x_tr, cnt_tr, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df_seed = pd.DataFrame(h_rows)
    df_seed.to_csv(OUT_DIR / "fairness_h_axis_by_seed.csv", index=False, encoding="utf-8-sig")

    num_cols = ["offdiag_cos", "hk_contam_ge4", "ora_uniq", "ora_dup", "ora_fix_uniq", "ora_fix_dup"]
    df_summ = df_seed.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    df_summ.to_csv(OUT_DIR / "fairness_h_axis_dual_protocol.csv", index=False, encoding="utf-8-sig")

    traj_summ = df_summ[df_summ["dataset"].isin(["paul15", "pancreas", "bonemarrow"])].groupby("model", sort=False)[num_cols].mean()
    all5_summ = df_summ.groupby("model", sort=False)[num_cols].mean()
    print("\n--- H-Axis Dual-Protocol 3-Trajectory Mean ---")
    print(traj_summ.round(4).to_string())
    print("\n--- H-Axis Dual-Protocol 5-Real Mean ---")
    print(all5_summ.round(4).to_string())

    df_tf = pd.DataFrame(tf_rows)
    df_tf.to_csv(CASE_DIR / "collectri_tf_audit.csv", index=False, encoding="utf-8-sig")
    print("\n--- Independent CollecTRI Master-TF Validation (seed 42, top-50, fixed-denom BH-FDR) ---")
    print(df_tf.to_string(index=False))
    return df_summ, df_tf


def run_twopass_graph_ablation() -> pd.DataFrame:
    print("\n=== [Audit 2/2] Zero-PCA Graph 1-Pass vs 2-Pass Micro-Ablation (3 Trajectories x 3 Seeds) ===", flush=True)
    rows: list[dict] = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        for two_p, label in ((False, "1-Pass Raw Cosine"), (True, "2-Pass Zero-PCA (Ours)")):
            bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=two_p, device=DEV)
            for sd in REAL_SEEDS:
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **MAIN_PARAMS)
                inf = infer_oos(fit, x_te, device=DEV)
                c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                g = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                o = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                ora_std = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
                ora_fix = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                rows.append({
                    "dataset": rnm,
                    "graph_variant": label,
                    "seed": sd,
                    "knn_pres": g["knn_pres"],
                    "geodesic_r": g["geodesic_r"],
                    "c_dpt_rho": g["c_dpt_rho"],
                    "oos_t_rho": o["oos_t_rho"],
                    "offdiag_cos": hi["offdiag_cos"],
                    "hk_contam_ge4": hk["hk_contam_ge4"],
                    "ora_uniq": ora_std["ora_uniq"],
                    "ora_fix_uniq": ora_fix["ora_uniq"],
                })
        print(f"  [GRAPH] {rnm} (3 seeds x 2 variants) done.", flush=True)
        torch.cuda.empty_cache()

    df_seed = pd.DataFrame(rows)
    df_seed.to_csv(OUT_DIR / "graph_twopass_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = ["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "ora_fix_uniq"]
    df_summ = df_seed.groupby(["dataset", "graph_variant"], sort=False)[num_cols].mean().reset_index()
    df_summ.to_csv(OUT_DIR / "graph_twopass_ablation.csv", index=False, encoding="utf-8-sig")
    print(df_summ.round(4).to_string(index=False))
    return df_summ


def run_kang_native_decoupling_audit() -> pd.DataFrame:
    """Audit Kang2018 cross-donor IFN decoupling across library-aligned log1p(CP10K), linear CP10K, and native scores."""
    print("\n=== [Audit 3/4] Kang2018 Multi-Protocol IFN Decoupling Audit (3 Seeds) ===", flush=True)
    ds = load_real_dataset("kang2018_donor", load_counts=True)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
    cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
    lib_tr = np.maximum(cnt_tr.sum(axis=1, keepdims=True), 1.0)
    lib_te = np.maximum(cnt_te.sum(axis=1, keepdims=True), 1.0)
    y_te, s_tr, s_te = ds["y_all"][te], ds["stim"][tr], ds["stim"][te]
    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
    k = 12

    rows: list[dict] = []
    for sd in REAL_SEEDS:
        f_our = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **MAIN_PARAMS)
        i_our = infer_oos(f_our, x_te, device=DEV)
        f_cnmf = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV)
        i_cnmf = infer_cnmf_oos(f_cnmf, cnt_te, steps=500)
        f_hpf = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=sd, device=DEV)
        i_hpf = infer_schpf_oos(f_hpf, cnt_te, seed=sd)
        f_pnmf = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=sd, device=DEV)
        i_pnmf = infer_scpnmf_oos(f_pnmf, x_te)
        f_gnmf = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
        i_gnmf = infer_gnmf_oos(f_gnmf, x_te, steps=300)
        f_cd = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd)
        i_cd = infer_nmf_cd_oos(f_cd, x_te)
        f_ld = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=sd, device=DEV)
        i_ld = infer_ldvae_oos(f_ld, cnt_te)

        entries = [
            ("scManifold-NMF (log1p-CP10K)", f_our["c_bar"], i_our["c_bar"], None, None, False, False),
            ("GNMF (log1p-CP10K)", f_gnmf["c_bar"], i_gnmf["c_bar"], None, None, False, False),
            ("scPNMF (log1p-CP10K)", f_pnmf["c_bar"], i_pnmf["c_bar"], None, None, False, False),
            ("NMF-CD (log1p-CP10K)", f_cd["c_bar"], i_cd["c_bar"], None, None, False, False),
            ("LDVAE (Native Latent Z)", f_ld["c_manifold_tr"], i_ld["c_manifold"], None, None, False, True),
            ("cNMF (log1p-CP10K aligned)", f_cnmf["c_bar"], i_cnmf["c_bar"], lib_tr, lib_te, False, False),
            ("cNMF (linear CP10K)", f_cnmf["c_bar"] * (1e4 / lib_tr), i_cnmf["c_bar"] * (1e4 / lib_te), None, None, False, False),
            ("cNMF (Native u_sc Prop)", f_cnmf["u_sc_tr"], i_cnmf["u_sc_te"], None, None, True, False),
            ("scHPF (log1p-CP10K aligned)", f_hpf["c_bar"], i_hpf["c_bar"], lib_tr, lib_te, False, False),
            ("scHPF (linear CP10K)", f_hpf["c_bar"] * (1e4 / lib_tr), i_hpf["c_bar"] * (1e4 / lib_te), None, None, False, False),
            ("scHPF (Native cell_score)", f_hpf["c_cell_score"], i_hpf["c_cell_score"], None, None, False, False),
        ]
        for lbl, c_tr_m, c_te_m, lt_tr, lt_te, r_norm, signed in entries:
            kd = evaluate_kang_ifn_decoupling(
                c_tr_m, s_tr, c_te_m, y_te, s_te, lib_tr=lt_tr, lib_te=lt_te, row_normalize=r_norm, allow_signed=signed,
            )
            rows.append({
                "model": lbl,
                "seed": sd,
                "ifn_idx": kd["ifn_idx"],
                "ifn_auc": kd["ifn_auc"],
                "ifn_ct_eta2": kd["ifn_ct_eta2"],
                "ifn_ct_eta2_raw": kd["ifn_ct_eta2_raw"],
            })
        print(f"  [KANG-AUDIT] seed={sd} done.", flush=True)
        torch.cuda.empty_cache()

    df_seed = pd.DataFrame(rows)
    df_seed.to_csv(OUT_DIR / "fairness_kang_decoupling_by_seed.csv", index=False, encoding="utf-8-sig")
    df_summ = df_seed.groupby("model", sort=False)[["ifn_auc", "ifn_ct_eta2", "ifn_ct_eta2_raw"]].mean().reset_index()
    df_summ.to_csv(OUT_DIR / "fairness_kang_decoupling_audit.csv", index=False, encoding="utf-8-sig")
    print(df_summ.round(4).to_string(index=False))
    return df_summ


def run_scpnmf_init_audit() -> pd.DataFrame:
    """Check whether Euclidean PNMF synthetic collapse depends on abs_svd vs kmeans vs nndsvd init."""
    print("\n=== [Audit 4/4] Euclidean PNMF Initialization Sensitivity Audit (4 Synthetic x 3 Seeds) ===", flush=True)
    rows: list[dict] = []
    for sname in SYNTHETIC_DATASETS:
        for sd in (100, 101, 102):
            ds = generate_manifold_sim(sname, seed=sd)
            ref_te = prepare_manifold_repr(ds["c_star_te"], False) if sname == "trajectory_corr" else ds["geom_te"]
            for init_m in ("abs_svd", "kmeans", "nndsvd"):
                fit = fit_scpnmf_baseline(ds["x_tr"], latent_dim=ds["k_true"], init_method=init_m, seed=sd, device=DEV)
                inf = infer_scpnmf_oos(fit, ds["x_te"])
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                g = evaluate_manifold_geometry(c_te_r, ref_te, t_ref=ds["t_te"], labels_ref=ds["y_te"], seed=sd)
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                rows.append({
                    "dataset": sname,
                    "init_method": init_m,
                    "seed": sd,
                    "knn_pres": g["knn_pres"],
                    "geodesic_r": g["geodesic_r"],
                    "cos_mean": syn["cos_mean"],
                    "cos_min": syn["cos_min"],
                    "collapsed": syn["collapsed"],
                })
        print(f"  [PNMF-INIT] {sname} done.", flush=True)

    df_seed = pd.DataFrame(rows)
    df_seed.to_csv(OUT_DIR / "fairness_scpnmf_init_by_seed.csv", index=False, encoding="utf-8-sig")
    df_summ = df_seed.groupby(["dataset", "init_method"], sort=False)[
        ["knn_pres", "geodesic_r", "cos_mean", "cos_min", "collapsed"]
    ].mean().reset_index()
    df_summ.to_csv(OUT_DIR / "fairness_scpnmf_init_audit.csv", index=False, encoding="utf-8-sig")
    print(df_summ.round(4).to_string(index=False))
    return df_summ


if __name__ == "__main__":
    if "--only-kang-and-twopass" in sys.argv:
        run_twopass_graph_ablation()
        run_kang_native_decoupling_audit()
    elif "--only-new" in sys.argv:
        run_kang_native_decoupling_audit()
        run_scpnmf_init_audit()
    else:
        run_h_axis_and_collectri_audits()
        run_twopass_graph_ablation()
        run_kang_native_decoupling_audit()
        run_scpnmf_init_audit()
    print("\n[DONE] Deep fairness, graph, Kang decoupling, PNMF-init, and CollecTRI audits saved to results/", flush=True)
