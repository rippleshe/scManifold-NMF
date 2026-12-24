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
    fit_nmf_cd_baseline,
    fit_schpf_baseline,
    fit_scpnmf_baseline,
)
from benchmarks.data import REAL_DATASET_SPECS, load_real_dataset
from benchmarks.metrics import (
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


if __name__ == "__main__":
    run_h_axis_and_collectri_audits()
    run_twopass_graph_ablation()
    print("\n[DONE] Deep fairness, graph, and CollecTRI audits saved to results/", flush=True)
