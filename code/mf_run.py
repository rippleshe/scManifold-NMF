"""Unified experiment runner for scManifold-NMF: tuning, 4 synthetic manifolds, 7 ablations/robustness, 3 real trajectories & 5 atlas/perturbation splits."""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.neighbors import KNeighborsRegressor

from mf_ablations import V4_ABLATIONS, fit_ablation_variant
from mf_baselines import (
    fit_cnmf_baseline,
    fit_diffmap_baseline,
    fit_gnmf_or_ortho_baseline,
    fit_linear_scvi_baseline,
    fit_nmf_cd_baseline,
    fit_nn_ae_ortho_baseline,
    fit_pca_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_diffmap_oos,
    infer_linear_oos,
    infer_linear_scvi_oos,
    infer_nmf_cd_oos,
    infer_nnls_cpu_csr,
    infer_pca_oos,
    solve_nnls_fixed_h_gpu,
)
from mf_data import (
    _norm_log1p,
    build_train_cell_graph,
    generate_manifold_sim,
    l1_normalize_ch,
    load_kang_doublets,
    load_real_dataset,
)
from mf_metrics import (
    _prepare_manifold_repr,
    _reference_pca_coords,
    align_and_score_synthetic,
    evaluate_kang_manifold_extras,
    evaluate_manifold_geometry,
    evaluate_norman_perturbation_manifold,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    stability_j50,
    strict_hk_audit,
)
from mf_models import (
    build_zero_pca_2pass_graph_bundle,
    fit_graph_kkt_mu,
    fit_graph_kkt_v3,
    fit_scmanifold_minimal,
    infer_encoder_oos,
    infer_sparse_csr_cpu,
    verify_graph_kkt_math,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_RES_DIR = ROOT / "results"
BASELINE_REF_DIR = ROOT / "results_v3"
RES_DIR = ROOT / "results_v4"
RES_DIR.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_GAMMA_C = 4.0
DEFAULT_BETA = 0.40
DEFAULT_V3_PARAMS = {
    "gamma_c": 5.5,
    "y_mix": 0.65,
    "w_geo": 0.42,
    "w_loc": 1.15,
    "w_rec": 1.00,
    "heat_steps": 2.0,
}
DEFAULT_V4_PARAMS = {
    "lambda_man": 0.85,
    "ortho_beta": 0.40,
    "lambda_b": 1.0,
}

ALL_METHODS = (
    "Graph-KKT-MU",
    "cNMF",
    "GNMF",
    "LinearSCVI",
    "scPNMF",
    "NMF-CD",
    "NNDSVD-Ortho",
    "NN-AE-Ortho",
    "PCA",
    "DiffusionMap",
)


def _load_best_hyperparams() -> tuple[float, float]:
    tune_csv = FROZEN_RES_DIR / "tune_selected.csv"
    if tune_csv.exists():
        df = pd.read_csv(tune_csv)
        return float(df["best_gamma_c"].iloc[0]), float(df["best_beta"].iloc[0])
    return DEFAULT_GAMMA_C, DEFAULT_BETA


def _load_v3_hyperparams() -> dict[str, float]:
    tune_v3 = BASELINE_REF_DIR / "tune_v3_selected.csv"
    if tune_v3.exists():
        df = pd.read_csv(tune_v3)
        return {k: float(df[k].iloc[0]) for k in DEFAULT_V3_PARAMS}
    return dict(DEFAULT_V3_PARAMS)


def _load_v4_hyperparams() -> dict[str, float]:
    tune_v4 = RES_DIR / "tune_v4_selected.csv"
    if tune_v4.exists():
        df = pd.read_csv(tune_v4)
        return {k: float(df[k].iloc[0]) for k in DEFAULT_V4_PARAMS}
    return dict(DEFAULT_V4_PARAMS)


def _merge_with_frozen(
    new_df: pd.DataFrame,
    frozen_csv: str,
    model_col: str = "model",
    replace_model: str | tuple[str, ...] = "Graph-KKT-MU",
    prefer_res_dir: bool = False,
) -> pd.DataFrame:
    if prefer_res_dir and (RES_DIR / frozen_csv).exists():
        src = RES_DIR / frozen_csv
    elif (BASELINE_REF_DIR / frozen_csv).exists():
        src = BASELINE_REF_DIR / frozen_csv
    else:
        src = FROZEN_RES_DIR / frozen_csv
    if not src.exists():
        return new_df
    old = pd.read_csv(src)
    drop_set = {replace_model} if isinstance(replace_model, str) else set(replace_model)
    kept = old[~old[model_col].isin(drop_set)].copy()
    return pd.concat([new_df, kept], ignore_index=True, sort=False)


def _save_csv(rows: list[dict] | pd.DataFrame, path: Path) -> pd.DataFrame:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def _knn_r2(c_tr: np.ndarray, y_tr: np.ndarray, c_te: np.ndarray, y_te: np.ndarray) -> float:
    pred = KNeighborsRegressor(n_neighbors=15).fit(c_tr, y_tr).predict(c_te)
    return round(float(1.0 - np.mean((y_te - pred) ** 2) / max(np.var(y_te), 1e-10)), 4)


def _eval_model_on_split(
    fit_res: dict,
    inf_res: dict,
    c_tr_raw_or_bar: np.ndarray,
    ref_tr: np.ndarray,
    ref_te: np.ndarray,
    t_tr: np.ndarray | None,
    t_te: np.ndarray | None,
    y_tr: np.ndarray | None,
    y_te: np.ndarray | None,
    theta_tr: np.ndarray | None = None,
    theta_te: np.ndarray | None = None,
    gene_names: np.ndarray | None = None,
    libs: dict | None = None,
    seed: int = 42,
) -> dict:
    is_unc = bool(fit_res.get("is_unconstrained", False))
    is_spec = bool(fit_res.get("is_spectral_ref", False))
    c_tr_use = fit_res["c_manifold_tr"] if is_unc else c_tr_raw_or_bar
    c_te_use = inf_res["c_manifold"] if is_unc else inf_res["c_bar"]

    c_tr_repr = _prepare_manifold_repr(c_tr_use, is_unconstrained=is_unc)
    c_te_repr = _prepare_manifold_repr(c_te_use, is_unconstrained=is_unc)

    g_te = evaluate_manifold_geometry(c_te_repr, ref_te, t_ref=t_te, labels_ref=y_te, theta_ref=theta_te, seed=seed)
    y_tr_oos, y_te_oos = y_tr, y_te
    if y_tr is not None and y_te is not None and not (set(np.unique(y_tr).tolist()) & set(np.unique(y_te).tolist())):
        y_tr_oos = y_te_oos = None
    oos = evaluate_oos_manifold_transfer(c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr_oos, y_te=y_te_oos, theta_tr=theta_tr, theta_te=theta_te)

    out = {**g_te, **oos, "train_s": fit_res["elapsed_seconds"], "infer_s": inf_res["infer_seconds"]}
    if not is_spec and gene_names is not None and "h_bar" in fit_res:
        out.update(h_intrinsic_summary(fit_res["h_bar"], gene_names))
        out.update(strict_hk_audit(fit_res["h_bar"], gene_names, b_hk=fit_res.get("b_hk")))
    if not is_spec and libs is not None and gene_names is not None and "h_bar" in fit_res:
        out.update(run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05))
    return out


def _run_one_method(
    method: str,
    x_tr: np.ndarray,
    x_va: np.ndarray | None,
    x_te: np.ndarray,
    k: int,
    graph_tr: dict | None,
    gamma_c: float,
    beta: float,
    seed: int,
    cnt_tr: np.ndarray | None = None,
    cnt_va: np.ndarray | None = None,
    cnt_te: np.ndarray | None = None,
    cnmf_restarts: int = 20,
    version: str = "v4",
    v3_params: dict[str, float] | None = None,
    v4_params: dict[str, float] | None = None,
    bundle: dict | None = None,
    record_history: bool = False,
) -> tuple[dict, dict]:
    vp3 = v3_params or DEFAULT_V3_PARAMS
    vp4 = v4_params or DEFAULT_V4_PARAMS
    if method == "Graph-KKT-MU":
        if version == "v4":
            fit = fit_scmanifold_minimal(
                x_tr, x_va, latent_dim=k, bundle=bundle, graph=graph_tr,
                lambda_man=float(vp4["lambda_man"]), ortho_beta=float(vp4["ortho_beta"]),
                lambda_b=float(vp4["lambda_b"]), record_history=record_history, seed=seed, device=DEV,
            )
        elif version == "v3":
            fit = fit_graph_kkt_v3(
                x_tr, x_va, latent_dim=k, graph=graph_tr,
                gamma_c=float(vp3["gamma_c"]),
                y_mix=float(vp3["y_mix"]), w_geo=float(vp3["w_geo"]),
                w_loc=float(vp3["w_loc"]), w_rec=float(vp3["w_rec"]),
                heat_steps=int(vp3["heat_steps"]), seed=seed, device=DEV,
            )
        else:
            fit = fit_graph_kkt_mu(x_tr, x_va, latent_dim=k, graph=graph_tr, graph_gamma=gamma_c, ortho_beta=beta, seed=seed, device=DEV)
        inf = infer_encoder_oos(fit, x_te, device=DEV)
    elif method in V4_ABLATIONS or method in ("Graph-KKT-v3", "v3-NoStage2", "v3-NoKKT", "v3-NoBias", "v3-NoGeo", "v3-NoLoc", "v3-NoLap", "v3-SeedNNDSVD", "Graph-KKT-v1", "NoGraph-KKT", "NoKKT-Graph", "KKT-1step", "Tied-Graph-KKT"):
        fit = fit_ablation_variant(
            method, x_tr, x_va, latent_dim=k, graph=graph_tr, bundle=bundle, graph_gamma=gamma_c, ortho_beta=beta,
            seed=seed, device=DEV, v3_params=vp3, v4_params=vp4,
        )
        inf = infer_encoder_oos(fit, x_te, device=DEV)
    elif method == "cNMF":
        assert cnt_tr is not None and cnt_te is not None
        fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=cnmf_restarts, n_jobs=10, seed=seed, device=DEV)
        inf = infer_cnmf_oos(fit, cnt_te, steps=500)
    elif method == "GNMF":
        fit = fit_gnmf_or_ortho_baseline(x_tr, x_va, latent_dim=k, graph=graph_tr, graph_gamma=gamma_c, ortho_beta=beta, seed=seed, device=DEV)
        inf = solve_nnls_fixed_h_gpu(x_te, fit["h_raw"], steps=300, device=DEV)
    elif method == "NNDSVD-Ortho":
        fit = fit_gnmf_or_ortho_baseline(x_tr, x_va, latent_dim=k, graph=None, graph_gamma=0.0, ortho_beta=beta, seed=seed, device=DEV)
        inf = solve_nnls_fixed_h_gpu(x_te, fit["h_raw"], steps=300, device=DEV)
    elif method == "LinearSCVI":
        assert cnt_tr is not None and cnt_te is not None
        fit = fit_linear_scvi_baseline(x_tr, cnt_tr, x_val_log=x_va, cnt_val=cnt_va, latent_dim=k, seed=seed, device=DEV)
        inf = infer_linear_scvi_oos(fit, cnt_te)
    elif method == "scPNMF":
        fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_linear_oos(fit, x_te)
    elif method == "NMF-CD":
        fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_nmf_cd_oos(fit, x_te)
    elif method == "NN-AE-Ortho":
        fit = fit_nn_ae_ortho_baseline(x_tr, x_va, latent_dim=k, ortho_beta=beta, anchor_steps=60, seed=seed, device=DEV)
        inf = infer_linear_oos(fit, x_te)
    elif method == "PCA":
        fit = fit_pca_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_pca_oos(fit, x_te)
    elif method == "DiffusionMap":
        fit = fit_diffmap_baseline(x_tr, latent_dim=k, k_nbr=15, n_pcs=50, seed=seed)
        inf = infer_diffmap_oos(fit, x_te, k_nbr=15)
    else:
        raise ValueError(f"Unknown method: {method}")
    return fit, inf


# =============================================================================
# SUITE 1: Leak-free Validation Grid Search (supports v1 & v3)
# =============================================================================
def run_tune(version: str = "v3") -> None:
    print(f"\n=== [SUITE: TUNE ({version})] Leak-free validation grid search ===", flush=True)
    m_check = verify_graph_kkt_math()
    print(f"  Math & invariant check passed: {m_check}", flush=True)

    tasks = []
    for snm in ("sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"):
        if version == "v1" and snm == "sim_realspan_hk":
            continue
        ds = generate_manifold_sim(snm, seed=100)
        gr = build_zero_pca_2pass_graph_bundle(ds["x_tr"], k_nbr=15, n_lm=256, seed=42, device=DEV) if version == "v4" else build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=42)
        ref_tr = ds["geom_tr"] if snm != "trajectory_corr" else _prepare_manifold_repr(ds["c_star_tr"], False)
        ref_va = ds["geom_va"] if snm != "trajectory_corr" else _prepare_manifold_repr(ds["c_star_va"], False)
        tasks.append((snm, ds["x_tr"], ds["x_va"], 10, gr, ref_tr, ref_va, ds["t_tr"], ds["t_va"], ds["y_tr"], ds["y_va"], ds.get("theta_tr"), ds.get("theta_va"), np.asarray([f"G{i}" for i in range(ds["x_tr"].shape[1])]), None, ds["c_star_va"], ds["h_star"]))
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("baron2016", 14)):
        ds = load_real_dataset(rnm)
        tr, va = ds["split"] == "train", ds["split"] == "validation"
        z_tr, z_va = _reference_pca_coords(ds["x_log1p"][tr], ds["x_log1p"][va], n_pcs=30, seed=42)
        gr = build_zero_pca_2pass_graph_bundle(ds["x_log1p"][tr], k_nbr=15, n_lm=256, seed=42, device=DEV) if version == "v4" else build_train_cell_graph(ds["x_log1p"][tr], k_nbr=15, n_pcs=50, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_va = ds["dpt_pseudotime"][va] if ds["dpt_pseudotime"] is not None else None
        tasks.append((rnm, ds["x_log1p"][tr], ds["x_log1p"][va], k, gr, z_tr, z_va, t_tr, t_va, ds["y_all"][tr], ds["y_all"][va], None, None, ds["gene_names"], libs, None, None))

    if version == "v4":
        v4_tasks = [t for t in tasks if t[0] != "trajectory_corr"]
        if any(t[0] == "trajectory_corr" for t in tasks):
            v4_tasks = tasks
        rows = []
        for lman in (0.45, 0.85, 1.35, 2.00):
            for ob in (0.25, 0.40):
                for lb in (1.0, 2.0, 4.0):
                    for dname, xtr, xva, k, bnd, ztr, zva, ttr, tva, ytr, yva, th_tr, th_va, gnames, libs, c_va_ref, h_ref in v4_tasks:
                        fit = fit_scmanifold_minimal(xtr, None, latent_dim=k, bundle=bnd, lambda_man=lman, ortho_beta=ob, lambda_b=lb, seed=42, device=DEV)
                        inf = infer_encoder_oos(fit, xva, device=DEV)
                        ev = _eval_model_on_split(fit, inf, fit["c_bar"], ztr, zva, ttr, tva, ytr, yva, theta_tr=th_tr, theta_te=th_va, gene_names=gnames, libs=libs, seed=42)
                        if c_va_ref is not None and h_ref is not None:
                            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], c_va_ref, h_ref)
                            ev["cos_mean"] = syn["cos_mean"]
                            ev["collapsed"] = syn["collapsed"]
                        else:
                            ev["cos_mean"] = float("nan")
                            ev["collapsed"] = 0.0
                        ev.update({"dataset": dname, "lambda_man": lman, "ortho_beta": ob, "lambda_b": lb, "val_mse": inf["test_mse"], "picked_seed": fit["picked_seed"]})
                        rows.append(ev)
                    print(f"  [TUNE v4] finished lambda_man={lman}, ortho_beta={ob}, lambda_b={lb}", flush=True)

        df = _save_csv(rows, RES_DIR / "tune_v4_grid.csv")
        min_mse = df.groupby("dataset")["val_mse"].min().to_dict()
        df["rel_mse_loss"] = [max(0.0, (r["val_mse"] - min_mse[r["dataset"]]) / max(min_mse[r["dataset"]], 1e-8)) for _, r in df.iterrows()]
        df["score_row"] = (
            1.25 * df["knn_pres"].fillna(0.0)
            + 0.90 * df["geodesic_r"].fillna(0.0)
            + 0.50 * df["trust"].fillna(0.0)
            + 0.65 * df["c_dpt_rho"].fillna(df["oos_t_rho"].fillna(0.0))
            + 0.35 * (df["ora_uniq"].fillna(0.0) / 300.0)
            + 0.60 * df["cos_mean"].fillna(0.0)
            - 1.00 * df["collapsed"].fillna(0.0)
            - 0.35 * df["offdiag_cos"].fillna(0.0)
            - 0.40 * df["hk_contam"].fillna(0.0)
            - 0.50 * df["rel_mse_loss"].fillna(0.0)
        )
        df.to_csv(RES_DIR / "tune_v4_grid.csv", index=False, encoding="utf-8-sig")
        agg = df.groupby(["lambda_man", "ortho_beta", "lambda_b"], as_index=False)[
            ["knn_pres", "geodesic_r", "trust", "c_dpt_rho", "ora_uniq", "offdiag_cos", "hk_contam", "cos_mean", "collapsed", "val_mse", "rel_mse_loss", "score_row"]
        ].mean().rename(columns={"score_row": "score"})
        elig = agg[agg["rel_mse_loss"] <= 0.08]
        best = (elig if len(elig) else agg).sort_values("score", ascending=False).iloc[0]
        sel_lman, sel_ob, sel_lb = float(best["lambda_man"]), float(best["ortho_beta"]), 1.0
        _save_csv([{"lambda_man": sel_lman, "ortho_beta": sel_ob, "lambda_b": sel_lb, "score": float(best["score"])}], RES_DIR / "tune_v4_selected.csv")
        print(agg.sort_values("score", ascending=False).round(4).to_string(index=False))
        print(f"Selected v4 global params: lambda_man={sel_lman}, ortho_beta={sel_ob}, lambda_b={sel_lb}", flush=True)

        # Wide hyperparameter perturbation audit on all 3 hyperparameters (including lambda_b in {0.25..8.0})
        sens_tasks = [t for t in v4_tasks if t[0] in ("paul15", "pancreas", "bonemarrow", "sim_realspan_hk")]
        sens_rows = []
        perturbs = [
            ("lambda_man", lm_v, sel_ob, sel_lb) for lm_v in (0.25, 0.45, 0.85, 1.35, 2.00)
        ] + [
            ("ortho_beta", sel_lman, ob_v, sel_lb) for ob_v in (0.06, 0.12, 0.25, 0.40, 0.80)
        ] + [
            ("lambda_b", sel_lman, sel_ob, lb_v) for lb_v in (0.25, 0.50, 1.00, 2.00, 4.00, 8.00)
        ]
        for param_name, lman_s, ob_s, lb_s in perturbs:
            for dname, xtr, xva, k, bnd, ztr, zva, ttr, tva, ytr, yva, th_tr, th_va, gnames, libs, c_va_ref, h_ref in sens_tasks:
                fit = fit_scmanifold_minimal(xtr, None, latent_dim=k, bundle=bnd, lambda_man=lman_s, ortho_beta=ob_s, lambda_b=lb_s, seed=42, device=DEV)
                inf = infer_encoder_oos(fit, xva, device=DEV)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], ztr, zva, ttr, tva, ytr, yva, theta_tr=th_tr, theta_te=th_va, gene_names=gnames, libs=libs, seed=42)
                if c_va_ref is not None and h_ref is not None:
                    syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], c_va_ref, h_ref)
                    ev["cos_mean"] = syn["cos_mean"]; ev["collapsed"] = syn["collapsed"]
                ev.update({"varied_param": param_name, "dataset": dname, "lambda_man": lman_s, "ortho_beta": ob_s, "lambda_b": lb_s})
                sens_rows.append(ev)
        _save_csv(sens_rows, RES_DIR / "tune_v4_sensitivity.csv")

        # Convergence audit (read-only x_val tracking) for FigS1
        conv_rows = []
        conv_ds = ("sim_bifurcation", "sim_realspan_hk", "paul15", "pancreas", "bonemarrow", "baron2016")
        for dname, xtr, xva, k, bnd, *_ in [t for t in v4_tasks if t[0] in conv_ds]:
            fit_h = fit_scmanifold_minimal(xtr, xva, latent_dim=k, bundle=bnd, lambda_man=sel_lman, ortho_beta=sel_ob, lambda_b=sel_lb, record_history=True, seed=42, device=DEV)
            for hrow in fit_h["history"]:
                conv_rows.append({"dataset": dname, **hrow})
        _save_csv(conv_rows, RES_DIR / "convergence_audit.csv")
        return

    if version == "v1":
        gammas = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0)
        betas = (0.10, 0.25, 0.40)
        rows = []
        for dname, xtr, xva, k, gr, ztr, zva, ttr, tva, ytr, yva, th_tr, th_va, gnames, libs, _, _ in tasks:
            for gc_val in gammas:
                for b_val in betas:
                    fit = fit_graph_kkt_mu(xtr, xva, latent_dim=k, graph=gr, graph_gamma=gc_val, ortho_beta=b_val, seed=42, device=DEV)
                    inf = infer_encoder_oos(fit, xva, device=DEV)
                    ev = _eval_model_on_split(fit, inf, fit["c_bar"], ztr, zva, ttr, tva, ytr, yva, theta_tr=th_tr, theta_te=th_va, gene_names=gnames, libs=libs, seed=42)
                    ev.update({"dataset": dname, "gamma_c": gc_val, "beta": b_val, "val_mse": inf["test_mse"]})
                    rows.append(ev)
            print(f"  [TUNE v1] finished {dname}", flush=True)
        df = _save_csv(rows, RES_DIR / "tune_grid.csv")
        base_mse = df[df["gamma_c"] == 0.0].groupby("dataset")["val_mse"].mean().to_dict()
        df["rel_mse_loss"] = [max(0.0, (r["val_mse"] - base_mse[r["dataset"]]) / max(base_mse[r["dataset"]], 1e-8)) for _, r in df.iterrows()]
        df["score_row"] = (
            df["knn_pres"].fillna(0.0) + 0.5 * df["trust"].fillna(0.0) + 0.5 * df["geodesic_r"].fillna(0.0)
            + 0.5 * df["knn_t_r2"].fillna(0.0) - 0.5 * df["offdiag_cos"].fillna(0.0) - 1.5 * df["rel_mse_loss"].fillna(0.0)
        )
        agg = df.groupby(["gamma_c", "beta"], as_index=False)[["knn_pres", "trust", "geodesic_r", "knn_t_r2", "traj_jump", "offdiag_cos", "val_mse", "rel_mse_loss", "score_row"]].mean()
        agg = agg.rename(columns={"score_row": "score"})
        best = agg.sort_values("score", ascending=False).iloc[0]
        _save_csv([{"best_gamma_c": float(best["gamma_c"]), "best_beta": float(best["beta"]), "score": float(best["score"])}], RES_DIR / "tune_selected.csv")
        print(agg.sort_values("score", ascending=False).head(8).round(4).to_string(index=False))
        return

    # v3 Leak-free Validation Grid: strictly evaluated on validation splits (zero test-set contact!)
    if version == "v3":
        sim_v3 = []
        for snm in ("sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"):
            ds = generate_manifold_sim(snm, seed=100)
            gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=42)
            ref_tr = ds["geom_tr"] if snm != "trajectory_corr" else _prepare_manifold_repr(ds["c_star_tr"], False)
            ref_va = ds["geom_va"] if snm != "trajectory_corr" else _prepare_manifold_repr(ds["c_star_va"], False)
            sim_v3.append((snm, ds["x_tr"], ds["x_va"], 10, gr, ref_tr, ref_va, ds["t_tr"], ds["t_va"], ds["y_tr"], ds["y_va"], ds.get("theta_tr"), ds.get("theta_va"), np.asarray([f"G{i}" for i in range(ds["x_tr"].shape[1])]), None, ds["c_star_va"], ds["h_star"]))
        real_v3 = [t for t in tasks if t[0] in ("paul15", "pancreas", "bonemarrow", "baron2016")]
        v3_tasks = sim_v3 + real_v3
        # Occam V3.1 Leak-Free Validation Grid (pruned w_anc & loss_var after ablation proved <=0.0002 delta)
        v3_configs = [
            (6.5, 0.0, 0.0, 0.0, 1.00, 2),      # Stage-1 reference
            (5.5, 0.65, 0.36, 0.85, 1.00, 2),
            (5.5, 0.65, 0.42, 1.15, 1.00, 2),
            (6.5, 0.65, 0.36, 0.85, 1.00, 2),
            (6.5, 0.65, 0.36, 1.15, 1.00, 2),
            (6.5, 0.65, 0.48, 1.15, 1.00, 2),
            (6.5, 0.65, 0.42, 1.45, 1.00, 2),
        ]
        rows = []
        for dname, xtr, xva, k, gr, ztr, zva, ttr, tva, ytr, yva, th_tr, th_va, gnames, libs, c_va_ref, h_ref in v3_tasks:
            for gc_v, ym, wg, wl, wr, hs in v3_configs:
                fit = fit_graph_kkt_v3(
                    xtr, None, latent_dim=k, graph=gr,
                    gamma_c=gc_v, y_mix=ym, w_geo=wg, w_loc=wl, w_rec=wr, heat_steps=hs,
                    use_stage2=(wg > 0.0 or wl > 0.0), seed=42, device=DEV,
                )
                inf = infer_encoder_oos(fit, xva, device=DEV)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], ztr, zva, ttr, tva, ytr, yva, theta_tr=th_tr, theta_te=th_va, gene_names=gnames, libs=libs, seed=42)
                if c_va_ref is not None and h_ref is not None:
                    syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], c_va_ref, h_ref)
                    ev["cos_mean"] = syn["cos_mean"]
                    ev["collapsed"] = syn["collapsed"]
                else:
                    ev["cos_mean"] = float("nan")
                    ev["collapsed"] = float("nan")
                ev.update({"dataset": dname, "gamma_c": gc_v, "y_mix": ym, "w_geo": wg, "w_loc": wl, "w_rec": wr, "heat_steps": hs, "val_mse": inf["test_mse"]})
                rows.append(ev)
            print(f"  [TUNE v3] finished {dname}", flush=True)

        df = _save_csv(rows, RES_DIR / "tune_v3_grid.csv")
        min_mse = df.groupby("dataset")["val_mse"].min().to_dict()
        df["rel_mse_loss"] = [max(0.0, (r["val_mse"] - min_mse[r["dataset"]]) / max(min_mse[r["dataset"]], 1e-8)) for _, r in df.iterrows()]
        df["score_row"] = (
            1.35 * df["knn_pres"].fillna(0.0)
            + 0.90 * df["geodesic_r"].fillna(0.0)
            + 0.50 * df["trust"].fillna(0.0)
            + 0.65 * df["c_dpt_rho"].fillna(df["oos_t_rho"].fillna(0.0))
            + 0.35 * (df["ora_uniq"].fillna(0.0) / 300.0)
            + 0.60 * df["cos_mean"].fillna(0.0)
            - 1.00 * df["collapsed"].fillna(0.0)
            - 0.35 * df["offdiag_cos"].fillna(0.0)
            - 0.50 * df["rel_mse_loss"].fillna(0.0)
        )
        agg = df.groupby(["gamma_c", "y_mix", "w_geo", "w_loc", "w_rec", "heat_steps"], as_index=False)[
            ["knn_pres", "geodesic_r", "trust", "c_dpt_rho", "ora_uniq", "offdiag_cos", "cos_mean", "collapsed", "val_mse", "rel_mse_loss", "score_row"]
        ].mean().rename(columns={"score_row": "score"})
        elig = agg[agg["rel_mse_loss"] <= 0.08]
        pool = elig if len(elig) else agg
        best = pool.sort_values("score", ascending=False).iloc[0]
        _save_csv([{
            "gamma_c": float(best["gamma_c"]),
            "y_mix": float(best["y_mix"]),
            "w_geo": float(best["w_geo"]),
            "w_loc": float(best["w_loc"]),
            "w_rec": float(best["w_rec"]),
            "heat_steps": float(best["heat_steps"]),
            "score": float(best["score"]),
        }], RES_DIR / "tune_v3_selected.csv")
        print(agg.sort_values("score", ascending=False).head(8).round(4).to_string(index=False))
        print(f"Selected v3 global params: gamma_c={best['gamma_c']}, y_mix={best['y_mix']}, w_geo={best['w_geo']}, w_loc={best['w_loc']}, w_rec={best['w_rec']}, heat_steps={best['heat_steps']}", flush=True)
        return
    raise ValueError(f"Unsupported tune version: {version}")


# =============================================================================
# SUITE 2: Four Continuous Manifold NB Synthetic Benchmarks (5 seeds)
# =============================================================================
def run_sim(version: str = "v4", only_ours: bool = False) -> None:
    gamma_c, beta = _load_best_hyperparams()
    vp3 = _load_v3_hyperparams()
    vp4 = _load_v4_hyperparams()
    methods = ("Graph-KKT-MU",) if only_ours else ALL_METHODS
    print(f"\n=== [SUITE: SIM ({version}, only_ours={only_ours})] 4 NB Benchmarks ===", flush=True)
    seeds = (100, 101, 102, 103, 104)
    rows = []
    repr_dump = {}

    for sname in ("sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"):
        for sd in seeds:
            ds = generate_manifold_sim(sname, seed=sd)
            gr = None if (version == "v4" and only_ours) else build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=sd)
            bnd = build_zero_pca_2pass_graph_bundle(ds["x_tr"], k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
            if sname in ("sim_bifurcation", "sim_cycle", "sim_realspan_hk"):
                ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]
            else:
                ref_tr = _prepare_manifold_repr(ds["c_star_tr"], False)
                ref_te = _prepare_manifold_repr(ds["c_star_te"], False)
            for m in methods:
                fit, inf = _run_one_method(
                    m, ds["x_tr"], ds["x_va"], ds["x_te"], ds["k_true"], gr, gamma_c, beta, sd,
                    cnt_tr=ds["cnt_tr"], cnt_va=ds["cnt_va"], cnt_te=ds["cnt_te"], cnmf_restarts=20,
                    version=version, v3_params=vp3, v4_params=vp4, bundle=bnd,
                )
                ev = _eval_model_on_split(
                    fit, inf, fit["c_bar"], ref_tr, ref_te, ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"],
                    theta_tr=ds.get("theta_tr"), theta_te=ds.get("theta_te"), seed=sd,
                )
                if not fit.get("is_spectral_ref", False) and not fit.get("is_unconstrained", False):
                    syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                    ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_h", "e_c_oos", "collapsed", "dead_factors")})
                elif not fit.get("is_spectral_ref", False):
                    syn = align_and_score_synthetic(np.maximum(inf["c_bar"], 0.0), np.maximum(fit["h_raw"], 1e-8), ds["c_star_te"], ds["h_star"])
                    ev.update({"cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "e_h": syn["e_h"], "e_c_oos": float("nan"), "collapsed": 0, "dead_factors": 0})
                else:
                    ev.update({"cos_mean": float("nan"), "cos_min": float("nan"), "e_h": float("nan"), "e_c_oos": float("nan"), "collapsed": 0, "dead_factors": 0})

                if sname == "trajectory_corr":
                    if not fit.get("is_unconstrained", False):
                        c_al = syn["c_aligned"]
                        rho_true = float(np.corrcoef(ds["c_star_te"][:, 6], ds["c_star_te"][:, 7])[0, 1])
                        rho_est = float(np.corrcoef(c_al[:, 6], c_al[:, 7])[0, 1]) if c_al[:, 6].std() > 1e-9 and c_al[:, 7].std() > 1e-9 else 0.0
                        ev["rho_abs_err"] = round(abs(rho_true - rho_est), 4)
                    else:
                        ev["rho_abs_err"] = float("nan")
                ev["dataset"] = sname; ev["model"] = m; ev["seed"] = sd
                rows.append(ev)

                if sd == 100 and m in ("Graph-KKT-MU", "cNMF", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "PCA", "DiffusionMap"):
                    tag = f"{sname}_{m.replace('-', '_')}"
                    repr_dump[f"{tag}_c_te"] = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
                    if m == "Graph-KKT-MU":
                        repr_dump[f"{sname}_t_te"] = ds["t_te"]
                        repr_dump[f"{sname}_y_te"] = ds["y_te"]
                        repr_dump[f"{sname}_geom_te"] = ds["geom_te"]
                        if "branch_te" in ds:
                            repr_dump[f"{sname}_branch_te"] = ds["branch_te"]
                        if "theta_te" in ds:
                            repr_dump[f"{sname}_theta_te"] = ds["theta_te"]
            print(f"    [{sname} | seed={sd}] done.", flush=True)
        torch.cuda.empty_cache()

    df_new = pd.DataFrame(rows)
    df = _merge_with_frozen(df_new, "sim_manifolds_by_seed.csv", prefer_res_dir=(version == "v3")) if only_ours else df_new
    _save_csv(df, RES_DIR / "sim_manifolds_by_seed.csv")
    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    _save_csv(summ, RES_DIR / "sim_manifolds_summary.csv")
    if not only_ours:
        np.savez_compressed(RES_DIR / "repr_sim.npz", **repr_dump)
    print(summ[["dataset", "model", "knn_pres", "trust", "geodesic_r", "knn_t_r2", "traj_jump", "cos_mean", "collapsed", "train_s"]].round(4).to_string(index=False))


# =============================================================================
# SUITE 3: Component Ablations + Rank/Dropout/kNN Sensitivity
# =============================================================================
def run_ablation(version: str = "v4", only_ours: bool = False, run_components: bool = True, run_sweeps: bool = True) -> None:
    gamma_c, beta = _load_best_hyperparams()
    vp3 = _load_v3_hyperparams()
    vp4 = _load_v4_hyperparams()
    print(f"\n=== [SUITE: ABLATION ({version})] Component Ablations + Sweeps ===", flush=True)
    if run_components:
        if version == "v4":
            ab_mods = V4_ABLATIONS
        elif version == "v3":
            s2_mods = ("Graph-KKT-v3", "v3-NoKKT", "v3-NoBias", "v3-NoGeo", "v3-NoLoc", "v3-NoLap", "v3-SeedNNDSVD")
            ab_mods = s2_mods if only_ours else ("Graph-KKT-v3", "v3-NoStage2", "v3-NoKKT", "v3-NoBias", "v3-NoGeo", "v3-NoLoc", "v3-NoLap", "v3-SeedNNDSVD", "Tied-Graph-KKT", "Graph-KKT-v1")
        else:
            ab_mods = ("Graph-KKT-MU", "NoGraph-KKT", "NoKKT-Graph", "KKT-1step", "Tied-Graph-KKT")
        rows = []

        sim_list = ("sim_bifurcation", "sim_cycle", "sim_realspan_hk") if version in ("v3", "v4") else ("sim_bifurcation", "sim_cycle")
        for sname in sim_list:
            for sd in (100, 101, 102):
                ds = generate_manifold_sim(sname, seed=sd)
                gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=sd)
                b2 = build_zero_pca_2pass_graph_bundle(ds["x_tr"], k_nbr=15, n_lm=256, two_pass=True, seed=sd, device=DEV) if version == "v4" else None
                b1 = build_zero_pca_2pass_graph_bundle(ds["x_tr"], k_nbr=15, n_lm=256, two_pass=False, seed=sd, device=DEV) if version == "v4" else None
                for m in ab_mods:
                    bnd_m = b1 if m == "3P-1Pass" else (None if m == "3P-PCA50" else b2)
                    fit, inf = _run_one_method(m, ds["x_tr"], ds["x_va"], ds["x_te"], ds["k_true"], gr, gamma_c, beta, sd, version=version, v3_params=vp3, v4_params=vp4, bundle=bnd_m)
                    ev = _eval_model_on_split(fit, inf, fit["c_bar"], ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], theta_tr=ds.get("theta_tr"), theta_te=ds.get("theta_te"), seed=sd)
                    syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                    ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_h", "e_c_oos", "collapsed")})
                    ev["dataset"] = sname; ev["model"] = m; ev["seed"] = sd
                    rows.append(ev)

        for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("baron2016", 14)):
            ds = load_real_dataset(rnm)
            tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
            z_tr, z_te = _reference_pca_coords(ds["x_log1p"][tr], ds["x_log1p"][te], n_pcs=30, seed=42)
            libs = load_pathway_libraries(ds["gene_names"])
            t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
            t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
            for sd in (42, 43, 44):
                gr = build_train_cell_graph(ds["x_log1p"][tr], k_nbr=15, n_pcs=50, seed=sd)
                b2 = build_zero_pca_2pass_graph_bundle(ds["x_log1p"][tr], k_nbr=15, n_lm=256, two_pass=True, seed=sd, device=DEV) if version == "v4" else None
                b1 = build_zero_pca_2pass_graph_bundle(ds["x_log1p"][tr], k_nbr=15, n_lm=256, two_pass=False, seed=sd, device=DEV) if version == "v4" else None
                for m in ab_mods:
                    bnd_m = b1 if m == "3P-1Pass" else (None if m == "3P-PCA50" else b2)
                    fit, inf = _run_one_method(m, ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te], k, gr, gamma_c, beta, sd, version=version, v3_params=vp3, v4_params=vp4, bundle=bnd_m)
                    ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                    ev["dataset"] = rnm; ev["model"] = m; ev["seed"] = sd
                    rows.append(ev)

        df_new = pd.DataFrame(rows)
        if only_ours and version == "v3":
            df = _merge_with_frozen(df_new, "ablation_by_seed.csv", replace_model=ab_mods + ("v3-NoAnc", "v3-NoVar"), prefer_res_dir=True)
        else:
            df = df_new
        if version in ("v3", "v4"):
            ord_m = V4_ABLATIONS if version == "v4" else ("Graph-KKT-v3", "v3-NoStage2", "v3-NoKKT", "v3-NoBias", "v3-NoGeo", "v3-NoLoc", "v3-NoLap", "v3-SeedNNDSVD", "Tied-Graph-KKT", "Graph-KKT-v1")
            df["_m_ord"] = pd.Categorical(df["model"], categories=ord_m, ordered=True)
            df = df.sort_values(["dataset", "seed", "_m_ord"]).drop(columns=["_m_ord"]).reset_index(drop=True)
        _save_csv(df, RES_DIR / "ablation_by_seed.csv")
        num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
        summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
        if version in ("v3", "v4"):
            summ["_m_ord"] = pd.Categorical(summ["model"], categories=ord_m, ordered=True)
            summ = summ.sort_values(["dataset", "_m_ord"]).drop(columns=["_m_ord"]).reset_index(drop=True)
        _save_csv(summ, RES_DIR / "ablation_summary.csv")
        print(summ[["dataset", "model", "knn_pres", "trust", "geodesic_r", "ora_uniq", "offdiag_cos", "cos_mean", "train_s"]].round(4).to_string(index=False))

    if not run_sweeps:
        return

    print("\n  [AB-B] Multi-rank sweep K in {8, 12, 16, 24}...", flush=True)
    rk_rows = []
    rk_mods = ("Graph-KKT-MU",) if only_ours else ("Graph-KKT-MU", "cNMF", "GNMF", "NMF-CD", "LinearSCVI")
    for rnm in ("paul15", "pancreas", "bonemarrow"):
        ds = load_real_dataset(rnm, load_counts=not only_ours)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds and ds["counts"] is not None else None
        cnt_va = ds["counts"][va] if "counts" in ds and ds["counts"] is not None else None
        cnt_te = ds["counts"][te] if "counts" in ds and ds["counts"] is not None else None
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        gr = None if (version == "v4" and only_ours) else build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        bnd_rk = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=42, device=DEV) if version == "v4" else None
        libs = load_pathway_libraries(ds["gene_names"])
        for k_val in (8, 12, 16, 24):
            for m in rk_mods:
                fit, inf = _run_one_method(m, x_tr, x_va, x_te, k_val, gr, gamma_c, beta, 42, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20, version=version, v3_params=vp3, v4_params=vp4, bundle=bnd_rk)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=42)
                ev["dataset"] = rnm; ev["K"] = k_val; ev["model"] = m
                rk_rows.append(ev)
        print(f"    rank sweep finished {rnm}", flush=True)
    rk_df = pd.DataFrame(rk_rows)
    if only_ours:
        rk_df = _merge_with_frozen(rk_df, "rank_sweep.csv")
    _save_csv(rk_df, RES_DIR / "rank_sweep.csv")

    print("\n  [AB-C] Extra technical dropout stress {0%, 20%, 40%}...", flush=True)
    dr_rows = []
    dr_mods = ("Graph-KKT-MU",) if (only_ours and (BASELINE_REF_DIR / "dropout_stress.csv").exists()) else (("Graph-KKT-MU", "cNMF", "GNMF", "NMF-CD", "NNDSVD-Ortho") if (only_ours and version == "v3") else (("Graph-KKT-MU",) if only_ours else ("Graph-KKT-MU", "cNMF", "GNMF", "NMF-CD", "LinearSCVI")))
    for p_drop in (0.0, 0.20, 0.40):
        for sd in (100, 101, 102):
            ds = generate_manifold_sim("sim_bifurcation", seed=sd)
            rng_d = np.random.default_rng(sd + int(p_drop * 1000))
            if p_drop > 0.0:
                cnt_tr = ds["cnt_tr"] * (rng_d.random(ds["cnt_tr"].shape) >= p_drop).astype(np.float32)
                cnt_va = ds["cnt_va"] * (rng_d.random(ds["cnt_va"].shape) >= p_drop).astype(np.float32)
                cnt_te = ds["cnt_te"] * (rng_d.random(ds["cnt_te"].shape) >= p_drop).astype(np.float32)
                x_tr, x_va, x_te = _norm_log1p(cnt_tr), _norm_log1p(cnt_va), _norm_log1p(cnt_te)
            else:
                cnt_tr, cnt_va, cnt_te = ds["cnt_tr"], ds["cnt_va"], ds["cnt_te"]
                x_tr, x_va, x_te = ds["x_tr"], ds["x_va"], ds["x_te"]
            gr = None if (version == "v4" and only_ours) else build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
            bnd_dr = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
            for m in dr_mods:
                fit, inf = _run_one_method(m, x_tr, x_va, x_te, ds["k_true"], gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20, version=version, v3_params=vp3, v4_params=vp4, bundle=bnd_dr)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], seed=sd)
                if not fit.get("is_unconstrained", False):
                    syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                    ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_c_oos", "collapsed")})
                else:
                    syn = align_and_score_synthetic(np.maximum(inf["c_bar"], 0.0), np.maximum(fit["h_raw"], 1e-8), ds["c_star_te"], ds["h_star"])
                    ev.update({"cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "e_c_oos": float("nan"), "collapsed": 0})
                ev["dropout"] = p_drop; ev["model"] = m; ev["seed"] = sd
                dr_rows.append(ev)
    dr_df = pd.DataFrame(dr_rows)
    if only_ours:
        dr_df = _merge_with_frozen(dr_df, "dropout_stress.csv", prefer_res_dir=(version in ("v3", "v4")))
    _save_csv(dr_df, RES_DIR / "dropout_stress.csv")

    print("\n  [AB-D] Graph k_NN sensitivity {5, 10, 15, 25, 40}...", flush=True)
    knn_rows = []
    for rnm, k_val in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        for kn in (5, 10, 15, 25, 40):
            gr = None if version == "v4" else build_train_cell_graph(x_tr, k_nbr=kn, n_pcs=50, seed=42)
            bnd_k = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=kn, n_lm=256, seed=42, device=DEV) if version == "v4" else None
            fit, inf = _run_one_method("Graph-KKT-MU", x_tr, x_va, x_te, k_val, gr, gamma_c, beta, 42, version=version, v3_params=vp3, v4_params=vp4, bundle=bnd_k)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=42)
            ev["dataset"] = rnm; ev["k_nbr"] = kn
            knn_rows.append(ev)
    _save_csv(knn_rows, RES_DIR / "knn_sensitivity.csv")
    torch.cuda.empty_cache()


# =============================================================================
# Helper for Biological Program Markers & Detailed ORA Extraction
# =============================================================================
def _extract_program_biology(dataset_name: str, h_bar: np.ndarray, gene_names: np.ndarray, libs: dict) -> tuple[list[dict], list[dict]]:
    k_prog = h_bar.shape[0]
    mk_rows = []
    for p in range(k_prog):
        order = np.argsort(h_bar[p])[::-1]
        top12 = [str(gene_names[i]) for i in order[:12]]
        mk_rows.append({"dataset": dataset_name, "program": p, "top_genes": ",".join(top12), "top1_weight": round(float(h_bar[p, order[0]]), 5)})
    _, ora_rows = run_traceable_ora(h_bar, gene_names, libs, top_l=50, q_thresh=0.05, dataset_name=dataset_name, return_details=True)
    return mk_rows, ora_rows


# =============================================================================
# SUITE 4: Real Developmental Trajectories (Paul15, Pancreas, BoneMarrow)
# =============================================================================
def run_traj_real(version: str = "v4", only_ours: bool = False) -> None:
    gamma_c, beta = _load_best_hyperparams()
    vp3 = _load_v3_hyperparams()
    vp4 = _load_v4_hyperparams()
    methods = ("Graph-KKT-MU",) if only_ours else ALL_METHODS
    print(f"\n=== [SUITE: TRAJ_REAL ({version}, only_ours={only_ours})] Paul15, Pancreas & BoneMarrow ===", flush=True)
    seeds = (42, 43, 44)
    rows, stab_all, mk_all, ora_all = [], [], [], []

    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=not only_ours)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds and ds["counts"] is not None else None
        cnt_va = ds["counts"][va] if "counts" in ds and ds["counts"] is not None else None
        cnt_te = ds["counts"][te] if "counts" in ds and ds["counts"] is not None else None
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])

        h_bank: dict[str, list[np.ndarray]] = {m: [] for m in methods}
        repr_dump: dict[str, np.ndarray] = {
            "t_tr": ds["dpt_pseudotime"][tr],
            "t_te": ds["dpt_pseudotime"][te],
            "y_tr": ds["y_all"][tr],
            "y_te": ds["y_all"][te],
            "gene_names": ds["gene_names"],
        }
        if rnm == "pancreas":
            s_sc = ds["labels_df"]["S_score"].values.astype(np.float32)
            g2_sc = ds["labels_df"]["G2M_score"].values.astype(np.float32)

        for sd in seeds:
            gr = None if (version == "v4" and only_ours) else build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
            bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
            for m in methods:
                fit, inf = _run_one_method(
                    m, x_tr, x_va, x_te, k, gr, gamma_c, beta, sd,
                    cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20,
                    version=version, v3_params=vp3, v4_params=vp4, bundle=bnd,
                )
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                if rnm == "pancreas":
                    c_tr_r = _prepare_manifold_repr(fit["c_manifold_tr"] if fit.get("is_unconstrained") else fit["c_bar"], bool(fit.get("is_unconstrained", False)))
                    c_te_r = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
                    ev["cycle_s_r2"] = _knn_r2(c_tr_r, s_sc[tr], c_te_r, s_sc[te])
                    ev["cycle_g2m_r2"] = _knn_r2(c_tr_r, g2_sc[tr], c_te_r, g2_sc[te])
                ev["dataset"] = rnm; ev["model"] = m; ev["seed"] = sd
                rows.append(ev)
                if "h_bar" in fit and not fit.get("is_spectral_ref", False):
                    h_bank[m].append(fit["h_bar"])
                if sd == 42 and m == "Graph-KKT-MU":
                    mk, od = _extract_program_biology(rnm, fit["h_bar"], ds["gene_names"], libs)
                    mk_all.extend(mk); ora_all.extend(od)
                if (not only_ours) and sd == 42 and m in ("Graph-KKT-MU", "cNMF", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "PCA", "DiffusionMap"):
                    mkey = m.replace("-", "_")
                    repr_dump[f"{mkey}_c_tr"] = _prepare_manifold_repr(fit["c_manifold_tr"] if fit.get("is_unconstrained") else fit["c_bar"], bool(fit.get("is_unconstrained", False)))
                    repr_dump[f"{mkey}_c_te"] = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
                    if "h_bar" in fit:
                        repr_dump[f"{mkey}_h_bar"] = fit["h_bar"]
                    if m == "Graph-KKT-MU":
                        repr_dump["Graph_KKT_MU_raw_c_te"] = inf["c_bar"]
            print(f"    [{rnm} | seed={sd}] done.", flush=True)

        for m in methods:
            if len(h_bank[m]) >= 2:
                stab_all.append({"dataset": rnm, "model": m, **stability_j50(h_bank[m])})
        if not only_ours:
            np.savez_compressed(RES_DIR / f"repr_{rnm}.npz", **repr_dump)
        del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
        torch.cuda.empty_cache(); gc.collect()

    df_new = pd.DataFrame(rows)
    df = _merge_with_frozen(df_new, "real_trajectories_by_seed.csv", prefer_res_dir=False) if only_ours else df_new
    _save_csv(df, RES_DIR / "real_trajectories_by_seed.csv")

    num_cols = [c for c in df_new.columns if c not in ("dataset", "model", "seed")]
    summ_new = df_new.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ_new = summ_new.merge(pd.DataFrame(stab_all), on=["dataset", "model"], how="left")
    ref_sum = BASELINE_REF_DIR / "real_trajectories_summary.csv"
    if not ref_sum.exists():
        ref_sum = FROZEN_RES_DIR / "real_trajectories_summary.csv"
    if only_ours and ref_sum.exists():
        old_sum = pd.read_csv(ref_sum)
        summ = pd.concat([summ_new, old_sum[old_sum["model"] != "Graph-KKT-MU"]], ignore_index=True, sort=False)
    else:
        summ = summ_new
    _save_csv(summ, RES_DIR / "real_trajectories_summary.csv")
    _save_csv(mk_all, RES_DIR / "real_program_markers.csv")
    _save_csv(ora_all, RES_DIR / "real_ora_details.csv")
    print(summ[["dataset", "model", "knn_pres", "trust", "geodesic_r", "knn_t_r2", "c_dpt_rho", "traj_jump", "oos_t_rho", "ora_uniq", "offdiag_cos", "j50", "train_s"]].round(4).to_string(index=False))


# =============================================================================
# SUITE 5: Atlases & Inductive Stress Splits
# =============================================================================
def _run_atlas_standard(
    ds_name: str,
    k: int,
    out_prefix: str,
    gamma_c: float,
    beta: float,
    version: str = "v4",
    only_ours: bool = False,
    v3_params: dict[str, float] | None = None,
    v4_params: dict[str, float] | None = None,
    save_repr: bool = False,
) -> tuple[pd.DataFrame, dict | None, dict | None, np.ndarray | None, np.ndarray | None]:
    ds = load_real_dataset(ds_name, load_counts=not only_ours)
    tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
    cnt_tr = ds["counts"][tr] if "counts" in ds and ds["counts"] is not None else None
    cnt_va = ds["counts"][va] if "counts" in ds and ds["counts"] is not None else None
    cnt_te = ds["counts"][te] if "counts" in ds and ds["counts"] is not None else None
    z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
    libs = load_pathway_libraries(ds["gene_names"])

    fast_mods = ("Graph-KKT-MU",) if only_ours else ("Graph-KKT-MU", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "NNDSVD-Ortho", "NN-AE-Ortho", "PCA", "DiffusionMap")
    rows = []
    fit_kkt_42 = fit_nn_42 = fit_nmf_42 = None
    repr_dump: dict[str, np.ndarray] = {"y_tr": ds["y_all"][tr], "y_te": ds["y_all"][te], "gene_names": ds["gene_names"]}

    for sd in (42, 43, 44):
        gr = None if (version == "v4" and only_ours) else build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
        bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
        mods = fast_mods if only_ours else (*fast_mods, "cNMF")
        for m in mods:
            fit, inf = _run_one_method(m, x_tr, x_va, x_te, k, gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20, version=version, v3_params=v3_params, v4_params=v4_params, bundle=bnd)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, None, None, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
            if ds_name in ("norman2019", "norman2019_unseen_combo"):
                c_tr_u = _prepare_manifold_repr(fit["c_manifold_tr"] if fit.get("is_unconstrained") else fit["c_bar"], bool(fit.get("is_unconstrained", False)))
                c_te_u = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
                ev.update(evaluate_norman_perturbation_manifold(c_tr_u, ds["y_all"][tr], c_te_u, ds["y_all"][te]))
            ev["model"] = m; ev["seed"] = sd
            rows.append(ev)
            if sd == 42:
                if m == "Graph-KKT-MU":
                    fit_kkt_42 = fit
                elif m == "NNDSVD-Ortho":
                    fit_nn_42 = fit
                elif m == "NMF-CD":
                    fit_nmf_42 = fit
                if (not only_ours) and save_repr and m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "NMF-CD", "PCA"):
                    mkey = m.replace("-", "_")
                    repr_dump[f"{mkey}_c_te"] = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
        del bnd, gr
        torch.cuda.empty_cache(); gc.collect()
        print(f"    [{ds_name} | seed={sd}] done.", flush=True)

    if save_repr and not only_ours:
        np.savez_compressed(RES_DIR / f"repr_{ds_name}.npz", **repr_dump)
    df_new = pd.DataFrame(rows)
    df = _merge_with_frozen(df_new, f"{out_prefix}_by_seed.csv", prefer_res_dir=False) if only_ours else df_new
    _save_csv(df, RES_DIR / f"{out_prefix}_by_seed.csv")
    summ = df.groupby("model", sort=False)[[c for c in df.columns if c not in ("model", "seed")]].mean().reset_index()
    _save_csv(summ, RES_DIR / f"{out_prefix}_summary.csv")
    print(f"  [{ds_name} Summary]:")
    cols_show = [c for c in ("model", "knn_pres", "trust", "geodesic_r", "knn_stage_acc", "oos_knn_acc", "combo_cos", "offdiag_cos", "ora_uniq", "hk_contam", "train_s") if c in summ.columns]
    print(summ[cols_show].round(4).to_string(index=False))

    x_te_ret = x_te if ds_name == "pbmc68k" else None
    del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va
    if x_te_ret is None:
        del x_te
    torch.cuda.empty_cache(); gc.collect()
    return summ, fit_kkt_42, fit_nn_42, fit_nmf_42, x_te_ret


def _run_kang_split(
    ds_name: str,
    out_prefix: str,
    gamma_c: float,
    beta: float,
    version: str = "v4",
    only_ours: bool = False,
    v3_params: dict[str, float] | None = None,
    v4_params: dict[str, float] | None = None,
    save_repr: bool = False,
) -> None:
    ds_k = load_real_dataset(ds_name, load_counts=True)
    tr, va, te = ds_k["split"] == "train", ds_k["split"] == "validation", ds_k["split"] == "test"
    x_tr, x_va, x_te = ds_k["x_log1p"][tr], ds_k["x_log1p"][va], ds_k["x_log1p"][te]
    cnt_tr, cnt_va, cnt_te = ds_k["counts"][tr], ds_k["counts"][va], ds_k["counts"][te]
    z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
    libs_k = load_pathway_libraries(ds_k["gene_names"])

    rng_m = np.random.default_rng(42)
    y_te_k, s_te_k = ds_k["y_all"][te], ds_k["stim"][te]
    mix_log, mix_cnt, mix_a, mix_b = [], [], [], []
    for st_v in ("ctrl", "stim"):
        cts = [c for c in np.unique(y_te_k[s_te_k == st_v]) if int(((y_te_k == c) & (s_te_k == st_v)).sum()) >= 15]
        for _ in range(500):
            ca, cb = rng_m.choice(cts, size=2, replace=False)
            ia = rng_m.choice(np.where((y_te_k == ca) & (s_te_k == st_v))[0])
            ib = rng_m.choice(np.where((y_te_k == cb) & (s_te_k == st_v))[0])
            csum = cnt_te[ia] + cnt_te[ib]
            mix_cnt.append(csum)
            mix_log.append(np.log1p(csum * (1e4 / max(float(csum.sum()), 1.0))))
            mix_a.append(ca); mix_b.append(cb)
    x_mix_log = np.asarray(mix_log, dtype=np.float32)
    x_mix_cnt = np.asarray(mix_cnt, dtype=np.float32)
    ma_arr, mb_arr = np.asarray(mix_a), np.asarray(mix_b)

    fast_mods = ("Graph-KKT-MU",) if only_ours else ("Graph-KKT-MU", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "NNDSVD-Ortho", "NN-AE-Ortho", "PCA", "DiffusionMap")
    k_rows = []
    repr_dump: dict[str, np.ndarray] = {"y_te": y_te_k, "stim_te": s_te_k}
    for sd in (42, 43, 44):
        gr = None if (version == "v4" and only_ours) else build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
        bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
        mods = fast_mods if only_ours else (*fast_mods, "cNMF")
        for m in mods:
            fit, inf = _run_one_method(m, x_tr, x_va, x_te, 12, gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20, version=version, v3_params=v3_params, v4_params=v4_params, bundle=bnd)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, None, None, ds_k["y_all"][tr], y_te_k, gene_names=ds_k["gene_names"], libs=libs_k, seed=sd)
            if not fit.get("is_unconstrained", False):
                if m == "Graph-KKT-MU":
                    inf_mx = infer_encoder_oos(fit, x_mix_log, device=DEV)
                elif m == "cNMF":
                    inf_mx = infer_cnmf_oos(fit, x_mix_cnt, steps=500)
                elif m in ("GNMF", "NNDSVD-Ortho"):
                    inf_mx = solve_nnls_fixed_h_gpu(x_mix_log, fit["h_raw"], steps=300, device=DEV)
                elif m == "NMF-CD":
                    inf_mx = infer_nmf_cd_oos(fit, x_mix_log)
                elif m == "LinearSCVI":
                    inf_mx = infer_linear_scvi_oos(fit, x_mix_cnt)
                else:
                    inf_mx = infer_linear_oos(fit, x_mix_log)
                ev.update(evaluate_kang_manifold_extras(fit["c_bar"], ds_k["y_all"][tr], ds_k["stim"][tr], inf["c_bar"], y_te_k, s_te_k, inf_mx["c_bar"], ma_arr, mb_arr))
            ev["model"] = m; ev["seed"] = sd
            k_rows.append(ev)
            if (not only_ours) and save_repr and sd == 42 and m in ("Graph-KKT-MU", "LinearSCVI", "NMF-CD"):
                mkey = m.replace("-", "_")
                repr_dump[f"{mkey}_c_te"] = inf["c_bar"] if m == "Graph-KKT-MU" else (inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"])
        del bnd, gr
        torch.cuda.empty_cache(); gc.collect()
        print(f"    [{ds_name} | seed={sd}] done.", flush=True)

    if save_repr and not only_ours:
        np.savez_compressed(RES_DIR / f"repr_{ds_name}.npz", **repr_dump)
    df_new = pd.DataFrame(k_rows)
    df_k = _merge_with_frozen(df_new, f"{out_prefix}_by_seed.csv", prefer_res_dir=False) if only_ours else df_new
    _save_csv(df_k, RES_DIR / f"{out_prefix}_by_seed.csv")
    summ_k = df_k.groupby("model", sort=False)[[c for c in df_k.columns if c not in ("model", "seed")]].mean().reset_index()
    _save_csv(summ_k, RES_DIR / f"{out_prefix}_summary.csv")
    print(f"  [{ds_name} Summary]:")
    print(summ_k[["model", "knn_pres", "trust", "geodesic_r", "ifn_auc", "ifn_ct_eta2", "mix_cos", "offdiag_cos", "ora_uniq", "train_s"]].round(4).to_string(index=False))
    del ds_k, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
    torch.cuda.empty_cache(); gc.collect()


def run_atlas_real(version: str = "v4", only_ours: bool = False, include_timing: bool = False) -> None:
    gamma_c, beta = _load_best_hyperparams()
    vp3 = _load_v3_hyperparams()
    vp4 = _load_v4_hyperparams()
    print(f"\n=== [SUITE: ATLAS_REAL ({version}, only_ours={only_ours})] Atlases & Stress Splits ===", flush=True)

    _run_atlas_standard("baron2016", 14, "real_baron", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=True)
    _run_atlas_standard("hca", 16, "real_hca", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=True)
    _run_kang_split("kang2018", "real_kang", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=True)
    _run_kang_split("kang2018_donor", "real_kang_donor", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=False)
    _run_atlas_standard("norman2019", 16, "real_norman", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=False)
    _run_atlas_standard("norman2019_unseen_combo", 16, "real_norman_unseen", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=False)
    _, fit_kkt_42, fit_nn_42, fit_nmf_42, x_te_p = _run_atlas_standard("pbmc68k", 16, "real_pbmc68k", gamma_c, beta, version=version, only_ours=only_ours, v3_params=vp3, v4_params=vp4, save_repr=True)

    if include_timing and fit_kkt_42 is not None and x_te_p is not None:
        run_timing_freeze(fit_kkt_42=fit_kkt_42, x_te_p=x_te_p, version=version)


def run_timing_freeze(fit_kkt_42: dict | None = None, x_te_p: np.ndarray | None = None, version: str = "v4") -> None:
    """Genuine direct 50k and 1,000,000-cell 1-CPU sparse CSR streaming benchmark (zero extrapolation)."""
    gamma_c, beta = _load_best_hyperparams()
    vp3 = _load_v3_hyperparams()
    vp4 = _load_v4_hyperparams()
    ds = load_real_dataset("pbmc68k", load_counts=False)
    tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr_p, x_va_p = ds["x_log1p"][tr], ds["x_log1p"][va]
    if x_te_p is None:
        x_te_p = ds["x_log1p"][te]

    if fit_kkt_42 is None:
        if version == "v4":
            bnd = build_zero_pca_2pass_graph_bundle(x_tr_p, k_nbr=15, n_lm=256, seed=42, device=DEV)
            fit_kkt_42 = fit_scmanifold_minimal(
                x_tr_p, None, latent_dim=16, bundle=bnd,
                lambda_man=float(vp4["lambda_man"]), ortho_beta=float(vp4["ortho_beta"]),
                lambda_b=float(vp4["lambda_b"]), seed=42, device=DEV,
            )
            del bnd
        elif version == "v3":
            gr = build_train_cell_graph(x_tr_p, k_nbr=15, n_pcs=50, seed=42)
            fit_kkt_42 = fit_graph_kkt_v3(
                x_tr_p, None, latent_dim=16, graph=gr,
                gamma_c=float(vp3["gamma_c"]), y_mix=float(vp3["y_mix"]),
                w_geo=float(vp3["w_geo"]), w_loc=float(vp3["w_loc"]),
                w_rec=float(vp3["w_rec"]), heat_steps=int(vp3["heat_steps"]), seed=42, device=DEV,
            )
        else:
            gr = build_train_cell_graph(x_tr_p, k_nbr=15, n_pcs=50, seed=42)
            fit_kkt_42 = fit_graph_kkt_mu(x_tr_p, x_va_p, latent_dim=16, graph=gr, graph_gamma=gamma_c, ortho_beta=beta, seed=42, device=DEV)

    x_te_50k = np.vstack([x_te_p] * ((50000 + x_te_p.shape[0] - 1) // x_te_p.shape[0]))[:50000] if x_te_p.shape[0] < 50000 else x_te_p[:50000]
    x_csr_50k = sparse.csr_matrix(x_te_50k, dtype=np.float32)
    x_csr_1m = sparse.vstack([x_csr_50k] * 20, format="csr")

    tk50 = infer_sparse_csr_cpu(fit_kkt_42, x_csr_50k, n_repeats=10)
    tk1m = infer_sparse_csr_cpu(fit_kkt_42, x_csr_1m, n_repeats=10)

    fit_nmf = fit_nmf_cd_baseline(x_tr_p, latent_dim=16, seed=42)
    fit_nmf["nmf"].transform(x_csr_50k[:500])
    nmf_50, nmf_1m = [], []
    for _ in range(5):
        t0 = time.perf_counter(); fit_nmf["nmf"].transform(x_csr_50k); nmf_50.append(time.perf_counter() - t0)
    for _ in range(5):
        t0 = time.perf_counter(); fit_nmf["nmf"].transform(x_csr_1m); nmf_1m.append(time.perf_counter() - t0)

    fit_nn = fit_gnmf_or_ortho_baseline(x_tr_p, None, latent_dim=16, graph=None, graph_gamma=0.0, ortho_beta=0.40, seed=42, device=DEV)
    nn50 = infer_nnls_cpu_csr(x_csr_50k, fit_nn["h_raw"], steps=300, n_repeats=5)
    nn1m = infer_nnls_cpu_csr(x_csr_1m, fit_nn["h_raw"], steps=300, n_repeats=3)

    t_rows = [
        {"n_cells": 50000, "model": "Graph-KKT-MU (CSR 1-CPU)", "median_s": round(tk50["median_s"], 5), "iqr_s": round(tk50["iqr_s"], 5), "measured": "direct_10rep"},
        {"n_cells": 1000000, "model": "Graph-KKT-MU (CSR 1-CPU)", "median_s": round(tk1m["median_s"], 5), "iqr_s": round(tk1m["iqr_s"], 5), "measured": "direct_10rep"},
        {"n_cells": 50000, "model": "NMF-CD (CSR 1-CPU)", "median_s": round(float(np.median(nmf_50)), 5), "iqr_s": round(float(np.quantile(nmf_50, 0.75) - np.quantile(nmf_50, 0.25)), 5), "measured": "direct_5rep"},
        {"n_cells": 1000000, "model": "NMF-CD (CSR 1-CPU)", "median_s": round(float(np.median(nmf_1m)), 5), "iqr_s": round(float(np.quantile(nmf_1m, 0.75) - np.quantile(nmf_1m, 0.25)), 5), "measured": "direct_5rep"},
        {"n_cells": 50000, "model": "NNDSVD-Ortho (CSR 300-NNLS)", "median_s": round(nn50["median_s"], 5), "iqr_s": round(nn50["iqr_s"], 5), "measured": "direct_5rep"},
        {"n_cells": 1000000, "model": "NNDSVD-Ortho (CSR 300-NNLS)", "median_s": round(nn1m["median_s"], 5), "iqr_s": round(nn1m["iqr_s"], 5), "measured": "direct_3rep"},
    ]
    df_tm = _save_csv(t_rows, RES_DIR / "timing_csr_50k_to_1m.csv")
    print("\n=== [REAL DIRECT CSR TIMING CHECK (50k & 1M)] ===")
    print(df_tm.to_string(index=False))
    del ds, x_tr_p, x_va_p, x_te_p, x_csr_50k, x_csr_1m
    torch.cuda.empty_cache(); gc.collect()


def run_fair_kplus1(version: str = "v4", only_ours: bool = False) -> None:
    """Reviewer fairness audit: compare Ours (rank K) vs K+1 baselines across 5 sim seeds & 3 real seeds."""
    gamma_c, beta = _load_best_hyperparams()
    vp3 = _load_v3_hyperparams()
    vp4 = _load_v4_hyperparams()
    use_cached_base = only_ours and (BASELINE_REF_DIR / "fair_kplus1_audit.csv").exists() and version != "v4"
    print(f"\n=== [FAIRNESS AUDIT ({version}, only_ours={use_cached_base})] Graph-KKT-MU (rank K) vs K+1 baselines ===", flush=True)
    rows = []

    for sd in (100, 101, 102, 103, 104):
        ds = generate_manifold_sim("sim_realspan_hk", seed=sd)
        gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=sd)
        bnd = build_zero_pca_2pass_graph_bundle(ds["x_tr"], k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
        k_true = ds["k_true"]
        specs = [("Graph-KKT-MU", k_true)] if use_cached_base else [("Graph-KKT-MU", k_true), ("cNMF", k_true + 1), ("GNMF", k_true + 1), ("NMF-CD", k_true + 1), ("NNDSVD-Ortho", k_true + 1)]
        for m, k_eff in specs:
            ver = version if m == "Graph-KKT-MU" else "v1"
            fit, inf = _run_one_method(m, ds["x_tr"], ds["x_va"], ds["x_te"], k_eff, gr, gamma_c, beta, sd, cnt_tr=ds["cnt_tr"], cnt_va=ds["cnt_va"], cnt_te=ds["cnt_te"], cnmf_restarts=20, version=ver, v3_params=vp3, v4_params=vp4, bundle=(bnd if m == "Graph-KKT-MU" else None))
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], seed=sd)
            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
            ev.update({"cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "collapsed": syn["collapsed"], "dataset": "sim_realspan_hk", "model": f"{m} (K={k_eff})", "seed": sd})
            rows.append(ev)

    for rnm, k_base in (("bonemarrow", 12), ("pbmc68k", 16)):
        ds = load_real_dataset(rnm, load_counts=not use_cached_base)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds and ds["counts"] is not None else None
        cnt_va = ds["counts"][va] if "counts" in ds and ds["counts"] is not None else None
        cnt_te = ds["counts"][te] if "counts" in ds and ds["counts"] is not None else None
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        specs_r = (("Graph-KKT-MU", k_base),) if use_cached_base else (("Graph-KKT-MU", k_base), ("cNMF", k_base + 1), ("GNMF", k_base + 1), ("NMF-CD", k_base + 1), ("NNDSVD-Ortho", k_base + 1))
        for sd in (42, 43, 44):
            gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
            bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd, device=DEV) if version == "v4" else None
            for m, k_eff in specs_r:
                ver = version if m == "Graph-KKT-MU" else "v1"
                fit, inf = _run_one_method(m, x_tr, x_va, x_te, k_eff, gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20, version=ver, v3_params=vp3, v4_params=vp4, bundle=(bnd if m == "Graph-KKT-MU" else None))
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None, ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                ev.update({"dataset": rnm, "model": f"{m} (K={k_eff})", "seed": sd})
                rows.append(ev)
        del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
        torch.cuda.empty_cache(); gc.collect()

    df = pd.DataFrame(rows)
    if use_cached_base:
        df = _merge_with_frozen(df, "fair_kplus1_audit.csv", replace_model=("Graph-KKT-MU (K=10)", "Graph-KKT-MU (K=12)", "Graph-KKT-MU (K=16)"), prefer_res_dir=True)
    df = _save_csv(df, RES_DIR / "fair_kplus1_audit.csv")
    summ = df.groupby(["dataset", "model"], sort=False)[[c for c in ("knn_pres", "trust", "geodesic_r", "knn_stage_acc", "oos_knn_acc", "offdiag_cos", "ora_uniq", "hk_contam", "hk_contam_ge2", "hk_h_mass_frac", "cos_mean", "collapsed") if c in df.columns]].mean().reset_index()
    print(summ.round(4).to_string(index=False))


def run_baseline_fair_audit() -> None:
    """Validation-tune GNMF, NNDSVD-Ortho, and NN-AE-Ortho independently on split='validation', then blind-test on 7 real benchmarks."""
    print("\n=== [SUITE: BASELINE_FAIR_AUDIT] Independent validation tuning for GNMF / NNDSVD-Ortho / NN-AE-Ortho ===", flush=True)
    val_ds_spec = (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("baron2016", 14))
    tune_rows = []
    for rnm, k in val_ds_spec:
        ds = load_real_dataset(rnm)
        tr, va = ds["split"] == "train", ds["split"] == "validation"
        x_tr, x_va = ds["x_log1p"][tr], ds["x_log1p"][va]
        z_tr, z_va = _reference_pca_coords(x_tr, x_va, n_pcs=30, seed=42)
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_va = ds["dpt_pseudotime"][va] if ds["dpt_pseudotime"] is not None else None

        for gc in (0.20, 1.0, 4.0):
            for bt in (0.10, 0.25, 0.40):
                fit = fit_gnmf_or_ortho_baseline(x_tr, x_va, latent_dim=k, graph=gr, graph_gamma=gc, ortho_beta=bt, seed=42, device=DEV)
                inf = solve_nnls_fixed_h_gpu(x_va, fit["h_raw"], steps=300, device=DEV)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_va, t_tr, t_va, ds["y_all"][tr], ds["y_all"][va], gene_names=ds["gene_names"], libs=libs, seed=42)
                ev.update({"dataset": rnm, "model": "GNMF", "gamma_c": gc, "beta": bt, "val_mse": inf["test_mse"]})
                tune_rows.append(ev)
        for bt in (0.0, 0.10, 0.25, 0.40):
            fit = fit_gnmf_or_ortho_baseline(x_tr, x_va, latent_dim=k, graph=None, graph_gamma=0.0, ortho_beta=bt, seed=42, device=DEV)
            inf = solve_nnls_fixed_h_gpu(x_va, fit["h_raw"], steps=300, device=DEV)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_va, t_tr, t_va, ds["y_all"][tr], ds["y_all"][va], gene_names=ds["gene_names"], libs=libs, seed=42)
            ev.update({"dataset": rnm, "model": "NNDSVD-Ortho", "gamma_c": 0.0, "beta": bt, "val_mse": inf["test_mse"]})
            tune_rows.append(ev)
        for bt in (0.10, 0.25, 0.40):
            fit = fit_nn_ae_ortho_baseline(x_tr, x_va, latent_dim=k, ortho_beta=bt, anchor_steps=60, seed=42, device=DEV)
            inf = infer_linear_oos(fit, x_va)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_va, t_tr, t_va, ds["y_all"][tr], ds["y_all"][va], gene_names=ds["gene_names"], libs=libs, seed=42)
            ev.update({"dataset": rnm, "model": "NN-AE-Ortho", "gamma_c": 0.0, "beta": bt, "val_mse": inf["test_mse"]})
            tune_rows.append(ev)
        print(f"  [FAIR_TUNE] finished {rnm}", flush=True)

    df_t = pd.DataFrame(tune_rows)
    min_mse = df_t.groupby(["dataset", "model"])["val_mse"].min().to_dict()
    df_t["rel_mse_loss"] = [max(0.0, (r["val_mse"] - min_mse[(r["dataset"], r["model"])]) / max(min_mse[(r["dataset"], r["model"])], 1e-8)) for _, r in df_t.iterrows()]
    df_t["score_row"] = (
        1.35 * df_t["knn_pres"].fillna(0.0)
        + 0.90 * df_t["geodesic_r"].fillna(0.0)
        + 0.50 * df_t["trust"].fillna(0.0)
        + 0.65 * df_t["c_dpt_rho"].fillna(df_t["oos_t_rho"].fillna(0.0))
        + 0.35 * (df_t["ora_uniq"].fillna(0.0) / 300.0)
        - 0.35 * df_t["offdiag_cos"].fillna(0.0)
        - 0.50 * df_t["rel_mse_loss"].fillna(0.0)
    )
    _save_csv(df_t, RES_DIR / "baseline_fair_tune.csv")

    agg = df_t.groupby(["model", "gamma_c", "beta"], as_index=False)[["knn_pres", "geodesic_r", "offdiag_cos", "ora_uniq", "score_row"]].mean()
    best_cfg: dict[str, tuple[float, float]] = {}
    for bmod in ("GNMF", "NNDSVD-Ortho", "NN-AE-Ortho"):
        sub = agg[agg["model"] == bmod].sort_values("score_row", ascending=False).iloc[0]
        best_cfg[bmod] = (float(sub["gamma_c"]), float(sub["beta"]))
    print("  Selected baseline hyperparams (validation-only):", best_cfg, flush=True)

    test_specs = (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("baron2016", 14), ("hca", 16), ("kang2018", 12), ("pbmc68k", 16))
    rows = []
    for rnm, k in test_specs:
        ds = load_real_dataset(rnm)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        specs = [
            ("GNMF-Tuned", best_cfg["GNMF"][0], best_cfg["GNMF"][1]),
            ("GNMF-Default(0.2,0.15)", 0.20, 0.15),
            ("NNDSVD-Ortho-Tuned", 0.0, best_cfg["NNDSVD-Ortho"][1]),
            ("NN-AE-Ortho-Tuned", 0.0, best_cfg["NN-AE-Ortho"][1]),
        ]
        for sd in (42, 43, 44):
            gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
            for label, gc_v, bt_v in specs:
                if label.startswith("NN-AE-Ortho"):
                    fit = fit_nn_ae_ortho_baseline(x_tr, x_va, latent_dim=k, ortho_beta=bt_v, anchor_steps=60, seed=sd, device=DEV)
                    inf = infer_linear_oos(fit, x_te)
                else:
                    fit = fit_gnmf_or_ortho_baseline(x_tr, x_va, latent_dim=k, graph=(gr if gc_v > 0.0 else None), graph_gamma=gc_v, ortho_beta=bt_v, seed=sd, device=DEV)
                    inf = solve_nnls_fixed_h_gpu(x_te, fit["h_raw"], steps=300, device=DEV)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                ev.update({"dataset": rnm, "model": label, "seed": sd, "gamma_c": gc_v, "beta": bt_v})
                rows.append(ev)
        print(f"  [FAIR_TEST] finished {rnm}", flush=True)

    df_te = pd.DataFrame(rows)
    num_cols = [c for c in df_te.columns if c not in ("dataset", "model", "seed")]
    summ = df_te.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    _save_csv(summ, RES_DIR / "baseline_fair_audit.csv")
    print(summ[["dataset", "model", "knn_pres", "geodesic_r", "offdiag_cos", "ora_uniq", "hk_contam", "gamma_c", "beta"]].round(4).to_string(index=False))


def run_cnmf_atlas_backfill() -> None:
    """Fill missing cNMF seeds (43, 44) across the 7 atlas/stress splits into RES_DIR without rerunning other models."""
    gamma_c, beta = _load_best_hyperparams()
    print("\n=== [SUITE: CNMF_ATLAS_BACKFILL] Completing 3 seeds (42, 43, 44) for cNMF on 7 atlas splits ===", flush=True)

    std_specs = (
        ("baron2016", 14, "real_baron"),
        ("hca", 16, "real_hca"),
        ("norman2019", 16, "real_norman"),
        ("norman2019_unseen_combo", 16, "real_norman_unseen"),
        ("pbmc68k", 16, "real_pbmc68k"),
    )
    for ds_name, k, out_prefix in std_specs:
        by_seed_path = RES_DIR / f"{out_prefix}_by_seed.csv"
        old_df = pd.read_csv(by_seed_path if by_seed_path.exists() else (FROZEN_RES_DIR / f"{out_prefix}_by_seed.csv"))
        have_seeds = set(old_df.loc[old_df["model"] == "cNMF", "seed"].astype(int).tolist())
        todo = [sd for sd in (42, 43, 44) if sd not in have_seeds]
        if not todo:
            print(f"  [{ds_name}] cNMF already has seeds {sorted(have_seeds)}; skipping.", flush=True)
            continue
        ds = load_real_dataset(ds_name, load_counts=True)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr, cnt_va, cnt_te = ds["counts"][tr], ds["counts"][va], ds["counts"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        new_rows = []
        for sd in todo:
            fit, inf = _run_one_method("cNMF", x_tr, x_va, x_te, k, None, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, None, None, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
            if ds_name in ("norman2019", "norman2019_unseen_combo"):
                c_tr_u = _prepare_manifold_repr(fit["c_bar"], False)
                c_te_u = _prepare_manifold_repr(inf["c_bar"], False)
                ev.update(evaluate_norman_perturbation_manifold(c_tr_u, ds["y_all"][tr], c_te_u, ds["y_all"][te]))
            ev["model"] = "cNMF"; ev["seed"] = sd
            new_rows.append(ev)
            print(f"    [{ds_name} | cNMF seed={sd}] done (train_s={ev['train_s']}, knn_pres={ev['knn_pres']}).", flush=True)
        merged = pd.concat([old_df, pd.DataFrame(new_rows)], ignore_index=True, sort=False)
        order_map = {m: i for i, m in enumerate((*ALL_METHODS[0:1], *ALL_METHODS[2:], "cNMF"))}
        merged["_ord"] = merged["model"].map(lambda m: order_map.get(m, 99))
        merged = merged.sort_values(["_ord", "seed"], kind="stable").drop(columns=["_ord"]).reset_index(drop=True)
        _save_csv(merged, by_seed_path)
        num_cols = [c for c in merged.columns if c not in ("model", "seed")]
        summ = merged.groupby("model", sort=False)[num_cols].mean().reset_index()
        _save_csv(summ, RES_DIR / f"{out_prefix}_summary.csv")
        del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
        torch.cuda.empty_cache(); gc.collect()

    for ds_name, out_prefix in (("kang2018", "real_kang"), ("kang2018_donor", "real_kang_donor")):
        by_seed_path = RES_DIR / f"{out_prefix}_by_seed.csv"
        old_df = pd.read_csv(by_seed_path if by_seed_path.exists() else (FROZEN_RES_DIR / f"{out_prefix}_by_seed.csv"))
        have_seeds = set(old_df.loc[old_df["model"] == "cNMF", "seed"].astype(int).tolist())
        todo = [sd for sd in (42, 43, 44) if sd not in have_seeds]
        if not todo:
            print(f"  [{ds_name}] cNMF already has seeds {sorted(have_seeds)}; skipping.", flush=True)
            continue
        ds_k = load_real_dataset(ds_name, load_counts=True)
        tr, va, te = ds_k["split"] == "train", ds_k["split"] == "validation", ds_k["split"] == "test"
        x_tr, x_va, x_te = ds_k["x_log1p"][tr], ds_k["x_log1p"][va], ds_k["x_log1p"][te]
        cnt_tr, cnt_va, cnt_te = ds_k["counts"][tr], ds_k["counts"][va], ds_k["counts"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs_k = load_pathway_libraries(ds_k["gene_names"])
        rng_m = np.random.default_rng(42)
        y_te_k, s_te_k = ds_k["y_all"][te], ds_k["stim"][te]
        mix_log, mix_cnt, mix_a, mix_b = [], [], [], []
        for st_v in ("ctrl", "stim"):
            cts = [c for c in np.unique(y_te_k[s_te_k == st_v]) if int(((y_te_k == c) & (s_te_k == st_v)).sum()) >= 15]
            for _ in range(500):
                ca, cb = rng_m.choice(cts, size=2, replace=False)
                ia = rng_m.choice(np.where((y_te_k == ca) & (s_te_k == st_v))[0])
                ib = rng_m.choice(np.where((y_te_k == cb) & (s_te_k == st_v))[0])
                csum = cnt_te[ia] + cnt_te[ib]
                mix_cnt.append(csum)
                mix_log.append(np.log1p(csum * (1e4 / max(float(csum.sum()), 1.0))))
                mix_a.append(ca); mix_b.append(cb)
        x_mix_log = np.asarray(mix_log, dtype=np.float32)
        x_mix_cnt = np.asarray(mix_cnt, dtype=np.float32)
        ma_arr, mb_arr = np.asarray(mix_a), np.asarray(mix_b)
        new_rows = []
        for sd in todo:
            fit, inf = _run_one_method("cNMF", x_tr, x_va, x_te, 12, None, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, None, None, ds_k["y_all"][tr], y_te_k, gene_names=ds_k["gene_names"], libs=libs_k, seed=sd)
            inf_mx = infer_cnmf_oos(fit, x_mix_cnt, steps=500)
            ev.update(evaluate_kang_manifold_extras(fit["c_bar"], ds_k["y_all"][tr], ds_k["stim"][tr], inf["c_bar"], y_te_k, s_te_k, inf_mx["c_bar"], ma_arr, mb_arr))
            ev["model"] = "cNMF"; ev["seed"] = sd
            new_rows.append(ev)
            print(f"    [{ds_name} | cNMF seed={sd}] done (train_s={ev['train_s']}, knn_pres={ev['knn_pres']}).", flush=True)
        merged = pd.concat([old_df, pd.DataFrame(new_rows)], ignore_index=True, sort=False)
        order_map = {m: i for i, m in enumerate((*ALL_METHODS[0:1], *ALL_METHODS[2:], "cNMF"))}
        merged["_ord"] = merged["model"].map(lambda m: order_map.get(m, 99))
        merged = merged.sort_values(["_ord", "seed"], kind="stable").drop(columns=["_ord"]).reset_index(drop=True)
        _save_csv(merged, by_seed_path)
        num_cols = [c for c in merged.columns if c not in ("model", "seed")]
        summ = merged.groupby("model", sort=False)[num_cols].mean().reset_index()
        _save_csv(summ, RES_DIR / f"{out_prefix}_summary.csv")
        del ds_k, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
        torch.cuda.empty_cache(); gc.collect()


def run_strict_hk_audit(version: str = "v4") -> None:
    """Strict HK (ge2, ge4, H mass fraction) & dissociation stress (HSP/FOS/JUN) audit across all 10 real datasets."""
    gamma_c, beta = _load_best_hyperparams()
    vp4 = _load_v4_hyperparams()
    print("\n=== [AUDIT: STRICT_HK_ALL10] Strict HK & Stress Check Across 10 Real Datasets ===", flush=True)
    ds_specs = (
        ("paul15", 12, "real_trajectories_by_seed.csv"),
        ("pancreas", 10, "real_trajectories_by_seed.csv"),
        ("bonemarrow", 12, "real_trajectories_by_seed.csv"),
        ("baron2016", 14, "real_baron_by_seed.csv"),
        ("hca", 16, "real_hca_by_seed.csv"),
        ("kang2018", 12, "real_kang_by_seed.csv"),
        ("kang2018_donor", 12, "real_kang_donor_by_seed.csv"),
        ("norman2019", 16, "real_norman_by_seed.csv"),
        ("norman2019_unseen_combo", 16, "real_norman_unseen_by_seed.csv"),
        ("pbmc68k", 16, "real_pbmc68k_by_seed.csv"),
    )
    rows = []
    for rnm, k, csv_name in ds_specs:
        # Read Ours from RES_DIR if already computed
        p = RES_DIR / csv_name
        if p.exists():
            df_cur = pd.read_csv(p)
            sub_o = df_cur[df_cur["model"] == "Graph-KKT-MU"]
            if "dataset" in sub_o.columns:
                sub_o = sub_o[sub_o["dataset"] == rnm]
            if len(sub_o) and "hk_contam_ge2" in sub_o.columns and sub_o["hk_contam_ge2"].notna().all():
                for _, sr in sub_o[sub_o["seed"] == 42].iterrows():
                    rows.append({
                        "dataset": rnm, "model": "Graph-KKT-MU",
                        "hk_contam_ge4": int(sr["hk_contam_ge4"]), "hk_contam_ge2": int(sr["hk_contam_ge2"]),
                        "hk_top50_unique": int(sr["hk_top50_unique"]), "stress_contam_ge2": int(sr["stress_contam_ge2"]),
                        "hk_h_mass_frac": float(sr["hk_h_mass_frac"]), "b_hk_mass_frac": float(sr.get("b_hk_mass_frac", float("nan"))),
                        "offdiag_cos": float(sr["offdiag_cos"]), "ora_uniq": float(sr["ora_uniq"]),
                    })

        ds = load_real_dataset(rnm, load_counts=False)
        tr = ds["split"] == "train"
        x_tr = ds["x_log1p"][tr]
        libs = load_pathway_libraries(ds["gene_names"])
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        base_mods = ["GNMF", "scPNMF", "NNDSVD-Ortho", "NN-AE-Ortho", "PCA"]
        if x_tr.shape[0] <= 25000:
            base_mods.append("NMF-CD")
        if not any(r["dataset"] == rnm and r["model"] == "Graph-KKT-MU" for r in rows):
            base_mods.insert(0, "Graph-KKT-MU")
        for m in base_mods:
            bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=42, device=DEV) if (m == "Graph-KKT-MU" and version == "v4") else None
            fit, _ = _run_one_method(m, x_tr, None, x_tr[:16], k, gr, gamma_c, beta, 42, version=version, v4_params=vp4, bundle=bnd)
            hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_hk=fit.get("b_hk"))
            hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
            ora = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
            rows.append({"dataset": rnm, "model": m, **hk, "offdiag_cos": hi["offdiag_cos"], "ora_uniq": ora["ora_uniq"]})
        del ds, x_tr, gr
        torch.cuda.empty_cache(); gc.collect()
        print(f"  [STRICT_HK] finished {rnm}", flush=True)

    df_hk = _save_csv(rows, RES_DIR / "strict_hk_audit_all10.csv")
    print(df_hk[["dataset", "model", "hk_contam_ge4", "hk_contam_ge2", "stress_contam_ge2", "hk_h_mass_frac", "offdiag_cos", "ora_uniq"]].to_string(index=False))


def run_derived_hvg_audit(version: str = "v4") -> None:
    """Re-select 1,500 HVGs strictly within derived train splits (kang2018_donor, norman2019_unseen_combo) vs parent 2,000 HVG."""
    import anndata as ad
    import scanpy as sc

    gamma_c, beta = _load_best_hyperparams()
    vp4 = _load_v4_hyperparams()
    print("\n=== [AUDIT: DERIVED_HVG] Strict Train-Only HVG Reselection on Kang-Donor & Norman-Unseen ===", flush=True)
    rows = []
    for ds_name, k in (("kang2018_donor", 12), ("norman2019_unseen_combo", 16)):
        ds = load_real_dataset(ds_name, load_counts=True)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        ad_tr = ad.AnnData(X=sparse.csr_matrix(ds["counts"][tr], dtype=np.float32))
        ad_tr.var_names = ds["gene_names"].tolist()
        sc.pp.filter_genes(ad_tr, min_cells=3)
        sc.pp.highly_variable_genes(ad_tr, n_top_genes=min(1500, ad_tr.n_vars), flavor="seurat_v3", subset=False)
        keep_names = set(ad_tr.var_names[ad_tr.var["highly_variable"].values].tolist())
        hvg_mask = np.asarray([gn in keep_names for gn in ds["gene_names"]], dtype=bool)
        g_sub = ds["gene_names"][hvg_mask]
        x_tr = ds["x_log1p"][tr][:, hvg_mask]
        x_va = ds["x_log1p"][va][:, hvg_mask]
        x_te = ds["x_log1p"][te][:, hvg_mask]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(g_sub)
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=42, device=DEV) if version == "v4" else None

        for m in ("Graph-KKT-MU", "GNMF", "scPNMF", "PCA"):
            fit, inf = _run_one_method(m, x_tr, x_va, x_te, k, gr, gamma_c, beta, 42, version=version, v4_params=vp4, bundle=(bnd if m == "Graph-KKT-MU" else None))
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, None, None, ds["y_all"][tr], ds["y_all"][te], gene_names=g_sub, libs=libs, seed=42)
            if ds_name == "norman2019_unseen_combo":
                c_tr_u = _prepare_manifold_repr(fit["c_manifold_tr"] if fit.get("is_unconstrained") else fit["c_bar"], bool(fit.get("is_unconstrained", False)))
                c_te_u = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
                ev.update(evaluate_norman_perturbation_manifold(c_tr_u, ds["y_all"][tr], c_te_u, ds["y_all"][te]))
            elif ds_name == "kang2018_donor":
                tr_bin = (ds["stim"][tr] == "stim").astype(int)
                te_bin = (ds["stim"][te] == "stim").astype(int)
                if not fit.get("is_unconstrained", False):
                    from sklearn.metrics import roc_auc_score
                    aucs = [float(roc_auc_score(tr_bin, fit["c_bar"][:, j])) for j in range(fit["c_bar"].shape[1])]
                    ev["ifn_auc"] = round(float(roc_auc_score(te_bin, inf["c_bar"][:, int(np.argmax(aucs))])), 4)
            ev.update({"dataset": ds_name, "hvg_protocol": "derived_train_1500", "model": m})
            rows.append(ev)
        del ds, ad_tr, x_tr, x_va, x_te, gr, bnd
        torch.cuda.empty_cache(); gc.collect()
        print(f"  [DERIVED_HVG] finished {ds_name}", flush=True)

    df_hvg = _save_csv(rows, RES_DIR / "derived_hvg_audit.csv")
    print(df_hvg[[c for c in ("dataset", "model", "knn_pres", "geodesic_r", "oos_knn_acc", "ifn_auc", "combo_cos", "hk_contam", "ora_uniq") if c in df_hvg.columns]].to_string(index=False))


def run_repr_and_umaps(version: str = "v4") -> None:
    """Build repr_*.npz and umap_cache.npz in RES_DIR for Fig2, Fig4, FigS3, FigS6 & FigS12."""
    import umap

    gamma_c, beta = _load_best_hyperparams()
    vp4 = _load_v4_hyperparams()
    print(f"\n=== [SUITE: REPR_AND_UMAPS ({version})] Caching Plot Embeddings & UMAPs ===", flush=True)
    umap_cache: dict[str, np.ndarray] = {}

    def _fit_umap(mat: np.ndarray) -> np.ndarray:
        return umap.UMAP(n_neighbors=15, min_dist=0.30, random_state=42).fit_transform(mat).astype(np.float32)

    # 1. Synthetic for FigS3 (sim_bifurcation & sim_cycle)
    sim_dump: dict[str, np.ndarray] = {}
    for sname in ("sim_bifurcation", "sim_cycle"):
        ds = generate_manifold_sim(sname, seed=100)
        gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=100)
        bnd = build_zero_pca_2pass_graph_bundle(ds["x_tr"], k_nbr=15, n_lm=256, seed=100, device=DEV) if version == "v4" else None
        umap_cache[f"{sname}_t_te"] = ds["t_te"]
        if "theta_te" in ds:
            umap_cache[f"{sname}_theta_te"] = ds["theta_te"]
        sim_dump[f"{sname}_t_te"] = ds["t_te"]
        for m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "scPNMF"):
            fit, inf = _run_one_method(m, ds["x_tr"], ds["x_va"], ds["x_te"], ds["k_true"], gr, gamma_c, beta, 100, cnt_tr=ds["cnt_tr"], cnt_va=ds["cnt_va"], cnt_te=ds["cnt_te"], cnmf_restarts=20, version=version, v4_params=vp4, bundle=(bnd if m == "Graph-KKT-MU" else None))
            mkey = m.replace("-", "_")
            c_repr = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
            sim_dump[f"{sname}_{mkey}_c_te"] = c_repr
            umap_cache[f"{sname}_{mkey}_umap"] = _fit_umap(c_repr)
        del ds, gr, bnd
        torch.cuda.empty_cache(); gc.collect()
    np.savez_compressed(RES_DIR / "repr_sim.npz", **sim_dump)

    # 2. Pancreas & BoneMarrow for Fig2, Fig4, FigS6
    for rnm, k in (("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr, cnt_va, cnt_te = ds["counts"][tr], ds["counts"][va], ds["counts"][te]
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=42, device=DEV) if version == "v4" else None
        dump: dict[str, np.ndarray] = {"t_te": ds["dpt_pseudotime"][te], "y_te": ds["y_all"][te], "gene_names": ds["gene_names"]}
        umap_cache[f"{rnm}_t_te"] = ds["dpt_pseudotime"][te]
        for m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "GNMF"):
            fit, inf = _run_one_method(m, x_tr, x_va, x_te, k, gr, gamma_c, beta, 42, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20, version=version, v4_params=vp4, bundle=(bnd if m == "Graph-KKT-MU" else None))
            mkey = m.replace("-", "_")
            c_repr = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
            dump[f"{mkey}_c_te"] = c_repr
            umap_cache[f"{rnm}_{mkey}_umap"] = _fit_umap(c_repr)
            if m == "Graph-KKT-MU":
                dump["Graph_KKT_MU_raw_c_te"] = inf["c_bar"]
                dump["Graph_KKT_MU_h_bar"] = fit["h_bar"]
        np.savez_compressed(RES_DIR / f"repr_{rnm}.npz", **dump)
        del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te, gr, bnd
        torch.cuda.empty_cache(); gc.collect()

    # 3. Atlases (Baron2016, HCA, Kang2018) for FigS12 (Ours only)
    for rnm, k, lbl_k in (("baron2016", 14, "y_te"), ("hca", 16, "y_te"), ("kang2018", 12, "stim_te")):
        ds = load_real_dataset(rnm, load_counts=False)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        bnd = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=42, device=DEV) if version == "v4" else None
        fit, inf = _run_one_method("Graph-KKT-MU", x_tr, x_va, x_te, k, None, gamma_c, beta, 42, version=version, v4_params=vp4, bundle=bnd)
        c_repr = _prepare_manifold_repr(inf["c_bar"], False)
        lbl_arr = ds["stim"][te] if lbl_k == "stim_te" else ds["y_all"][te]
        umap_cache[f"{rnm}_{lbl_k}"] = lbl_arr
        umap_cache[f"{rnm}_Graph_KKT_MU_umap"] = _fit_umap(c_repr)
        np.savez_compressed(RES_DIR / f"repr_{rnm}.npz", Graph_KKT_MU_c_te=c_repr, **{lbl_k: lbl_arr})
        del ds, x_tr, x_va, x_te, bnd
        torch.cuda.empty_cache(); gc.collect()

    np.savez_compressed(RES_DIR / "umap_cache.npz", **umap_cache)
    print(f"  Saved {RES_DIR / 'umap_cache.npz'} with {len(umap_cache)} arrays.", flush=True)


def main() -> None:
    global RES_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["tune", "sim", "ablation", "ablation_sweeps", "traj_real", "atlas_real", "fair_kplus1", "baseline_fair_audit", "cnmf_atlas_backfill", "timing_freeze", "strict_hk_audit", "derived_hvg_audit", "repr_and_umaps", "all"], default="all")
    parser.add_argument("--version", choices=["v1", "v3", "v4"], default="v4")
    parser.add_argument("--only-ours", action="store_true", help="Reuse baseline metrics from results_v3/ and only evaluate Ours into output dir")
    parser.add_argument("--results-dir", type=str, default=None, help="Custom output directory relative to scManifold-NMF root")
    args = parser.parse_args()

    if args.results_dir:
        RES_DIR = ROOT / args.results_dir
    elif args.version == "v4":
        RES_DIR = ROOT / "results_v4"
    elif args.version == "v3":
        RES_DIR = ROOT / "results_v3"
    else:
        RES_DIR = ROOT / "results"
    RES_DIR.mkdir(parents=True, exist_ok=True)

    if args.suite in ("tune", "all"):
        run_tune(version=args.version)
    if args.suite in ("sim", "all"):
        run_sim(version=args.version, only_ours=args.only_ours)
    if args.suite in ("ablation", "all"):
        run_ablation(version=args.version, only_ours=args.only_ours, run_components=True, run_sweeps=False)
    if args.suite == "ablation_sweeps":
        run_ablation(version=args.version, only_ours=args.only_ours, run_components=False, run_sweeps=True)
    if args.suite in ("traj_real", "all"):
        run_traj_real(version=args.version, only_ours=args.only_ours)
    if args.suite in ("atlas_real", "all"):
        run_atlas_real(version=args.version, only_ours=args.only_ours, include_timing=(args.suite == "all"))
    if args.suite == "fair_kplus1":
        run_fair_kplus1(version=args.version, only_ours=args.only_ours)
    if args.suite == "baseline_fair_audit":
        run_baseline_fair_audit()
    if args.suite == "cnmf_atlas_backfill":
        run_cnmf_atlas_backfill()
    if args.suite == "timing_freeze":
        run_timing_freeze(version=args.version)
    if args.suite == "strict_hk_audit":
        run_strict_hk_audit(version=args.version)
    if args.suite == "derived_hvg_audit":
        run_derived_hvg_audit(version=args.version)
    if args.suite == "repr_and_umaps":
        run_repr_and_umaps(version=args.version)
    print("\nALL REQUESTED SUITES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
