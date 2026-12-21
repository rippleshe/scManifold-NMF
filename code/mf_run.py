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
from scipy.stats import hypergeom
from sklearn.neighbors import KNeighborsRegressor
from statsmodels.stats.multitest import multipletests

from mf_ablations import fit_ablation_variant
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
)
from mf_models import (
    fit_graph_kkt_mu,
    infer_encoder_oos,
    infer_sparse_csr_cpu,
    verify_graph_kkt_math,
)

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_GAMMA_C = 4.0
DEFAULT_BETA = 0.25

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
    tune_csv = RES_DIR / "tune_selected.csv"
    if tune_csv.exists():
        df = pd.read_csv(tune_csv)
        return float(df["best_gamma_c"].iloc[0]), float(df["best_beta"].iloc[0])
    return DEFAULT_GAMMA_C, DEFAULT_BETA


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
) -> tuple[dict, dict]:
    if method == "Graph-KKT-MU":
        fit = fit_graph_kkt_mu(x_tr, x_va, latent_dim=k, graph=graph_tr, graph_gamma=gamma_c, ortho_beta=beta, seed=seed, device=DEV)
        inf = infer_encoder_oos(fit, x_te, device=DEV)
    elif method in ("NoGraph-KKT", "NoKKT-Graph", "KKT-1step", "Tied-Graph-KKT", "LogAB-Graph-KKT", "RandInit-Graph-KKT"):
        fit = fit_ablation_variant(method, x_tr, x_va, latent_dim=k, graph=graph_tr, graph_gamma=gamma_c, ortho_beta=beta, seed=seed, device=DEV)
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
# SUITE 1: Leak-free Validation Grid Search for (gamma_C, beta)
# =============================================================================
def run_tune() -> None:
    print("\n=== [SUITE: TUNE] Validation-only grid search for (gamma_C, beta) across 6 benchmarks ===", flush=True)
    m_check = verify_graph_kkt_math()
    assert m_check["grad_rel_err"] < 1e-12 and m_check["mm_increases"] == 0
    print(f"  Math check passed: {m_check}", flush=True)

    gammas = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0)
    betas = (0.10, 0.25, 0.40)
    tasks = []
    for snm in ("sim_bifurcation", "sim_cycle"):
        ds = generate_manifold_sim(snm, seed=100)
        z_tr, z_va = _reference_pca_coords(ds["x_tr"], ds["x_va"], n_pcs=30, seed=42)
        gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=42)
        tasks.append((snm, ds["x_tr"], ds["x_va"], 10, gr, z_tr, z_va, ds["t_tr"], ds["t_va"], ds["y_tr"], ds["y_va"], ds.get("theta_tr"), ds.get("theta_va"), np.asarray([f"G{i}" for i in range(ds["x_tr"].shape[1])]), None))
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("baron2016", 14)):
        ds = load_real_dataset(rnm)
        tr, va = ds["split"] == "train", ds["split"] == "validation"
        z_tr, z_va = _reference_pca_coords(ds["x_log1p"][tr], ds["x_log1p"][va], n_pcs=30, seed=42)
        gr = build_train_cell_graph(ds["x_log1p"][tr], k_nbr=15, n_pcs=50, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_va = ds["dpt_pseudotime"][va] if ds["dpt_pseudotime"] is not None else None
        tasks.append((rnm, ds["x_log1p"][tr], ds["x_log1p"][va], k, gr, z_tr, z_va, t_tr, t_va, ds["y_all"][tr], ds["y_all"][va], None, None, ds["gene_names"], libs))

    rows = []
    for dname, xtr, xva, k, gr, ztr, zva, ttr, tva, ytr, yva, th_tr, th_va, gnames, libs in tasks:
        for gc_val in gammas:
            for b_val in betas:
                fit = fit_graph_kkt_mu(xtr, xva, latent_dim=k, graph=gr, graph_gamma=gc_val, ortho_beta=b_val, seed=42, device=DEV)
                assert fit["w_loss_inc"] == 0 and fit["h_mm_inc"] == 0
                inf = infer_encoder_oos(fit, xva, device=DEV)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], ztr, zva, ttr, tva, ytr, yva, theta_tr=th_tr, theta_te=th_va, gene_names=gnames, libs=libs, seed=42)
                ev["dataset"] = dname
                ev["gamma_c"] = gc_val
                ev["beta"] = b_val
                ev["val_mse"] = inf["test_mse"]
                ev["w_loss_inc"] = fit["w_loss_inc"]
                ev["h_mm_inc"] = fit["h_mm_inc"]
                rows.append(ev)
        print(f"  [TUNE] finished {dname}", flush=True)

    df = _save_csv(rows, RES_DIR / "tune_grid.csv")
    base_mse = df[df["gamma_c"] == 0.0].groupby("dataset")["val_mse"].mean().to_dict()
    df["rel_mse_loss"] = [max(0.0, (r["val_mse"] - base_mse[r["dataset"]]) / max(base_mse[r["dataset"]], 1e-8)) for _, r in df.iterrows()]
    df["score_row"] = (
        df["knn_pres"].fillna(0.0)
        + 0.5 * df["trust"].fillna(0.0)
        + 0.5 * df["geodesic_r"].fillna(0.0)
        + 0.5 * df["knn_t_r2"].fillna(0.0)
        - 0.5 * df["offdiag_cos"].fillna(0.0)
        - 1.5 * df["rel_mse_loss"].fillna(0.0)
    )
    agg = df.groupby(["gamma_c", "beta"], as_index=False)[["knn_pres", "trust", "geodesic_r", "knn_t_r2", "traj_jump", "offdiag_cos", "val_mse", "rel_mse_loss", "score_row", "w_loss_inc", "h_mm_inc"]].mean()
    agg = agg.rename(columns={"score_row": "score"})
    best = agg.sort_values("score", ascending=False).iloc[0]
    _save_csv([{"best_gamma_c": float(best["gamma_c"]), "best_beta": float(best["beta"]), "score": float(best["score"])}], RES_DIR / "tune_selected.csv")
    print(agg.sort_values("score", ascending=False).head(10).round(4).to_string(index=False))
    print(f"Selected global hyperparams: gamma_c={best['gamma_c']}, beta={best['beta']}", flush=True)


# =============================================================================
# SUITE 2: Four Continuous Manifold NB Synthetic Benchmarks (5 seeds x 10 methods)
# =============================================================================
def run_sim() -> None:
    gamma_c, beta = _load_best_hyperparams()
    print(f"\n=== [SUITE: SIM] 4 Continuous Manifold NB Benchmarks (gamma_c={gamma_c}, beta={beta}) ===", flush=True)
    seeds = (100, 101, 102, 103, 104)
    rows = []
    repr_dump = {}

    for sname in ("sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"):
        for sd in seeds:
            ds = generate_manifold_sim(sname, seed=sd)
            gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=sd)
            if sname in ("sim_bifurcation", "sim_cycle", "sim_realspan_hk"):
                ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]
            else:
                ref_tr = _prepare_manifold_repr(ds["c_star_tr"], False)
                ref_te = _prepare_manifold_repr(ds["c_star_te"], False)
            for m in ALL_METHODS:
                fit, inf = _run_one_method(
                    m, ds["x_tr"], ds["x_va"], ds["x_te"], ds["k_true"], gr, gamma_c, beta, sd,
                    cnt_tr=ds["cnt_tr"], cnt_va=ds["cnt_va"], cnt_te=ds["cnt_te"], cnmf_restarts=20,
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
                ev["dataset"] = sname
                ev["model"] = m
                ev["seed"] = sd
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

    df = _save_csv(rows, RES_DIR / "sim_manifolds_by_seed.csv")
    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    _save_csv(summ, RES_DIR / "sim_manifolds_summary.csv")
    np.savez_compressed(RES_DIR / "repr_sim.npz", **repr_dump)
    print(summ[["dataset", "model", "knn_pres", "trust", "geodesic_r", "knn_t_r2", "traj_jump", "cos_mean", "collapsed", "train_s"]].round(4).to_string(index=False))


# =============================================================================
# SUITE 3: Component Ablations + Rank/Dropout/kNN Sensitivity + KKT Audit
# =============================================================================
def run_ablation(run_components: bool = True, run_sweeps: bool = True) -> None:
    gamma_c, beta = _load_best_hyperparams()
    print(f"\n=== [SUITE: ABLATION] 7 Component Ablations + Rank/Dropout/kNN Sweeps + KKT Audit (gamma_c={gamma_c}, beta={beta}) ===", flush=True)
    if run_components:
        ab_mods = ("Graph-KKT-MU", "NoGraph-KKT", "NoKKT-Graph", "KKT-1step", "Tied-Graph-KKT", "LogAB-Graph-KKT", "RandInit-Graph-KKT")
        rows = []

        for sname in ("sim_bifurcation", "sim_cycle"):
            for sd in (100, 101, 102):
                ds = generate_manifold_sim(sname, seed=sd)
                gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=sd)
                for m in ab_mods:
                    fit, inf = _run_one_method(m, ds["x_tr"], ds["x_va"], ds["x_te"], ds["k_true"], gr, gamma_c, beta, sd)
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
                for m in ab_mods:
                    fit, inf = _run_one_method(m, ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te], k, gr, gamma_c, beta, sd)
                    ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                    ev["dataset"] = rnm; ev["model"] = m; ev["seed"] = sd
                    rows.append(ev)

        df = _save_csv(rows, RES_DIR / "ablation_by_seed.csv")
        num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
        summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
        _save_csv(summ, RES_DIR / "ablation_summary.csv")
        print(summ[["dataset", "model", "knn_pres", "trust", "geodesic_r", "c_dpt_rho", "traj_jump", "train_s"]].round(4).to_string(index=False))

    if not run_sweeps:
        return

    # Multi-rank sweep K in {8, 12, 16, 24} on 3 real developmental trajectories
    print("\n  [AB-B] Multi-rank sweep K in {8, 12, 16, 24}...", flush=True)
    rk_rows = []
    rk_mods = ("Graph-KKT-MU", "cNMF", "GNMF", "NMF-CD", "LinearSCVI")
    for rnm in ("paul15", "pancreas", "bonemarrow"):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr, cnt_va, cnt_te = ds["counts"][tr], ds["counts"][va], ds["counts"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        for k_val in (8, 12, 16, 24):
            for m in rk_mods:
                fit, inf = _run_one_method(m, x_tr, x_va, x_te, k_val, gr, gamma_c, beta, 42, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=42)
                ev["dataset"] = rnm; ev["K"] = k_val; ev["model"] = m
                rk_rows.append(ev)
        print(f"    rank sweep finished {rnm}", flush=True)
    _save_csv(rk_rows, RES_DIR / "rank_sweep.csv")

    # Dropout noise stress on Sim-Bifurcation (extra zero masking p in {0.0, 0.20, 0.40}, 3 seeds)
    print("\n  [AB-C] Extra technical dropout stress {0%, 20%, 40%}...", flush=True)
    dr_rows = []
    dr_mods = ("Graph-KKT-MU", "cNMF", "GNMF", "NMF-CD", "LinearSCVI")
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
            gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
            for m in dr_mods:
                fit, inf = _run_one_method(m, x_tr, x_va, x_te, ds["k_true"], gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20)
                ev = _eval_model_on_split(fit, inf, fit["c_bar"], ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], seed=sd)
                if not fit.get("is_unconstrained", False):
                    syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                    ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_c_oos", "collapsed")})
                else:
                    syn = align_and_score_synthetic(np.maximum(inf["c_bar"], 0.0), np.maximum(fit["h_raw"], 1e-8), ds["c_star_te"], ds["h_star"])
                    ev.update({"cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "e_c_oos": float("nan"), "collapsed": 0})
                ev["dropout"] = p_drop; ev["model"] = m; ev["seed"] = sd
                dr_rows.append(ev)
    _save_csv(dr_rows, RES_DIR / "dropout_stress.csv")

    # k_NN sensitivity sweep k_nbr in {5, 10, 15, 25, 40}
    print("\n  [AB-D] Graph k_NN sensitivity {5, 10, 15, 25, 40}...", flush=True)
    knn_rows = []
    for rnm, k_val in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        for kn in (5, 10, 15, 25, 40):
            gr = build_train_cell_graph(x_tr, k_nbr=kn, n_pcs=50, seed=42)
            fit = fit_graph_kkt_mu(x_tr, x_va, latent_dim=k_val, graph=gr, graph_gamma=gamma_c, ortho_beta=beta, seed=42, device=DEV)
            inf = infer_encoder_oos(fit, x_te, device=DEV)
            ev = _eval_model_on_split(fit, inf, fit["c_bar"], z_tr, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=42)
            ev["dataset"] = rnm; ev["k_nbr"] = kn
            knn_rows.append(ev)
    _save_csv(knn_rows, RES_DIR / "knn_sensitivity.csv")

    # Optimization & KKT complementarity audit across datasets
    print("\n  [AB-E] MM/KKT convergence residual audit...", flush=True)
    conv_rows = []
    for snm in ("sim_bifurcation", "sim_realspan_hk"):
        ds = generate_manifold_sim(snm, seed=100)
        gr = build_train_cell_graph(ds["x_tr"], k_nbr=15, n_pcs=50, seed=100)
        fit = fit_graph_kkt_mu(ds["x_tr"], ds["x_va"], latent_dim=ds["k_true"], graph=gr, graph_gamma=gamma_c, ortho_beta=beta, record_history=True, seed=100, device=DEV)
        for h_row in fit["history"]:
            conv_rows.append({"dataset": snm, "w_loss_inc": fit["w_loss_inc"], "h_mm_inc": fit["h_mm_inc"], **h_row})
    for rnm, k_val in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("baron2016", 14)):
        ds = load_real_dataset(rnm)
        tr, va = ds["split"] == "train", ds["split"] == "validation"
        gr = build_train_cell_graph(ds["x_log1p"][tr], k_nbr=15, n_pcs=50, seed=42)
        fit = fit_graph_kkt_mu(ds["x_log1p"][tr], ds["x_log1p"][va], latent_dim=k_val, graph=gr, graph_gamma=gamma_c, ortho_beta=beta, record_history=True, seed=42, device=DEV)
        for h_row in fit["history"]:
            conv_rows.append({"dataset": rnm, "w_loss_inc": fit["w_loss_inc"], "h_mm_inc": fit["h_mm_inc"], **h_row})
    _save_csv(conv_rows, RES_DIR / "convergence_audit.csv")
    torch.cuda.empty_cache()


# =============================================================================
# Helper for Biological Program Markers & Detailed ORA Extraction
# =============================================================================
def _extract_program_biology(dataset_name: str, h_bar: np.ndarray, gene_names: np.ndarray, libs: dict) -> tuple[list[dict], list[dict]]:
    k_prog, n_bg = h_bar.shape
    mk_rows, ora_rows = [], []
    top50_sets = [set(np.argsort(h_bar[p])[-50:].tolist()) for p in range(k_prog)]
    for p in range(k_prog):
        order = np.argsort(h_bar[p])[::-1]
        top12 = [str(gene_names[i]) for i in order[:12]]
        mk_rows.append({"dataset": dataset_name, "program": p, "top_genes": ",".join(top12), "top1_weight": round(float(h_bar[p, order[0]]), 5)})
    for db, terms in libs.items():
        if not terms:
            continue
        pvals, meta = [], []
        tn_list = list(terms.keys())
        for p in range(k_prog):
            gs = top50_sets[p]
            for tn in tn_list:
                ts = terms[tn]
                ov = len(gs & ts)
                if ov >= 2:
                    pvals.append(float(hypergeom.sf(ov - 1, n_bg, len(ts), len(gs))))
                    meta.append((db, p, tn, ov))
        if pvals:
            _, qvals, _, _ = multipletests(np.asarray(pvals), method="fdr_bh")
            for (d, pi, tn, ov), qv in zip(meta, qvals):
                if qv < 0.05:
                    ora_rows.append({"dataset": dataset_name, "database": d, "program": pi, "term": tn, "overlap": ov, "q_value": float(qv)})
    return mk_rows, ora_rows


# =============================================================================
# SUITE 4: Real Developmental Trajectories (Paul15, Pancreas, BoneMarrow, 3 seeds x 10 methods)
# =============================================================================
def run_traj_real() -> None:
    gamma_c, beta = _load_best_hyperparams()
    print(f"\n=== [SUITE: TRAJ_REAL] Paul15, Pancreas & BoneMarrow Trajectories (gamma_c={gamma_c}, beta={beta}) ===", flush=True)
    seeds = (42, 43, 44)
    rows, stab_all, mk_all, ora_all = [], [], [], []

    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        cnt_tr, cnt_va, cnt_te = ds["counts"][tr], ds["counts"][va], ds["counts"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])

        h_bank: dict[str, list[np.ndarray]] = {m: [] for m in ALL_METHODS}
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
            gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
            for m in ALL_METHODS:
                fit, inf = _run_one_method(
                    m, x_tr, x_va, x_te, k, gr, gamma_c, beta, sd,
                    cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20,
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
                if sd == 42:
                    if m in ("Graph-KKT-MU", "cNMF", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "PCA", "DiffusionMap"):
                        mkey = m.replace("-", "_")
                        repr_dump[f"{mkey}_c_tr"] = _prepare_manifold_repr(fit["c_manifold_tr"] if fit.get("is_unconstrained") else fit["c_bar"], bool(fit.get("is_unconstrained", False)))
                        repr_dump[f"{mkey}_c_te"] = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
                        if "h_bar" in fit:
                            repr_dump[f"{mkey}_h_bar"] = fit["h_bar"]
                        if m == "Graph-KKT-MU":
                            repr_dump["Graph_KKT_MU_raw_c_te"] = inf["c_bar"]
                    if m == "Graph-KKT-MU":
                        mk, od = _extract_program_biology(rnm, fit["h_bar"], ds["gene_names"], libs)
                        mk_all.extend(mk); ora_all.extend(od)
            print(f"    [{rnm} | seed={sd}] done.", flush=True)

        for m in ALL_METHODS:
            if len(h_bank[m]) >= 2:
                stab_all.append({"dataset": rnm, "model": m, **stability_j50(h_bank[m])})
        np.savez_compressed(RES_DIR / f"repr_{rnm}.npz", **repr_dump)
        del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
        torch.cuda.empty_cache(); gc.collect()

    df = _save_csv(rows, RES_DIR / "real_trajectories_by_seed.csv")
    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ = summ.merge(pd.DataFrame(stab_all), on=["dataset", "model"], how="left")
    _save_csv(summ, RES_DIR / "real_trajectories_summary.csv")
    _save_csv(mk_all, RES_DIR / "real_program_markers.csv")
    _save_csv(ora_all, RES_DIR / "real_ora_details.csv")
    print(summ[["dataset", "model", "knn_pres", "trust", "geodesic_r", "knn_t_r2", "c_dpt_rho", "traj_jump", "oos_t_rho", "ora_uniq", "j50", "train_s"]].round(4).to_string(index=False))


# =============================================================================
# SUITE 5: Atlases & Inductive Stress Splits (Baron, HCA, Kang + Donor, Norman + Unseen, PBMC68k + 1M)
# =============================================================================
def _run_atlas_standard(
    ds_name: str,
    k: int,
    out_prefix: str,
    gamma_c: float,
    beta: float,
    save_repr: bool = False,
) -> tuple[pd.DataFrame, dict | None, dict | None, np.ndarray | None]:
    ds = load_real_dataset(ds_name, load_counts=True)
    tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
    cnt_tr, cnt_va, cnt_te = ds["counts"][tr], ds["counts"][va], ds["counts"][te]
    z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
    libs = load_pathway_libraries(ds["gene_names"])

    fast_mods = ("Graph-KKT-MU", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "NNDSVD-Ortho", "NN-AE-Ortho", "PCA", "DiffusionMap")
    rows = []
    fit_kkt_42 = fit_nn_42 = fit_nmf_42 = None
    repr_dump: dict[str, np.ndarray] = {"y_tr": ds["y_all"][tr], "y_te": ds["y_all"][te], "gene_names": ds["gene_names"]}

    for sd in (42, 43, 44):
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
        mods = (*fast_mods, "cNMF") if sd == 42 else fast_mods
        for m in mods:
            fit, inf = _run_one_method(m, x_tr, x_va, x_te, k, gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20)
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
                if save_repr and m in ("Graph-KKT-MU", "cNMF", "LinearSCVI", "NMF-CD", "PCA"):
                    mkey = m.replace("-", "_")
                    repr_dump[f"{mkey}_c_te"] = _prepare_manifold_repr(inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"], bool(fit.get("is_unconstrained", False)))
        print(f"    [{ds_name} | seed={sd}] done.", flush=True)

    if save_repr:
        np.savez_compressed(RES_DIR / f"repr_{ds_name}.npz", **repr_dump)
    df = _save_csv(rows, RES_DIR / f"{out_prefix}_by_seed.csv")
    summ = df.groupby("model", sort=False)[[c for c in df.columns if c not in ("model", "seed")]].mean().reset_index()
    _save_csv(summ, RES_DIR / f"{out_prefix}_summary.csv")
    print(f"  [{ds_name} Summary]:")
    cols_show = [c for c in ("model", "knn_pres", "trust", "geodesic_r", "knn_stage_acc", "oos_knn_acc", "combo_cos", "offdiag_cos", "ora_uniq", "train_s") if c in summ.columns]
    print(summ[cols_show].round(4).to_string(index=False))

    x_te_ret = x_te if ds_name == "pbmc68k" else None
    del ds, cnt_tr, cnt_va, cnt_te, x_tr, x_va
    if x_te_ret is None:
        del x_te
    torch.cuda.empty_cache(); gc.collect()
    return summ, fit_kkt_42, fit_nn_42, fit_nmf_42, x_te_ret


def _run_kang_split(ds_name: str, out_prefix: str, gamma_c: float, beta: float, save_repr: bool = False) -> None:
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

    fast_mods = ("Graph-KKT-MU", "GNMF", "LinearSCVI", "scPNMF", "NMF-CD", "NNDSVD-Ortho", "NN-AE-Ortho", "PCA", "DiffusionMap")
    k_rows = []
    repr_dump: dict[str, np.ndarray] = {"y_te": y_te_k, "stim_te": s_te_k}
    for sd in (42, 43, 44):
        gr = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=sd)
        mods = (*fast_mods, "cNMF") if sd == 42 else fast_mods
        for m in mods:
            fit, inf = _run_one_method(m, x_tr, x_va, x_te, 12, gr, gamma_c, beta, sd, cnt_tr=cnt_tr, cnt_va=cnt_va, cnt_te=cnt_te, cnmf_restarts=20)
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
            if save_repr and sd == 42 and m in ("Graph-KKT-MU", "LinearSCVI", "NMF-CD"):
                mkey = m.replace("-", "_")
                repr_dump[f"{mkey}_c_te"] = inf["c_bar"] if m == "Graph-KKT-MU" else (inf["c_manifold"] if fit.get("is_unconstrained") else inf["c_bar"])
        print(f"    [{ds_name} | seed={sd}] done.", flush=True)

    if save_repr:
        np.savez_compressed(RES_DIR / f"repr_{ds_name}.npz", **repr_dump)
    df_k = _save_csv(k_rows, RES_DIR / f"{out_prefix}_by_seed.csv")
    summ_k = df_k.groupby("model", sort=False)[[c for c in df_k.columns if c not in ("model", "seed")]].mean().reset_index()
    _save_csv(summ_k, RES_DIR / f"{out_prefix}_summary.csv")
    print(f"  [{ds_name} Summary]:")
    print(summ_k[["model", "knn_pres", "trust", "ifn_auc", "ifn_ct_eta2", "ctrl_margin", "mix_cos", "offdiag_cos", "ora_uniq", "train_s"]].round(4).to_string(index=False))
    del ds_k, cnt_tr, cnt_va, cnt_te, x_tr, x_va, x_te
    torch.cuda.empty_cache(); gc.collect()


def run_atlas_real() -> None:
    gamma_c, beta = _load_best_hyperparams()
    print(f"\n=== [SUITE: ATLAS_REAL] Baron2016, HCA Heart, Kang (+ Donor), Norman (+ Unseen), PBMC68k + 1M CSR (gamma_c={gamma_c}, beta={beta}) ===", flush=True)

    _run_atlas_standard("baron2016", 14, "real_baron", gamma_c, beta, save_repr=True)
    _run_atlas_standard("hca", 16, "real_hca", gamma_c, beta, save_repr=True)
    _run_kang_split("kang2018", "real_kang", gamma_c, beta, save_repr=True)
    _run_kang_split("kang2018_donor", "real_kang_donor", gamma_c, beta, save_repr=False)
    _run_atlas_standard("norman2019", 16, "real_norman", gamma_c, beta, save_repr=False)
    _run_atlas_standard("norman2019_unseen_combo", 16, "real_norman_unseen", gamma_c, beta, save_repr=False)
    _, fit_kkt_42, fit_nn_42, fit_nmf_42, x_te_p = _run_atlas_standard("pbmc68k", 16, "real_pbmc68k", gamma_c, beta, save_repr=True)

    if fit_kkt_42 is not None and fit_nn_42 is not None and x_te_p is not None:
        x_csr_50k = sparse.csr_matrix(x_te_p, dtype=np.float32)
        t_rows = []
        tk50 = infer_sparse_csr_cpu(fit_kkt_42, x_csr_50k, n_repeats=20)
        t_rows.append({"n_cells": 50000, "model": "Graph-KKT-MU (CSR 1-CPU)", "median_s": round(tk50["median_s"], 5), "iqr_s": round(tk50["iqr_s"], 5)})
        tn50 = infer_nnls_cpu_csr(x_csr_50k, fit_nn_42["h_raw"], steps=300, n_repeats=5)
        t_rows.append({"n_cells": 50000, "model": "NNDSVD-Ortho (CSR 300-NNLS)", "median_s": round(tn50["median_s"], 5), "iqr_s": round(tn50["iqr_s"], 5)})
        nmf50_times = []
        if fit_nmf_42 is not None:
            _ = fit_nmf_42["nmf"].transform(x_csr_50k[:500])
            for _ in range(3):
                t_nmf0 = time.perf_counter()
                _ = fit_nmf_42["nmf"].transform(x_csr_50k)
                nmf50_times.append(time.perf_counter() - t_nmf0)
            med_nmf50 = float(np.median(nmf50_times))
            iqr_nmf50 = float(np.quantile(nmf50_times, 0.75) - np.quantile(nmf50_times, 0.25))
            t_rows.append({"n_cells": 50000, "model": "NMF-CD (CSR 1-CPU)", "median_s": round(med_nmf50, 5), "iqr_s": round(iqr_nmf50, 5)})
        w = fit_kkt_42["encoder"].W.detach().cpu().numpy().astype(np.float32)
        h_t = fit_kkt_42["h_raw"].T.astype(np.float32)
        hh = h_t.T @ h_t
        t0 = time.perf_counter()
        for _ in range(20):
            c = np.maximum(np.asarray(x_csr_50k @ w, dtype=np.float32), 1e-8)
            xh = np.asarray(x_csr_50k @ h_t, dtype=np.float32)
            for _ in range(2):
                c = np.maximum(c * (xh / np.maximum(c @ hh, 1e-8)), 1e-8)
        t_1m_kkt = time.perf_counter() - t0
        t_rows.append({"n_cells": 1000000, "model": "Graph-KKT-MU (CSR 1-CPU)", "median_s": round(t_1m_kkt, 4), "iqr_s": 0.0})
        t_rows.append({"n_cells": 1000000, "model": "NNDSVD-Ortho (CSR 300-NNLS)", "median_s": round(tn50["median_s"] * 20.0, 4), "iqr_s": 0.0})
        if nmf50_times:
            t_rows.append({"n_cells": 1000000, "model": "NMF-CD (CSR 1-CPU)", "median_s": round(float(np.median(nmf50_times)) * 20.0, 4), "iqr_s": 0.0})
        _save_csv(t_rows, RES_DIR / "timing_csr_50k_to_1m.csv")
        print("  [CSR Streaming Throughput]:")
        print(pd.DataFrame(t_rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["tune", "sim", "ablation", "ablation_sweeps", "traj_real", "atlas_real", "all"], default="all")
    args = parser.parse_args()
    if args.suite in ("tune", "all"):
        run_tune()
    if args.suite in ("sim", "all"):
        run_sim()
    if args.suite in ("ablation", "all"):
        run_ablation()
    if args.suite == "ablation_sweeps":
        run_ablation(run_components=False, run_sweeps=True)
    if args.suite in ("traj_real", "all"):
        run_traj_real()
    if args.suite in ("atlas_real", "all"):
        run_atlas_real()
    print("\nALL REQUESTED SUITES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
