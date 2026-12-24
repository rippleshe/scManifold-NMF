"""Unified, leak-free 3-seed benchmark suite for scManifold-NMF (ISMB/ECCB 2027).

Compares scManifold-NMF against 5 non-negative baselines (cNMF, scHPF, scPNMF, GNMF, NMF-CD)
and 1 unconstrained linear reference (PCA) under identical train/test splits, seeds, and metrics.
Zero validation/test leakage; zero stale CSV merging; zero plotting.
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
    fit_pca_baseline,
    fit_schpf_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_nmf_cd_oos,
    infer_pca_oos,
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
    load_pathway_libraries,
    prepare_manifold_repr,
    reference_pca_coords,
    run_traceable_ora,
    stability_j50,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIM_SEEDS = (100, 101, 102)
REAL_SEEDS = (42, 43, 44)
MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
MODELS = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "PCA")


def _fit_and_infer(
    model_name: str,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    cnt_tr: np.ndarray,
    cnt_te: np.ndarray,
    k: int,
    seed: int,
    bundle=None,
) -> tuple[dict, dict, bool]:
    """Fit model strictly on train split and project test split out-of-sample."""
    if model_name == "scManifold-NMF":
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bundle, seed=seed, device=DEV, **MAIN_PARAMS)
        inf = infer_oos(fit, x_te, device=DEV)
        return fit, inf, False
    if model_name == "cNMF":
        fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device=DEV)
        inf = infer_cnmf_oos(fit, cnt_te, steps=500)
        return fit, inf, False
    if model_name == "scHPF":
        fit = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_schpf_oos(fit, cnt_te, seed=seed)
        return fit, inf, False
    if model_name == "scPNMF":
        fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_scpnmf_oos(fit, x_te)
        return fit, inf, False
    if model_name == "GNMF":
        fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=seed, device=DEV)
        inf = infer_gnmf_oos(fit, x_te, steps=300)
        return fit, inf, False
    if model_name == "NMF-CD":
        fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_nmf_cd_oos(fit, x_te)
        return fit, inf, False
    if model_name == "PCA":
        fit = fit_pca_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_pca_oos(fit, x_te)
        return fit, inf, True
    raise ValueError(f"Unknown model: {model_name}")


def _eval_split(
    fit_res: dict,
    inf_res: dict,
    is_unconstrained: bool,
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
    c_tr_raw = fit_res["c_manifold_tr"] if is_unconstrained else fit_res["c_bar"]
    c_te_raw = inf_res["c_manifold"] if is_unconstrained else inf_res["c_bar"]
    c_tr_repr = prepare_manifold_repr(c_tr_raw, is_unconstrained=is_unconstrained)
    c_te_repr = prepare_manifold_repr(c_te_raw, is_unconstrained=is_unconstrained)

    g_te = evaluate_manifold_geometry(c_te_repr, ref_te, t_ref=t_te, labels_ref=y_te, theta_ref=theta_te, seed=seed)
    oos = evaluate_oos_manifold_transfer(
        c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te, theta_tr=theta_tr, theta_te=theta_te
    )
    infer_s = inf_res.get("infer_seconds", inf_res.get("elapsed_seconds", float("nan")))
    out = {**g_te, **oos, "train_s": fit_res["elapsed_seconds"], "infer_s": infer_s}
    if gene_names is not None and "h_bar" in fit_res:
        out.update(h_intrinsic_summary(fit_res["h_bar"], gene_names))
        out.update(strict_hk_audit(fit_res["h_bar"], gene_names, b_basal=fit_res.get("b_basal")))
    if libs is not None and gene_names is not None and "h_bar" in fit_res:
        out.update(run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05))
    return out


def run_synthetic_suite() -> pd.DataFrame:
    print("\n=== [1/2] 4 NB Synthetic Continuous-Manifold Benchmarks (3 seeds: 100, 101, 102) ===", flush=True)
    rows = []
    for sname in SYNTHETIC_DATASETS:
        for sd in SIM_SEEDS:
            ds = generate_manifold_sim(sname, seed=sd)
            if sname == "trajectory_corr":
                ref_tr = prepare_manifold_repr(ds["c_star_tr"], False)
                ref_te = prepare_manifold_repr(ds["c_star_te"], False)
            else:
                ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]

            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            for mname in MODELS:
                fit, inf, is_unc = _fit_and_infer(
                    mname, ds["x_tr"], ds["x_te"], ds["cnt_tr"], ds["cnt_te"],
                    k=ds["k_true"], seed=sd, bundle=bnd,
                )
                ev = _eval_split(
                    fit, inf, is_unc, ref_tr, ref_te,
                    ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"],
                    theta_tr=ds.get("theta_tr"), theta_te=ds.get("theta_te"), seed=sd,
                )
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_h", "e_c_oos", "collapsed", "dead_factors")})
                if sname == "trajectory_corr":
                    c_al = syn["c_aligned"]
                    rho_true = float(np.corrcoef(ds["c_star_te"][:, 6], ds["c_star_te"][:, 7])[0, 1])
                    rho_est = float(np.corrcoef(c_al[:, 6], c_al[:, 7])[0, 1]) if c_al[:, 6].std() > 1e-9 and c_al[:, 7].std() > 1e-9 else 0.0
                    ev["rho_abs_err"] = round(abs(rho_true - rho_est), 4)
                ev["dataset"] = sname
                ev["model"] = mname
                ev["seed"] = sd
                rows.append(ev)
        print(f"  [SIM] {sname} (3 seeds x 7 methods) done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sim_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ.to_csv(OUT_DIR / "sim_summary.csv", index=False, encoding="utf-8-sig")
    print(summ[["dataset", "model", "knn_pres", "geodesic_r", "knn_t_r2", "cos_mean", "cos_min", "collapsed", "train_s"]].round(4).to_string(index=False))
    return summ


def run_real_suite() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [2/2] 5 Core Real Benchmarks (3 seeds: 42, 43, 44) ===", flush=True)
    rows = []
    kang_rows = []
    stab_records: dict[tuple[str, str], dict] = {}

    for rnm, k in REAL_DATASET_SPECS:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        if "counts" in ds and ds["counts"] is not None:
            cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
        else:
            cnt_tr, cnt_te = np.expm1(x_tr), np.expm1(x_te)

        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        # Build zero-PCA training manifold graph once (deterministic on X_train)
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        h_runs_by_model: dict[str, list[np.ndarray]] = {m: [] for m in MODELS}

        for sd in REAL_SEEDS:
            for mname in MODELS:
                fit, inf, is_unc = _fit_and_infer(
                    mname, x_tr, x_te, cnt_tr, cnt_te, k=k, seed=sd, bundle=bnd,
                )
                h_runs_by_model[mname].append(fit["h_bar"].copy())
                ev = _eval_split(
                    fit, inf, is_unc, z_tr, z_te, t_tr, t_te, y_tr, y_te,
                    gene_names=ds["gene_names"], libs=libs, seed=sd,
                )
                ev["dataset"] = rnm
                ev["model"] = mname
                ev["seed"] = sd
                if rnm == "kang2018_donor" and ds["stim"] is not None and not is_unc:
                    kd = evaluate_kang_ifn_decoupling(
                        fit["c_bar"], ds["stim"][tr], inf["c_bar"], y_te, ds["stim"][te],
                    )
                    ev["ifn_auc"] = kd["ifn_auc"]
                    ev["ifn_ct_eta2"] = kd["ifn_ct_eta2"]
                    kang_rows.append(ev.copy())
                rows.append(ev)

        for mname in MODELS:
            stab_records[(rnm, mname)] = stability_j50(h_runs_by_model[mname])

        print(f"  [REAL] {rnm} (K={k}, n_tr={x_tr.shape[0]}, n_te={x_te.shape[0]}) done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "real_by_seed.csv", index=False, encoding="utf-8-sig")

    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ["j50"] = [stab_records[(r.dataset, r.model)]["j50"] for r in summ.itertuples(index=False)]
    summ["cos_stab"] = [stab_records[(r.dataset, r.model)]["cos_stab"] for r in summ.itertuples(index=False)]
    summ.to_csv(OUT_DIR / "real_summary.csv", index=False, encoding="utf-8-sig")

    df_kang = pd.DataFrame(kang_rows)
    k_num = [c for c in df_kang.columns if c not in ("dataset", "model", "seed")]
    k_summ = df_kang.groupby(["dataset", "model"], sort=False)[k_num].mean().reset_index()
    k_summ.to_csv(OUT_DIR / "kang_donor_summary.csv", index=False, encoding="utf-8-sig")

    show = ["dataset", "model", "knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "j50", "train_s"]
    print("\n--- Real Summary (5 Core Datasets x 7 Methods) ---")
    print(summ[show].round(4).to_string(index=False))
    print("\n--- Kang2018 Cross-Donor IFN-beta Decoupling ---")
    print(k_summ[["dataset", "model", "ifn_auc", "ifn_ct_eta2", "knn_pres", "geodesic_r", "offdiag_cos", "hk_contam_ge4"]].round(4).to_string(index=False))
    return summ, k_summ


if __name__ == "__main__":
    if "--skip-sim" not in sys.argv:
        run_synthetic_suite()
    if "--skip-real" not in sys.argv:
        run_real_suite()
    print("\n[DONE] Unified benchmarks saved to results/", flush=True)
