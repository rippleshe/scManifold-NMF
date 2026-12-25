"""Stage 2 Mechanism Audits (E1–E5): First-Principles Module Disentanglement & Failure Boundaries.

Strictly zero plotting; runs sequentially on a single 6 GB VRAM GPU.

Experiments:
  E1a: Fixed-decoder projection control (Linear T=0 vs Prox-KKT T=4 vs Prox-NNLS T=100
       vs Unanchored T=4 vs Ordinary NNLS T=200 on the exact same trained (H, b)).
  E1b & E2: 10-seed end-to-end mechanistic matrix (Full MU b, Closed-Form b*, Linear T=0,
       Unanchored gamma=0 T=4, Deep T=16, w/o Manifold, w/o Ortho, w/o Basal) across
       paul15, pancreas, bonemarrow, sim_realspan_hk + 5-seed Kang2018 E2 detail.
  E3:  Varying constitutive background fraction alpha in {0.00, 0.05, 0.10, 0.22, 0.35, 0.50}
       (5 seeds) comparing Full, Closed-Form b*, w/o Basal, GNMF, NMF-CD, cNMF.
  E4:  Cell-to-cell heterogeneous contamination stress test (5 seeds, mean rho=0.22):
       Beta CV in {0.0, 0.25, 0.50, 0.75, 1.0} + lineage-skewed 3x and 10x contamination.
  E5:  Low spatial dispersion real biological program stress test:
       (E5a) Synthetic broad foreground program across dispersion floors & lambda_b;
       (E5b) Real-data audit of top genes absorbed into b & foreground variance retention;
       (E5c) Real-data Kang2018 Ctrl+Stim vs Stim-Only boundary test on pan-lineage IFN genes.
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from scmanifold_nmf import (
    EPS_PARAM,
    ProxKKTEncoder,
    build_manifold_graph,
    fit_scmanifold_nmf,
    infer_oos,
    l1_normalize_ch,
)
from benchmarks.baselines import (
    fit_cnmf_baseline,
    fit_gnmf_baseline,
    fit_nmf_cd_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_nmf_cd_oos,
)
from benchmarks.data import _norm_log1p, _sample_nb_counts, _stratified_split, generate_manifold_sim, load_real_dataset
from benchmarks.metrics import (
    align_and_score_synthetic,
    cosine_matrix,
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

BASE_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
REAL_SEEDS_10 = tuple(range(42, 52))
SIM_SEEDS_10 = tuple(range(100, 110))
SIM_SEEDS_5 = tuple(range(100, 105))


def _recon_mse(x_eval: np.ndarray, c_bar: np.ndarray, h_bar: np.ndarray, b_basal: np.ndarray | None) -> float:
    recon = c_bar @ h_bar
    if b_basal is not None:
        recon = recon + b_basal.reshape(1, -1)
    return round(float(np.mean((x_eval - recon) ** 2, dtype=np.float64)), 6)


def _basal_ridge_obj(x_tr: np.ndarray, c_raw: np.ndarray, h_raw: np.ndarray, b_vec: np.ndarray, r_disp: np.ndarray, lambda_b: float = 1.0) -> float:
    diff = (c_raw @ h_raw) + b_vec.reshape(1, -1) - x_tr
    rec = 0.5 * float(np.mean(np.sum(diff ** 2, axis=1), dtype=np.float64))
    reg = 0.5 * float(lambda_b) * float(np.sum((r_disp ** 2) * (b_vec ** 2), dtype=np.float64))
    return round(rec + reg, 6)


@torch.no_grad()
def _project_fixed_decoder(
    fit: dict,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    mode: str,
    device: str = DEV,
) -> tuple[np.ndarray, np.ndarray]:
    """Project train & test matrices using the exact same frozen (W, H, b) under 5 projection maps."""
    dev = torch.device(device)
    enc: ProxKKTEncoder = fit["encoder"]
    w_t = enc.W_enc.detach().to(dev)
    h_t = enc.H_raw.detach().to(dev)
    b_t = enc.b_basal.detach().to(dev)
    h_l1 = torch.linalg.norm(h_t, ord=1, dim=1).clamp_min(1e-12).view(1, -1)
    k = enc.k
    eye_k = torch.eye(k, device=dev, dtype=torch.float32)

    def _run(x_np: np.ndarray) -> np.ndarray:
        xt = torch.as_tensor(x_np, dtype=torch.float32, device=dev)
        if mode == "Linear (T=0)":
            c = (xt @ w_t).clamp_min(EPS_PARAM)
        elif mode == "Prox-KKT (T=4, gamma=0.25)":
            c0 = (xt @ w_t).clamp_min(EPS_PARAM)
            xh = xt @ h_t.T
            hh_reg = h_t @ h_t.T + 0.25 * eye_k
            bh = b_t @ h_t.T
            num_p = xh + 0.25 * c0
            c = c0
            for _ in range(4):
                c = (c * (num_p / (c @ hh_reg + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        elif mode == "Prox-NNLS (T=100, gamma=0.25)":
            c0 = (xt @ w_t).clamp_min(EPS_PARAM)
            xh = xt @ h_t.T
            hh_reg = h_t @ h_t.T + 0.25 * eye_k
            bh = b_t @ h_t.T
            num_p = xh + 0.25 * c0
            c = c0
            for _ in range(100):
                c = (c * (num_p / (c @ hh_reg + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        elif mode == "Unanchored (T=4, gamma=0)":
            c = (xt @ w_t).clamp_min(EPS_PARAM)
            xh = xt @ h_t.T
            hh = h_t @ h_t.T
            bh = b_t @ h_t.T
            for _ in range(4):
                c = (c * (xh / (c @ hh + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        elif mode == "Ordinary NNLS (T=200, gamma=0, no W)":
            xh = xt @ h_t.T
            hh = h_t @ h_t.T
            bh = b_t @ h_t.T
            c = (xh - bh).clamp_min(1e-4)
            # Optimal scalar scale match on residual
            numer = float((c * (xh - bh).clamp_min(0.0)).sum(dtype=torch.float64).item())
            denom = max(float(((c.T @ c).to(torch.float64) * hh.to(torch.float64)).sum().item()), 1e-12)
            c.mul_(max(1e-8, numer / denom))
            for _ in range(200):
                c = (c * (xh / (c @ hh + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        else:
            raise ValueError(mode)
        return (c * h_l1).cpu().numpy().astype(np.float32)

    return _run(x_tr), _run(x_te)


# =============================================================================
# E1 & E2: 10-Seed Unified Mechanism + Basal Closed-Form vs MU Audit
# =============================================================================
def run_e1_e2() -> None:
    print("\n=== [E1 & E2] 10-Seed Prox-KKT vs NNLS, Module Disentanglement & Closed-Form vs MU Basal ===", flush=True)
    variants = [
        ("Full (Closed-Form b*)", dict(basal_mode="closed_form")),
        ("MU Basal (b_mu)", dict(basal_mode="mu")),
        ("Linear (T=0)", dict(use_kkt=False)),
        ("Unanchored (gamma=0, T=4)", dict(gamma_prox=0.0, kkt_steps=4)),
        ("Deep Prox (T=16)", dict(kkt_steps=16)),
        ("w/o Manifold (lambda_man=0)", dict(lambda_man=0.0)),
        ("w/o Ortho (beta=0)", dict(ortho_beta=0.0)),
        ("w/o Basal (no b)", dict(use_bias=False)),
    ]
    proj_modes = (
        "Linear (T=0)",
        "Prox-KKT (T=4, gamma=0.25)",
        "Prox-NNLS (T=100, gamma=0.25)",
        "Unanchored (T=4, gamma=0)",
        "Ordinary NNLS (T=200, gamma=0, no W)",
    )

    e1a_rows: list[dict] = []
    e12_rows: list[dict] = []
    e2_diff_rows: list[dict] = []
    h_runs_by_key: dict[tuple[str, str], list[np.ndarray]] = {}

    # --- 1) 3 Developmental Trajectories (10 seeds each) ---
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for sd in REAL_SEEDS_10:
            fits_pair: dict[str, dict] = {}
            for vname, ov in variants:
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, **ov})
                inf = infer_oos(fit, x_te, device=DEV)
                c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                g_te = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                oos = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                ora_fix = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                tmse = _recon_mse(x_te, inf["c_bar"], fit["h_bar"], fit.get("b_basal"))

                e12_rows.append({
                    "dataset": rnm, "variant": vname, "seed": sd,
                    **g_te, **oos, **hi, **hk,
                    "ora_fix_uniq": ora_fix["ora_uniq"],
                    "ora_theme_uniq": ora_fix["ora_theme_uniq"],
                    "test_mse": tmse,
                    "train_s": fit["elapsed_seconds"],
                })
                h_runs_by_key.setdefault((rnm, vname), []).append(fit["h_bar"])

                if vname in ("Full (Closed-Form b*)", "MU Basal (b_mu)"):
                    fits_pair[vname] = fit

                # E1a fixed-decoder projection comparison on Full default model
                if vname == "Full (Closed-Form b*)":
                    for pm in proj_modes:
                        ctr_p, cte_p = _project_fixed_decoder(fit, x_tr, x_te, pm, device=DEV)
                        gp = evaluate_manifold_geometry(prepare_manifold_repr(cte_p, False), z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                        op = evaluate_oos_manifold_transfer(
                            prepare_manifold_repr(ctr_p, False), prepare_manifold_repr(cte_p, False),
                            t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te,
                        )
                        mse_p = _recon_mse(x_te, cte_p, fit["h_bar"], fit.get("b_basal"))
                        e1a_rows.append({
                            "dataset": rnm, "projection": pm, "seed": sd,
                            "knn_pres": gp["knn_pres"], "geodesic_r": gp["geodesic_r"],
                            "c_dpt_rho": gp["c_dpt_rho"], "oos_t_rho": op.get("oos_t_rho", float("nan")),
                            "test_mse": mse_p,
                        })

            # E2 direct b_mu vs b_closed_form comparison
            f_mu, f_cf = fits_pair["MU Basal (b_mu)"], fits_pair["Full (Closed-Form b*)"]
            b_mu, b_cf = f_mu["b_basal"], f_cf["b_basal"]
            b_cos = float(np.dot(b_mu, b_cf) / max(np.linalg.norm(b_mu) * np.linalg.norm(b_cf), 1e-12))
            b_rel = float(np.linalg.norm(b_mu - b_cf) / max(np.linalg.norm(b_cf), 1e-12))
            obj_mu = _basal_ridge_obj(x_tr, f_mu["c_tr_raw"], f_mu["h_raw"], b_mu, bnd.r_disp, lambda_b=1.0)
            obj_cf = _basal_ridge_obj(x_tr, f_cf["c_tr_raw"], f_cf["h_raw"], b_cf, bnd.r_disp, lambda_b=1.0)
            sim_h = cosine_matrix(f_mu["h_bar"], f_cf["h_bar"])
            ri, ci = linear_sum_assignment(-sim_h)
            h_cos_mu_cf = float(np.mean(sim_h[ri, ci]))
            e2_diff_rows.append({
                "dataset": rnm, "seed": sd,
                "b_cos_mu_vs_cf": round(b_cos, 5),
                "b_rel_l2_diff": round(b_rel, 5),
                "h_cos_mu_vs_cf": round(h_cos_mu_cf, 5),
                "b_zero_frac_cf": round(float((b_cf <= 1e-12).mean()), 4),
                "b_mu_sum": round(float(b_mu.sum()), 3),
                "b_cf_sum": round(float(b_cf.sum()), 3),
                "basal_obj_mu": obj_mu,
                "basal_obj_cf": obj_cf,
                "train_s_mu": f_mu["elapsed_seconds"],
                "train_s_cf": f_cf["elapsed_seconds"],
            })

        print(f"  [E1/E2] {rnm} (10 seeds x {len(variants)} variants) done.", flush=True)
        torch.cuda.empty_cache()

    # --- 2) sim_realspan_hk (10 seeds) ---
    for sd in SIM_SEEDS_10:
        ds = generate_manifold_sim("sim_realspan_hk", seed=sd)
        bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
        fits_pair = {}
        for vname, ov in variants:
            fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, **ov})
            inf = infer_oos(fit, ds["x_te"], device=DEV)
            c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
            c_te_r = prepare_manifold_repr(inf["c_bar"], False)
            g_te = evaluate_manifold_geometry(c_te_r, ds["geom_te"], t_ref=ds["t_te"], labels_ref=ds["y_te"], seed=sd)
            oos = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=ds["t_tr"], t_te=ds["t_te"], y_tr=ds["y_tr"], y_te=ds["y_te"])
            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
            tmse = _recon_mse(ds["x_te"], inf["c_bar"], fit["h_bar"], fit.get("b_basal"))
            e12_rows.append({
                "dataset": "sim_realspan_hk", "variant": vname, "seed": sd,
                **g_te, **oos,
                "cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "collapsed": syn["collapsed"],
                "test_mse": tmse, "train_s": fit["elapsed_seconds"],
            })
            if vname in ("Full (Closed-Form b*)", "MU Basal (b_mu)"):
                fits_pair[vname] = fit
            if vname == "Full (Closed-Form b*)":
                for pm in proj_modes:
                    ctr_p, cte_p = _project_fixed_decoder(fit, ds["x_tr"], ds["x_te"], pm, device=DEV)
                    gp = evaluate_manifold_geometry(prepare_manifold_repr(cte_p, False), ds["geom_te"], t_ref=ds["t_te"], labels_ref=ds["y_te"], seed=sd)
                    op = evaluate_oos_manifold_transfer(
                        prepare_manifold_repr(ctr_p, False), prepare_manifold_repr(cte_p, False),
                        t_tr=ds["t_tr"], t_te=ds["t_te"], y_tr=ds["y_tr"], y_te=ds["y_te"],
                    )
                    mse_p = _recon_mse(ds["x_te"], cte_p, fit["h_bar"], fit.get("b_basal"))
                    e1a_rows.append({
                        "dataset": "sim_realspan_hk", "projection": pm, "seed": sd,
                        "knn_pres": gp["knn_pres"], "geodesic_r": gp["geodesic_r"],
                        "c_dpt_rho": gp["c_dpt_rho"], "oos_t_rho": op.get("oos_t_rho", float("nan")),
                        "test_mse": mse_p,
                    })

        f_mu, f_cf = fits_pair["MU Basal (b_mu)"], fits_pair["Full (Closed-Form b*)"]
        b_mu, b_cf = f_mu["b_basal"], f_cf["b_basal"]
        b_cos = float(np.dot(b_mu, b_cf) / max(np.linalg.norm(b_mu) * np.linalg.norm(b_cf), 1e-12))
        b_rel = float(np.linalg.norm(b_mu - b_cf) / max(np.linalg.norm(b_cf), 1e-12))
        obj_mu = _basal_ridge_obj(ds["x_tr"], f_mu["c_tr_raw"], f_mu["h_raw"], b_mu, bnd.r_disp, lambda_b=1.0)
        obj_cf = _basal_ridge_obj(ds["x_tr"], f_cf["c_tr_raw"], f_cf["h_raw"], b_cf, bnd.r_disp, lambda_b=1.0)
        sim_h = cosine_matrix(f_mu["h_bar"], f_cf["h_bar"])
        ri, ci = linear_sum_assignment(-sim_h)
        e2_diff_rows.append({
            "dataset": "sim_realspan_hk", "seed": sd,
            "b_cos_mu_vs_cf": round(b_cos, 5),
            "b_rel_l2_diff": round(b_rel, 5),
            "h_cos_mu_vs_cf": round(float(np.mean(sim_h[ri, ci])), 5),
            "b_zero_frac_cf": round(float((b_cf <= 1e-12).mean()), 4),
            "b_mu_sum": round(float(b_mu.sum()), 3),
            "b_cf_sum": round(float(b_cf.sum()), 3),
            "basal_obj_mu": obj_mu,
            "basal_obj_cf": obj_cf,
            "train_s_mu": f_mu["elapsed_seconds"],
            "train_s_cf": f_cf["elapsed_seconds"],
        })
    print("  [E1/E2] sim_realspan_hk (10 seeds) done.", flush=True)

    # --- 3) Kang2018 E2 detail (5 seeds: Full MU vs Closed-Form b* vs w/o Basal) ---
    ds_k = load_real_dataset("kang2018_donor")
    tr, te = ds_k["split"] == "train", ds_k["split"] == "test"
    x_tr, x_te = ds_k["x_log1p"][tr], ds_k["x_log1p"][te]
    z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
    libs_k = load_pathway_libraries(ds_k["gene_names"])
    bnd_k = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
    for sd in range(42, 47):
        fits_k = {}
        for vname, ov in (
            ("Full (Closed-Form b*)", dict(basal_mode="closed_form")),
            ("MU Basal (b_mu)", dict(basal_mode="mu")),
            ("w/o Basal (no b)", dict(use_bias=False)),
        ):
            fit = fit_scmanifold_nmf(x_tr, latent_dim=12, bundle=bnd_k, seed=sd, device=DEV, **{**BASE_PARAMS, **ov})
            inf = infer_oos(fit, x_te, device=DEV)
            g_te = evaluate_manifold_geometry(prepare_manifold_repr(inf["c_bar"], False), z_te, labels_ref=ds_k["y_all"][te], seed=sd)
            hi = h_intrinsic_summary(fit["h_bar"], ds_k["gene_names"])
            hk = strict_hk_audit(fit["h_bar"], ds_k["gene_names"], b_basal=fit.get("b_basal"), ambient_genes=("HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4"))
            ora_fix = run_traceable_ora(fit["h_bar"], ds_k["gene_names"], libs_k, top_l=50, q_thresh=0.05, fixed_denom=True)
            dec = evaluate_kang_ifn_decoupling(fit["c_bar"], ds_k["stim"][tr], inf["c_bar"], ds_k["y_all"][te], ds_k["stim"][te])
            e12_rows.append({
                "dataset": "kang2018_donor", "variant": vname, "seed": sd,
                **g_te, **hi, **hk,
                "ora_fix_uniq": ora_fix["ora_uniq"], "ora_theme_uniq": ora_fix["ora_theme_uniq"],
                "ifn_auc": dec["ifn_auc"], "ifn_ct_eta2": dec["ifn_ct_eta2"],
                "test_mse": _recon_mse(x_te, inf["c_bar"], fit["h_bar"], fit.get("b_basal")),
                "train_s": fit["elapsed_seconds"],
            })
            if vname in ("Full (Closed-Form b*)", "MU Basal (b_mu)"):
                fits_k[vname] = fit
        f_mu, f_cf = fits_k["MU Basal (b_mu)"], fits_k["Full (Closed-Form b*)"]
        b_mu, b_cf = f_mu["b_basal"], f_cf["b_basal"]
        sim_h = cosine_matrix(f_mu["h_bar"], f_cf["h_bar"])
        ri, ci = linear_sum_assignment(-sim_h)
        e2_diff_rows.append({
            "dataset": "kang2018_donor", "seed": sd,
            "b_cos_mu_vs_cf": round(float(np.dot(b_mu, b_cf) / max(np.linalg.norm(b_mu) * np.linalg.norm(b_cf), 1e-12)), 5),
            "b_rel_l2_diff": round(float(np.linalg.norm(b_mu - b_cf) / max(np.linalg.norm(b_cf), 1e-12)), 5),
            "h_cos_mu_vs_cf": round(float(np.mean(sim_h[ri, ci])), 5),
            "b_zero_frac_cf": round(float((b_cf <= 1e-12).mean()), 4),
            "b_mu_sum": round(float(b_mu.sum()), 3),
            "b_cf_sum": round(float(b_cf.sum()), 3),
            "basal_obj_mu": _basal_ridge_obj(x_tr, f_mu["c_tr_raw"], f_mu["h_raw"], b_mu, bnd_k.r_disp, lambda_b=1.0),
            "basal_obj_cf": _basal_ridge_obj(x_tr, f_cf["c_tr_raw"], f_cf["h_raw"], b_cf, bnd_k.r_disp, lambda_b=1.0),
            "train_s_mu": f_mu["elapsed_seconds"],
            "train_s_cf": f_cf["elapsed_seconds"],
        })
    print("  [E2] kang2018_donor (5 seeds) done.", flush=True)

    # Save E1a
    df_e1a = pd.DataFrame(e1a_rows)
    df_e1a.to_csv(OUT_DIR / "e1a_fixed_decoder_by_seed.csv", index=False, encoding="utf-8-sig")
    e1a_sum = df_e1a.groupby(["dataset", "projection"], sort=False)[["knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "test_mse"]].agg(["mean", "std"]).reset_index()
    e1a_sum.columns = ["_".join(c).rstrip("_") for c in e1a_sum.columns]
    e1a_sum.to_csv(OUT_DIR / "e1a_fixed_decoder_summary.csv", index=False, encoding="utf-8-sig")

    # Save E1b / E2 10-seed ablation + seed stability
    df_e12 = pd.DataFrame(e12_rows)
    df_e12.to_csv(OUT_DIR / "e1_e2_ablation_10seeds_by_seed.csv", index=False, encoding="utf-8-sig")
    stab_rows = []
    for (dnm, vnm), hlist in h_runs_by_key.items():
        st = stability_j50(hlist)
        stab_rows.append({"dataset": dnm, "variant": vnm, "j50_10seed": st["j50"], "cos_stab_10seed": st["cos_stab"]})
    df_stab = pd.DataFrame(stab_rows)
    num_cols = [c for c in df_e12.columns if c not in ("dataset", "variant", "seed")]
    e12_sum = df_e12.groupby(["dataset", "variant"], sort=False)[num_cols].mean().reset_index()
    e12_sum = e12_sum.merge(df_stab, on=["dataset", "variant"], how="left")
    e12_sum.to_csv(OUT_DIR / "e1_e2_ablation_10seeds_summary.csv", index=False, encoding="utf-8-sig")

    df_e2d = pd.DataFrame(e2_diff_rows)
    df_e2d.to_csv(OUT_DIR / "e2_basal_mu_vs_closedform_detail.csv", index=False, encoding="utf-8-sig")

    print("\n--- E1a Fixed-Decoder 3-Trajectory Macro Mean (10 seeds) ---")
    t3 = df_e1a[df_e1a["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    print(t3.groupby("projection", sort=False)[["knn_pres", "geodesic_r", "c_dpt_rho", "test_mse"]].mean().round(4).to_string())
    print("\n--- E1b/E2 3-Trajectory Macro Mean (10 seeds) ---")
    t3b = e12_sum[e12_sum["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    print(t3b.groupby("variant", sort=False)[["knn_pres", "geodesic_r", "offdiag_cos", "ora_fix_uniq", "ora_theme_uniq", "test_mse", "j50_10seed"]].mean().round(4).to_string())
    print("\n--- E2 Direct b_mu vs b_closed_form Alignment ---")
    print(df_e2d.groupby("dataset", sort=False)[["b_cos_mu_vs_cf", "b_rel_l2_diff", "h_cos_mu_vs_cf", "b_zero_frac_cf", "basal_obj_mu", "basal_obj_cf"]].mean().round(5).to_string())
    gc.collect()
    torch.cuda.empty_cache()


# =============================================================================
# Parametric Synthetic 4-Branch Generator for E3, E4, E5a
# =============================================================================
def _generate_parametric_4branch(
    seed: int = 100,
    n_cells: int = 3600,
    n_genes: int = 1200,
    alpha_bg: float = 0.22,
    het_cv: float = 0.0,
    lineage_skew_ratio: float = 1.0,
    broad_prog_floor: float | None = None,
) -> dict:
    """Parameterized 4-branch NB continuous-manifold benchmark for E3/E4/E5a."""
    rng = np.random.default_rng(seed)
    k_tot = 10
    h_star = rng.uniform(0.0005, 0.0020, size=(k_tot, n_genes)).astype(np.float32)
    stride = n_genes // k_tot
    span = int(round(1.20 * stride))
    prog_masks = np.zeros((k_tot, n_genes), dtype=bool)
    for k in range(k_tot):
        s = (k * stride) % n_genes
        cols = np.arange(s, s + span) % n_genes
        h_star[k, cols] += rng.lognormal(mean=0.0, sigma=0.50, size=len(cols)).astype(np.float32)
        prog_masks[k, cols] = True
        br = rng.choice(n_genes, size=12, replace=False)
        h_star[k, br] += (0.45 * rng.uniform(0.4, 1.0, size=len(br))).astype(np.float32)
    h_prob = (h_star / np.maximum(h_star.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    bcv, eta_gain, log_lib = 0.44, 4.2, 7.15
    c_raw = np.zeros((n_cells, k_tot), dtype=np.float32)
    n_q = n_cells // 5
    branches = np.empty(n_cells, dtype=object)
    t_true = np.zeros(n_cells, dtype=np.float32)
    branches[:n_q] = "Stem"
    t_true[:n_q] = rng.uniform(0.0, 0.34, size=n_q)
    b_names = ("Ery", "Gran", "Mono", "Lymph")
    for bi, bnm in enumerate(b_names):
        s = n_q + bi * ((n_cells - n_q) // 4)
        e = n_cells if bi == 3 else s + ((n_cells - n_q) // 4)
        branches[s:e] = bnm
        t_true[s:e] = rng.uniform(0.34, 1.0, size=e - s)

    c_raw[:, 0] = np.exp(-0.5 * ((t_true - 0.08) / 0.11) ** 2)
    c_raw[:, 1] = np.exp(-0.5 * ((t_true - 0.32) / 0.10) ** 2)
    for bi, bnm in enumerate(b_names):
        m = (branches == bnm).astype(np.float32)
        c_raw[:, 2 + 2 * bi] = m * np.exp(-0.5 * ((t_true - 0.52) / 0.13) ** 2)
        c_raw[:, 3 + 2 * bi] = m * np.exp(-0.5 * ((t_true - 0.88) / 0.13) ** 2)

    broad_signal = None
    if broad_prog_floor is not None:
        # Replace program 9 with a real ubiquitous/broad biological program modulated smoothly across ALL cells
        broad_signal = (0.5 + 0.5 * np.sin(2.0 * np.pi * t_true)).astype(np.float32)
        c_raw[:, 9] = float(broad_prog_floor) + (1.0 - float(broad_prog_floor)) * broad_signal

    y_labels = np.asarray([f"{b}_{int(min(3, np.floor(tv * 4)))}" for b, tv in zip(branches, t_true)], dtype=np.str_)
    ang = np.zeros(n_cells, dtype=np.float32)
    for bi, bnm in enumerate(b_names):
        ang[branches == bnm] = bi * (0.5 * np.pi)
    r_arm = np.maximum(0.0, t_true - 0.34)
    geom_coords = np.column_stack([t_true, r_arm * np.cos(ang), r_arm * np.sin(ang)]).astype(np.float32)

    hk_idx = rng.choice(n_genes, size=max(50, int(0.12 * n_genes)), replace=False)
    h_hk_vec = np.full(n_genes, 1e-5, dtype=np.float32)
    h_hk_vec[hk_idx] = rng.lognormal(mean=0.75, sigma=0.55, size=len(hk_idx)).astype(np.float32)
    h_hk_vec /= np.maximum(h_hk_vec.sum(), 1e-12)

    c_raw += 0.01
    phi = c_raw / np.maximum(c_raw.sum(axis=1, keepdims=True), 1e-12)
    eta = eta_gain * (phi @ (h_prob / max(float(h_prob.max()), 1e-6)))
    m_sig = np.expm1(np.clip(eta, 0.0, 6.5)).astype(np.float32)
    m_sig /= np.maximum(m_sig.sum(axis=1, keepdims=True), 1e-12)
    ambient = m_sig.mean(axis=0, keepdims=True)

    # Cell-specific background proportion rho_i
    if alpha_bg <= 0.0:
        rho_i = np.zeros((n_cells, 1), dtype=np.float32)
    elif lineage_skew_ratio > 1.0:
        is_hi = np.isin(branches, ["Ery", "Gran"]).astype(np.float64)
        # Solve mean(rho_i) == alpha_bg with rho_hi = ratio * rho_lo
        p_hi = float(is_hi.mean())
        rho_lo = alpha_bg / (p_hi * lineage_skew_ratio + (1.0 - p_hi))
        rho_hi = min(0.85, rho_lo * lineage_skew_ratio)
        rho_i = np.where(is_hi > 0.5, rho_hi, rho_lo).reshape(-1, 1).astype(np.float32)
    elif het_cv > 0.0:
        mu = float(alpha_bg)
        var = (float(het_cv) * mu) ** 2
        max_var = mu * (1.0 - mu) * 0.90
        var = min(var, max_var)
        conc = mu * (1.0 - mu) / max(var, 1e-8) - 1.0
        a_b, b_b = max(mu * conc, 0.05), max((1.0 - mu) * conc, 0.05)
        rho_i = np.clip(rng.beta(a_b, b_b, size=(n_cells, 1)), 0.0, 0.85).astype(np.float32)
    else:
        rho_i = np.full((n_cells, 1), float(alpha_bg), dtype=np.float32)

    amb_frac = 0.03 if alpha_bg > 0.0 else 0.0
    sig_frac = np.maximum(1.0 - rho_i - amb_frac, 0.05)
    mu_prob = sig_frac * m_sig + rho_i * h_hk_vec[None, :] + amb_frac * ambient
    mu_prob /= np.maximum(mu_prob.sum(axis=1, keepdims=True), 1e-12)

    lib = np.exp(rng.normal(log_lib, 0.50, size=(n_cells, 1))).astype(np.float32)
    cnt = _sample_nb_counts(lib * mu_prob, bcv=bcv, rng=rng)
    x_obs = _norm_log1p(cnt)
    c_star_bar, h_star_bar, _ = l1_normalize_ch(phi, h_prob)
    splits = _stratified_split(y_labels, seed=seed + 500, tr_frac=0.70, va_frac=0.10)
    tr, te = splits == "train", splits == "test"

    return {
        "x_tr": x_obs[tr], "x_te": x_obs[te], "cnt_tr": cnt[tr], "cnt_te": cnt[te],
        "c_star_tr": c_star_bar[tr], "c_star_te": c_star_bar[te], "h_star": h_star_bar,
        "geom_tr": geom_coords[tr], "geom_te": geom_coords[te],
        "t_tr": t_true[tr], "t_te": t_true[te], "y_tr": y_labels[tr], "y_te": y_labels[te],
        "h_hk_vec": h_hk_vec, "hk_idx": hk_idx, "rho_i_cv": float(rho_i.std() / max(float(rho_i.mean()), 1e-8)),
        "prog9_genes": prog_masks[9],
        "broad_sig_te": broad_signal[te] if broad_signal is not None else None,
        "k_true": k_tot,
    }


# =============================================================================
# E3: Background Strength alpha Sweep (5 seeds)
# =============================================================================
def run_e3() -> None:
    print("\n=== [E3] Varying Background Strength alpha in {0.00, 0.05, 0.10, 0.22, 0.35, 0.50} (5 seeds) ===", flush=True)
    rows = []
    for alpha in (0.00, 0.05, 0.10, 0.22, 0.35, 0.50):
        for sd in SIM_SEEDS_5:
            ds = _generate_parametric_4branch(seed=sd, alpha_bg=alpha)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)

            for mname in ("scManifold-NMF (MU b)", "scManifold-NMF (Closed-Form b*)", "scManifold-NMF (w/o Basal)", "GNMF", "NMF-CD", "cNMF"):
                if mname == "scManifold-NMF (MU b)":
                    fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=10, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, basal_mode="mu")
                    inf = infer_oos(fit, ds["x_te"], device=DEV)
                elif mname == "scManifold-NMF (Closed-Form b*)":
                    fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=10, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, basal_mode="closed_form")
                    inf = infer_oos(fit, ds["x_te"], device=DEV)
                elif mname == "scManifold-NMF (w/o Basal)":
                    fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=10, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, use_bias=False)
                    inf = infer_oos(fit, ds["x_te"], device=DEV)
                elif mname == "GNMF":
                    fit = fit_gnmf_baseline(ds["x_tr"], latent_dim=10, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
                    inf = infer_gnmf_oos(fit, ds["x_te"], steps=300)
                elif mname == "NMF-CD":
                    fit = fit_nmf_cd_baseline(ds["x_tr"], latent_dim=10, seed=sd)
                    inf = infer_nmf_cd_oos(fit, ds["x_te"])
                elif mname == "cNMF":
                    fit = fit_cnmf_baseline(ds["cnt_tr"], latent_dim=10, n_restarts=20, seed=sd, device=DEV)
                    inf = infer_cnmf_oos(fit, ds["cnt_te"], steps=500)
                else:
                    raise ValueError(mname)

                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                g_te = evaluate_manifold_geometry(prepare_manifold_repr(inf["c_bar"], False), ds["geom_te"], t_ref=ds["t_te"], seed=sd)
                b_vec = fit.get("b_basal")
                b_hk_rho = float(spearmanr(b_vec, ds["h_hk_vec"]).statistic) if b_vec is not None else float("nan")
                b_hk_mass = float(b_vec[ds["hk_idx"]].sum() / max(float(b_vec.sum()), 1e-12)) if b_vec is not None else float("nan")
                h_hk_mass = float(fit["h_bar"][:, ds["hk_idx"]].sum(axis=1).mean())
                rows.append({
                    "alpha_bg": alpha, "model": mname, "seed": sd,
                    "cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "collapsed": syn["collapsed"],
                    "knn_pres": g_te["knn_pres"], "geodesic_r": g_te["geodesic_r"],
                    "h_hk_mass": round(h_hk_mass, 4),
                    "b_hk_mass": round(b_hk_mass, 4) if np.isfinite(b_hk_mass) else float("nan"),
                    "b_hk_spearman": round(b_hk_rho, 4) if np.isfinite(b_hk_rho) else float("nan"),
                })
        print(f"  [E3] alpha={alpha:.2f} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e3_alpha_bg_sweep.csv", index=False, encoding="utf-8-sig")
    summ = df.groupby(["alpha_bg", "model"], sort=False)[["cos_mean", "cos_min", "collapsed", "geodesic_r", "h_hk_mass", "b_hk_mass", "b_hk_spearman"]].mean().reset_index()
    summ.to_csv(OUT_DIR / "e3_alpha_bg_summary.csv", index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))


# =============================================================================
# E4: Cell-to-Cell Heterogeneous Contamination Stress Test (5 seeds)
# =============================================================================
def run_e4() -> None:
    print("\n=== [E4] Heterogeneous Cell-Specific Contamination Stress Test (mean rho=0.22, 5 seeds) ===", flush=True)
    regimes = [
        ("Uniform (CV=0.00)", dict(het_cv=0.00, lineage_skew_ratio=1.0)),
        ("Beta_Het (CV=0.25)", dict(het_cv=0.25, lineage_skew_ratio=1.0)),
        ("Beta_Het (CV=0.50)", dict(het_cv=0.50, lineage_skew_ratio=1.0)),
        ("Beta_Het (CV=0.75)", dict(het_cv=0.75, lineage_skew_ratio=1.0)),
        ("Beta_Het (CV=1.00)", dict(het_cv=1.00, lineage_skew_ratio=1.0)),
        ("Lineage_Skew (3x)", dict(het_cv=0.00, lineage_skew_ratio=3.0)),
        ("Lineage_Skew (10x)", dict(het_cv=0.00, lineage_skew_ratio=10.0)),
    ]
    rows = []
    for rlbl, rkw in regimes:
        for sd in SIM_SEEDS_5:
            ds = _generate_parametric_4branch(seed=sd, alpha_bg=0.22, **rkw)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            for mname in ("scManifold-NMF (Full)", "scManifold-NMF (w/o Basal)", "GNMF", "NMF-CD", "cNMF"):
                if mname == "scManifold-NMF (Full)":
                    fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=10, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS)
                    inf = infer_oos(fit, ds["x_te"], device=DEV)
                elif mname == "scManifold-NMF (w/o Basal)":
                    fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=10, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, use_bias=False)
                    inf = infer_oos(fit, ds["x_te"], device=DEV)
                elif mname == "GNMF":
                    fit = fit_gnmf_baseline(ds["x_tr"], latent_dim=10, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
                    inf = infer_gnmf_oos(fit, ds["x_te"], steps=300)
                elif mname == "NMF-CD":
                    fit = fit_nmf_cd_baseline(ds["x_tr"], latent_dim=10, seed=sd)
                    inf = infer_nmf_cd_oos(fit, ds["x_te"])
                else:
                    fit = fit_cnmf_baseline(ds["cnt_tr"], latent_dim=10, n_restarts=20, seed=sd, device=DEV)
                    inf = infer_cnmf_oos(fit, ds["cnt_te"], steps=500)

                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                g_te = evaluate_manifold_geometry(prepare_manifold_repr(inf["c_bar"], False), ds["geom_te"], t_ref=ds["t_te"], seed=sd)
                h_hk_mass = float(fit["h_bar"][:, ds["hk_idx"]].sum(axis=1).mean())
                rows.append({
                    "regime": rlbl, "realized_rho_cv": round(ds["rho_i_cv"], 3),
                    "model": mname, "seed": sd,
                    "cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "collapsed": syn["collapsed"],
                    "geodesic_r": g_te["geodesic_r"], "h_hk_mass": round(h_hk_mass, 4),
                })
        print(f"  [E4] {rlbl} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e4_heterogeneous_contam.csv", index=False, encoding="utf-8-sig")
    summ = df.groupby(["regime", "model"], sort=False)[["realized_rho_cv", "cos_mean", "cos_min", "collapsed", "geodesic_r", "h_hk_mass"]].mean().reset_index()
    summ.to_csv(OUT_DIR / "e4_heterogeneous_contam_summary.csv", index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))


# =============================================================================
# E5: Low Spatial Dispersion Real Biological Program Stress Test (E5a + E5b + E5c)
# =============================================================================
def run_e5() -> None:
    print("\n=== [E5] Low Spatial Dispersion Real Biological Program Stress Test ===", flush=True)

    # --- E5a: Synthetic ubiquitous/broad foreground program across dispersion floors & lambda_b ---
    e5a_rows = []
    for floor in (0.00, 0.15, 0.35, 0.60, 0.85):
        for sd in SIM_SEEDS_5:
            ds = _generate_parametric_4branch(seed=sd, alpha_bg=0.15, broad_prog_floor=floor)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            p9_mask = ds["prog9_genes"] & (~np.isin(np.arange(ds["x_tr"].shape[1]), ds["hk_idx"]))
            p9_r_med = float(np.median(bnd.r_disp[p9_mask]))
            x_mean_p9 = np.maximum(ds["x_tr"][:, p9_mask].mean(axis=0), 1e-8)

            for cfg_lbl, kw in (
                ("lambda_b=0.25", dict(lambda_b=0.25, use_bias=True)),
                ("lambda_b=1.0 (Default)", dict(lambda_b=1.0, use_bias=True)),
                ("lambda_b=4.0", dict(lambda_b=4.0, use_bias=True)),
                ("w/o Basal", dict(lambda_b=1.0, use_bias=False)),
            ):
                fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=10, bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, **kw})
                inf = infer_oos(fit, ds["x_te"], device=DEV)
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                # Program 9 specific recovery
                h_al = syn["h_aligned"]
                c_al = syn["c_aligned"]
                p9_cos = float(cosine_matrix(ds["h_star"][9:10], h_al[9:10])[0, 0])
                p9_dyn_rho = float(abs(spearmanr(c_al[:, 9], ds["broad_sig_te"]).statistic)) if c_al[:, 9].std() > 1e-9 else 0.0
                if fit.get("b_basal") is not None:
                    b_abs_ratio_p9 = float(np.median(fit["b_basal"][p9_mask] / x_mean_p9))
                else:
                    b_abs_ratio_p9 = 0.0
                e5a_rows.append({
                    "broad_floor": floor, "p9_median_r_disp": round(p9_r_med, 4),
                    "config": cfg_lbl, "seed": sd,
                    "p9_b_absorb_ratio": round(b_abs_ratio_p9, 4),
                    "p9_h_cos": round(p9_cos, 4),
                    "p9_dyn_spearman": round(p9_dyn_rho, 4),
                    "all_cos_mean": syn["cos_mean"], "collapsed": syn["collapsed"],
                })
        print(f"  [E5a] broad_floor={floor:.2f} done.", flush=True)

    df_e5a = pd.DataFrame(e5a_rows)
    df_e5a.to_csv(OUT_DIR / "e5a_low_dispersion_synthetic.csv", index=False, encoding="utf-8-sig")
    e5a_sum = df_e5a.groupby(["broad_floor", "config"], sort=False)[
        ["p9_median_r_disp", "p9_b_absorb_ratio", "p9_h_cos", "p9_dyn_spearman", "all_cos_mean", "collapsed"]
    ].mean().reset_index()
    e5a_sum.to_csv(OUT_DIR / "e5a_low_dispersion_synthetic_summary.csv", index=False, encoding="utf-8-sig")
    print(e5a_sum.round(4).to_string(index=False))

    # --- E5b: Real-Data Composition Audit of Top Genes Absorbed into Basal b + Variance Retention ---
    hk_prefixes = ("RPL", "RPS", "MT-", "MRPL", "MRPS", "EEF", "EIF", "TUBA", "TUBB", "TMSB", "ATP5", "NDUF", "COX", "UQCR")
    hk_exact = {"ACTB", "ACTG1", "B2M", "FTH1", "FTL", "MALAT1", "UBA52", "UBC", "GAPDH", "TPT1", "NACA", "PTMA", "GNAS", "OAZ1", "PPIA", "HSP90AA1", "HSP90AB1", "HSPA8", "H3F3A", "H3F3B", "FAU", "RACK1", "BTF3"}
    ectopic_map = {
        "pancreas": {"CTRB1", "CLPS", "PNLIPRP1", "CELA3B", "CPA1", "PRSS2", "TRY5", "PNLIP", "CTRL", "CELA2A", "PRSS1", "AMY2A5"},
        "paul15": {"HBA-A2", "HBA-A1", "HBB-B1", "HBB-B2", "HBB-BT", "HBB-BS", "CAR2"},
        "bonemarrow": {"HBB", "HBA1", "HBA2", "HBD", "HBG1", "HBG2"},
        "kang2018_donor": {"HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4"},
    }
    e5b_rows = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("kang2018_donor", 12)):
        ds = load_real_dataset(rnm)
        tr = ds["split"] == "train"
        x_tr = ds["x_log1p"][tr]
        genes = ds["gene_names"]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **BASE_PARAMS)
        b_vec = fit["b_basal"]
        x_mean = np.maximum(x_tr.mean(axis=0), 1e-8)
        abs_ratio = b_vec / x_mean
        ch_mat = fit["c_tr_raw"] @ fit["h_raw"]
        var_x = np.maximum(x_tr.var(axis=0), 1e-8)
        var_ch = ch_mat.var(axis=0)
        # R^2 of dynamic variation captured by foreground CH (constant b has zero variance!)
        dyn_r2 = 1.0 - np.mean((x_tr - x_mean[None, :] - (ch_mat - ch_mat.mean(axis=0, keepdims=True))) ** 2, axis=0) / var_x

        top50 = np.argsort(b_vec)[-50:][::-1]
        n_hk, n_ect, n_other = 0, 0, 0
        other_names = []
        ect_set = ectopic_map.get(rnm, set())
        for gi in top50:
            gu = str(genes[gi]).upper()
            if gu in ect_set:
                n_ect += 1
            elif gu.startswith(hk_prefixes) or gu in hk_exact:
                n_hk += 1
            else:
                n_other += 1
                if len(other_names) < 8:
                    other_names.append(f"{genes[gi]}(r={bnd.r_disp[gi]:.2f},b/x={abs_ratio[gi]:.2f})")
        other_idx = [gi for gi in top50 if (str(genes[gi]).upper() not in ect_set) and not (str(genes[gi]).upper().startswith(hk_prefixes) or str(genes[gi]).upper() in hk_exact)]
        med_dyn_r2_other = float(np.median(dyn_r2[other_idx])) if other_idx else float("nan")
        med_dyn_r2_all = float(np.median(dyn_r2[top50]))
        e5b_rows.append({
            "dataset": rnm,
            "top50_b_hk_or_oxphos_cnt": n_hk,
            "top50_b_ectopic_ambient_cnt": n_ect,
            "top50_b_other_broad_bio_cnt": n_other,
            "top50_b_median_r_disp": round(float(np.median(bnd.r_disp[top50])), 4),
            "top50_b_median_absorb_ratio": round(float(np.median(abs_ratio[top50])), 4),
            "top50_other_fg_dyn_r2_median": round(med_dyn_r2_other, 4) if np.isfinite(med_dyn_r2_other) else float("nan"),
            "top50_all_fg_dyn_r2_median": round(med_dyn_r2_all, 4),
            "top_other_broad_examples": "; ".join(other_names),
        })
    df_e5b = pd.DataFrame(e5b_rows)
    df_e5b.to_csv(OUT_DIR / "e5b_real_basal_composition_audit.csv", index=False, encoding="utf-8-sig")
    print("\n--- E5b Real-Data Top-50 Basal Composition & Dynamic Variance Retention ---")
    print(df_e5b.drop(columns=["top_other_broad_examples"]).to_string(index=False))

    # --- E5c: Real-Data Boundary Proof — Kang2018 Ctrl+Stim vs Stim-Only on Pan-Lineage IFN Genes ---
    ds_k = load_real_dataset("kang2018_donor")
    tr = ds_k["split"] == "train"
    x_tr_all = ds_k["x_log1p"][tr]
    stim_tr = ds_k["stim"][tr]
    genes_k = ds_k["gene_names"]
    ifn_markers = ("ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "IFI6", "ISG20", "OAS1", "RSAD2", "CXCL10")
    g_map = {str(g).upper(): i for i, g in enumerate(genes_k)}
    ifn_idx = [g_map[g] for g in ifn_markers if g in g_map]

    e5c_rows = []
    for cohort_lbl, x_sub in (("Ctrl+Stim (Dynamic IFN)", x_tr_all), ("Stim-Only (Ubiquitous Constant IFN)", x_tr_all[stim_tr == "stim"])):
        bnd_s = build_manifold_graph(x_sub, k_nbr=15, two_pass=True, device=DEV)
        fit_s = fit_scmanifold_nmf(x_sub, latent_dim=12, bundle=bnd_s, seed=42, device=DEV, **BASE_PARAMS)
        xm = np.maximum(x_sub.mean(axis=0), 1e-8)
        b_s = fit_s["b_basal"]
        e5c_rows.append({
            "cohort": cohort_lbl,
            "n_cells": int(x_sub.shape[0]),
            "ifn_median_r_disp": round(float(np.median(bnd_s.r_disp[ifn_idx])), 4),
            "ifn_median_b_absorb_ratio": round(float(np.median(b_s[ifn_idx] / xm[ifn_idx])), 4),
            "ifn_mean_b_val": round(float(np.mean(b_s[ifn_idx])), 4),
            "ifn_mean_x_val": round(float(np.mean(xm[ifn_idx])), 4),
            "ifn_max_h_mass_single_prog": round(float(fit_s["h_bar"][:, ifn_idx].sum(axis=1).max()), 4),
        })
    df_e5c = pd.DataFrame(e5c_rows)
    df_e5c.to_csv(OUT_DIR / "e5c_kang_stimonly_boundary.csv", index=False, encoding="utf-8-sig")
    print("\n--- E5c Real-Data Assumption Boundary: Kang2018 Ctrl+Stim vs Stim-Only ---")
    print(df_e5c.to_string(index=False))
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    t_all = time.perf_counter()
    run_e1_e2()
    run_e3()
    run_e4()
    run_e5()
    print(f"\n[DONE] All Stage 2 mechanism audits (E1–E5) completed in {(time.perf_counter() - t_all)/60.0:.2f} min.", flush=True)
