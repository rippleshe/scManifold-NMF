"""Fast GPU A/B verification probe comparing v4 vs first-principles v5 variants.

Tests:
  1. v4-Gold3P           (use_geo_loss=True,  enforce_basal_cap=False)
  2. v5-BasalCap-NoGeo   (use_geo_loss=False, enforce_basal_cap=True)
  3. v5-BasalCap-WithGeo (use_geo_loss=True,  enforce_basal_cap=True)
  4. v5-NoBias-NoGeo     (use_geo_loss=False, use_bias=False)
  5. v5-NoKKT-NoGeo      (use_geo_loss=False, use_kkt=False)

Datasets: paul15, pancreas, bonemarrow, pbmc68k, sim_realspan_hk.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code"))

from mf_data import generate_manifold_sim, load_real_dataset
from mf_metrics import (
    _prepare_manifold_repr,
    _reference_pca_coords,
    align_and_score_synthetic,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    strict_hk_audit,
)
from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos

OUT_DIR = ROOT / "results_v5_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_K = {
    "paul15": 12,
    "pancreas": 10,
    "bonemarrow": 12,
    "baron2016": 14,
    "hca": 16,
    "kang2018_donor": 12,
    "pbmc68k": 16,
}

VARIANTS = {
    "v4-Gold3P": dict(lambda_man=1.35, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=True, enforce_basal_cap=False, use_bias=True, use_kkt=True),
    "v5-BasalCap-NoGeo": dict(lambda_man=1.00, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=False, enforce_basal_cap=True, use_bias=True, use_kkt=True),
    "v5-BasalCap-WithGeo": dict(lambda_man=1.35, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=True, enforce_basal_cap=True, use_bias=True, use_kkt=True),
    "v5-NoBias-NoGeo": dict(lambda_man=1.00, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=False, enforce_basal_cap=True, use_bias=False, use_kkt=True),
    "v5-NoKKT-NoGeo": dict(lambda_man=1.00, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=False, enforce_basal_cap=True, use_bias=True, use_kkt=False),
}


def eval_real(ds_name: str, seed: int = 42) -> list[dict]:
    ds = load_real_dataset(ds_name)
    tr = ds["split"] == "train"
    te = ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
    dpt = ds.get("dpt_pseudotime")
    t_tr = dpt[tr] if dpt is not None else None
    t_te = dpt[te] if dpt is not None else None

    k = DATASET_K[ds_name]
    genes = ds["gene_names"]
    _, ref_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
    pathways = load_pathway_libraries(genes)

    b_geo = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=True, seed=seed, device=DEV)
    rows = []
    for vname, kw in VARIANTS.items():
        res = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=b_geo, seed=seed, device=DEV, **kw)
        oos = infer_oos(res, x_te, device=DEV)
        u_tr = _prepare_manifold_repr(res["c_bar"], is_unconstrained=False)
        u_te = _prepare_manifold_repr(oos["c_bar"], is_unconstrained=False)
        geom = evaluate_manifold_geometry(u_te, ref_te, t_ref=t_te, labels_ref=y_te, seed=42)
        xfer = evaluate_oos_manifold_transfer(u_tr, u_te, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
        hint = h_intrinsic_summary(res["h_bar"], genes)
        hk = strict_hk_audit(res["h_bar"], genes, res["b_basal"])
        ora = run_traceable_ora(res["h_bar"], genes, pathways)
        row = {
            "dataset": ds_name,
            "variant": vname,
            "train_s": res["elapsed_seconds"],
            "knn_pres": geom["knn_pres"],
            "geodesic_r": geom["geodesic_r"],
            "c_dpt_rho": geom.get("c_dpt_rho", float("nan")),
            "oos_t_rho": xfer.get("oos_t_rho", float("nan")),
            "oos_knn_acc": xfer.get("oos_knn_acc", float("nan")),
            "offdiag_cos": hint["offdiag_cos"],
            "hk_ge4": hk["hk_contam_ge4"],
            "hk_ge2": hk["hk_contam_ge2"],
            "hk_mass": hk["hk_h_mass_frac"],
            "b_hk_top50": hk["b_top50_hk_frac"],
            "ora_uniq": ora["ora_uniq"],
            "ora_dup": ora["ora_dup"],
        }
        rows.append(row)
        print(
            f"[{ds_name:11s}] {vname:20s} | knn={row['knn_pres']:.4f} geo={row['geodesic_r']:.4f} "
            f"dpt={row['c_dpt_rho']:.4f} off={row['offdiag_cos']:.4f} "
            f"hk4={row['hk_ge4']} hk2={row['hk_ge2']} ora={row['ora_uniq']} ({row['train_s']:.1f}s)",
            flush=True,
        )
    return rows


def eval_sim_hk(seed: int = 101) -> list[dict]:
    sim = generate_manifold_sim("sim_realspan_hk", seed=seed)
    x_tr, x_te = sim["x_tr"], sim["x_te"]
    k = int(sim["k_true"])
    b_geo = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=True, seed=seed, device=DEV)
    rows = []
    for vname, kw in VARIANTS.items():
        res = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=b_geo, seed=seed, device=DEV, **kw)
        oos = infer_oos(res, x_te, device=DEV)
        u_te = _prepare_manifold_repr(oos["c_bar"], is_unconstrained=False)
        geom = evaluate_manifold_geometry(u_te, sim["geom_te"], t_ref=sim["t_te"], labels_ref=sim["y_te"], seed=42)
        syn = align_and_score_synthetic(oos["c_bar"], res["h_bar"], sim["c_star_te"], sim["h_star"])
        row = {
            "dataset": "sim_realspan_hk",
            "variant": vname,
            "train_s": res["elapsed_seconds"],
            "knn_pres": geom["knn_pres"],
            "geodesic_r": geom["geodesic_r"],
            "c_dpt_rho": geom["c_dpt_rho"],
            "cos_mean": syn["cos_mean"],
            "cos_min": syn["cos_min"],
            "collapsed": syn["collapsed"],
        }
        rows.append(row)
        print(
            f"[sim_real_hk] {vname:20s} | knn={row['knn_pres']:.4f} geo={row['geodesic_r']:.4f} "
            f"cos_mean={row['cos_mean']:.4f} cos_min={row['cos_min']:.4f} col={row['collapsed']} ({row['train_s']:.1f}s)",
            flush=True,
        )
    return rows


def main() -> None:
    print(f"Running v5 A/B probe on device={DEV}", flush=True)
    all_rows = []
    for ds in ("paul15", "pancreas", "bonemarrow", "pbmc68k"):
        all_rows.extend(eval_real(ds, seed=42))
    all_rows.extend(eval_sim_hk(seed=101))
    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "v5_ab_probe.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved probe results to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
