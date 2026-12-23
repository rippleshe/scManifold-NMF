"""Step 3.3 + 3.4: Structured 5-Row Ablation, KKT Depth T Sensitivity, Unsupervised Rank K Guide,
and Dual-Protocol Coordinate Fairness Audit (Unified Spherical vs Native Coordinates).

Outputs to results_v5/:
  - ablation_v5_by_seed.csv & ablation_v5_summary.csv
  - kkt_depth_T_sensitivity.csv
  - rank_selection_K_guide.csv
  - fairness_dual_protocol_audit.csv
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
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "experiments"))

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
from schpf_baseline import fit_schpf_baseline, infer_schpf_oos
from mf_data import generate_manifold_sim, load_real_dataset
from mf_baselines import (
    fit_cnmf_baseline,
    infer_cnmf_oos,
    fit_scpnmf_baseline,
    infer_linear_oos,
    fit_nmf_cd_baseline,
    infer_nmf_cd_oos,
    fit_pca_baseline,
    infer_pca_oos,
    fit_diffmap_baseline,
    infer_diffmap_oos,
)
from mf_metrics import (
    _prepare_manifold_repr,
    _reference_pca_coords,
    align_and_score_synthetic,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    stability_j50,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V5_BASE = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=False, enforce_basal_cap=False, kkt_steps=4)


def _eval_v5(fit, inf, ref_tr, ref_te, t_tr, t_te, y_tr, y_te, x_eval=None, gene_names=None, libs=None, seed=42) -> dict:
    c_tr_r = _prepare_manifold_repr(fit["c_bar"], False)
    c_te_r = _prepare_manifold_repr(inf["c_bar"], False)
    g_te = evaluate_manifold_geometry(c_te_r, ref_te, t_ref=t_te, labels_ref=y_te, seed=seed)
    oos = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
    infer_s = inf.get("infer_seconds", inf.get("elapsed_seconds", float("nan")))
    test_mse = float("nan")
    if x_eval is not None:
        recon = inf["c_bar"] @ fit["h_bar"]
        if fit.get("b_hk") is not None:
            recon = recon + fit["b_hk"][None, :]
        test_mse = round(float(np.mean((x_eval - recon) ** 2, dtype=np.float64)), 6)
    out = {**g_te, **oos, "test_mse": test_mse, "train_s": fit["elapsed_seconds"], "infer_s": infer_s}
    if gene_names is not None and "h_bar" in fit:
        out.update(h_intrinsic_summary(fit["h_bar"], gene_names))
        out.update(strict_hk_audit(fit["h_bar"], gene_names, b_hk=fit.get("b_hk")))
    if libs is not None and gene_names is not None and "h_bar" in fit:
        out.update(run_traceable_ora(fit["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05))
    return out


# =============================================================================
# 3.3a Clean 5-Row Structural Ablation Table
# =============================================================================
def run_structural_ablation() -> pd.DataFrame:
    print("\n=== [3.3a] Clean 5-Row Structural Ablation (3 seeds) ===", flush=True)
    variants = [
        ("v5 (Full)", dict()),
        ("w/o KKT", dict(use_kkt=False)),
        ("w/o Manifold", dict(lambda_man=0.0)),
        ("w/o Ortho", dict(ortho_beta=0.0)),
        ("w/o Basal", dict(use_bias=False)),
        ("w/o SPA", dict(seed_mode="nndsvd")),
    ]
    rows = []

    # Synthetic: sim_bifurcation, sim_realspan_hk (3 seeds)
    for sname in ("sim_bifurcation", "sim_realspan_hk"):
        for sd in (100, 101, 102):
            ds = generate_manifold_sim(sname, seed=sd)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, compute_geodesics=False, seed=sd, device=DEV)
            for vname, overrides in variants:
                cfg = {**V5_BASE, **overrides}
                fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=sd, device=DEV, **cfg)
                inf = infer_oos(fit, ds["x_te"], device=DEV)
                ev = _eval_v5(fit, inf, ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], seed=sd)
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "collapsed")})
                ev.update({"dataset": sname, "variant": vname, "seed": sd})
                rows.append(ev)
        print(f"  [ABL] {sname} done.", flush=True)

    # Real: paul15, pancreas, bonemarrow (3 seeds)
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        for sd in (42, 43, 44):
            bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=sd, device=DEV)
            for vname, overrides in variants:
                cfg = {**V5_BASE, **overrides}
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **cfg)
                inf = infer_oos(fit, x_te, device=DEV)
                ev = _eval_v5(fit, inf, z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                ev.update({"dataset": rnm, "variant": vname, "seed": sd})
                rows.append(ev)
        print(f"  [ABL] {rnm} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ablation_v5_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df.columns if c not in ("dataset", "variant", "seed")]
    summ = df.groupby(["dataset", "variant"], sort=False)[num_cols].mean().reset_index()
    summ.to_csv(OUT_DIR / "ablation_v5_summary.csv", index=False, encoding="utf-8-sig")
    show = [c for c in ("dataset", "variant", "knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_strict_ge4", "ora_uniq", "cos_mean") if c in summ.columns]
    print(summ[show].round(4).to_string(index=False))
    return summ


# =============================================================================
# 3.3b Unrolled KKT Depth Sensitivity: T in {0, 1, 2, 4, 6}
# =============================================================================
def run_kkt_depth_sweep() -> pd.DataFrame:
    print("\n=== [3.3b] Unrolled KKT Depth Sensitivity T in {0, 1, 2, 4, 6} ===", flush=True)
    rows = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=42, device=DEV)
        for T in (0, 1, 2, 4, 6):
            cfg = {**V5_BASE, "use_kkt": (T > 0), "kkt_steps": max(T, 0)}
            fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **cfg)
            inf = infer_oos(fit, x_te, device=DEV)
            ev = _eval_v5(fit, inf, z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], x_eval=x_te, gene_names=ds["gene_names"], libs=libs, seed=42)
            ev.update({"dataset": rnm, "T_kkt": T})
            rows.append(ev)
        print(f"  [T-sweep] {rnm} done.", flush=True)

    # Also sim_realspan_hk
    ds = generate_manifold_sim("sim_realspan_hk", seed=100)
    bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, compute_geodesics=False, seed=100, device=DEV)
    for T in (0, 1, 2, 4, 6):
        cfg = {**V5_BASE, "use_kkt": (T > 0), "kkt_steps": max(T, 0)}
        fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=100, device=DEV, **cfg)
        inf = infer_oos(fit, ds["x_te"], device=DEV)
        ev = _eval_v5(fit, inf, ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], x_eval=ds["x_te"], seed=100)
        syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
        ev.update({"cos_mean": syn["cos_mean"], "dataset": "sim_realspan_hk", "T_kkt": T})
        rows.append(ev)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "kkt_depth_T_sensitivity.csv", index=False, encoding="utf-8-sig")
    show = [c for c in ("dataset", "T_kkt", "knn_pres", "geodesic_r", "c_dpt_rho", "test_mse", "offdiag_cos", "ora_uniq", "cos_mean", "train_s") if c in df.columns]
    print(df[show].round(4).to_string(index=False))
    return df


# =============================================================================
# 3.3c Unsupervised Rank K Selection Guide
# =============================================================================
def run_rank_selection_guide() -> pd.DataFrame:
    print("\n=== [3.3c] Unsupervised Rank Selection Guide K in {6, 8, 10, 12, 16, 20, 24} ===", flush=True)
    rows = []
    for rnm in ("paul15", "pancreas", "bonemarrow"):
        ds = load_real_dataset(rnm)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        bnd42 = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=42, device=DEV)
        bnd43 = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=43, device=DEV)
        for k_val in (6, 8, 10, 12, 16, 20, 24):
            fit42 = fit_scmanifold_nmf(x_tr, latent_dim=k_val, bundle=bnd42, seed=42, device=DEV, **V5_BASE)
            fit43 = fit_scmanifold_nmf(x_tr, latent_dim=k_val, bundle=bnd43, seed=43, device=DEV, **V5_BASE)
            inf_va = infer_oos(fit42, x_va, device=DEV)
            inf_te = infer_oos(fit42, x_te, device=DEV)
            ev = _eval_v5(fit42, inf_te, z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], x_eval=x_te, gene_names=ds["gene_names"], libs=libs, seed=42)
            recon_va = inf_va["c_bar"] @ fit42["h_bar"] + (fit42["b_hk"][None, :] if fit42.get("b_hk") is not None else 0.0)
            val_mse = round(float(np.mean((x_va - recon_va) ** 2, dtype=np.float64)), 6)
            stab = stability_j50([fit42["h_bar"], fit43["h_bar"]])
            ev.update({
                "dataset": rnm,
                "K": k_val,
                "val_mse": val_mse,
                "j50_stability": stab["j50"],
                "cos_stability": stab["cos_stab"],
            })
            rows.append(ev)
        print(f"  [K-guide] {rnm} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "rank_selection_K_guide.csv", index=False, encoding="utf-8-sig")
    show = [c for c in ("dataset", "K", "val_mse", "j50_stability", "offdiag_cos", "dup_ratio", "knn_pres", "ora_uniq") if c in df.columns]
    print(df[show].round(4).to_string(index=False))
    return df


# =============================================================================
# 3.4 Dual-Protocol Coordinate Fairness Audit (Unified Spherical vs Native)
# =============================================================================
def run_dual_protocol_fairness_audit() -> pd.DataFrame:
    print("\n=== [3.4] Dual-Protocol Coordinate Fairness Audit (Spherical vs Native) ===", flush=True)
    rows = []

    def _eval_both_protocols(mname, dname, c_tr_raw, c_te_raw, ref_tr, ref_te, t_tr, t_te, y_tr, y_te, seed=42):
        # Protocol A: Unified Spherical L2 Normalization for EVERY method (including PCA & DiffusionMap)
        c_tr_sph = c_tr_raw / np.maximum(np.linalg.norm(c_tr_raw, axis=1, keepdims=True), 1e-12)
        c_te_sph = c_te_raw / np.maximum(np.linalg.norm(c_te_raw, axis=1, keepdims=True), 1e-12)
        # Protocol B: Native raw coordinates (NO row normalization) for EVERY method
        c_tr_nat = np.asarray(c_tr_raw, dtype=np.float32)
        c_te_nat = np.asarray(c_te_raw, dtype=np.float32)

        for proto, ctr, cte in (("Spherical_L2", c_tr_sph, c_te_sph), ("Native_Raw", c_tr_nat, c_te_nat)):
            g = evaluate_manifold_geometry(cte, ref_te, t_ref=t_te, labels_ref=y_te, seed=seed)
            o = evaluate_oos_manifold_transfer(ctr, cte, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
            rows.append({"dataset": dname, "protocol": proto, "model": mname, **g, **o})

    datasets_spec = [
        ("pancreas", 10, True),
        ("paul15", 12, True),
        ("bonemarrow", 12, True),
        ("sim_bifurcation", 10, False),
    ]

    for dname, k, is_real in datasets_spec:
        if is_real:
            ds = load_real_dataset(dname, load_counts=True)
            tr, te = ds["split"] == "train", ds["split"] == "test"
            x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
            cnt_tr = ds["counts"][tr] if ("counts" in ds and ds["counts"] is not None) else np.expm1(x_tr)
            cnt_te = ds["counts"][te] if ("counts" in ds and ds["counts"] is not None) else np.expm1(x_te)
            ref_tr, ref_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
            t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
            y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
            sd = 42
        else:
            sd = 100
            ds = generate_manifold_sim(dname, seed=sd)
            x_tr, x_te = ds["x_tr"], ds["x_te"]
            cnt_tr, cnt_te = ds["cnt_tr"], ds["cnt_te"]
            ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]
            t_tr, t_te = ds["t_tr"], ds["t_te"]
            y_tr, y_te = ds["y_tr"], ds["y_te"]

        # 1. v5
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=sd, device=DEV)
        f = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **V5_BASE)
        o = infer_oos(f, x_te, device=DEV)
        _eval_both_protocols("scManifold-NMF-v5", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        # 2. cNMF
        f = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV)
        o = infer_cnmf_oos(f, cnt_te)
        _eval_both_protocols("cNMF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        # 3. scPNMF
        f = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=sd, device=DEV)
        o = infer_linear_oos(f, x_te)
        _eval_both_protocols("scPNMF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        # 4. NMF-CD
        f = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd)
        o = infer_nmf_cd_oos(f, x_te)
        _eval_both_protocols("NMF-CD", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        # 5. scHPF
        f = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=sd, device=DEV)
        o = infer_schpf_oos(f, cnt_te, seed=sd)
        _eval_both_protocols("scHPF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        # 6. PCA (unconstrained)
        f = fit_pca_baseline(x_tr, latent_dim=k, seed=sd)
        o = infer_pca_oos(f, x_te)
        _eval_both_protocols("PCA", dname, f["c_manifold_tr"], o["c_manifold"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        # 7. DiffusionMap (unconstrained)
        f = fit_diffmap_baseline(x_tr, latent_dim=k, k_nbr=15, n_pcs=50, seed=sd)
        o = infer_diffmap_oos(f, x_te, k_nbr=15)
        _eval_both_protocols("DiffusionMap", dname, f["c_manifold_tr"], o["c_manifold"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        print(f"  [FAIR] {dname} done.", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "fairness_dual_protocol_audit.csv", index=False, encoding="utf-8-sig")
    print(df[["dataset", "protocol", "model", "knn_pres", "trust", "geodesic_r", "c_dpt_rho"]].round(4).to_string(index=False))
    return df


if __name__ == "__main__":
    run_structural_ablation()
    run_kkt_depth_sweep()
    run_rank_selection_guide()
    run_dual_protocol_fairness_audit()
    print("\n[DONE] Step 3.3 + 3.4 complete -> results_v5/", flush=True)
