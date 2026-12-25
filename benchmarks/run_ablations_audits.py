"""Structured 4-Row Ablation, KKT Depth T Sensitivity, Unsupervised Rank K Guide,
Dual-Protocol Coordinate Fairness Audit, and Single-Thread CPU CSR Scalability Benchmark.

Outputs to results/:
  - ablation_by_seed.csv & ablation_summary.csv
  - kkt_depth_T_sensitivity.csv
  - rank_selection_K_guide.csv
  - fairness_dual_protocol_audit.csv
  - scalability_csr_cpu.csv
Zero plotting.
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
from scipy import sparse

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos, infer_sparse_csr_cpu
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
    infer_ldvae_cpu_csr,
    infer_ldvae_oos,
    infer_nmf_cd_oos,
    infer_nnls_cpu_csr,
    infer_pca_oos,
    infer_schpf_oos,
    infer_scpnmf_cpu_csr,
    infer_scpnmf_oos,
)
from benchmarks.data import generate_manifold_sim, load_real_dataset
from benchmarks.metrics import (
    align_and_score_synthetic,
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


def _eval_main(fit, inf, ref_tr, ref_te, t_tr, t_te, y_tr, y_te, x_eval=None, gene_names=None, libs=None, seed=42) -> dict:
    c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
    c_te_r = prepare_manifold_repr(inf["c_bar"], False)
    g_te = evaluate_manifold_geometry(c_te_r, ref_te, t_ref=t_te, labels_ref=y_te, seed=seed)
    oos = evaluate_oos_manifold_transfer(c_tr_r, c_te_r, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
    test_mse = float("nan")
    if x_eval is not None:
        recon = inf["c_bar"] @ fit["h_bar"]
        if fit.get("b_basal") is not None:
            recon = recon + fit["b_basal"].reshape(1, -1)
        test_mse = round(float(np.mean((x_eval - recon) ** 2, dtype=np.float64)), 6)
    out = {**g_te, **oos, "test_mse": test_mse, "train_s": fit["elapsed_seconds"], "infer_s": inf["elapsed_seconds"]}
    if gene_names is not None and "h_bar" in fit:
        out.update(h_intrinsic_summary(fit["h_bar"], gene_names))
        out.update(strict_hk_audit(fit["h_bar"], gene_names, b_basal=fit.get("b_basal")))
    if libs is not None and gene_names is not None and "h_bar" in fit:
        out.update(run_traceable_ora(fit["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05, fixed_denom=False))
        ora_fix = run_traceable_ora(fit["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
        out["ora_fix_uniq"] = ora_fix["ora_uniq"]
        out["ora_fix_dup"] = ora_fix["ora_dup"]
    return out


# =============================================================================
# 1. Clean 4-Row Structural Ablation (3 seeds)
# =============================================================================
def run_structural_ablation() -> pd.DataFrame:
    print("\n=== [1/5] Clean 4-Row Structural Ablation (3 seeds) ===", flush=True)
    variants = [
        ("scManifold-NMF (Full)", dict()),
        ("w/o Prox-KKT", dict(use_kkt=False)),
        ("w/o Manifold", dict(lambda_man=0.0)),
        ("w/o Ortho", dict(ortho_beta=0.0)),
        ("w/o Basal", dict(use_bias=False)),
    ]
    rows = []

    for sname in ("sim_bifurcation", "sim_realspan_hk"):
        for sd in (100, 101, 102):
            ds = generate_manifold_sim(sname, seed=sd)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            for vname, overrides in variants:
                fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, **overrides})
                inf = infer_oos(fit, ds["x_te"], device=DEV)
                ev = _eval_main(fit, inf, ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], seed=sd)
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "collapsed")})
                ev.update({"dataset": sname, "variant": vname, "seed": sd})
                rows.append(ev)
        print(f"  [ABL] {sname} done.", flush=True)

    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        for sd in (42, 43, 44):
            for vname, overrides in variants:
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, **overrides})
                inf = infer_oos(fit, x_te, device=DEV)
                ev = _eval_main(fit, inf, z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                ev.update({"dataset": rnm, "variant": vname, "seed": sd})
                rows.append(ev)
        print(f"  [ABL] {rnm} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ablation_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df.columns if c not in ("dataset", "variant", "seed")]
    summ = df.groupby(["dataset", "variant"], sort=False)[num_cols].mean().reset_index()
    summ.to_csv(OUT_DIR / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    print(summ[["dataset", "variant", "knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_contam_ge4", "ora_uniq", "cos_mean"]].round(4).to_string(index=False))
    return summ


# =============================================================================
# 2. Unrolled KKT Depth Sensitivity: T in {0, 1, 2, 4, 6}
# =============================================================================
def run_kkt_depth_sweep() -> pd.DataFrame:
    print("\n=== [2/5] Unrolled KKT Depth Sensitivity T in {0, 1, 2, 4, 6} ===", flush=True)
    rows = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        for T in (0, 1, 2, 4, 6):
            fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **{**BASE_PARAMS, "use_kkt": (T > 0), "kkt_steps": T})
            inf = infer_oos(fit, x_te, device=DEV)
            ev = _eval_main(fit, inf, z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], x_eval=x_te, gene_names=ds["gene_names"], libs=libs, seed=42)
            ev.update({"dataset": rnm, "T_kkt": T})
            rows.append(ev)
        print(f"  [T-sweep] {rnm} done.", flush=True)

    ds = generate_manifold_sim("sim_realspan_hk", seed=100)
    bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
    for T in (0, 1, 2, 4, 6):
        fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=100, device=DEV, **{**BASE_PARAMS, "use_kkt": (T > 0), "kkt_steps": T})
        inf = infer_oos(fit, ds["x_te"], device=DEV)
        ev = _eval_main(fit, inf, ds["geom_tr"], ds["geom_te"], ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"], x_eval=ds["x_te"], seed=100)
        syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
        ev.update({"cos_mean": syn["cos_mean"], "dataset": "sim_realspan_hk", "T_kkt": T})
        rows.append(ev)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "kkt_depth_T_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(df[["dataset", "T_kkt", "knn_pres", "geodesic_r", "c_dpt_rho", "test_mse", "offdiag_cos", "ora_uniq", "cos_mean", "train_s"]].round(4).to_string(index=False))
    return df


# =============================================================================
# 3. Unsupervised Rank K Selection Guide
# =============================================================================
def run_rank_selection_guide() -> pd.DataFrame:
    print("\n=== [3/5] Unsupervised Rank Selection Guide K in {6, 8, 10, 12, 16, 20, 24} ===", flush=True)
    rows = []
    for rnm in ("paul15", "pancreas", "bonemarrow"):
        ds = load_real_dataset(rnm)
        tr, va, te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, x_va, x_te = ds["x_log1p"][tr], ds["x_log1p"][va], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        for k_val in (6, 8, 10, 12, 16, 20, 24):
            fit42 = fit_scmanifold_nmf(x_tr, latent_dim=k_val, bundle=bnd, seed=42, device=DEV, **BASE_PARAMS)
            fit43 = fit_scmanifold_nmf(x_tr, latent_dim=k_val, bundle=bnd, seed=43, device=DEV, **BASE_PARAMS)
            inf_va = infer_oos(fit42, x_va, device=DEV)
            inf_te = infer_oos(fit42, x_te, device=DEV)
            ev = _eval_main(fit42, inf_te, z_tr, z_te, t_tr, t_te, ds["y_all"][tr], ds["y_all"][te], x_eval=x_te, gene_names=ds["gene_names"], libs=libs, seed=42)
            recon_va = inf_va["c_bar"] @ fit42["h_bar"] + (fit42["b_basal"].reshape(1, -1) if fit42.get("b_basal") is not None else 0.0)
            val_mse = round(float(np.mean((x_va - recon_va) ** 2, dtype=np.float64)), 6)
            stab = stability_j50([fit42["h_bar"], fit43["h_bar"]])
            ev.update({"dataset": rnm, "K": k_val, "val_mse": val_mse, "j50_stability": stab["j50"], "cos_stability": stab["cos_stab"]})
            rows.append(ev)
        print(f"  [K-guide] {rnm} done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "rank_selection_K_guide.csv", index=False, encoding="utf-8-sig")
    print(df[["dataset", "K", "val_mse", "j50_stability", "offdiag_cos", "ora_dup", "knn_pres", "ora_uniq"]].round(4).to_string(index=False))
    return df


# =============================================================================
# 4. Dual-Protocol Coordinate Fairness Audit (Spherical_L2 vs Native_Raw)
# =============================================================================
def run_dual_protocol_fairness_audit() -> pd.DataFrame:
    print("\n=== [4/5] Dual-Protocol Coordinate Fairness Audit (Spherical_L2 vs Native_Raw) ===", flush=True)
    rows = []

    def _eval_both(mname, dname, c_tr_raw, c_te_raw, ref_tr, ref_te, t_tr, t_te, y_tr, y_te, seed=42):
        c_tr_sph = c_tr_raw / np.maximum(np.linalg.norm(c_tr_raw, axis=1, keepdims=True), 1e-12)
        c_te_sph = c_te_raw / np.maximum(np.linalg.norm(c_te_raw, axis=1, keepdims=True), 1e-12)
        c_tr_nat = np.asarray(c_tr_raw, dtype=np.float32)
        c_te_nat = np.asarray(c_te_raw, dtype=np.float32)
        for proto, ctr, cte in (("Spherical_L2", c_tr_sph, c_te_sph), ("Native_Raw", c_tr_nat, c_te_nat)):
            g = evaluate_manifold_geometry(cte, ref_te, t_ref=t_te, labels_ref=y_te, seed=seed)
            o = evaluate_oos_manifold_transfer(ctr, cte, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
            rows.append({"dataset": dname, "protocol": proto, "model": mname, **g, **o})

    for dname, k, is_real in (("pancreas", 10, True), ("paul15", 12, True), ("bonemarrow", 12, True), ("sim_bifurcation", 10, False)):
        if is_real:
            sd = 42
            ds = load_real_dataset(dname, load_counts=True)
            tr, te = ds["split"] == "train", ds["split"] == "test"
            x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
            cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
            cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
            ref_tr, ref_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
            t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
            y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        else:
            sd = 100
            ds = generate_manifold_sim(dname, seed=sd)
            x_tr, x_te, cnt_tr, cnt_te = ds["x_tr"], ds["x_te"], ds["cnt_tr"], ds["cnt_te"]
            ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]
            t_tr, t_te, y_tr, y_te = ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"]

        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        f = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS)
        o = infer_oos(f, x_te, device=DEV)
        _eval_both("scManifold-NMF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV)
        o = infer_cnmf_oos(f, cnt_te)
        _eval_both("cNMF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=sd, device=DEV)
        o = infer_schpf_oos(f, cnt_te, seed=sd)
        _eval_both("scHPF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=sd, device=DEV)
        o = infer_scpnmf_oos(f, x_te)
        _eval_both("scPNMF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
        o = infer_gnmf_oos(f, x_te)
        _eval_both("GNMF", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd)
        o = infer_nmf_cd_oos(f, x_te)
        _eval_both("NMF-CD", dname, f["c_bar"], o["c_bar"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=sd, device=DEV)
        o = infer_ldvae_oos(f, cnt_te)
        _eval_both("LDVAE", dname, f["c_manifold_tr"], o["c_manifold"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        f = fit_pca_baseline(x_tr, latent_dim=k, seed=sd)
        o = infer_pca_oos(f, x_te)
        _eval_both("PCA", dname, f["c_manifold_tr"], o["c_manifold"], ref_tr, ref_te, t_tr, t_te, y_tr, y_te, sd)

        print(f"  [FAIR] {dname} done.", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "fairness_dual_protocol_audit.csv", index=False, encoding="utf-8-sig")
    print(df[["dataset", "protocol", "model", "knn_pres", "trust", "geodesic_r", "c_dpt_rho"]].round(4).to_string(index=False))
    return df


# =============================================================================
# 5. Single-Thread CPU Sparse CSR Scalability Benchmark (pbmc68k 50k & 1M)
# =============================================================================
def run_csr_scalability() -> pd.DataFrame:
    print("\n=== [5/5] Single-Thread CPU CSR OOS Scalability (pbmc68k: 50k & 1M cells) ===", flush=True)
    ds = load_real_dataset("pbmc68k", load_counts=True)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
    x_csr_50k = sparse.csr_matrix(x_te)
    x_csr_1m = sparse.vstack([x_csr_50k] * 20, format="csr")
    cnt_csr_50k = sparse.csr_matrix(cnt_te)
    k = 16

    rows = []
    # 1. scManifold-NMF
    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
    fit_m = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **BASE_PARAMS)
    _ = infer_sparse_csr_cpu(fit_m, x_csr_50k[:1000], n_repeats=1)
    r50 = infer_sparse_csr_cpu(fit_m, x_csr_50k, n_repeats=5)
    r1m = infer_sparse_csr_cpu(fit_m, x_csr_1m, n_repeats=3)
    rows.append({"model": "scManifold-NMF", "n_50k_median_s": round(r50["median_s"], 4), "n_50k_iqr_s": round(r50["iqr_s"], 4),
                 "n_1m_median_s": round(r1m["median_s"], 4), "n_1m_iqr_s": round(r1m["iqr_s"], 4)})

    # 2. scPNMF
    fit_p = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=42, device=DEV)
    p50 = infer_scpnmf_cpu_csr(x_csr_50k, fit_p, n_repeats=5)
    p1m = infer_scpnmf_cpu_csr(x_csr_1m, fit_p, n_repeats=3)
    rows.append({"model": "scPNMF", "n_50k_median_s": round(p50["median_s"], 4), "n_50k_iqr_s": round(p50["iqr_s"], 4),
                 "n_1m_median_s": round(p1m["median_s"], 4), "n_1m_iqr_s": round(p1m["iqr_s"], 4)})

    # 3. NMF-CD
    fit_cd = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=42)
    _ = fit_cd["nmf"].transform(x_csr_50k[:500])
    t50, t1m = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        fit_cd["nmf"].transform(x_csr_50k)
        t50.append(time.perf_counter() - t0)
    for _ in range(3):
        t0 = time.perf_counter()
        fit_cd["nmf"].transform(x_csr_1m)
        t1m.append(time.perf_counter() - t0)
    rows.append({
        "model": "NMF-CD",
        "n_50k_median_s": round(float(np.median(t50)), 4),
        "n_50k_iqr_s": round(float(np.percentile(t50, 75) - np.percentile(t50, 25)), 4),
        "n_1m_median_s": round(float(np.median(t1m)), 4),
        "n_1m_iqr_s": round(float(np.percentile(t1m, 75) - np.percentile(t1m, 25)), 4),
    })

    # 4. GNMF (Fixed-H 300-step NNLS)
    fit_g = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=42, device=DEV)
    g50 = infer_nnls_cpu_csr(x_csr_50k, fit_g["h_raw"], steps=300, n_repeats=5)
    g1m = infer_nnls_cpu_csr(x_csr_1m, fit_g["h_raw"], steps=300, n_repeats=3)
    rows.append({"model": "GNMF (Fixed-H NNLS)", "n_50k_median_s": round(g50["median_s"], 4), "n_50k_iqr_s": round(g50["iqr_s"], 4),
                 "n_1m_median_s": round(g1m["median_s"], 4), "n_1m_iqr_s": round(g1m["iqr_s"], 4)})

    # 5. LDVAE (scvi-tools LinearSCVI CPU neural encoder on 50k; 1M linear scale = 20 x 50k or direct)
    fit_ld = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=42, device=DEV)
    l50 = infer_ldvae_cpu_csr(cnt_csr_50k, fit_ld, n_repeats=5, batch_size=4096)
    cnt_csr_1m = sparse.vstack([cnt_csr_50k] * 20, format="csr")
    l1m = infer_ldvae_cpu_csr(cnt_csr_1m, fit_ld, n_repeats=3, batch_size=4096)
    rows.append({"model": "LDVAE (Neural Encoder)", "n_50k_median_s": round(l50["median_s"], 4), "n_50k_iqr_s": round(l50["iqr_s"], 4),
                 "n_1m_median_s": round(l1m["median_s"], 4), "n_1m_iqr_s": round(l1m["iqr_s"], 4)})

    df = pd.DataFrame(rows)
    base_1m = float(df.loc[df["model"] == "scManifold-NMF", "n_1m_median_s"].iloc[0])
    df["speedup_vs_ours"] = (df["n_1m_median_s"] / max(base_1m, 1e-6)).round(2)
    df.to_csv(OUT_DIR / "scalability_csr_cpu.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    if "--only-fair-and-scale" in sys.argv:
        run_dual_protocol_fairness_audit()
        run_csr_scalability()
    else:
        run_structural_ablation()
        run_kkt_depth_sweep()
        run_rank_selection_guide()
        run_dual_protocol_fairness_audit()
        run_csr_scalability()
    print("\n[DONE] All ablations, audits, and scalability benchmarks saved to results/", flush=True)
