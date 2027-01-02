"""Publication-grade scaling, 68k baseline parity, CSR latency, and rank-K sensitivity benchmarks.

Produces four auditable CSV tables under results/study/:
  1. audit_pbmc68k_5s.csv            -- 5-seed scResNMF scaling, geometry, accuracy, and 50k/68k CSR latency.
  2. audit_pbmc68k_baselines.csv     -- 5-seed matched-split Zheng 68k comparison (scResNMF vs scPNMF, PCA, GNMF, NMF-CD)
                                        including single-pass CSR CPU vs iterative CPU/GPU 50k query latency.
  3. audit_rank_k_pancreas_val_5s.csv -- 5-seed rank K in {6,8,10,12,16,20,24} sensitivity on Pancreas validation.
  4. audit_csr_latency.csv           -- Warmed-up single-pass sparse CSR CPU query latency across all 6 cohorts.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "study"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scresnmf import ScResNMF
from benchmarks.jbhi.baselines import (
    fit_gnmf_baseline,
    fit_nmf_cd_baseline,
    fit_pca_baseline,
    fit_scpnmf_baseline,
    infer_gnmf_oos,
    infer_nmf_cd_oos,
    infer_pca_oos,
    solve_nnls_fixed_h_gpu,
)
from benchmarks.jbhi.data import load_real_dataset
from benchmarks.jbhi.metrics import (
    CachedDiffusionEvaluator,
    CachedManifoldEvaluator,
    h_intrinsic_summary,
    hvg_cosine_ref,
    marker_specificity_continuous,
    rare_celltype_recall_summary,
    reference_pca_coords,
    row_l2,
    stability_multik,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42, 43, 44, 45, 46)
REAL_RANKS = {
    "pancreas": 10,
    "pancreas_e12_e15": 12,
    "bonemarrow": 12,
    "paul15": 12,
    "embryoid_body": 14,
}


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _bench_fn_ms(fn, n_warmup: int = 2, n_rep: int = 10) -> float:
    for _ in range(n_warmup):
        _ = fn()
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        _ = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def _bench_csr_latency(model: ScResNMF, x_csr: sparse.csr_matrix, n_warmup: int = 3, n_rep: int = 20) -> tuple[float, float]:
    """Return (median_ms, us_per_cell) for warmed-up single-pass CSR CPU transform."""
    med_ms = _bench_fn_ms(lambda: model.transform(x_csr), n_warmup=n_warmup, n_rep=n_rep)
    us_per_cell = (med_ms * 1000.0) / max(x_csr.shape[0], 1)
    return med_ms, us_per_cell


def _chunked_mse(c_te: np.ndarray, h_raw: np.ndarray, x_te: np.ndarray) -> float:
    sq_sum = 0.0
    for s0 in range(0, len(x_te), 5000):
        s1 = min(s0 + 5000, len(x_te))
        diff = c_te[s0:s1] @ h_raw - x_te[s0:s1]
        sq_sum += float(np.sum(diff * diff, dtype=np.float64))
    return sq_sum / float(x_te.size)


def audit_pbmc68k() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("=== AUDIT 1: Zheng 68k PBMC (5 seeds + matched published baselines) ===", flush=True)
    pdir = ROOT / "data" / "pbmc68k"
    adata = ad.read_h5ad(pdir / "model_input.h5ad")
    split_df = pd.read_csv(pdir / "split_manifest.csv").set_index("cell_id").loc[adata.obs_names]
    lbl_df = pd.read_csv(pdir / "labels_for_evaluation.csv").set_index("cell_id").loc[adata.obs_names]

    sp = split_df["split"].astype(str).values
    y_all = lbl_df["cell_type"].astype(str).values
    g_names = np.asarray(adata.var_names.astype(str).tolist(), dtype=object)
    x_csr_all = adata.X.tocsr().astype(np.float32)

    tr = sp == "train"
    te = sp == "test"
    x_tr_csr = x_csr_all[tr]
    x_te_csr = x_csr_all[te]
    x_tr = x_tr_csr.toarray().astype(np.float32)
    x_te = x_te_csr.toarray().astype(np.float32)
    y_tr, y_te = y_all[tr], y_all[te]

    ev_hvg = CachedManifoldEvaluator(hvg_cosine_ref(x_tr, x_te), labels_ref=y_te, max_sub=1500, seed=42)
    ev_pca = CachedManifoldEvaluator(reference_pca_coords(x_tr, x_te, 30, 42)[1], labels_ref=y_te, max_sub=1500, seed=42)

    rows, base_rows = [], []
    h_runs_by_model: dict[str, list[np.ndarray]] = {m: [] for m in ("scResNMF", "scPNMF", "PCA", "GNMF", "NMF-CD")}
    lat_row = None
    k_dim = 12

    for sd in SEEDS:
        # 1. scResNMF
        _cleanup()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model = ScResNMF(n_components=k_dim, seed=sd, device=DEV).fit(x_tr)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fit_sec = time.perf_counter() - t0
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else float("nan")

        c_tr = model.transform(x_tr_csr)
        c_te = model.transform(x_te_csr)
        h_raw = model.components_
        h_bar = h_raw / np.maximum(h_raw.sum(axis=1, keepdims=True), 1e-12)
        h_runs_by_model["scResNMF"].append(h_bar)

        gh = ev_hvg.evaluate(row_l2(c_te), compute_trust=False, compute_spearman=True, compute_multi_k=False)
        gp = ev_pca.evaluate(row_l2(c_te), compute_trust=False, compute_spearman=True, compute_multi_k=False)
        rr = rare_celltype_recall_summary(row_l2(c_tr), row_l2(c_te), y_tr, y_te, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
        hi = h_intrinsic_summary(h_bar, g_names)
        test_mse = _chunked_mse(c_te, h_raw, x_te)

        ms_50k, _ = _bench_csr_latency(model, x_te_csr)
        ms_68k, us_68k = _bench_csr_latency(model, x_csr_all)
        max_diff = float(np.max(np.abs(model.transform(x_te[:2000]) - c_te[:2000])))
        assert max_diff < 1e-5, f"CSR vs dense mismatch on PBMC68k: {max_diff}"

        dead = int(np.sum((c_tr.sum(axis=0) <= 1e-12) | (h_raw.sum(axis=1) <= 1e-10)))
        zero_te = int(np.sum(c_te.sum(axis=1) <= 1e-12))

        if sd == 42:
            import umap

            u_68k = umap.UMAP(
                n_neighbors=15, min_dist=0.35, metric="euclidean", random_state=42
            ).fit_transform(row_l2(c_te)).astype(np.float32)
            viz_dir = OUT_DIR / "viz_cache"
            viz_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                viz_dir / "fig5_pbmc68k_cache.npz",
                pbmc68k__scResNMF__umap2d=u_68k,
                pbmc68k__y_te=np.asarray(y_te, dtype=np.str_),
                pbmc68k__csr_50k_ms=np.float32(ms_50k),
                pbmc68k__csr_68k_ms=np.float32(ms_68k),
            )
            lat_row = dict(
                dataset="pbmc68k_full",
                n_query=int(x_csr_all.shape[0]),
                n_genes=int(x_csr_all.shape[1]),
                k_dim=k_dim,
                nnz_frac=round(float(x_csr_all.nnz / (x_csr_all.shape[0] * x_csr_all.shape[1])), 4),
                csr_ms_median=round(ms_68k, 3),
                us_per_cell=round(us_68k, 3),
                max_dense_csr_diff=float(f"{max_diff:.2e}"),
            )

        rows.append(dict(
            seed=sd, n_train=int(len(x_tr)), n_test=int(len(x_te)), k_dim=k_dim,
            fit_sec=round(fit_sec, 3), peak_vram_mb=round(peak_mb, 1),
            csr_50k_ms=round(ms_50k, 3), csr_68k_ms=round(ms_68k, 3), us_per_cell_68k=round(us_68k, 3),
            hvg_demap=gh["geodesic_spearman"], pca30_demap=gp["geodesic_spearman"], knn_15=gh["knn_pres"],
            celltype_acc=rr["celltype_acc"], celltype_macro_f1=rr["celltype_macro_f1"],
            rare_recall=rr["rare_recall"], rare_f1=rr["rare_f1"], test_mse=round(test_mse, 5),
            offdiag_cos=hi["offdiag_cos"], hoyer=hi["hoyer"], dead=dead, zero_te=zero_te,
        ))
        base_rows.append(dict(
            seed=sd, model="scResNMF", query_mode="Single-pass CSR CPU",
            fit_sec=round(fit_sec, 3), query_50k_cpu_ms=round(ms_50k, 2), query_50k_gpu_ms=float("nan"),
            hvg_demap=gh["geodesic_spearman"], pca30_demap=gp["geodesic_spearman"], knn_15=gh["knn_pres"],
            celltype_acc=rr["celltype_acc"], celltype_macro_f1=rr["celltype_macro_f1"],
            rare_recall=rr["rare_recall"], rare_f1=rr["rare_f1"], test_mse=round(test_mse, 5),
            offdiag_cos=hi["offdiag_cos"], hoyer=hi["hoyer"],
        ))
        print(
            f"  [scResNMF] seed={sd} fit={fit_sec:.2f}s vram={peak_mb:.1f}MB "
            f"50k_csr={ms_50k:.1f}ms pca30={gp['geodesic_spearman']:.4f} "
            f"acc={rr['celltype_acc']:.4f} rare_f1={rr['rare_f1']:.4f} off={hi['offdiag_cos']:.4f}",
            flush=True,
        )
        del model, c_tr, c_te
        _cleanup()

        # 2. scPNMF (published single-pass projective NMF baseline)
        sp_fit = fit_scpnmf_baseline(x_tr, latent_dim=k_dim, seed=sd, device=DEV)
        w_sp = sp_fit["w_mat"]
        ms_sp = _bench_fn_ms(lambda: np.maximum(np.asarray(x_te_csr @ w_sp, dtype=np.float32), 0.0), n_warmup=2, n_rep=15)
        c_tr_sp = row_l2(sp_fit["c_bar"])
        c_te_sp_raw = np.maximum(np.asarray(x_te_csr @ w_sp, dtype=np.float32), 0.0)
        c_te_sp = row_l2(c_te_sp_raw)
        h_runs_by_model["scPNMF"].append(sp_fit["h_bar"])
        gh_sp = ev_hvg.evaluate(c_te_sp, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        gp_sp = ev_pca.evaluate(c_te_sp, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        rr_sp = rare_celltype_recall_summary(c_tr_sp, c_te_sp, y_tr, y_te, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
        hi_sp = h_intrinsic_summary(sp_fit["h_bar"], g_names)
        mse_sp = _chunked_mse(c_te_sp_raw, sp_fit["h_raw"], x_te)
        base_rows.append(dict(
            seed=sd, model="scPNMF", query_mode="Single-pass CSR CPU",
            fit_sec=sp_fit["elapsed_seconds"], query_50k_cpu_ms=round(ms_sp, 2), query_50k_gpu_ms=float("nan"),
            hvg_demap=gh_sp["geodesic_spearman"], pca30_demap=gp_sp["geodesic_spearman"], knn_15=gh_sp["knn_pres"],
            celltype_acc=rr_sp["celltype_acc"], celltype_macro_f1=rr_sp["celltype_macro_f1"],
            rare_recall=rr_sp["rare_recall"], rare_f1=rr_sp["rare_f1"], test_mse=round(mse_sp, 5),
            offdiag_cos=hi_sp["offdiag_cos"], hoyer=hi_sp["hoyer"],
        ))
        del sp_fit, c_tr_sp, c_te_sp_raw, c_te_sp
        _cleanup()

        # 3. PCA (unconstrained linear reference)
        pca_fit = fit_pca_baseline(x_tr, latent_dim=k_dim, seed=sd)
        ms_pca = _bench_fn_ms(lambda: pca_fit["pca"].transform(x_te), n_warmup=1, n_rep=5)
        c_tr_p = row_l2(pca_fit["c_bar"])
        c_te_p_raw = infer_pca_oos(pca_fit, x_te)["c_bar"]
        c_te_p = row_l2(c_te_p_raw)
        h_runs_by_model["PCA"].append(pca_fit["h_bar"])
        gh_p = ev_hvg.evaluate(c_te_p, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        gp_p = ev_pca.evaluate(c_te_p, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        rr_p = rare_celltype_recall_summary(c_tr_p, c_te_p, y_tr, y_te, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
        # Exact chunked PCA reconstruction error
        mu_p = pca_fit["pca"].mean_.astype(np.float32)
        comp_p = pca_fit["pca"].components_.astype(np.float32)
        sq_p = 0.0
        for s0 in range(0, len(x_te), 5000):
            s1 = min(s0 + 5000, len(x_te))
            diff = (c_te_p_raw[s0:s1] @ comp_p + mu_p) - x_te[s0:s1]
            sq_p += float(np.sum(diff * diff, dtype=np.float64))
        mse_p = sq_p / float(x_te.size)
        base_rows.append(dict(
            seed=sd, model="PCA", query_mode="Single-pass dense CPU",
            fit_sec=pca_fit["elapsed_seconds"], query_50k_cpu_ms=round(ms_pca, 2), query_50k_gpu_ms=float("nan"),
            hvg_demap=gh_p["geodesic_spearman"], pca30_demap=gp_p["geodesic_spearman"], knn_15=gh_p["knn_pres"],
            celltype_acc=rr_p["celltype_acc"], celltype_macro_f1=rr_p["celltype_macro_f1"],
            rare_recall=rr_p["rare_recall"], rare_f1=rr_p["rare_f1"], test_mse=round(mse_p, 5),
            offdiag_cos=float("nan"), hoyer=float("nan"),
        ))
        del pca_fit, c_tr_p, c_te_p_raw, c_te_p
        _cleanup()

        # 4. GNMF (graph-regularized NMF + iterative NNLS OOS query)
        gn_fit = fit_gnmf_baseline(x_tr, latent_dim=k_dim, seed=sd, device=DEV)
        gn_gpu = infer_gnmf_oos(gn_fit, x_te, steps=300)
        ms_gn_gpu = gn_gpu["infer_seconds"] * 1000.0
        # Measure iterative NNLS on CPU once (seed 42) or per seed on 50k cells for exact apples-to-apples CPU query latency
        t_gcpu = time.perf_counter()
        _ = solve_nnls_fixed_h_gpu(x_te, gn_fit["h_raw"], steps=300, device="cpu")
        ms_gn_cpu = (time.perf_counter() - t_gcpu) * 1000.0
        c_tr_g = row_l2(gn_fit["c_bar"])
        c_te_g = row_l2(gn_gpu["c_bar"])
        h_runs_by_model["GNMF"].append(gn_fit["h_bar"])
        gh_g = ev_hvg.evaluate(c_te_g, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        gp_g = ev_pca.evaluate(c_te_g, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        rr_g = rare_celltype_recall_summary(c_tr_g, c_te_g, y_tr, y_te, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
        hi_g = h_intrinsic_summary(gn_fit["h_bar"], g_names)
        mse_g = _chunked_mse(gn_gpu["c_raw"], gn_fit["h_raw"], x_te)
        base_rows.append(dict(
            seed=sd, model="GNMF", query_mode="Iterative NNLS (300 steps)",
            fit_sec=gn_fit["elapsed_seconds"], query_50k_cpu_ms=round(ms_gn_cpu, 2), query_50k_gpu_ms=round(ms_gn_gpu, 2),
            hvg_demap=gh_g["geodesic_spearman"], pca30_demap=gp_g["geodesic_spearman"], knn_15=gh_g["knn_pres"],
            celltype_acc=rr_g["celltype_acc"], celltype_macro_f1=rr_g["celltype_macro_f1"],
            rare_recall=rr_g["rare_recall"], rare_f1=rr_g["rare_f1"], test_mse=round(mse_g, 5),
            offdiag_cos=hi_g["offdiag_cos"], hoyer=hi_g["hoyer"],
        ))
        del gn_fit, gn_gpu, c_tr_g, c_te_g
        _cleanup()

        # 5. NMF-CD (scikit-learn coordinate-descent NMF + iterative CD transform on CPU)
        nmf_fit = fit_nmf_cd_baseline(x_tr, latent_dim=k_dim, max_iter=300, seed=sd)
        nmf_te = infer_nmf_cd_oos(nmf_fit, x_te)
        ms_nmf_cpu = nmf_te["infer_seconds"] * 1000.0
        c_tr_n = row_l2(nmf_fit["c_bar"])
        c_te_n = row_l2(nmf_te["c_bar"])
        h_runs_by_model["NMF-CD"].append(nmf_fit["h_bar"])
        gh_n = ev_hvg.evaluate(c_te_n, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        gp_n = ev_pca.evaluate(c_te_n, compute_trust=False, compute_spearman=True, compute_multi_k=False)
        rr_n = rare_celltype_recall_summary(c_tr_n, c_te_n, y_tr, y_te, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
        hi_n = h_intrinsic_summary(nmf_fit["h_bar"], g_names)
        c_te_n_raw = nmf_fit["nmf"].transform(x_te_csr).astype(np.float32)
        mse_n = _chunked_mse(c_te_n_raw, nmf_fit["h_raw"], x_te)
        base_rows.append(dict(
            seed=sd, model="NMF-CD", query_mode="Iterative CD CPU",
            fit_sec=nmf_fit["elapsed_seconds"], query_50k_cpu_ms=round(ms_nmf_cpu, 2), query_50k_gpu_ms=float("nan"),
            hvg_demap=gh_n["geodesic_spearman"], pca30_demap=gp_n["geodesic_spearman"], knn_15=gh_n["knn_pres"],
            celltype_acc=rr_n["celltype_acc"], celltype_macro_f1=rr_n["celltype_macro_f1"],
            rare_recall=rr_n["rare_recall"], rare_f1=rr_n["rare_f1"], test_mse=round(mse_n, 5),
            offdiag_cos=hi_n["offdiag_cos"], hoyer=hi_n["hoyer"],
        ))
        print(
            f"  [Baselines] seed={sd} scPNMF={ms_sp:.1f}ms PCA={ms_pca:.1f}ms "
            f"GNMF_cpu={ms_gn_cpu:.0f}ms (gpu={ms_gn_gpu:.0f}ms) NMF-CD_cpu={ms_nmf_cpu:.0f}ms",
            flush=True,
        )
        del nmf_fit, nmf_te, c_tr_n, c_te_n, c_te_n_raw
        _cleanup()

    j50_map = {m: stability_multik(h_runs_by_model[m], ks=(20, 50, 100))["j50"] for m in h_runs_by_model}
    df = pd.DataFrame(rows)
    df["j50_5s"] = j50_map["scResNMF"]
    df.to_csv(OUT_DIR / "audit_pbmc68k_5s.csv", index=False)

    df_b = pd.DataFrame(base_rows)
    df_b["j50_5s"] = df_b["model"].map(j50_map)
    df_b.to_csv(OUT_DIR / "audit_pbmc68k_baselines.csv", index=False)
    print(f"  PBMC68k 5-seed J50={j50_map}", flush=True)
    return df, df_b, lat_row


def audit_rank_k_sensitivity() -> pd.DataFrame:
    print("\n=== AUDIT 2: Rank K sensitivity on Pancreas validation (5 seeds) ===", flush=True)
    ds = load_real_dataset("pancreas")
    sp = np.asarray(ds["split"])
    tr, va = sp == "train", sp == "validation"
    x_tr, x_va = ds["x_log1p"][tr], ds["x_log1p"][va]
    y_tr, y_va = ds["y_all"][tr], ds["y_all"][va]
    g_names = ds["gene_names"]

    ev_hvg = CachedManifoldEvaluator(hvg_cosine_ref(x_tr, x_va), labels_ref=y_va, max_sub=1500, seed=42)
    ev_pca = CachedManifoldEvaluator(reference_pca_coords(x_tr, x_va, 30, 42)[1], labels_ref=y_va, max_sub=1500, seed=42)
    ev_ph = CachedDiffusionEvaluator(x_tr, x_va, n_pcs=30, k_decay=5, alpha=40.0, t_max=30, max_sub=1500, seed=42)

    rows = []
    for k_dim in (6, 8, 10, 12, 16, 20, 24):
        h_runs = []
        sub_rows = []
        for sd in SEEDS:
            t0 = time.perf_counter()
            model = ScResNMF(n_components=k_dim, seed=sd, device=DEV).fit(x_tr)
            fit_sec = time.perf_counter() - t0
            c_tr = model.transform(x_tr)
            c_va = model.transform(x_va)
            h_raw = model.components_
            h_bar = h_raw / np.maximum(h_raw.sum(axis=1, keepdims=True), 1e-12)
            h_runs.append(h_bar)

            gh = ev_hvg.evaluate(row_l2(c_va), compute_trust=False, compute_spearman=True, compute_multi_k=False)
            gp = ev_pca.evaluate(row_l2(c_va), compute_trust=False, compute_spearman=True, compute_multi_k=False)
            gph = ev_ph.evaluate(row_l2(c_va))
            rr = rare_celltype_recall_summary(row_l2(c_tr), row_l2(c_va), y_tr, y_va, y_full_for_freq=y_tr)
            hi = h_intrinsic_summary(h_bar, g_names)
            ms = marker_specificity_continuous(h_bar, g_names, "pancreas")
            val_mse = float(np.mean((c_va @ h_raw - x_va) ** 2))
            dead = int(np.sum((c_tr.sum(axis=0) <= 1e-12) | (h_raw.sum(axis=1) <= 1e-10)))
            sub_rows.append(dict(
                k_dim=k_dim, seed=sd,
                pca30_demap=gp["geodesic_spearman"], phate_demap=gph["diff_demap"],
                hvg_demap=gh["geodesic_spearman"], knn_15=gh["knn_pres"],
                rare_recall=rr["rare_recall"], rare_f1=rr["rare_f1"],
                val_mse=round(val_mse, 5), offdiag_cos=hi["offdiag_cos"], hoyer=hi["hoyer"],
                marker_share=ms["mean_max_share"], marker_tau=ms["mean_tau"],
                dead=dead, fit_sec=round(fit_sec, 3),
            ))
            del model
            _cleanup()
        st = stability_multik(h_runs, ks=(20, 50, 100))
        for r in sub_rows:
            r["j50"] = st["j50"]
            rows.append(r)
        m = pd.DataFrame(sub_rows).mean(numeric_only=True)
        print(
            f"  K={k_dim:2d}: pca30={m['pca30_demap']:.4f} phate={m['phate_demap']:.4f} "
            f"rare_f1={m['rare_f1']:.4f} mse={m['val_mse']:.4f} off={m['offdiag_cos']:.4f} "
            f"mkr={m['marker_share']:.4f} j50={st['j50']:.4f} dead={int(sum(r['dead'] for r in sub_rows))}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "audit_rank_k_pancreas_val_5s.csv", index=False)
    return df


def audit_csr_latency_all(pbmc_lat_row: dict) -> pd.DataFrame:
    print("\n=== AUDIT 3: Single-Pass CSR Query Latency Across All 6 Cohorts ===", flush=True)
    rows = []
    for dsn, k_dim in REAL_RANKS.items():
        ds = load_real_dataset(dsn)
        sp = np.asarray(ds["split"])
        x_tr = ds["x_log1p"][sp == "train"]
        x_te = ds["x_log1p"][sp == "test"]
        model = ScResNMF(n_components=k_dim, seed=42, device=DEV).fit(x_tr)
        x_te_csr = sparse.csr_matrix(x_te)
        med_ms, us_pc = _bench_csr_latency(model, x_te_csr)
        max_diff = float(np.max(np.abs(model.transform(x_te) - model.transform(x_te_csr))))
        assert max_diff < 1e-5
        rows.append(dict(
            dataset=dsn, n_query=int(x_te_csr.shape[0]), n_genes=int(x_te_csr.shape[1]),
            k_dim=k_dim, nnz_frac=round(float(x_te_csr.nnz / (x_te_csr.shape[0] * x_te_csr.shape[1])), 4),
            csr_ms_median=round(med_ms, 3), us_per_cell=round(us_pc, 3),
            max_dense_csr_diff=float(f"{max_diff:.2e}"),
        ))
        print(f"  {dsn:18s} n={x_te_csr.shape[0]:5d} K={k_dim:2d} csr={med_ms:6.2f}ms ({us_pc:.2f} us/cell)", flush=True)
        del model
        _cleanup()
    rows.append(pbmc_lat_row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "audit_csr_latency.csv", index=False)
    return df


def main() -> None:
    t0 = time.perf_counter()
    df_pbmc, df_base, lat_pbmc = audit_pbmc68k()
    df_k = audit_rank_k_sensitivity()
    df_lat = audit_csr_latency_all(lat_pbmc)
    print("\n=== PBMC 68K 5-SEED BASELINE COMPARISON ===")
    print(
        df_base.groupby("model")[
            ["fit_sec", "query_50k_cpu_ms", "query_50k_gpu_ms", "hvg_demap", "pca30_demap", "celltype_acc", "rare_f1", "offdiag_cos", "hoyer", "test_mse", "j50_5s"]
        ].mean().round(4).to_string()
    )
    print("\n=== RANK-K SENSITIVITY SUMMARY (PANCREAS VAL, 5 SEEDS) ===")
    print(df_k.groupby("k_dim")[["pca30_demap", "phate_demap", "rare_f1", "val_mse", "offdiag_cos", "marker_share", "j50", "dead"]].mean().round(4).to_string())
    print("\n=== CSR LATENCY SUMMARY ===")
    print(df_lat.to_string(index=False))
    print(f"\nTotal polish audits elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
