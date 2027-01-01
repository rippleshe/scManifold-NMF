"""Evaluation functions adapted from scCavNMF Stage 1–3. See LICENSE."""
from __future__ import annotations

import gc
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import RidgeCV
import os
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA as SkPCA
from sklearn.manifold import MDS

ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_THREADS = min(14, max(4, (os.cpu_count() or 8) - 2))
SIM_SEEDS = (100, 101, 102, 103, 104)
REAL_SEEDS = (42, 43, 44, 45, 46)

# Read-only raw full-gene paths (override via SCCAVNMF_RAW_DATA_DIR if stored externally)
RAW_DATA_ROOT = Path(os.environ.get("SCCAVNMF_RAW_DATA_DIR", str(ROOT / "data" / "jbhi" / "_raw")))
RAW_PANCREAS_E15 = ROOT / "data" / "_cache" / "endocrinogenesis_day15.h5ad"
RAW_GSE132188 = ROOT / "data" / "pancreas_e12_e15" / "full_raw_counts.h5ad"
RAW_EB = RAW_DATA_ROOT / "embryoid_body.h5ad"
def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _global_pearson(x_true: np.ndarray, x_hat: np.ndarray) -> float:
    a = np.asarray(x_true, dtype=np.float64).ravel()
    b = np.asarray(x_hat, dtype=np.float64).ravel()
    ac, bc = a - a.mean(), b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0


def _mds_align(u: np.ndarray, g_ref: np.ndarray, seed: int = 42) -> np.ndarray:
    us = u.astype(np.float64)
    p2 = SkPCA(n_components=2, random_state=seed).fit_transform(us)
    y2 = MDS(n_components=2, metric=True, n_init=1, max_iter=350, random_state=seed, normalized_stress="auto").fit_transform(us, init=p2)
    yc = y2 - y2.mean(axis=0, keepdims=True)
    gc_ = g_ref - g_ref.mean(axis=0, keepdims=True)
    uu, _, vt = np.linalg.svd(yc.T @ gc_, full_matrices=False)
    return (yc @ (uu @ vt)).astype(np.float32)


def _orient_lr(xy: np.ndarray, tv: np.ndarray) -> np.ndarray:
    xc = xy - xy.mean(axis=0, keepdims=True)
    v = (xc * (tv - tv.mean())[:, None]).sum(axis=0)
    ang = float(np.arctan2(v[1], v[0]))
    ca, sa = np.cos(-ang), np.sin(-ang)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    return (xc @ rot.T).astype(np.float32)


def _empirical_distance_curve(gx_raw: np.ndarray, dy_raw: np.ndarray, n_grid: int = 72) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact empirical median/IQR distance curves (zero density squaring) + 2D density."""
    gx = np.clip(gx_raw / max(float(np.percentile(gx_raw, 99.5)), 1e-8), 0.0, 1.0)
    dy = np.clip(dy_raw / max(float(np.percentile(dy_raw, 99.5)), 1e-8), 0.0, 1.0)
    hist, _, _ = np.histogram2d(gx, dy, bins=n_grid, range=[[0.0, 1.0], [0.0, 1.0]])
    dens = gaussian_filter(np.log1p(hist.T), sigma=1.3).astype(np.float32)
    dmax = float(np.percentile(dens, 99.5))
    if dmax > 1e-8:
        dens = np.clip(dens / dmax, 0.0, 1.0)

    edges = np.linspace(0.05, 0.95, 25)
    bx, by, b25, b75 = [], [], [], []
    for x0, x1 in zip(edges[:-1], edges[1:]):
        m = (gx >= x0) & (gx < x1)
        if int(m.sum()) >= 30:
            vals = dy[m]
            bx.append(0.5 * (x0 + x1))
            by.append(float(np.median(vals)))
            b25.append(float(np.percentile(vals, 25)))
            b75.append(float(np.percentile(vals, 75)))
    return (
        dens,
        np.asarray(bx, dtype=np.float32),
        np.asarray(by, dtype=np.float32),
        np.asarray(b25, dtype=np.float32),
        np.asarray(b75, dtype=np.float32),
    )


def _gap_knn(ref_all: np.ndarray, emb_all: np.ndarray, gap_mask: np.ndarray, k: int = 15) -> float:
    gap_idx = np.where(gap_mask)[0]
    nn_t = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(ref_all).kneighbors(ref_all[gap_idx], return_distance=False)[:, 1:]
    nn_p = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(emb_all).kneighbors(emb_all[gap_idx], return_distance=False)[:, 1:]
    return float(np.mean([len(set(a.tolist()).intersection(b.tolist())) / float(k) for a, b in zip(nn_t, nn_p)]))


def _gap_global_r2(c_tr: np.ndarray, c_gap: np.ndarray, geom_tr: np.ndarray, geom_gap: np.ndarray, geom_all: np.ndarray) -> float:
    reg = RidgeCV(alphas=np.logspace(-4, 2, 19)).fit(c_tr, geom_tr)
    pred = reg.predict(c_gap)
    mse_gap = float(np.mean(np.sum((geom_gap - pred) ** 2, axis=1)))
    var_full = float(np.mean(np.sum((geom_all - geom_all.mean(axis=0, keepdims=True)) ** 2, axis=1)))
    return float(1.0 - mse_gap / max(var_full, 1e-12))


def _zero_leakage_hvg_split(cnt_full: sparse.spmatrix | np.ndarray, gene_names_full: np.ndarray, gap_mask: np.ndarray, n_hvgs: int = 2000):
    """Strictly split-isolated HVG selection: filter & select 2,000 HVGs ONLY on ~gap_mask training cells."""
    tr_m = ~np.asarray(gap_mask, dtype=bool)
    cnt_csr = cnt_full.tocsr().astype(np.float32, copy=False) if sparse.issparse(cnt_full) else sparse.csr_matrix(np.asarray(cnt_full, dtype=np.float32))
    cnt_tr_all = cnt_csr[tr_m]
    nnz = np.asarray((cnt_tr_all > 0).sum(axis=0)).ravel()
    keep_g = nnz >= 10
    ad_tr = ad.AnnData(X=cnt_tr_all[:, keep_g].copy())
    ad_tr.var_names = pd.Index(gene_names_full[keep_g].astype(str))
    try:
        sc.pp.highly_variable_genes(ad_tr, flavor="seurat_v3", n_top_genes=min(n_hvgs, ad_tr.n_vars), inplace=True)
    except Exception:
        sc.pp.normalize_total(ad_tr, target_sum=1e4)
        sc.pp.log1p(ad_tr)
        sc.pp.highly_variable_genes(ad_tr, flavor="seurat", n_top_genes=min(n_hvgs, ad_tr.n_vars), inplace=True)
    hvg_names = ad_tr.var_names[ad_tr.var["highly_variable"].values].to_numpy(dtype=str)
    g_map = {str(g): i for i, g in enumerate(gene_names_full.astype(str))}
    hvg_idx = np.asarray([g_map[g] for g in hvg_names], dtype=np.int64)

    # Library-size normalize on ALL genes (cell-wise independent operation -> zero cross-cell leakage!)
    lib_all = np.maximum(np.asarray(cnt_csr.sum(axis=1)).ravel().astype(np.float64), 1.0)
    cnt_sub = cnt_csr[:, hvg_idx].toarray().astype(np.float32)
    x_log_all = np.log1p(cnt_sub * (1e4 / lib_all[:, None]).astype(np.float32)).astype(np.float32)
    return x_log_all, cnt_sub, hvg_names


def _load_full_raw_real_for_gaps(name: str) -> tuple[sparse.csr_matrix, np.ndarray, pd.DataFrame]:
    """Read-only loader of full-gene raw UMI counts matching exact evaluation cell IDs."""
    if name == "pancreas":
        a = ad.read_h5ad(RAW_PANCREAS_E15)
        lbl = pd.read_csv(ROOT / "data" / "jbhi" / "pancreas" / "labels_for_evaluation.csv")
        a.obs_names_make_unique(); a.var_names_make_unique()
        a = a[lbl["cell_id"].astype(str).values, :]
        cnt = sparse.csr_matrix(a.X, dtype=np.float32)
        return cnt, a.var_names.to_numpy(dtype=str), lbl
    if name == "gse132188":
        a = ad.read_h5ad(RAW_GSE132188)
        lbl = pd.read_csv(ROOT / "data" / "jbhi" / "pancreas_e12_e15" / "labels_for_evaluation.csv")
        a.obs_names_make_unique(); a.var_names_make_unique()
        a = a[lbl["cell_id"].astype(str).values, :]
        cnt = sparse.csr_matrix(a.X, dtype=np.float32)
        return cnt, a.var_names.to_numpy(dtype=str), lbl
    if name == "embryoid_body":
        lbl = pd.read_csv(ROOT / "data" / "jbhi" / "embryoid_body" / "labels_for_evaluation.csv")
        src = ad.read_h5ad(RAW_EB, backed="r")
        try:
            obs_idx = pd.Index(src.obs_names.astype(str))
            sel = obs_idx.get_indexer(lbl["cell_id"].astype(str).values)
            assert (sel >= 0).all(), "Missing cell_ids in raw embryoid_body.h5ad"
            order_s = np.argsort(sel)
            inv_order = np.argsort(order_s)
            a = src[sel[order_s], :].to_memory()[inv_order, :].copy()
        finally:
            src.file.close()
        a.var_names_make_unique()
        x_csr = sparse.csr_matrix(a.X, dtype=np.float32)
        tc = a.obs["total_counts"].values.astype(np.float64)
        expm1_d = np.expm1(x_csr.data.astype(np.float64))
        row_idx = np.repeat(np.arange(x_csr.shape[0]), np.diff(x_csr.indptr))
        raw_int = np.rint(expm1_d * (tc[row_idx] / 1e4)).astype(np.float32)
        cnt = sparse.csr_matrix((raw_int, x_csr.indices.copy(), x_csr.indptr.copy()), shape=x_csr.shape)
        return cnt, a.var_names.to_numpy(dtype=str), lbl
    raise ValueError(name)



def _match_dict(h_ref: np.ndarray, h_cand: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    a = np.maximum(np.asarray(h_ref, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(h_cand, dtype=np.float64), 0.0)
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    sim = an @ bn.T
    ri, ci = linear_sum_assignment(-sim)
    sim_ord = sim[np.ix_(ri, ci)]
    diag = np.diag(sim_ord)
    off_mask = ~np.eye(sim_ord.shape[0], dtype=bool)
    off_mean = float(sim_ord[off_mask].mean()) if sim_ord.shape[0] > 1 else 0.0
    contrast = float(diag.mean() / max(off_mean, 1e-8))
    j50s = []
    for ii, jj in zip(ri, ci):
        sa = set(np.argsort(a[ii])[-50:].tolist())
        sb = set(np.argsort(b[jj])[-50:].tolist())
        j50s.append(len(sa & sb) / max(len(sa | sb), 1))
    return float(diag.mean()), float(diag.min()), float(np.mean(j50s)), contrast, sim_ord.astype(np.float32)
