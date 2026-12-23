"""Zero-PCA 2-pass self-denoised Pearson-cosine cell graph & spatial dispersion statistics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class GraphBundle:
    """Precomputed training-only cell manifold graph and denoised gene statistics."""

    s_hat: sparse.csr_matrix
    sx_np: np.ndarray
    x_tilde: np.ndarray
    nbr_i: np.ndarray
    nbr_w: np.ndarray
    r_disp: np.ndarray
    basal_cap: np.ndarray
    lm_idx: np.ndarray | None = None
    iu_r: np.ndarray | None = None
    iu_c: np.ndarray | None = None
    gd_fin: np.ndarray | None = None


def _knn_shat_from_coords(
    coords: np.ndarray,
    k_nbr: int = 15,
    device: str | None = None,
) -> sparse.csr_matrix:
    """Build symmetric locally-scaled Gaussian affinity matrix S_hat = D^{-1/2} W D^{-1/2}."""
    n_cells = coords.shape[0]
    k_eff = min(k_nbr, max(1, n_cells - 1))

    use_gpu = (
        device is not None
        and str(device).startswith("cuda")
        and torch.cuda.is_available()
        and n_cells <= 80_000
    )
    if use_gpu:
        dev = torch.device(device)
        cu = torch.as_tensor(coords, dtype=torch.float32, device=dev)
        cu_t = cu.T.contiguous()
        nbr_d = np.empty((n_cells, k_eff), dtype=np.float32)
        nbr_i_raw = np.empty((n_cells, k_eff), dtype=np.int64)
        chunk = 2048
        with torch.no_grad():
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                sim = cu[s:e] @ cu_t
                row_ids = torch.arange(s, e, device=dev)
                sim[torch.arange(e - s, device=dev), row_ids] = -2.0
                top_sim, top_idx = torch.topk(sim, k=k_eff, dim=1, largest=True, sorted=True)
                nbr_d[s:e] = torch.sqrt((2.0 - 2.0 * top_sim).clamp_min(0.0)).cpu().numpy()
                nbr_i_raw[s:e] = top_idx.cpu().numpy()
        del cu, cu_t
    else:
        nn_fit = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(coords)
        dists, idx = nn_fit.kneighbors(coords)
        nbr_d, nbr_i_raw = dists[:, 1:], idx[:, 1:]

    sigma = np.maximum(nbr_d[:, -1], 1e-4)
    sig_j = sigma[nbr_i_raw]
    w_vals = np.exp(-(nbr_d ** 2) / np.maximum(sigma[:, None] * sig_j, 1e-8)).ravel()
    rows = np.repeat(np.arange(n_cells), k_eff)
    cols = nbr_i_raw.ravel()

    w_sp = sparse.csr_matrix((w_vals.astype(np.float64), (rows, cols)), shape=(n_cells, n_cells))
    w_sym = 0.5 * (w_sp + w_sp.T)
    w_sym.setdiag(0.0)
    w_sym.eliminate_zeros()

    deg_raw = np.maximum(np.asarray(w_sym.sum(axis=1)).ravel(), 1e-12)
    d_inv_sqrt = sparse.diags(1.0 / np.sqrt(deg_raw))
    return (d_inv_sqrt @ w_sym @ d_inv_sqrt).tocsr().astype(np.float32)


def _compute_landmark_geodesics(
    s_csr: sparse.csr_matrix,
    x_tilde: np.ndarray,
    k_nbr: int,
    n_lm: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optional landmark shortest-path geodesic distances for ablation comparison."""
    n_cells = x_tilde.shape[0]
    rng = np.random.default_rng(seed)
    m_lm = min(n_lm, n_cells)
    lm_idx = np.sort(rng.choice(n_cells, size=m_lm, replace=False)) if n_cells > m_lm else np.arange(n_cells)
    iu_r, iu_c = np.triu_indices(m_lm, k=1)

    rows_e, cols_e = s_csr.nonzero()
    elen = np.sqrt(np.maximum(np.sum((x_tilde[rows_e] - x_tilde[cols_e]) ** 2, axis=1), 1e-6)).astype(np.float32)
    g_len = sparse.csr_matrix((elen, (rows_e, cols_e)), shape=(n_cells, n_cells))
    g_len = 0.5 * (g_len + g_len.T)
    gd_vec = shortest_path(g_len, directed=False, indices=lm_idx)[:, lm_idx][iu_r, iu_c]
    fin = np.isfinite(gd_vec)

    if fin.mean() < 0.80:
        m_sk = min(3072, n_cells)
        pool = np.setdiff1d(np.arange(n_cells), lm_idx, assume_unique=True)
        extra = rng.choice(pool, size=max(0, m_sk - m_lm), replace=False) if len(pool) > max(0, m_sk - m_lm) else pool
        skel = np.sort(np.concatenate([lm_idx, extra]))
        lm_pos = np.searchsorted(skel, lm_idx)
        k_sk = min(k_nbr, max(2, len(skel) - 2))
        d_sk, i_sk = NearestNeighbors(n_neighbors=k_sk + 1, metric="euclidean", n_jobs=1).fit(x_tilde[skel]).kneighbors(x_tilde[skel])
        rows_f = np.repeat(np.arange(len(skel)), k_sk)
        g_sk = sparse.csr_matrix((np.maximum(d_sk[:, 1:].ravel(), 1e-6), (rows_f, i_sk[:, 1:].ravel())), shape=(len(skel), len(skel)))
        g_sk = 0.5 * (g_sk + g_sk.T)
        gd_vec = shortest_path(g_sk, directed=False, indices=lm_pos)[:, lm_pos][iu_r, iu_c]
        fin = np.isfinite(gd_vec)

    return lm_idx, iu_r[fin], iu_c[fin], gd_vec[fin].astype(np.float32)


def build_manifold_graph(
    x_train: np.ndarray,
    k_nbr: int = 15,
    two_pass: bool = True,
    compute_geodesics: bool = False,
    n_lm: int = 256,
    basal_quantile: float = 0.10,
    seed: int = 42,
    device: str | None = None,
) -> GraphBundle:
    """Build zero-PCA self-denoised Pearson-cosine kNN graph strictly on training cells.

    First principles:
      1. Center genes & L2-normalize cells (Pearson correlation geometry).
      2. Optional 2nd pass: 1-step graph diffusion smoothing mitigates scRNA-seq dropout
         before re-estimating the kNN manifold.
      3. Compute spatially denoised expression SX, relative spatial dispersion r_disp,
         and the constitutive basal floor basal_cap = quantile_{q}(SX).
    """
    x_tr = np.asarray(x_train, dtype=np.float32)
    n_cells = x_tr.shape[0]
    xc = x_tr - x_tr.mean(axis=0, keepdims=True)
    xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    s0 = _knn_shat_from_coords(xu, k_nbr=k_nbr, device=device)
    if two_pass:
        x_sm0 = (0.5 * xu + 0.5 * (s0 @ xu)).astype(np.float32)
        xu_ref = (x_sm0 / np.maximum(np.linalg.norm(x_sm0, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        s_hat = _knn_shat_from_coords(xu_ref, k_nbr=k_nbr, device=device)
    else:
        xu_ref = xu
        s_hat = s0

    s_csr = s_hat.tocsr()
    indptr, indices, data = s_csr.indptr, s_csr.indices, s_csr.data
    nbr_i = np.zeros((n_cells, k_nbr), dtype=np.int64)
    nbr_w = np.zeros((n_cells, k_nbr), dtype=np.float32)
    for i in range(n_cells):
        s, e = indptr[i], indptr[i + 1]
        if e <= s:
            nbr_i[i] = i
            nbr_w[i] = 1.0 / float(k_nbr)
        else:
            order = np.argsort(data[s:e])[::-1]
            cols, ws = indices[s:e][order], data[s:e][order]
            m = min(k_nbr, len(cols))
            nbr_i[i, :m] = cols[:m]
            nbr_w[i, :m] = ws[:m]
            if m < k_nbr:
                nbr_i[i, m:] = cols[0]
                nbr_w[i, m:] = ws[0]
    nbr_w /= np.maximum(nbr_w.sum(axis=1, keepdims=True), 1e-8)

    x_sm = (0.5 * xu_ref + 0.5 * (s_csr @ xu_ref)).astype(np.float32)
    x_tilde = (x_sm / np.maximum(np.linalg.norm(x_sm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    sx_np = (s_csr @ x_tr).astype(np.float32, copy=False)
    spatial_cv = sx_np.std(axis=0) / np.maximum(sx_np.mean(axis=0), 1e-6)
    r_disp = (spatial_cv / max(float(np.median(spatial_cv)), 1e-4)).astype(np.float32)
    basal_cap = np.maximum(np.quantile(sx_np, basal_quantile, axis=0).astype(np.float32), 0.0)

    lm_idx = iu_r = iu_c = gd_fin = None
    if compute_geodesics:
        lm_idx, iu_r, iu_c, gd_fin = _compute_landmark_geodesics(
            s_csr, x_tilde, k_nbr=k_nbr, n_lm=n_lm, seed=seed,
        )

    return GraphBundle(
        s_hat=s_csr,
        sx_np=sx_np,
        x_tilde=x_tilde,
        nbr_i=nbr_i,
        nbr_w=nbr_w,
        r_disp=r_disp,
        basal_cap=basal_cap,
        lm_idx=lm_idx,
        iu_r=iu_r,
        iu_c=iu_c,
        gd_fin=gd_fin,
    )
