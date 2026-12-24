"""Zero-PCA 2-pass self-denoised Pearson-cosine symmetric cell graph & spatial dispersion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class GraphBundle:
    """Precomputed training-only symmetric cell manifold graph and spatial gene dispersion."""

    s_hat: sparse.csr_matrix
    sx_np: np.ndarray
    x_tilde: np.ndarray
    nbr_i: np.ndarray
    nbr_w: np.ndarray
    r_disp: np.ndarray


def _knn_shat_from_coords(
    coords: np.ndarray,
    k_nbr: int = 15,
    device: str | None = None,
) -> sparse.csr_matrix:
    """Build symmetric locally-scaled Gaussian affinity S_hat = D^{-1/2} W_sym D^{-1/2}."""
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
        nbr_d, nbr_i_raw = dists[:, 1:].astype(np.float32), idx[:, 1:].astype(np.int64)

    sigma = np.maximum(nbr_d[:, -1], 1e-4)
    sig_j = sigma[nbr_i_raw]
    w_mat = np.exp(-(nbr_d ** 2) / np.maximum(sigma[:, None] * sig_j, 1e-8)).astype(np.float64)
    rows = np.repeat(np.arange(n_cells), k_eff)
    cols = nbr_i_raw.ravel()

    w_sp = sparse.csr_matrix((w_mat.ravel(), (rows, cols)), shape=(n_cells, n_cells))
    w_sym = 0.5 * (w_sp + w_sp.T)
    w_sym.setdiag(0.0)
    w_sym.eliminate_zeros()

    deg_raw = np.maximum(np.asarray(w_sym.sum(axis=1)).ravel(), 1e-12)
    d_inv_sqrt = sparse.diags(1.0 / np.sqrt(deg_raw))
    return (d_inv_sqrt @ w_sym @ d_inv_sqrt).tocsr().astype(np.float32)


def _extract_symmetric_neighbors(s_csr: sparse.csr_matrix, k_nbr: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract top-k symmetric neighbors and row-normalized sampling weights strictly from S_hat."""
    n_cells = s_csr.shape[0]
    indptr, indices, data = s_csr.indptr, s_csr.indices, s_csr.data
    nbr_i = np.empty((n_cells, k_nbr), dtype=np.int64)
    nbr_w = np.empty((n_cells, k_nbr), dtype=np.float32)

    for i in range(n_cells):
        s, e = indptr[i], indptr[i + 1]
        cnt = e - s
        if cnt <= 0:
            nbr_i[i] = i
            nbr_w[i] = 1.0 / float(k_nbr)
        elif cnt <= k_nbr:
            cols = indices[s:e]
            ws = data[s:e]
            nbr_i[i, :cnt] = cols
            nbr_w[i, :cnt] = ws
            if cnt < k_nbr:
                best = int(np.argmax(ws))
                nbr_i[i, cnt:] = cols[best]
                nbr_w[i, cnt:] = ws[best]
        else:
            ws = data[s:e]
            top = np.argpartition(ws, -k_nbr)[-k_nbr:]
            nbr_i[i] = indices[s:e][top]
            nbr_w[i] = ws[top]

    nbr_w = np.maximum(nbr_w, 1e-12)
    nbr_w /= np.maximum(nbr_w.sum(axis=1, keepdims=True), 1e-8)
    return nbr_i, nbr_w


def _as_nonneg_dense_f32(x: np.ndarray | sparse.spmatrix) -> np.ndarray:
    """Convert dense or scipy.sparse matrix to contiguous float32 array and validate non-negativity."""
    if sparse.issparse(x):
        arr = x.toarray().astype(np.float32, copy=False)
    else:
        arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D cell-by-gene matrix, got shape {arr.shape}.")
    if float(arr.min()) < -1e-6:
        raise ValueError(f"scManifold-NMF requires non-negative input X >= 0, got min={float(arr.min()):.4g}.")
    if float(arr.min()) < 0.0:
        arr = np.maximum(arr, 0.0)
    return arr


def build_manifold_graph(
    x_train: np.ndarray | sparse.spmatrix,
    k_nbr: int = 15,
    two_pass: bool = True,
    device: str | None = None,
) -> GraphBundle:
    """Build zero-PCA 2-pass self-denoised Pearson-cosine symmetric kNN graph strictly on X_train.

    Steps:
      1. Center genes & L2-normalize cells (Pearson correlation geometry on the unit sphere).
      2. Optional 2nd pass: 1-step symmetric graph diffusion mitigates scRNA-seq dropout
         before re-estimating the symmetric locally-scaled Gaussian kNN affinity S_hat.
      3. Compute spatially denoised expression SX and relative spatial dispersion r_disp
         for the closed-form ridge-regularized constitutive basal offset.
    """
    x_tr = _as_nonneg_dense_f32(x_train)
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
    nbr_i, nbr_w = _extract_symmetric_neighbors(s_csr, k_nbr=k_nbr)

    x_sm = (0.5 * xu_ref + 0.5 * (s_csr @ xu_ref)).astype(np.float32)
    x_tilde = (x_sm / np.maximum(np.linalg.norm(x_sm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    sx_np = (s_csr @ x_tr).astype(np.float32, copy=False)
    spatial_cv = sx_np.std(axis=0) / np.maximum(sx_np.mean(axis=0), 1e-6)
    r_disp = (spatial_cv / max(float(np.median(spatial_cv)), 1e-4)).astype(np.float32)

    return GraphBundle(
        s_hat=s_csr,
        sx_np=sx_np,
        x_tilde=x_tilde,
        nbr_i=nbr_i,
        nbr_w=nbr_w,
        r_disp=r_disp,
    )
