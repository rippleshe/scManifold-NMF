"""Input validation and deterministic Boutsidis NNDSVDa dictionary initialization."""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

EPS_PARAM = 1e-8
EPS_H = 1e-10


def as_nonneg_dense_f32(x: np.ndarray | sparse.spmatrix) -> np.ndarray:
    """Convert dense or sparse expression matrix to contiguous non-negative float32."""
    if sparse.issparse(x):
        arr = np.ascontiguousarray(x.toarray(), dtype=np.float32)
    else:
        arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D cell-by-gene matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input expression matrix contains NaN or Inf values.")
    min_val = float(arr.min()) if arr.size > 0 else 0.0
    if min_val < -1e-6:
        raise ValueError(f"Input expression matrix must be non-negative (min={min_val:.4g}).")
    if min_val < 0.0:
        arr = np.maximum(arr, 0.0)
    return arr


@torch.no_grad()
def nndsvd_a_init(
    x_np: np.ndarray,
    k: int,
    seed: int,
    dev: torch.device,
    max_svd_cells: int = 20000,
) -> torch.Tensor:
    """Deterministic Boutsidis et al. (2008) NNDSVDa initialization with unit-L2 rows.

    Replaces exact zeros with a small positive fraction of the matrix mean so multiplicative
    updates never trap genes at absorbing zero states.
    """
    n_cells, n_genes = x_np.shape
    if k < 1 or k > min(n_cells, n_genes):
        raise ValueError(f"latent_dim={k} must satisfy 1 <= k <= min(N, G)={min(n_cells, n_genes)}.")
    if n_cells > max_svd_cells:
        rng = np.random.default_rng(seed)
        x_s = x_np[rng.choice(n_cells, max_svd_cells, replace=False)]
    else:
        x_s = x_np

    u, s, vt = randomized_svd(x_s, n_components=k, n_iter=7, random_state=seed)
    h = np.zeros((k, n_genes), dtype=np.float32)
    h[0] = np.sqrt(max(float(s[0]), 1e-8)) * np.abs(vt[0])
    for j in range(1, k):
        uu, vv = u[:, j], vt[j]
        up, un = np.maximum(uu, 0.0), np.maximum(-uu, 0.0)
        vp, vn = np.maximum(vv, 0.0), np.maximum(-vv, 0.0)
        mp = float(np.linalg.norm(up) * np.linalg.norm(vp))
        mn = float(np.linalg.norm(un) * np.linalg.norm(vn))
        sj = max(float(s[j]), 1e-8)
        if mp >= mn and mp > 1e-12:
            h[j] = np.sqrt(sj * mp) * (vp / max(float(np.linalg.norm(vp)), 1e-8))
        elif mn > 1e-12:
            h[j] = np.sqrt(sj * mn) * (vn / max(float(np.linalg.norm(vn)), 1e-8))

    avg = max(float(h.mean()) * 0.01, 1e-4)
    h[h < 1e-6] = avg
    h_t = torch.as_tensor(h, dtype=torch.float32, device=dev)
    h_t.div_(torch.linalg.norm(h_t, dim=1, keepdim=True).clamp_min(1e-8))
    return h_t
