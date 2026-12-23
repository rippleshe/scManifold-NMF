"""Deterministic NNDSVD + SPA dual seeding with unified dictionary objective selection."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd

EPS_PARAM = 1e-8
EPS_H = 1e-10


def chunked_mm(xt: torch.Tensor, mat_r: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """Chunked matrix multiply (N x G) @ (G x K) to bound GPU VRAM."""
    n_rows = xt.shape[0]
    if n_rows <= chunk:
        return xt @ mat_r
    out = torch.empty((n_rows, mat_r.shape[1]), device=xt.device, dtype=xt.dtype)
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        out[s:e] = xt[s:e] @ mat_r
    return out


@torch.no_grad()
def scale_match_init(xht: torch.Tensor, hh: torch.Tensor, c_init: torch.Tensor, target: torch.Tensor) -> None:
    """Rescale initial loadings/weights by the optimal scalar least-squares multiplier."""
    numer = float((c_init * xht).sum(dtype=torch.float64).item())
    denom = max(float(((c_init.T @ c_init).to(torch.float64) * hh.to(torch.float64)).sum().item()), 1e-12)
    target.mul_(max(1e-8, numer / denom))


@torch.no_grad()
def nndsvd_init(
    x_res_np: np.ndarray,
    x_res_t: torch.Tensor,
    k: int,
    seed: int,
    dev: torch.device,
    anchor_steps: int = 40,
    ortho_beta: float = 0.08,
) -> torch.Tensor:
    """Deterministic NNDSVD seed followed by short orthogonal NMF warmup."""
    u, s, vt = randomized_svd(x_res_np, n_components=k, n_iter=7, random_state=seed)
    n_cells, n_genes = x_res_np.shape
    c_mat = np.zeros((n_cells, k), dtype=np.float32)
    h_mat = np.zeros((k, n_genes), dtype=np.float32)
    s0 = float(np.sqrt(max(float(s[0]), 1e-8)))
    c_mat[:, 0] = s0 * np.abs(u[:, 0])
    h_mat[0, :] = s0 * np.abs(vt[0, :])

    for j in range(1, k):
        uu, vv = u[:, j], vt[j, :]
        up, un = np.maximum(uu, 0.0), np.maximum(-uu, 0.0)
        vp, vn = np.maximum(vv, 0.0), np.maximum(-vv, 0.0)
        nup, nun = float(np.linalg.norm(up)), float(np.linalg.norm(un))
        nvp, nvn = float(np.linalg.norm(vp)), float(np.linalg.norm(vn))
        mp, mn = nup * nvp, nun * nvn
        sj = max(float(s[j]), 1e-8)
        if mp >= mn and mp > 1e-12:
            scale = float(np.sqrt(sj * mp))
            c_mat[:, j] = scale * (up / max(nup, 1e-8))
            h_mat[j, :] = scale * (vp / max(nvp, 1e-8))
        elif mn > 1e-12:
            scale = float(np.sqrt(sj * mn))
            c_mat[:, j] = scale * (un / max(nun, 1e-8))
            h_mat[j, :] = scale * (vn / max(nvn, 1e-8))

    c_anc = torch.as_tensor(np.maximum(c_mat, 1e-4), dtype=torch.float32, device=dev)
    h_t = torch.as_tensor(np.maximum(h_mat, 1e-4), dtype=torch.float32, device=dev)
    h_t.div_(torch.linalg.norm(h_t, dim=1, keepdim=True).clamp_min(1e-8))
    scale_match_init(chunked_mm(x_res_t, h_t.T), h_t @ h_t.T, c_anc, c_anc)

    n_f = float(x_res_t.shape[0])
    for _ in range(anchor_steps):
        hh = h_t @ h_t.T
        rc = chunked_mm(x_res_t, h_t.T) / (c_anc @ hh).clamp_min(1e-12)
        c_anc.mul_(rc).clamp_min_(EPS_PARAM)
        num = (c_anc.T @ x_res_t) / n_f + ortho_beta * h_t
        den = ((c_anc.T @ c_anc) @ h_t) / n_f + ortho_beta * (hh @ h_t)
        h_t.mul_(num / den.clamp_min(1e-12)).clamp_min_(EPS_H)
    return h_t


@torch.no_grad()
def spa_cone_init(
    sx_res_np: np.ndarray,
    x_res_t: torch.Tensor,
    k: int,
    dev: torch.device,
) -> torch.Tensor:
    """Deterministic Successive Projection Algorithm (SPA) simplex-vertex seed on denoised manifold."""
    norms = np.linalg.norm(sx_res_np, axis=1, keepdims=True)
    sig_mask = norms.ravel() > float(np.percentile(norms.ravel(), 15))
    u = (sx_res_np / np.maximum(norms, 1e-8)).astype(np.float64, copy=True)
    res = u.copy()

    mean_u = u[sig_mask].mean(axis=0)
    mean_u /= max(float(np.linalg.norm(mean_u)), 1e-12)
    d2_mean = np.sum((u - mean_u[None, :]) ** 2, axis=1) * sig_mask.astype(np.float64)
    picked = [int(np.argmax(d2_mean))]
    for _ in range(1, k):
        q = res[picked[-1]].copy()
        qn = float(np.linalg.norm(q))
        if qn > 1e-12:
            q /= qn
            res -= np.outer(res @ q, q)
        sq = np.sum(res * res, axis=1) * sig_mask.astype(np.float64)
        for pid in picked:
            sq[pid] = -1.0
        picked.append(int(np.argmax(sq)))

    sims = u @ u[picked].T
    h_np = np.zeros((k, sx_res_np.shape[1]), dtype=np.float32)
    top_m = min(20, max(5, sx_res_np.shape[0] // (5 * k)))
    for j in range(k):
        idx = np.argsort(sims[:, j])[-top_m:]
        h_np[j] = np.maximum(sx_res_np[idx].mean(axis=0), EPS_H)
    h_mat = torch.as_tensor(h_np, dtype=torch.float32, device=dev).clamp_min(EPS_H)
    h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))

    c_a = chunked_mm(x_res_t, h_mat.T).clamp_min(EPS_PARAM)
    n_f = float(x_res_t.shape[0])
    for _ in range(45):
        hh = h_mat @ h_mat.T
        for _ in range(2):
            c_a = (c_a * (chunked_mm(x_res_t, h_mat.T) / (c_a @ hh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        ctc = (c_a.T @ c_a) / n_f
        ctx = (c_a.T @ x_res_t) / n_f
        sc = float(torch.diag(ctc).mean().item())
        be = 0.04 * torch.diag(ctc).clamp_min(0.15 * sc).unsqueeze(1)
        den_h = ctc @ h_mat + be * (hh @ h_mat)
        h_mat.mul_((ctx + be * h_mat) / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)
        h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
    return h_mat
