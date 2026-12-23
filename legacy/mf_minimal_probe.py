"""Isolated minimal unified scManifold-NMF probe (zero-PCA graph, single objective, 3 hyperparameters).

Strictly read-only with respect to results/ and results_v3/; outputs solely to results_minimal_probe/.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from torch import nn

from mf_baselines import (
    fit_cnmf_baseline,
    fit_gnmf_or_ortho_baseline,
    fit_nmf_cd_baseline,
    fit_scpnmf_baseline,
)
from mf_data import (
    build_train_cell_graph,
    generate_manifold_sim,
    l1_normalize_ch,
    load_real_dataset,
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
)
from mf_models import (
    EPS_H,
    EPS_PARAM,
    _anchor_h_nndsvd,
    _chunked_enc_forward,
    _chunked_recon_mse,
    _scale_match_init_fast,
    _spa_cone_init_v3,
    fit_graph_kkt_v3,
)

ROOT = Path(__file__).resolve().parents[1]
V3_DIR = ROOT / "results_v3"
PROBE_DIR = ROOT / "results_minimal_probe"
PROBE_DIR.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# 1. Zero-PCA Expression Graph & Single-Step Smoothed Geometry Bundle
# =============================================================================
def _build_graph_bundle_from_shat(
    x_train: np.ndarray,
    s_hat: sparse.csr_matrix,
    xu: np.ndarray,
    k_nbr: int = 15,
    n_lm: int = 256,
    seed: int = 42,
) -> dict:
    """Build top-k neighbor table, 1-step smoothed expression X_tilde, landmark geodesics & gene dispersion."""
    n_cells = x_train.shape[0]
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

    # 1-step smoothed centered L2-normalized expression (zero spatial-CV patches, zero 4-hop diffusion)
    x_sm = (0.5 * xu + 0.5 * (s_csr @ xu)).astype(np.float32)
    x_tilde = (x_sm / np.maximum(np.linalg.norm(x_sm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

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

    sx_np = (s_csr @ x_train).astype(np.float32, copy=False)
    spatial_cv = sx_np.std(axis=0) / np.maximum(sx_np.mean(axis=0), 1e-6)
    r_disp = (spatial_cv / max(float(np.median(spatial_cv)), 1e-4)).astype(np.float32)

    return {
        "s_hat": s_csr,
        "sx_np": sx_np,
        "x_tilde": x_tilde,
        "nbr_i": nbr_i,
        "nbr_w": nbr_w,
        "lm_idx": lm_idx,
        "iu_r": iu_r[fin],
        "iu_c": iu_c[fin],
        "gd_fin": gd_vec[fin].astype(np.float32),
        "r_disp": r_disp,
    }


def build_zero_pca_graph_bundle(x_train: np.ndarray, k_nbr: int = 15, n_lm: int = 256, seed: int = 42) -> dict:
    """Zero-PCA 15-NN graph built directly from Pearson-cosine distance on centered HVG expression."""
    x_tr = np.asarray(x_train, dtype=np.float32)
    xc = x_tr - x_tr.mean(axis=0, keepdims=True)
    xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    n_cells = x_tr.shape[0]
    k_eff = min(k_nbr, max(1, n_cells - 1))
    nn_fit = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(xu)
    dists, idx = nn_fit.kneighbors(xu)
    nbr_d = dists[:, 1:]
    nbr_i_raw = idx[:, 1:]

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
    s_hat = (d_inv_sqrt @ w_sym @ d_inv_sqrt).tocsr().astype(np.float32)
    return _build_graph_bundle_from_shat(x_tr, s_hat, xu, k_nbr=k_nbr, n_lm=n_lm, seed=seed)


def build_pca50_graph_bundle(x_train: np.ndarray, k_nbr: int = 15, n_lm: int = 256, seed: int = 42) -> dict:
    """Control bundle using PCA-50 kNN graph with identical X_tilde and geodesic pipeline."""
    x_tr = np.asarray(x_train, dtype=np.float32)
    xc = x_tr - x_tr.mean(axis=0, keepdims=True)
    xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    gr = build_train_cell_graph(x_tr, k_nbr=k_nbr, n_pcs=min(50, x_tr.shape[0] - 2, x_tr.shape[1] - 2), seed=seed)
    return _build_graph_bundle_from_shat(x_tr, gr["s_hat"], xu, k_nbr=k_nbr, n_lm=n_lm, seed=seed)


# =============================================================================
# 2. Unified Minimal Encoder & Single-Objective Solvers (Joint & AltMU)
# =============================================================================
class MinimalGraphKKTEncoder(nn.Module):
    """Minimal inductive 4-step proximal KKT encoder with unit-normalized H and HK offset b."""

    def __init__(
        self,
        w_init: torch.Tensor,
        h_init: torch.Tensor,
        b_init: torch.Tensor,
        kkt_steps: int = 4,
        gamma_prox: float = 0.25,
        joint_hb: bool = True,
    ) -> None:
        super().__init__()
        self.k = int(h_init.shape[0])
        self.kkt_steps = int(kkt_steps)
        self.gamma_prox = float(gamma_prox)
        self.joint_hb = bool(joint_hb)

        self.W_enc = nn.Parameter(w_init.detach().clone().clamp_min(EPS_PARAM))
        if joint_hb:
            self.H_raw = nn.Parameter(h_init.detach().clone().clamp_min(EPS_H))
            self.b_hk = nn.Parameter(b_init.detach().clone().clamp_min(EPS_PARAM))
        else:
            self.register_buffer("H_raw", h_init.detach().clone().clamp_min(EPS_H))
            self.register_buffer("b_hk", b_init.detach().clone().clamp_min(EPS_PARAM))
        self.register_buffer("eye_k", torch.eye(self.k, device=w_init.device, dtype=w_init.dtype))

    def h_unit(self) -> torch.Tensor:
        if not self.joint_hb:
            return self.H_raw
        return self.H_raw / torch.linalg.norm(self.H_raw, dim=1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def project_nonnegative_(self) -> None:
        self.W_enc.clamp_min_(EPS_PARAM)
        if self.joint_hb:
            self.H_raw.clamp_min_(EPS_H)
            self.b_hk.clamp_min_(EPS_PARAM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = (x @ self.W_enc).clamp_min(EPS_PARAM)
        if self.kkt_steps <= 0:
            return c
        h_eff = self.h_unit()
        xh = x @ h_eff.T
        hh_reg = h_eff @ h_eff.T + self.gamma_prox * self.eye_k
        bh = self.b_hk @ h_eff.T
        num_p = xh + self.gamma_prox * c
        for _ in range(self.kkt_steps):
            c = (c * (num_p / (c @ hh_reg + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        return c

    def cone_unit_repr(self, c_raw: torch.Tensor) -> torch.Tensor:
        h_eff = self.h_unit()
        h_l1 = torch.linalg.norm(h_eff, ord=1, dim=1).clamp_min(1e-8).view(1, self.k)
        c_sc = c_raw * h_l1
        return c_sc / torch.linalg.norm(c_sc, dim=1, keepdim=True).clamp_min(1e-8)


def infer_minimal_oos(fit_res: dict, x_test: np.ndarray, device: str | torch.device | None = None) -> dict:
    dev = torch.device(device) if device is not None else fit_res["device"]
    enc = fit_res["encoder"]
    enc.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
        c_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    c_bar, _, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    return {
        "c_raw": c_raw,
        "c_bar": c_bar,
        "test_mse": round(_chunked_recon_mse(c_bar, fit_res["h_bar"], x_test, b_hk=fit_res["b_hk"]), 6),
        "infer_seconds": round(t1 - t0, 6),
        "kernel_seconds": round(t1 - t0, 6),
    }


def infer_minimal_csr_cpu(fit_res: dict, x_csr: sparse.csr_matrix, n_repeats: int = 10) -> dict:
    enc = fit_res["encoder"]
    k = enc.k
    with torch.no_grad():
        h_np = enc.h_unit().detach().cpu().numpy().astype(np.float32)
        w_all = np.concatenate([enc.W_enc.detach().cpu().numpy().astype(np.float32), h_np.T], axis=1)
        gp = enc.gamma_prox
        hh_reg = (h_np @ h_np.T + gp * np.eye(k, dtype=np.float32)).astype(np.float32)
        bh = (enc.b_hk.detach().cpu().numpy().astype(np.float32) @ h_np.T).astype(np.float32)
        steps = enc.kkt_steps

    def _run(mat: sparse.csr_matrix) -> np.ndarray:
        out = np.asarray(mat @ w_all, dtype=np.float32)
        c0 = np.maximum(out[:, :k], EPS_PARAM)
        c = c0.copy()
        if steps <= 0:
            return c
        num_p = out[:, k:] + gp * c0
        tmp = np.empty_like(c)
        for _ in range(steps):
            np.dot(c, hh_reg, out=tmp)
            tmp += bh
            np.maximum(tmp, 1e-8, out=tmp)
            np.divide(num_p, tmp, out=tmp)
            c *= tmp
            np.maximum(c, EPS_PARAM, out=c)
        return c

    _run(x_csr[: min(500, x_csr.shape[0])])
    times, out_c = [], None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out_c = _run(x_csr)
        times.append(time.perf_counter() - t0)
    t_arr = np.asarray(times, dtype=np.float64)
    c_bar, _, _ = l1_normalize_ch(out_c, fit_res["h_raw"])
    return {
        "c_bar": c_bar,
        "median_s": float(np.median(t_arr)),
        "iqr_s": float(np.quantile(t_arr, 0.75) - np.quantile(t_arr, 0.25)),
    }


def _pearson_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = a - a.mean()
    bc = b - b.mean()
    return 1.0 - (ac * bc).sum() / (torch.linalg.norm(ac) * torch.linalg.norm(bc)).clamp_min(1e-6)


def fit_minimal_unified(
    x_train: np.ndarray,
    latent_dim: int = 10,
    bundle: dict | None = None,
    graph_mode: str = "zero_pca",
    solver_mode: str = "joint",
    seed_mode: str = "nndsvd",
    use_batch_dist: bool = True,
    lambda_man: float = 0.60,
    ortho_beta: float = 0.25,
    lambda_b: float = 1.0,
    kkt_steps: int = 4,
    gamma_prox: float = 0.25,
    steps: int = 320,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Single-stage, single-objective minimal scManifold-NMF (3 core hyperparameters: lambda_man, ortho_beta, lambda_b)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    x_tr = np.asarray(x_train, dtype=np.float32)
    n_cells, n_genes = x_tr.shape
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    if bundle is None:
        if graph_mode == "zero_pca":
            bundle = build_zero_pca_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=seed)
        else:
            bundle = build_pca50_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=seed)

    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    r_disp = bundle["r_disp"]
    r_disp_sq_t = torch.as_tensor((r_disp ** 2)[None, :], dtype=torch.float32, device=dev)

    # Single clean HK baseline init from smoothed 10th percentile damped by relative dispersion
    q10_sx = np.quantile(bundle["sx_np"], 0.10, axis=0).astype(np.float32)
    b_init_np = np.maximum(q10_sx / (1.0 + lambda_b * (r_disp ** 2)), EPS_PARAM).astype(np.float32)
    b_vec = torch.as_tensor(b_init_np[None, :], dtype=torch.float32, device=dev)

    x_res_np = np.maximum(x_tr - b_init_np[None, :], 0.0).astype(np.float32)
    sx_res_np = np.maximum(bundle["sx_np"] - b_init_np[None, :], 0.0).astype(np.float32)
    x_res_t = torch.as_tensor(x_res_np, dtype=torch.float32, device=dev)

    if seed_mode == "spa":
        h_init = _spa_cone_init_v3(sx_res_np, x_res_t, latent_dim, dev=dev)
    else:
        h_init = _anchor_h_nndsvd(x_res_np, x_res_t, latent_dim, seed=seed, dev=dev, anchor_steps=45, ortho_beta=0.08, n_iter=7)

    with torch.no_grad():
        h_init = h_init / torch.linalg.norm(h_init, dim=1, keepdim=True).clamp_min(1e-8)
        w_init = h_init.T.clamp_min(1e-4).contiguous()
        x_target = (xt - b_vec).clamp_min(0.0)
        _scale_match_init_fast(x_target @ h_init.T, h_init @ h_init.T, xt @ w_init, w_init)

    enc = MinimalGraphKKTEncoder(
        w_init=w_init,
        h_init=h_init,
        b_init=b_vec,
        kkt_steps=kkt_steps,
        gamma_prox=gamma_prox,
        joint_hb=(solver_mode == "joint"),
    ).to(dev)

    nbr_i_t = torch.as_tensor(bundle["nbr_i"], dtype=torch.long, device=dev)
    nbr_w_t = torch.as_tensor(bundle["nbr_w"], dtype=torch.float32, device=dev)
    x_tilde_t = torch.as_tensor(bundle["x_tilde"], dtype=torch.float32, device=dev)
    lm_idx_t = torch.as_tensor(bundle["lm_idx"], dtype=torch.long, device=dev)
    iu_r_t = torch.as_tensor(bundle["iu_r"], dtype=torch.long, device=dev)
    iu_c_t = torch.as_tensor(bundle["iu_c"], dtype=torch.long, device=dev)
    gd_fin_t = torch.as_tensor(bundle["gd_fin"], dtype=torch.float32, device=dev)
    x_lm = xt[lm_idx_t]
    m_lm = len(lm_idx_t)

    x_mean_sq = max(float((xt * xt).mean().item()), 1e-8)
    x_col_mean = xt.mean(dim=0, keepdim=True)
    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)
    off_mask = 1.0 - eye_k
    w_scale = float(w_init.abs().mean().item())
    lr_w = max(2e-4, min(2.5e-3, 0.16 * w_scale))

    if solver_mode == "joint":
        opt = torch.optim.AdamW([
            {"params": [enc.W_enc], "lr": lr_w, "weight_decay": 1e-3},
            {"params": [enc.H_raw], "lr": 1.2e-2, "weight_decay": 0.0},
            {"params": [enc.b_hk], "lr": 1.2e-2, "weight_decay": 0.0},
        ])
    else:
        opt = torch.optim.AdamW([{"params": [enc.W_enc], "lr": lr_w, "weight_decay": 1e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.1 * lr_w)

    n_anc = min(128, max(64, n_cells // 20))
    n_rand = min(192, max(96, n_cells // 15))
    iu_rb, iu_cb = torch.triu_indices(n_rand, n_rand, offset=1, device=dev)
    n_f = float(n_cells)
    denom_pairs = max(float(latent_dim * (latent_dim - 1)), 1.0)
    beta_mu = ortho_beta * float(n_genes) * x_mean_sq / denom_pairs

    for _ in range(steps):
        enc.train()
        anc = torch.randint(0, n_cells, (n_anc,), device=dev)
        col_pick = torch.multinomial(nbr_w_t[anc], num_samples=1).squeeze(1)
        pos = torch.gather(nbr_i_t[anc], 1, col_pick.unsqueeze(1)).squeeze(1)
        rand_b = torch.randint(0, n_cells, (n_rand,), device=dev)

        idx_all = torch.cat([anc, pos, rand_b, lm_idx_t], dim=0)
        x_all = xt[idx_all]
        c_all = enc(x_all)
        u_all = enc.cone_unit_repr(c_all)

        u_anc = u_all[:n_anc]
        u_pos = u_all[n_anc : 2 * n_anc]
        u_rand = u_all[2 * n_anc : 2 * n_anc + n_rand]
        c_rand = c_all[2 * n_anc : 2 * n_anc + n_rand]
        u_lm = u_all[2 * n_anc + n_rand :]

        h_eff = enc.h_unit()
        loss_rec = ((c_rand @ h_eff + enc.b_hk - xt[rand_b]) ** 2).mean() / x_mean_sq

        spread_u = torch.sum(torch.var(u_rand, dim=0)).clamp_min(1e-4)
        loss_lap = ((u_anc - u_pos) ** 2).sum(dim=1).mean() / spread_u
        if len(iu_r_t) > 10:
            d_u_lm = torch.sqrt(((u_lm[iu_r_t] - u_lm[iu_c_t]) ** 2).sum(dim=1) + 1e-6)
            loss_geo = _pearson_loss(d_u_lm, gd_fin_t)
        else:
            loss_geo = torch.zeros((), device=dev)

        if use_batch_dist:
            xr = x_tilde_t[rand_b]
            d_x_b = torch.sqrt(((xr[iu_rb] - xr[iu_cb]) ** 2).sum(dim=1) + 1e-6)
            d_u_b = torch.sqrt(((u_rand[iu_rb] - u_rand[iu_cb]) ** 2).sum(dim=1) + 1e-6)
            loss_man = (loss_lap + loss_geo + _pearson_loss(d_u_b, d_x_b)) / 3.0
        else:
            loss_man = 0.5 * (loss_lap + loss_geo)

        loss = loss_rec + lambda_man * loss_man
        if solver_mode == "joint":
            hh_u = h_eff @ h_eff.T
            loss_ortho = (hh_u * off_mask).pow(2).sum() / denom_pairs
            loss_hk = (r_disp_sq_t * (enc.b_hk ** 2)).mean() / x_mean_sq
            loss = loss + ortho_beta * loss_ortho + lambda_b * loss_hk

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), max_norm=5.0)
        opt.step()
        sched.step()
        enc.project_nonnegative_()

        if solver_mode == "alt_mu":
            with torch.no_grad():
                c_full = _chunked_enc_forward(enc, xt)
                h_cur = enc.H_raw
                b_cur = enc.b_hk
                ctc = (c_full.T @ c_full) / n_f
                ctx = (c_full.T @ xt) / n_f
                c_mean = c_full.mean(dim=0, keepdim=True)
                m_off = (h_cur @ h_cur.T) * off_mask
                den_h = ctc @ h_cur + c_mean.T @ b_cur + beta_mu * (m_off @ h_cur)
                h_cur.mul_(ctx / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)
                h_norms = torch.linalg.norm(h_cur, dim=1, keepdim=True).clamp_min(1e-8)
                h_cur.div_(h_norms)
                enc.W_enc.mul_(h_norms.T).clamp_min_(EPS_PARAM)

                den_b = c_mean @ h_cur + (1.0 + lambda_b * r_disp_sq_t) * b_cur
                b_cur.mul_(x_col_mean / den_b.clamp_min(1e-12)).clamp_min_(EPS_PARAM)

    enc.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    with torch.no_grad():
        c_tr_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
        h_raw = enc.h_unit().cpu().numpy().astype(np.float32)
        b_np = enc.b_hk.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    return {
        "encoder": enc,
        "h_raw": h_raw,
        "h_bar": h_bar,
        "b_hk": b_np,
        "c_bar": c_bar,
        "c_tr_raw": c_tr_raw,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


# =============================================================================
# 3. Invariant Verification & Strict Housekeeping Audit
# =============================================================================
def verify_minimal_invariants() -> dict:
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.05, 2.5, size=(48, 24)).astype(np.float32)
    for smode in ("joint", "alt_mu"):
        res = fit_minimal_unified(x_np[:36], latent_dim=5, solver_mode=smode, steps=12, seed=7, device="cpu")
        enc = res["encoder"]
        for nm, p in enc.named_parameters():
            assert float(p.min().item()) >= min(EPS_H, EPS_PARAM) - 1e-12, f"Negative {nm} in {smode}"
        for nm, buf in enc.named_buffers():
            if nm != "eye_k":
                assert float(buf.min().item()) >= 0.0, f"Negative buf {nm} in {smode}"
        enc.zero_grad(set_to_none=True)
        out = enc(torch.as_tensor(x_np[:12], dtype=torch.float32))
        (out ** 2).sum().backward()
        assert enc.W_enc.grad is not None and float(enc.W_enc.grad.abs().sum().item()) > 0.0
        with torch.no_grad():
            enc.eval()
            xt = torch.as_tensor(x_np[36:], dtype=torch.float32)
            oos_diff = float((enc(xt)[0:1] - enc(xt[0:1])).abs().max().item())
            assert oos_diff < 1e-6, f"OOS single-cell invariance violated: {oos_diff}"
        csr_res = infer_minimal_csr_cpu(res, sparse.csr_matrix(x_np[36:]), n_repeats=1)
        dense_res = infer_minimal_oos(res, x_np[36:], device="cpu")
        csr_diff = float(np.max(np.abs(csr_res["c_bar"] - dense_res["c_bar"])))
        assert csr_diff < 1e-5, f"CSR vs dense mismatch ({smode}): {csr_diff}"
    return {"status": "ok", "oos_diff": oos_diff, "csr_diff": csr_diff}


def strict_hk_audit(h_bar: np.ndarray, gene_names: np.ndarray, b_hk: np.ndarray | None = None) -> dict:
    k_prog, _ = h_bar.shape
    is_hk = np.asarray(
        [str(g).upper().startswith(("MT-", "RPL", "RPS")) for g in gene_names],
        dtype=bool,
    )
    top_sets = [np.argsort(h_bar[p])[-50:].tolist() for p in range(k_prog)]
    freq: dict[int, int] = {}
    for ts in top_sets:
        for gi in ts:
            freq[gi] = freq.get(gi, 0) + 1
    hk_ge4 = sum(1 for gi, cnt in freq.items() if cnt >= 4 and is_hk[gi])
    hk_ge2 = sum(1 for gi, cnt in freq.items() if cnt >= 2 and is_hk[gi])
    hk_ge1 = sum(1 for gi, cnt in freq.items() if cnt >= 1 and is_hk[gi])
    hk_h_mass = float(h_bar[:, is_hk].sum(axis=1).mean()) if is_hk.any() else 0.0

    b_top50_frac = float("nan")
    b_hk_mass = float("nan")
    if b_hk is not None and is_hk.any():
        bv = np.maximum(b_hk.ravel(), 0.0)
        b_top = np.argsort(bv)[-50:]
        b_top50_frac = float(is_hk[b_top].mean())
        b_hk_mass = float(bv[is_hk].sum() / max(float(bv.sum()), 1e-12))

    return {
        "hk_contam_ge4": int(hk_ge4),
        "hk_contam_ge2": int(hk_ge2),
        "hk_top50_unique": int(hk_ge1),
        "hk_h_mass_frac": round(hk_h_mass, 4),
        "b_top50_hk_frac": round(b_top50_frac, 4) if np.isfinite(b_top50_frac) else float("nan"),
        "b_hk_mass_frac": round(b_hk_mass, 4) if np.isfinite(b_hk_mass) else float("nan"),
    }


def _knn_r2(c_tr: np.ndarray, y_tr: np.ndarray, c_te: np.ndarray, y_te: np.ndarray) -> float:
    pred = KNeighborsRegressor(n_neighbors=15).fit(c_tr, y_tr).predict(c_te)
    return round(float(1.0 - np.mean((y_te - pred) ** 2) / max(np.var(y_te), 1e-10)), 4)


def _eval_minimal_on_split(
    fit_res: dict,
    inf_res: dict,
    ref_tr: np.ndarray,
    ref_te: np.ndarray,
    t_tr: np.ndarray | None,
    t_te: np.ndarray | None,
    y_tr: np.ndarray | None,
    y_te: np.ndarray | None,
    gene_names: np.ndarray | None = None,
    libs: dict | None = None,
    seed: int = 42,
) -> dict:
    c_tr_repr = _prepare_manifold_repr(fit_res["c_bar"], is_unconstrained=False)
    c_te_repr = _prepare_manifold_repr(inf_res["c_bar"], is_unconstrained=False)
    g_te = evaluate_manifold_geometry(c_te_repr, ref_te, t_ref=t_te, labels_ref=y_te, seed=seed)
    oos = evaluate_oos_manifold_transfer(c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
    out = {**g_te, **oos, "train_s": fit_res["elapsed_seconds"], "infer_s": inf_res["infer_seconds"], "val_or_test_mse": inf_res["test_mse"]}
    if gene_names is not None:
        out.update(h_intrinsic_summary(fit_res["h_bar"], gene_names))
        out.update(strict_hk_audit(fit_res["h_bar"], gene_names, b_hk=fit_res.get("b_hk")))
    if libs is not None and gene_names is not None:
        out.update(run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05))
    return out


# =============================================================================
# 4. Leak-Free Validation Selection & 4-Benchmark Probe
# =============================================================================
def run_validation_tune() -> tuple[float, float]:
    print("\n=== [STEP 1] Validation-Only Tuning (pancreas + sim_realspan_hk) ===", flush=True)
    pan = load_real_dataset("pancreas")
    tr_p, va_p = pan["split"] == "train", pan["split"] == "validation"
    z_tr_p, z_va_p = _reference_pca_coords(pan["x_log1p"][tr_p], pan["x_log1p"][va_p], n_pcs=30, seed=42)
    libs_p = load_pathway_libraries(pan["gene_names"])
    bundle_p = build_zero_pca_graph_bundle(pan["x_log1p"][tr_p], k_nbr=15, n_lm=256, seed=42)

    sim = generate_manifold_sim("sim_realspan_hk", seed=100)
    bundle_s = build_zero_pca_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=100)

    configs = [
        (0.35, 0.15),
        (0.35, 0.35),
        (0.65, 0.15),
        (0.65, 0.35),
        (1.00, 0.15),
        (1.00, 0.35),
    ]
    rows = []
    for lman, ob in configs:
        for smode, seed_m in (("joint", "nndsvd"), ("alt_mu", "nndsvd")):
            fit_p = fit_minimal_unified(pan["x_log1p"][tr_p], latent_dim=10, bundle=bundle_p, solver_mode=smode, seed_mode=seed_m, lambda_man=lman, ortho_beta=ob, lambda_b=1.0, seed=42, device=DEV)
            inf_p = infer_minimal_oos(fit_p, pan["x_log1p"][va_p], device=DEV)
            ev_p = _eval_minimal_on_split(fit_p, inf_p, z_tr_p, z_va_p, pan["dpt_pseudotime"][tr_p], pan["dpt_pseudotime"][va_p], pan["y_all"][tr_p], pan["y_all"][va_p], gene_names=pan["gene_names"], libs=libs_p, seed=42)
            ev_p.update({"dataset": "pancreas", "solver_mode": smode, "lambda_man": lman, "ortho_beta": ob, "cos_mean": float("nan"), "collapsed": 0.0})
            rows.append(ev_p)

            fit_s = fit_minimal_unified(sim["x_tr"], latent_dim=10, bundle=bundle_s, solver_mode=smode, seed_mode=seed_m, lambda_man=lman, ortho_beta=ob, lambda_b=1.0, seed=100, device=DEV)
            inf_s = infer_minimal_oos(fit_s, sim["x_va"], device=DEV)
            ev_s = _eval_minimal_on_split(fit_s, inf_s, sim["geom_tr"], sim["geom_va"], sim["t_tr"], sim["t_va"], sim["y_tr"], sim["y_va"], seed=100)
            syn = align_and_score_synthetic(inf_s["c_bar"], fit_s["h_raw"], sim["c_star_va"], sim["h_star"])
            ev_s.update({"dataset": "sim_realspan_hk", "solver_mode": smode, "lambda_man": lman, "ortho_beta": ob, "cos_mean": syn["cos_mean"], "collapsed": syn["collapsed"]})
            rows.append(ev_s)

    df = pd.DataFrame(rows)
    df["score_row"] = (
        1.2 * df["knn_pres"].fillna(0.0)
        + 0.9 * df["geodesic_r"].fillna(0.0)
        + 0.8 * df["c_dpt_rho"].fillna(0.0)
        + 0.4 * (df["ora_uniq"].fillna(0.0) / 300.0)
        + 0.6 * df["cos_mean"].fillna(0.0)
        - 1.0 * df["collapsed"].fillna(0.0)
        - 0.4 * df["offdiag_cos"].fillna(0.0)
    )
    df.to_csv(PROBE_DIR / "probe_val_tune.csv", index=False, encoding="utf-8-sig")
    agg = df.groupby(["lambda_man", "ortho_beta"], as_index=False)[["knn_pres", "geodesic_r", "c_dpt_rho", "ora_uniq", "offdiag_cos", "cos_mean", "collapsed", "score_row"]].mean()
    print(agg.sort_values("score_row", ascending=False).round(4).to_string(index=False))
    best = agg.sort_values("score_row", ascending=False).iloc[0]
    return float(best["lambda_man"]), float(best["ortho_beta"])


def run_probe_benchmarks(lambda_man: float, ortho_beta: float) -> None:
    print(f"\n=== [STEP 2] Running 6 Minimal Probe Arms (lambda_man={lambda_man}, ortho_beta={ortho_beta}, lambda_b=1.0) ===", flush=True)
    arms = [
        ("Min-Joint-A", "zero_pca", "joint", "nndsvd", False),
        ("Min-Joint-B", "zero_pca", "joint", "nndsvd", True),
        ("Min-Joint-PCA50", "pca50", "joint", "nndsvd", True),
        ("Min-Joint-SPA", "zero_pca", "joint", "spa", True),
        ("Min-AltMU-NNDSVD", "zero_pca", "alt_mu", "nndsvd", True),
        ("Min-AltMU-SPA", "zero_pca", "alt_mu", "spa", True),
    ]

    rows, stab_rows, hk_rows = [], [], []

    # Real trajectories (3 seeds: 42, 43, 44)
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr]
        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        s_sc = ds["labels_df"]["S_score"].values.astype(np.float32) if rnm == "pancreas" else None
        g2_sc = ds["labels_df"]["G2M_score"].values.astype(np.float32) if rnm == "pancreas" else None

        h_bank: dict[str, list[np.ndarray]] = {a[0]: [] for a in arms}
        for sd in (42, 43, 44):
            b_zero = build_zero_pca_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd)
            b_pca50 = build_pca50_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd)
            for mname, gmode, smode, seed_m, use_bd in arms:
                bnd = b_zero if gmode == "zero_pca" else b_pca50
                fit = fit_minimal_unified(
                    x_tr, latent_dim=k, bundle=bnd, graph_mode=gmode, solver_mode=smode,
                    seed_mode=seed_m, use_batch_dist=use_bd,
                    lambda_man=lambda_man, ortho_beta=ortho_beta, lambda_b=1.0, seed=sd, device=DEV,
                )
                inf = infer_minimal_oos(fit, x_te, device=DEV)
                ev = _eval_minimal_on_split(fit, inf, z_tr, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                if rnm == "pancreas":
                    c_tr_r = _prepare_manifold_repr(fit["c_bar"], False)
                    c_te_r = _prepare_manifold_repr(inf["c_bar"], False)
                    ev["cycle_s_r2"] = _knn_r2(c_tr_r, s_sc[tr], c_te_r, s_sc[te])
                    ev["cycle_g2m_r2"] = _knn_r2(c_tr_r, g2_sc[tr], c_te_r, g2_sc[te])
                ev["dataset"] = rnm
                ev["model"] = mname
                ev["seed"] = sd
                rows.append(ev)
                h_bank[mname].append(fit["h_bar"])
                if sd == 42:
                    hk_rows.append({"dataset": rnm, "model": mname, **strict_hk_audit(fit["h_bar"], ds["gene_names"], fit.get("b_hk")), "offdiag_cos": ev["offdiag_cos"], "ora_uniq": ev["ora_uniq"]})
            print(f"  [{rnm} | seed={sd}] probe arms done.", flush=True)

        # Single-seed strict HK audit on current v3 + key baselines (seed 42)
        gr42 = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=50, seed=42)
        v3_fit = fit_graph_kkt_v3(x_tr, None, latent_dim=k, graph=gr42, gamma_c=5.5, y_mix=0.65, w_geo=0.36, w_loc=0.85, w_rec=1.0, heat_steps=2, seed=42, device=DEV)
        hk_rows.append({"dataset": rnm, "model": "Graph-KKT-MU (v3)", **strict_hk_audit(v3_fit["h_bar"], ds["gene_names"], v3_fit.get("b_hk")), **h_intrinsic_summary(v3_fit["h_bar"], ds["gene_names"]), **run_traceable_ora(v3_fit["h_bar"], ds["gene_names"], libs)})
        for bname, bfit in (
            ("GNMF", fit_gnmf_or_ortho_baseline(x_tr, None, latent_dim=k, graph=gr42, graph_gamma=4.0, ortho_beta=0.40, seed=42, device=DEV)),
            ("scPNMF", fit_scpnmf_baseline(x_tr, latent_dim=k, seed=42, device=DEV)),
            ("NMF-CD", fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=42)),
            ("cNMF", fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, n_jobs=10, seed=42, device=DEV)),
        ):
            hk_rows.append({"dataset": rnm, "model": bname, **strict_hk_audit(bfit["h_bar"], ds["gene_names"], None), **h_intrinsic_summary(bfit["h_bar"], ds["gene_names"]), **run_traceable_ora(bfit["h_bar"], ds["gene_names"], libs)})

        for mname in h_bank:
            stab_rows.append({"dataset": rnm, "model": mname, **stability_j50(h_bank[mname])})

        del ds, cnt_tr, x_tr, x_te
        torch.cuda.empty_cache()
        gc.collect()

    # Synthetic high-HK 5-branch benchmark (5 seeds: 100..104)
    for sd in (100, 101, 102, 103, 104):
        sim = generate_manifold_sim("sim_realspan_hk", seed=sd)
        b_zero = build_zero_pca_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=sd)
        b_pca50 = build_pca50_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=sd)
        for mname, gmode, smode, seed_m, use_bd in arms:
            bnd = b_zero if gmode == "zero_pca" else b_pca50
            fit = fit_minimal_unified(
                sim["x_tr"], latent_dim=sim["k_true"], bundle=bnd, graph_mode=gmode, solver_mode=smode,
                seed_mode=seed_m, use_batch_dist=use_bd,
                lambda_man=lambda_man, ortho_beta=ortho_beta, lambda_b=1.0, seed=sd, device=DEV,
            )
            inf = infer_minimal_oos(fit, sim["x_te"], device=DEV)
            ev = _eval_minimal_on_split(fit, inf, sim["geom_tr"], sim["geom_te"], sim["t_tr"], sim["t_te"], sim["y_tr"], sim["y_te"], seed=sd)
            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], sim["c_star_te"], sim["h_star"])
            ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_h", "e_c_oos", "collapsed", "dead_factors")})
            ev["dataset"] = "sim_realspan_hk"
            ev["model"] = mname
            ev["seed"] = sd
            rows.append(ev)
        print(f"  [sim_realspan_hk | seed={sd}] probe arms done.", flush=True)

    df_by_seed = pd.DataFrame(rows)
    df_by_seed.to_csv(PROBE_DIR / "probe_by_seed.csv", index=False, encoding="utf-8-sig")

    num_cols = [c for c in df_by_seed.columns if c not in ("dataset", "model", "seed")]
    summ_probe = df_by_seed.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ_probe = summ_probe.merge(pd.DataFrame(stab_rows), on=["dataset", "model"], how="left")

    # Merge reference rows from results_v3 for side-by-side comparison
    v3_traj = pd.read_csv(V3_DIR / "real_trajectories_summary.csv")
    v3_sim = pd.read_csv(V3_DIR / "sim_manifolds_summary.csv")
    v3_sim = v3_sim[v3_sim["dataset"] == "sim_realspan_hk"]
    v3_ref = pd.concat([v3_traj, v3_sim], ignore_index=True, sort=False)
    v3_ref["model"] = v3_ref["model"].replace({"Graph-KKT-MU": "Graph-KKT-MU (v3)"})

    merged = pd.concat([summ_probe, v3_ref], ignore_index=True, sort=False)
    merged.to_csv(PROBE_DIR / "probe_summary.csv", index=False, encoding="utf-8-sig")

    hk_df = pd.DataFrame(hk_rows)
    hk_df.to_csv(PROBE_DIR / "probe_hk_audit.csv", index=False, encoding="utf-8-sig")

    print("\n=== [PROBE SUMMARY: REAL TRAJECTORIES] ===")
    rt = merged[merged["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    cols_r = ["dataset", "model", "knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "oos_knn_acc", "cycle_g2m_r2", "ora_uniq", "offdiag_cos", "hk_contam", "hk_contam_ge2", "j50", "train_s"]
    print(rt[[c for c in cols_r if c in rt.columns]].round(4).to_string(index=False))

    print("\n=== [PROBE SUMMARY: SIM_REALSPAN_HK (5 SEEDS)] ===")
    st = merged[merged["dataset"] == "sim_realspan_hk"]
    cols_s = ["model", "knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "cos_mean", "cos_min", "collapsed", "train_s"]
    print(st[[c for c in cols_s if c in st.columns]].round(4).to_string(index=False))

    print("\n=== [STRICT HK AUDIT (SEED 42)] ===")
    print(hk_df[["dataset", "model", "hk_contam_ge4", "hk_contam_ge2", "hk_top50_unique", "hk_h_mass_frac", "b_top50_hk_frac", "b_hk_mass_frac", "offdiag_cos", "ora_uniq"]].round(4).to_string(index=False))


def main() -> None:
    inv = verify_minimal_invariants()
    print(f"[INVARIANTS] {inv}", flush=True)
    lman, ob = run_validation_tune()
    run_probe_benchmarks(lman, ob)
    print("\nMINIMAL PROBE COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
