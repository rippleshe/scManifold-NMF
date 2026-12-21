"""Literature baselines (cNMF, GNMF, LinearSCVI, scPNMF, NMF-CD, NNDSVD-Ortho, NN-AE-Ortho, PCA, DiffusionMap) for scManifold-NMF."""
from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd
from torch import nn
from torch.nn import functional as F

from mf_data import build_train_cell_graph, l1_normalize_ch
from mf_models import (
    EPS_H,
    EPS_PARAM,
    _anchor_h_nndsvd,
    _chunked_recon_mse,
    _fast_h_obj,
    _fast_mse,
    _mu_step_h,
    _nndsvd_init_mats,
    _scale_match_init_fast,
)


# =============================================================================
# 1. Fixed-H NNLS OOS solvers (GPU fast & single-thread CPU CSR timing)
# =============================================================================
@torch.no_grad()
def solve_nnls_fixed_h_gpu(
    x_new: np.ndarray,
    h_raw: np.ndarray,
    steps: int = 300,
    device: str | torch.device = "cuda",
) -> dict:
    dev = torch.device(device if (str(device) == "cuda" and torch.cuda.is_available()) else "cpu")
    t_inf0 = time.perf_counter()
    xt = torch.as_tensor(x_new, dtype=torch.float32, device=dev)
    ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
    h_u = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
    hht = ht @ ht.T
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_k0 = time.perf_counter()
    xht = xt @ ht.T
    c = (xt @ h_u.T).clamp_min(1e-4)
    _scale_match_init_fast(xht, hht, c, c)
    for _ in range(steps):
        c.mul_(xht / (c @ hht).clamp_min(1e-12)).clamp_min_(1e-10)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_k1 = time.perf_counter()
    c_raw = c.cpu().numpy().astype(np.float32)
    t_inf1 = time.perf_counter()
    c_bar, h_bar, _ = l1_normalize_ch(c_raw, h_raw)
    return {
        "c_raw": c_raw,
        "c_bar": c_bar,
        "test_mse": round(_chunked_recon_mse(c_bar, h_bar, x_new), 6),
        "infer_seconds": round(t_inf1 - t_inf0, 6),
        "kernel_seconds": round(t_k1 - t_k0, 6),
    }


def infer_nnls_cpu_csr(x_csr, h_raw: np.ndarray, steps: int = 300, n_repeats: int = 5) -> dict:
    """Single-thread CPU sparse CSR fixed-H NNLS timing."""
    ht = np.maximum(h_raw.T.astype(np.float32, copy=False), 1e-12)
    h_u = (ht / np.maximum(np.linalg.norm(ht, axis=0, keepdims=True), 1e-8)).astype(np.float32)
    hht = (ht.T @ ht).astype(np.float32)

    def _run_once(mat) -> np.ndarray:
        xht = np.asarray(mat @ ht, dtype=np.float32)
        c = np.maximum(np.asarray(mat @ h_u, dtype=np.float32), 1e-4)
        numer = float(np.sum(c * xht, dtype=np.float64))
        denom = max(float(np.sum((c.T @ c).astype(np.float64) * hht.astype(np.float64))), 1e-12)
        c *= max(1e-8, numer / denom)
        for _ in range(steps):
            c *= xht / np.maximum(c @ hht, 1e-12)
            np.maximum(c, 1e-10, out=c)
        return c

    _run_once(x_csr[: min(500, x_csr.shape[0])])
    times = []
    out_c = None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out_c = _run_once(x_csr)
        times.append(time.perf_counter() - t0)
    t_arr = np.asarray(times, dtype=np.float64)
    c_bar, _, _ = l1_normalize_ch(out_c, h_raw)
    return {
        "c_bar": c_bar,
        "median_s": float(np.median(t_arr)),
        "iqr_s": float(np.quantile(t_arr, 0.75) - np.quantile(t_arr, 0.25)),
    }


# =============================================================================
# 2. cNMF (Kotliar et al., eLife 2019)
# =============================================================================
def _cnmf_one_restart(x_scaled: np.ndarray, k: int, max_iter: int, seed: int) -> np.ndarray:
    nmf = NMF(n_components=k, init="random", solver="cd", beta_loss="frobenius", max_iter=max_iter, tol=1e-4, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        nmf.fit(x_scaled)
    h = np.asarray(nmf.components_, dtype=np.float32)
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return h


def fit_cnmf_baseline(
    cnt_train: np.ndarray,
    latent_dim: int = 10,
    n_restarts: int = 20,
    max_iter: int = 400,
    rho_frac: float = 0.30,
    tau: float = 0.20,
    n_jobs: int = 10,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Faithful Kotliar et al. (eLife 2019) consensus NMF on unit-variance train counts."""
    t0 = time.perf_counter()
    g_std = np.maximum(cnt_train.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    x_tr_sc = (cnt_train / g_std).astype(np.float32)
    x_tr_csr = sparse.csr_matrix(x_tr_sc)
    del x_tr_sc

    n_jobs_eff = min(n_jobs, 6 if cnt_train.shape[0] > 25000 else 10)
    try:
        h_list = Parallel(n_jobs=n_jobs_eff, backend="loky")(
            delayed(_cnmf_one_restart)(x_tr_csr, latent_dim, max_iter, seed + r) for r in range(n_restarts)
        )
    except Exception:
        h_list = [_cnmf_one_restart(x_tr_csr, latent_dim, max_iter, seed + r) for r in range(n_restarts)]
    pool = np.vstack(h_list)
    n_nbr = max(2, int(round(rho_frac * n_restarts)))
    nn = NearestNeighbors(n_neighbors=min(n_nbr + 1, len(pool)), metric="euclidean", n_jobs=1).fit(pool)
    dists, _ = nn.kneighbors(pool)
    mean_d = dists[:, 1:].mean(axis=1)
    keep = mean_d < tau
    tau_used = tau
    if int(keep.sum()) < max(latent_dim * 2, int(0.30 * len(pool))):
        tau_used = float(np.quantile(mean_d, 0.80))
        keep = mean_d <= tau_used
    pool_f = pool[keep]
    km = KMeans(n_clusters=latent_dim, n_init=10, random_state=seed).fit(pool_f)
    h_cons = np.vstack([np.median(pool_f[km.labels_ == j], axis=0) for j in range(latent_dim)]).astype(np.float32)
    h_cons = np.maximum(h_cons, 1e-12)
    h_sc_bar = h_cons / np.maximum(h_cons.sum(axis=1, keepdims=True), 1e-12)
    elapsed = round(time.perf_counter() - t0, 2)

    # Fit train usages on unit-variance counts via 500-step fixed-H NNLS
    u_tr = solve_nnls_fixed_h_gpu((cnt_train / g_std).astype(np.float32), h_sc_bar, steps=500, device=device)["c_raw"]
    # Map consensus H back to raw count units for apples-to-apples H gene weight / ORA / cosine comparison
    h_raw_cnt = (h_sc_bar * g_std).astype(np.float32)
    c_bar_tr, h_bar, dead = l1_normalize_ch(u_tr, h_raw_cnt)
    return {
        "h_sc_bar": h_sc_bar,
        "g_std": g_std,
        "h_raw": h_raw_cnt,
        "h_bar": h_bar,
        "c_bar": c_bar_tr,
        "dead_factors": dead,
        "kept_frac": round(float(keep.mean()), 4),
        "tau_used": round(tau_used, 4),
        "elapsed_seconds": elapsed,
        "device": torch.device(device if torch.cuda.is_available() else "cpu"),
    }


def infer_cnmf_oos(fit_res: dict, cnt_new: np.ndarray, steps: int = 500) -> dict:
    x_sc = (cnt_new / fit_res["g_std"]).astype(np.float32)
    res = solve_nnls_fixed_h_gpu(x_sc, fit_res["h_sc_bar"], steps=steps, device=fit_res["device"])
    c_bar, _, _ = l1_normalize_ch(res["c_raw"], fit_res["h_raw"])
    res["c_bar"] = c_bar
    return res


# =============================================================================
# 3. GNMF (Cai et al., TPAMI 2011) & NNDSVD-Ortho
# =============================================================================
def fit_gnmf_or_ortho_baseline(
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    graph: dict | None = None,
    graph_gamma: float = 0.20,
    ortho_beta: float = 0.15,
    max_rounds: int = 400,
    eval_every: int = 25,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """GNMF (graph_gamma > 0, no encoder) or NNDSVD-Ortho (graph_gamma == 0, no encoder)."""
    torch.manual_seed(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    n_cells = xt.shape[0]
    x_sq_va = float((xv * xv).sum(dtype=torch.float64).item())

    t0 = time.perf_counter()
    if graph_gamma > 0.0 and graph is None:
        graph = build_train_cell_graph(x_train, k_nbr=15, n_pcs=50, seed=seed)

    c_mat, h_mat = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
    with torch.no_grad():
        h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
        _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, c_mat, c_mat)

        s_gpu = d_gpu = None
        if graph_gamma > 0.0 and graph is not None:
            sh = graph["s_hat"].tocoo()
            idx_t = torch.as_tensor(np.vstack([sh.row, sh.col]), dtype=torch.long, device=dev)
            val_t = torch.as_tensor(sh.data, dtype=torch.float32, device=dev)
            s_gpu = torch.sparse_coo_tensor(idx_t, val_t, size=(n_cells, n_cells)).coalesce()
            d_gpu = torch.as_tensor(graph["d_hat"], dtype=torch.float32, device=dev)[:, None]

        best_val = float("inf")
        best_c, best_h = c_mat.clone(), h_mat.clone()
        for rnd in range(1, max_rounds + 1):
            num_c = xt @ h_mat.T
            den_c = c_mat @ (h_mat @ h_mat.T)
            if s_gpu is not None:
                num_c = num_c + graph_gamma * torch.sparse.mm(s_gpu, c_mat)
                den_c = den_c + graph_gamma * (d_gpu * c_mat)
            c_mat.mul_(num_c / den_c.clamp_min(1e-12)).clamp_min_(EPS_H)
            _mu_step_h(xt, c_mat, h_mat, ortho_beta=ortho_beta)

            if rnd % eval_every == 0 or rnd == max_rounds:
                if x_val is not None:
                    hu = h_mat / torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
                    hht = h_mat @ h_mat.T
                    xvh = xv @ h_mat.T
                    c_va = (xv @ hu.T).clamp_min(1e-4)
                    _scale_match_init_fast(xvh, hht, c_va, c_va)
                    for _ in range(50):
                        c_va.mul_(xvh / (c_va @ hht).clamp_min(1e-12)).clamp_min_(1e-10)
                    v_mse = _fast_mse(x_sq_va, c_va, xvh, hht, float(xv.numel()))
                else:
                    v_mse = _fast_mse(float((xt * xt).sum(dtype=torch.float64).item()), c_mat, xt @ h_mat.T, h_mat @ h_mat.T, float(xt.numel()))
                if v_mse < best_val:
                    best_val = v_mse
                    best_c, best_h = c_mat.clone(), h_mat.clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)
    c_raw = best_c.cpu().numpy().astype(np.float32)
    h_raw = best_h.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {"c_bar": c_bar, "h_bar": h_bar, "h_raw": h_raw, "dead_factors": dead, "elapsed_seconds": elapsed, "device": dev}


# =============================================================================
# 4. Official LinearSCVI (scvi.model.LinearSCVI, Svensson et al., Bioinformatics 2020)
# =============================================================================
def fit_linear_scvi_baseline(
    x_train_log: np.ndarray,
    cnt_train: np.ndarray,
    x_val_log: np.ndarray | None = None,
    cnt_val: np.ndarray | None = None,
    latent_dim: int = 10,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    lr: float = 5e-3,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Official scvi-tools LinearSCVI (NB likelihood) trained strictly on train/validation counts."""
    import anndata as ad
    import scvi

    logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)
    scvi.settings.seed = int(seed)
    n_tr = int(cnt_train.shape[0])
    n_va = int(cnt_val.shape[0]) if cnt_val is not None else 0
    if n_va >= 32:
        x_in = np.vstack([cnt_train, cnt_val]).astype(np.float32, copy=False)
        tr_frac = float(n_tr) / float(n_tr + n_va)
        va_frac = 1.0 - tr_frac
    else:
        x_in = cnt_train.astype(np.float32, copy=False)
        tr_frac = 0.875
        va_frac = 0.125

    n_tot, n_genes = x_in.shape
    gene_ids = [f"G{i}" for i in range(n_genes)]
    ad_trva = ad.AnnData(X=sparse.csr_matrix(x_in))
    ad_trva.var_names = gene_ids
    scvi.model.LinearSCVI.setup_anndata(ad_trva)

    if max_epochs is None:
        max_epochs = 220 if n_tot <= 20000 else 120
    if batch_size is None:
        batch_size = 256 if n_tot <= 10000 else 512

    use_gpu = (device == "cuda") and torch.cuda.is_available()
    t0 = time.perf_counter()
    model = scvi.model.LinearSCVI(ad_trva, n_latent=latent_dim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.train(
            max_epochs=max_epochs,
            train_size=tr_frac,
            validation_size=va_frac,
            shuffle_set_split=True,
            early_stopping=True,
            early_stopping_patience=12,
            check_val_every_n_epoch=5,
            accelerator="gpu" if use_gpu else "cpu",
            devices=1,
            batch_size=batch_size,
            plan_kwargs={"lr": lr},
            enable_progress_bar=False,
        )
    if use_gpu:
        torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 3)

    ad_tr_only = ad.AnnData(X=sparse.csr_matrix(cnt_train.astype(np.float32, copy=False)))
    ad_tr_only.var_names = gene_ids
    z_tr = model.get_latent_representation(ad_tr_only).astype(np.float32)
    w_dec = model.get_loadings().values.T.astype(np.float32)
    h_pos = np.maximum(w_dec, 0.0).astype(np.float32)
    h_bar = h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1e-12)
    dead = int((h_pos.sum(axis=1) <= 1e-12).sum())
    return {
        "model": model,
        "gene_ids": gene_ids,
        "c_manifold_tr": z_tr,
        "c_bar": np.maximum(z_tr, 0.0),
        "h_raw": h_pos,
        "h_bar": h_bar,
        "w_dec": w_dec,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": torch.device("cuda" if use_gpu else "cpu"),
        "is_unconstrained": True,
    }


def infer_linear_scvi_oos(fit_res: dict, cnt_test: np.ndarray) -> dict:
    import anndata as ad

    model = fit_res["model"]
    ad_te = ad.AnnData(X=sparse.csr_matrix(cnt_test.astype(np.float32, copy=False)))
    ad_te.var_names = fit_res["gene_ids"]
    t0 = time.perf_counter()
    z_te = model.get_latent_representation(ad_te).astype(np.float32)
    if fit_res["device"].type == "cuda":
        torch.cuda.synchronize(fit_res["device"])
    t1 = time.perf_counter()
    return {
        "c_manifold": z_te,
        "c_bar": np.maximum(z_te, 0.0),
        "infer_seconds": round(t1 - t0, 6),
        "kernel_seconds": round(t1 - t0, 6),
    }


fit_ldvae_baseline = fit_linear_scvi_baseline
infer_ldvae_oos = infer_linear_scvi_oos


# =============================================================================
# 4b. Classic NMF-CD (scikit-learn NNDSVDA + Coordinate Descent on log1p)
# =============================================================================
def fit_nmf_cd_baseline(x_train: np.ndarray, latent_dim: int = 10, max_iter: int = 500, seed: int = 42) -> dict:
    """Standard sklearn NMF(init='nndsvda', solver='cd') on normalized log1p X_train."""
    t0 = time.perf_counter()
    x_sp = sparse.csr_matrix(x_train) if x_train.shape[0] > 20000 else x_train
    nmf = NMF(n_components=latent_dim, init="nndsvda", solver="cd", beta_loss="frobenius", max_iter=max_iter, tol=1e-4, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        c_raw = nmf.fit_transform(x_sp).astype(np.float32)
    h_raw = np.maximum(np.asarray(nmf.components_, dtype=np.float32), 1e-12)
    elapsed = round(time.perf_counter() - t0, 3)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {"nmf": nmf, "h_raw": h_raw, "h_bar": h_bar, "c_bar": c_bar, "dead_factors": dead, "elapsed_seconds": elapsed}


def infer_nmf_cd_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    x_sp = sparse.csr_matrix(x_test) if x_test.shape[0] > 20000 else x_test
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        c_raw = fit_res["nmf"].transform(x_sp).astype(np.float32)
    t1 = time.perf_counter()
    c_bar, _, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    return {
        "c_bar": c_bar,
        "test_mse": round(_chunked_recon_mse(c_bar, fit_res["h_bar"], x_test), 6),
        "infer_seconds": round(t1 - t0, 6),
        "kernel_seconds": round(t1 - t0, 6),
    }


# =============================================================================
# 4c. DiffusionMap (Scanpy Diffusion Map + Leak-Free Nystrom Kernel OOS Ref)
# =============================================================================
def fit_diffmap_baseline(x_train: np.ndarray, latent_dim: int = 10, k_nbr: int = 15, n_pcs: int = 50, seed: int = 42) -> dict:
    """Non-linear spectral manifold reference (scanpy.tl.diffmap) without additive H programs."""
    import anndata as ad
    import scanpy as sc

    t0 = time.perf_counter()
    n_tr, n_genes = x_train.shape
    n_comp = min(n_pcs, n_tr - 1, n_genes - 1)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    z_tr = pca.fit_transform(x_train).astype(np.float32)

    ad_tr = ad.AnnData(X=np.zeros((n_tr, 2), dtype=np.float32))
    ad_tr.obsm["X_pca"] = z_tr
    sc.pp.neighbors(ad_tr, n_neighbors=min(k_nbr, max(2, n_tr - 1)), use_rep="X_pca", random_state=seed)
    sc.tl.diffmap(ad_tr, n_comps=latent_dim + 1)
    dm_tr = np.asarray(ad_tr.obsm["X_diffmap"][:, 1 : latent_dim + 1], dtype=np.float32)
    dm_tr = np.nan_to_num(dm_tr, nan=0.0, posinf=0.0, neginf=0.0)

    k_eff = min(k_nbr, max(1, n_tr - 1))
    nn_fit = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(z_tr)
    d_self, _ = nn_fit.kneighbors(z_tr)
    sigma_tr = np.maximum(d_self[:, -1], 1e-4)
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "pca": pca,
        "nn_fit": nn_fit,
        "sigma_tr": sigma_tr,
        "dm_tr": dm_tr,
        "c_manifold_tr": dm_tr,
        "c_bar": dm_tr,
        "elapsed_seconds": elapsed,
        "is_unconstrained": True,
        "is_spectral_ref": True,
    }


def infer_diffmap_oos(fit_res: dict, x_test: np.ndarray, k_nbr: int = 15) -> dict:
    t0 = time.perf_counter()
    z_te = fit_res["pca"].transform(x_test).astype(np.float32)
    k_eff = min(k_nbr, fit_res["dm_tr"].shape[0])
    d_te, idx_te = fit_res["nn_fit"].kneighbors(z_te, n_neighbors=k_eff)
    sig_j = fit_res["sigma_tr"][idx_te]
    w = np.exp(-(d_te ** 2) / np.maximum(sig_j ** 2, 1e-8))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    dm_te = np.einsum("ij,ijk->ik", w.astype(np.float32), fit_res["dm_tr"][idx_te]).astype(np.float32)
    t1 = time.perf_counter()
    return {"c_manifold": dm_te, "c_bar": dm_te, "infer_seconds": round(t1 - t0, 6), "kernel_seconds": round(t1 - t0, 6)}


# =============================================================================
# 5. scPNMF (Song et al., Bioinformatics 2021)
# =============================================================================
def fit_scpnmf_baseline(
    x_train: np.ndarray,
    latent_dim: int = 10,
    max_iter: int = 500,
    tol: float = 1e-4,
    zerotol: float = 1e-10,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()
    u_init, _, _ = randomized_svd(x_train.T, n_components=latent_dim, random_state=seed)
    w_init = np.abs(u_init).astype(np.float32)

    with torch.no_grad():
        xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
        w = torch.as_tensor(w_init, dtype=torch.float32, device=dev).clamp_min(zerotol)
        gx = (xt.T @ xt) / float(xt.shape[0])
        for _ in range(max_iter):
            w_old = w.clone()
            xxw = gx @ w
            den = (w @ (w.T @ xxw) + xxw @ (w.T @ w)).clamp_min(zerotol)
            w = w * ((2.0 * xxw) / den)
            spec = float(torch.linalg.matrix_norm(w, ord=2).item())
            w.div_(max(spec, 1e-12))
            w = torch.where(w < zerotol, torch.zeros_like(w), w)
            if float((torch.linalg.norm(w - w_old) / torch.linalg.norm(w_old).clamp_min(1e-12)).item()) < tol:
                break
        c_raw = (xt @ w).cpu().numpy().astype(np.float32)
        h_raw = w.T.cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "w_mat": h_raw.T.copy(),
        "h_raw": h_raw,
        "h_bar": h_bar,
        "c_bar": c_bar,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


@torch.no_grad()
def infer_linear_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    dev = fit_res["device"]
    t0 = time.perf_counter()
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
    wt = torch.as_tensor(fit_res["w_mat"], dtype=torch.float32, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    tk0 = time.perf_counter()
    c_raw = (xt @ wt).clamp_min(0.0).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    tk1 = time.perf_counter()
    t1 = time.perf_counter()
    c_bar, _, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    return {
        "c_bar": c_bar,
        "test_mse": round(_chunked_recon_mse(c_bar, fit_res["h_bar"], x_test), 6),
        "infer_seconds": round(t1 - t0, 6),
        "kernel_seconds": round(tk1 - tk0, 6),
    }


# =============================================================================
# 6. Fair 1-Layer ReLU Non-Negative Autoencoder (NN-AE-Ortho) & PCA
# =============================================================================
def fit_nn_ae_ortho_baseline(
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    ortho_beta: float = 0.15,
    anchor_steps: int = 60,
    epochs: int = 240,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    torch.manual_seed(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    n_cells, n_genes = xt.shape
    t0 = time.perf_counter()

    h_anc = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=anchor_steps, ortho_beta=ortho_beta)
    with torch.no_grad():
        h_u = h_anc / torch.linalg.norm(h_anc, dim=1, keepdim=True).clamp_min(1e-8)
        w_init = h_u.T.clamp_min(1e-4).clone()
        _scale_match_init_fast(xt @ h_anc.T, h_anc @ h_anc.T, xt @ w_init, w_init)

    w_enc = nn.Parameter(w_init)
    h_dec = nn.Parameter(h_anc.clone())
    opt = torch.optim.Adam([w_enc, h_dec], lr=lr)
    eye_k = torch.eye(latent_dim, device=dev)

    best_va = float("inf")
    best_w, best_h = w_enc.detach().clone(), h_dec.detach().clone()
    x_sq_va = float((xv * xv).sum(dtype=torch.float64).item())

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_cells, device=dev)
        for s in range(0, n_cells, batch_size):
            xb = xt[perm[s : s + batch_size]]
            cb = F.relu(xb @ w_enc)
            rec = 0.5 * ((cb @ h_dec - xb) ** 2).sum() / float(xb.shape[0])
            loss = rec + (0.25 * ortho_beta * ((h_dec @ h_dec.T - eye_k) ** 2).sum() if ortho_beta > 0.0 else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                w_enc.clamp_min_(0.0)
                h_dec.clamp_min_(1e-10)
        if ep % 15 == 0 or ep == epochs:
            with torch.no_grad():
                c_va = F.relu(xv @ w_enc)
                v_mse = _fast_mse(x_sq_va, c_va, xv @ h_dec.T, h_dec @ h_dec.T, float(xv.numel()))
                if v_mse < best_va:
                    best_va = v_mse
                    best_w, best_h = w_enc.detach().clone(), h_dec.detach().clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)
    w_np = best_w.cpu().numpy().astype(np.float32)
    h_np = best_h.cpu().numpy().astype(np.float32)
    c_raw = np.maximum(x_train @ w_np, 0.0)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_np)
    return {"w_mat": w_np, "h_raw": h_np, "h_bar": h_bar, "c_bar": c_bar, "dead_factors": dead, "elapsed_seconds": elapsed, "device": dev}


def fit_pca_baseline(x_train: np.ndarray, latent_dim: int = 10, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    pca = PCA(n_components=latent_dim, svd_solver="randomized", random_state=seed)
    c_tr = pca.fit_transform(x_train).astype(np.float32)
    elapsed = round(time.perf_counter() - t0, 3)
    comp = np.maximum(pca.components_, 0.0).astype(np.float32)
    h_bar = comp / np.maximum(comp.sum(axis=1, keepdims=True), 1e-12)
    return {"pca": pca, "c_manifold_tr": c_tr, "c_bar": c_tr, "h_bar": h_bar, "h_raw": comp, "elapsed_seconds": elapsed, "is_unconstrained": True}


def infer_pca_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    t0 = time.perf_counter()
    c_te = fit_res["pca"].transform(x_test).astype(np.float32)
    elapsed = round(time.perf_counter() - t0, 6)
    return {"c_manifold": c_te, "c_bar": c_te, "infer_seconds": elapsed, "kernel_seconds": elapsed}
