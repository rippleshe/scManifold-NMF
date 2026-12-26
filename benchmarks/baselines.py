"""Focused, leak-free baseline suite (5 NMF competitors + 1 modern deep linear VAE + 1 PCA reference).

All methods train strictly on X_train (zero validation/test leakage):
  1. cNMF   (Kotliar et al., eLife 2019)          — consensus NMF on unit-variance counts
  2. scHPF  (Levitin et al., MSB 2019)            — GPU exact CAVI Gamma-Poisson on raw UMI counts
  3. scPNMF (Song et al., Bioinformatics 2021)    — projective orthogonal NMF (W = H^T)
  4. GNMF   (Cai et al., TPAMI 2011)              — graph-regularized NMF (train-only, fixed-H NNLS OOS)
  5. NMF-CD (scikit-learn)                        — standard NNDSVDA coordinate-descent NMF
  6. LDVAE  (Svensson et al., Bioinformatics 2020)— scvi-tools LinearSCVI deep inductive NB linear-decoder VAE
  7. PCA    (Unconstrained Reference)             — signed linear projection reference
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import torch
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

from scmanifold_nmf import EPS_H, l1_normalize_ch

from .data import build_pca_cell_graph


@torch.no_grad()
def scale_match_init(xht: torch.Tensor, hh: torch.Tensor, c_init: torch.Tensor, target: torch.Tensor) -> None:
    """Least-squares scalar rescaling helper for baseline NNLS / GNMF initialization."""
    numer = float((c_init * xht).sum(dtype=torch.float64).item())
    denom = max(float(((c_init.T @ c_init).to(torch.float64) * hh.to(torch.float64)).sum().item()), 1e-12)
    target.mul_(max(1e-8, numer / denom))


# =============================================================================
# Shared NNLS OOS Solvers (GPU fast & single-thread CPU CSR timing)
# =============================================================================
@torch.no_grad()
def solve_nnls_fixed_h_gpu(
    x_new: np.ndarray,
    h_raw: np.ndarray,
    steps: int = 300,
    device: str | torch.device = "cuda",
) -> dict:
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()
    xt = torch.as_tensor(x_new, dtype=torch.float32, device=dev)
    ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
    h_u = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
    hht = ht @ ht.T
    xht = xt @ ht.T
    c = (xt @ h_u.T).clamp_min(1e-4)
    scale_match_init(xht, hht, c, c)
    for _ in range(steps):
        c.mul_(xht / (c @ hht).clamp_min(1e-12)).clamp_min_(1e-10)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    c_raw = c.cpu().numpy().astype(np.float32)
    elapsed = round(time.perf_counter() - t0, 6)
    c_bar, _, _ = l1_normalize_ch(c_raw, h_raw)
    return {"c_raw": c_raw, "c_bar": c_bar, "infer_seconds": elapsed}


def infer_nnls_cpu_csr(x_csr: sparse.csr_matrix, h_raw: np.ndarray, steps: int = 300, n_repeats: int = 5) -> dict:
    """Single-thread CPU sparse CSR fixed-H NNLS timing."""
    ht = np.maximum(h_raw.T.astype(np.float32, copy=False), 1e-12)
    h_u = (ht / np.maximum(np.linalg.norm(ht, axis=0, keepdims=True), 1e-8)).astype(np.float32)
    hht = (ht.T @ ht).astype(np.float32)

    def _run_once(mat: sparse.csr_matrix) -> np.ndarray:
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
# 1. cNMF (Kotliar et al., eLife 2019)
# =============================================================================
def _cnmf_one_restart(x_scaled: sparse.csr_matrix, k: int, max_iter: int, seed: int) -> np.ndarray:
    nmf = NMF(
        n_components=k, init="random", solver="cd", beta_loss="frobenius",
        max_iter=max_iter, tol=1e-4, random_state=seed,
    )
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
    n_jobs: int = 6,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    g_std = np.maximum(cnt_train.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    x_tr_csr = sparse.csr_matrix((cnt_train / g_std).astype(np.float32))

    try:
        h_list = Parallel(n_jobs=n_jobs, backend="loky")(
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
    if int(keep.sum()) < max(latent_dim * 2, int(0.30 * len(pool))):
        keep = mean_d <= float(np.quantile(mean_d, 0.80))
    pool_f = pool[keep]
    km = KMeans(n_clusters=latent_dim, n_init=10, random_state=seed).fit(pool_f)
    h_cons = np.vstack([np.median(pool_f[km.labels_ == j], axis=0) for j in range(latent_dim)]).astype(np.float32)
    h_cons = np.maximum(h_cons, 1e-12)
    h_sc_bar = h_cons / np.maximum(h_cons.sum(axis=1, keepdims=True), 1e-12)
    elapsed = round(time.perf_counter() - t0, 3)

    u_tr = solve_nnls_fixed_h_gpu((cnt_train / g_std).astype(np.float32), h_sc_bar, steps=500, device=device)["c_raw"]
    h_raw_cnt = (h_sc_bar * g_std).astype(np.float32)
    c_bar_tr, h_bar, dead = l1_normalize_ch(u_tr, h_raw_cnt)
    return {
        "h_sc_bar": h_sc_bar,
        "g_std": g_std,
        "h_raw": h_raw_cnt,
        "h_bar": h_bar,
        "c_bar": c_bar_tr,
        "u_sc_tr": u_tr,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": torch.device(device if torch.cuda.is_available() else "cpu"),
    }


def infer_cnmf_oos(fit_res: dict, cnt_new: np.ndarray, steps: int = 500) -> dict:
    x_sc = (cnt_new / fit_res["g_std"]).astype(np.float32)
    res = solve_nnls_fixed_h_gpu(x_sc, fit_res["h_sc_bar"], steps=steps, device=fit_res["device"])
    res["u_sc_te"] = res["c_raw"].copy()
    c_bar, _, _ = l1_normalize_ch(res["c_raw"], fit_res["h_raw"])
    res["c_bar"] = c_bar
    return res


# =============================================================================
# 2. scHPF (Levitin et al., MSB 2019) — Exact GPU 2D-GEMM CAVI
# =============================================================================
def _empirical_bayes_rates(counts: np.ndarray, ap: float, cp: float) -> tuple[float, float]:
    cell_sums = np.maximum(counts.sum(axis=1).astype(np.float64), 1.0)
    gene_sums = np.maximum(counts.sum(axis=0).astype(np.float64), 1.0)

    def _match(sums: np.ndarray, shape_prior: float) -> float:
        m, v = float(np.mean(sums)), float(np.var(sums))
        if v <= 1e-8 or m <= 1e-8:
            return 1.0
        return float(np.clip(shape_prior * (m / max(v, m)), 1e-4, 1e4))

    return _match(cell_sums, ap), _match(gene_sums, cp)


@torch.no_grad()
def fit_schpf_baseline(
    cnt_train: np.ndarray,
    latent_dim: int = 10,
    a: float = 0.3,
    ap: float = 1.0,
    c: float = 0.3,
    cp: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-3,
    batch_size: int = 2048,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    u_np = np.maximum(np.asarray(cnt_train, dtype=np.float32), 0.0)
    n_cells, n_genes = u_np.shape
    k = int(latent_dim)
    bp, dp = _empirical_bayes_rates(u_np, ap, cp)
    xi_rate_prior, eta_rate_prior = ap * bp, cp * dp

    rng = np.random.default_rng(seed)
    k_shp = torch.full((n_cells, 1), ap + k * a, dtype=torch.float32, device=dev)
    t_shp = torch.full((n_genes, 1), cp + k * c, dtype=torch.float32, device=dev)
    g_shp = torch.as_tensor(rng.uniform(0.5, 1.5, size=(n_cells, k)), dtype=torch.float32, device=dev)
    g_rte = torch.as_tensor(rng.uniform(0.5, 1.5, size=(n_cells, k)), dtype=torch.float32, device=dev)
    l_shp = torch.as_tensor(rng.uniform(0.5, 1.5, size=(n_genes, k)), dtype=torch.float32, device=dev)
    l_rte = torch.as_tensor(rng.uniform(0.5, 1.5, size=(n_genes, k)), dtype=torch.float32, device=dev)
    k_rte = xi_rate_prior + (g_shp / g_rte).sum(dim=1, keepdim=True)
    t_rte = eta_rate_prior + (l_shp / l_rte).sum(dim=1, keepdim=True)

    u_on_gpu = (dev.type == "cuda") and (n_cells * n_genes * 4 < 600 * 1024 * 1024)
    u_all = torch.as_tensor(u_np, dtype=torch.float32, device=dev) if u_on_gpu else None

    prev_h = None
    converged = False
    n_iters = max_iter
    for it in range(1, max_iter + 1):
        elog_th = torch.digamma(g_shp.clamp_min(1e-6)) - torch.log(g_rte.clamp_min(1e-8))
        elog_bt = torch.digamma(l_shp.clamp_min(1e-6)) - torch.log(l_rte.clamp_min(1e-8))
        th_tilde = torch.exp(elog_th - elog_th.max(dim=1, keepdim=True).values)
        bt_tilde = torch.exp(elog_bt - elog_bt.max(dim=1, keepdim=True).values)

        acc_g = torch.zeros((n_cells, k), dtype=torch.float32, device=dev)
        acc_l = torch.zeros((n_genes, k), dtype=torch.float32, device=dev)
        for start in range(0, n_cells, batch_size):
            end = min(start + batch_size, n_cells)
            u_b = u_all[start:end] if u_on_gpu else torch.as_tensor(u_np[start:end], dtype=torch.float32, device=dev)
            th_b = th_tilde[start:end]
            r_b = u_b / (th_b @ bt_tilde.T).clamp_min(1e-12)
            acc_g[start:end] = th_b * (r_b @ bt_tilde)
            acc_l.add_(bt_tilde * (r_b.T @ th_b))

        e_beta = l_shp / l_rte.clamp_min(1e-8)
        g_shp = a + acc_g
        g_rte = (k_shp / k_rte.clamp_min(1e-8)) + e_beta.sum(dim=0, keepdim=True)
        e_theta = g_shp / g_rte.clamp_min(1e-8)
        k_rte = xi_rate_prior + e_theta.sum(dim=1, keepdim=True)

        l_shp = c + acc_l
        l_rte = (t_shp / t_rte.clamp_min(1e-8)) + e_theta.sum(dim=0, keepdim=True)
        e_beta = l_shp / l_rte.clamp_min(1e-8)
        t_rte = eta_rate_prior + e_beta.sum(dim=1, keepdim=True)

        if it % 10 == 0 or it == max_iter:
            h_cur = e_beta.T
            h_cur = h_cur / h_cur.sum(dim=1, keepdim=True).clamp_min(1e-12)
            if prev_h is not None:
                if float(torch.linalg.norm(h_cur - prev_h) / torch.linalg.norm(prev_h).clamp_min(1e-8)) < tol and it >= 30:
                    converged = True
                    n_iters = it
                    break
            prev_h = h_cur.clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    c_raw = (g_shp / g_rte.clamp_min(1e-8)).cpu().numpy().astype(np.float32)
    e_xi = (k_shp / k_rte.clamp_min(1e-8)).cpu().numpy().astype(np.float32)
    c_cell_score = (c_raw * e_xi).astype(np.float32)
    h_raw = (l_shp / l_rte.clamp_min(1e-8)).T.cpu().numpy().astype(np.float32)
    e_eta = (t_shp / t_rte.clamp_min(1e-8)).cpu().numpy().reshape(-1).astype(np.float32)
    h_gene_score_raw = (h_raw * e_eta[None, :]).astype(np.float32)
    h_gene_score = (h_gene_score_raw / np.maximum(h_gene_score_raw.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "c_raw": c_raw, "c_bar": c_bar, "c_cell_score": c_cell_score,
        "h_raw": h_raw, "h_bar": h_bar,
        "h_gene_score": h_gene_score, "e_eta": e_eta,
        "l_shp": l_shp.cpu(), "l_rte": l_rte.cpu(),
        "a": a, "ap": ap, "xi_rate_prior": xi_rate_prior,
        "n_iters": n_iters, "converged": converged,
        "dead_factors": dead, "elapsed_seconds": elapsed, "device": dev,
    }


@torch.no_grad()
def infer_schpf_oos(
    fit_res: dict,
    cnt_new: np.ndarray,
    max_iter: int = 80,
    tol: float = 1e-3,
    batch_size: int = 2048,
    seed: int = 42,
) -> dict:
    dev = fit_res["device"]
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    u_np = np.maximum(np.asarray(cnt_new, dtype=np.float32), 0.0)
    n_cells, n_genes = u_np.shape
    l_shp = fit_res["l_shp"].to(dev)
    l_rte = fit_res["l_rte"].to(dev)
    k = l_shp.shape[1]
    a, ap, xi_rate_prior = float(fit_res["a"]), float(fit_res["ap"]), float(fit_res["xi_rate_prior"])

    elog_bt = torch.digamma(l_shp.clamp_min(1e-6)) - torch.log(l_rte.clamp_min(1e-8))
    bt_tilde = torch.exp(elog_bt - elog_bt.max(dim=1, keepdim=True).values)
    e_beta_sum = (l_shp / l_rte.clamp_min(1e-8)).sum(dim=0, keepdim=True)

    k_shp = torch.full((n_cells, 1), ap + k * a, dtype=torch.float32, device=dev)
    g_shp = torch.full((n_cells, k), 1.0, dtype=torch.float32, device=dev)
    g_rte = torch.full((n_cells, k), 1.0, dtype=torch.float32, device=dev)
    k_rte = xi_rate_prior + (g_shp / g_rte).sum(dim=1, keepdim=True)

    u_on_gpu = (dev.type == "cuda") and (n_cells * n_genes * 4 < 600 * 1024 * 1024)
    u_all = torch.as_tensor(u_np, dtype=torch.float32, device=dev) if u_on_gpu else None

    prev_c = None
    for it in range(1, max_iter + 1):
        elog_th = torch.digamma(g_shp.clamp_min(1e-6)) - torch.log(g_rte.clamp_min(1e-8))
        th_tilde = torch.exp(elog_th - elog_th.max(dim=1, keepdim=True).values)
        acc_g = torch.zeros((n_cells, k), dtype=torch.float32, device=dev)
        for start in range(0, n_cells, batch_size):
            end = min(start + batch_size, n_cells)
            u_b = u_all[start:end] if u_on_gpu else torch.as_tensor(u_np[start:end], dtype=torch.float32, device=dev)
            th_b = th_tilde[start:end]
            r_b = u_b / (th_b @ bt_tilde.T).clamp_min(1e-12)
            acc_g[start:end] = th_b * (r_b @ bt_tilde)

        g_shp = a + acc_g
        g_rte = (k_shp / k_rte.clamp_min(1e-8)) + e_beta_sum
        e_theta = g_shp / g_rte.clamp_min(1e-8)
        k_rte = xi_rate_prior + e_theta.sum(dim=1, keepdim=True)

        if it % 10 == 0 or it == max_iter:
            c_cur = e_theta / e_theta.sum(dim=1, keepdim=True).clamp_min(1e-12)
            if prev_c is not None:
                if float(torch.linalg.norm(c_cur - prev_c) / torch.linalg.norm(prev_c).clamp_min(1e-8)) < tol and it >= 20:
                    break
            prev_c = c_cur.clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 6)
    c_raw = (g_shp / g_rte.clamp_min(1e-8)).cpu().numpy().astype(np.float32)
    e_xi = (k_shp / k_rte.clamp_min(1e-8)).cpu().numpy().astype(np.float32)
    c_cell_score = (c_raw * e_xi).astype(np.float32)
    c_bar, _, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    return {"c_raw": c_raw, "c_bar": c_bar, "c_cell_score": c_cell_score, "infer_seconds": elapsed}


# =============================================================================
# 3. scPNMF (Song et al., Bioinformatics 2021)
# =============================================================================
def fit_scpnmf_baseline(
    x_train: np.ndarray,
    latent_dim: int = 10,
    max_iter: int = 500,
    tol: float = 1e-4,
    zerotol: float = 1e-10,
    init_method: str = "abs_svd",
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Euclidean Projective NMF (Yang & Oja 2010 / scPNMF Step 1 without R basis selection)."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()
    if init_method == "abs_svd":
        u_init, _, _ = randomized_svd(x_train.T, n_components=latent_dim, random_state=seed)
        w_init = np.abs(u_init).astype(np.float32)
    elif init_method == "kmeans":
        km = KMeans(n_clusters=latent_dim, n_init=10, random_state=seed).fit(x_train)
        w_init = np.maximum(km.cluster_centers_.T, 0.0).astype(np.float32) + 0.05
    elif init_method == "nndsvd":
        _, h_nnd = _nndsvd_pair(x_train, latent_dim, seed=seed, dev=torch.device("cpu"))
        w_init = h_nnd.T.numpy().astype(np.float32)
    else:
        raise ValueError(f"Unknown init_method for scPNMF: {init_method}")

    with torch.no_grad():
        xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
        w = torch.as_tensor(w_init, dtype=torch.float32, device=dev).clamp_min(zerotol)
        gx = (xt.T @ xt) / float(xt.shape[0])
        for _ in range(max_iter):
            w_old = w.clone()
            xxw = gx @ w
            den = (w @ (w.T @ xxw) + xxw @ (w.T @ w)).clamp_min(zerotol)
            w = w * ((2.0 * xxw) / den)
            w.div_(max(float(torch.linalg.matrix_norm(w, ord=2).item()), 1e-12))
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
        "w_mat": h_raw.T.copy(), "h_raw": h_raw, "h_bar": h_bar, "c_bar": c_bar,
        "dead_factors": dead, "elapsed_seconds": elapsed, "device": dev,
    }


@torch.no_grad()
def infer_scpnmf_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    dev = fit_res["device"]
    t0 = time.perf_counter()
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
    wt = torch.as_tensor(fit_res["w_mat"], dtype=torch.float32, device=dev)
    c_raw = (xt @ wt).clamp_min(0.0).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 6)
    c_bar, _, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    return {"c_bar": c_bar, "infer_seconds": elapsed}


def infer_scpnmf_cpu_csr(x_csr: sparse.csr_matrix, fit_res: dict, n_repeats: int = 5) -> dict:
    w_np = np.ascontiguousarray(fit_res["w_mat"].astype(np.float32))
    h_l1 = np.maximum(np.sum(np.abs(fit_res["h_raw"]), axis=1), 1e-12).astype(np.float32)
    _ = x_csr[: min(500, x_csr.shape[0])] @ w_np
    times = []
    c_bar = None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        c_raw = np.maximum(x_csr @ w_np, 0.0)
        c_bar = (c_raw * h_l1[None, :]).astype(np.float32)
        times.append(time.perf_counter() - t0)
    t_arr = np.asarray(times, dtype=np.float64)
    return {
        "c_bar": c_bar,
        "median_s": float(np.median(t_arr)),
        "iqr_s": float(np.quantile(t_arr, 0.75) - np.quantile(t_arr, 0.25)),
    }


# =============================================================================
# 4. GNMF (Cai et al., TPAMI 2011) — Strictly Train-Only + Fixed-H NNLS OOS
# =============================================================================
def _nndsvd_pair(x_np: np.ndarray, k: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    u, s, vt = randomized_svd(x_np, n_components=k, n_iter=7, random_state=seed)
    n_cells, n_genes = x_np.shape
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
            sc = float(np.sqrt(sj * mp))
            c_mat[:, j], h_mat[j, :] = sc * (up / max(nup, 1e-8)), sc * (vp / max(nvp, 1e-8))
        elif mn > 1e-12:
            sc = float(np.sqrt(sj * mn))
            c_mat[:, j], h_mat[j, :] = sc * (un / max(nun, 1e-8)), sc * (vn / max(nvn, 1e-8))
    return (
        torch.as_tensor(np.maximum(c_mat, 1e-4), dtype=torch.float32, device=dev),
        torch.as_tensor(np.maximum(h_mat, 1e-4), dtype=torch.float32, device=dev),
    )


def fit_gnmf_baseline(
    x_train: np.ndarray,
    latent_dim: int = 10,
    graph_gamma: float = 0.20,
    ortho_beta: float = 0.25,
    max_rounds: int = 350,
    custom_graph: dict | None = None,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Graph-regularized NMF trained strictly on X_train (no validation early stopping)."""
    torch.manual_seed(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()
    graph = custom_graph if custom_graph is not None else build_pca_cell_graph(x_train, k_nbr=15, n_pcs=50, seed=seed)

    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    n_cells, n_genes = xt.shape
    c_mat, h_mat = _nndsvd_pair(x_train, latent_dim, seed=seed, dev=dev)

    with torch.no_grad():
        h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
        scale_match_init(xt @ h_mat.T, h_mat @ h_mat.T, c_mat, c_mat)

        sh = graph["s_hat"].tocoo()
        idx_t = torch.as_tensor(np.vstack([sh.row, sh.col]), dtype=torch.long, device=dev)
        val_t = torch.as_tensor(sh.data, dtype=torch.float32, device=dev)
        s_gpu = torch.sparse_coo_tensor(idx_t, val_t, size=(n_cells, n_cells)).coalesce()
        d_gpu = torch.as_tensor(graph["d_hat"], dtype=torch.float32, device=dev)[:, None]
        off_mask = 1.0 - torch.eye(latent_dim, device=dev, dtype=torch.float32)
        x_mean_sq = max(float((xt * xt).mean(dtype=torch.float64).item()), 1e-8)
        beta_mu = ortho_beta * float(n_genes) * x_mean_sq / max(float(latent_dim * (latent_dim - 1)), 1.0)
        n_f = float(n_cells)

        for _ in range(max_rounds):
            hh = h_mat @ h_mat.T
            num_c = xt @ h_mat.T + graph_gamma * torch.sparse.mm(s_gpu, c_mat)
            den_c = c_mat @ hh + graph_gamma * (d_gpu * c_mat)
            c_mat.mul_(num_c / den_c.clamp_min(1e-12)).clamp_min_(EPS_H)

            ctc = (c_mat.T @ c_mat) / n_f
            ctx = (c_mat.T @ xt) / n_f
            den_h = ctc @ h_mat + beta_mu * ((hh * off_mask) @ h_mat)
            h_mat.mul_(ctx / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)
            h_norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
            h_mat.div_(h_norms)
            c_mat.mul_(h_norms.T)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)
    c_raw = c_mat.cpu().numpy().astype(np.float32)
    h_raw = h_mat.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {"c_bar": c_bar, "h_bar": h_bar, "h_raw": h_raw, "dead_factors": dead, "elapsed_seconds": elapsed, "device": dev}


def infer_gnmf_oos(fit_res: dict, x_test: np.ndarray, steps: int = 300) -> dict:
    return solve_nnls_fixed_h_gpu(x_test, fit_res["h_raw"], steps=steps, device=fit_res["device"])


# =============================================================================
# 5. NMF-CD (scikit-learn NNDSVDA + Coordinate Descent)
# =============================================================================
def fit_nmf_cd_baseline(x_train: np.ndarray, latent_dim: int = 10, max_iter: int = 500, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    x_sp = sparse.csr_matrix(x_train) if x_train.shape[0] > 20000 else x_train
    nmf = NMF(
        n_components=latent_dim, init="nndsvda", solver="cd", beta_loss="frobenius",
        max_iter=max_iter, tol=1e-4, random_state=seed,
    )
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
    elapsed = round(time.perf_counter() - t0, 6)
    c_bar, _, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    return {"c_bar": c_bar, "infer_seconds": elapsed}


# =============================================================================
# 6. LDVAE (Svensson et al., Bioinformatics 2020) — scvi-tools LinearSCVI
# =============================================================================
def fit_ldvae_baseline(
    cnt_train: np.ndarray,
    latent_dim: int = 10,
    max_epochs: int = 250,
    batch_size: int = 256,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Linearly Decoded VAE (scvi.model.LinearSCVI) trained strictly on raw UMI counts X_train."""
    import logging
    import anndata as ad
    import scvi

    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    logging.getLogger("scvi").setLevel(logging.ERROR)

    scvi.settings.seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_gpu = (str(device).startswith("cuda") and torch.cuda.is_available())
    if use_gpu:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()

    cnt_f32 = np.maximum(np.rint(np.asarray(cnt_train, dtype=np.float32)), 0.0)
    adata_tr = ad.AnnData(X=sparse.csr_matrix(cnt_f32))
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scvi.model.LinearSCVI.setup_anndata(adata_tr)
        model = scvi.model.LinearSCVI(
            adata_tr,
            n_latent=int(latent_dim),
            n_hidden=128,
            n_layers=1,
            gene_likelihood="nb",
        )
        model.train(
            max_epochs=int(max_epochs),
            batch_size=int(batch_size),
            train_size=1.0,
            validation_size=0.0,
            early_stopping=False,
            accelerator=("gpu" if use_gpu else "cpu"),
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            logger=False,
        )
        z_tr = np.asarray(model.get_latent_representation(adata_tr, batch_size=2048), dtype=np.float32)
        w_df = model.get_loadings()
        w_mat = w_df.to_numpy(dtype=np.float32).T  # (K, G)
    if use_gpu:
        torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 3)

    # Canonical sign orientation: flip (z_k, w_k) -> (-z_k, -w_k) when negative loading tail dominates
    # (exact symmetry of Z W^T, ensuring max(w_k, 0) captures the dominant positive gene program)
    signs = np.where(np.max(w_mat, axis=1) >= np.max(-w_mat, axis=1), 1.0, -1.0).astype(np.float32)
    w_signed = w_mat * signs[:, None]
    z_tr = z_tr * signs[None, :]

    h_pos = np.maximum(w_signed, 0.0).astype(np.float32)
    h_pos_bar = (h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    h_abs = np.abs(w_signed).astype(np.float32)
    h_abs_bar = (h_abs / np.maximum(h_abs.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    dead = int(np.sum(h_pos.sum(axis=1) <= 1e-12))

    return {
        "model": model,
        "signs": signs,
        "c_manifold_tr": z_tr,
        "c_bar": z_tr,
        "w_signed": w_signed,
        "h_raw": h_pos,
        "h_bar": h_pos_bar,
        "h_abs_bar": h_abs_bar,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "is_unconstrained": True,
    }


def infer_ldvae_oos(fit_res: dict, cnt_new: np.ndarray, batch_size: int = 2048) -> dict:
    """Single-pass inductive encoding of unseen test counts via frozen LinearSCVI encoder."""
    import anndata as ad

    cnt_f32 = np.maximum(np.rint(np.asarray(cnt_new, dtype=np.float32)), 0.0)
    adata_te = ad.AnnData(X=sparse.csr_matrix(cnt_f32))
    model = fit_res["model"]
    use_gpu = next(model.module.parameters()).is_cuda
    if use_gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z_te = np.asarray(model.get_latent_representation(adata_te, batch_size=batch_size), dtype=np.float32)
    if use_gpu:
        torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 6)
    z_te = z_te * fit_res["signs"][None, :]
    return {"c_manifold": z_te, "c_bar": z_te, "infer_seconds": elapsed}


def infer_ldvae_cpu_csr(x_cnt_csr: sparse.csr_matrix, fit_res: dict, n_repeats: int = 5, batch_size: int = 4096) -> dict:
    """Single-thread CPU forward inference timing for LinearSCVI encoder on sparse CSR counts."""
    import anndata as ad

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = fit_res["model"]
    model.to_device("cpu")
    model.module.eval()
    adata_warm = ad.AnnData(X=x_cnt_csr[: min(500, x_cnt_csr.shape[0])].copy())
    adata_full = ad.AnnData(X=x_cnt_csr)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _ = model.get_latent_representation(adata_warm, batch_size=batch_size)
            times = []
            z_te = None
            for _ in range(max(1, n_repeats)):
                t0 = time.perf_counter()
                z_te = np.asarray(model.get_latent_representation(adata_full, batch_size=batch_size), dtype=np.float32)
                times.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(prev_threads)
    t_arr = np.asarray(times, dtype=np.float64)
    z_te = z_te * fit_res["signs"][None, :]
    return {
        "c_bar": z_te,
        "median_s": float(np.median(t_arr)),
        "iqr_s": float(np.quantile(t_arr, 0.75) - np.quantile(t_arr, 0.25)),
    }


# =============================================================================
# 7. PCA (Unconstrained Linear Reference)
# =============================================================================
def fit_pca_baseline(x_train: np.ndarray, latent_dim: int = 10, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    pca = PCA(n_components=latent_dim, svd_solver="randomized", random_state=seed)
    c_tr = pca.fit_transform(x_train).astype(np.float32)
    elapsed = round(time.perf_counter() - t0, 3)
    comp = np.maximum(pca.components_, 0.0).astype(np.float32)
    h_bar = comp / np.maximum(comp.sum(axis=1, keepdims=True), 1e-12)
    return {
        "pca": pca, "c_manifold_tr": c_tr, "c_bar": c_tr,
        "h_bar": h_bar, "h_raw": comp, "elapsed_seconds": elapsed,
        "is_unconstrained": True,
    }


def infer_pca_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    t0 = time.perf_counter()
    c_te = fit_res["pca"].transform(x_test).astype(np.float32)
    elapsed = round(time.perf_counter() - t0, 6)
    return {"c_manifold": c_te, "c_bar": c_te, "infer_seconds": elapsed}
