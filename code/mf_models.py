"""Occam-Dirichlet purified Graph-KKT-MU encoder (L_sym = I - S_norm, zero Q_D bloat)."""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd
from torch import nn

from mf_data import build_train_cell_graph, l1_normalize_ch

EPS_PARAM = 1e-8
EPS_H = 1e-10


def _setup_gpu_dll() -> None:
    if os.name != "nt":
        return
    env = Path(sys.executable).resolve().parent
    for path in (env / "bin", env / "Lib/site-packages/nvidia/cuda_nvrtc/bin"):
        if path.exists():
            os.add_dll_directory(str(path))
            os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")


_setup_gpu_dll()


def _chunked_recon_mse(
    c_mat: np.ndarray,
    h_mat: np.ndarray,
    x_mat: np.ndarray,
    b_hk: np.ndarray | None = None,
    chunk: int = 8192,
) -> float:
    sq_err = 0.0
    n_rows = x_mat.shape[0]
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        recon = c_mat[s:e] @ h_mat
        if b_hk is not None:
            recon = recon + b_hk
        diff = recon - x_mat[s:e]
        sq_err += float(np.sum(diff * diff, dtype=np.float64))
    return float(sq_err / max(x_mat.size, 1))


@torch.no_grad()
def _scale_match_init_fast(xht: torch.Tensor, hh: torch.Tensor, c_init: torch.Tensor, target: torch.Tensor) -> None:
    numer = float((c_init * xht).sum(dtype=torch.float64).item())
    denom = max(float(((c_init.T @ c_init).to(torch.float64) * hh.to(torch.float64)).sum().item()), 1e-12)
    target.mul_(max(1e-8, numer / denom))


@torch.no_grad()
def _fast_mse(x_sq_sum: float, c_mat: torch.Tensor, xh: torch.Tensor, hh: torch.Tensor, n_elems: float) -> float:
    c_xh = float((c_mat * xh).sum(dtype=torch.float64).item())
    cc_hh = float(((c_mat.T @ c_mat).to(torch.float64) * hh.to(torch.float64)).sum().item())
    return max(0.0, (x_sq_sum - 2.0 * c_xh + cc_hh) / max(n_elems, 1.0))


@torch.no_grad()
def _chunked_val_mse(
    x_val: torch.Tensor,
    c_val: torch.Tensor,
    h_mat: torch.Tensor,
    b_hk: torch.Tensor | None = None,
    chunk: int = 8192,
) -> float:
    sq = 0.0
    n_rows = x_val.shape[0]
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        rec = c_val[s:e] @ h_mat
        if b_hk is not None:
            rec = rec + b_hk
        diff = rec - x_val[s:e]
        sq += float((diff * diff).sum(dtype=torch.float64).item())
    return max(0.0, sq / max(float(x_val.numel()), 1.0))


def _chunked_mm(xt: torch.Tensor, mat_r: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """Multiply N x G matrix by G x K right matrix in chunks to bound 6 GB VRAM."""
    n_rows = xt.shape[0]
    if n_rows <= chunk:
        return xt @ mat_r
    out = torch.empty((n_rows, mat_r.shape[1]), device=xt.device, dtype=xt.dtype)
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        out[s:e] = xt[s:e] @ mat_r
    return out


def _mu_step_b_hk(
    x_col_mean: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_hk: torch.Tensor,
    spec_pen: torch.Tensor,
) -> None:
    """Monotone Lee-Seung multiplicative update for non-negative housekeeping offset b >= 0."""
    c_mean_h = c_mat.mean(dim=0, keepdim=True) @ h_mat
    den_b = c_mean_h + (1.0 + 0.05 * spec_pen) * b_hk
    rb = torch.ones_like(den_b)
    vb = den_b > 0.0
    rb[vb] = x_col_mean[vb] / den_b[vb]
    b_hk.mul_(rb).clamp_min_(EPS_PARAM)


@torch.no_grad()
def _fast_h_obj(
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    hh: torch.Tensor,
    xh: torch.Tensor,
    n_cells: float,
    x_sq_sum: float,
    ortho_beta: float,
) -> float:
    c_xh = float((c_mat * xh).sum(dtype=torch.float64).item())
    cc_hh = float(((c_mat.T @ c_mat).to(torch.float64) * hh.to(torch.float64)).sum().item())
    obj = max(0.0, 0.5 * (x_sq_sum - 2.0 * c_xh + cc_hh) / n_cells)
    if ortho_beta > 0.0:
        eye = torch.eye(h_mat.shape[0], device=h_mat.device, dtype=h_mat.dtype)
        diff = hh - eye
        obj += 0.25 * ortho_beta * float((diff * diff).sum().item())
    return obj


@torch.no_grad()
def _mu_step_h(xt: torch.Tensor, c_mat: torch.Tensor, h_mat: torch.Tensor, ortho_beta: float) -> None:
    n_cells = float(xt.shape[0])
    num = (c_mat.T @ xt) / n_cells
    den = ((c_mat.T @ c_mat) @ h_mat) / n_cells
    if ortho_beta > 0.0:
        num = num + ortho_beta * h_mat
        den = den + ortho_beta * ((h_mat @ h_mat.T) @ h_mat)
    ratio = torch.ones_like(den)
    valid = den > 0.0
    ratio[valid] = num[valid] / den[valid]
    h_mat.mul_(ratio).clamp_min_(EPS_H)


def _nndsvd_init_mats(x_train: np.ndarray, k: int, seed: int, dev: torch.device, n_iter: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    u, s, vt = randomized_svd(x_train, n_components=k, n_iter=n_iter, random_state=seed)
    n_cells, n_genes = x_train.shape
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
        if mp >= mn:
            if mp > 1e-12:
                scale = float(np.sqrt(sj * mp))
                c_mat[:, j] = scale * (up / max(nup, 1e-8))
                h_mat[j, :] = scale * (vp / max(nvp, 1e-8))
        else:
            if mn > 1e-12:
                scale = float(np.sqrt(sj * mn))
                c_mat[:, j] = scale * (un / max(nun, 1e-8))
                h_mat[j, :] = scale * (vn / max(nvn, 1e-8))
    return (
        torch.as_tensor(np.maximum(c_mat, 1e-4), dtype=torch.float32, device=dev),
        torch.as_tensor(np.maximum(h_mat, 1e-4), dtype=torch.float32, device=dev),
    )


@torch.no_grad()
def _anchor_h_nndsvd(
    x_train: np.ndarray,
    xt: torch.Tensor,
    latent_dim: int,
    seed: int,
    dev: torch.device,
    anchor_steps: int = 60,
    ortho_beta: float = 0.25,
    n_iter: int = 5,
) -> torch.Tensor:
    c_anc, h_mat = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev, n_iter=n_iter)
    h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
    _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, c_anc, c_anc)
    for _ in range(anchor_steps):
        rc = (xt @ h_mat.T) / (c_anc @ (h_mat @ h_mat.T)).clamp_min(1e-12)
        c_anc.mul_(rc).clamp_min_(1e-8)
        _mu_step_h(xt, c_anc, h_mat, ortho_beta=ortho_beta)
    return h_mat


def _compute_static_gram_mats(
    x_train: np.ndarray,
    xt: torch.Tensor,
    graph: dict | None,
    graph_gamma: float,
    dev: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Precompute only Q = (1/N) X^T X and Q_S = (1/N) X^T S_norm X (since D_sym = I => Q_D == Q)."""
    n_cells, n_genes = xt.shape
    n_cells_f = float(n_cells)
    q_xx = q_s = None
    if n_genes <= 8192:
        if n_cells <= 20000:
            q_xx = (xt.T @ xt) / n_cells_f
        else:
            q_acc = torch.zeros((n_genes, n_genes), device=dev, dtype=torch.float32)
            for s in range(0, n_cells, 16384):
                xb = xt[s : s + 16384]
                q_acc.add_(xb.T @ xb)
            q_xx = q_acc / n_cells_f
        q_xx = (0.5 * (q_xx + q_xx.T)).clamp_min_(0.0)

        if graph is not None and graph_gamma > 0.0:
            sx_np = (graph["s_hat"] @ x_train).astype(np.float32, copy=False)
            if n_cells <= 20000:
                q_s = (xt.T @ torch.as_tensor(sx_np, device=dev)) / n_cells_f
            else:
                qs_acc = torch.zeros((n_genes, n_genes), device=dev, dtype=torch.float32)
                for s in range(0, n_cells, 16384):
                    e = min(n_cells, s + 16384)
                    qs_acc.add_(xt[s:e].T @ torch.as_tensor(sx_np[s:e], device=dev))
                q_s = qs_acc / n_cells_f
            q_s = (0.5 * (q_s + q_s.T)).clamp_min_(0.0)
    return q_xx, q_s


class GraphKKTEncoder(nn.Module):
    """Decoupled non-negative linear proposal C0 = XW + parameter-free S-step KKT competitive division."""

    def __init__(
        self,
        n_genes: int,
        latent_dim: int,
        use_kkt: bool = True,
        kkt_steps: int = 2,
        h_anchor: torch.Tensor | None = None,
        x_train: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.kkt_steps = int(kkt_steps) if use_kkt else 0
        self.use_kkt = self.kkt_steps > 0
        dev = h_anchor.device if h_anchor is not None else torch.device("cpu")
        if h_anchor is not None and x_train is not None:
            with torch.no_grad():
                h_unit = h_anchor / torch.linalg.norm(h_anchor, dim=1, keepdim=True).clamp_min(1e-8)
                w_init = h_unit.T.clamp_min(1e-4).contiguous()
                _scale_match_init_fast(x_train @ h_anchor.T, h_anchor @ h_anchor.T, x_train @ w_init, w_init)
            h_buf = h_anchor.detach().clone()
        else:
            w_init = (torch.rand(n_genes, latent_dim, device=dev) ** 2 + 1e-2) * (2.0 / float(n_genes))
            h_buf = torch.eye(latent_dim, n_genes, device=dev)
        self.W = nn.Parameter(w_init)
        self.register_buffer("h_ref", h_buf)
        self.register_buffer("hh_ref", h_buf @ h_buf.T)

    @torch.no_grad()
    def sync_h(self, h_mat: torch.Tensor) -> None:
        self.h_ref.copy_(h_mat)
        self.hh_ref.copy_(h_mat @ h_mat.T)

    def forward(self, x: torch.Tensor, xh: torch.Tensor | None = None) -> torch.Tensor:
        c = (x @ self.W).clamp_min(1e-8)
        if self.kkt_steps <= 0:
            return c
        num = x @ self.h_ref.T if xh is None else xh
        for _ in range(self.kkt_steps):
            c = (c * (num / (c @ self.hh_ref).clamp_min(1e-8))).clamp_min(1e-8)
        return c


@torch.no_grad()
def fit_graph_kkt_mu(
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    graph: dict | None = None,
    graph_gamma: float = 10.0,
    ortho_beta: float = 0.25,
    anchor_steps: int = 60,
    joint_rounds: int = 400,
    eval_every: int = 25,
    kkt_steps: int = 2,
    record_history: bool = False,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Train purified symmetric-Laplacian Graph-KKT-MU with only two hyperparameters (gamma_C, beta)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    n_cells, n_genes = xt.shape
    n_cells_f = float(n_cells)
    x_sq_tr = float((xt * xt).sum(dtype=torch.float64).item())
    x_sq_va = float((xv * xv).sum(dtype=torch.float64).item())

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    if graph_gamma > 0.0 and graph is None:
        graph = build_train_cell_graph(x_train, k_nbr=15, n_pcs=50, seed=seed)

    h_mat = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=anchor_steps, ortho_beta=ortho_beta)
    enc = GraphKKTEncoder(n_genes, latent_dim, use_kkt=(kkt_steps > 0), kkt_steps=kkt_steps, h_anchor=h_mat, x_train=xt).to(dev)
    q_xx, q_s = _compute_static_gram_mats(x_train, xt, graph, graph_gamma, dev)
    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)

    def _w_quad_loss(w_t: torch.Tensor, qh_t: torch.Tensor, hh_t: torch.Tensor) -> float:
        qw = q_xx @ w_t if q_xx is not None else (xt.T @ (xt @ w_t)) / n_cells_f
        t1 = float((w_t * qh_t).sum(dtype=torch.float64).item())
        t2 = float((w_t * (qw @ hh_t)).sum(dtype=torch.float64).item())
        val = max(0.0, 0.5 * (x_sq_tr / n_cells_f - 2.0 * t1 + t2))
        if graph_gamma > 0.0 and q_s is not None:
            lap_term = float((w_t * (qw - q_s @ w_t)).sum(dtype=torch.float64).item())
            val += 0.5 * graph_gamma * max(0.0, lap_term)
        return val

    def _comp_slack_res(param: torch.Tensor, grad: torch.Tensor) -> float:
        cs = (param * grad).abs()
        return float((torch.linalg.norm(cs) / (torch.linalg.norm(param) * torch.linalg.norm(grad)).clamp_min(1e-12)).item())

    def _neg_grad_viol(grad: torch.Tensor) -> float:
        return float((torch.linalg.norm(torch.clamp(-grad, min=0.0)) / torch.linalg.norm(grad).clamp_min(1e-12)).item())

    best_score = float("inf")
    best_w = enc.W.detach().clone()
    best_h = h_mat.clone()
    w_loss_inc = h_loss_inc = h_mm_inc = 0
    hist: list[dict] = []

    for rnd in range(1, joint_rounds + 1):
        hh = enc.hh_ref
        xh_tr = xt @ h_mat.T
        qh_tr = q_xx @ h_mat.T if q_xx is not None else (xt.T @ xh_tr) / n_cells_f
        l_w_bef = _w_quad_loss(enc.W, qh_tr, hh)

        qw_t = q_xx @ enc.W if q_xx is not None else (xt.T @ (xt @ enc.W)) / n_cells_f
        num_w = qh_tr + graph_gamma * (q_s @ enc.W) if (graph_gamma > 0.0 and q_s is not None) else qh_tr
        den_w = qw_t @ (hh + graph_gamma * eye_k) if (graph_gamma > 0.0 and q_s is not None) else (qw_t @ hh)

        ratio_w = torch.ones_like(den_w)
        vw = den_w > 0.0
        ratio_w[vw] = num_w[vw] / den_w[vw]
        enc.W.mul_(ratio_w).clamp_min_(EPS_PARAM)

        l_w_aft = _w_quad_loss(enc.W, qh_tr, hh)
        if l_w_aft > l_w_bef + 1e-8:
            w_loss_inc += 1

        c_fresh = enc(xt, xh=xh_tr)
        l_h_bef = _fast_h_obj(c_fresh, h_mat, enc.hh_ref, xh_tr, n_cells_f, x_sq_tr, ortho_beta)
        _mu_step_h(xt, c_fresh, h_mat, ortho_beta)
        xh_new = xt @ h_mat.T
        hh_new = h_mat @ h_mat.T
        l_h_mm = _fast_h_obj(c_fresh, h_mat, hh_new, xh_new, n_cells_f, x_sq_tr, ortho_beta)
        if l_h_mm > l_h_bef + 1e-6 * max(1.0, abs(l_h_bef)):
            h_mm_inc += 1
        enc.sync_h(h_mat)
        c_final = enc(xt, xh=xh_new)
        l_h_aft = _fast_h_obj(c_final, h_mat, enc.hh_ref, xh_new, n_cells_f, x_sq_tr, ortho_beta)
        if l_h_aft > l_h_bef + 1e-6 * max(1.0, abs(l_h_bef)):
            h_loss_inc += 1

        if record_history and (rnd == 1 or rnd % 10 == 0 or rnd == joint_rounds):
            qw_n = q_xx @ enc.W if q_xx is not None else (xt.T @ (xt @ enc.W)) / n_cells_f
            grad_w = (qw_n @ (hh_new + (graph_gamma * eye_k if (graph_gamma > 0.0 and q_s is not None) else 0.0))) - (q_xx @ h_mat.T if q_xx is not None else (xt.T @ xh_new) / n_cells_f)
            if graph_gamma > 0.0 and q_s is not None:
                grad_w = grad_w - graph_gamma * (q_s @ enc.W)
            grad_h = ((c_final.T @ c_final) @ h_mat - c_final.T @ xt) / n_cells_f
            if ortho_beta > 0.0:
                grad_h = grad_h + ortho_beta * ((hh_new @ h_mat) - h_mat)
            c_va_h = enc(xv)
            val_mse_h = _fast_mse(x_sq_va, c_va_h, xv @ h_mat.T, enc.hh_ref, float(xv.numel()))
            hist.append({
                "round": rnd,
                "obj_w_before": round(l_w_bef, 6),
                "obj_w_after": round(l_w_aft, 6),
                "obj_h_before": round(l_h_bef, 6),
                "obj_h_fixed_c": round(l_h_mm, 6),
                "obj_h_coupled": round(l_h_aft, 6),
                "val_mse": round(val_mse_h, 6),
                "comp_slack_w": round(_comp_slack_res(enc.W, grad_w), 6),
                "comp_slack_h": round(_comp_slack_res(h_mat, grad_h), 6),
                "neg_viol_w": round(_neg_grad_viol(grad_w), 6),
                "neg_viol_h": round(_neg_grad_viol(grad_h), 6),
            })

        if rnd % eval_every == 0 or rnd == joint_rounds:
            c_va = enc(xv)
            val_mse = _fast_mse(x_sq_va, c_va, xv @ h_mat.T, enc.hh_ref, float(xv.numel()))
            if val_mse < best_score:
                best_score = val_mse
                best_w = enc.W.detach().clone()
                best_h = h_mat.clone()

    enc.W.copy_(best_w)
    enc.sync_h(best_h)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    c_tr_raw = enc(xt).cpu().numpy().astype(np.float32)
    h_raw = best_h.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    out = {
        "encoder": enc,
        "h_raw": h_raw,
        "h_bar": h_bar,
        "c_bar": c_bar,
        "c_tr_raw": c_tr_raw,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "w_loss_inc": w_loss_inc,
        "h_loss_inc": h_loss_inc,
        "h_mm_inc": h_mm_inc,
        "device": dev,
    }
    if record_history:
        out["history"] = hist
    return out


@torch.no_grad()
def infer_encoder_oos(fit_res: dict, x_test: np.ndarray, device: str | torch.device | None = None) -> dict:
    dev = torch.device(device) if device is not None else fit_res["device"]
    enc = fit_res["encoder"] if dev == fit_res["device"] else copy.deepcopy(fit_res["encoder"]).to(dev)
    h_raw = fit_res["h_raw"]
    b_hk = fit_res.get("b_hk")
    t_inf0 = time.perf_counter()
    n_te = x_test.shape[0]
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_k0 = time.perf_counter()
    if n_te <= 20000:
        xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
        c_raw = enc(xt).cpu().numpy().astype(np.float32)
    else:
        chunks = []
        for s in range(0, n_te, 16384):
            xt = torch.as_tensor(x_test[s : s + 16384], dtype=torch.float32, device=dev)
            chunks.append(enc(xt).cpu().numpy().astype(np.float32))
        c_raw = np.vstack(chunks)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_k1 = time.perf_counter()
    t_inf1 = time.perf_counter()
    c_bar, _, _ = l1_normalize_ch(c_raw, h_raw)
    return {
        "c_raw": c_raw,
        "c_bar": c_bar,
        "test_mse": round(_chunked_recon_mse(c_bar, fit_res["h_bar"], x_test, b_hk=b_hk), 6),
        "infer_seconds": round(t_inf1 - t_inf0, 6),
        "kernel_seconds": round(t_k1 - t_k0, 6),
    }


def infer_sparse_csr_cpu(fit_res: dict, x_csr: sparse.csr_matrix, n_repeats: int = 20) -> dict:
    """Single-thread CPU sparse CSR OOS projection benchmark (supports v1, v3, and v4 minimal Graph-KKT encoders)."""
    enc = fit_res["encoder"]
    if isinstance(enc, MinimalGraphKKTEncoder):
        k = enc.k
        with torch.no_grad():
            h_np = enc.h_unit().detach().cpu().numpy().astype(np.float32)
            w_all = np.concatenate([enc.W_enc.detach().cpu().numpy().astype(np.float32), h_np.T], axis=1)
            gp = float(enc.gamma_prox)
            hh_reg = (h_np @ h_np.T + gp * np.eye(k, dtype=np.float32)).astype(np.float32)
            bh = (enc.b_hk.detach().cpu().numpy().astype(np.float32) @ h_np.T).astype(np.float32)
            steps = int(enc.kkt_steps)

        def _run_min(mat: sparse.csr_matrix) -> np.ndarray:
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

        _run_min(x_csr[: min(500, x_csr.shape[0])])
        times, out_c = [], None
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            out_c = _run_min(x_csr)
            times.append(time.perf_counter() - t0)
        times_arr = np.asarray(times, dtype=np.float64)
        c_bar, _, _ = l1_normalize_ch(out_c, fit_res["h_raw"])
        return {
            "c_bar": c_bar,
            "median_s": float(np.median(times_arr)),
            "iqr_s": float(np.quantile(times_arr, 0.75) - np.quantile(times_arr, 0.25)),
        }

    if isinstance(enc, GraphKKTv3Encoder):
        k = enc.h_ref.shape[0]
        w_all = torch.cat([enc.W_enc, enc.h_ref.T], dim=1).detach().cpu().numpy().astype(np.float32)
        gp_np = np.maximum(enc.gamma_prox.detach().cpu().numpy().astype(np.float32), 0.015)
        hh_reg_np = (enc.hh_ref.detach().cpu().numpy().astype(np.float32) + np.diag(gp_np.ravel())).astype(np.float32)
        bh_np = enc.bh_ref.detach().cpu().numpy().astype(np.float32)
        omegas = enc.omega_raw.detach().cpu().numpy().astype(np.float32).tolist()
        kkt_steps = int(enc.kkt_steps)

        def _run_v3(mat: sparse.csr_matrix) -> np.ndarray:
            out = np.asarray(mat @ w_all, dtype=np.float32)
            c = np.maximum(out[:, :k], EPS_PARAM).copy()
            if kkt_steps <= 0:
                return c
            xh = out[:, k:]
            num_p = xh + gp_np * c
            tmp = np.empty_like(c)
            for om in omegas:
                np.dot(c, hh_reg_np, out=tmp)
                tmp += bh_np
                np.maximum(tmp, 1e-8, out=tmp)
                np.divide(num_p, tmp, out=tmp)
                if om < 0.9999:
                    c *= (1.0 - om) + om * tmp
                else:
                    c *= tmp
                np.maximum(c, EPS_PARAM, out=c)
            return c

        _run_v3(x_csr[: min(1000, x_csr.shape[0])])
        times, out_c = [], None
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            out_c = _run_v3(x_csr)
            times.append(time.perf_counter() - t0)
        times_arr = np.asarray(times, dtype=np.float64)
        c_bar, _, _ = l1_normalize_ch(out_c, fit_res["h_raw"])
        return {
            "c_bar": c_bar,
            "median_s": float(np.median(times_arr)),
            "iqr_s": float(np.quantile(times_arr, 0.75) - np.quantile(times_arr, 0.25)),
        }

    w = enc.W.detach().cpu().numpy().astype(np.float32, copy=False)
    h_t = fit_res["h_raw"].T.astype(np.float32, copy=False)
    hh = h_t.T @ h_t
    kkt_steps = int(getattr(enc, "kkt_steps", 2 if getattr(enc, "use_kkt", True) else 0))

    def _run_once(mat: sparse.csr_matrix) -> np.ndarray:
        c = np.maximum(np.asarray(mat @ w, dtype=np.float32), 1e-8)
        if kkt_steps <= 0:
            return c
        xh = np.asarray(mat @ h_t, dtype=np.float32)
        for _ in range(kkt_steps):
            c = np.maximum(c * (xh / np.maximum(c @ hh, 1e-8)), 1e-8)
        return c

    _run_once(x_csr[: min(1000, x_csr.shape[0])])
    times = []
    out_c = None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out_c = _run_once(x_csr)
        times.append(time.perf_counter() - t0)
    times_arr = np.asarray(times, dtype=np.float64)
    c_bar, _, _ = l1_normalize_ch(out_c, fit_res["h_raw"])
    return {
        "c_bar": c_bar,
        "median_s": float(np.median(times_arr)),
        "iqr_s": float(np.quantile(times_arr, 0.75) - np.quantile(times_arr, 0.25)),
    }


# =============================================================================
# Graph-KKT-MU v3: Zero-PCA Program-Antagonistic Shunted KKT Encoder
# =============================================================================
class GraphKKTv3Encoder(nn.Module):
    """Strictly non-negative Occam Proximal Graph-KKT encoder for continuous single-cell manifolds."""

    def __init__(
        self,
        w_init: torch.Tensor,
        h_mat: torch.Tensor,
        b_vec: torch.Tensor | None = None,
        kkt_steps: int = 6,
        gp_init: float = 0.20,
    ) -> None:
        super().__init__()
        n_genes, k = w_init.shape
        dev = w_init.device
        self.kkt_steps = int(kkt_steps)

        b_eff = b_vec.detach().clone() if b_vec is not None else torch.zeros((1, n_genes), device=dev, dtype=w_init.dtype)
        self.W_enc = nn.Parameter(w_init.detach().clone().clamp_min(EPS_PARAM))
        self.gamma_prox = nn.Parameter(torch.full((1, k), gp_init, device=dev, dtype=w_init.dtype))
        self.omega_raw = nn.Parameter(torch.full((max(self.kkt_steps, 1),), 0.90, device=dev, dtype=w_init.dtype))

        self.register_buffer("h_ref", h_mat.detach().clone())
        self.register_buffer("hh_ref", (h_mat @ h_mat.T).detach().clone())
        self.register_buffer("bh_ref", (b_eff @ h_mat.T).detach().clone())
        self.register_buffer("b_hk", b_eff.view(-1))
        h_l1 = torch.linalg.norm(h_mat.detach(), ord=1, dim=1).clamp_min(1e-8)
        self.register_buffer("h_l1", h_l1.view(1, k))

    @torch.no_grad()
    def project_nonnegative_(self) -> None:
        self.W_enc.clamp_min_(EPS_PARAM)
        self.gamma_prox.clamp_(0.015, 6.0)
        self.omega_raw.clamp_(0.20, 1.0)

    def forward_with_xh(self, xw_prior: torch.Tensor, xh: torch.Tensor) -> torch.Tensor:
        c = xw_prior.clamp_min(EPS_PARAM)
        if self.kkt_steps <= 0:
            return c
        gp = self.gamma_prox.clamp_min(0.015)
        eye_k = torch.eye(c.shape[1], device=c.device, dtype=c.dtype)
        hh_reg = self.hh_ref + eye_k * gp.view(-1)
        num_prox = gp * xw_prior.clamp_min(EPS_PARAM)
        for s_idx in range(self.kkt_steps):
            om = self.omega_raw[s_idx]
            ratio = (xh + num_prox) / (c @ hh_reg + self.bh_ref).clamp_min(1e-8)
            c = (c * ((1.0 - om) + om * ratio)).clamp_min(EPS_PARAM)
        return c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_xh(x @ self.W_enc, x @ self.h_ref.T)

    def cone_unit_repr(self, c_raw: torch.Tensor) -> torch.Tensor:
        """L1-scaled unit cone coordinate aligned cleanly with l1_normalize_ch & manifold eval."""
        c_scaled = c_raw * self.h_l1
        return c_scaled / torch.linalg.norm(c_scaled, dim=1, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def _spa_cone_init_v3(sx_res: np.ndarray, x_res_t: torch.Tensor, k: int, dev: torch.device) -> torch.Tensor:
    """Deterministic Separable NMF Successive Projection (SPA) simplex-vertex seed on denoised manifold."""
    norms = np.linalg.norm(sx_res, axis=1, keepdims=True)
    sig_mask = norms.ravel() > float(np.percentile(norms.ravel(), 15))
    u = (sx_res / np.maximum(norms, 1e-8)).astype(np.float64, copy=True)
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
    h_np = np.zeros((k, sx_res.shape[1]), dtype=np.float32)
    top_m = min(20, max(5, sx_res.shape[0] // (5 * k)))
    for j in range(k):
        idx = np.argsort(sims[:, j])[-top_m:]
        h_np[j] = np.maximum(sx_res[idx].mean(axis=0), EPS_H)
    h_mat = torch.as_tensor(h_np, dtype=torch.float32, device=dev).clamp_min(EPS_H)
    h_mat /= torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)

    c_a = (x_res_t @ h_mat.T).clamp_min(1e-8)
    n_f = float(x_res_t.shape[0])
    for _ in range(45):
        hh = h_mat @ h_mat.T
        for _ in range(2):
            c_a = (c_a * ((x_res_t @ h_mat.T) / (c_a @ hh).clamp_min(1e-8))).clamp_min(1e-8)
        ctc = (c_a.T @ c_a) / n_f
        ctx = (c_a.T @ x_res_t) / n_f
        sc = float(torch.diag(ctc).mean().item())
        be = 0.04 * torch.diag(ctc).clamp_min(0.15 * sc).unsqueeze(1)
        den_h = ctc @ h_mat + be * (hh @ h_mat)
        vh = den_h > 0
        rh = torch.ones_like(den_h)
        rh[vh] = ((ctx + be * h_mat) / den_h)[vh]
        h_mat.mul_(rh).clamp_min_(EPS_H)
        h_mat /= torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
    return h_mat


@torch.no_grad()
def _stage1_v3_core(
    x_train: np.ndarray,
    xt: torch.Tensor,
    k: int,
    graph: dict,
    gamma_c: float = 6.5,
    beta_scale: float = 0.16,
    target_off: float = 0.12,
    alpha_hk: float = 0.030,
    gamma_prox_s1: float = 0.20,
    use_bias: bool = True,
    seed_mode: str = "auto",
    rounds: int = 280,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, float]:
    """Deterministic continuous SPA + NNDSVD Stage 1 with constitutive HK peeling and proximal Graph-KKT."""
    dev = xt.device
    n_cells, n_genes = xt.shape
    n_f = float(n_cells)
    x_col_mean = xt.mean(dim=0, keepdim=True)

    s_hat = graph["s_hat"]
    sx_np = (s_hat @ x_train).astype(np.float32, copy=False)
    spatial_cv = sx_np.std(axis=0) / np.maximum(sx_np.mean(axis=0), 1e-6)
    mu_np = np.maximum(x_train.mean(axis=0), 0.0)
    mu_norm = mu_np / max(float(np.percentile(mu_np, 95)), 1e-6)
    mu_med = max(float(np.median(mu_np)), 1e-6)
    cv_med = max(float(np.median(spatial_cv)), 1e-4)
    low_spec = np.clip(1.0 - spatial_cv / (1.25 * cv_med), 0.0, 1.0)
    hk_w_np = (mu_norm * (low_spec ** 3)).astype(np.float32)
    hk_weight = torch.as_tensor(hk_w_np, dtype=torch.float32, device=dev).unsqueeze(0)

    q15_sx = np.quantile(sx_np, 0.15, axis=0).astype(np.float32)
    const_gate = (
        np.clip((0.56 * cv_med - spatial_cv) / (0.24 * cv_med), 0.0, 1.0)
        * np.clip((mu_np / mu_med) - 0.50, 0.0, 1.0)
    )
    b0_np = np.maximum(0.85 * q15_sx * const_gate, 0.0).astype(np.float32) if use_bias else np.zeros(n_genes, dtype=np.float32)
    if use_bias:
        b_init = np.maximum(b0_np, 0.25 * mu_np * (hk_w_np / max(float(hk_w_np.max()), 1e-6)))
        b_vec = torch.as_tensor(np.maximum(b_init, EPS_PARAM)[None, :], dtype=torch.float32, device=dev)
    else:
        b_vec = torch.zeros((1, n_genes), dtype=torch.float32, device=dev)

    if use_bias and float(b0_np.max()) > 0.05:
        x_res_np = np.maximum(x_train - b0_np[None, :], 0.0).astype(np.float32)
        sx_res = np.maximum(sx_np - b0_np[None, :], 0.0).astype(np.float32)
        x_res_t = torch.as_tensor(x_res_np, dtype=torch.float32, device=dev)
    else:
        x_res_np, sx_res, x_res_t = x_train, sx_np, xt

    h_cand_a = _anchor_h_nndsvd(x_res_np, x_res_t, k, seed=seed, dev=dev, anchor_steps=50, ortho_beta=0.06, n_iter=7)
    if seed_mode == "nndsvd":
        h_mat = h_cand_a
    else:
        h_cand_b = _spa_cone_init_v3(sx_res, x_res_t, k, dev=dev)
        eye_k = torch.eye(k, device=dev, dtype=torch.float32)
        xr_sq = max(float((x_res_t * x_res_t).mean().item()), 1e-8)

        def _seed_loss(hc: torch.Tensor) -> float:
            hh_ = hc @ hc.T
            c_ = (x_res_t @ hc.T).clamp_min(1e-8)
            for _ in range(3):
                c_ = (c_ * ((x_res_t @ hc.T) / (c_ @ hh_).clamp_min(1e-8))).clamp_min(1e-8)
            mse_ = float(((c_ @ hc - x_res_t) ** 2).mean().item()) / xr_sq
            off_ = float(((hh_ - eye_k).clamp_min(0.0)).sum().item()) / max(float(k * (k - 1)), 1.0)
            c_col = c_.mean(dim=0)
            min_f = float((c_col / torch.median(c_col).clamp_min(1e-8)).min().item())
            return mse_ + 0.22 * off_ + max(0.0, 0.25 - min_f) * 0.8

        h_mat = h_cand_b.clone() if _seed_loss(h_cand_b) < _seed_loss(h_cand_a) else h_cand_a.clone()

    h_u = h_mat / torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
    w_mat = h_u.T.clamp_min(1e-4).contiguous()
    _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, xt @ w_mat, w_mat)

    q_xx, q_s = _compute_static_gram_mats(x_train, xt, graph, gamma_c, dev)
    eye_k = torch.eye(k, device=dev, dtype=torch.float32)
    ones_kk = torch.ones((k, k), device=dev, dtype=torch.float32) - eye_k
    x_mean_col_t = x_col_mean.T
    denom_pairs = max(float(k * (k - 1)), 1.0)

    for _ in range(rounds):
        hh = h_mat @ h_mat.T
        qh_tr = q_xx @ h_mat.T
        qw_t = q_xx @ w_mat
        num_w = qh_tr + gamma_c * (q_s @ w_mat) if (gamma_c > 0.0 and q_s is not None) else qh_tr
        den_w = (qw_t @ (hh + gamma_c * eye_k) if (gamma_c > 0.0 and q_s is not None) else (qw_t @ hh))
        if use_bias:
            den_w = den_w + x_mean_col_t @ (b_vec @ h_mat.T)
        vw = den_w > 0.0
        rw = torch.ones_like(den_w)
        rw[vw] = num_w[vw] / den_w[vw]
        w_mat.mul_(rw).clamp_min_(EPS_PARAM)

        c0 = (xt @ w_mat).clamp_min(1e-8)
        xh = xt @ h_mat.T
        bh = (b_vec @ h_mat.T) if use_bias else 0.0
        c_mat = c0.clone()
        hh_p = hh + gamma_prox_s1 * eye_k
        num_p = xh + gamma_prox_s1 * c0
        for _ in range(4):
            c_mat = (c_mat * (num_p / (c_mat @ hh_p + bh).clamp_min(1e-8))).clamp_min(1e-8)

        ctc = (c_mat.T @ c_mat) / n_f
        ctx = (c_mat.T @ xt) / n_f
        c_mean = c_mat.mean(dim=0, keepdim=True)
        sc = float(torch.diag(ctc).mean().item())

        cur_off = float(((hh - eye_k).clamp_min(0.0)).sum().item()) / denom_pairs
        gate_off = 0.0 if cur_off < 0.55 * target_off else min(max((cur_off - 0.55 * target_off) / max(0.45 * target_off, 1e-4), 0.1), 1.4)
        be = (beta_scale * gate_off) * torch.diag(ctc).clamp_min(0.20 * sc).unsqueeze(1)
        num_h = ctx + be * h_mat
        den_h = ctc @ h_mat + be * (hh @ h_mat)
        if use_bias:
            den_h = den_h + c_mean.T @ b_vec
        if alpha_hk > 0.0 and cur_off > 0.55 * target_off:
            hk_gate = min(1.0, (cur_off - 0.55 * target_off) / max(0.45 * target_off, 0.02))
            den_h = den_h + (alpha_hk * hk_gate * sc) * ((ones_kk @ h_mat) * hk_weight)

        rh = torch.ones_like(den_h)
        vh = den_h > 0.0
        rh[vh] = num_h[vh] / den_h[vh]
        h_mat.mul_(rh).clamp_min_(EPS_H)
        h_norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
        h_mat.div_(h_norms).clamp_min_(EPS_H)
        w_mat.mul_(h_norms.T).clamp_min_(EPS_PARAM)

        if use_bias:
            spec_pen = 0.06 / (hk_weight.clamp_min(1e-3))
            _mu_step_b_hk(x_col_mean, c_mat, h_mat, b_vec, spec_pen)

    return w_mat, h_mat, b_vec, spatial_cv, cv_med


def _build_sparse_graph_geodesics(
    x_train: np.ndarray,
    graph: dict,
    spatial_cv: np.ndarray,
    cv_med: float,
    heat_steps: int = 1,
    heat_alpha: float = 0.40,
    k_nbr: int = 15,
    n_lm: int = 256,
    seed: int = 42,
) -> dict:
    """Compute top graph neighbors, 4-hop Coifman-Lafon diffusion profile, centered heat coord, and sparse geodesics (zero PCA30)."""
    s_hat = graph["s_hat"].tocsr()
    n_cells = s_hat.shape[0]
    indptr, indices, data = s_hat.indptr, s_hat.indices, s_hat.data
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

    if n_cells <= 8000:
        s2 = (s_hat @ s_hat).tocsr()
        s3 = (s2 @ s_hat).tocsr()
        s4 = (s3 @ s_hat).tocsr()
        p4 = (0.45 * s_hat + 0.30 * s2 + 0.15 * s3 + 0.10 * s4).tocsr()
        rn = np.sqrt(np.maximum(np.asarray(p4.power(2).sum(axis=1)).ravel(), 1e-12)).astype(np.float32)
        p4_norm = (sparse.diags(1.0 / rn) @ p4).tocsr()
    else:
        p4_norm = None

    g_w = np.clip(spatial_cv / max(cv_med, 1e-4), 0.38, 1.9).astype(np.float32)
    y = (x_train * g_w[None, :]).astype(np.float32)
    for _ in range(max(1, heat_steps)):
        y = ((1.0 - heat_alpha) * y + heat_alpha * (s_hat @ y)).astype(np.float32)
    y_mean = y.mean(axis=0, keepdims=True)
    y_c = (y - y_mean).astype(np.float32)
    y_den = (y_c / np.maximum(np.linalg.norm(y_c, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    rng = np.random.default_rng(seed)
    m_lm = min(n_lm, n_cells)
    lm_idx = np.sort(rng.choice(n_cells, size=m_lm, replace=False)) if n_cells > m_lm else np.arange(n_cells)
    iu_r, iu_c = np.triu_indices(m_lm, k=1)

    if n_cells <= 6000:
        rows_e, cols_e = s_hat.nonzero()
        elen = np.sqrt(np.maximum(np.sum((y_den[rows_e] - y_den[cols_e]) ** 2, axis=1), 1e-6)).astype(np.float32)
        g_len = sparse.csr_matrix((elen, (rows_e, cols_e)), shape=(n_cells, n_cells))
        g_len = 0.5 * (g_len + g_len.T)
        gd_vec = shortest_path(g_len, directed=False, indices=lm_idx)[:, lm_idx][iu_r, iu_c]
        fin = np.isfinite(gd_vec)
    else:
        fin = np.zeros(len(iu_r), dtype=bool)
        gd_vec = np.zeros(len(iu_r), dtype=np.float32)

    if fin.mean() < 0.80:
        m_sk = min(3072, n_cells)
        pool = np.setdiff1d(np.arange(n_cells), lm_idx, assume_unique=True)
        extra = rng.choice(pool, size=max(0, m_sk - m_lm), replace=False) if len(pool) > max(0, m_sk - m_lm) else pool
        skel = np.sort(np.concatenate([lm_idx, extra]))
        lm_pos = np.searchsorted(skel, lm_idx)
        k_sk = min(15, max(2, len(skel) - 2))
        d_sk, i_sk = NearestNeighbors(n_neighbors=k_sk + 1, metric="euclidean", n_jobs=1).fit(y_den[skel]).kneighbors(y_den[skel])
        rows_f = np.repeat(np.arange(len(skel)), k_sk)
        g_sk = sparse.csr_matrix((np.maximum(d_sk[:, 1:].ravel(), 1e-6), (rows_f, i_sk[:, 1:].ravel())), shape=(len(skel), len(skel)))
        g_sk = 0.5 * (g_sk + g_sk.T)
        gd_vec = shortest_path(g_sk, directed=False, indices=lm_pos)[:, lm_pos][iu_r, iu_c]
        fin = np.isfinite(gd_vec)

    return {
        "nbr_i": nbr_i,
        "nbr_w": nbr_w,
        "s_hat": s_hat,
        "p4_norm": p4_norm,
        "y_den": y_den,
        "lm_idx": lm_idx,
        "iu_r": iu_r[fin],
        "iu_c": iu_c[fin],
        "gd_fin": gd_vec[fin].astype(np.float32),
    }


def fit_graph_kkt_v3(
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    graph: dict | None = None,
    gamma_c: float = 6.5,
    beta_scale: float = 0.16,
    target_off: float = 0.12,
    alpha_hk: float = 0.030,
    gamma_prox_s1: float = 0.20,
    w_loc: float = 1.15,
    w_lap: float = 0.38,
    w_geo: float = 0.36,
    w_rec: float = 1.00,
    y_mix: float = 0.65,
    heat_steps: int = 2,
    lr_rel: float = 0.065,
    use_stage2: bool = True,
    use_kkt: bool = True,
    use_bias: bool = True,
    seed_mode: str = "auto",
    stage1_rounds: int = 280,
    stage2_steps: int = 340,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Zero-PCA, zero-validation-leak Graph-KKT-MU v3 with Occam Proximal Graph-KKT continuous manifold encoder."""
    _ = x_val  # Strictly reserved for outer hyperparameter tuning only; never accessed during training!
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    x_tr = np.asarray(x_train, dtype=np.float32)
    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    n_cells, n_genes = xt.shape
    if graph is None:
        graph = build_train_cell_graph(x_tr, k_nbr=15, n_pcs=min(50, n_cells - 2, n_genes - 2), seed=seed)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    w_s1, h_mat, b_vec, spatial_cv, cv_med = _stage1_v3_core(
        x_tr, xt, latent_dim, graph,
        gamma_c=gamma_c, beta_scale=beta_scale, target_off=target_off,
        alpha_hk=alpha_hk, gamma_prox_s1=gamma_prox_s1, use_bias=use_bias,
        seed_mode=seed_mode, rounds=stage1_rounds, seed=seed,
    )
    enc = GraphKKTv3Encoder(w_s1, h_mat, b_vec if use_bias else None, kkt_steps=(6 if use_kkt else 0), gp_init=gamma_prox_s1).to(dev)

    if use_stage2 and stage2_steps > 0:
        cache = _build_sparse_graph_geodesics(x_tr, graph, spatial_cv, cv_med, heat_steps=heat_steps, seed=seed)
        nbr_i_t = torch.as_tensor(cache["nbr_i"], dtype=torch.long, device=dev)
        nbr_w_t = torch.as_tensor(cache["nbr_w"], dtype=torch.float32, device=dev)
        s_hat = cache["s_hat"]
        p4_norm = cache["p4_norm"]
        st_t = None
        if p4_norm is None and w_loc > 0.0 and dev.type == "cuda":
            s_coo = s_hat.tocoo()
            idx_st = torch.as_tensor(np.vstack([s_coo.col, s_coo.row]), dtype=torch.long, device=dev)
            val_st = torch.as_tensor(s_coo.data, dtype=torch.float32, device=dev)
            st_t = torch.sparse_coo_tensor(idx_st, val_st, size=(n_cells, n_cells)).coalesce()
            del idx_st, val_st
        y_den_np = cache["y_den"]
        lm_idx_t = torch.as_tensor(cache["lm_idx"], dtype=torch.long, device=dev)
        iu_r_t = torch.as_tensor(cache["iu_r"], dtype=torch.long, device=dev)
        iu_c_t = torch.as_tensor(cache["iu_c"], dtype=torch.long, device=dev)
        gd_fin_t = torch.as_tensor(cache["gd_fin"], dtype=torch.float32, device=dev)
        gd_c = gd_fin_t - gd_fin_t.mean()
        gd_norm = torch.linalg.norm(gd_c).clamp_min(1e-6)

        with torch.no_grad():
            xh_tr = _chunked_mm(xt, enc.h_ref.T)
            cs = [enc.forward_with_xh(xt[s : min(n_cells, s + 8192)] @ enc.W_enc, xh_tr[s : min(n_cells, s + 8192)]) for s in range(0, n_cells, 8192)]
            c_all = torch.cat(cs, dim=0)
            b_dec = b_vec if use_bias else 0.0
            rec_s1 = _chunked_val_mse(xt, c_all, h_mat, b_hk=(b_vec if use_bias else None), chunk=8192)
            xh_lm = xh_tr[lm_idx_t]
            x_lm = xt[lm_idx_t]
            w_scale = float(w_s1.abs().mean().item())
            del cs, c_all

        x_mean_sq = max(float((xt * xt).mean().item()), 1e-8)
        small_reg = 3000.0 / max(float(n_cells), 1000.0)
        lr_w = max(8e-5, min(6e-4, lr_rel * w_scale))
        opt = torch.optim.AdamW([
            {"params": [enc.W_enc], "lr": lr_w, "weight_decay": 2e-2 * small_reg},
            {"params": [enc.gamma_prox, enc.omega_raw], "lr": 4e-3, "weight_decay": 0.0},
        ])
        eff_steps = stage2_steps if n_cells <= 12000 else min(520, stage2_steps + 140)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_steps, eta_min=0.1 * lr_w)

        n_anc = min(96, max(48, n_cells // 550))
        n_neg = min(160, max(96, n_cells // 350))
        k_nbr = nbr_i_t.shape[1]
        for _ in range(eff_steps):
            enc.train()
            anc = torch.randint(0, n_cells, (n_anc,), device=dev)
            cols = torch.randint(0, k_nbr, (n_anc, 5), device=dev)
            pos = torch.gather(nbr_i_t[anc], 1, cols).reshape(-1)
            neg = torch.randint(0, n_cells, (n_neg,), device=dev)
            idx_b = torch.cat([anc, pos, neg], dim=0)

            xb = xt[idx_b]
            c_out = enc.forward_with_xh(xb @ enc.W_enc, xh_tr[idx_b])
            u_b = enc.cone_unit_repr(c_out)
            u_anc = u_b[:n_anc]
            u_pos = u_b[n_anc : n_anc + n_anc * 5].view(n_anc, 5, latent_dim)
            u_neg = u_b[n_anc + n_anc * 5 :]

            loss_loc = torch.zeros((), device=dev)
            if w_loc > 0.0:
                d_emb_pos = torch.sqrt(((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2) + 1e-6)
                d_emb_neg = torch.cdist(u_anc, u_neg, p=2.0).clamp_min(1e-6)

                anc_np = anc.detach().cpu().numpy()
                pos_np = pos.detach().cpu().numpy()
                neg_np = neg.detach().cpu().numpy()

                if p4_norm is not None:
                    p_anc = p4_norm[anc_np]
                    sim_pos = np.asarray(p4_norm[np.repeat(anc_np, 5)].multiply(p4_norm[pos_np]).sum(axis=1)).ravel().reshape(n_anc, 5)
                    d_p4_pos = torch.as_tensor(np.sqrt(np.maximum(2.0 - 2.0 * sim_pos, 1e-6)), dtype=torch.float32, device=dev)
                    sim_neg = (p_anc @ p4_norm[neg_np].T).toarray()
                    d_p4_neg = torch.as_tensor(np.sqrt(np.maximum(2.0 - 2.0 * sim_neg, 1e-6)), dtype=torch.float32, device=dev)
                elif st_t is not None:
                    idx_u, inv_u = np.unique(np.concatenate([anc_np, pos_np, neg_np]), return_inverse=True)
                    m_u = len(idx_u)
                    with torch.no_grad():
                        r0 = torch.zeros((n_cells, m_u), dtype=torch.float32, device=dev)
                        r0[torch.as_tensor(idx_u, dtype=torch.long, device=dev), torch.arange(m_u, device=dev)] = 1.0
                        r_k = torch.sparse.mm(st_t, r0)
                        pb = 0.45 * r_k
                        del r0
                        r_k = torch.sparse.mm(st_t, r_k)
                        pb.add_(r_k, alpha=0.30)
                        r_k = torch.sparse.mm(st_t, r_k)
                        pb.add_(r_k, alpha=0.15)
                        r_k = torch.sparse.mm(st_t, r_k)
                        pb.add_(r_k, alpha=0.10)
                        del r_k
                        pb.div_(torch.linalg.norm(pb, dim=0, keepdim=True).clamp_min(1e-12))
                        ia = torch.as_tensor(inv_u[:n_anc], dtype=torch.long, device=dev)
                        ip = torch.as_tensor(inv_u[n_anc : n_anc + n_anc * 5], dtype=torch.long, device=dev)
                        ing = torch.as_tensor(inv_u[n_anc + n_anc * 5 :], dtype=torch.long, device=dev)
                        sim_pos_t = (pb[:, ia.repeat_interleave(5)] * pb[:, ip]).sum(dim=0).view(n_anc, 5)
                        sim_neg_t = pb[:, ia].T @ pb[:, ing]
                        d_p4_pos = torch.sqrt((2.0 - 2.0 * sim_pos_t).clamp_min(1e-6))
                        d_p4_neg = torch.sqrt((2.0 - 2.0 * sim_neg_t).clamp_min(1e-6))
                        del pb
                else:
                    idx_u, inv_u = np.unique(np.concatenate([anc_np, pos_np, neg_np]), return_inverse=True)
                    r1 = s_hat[idx_u].tocsr()
                    r_k = r1
                    pb = 0.45 * r1
                    for w_hop in (0.30, 0.15, 0.10):
                        r_k = (r_k @ s_hat).tocsr()
                        r_k.data = np.where(r_k.data > 1e-4, r_k.data, 0.0).astype(np.float32)
                        r_k.eliminate_zeros()
                        pb = (pb + w_hop * r_k).tocsr()
                    rn_b = np.sqrt(np.maximum(np.asarray(pb.power(2).sum(axis=1)).ravel(), 1e-12)).astype(np.float32)
                    pb_n = pb.multiply(1.0 / rn_b[:, None]).tocsr()
                    ia_u, ip_u, ing_u = inv_u[:n_anc], inv_u[n_anc : n_anc + n_anc * 5], inv_u[n_anc + n_anc * 5 :]
                    sim_pos = np.asarray(pb_n[np.repeat(ia_u, 5)].multiply(pb_n[ip_u]).sum(axis=1)).ravel().reshape(n_anc, 5)
                    sim_neg = (pb_n[ia_u] @ pb_n[ing_u].T).toarray()
                    d_p4_pos = torch.as_tensor(np.sqrt(np.maximum(2.0 - 2.0 * sim_pos, 1e-6)), dtype=torch.float32, device=dev)
                    d_p4_neg = torch.as_tensor(np.sqrt(np.maximum(2.0 - 2.0 * sim_neg, 1e-6)), dtype=torch.float32, device=dev)

                y_anc_t = torch.as_tensor(y_den_np[anc_np], dtype=torch.float32, device=dev)
                y_pos_t = torch.as_tensor(y_den_np[pos_np], dtype=torch.float32, device=dev).view(n_anc, 5, -1)
                y_neg_t = torch.as_tensor(y_den_np[neg_np], dtype=torch.float32, device=dev)
                d_y_pos = torch.sqrt(((y_anc_t.unsqueeze(1) - y_pos_t) ** 2).sum(dim=2) + 1e-6)
                d_y_neg = torch.cdist(y_anc_t, y_neg_t, p=2.0).clamp_min(1e-6)

                scale_p = (d_p4_neg.std(dim=1, keepdim=True) / d_y_neg.std(dim=1, keepdim=True).clamp_min(1e-6)).clamp(0.2, 5.0)
                d_ref_pos = (1.0 - y_mix) * d_p4_pos + y_mix * (scale_p * d_y_pos)
                d_ref_neg = (1.0 - y_mix) * d_p4_neg + y_mix * (scale_p * d_y_neg)

                is_nbr = torch.as_tensor(s_hat[anc_np][:, neg_np].toarray() > 0, dtype=torch.bool, device=dev)
                _, hard_idx = torch.topk(d_ref_neg.masked_fill(is_nbr, 1e6), k=min(20, n_neg), dim=1, largest=False)
                d_emb_cat = torch.cat([d_emb_pos, torch.gather(d_emb_neg, 1, hard_idx)], dim=1)
                d_ref_cat = torch.cat([d_ref_pos, torch.gather(d_ref_neg, 1, hard_idx)], dim=1)
                ec = d_emb_cat - d_emb_cat.mean(dim=1, keepdim=True)
                rc = d_ref_cat - d_ref_cat.mean(dim=1, keepdim=True)
                loc_r = (ec * rc).sum(dim=1) / (torch.linalg.norm(ec, dim=1) * torch.linalg.norm(rc, dim=1)).clamp_min(1e-6)
                loss_loc = (1.0 - loc_r).mean()

            w_p = torch.gather(nbr_w_t[anc], 1, cols)
            w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
            spread_u = torch.sum(torch.var(u_b, dim=0)).clamp_min(1e-4)
            loss_lap = (w_p * ((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2)).sum(dim=1).mean() / spread_u

            loss_geo = torch.zeros((), device=dev)
            if w_geo > 0.0 and len(iu_r_t) > 10:
                u_lm = enc.cone_unit_repr(enc.forward_with_xh(x_lm @ enc.W_enc, xh_lm))
                dc_lm = torch.sqrt(((u_lm[iu_r_t] - u_lm[iu_c_t]) ** 2).sum(dim=1) + 1e-6)
                dc_c = dc_lm - dc_lm.mean()
                loss_geo = 1.0 - (dc_c * gd_c).sum() / (torch.linalg.norm(dc_c) * gd_norm).clamp_min(1e-6)

            rec_b = ((c_out @ h_mat + b_dec - xb) ** 2).mean()
            loss_rec = 2.0 * torch.relu(rec_b / x_mean_sq - (rec_s1 / x_mean_sq) * 1.002) + 0.55 * (rec_b / x_mean_sq)

            loss = w_loc * loss_loc + w_lap * loss_lap + w_geo * loss_geo + w_rec * loss_rec
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), max_norm=5.0)
            opt.step()
            sched.step()
            enc.project_nonnegative_()

        del xh_tr, nbr_i_t, nbr_w_t, lm_idx_t, iu_r_t, iu_c_t, gd_fin_t
        if st_t is not None:
            del st_t

    enc.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    with torch.no_grad():
        c_tr_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
        h_raw = h_mat.cpu().numpy().astype(np.float32)
        b_np = b_vec.cpu().numpy().astype(np.float32) if use_bias else None

    del xt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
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


@torch.no_grad()
def _chunked_enc_forward(enc: nn.Module, x_tensor: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    n_rows = x_tensor.shape[0]
    if n_rows <= chunk:
        return enc(x_tensor)
    parts = [enc(x_tensor[s : min(n_rows, s + chunk)]) for s in range(0, n_rows, chunk)]
    return torch.cat(parts, dim=0)


# =============================================================================
# Route A Minimal Zero-PCA Single-Stage Graph-KKT-MU (Pure 3 Hyperparameters)
# =============================================================================
class MinimalGraphKKTEncoder(nn.Module):
    """Minimal inductive 4-step proximal KKT encoder with unit-normalized H and constitutive offset b."""

    def __init__(
        self,
        w_init: torch.Tensor,
        h_init: torch.Tensor,
        b_init: torch.Tensor,
        kkt_steps: int = 4,
        gamma_prox: float = 0.25,
        joint_hb: bool = False,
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


def _knn_shat_from_coords(coords: np.ndarray, k_nbr: int = 15, dev: torch.device | None = None) -> sparse.csr_matrix:
    """Exact 15-NN symmetric affinity from centered L2-normalized coordinates (GPU-chunked when N > 2500)."""
    n_cells = coords.shape[0]
    k_eff = min(k_nbr, max(1, n_cells - 1))
    if dev is not None and dev.type == "cuda" and n_cells > 2500:
        x_g = torch.as_tensor(coords, dtype=torch.float32, device=dev)
        row_sq = (x_g * x_g).sum(dim=1)
        nbr_d = np.empty((n_cells, k_eff), dtype=np.float32)
        nbr_i_raw = np.empty((n_cells, k_eff), dtype=np.int64)
        chunk = 2048
        with torch.no_grad():
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                neg_d2 = 2.0 * (x_g[s:e] @ x_g.T) - row_sq[s:e, None] - row_sq[None, :]
                neg_d2[torch.arange(e - s, device=dev), torch.arange(s, e, device=dev)] = -1e9
                top_v, top_i = torch.topk(neg_d2, k=k_eff, dim=1, largest=True)
                nbr_d[s:e] = torch.sqrt((-top_v).clamp_min(0.0)).cpu().numpy()
                nbr_i_raw[s:e] = top_i.cpu().numpy()
        del x_g, row_sq
        torch.cuda.empty_cache()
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


def build_minimal_graph_bundle_from_shat(
    x_train: np.ndarray,
    s_hat: sparse.csr_matrix,
    xu: np.ndarray,
    k_nbr: int = 15,
    n_lm: int = 256,
    seed: int = 42,
) -> dict:
    """Build top-k neighbor table, 1-step smoothed X_tilde, landmark geodesics & gene spatial dispersion."""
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

    x_sm = (0.5 * xu + 0.5 * (s_csr @ xu)).astype(np.float32)
    x_tilde = (x_sm / np.maximum(np.linalg.norm(x_sm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    rng = np.random.default_rng(seed)
    m_lm = min(n_lm, n_cells)
    lm_idx = np.sort(rng.choice(n_cells, size=m_lm, replace=False)) if n_cells > m_lm else np.arange(n_cells)
    iu_r, iu_c = np.triu_indices(m_lm, k=1)

    if n_cells <= 6000:
        rows_e, cols_e = s_csr.nonzero()
        elen = np.sqrt(np.maximum(np.sum((x_tilde[rows_e] - x_tilde[cols_e]) ** 2, axis=1), 1e-6)).astype(np.float32)
        g_len = sparse.csr_matrix((elen, (rows_e, cols_e)), shape=(n_cells, n_cells))
        g_len = 0.5 * (g_len + g_len.T)
        gd_vec = shortest_path(g_len, directed=False, indices=lm_idx)[:, lm_idx][iu_r, iu_c]
        fin = np.isfinite(gd_vec)
    else:
        fin = np.zeros(len(iu_r), dtype=bool)
        gd_vec = np.zeros(len(iu_r), dtype=np.float32)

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

    # Row-stochastic Markov smoothing P_rw = D_S^{-1} S ensures P_rw @ 1 = 1 with zero degree inflation on r_disp
    s_deg = np.maximum(np.asarray(s_csr.sum(axis=1)).ravel(), 1e-8)
    p_rw = sparse.diags(1.0 / s_deg) @ s_csr
    sx_np = (p_rw @ x_train).astype(np.float32, copy=False)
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


def build_zero_pca_2pass_graph_bundle(
    x_train: np.ndarray,
    k_nbr: int = 15,
    n_lm: int = 256,
    two_pass: bool = True,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Zero-PCA 2-pass (or 1-pass ablation) self-denoised Pearson-cosine 15-NN graph bundle."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    x_tr = np.asarray(x_train, dtype=np.float32)
    xc = x_tr - x_tr.mean(axis=0, keepdims=True)
    xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    s0 = _knn_shat_from_coords(xu, k_nbr=k_nbr, dev=dev)
    if not two_pass:
        return build_minimal_graph_bundle_from_shat(x_tr, s0, xu, k_nbr=k_nbr, n_lm=n_lm, seed=seed)
    x_sm0 = (0.5 * xu + 0.5 * (s0 @ xu)).astype(np.float32)
    xu_den = (x_sm0 / np.maximum(np.linalg.norm(x_sm0, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    s_hat = _knn_shat_from_coords(xu_den, k_nbr=k_nbr, dev=dev)
    return build_minimal_graph_bundle_from_shat(x_tr, s_hat, xu_den, k_nbr=k_nbr, n_lm=n_lm, seed=seed)


def _pearson_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = a - a.mean()
    bc = b - b.mean()
    return 1.0 - (ac * bc).sum() / (torch.linalg.norm(ac) * torch.linalg.norm(bc)).clamp_min(1e-6)


@torch.no_grad()
def _mu_update_hb_once(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor | None,
    x_col_mean: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    phi_hk_t: torch.Tensor | None,
    off_mask: torch.Tensor,
    beta_mu: float,
    alpha_mu: float,
    lambda_b: float,
) -> torch.Tensor:
    """Single monotone MU update for (H, b) under unified objective; returns H row norms."""
    n_f = float(xt.shape[0])
    ctc = (c_mat.T @ c_mat) / n_f
    ctx = (c_mat.T @ xt) / n_f
    c_mean = c_mat.mean(dim=0, keepdim=True)

    hh = h_mat @ h_mat.T
    den_h = ctc @ h_mat + beta_mu * ((hh * off_mask) @ h_mat)
    if b_vec is not None:
        den_h = den_h + c_mean.T @ b_vec
    if alpha_mu > 0.0 and phi_hk_t is not None:
        den_h = den_h + alpha_mu * ((off_mask @ h_mat) * phi_hk_t)
    h_mat.mul_(ctx / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)
    h_norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
    h_mat.div_(h_norms)

    if b_vec is not None:
        den_b = c_mean @ h_mat + (1.0 + lambda_b * r_disp_sq_t) * b_vec
        b_vec.mul_(x_col_mean / den_b.clamp_min(1e-12)).clamp_min_(EPS_PARAM)
    return h_norms


@torch.no_grad()
def _unified_dict_objective(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor | None,
    r_disp_sq_t: torch.Tensor,
    phi_hk_t: torch.Tensor | None,
    off_mask: torch.Tensor,
    x_mean_sq: float,
    ortho_beta: float,
    alpha_hk: float,
    lambda_b: float,
) -> float:
    """Exact normalized unified dictionary objective J(C, H, b) in chunked memory."""
    n_cells, n_genes = xt.shape
    k = h_mat.shape[0]
    denom_pairs = max(float(k * (k - 1)), 1.0)
    sq = 0.0
    b_dec = b_vec if b_vec is not None else 0.0
    for s in range(0, n_cells, 8192):
        e = min(n_cells, s + 8192)
        diff = c_mat[s:e] @ h_mat + b_dec - xt[s:e]
        sq += float((diff * diff).sum(dtype=torch.float64).item())
    loss_rec = 0.5 * (sq / max(float(n_cells * n_genes) * x_mean_sq, 1e-12))

    hh = h_mat @ h_mat.T
    loss_ortho = 0.25 * ortho_beta * float(((hh * off_mask) ** 2).sum().item()) / denom_pairs
    loss_hk_rep = 0.0
    if alpha_hk > 0.0 and phi_hk_t is not None:
        loss_hk_rep = 0.5 * alpha_hk * float((((off_mask @ h_mat) * h_mat) * phi_hk_t).sum().item()) / denom_pairs
    loss_hk_b = 0.5 * lambda_b * float((r_disp_sq_t * (b_vec ** 2)).mean().item()) / x_mean_sq if b_vec is not None else 0.0
    return loss_rec + loss_ortho + loss_hk_rep + loss_hk_b


@torch.no_grad()
def _warmup_and_select_seed(
    x_tr: np.ndarray,
    xt: torch.Tensor,
    sx_np: np.ndarray,
    b_init_np: np.ndarray | None,
    latent_dim: int,
    x_col_mean: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    phi_hk_t: torch.Tensor | None,
    off_mask: torch.Tensor,
    x_mean_sq: float,
    ortho_beta: float,
    alpha_hk: float,
    lambda_b: float,
    seed_mode: str = "auto",
    warmup_rounds: int = 35,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Run short identical MU warmups from NNDSVD & SPA, picking lower unified dictionary objective."""
    dev = xt.device
    n_genes = xt.shape[1]
    denom_pairs = max(float(latent_dim * (latent_dim - 1)), 1.0)
    beta_mu = ortho_beta * float(n_genes) * x_mean_sq / denom_pairs
    alpha_mu = alpha_hk * float(n_genes) * x_mean_sq / denom_pairs

    if b_init_np is not None:
        x_res_np = np.maximum(x_tr - b_init_np[None, :], 0.0).astype(np.float32)
        sx_res_np = np.maximum(sx_np - b_init_np[None, :], 0.0).astype(np.float32)
        x_res_t = torch.as_tensor(x_res_np, dtype=torch.float32, device=dev)
        b_start = torch.as_tensor(b_init_np[None, :], dtype=torch.float32, device=dev)
    else:
        x_res_np, sx_res_np, x_res_t = x_tr, sx_np, xt
        b_start = torch.zeros((1, n_genes), dtype=torch.float32, device=dev)

    cand_list: list[tuple[str, torch.Tensor]] = []
    if seed_mode != "spa":
        h_a = _anchor_h_nndsvd(x_res_np, x_res_t, latent_dim, seed=seed, dev=dev, anchor_steps=40, ortho_beta=0.08, n_iter=7)
        cand_list.append(("NNDSVD", h_a))
    if seed_mode != "nndsvd":
        h_b = _spa_cone_init_v3(sx_res_np, x_res_t, latent_dim, dev=dev)
        cand_list.append(("SPA", h_b))

    if b_init_np is not None:
        del x_res_np, sx_res_np, x_res_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    best_obj = float("inf")
    best_h = cand_list[0][1]
    best_b = b_start.clone()
    best_name = cand_list[0][0]

    for sname, h_start in cand_list:
        h_c = (h_start / torch.linalg.norm(h_start, dim=1, keepdim=True).clamp_min(1e-8)).clone()
        b_c = b_start.clone() if b_init_np is not None else None
        xh0 = _chunked_mm(xt, h_c.T) - (b_c @ h_c.T if b_c is not None else 0.0)
        c_c = xh0.clamp_min(EPS_PARAM)
        _scale_match_init_fast(c_c, h_c @ h_c.T, c_c, c_c)

        for _ in range(warmup_rounds):
            hh = h_c @ h_c.T
            xh = _chunked_mm(xt, h_c.T)
            bh = (b_c @ h_c.T) if b_c is not None else 0.0
            for _ in range(2):
                c_c = (c_c * (xh / (c_c @ hh + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
            h_norms = _mu_update_hb_once(
                xt, c_c, h_c, b_c, x_col_mean, r_disp_sq_t, phi_hk_t, off_mask,
                beta_mu, alpha_mu, lambda_b,
            )
            c_c.mul_(h_norms.T)

        obj = _unified_dict_objective(
            xt, c_c, h_c, b_c, r_disp_sq_t, phi_hk_t, off_mask,
            x_mean_sq, ortho_beta, alpha_hk, lambda_b,
        )
        if obj < best_obj:
            best_obj = obj
            best_h = h_c.clone()
            best_b = b_c.clone() if b_c is not None else torch.zeros((1, n_genes), dtype=torch.float32, device=dev)
            best_name = sname
        del c_c

    return best_h, best_b, best_name


def fit_scmanifold_minimal(
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    bundle: dict | None = None,
    graph: dict | None = None,
    graph_mode: str = "zero_pca_2pass",
    k_nbr: int = 15,
    lambda_man: float = 0.85,
    ortho_beta: float = 0.40,
    lambda_b: float = 1.0,
    alpha_hk: float = 0.0,
    w_loc: float = 1.0,
    w_geo: float = 1.0,
    w_lap: float = 1.0,
    use_bias: bool = True,
    use_kkt: bool = True,
    seed_mode: str = "auto",
    kkt_steps: int = 4,
    gamma_prox: float = 0.25,
    steps: int = 280,
    hb_stop_frac: float = 0.65,
    record_history: bool = False,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Zero-PCA, zero-magic-constant single-stage scManifold-NMF (3 core hyperparameters: lambda_man, ortho_beta, lambda_b)."""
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
        if graph is not None and graph_mode == "pca50":
            xc = x_tr - x_tr.mean(axis=0, keepdims=True)
            xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            bundle = build_minimal_graph_bundle_from_shat(x_tr, graph["s_hat"], xu, k_nbr=k_nbr, n_lm=256, seed=seed)
        elif graph_mode == "pca50":
            xc = x_tr - x_tr.mean(axis=0, keepdims=True)
            xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            gr = build_train_cell_graph(x_tr, k_nbr=k_nbr, n_pcs=min(50, n_cells - 2, n_genes - 2), seed=seed)
            bundle = build_minimal_graph_bundle_from_shat(x_tr, gr["s_hat"], xu, k_nbr=k_nbr, n_lm=256, seed=seed)
        else:
            bundle = build_zero_pca_2pass_graph_bundle(
                x_tr, k_nbr=k_nbr, n_lm=256, two_pass=(graph_mode != "zero_pca_1pass"), seed=seed, device=str(dev),
            )

    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    x_mean_sq = max(float((xt * xt).mean(dtype=torch.float64).item()), 1e-8)
    x_col_mean = xt.mean(dim=0, keepdim=True)
    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)
    off_mask = 1.0 - eye_k

    r_disp = bundle["r_disp"]
    r_disp_t = torch.as_tensor(r_disp[None, :], dtype=torch.float32, device=dev)
    r_disp_sq_t = r_disp_t * r_disp_t
    phi_hk_t = torch.clamp(1.0 - r_disp_t, min=0.0, max=1.0) if alpha_hk > 0.0 else None

    b_init_np = None
    if use_bias:
        q10_sx = np.quantile(bundle["sx_np"], 0.10, axis=0).astype(np.float32)
        b_init_np = np.maximum(q10_sx / (1.0 + lambda_b * (r_disp ** 2)), EPS_PARAM).astype(np.float32)

    h_init, b_init, picked_seed = _warmup_and_select_seed(
        x_tr, xt, bundle["sx_np"], b_init_np, latent_dim,
        x_col_mean, r_disp_sq_t, phi_hk_t, off_mask,
        x_mean_sq, ortho_beta, alpha_hk, lambda_b,
        seed_mode=seed_mode, warmup_rounds=35, seed=seed,
    )

    with torch.no_grad():
        w_init = h_init.T.clamp_min(1e-4).contiguous()
        xh_init = _chunked_mm(xt, h_init.T) - (b_init @ h_init.T if use_bias else 0.0)
        _scale_match_init_fast(xh_init.clamp_min(0.0), h_init @ h_init.T, _chunked_mm(xt, w_init), w_init)

    enc = MinimalGraphKKTEncoder(
        w_init=w_init,
        h_init=h_init,
        b_init=b_init,
        kkt_steps=(kkt_steps if use_kkt else 0),
        gamma_prox=gamma_prox,
        joint_hb=False,
    ).to(dev)

    nbr_i_t = torch.as_tensor(bundle["nbr_i"], dtype=torch.long, device=dev)
    nbr_w_t = torch.as_tensor(bundle["nbr_w"], dtype=torch.float32, device=dev).clamp_min(1e-8)
    x_tilde_t = torch.as_tensor(bundle["x_tilde"], dtype=torch.float32, device=dev)
    lm_idx_t = torch.as_tensor(bundle["lm_idx"], dtype=torch.long, device=dev)
    iu_r_t = torch.as_tensor(bundle["iu_r"], dtype=torch.long, device=dev)
    iu_c_t = torch.as_tensor(bundle["iu_c"], dtype=torch.long, device=dev)
    gd_fin_t = torch.as_tensor(bundle["gd_fin"], dtype=torch.float32, device=dev)

    xv = torch.as_tensor(x_val, dtype=torch.float32, device=dev) if (record_history and x_val is not None) else None
    hist: list[dict] = []

    w_scale = float(w_init.abs().mean().item())
    lr_w = max(2e-4, min(2.5e-3, 0.16 * w_scale))
    opt = torch.optim.AdamW([{"params": [enc.W_enc], "lr": lr_w, "weight_decay": 1e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.1 * lr_w)

    n_anc = min(96, max(48, n_cells // 28))
    k_pos = min(5, nbr_i_t.shape[1])
    n_pos = n_anc * k_pos
    n_rand = min(192, max(96, n_cells // 15))
    n_mix = n_anc + n_pos + n_rand
    k_hard = min(20, n_rand)

    denom_pairs = max(float(latent_dim * (latent_dim - 1)), 1.0)
    beta_mu = ortho_beta * float(n_genes) * x_mean_sq / denom_pairs
    alpha_mu = alpha_hk * float(n_genes) * x_mean_sq / denom_pairs
    hb_stop_step = int(round(hb_stop_frac * steps))

    active_man = float((w_lap > 0.0) + (w_geo > 0.0) + (w_loc > 0.0))
    for step_idx in range(steps):
        enc.train()
        anc = torch.randint(0, n_cells, (n_anc,), device=dev)
        cols = torch.multinomial(nbr_w_t[anc], num_samples=k_pos, replacement=False)
        pos = torch.gather(nbr_i_t[anc], 1, cols).reshape(-1)
        rand_b = torch.randint(0, n_cells, (n_rand,), device=dev)

        idx_all = torch.cat([anc, pos, rand_b, lm_idx_t], dim=0)
        x_all = xt[idx_all]
        c_all = enc(x_all)
        u_all = enc.cone_unit_repr(c_all)

        u_anc = u_all[:n_anc]
        u_pos = u_all[n_anc : n_anc + n_pos].view(n_anc, k_pos, latent_dim)
        u_rand = u_all[n_anc + n_pos : n_mix]
        u_lm = u_all[n_mix:]

        c_rec = torch.cat([c_all[:n_anc], c_all[n_anc + n_pos : n_mix]], dim=0)
        x_rec = torch.cat([xt[anc], xt[rand_b]], dim=0)
        b_dec = enc.b_hk if use_bias else 0.0
        loss_rec = ((c_rec @ enc.H_raw + b_dec - x_rec) ** 2).mean() / x_mean_sq

        loss_lap = torch.zeros((), device=dev)
        if w_lap > 0.0:
            w_p = torch.gather(nbr_w_t[anc], 1, cols)
            w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
            spread_u = torch.sum(torch.var(u_rand, dim=0)).clamp_min(1e-4)
            loss_lap = (w_p * ((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2)).sum(dim=1).mean() / spread_u

        loss_geo = torch.zeros((), device=dev)
        if w_geo > 0.0 and len(iu_r_t) > 10:
            d_u_lm = torch.sqrt(((u_lm[iu_r_t] - u_lm[iu_c_t]) ** 2).sum(dim=1) + 1e-6)
            loss_geo = _pearson_loss(d_u_lm, gd_fin_t)

        loss_loc = torch.zeros((), device=dev)
        if w_loc > 0.0:
            x_anc_t = x_tilde_t[anc]
            x_pos_t = x_tilde_t[pos].view(n_anc, k_pos, -1)
            x_rand_t = x_tilde_t[rand_b]
            d_x_pos = torch.sqrt(((x_anc_t.unsqueeze(1) - x_pos_t) ** 2).sum(dim=2) + 1e-6)
            d_u_pos = torch.sqrt(((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2) + 1e-6)
            d_x_neg = torch.cdist(x_anc_t, x_rand_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").clamp_min(1e-6)
            d_u_neg = torch.cdist(u_anc, u_rand, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").clamp_min(1e-6)
            is_nbr = (rand_b.view(1, 1, -1) == nbr_i_t[anc].unsqueeze(2)).any(dim=1) | (rand_b.view(1, -1) == anc.view(-1, 1))
            d_x_hard, hard_idx = torch.topk(d_x_neg.masked_fill(is_nbr, 1e6), k=k_hard, dim=1, largest=False)
            d_u_hard = torch.gather(d_u_neg, 1, hard_idx)
            d_u_cat = torch.cat([d_u_pos, d_u_hard], dim=1)
            d_x_cat = torch.cat([d_x_pos, d_x_hard], dim=1)
            ec = d_u_cat - d_u_cat.mean(dim=1, keepdim=True)
            xc_loc = d_x_cat - d_x_cat.mean(dim=1, keepdim=True)
            loc_r = (ec * xc_loc).sum(dim=1) / (torch.linalg.norm(ec, dim=1) * torch.linalg.norm(xc_loc, dim=1)).clamp_min(1e-6)
            loss_loc = (1.0 - loc_r).mean()

        loss_man = (w_lap * loss_lap + w_geo * loss_geo + w_loc * loss_loc) / max(active_man, 1.0)
        loss = loss_rec + lambda_man * loss_man

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if record_history and ((step_idx + 1) % 10 == 0 or step_idx == 0 or step_idx == steps - 1):
            with torch.no_grad():
                gw = enc.W_enc.grad
                w_norm = float(torch.linalg.norm(enc.W_enc).item())
                gw_norm = float(torch.linalg.norm(gw).item()) if gw is not None else 0.0
                comp_w = float(torch.linalg.norm(enc.W_enc * gw).item()) / max(w_norm * gw_norm, 1e-12) if gw is not None else 0.0
        torch.nn.utils.clip_grad_norm_(enc.parameters(), max_norm=5.0)
        opt.step()
        sched.step()
        enc.project_nonnegative_()

        if step_idx < hb_stop_step:
            with torch.no_grad():
                c_full = _chunked_enc_forward(enc, xt)
                h_norms = _mu_update_hb_once(
                    xt, c_full, enc.H_raw, enc.b_hk if use_bias else None, x_col_mean,
                    r_disp_sq_t, phi_hk_t, off_mask, beta_mu, alpha_mu, lambda_b,
                )
                enc.W_enc.mul_(h_norms.T).clamp_min_(EPS_PARAM)

        if record_history and ((step_idx + 1) % 10 == 0 or step_idx == 0 or step_idx == steps - 1):
            with torch.no_grad():
                enc.eval()
                if step_idx >= hb_stop_step:
                    c_full = _chunked_enc_forward(enc, xt)
                ctc = (c_full.T @ c_full) / float(n_cells)
                ctx = (c_full.T @ xt) / float(n_cells)
                grad_h = ctc @ enc.H_raw - ctx + beta_mu * (((enc.H_raw @ enc.H_raw.T) * off_mask) @ enc.H_raw)
                if use_bias:
                    grad_h = grad_h + c_full.mean(dim=0, keepdim=True).T @ enc.b_hk
                comp_h = float(torch.linalg.norm(enc.H_raw * grad_h).item()) / max(
                    float(torch.linalg.norm(enc.H_raw).item()) * float(torch.linalg.norm(grad_h).item()), 1e-12
                )
                vmse = _chunked_val_mse(xv, _chunked_enc_forward(enc, xv), enc.H_raw, enc.b_hk if use_bias else None) if xv is not None else float(loss_rec.item())
                hist.append({
                    "round": step_idx + 1,
                    "val_mse": round(vmse, 6),
                    "comp_slack_w": round(comp_w, 6),
                    "comp_slack_h": round(comp_h, 6),
                    "loss_rec": round(float(loss_rec.item()), 6),
                    "loss_man": round(float(loss_man.item()), 6),
                })

    enc.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    with torch.no_grad():
        c_tr_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
        h_raw = enc.H_raw.cpu().numpy().astype(np.float32)
        b_np = enc.b_hk.cpu().numpy().astype(np.float32) if use_bias else None

    del xt, x_tilde_t, nbr_i_t, nbr_w_t
    if xv is not None:
        del xv
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    out = {
        "encoder": enc,
        "h_raw": h_raw,
        "h_bar": h_bar,
        "b_hk": b_np,
        "c_bar": c_bar,
        "c_tr_raw": c_tr_raw,
        "dead_factors": dead,
        "picked_seed": picked_seed,
        "elapsed_seconds": elapsed,
        "device": dev,
    }
    if record_history:
        out["history"] = hist
    return out


def verify_minimal_math() -> dict:
    """Verify Route A Minimal Zero-PCA 3-hyperparameter encoder invariants, gradients, OOS & CSR parity."""
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.05, 2.5, size=(48, 24)).astype(np.float32)
    res = fit_scmanifold_minimal(x_np[:36], latent_dim=5, steps=16, seed=7, device="cpu")
    enc = res["encoder"]
    for nm, p in enc.named_parameters():
        assert float(p.min().item()) >= EPS_PARAM - 1e-12, f"Negative {nm}"
    for nm, buf in enc.named_buffers():
        if nm != "eye_k":
            assert float(buf.min().item()) >= 0.0, f"Negative buffer {nm}"
    enc.zero_grad(set_to_none=True)
    ((enc(torch.as_tensor(x_np[:12], dtype=torch.float32)) ** 2).sum()).backward()
    assert enc.W_enc.grad is not None and float(enc.W_enc.grad.abs().sum().item()) > 0.0
    with torch.no_grad():
        enc.eval()
        xt_te = torch.as_tensor(x_np[36:], dtype=torch.float32)
        oos_diff = float((enc(xt_te)[0:1] - enc(xt_te[0:1])).abs().max().item())
        assert oos_diff < 1e-6, f"Minimal single-cell OOS invariance violated: {oos_diff}"
    csr_res = infer_sparse_csr_cpu(res, sparse.csr_matrix(x_np[36:]), n_repeats=1)
    dense_res = infer_encoder_oos(res, x_np[36:], device="cpu")
    csr_diff = float(np.max(np.abs(csr_res["c_bar"] - dense_res["c_bar"])))
    assert csr_diff < 1e-5, f"Minimal CSR vs dense mismatch: {csr_diff}"
    return {"min_oos_single_diff": oos_diff, "min_csr_diff": csr_diff, "picked_seed": res["picked_seed"]}


def verify_graph_kkt_math() -> dict:
    """Verify v1 analytic grad/MM monotonicity AND v3 unrolled autograd, strict non-negativity, b_hk MM, & OOS invariance."""
    torch.manual_seed(7)
    n, g, k = 32, 20, 5
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.1, 2.5, size=(n, g)).astype(np.float64)
    gr = build_train_cell_graph(x_np.astype(np.float32), k_nbr=6, n_pcs=10, seed=7)
    s_np = gr["s_hat"].toarray().astype(np.float64)

    xt = torch.as_tensor(x_np, dtype=torch.float64)
    st = torch.as_tensor(s_np, dtype=torch.float64)
    lt = torch.eye(n, dtype=torch.float64) - st
    ht = torch.rand(k, g, dtype=torch.float64) + 0.1
    wt = (torch.rand(g, k, dtype=torch.float64) + 0.1).requires_grad_(True)
    gamma_c = 1.5

    c0 = xt @ wt
    loss = 0.5 * ((c0 @ ht - xt) ** 2).sum() / n + 0.5 * gamma_c * torch.trace(c0.T @ lt @ c0) / n
    loss.backward()

    q = (xt.T @ xt) / n
    qs = (xt.T @ (st @ xt)) / n
    eye_k = torch.eye(k, dtype=torch.float64)
    g_hand = (q @ wt.detach()) @ (ht @ ht.T + gamma_c * eye_k) - q @ ht.T - gamma_c * (qs @ wt.detach())
    rel_err = float((wt.grad - g_hand).norm() / max(float(wt.grad.norm()), 1e-12))

    w_cur = wt.detach().clone()
    hh_reg = ht @ ht.T + gamma_c * eye_k
    qh = q @ ht.T
    prev = float(loss.item())
    incs = 0
    for _ in range(20):
        num = qh + gamma_c * (qs @ w_cur)
        den = (q @ w_cur) @ hh_reg
        w_cur = (w_cur * (num / den.clamp_min(1e-12))).clamp_min(1e-10)
        c_n = xt @ w_cur
        cur = float((0.5 * ((c_n @ ht - xt) ** 2).sum() / n + 0.5 * gamma_c * torch.trace(c_n.T @ lt @ c_n) / n).item())
        if cur > prev + 1e-12:
            incs += 1
        prev = cur

    # Check actual Stage-1 V3 _mu_step_b_hk monotonicity under its penalized least-squares objective
    x_v3 = rng.uniform(0.0, 3.0, size=(48, g)).astype(np.float32) + np.full((1, g), 0.4, dtype=np.float32)
    xt_f = torch.as_tensor(x_v3, dtype=torch.float32)
    cf = torch.rand(48, k) + 0.1
    hf = torch.rand(k, g) + 0.1
    bf = torch.rand(1, g) + 0.1
    sp_pen = torch.rand(1, g) + 0.5
    xm = xt_f.mean(dim=0, keepdim=True)
    b_incs = 0
    for _ in range(15):
        b_prev_full = 0.5 * float(((cf @ hf + bf - xt_f) ** 2).sum().item()) / 48.0 + 0.5 * float(((0.05 * sp_pen) * (bf ** 2)).sum().item())
        _mu_step_b_hk(xm, cf, hf, bf, sp_pen)
        b_cur_full = 0.5 * float(((cf @ hf + bf - xt_f) ** 2).sum().item()) / 48.0 + 0.5 * float(((0.05 * sp_pen) * (bf ** 2)).sum().item())
        if b_cur_full > b_prev_full + 1e-7:
            b_incs += 1

    # v3 unit invariant tests: zero-PCA GraphKKTv3Encoder strict non-negativity, grad through 6 ProxKKT steps, OOS invariance & CSR parity
    res_v3 = fit_graph_kkt_v3(
        x_v3[:36], None, latent_dim=k, graph=None,
        stage1_rounds=12, stage2_steps=6, seed=7, device="cpu",
    )
    enc_v3 = res_v3["encoder"]
    for pname, p in enc_v3.named_parameters():
        assert float(p.min().item()) >= EPS_PARAM - 1e-12, f"v3 negative weight in {pname}"
    for bname, buf in enc_v3.named_buffers():
        assert float(buf.min().item()) >= 0.0, f"v3 negative buffer in {bname}"

    enc_v3.zero_grad(set_to_none=True)
    x_chk = torch.as_tensor(x_v3[:12], dtype=torch.float32)
    c_chk3 = enc_v3(x_chk)
    ((c_chk3 ** 2).sum()).backward()
    for pname, p in enc_v3.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero/None grad on {pname}"

    with torch.no_grad():
        enc_v3.eval()
        xt_te = torch.as_tensor(x_v3[36:], dtype=torch.float32)
        v3_oos_diff = float((enc_v3(xt_te)[0:1] - enc_v3(xt_te[0:1])).abs().max().item())
        assert v3_oos_diff < 1e-6, f"v3 single-cell OOS invariance violated: {v3_oos_diff}"

    x_csr = sparse.csr_matrix(x_v3[36:])
    v3_csr_res = infer_sparse_csr_cpu(res_v3, x_csr, n_repeats=1)
    v3_dense_res = infer_encoder_oos(res_v3, x_v3[36:], device="cpu")
    v3_csr_diff = float(np.max(np.abs(v3_csr_res["c_bar"] - v3_dense_res["c_bar"])))
    assert v3_csr_diff < 1e-5, f"CSR vs dense mismatch on v3: {v3_csr_diff}"

    assert rel_err < 1e-12, f"Gradient error too large: {rel_err}"
    assert incs == 0, f"MM monotonicity failed: {incs}"
    assert b_incs == 0, f"b_hk MM monotonicity failed: {b_incs}"
    min_chk = verify_minimal_math()
    return {
        "grad_rel_err": rel_err,
        "mm_increases": incs,
        "v3_oos_single_diff": v3_oos_diff,
        "v3_csr_diff": v3_csr_diff,
        "b_hk_mm_increases": b_incs,
        **min_chk,
    }


if __name__ == "__main__":
    print("Math check:", verify_graph_kkt_math())
