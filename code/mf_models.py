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


def _chunked_recon_mse(c_mat: np.ndarray, h_mat: np.ndarray, x_mat: np.ndarray, chunk: int = 8192) -> float:
    sq_err = 0.0
    n_rows = x_mat.shape[0]
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        diff = c_mat[s:e] @ h_mat - x_mat[s:e]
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


def _nndsvd_init_mats(x_train: np.ndarray, k: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    u, s, vt = randomized_svd(x_train, n_components=k, random_state=seed)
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
) -> torch.Tensor:
    c_anc, h_mat = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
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
    t_inf0 = time.perf_counter()
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_k0 = time.perf_counter()
    c_raw = enc(xt).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_k1 = time.perf_counter()
    t_inf1 = time.perf_counter()
    c_bar, _, _ = l1_normalize_ch(c_raw, h_raw)
    return {
        "c_raw": c_raw,
        "c_bar": c_bar,
        "test_mse": round(_chunked_recon_mse(c_bar, fit_res["h_bar"], x_test), 6),
        "infer_seconds": round(t_inf1 - t_inf0, 6),
        "kernel_seconds": round(t_k1 - t_k0, 6),
    }


def infer_sparse_csr_cpu(fit_res: dict, x_csr: sparse.csr_matrix, n_repeats: int = 20) -> dict:
    """Single-thread CPU sparse CSR OOS projection benchmark (20 repeats median/IQR)."""
    enc = fit_res["encoder"]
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


def verify_graph_kkt_math() -> dict:
    """Verify exact analytic gradient of L_sym W objective vs float64 autograd and monotonic MM descent."""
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

    assert rel_err < 1e-12, f"Gradient error too large: {rel_err}"
    assert incs == 0, f"MM monotonicity failed: {incs}"
    return {"grad_rel_err": rel_err, "mm_increases": incs}


if __name__ == "__main__":
    print("Math check:", verify_graph_kkt_math())
