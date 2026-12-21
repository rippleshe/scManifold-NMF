"""Controlled component-swap ablation variants for scManifold-NMF (kept separate from core Graph-KKT-MU)."""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np
import torch
from torch import nn

from mf_data import build_train_cell_graph, l1_normalize_ch
from mf_models import (
    EPS_H,
    EPS_PARAM,
    GraphKKTEncoder,
    _anchor_h_nndsvd,
    _compute_static_gram_mats,
    _fast_h_obj,
    _fast_mse,
    _mu_step_h,
    _nndsvd_init_mats,
    _scale_match_init_fast,
    fit_graph_kkt_mu,
)


def _rms_mu_armijo_step(
    params: list[nn.Parameter],
    loss_before: float,
    eval_fn: Callable[[], float],
    step_prev: float,
    c_armijo: float = 1e-4,
    rho: float = 0.5,
    max_bt: int = 25,
) -> tuple[bool, float, int, float]:
    olds, grads, pos_grads, neg_grads, lams = [], [], [], [], []
    dir_slope = 0.0
    with torch.no_grad():
        for p in params:
            g = p.grad
            if g is None:
                olds.append(p.detach().clone())
                z = torch.zeros_like(p)
                grads.append(z); pos_grads.append(z); neg_grads.append(z); lams.append(1e-8)
                continue
            olds.append(p.detach().clone())
            gp = torch.clamp_min(g, 0.0)
            gn = torch.clamp_min(-g, 0.0)
            lam = max(1e-8, float(torch.sqrt((g * g).mean()).item()))
            grads.append(g); pos_grads.append(gp); neg_grads.append(gn); lams.append(lam)
            dir_slope -= float(((p * (g * g)) / (gp + lam)).sum(dtype=torch.float64).item())

        if not np.isfinite(dir_slope) or dir_slope >= 0.0:
            return False, max(1e-6, step_prev * 0.25), 0, loss_before

        alpha = min(1.0, max(2e-4, step_prev * 2.0))
        for bt in range(max_bt):
            ok_finite = True
            for p, old, gp, gn, lam in zip(params, olds, pos_grads, neg_grads, lams):
                upd = (old * (((1.0 - alpha) * gp + alpha * gn + lam) / (gp + lam))).clamp_min(EPS_PARAM)
                if not torch.isfinite(upd).all():
                    ok_finite = False
                    break
                p.copy_(upd)
            if ok_finite:
                cand = eval_fn()
                if np.isfinite(cand) and cand <= loss_before + c_armijo * alpha * dir_slope + 1e-12:
                    return True, alpha, bt, cand
            alpha *= rho

        for p, old in zip(params, olds):
            p.copy_(old)
        return False, max(1e-6, step_prev * 0.25), max_bt, loss_before


class LogABGraphKKTEncoder(nn.Module):
    """Legacy 2-layer log1p proposal C0 = log(1 + X A) B + 1-step KKT division (for ablation only)."""

    def __init__(self, n_genes: int, latent_dim: int, h_anchor: torch.Tensor, x_train: torch.Tensor, kkt_steps: int = 2) -> None:
        super().__init__()
        dev = h_anchor.device
        self.kkt_steps = int(kkt_steps)
        self.use_kkt = self.kkt_steps > 0
        self.A = nn.Parameter(torch.empty(n_genes, latent_dim, device=dev))
        self.B = nn.Parameter(torch.empty(latent_dim, latent_dim, device=dev))
        self.register_buffer("h_ref", h_anchor.detach().clone())
        self.register_buffer("hh_ref", h_anchor @ h_anchor.T)
        with torch.no_grad():
            h_unit = h_anchor / torch.linalg.norm(h_anchor, dim=1, keepdim=True).clamp_min(1e-8)
            self.A.copy_(h_unit.T.clamp_min(1e-4))
            eye_k = torch.eye(latent_dim, device=dev) + 1e-3 * (1.0 - torch.eye(latent_dim, device=dev))
            self.B.copy_(eye_k)
            c0 = torch.log1p(x_train @ self.A) @ self.B
            _scale_match_init_fast(x_train @ h_anchor.T, self.hh_ref, c0, self.B)
            self.B.clamp_min_(EPS_PARAM)

    @torch.no_grad()
    def sync_h(self, h_mat: torch.Tensor) -> None:
        self.h_ref.copy_(h_mat)
        self.hh_ref.copy_(h_mat @ h_mat.T)

    def forward(self, x: torch.Tensor, xh: torch.Tensor | None = None) -> torch.Tensor:
        c = (torch.log1p(x @ self.A) @ self.B).clamp_min(1e-8)
        if self.kkt_steps <= 0:
            return c
        num = x @ self.h_ref.T if xh is None else xh
        for _ in range(self.kkt_steps):
            c = (c * (num / (c @ self.hh_ref).clamp_min(1e-8))).clamp_min(1e-8)
        return c


def fit_ablation_variant(
    variant: str,
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    graph: dict | None = None,
    graph_gamma: float = 10.0,
    ortho_beta: float = 0.25,
    joint_rounds: int = 400,
    eval_every: int = 25,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Run controlled single-component ablation: NoGraph-KKT, NoKKT-Graph, KKT-1step, Tied-Graph-KKT, LogAB-Graph-KKT, RandInit-Graph-KKT."""
    if variant == "NoGraph-KKT":
        return fit_graph_kkt_mu(x_train, x_val, latent_dim, graph=None, graph_gamma=0.0, ortho_beta=ortho_beta, kkt_steps=2, joint_rounds=joint_rounds, eval_every=eval_every, seed=seed, device=device)
    if variant == "KKT-1step":
        return fit_graph_kkt_mu(x_train, x_val, latent_dim, graph=graph, graph_gamma=graph_gamma, ortho_beta=ortho_beta, kkt_steps=1, joint_rounds=joint_rounds, eval_every=eval_every, seed=seed, device=device)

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

    if graph_gamma > 0.0 and graph is None:
        graph = build_train_cell_graph(x_train, k_nbr=15, n_pcs=50, seed=seed)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    def _to_sparse_gpu():
        if graph is None or graph_gamma <= 0.0:
            return None, None
        sh = graph["s_hat"].tocoo()
        s_gpu = torch.sparse_coo_tensor(
            torch.as_tensor(np.vstack([sh.row, sh.col]), dtype=torch.long, device=dev),
            torch.as_tensor(sh.data, dtype=torch.float32, device=dev),
            size=(n_cells, n_cells),
        ).coalesce()
        d_gpu = torch.as_tensor(graph["d_hat"], dtype=torch.float32, device=dev)[:, None]
        return s_gpu, d_gpu

    if variant == "Tied-Graph-KKT":
        c_mat, h_mat = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
        with torch.no_grad():
            h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
            _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, c_mat, c_mat)
            s_gpu, d_gpu = _to_sparse_gpu()
            best_score = float("inf")
            best_h = h_mat.clone()
            for rnd in range(1, joint_rounds + 1):
                num_c = xt @ h_mat.T
                den_c = c_mat @ (h_mat @ h_mat.T)
                if s_gpu is not None:
                    num_c = num_c + graph_gamma * torch.sparse.mm(s_gpu, c_mat)
                    den_c = den_c + graph_gamma * (d_gpu * c_mat)
                c_mat.mul_(num_c / den_c.clamp_min(1e-12)).clamp_min_(EPS_H)
                _mu_step_h(xt, c_mat, h_mat, ortho_beta=ortho_beta)
                if rnd % eval_every == 0 or rnd == joint_rounds:
                    enc_tmp = GraphKKTEncoder(n_genes, latent_dim, use_kkt=True, kkt_steps=2, h_anchor=h_mat, x_train=xt).to(dev)
                    val_mse = _fast_mse(x_sq_va, enc_tmp(xv), xv @ h_mat.T, h_mat @ h_mat.T, float(xv.numel()))
                    if val_mse < best_score:
                        best_score = val_mse
                        best_h = h_mat.clone()
            enc = GraphKKTEncoder(n_genes, latent_dim, use_kkt=True, kkt_steps=2, h_anchor=best_h, x_train=xt).to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed = round(time.perf_counter() - t0, 3)
            c_tr_raw = enc(xt).cpu().numpy().astype(np.float32)
            h_raw = best_h.cpu().numpy().astype(np.float32)
            c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
            return {"encoder": enc, "h_raw": h_raw, "h_bar": h_bar, "c_bar": c_bar, "c_tr_raw": c_tr_raw, "dead_factors": dead, "elapsed_seconds": elapsed, "w_loss_inc": 0, "h_loss_inc": 0, "device": dev}

    use_kkt = variant != "NoKKT-Graph"
    is_rand = variant == "RandInit-Graph-KKT"
    is_logab = variant == "LogAB-Graph-KKT"

    if not is_rand:
        h_mat = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=60, ortho_beta=ortho_beta)
        warmup_rounds = 0
    else:
        h_mat = torch.rand(latent_dim, n_genes, device=dev) ** 2 + 1e-3
        with torch.no_grad():
            h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
        warmup_rounds = 100

    if not is_logab:
        enc: nn.Module = GraphKKTEncoder(n_genes, latent_dim, use_kkt=use_kkt, kkt_steps=(2 if use_kkt else 0), h_anchor=None if is_rand else h_mat, x_train=None if is_rand else xt).to(dev)
        if is_rand:
            enc.sync_h(h_mat)
            with torch.no_grad():
                _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, enc(xt), enc.W)
        q_xx, q_s = _compute_static_gram_mats(x_train, xt, graph, graph_gamma, dev)
        s_gpu = d_gpu = None
    else:
        enc = LogABGraphKKTEncoder(n_genes, latent_dim, h_anchor=h_mat, x_train=xt).to(dev)
        q_xx = q_s = None
        s_gpu, d_gpu = _to_sparse_gpu()

    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)
    with torch.no_grad():
        best_score = float("inf")
        best_enc = copy.deepcopy(enc.state_dict())
        best_h = h_mat.clone()

    step_enc = 0.5
    total_r = warmup_rounds + joint_rounds
    for rnd in range(1, total_r + 1):
        in_warmup = rnd <= warmup_rounds
        ob = 0.0 if in_warmup else ortho_beta
        gg = 0.0 if in_warmup else graph_gamma

        if not is_logab:
            with torch.no_grad():
                hh = enc.hh_ref
                xh_tr = xt @ h_mat.T
                qh_tr = q_xx @ h_mat.T if q_xx is not None else (xt.T @ xh_tr) / n_cells_f
                qw_t = q_xx @ enc.W if q_xx is not None else (xt.T @ (xt @ enc.W)) / n_cells_f
                num_w = qh_tr + gg * (q_s @ enc.W) if (gg > 0.0 and q_s is not None) else qh_tr
                den_w = qw_t @ (hh + gg * eye_k) if (gg > 0.0 and q_s is not None) else (qw_t @ hh)
                ratio_w = torch.ones_like(den_w)
                vw = den_w > 0.0
                ratio_w[vw] = num_w[vw] / den_w[vw]
                enc.W.mul_(ratio_w).clamp_min_(EPS_PARAM)
        else:
            with torch.no_grad():
                hh = enc.hh_ref
                xh_tr = xt @ h_mat.T
                c0_b = torch.log1p(xt @ enc.A) @ enc.B
                l_w_bef = _fast_mse(x_sq_tr, c0_b, xh_tr, hh, float(xt.numel())) * n_genes * 0.5
                if gg > 0.0 and s_gpu is not None:
                    lc0 = d_gpu * c0_b - torch.sparse.mm(s_gpu, c0_b)
                    l_w_bef += 0.5 * gg * float((c0_b * lc0).sum(dtype=torch.float64).item()) / n_cells_f
            enc.zero_grad(set_to_none=True)
            c0_cur = torch.log1p(xt @ enc.A) @ enc.B
            loss_w = 0.5 * (x_sq_tr - 2.0 * (c0_cur * xh_tr).sum() + ((c0_cur.T @ c0_cur) * hh).sum()) / n_cells_f
            if gg > 0.0 and s_gpu is not None:
                loss_w = loss_w + 0.5 * gg * (c0_cur * (d_gpu * c0_cur - torch.sparse.mm(s_gpu, c0_cur))).sum() / n_cells_f
            loss_w.backward()

            def _eval_logab() -> float:
                c0_n = torch.log1p(xt @ enc.A) @ enc.B
                cx = float((c0_n * xh_tr).sum(dtype=torch.float64).item())
                cch = float(((c0_n.T @ c0_n).to(torch.float64) * hh.to(torch.float64)).sum().item())
                v = max(0.0, 0.5 * (x_sq_tr - 2.0 * cx + cch) / n_cells_f)
                if gg > 0.0 and s_gpu is not None:
                    lcn = d_gpu * c0_n - torch.sparse.mm(s_gpu, c0_n)
                    v += 0.5 * gg * max(0.0, float((c0_n * lcn).sum(dtype=torch.float64).item()) / n_cells_f)
                return v

            _, step_enc, _, _ = _rms_mu_armijo_step([enc.A, enc.B], l_w_bef, _eval_logab, step_enc)

        with torch.no_grad():
            if rnd == warmup_rounds and not is_logab:
                norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
                h_mat.div_(norms)
                enc.W.mul_(norms.T)
                enc.sync_h(h_mat)
                xh_tr = xt @ h_mat.T
            c_fresh = enc(xt, xh=xh_tr)
            _mu_step_h(xt, c_fresh, h_mat, ob)
            enc.sync_h(h_mat)
            if (not in_warmup) and (rnd % eval_every == 0 or rnd == total_r):
                c_va = enc(xv)
                val_mse = _fast_mse(x_sq_va, c_va, xv @ h_mat.T, enc.hh_ref, float(xv.numel()))
                if val_mse < best_score:
                    best_score = val_mse
                    best_enc = copy.deepcopy(enc.state_dict())
                    best_h = h_mat.clone()

    enc.load_state_dict(best_enc)
    enc.sync_h(best_h)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    with torch.no_grad():
        c_tr_raw = enc(xt).cpu().numpy().astype(np.float32)
        h_raw = best_h.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    return {"encoder": enc, "h_raw": h_raw, "h_bar": h_bar, "c_bar": c_bar, "c_tr_raw": c_tr_raw, "dead_factors": dead, "elapsed_seconds": elapsed, "w_loss_inc": 0, "h_loss_inc": 0, "device": dev}
