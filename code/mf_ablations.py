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
    fit_graph_kkt_v3,
    fit_scmanifold_minimal,
)

V4_ABLATIONS = (
    "Gold-3P",
    "3P-PCA50",
    "3P-1Pass",
    "3P-NoKKT",
    "3P-NoGeo",
    "3P-NoLoc",
    "3P-NoLap",
    "3P-NoBias",
    "3P-SeedNNDSVD",
    "3P-MedGate",
)

_V4_VAR_FLAGS = {
    "Gold-3P": {},
    "3P-PCA50": {"graph_mode": "pca50"},
    "3P-1Pass": {"graph_mode": "zero_pca_1pass"},
    "3P-NoKKT": {"use_kkt": False},
    "3P-NoGeo": {"w_geo": 0.0},
    "3P-NoLoc": {"w_loc": 0.0},
    "3P-NoLap": {"w_lap": 0.0},
    "3P-NoBias": {"use_bias": False},
    "3P-SeedNNDSVD": {"seed_mode": "nndsvd"},
    "3P-MedGate": {"alpha_hk": 0.08},
}


def fit_ablation_variant(
    variant: str,
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 10,
    graph: dict | None = None,
    bundle: dict | None = None,
    graph_gamma: float = 10.0,
    ortho_beta: float = 0.25,
    joint_rounds: int = 400,
    eval_every: int = 25,
    seed: int = 42,
    device: str | None = None,
    v3_params: dict[str, float] | None = None,
    v4_params: dict[str, float] | None = None,
) -> dict:
    """Run controlled single-component ablation for v1, v3, and Route A (v4) variants."""
    if variant in _V4_VAR_FLAGS:
        vp4 = v4_params or {}
        flags = _V4_VAR_FLAGS[variant]
        gmode = str(flags.get("graph_mode", "zero_pca_2pass"))
        return fit_scmanifold_minimal(
            x_train,
            x_val,
            latent_dim=latent_dim,
            bundle=(bundle if gmode != "pca50" else None),
            graph=(graph if gmode == "pca50" else None),
            graph_mode=gmode,
            lambda_man=float(vp4.get("lambda_man", 0.85)),
            ortho_beta=float(vp4.get("ortho_beta", 0.40)),
            lambda_b=float(vp4.get("lambda_b", 1.0)),
            alpha_hk=float(flags.get("alpha_hk", 0.0)),
            w_loc=float(flags.get("w_loc", 1.0)),
            w_geo=float(flags.get("w_geo", 1.0)),
            w_lap=float(flags.get("w_lap", 1.0)),
            use_bias=bool(flags.get("use_bias", True)),
            use_kkt=bool(flags.get("use_kkt", True)),
            seed_mode=str(flags.get("seed_mode", "auto")),
            seed=seed,
            device=device,
        )
    if variant == "Graph-KKT-v1":
        return fit_graph_kkt_mu(x_train, x_val, latent_dim, graph=graph, graph_gamma=graph_gamma, ortho_beta=ortho_beta, kkt_steps=2, joint_rounds=joint_rounds, eval_every=eval_every, seed=seed, device=device)
    if variant in ("Graph-KKT-v3", "v3-NoStage2", "v3-NoKKT", "v3-NoBias", "v3-NoGeo", "v3-NoLoc", "v3-NoLap", "v3-SeedNNDSVD"):
        vp3 = v3_params or {}
        return fit_graph_kkt_v3(
            x_train,
            x_val,
            latent_dim=latent_dim,
            graph=graph,
            gamma_c=float(vp3.get("gamma_c", 6.5)),
            y_mix=float(vp3.get("y_mix", 0.65)),
            w_geo=0.0 if variant == "v3-NoGeo" else float(vp3.get("w_geo", 0.36)),
            w_loc=0.0 if variant == "v3-NoLoc" else float(vp3.get("w_loc", 1.15)),
            w_lap=0.0 if variant == "v3-NoLap" else 0.38,
            w_rec=float(vp3.get("w_rec", 1.00)),
            heat_steps=int(vp3.get("heat_steps", 2)),
            use_stage2=(variant != "v3-NoStage2"),
            use_kkt=(variant != "v3-NoKKT"),
            use_bias=(variant != "v3-NoBias"),
            seed_mode="nndsvd" if variant == "v3-SeedNNDSVD" else "auto",
            seed=seed,
            device=device,
        )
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
    h_mat = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=60, ortho_beta=ortho_beta)
    enc = GraphKKTEncoder(n_genes, latent_dim, use_kkt=use_kkt, kkt_steps=(2 if use_kkt else 0), h_anchor=h_mat, x_train=xt).to(dev)
    q_xx, q_s = _compute_static_gram_mats(x_train, xt, graph, graph_gamma, dev)
    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)
    with torch.no_grad():
        best_score = float("inf")
        best_enc = copy.deepcopy(enc.state_dict())
        best_h = h_mat.clone()

    for rnd in range(1, joint_rounds + 1):
        with torch.no_grad():
            hh = enc.hh_ref
            xh_tr = xt @ h_mat.T
            qh_tr = q_xx @ h_mat.T if q_xx is not None else (xt.T @ xh_tr) / n_cells_f
            qw_t = q_xx @ enc.W if q_xx is not None else (xt.T @ (xt @ enc.W)) / n_cells_f
            num_w = qh_tr + graph_gamma * (q_s @ enc.W) if (graph_gamma > 0.0 and q_s is not None) else qh_tr
            den_w = qw_t @ (hh + graph_gamma * eye_k) if (graph_gamma > 0.0 and q_s is not None) else (qw_t @ hh)
            ratio_w = torch.ones_like(den_w)
            vw = den_w > 0.0
            ratio_w[vw] = num_w[vw] / den_w[vw]
            enc.W.mul_(ratio_w).clamp_min_(EPS_PARAM)

            c_fresh = enc(xt, xh=xh_tr)
            _mu_step_h(xt, c_fresh, h_mat, ortho_beta)
            enc.sync_h(h_mat)
            if rnd % eval_every == 0 or rnd == joint_rounds:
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
