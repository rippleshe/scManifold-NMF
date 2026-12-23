"""Minimal Golden scManifold-NMF probe v2 (Gold-v2-3P):
- Zero-PCA 2-pass self-denoised Pearson-cosine 15-NN graph
- Pure 3-hyperparameter unified objective (lambda_man, ortho_beta, lambda_b) with zero magic constants;
  optional zero-magic median-hinge ablation max(0, 1 - r_g)
- Objective-based NNDSVD vs SPA selection via unified dictionary objective
- Local 5-neighbor + top-20 X_tilde hard-negative Pearson distance alignment (no all-pairs dilution)

Strictly read-only with respect to results/ and results_v3/; outputs solely to results_minimal_probe/gold_v2_*.csv.
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

from mf_data import generate_manifold_sim, l1_normalize_ch, load_real_dataset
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
from mf_minimal_probe import (
    MinimalGraphKKTEncoder,
    _build_graph_bundle_from_shat,
    _pearson_loss,
    build_pca50_graph_bundle,
    build_zero_pca_graph_bundle,
    infer_minimal_csr_cpu,
    infer_minimal_oos,
    strict_hk_audit,
)
from mf_models import (
    EPS_H,
    EPS_PARAM,
    _anchor_h_nndsvd,
    _chunked_enc_forward,
    _scale_match_init_fast,
    _spa_cone_init_v3,
)

ROOT = Path(__file__).resolve().parents[1]
V3_DIR = ROOT / "results_v3"
PROBE_DIR = ROOT / "results_minimal_probe"
PROBE_DIR.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# 1. Zero-PCA 2-Pass Self-Denoised Graph Builder
# =============================================================================
def _knn_shat_from_coords(coords: np.ndarray, k_nbr: int = 15) -> sparse.csr_matrix:
    n_cells = coords.shape[0]
    k_eff = min(k_nbr, max(1, n_cells - 1))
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


def build_zero_pca_2pass_graph_bundle(x_train: np.ndarray, k_nbr: int = 15, n_lm: int = 256, seed: int = 42) -> dict:
    """Zero-PCA 2-pass self-denoised 15-NN graph: rough Pearson kNN -> 1-step graph smoothing -> refined 15-NN."""
    x_tr = np.asarray(x_train, dtype=np.float32)
    xc = x_tr - x_tr.mean(axis=0, keepdims=True)
    xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    s0 = _knn_shat_from_coords(xu, k_nbr=k_nbr)
    x_sm0 = (0.5 * xu + 0.5 * (s0 @ xu)).astype(np.float32)
    xu_den = (x_sm0 / np.maximum(np.linalg.norm(x_sm0, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    s_hat = _knn_shat_from_coords(xu_den, k_nbr=k_nbr)
    return _build_graph_bundle_from_shat(x_tr, s_hat, xu_den, k_nbr=k_nbr, n_lm=n_lm, seed=seed)


# =============================================================================
# 2. Unified Alternating MU Step & Objective-Based Dual Seeding
# =============================================================================
@torch.no_grad()
def _mu_update_hb_once(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor,
    x_col_mean: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    phi_hk_t: torch.Tensor,
    off_mask: torch.Tensor,
    beta_mu: float,
    alpha_mu: float,
    lambda_b: float,
) -> torch.Tensor:
    """Single monotone MU update for (H, b) under the unified objective; returns H row norms."""
    n_f = float(xt.shape[0])
    ctc = (c_mat.T @ c_mat) / n_f
    ctx = (c_mat.T @ xt) / n_f
    c_mean = c_mat.mean(dim=0, keepdim=True)

    hh = h_mat @ h_mat.T
    m_off = hh * off_mask
    eh = off_mask @ h_mat

    den_h = ctc @ h_mat + c_mean.T @ b_vec + beta_mu * (m_off @ h_mat) + alpha_mu * (eh * phi_hk_t)
    h_mat.mul_(ctx / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)
    h_norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
    h_mat.div_(h_norms)

    den_b = c_mean @ h_mat + (1.0 + lambda_b * r_disp_sq_t) * b_vec
    b_vec.mul_(x_col_mean / den_b.clamp_min(1e-12)).clamp_min_(EPS_PARAM)
    return h_norms


@torch.no_grad()
def _unified_dict_objective(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    phi_hk_t: torch.Tensor,
    off_mask: torch.Tensor,
    x_mean_sq: float,
    ortho_beta: float,
    alpha_hk: float,
    lambda_b: float,
) -> float:
    """Exact normalized unified dictionary objective J(C, H, b) with zero heuristic selector weights."""
    n_cells, n_genes = xt.shape
    k = h_mat.shape[0]
    denom_pairs = max(float(k * (k - 1)), 1.0)

    sq = 0.0
    for s in range(0, n_cells, 8192):
        e = min(n_cells, s + 8192)
        diff = c_mat[s:e] @ h_mat + b_vec - xt[s:e]
        sq += float((diff * diff).sum(dtype=torch.float64).item())
    loss_rec = 0.5 * (sq / max(float(n_cells * n_genes) * x_mean_sq, 1e-12))

    hh = h_mat @ h_mat.T
    loss_ortho = 0.25 * ortho_beta * float(((hh * off_mask) ** 2).sum().item()) / denom_pairs

    h_cross = float((((off_mask @ h_mat) * h_mat) * phi_hk_t).sum().item())
    loss_hk_rep = 0.5 * alpha_hk * h_cross / denom_pairs

    loss_hk_b = 0.5 * lambda_b * float((r_disp_sq_t * (b_vec ** 2)).mean().item()) / x_mean_sq
    return loss_rec + loss_ortho + loss_hk_rep + loss_hk_b


@torch.no_grad()
def _warmup_and_select_seed(
    x_tr: np.ndarray,
    xt: torch.Tensor,
    sx_np: np.ndarray,
    b_init_np: np.ndarray,
    latent_dim: int,
    x_col_mean: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    phi_hk_t: torch.Tensor,
    off_mask: torch.Tensor,
    x_mean_sq: float,
    ortho_beta: float,
    alpha_hk: float,
    lambda_b: float,
    warmup_rounds: int = 35,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Run short identical MU warmups from NNDSVD & SPA, then pick lower unified dictionary objective."""
    dev = xt.device
    n_genes = xt.shape[1]
    denom_pairs = max(float(latent_dim * (latent_dim - 1)), 1.0)
    beta_mu = ortho_beta * float(n_genes) * x_mean_sq / denom_pairs
    alpha_mu = alpha_hk * float(n_genes) * x_mean_sq / denom_pairs

    x_res_np = np.maximum(x_tr - b_init_np[None, :], 0.0).astype(np.float32)
    sx_res_np = np.maximum(sx_np - b_init_np[None, :], 0.0).astype(np.float32)
    x_res_t = torch.as_tensor(x_res_np, dtype=torch.float32, device=dev)

    h_a = _anchor_h_nndsvd(x_res_np, x_res_t, latent_dim, seed=seed, dev=dev, anchor_steps=40, ortho_beta=0.08, n_iter=7)
    h_b = _spa_cone_init_v3(sx_res_np, x_res_t, latent_dim, dev=dev)

    best_obj = float("inf")
    best_h = h_a
    best_b = torch.as_tensor(b_init_np[None, :], dtype=torch.float32, device=dev)
    best_name = "NNDSVD"

    for sname, h_start in (("NNDSVD", h_a), ("SPA", h_b)):
        h_c = (h_start / torch.linalg.norm(h_start, dim=1, keepdim=True).clamp_min(1e-8)).clone()
        b_c = torch.as_tensor(b_init_np[None, :], dtype=torch.float32, device=dev)
        c_c = ((xt - b_c).clamp_min(0.0) @ h_c.T).clamp_min(EPS_PARAM)
        _scale_match_init_fast((xt - b_c).clamp_min(0.0) @ h_c.T, h_c @ h_c.T, c_c, c_c)

        for _ in range(warmup_rounds):
            hh = h_c @ h_c.T
            xh = xt @ h_c.T
            bh = b_c @ h_c.T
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
            best_b = b_c.clone()
            best_name = sname

    return best_h, best_b, best_name


# =============================================================================
# 3. Minimal Golden Solver (Min-AltMU-Gold)
# =============================================================================
def fit_minimal_gold(
    x_train: np.ndarray,
    latent_dim: int = 10,
    bundle: dict | None = None,
    graph_mode: str = "zero_pca_2pass",
    lambda_man: float = 0.85,
    ortho_beta: float = 0.25,
    alpha_hk: float = 0.0,
    lambda_b: float = 1.0,
    phi_mode: str = "med_hinge",
    kkt_steps: int = 4,
    gamma_prox: float = 0.25,
    steps: int = 280,
    hb_stop_frac: float = 0.65,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Minimal Golden single-objective scManifold-NMF (pure 3-hyperparameter default, zero magic constants)."""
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
        if graph_mode == "zero_pca_2pass":
            bundle = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=seed)
        elif graph_mode == "zero_pca_1pass":
            bundle = build_zero_pca_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=seed)
        else:
            bundle = build_pca50_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=seed)

    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    x_mean_sq = max(float((xt * xt).mean().item()), 1e-8)
    x_col_mean = xt.mean(dim=0, keepdim=True)
    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)
    off_mask = 1.0 - eye_k

    r_disp = bundle["r_disp"]
    r_disp_sq = (r_disp ** 2).astype(np.float32)
    r_disp_t = torch.as_tensor(r_disp[None, :], dtype=torch.float32, device=dev)
    r_disp_sq_t = r_disp_t * r_disp_t
    if alpha_hk > 0.0:
        if phi_mode == "med_hinge":
            phi_hk_t = torch.clamp(1.0 - r_disp_t, min=0.0, max=1.0)
        else:
            phi_hk_t = 1.0 / (1.0 + r_disp_sq_t)
    else:
        phi_hk_t = torch.zeros_like(r_disp_sq_t)

    q10_sx = np.quantile(bundle["sx_np"], 0.10, axis=0).astype(np.float32)
    b_init_np = np.maximum(q10_sx / (1.0 + lambda_b * r_disp_sq), EPS_PARAM).astype(np.float32)

    h_init, b_init, picked_seed = _warmup_and_select_seed(
        x_tr, xt, bundle["sx_np"], b_init_np, latent_dim,
        x_col_mean, r_disp_sq_t, phi_hk_t, off_mask,
        x_mean_sq, ortho_beta, alpha_hk, lambda_b,
        warmup_rounds=35, seed=seed,
    )

    with torch.no_grad():
        w_init = h_init.T.clamp_min(1e-4).contiguous()
        x_target = (xt - b_init).clamp_min(0.0)
        _scale_match_init_fast(x_target @ h_init.T, h_init @ h_init.T, xt @ w_init, w_init)

    enc = MinimalGraphKKTEncoder(
        w_init=w_init,
        h_init=h_init,
        b_init=b_init,
        kkt_steps=kkt_steps,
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

        # Unbiased reconstruction on anc + rand_b (uniform random cell subsets)
        c_rec = torch.cat([c_all[:n_anc], c_all[n_anc + n_pos : n_mix]], dim=0)
        x_rec = torch.cat([xt[anc], xt[rand_b]], dim=0)
        loss_rec = ((c_rec @ enc.H_raw + enc.b_hk - x_rec) ** 2).mean() / x_mean_sq

        w_p = torch.gather(nbr_w_t[anc], 1, cols)
        w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
        spread_u = torch.sum(torch.var(u_rand, dim=0)).clamp_min(1e-4)
        loss_lap = (w_p * ((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2)).sum(dim=1).mean() / spread_u
        if len(iu_r_t) > 10:
            d_u_lm = torch.sqrt(((u_lm[iu_r_t] - u_lm[iu_c_t]) ** 2).sum(dim=1) + 1e-6)
            loss_geo = _pearson_loss(d_u_lm, gd_fin_t)
        else:
            loss_geo = torch.zeros((), device=dev)

        # Local 15-NN + top-k_hard X_tilde non-neighbor Pearson distance alignment (zero PCA, pure GPU)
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

        loss_man = (loss_lap + loss_geo + loss_loc) / 3.0
        loss = loss_rec + lambda_man * loss_man

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), max_norm=5.0)
        opt.step()
        sched.step()
        enc.project_nonnegative_()

        if step_idx < hb_stop_step:
            with torch.no_grad():
                c_full = _chunked_enc_forward(enc, xt)
                h_norms = _mu_update_hb_once(
                    xt, c_full, enc.H_raw, enc.b_hk, x_col_mean,
                    r_disp_sq_t, phi_hk_t, off_mask, beta_mu, alpha_mu, lambda_b,
                )
                enc.W_enc.mul_(h_norms.T).clamp_min_(EPS_PARAM)

    enc.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    with torch.no_grad():
        c_tr_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
        h_raw = enc.H_raw.cpu().numpy().astype(np.float32)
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
        "picked_seed": picked_seed,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


# =============================================================================
# 4. Invariants, Validation Sweep & 4-Benchmark Probe
# =============================================================================
def verify_gold_invariants() -> dict:
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.05, 2.5, size=(48, 24)).astype(np.float32)
    stats = {}
    for tag, ahk in (("3P", 0.0), ("MedGate", 0.08)):
        res = fit_minimal_gold(x_np[:36], latent_dim=5, alpha_hk=ahk, steps=16, seed=7, device="cpu")
        enc = res["encoder"]
        for nm, p in enc.named_parameters():
            assert float(p.min().item()) >= min(EPS_H, EPS_PARAM) - 1e-12, f"Negative {nm}"
        for nm, buf in enc.named_buffers():
            if nm != "eye_k":
                assert float(buf.min().item()) >= 0.0, f"Negative buf {nm}"
        enc.zero_grad(set_to_none=True)
        ((enc(torch.as_tensor(x_np[:12], dtype=torch.float32)) ** 2).sum()).backward()
        assert enc.W_enc.grad is not None and float(enc.W_enc.grad.abs().sum().item()) > 0.0
        with torch.no_grad():
            enc.eval()
            xt = torch.as_tensor(x_np[36:], dtype=torch.float32)
            oos_diff = float((enc(xt)[0:1] - enc(xt[0:1])).abs().max().item())
            assert oos_diff < 1e-6, f"OOS single-cell invariance violated: {oos_diff}"
        csr_res = infer_minimal_csr_cpu(res, sparse.csr_matrix(x_np[36:]), n_repeats=1)
        dense_res = infer_minimal_oos(res, x_np[36:], device="cpu")
        csr_diff = float(np.max(np.abs(csr_res["c_bar"] - dense_res["c_bar"])))
        assert csr_diff < 1e-5, f"CSR mismatch: {csr_diff}"
        stats[tag] = {"oos_diff": oos_diff, "csr_diff": csr_diff, "picked_seed": res["picked_seed"]}
    return {"status": "ok", **stats}


def _knn_r2(c_tr: np.ndarray, y_tr: np.ndarray, c_te: np.ndarray, y_te: np.ndarray) -> float:
    pred = KNeighborsRegressor(n_neighbors=15).fit(c_tr, y_tr).predict(c_te)
    return round(float(1.0 - np.mean((y_te - pred) ** 2) / max(np.var(y_te), 1e-10)), 4)


def _eval_gold_split(
    fit_res: dict,
    inf_res: dict,
    ref_te: np.ndarray,
    t_tr: np.ndarray | None,
    t_te: np.ndarray | None,
    y_tr: np.ndarray | None,
    y_te: np.ndarray | None,
    gene_names: np.ndarray | None = None,
    libs: dict | None = None,
    seed: int = 42,
) -> dict:
    c_tr_repr = _prepare_manifold_repr(fit_res["c_bar"], False)
    c_te_repr = _prepare_manifold_repr(inf_res["c_bar"], False)
    g_te = evaluate_manifold_geometry(c_te_repr, ref_te, t_ref=t_te, labels_ref=y_te, seed=seed)
    oos = evaluate_oos_manifold_transfer(c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te)
    out = {**g_te, **oos, "train_s": fit_res["elapsed_seconds"], "infer_s": inf_res["infer_seconds"], "val_or_test_mse": inf_res["test_mse"]}
    if gene_names is not None:
        out.update(h_intrinsic_summary(fit_res["h_bar"], gene_names))
        out.update(strict_hk_audit(fit_res["h_bar"], gene_names, b_hk=fit_res.get("b_hk")))
    if libs is not None and gene_names is not None:
        out.update(run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05))
    return out


def run_gold_validation_tune() -> tuple[float, float]:
    print("\n=== [GOLD-v2 STEP 1] Pure 3-Param Validation Tuning (paul15 + pancreas + sim_realspan_hk) ===", flush=True)
    p15 = load_real_dataset("paul15")
    tr15, va15 = p15["split"] == "train", p15["split"] == "validation"
    _, z_va15 = _reference_pca_coords(p15["x_log1p"][tr15], p15["x_log1p"][va15], n_pcs=30, seed=42)
    libs15 = load_pathway_libraries(p15["gene_names"])
    b15 = build_zero_pca_2pass_graph_bundle(p15["x_log1p"][tr15], k_nbr=15, n_lm=256, seed=42)

    pan = load_real_dataset("pancreas")
    trp, vap = pan["split"] == "train", pan["split"] == "validation"
    _, z_vap = _reference_pca_coords(pan["x_log1p"][trp], pan["x_log1p"][vap], n_pcs=30, seed=42)
    libsp = load_pathway_libraries(pan["gene_names"])
    bp = build_zero_pca_2pass_graph_bundle(pan["x_log1p"][trp], k_nbr=15, n_lm=256, seed=42)

    sim = generate_manifold_sim("sim_realspan_hk", seed=100)
    bs = build_zero_pca_2pass_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=100)

    configs = [
        (0.85, 0.12),
        (0.85, 0.25),
        (0.85, 0.40),
        (1.35, 0.12),
        (1.35, 0.25),
        (1.35, 0.40),
    ]
    rows = []
    for lman, ob in configs:
        for dnm, ds, x_tr, x_va, k, bnd, ref_va, gnames, libs, sd in (
            ("paul15", p15, p15["x_log1p"][tr15], p15["x_log1p"][va15], 12, b15, z_va15, p15["gene_names"], libs15, 42),
            ("pancreas", pan, pan["x_log1p"][trp], pan["x_log1p"][vap], 10, bp, z_vap, pan["gene_names"], libsp, 42),
        ):
            tr_m, va_m = ds["split"] == "train", ds["split"] == "validation"
            fit = fit_minimal_gold(x_tr, latent_dim=k, bundle=bnd, lambda_man=lman, ortho_beta=ob, alpha_hk=0.0, lambda_b=1.0, seed=sd, device=DEV)
            inf = infer_minimal_oos(fit, x_va, device=DEV)
            ev = _eval_gold_split(fit, inf, ref_va, ds["dpt_pseudotime"][tr_m], ds["dpt_pseudotime"][va_m], ds["y_all"][tr_m], ds["y_all"][va_m], gene_names=gnames, libs=libs, seed=sd)
            ev.update({"dataset": dnm, "lambda_man": lman, "ortho_beta": ob, "alpha_hk": 0.0, "cos_mean": float("nan"), "collapsed": 0.0, "picked_seed": fit["picked_seed"]})
            rows.append(ev)

        fit_s = fit_minimal_gold(sim["x_tr"], latent_dim=10, bundle=bs, lambda_man=lman, ortho_beta=ob, alpha_hk=0.0, lambda_b=1.0, seed=100, device=DEV)
        inf_s = infer_minimal_oos(fit_s, sim["x_va"], device=DEV)
        ev_s = _eval_gold_split(fit_s, inf_s, sim["geom_va"], sim["t_tr"], sim["t_va"], sim["y_tr"], sim["y_va"], seed=100)
        syn = align_and_score_synthetic(inf_s["c_bar"], fit_s["h_raw"], sim["c_star_va"], sim["h_star"])
        ev_s.update({"dataset": "sim_realspan_hk", "lambda_man": lman, "ortho_beta": ob, "alpha_hk": 0.0, "cos_mean": syn["cos_mean"], "collapsed": syn["collapsed"], "picked_seed": fit_s["picked_seed"]})
        rows.append(ev_s)

    df = pd.DataFrame(rows)
    df["score_row"] = (
        1.25 * df["knn_pres"].fillna(0.0)
        + 0.90 * df["geodesic_r"].fillna(0.0)
        + 0.70 * df["c_dpt_rho"].fillna(0.0)
        + 0.35 * (df["ora_uniq"].fillna(0.0) / 300.0)
        + 0.60 * df["cos_mean"].fillna(0.0)
        - 1.00 * df["collapsed"].fillna(0.0)
        - 0.35 * df["offdiag_cos"].fillna(0.0)
        - 0.40 * df["hk_contam"].fillna(0.0)
        - 0.05 * df["hk_contam_ge2"].fillna(0.0)
    )
    df.to_csv(PROBE_DIR / "gold_v2_val_tune.csv", index=False, encoding="utf-8-sig")
    agg = df.groupby(["lambda_man", "ortho_beta"], as_index=False)[
        ["knn_pres", "geodesic_r", "c_dpt_rho", "ora_uniq", "offdiag_cos", "hk_contam", "hk_contam_ge2", "cos_mean", "collapsed", "score_row"]
    ].mean()
    print(agg.sort_values("score_row", ascending=False).round(4).to_string(index=False))
    best = agg.sort_values("score_row", ascending=False).iloc[0]
    return float(best["lambda_man"]), float(best["ortho_beta"])


def _build_9baseline_rank_table(merged: pd.DataFrame, hk_df: pd.DataFrame, target_model: str = "Gold-v2-3P") -> pd.DataFrame:
    """Rank target_model strictly against the 9 published/classical baselines across the 4 benchmarks."""
    baselines_9 = ["cNMF", "GNMF", "NNDSVD-Ortho", "LinearSCVI", "NMF-CD", "DiffusionMap", "scPNMF", "NN-AE-Ortho", "PCA"]
    compare_models = [target_model] + baselines_9

    # (metric, higher_is_better, source)
    metric_specs = [
        ("geodesic_r", True, "merged"),
        ("knn_pres", True, "merged"),
        ("trust", True, "merged"),
        ("c_dpt_rho", True, "merged"),
        ("oos_t_rho", True, "merged"),
        ("oos_knn_acc", True, "merged"),
        ("cycle_g2m_r2", True, "merged"),
        ("ora_uniq", True, "merged"),
        ("offdiag_cos", False, "merged"),
        ("hk_contam", False, "merged"),
        ("j50", True, "merged"),
        ("cos_mean", True, "merged"),
        ("cos_min", True, "merged"),
        ("collapsed", False, "merged"),
        ("infer_s", False, "merged"),
        ("train_s", False, "merged"),
        ("hk_contam_ge2", False, "hk"),
        ("hk_h_mass_frac", False, "hk"),
    ]
    rows = []
    for ds in ("paul15", "pancreas", "bonemarrow", "sim_realspan_hk"):
        sub_m = merged[(merged["dataset"] == ds) & (merged["model"].isin(compare_models))].copy()
        sub_h = hk_df[(hk_df["dataset"] == ds) & (hk_df["model"].isin(compare_models))].copy()
        for col, higher, src in metric_specs:
            src_df = sub_m if src == "merged" else sub_h
            if col not in src_df.columns:
                continue
            valid = src_df[["model", col]].dropna()
            if target_model not in valid["model"].values or len(valid) < 4:
                continue
            ranks = valid[col].rank(ascending=not higher, method="min")
            t_mask = valid["model"] == target_model
            val = float(valid.loc[t_mask, col].iloc[0])
            rk = int(ranks.loc[t_mask].iloc[0])
            n_ties_at_1 = int((ranks == 1).sum())
            b_only = valid[valid["model"] != target_model]
            best_b_row = b_only.sort_values(col, ascending=not higher).iloc[0]
            rows.append({
                "dataset": ds,
                "metric": col,
                "direction": "high" if higher else "low",
                "n_methods": int(len(valid)),
                f"{target_model}": round(val, 4),
                "rank_min": rk,
                "is_top1_incl_tie": int(rk == 1),
                "is_strict_solo_1": int(rk == 1 and n_ties_at_1 == 1),
                "is_top2": int(rk <= 2),
                "is_top3": int(rk <= 3),
                "best_baseline": str(best_b_row["model"]),
                "best_baseline_val": round(float(best_b_row[col]), 4),
            })
    return pd.DataFrame(rows)


def run_gold_benchmarks(lambda_man: float, ortho_beta: float) -> None:
    print(f"\n=== [GOLD-v2 STEP 2] Running 4 Arms (lambda_man={lambda_man}, ortho_beta={ortho_beta}, lambda_b=1.0) ===", flush=True)
    arms = [
        ("Gold-v2-3P", "zero_pca_2pass", 0.0),
        ("Gold-v2-MedGate", "zero_pca_2pass", 0.08),
        ("Gold-v2-1Pass", "zero_pca_1pass", 0.0),
        ("Gold-v2-PCA50", "pca50", 0.0),
    ]
    rows, stab_rows, hk_rows, seed_log = [], [], [], []

    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12)):
        ds = load_real_dataset(rnm, load_counts=False)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        _, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        s_sc = ds["labels_df"]["S_score"].values.astype(np.float32) if rnm == "pancreas" else None
        g2_sc = ds["labels_df"]["G2M_score"].values.astype(np.float32) if rnm == "pancreas" else None

        h_bank: dict[str, list[np.ndarray]] = {a[0]: [] for a in arms}
        for sd in (42, 43, 44):
            b2 = build_zero_pca_2pass_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd)
            b1 = build_zero_pca_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd)
            bp50 = build_pca50_graph_bundle(x_tr, k_nbr=15, n_lm=256, seed=sd)
            bmap = {"zero_pca_2pass": b2, "zero_pca_1pass": b1, "pca50": bp50}

            for mname, gmode, ahk in arms:
                fit = fit_minimal_gold(
                    x_tr, latent_dim=k, bundle=bmap[gmode], graph_mode=gmode,
                    lambda_man=lambda_man, ortho_beta=ortho_beta, alpha_hk=ahk, lambda_b=1.0,
                    phi_mode="med_hinge", seed=sd, device=DEV,
                )
                inf = infer_minimal_oos(fit, x_te, device=DEV)
                ev = _eval_gold_split(fit, inf, z_te, ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te], ds["y_all"][tr], ds["y_all"][te], gene_names=ds["gene_names"], libs=libs, seed=sd)
                if rnm == "pancreas":
                    c_tr_r = _prepare_manifold_repr(fit["c_bar"], False)
                    c_te_r = _prepare_manifold_repr(inf["c_bar"], False)
                    ev["cycle_s_r2"] = _knn_r2(c_tr_r, s_sc[tr], c_te_r, s_sc[te])
                    ev["cycle_g2m_r2"] = _knn_r2(c_tr_r, g2_sc[tr], c_te_r, g2_sc[te])
                ev["dataset"], ev["model"], ev["seed"] = rnm, mname, sd
                rows.append(ev)
                h_bank[mname].append(fit["h_bar"])
                seed_log.append({"dataset": rnm, "model": mname, "seed": sd, "picked_seed": fit["picked_seed"]})
                if sd == 42:
                    hk_rows.append({"dataset": rnm, "model": mname, **strict_hk_audit(fit["h_bar"], ds["gene_names"], fit.get("b_hk")), "offdiag_cos": ev["offdiag_cos"], "ora_uniq": ev["ora_uniq"]})
            print(f"  [{rnm} | seed={sd}] gold-v2 arms done.", flush=True)

        for mname in h_bank:
            stab_rows.append({"dataset": rnm, "model": mname, **stability_j50(h_bank[mname])})

        del ds, x_tr, x_te
        torch.cuda.empty_cache()
        gc.collect()

    for sd in (100, 101, 102, 103, 104):
        sim = generate_manifold_sim("sim_realspan_hk", seed=sd)
        b2 = build_zero_pca_2pass_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=sd)
        b1 = build_zero_pca_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=sd)
        bp50 = build_pca50_graph_bundle(sim["x_tr"], k_nbr=15, n_lm=256, seed=sd)
        bmap = {"zero_pca_2pass": b2, "zero_pca_1pass": b1, "pca50": bp50}

        for mname, gmode, ahk in arms:
            fit = fit_minimal_gold(
                sim["x_tr"], latent_dim=sim["k_true"], bundle=bmap[gmode], graph_mode=gmode,
                lambda_man=lambda_man, ortho_beta=ortho_beta, alpha_hk=ahk, lambda_b=1.0,
                phi_mode="med_hinge", seed=sd, device=DEV,
            )
            inf = infer_minimal_oos(fit, sim["x_te"], device=DEV)
            ev = _eval_gold_split(fit, inf, sim["geom_te"], sim["t_tr"], sim["t_te"], sim["y_tr"], sim["y_te"], seed=sd)
            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], sim["c_star_te"], sim["h_star"])
            ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_h", "e_c_oos", "collapsed", "dead_factors")})
            ev["dataset"], ev["model"], ev["seed"] = "sim_realspan_hk", mname, sd
            rows.append(ev)
            seed_log.append({"dataset": "sim_realspan_hk", "model": mname, "seed": sd, "picked_seed": fit["picked_seed"]})
        print(f"  [sim_realspan_hk | seed={sd}] gold-v2 arms done.", flush=True)

    df_by_seed = pd.DataFrame(rows)
    df_by_seed.to_csv(PROBE_DIR / "gold_v2_by_seed.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(seed_log).to_csv(PROBE_DIR / "gold_v2_seed_choices.csv", index=False, encoding="utf-8-sig")

    num_cols = [c for c in df_by_seed.columns if c not in ("dataset", "model", "seed")]
    summ_gold = df_by_seed.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ_gold = summ_gold.merge(pd.DataFrame(stab_rows), on=["dataset", "model"], how="left")

    v3_traj = pd.read_csv(V3_DIR / "real_trajectories_summary.csv")
    v3_sim = pd.read_csv(V3_DIR / "sim_manifolds_summary.csv")
    v3_sim = v3_sim[v3_sim["dataset"] == "sim_realspan_hk"]
    v3_ref = pd.concat([v3_traj, v3_sim], ignore_index=True, sort=False)
    v3_ref["model"] = v3_ref["model"].replace({"Graph-KKT-MU": "Graph-KKT-MU (v3)"})

    merged = pd.concat([summ_gold, v3_ref], ignore_index=True, sort=False)
    merged.to_csv(PROBE_DIR / "gold_v2_summary.csv", index=False, encoding="utf-8-sig")

    old_hk = pd.read_csv(PROBE_DIR / "probe_hk_audit.csv")
    old_hk_ref = old_hk[old_hk["model"].isin(["Graph-KKT-MU (v3)", "GNMF", "scPNMF", "NMF-CD", "cNMF"])]
    hk_df = pd.concat([pd.DataFrame(hk_rows), old_hk_ref], ignore_index=True, sort=False)
    hk_df.to_csv(PROBE_DIR / "gold_v2_hk_audit.csv", index=False, encoding="utf-8-sig")

    rank_df = _build_9baseline_rank_table(merged, hk_df, target_model="Gold-v2-3P")
    rank_df.to_csv(PROBE_DIR / "gold_v2_vs_baselines_rank.csv", index=False, encoding="utf-8-sig")

    print("\n=== [GOLD-v2 SUMMARY: REAL TRAJECTORIES] ===")
    rt = merged[merged["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    cols_r = ["dataset", "model", "knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "oos_knn_acc", "cycle_g2m_r2", "ora_uniq", "offdiag_cos", "hk_contam", "hk_contam_ge2", "hk_h_mass_frac", "j50", "train_s"]
    print(rt[[c for c in cols_r if c in rt.columns]].round(4).to_string(index=False))

    print("\n=== [GOLD-v2 SUMMARY: SIM_REALSPAN_HK (5 SEEDS)] ===")
    st = merged[merged["dataset"] == "sim_realspan_hk"]
    cols_s = ["model", "knn_pres", "geodesic_r", "c_dpt_rho", "oos_t_rho", "cos_mean", "cos_min", "collapsed", "train_s"]
    print(st[[c for c in cols_s if c in st.columns]].round(4).to_string(index=False))

    print("\n=== [GOLD-v2-3P vs 9 BASELINES RANK TABLE] ===")
    print(rank_df.to_string(index=False))
    print(
        f"\nTotal metrics compared={len(rank_df)} | Top1(incl tie)={int(rank_df['is_top1_incl_tie'].sum())} | "
        f"Strict Solo #1={int(rank_df['is_strict_solo_1'].sum())} | Top2={int(rank_df['is_top2'].sum())} | Top3={int(rank_df['is_top3'].sum())}",
        flush=True,
    )

    print("\n=== [GOLD-v2 SEED CHOICES] ===")
    print(pd.DataFrame(seed_log).groupby(["dataset", "model", "picked_seed"]).size().to_string())


def main() -> None:
    inv = verify_gold_invariants()
    print(f"[GOLD-v2 INVARIANTS] {inv}", flush=True)
    lman, ob = run_gold_validation_tune()
    run_gold_benchmarks(lman, ob)
    print("\nGOLD-v2 PROBE COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
