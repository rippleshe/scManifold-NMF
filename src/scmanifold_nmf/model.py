"""First-principles ScManifoldNMF: Unrolled Proximal-KKT Encoder + Basal Offset + Pure 3-Param Objective."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from torch import nn

from .graph import GraphBundle, build_manifold_graph
from .init import EPS_H, EPS_PARAM, chunked_mm, nndsvd_init, scale_match_init, spa_cone_init


def _setup_gpu_dll() -> None:
    if os.name != "nt":
        return
    env = Path(sys.executable).resolve().parent
    for path in (env / "bin", env / "Lib/site-packages/nvidia/cuda_nvrtc/bin"):
        if path.exists():
            os.add_dll_directory(str(path))
            os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")


_setup_gpu_dll()


def l1_normalize_ch(c_mat: np.ndarray, h_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Normalize each row of H to unit L1 norm and absorb its scale into columns of C."""
    row_sums = np.sum(np.abs(h_mat), axis=1)
    dead = int(np.sum(row_sums <= 1e-12))
    safe = np.where(row_sums > 1e-12, row_sums, 1.0)
    h_bar = (h_mat / safe[:, None]).astype(np.float32)
    c_bar = (c_mat * safe[None, :]).astype(np.float32)
    return c_bar, h_bar, dead


def _pearson_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = a - a.mean()
    bc = b - b.mean()
    return 1.0 - (ac * bc).sum() / (torch.linalg.norm(ac) * torch.linalg.norm(bc)).clamp_min(1e-6)


class ProxKKTEncoder(nn.Module):
    """Inductive unrolled proximal-KKT non-negative encoder.

    Forward map for any cell expression matrix X >= 0:
      C^(0) = max(X W_enc, eps)
      C^(t) = C^(t-1) * (X H^T + gamma * C^(0)) / (C^(t-1)(H H^T + gamma I) + 1 b H^T), t=1..T
    """

    def __init__(
        self,
        w_init: torch.Tensor,
        h_init: torch.Tensor,
        b_init: torch.Tensor,
        kkt_steps: int = 4,
        gamma_prox: float = 0.25,
    ) -> None:
        super().__init__()
        self.k = int(h_init.shape[0])
        self.kkt_steps = int(kkt_steps)
        self.gamma_prox = float(gamma_prox)

        self.W_enc = nn.Parameter(w_init.detach().clone().clamp_min(EPS_PARAM))
        self.register_buffer("H_raw", h_init.detach().clone().clamp_min(EPS_H))
        self.register_buffer("b_basal", b_init.detach().clone().clamp_min(0.0))
        self.register_buffer("eye_k", torch.eye(self.k, device=w_init.device, dtype=w_init.dtype))

    @torch.no_grad()
    def project_nonnegative_(self) -> None:
        self.W_enc.clamp_min_(EPS_PARAM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = (x @ self.W_enc).clamp_min(EPS_PARAM)
        if self.kkt_steps <= 0:
            return c
        h_eff = self.H_raw
        xh = x @ h_eff.T
        hh_reg = h_eff @ h_eff.T + self.gamma_prox * self.eye_k
        bh = self.b_basal @ h_eff.T
        num_p = xh + self.gamma_prox * c
        for _ in range(self.kkt_steps):
            c = (c * (num_p / (c @ hh_reg + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        return c

    def cone_unit_repr(self, c_raw: torch.Tensor) -> torch.Tensor:
        h_l1 = torch.linalg.norm(self.H_raw, ord=1, dim=1).clamp_min(1e-8).view(1, self.k)
        c_sc = c_raw * h_l1
        return c_sc / torch.linalg.norm(c_sc, dim=1, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def _chunked_enc_forward(enc: ProxKKTEncoder, xt: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    n_rows = xt.shape[0]
    if n_rows <= chunk:
        return enc(xt)
    out = torch.empty((n_rows, enc.k), device=xt.device, dtype=xt.dtype)
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        out[s:e] = enc(xt[s:e])
    return out


@torch.no_grad()
def _mu_update_hb_once(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor | None,
    basal_cap_t: torch.Tensor | None,
    x_col_mean: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    off_mask: torch.Tensor,
    beta_mu: float,
    lambda_b: float,
    enforce_basal_cap: bool = True,
) -> torch.Tensor:
    """Monotone multiplicative update for (H, b) with optional constitutive basal floor bound."""
    n_f = float(xt.shape[0])
    ctc = (c_mat.T @ c_mat) / n_f
    ctx = (c_mat.T @ xt) / n_f
    c_mean = c_mat.mean(dim=0, keepdim=True)

    hh = h_mat @ h_mat.T
    den_h = ctc @ h_mat + beta_mu * ((hh * off_mask) @ h_mat)
    if b_vec is not None:
        den_h = den_h + c_mean.T @ b_vec
    h_mat.mul_(ctx / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)
    h_norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
    h_mat.div_(h_norms)

    if b_vec is not None:
        den_b = c_mean @ h_mat + (1.0 + lambda_b * r_disp_sq_t) * b_vec
        b_vec.mul_(x_col_mean / den_b.clamp_min(1e-12)).clamp_min_(EPS_PARAM)
        if enforce_basal_cap and basal_cap_t is not None:
            b_vec.copy_(torch.minimum(b_vec, basal_cap_t))
    return h_norms


@torch.no_grad()
def _unified_dict_objective(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor | None,
    r_disp_sq_t: torch.Tensor,
    off_mask: torch.Tensor,
    x_mean_sq: float,
    ortho_beta: float,
    lambda_b: float,
) -> float:
    """Normalized dictionary objective J(C, H, b) for deterministic seed selection."""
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
    loss_b = (
        0.5 * lambda_b * float((r_disp_sq_t * (b_vec ** 2)).mean().item()) / x_mean_sq
        if b_vec is not None
        else 0.0
    )
    return loss_rec + loss_ortho + loss_b


@torch.no_grad()
def _warmup_and_select_seed(
    x_tr: np.ndarray,
    xt: torch.Tensor,
    sx_np: np.ndarray,
    b_init_np: np.ndarray | None,
    basal_cap_t: torch.Tensor | None,
    latent_dim: int,
    x_col_mean: torch.Tensor,
    r_disp_sq_t: torch.Tensor,
    off_mask: torch.Tensor,
    x_mean_sq: float,
    ortho_beta: float,
    lambda_b: float,
    enforce_basal_cap: bool = True,
    seed_mode: str = "auto",
    warmup_rounds: int = 35,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Run short identical MU warmups from NNDSVD & SPA, picking lower dictionary objective."""
    dev = xt.device
    n_genes = xt.shape[1]
    denom_pairs = max(float(latent_dim * (latent_dim - 1)), 1.0)
    beta_mu = ortho_beta * float(n_genes) * x_mean_sq / denom_pairs

    if b_init_np is not None:
        x_res_np = np.maximum(x_tr - b_init_np[None, :], 0.0).astype(np.float32)
        sx_res_np = np.maximum(sx_np - b_init_np[None, :], 0.0).astype(np.float32)
        x_res_t = torch.as_tensor(x_res_np, dtype=torch.float32, device=dev)
        b_start = torch.as_tensor(b_init_np[None, :], dtype=torch.float32, device=dev)
    else:
        x_res_np, sx_res_np, x_res_t = x_tr, sx_np, xt
        b_start = torch.zeros((1, n_genes), dtype=torch.float32, device=dev)

    candidates: list[tuple[str, torch.Tensor]] = []
    if seed_mode != "spa":
        candidates.append(("NNDSVD", nndsvd_init(x_res_np, x_res_t, latent_dim, seed=seed, dev=dev)))
    if seed_mode != "nndsvd":
        candidates.append(("SPA", spa_cone_init(sx_res_np, x_res_t, latent_dim, dev=dev)))

    if b_init_np is not None:
        del x_res_np, sx_res_np, x_res_t

    best_obj = float("inf")
    best_h = candidates[0][1]
    best_b = b_start.clone()
    best_name = candidates[0][0]

    for sname, h_start in candidates:
        h_c = (h_start / torch.linalg.norm(h_start, dim=1, keepdim=True).clamp_min(1e-8)).clone()
        b_c = b_start.clone() if b_init_np is not None else None
        xh0 = chunked_mm(xt, h_c.T) - (b_c @ h_c.T if b_c is not None else 0.0)
        c_c = xh0.clamp_min(EPS_PARAM)
        scale_match_init(c_c, h_c @ h_c.T, c_c, c_c)

        for _ in range(warmup_rounds):
            hh = h_c @ h_c.T
            xh = chunked_mm(xt, h_c.T)
            bh = (b_c @ h_c.T) if b_c is not None else 0.0
            for _ in range(2):
                c_c = (c_c * (xh / (c_c @ hh + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
            h_norms = _mu_update_hb_once(
                xt, c_c, h_c, b_c, basal_cap_t, x_col_mean,
                r_disp_sq_t, off_mask, beta_mu, lambda_b,
                enforce_basal_cap=enforce_basal_cap,
            )
            c_c.mul_(h_norms.T)

        obj = _unified_dict_objective(
            xt, c_c, h_c, b_c, r_disp_sq_t, off_mask, x_mean_sq, ortho_beta, lambda_b,
        )
        if obj < best_obj:
            best_obj = obj
            best_h = h_c.clone()
            best_b = b_c.clone() if b_c is not None else torch.zeros((1, n_genes), dtype=torch.float32, device=dev)
            best_name = sname
        del c_c

    return best_h, best_b, best_name


def fit_scmanifold_nmf(
    x_train: np.ndarray,
    latent_dim: int = 10,
    bundle: GraphBundle | None = None,
    lambda_man: float = 1.0,
    ortho_beta: float = 0.25,
    lambda_b: float = 1.0,
    use_geo_loss: bool = False,
    use_loc_loss: bool = True,
    use_lap_loss: bool = True,
    use_bias: bool = True,
    enforce_basal_cap: bool = False,
    use_kkt: bool = True,
    kkt_steps: int = 4,
    gamma_prox: float = 0.25,
    k_nbr: int = 15,
    two_pass: bool = True,
    seed_mode: str = "auto",
    steps: int = 280,
    hb_stop_frac: float = 0.65,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Fit scManifold-NMF (v5): zero-PCA, 3-hyperparameter inductive proximal-KKT NMF."""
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
        bundle = build_manifold_graph(
            x_tr,
            k_nbr=k_nbr,
            two_pass=two_pass,
            compute_geodesics=use_geo_loss,
            seed=seed,
            device=str(dev),
        )

    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    x_mean_sq = max(float((xt * xt).mean(dtype=torch.float64).item()), 1e-8)
    x_col_mean = xt.mean(dim=0, keepdim=True)
    eye_k = torch.eye(latent_dim, device=dev, dtype=torch.float32)
    off_mask = 1.0 - eye_k

    r_disp_t = torch.as_tensor(bundle.r_disp[None, :], dtype=torch.float32, device=dev)
    r_disp_sq_t = r_disp_t * r_disp_t
    basal_cap_t = torch.as_tensor(bundle.basal_cap[None, :], dtype=torch.float32, device=dev).clamp_min(EPS_PARAM)

    b_init_np = None
    if use_bias:
        # Exact closed-form ridge minimizer of 0.5/N ||X - 1 b^T||_F^2 + 0.5 * lambda_b * sum_g r_g^2 b_g^2
        x_mean_np = x_tr.mean(axis=0).astype(np.float32)
        b_init_np = np.maximum(
            x_mean_np / (1.0 + lambda_b * (bundle.r_disp ** 2)), EPS_PARAM,
        ).astype(np.float32)

    h_init, b_init, picked_seed = _warmup_and_select_seed(
        x_tr, xt, bundle.sx_np, b_init_np, basal_cap_t, latent_dim,
        x_col_mean, r_disp_sq_t, off_mask, x_mean_sq, ortho_beta, lambda_b,
        enforce_basal_cap=enforce_basal_cap, seed_mode=seed_mode, seed=seed,
    )

    with torch.no_grad():
        w_init = h_init.T.clamp_min(1e-4).contiguous()
        xh_init = chunked_mm(xt, h_init.T) - (b_init @ h_init.T if use_bias else 0.0)
        scale_match_init(xh_init.clamp_min(0.0), h_init @ h_init.T, chunked_mm(xt, w_init), w_init)

    enc = ProxKKTEncoder(
        w_init=w_init,
        h_init=h_init,
        b_init=b_init if use_bias else torch.zeros((1, n_genes), dtype=torch.float32, device=dev),
        kkt_steps=(kkt_steps if use_kkt else 0),
        gamma_prox=gamma_prox,
    ).to(dev)

    nbr_i_t = torch.as_tensor(bundle.nbr_i, dtype=torch.long, device=dev)
    nbr_w_t = torch.as_tensor(bundle.nbr_w, dtype=torch.float32, device=dev).clamp_min(1e-8)
    x_tilde_t = torch.as_tensor(bundle.x_tilde, dtype=torch.float32, device=dev)

    has_geo = use_geo_loss and bundle.lm_idx is not None and bundle.iu_r is not None and len(bundle.iu_r) > 10
    if has_geo:
        lm_idx_t = torch.as_tensor(bundle.lm_idx, dtype=torch.long, device=dev)
        iu_r_t = torch.as_tensor(bundle.iu_r, dtype=torch.long, device=dev)
        iu_c_t = torch.as_tensor(bundle.iu_c, dtype=torch.long, device=dev)
        gd_fin_t = torch.as_tensor(bundle.gd_fin, dtype=torch.float32, device=dev)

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
    hb_stop_step = int(round(hb_stop_frac * steps))
    active_man = float(int(use_lap_loss) + int(use_loc_loss) + int(has_geo))

    for step_idx in range(steps):
        enc.train()
        anc = torch.randint(0, n_cells, (n_anc,), device=dev)
        cols = torch.multinomial(nbr_w_t[anc], num_samples=k_pos, replacement=False)
        pos = torch.gather(nbr_i_t[anc], 1, cols).reshape(-1)
        rand_b = torch.randint(0, n_cells, (n_rand,), device=dev)

        idx_all = torch.cat([anc, pos, rand_b, lm_idx_t], dim=0) if has_geo else torch.cat([anc, pos, rand_b], dim=0)
        c_all = enc(xt[idx_all])
        u_all = enc.cone_unit_repr(c_all)

        u_anc = u_all[:n_anc]
        u_pos = u_all[n_anc : n_anc + n_pos].view(n_anc, k_pos, latent_dim)
        u_rand = u_all[n_anc + n_pos : n_mix]

        c_rec = torch.cat([c_all[:n_anc], c_all[n_anc + n_pos : n_mix]], dim=0)
        x_rec = torch.cat([xt[anc], xt[rand_b]], dim=0)
        b_dec = enc.b_basal if use_bias else 0.0
        loss_rec = ((c_rec @ enc.H_raw + b_dec - x_rec) ** 2).mean() / x_mean_sq

        loss_lap = torch.zeros((), device=dev)
        if use_lap_loss:
            w_p = torch.gather(nbr_w_t[anc], 1, cols)
            w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
            spread_u = torch.sum(torch.var(u_rand, dim=0)).clamp_min(1e-4)
            loss_lap = (w_p * ((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2)).sum(dim=1).mean() / spread_u

        loss_geo = torch.zeros((), device=dev)
        if has_geo:
            u_lm = u_all[n_mix:]
            d_u_lm = torch.sqrt(((u_lm[iu_r_t] - u_lm[iu_c_t]) ** 2).sum(dim=1) + 1e-6)
            loss_geo = _pearson_loss(d_u_lm, gd_fin_t)

        loss_loc = torch.zeros((), device=dev)
        if use_loc_loss:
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

        loss_man = (loss_lap + loss_loc + loss_geo) / max(active_man, 1.0)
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
                    xt, c_full, enc.H_raw, enc.b_basal if use_bias else None,
                    basal_cap_t, x_col_mean, r_disp_sq_t, off_mask,
                    beta_mu, lambda_b, enforce_basal_cap=enforce_basal_cap,
                )
                enc.W_enc.mul_(h_norms.T).clamp_min_(EPS_PARAM)

    enc.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    with torch.no_grad():
        c_tr_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
        h_raw = enc.H_raw.cpu().numpy().astype(np.float32)
        b_np = enc.b_basal.cpu().numpy().astype(np.float32) if use_bias else None

    del xt, x_tilde_t, nbr_i_t, nbr_w_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    return {
        "encoder": enc,
        "h_raw": h_raw,
        "h_bar": h_bar,
        "b_basal": b_np,
        "b_hk": b_np,  # backward-compatible alias
        "c_bar": c_bar,
        "c_tr_raw": c_tr_raw,
        "dead_factors": dead,
        "picked_seed": picked_seed,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


@torch.no_grad()
def infer_oos(fit_res: dict, x_test: np.ndarray, device: str | torch.device | None = None) -> dict:
    """Out-of-sample inductive forward projection on GPU or CPU."""
    enc: ProxKKTEncoder = fit_res["encoder"]
    dev = torch.device(device) if device is not None else fit_res["device"]
    enc.eval()
    x_te = np.asarray(x_test, dtype=np.float32)
    xt = torch.as_tensor(x_te, dtype=torch.float32, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    c_raw = _chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 6)
    row_sums = np.maximum(np.sum(np.abs(fit_res["h_raw"]), axis=1), 1e-12)
    c_bar = (c_raw * row_sums[None, :]).astype(np.float32)
    return {"c_bar": c_bar, "c_raw": c_raw, "elapsed_seconds": elapsed}


def infer_sparse_csr_cpu(fit_res: dict, x_csr: sparse.csr_matrix, n_repeats: int = 1) -> dict:
    """Single-thread sparse CSR CPU inductive projection."""
    enc: ProxKKTEncoder = fit_res["encoder"]
    w_np = enc.W_enc.detach().cpu().numpy().astype(np.float32)
    h_np = enc.H_raw.detach().cpu().numpy().astype(np.float32)
    b_np = enc.b_basal.detach().cpu().numpy().astype(np.float32)
    k = enc.k
    h_l1 = np.maximum(np.sum(np.abs(h_np), axis=1), 1e-12).astype(np.float32)
    wh = np.ascontiguousarray(np.hstack([w_np, h_np.T]).astype(np.float32))
    hh_reg = np.ascontiguousarray((h_np @ h_np.T + enc.gamma_prox * np.eye(k, dtype=np.float32)).astype(np.float32))
    bh = np.ascontiguousarray((b_np @ h_np.T).astype(np.float32))

    times: list[float] = []
    c_bar = None
    for _ in range(max(1, n_repeats)):
        t0 = time.perf_counter()
        proj = x_csr @ wh
        c = np.maximum(proj[:, :k], EPS_PARAM)
        if enc.kkt_steps > 0:
            num_p = proj[:, k:] + enc.gamma_prox * c
            for _ in range(enc.kkt_steps):
                den = np.maximum(c @ hh_reg + bh, 1e-8)
                c = np.maximum(c * (num_p / den), EPS_PARAM)
        c_bar = (c * h_l1[None, :]).astype(np.float32)
        times.append(time.perf_counter() - t0)

    return {
        "c_bar": c_bar,
        "median_s": float(np.median(times)),
        "iqr_s": float(np.percentile(times, 75) - np.percentile(times, 25)),
    }


class ScManifoldNMF:
    """Scikit-learn style interface for scManifold-NMF (v5)."""

    def __init__(
        self,
        n_components: int = 10,
        lambda_man: float = 1.0,
        ortho_beta: float = 0.25,
        lambda_b: float = 1.0,
        use_geo_loss: bool = False,
        enforce_basal_cap: bool = False,
        kkt_steps: int = 4,
        gamma_prox: float = 0.25,
        k_nbr: int = 15,
        steps: int = 280,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.n_components = n_components
        self.lambda_man = lambda_man
        self.ortho_beta = ortho_beta
        self.lambda_b = lambda_b
        self.use_geo_loss = use_geo_loss
        self.enforce_basal_cap = enforce_basal_cap
        self.kkt_steps = kkt_steps
        self.gamma_prox = gamma_prox
        self.k_nbr = k_nbr
        self.steps = steps
        self.seed = seed
        self.device = device
        self._fit_res: dict | None = None

    def fit(self, x_train: np.ndarray, bundle: GraphBundle | None = None) -> "ScManifoldNMF":
        self._fit_res = fit_scmanifold_nmf(
            x_train,
            latent_dim=self.n_components,
            bundle=bundle,
            lambda_man=self.lambda_man,
            ortho_beta=self.ortho_beta,
            lambda_b=self.lambda_b,
            use_geo_loss=self.use_geo_loss,
            enforce_basal_cap=self.enforce_basal_cap,
            kkt_steps=self.kkt_steps,
            gamma_prox=self.gamma_prox,
            k_nbr=self.k_nbr,
            steps=self.steps,
            seed=self.seed,
            device=self.device,
        )
        return self

    def transform(self, x_new: np.ndarray) -> np.ndarray:
        if self._fit_res is None:
            raise RuntimeError("Call fit() before transform().")
        if sparse.issparse(x_new):
            return infer_sparse_csr_cpu(self._fit_res, x_new.tocsr())["c_bar"]
        return infer_oos(self._fit_res, x_new)["c_bar"]

    @property
    def components_(self) -> np.ndarray:
        if self._fit_res is None:
            raise RuntimeError("Model is not fitted.")
        return self._fit_res["h_bar"]

    @property
    def basal_offset_(self) -> np.ndarray | None:
        if self._fit_res is None:
            raise RuntimeError("Model is not fitted.")
        return self._fit_res["b_basal"]
