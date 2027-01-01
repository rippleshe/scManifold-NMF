"""scManifold-NMF v2.0: Mini-Batch Spherical vMF-KL Proximal-KKT NMF with Dispersion-Weighted Basal Separation.

Four core components on unit-RMS scaled expression X >= 0 (no pre-built global kNN graph):
  1. Decomposition:        X ~ C H + 1 b^T,  C >= 0, H >= 0, b >= 0
  2. Prox-KKT Encoder:     C^(0) = max(X W, eps),
                           C^(t) = C^(t-1) * (X H^T + gamma C^(0)) / (C^(t-1)(H H^T + gamma I) + 1 b^T H^T), t=1..T
  3. Mini-Batch vMF-KL:    L_geo = KL( softmax(tau * X_hat X_hat^T) || softmax(tau * U U^T) ),  u_i = c_i / ||c_i||_2
  4. Soft-Ortho H & b*:    H <- H * (C^T X / N + (beta G / K) H) / (C^T C H / N + (beta G / K)(H H^T) H + c_bar^T b^T)
                           b_g^* = max(x_bar_g - (c_bar H)_g, 0) / (1 + r_g^2),  r_g = CV_g / median_j(CV_j)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from torch import nn

from .init import EPS_H, EPS_PARAM, as_nonneg_dense_f32, nndsvd_a_init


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
    """Normalize each row of H to unit L1 norm and absorb row scale into columns of C."""
    row_sums = np.sum(np.abs(h_mat), axis=1)
    dead = int(np.sum(row_sums <= 1e-12))
    safe = np.where(row_sums > 1e-12, row_sums, 1.0)
    h_bar = (h_mat / safe[:, None]).astype(np.float32)
    c_bar = (c_mat * safe[None, :]).astype(np.float32)
    return c_bar, h_bar, dead


def compute_relative_cv(x_tr: np.ndarray) -> np.ndarray:
    """Compute dimensionless relative dispersion r_g = CV(X_{:,g}) / median_j CV(X_{:,j})."""
    x_mean = x_tr.mean(axis=0).astype(np.float64)
    x_std = x_tr.std(axis=0).astype(np.float64)
    cv = x_std / np.maximum(x_mean, 1e-6)
    med = max(float(np.median(cv)), 1e-4)
    return (cv / med).astype(np.float32)


def spherical_vmf_kl(ub: torch.Tensor, xub: torch.Tensor, tau: float, diag_mask: torch.Tensor) -> torch.Tensor:
    """Mini-batch spherical von Mises-Fisher KL divergence (dense batch similarity, no global kNN)."""
    gx = xub @ xub.T
    gu = ub @ ub.T
    lx = (-tau * (1.0 - gx).clamp_min(0.0)).masked_fill(diag_mask, -1e9)
    lu = (-tau * (1.0 - gu).clamp_min(0.0)).masked_fill(diag_mask, -1e9)
    p = F.softmax(lx, dim=1).detach()
    log_p = F.log_softmax(lx, dim=1).detach()
    log_q = F.log_softmax(lu, dim=1)
    return (p * (log_p - log_q)).sum(dim=1).mean()


class ProxKKTEncoder(nn.Module):
    """Inductive unrolled proximal-KKT non-negative encoder.

    Forward map for any cell expression matrix X >= 0:
      C^(0) = max(X W_enc, eps)
      C^(t) = C^(t-1) * (X H^T + gamma * C^(0)) / (C^(t-1)(H H^T + gamma I) + 1 b^T H^T), t = 1..T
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
        hh_reg = h_eff @ h_eff.T + self.gamma_prox * self.eye_k
        bh = self.b_basal @ h_eff.T
        num_p = x @ h_eff.T + self.gamma_prox * c
        for _ in range(self.kkt_steps):
            c = (c * (num_p / (c @ hh_reg + bh).clamp_min(1e-8))).clamp_min(EPS_PARAM)
        return c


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
def _stiefel_hb_step(
    xt: torch.Tensor,
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    b_vec: torch.Tensor | None,
    x_col_mean: torch.Tensor,
    pen_b_t: torch.Tensor,
    beta_h: float,
    basal_mode: str = "closed_form",
) -> None:
    """Soft-orthogonal H multiplicative step + auxiliary closed-form (or MU) ridge basal step.

    For fixed (C, H), the exact constrained minimizer of the auxiliary subproblem
      J_b(b) = (1 / 2N) ||C H + 1 b^T - X||_F^2 + (1 / 2) sum_g pen_b_g b_g^2,  b >= 0
    is b_g^*(C, H) = max(x_bar_g - (c_bar H)_g, 0) / (1 + pen_b_g).
    """
    n_f = float(xt.shape[0])
    ctc = (c_mat.T @ c_mat) / n_f
    ctx = (c_mat.T @ xt) / n_f
    c_mean = c_mat.mean(dim=0, keepdim=True)

    if beta_h > 0.0:
        hh = h_mat @ h_mat.T
        num_h = ctx + beta_h * h_mat
        den_h = ctc @ h_mat + beta_h * (hh @ h_mat)
    else:
        num_h = ctx
        den_h = ctc @ h_mat
    if b_vec is not None:
        den_h = den_h + c_mean.T @ b_vec
    h_mat.mul_(num_h / den_h.clamp_min(1e-12)).clamp_min_(EPS_H)

    if b_vec is not None:
        if basal_mode == "closed_form":
            b_star = ((x_col_mean - (c_mean @ h_mat)) / (1.0 + pen_b_t)).clamp_min(0.0)
            b_vec.copy_(b_star)
        elif basal_mode == "mu":
            den_b = c_mean @ h_mat + (1.0 + pen_b_t) * b_vec
            b_vec.mul_(x_col_mean / den_b.clamp_min(1e-12)).clamp_min_(EPS_PARAM)
        else:
            raise ValueError(f"Unknown basal_mode: {basal_mode!r}. Expected 'closed_form' or 'mu'.")


def fit_scmanifold_nmf(
    x_train: np.ndarray | sparse.spmatrix,
    latent_dim: int = 10,
    lambda_geo: float = 0.15,
    ortho_beta: float = 0.05,
    tau_vmf: float = 20.0,
    kkt_steps: int = 4,
    gamma_prox: float = 0.25,
    use_bias: bool = True,
    basal_mode: str = "closed_form",
    basal_weight_mode: str = "relative_cv",
    lambda_b: float = 1.0,
    steps: int = 250,
    batch_size: int = 1024,
    lr: float = 2e-3,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Fit scManifold-NMF v2.0 (mini-batch spherical vMF-KL, Prox-KKT encoder, soft-ortho H, auxiliary b*)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    x_raw = as_nonneg_dense_f32(x_train)
    n_cells, n_genes = x_raw.shape
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    # 1. Unit-RMS dimensionless internal scaling
    rms = max(float(np.sqrt(np.mean(x_raw * x_raw, dtype=np.float64))), 1e-6)
    x_tr = (x_raw / rms).astype(np.float32)

    # 2. Parameter-free relative dispersion r_g = CV_g / median_j(CV_j)
    x_mean_np = x_tr.mean(axis=0).astype(np.float32)
    r_disp = compute_relative_cv(x_tr)
    if basal_weight_mode == "relative_cv":
        pen_b_np = (float(lambda_b) * (r_disp * r_disp)).astype(np.float32)
    elif basal_weight_mode == "uniform":
        pen_b_np = np.full(n_genes, float(lambda_b), dtype=np.float32)
    elif basal_weight_mode == "free":
        pen_b_np = np.zeros(n_genes, dtype=np.float32)
    else:
        raise ValueError(f"Unknown basal_weight_mode: {basal_weight_mode!r}.")

    if use_bias:
        b_init_np = (x_mean_np / (1.0 + pen_b_np)).astype(np.float32)
        if basal_mode == "mu":
            b_init_np = np.maximum(b_init_np, EPS_PARAM).astype(np.float32)
        x_res_init = np.maximum(x_tr - b_init_np[None, :], 0.0)
    else:
        b_init_np = np.zeros(n_genes, dtype=np.float32)
        x_res_init = x_tr

    # 3. Single textbook Boutsidis NNDSVDa initialization (W_0 = H_0^T, zero warmup)
    h_init = nndsvd_a_init(x_res_init, latent_dim, seed=seed, dev=dev)
    w_init = h_init.T.clone().clamp_min(EPS_PARAM)
    b_init = torch.as_tensor(b_init_np[None, :], dtype=torch.float32, device=dev)

    enc = ProxKKTEncoder(
        w_init=w_init,
        h_init=h_init,
        b_init=b_init,
        kkt_steps=int(kkt_steps),
        gamma_prox=float(gamma_prox),
    ).to(dev)

    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    x_col_mean = torch.as_tensor(x_mean_np[None, :], dtype=torch.float32, device=dev)
    pen_b_t = torch.as_tensor(pen_b_np[None, :], dtype=torch.float32, device=dev)

    xc = xt - x_col_mean
    xu = xc / torch.linalg.norm(xc, dim=1, keepdim=True).clamp_min(1e-8)
    del xc

    bsz = min(int(batch_size), n_cells)
    diag_mask = torch.eye(bsz, device=dev, dtype=torch.bool)
    beta_h = float(ortho_beta) * float(n_genes) / float(latent_dim)
    opt = torch.optim.Adam([enc.W_enc], lr=float(lr))

    # 4. Single unified alternating loop (zero warmup, zero freeze, zero schedule)
    for _ in range(int(steps)):
        enc.train()
        if bsz < n_cells:
            idx = torch.randperm(n_cells, device=dev)[:bsz]
            xb, xub = xt[idx], xu[idx]
        else:
            xb, xub = xt, xu

        cb = enc(xb)
        b_dec = enc.b_basal if use_bias else 0.0
        loss_rec = ((cb @ enc.H_raw + b_dec - xb) ** 2).mean()
        if lambda_geo > 0.0 and bsz >= 2:
            ub = cb / torch.linalg.norm(cb, dim=1, keepdim=True).clamp_min(1e-8)
            loss_geo = spherical_vmf_kl(ub, xub, tau=float(tau_vmf), diag_mask=diag_mask)
            loss = loss_rec + float(lambda_geo) * loss_geo
        else:
            loss = loss_rec

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        del cb, loss_rec, loss, xb, xub

        with torch.no_grad():
            enc.project_nonnegative_()
            c_full = _chunked_enc_forward(enc, xt)
            _stiefel_hb_step(
                xt=xt,
                c_mat=c_full,
                h_mat=enc.H_raw,
                b_vec=enc.b_basal if use_bias else None,
                x_col_mean=x_col_mean,
                pen_b_t=pen_b_t,
                beta_h=beta_h,
                basal_mode=basal_mode,
            )
            del c_full

    enc.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 3)

    # Exact 1-homogeneous restoration to original expression scale rms
    with torch.no_grad():
        c_tr_raw = (_chunked_enc_forward(enc, xt).cpu().numpy().astype(np.float32) * rms).astype(np.float32)
        if use_bias:
            enc.b_basal.mul_(rms)
        h_raw = enc.H_raw.cpu().numpy().astype(np.float32)
        b_np = enc.b_basal.cpu().numpy().reshape(-1).astype(np.float32) if use_bias else None

    del xt, xu, x_col_mean, pen_b_t, diag_mask, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    return {
        "encoder": enc,
        "h_raw": h_raw,
        "h_bar": h_bar,
        "b_basal": b_np,
        "c_bar": c_bar,
        "c_tr_raw": c_tr_raw,
        "r_disp": r_disp,
        "rms_scale": rms,
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


@torch.no_grad()
def infer_oos(fit_res: dict, x_test: np.ndarray | sparse.spmatrix, device: str | torch.device | None = None) -> dict:
    """Out-of-sample inductive forward projection on GPU or CPU."""
    enc: ProxKKTEncoder = fit_res["encoder"]
    dev = torch.device(device) if device is not None else fit_res["device"]
    if dev != enc.W_enc.device and not (dev.type == "cuda" and dev.index is None and enc.W_enc.is_cuda):
        from copy import deepcopy
        enc = deepcopy(enc).to(dev)
    enc.eval()
    x_te = as_nonneg_dense_f32(x_test)
    if x_te.shape[1] != enc.W_enc.shape[0]:
        raise ValueError("Query gene count must match the fitted dictionary.")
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
    del xt
    return {"c_bar": c_bar, "c_raw": c_raw, "elapsed_seconds": elapsed}


def infer_sparse_csr_cpu(fit_res: dict, x_csr: sparse.csr_matrix, n_repeats: int = 1) -> dict:
    """Single-pass sparse CSR CPU inductive projection."""
    enc: ProxKKTEncoder = fit_res["encoder"]
    if x_csr.shape[1] != enc.W_enc.shape[0]:
        raise ValueError("Query gene count must match the fitted dictionary.")
    if not np.isfinite(x_csr.data).all() or np.any(x_csr.data < -1e-6):
        raise ValueError("Sparse expression must be finite and non-negative.")
    if np.any(x_csr.data < 0):
        x_csr = x_csr.maximum(0)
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
    """Scikit-learn style interface for scManifold-NMF v2.0."""

    def __init__(
        self,
        n_components: int = 10,
        lambda_geo: float = 0.15,
        ortho_beta: float = 0.05,
        tau_vmf: float = 20.0,
        kkt_steps: int = 4,
        gamma_prox: float = 0.25,
        use_bias: bool = True,
        basal_mode: str = "closed_form",
        basal_weight_mode: str = "relative_cv",
        steps: int = 250,
        batch_size: int = 1024,
        lr: float = 2e-3,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.n_components = n_components
        self.lambda_geo = lambda_geo
        self.ortho_beta = ortho_beta
        self.tau_vmf = tau_vmf
        self.kkt_steps = kkt_steps
        self.gamma_prox = gamma_prox
        self.use_bias = use_bias
        self.basal_mode = basal_mode
        self.basal_weight_mode = basal_weight_mode
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = device
        self._fit_res: dict | None = None
        self.feature_names_in_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray | sparse.spmatrix) -> "ScManifoldNMF":
        self._fit_res = fit_scmanifold_nmf(
            x_train,
            latent_dim=self.n_components,
            lambda_geo=self.lambda_geo,
            ortho_beta=self.ortho_beta,
            tau_vmf=self.tau_vmf,
            kkt_steps=self.kkt_steps,
            gamma_prox=self.gamma_prox,
            use_bias=self.use_bias,
            basal_mode=self.basal_mode,
            basal_weight_mode=self.basal_weight_mode,
            steps=self.steps,
            batch_size=self.batch_size,
            lr=self.lr,
            seed=self.seed,
            device=self.device,
        )
        return self

    def transform(self, x_new: np.ndarray | sparse.spmatrix) -> np.ndarray:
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

    def fit_adata(
        self,
        adata,
        layer: str | None = None,
        key_added: str = "scmanifold_nmf",
        copy: bool = False,
    ):
        """Fit on an AnnData object (copy/view-safe) and populate standard scverse slots."""
        from .anndata_io import fit_anndata

        fitted, adata_out = fit_anndata(
            adata,
            n_components=self.n_components,
            layer=layer,
            key_added=key_added,
            lambda_geo=self.lambda_geo,
            ortho_beta=self.ortho_beta,
            tau_vmf=self.tau_vmf,
            kkt_steps=self.kkt_steps,
            gamma_prox=self.gamma_prox,
            use_bias=self.use_bias,
            basal_mode=self.basal_mode,
            basal_weight_mode=self.basal_weight_mode,
            steps=self.steps,
            batch_size=self.batch_size,
            lr=self.lr,
            seed=self.seed,
            device=self.device,
            copy=copy,
        )
        self._fit_res = fitted._fit_res
        self.feature_names_in_ = fitted.feature_names_in_
        return adata_out

    def transform_adata(
        self,
        adata_query,
        layer: str | None = None,
        key_added: str = "scmanifold_nmf",
        allow_missing_genes: bool = False,
        copy: bool = False,
    ):
        """Project an unseen query AnnData with strict var_names gene alignment."""
        from .anndata_io import transform_anndata

        return transform_anndata(
            self,
            adata_query,
            layer=layer,
            key_added=key_added,
            allow_missing_genes=allow_missing_genes,
            copy=copy,
        )
