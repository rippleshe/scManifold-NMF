"""Graph-free single-matrix manifold factorization via screened Poisson resolvent alignment."""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F

from .init import as_nonneg_dense_f32, nndsvd_init


def memberships(x: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    """Unit-sphere cell activities C_i^T = (x_i^T W) / ||x_i^T W||_2 on S_+^{K-1}."""
    return F.normalize(x @ projection, p=2, dim=1)


def program_means(c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Conditional barycenter profiles H_bary = Lambda_C^{-1} C^T X for nonnegative activities."""
    return F.normalize(c.T, p=1, dim=1) @ x


@torch.no_grad()
def deconvolve_programs(c: torch.Tensor, x: torch.Tensor, steps: int = 300) -> torch.Tensor:
    """Parameter-free Lee-Seung Euclidean multiplicative NNLS (ISRA) solving min_{H >= 0} ||X - C H||_F^2.

    Initialized at the Gram-normalized barycenter H^(0) = diag((C^T C) 1_K)^{-1} C^T X
    (which reduces identically to Lambda_C^{-1} C^T X whenever C 1_K = 1_n) and updated
    monotonically via H <- H * ((C^T X) / (C^T C H)) without regularization hyperparameters.
    """
    ctx = c.T @ x
    ctc = c.T @ c
    h = ctx / ctc.sum(dim=1, keepdim=True).clamp_min(1e-12)
    for _ in range(steps):
        h = h * (ctx / (ctc @ h).clamp_min(1e-12))
    return h


@torch.no_grad()
def resolvent_geodesic_matrix(
    u: torch.Tensor, n_components: int
) -> tuple[torch.Tensor, float]:
    """Graph-free bounded screened Poisson resolvent geodesic matrix D_tilde in [0, ln(b^2 + 1)].

    Given row-normalized centered training directions U_B in R^{b x g}:
      1. Row-minimum-shifted entropic softmax on cosine distance d_ij = 1 - u_i^T u_j
         matching target row Shannon entropy H_ent(p_i) = ln(max(ln(b), 2)).
      2. Symmetrized normalized affinity S = Lambda_A^{-1/2} A Lambda_A^{-1/2}, A = 0.5 * (P_dir + P_dir^T).
      3. Spectral screening rate alpha = max(1 - lambda_{K+1}(S), 1e-4) set directly by K.
      4. Symmetric positive-definite M-matrix resolvent G = ((alpha + 1)I - S)^{-1} in float32.
      5. Uniform-floor bounded geodesic distance with natural 1/b^2 floor:
            D_tilde(i,j) = ln(1 + 1/b^2) - ln(G_ij / sqrt(G_ii G_jj) + 1/b^2),
         which linearizes exponential Green's-kernel decay along connected curved sheets while
         saturating smoothly at ln(b^2 + 1) across disconnected missing-stage voids.
    """
    b = int(u.shape[0])
    eye_b = torch.eye(b, device=u.device, dtype=torch.bool)
    d_cos = (1.0 - (u @ u.T)).clamp_min(0.0)
    d_min = d_cos.masked_fill(eye_b, float("inf")).min(dim=1, keepdim=True).values
    d_shift = (d_cos - d_min).masked_fill(eye_b, float("inf"))

    target_h = math.log(max(math.log(max(b, 3)), 2.0))
    lo = torch.full((b, 1), 1e-3, device=u.device, dtype=torch.float32)
    med = (
        torch.median(d_shift.masked_fill(eye_b, 0.0), dim=1, keepdim=True)
        .values.clamp_min(1e-5)
    )
    hi = (60.0 / med).clamp_min(1e4)
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        logits = (-mid * d_shift).masked_fill(eye_b, -1e9)
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        ent = -(p * logp).sum(dim=1, keepdim=True)
        too_high = ent > target_h
        lo = torch.where(too_high, mid, lo)
        hi = torch.where(too_high, hi, mid)

    beta = 0.5 * (lo + hi)
    p_dir = F.softmax((-beta * d_shift).masked_fill(eye_b, -1e9), dim=1)
    a_mat = 0.5 * (p_dir + p_dir.T)
    inv_sqrt = a_mat.sum(dim=1, keepdim=True).clamp_min(1e-12).rsqrt()
    s_mat = a_mat * inv_sqrt * inv_sqrt.T

    evals = torch.linalg.eigvalsh(s_mat)
    k_eff = min(max(int(n_components), 1), max(b - 2, 1))
    lam_k = float(evals[b - 1 - k_eff].clamp(min=-0.99, max=0.9999).item())
    alpha = max(1.0 - lam_k, 1e-4)

    eye_f = torch.eye(b, device=u.device, dtype=torch.float32)
    m_mat = (alpha + 1.0) * eye_f - s_mat
    try:
        chol = torch.linalg.cholesky(m_mat)
        g_mat = torch.cholesky_inverse(chol)
    except RuntimeError:
        g_mat = torch.linalg.solve(m_mat, eye_f)
    g_mat = (0.5 * (g_mat + g_mat.T)).clamp_min(0.0)
    d_inv = g_mat.diagonal().clamp_min(1e-12).rsqrt()
    g_norm = (g_mat * d_inv.unsqueeze(1) * d_inv.unsqueeze(0)).clamp(0.0, 1.0)

    floor = 1.0 / float(b * b)
    dist = (math.log(1.0 + floor) - torch.log(g_norm + floor)).clamp_min(0.0)
    dist.fill_diagonal_(0.0)
    return dist, alpha


def sammon_geodesic_stress(
    c: torch.Tensor,
    d_hat: torch.Tensor,
    d_sum: torch.Tensor,
    off_mask: torch.Tensor,
) -> torch.Tensor:
    """Dimensionless square-root Sammon geodesic stress on unit-sphere chords D_C = ||C_i - C_j||_2.

    Matches mean-normalized chord distances d_hat_C = D_C / mean(D_C) to mean-normalized
    bounded resolvent geodesics d_hat = D_tilde / mean(D_tilde) with inverse-distance 1/d_hat
    weighting, preserving local neighborhoods and global manifold topology in one parameter-free
    term (no temperature, no KL divergence, and no loss weights).
    """
    dc = (2.0 * (1.0 - (c @ c.T)).clamp_min(0.0) + 1e-12).sqrt()[off_mask]
    dc_hat = dc / dc.mean().clamp_min(1e-6)
    stress_sq = ((dc_hat - d_hat).square() / d_hat).sum() / d_sum
    return (stress_sq + 1e-12).sqrt()


class ScResNMF:
    """Learn one nonnegative projection W >= 0 and derive multiplicative NNLS gene programs.

    Sole model hyperparameter: program rank n_components (K).
      - Unit-sphere single-pass encoder: C_i^T = (x_i^T W) / ||x_i^T W||_2 on S_+^{K-1}
      - Parameter-free multiplicative NNLS (ISRA) dictionary recovery:
            H* = argmin_{H >= 0} ||X - C H||_F^2, differentiated via the Envelope Theorem
      - Two dimensionless terms on the same batch B (no loss weights):
            L_B(W) = ||X_B - C_B H*_B||_F^2 / (b g s^2) + SqrtSammonStress(D_tilde(B), D_C(B))
    """

    def __init__(
        self,
        n_components: int = 10,
        *,
        align: bool = True,
        steps: int = 250,
        batch_size: int = 1024,
        seed: int = 42,
        device: str | None = None,
    ):
        if steps < 1 or batch_size < 1:
            raise ValueError("Use positive steps and batch size.")
        self.n_components = int(n_components)
        self.align = bool(align)
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.device = device

    def fit(self, x):
        """Estimate W >= 0 on training cells (initialized with unit-length columns) and finalize H*."""
        x = as_nonneg_dense_f32(x)
        if not np.any(x):
            raise ValueError("Training requires positive expression.")
        dev = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        rng = torch.Generator(device=dev).manual_seed(self.seed)
        w = torch.nn.Parameter(
            nndsvd_init(x, self.n_components, seed=self.seed, dev=dev).T.contiguous()
        )
        opt = torch.optim.Adam([w], lr=0.002)
        train = torch.as_tensor(x, device=dev)
        n = int(len(x))
        centered = train - train.mean(0)
        direction = F.normalize(centered)
        scale = centered.square().mean().clamp_min(1e-12)
        size = min(self.batch_size, n)
        n_parts = 1 if size >= n else math.ceil(n / size)

        use_align = self.align and size > 3
        part_idx: list[torch.Tensor] = []
        part_dhat: list[torch.Tensor] = []
        part_dsum: list[torch.Tensor] = []
        off = ~torch.eye(size, dtype=torch.bool, device=dev) if use_align else None
        alphas: list[float] = []

        with torch.no_grad():
            perm = torch.randperm(n, generator=rng, device=dev)
            for pi in range(n_parts):
                pos = torch.arange(pi * size, (pi + 1) * size, device=dev) % n
                idx = perm[pos]
                part_idx.append(idx)
                if use_align:
                    d_geo, alpha_i = resolvent_geodesic_matrix(
                        direction[idx], self.n_components
                    )
                    d_off = d_geo[off]
                    d_hat = (d_off / d_off.mean().clamp_min(1e-6)).clamp_min(1e-4)
                    part_dhat.append(d_hat)
                    part_dsum.append(d_hat.sum().clamp_min(1e-6))
                    alphas.append(alpha_i)
            alpha_mean = float(np.mean(alphas)) if alphas else 0.0

        for st in range(self.steps):
            pi = st % n_parts
            batch = train[part_idx[pi]]
            c = memberships(batch, w)
            h = deconvolve_programs(c.detach(), batch, steps=25)
            loss = (c @ h - batch).square().mean() / scale
            if use_align:
                loss = loss + sammon_geodesic_stress(
                    c, part_dhat[pi], part_dsum[pi], off
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                w.clamp_(min=0.0)

        with torch.no_grad():
            self.alpha_ = float(alpha_mean)
            self.projection_ = w.cpu().numpy()
            c = memberships(train, w)
            self.barycenters_ = program_means(c, train).cpu().numpy()
            self.components_ = deconvolve_programs(c, train, steps=300).cpu().numpy()
        return self

    def transform(self, x):
        """Encode query cells in a single pass with unit-sphere row normalization."""
        if sparse.issparse(x):
            x = x.tocsr().astype(np.float32, copy=False)
            if not np.isfinite(x.data).all() or np.any(x.data < -1e-6):
                raise ValueError("Expression must be finite and nonnegative.")
            if np.any(x.data < 0):
                x = x.maximum(0)
        else:
            x = as_nonneg_dense_f32(x)
        if x.shape[1] != self.projection_.shape[0]:
            raise ValueError("Query genes must match the fitted projection.")
        c = np.asarray(x @ self.projection_, dtype=np.float32)
        norms = np.linalg.norm(c, axis=1, keepdims=True)
        out = np.zeros_like(c, dtype=np.float32)
        np.divide(c, np.maximum(norms, 1e-12), out=out, where=norms > 1e-12)
        return out

    def inverse_transform(self, c):
        """Decode spherical activities with the fixed training-cell NNLS dictionary."""
        return np.asarray(c, dtype=np.float32) @ self.components_

    def fit_adata(
        self,
        adata,
        layer: str | None = None,
        key_added: str = "scresnmf",
        copy: bool = False,
    ):
        """Fit on an AnnData object (copy/view-safe) and populate standard scverse slots."""
        from .anndata_io import fit_anndata

        fitted, adata_out = fit_anndata(
            adata,
            n_components=self.n_components,
            layer=layer,
            key_added=key_added,
            copy=copy,
            align=self.align,
            steps=self.steps,
            batch_size=self.batch_size,
            seed=self.seed,
            device=self.device,
        )
        self.alpha_ = fitted.alpha_
        self.projection_ = fitted.projection_
        self.barycenters_ = fitted.barycenters_
        self.components_ = fitted.components_
        self.feature_names_in_ = fitted.feature_names_in_
        return adata_out

    def transform_adata(
        self,
        adata_query,
        layer: str | None = None,
        key_added: str = "scresnmf",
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
