"""Manifold factorization by a nonnegative cell-to-program map and its conditional means."""

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F

from .init import as_nonneg_dense_f32, nndsvd_a_init


def spherical_vmf_kl(
    ub: torch.Tensor, xub: torch.Tensor, tau: float, diag_mask: torch.Tensor
) -> torch.Tensor:
    """Mini-batch spherical von Mises-Fisher KL divergence (dense batch similarity, no global kNN)."""
    gx = xub @ xub.T
    gu = ub @ ub.T
    lx = (-tau * (1.0 - gx).clamp_min(0.0)).masked_fill(diag_mask, -1e9)
    lu = (-tau * (1.0 - gu).clamp_min(0.0)).masked_fill(diag_mask, -1e9)
    p = F.softmax(lx, dim=1).detach()
    log_p = F.log_softmax(lx, dim=1).detach()
    log_q = F.log_softmax(lu, dim=1)
    return (p * (log_p - log_q)).sum(dim=1).mean()


def program_means(c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Conditional gene means for a nonnegative cell-by-program membership matrix."""
    return F.normalize(c.T, p=1, dim=1) @ x


class ManifoldNMF:
    """Learn one positive projection. Derive its program profiles from training cells."""

    def __init__(
        self,
        n_components=10,
        *,
        lambda_geo=0.15,
        steps=250,
        batch_size=1024,
        seed=42,
        device=None,
    ):
        self.n_components = n_components
        self.lambda_geo = lambda_geo
        self.steps = steps
        self.batch_size = batch_size
        self.seed = seed
        self.device = device

    def fit(self, x):
        """Estimate the projection on training cells and finalize the full-training dictionary."""
        x = as_nonneg_dense_f32(x)
        dev = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        rng = torch.Generator(device=dev).manual_seed(self.seed)
        w = torch.nn.Parameter(
            nndsvd_a_init(x, self.n_components, seed=self.seed, dev=dev).T.contiguous()
        )
        opt = torch.optim.Adam([w], lr=0.002)
        train = torch.as_tensor(x, device=dev)
        centered = train - train.mean(0)
        direction = F.normalize(centered)
        scale = centered.square().mean().clamp_min(1e-12)
        size = min(self.batch_size, len(x))
        diagonal = torch.eye(size, dtype=torch.bool, device=dev)
        for _ in range(self.steps):
            idx = torch.randperm(len(x), generator=rng, device=dev)[:size]
            batch = train[idx]
            c = F.normalize(batch @ w, p=1, dim=1)
            h = program_means(c, batch)
            loss = (c @ h - batch).square().mean() / scale
            if self.lambda_geo and size > 1:
                geo = spherical_vmf_kl(F.normalize(c), direction[idx], 20.0, diagonal)
                loss = loss + self.lambda_geo * geo
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                w.clamp_(min=0)
        with torch.no_grad():
            self.projection_ = w.cpu().numpy()
            c = F.normalize(train @ w, p=1, dim=1)
            self.components_ = program_means(c, train).cpu().numpy()
        return self

    def transform(self, x):
        """Encode query cells with one matrix product and row normalization."""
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
        c = x @ self.projection_
        return c / c.sum(axis=1, keepdims=True).clip(min=1e-12)

    def inverse_transform(self, c):
        """Decode activity mixtures with fixed training-cell expression profiles."""
        return c @ self.components_
