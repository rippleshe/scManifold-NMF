"""Single tied nonnegative dictionary for foreground expression."""

import numpy as np
import torch
from torch.nn.functional import normalize

from scmanifold_nmf.init import as_nonneg_dense_f32, nndsvd_a_init
from scmanifold_nmf.manifold import spherical_vmf_kl


class ProjectiveNMF:
    """Project foreground onto unit-length programs and decode with the same programs."""

    def __init__(
        self,
        n_components: int = 10,
        lambda_geo: float = 0.15,
        steps: int = 250,
        batch_size: int = 1024,
        seed: int = 42,
        device: str | None = None,
        learn_basal: bool = True,
    ):
        self.n_components = n_components
        self.lambda_geo = lambda_geo
        self.steps = steps
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.learn_basal = learn_basal

    def fit(self, x):
        """Learn a nonnegative background and a shared program matrix on training cells."""
        x = as_nonneg_dense_f32(x)
        dev = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        rng = torch.Generator(device=dev).manual_seed(self.seed)
        center = x.mean(axis=0)
        residual = x - center
        initial = nndsvd_a_init(
            np.maximum(residual, 0), self.n_components, seed=self.seed, dev=dev
        )
        weights = torch.nn.Parameter(initial)
        basal = torch.nn.Parameter(
            torch.as_tensor(center, device=dev), requires_grad=self.learn_basal
        )
        opt = torch.optim.Adam([weights, basal], lr=0.002)
        z = torch.as_tensor(residual, device=dev)
        scale = z.square().mean().clamp_min(1e-12)
        x_t = torch.as_tensor(x, device=dev)
        size = min(self.batch_size, len(x))
        mask = torch.eye(size, dtype=torch.bool, device=dev)
        for _ in range(self.steps):
            idx = torch.randperm(len(x), generator=rng, device=dev)[:size]
            batch = x_t[idx] - basal
            h = normalize(weights, dim=1)
            c = (batch @ h.T).relu()
            loss = (c @ h - batch).square().mean() / scale
            if self.lambda_geo and size > 1:
                geo = spherical_vmf_kl(
                    normalize(c, dim=1), normalize(z[idx], dim=1), 20.0, mask
                )
                loss = loss + self.lambda_geo * geo
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                weights.clamp_(min=0)
                basal.clamp_(min=0)
        self.basal_offset_ = basal.detach().cpu().numpy()
        self.components_ = normalize(weights.detach(), dim=1).cpu().numpy()
        return self

    def transform(self, x):
        """Encode each unseen cell independently using the fitted background."""
        x = as_nonneg_dense_f32(x)
        if x.shape[1] != self.components_.shape[1]:
            raise ValueError("Query gene count must match the fitted dictionary.")
        return np.maximum((x - self.basal_offset_) @ self.components_.T, 0)

    def inverse_transform(self, c):
        """Approximate gene expression from nonnegative program activities."""
        return c @ self.components_ + self.basal_offset_
