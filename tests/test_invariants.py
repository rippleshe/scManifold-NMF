"""Automated mathematical and engineering invariant tests for scManifold-NMF (v5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmanifold_nmf import (
    EPS_PARAM,
    ScManifoldNMF,
    build_manifold_graph,
    fit_scmanifold_nmf,
    infer_oos,
    infer_sparse_csr_cpu,
)


def test_nonnegativity_basal_cap_and_grad() -> None:
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.05, 2.5, size=(64, 32)).astype(np.float32)
    bundle = build_manifold_graph(x_np[:48], k_nbr=8, two_pass=True, compute_geodesics=False, seed=7, device="cpu")
    res = fit_scmanifold_nmf(
        x_np[:48],
        latent_dim=5,
        bundle=bundle,
        lambda_b=1.0,
        use_geo_loss=False,
        enforce_basal_cap=False,
        steps=20,
        seed=7,
        device="cpu",
    )
    enc = res["encoder"]
    assert float(enc.W_enc.min().item()) >= EPS_PARAM - 1e-12
    assert float(enc.H_raw.min().item()) >= 0.0
    assert float(enc.b_basal.min().item()) >= 0.0
    # Exact algebraic ridge envelope invariant: b_g <= x_mean_g / (1 + lambda_b * r_g^2)
    b_np = res["b_basal"].ravel()
    ridge_env = np.maximum(x_np[:48].mean(axis=0) / (1.0 + 1.0 * (bundle.r_disp ** 2)), EPS_PARAM)
    assert np.all(b_np <= ridge_env + 1e-5), "Ridge basal envelope violated"

    # Autograd flow through unrolled KKT steps
    enc.zero_grad(set_to_none=True)
    out = enc(torch.as_tensor(x_np[:16], dtype=torch.float32))
    (out ** 2).sum().backward()
    assert enc.W_enc.grad is not None and float(enc.W_enc.grad.abs().sum().item()) > 0.0


def test_oos_invariance_and_csr_parity() -> None:
    rng = np.random.default_rng(11)
    x_np = rng.uniform(0.0, 3.0, size=(72, 28)).astype(np.float32)
    x_np[x_np < 0.8] = 0.0  # sparse realistic pattern
    res = fit_scmanifold_nmf(x_np[:52], latent_dim=6, steps=18, seed=11, device="cpu")
    enc = res["encoder"]
    enc.eval()

    with torch.no_grad():
        xt_te = torch.as_tensor(x_np[52:], dtype=torch.float32)
        batch_first = enc(xt_te)[0:1]
        single_first = enc(xt_te[0:1])
        oos_diff = float((batch_first - single_first).abs().max().item())
        assert oos_diff < 1e-6, f"Single-cell OOS invariance violated: {oos_diff}"

    dense_res = infer_oos(res, x_np[52:], device="cpu")
    csr_res = infer_sparse_csr_cpu(res, sparse.csr_matrix(x_np[52:]), n_repeats=2)
    csr_diff = float(np.max(np.abs(dense_res["c_bar"] - csr_res["c_bar"])))
    assert csr_diff < 1e-5, f"Dense vs CSR CPU parity mismatch: {csr_diff}"


def test_sklearn_api() -> None:
    rng = np.random.default_rng(3)
    x_np = rng.uniform(0.1, 2.0, size=(60, 24)).astype(np.float32)
    model = ScManifoldNMF(n_components=4, steps=12, seed=3, device="cpu").fit(x_np[:45])
    c_dense = model.transform(x_np[45:])
    c_csr = model.transform(sparse.csr_matrix(x_np[45:]))
    assert c_dense.shape == (15, 4)
    assert model.components_.shape == (4, 24)
    assert np.allclose(model.components_.sum(axis=1), 1.0, atol=1e-5)
    assert float(np.max(np.abs(c_dense - c_csr))) < 1e-5


if __name__ == "__main__":
    test_nonnegativity_basal_cap_and_grad()
    test_oos_invariance_and_csr_parity()
    test_sklearn_api()
    print("ALL INVARIANT TESTS PASSED!")
