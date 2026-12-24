"""Automated mathematical and engineering invariant tests for scManifold-NMF."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmanifold_nmf import (
    EPS_H,
    EPS_PARAM,
    ScManifoldNMF,
    build_manifold_graph,
    fit_scmanifold_nmf,
    infer_oos,
    infer_sparse_csr_cpu,
)


def test_symmetric_graph_and_neighbor_alignment() -> None:
    rng = np.random.default_rng(19)
    x_np = rng.uniform(0.0, 2.0, size=(64, 30)).astype(np.float32)
    bundle = build_manifold_graph(x_np, k_nbr=8, two_pass=True, device="cpu")
    s_dense = bundle.s_hat.toarray()
    assert np.allclose(s_dense, s_dense.T, atol=1e-6), "S_hat is not symmetric"
    assert np.allclose(np.diag(s_dense), 0.0, atol=1e-7), "S_hat diagonal is non-zero"
    assert np.allclose(bundle.nbr_w.sum(axis=1), 1.0, atol=1e-5), "nbr_w rows do not sum to 1"
    for i in range(x_np.shape[0]):
        edge_vals = s_dense[i, bundle.nbr_i[i]]
        assert np.all(edge_vals > 0.0), f"Row {i} sampled a non-edge from asymmetric kNN"


def test_fixed_c_mu_monotone_descent_and_basal_envelope() -> None:
    """Verify exact monotone non-increasing MU objective for (H, b) at fixed C."""
    rng = np.random.default_rng(23)
    n, g, k = 60, 32, 5
    xt = torch.as_tensor(rng.uniform(0.1, 2.5, size=(n, g)), dtype=torch.float64)
    c_mat = torch.as_tensor(rng.uniform(0.2, 1.5, size=(n, k)), dtype=torch.float64)
    h_mat = torch.as_tensor(rng.uniform(0.1, 1.0, size=(k, g)), dtype=torch.float64)
    r_disp = torch.as_tensor(rng.uniform(0.3, 2.0, size=(1, g)), dtype=torch.float64)
    r_sq = r_disp * r_disp
    x_col_mean = xt.mean(dim=0, keepdim=True)
    c_mean = c_mat.mean(dim=0, keepdim=True)
    off_mask = 1.0 - torch.eye(k, dtype=torch.float64)
    beta_mu, lambda_b = 0.2, 1.0
    b_vec = x_col_mean / (1.0 + lambda_b * r_sq)
    ctc = (c_mat.T @ c_mat) / float(n)
    ctx = (c_mat.T @ xt) / float(n)

    def _obj(h: torch.Tensor, b: torch.Tensor) -> float:
        rec = 0.5 * ((c_mat @ h + b - xt) ** 2).sum() / float(n)
        hh = h @ h.T
        orth = 0.25 * beta_mu * ((hh * off_mask) ** 2).sum()
        reg_b = 0.5 * lambda_b * (r_sq * (b ** 2)).sum()
        return float((rec + orth + reg_b).item())

    prev = _obj(h_mat, b_vec)
    ridge_env = x_col_mean / (1.0 + lambda_b * r_sq)
    for _ in range(30):
        # 1. Exact H MU step (without row rescaling, holding C and b fixed)
        hh = h_mat @ h_mat.T
        den_h = ctc @ h_mat + beta_mu * ((hh * off_mask) @ h_mat) + c_mean.T @ b_vec
        h_mat = (h_mat * (ctx / den_h.clamp_min(1e-15))).clamp_min(EPS_H)
        cur = _obj(h_mat, b_vec)
        assert cur <= prev + 1e-10, f"H MU objective increased: {prev} -> {cur}"
        prev = cur

        # 2. Exact b MU step (holding C and H fixed)
        den_b = c_mean @ h_mat + (1.0 + lambda_b * r_sq) * b_vec
        b_vec = (b_vec * (x_col_mean / den_b.clamp_min(1e-15))).clamp_min(EPS_PARAM)
        assert bool((b_vec <= ridge_env + 1e-12).all().item()), "Algebraic ridge envelope violated"
        cur = _obj(h_mat, b_vec)
        assert cur <= prev + 1e-10, f"b MU objective increased: {prev} -> {cur}"
        prev = cur


def test_nonnegativity_basal_envelope_and_grad() -> None:
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.05, 2.5, size=(64, 32)).astype(np.float32)
    bundle = build_manifold_graph(x_np[:48], k_nbr=8, two_pass=True, device="cpu")
    res = fit_scmanifold_nmf(
        x_np[:48],
        latent_dim=5,
        bundle=bundle,
        lambda_b=1.0,
        steps=20,
        seed=7,
        device="cpu",
    )
    enc = res["encoder"]
    assert float(enc.W_enc.min().item()) >= EPS_PARAM - 1e-12
    assert float(enc.H_raw.min().item()) >= 0.0
    assert float(enc.b_basal.min().item()) >= 0.0
    assert res["b_basal"].shape == (32,), f"Unexpected b_basal shape: {res['b_basal'].shape}"

    ridge_env = np.maximum(x_np[:48].mean(axis=0) / (1.0 + 1.0 * (bundle.r_disp ** 2)), EPS_PARAM)
    assert np.all(res["b_basal"] <= ridge_env + 1e-5), "Ridge basal envelope violated"

    enc.zero_grad(set_to_none=True)
    out = enc(torch.as_tensor(x_np[:16], dtype=torch.float32))
    (out ** 2).sum().backward()
    assert enc.W_enc.grad is not None and float(enc.W_enc.grad.abs().sum().item()) > 0.0


def test_oos_invariance_csr_parity_and_determinism() -> None:
    rng = np.random.default_rng(11)
    x_np = rng.uniform(0.0, 3.0, size=(72, 28)).astype(np.float32)
    x_np[x_np < 0.8] = 0.0
    res1 = fit_scmanifold_nmf(x_np[:52], latent_dim=6, steps=18, seed=11, device="cpu")
    res2 = fit_scmanifold_nmf(sparse.csr_matrix(x_np[:52]), latent_dim=6, steps=18, seed=11, device="cpu")
    assert np.allclose(res1["h_bar"], res2["h_bar"], atol=1e-6), "Dense vs sparse fit / determinism mismatch"
    assert np.allclose(res1["b_basal"], res2["b_basal"], atol=1e-6), "Dense vs sparse basal mismatch"

    enc = res1["encoder"]
    enc.eval()
    with torch.no_grad():
        xt_te = torch.as_tensor(x_np[52:], dtype=torch.float32)
        oos_diff = float((enc(xt_te)[0:1] - enc(xt_te[0:1])).abs().max().item())
        assert oos_diff < 1e-6, f"Single-cell OOS invariance violated: {oos_diff}"

    dense_res = infer_oos(res1, x_np[52:], device="cpu")
    csr_res = infer_sparse_csr_cpu(res1, sparse.csr_matrix(x_np[52:]), n_repeats=2)
    assert float(np.max(np.abs(dense_res["c_bar"] - csr_res["c_bar"]))) < 1e-5


def test_sklearn_api_and_input_validation() -> None:
    rng = np.random.default_rng(3)
    x_np = rng.uniform(0.1, 2.0, size=(60, 24)).astype(np.float32)
    x_csr_tr = sparse.csr_matrix(x_np[:45])
    model = ScManifoldNMF(n_components=4, steps=12, seed=3, device="cpu").fit(x_csr_tr)
    c_dense = model.transform(x_np[45:])
    c_csr = model.transform(sparse.csr_matrix(x_np[45:]))
    assert c_dense.shape == (15, 4)
    assert model.components_.shape == (4, 24)
    assert model.basal_offset_.shape == (24,)
    assert np.allclose(model.components_.sum(axis=1), 1.0, atol=1e-5)
    assert float(np.max(np.abs(c_dense - c_csr))) < 1e-5

    # Reject negative input cleanly
    x_neg = x_np[:45].copy()
    x_neg[0, 0] = -0.5
    raised = False
    try:
        ScManifoldNMF(n_components=4, steps=5, seed=3, device="cpu").fit(x_neg)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError on negative input matrix"


if __name__ == "__main__":
    test_symmetric_graph_and_neighbor_alignment()
    test_fixed_c_mu_monotone_descent_and_basal_envelope()
    test_nonnegativity_basal_envelope_and_grad()
    test_oos_invariance_csr_parity_and_determinism()
    test_sklearn_api_and_input_validation()
    print("ALL INVARIANT TESTS PASSED!")
