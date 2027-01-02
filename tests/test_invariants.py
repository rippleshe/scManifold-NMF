"""Automated mathematical, engineering, and query-isolation invariant tests for scResNMF."""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scresnmf import (
    ScResNMF,
    deconvolve_programs,
    fit_anndata,
    get_program_markers,
    memberships,
    nndsvd_init,
    program_means,
    resolvent_geodesic_matrix,
    sammon_geodesic_stress,
    transform_anndata,
)


def test_unit_sphere_and_nnls_updates() -> None:
    """Verify unit-sphere codes, unit-column NNDSVD init, monotone ISRA updates, and KKT optimality."""
    rng = np.random.default_rng(23)
    x = rng.uniform(0.0, 3.0, size=(64, 35)).astype(np.float32)

    # Transposed NNDSVD projection W in R_+^{g x K} has unit-length columns
    w0 = nndsvd_init(x[:50], 4, seed=23, dev=torch.device("cpu")).T
    np.testing.assert_allclose(torch.linalg.norm(w0, dim=0).numpy(), 1.0, atol=1e-6)

    model = ScResNMF(4, steps=15, batch_size=16, seed=23, device="cpu").fit(x[:50])
    c = model.transform(x[:50])
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1.0, atol=1e-6)
    assert np.all(c >= 0.0)
    assert np.all(model.projection_ >= 0.0)
    assert np.all(model.components_ >= 0.0)
    assert np.all(model.barycenters_ >= 0.0)

    # Raw conditional barycenter identity H_bary = Lambda_C^{-1} C^T X
    expected_bary = (c.T @ x[:50]) / np.maximum(c.sum(axis=0, keepdims=True).T, 1e-12)
    np.testing.assert_allclose(model.barycenters_, expected_bary, rtol=1e-5)

    # Monotone decrease of ||X - C H||_F^2 across Lee-Seung Euclidean (ISRA) updates and KKT optimality
    c_t = torch.as_tensor(c, dtype=torch.float64)
    x_t = torch.as_tensor(x[:50], dtype=torch.float64)
    prev_loss = float("inf")
    for n_step in (0, 1, 5, 25, 100, 300):
        h_s = deconvolve_programs(c_t, x_t, steps=n_step)
        cur_loss = float((c_t @ h_s - x_t).square().mean().item())
        assert cur_loss <= prev_loss + 1e-12, f"Non-monotone ISRA step {n_step}: {cur_loss} > {prev_loss}"
        prev_loss = cur_loss

    # KKT conditions at converged H* = argmin_{H >= 0} ||X - C H||_F^2
    h_star = deconvolve_programs(c_t, x_t, steps=500)
    grad = c_t.T @ (c_t @ h_star - x_t)
    scale_g = float((c_t.T @ x_t).abs().mean().item())
    assert float((-grad).clamp_min(0.0).max().item()) / scale_g < 1e-2
    comp_slack = float((h_star * grad.abs()).mean().item()) / max(scale_g, 1e-12)
    assert comp_slack < 1e-2, f"KKT complementary slackness too large: {comp_slack}"


def test_conditional_barycenter_and_boundary_identities() -> None:
    """Verify simplex barycenter identity, PSD Markov operator, scale invariance, and zero-row handling."""
    x = torch.tensor([[1.0, 0.0, 1.0], [1.0, 2.0, 1.0], [4.0, 3.0, 1.0]], dtype=torch.float64)
    w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=x.dtype)
    c_l1 = torch.nn.functional.normalize(x @ w, p=1, dim=1)
    h_bary = program_means(c_l1, x)
    # On simplex C, deconvolve_programs(steps=0) reduces identically to H_bary = Lambda_C^{-1} C^T X
    torch.testing.assert_close(deconvolve_programs(c_l1, x, steps=0), h_bary)
    d = c_l1.sum(0)
    sm = (c_l1 / d) @ c_l1.T
    eigs = torch.linalg.eigvalsh(sm)
    assert eigs.min() >= -1e-12 and eigs.max() <= 1.0 + 1e-12
    torch.testing.assert_close(h_bary.T @ d, x.sum(0))

    # Positive scalar rescaling invariance of unit-sphere memberships & zero-cell boundary
    c_u = memberships(x, w)
    torch.testing.assert_close(memberships(x, 7.0 * w), c_u)
    torch.testing.assert_close(memberships(5.0 * x, w), c_u)
    torch.testing.assert_close(memberships(x * 0.0, w), torch.zeros_like(c_u))
    torch.testing.assert_close(
        program_means(torch.column_stack([c_u, c_u[:, 0] * 0.0]), x)[-1],
        torch.zeros_like(h_bary[0]),
    )


def test_strict_oos_isolation_and_csr_parity() -> None:
    """Verify single-cell query isolation, permutation/scale invariance, CSR parity, and input guards."""
    rng = np.random.default_rng(11)
    x_tr = rng.uniform(0.0, 3.0, size=(60, 28)).astype(np.float32)
    x_tr[x_tr < 0.7] = 0.0
    x_te = rng.uniform(0.0, 3.0, size=(20, 28)).astype(np.float32)
    x_te[x_te < 0.7] = 0.0

    m_dense = ScResNMF(5, steps=15, batch_size=32, seed=11, device="cpu").fit(x_tr)
    m_sparse = ScResNMF(5, steps=15, batch_size=32, seed=11, device="cpu").fit(sparse.csr_matrix(x_tr))
    np.testing.assert_allclose(m_dense.projection_, m_sparse.projection_, atol=1e-6)
    np.testing.assert_allclose(m_dense.components_, m_sparse.components_, atol=1e-6)

    # Single-cell isolation: querying cell 0 alone, with peers, or with extreme outliers is identical
    c_batch = m_dense.transform(x_te)
    c_single = m_dense.transform(x_te[:1])
    x_poison = np.vstack([x_te[:1], np.full((5, x_te.shape[1]), 1e4, dtype=np.float32)])
    c_poison = m_dense.transform(x_poison)[:1]
    np.testing.assert_allclose(c_single, c_batch[:1], atol=1e-6)
    np.testing.assert_allclose(c_poison, c_batch[:1], atol=1e-6)

    # Row-order permutation invariance & per-cell positive rescaling invariance
    perm = rng.permutation(len(x_te))
    np.testing.assert_allclose(m_dense.transform(x_te[perm]), c_batch[perm], atol=1e-6)
    scales = rng.uniform(0.2, 5.0, size=(len(x_te), 1)).astype(np.float32)
    np.testing.assert_allclose(m_dense.transform(x_te * scales), c_batch, atol=1e-6)

    # Sparse CSR single-pass parity (including all-zero query cell)
    x_te_z = np.vstack([x_te, np.zeros((1, x_te.shape[1]), dtype=np.float32)])
    c_z_dense = m_dense.transform(x_te_z)
    c_z_csr = m_dense.transform(sparse.csr_matrix(x_te_z))
    np.testing.assert_allclose(c_z_csr, c_z_dense, atol=1e-6)
    np.testing.assert_allclose(c_z_csr[-1], 0.0, atol=1e-12)

    # Input validation guards
    with np.testing.assert_raises(ValueError):
        ScResNMF(2, device="cpu").fit(np.zeros((10, 5), dtype=np.float32))
    x_neg = x_te.copy()
    x_neg[0, 0] = -0.5
    for bad in (x_neg, x_neg[:, :-1], np.full_like(x_te, np.nan)):
        for mat in (bad, sparse.csr_matrix(bad)):
            with np.testing.assert_raises(ValueError):
                m_dense.transform(mat)


def test_resolvent_geodesic_and_sammon_stress_invariants() -> None:
    """Verify bounded screened Poisson resolvent, disconnected-void bound, and square-root Sammon stress."""
    rng = np.random.default_rng(7)
    b = 24
    x_u = torch.as_tensor(rng.normal(size=(b, 16)), dtype=torch.float32)
    x_u = x_u / torch.linalg.norm(x_u, dim=1, keepdim=True)
    d_geo, alpha = resolvent_geodesic_matrix(x_u, n_components=4)
    upper_bound = float(np.log(b * b + 1.0)) + 1e-4
    assert d_geo.shape == (b, b)
    assert alpha > 0.0 and np.isfinite(alpha)
    assert torch.isfinite(d_geo).all()
    torch.testing.assert_close(d_geo, d_geo.T, atol=1e-5, rtol=1e-5)
    assert float(d_geo.min().item()) >= 0.0
    assert float(d_geo.max().item()) <= upper_bound
    assert float(d_geo.diagonal().abs().max().item()) == 0.0

    # Disconnected two-component manifold stays bounded by ln(b^2 + 1)
    comp_a = torch.zeros((12, 16), dtype=torch.float32)
    comp_a[:, :8] = torch.as_tensor(rng.uniform(0.5, 1.0, size=(12, 8)), dtype=torch.float32)
    comp_b = torch.zeros((12, 16), dtype=torch.float32)
    comp_b[:, 8:] = torch.as_tensor(rng.uniform(0.5, 1.0, size=(12, 8)), dtype=torch.float32)
    x_disc = torch.vstack([comp_a, comp_b])
    x_disc = x_disc / torch.linalg.norm(x_disc, dim=1, keepdim=True)
    d_disc, _ = resolvent_geodesic_matrix(x_disc, n_components=4)
    assert torch.isfinite(d_disc).all()
    assert float(d_disc.max().item()) <= upper_bound

    # Permutation equivariance of bounded D_tilde
    perm = torch.as_tensor(rng.permutation(b), dtype=torch.long)
    d_perm, alpha_p = resolvent_geodesic_matrix(x_u[perm], n_components=4)
    assert abs(alpha - alpha_p) < 1e-4
    torch.testing.assert_close(d_perm, d_geo[perm][:, perm], atol=1e-4, rtol=1e-4)

    # Square-root Sammon stress is finite, nonnegative, scale-invariant, and vanishes when D_C = c D_tilde
    off = ~torch.eye(b, dtype=torch.bool)
    d_off = d_geo[off]
    d_hat = (d_off / d_off.mean().clamp_min(1e-6)).clamp_min(1e-4)
    d_sum = d_hat.sum().clamp_min(1e-6)
    u_t = torch.as_tensor(rng.uniform(0.1, 1.0, size=(b, 6)), dtype=torch.float32)
    u_t = u_t / torch.linalg.norm(u_t, dim=1, keepdim=True)
    stress_val = float(sammon_geodesic_stress(u_t, d_hat, d_sum, off).item())
    assert np.isfinite(stress_val) and stress_val >= 0.0

    # Zero stress when chord distances are proportional to target distances
    dc_exact = (2.0 * (1.0 - (u_t @ u_t.T)).clamp_min(0.0) + 1e-12).sqrt()[off]
    dc_hat = (dc_exact / dc_exact.mean().clamp_min(1e-6)).clamp_min(1e-4)
    assert float(sammon_geodesic_stress(u_t, dc_hat, dc_hat.sum(), off).item()) < 1e-4

    x_small = rng.uniform(0.1, 2.0, size=(20, 12)).astype(np.float32)
    m_on = ScResNMF(3, steps=8, batch_size=16, seed=7, device="cpu").fit(x_small)
    m_off = ScResNMF(3, align=False, steps=8, batch_size=16, seed=7, device="cpu").fit(x_small)
    assert m_on.alpha_ > 0.0 and np.isfinite(m_on.alpha_)
    assert m_off.alpha_ == 0.0
    m_two = ScResNMF(2, steps=5, batch_size=8, seed=7, device="cpu").fit(x_small[:2])
    assert m_two.alpha_ == 0.0 and m_two.components_.shape == (2, 12)


def test_anndata_roundtrip_and_gene_alignment() -> None:
    """Verify AnnData copy safety, gene-order alignment, marker extraction, and raw-count warning."""
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(47)
    n_tr, n_te, n_g = 48, 16, 24
    x_tr = rng.uniform(0.0, 2.5, size=(n_tr, n_g)).astype(np.float32)
    x_tr[x_tr < 0.7] = 0.0
    x_te = rng.uniform(0.0, 2.5, size=(n_te, n_g)).astype(np.float32)
    x_te[x_te < 0.7] = 0.0
    genes = [f"G{i:03d}" for i in range(n_g)]

    adata_tr = ad.AnnData(
        X=sparse.csr_matrix(x_tr),
        obs=pd.DataFrame(index=[f"tr_{i}" for i in range(n_tr)]),
        var=pd.DataFrame(index=genes),
    )
    model, adata_fitted = fit_anndata(adata_tr, n_components=4, steps=12, seed=47, device="cpu", copy=True)
    assert "X_scresnmf" in adata_fitted.obsm
    assert "X_scresnmf_prop" in adata_fitted.obsm
    assert "scresnmf_H" in adata_fitted.varm
    assert "scresnmf_H_bary" in adata_fitted.varm
    assert "scresnmf_W" in adata_fitted.varm
    np.testing.assert_allclose(np.linalg.norm(adata_fitted.obsm["X_scresnmf"], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(adata_fitted.obsm["X_scresnmf_prop"].sum(axis=1), 1.0, atol=1e-5)

    for score_mode in ("expression", "specificity"):
        markers = get_program_markers(adata_fitted, n_genes=5, score=score_mode)
        assert len(markers) == 4 and all(len(v) == 5 for v in markers.values())

    perm = rng.permutation(n_g)
    adata_q_orig = ad.AnnData(
        X=sparse.csr_matrix(x_te),
        obs=pd.DataFrame(index=[f"te_{i}" for i in range(n_te)]),
        var=pd.DataFrame(index=genes),
    )
    adata_q_perm = ad.AnnData(
        X=sparse.csr_matrix(x_te[:, perm]),
        obs=pd.DataFrame(index=[f"te_{i}" for i in range(n_te)]),
        var=pd.DataFrame(index=[genes[i] for i in perm]),
    )
    q1 = transform_anndata(model, adata_q_orig, copy=True)
    q2 = transform_anndata(model, adata_q_perm, copy=True)
    assert float(np.max(np.abs(q1.obsm["X_scresnmf"] - q2.obsm["X_scresnmf"]))) < 1e-5

    adata_q_drop = adata_q_orig[:, :-2].copy()
    with np.testing.assert_raises(ValueError):
        model.transform_adata(adata_q_drop, copy=True)
    with warnings.catch_warnings(record=True) as w_miss:
        warnings.simplefilter("always")
        q_fill = model.transform_adata(adata_q_drop, allow_missing_genes=True, copy=True)
        assert q_fill.obsm["X_scresnmf"].shape == (n_te, 4)
        assert any("zero-filled" in str(wi.message) for wi in w_miss)

    x_raw_int = rng.integers(0, 80, size=(n_tr, n_g)).astype(np.float32)
    adata_raw = ad.AnnData(X=sparse.csr_matrix(x_raw_int), var=pd.DataFrame(index=genes))
    with warnings.catch_warnings(record=True) as w_raw:
        warnings.simplefilter("always")
        ScResNMF(n_components=4, steps=6, seed=47, device="cpu").fit_adata(adata_raw, copy=True)
        assert any("raw un-normalized integer counts" in str(wi.message) for wi in w_raw)


if __name__ == "__main__":
    test_unit_sphere_and_nnls_updates()
    test_conditional_barycenter_and_boundary_identities()
    test_strict_oos_isolation_and_csr_parity()
    test_resolvent_geodesic_and_sammon_stress_invariants()
    test_anndata_roundtrip_and_gene_alignment()
    print("ALL SCRESNMF INVARIANT TESTS PASSED!")
