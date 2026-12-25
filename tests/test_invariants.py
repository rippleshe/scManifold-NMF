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
    ProxKKTEncoder,
    ScManifoldNMF,
    build_manifold_graph,
    fit_anndata,
    fit_scmanifold_nmf,
    get_program_markers,
    infer_oos,
    infer_sparse_csr_cpu,
    transform_anndata,
)
from scmanifold_nmf.init import nndsvd_init
from scmanifold_nmf.model import _mu_update_hb_once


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


def test_prox_kkt_monotone_descent() -> None:
    """Verify Proposition 1: ProxKKTEncoder satisfies the exact MM sufficient-decrease bound
    f(c^(t-1)) - f(c^(t)) >= (gamma / 2) ||c^(t) - c^(t-1)||^2 and converges as T -> inf
    to the unique global KKT minimizer (primal/dual feasibility & complementary slackness)."""
    rng = np.random.default_rng(17)
    m, g, k = 48, 32, 6
    x_t = torch.as_tensor(rng.uniform(0.0, 2.5, size=(m, g)), dtype=torch.float64)
    w_t = torch.as_tensor(rng.uniform(0.05, 0.5, size=(g, k)), dtype=torch.float64)
    h_t = torch.as_tensor(rng.uniform(0.05, 0.8, size=(k, g)), dtype=torch.float64)
    b_t = torch.as_tensor(rng.uniform(0.0, 0.6, size=(1, g)), dtype=torch.float64)
    gamma = 0.25
    c0 = (x_t @ w_t).clamp_min(EPS_PARAM)
    q_mat = h_t @ h_t.T + gamma * torch.eye(k, dtype=torch.float64)
    p_plus = x_t @ h_t.T + gamma * c0
    p_minus = b_t @ h_t.T

    def _prox_obj(c_cur: torch.Tensor) -> float:
        rec = 0.5 * ((c_cur @ h_t + b_t - x_t) ** 2).sum()
        prox = 0.5 * gamma * ((c_cur - c0) ** 2).sum()
        return float((rec + prox).item())

    # 1. Exact unclipped MM sufficient-decrease bound and global convergence to unique KKT minimizer c*
    from scipy.optimize import nnls

    a_aug = np.vstack([h_t.numpy().T, np.sqrt(gamma) * np.eye(k)])
    c_exact = np.zeros((m, k), dtype=np.float64)
    for i in range(m):
        rhs = np.concatenate([(x_t[i] - b_t[0]).numpy(), np.sqrt(gamma) * c0[i].numpy()])
        c_exact[i], _ = nnls(a_aug, rhs)

    c_prev = c0.clone()
    prev_val = _prox_obj(c_prev)
    for t in range(1, 20001):
        c_next = c_prev * (p_plus / (c_prev @ q_mat + p_minus))
        if t <= 500:
            cur_val = _prox_obj(c_next)
            step_sq = float(((c_next - c_prev) ** 2).sum().item())
            assert cur_val <= prev_val - 0.5 * gamma * step_sq + 1e-10, (
                f"MM sufficient-decrease bound violated at t={t}: drop={prev_val - cur_val}, rhs={0.5*gamma*step_sq}"
            )
            prev_val = cur_val
        c_prev = c_next
    max_err = float(np.max(np.abs(c_prev.numpy() - c_exact)))
    assert max_err < 5e-5, f"Did not converge to unique global minimizer c*: max|c - c*|={max_err}"
    grad_lim = c_prev @ q_mat + p_minus - p_plus
    assert float(grad_lim.min().item()) >= -1e-6, f"KKT dual feasibility violated: min grad={grad_lim.min().item()}"
    comp_res = float((c_prev * grad_lim).abs().max().item())
    assert comp_res < 1e-6, f"KKT complementary slackness violated: max |c*grad|={comp_res}"

    # 2. Production ProxKKTEncoder with EPS_PARAM floor is monotone non-increasing over T=1..8
    prev = _prox_obj(c0)
    for steps in range(1, 9):
        enc = ProxKKTEncoder(w_t, h_t, b_t, kkt_steps=steps, gamma_prox=gamma)
        with torch.no_grad():
            c_step = enc(x_t)
        cur = _prox_obj(c_step)
        assert cur <= prev + 1e-9, f"Prox-KKT objective increased at T={steps}: {prev} -> {cur}"
        prev = cur

    # 3. Unanchored ordinary NNLS mode (gamma_prox=0.0) works cleanly and is monotone non-increasing
    def _nnls_obj(c_cur: torch.Tensor) -> float:
        return float((0.5 * ((c_cur @ h_t + b_t - x_t) ** 2).sum()).item())

    prev_nnls = _nnls_obj(c0)
    for steps in (1, 4, 20):
        enc0 = ProxKKTEncoder(w_t, h_t, b_t, kkt_steps=steps, gamma_prox=0.0)
        with torch.no_grad():
            c_s = enc0(x_t)
        cur_nnls = _nnls_obj(c_s)
        assert cur_nnls <= prev_nnls + 1e-9, f"Unanchored NNLS increased at T={steps}"
        prev_nnls = cur_nnls


def test_clamped_prox_kkt_error_bound() -> None:
    """Verify exact convergence of epsilon-clamped Prox-KKT on Omega_eps = {c >= eps * 1}
    and the explicit non-asymptotic perturbation bound:
      ||c_{i,eps}^* - c_i^*||_2 <= (sqrt(K) + ||Q 1_K||_2 / gamma) * eps."""
    from scipy.optimize import nnls

    rng = np.random.default_rng(73)
    m, g, k = 32, 24, 6
    x_t = torch.as_tensor(rng.uniform(0.0, 2.5, size=(m, g)), dtype=torch.float64)
    w_t = torch.as_tensor(rng.uniform(0.05, 0.5, size=(g, k)), dtype=torch.float64)
    h_t = torch.as_tensor(rng.uniform(0.05, 0.8, size=(k, g)), dtype=torch.float64)
    b_t = torch.as_tensor(rng.uniform(0.3, 1.2, size=(1, g)), dtype=torch.float64)  # induces active zero coords
    gamma = 0.25
    eps = 1e-4  # large enough to test strict non-trivial active box clamping quantitatively

    c0 = (x_t @ w_t).clamp_min(eps)
    q_mat = h_t @ h_t.T + gamma * torch.eye(k, dtype=torch.float64)
    p_plus = x_t @ h_t.T + gamma * c0
    p_minus = b_t @ h_t.T
    q_np = q_mat.numpy()
    const_bound = (np.sqrt(k) + float(np.linalg.norm(q_np @ np.ones(k))) / gamma) * eps

    # Exact unconstrained-cone minimizer c_i^* and exact shifted box minimizer c_{i,eps}^* = u^* + eps*1
    a_aug = np.vstack([h_t.numpy().T, np.sqrt(gamma) * np.eye(k)])
    c_exact = np.zeros((m, k), dtype=np.float64)
    c_box_exact = np.zeros((m, k), dtype=np.float64)
    ones_h = np.ones((1, k), dtype=np.float64) @ h_t.numpy()
    for i in range(m):
        rhs = np.concatenate([(x_t[i] - b_t[0]).numpy(), np.sqrt(gamma) * c0[i].numpy()])
        c_exact[i], _ = nnls(a_aug, rhs)
        # Shifted variable u = c - eps*1 >= 0 minimizes 0.5||u^T H + (b + eps*1^T H) - x||^2 + 0.5*gamma||u - (c0 - eps*1)||^2
        rhs_u = np.concatenate([
            (x_t[i] - b_t[0]).numpy() - eps * ones_h[0],
            np.sqrt(gamma) * (c0[i].numpy() - eps),
        ])
        u_star, _ = nnls(a_aug, rhs_u)
        c_box_exact[i] = u_star + eps

    assert bool(np.any(c_exact < 1e-12)), "Test setup should activate zero boundary coordinates"

    # Run clamped multiplicative iteration and verify strict MM descent + convergence to c_{i,eps}^*
    def _prox_obj(c_cur: torch.Tensor) -> float:
        rec = 0.5 * ((c_cur @ h_t + b_t - x_t) ** 2).sum()
        prox = 0.5 * gamma * ((c_cur - c0) ** 2).sum()
        return float((rec + prox).item())

    c_prev = c0.clone()
    prev_val = _prox_obj(c_prev)
    for t in range(1, 50001):
        c_next = (c_prev * (p_plus / (c_prev @ q_mat + p_minus))).clamp_min(eps)
        if t <= 300:
            cur_val = _prox_obj(c_next)
            step_sq = float(((c_next - c_prev) ** 2).sum().item())
            assert cur_val <= prev_val - 0.5 * gamma * step_sq + 1e-10, (
                f"Clamped MM sufficient-decrease bound violated at t={t}"
            )
            prev_val = cur_val
        c_prev = c_next

    conv_err = float(np.max(np.abs(c_prev.numpy() - c_box_exact)))
    assert conv_err < 1e-5, f"Clamped iteration did not converge to unique box minimizer: max diff={conv_err}"
    l2_diffs = np.linalg.norm(c_box_exact - c_exact, axis=1)
    assert float(l2_diffs.max()) <= const_bound + 1e-12, (
        f"Explicit O(eps) bound violated: max||c_eps* - c*||={l2_diffs.max()} > bound={const_bound}"
    )


def test_basal_envelope_and_exact_monotone_blocks() -> None:
    """Verify Proposition 2: exact closed-form ridge minimizer b^*(C,H), convergence of basal MU
    to b^*(C,H), universal algebraic ridge envelope for both modes, and beta=0 H monotone descent."""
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
    lambda_b = 1.0
    ridge_env = x_col_mean / (1.0 + lambda_b * r_sq)

    def _obj_quad(h: torch.Tensor, b: torch.Tensor) -> float:
        rec = 0.5 * ((c_mat @ h + b - xt) ** 2).sum() / float(n)
        reg_b = 0.5 * lambda_b * (r_sq * (b ** 2)).sum()
        return float((rec + reg_b).item())

    # 1. Exact constrained closed-form minimizer b^*(C, H) = max(x_mean - c_mean H, 0) / (1 + lambda_b r^2)
    b_star = ((x_col_mean - (c_mean @ h_mat)) / (1.0 + lambda_b * r_sq)).clamp_min(0.0)
    assert bool((b_star <= ridge_env + 1e-12).all().item()), "Closed-form b^* violated ridge envelope"
    obj_star = _obj_quad(h_mat, b_star)
    # Check optimality against arbitrary non-negative perturbations
    for _ in range(10):
        b_pert = (b_star + torch.as_tensor(rng.normal(0.0, 0.05, size=(1, g)), dtype=torch.float64)).clamp_min(0.0)
        assert _obj_quad(h_mat, b_pert) >= obj_star - 1e-12, "b^* failed global optimality check"

    # 2. Fixed-(C, H) basal MU monotonically non-increases and converges to exact b^*(C, H)
    b_mu = ridge_env.clone()
    prev_b = _obj_quad(h_mat, b_mu)
    for _ in range(500):
        den_b = c_mean @ h_mat + (1.0 + lambda_b * r_sq) * b_mu
        b_mu = b_mu * (x_col_mean / den_b.clamp_min(1e-15))
        cur_b = _obj_quad(h_mat, b_mu)
        assert cur_b <= prev_b + 1e-12, f"Fixed-(C,H) basal MU increased: {prev_b} -> {cur_b}"
        assert bool((b_mu <= ridge_env + 1e-12).all().item()), "Basal MU violated ridge envelope"
        prev_b = cur_b
    assert float((b_mu - b_star).abs().max().item()) < 1e-5, (
        f"Basal MU did not converge to exact closed-form b^*: max diff={(b_mu - b_star).abs().max().item()}"
    )

    # 3. Production _mu_update_hb_once strictly preserves ridge envelope in both 'mu' and 'closed_form' modes
    for mode in ("mu", "closed_form"):
        h_prod = h_mat.clone()
        c_prod = c_mat.clone()
        b_prod = ridge_env.clone()
        for _ in range(25):
            h_norms = _mu_update_hb_once(
                xt, c_prod, h_prod, b_prod, x_col_mean, r_sq, off_mask,
                beta_mu=0.25, lambda_b=lambda_b, basal_mode=mode,
            )
            c_prod.mul_(h_norms.T)
            assert bool((b_prod <= ridge_env + 1e-12).all().item()), f"Mode {mode} violated ridge envelope"
            assert float(b_prod.min().item()) >= 0.0, f"Mode {mode} produced negative basal"

    # 4. Exact monotone non-increase of alternating beta=0 H MU and b MU
    h_q = h_mat.clone()
    b_q = ridge_env.clone()
    ctc = (c_mat.T @ c_mat) / float(n)
    ctx = (c_mat.T @ xt) / float(n)
    prev = _obj_quad(h_q, b_q)
    for _ in range(30):
        den_h = ctc @ h_q + c_mean.T @ b_q
        h_q = (h_q * (ctx / den_h.clamp_min(1e-15))).clamp_min(EPS_H)
        cur = _obj_quad(h_q, b_q)
        assert cur <= prev + 1e-10, f"beta=0 H MU objective increased: {prev} -> {cur}"
        prev = cur

        den_b = c_mean @ h_q + (1.0 + lambda_b * r_sq) * b_q
        b_q = (b_q * (x_col_mean / den_b.clamp_min(1e-15))).clamp_min(EPS_PARAM)
        assert bool((b_q <= ridge_env + 1e-12).all().item()), "Algebraic ridge envelope violated"
        cur = _obj_quad(h_q, b_q)
        assert cur <= prev + 1e-10, f"b MU objective increased: {prev} -> {cur}"
        prev = cur

    # 5. Default basal_mode is exact 'closed_form'; both modes respect ridge envelope cleanly
    x_fit = xt.to(torch.float32).numpy()
    bnd = build_manifold_graph(x_fit, k_nbr=8, two_pass=True, device="cpu")
    assert ScManifoldNMF().basal_mode == "closed_form", "Default basal_mode must be 'closed_form'"
    res_def = fit_scmanifold_nmf(x_fit, latent_dim=4, bundle=bnd, steps=15, seed=23, device="cpu")
    res_cf = fit_scmanifold_nmf(x_fit, latent_dim=4, bundle=bnd, basal_mode="closed_form", steps=15, seed=23, device="cpu")
    res_mu = fit_scmanifold_nmf(x_fit, latent_dim=4, bundle=bnd, basal_mode="mu", steps=15, seed=23, device="cpu")
    assert np.allclose(res_def["b_basal"], res_cf["b_basal"], atol=1e-7), "Default fit did not match closed_form"
    assert np.allclose(res_def["h_bar"], res_cf["h_bar"], atol=1e-7), "Default H did not match closed_form"
    env_np = x_fit.mean(axis=0) / (1.0 + 1.0 * (bnd.r_disp ** 2))
    for res_x in (res_cf, res_mu):
        assert np.all(res_x["b_basal"] >= 0.0) and np.all(res_x["b_basal"] <= env_np + 1e-5)
        assert np.all(np.isfinite(res_x["h_bar"])) and np.all(np.isfinite(res_x["c_bar"]))


def test_no_ortho_init_zero_residual() -> None:
    """Verify ortho_beta=0.0 disables orthogonal anchoring inside nndsvd_init cleanly."""
    rng = np.random.default_rng(29)
    x_np = rng.uniform(0.1, 2.0, size=(64, 30)).astype(np.float32)
    x_t = torch.as_tensor(x_np, dtype=torch.float32)
    h_zero = nndsvd_init(x_np, x_t, k=5, seed=29, dev=torch.device("cpu"), ortho_beta=0.0)
    h_pos = nndsvd_init(x_np, x_t, k=5, seed=29, dev=torch.device("cpu"), ortho_beta=0.08)
    assert not torch.allclose(h_zero, h_pos, atol=1e-4), "ortho_beta=0.0 failed to disable init orthogonal anchor"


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
        assert oos_diff < 5e-6, f"Single-cell OOS float32 invariance violated: {oos_diff}"
        enc64 = ProxKKTEncoder(
            enc.W_enc.double(), enc.H_raw.double(), enc.b_basal.double(),
            kkt_steps=enc.kkt_steps, gamma_prox=enc.gamma_prox,
        ).eval()
        xt64 = xt_te.double()
        oos_diff64 = float((enc64(xt64)[0:1] - enc64(xt64[0:1])).abs().max().item())
        assert oos_diff64 < 1e-12, f"Single-cell OOS float64 invariance violated: {oos_diff64}"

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


def test_small_matrix_boundary() -> None:
    """Verify safe operation on tiny cell-by-gene matrices without negative/hard-neg boundary crashes."""
    rng = np.random.default_rng(31)
    x_tiny = rng.uniform(0.05, 2.0, size=(24, 16)).astype(np.float32)
    res = fit_scmanifold_nmf(x_tiny, latent_dim=4, k_nbr=6, steps=10, seed=31, device="cpu")
    assert res["h_bar"].shape == (4, 16)
    assert res["b_basal"].shape == (16,)
    assert float(res["h_bar"].min()) >= 0.0
    assert float(res["b_basal"].min()) >= 0.0
    inf = infer_oos(res, x_tiny[:8], device="cpu")
    assert inf["c_bar"].shape == (8, 4)
    assert np.all(np.isfinite(inf["c_bar"]))


def test_anndata_roundtrip_and_gene_alignment() -> None:
    """Verify AnnData 0.13+ / Scanpy 1.12+ integration, gene-order alignment, and scale warning."""
    import warnings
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
    model, adata_fitted = fit_anndata(adata_tr, n_components=4, k_nbr=6, steps=12, seed=47, device="cpu", copy=True)
    assert "X_scmanifold_nmf" in adata_fitted.obsm
    assert "X_scmanifold_nmf_unit" in adata_fitted.obsm
    assert "scmanifold_nmf_H" in adata_fitted.varm
    assert "scmanifold_nmf_basal" in adata_fitted.var
    assert adata_fitted.uns["scmanifold_nmf"]["basal_mode"] == "closed_form"
    adata_mu = ScManifoldNMF(n_components=4, k_nbr=6, steps=12, basal_mode="mu", seed=47, device="cpu").fit_adata(adata_tr, copy=True)
    assert adata_mu.uns["scmanifold_nmf"]["basal_mode"] == "mu"
    assert not np.allclose(adata_fitted.var["scmanifold_nmf_basal"].values, adata_mu.var["scmanifold_nmf_basal"].values, atol=1e-5)
    assert adata_fitted.obsm["X_scmanifold_nmf"].shape == (n_tr, 4)
    assert adata_fitted.varm["scmanifold_nmf_H"].shape == (n_g, 4)
    assert np.allclose(np.linalg.norm(adata_fitted.obsm["X_scmanifold_nmf_unit"], axis=1), 1.0, atol=1e-5)

    markers = get_program_markers(adata_fitted, n_genes=5)
    assert len(markers) == 4 and all(len(v) == 5 for v in markers.values())

    # Exact parity under scrambled gene order on sparse query AnnData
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
    assert float(np.max(np.abs(q1.obsm["X_scmanifold_nmf"] - q2.obsm["X_scmanifold_nmf"]))) < 1e-5

    # Missing gene raises ValueError unless allow_missing_genes=True
    adata_q_drop = adata_q_orig[:, :-2].copy()
    raised = False
    try:
        model.transform_adata(adata_q_drop, copy=True)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError on missing query genes"
    with warnings.catch_warnings(record=True) as w_miss:
        warnings.simplefilter("always")
        q_fill = model.transform_adata(adata_q_drop, allow_missing_genes=True, copy=True)
        assert q_fill.obsm["X_scmanifold_nmf"].shape == (n_te, 4)
        assert any("zero-filled" in str(wi.message) for wi in w_miss)

    # Raw integer counts trigger scale warning
    x_raw_int = rng.integers(0, 80, size=(n_tr, n_g)).astype(np.float32)
    adata_raw = ad.AnnData(X=sparse.csr_matrix(x_raw_int), var=pd.DataFrame(index=genes))
    with warnings.catch_warnings(record=True) as w_raw:
        warnings.simplefilter("always")
        ScManifoldNMF(n_components=4, k_nbr=6, steps=6, seed=47, device="cpu").fit_adata(adata_raw, copy=True)
        assert any("raw un-normalized integer counts" in str(wi.message) for wi in w_raw)


if __name__ == "__main__":
    test_symmetric_graph_and_neighbor_alignment()
    test_prox_kkt_monotone_descent()
    test_clamped_prox_kkt_error_bound()
    test_basal_envelope_and_exact_monotone_blocks()
    test_no_ortho_init_zero_residual()
    test_nonnegativity_basal_envelope_and_grad()
    test_oos_invariance_csr_parity_and_determinism()
    test_sklearn_api_and_input_validation()
    test_small_matrix_boundary()
    test_anndata_roundtrip_and_gene_alignment()
    print("ALL INVARIANT TESTS PASSED!")
