"""P0 Surgical Isolation & Fairness Benchmarks for ISMB/ECCB 2027 A-Grade Upgrade.

Strictly sequential single-GPU execution (RTX 4050 6 GB VRAM), zero train/test leakage:
  P0-B: 4-Way Basal Necessity Control (w/o Basal vs Free Intercept lambda_b=0 vs
        Unweighted Ridge r_g=1 vs Dispersion-Weighted Ridge r_g^2) across 3 trajectories
        (5 seeds), sim_realspan_hk (5 seeds), and Kang2018 8-Donor 4-Fold CV.
  P0-E: Matched-Capacity Non-Negative AE (T=0), High-Capacity 2-Layer NN-MLP-AE,
        Unrolled-NMF (w/o Manifold & Basal), and Inductive GNMF (train-only GCV Ridge encoder)
        across 3 trajectories (5 seeds), sim_realspan_hk (5 seeds), and Kang2018 8-Donor CV.
  P0-P: 5-Seed Manifold-Fidelity vs Dictionary-Crosstalk Pareto Frontier across gamma, T, beta.
  P0-F: Fair Rotation-Invariant Subspace Evaluation (Ridge R^2 & CCA) for LDVAE/PCA on all 4
        synthetic benchmarks (5 seeds) + 5-Seed Zero-PCA Full-2000-HVG Geodesic Geometry.
"""
from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import multipletests
from torch import nn

from scmanifold_nmf import (
    EPS_H,
    EPS_PARAM,
    GraphBundle,
    build_manifold_graph,
    fit_scmanifold_nmf,
    infer_oos,
    l1_normalize_ch,
)
from scmanifold_nmf.model import _mu_update_hb_once, _warmup_nndsvd
from benchmarks.baselines import (
    fit_cnmf_baseline,
    fit_gnmf_baseline,
    fit_ldvae_baseline,
    fit_nmf_cd_baseline,
    fit_pca_baseline,
    fit_schpf_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_ldvae_oos,
    infer_nmf_cd_oos,
    infer_pca_oos,
    infer_schpf_oos,
    infer_scpnmf_oos,
)
from benchmarks.data import SYNTHETIC_DATASETS, generate_manifold_sim, load_real_dataset
from benchmarks.metrics import (
    align_and_score_synthetic,
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    prepare_manifold_repr,
    reference_pca_coords,
    run_traceable_ora,
    stability_j50,
    strict_hk_audit,
)
from benchmarks.run_stats_and_donor_audit import (
    CANONICAL_MARKERS,
    _hvg_cosine_ref,
    _load_kang2018_full_raw_counts,
    _marker_specificity_audit,
    _row_l2,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4, basal_mode="closed_form")
REAL_SEEDS_5 = (42, 43, 44, 45, 46)
SIM_SEEDS_5 = (100, 101, 102, 103, 104)
TRAJ_SPECS = (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12))
KANG_FOLDS = (
    ("Fold1", ("101", "107")),
    ("Fold2", ("1015", "1039")),
    ("Fold3", ("1016", "1244")),
    ("Fold4", ("1256", "1488")),
)
KANG_AMB = ("HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4")


def _recon_mse(x_eval: np.ndarray, c_bar: np.ndarray, h_bar: np.ndarray, b_basal: np.ndarray | None) -> float:
    recon = c_bar @ h_bar
    if b_basal is not None:
        recon = recon + b_basal.reshape(1, -1)
    return round(float(np.mean((x_eval - recon) ** 2, dtype=np.float64)), 6)


from dataclasses import replace as _dc_replace


def _uniform_r_bundle(bnd: GraphBundle) -> GraphBundle:
    """Copy a GraphBundle replacing spatial dispersion r_g with uniform ones (r_g = 1)."""
    return _dc_replace(bnd, r_disp=np.ones_like(bnd.r_disp, dtype=np.float32))


# =============================================================================
# Higher-Capacity 2-Layer Non-Negative MLP Autoencoder Control (NN-MLP-AE)
# Identical loss (rec + manifold + soft-ortho H + dispersion basal b*),
# ~10x more encoder parameters (G -> 128 -> K with LayerNorm + GELU + Softplus)
# =============================================================================
class NonNegMLPEncoder(nn.Module):
    def __init__(self, n_genes: int, latent_dim: int, h_init: torch.Tensor, b_init: torch.Tensor, hidden_dim: int = 128) -> None:
        super().__init__()
        self.k = int(latent_dim)
        self.fc1 = nn.Linear(n_genes, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, latent_dim)
        self.softplus = nn.Softplus(beta=2.0)
        self.register_buffer("H_raw", h_init.detach().clone().clamp_min(EPS_H))
        self.register_buffer("b_basal", b_init.detach().clone().clamp_min(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.ln1(self.fc1(x)))
        return self.softplus(self.fc2(h)).clamp_min(EPS_PARAM)

    def cone_unit_repr(self, c_raw: torch.Tensor) -> torch.Tensor:
        h_l1 = torch.linalg.norm(self.H_raw, ord=1, dim=1).clamp_min(1e-8).view(1, self.k)
        c_sc = c_raw * h_l1
        return c_sc / torch.linalg.norm(c_sc, dim=1, keepdim=True).clamp_min(1e-8)


def fit_nn_mlp_ae_control(
    x_train: np.ndarray,
    latent_dim: int,
    bundle: GraphBundle,
    lambda_man: float = 1.0,
    ortho_beta: float = 0.25,
    lambda_b: float = 1.0,
    steps: int = 280,
    hb_stop_frac: float = 0.65,
    hidden_dim: int = 128,
    seed: int = 42,
    device: str = DEV,
) -> dict:
    """High-capacity 2-layer non-negative MLP autoencoder with identical manifold + ortho + basal training."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device)
    x_tr = np.maximum(np.asarray(x_train, dtype=np.float32), 0.0)
    n_cells, n_genes = x_tr.shape

    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    x_mean_sq = max(float((xt * xt).mean(dtype=torch.float64).item()), 1e-8)
    x_col_mean = xt.mean(dim=0, keepdim=True)
    off_mask = 1.0 - torch.eye(latent_dim, device=dev, dtype=torch.float32)
    r_disp_t = torch.as_tensor(bundle.r_disp[None, :], dtype=torch.float32, device=dev)
    r_disp_sq_t = r_disp_t * r_disp_t

    x_mean_np = x_tr.mean(axis=0).astype(np.float32)
    b_init_np = np.maximum(x_mean_np / (1.0 + lambda_b * (bundle.r_disp ** 2)), EPS_PARAM).astype(np.float32)
    h_init, b_init = _warmup_nndsvd(
        x_tr, xt, b_init_np, latent_dim,
        x_col_mean, r_disp_sq_t, off_mask, x_mean_sq, ortho_beta, lambda_b,
        basal_mode="closed_form", seed=seed,
    )

    enc = NonNegMLPEncoder(n_genes, latent_dim, h_init, b_init, hidden_dim=hidden_dim).to(dev)
    nbr_i_t = torch.as_tensor(bundle.nbr_i, dtype=torch.long, device=dev)
    nbr_w_t = torch.as_tensor(bundle.nbr_w, dtype=torch.float32, device=dev).clamp_min(1e-8)
    x_tilde_t = torch.as_tensor(bundle.x_tilde, dtype=torch.float32, device=dev)

    opt = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    n_anc = min(96, max(min(48, n_cells), n_cells // 28))
    k_pos = min(5, nbr_i_t.shape[1])
    n_pos = n_anc * k_pos
    n_rand = min(192, max(min(96, n_cells), n_cells // 15))
    n_mix = n_anc + n_pos + n_rand
    k_hard = min(20, max(1, n_rand - 1))

    denom_pairs = max(float(latent_dim * (latent_dim - 1)), 1.0)
    beta_mu = ortho_beta * float(n_genes) * x_mean_sq / denom_pairs
    hb_stop_step = int(round(hb_stop_frac * steps))

    for step_idx in range(steps):
        enc.train()
        anc = torch.randint(0, n_cells, (n_anc,), device=dev)
        cols = torch.multinomial(nbr_w_t[anc], num_samples=k_pos, replacement=False)
        pos = torch.gather(nbr_i_t[anc], 1, cols).reshape(-1)
        rand_b = torch.randint(0, n_cells, (n_rand,), device=dev)

        idx_all = torch.cat([anc, pos, rand_b], dim=0)
        c_all = enc(xt[idx_all])
        u_all = enc.cone_unit_repr(c_all)
        u_anc = u_all[:n_anc]
        u_pos = u_all[n_anc : n_anc + n_pos].view(n_anc, k_pos, latent_dim)
        u_rand = u_all[n_anc + n_pos : n_mix]

        c_rec = torch.cat([c_all[:n_anc], c_all[n_anc + n_pos : n_mix]], dim=0)
        x_rec = torch.cat([xt[anc], xt[rand_b]], dim=0)
        loss_rec = ((c_rec @ enc.H_raw + enc.b_basal - x_rec) ** 2).mean() / x_mean_sq

        w_p = torch.gather(nbr_w_t[anc], 1, cols)
        w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
        spread_u = torch.sum(torch.var(u_rand, dim=0)).clamp_min(1e-4)
        loss_lap = (w_p * ((u_anc.unsqueeze(1) - u_pos) ** 2).sum(dim=2)).sum(dim=1).mean() / spread_u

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

        loss = loss_rec + lambda_man * 0.5 * (loss_lap + loss_loc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        if step_idx < hb_stop_step:
            with torch.no_grad():
                enc.eval()
                c_chunks = [enc(xt[s : min(n_cells, s + 8192)]) for s in range(0, n_cells, 8192)]
                c_full = torch.cat(c_chunks, dim=0)
                _mu_update_hb_once(
                    xt, c_full, enc.H_raw, enc.b_basal,
                    x_col_mean, r_disp_sq_t, off_mask, beta_mu, lambda_b,
                    basal_mode="closed_form",
                )

    enc.eval()
    with torch.no_grad():
        c_tr_raw = torch.cat([enc(xt[s : min(n_cells, s + 8192)]) for s in range(0, n_cells, 8192)], dim=0).cpu().numpy().astype(np.float32)
        h_raw = enc.H_raw.cpu().numpy().astype(np.float32)
        b_np = enc.b_basal.cpu().numpy().reshape(-1).astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_tr_raw, h_raw)
    return {"encoder": enc, "h_raw": h_raw, "h_bar": h_bar, "b_basal": b_np, "c_bar": c_bar, "dead_factors": dead, "device": dev}


@torch.no_grad()
def infer_nn_mlp_ae_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    enc = fit_res["encoder"]
    dev = fit_res["device"]
    enc.eval()
    xt = torch.as_tensor(np.maximum(np.asarray(x_test, dtype=np.float32), 0.0), dtype=torch.float32, device=dev)
    c_raw = torch.cat([enc(xt[s : min(xt.shape[0], s + 8192)]) for s in range(0, xt.shape[0], 8192)], dim=0).cpu().numpy().astype(np.float32)
    row_sums = np.maximum(np.sum(np.abs(fit_res["h_raw"]), axis=1), 1e-12)
    return {"c_bar": (c_raw * row_sums[None, :]).astype(np.float32)}


# =============================================================================
# Inductive GNMF Control (GNMF train graph + train-only GCV Ridge forward map)
# =============================================================================
def fit_inductive_gnmf_control(x_train: np.ndarray, latent_dim: int, seed: int = 42, device: str = DEV) -> dict:
    fit = fit_gnmf_baseline(x_train, latent_dim=latent_dim, graph_gamma=0.20, ortho_beta=0.25, seed=seed, device=device)
    ridge = RidgeCV(alphas=np.logspace(-1, 3, 9), fit_intercept=True)
    ridge.fit(x_train.astype(np.float64), fit["c_bar"].astype(np.float64))
    fit["inductive_ridge"] = ridge
    return fit


def infer_inductive_gnmf_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    c_pred = np.maximum(fit_res["inductive_ridge"].predict(x_test.astype(np.float64)), EPS_PARAM).astype(np.float32)
    return {"c_bar": c_pred}


# =============================================================================
# Helper: Rotation-Invariant Linear Subspace Recovery (Ridge R^2 + Mean CCA)
# =============================================================================
def evaluate_subspace_recovery(
    z_tr: np.ndarray,
    z_te: np.ndarray,
    c_star_tr: np.ndarray,
    c_star_te: np.ndarray,
    w_signed_or_h: np.ndarray,
    h_star: np.ndarray,
) -> dict:
    """Fair rotation-invariant subspace metrics for unconstrained signed models (LDVAE, PCA) and NMF."""
    # 1. Held-out multi-output linear R^2 from Z -> true C* (fitted strictly on train)
    reg = RidgeCV(alphas=np.logspace(-3, 2, 11), fit_intercept=True)
    reg.fit(z_tr.astype(np.float64), c_star_tr.astype(np.float64))
    c_pred = reg.predict(z_te.astype(np.float64))
    r2_uniform = float(r2_score(c_star_te.astype(np.float64), c_pred, multioutput="uniform_average"))
    r2_varw = float(r2_score(c_star_te.astype(np.float64), c_pred, multioutput="variance_weighted"))

    # 2. Mean Canonical Correlation (CCA) between Z_te and C*_te (invariant to invertible linear transforms!)
    def _orthonormal_basis(mat: np.ndarray) -> np.ndarray:
        xc = mat.astype(np.float64) - mat.astype(np.float64).mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(xc, full_matrices=False)
        keep = s > max(1e-8 * float(s[0]) if len(s) else 0.0, 1e-10)
        return u[:, keep]

    qz = _orthonormal_basis(z_te)
    qc = _orthonormal_basis(c_star_te)
    k_eff = min(qz.shape[1], qc.shape[1], c_star_te.shape[1])
    if k_eff > 0:
        sv = np.clip(np.linalg.svd(qz.T @ qc, compute_uv=False), 0.0, 1.0)
        mean_cca = float(np.mean(sv[:k_eff]))
    else:
        mean_cca = 0.0

    # 3. Signed absolute Pearson correlation Hungarian matching between loading vectors and true H*
    w_c = w_signed_or_h.astype(np.float64) - w_signed_or_h.astype(np.float64).mean(axis=1, keepdims=True)
    h_c = h_star.astype(np.float64) - h_star.astype(np.float64).mean(axis=1, keepdims=True)
    w_u = w_c / np.maximum(np.linalg.norm(w_c, axis=1, keepdims=True), 1e-12)
    h_u = h_c / np.maximum(np.linalg.norm(h_c, axis=1, keepdims=True), 1e-12)
    abs_corr = np.abs(h_u @ w_u.T)
    ri, ci = linear_sum_assignment(-abs_corr)
    signed_h_corr_mean = float(np.mean(abs_corr[ri, ci]))
    signed_h_corr_min = float(np.min(abs_corr[ri, ci]))

    return {
        "subspace_r2_c": round(r2_uniform, 4),
        "subspace_r2_varw": round(r2_varw, 4),
        "subspace_cca_c": round(mean_cca, 4),
        "signed_h_corr_mean": round(signed_h_corr_mean, 4),
        "signed_h_corr_min": round(signed_h_corr_min, 4),
    }


# =============================================================================
# Pre-prepare Kang2018 4-Fold Zero-Leakage Splits in RAM Once (Fast Reuse for P0-B & P0-E!)
# =============================================================================
def _prepare_kang8_folds() -> list[dict]:
    adata_full = _load_kang2018_full_raw_counts()
    donors_all = np.asarray(adata_full.obs["donor"].astype(str).tolist(), dtype=np.str_)
    y_all = np.asarray(adata_full.obs["cell_type"].astype(str).tolist(), dtype=np.str_)
    stim_all = np.asarray(adata_full.obs["stim"].astype(str).tolist(), dtype=np.str_)

    prepared = []
    for fname, te_donors in KANG_FOLDS:
        te_mask = np.isin(donors_all, te_donors)
        tr_mask = ~te_mask
        ad_tr = adata_full[tr_mask].copy()
        sc.pp.filter_genes(ad_tr, min_cells=3)
        sc.pp.highly_variable_genes(ad_tr, flavor="seurat_v3", n_top_genes=2000, subset=False)
        hvgs = ad_tr.var_names[ad_tr.var["highly_variable"].values].tolist()
        del ad_tr

        ad_sub = adata_full[:, hvgs].copy()
        cnt_all = ad_sub.X.toarray().astype(np.float32)
        lib_all = np.maximum(cnt_all.sum(axis=1, keepdims=True), 1.0)
        x_all = np.log1p(cnt_all * (1e4 / lib_all)).astype(np.float32)
        x_tr, x_te = x_all[tr_mask], x_all[te_mask]
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        prepared.append({
            "fold": fname,
            "te_donors": te_donors,
            "genes": np.asarray(hvgs, dtype=np.str_),
            "x_tr": x_tr,
            "x_te": x_te,
            "y_tr": y_all[tr_mask],
            "y_te": y_all[te_mask],
            "s_tr": stim_all[tr_mask],
            "s_te": stim_all[te_mask],
            "d_te": donors_all[te_mask],
            "hvg_ref_te": hvg_ref_te,
            "bnd": bnd,
        })
        del ad_sub, cnt_all, x_all
    del adata_full
    gc.collect()
    return prepared


def _summarize_kang8_donors(df_d: pd.DataFrame, ref_variant: str, variants: list[str]) -> pd.DataFrame:
    donors_ord = sorted(df_d["donor"].unique().tolist())
    rng = np.random.default_rng(2027)
    boot_idx = rng.integers(0, len(donors_ord), size=(10000, len(donors_ord)))
    rows = []
    for metric in ("ifn_auc", "ifn_ct_eta2", "hvg_geodesic_r", "offdiag_cos", "oos_macro_f1"):
        ours = df_d[df_d["variant"] == ref_variant].set_index("donor").loc[donors_ord, metric].values.astype(np.float64)
        p_raw, rids = [], []
        for v in variants:
            vals = df_d[df_d["variant"] == v].set_index("donor").loc[donors_ord, metric].values.astype(np.float64)
            bm = vals[boot_idx].mean(axis=1)
            pval = float("nan")
            if v != ref_variant:
                diff = vals - ours
                pval = float(wilcoxon(ours, vals, alternative="two-sided").pvalue) if float(np.max(np.abs(diff))) > 1e-12 else 1.0
                p_raw.append(pval)
                rids.append(len(rows))
            rows.append({
                "metric": metric, "variant": v, "n_donors": len(donors_ord),
                "donor_mean": round(float(np.mean(vals)), 4),
                "donor_sd": round(float(np.std(vals, ddof=1)), 4),
                "donor_median": round(float(np.median(vals)), 4),
                "donor_boot_ci_lo": round(float(np.quantile(bm, 0.025)), 4),
                "donor_boot_ci_hi": round(float(np.quantile(bm, 0.975)), 4),
                "wilcoxon_p_vs_ours": pval,
                "wilcoxon_q_vs_ours": float("nan"),
            })
        if p_raw:
            qv = multipletests(p_raw, method="fdr_bh")[1]
            for ri, q in zip(rids, qv):
                rows[ri]["wilcoxon_q_vs_ours"] = round(float(q), 4)
    return pd.DataFrame(rows)


# =============================================================================
# 1. P0-B: 4-Way Basal Necessity Control
# =============================================================================
def run_p0b_basal_4way(kang_folds: list[dict]) -> None:
    print("\n=== [P0-B] 4-Way Basal Necessity Isolation (w/o Basal | Free Intercept | Uniform Ridge | Dispersion Ridge) ===", flush=True)
    b_variants = [
        ("w/o Basal", dict(use_bias=False, lambda_b=1.0), False),
        ("Free Intercept (lambda_b=0)", dict(use_bias=True, lambda_b=0.0), False),
        ("Uniform Ridge (r_g=1)", dict(use_bias=True, lambda_b=1.0), True),
        ("Dispersion Ridge (Ours, r_g^2)", dict(use_bias=True, lambda_b=1.0), False),
    ]
    rows: list[dict] = []

    # 3 Real Trajectories (5 seeds)
    for rnm, k in TRAJ_SPECS:
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        bnd_u = _uniform_r_bundle(bnd)
        x_mean_tr = np.maximum(x_tr.mean(axis=0), 1e-8)

        for sd in REAL_SEEDS_5:
            for vnm, kw, use_unif in b_variants:
                cur_b = bnd_u if use_unif else bnd
                fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=cur_b, seed=sd, device=DEV, **{**BASE_PARAMS, **kw})
                inf = infer_oos(fit, x_te, device=DEV)
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                g_pca = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                g_hvg = evaluate_manifold_geometry(c_te_r, hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
                ora = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                bv = fit.get("b_basal")
                rec = {
                    "dataset": rnm, "variant": vnm, "seed": sd,
                    "knn_pres": g_pca["knn_pres"], "pca_geodesic_r": g_pca["geodesic_r"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"], "offdiag_cos": hi["offdiag_cos"],
                    "ora_fix_uniq": ora["ora_uniq"], "ora_theme_uniq": ora["ora_theme_uniq"],
                    "hk_contam_ge4": hk["hk_contam_ge4"], "b_hk_mass_frac": hk["b_hk_mass_frac"],
                    "b_zero_frac": (round(float((bv <= 1e-12).mean()), 4) if bv is not None else float("nan")),
                    "b_mean_absorb": (round(float(np.mean(bv / x_mean_tr)), 4) if bv is not None else 0.0),
                    "test_mse": _recon_mse(x_te, inf["c_bar"], fit["h_bar"], bv),
                }
                if rnm == "pancreas":
                    ms = _marker_specificity_audit(fit["h_bar"], ds["gene_names"], CANONICAL_MARKERS["pancreas"], top_l=30)
                    rec["unique_1to1_markers"] = ms["unique_1to1_markers"]
                    rec["mean_max_share"] = ms["mean_max_share"]
                rows.append(rec)
        print(f"  [P0-B] {rnm} (5 seeds x 4 basal modes) done.", flush=True)
        torch.cuda.empty_cache()

    # High-HK Synthetic (5 seeds)
    for sd in SIM_SEEDS_5:
        ds = generate_manifold_sim("sim_realspan_hk", seed=sd)
        bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
        bnd_u = _uniform_r_bundle(bnd)
        x_mean_tr = np.maximum(ds["x_tr"].mean(axis=0), 1e-8)
        for vnm, kw, use_unif in b_variants:
            cur_b = bnd_u if use_unif else bnd
            fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=cur_b, seed=sd, device=DEV, **{**BASE_PARAMS, **kw})
            inf = infer_oos(fit, ds["x_te"], device=DEV)
            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
            g_te = evaluate_manifold_geometry(prepare_manifold_repr(inf["c_bar"], False), ds["geom_te"], t_ref=ds["t_te"], seed=sd)
            bv = fit.get("b_basal")
            rows.append({
                "dataset": "sim_realspan_hk", "variant": vnm, "seed": sd,
                "knn_pres": g_te["knn_pres"], "pca_geodesic_r": g_te["geodesic_r"],
                "cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "collapsed": syn["collapsed"],
                "b_zero_frac": (round(float((bv <= 1e-12).mean()), 4) if bv is not None else float("nan")),
                "b_mean_absorb": (round(float(np.mean(bv / x_mean_tr)), 4) if bv is not None else 0.0),
                "test_mse": _recon_mse(ds["x_te"], inf["c_bar"], fit["h_bar"], bv),
            })
    print("  [P0-B] sim_realspan_hk (5 seeds x 4 basal modes) done.", flush=True)

    df_b = pd.DataFrame(rows)
    df_b.to_csv(OUT_DIR / "p0b_basal_4way_by_seed.csv", index=False, encoding="utf-8-sig")
    num_c = [c for c in df_b.columns if c not in ("dataset", "variant", "seed")]
    sum_b = df_b.groupby(["dataset", "variant"], sort=False)[num_c].mean().reset_index()
    sum_b.to_csv(OUT_DIR / "p0b_basal_4way_summary.csv", index=False, encoding="utf-8-sig")

    # Kang2018 8-Donor 4-Fold CV
    k_rows: list[dict] = []
    for fobj in kang_folds:
        bnd_u = _uniform_r_bundle(fobj["bnd"])
        for vnm, kw, use_unif in b_variants:
            cur_b = bnd_u if use_unif else fobj["bnd"]
            fit = fit_scmanifold_nmf(fobj["x_tr"], latent_dim=12, bundle=cur_b, seed=42, device=DEV, **{**BASE_PARAMS, **kw})
            inf = infer_oos(fit, fobj["x_te"], device=DEV)
            c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
            c_te_r = prepare_manifold_repr(inf["c_bar"], False)
            dec = evaluate_kang_ifn_decoupling(fit["c_bar"], fobj["s_tr"], inf["c_bar"], fobj["y_te"], fobj["s_te"], donors_te=fobj["d_te"])
            hi = h_intrinsic_summary(fit["h_bar"], fobj["genes"])
            bv = fit.get("b_basal")
            bz = round(float((bv <= 1e-12).mean()), 4) if bv is not None else float("nan")
            for d_id in fobj["te_donors"]:
                dm = fobj["d_te"] == d_id
                g_hvg = evaluate_manifold_geometry(c_te_r[dm], fobj["hvg_ref_te"][dm], labels_ref=fobj["y_te"][dm], seed=42)
                oos_d = evaluate_oos_manifold_transfer(c_tr_r, c_te_r[dm], y_tr=fobj["y_tr"], y_te=fobj["y_te"][dm])
                k_rows.append({
                    "fold": fobj["fold"], "donor": d_id, "variant": vnm,
                    "ifn_auc": dec["per_donor"][d_id]["ifn_auc"],
                    "ifn_ct_eta2": dec["per_donor"][d_id]["ifn_ct_eta2"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"],
                    "oos_macro_f1": oos_d.get("oos_macro_f1", float("nan")),
                    "offdiag_cos": hi["offdiag_cos"],
                    "b_zero_frac": bz,
                })
        torch.cuda.empty_cache()

    df_kb = pd.DataFrame(k_rows)
    df_kb.to_csv(OUT_DIR / "p0b_basal_4way_kang8donor_by_donor.csv", index=False, encoding="utf-8-sig")
    v_names = [v[0] for v in b_variants]
    st_kb = _summarize_kang8_donors(df_kb, "Dispersion Ridge (Ours, r_g^2)", v_names)
    st_kb.to_csv(OUT_DIR / "p0b_basal_4way_kang8donor_stats.csv", index=False, encoding="utf-8-sig")

    print("\n--- P0-B 3-Trajectory Mean (5 seeds) ---")
    t3 = sum_b[sum_b["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    print(t3.groupby("variant", sort=False)[["knn_pres", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos", "ora_theme_uniq", "b_zero_frac", "b_mean_absorb", "test_mse"]].mean().round(4).to_string())
    print("\n--- P0-B sim_realspan_hk (5 seeds) ---")
    print(sum_b[sum_b["dataset"] == "sim_realspan_hk"][["variant", "cos_mean", "cos_min", "collapsed", "b_zero_frac", "b_mean_absorb"]].round(4).to_string(index=False))
    print("\n--- P0-B Kang2018 8-Donor Stats ---")
    print(st_kb[st_kb["metric"].isin(["ifn_auc", "ifn_ct_eta2", "hvg_geodesic_r", "offdiag_cos"])][["metric", "variant", "donor_mean", "donor_sd", "wilcoxon_p_vs_ours"]].to_string(index=False))


# =============================================================================
# 2. P0-E: Matched-Capacity NN-AE, 2-Layer NN-MLP-AE, Unrolled-NMF & Inductive GNMF
# =============================================================================
def run_p0e_inductive_controls(kang_folds: list[dict]) -> None:
    print("\n=== [P0-E] Matched-Capacity NN-AE, 2-Layer NN-MLP-AE, Unrolled-NMF & Inductive GNMF Controls ===", flush=True)
    ctrl_names = [
        "scManifold-NMF (Ours)",
        "NN-AE (Matched Linear, T=0)",
        "NN-MLP-AE (2-Layer 128h)",
        "Unrolled-NMF (w/o Man & b)",
        "Inductive GNMF (Train Ridge)",
        "GNMF (Transductive NNLS)",
    ]

    def _run_one(cname: str, x_tr: np.ndarray, x_te: np.ndarray, k: int, bnd: GraphBundle, sd: int) -> tuple[dict, dict]:
        if cname == "scManifold-NMF (Ours)":
            fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS)
            return fit, infer_oos(fit, x_te, device=DEV)
        if cname == "NN-AE (Matched Linear, T=0)":
            fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, "use_kkt": False})
            return fit, infer_oos(fit, x_te, device=DEV)
        if cname == "NN-MLP-AE (2-Layer 128h)":
            fit = fit_nn_mlp_ae_control(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV)
            return fit, infer_nn_mlp_ae_oos(fit, x_te)
        if cname == "Unrolled-NMF (w/o Man & b)":
            fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, "lambda_man": 0.0, "use_bias": False})
            return fit, infer_oos(fit, x_te, device=DEV)
        if cname == "Inductive GNMF (Train Ridge)":
            fit = fit_inductive_gnmf_control(x_tr, latent_dim=k, seed=sd, device=DEV)
            return fit, infer_inductive_gnmf_oos(fit, x_te)
        if cname == "GNMF (Transductive NNLS)":
            fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
            return fit, infer_gnmf_oos(fit, x_te, steps=300)
        raise ValueError(cname)

    rows: list[dict] = []
    h_runs: dict[tuple[str, str], list[np.ndarray]] = {}

    for rnm, k in TRAJ_SPECS:
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr, t_te = ds["dpt_pseudotime"][tr], ds["dpt_pseudotime"][te]
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for sd in REAL_SEEDS_5:
            for cname in ctrl_names:
                fit, inf = _run_one(cname, x_tr, x_te, k, bnd, sd)
                h_runs.setdefault((rnm, cname), []).append(fit["h_bar"].copy())
                c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                g_pca = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                g_hvg = evaluate_manifold_geometry(c_te_r, hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                ora = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                rows.append({
                    "dataset": rnm, "variant": cname, "seed": sd,
                    "knn_pres": g_pca["knn_pres"], "pca_geodesic_r": g_pca["geodesic_r"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"], "c_dpt_rho": g_pca["c_dpt_rho"],
                    "offdiag_cos": hi["offdiag_cos"], "ora_fix_uniq": ora["ora_uniq"],
                    "ora_theme_uniq": ora["ora_theme_uniq"],
                    "test_mse": _recon_mse(x_te, inf["c_bar"], fit["h_bar"], fit.get("b_basal")),
                })
        print(f"  [P0-E] {rnm} (5 seeds x {len(ctrl_names)} controls) done.", flush=True)
        torch.cuda.empty_cache()

    for sd in SIM_SEEDS_5:
        ds = generate_manifold_sim("sim_realspan_hk", seed=sd)
        bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
        for cname in ctrl_names:
            fit, inf = _run_one(cname, ds["x_tr"], ds["x_te"], ds["k_true"], bnd, sd)
            syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
            g_te = evaluate_manifold_geometry(prepare_manifold_repr(inf["c_bar"], False), ds["geom_te"], t_ref=ds["t_te"], seed=sd)
            rows.append({
                "dataset": "sim_realspan_hk", "variant": cname, "seed": sd,
                "knn_pres": g_te["knn_pres"], "pca_geodesic_r": g_te["geodesic_r"],
                "cos_mean": syn["cos_mean"], "cos_min": syn["cos_min"], "collapsed": syn["collapsed"],
                "test_mse": _recon_mse(ds["x_te"], inf["c_bar"], fit["h_bar"], fit.get("b_basal")),
            })
    print("  [P0-E] sim_realspan_hk (5 seeds) done.", flush=True)

    df_e = pd.DataFrame(rows)
    df_e.to_csv(OUT_DIR / "p0e_inductive_controls_by_seed.csv", index=False, encoding="utf-8-sig")
    stab_rows = []
    for (dnm, vnm), hl in h_runs.items():
        st = stability_j50(hl)
        stab_rows.append({"dataset": dnm, "variant": vnm, "j50_5seed": st["j50"], "cos_stab_5seed": st["cos_stab"]})
    num_c = [c for c in df_e.columns if c not in ("dataset", "variant", "seed")]
    sum_e = df_e.groupby(["dataset", "variant"], sort=False)[num_c].mean().reset_index()
    sum_e = sum_e.merge(pd.DataFrame(stab_rows), on=["dataset", "variant"], how="left")
    sum_e.to_csv(OUT_DIR / "p0e_inductive_controls_summary.csv", index=False, encoding="utf-8-sig")

    # Kang2018 8-Donor CV
    ke_rows: list[dict] = []
    for fobj in kang_folds:
        for cname in ctrl_names:
            fit, inf = _run_one(cname, fobj["x_tr"], fobj["x_te"], 12, fobj["bnd"], 42)
            c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
            c_te_r = prepare_manifold_repr(inf["c_bar"], False)
            dec = evaluate_kang_ifn_decoupling(fit["c_bar"], fobj["s_tr"], inf["c_bar"], fobj["y_te"], fobj["s_te"], donors_te=fobj["d_te"])
            hi = h_intrinsic_summary(fit["h_bar"], fobj["genes"])
            for d_id in fobj["te_donors"]:
                dm = fobj["d_te"] == d_id
                g_hvg = evaluate_manifold_geometry(c_te_r[dm], fobj["hvg_ref_te"][dm], labels_ref=fobj["y_te"][dm], seed=42)
                oos_d = evaluate_oos_manifold_transfer(c_tr_r, c_te_r[dm], y_tr=fobj["y_tr"], y_te=fobj["y_te"][dm])
                ke_rows.append({
                    "fold": fobj["fold"], "donor": d_id, "variant": cname,
                    "ifn_auc": dec["per_donor"][d_id]["ifn_auc"],
                    "ifn_ct_eta2": dec["per_donor"][d_id]["ifn_ct_eta2"],
                    "hvg_geodesic_r": g_hvg["geodesic_r"],
                    "oos_macro_f1": oos_d.get("oos_macro_f1", float("nan")),
                    "offdiag_cos": hi["offdiag_cos"],
                })
        torch.cuda.empty_cache()

    df_ke = pd.DataFrame(ke_rows)
    df_ke.to_csv(OUT_DIR / "p0e_inductive_controls_kang8donor_by_donor.csv", index=False, encoding="utf-8-sig")
    st_ke = _summarize_kang8_donors(df_ke, "scManifold-NMF (Ours)", ctrl_names)
    st_ke.to_csv(OUT_DIR / "p0e_inductive_controls_kang8donor_stats.csv", index=False, encoding="utf-8-sig")

    print("\n--- P0-E 3-Trajectory Mean (5 seeds) ---")
    t3e = sum_e[sum_e["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    print(t3e.groupby("variant", sort=False)[["knn_pres", "hvg_geodesic_r", "pca_geodesic_r", "offdiag_cos", "ora_theme_uniq", "test_mse", "j50_5seed"]].mean().round(4).to_string())
    print("\n--- P0-E sim_realspan_hk (5 seeds) ---")
    print(sum_e[sum_e["dataset"] == "sim_realspan_hk"][["variant", "cos_mean", "cos_min", "collapsed", "test_mse"]].round(4).to_string(index=False))
    print("\n--- P0-E Kang2018 8-Donor Stats ---")
    print(st_ke[st_ke["metric"].isin(["ifn_auc", "ifn_ct_eta2", "hvg_geodesic_r", "offdiag_cos"])][["metric", "variant", "donor_mean", "donor_sd", "wilcoxon_p_vs_ours"]].to_string(index=False))


# =============================================================================
# 3. P0-P: 5-Seed Pareto Trade-Off Frontier (gamma, T, beta sweeps)
# =============================================================================
def run_p0p_pareto_frontier() -> None:
    print("\n=== [P0-P] 5-Seed Pareto Trade-Off Frontier (gamma, T, beta sweeps on 3 trajectories) ===", flush=True)
    grid = (
        [("gamma_sweep", f"gamma={g:g}", dict(gamma_prox=g, kkt_steps=4, ortho_beta=0.25)) for g in (0.0, 0.05, 0.10, 0.25, 0.50, 1.00)]
        + [("T_sweep", f"T={t}", dict(gamma_prox=0.25, kkt_steps=t, use_kkt=(t > 0), ortho_beta=0.25)) for t in (0, 1, 2, 4, 8, 16)]
        + [("beta_sweep", f"beta={b:g}", dict(gamma_prox=0.25, kkt_steps=4, ortho_beta=b)) for b in (0.0, 0.0625, 0.25, 0.50, 1.00)]
    )
    rows: list[dict] = []
    h_runs: dict[tuple[str, str, str], list[np.ndarray]] = {}

    for rnm, k in TRAJ_SPECS:
        ds = load_real_dataset(rnm)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42, l2_normalize=True)
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        t_te, y_te = ds["dpt_pseudotime"][te], ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        # Deduplicate default (gamma=0.25, T=4, beta=0.25) across the 3 sweeps per seed for speed
        for sd in REAL_SEEDS_5:
            cache: dict[tuple, dict] = {}
            for sweep_name, lbl, ov in grid:
                ck = (ov.get("gamma_prox", 0.25), ov.get("kkt_steps", 4), ov.get("use_kkt", True), ov.get("ortho_beta", 0.25))
                if ck not in cache:
                    fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **{**BASE_PARAMS, **ov})
                    inf = infer_oos(fit, x_te, device=DEV)
                    c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                    g_pca = evaluate_manifold_geometry(c_te_r, z_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                    g_hvg = evaluate_manifold_geometry(c_te_r, hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                    hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
                    cache[ck] = {
                        "h_bar": fit["h_bar"].copy(),
                        "knn_pres": g_pca["knn_pres"],
                        "pca_geodesic_r": g_pca["geodesic_r"],
                        "hvg_geodesic_r": g_hvg["geodesic_r"],
                        "offdiag_cos": hi["offdiag_cos"],
                        "test_mse": _recon_mse(x_te, inf["c_bar"], fit["h_bar"], fit.get("b_basal")),
                    }
                res = cache[ck]
                h_runs.setdefault((rnm, sweep_name, lbl), []).append(res["h_bar"])
                rows.append({
                    "dataset": rnm, "sweep": sweep_name, "label": lbl, "seed": sd,
                    "knn_pres": res["knn_pres"], "pca_geodesic_r": res["pca_geodesic_r"],
                    "hvg_geodesic_r": res["hvg_geodesic_r"], "offdiag_cos": res["offdiag_cos"],
                    "test_mse": res["test_mse"],
                })
        print(f"  [P0-P] {rnm} (5 seeds x {len(grid)} Pareto points) done.", flush=True)
        torch.cuda.empty_cache()

    df_p = pd.DataFrame(rows)
    df_p.to_csv(OUT_DIR / "p0p_pareto_by_seed.csv", index=False, encoding="utf-8-sig")
    stab_p = []
    for (dnm, sw, lbl), hl in h_runs.items():
        st = stability_j50(hl)
        stab_p.append({"dataset": dnm, "sweep": sw, "label": lbl, "j50_5seed": st["j50"], "cos_stab_5seed": st["cos_stab"]})
    agg_p = df_p.groupby(["dataset", "sweep", "label"], sort=False)[["knn_pres", "pca_geodesic_r", "hvg_geodesic_r", "offdiag_cos", "test_mse"]].mean().reset_index()
    agg_p = agg_p.merge(pd.DataFrame(stab_p), on=["dataset", "sweep", "label"], how="left")
    macro_p = agg_p.groupby(["sweep", "label"], sort=False)[["knn_pres", "pca_geodesic_r", "hvg_geodesic_r", "offdiag_cos", "test_mse", "j50_5seed", "cos_stab_5seed"]].mean().reset_index()
    macro_p.to_csv(OUT_DIR / "p0p_pareto_frontier_5s.csv", index=False, encoding="utf-8-sig")
    print("\n--- P0-P 5-Seed Pareto Frontier (3-Trajectory Mean) ---")
    print(macro_p.round(4).to_string(index=False))


# =============================================================================
# 4. P0-F: Fair LDVAE/PCA Subspace Evaluation (4 Sim x 5 Seeds) + 5-Seed HVG Geo
# =============================================================================
def run_p0f_subspace_and_hvg5s() -> None:
    print("\n=== [P0-F1] Fair Rotation-Invariant Subspace Recovery on All 4 Synthetic Benchmarks (5 Seeds) ===", flush=True)
    models_8 = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA")
    sub_rows: list[dict] = []

    for sname in SYNTHETIC_DATASETS:
        for sd in SIM_SEEDS_5:
            ds = generate_manifold_sim(sname, seed=sd)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            for mname in models_8:
                if mname == "scManifold-NMF":
                    fit = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS)
                    inf = infer_oos(fit, ds["x_te"], device=DEV)
                    z_tr, z_te, w_h = fit["c_bar"], inf["c_bar"], fit["h_raw"]
                elif mname == "cNMF":
                    fit = fit_cnmf_baseline(ds["cnt_tr"], latent_dim=ds["k_true"], n_restarts=20, seed=sd, device=DEV)
                    inf = infer_cnmf_oos(fit, ds["cnt_te"], steps=500)
                    z_tr, z_te, w_h = fit["c_bar"], inf["c_bar"], fit["h_raw"]
                elif mname == "scHPF":
                    fit = fit_schpf_baseline(ds["cnt_tr"], latent_dim=ds["k_true"], seed=sd, device=DEV)
                    inf = infer_schpf_oos(fit, ds["cnt_te"], seed=sd)
                    z_tr, z_te, w_h = fit["c_bar"], inf["c_bar"], fit["h_raw"]
                elif mname == "scPNMF":
                    fit = fit_scpnmf_baseline(ds["x_tr"], latent_dim=ds["k_true"], seed=sd, device=DEV)
                    inf = infer_scpnmf_oos(fit, ds["x_te"])
                    z_tr, z_te, w_h = fit["c_bar"], inf["c_bar"], fit["h_raw"]
                elif mname == "GNMF":
                    fit = fit_gnmf_baseline(ds["x_tr"], latent_dim=ds["k_true"], graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
                    inf = infer_gnmf_oos(fit, ds["x_te"], steps=300)
                    z_tr, z_te, w_h = fit["c_bar"], inf["c_bar"], fit["h_raw"]
                elif mname == "NMF-CD":
                    fit = fit_nmf_cd_baseline(ds["x_tr"], latent_dim=ds["k_true"], seed=sd)
                    inf = infer_nmf_cd_oos(fit, ds["x_te"])
                    z_tr, z_te, w_h = fit["c_bar"], inf["c_bar"], fit["h_raw"]
                elif mname == "LDVAE":
                    fit = fit_ldvae_baseline(ds["cnt_tr"], latent_dim=ds["k_true"], max_epochs=250, batch_size=256, seed=sd, device=DEV)
                    inf = infer_ldvae_oos(fit, ds["cnt_te"])
                    z_tr, z_te, w_h = fit["c_manifold_tr"], inf["c_manifold"], fit["w_signed"]
                else:
                    fit = fit_pca_baseline(ds["x_tr"], latent_dim=ds["k_true"], seed=sd)
                    inf = infer_pca_oos(fit, ds["x_te"])
                    z_tr, z_te, w_h = fit["c_manifold_tr"], inf["c_manifold"], fit["pca"].components_

                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                sub = evaluate_subspace_recovery(z_tr, z_te, ds["c_star_tr"], ds["c_star_te"], w_h, ds["h_star"])
                sub_rows.append({
                    "dataset": sname, "model": mname, "seed": sd,
                    "nonneg_cos_mean": syn["cos_mean"], "nonneg_cos_min": syn["cos_min"], "nonneg_unaligned": syn["collapsed"],
                    **sub,
                })
        print(f"  [P0-F1] {sname} (5 seeds x 8 methods) done.", flush=True)
        torch.cuda.empty_cache()

    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(OUT_DIR / "p0f_synthetic_subspace_by_seed.csv", index=False, encoding="utf-8-sig")
    sub_macro = df_sub.groupby(["dataset", "model"], sort=False)[
        ["nonneg_cos_mean", "nonneg_unaligned", "subspace_r2_c", "subspace_cca_c", "signed_h_corr_mean", "signed_h_corr_min"]
    ].mean().groupby("model", sort=False).mean().reset_index()
    sub_macro.to_csv(OUT_DIR / "p0f_synthetic_subspace_fairness_5s.csv", index=False, encoding="utf-8-sig")
    print("\n--- P0-F1 4-Synthetic Macro Mean: Non-Neg Part Identifiability vs Rotation-Invariant Subspace ---")
    print(sub_macro.round(4).to_string(index=False))

    print("\n=== [P0-F2] 5-Seed Zero-PCA Full-2000-HVG Geodesic Geometry (4 Real Benchmarks x 8 Methods) ===", flush=True)
    hvg_rows: list[dict] = []
    for rnm, k in (("paul15", 12), ("pancreas", 10), ("bonemarrow", 12), ("kang2018_donor", 12)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
        cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
        hvg_ref_te = _hvg_cosine_ref(x_tr, x_te)
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_te = ds["y_all"][te]
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

        for sd in REAL_SEEDS_5:
            for mname in models_8:
                is_unc = mname in ("LDVAE", "PCA")
                if mname == "scManifold-NMF":
                    fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS)
                    inf = infer_oos(fit, x_te, device=DEV)
                elif mname == "cNMF":
                    fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV)
                    inf = infer_cnmf_oos(fit, cnt_te, steps=500)
                elif mname == "scHPF":
                    fit = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=sd, device=DEV)
                    inf = infer_schpf_oos(fit, cnt_te, seed=sd)
                elif mname == "scPNMF":
                    fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=sd, device=DEV)
                    inf = infer_scpnmf_oos(fit, x_te)
                elif mname == "GNMF":
                    fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
                    inf = infer_gnmf_oos(fit, x_te, steps=300)
                elif mname == "NMF-CD":
                    fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd)
                    inf = infer_nmf_cd_oos(fit, x_te)
                elif mname == "LDVAE":
                    fit = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=sd, device=DEV)
                    inf = infer_ldvae_oos(fit, cnt_te)
                else:
                    fit = fit_pca_baseline(x_tr, latent_dim=k, seed=sd)
                    inf = infer_pca_oos(fit, x_te)

                c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
                c_te_r = prepare_manifold_repr(c_te_raw, is_unc)
                g_h = evaluate_manifold_geometry(c_te_r, hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                hvg_rows.append({
                    "dataset": rnm, "model": mname, "coord_protocol": ("Native_Raw" if is_unc else "Spherical_L2"),
                    "seed": sd, "hvg_knn_pres": g_h["knn_pres"], "hvg_geodesic_r": g_h["geodesic_r"],
                })
                if is_unc:
                    g_hs = evaluate_manifold_geometry(_row_l2(c_te_raw), hvg_ref_te, t_ref=t_te, labels_ref=y_te, seed=sd)
                    hvg_rows.append({
                        "dataset": rnm, "model": f"{mname} (Spherical_L2)", "coord_protocol": "Spherical_L2",
                        "seed": sd, "hvg_knn_pres": g_hs["knn_pres"], "hvg_geodesic_r": g_hs["geodesic_r"],
                    })
        print(f"  [P0-F2] {rnm} (5 seeds x 8 methods) done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df_hvg = pd.DataFrame(hvg_rows)
    df_hvg.to_csv(OUT_DIR / "p0f_nonpca_hvg_geometry_by_seed_5s.csv", index=False, encoding="utf-8-sig")
    t3_hvg = df_hvg[df_hvg["dataset"].isin(["paul15", "pancreas", "bonemarrow"])]
    t3_agg = t3_hvg.groupby(["dataset", "model", "coord_protocol"], sort=False)[["hvg_knn_pres", "hvg_geodesic_r"]].agg(["mean", "std"]).reset_index()
    t3_agg.columns = ["_".join(c).rstrip("_") for c in t3_agg.columns]
    t3_agg.to_csv(OUT_DIR / "p0f_nonpca_hvg_geometry_5s.csv", index=False, encoding="utf-8-sig")
    print("\n--- P0-F2 5-Seed Zero-PCA Full-2000-HVG Geodesic (3-Trajectory Macro Mean) ---")
    print(t3_hvg.groupby(["dataset", "model"], sort=False)[["hvg_knn_pres", "hvg_geodesic_r"]].mean().groupby("model", sort=False).mean().round(4).to_string())


if __name__ == "__main__":
    t0 = time.perf_counter()
    kang_folds = _prepare_kang8_folds()
    run_p0b_basal_4way(kang_folds)
    run_p0e_inductive_controls(kang_folds)
    del kang_folds
    gc.collect()
    torch.cuda.empty_cache()
    run_p0p_pareto_frontier()
    run_p0f_subspace_and_hvg5s()
    print(f"\n[DONE] All P0 isolation & fairness benchmarks finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)
