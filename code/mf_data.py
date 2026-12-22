"""Leak-free continuous-manifold dataset builders (4 NB synthetic + Paul15/Pancreas/BoneMarrow/Baron/HCA/Kang/Norman/PBMC68k)."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "_cache"
PRIORS_DIR = DATA_DIR / "priors"


def _to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32, copy=False)
    return np.asarray(mat, dtype=np.float32)


def l1_normalize_ch(c: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Scale each row of H to unit L1 norm and absorb row scale into corresponding column of C."""
    h = np.asarray(h, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    scales = np.abs(h).sum(axis=1)
    active = scales > 1e-12
    dead = int((~active).sum())
    safe_s = np.where(active, scales, 1.0)
    h_bar = h / safe_s[:, None]
    c_bar = c * safe_s[None, :]
    return c_bar.astype(np.float32), h_bar.astype(np.float32), dead


def _sample_nb_counts(mu: np.ndarray, bcv: float, rng: np.random.Generator) -> np.ndarray:
    """Gamma-Poisson negative binomial UMI count sampling: Var(U) = mu + bcv^2 * mu^2."""
    mu_safe = np.maximum(mu, 1e-10).astype(np.float64)
    shape = 1.0 / (bcv * bcv)
    lam = rng.gamma(shape=shape, scale=mu_safe / shape)
    return rng.poisson(lam).astype(np.float32)


def _norm_log1p(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    lib = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(counts * (target_sum / lib)).astype(np.float32)


def _stratified_split(labels: np.ndarray, seed: int = 2026, tr_frac: float = 0.70, va_frac: float = 0.10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    splits = np.empty(len(labels), dtype=object)
    for val in np.unique(labels):
        idx = np.where(labels == val)[0].copy()
        rng.shuffle(idx)
        n_tr = max(1, int(round(tr_frac * len(idx))))
        n_va = max(1, int(round(va_frac * len(idx)))) if len(idx) >= 5 else 0
        if n_tr + n_va >= len(idx):
            n_tr = max(1, len(idx) - max(1, n_va))
        splits[idx[:n_tr]] = "train"
        if n_va > 0:
            splits[idx[n_tr : n_tr + n_va]] = "validation"
        splits[idx[n_tr + n_va :]] = "test"
    return splits.astype(np.str_)


def build_train_cell_graph(
    x_train: np.ndarray,
    k_nbr: int = 15,
    n_pcs: int = 50,
    seed: int = 42,
) -> dict:
    """Build symmetric normalized cell kNN affinity S_sym = D^{-1/2} W D^{-1/2} (L_sym = I - S_sym) from X_train."""
    n_cells, n_genes = x_train.shape
    n_comp = min(n_pcs, n_cells - 1, n_genes - 1)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    z = pca.fit_transform(x_train).astype(np.float64)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    k_eff = min(k_nbr, max(1, n_cells - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(z)
    dists, idx = nn.kneighbors(z)
    nbr_d = dists[:, 1:]
    nbr_i = idx[:, 1:]

    sigma = np.maximum(nbr_d[:, -1], 1e-4)
    sig_j = sigma[nbr_i]
    w_vals = np.exp(-(nbr_d ** 2) / np.maximum(sigma[:, None] * sig_j, 1e-8)).ravel()
    rows = np.repeat(np.arange(n_cells), k_eff)
    cols = nbr_i.ravel()

    w_sp = sparse.csr_matrix((w_vals.astype(np.float64), (rows, cols)), shape=(n_cells, n_cells))
    w_sym = 0.5 * (w_sp + w_sp.T)
    w_sym.setdiag(0.0)
    w_sym.eliminate_zeros()

    deg_raw = np.maximum(np.asarray(w_sym.sum(axis=1)).ravel(), 1e-12)
    inv_sqrt = 1.0 / np.sqrt(deg_raw)
    d_inv_sqrt = sparse.diags(inv_sqrt)
    s_hat = (d_inv_sqrt @ w_sym @ d_inv_sqrt).tocsr().astype(np.float32)
    d_hat = np.ones(n_cells, dtype=np.float32)

    return {"s_hat": s_hat, "d_hat": d_hat, "mean_deg": float(deg_raw.mean()), "z_pca": z.astype(np.float32)}


# =============================================================================
# 1. Three Continuous-Manifold Negative Binomial Synthetic Benchmarks
# =============================================================================
def generate_manifold_sim(name: str, seed: int = 100, n_cells: int = 3600, n_genes: int = 1200) -> dict:
    """Biologically realistic log-rate (Splatter/scDesign3-style) continuous manifold NB benchmarks.

    Note on fairness: 'sim_bifurcation', 'sim_cycle', and 'trajectory_corr' use ZERO constitutive HK
    injection (only 3% ambient RNA) so rank-K baselines do not collapse from housekeeping rank-deficiency.
    'sim_realspan_hk' specifically models 22% constitutive housekeeping baseline and is audited against K+1 baselines.
    """
    rng = np.random.default_rng(seed)
    k_tot = 10
    h_star = rng.uniform(0.0005, 0.0020, size=(k_tot, n_genes)).astype(np.float32)
    h_de = np.zeros((k_tot, n_genes), dtype=np.int32)
    stride = n_genes // k_tot
    span = int(round(1.20 * stride))
    for k in range(k_tot):
        s = (k * stride) % n_genes
        cols = np.arange(s, s + span) % n_genes
        h_star[k, cols] += rng.lognormal(mean=0.0, sigma=0.50, size=len(cols)).astype(np.float32)
        h_de[k, cols] = 1
        br = rng.choice(n_genes, size=12, replace=False)
        h_star[k, br] += (0.45 * rng.uniform(0.4, 1.0, size=len(br))).astype(np.float32)
        h_de[k, br] = 1
    h_prob = (h_star / np.maximum(h_star.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    c_raw = np.zeros((n_cells, k_tot), dtype=np.float32)
    h_hk_vec = None
    alpha_hk = 0.0

    if name == "sim_bifurcation":
        bcv, eta_gain, log_lib = 0.42, 4.2, 7.20
        branches = np.empty(n_cells, dtype=object)
        t_true = np.zeros(n_cells, dtype=np.float32)
        n_arm = n_cells // 3
        t_true[:n_arm] = rng.uniform(0.0, 0.40, size=n_arm)
        branches[:n_arm] = "Stem"
        t_true[n_arm : 2 * n_arm] = rng.uniform(0.40, 1.0, size=n_arm)
        branches[n_arm : 2 * n_arm] = "Lineage_A"
        t_true[2 * n_arm :] = rng.uniform(0.40, 1.0, size=n_cells - 2 * n_arm)
        branches[2 * n_arm :] = "Lineage_B"
        c_raw[:, 0] = np.exp(-0.5 * ((t_true - 0.10) / 0.12) ** 2)
        c_raw[:, 1] = np.exp(-0.5 * ((t_true - 0.36) / 0.10) ** 2)
        is_a = (branches == "Lineage_A").astype(np.float32)
        is_b = (branches == "Lineage_B").astype(np.float32)
        for j, ctr in enumerate((0.50, 0.72, 0.94)):
            c_raw[:, 2 + j] = is_a * np.exp(-0.5 * ((t_true - ctr) / 0.10) ** 2)
            c_raw[:, 5 + j] = is_b * np.exp(-0.5 * ((t_true - ctr) / 0.10) ** 2)
        cyc_ang = rng.uniform(0.0, 2.0 * np.pi, size=n_cells).astype(np.float32)
        c_raw[:, 8] = 0.45 * np.maximum(0.0, np.sin(cyc_ang)) ** 1.5
        c_raw[:, 9] = 0.45 * np.maximum(0.0, np.cos(cyc_ang)) ** 1.5
        y_labels = np.asarray([f"{b}_{int(min(3, np.floor(tv * 4)))}" for b, tv in zip(branches, t_true)], dtype=np.str_)
        geom_coords = np.column_stack([
            t_true,
            (is_a - is_b) * np.maximum(0.0, t_true - 0.40),
            0.35 * np.sin(cyc_ang),
            0.35 * np.cos(cyc_ang),
        ]).astype(np.float32)
        extra_meta = {"branch": branches.astype(np.str_), "t_star": t_true}

    elif name == "sim_cycle":
        bcv, eta_gain, log_lib = 0.42, 4.2, 7.20
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n_cells).astype(np.float32)
        for j, th0 in enumerate(np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)):
            c_raw[:, j] = np.exp(3.4 * np.cos(theta - th0)) / np.exp(3.4)
        depth_u = rng.uniform(0.0, 1.0, size=n_cells).astype(np.float32)
        c_raw[:, 6] = np.exp(-0.5 * ((depth_u - 0.12) / 0.15) ** 2) * 0.70
        c_raw[:, 7] = np.exp(-0.5 * ((depth_u - 0.50) / 0.15) ** 2) * 0.70
        c_raw[:, 8] = np.exp(-0.5 * ((depth_u - 0.88) / 0.15) ** 2) * 0.70
        c_raw[:, 9] = np.where(rng.random(n_cells) < 0.38, rng.uniform(0.25, 0.75, size=n_cells), 0.01)
        phase_bin = np.floor((theta / (2.0 * np.pi)) * 6.0).astype(int) % 6
        y_labels = np.asarray([f"Phase_{p}" for p in phase_bin], dtype=np.str_)
        t_true = theta / (2.0 * np.pi)
        geom_coords = np.column_stack([np.cos(theta), np.sin(theta), depth_u]).astype(np.float32)
        extra_meta = {"theta": theta, "t_star": t_true}

    elif name == "trajectory_corr":
        bcv, eta_gain, log_lib = 0.43, 4.0, 7.20
        t_true = rng.uniform(0.0, 1.0, size=n_cells).astype(np.float32)
        for j, ctr in enumerate(np.linspace(0.06, 0.94, 6)):
            c_raw[:, j] = np.exp(-0.5 * ((t_true - ctr) / 0.095) ** 2)
        z_pair = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.70], [0.70, 1.0]], size=n_cells)
        c_raw[:, 6] = np.where(rng.random(n_cells) < 0.40, np.exp(0.50 * z_pair[:, 0]) * 0.30, 0.01)
        c_raw[:, 7] = np.where(rng.random(n_cells) < 0.40, np.exp(0.50 * z_pair[:, 1]) * 0.30, 0.01)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n_cells).astype(np.float32)
        c_raw[:, 8] = 0.45 * np.maximum(0.0, np.sin(theta))
        c_raw[:, 9] = 0.45 * np.maximum(0.0, np.cos(theta))
        y_labels = np.asarray([f"Bin_{min(5, int(tv * 6))}" for tv in t_true], dtype=np.str_)
        geom_coords = np.column_stack([t_true, c_raw[:, 6], c_raw[:, 7]]).astype(np.float32)
        extra_meta = {"t_star": t_true}

    elif name == "sim_realspan_hk":
        bcv, alpha_hk, eta_gain, log_lib = 0.44, 0.22, 4.2, 7.15
        n_q = n_cells // 5
        branches = np.empty(n_cells, dtype=object)
        t_true = np.zeros(n_cells, dtype=np.float32)
        branches[:n_q] = "Stem"
        t_true[:n_q] = rng.uniform(0.0, 0.34, size=n_q)
        b_names = ("Ery", "Gran", "Mono", "Lymph")
        for bi, bnm in enumerate(b_names):
            s = n_q + bi * ((n_cells - n_q) // 4)
            e = n_cells if bi == 3 else s + ((n_cells - n_q) // 4)
            branches[s:e] = bnm
            t_true[s:e] = rng.uniform(0.34, 1.0, size=e - s)
        c_raw[:, 0] = np.exp(-0.5 * ((t_true - 0.08) / 0.11) ** 2)
        c_raw[:, 1] = np.exp(-0.5 * ((t_true - 0.32) / 0.10) ** 2)
        for bi, bnm in enumerate(b_names):
            m = (branches == bnm).astype(np.float32)
            c_raw[:, 2 + 2 * bi] = m * np.exp(-0.5 * ((t_true - 0.52) / 0.13) ** 2)
            c_raw[:, 3 + 2 * bi] = m * np.exp(-0.5 * ((t_true - 0.88) / 0.13) ** 2)
        y_labels = np.asarray([f"{b}_{int(min(3, np.floor(tv * 4)))}" for b, tv in zip(branches, t_true)], dtype=np.str_)
        ang = np.zeros(n_cells, dtype=np.float32)
        for bi, bnm in enumerate(b_names):
            ang[branches == bnm] = bi * (0.5 * np.pi)
        r_arm = np.maximum(0.0, t_true - 0.34)
        geom_coords = np.column_stack([t_true, r_arm * np.cos(ang), r_arm * np.sin(ang)]).astype(np.float32)
        extra_meta = {"branch": branches.astype(np.str_), "t_star": t_true}
        hk_idx = rng.choice(n_genes, size=max(50, int(0.12 * n_genes)), replace=False)
        h_hk_vec = np.full(n_genes, 1e-5, dtype=np.float32)
        h_hk_vec[hk_idx] = rng.lognormal(mean=0.75, sigma=0.55, size=len(hk_idx)).astype(np.float32)
        h_hk_vec /= np.maximum(h_hk_vec.sum(), 1e-12)
    else:
        raise ValueError(f"Unknown manifold sim: {name}")

    c_raw += 0.01
    phi = c_raw / np.maximum(c_raw.sum(axis=1, keepdims=True), 1e-12)
    # Biological transcriptional log-rate fold-change law (Splatter/scDesign3 exponential abundance)
    eta = eta_gain * (phi @ (h_prob / max(float(h_prob.max()), 1e-6)))
    m_sig = np.expm1(np.clip(eta, 0.0, 6.5)).astype(np.float32)
    m_sig /= np.maximum(m_sig.sum(axis=1, keepdims=True), 1e-12)

    ambient = m_sig.mean(axis=0, keepdims=True)
    if h_hk_vec is not None and alpha_hk > 0.0:
        mu_prob = (1.0 - alpha_hk - 0.03) * m_sig + alpha_hk * h_hk_vec[None, :] + 0.03 * ambient
    else:
        mu_prob = 0.97 * m_sig + 0.03 * ambient

    x_noiseless = np.log1p(mu_prob * 1e4).astype(np.float32)
    lib = np.exp(rng.normal(log_lib, 0.50, size=(n_cells, 1))).astype(np.float32)
    cnt = _sample_nb_counts(lib * mu_prob, bcv=bcv, rng=rng)
    x_obs = _norm_log1p(cnt)
    c_star_bar, h_star_bar, _ = l1_normalize_ch(phi, h_prob)

    splits = _stratified_split(y_labels, seed=seed + 500, tr_frac=0.70, va_frac=0.10)
    tr, va, te = splits == "train", splits == "validation", splits == "test"

    return {
        "name": name,
        "seed": seed,
        "x_tr": x_obs[tr],
        "x_va": x_obs[va],
        "x_te": x_obs[te],
        "cnt_tr": cnt[tr],
        "cnt_va": cnt[va],
        "cnt_te": cnt[te],
        "x_true_tr": x_noiseless[tr],
        "x_true_te": x_noiseless[te],
        "c_star_tr": c_star_bar[tr],
        "c_star_va": c_star_bar[va],
        "c_star_te": c_star_bar[te],
        "h_star": h_star_bar,
        "h_de": h_de,
        "t_tr": t_true[tr],
        "t_va": t_true[va],
        "t_te": t_true[te],
        "geom_tr": geom_coords[tr],
        "geom_va": geom_coords[va],
        "geom_te": geom_coords[te],
        "y_tr": y_labels[tr],
        "y_va": y_labels[va],
        "y_te": y_labels[te],
        "lib_tr": cnt[tr].sum(axis=1).astype(np.float32),
        "lib_te": cnt[te].sum(axis=1).astype(np.float32),
        "zero_frac": round(float((cnt == 0).mean()), 4),
        "k_true": k_tot,
        **{f"{ek}_tr": ev[tr] for ek, ev in extra_meta.items()},
        **{f"{ek}_va": ev[va] for ek, ev in extra_meta.items()},
        **{f"{ek}_te": ev[te] for ek, ev in extra_meta.items()},
    }


# =============================================================================
# 2. Leak-Free Builders for Paul15 & Pancreas + Unified Real Dataset Loader
# =============================================================================
def _compute_dpt_reference(adata_log1p: ad.AnnData, root_mask: np.ndarray) -> np.ndarray:
    ad_tmp = adata_log1p.copy()
    sc.pp.pca(ad_tmp, n_comps=30, svd_solver="arpack", random_state=42)
    sc.pp.neighbors(ad_tmp, n_neighbors=15, n_pcs=30, random_state=42)
    sc.tl.diffmap(ad_tmp, n_comps=15)
    cand_idx = np.where(root_mask)[0]
    root_pos = int(cand_idx[np.argmin(ad_tmp.obsm["X_pca"][cand_idx, 0])])
    if abs(float(ad_tmp.obsm["X_pca"][cand_idx, 0].max())) > abs(float(ad_tmp.obsm["X_pca"][cand_idx, 0].min())):
        # Pick the extremity furthest from global mean along PC1
        pc1 = ad_tmp.obsm["X_pca"][:, 0]
        mean_root = float(pc1[cand_idx].mean())
        root_pos = int(cand_idx[np.argmax(pc1[cand_idx] if mean_root >= 0 else -pc1[cand_idx])])
    ad_tmp.uns["iroot"] = root_pos
    sc.tl.dpt(ad_tmp, n_dcs=10)
    dpt = np.asarray(ad_tmp.obs["dpt_pseudotime"].values, dtype=np.float32)
    if not np.isfinite(dpt).all():
        finite_max = float(dpt[np.isfinite(dpt)].max()) if np.isfinite(dpt).any() else 1.0
        dpt = np.where(np.isfinite(dpt), dpt, finite_max)
    return dpt


def _finalize_real_trajectory(
    adata_raw: ad.AnnData,
    out_dir: Path,
    dataset_desc: str,
    cluster_col: str,
    root_cluster_mask: np.ndarray,
    n_hvg: int = 2000,
    extra_obs_cols: tuple[str, ...] = (),
    precomputed_pt_col: str | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model_input.h5ad").exists():
        return

    ad_work = adata_raw.copy()
    ad_work.var_names_make_unique()
    labels = ad_work.obs[cluster_col].astype(str).values
    splits = _stratified_split(labels, seed=2026, tr_frac=0.70, va_frac=0.10)

    ad_tr = ad_work[splits == "train"].copy()
    sc.pp.filter_genes(ad_tr, min_cells=3)
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=min(n_hvg, ad_tr.n_vars), flavor="seurat_v3", subset=False)
    hvg_names = ad_tr.var_names[ad_tr.var["highly_variable"].values]
    ad_work = ad_work[:, hvg_names].copy()

    ad_work.layers["counts"] = sparse.csr_matrix(ad_work.X, dtype=np.float32)
    sc.pp.normalize_total(ad_work, target_sum=1e4)
    sc.pp.log1p(ad_work)
    ad_work.X = sparse.csr_matrix(ad_work.X, dtype=np.float32)

    if precomputed_pt_col is not None and precomputed_pt_col in ad_work.obs:
        dpt = np.asarray(ad_work.obs[precomputed_pt_col].values, dtype=np.float32)
        pt_source = f"author_{precomputed_pt_col}"
    else:
        dpt = _compute_dpt_reference(ad_work, root_cluster_mask)
        pt_source = "scanpy_dpt"
    ad_work.obs["dpt_pseudotime"] = dpt
    ad_work.write_h5ad(out_dir / "model_input.h5ad")

    lbl_df = pd.DataFrame({
        "cell_id": ad_work.obs_names.astype(str),
        "cell_type": labels,
        "dpt_pseudotime": dpt,
    })
    for col in extra_obs_cols:
        if col in ad_work.obs:
            lbl_df[col] = ad_work.obs[col].values
    lbl_df.to_csv(out_dir / "labels_for_evaluation.csv", index=False)
    pd.DataFrame({"cell_id": ad_work.obs_names.astype(str), "split": splits}).to_csv(out_dir / "split_manifest.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset": dataset_desc,
        "n_cells": int(ad_work.n_obs),
        "n_hvg": int(ad_work.n_vars),
        "n_clusters": int(len(np.unique(labels))),
        "pseudotime_source": pt_source,
        "split_counts": pd.Series(splits).value_counts().to_dict(),
    }, indent=2), encoding="utf-8")


def prepare_trajectory_datasets() -> None:
    """Download/cache Paul15 & Pancreas E15.5 (fallback Moignard15) and build leak-free slices."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.datasetdir = CACHE_DIR

    # 1. Paul15
    if not (DATA_DIR / "paul15" / "model_input.h5ad").exists():
        p15 = sc.datasets.paul15()
        p15.X = sparse.csr_matrix(p15.X, dtype=np.float32)
        root_mask = (p15.obs["paul15_clusters"].astype(str) == "7MEP").values
        if not root_mask.any():
            root_mask = np.zeros(p15.n_obs, dtype=bool)
            root_mask[int(p15.uns.get("iroot", 0))] = True
        _finalize_real_trajectory(
            p15, DATA_DIR / "paul15",
            "Paul et al. (2015) Mouse Myeloid/Erythroid Hematopoiesis",
            cluster_col="paul15_clusters", root_cluster_mask=root_mask, n_hvg=2000,
        )
        print("[Paul15] Built leak-free slice.")

    # 2. Pancreas E15.5 (with Moignard15 fallback)
    if not (DATA_DIR / "pancreas" / "model_input.h5ad").exists():
        panc_cache = CACHE_DIR / "endocrinogenesis_day15.h5ad"
        try:
            if not panc_cache.exists():
                urllib.request.urlretrieve(
                    "https://github.com/theislab/scvelo_notebooks/raw/master/data/Pancreas/endocrinogenesis_day15.h5ad",
                    panc_cache,
                )
            pan = ad.read_h5ad(panc_cache)
            pan_raw = ad.AnnData(X=sparse.csr_matrix(pan.X, dtype=np.float32), obs=pan.obs.copy(), var=pan.var.copy())
            root_mask = (pan_raw.obs["clusters"].astype(str) == "Ductal").values
            _finalize_real_trajectory(
                pan_raw, DATA_DIR / "pancreas",
                "Bastidas-Ponce et al. (2019) Mouse E15.5 Pancreas Endocrinogenesis",
                cluster_col="clusters", root_cluster_mask=root_mask, n_hvg=2000,
                extra_obs_cols=("S_score", "G2M_score"),
            )
            print("[Pancreas] Built leak-free slice.")
        except Exception as exc:
            print(f"[Pancreas] Download failed ({exc}), building Moignard15 fallback.")
            m15 = sc.datasets.moignard15()
            m15.X = sparse.csr_matrix(np.expm1(np.asarray(m15.X, dtype=np.float32)), dtype=np.float32)
            _finalize_real_trajectory(
                m15, DATA_DIR / "moignard15",
                "Moignard et al. (2015) Fallback Blood Development",
                cluster_col="exp_groups", root_cluster_mask=(m15.obs["exp_groups"].astype(str) == "PS").values,
                n_hvg=min(2000, m15.n_vars),
            )


    # 3. Setty et al. (2019) Human CD34+ Bone Marrow Hematopoiesis (Palantir benchmark)
    bm_dir = DATA_DIR / "bonemarrow"
    bm_raw = bm_dir / "bonemarrow_raw.h5ad"
    if not (bm_dir / "model_input.h5ad").exists() and bm_raw.exists():
        bm = ad.read_h5ad(bm_raw)
        bm_clean = ad.AnnData(X=sparse.csr_matrix(bm.X, dtype=np.float32), obs=bm.obs.copy(), var=bm.var.copy())
        root_mask = (bm_clean.obs["clusters"].astype(str) == "0").values
        _finalize_real_trajectory(
            bm_clean, bm_dir,
            "Setty et al. (2019) Human CD34+ Bone Marrow Hematopoiesis (Palantir rep1)",
            cluster_col="clusters", root_cluster_mask=root_mask, n_hvg=2000,
            extra_obs_cols=("palantir_pseudotime", "palantir_diff_potential"),
            precomputed_pt_col="palantir_pseudotime",
        )
        print("[BoneMarrow] Built leak-free slice.")


def load_real_dataset(name: str, load_counts: bool = False) -> dict:
    """Load preprocessed leak-free dataset from scManifold-NMF/data (supports kang2018_donor, norman2019_unseen_combo)."""
    base_name = name
    split_mode = "default"
    if name == "kang2018_donor":
        base_name, split_mode = "kang2018", "donor"
    elif name == "norman2019_unseen_combo":
        base_name, split_mode = "norman2019", "unseen_combo"

    ds_dir = DATA_DIR / base_name
    adata = ad.read_h5ad(ds_dir / "model_input.h5ad")
    labels_df = pd.read_csv(ds_dir / "labels_for_evaluation.csv")
    if len(labels_df) != adata.n_obs:
        raise RuntimeError(f"{name}: label rows {len(labels_df)} != n_obs {adata.n_obs}")

    x_log1p = _to_dense_f32(adata.X)
    y_all = np.asarray(labels_df["cell_type"].astype(str).tolist(), dtype=np.str_)
    gene_names = np.asarray(adata.var_names.astype(str).tolist(), dtype=np.str_)
    cell_ids = np.asarray(adata.obs_names.astype(str).tolist(), dtype=np.str_)

    counts_out = None
    if "counts" in adata.layers:
        counts_sp = adata.layers["counts"]
        lib_size = np.asarray(counts_sp.sum(axis=1)).ravel().astype(np.float32)
        if load_counts:
            counts_out = _to_dense_f32(counts_sp)
    else:
        lib_size = np.expm1(x_log1p).sum(axis=1).astype(np.float32)

    if split_mode == "donor":
        donors = np.asarray(labels_df["donor"].astype(str).tolist(), dtype=np.str_)
        split = np.full(len(donors), "train", dtype=object)
        split[donors == "1039"] = "validation"
        split[np.isin(donors, ["101", "107"])] = "test"
        split = np.asarray(split, dtype=np.str_)
    elif split_mode == "unseen_combo":
        pk = np.asarray(labels_df["pert_kind"].astype(str).tolist(), dtype=np.str_)
        combo_types = np.sort(np.unique(y_all[pk == "combo"]))
        perm = np.random.default_rng(2026).permutation(combo_types)
        va_combos = set(perm[:15].tolist())
        te_combos = set(perm[15:50].tolist())
        split = np.full(len(y_all), "train", dtype=object)
        split[np.isin(y_all, list(va_combos))] = "validation"
        split[np.isin(y_all, list(te_combos))] = "test"
        split = np.asarray(split, dtype=np.str_)
    else:
        sm = pd.read_csv(ds_dir / "split_manifest.csv")
        if sm["cell_id"].astype(str).tolist() != cell_ids.tolist():
            sm = sm.set_index("cell_id").loc[cell_ids].reset_index()
        split = np.asarray(sm["split"].astype(str).tolist(), dtype=np.str_)

    batch_key = np.asarray(labels_df["donor"].astype(str).tolist(), dtype=np.str_) if "donor" in labels_df else None
    stim = np.asarray(labels_df["stim"].astype(str).tolist(), dtype=np.str_) if "stim" in labels_df else None
    dpt = np.asarray(labels_df["dpt_pseudotime"].values, dtype=np.float32) if "dpt_pseudotime" in labels_df else None

    out = {
        "name": name,
        "base_name": base_name,
        "x_log1p": x_log1p,
        "y_all": y_all,
        "gene_names": gene_names,
        "cell_ids": cell_ids,
        "lib_size": lib_size,
        "split": split,
        "batch_key": batch_key,
        "stim": stim,
        "dpt_pseudotime": dpt,
        "labels_df": labels_df,
    }
    if counts_out is not None:
        out["counts"] = counts_out
    return out


def load_kang_doublets() -> dict:
    ad_dbl = ad.read_h5ad(DATA_DIR / "kang2018" / "doublets.h5ad")
    return {"x_log1p": _to_dense_f32(ad_dbl.X), "gene_names": np.asarray(ad_dbl.var_names.astype(str).tolist(), dtype=np.str_)}


if __name__ == "__main__":
    prepare_trajectory_datasets()
    for nm in ("paul15", "pancreas", "bonemarrow", "baron2016", "hca", "kang2018", "kang2018_donor", "norman2019", "norman2019_unseen_combo", "pbmc68k"):
        ds = load_real_dataset(nm)
        tr = ds["split"] == "train"
        va = ds["split"] == "validation"
        te = ds["split"] == "test"
        print(f"[Real:{nm}] shape={ds['x_log1p'].shape}, tr/va/te={tr.sum()}/{va.sum()}/{te.sum()}, dpt={'yes' if ds['dpt_pseudotime'] is not None else 'no'}")
    for snm in ("sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"):
        s = generate_manifold_sim(snm, seed=100)
        g = build_train_cell_graph(s["x_tr"])
        print(f"[Sim:{snm}] tr={s['x_tr'].shape}, va={s['x_va'].shape}, te={s['x_te'].shape}, zero_frac={s['zero_frac']}, d_hat_mean={g['d_hat'].mean():.4f}")
