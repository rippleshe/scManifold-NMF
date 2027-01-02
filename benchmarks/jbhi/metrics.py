"""Statistically rigorous dual-axis C (continuous manifold) + H (gene program) evaluation metrics.

Key guarantees:
  1. Cell-axis local + global geometry: HVG 15-NN overlap (recall/extrusions), Trustworthiness
     (Venna & Kaski 2006, precision/intrusions), multi-scale k-NN (Lee & Verleysen 2009),
     Dijkstra geodesic Pearson r + Spearman rho (Tenenbaum et al. 2000; explicit max_sub=1500
     subsampling record).
  2. External developmental-time extrapolation: train-fitted 15-NN regression + train-fitted
     RidgeCV linear probe, with stratified test-cell bootstrap 95% CIs (reflecting finite-sample
     test sampling uncertainty, NOT cross-donor biological replicates).
  3. Synthetic subspace recovery (zero leakage, bit-for-bit aligned with locked baselines):
     - Subspace R^2: RidgeCV fitted strictly on training split (z_tr -> c_star_tr) and evaluated
       on unseen test split (z_te -> c_star_te) via uniform-average multi-output R^2.
     - Subspace CCA: exact SVD principal-angle canonical correlation (Bjorck & Golub 1973;
       Raghu et al. 2017) quantifying post-hoc geometric subspace alignment on test cells.
  4. Gene-axis identifiability & enrichment:
     - Cross-seed Hungarian-matched Jaccard across K in {20, 50, 100} and cosine stability.
     - Continuous canonical marker specificity: dominant-program share and Yanai (2005) Tau index
       averaged across all 5 seeds (replacing hard Top-30 1-to-1 hit counts).
     - Unified fixed-denominator BH-FDR across pooled pathway libraries (GO-BP + Reactome +
       Hallmark, M = K * sum(|DB|)) with Odds Ratio >= 2.0 effect-size filtering, Enrichment Map
       overlap collapse (>= 0.50 Szymkiewicz-Simpson, Merico et al. 2010), and enriched-program
       coverage fraction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path
from scipy.stats import hypergeom, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.manifold import trustworthiness
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from statsmodels.stats.multitest import multipletests

from .normalization import l1_normalize_ch

from .data import PRIORS_DIR

DEV = "cuda" if torch.cuda.is_available() else "cpu"

CANONICAL_MARKERS: dict[str, tuple[str, ...]] = {
    "pancreas": ("Neurog3", "Pdx1", "Ins1", "Ins2", "Gcg", "Sst", "Ghrl", "Top2a", "Mki67", "Sox9"),
    "paul15": ("Gata1", "Klf1", "Car2", "Cebpa", "Mpo", "Elane", "Irf8", "Prss34", "Gata2", "Pf4"),
    "embryoid_body": (
        "POU5F1", "NANOG", "MKI67", "SOX2", "PAX6", "SOX10", "MPZ",
        "SOX17", "FOXA2", "T", "HAND1", "KDR", "CDH5", "TNNT2",
    ),
}


def demap_score(
    ref_coords: np.ndarray,
    emb_coords: np.ndarray,
    k: int = 15,
    max_sub: int = 1500,
    seed: int = 42,
) -> float:
    """DEMaP (Denoised Embedding Manifold Preservation; Moon et al., Nature Biotechnology 2019).

    Computes the Spearman rank correlation between pairwise Euclidean distances in the learned
    embedding and shortest-path geodesic distances on the reference manifold k-NN graph.
    """
    ev = CachedManifoldEvaluator(ref_coords, k_nbr=k, max_sub=max_sub, seed=seed)
    return float(ev.evaluate(emb_coords, compute_trust=False, compute_spearman=True, compute_multi_k=False)["geodesic_spearman"])


def row_l2(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def hvg_cosine_ref(x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """PCA-free full-2000-HVG gene-centered unit-sphere cosine reference (train mean only)."""
    mu = x_train.mean(axis=0, keepdims=True)
    xc = x_test - mu
    return (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def reference_pca_coords(x_train: np.ndarray, x_test: np.ndarray, n_pcs: int = 30, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    n_comp = min(n_pcs, x_train.shape[0] - 1, x_train.shape[1] - 1)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    z_tr = row_l2(pca.fit_transform(x_train).astype(np.float32))
    z_te = row_l2(pca.transform(x_test).astype(np.float32))
    return z_tr, z_te


def cosine_matrix(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    return (row_l2(ha) @ row_l2(hb).T).astype(np.float32)


class CachedManifoldEvaluator:
    """Pre-caches reference kNN + Dijkstra geodesic matrix once per dataset/seed for exact fast scoring."""

    def __init__(
        self,
        ref_coords: np.ndarray,
        t_ref: np.ndarray | None = None,
        labels_ref: np.ndarray | None = None,
        theta_ref: np.ndarray | None = None,
        k_nbr: int = 15,
        max_sub: int = 1500,
        seed: int = 42,
        multi_ks: tuple[int, ...] = (5, 15, 30, 50),
    ) -> None:
        n = len(ref_coords)
        if n > max_sub:
            self.idx = np.random.default_rng(seed).choice(n, size=max_sub, replace=False)
            self.r_sub = ref_coords[self.idx]
            self.t_sub = t_ref[self.idx] if t_ref is not None else None
            self.lbl_sub = labels_ref[self.idx] if labels_ref is not None else None
            self.th_sub = theta_ref[self.idx] if theta_ref is not None else None
        else:
            self.idx = None
            self.r_sub = ref_coords
            self.t_sub = t_ref
            self.lbl_sub = labels_ref
            self.th_sub = theta_ref

        self.m = len(self.r_sub)
        self.k_eff = min(k_nbr, max(2, self.m - 2))
        self.multi_ks = tuple(k for k in multi_ks if k < self.m - 1)
        k_max = max(self.k_eff, max(self.multi_ks) if self.multi_ks else self.k_eff)

        d_ref_all, i_ref_all = NearestNeighbors(
            n_neighbors=k_max + 1, metric="euclidean", n_jobs=1
        ).fit(self.r_sub).kneighbors(self.r_sub)
        self.ref_sets = [set(row.tolist()) for row in i_ref_all[:, 1 : self.k_eff + 1]]
        self.ref_sets_multi = {
            k: [set(row.tolist()) for row in i_ref_all[:, 1 : k + 1]] for k in self.multi_ks
        }

        d_ref = d_ref_all[:, 1 : self.k_eff + 1]
        i_ref = i_ref_all[:, 1 : self.k_eff + 1]
        rows = np.repeat(np.arange(self.m), self.k_eff)
        g_sp = sparse.csr_matrix((np.maximum(d_ref.ravel(), 1e-6), (rows, i_ref.ravel())), shape=(self.m, self.m))
        g_sp = 0.5 * (g_sp + g_sp.T)
        geo_d = shortest_path(g_sp, directed=False)
        self.iu = np.triu_indices(self.m, k=1)
        gd_vec = geo_d[self.iu]
        self.fin = np.isfinite(gd_vec)
        self.connected_frac = float(self.fin.mean()) if len(gd_vec) else 1.0
        self.gd_fin = gd_vec[self.fin].astype(np.float32)
        self.gd_c = self.gd_fin - (float(self.gd_fin.mean()) if len(self.gd_fin) else 0.0)
        self.gd_norm = float(np.linalg.norm(self.gd_c))

        # Precompute rank vector of gd_fin once for fast Spearman geodesic correlation
        if len(self.gd_fin) > 10:
            order = np.argsort(self.gd_fin, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float32)
            ranks[order] = np.arange(len(self.gd_fin), dtype=np.float32)
            self.gd_rank_c = ranks - ranks.mean()
            self.gd_rank_norm = float(np.linalg.norm(self.gd_rank_c))
        else:
            self.gd_rank_c = np.array([], dtype=np.float32)
            self.gd_rank_norm = 0.0

    @torch.no_grad()
    def evaluate(
        self,
        c_repr: np.ndarray,
        compute_trust: bool = True,
        compute_spearman: bool = True,
        compute_multi_k: bool = False,
    ) -> dict:
        c_sub = c_repr[self.idx] if self.idx is not None else c_repr
        ct = torch.as_tensor(c_sub, dtype=torch.float32, device=DEV)
        dmat = torch.cdist(ct, ct, p=2.0)
        k_max = max(self.k_eff, max(self.multi_ks) if (compute_multi_k and self.multi_ks) else self.k_eff)
        d_c_t, i_c_t = torch.topk(dmat, k=k_max + 1, dim=1, largest=False)
        i_c_all = i_c_t[:, 1:].cpu().numpy()
        i_c = i_c_all[:, : self.k_eff]
        d_c = d_c_t[:, 1 : self.k_eff + 1].cpu().numpy()

        knn_pres = float(
            np.mean([len(rs & set(row.tolist())) / float(self.k_eff) for rs, row in zip(self.ref_sets, i_c)])
        )
        trust = float(trustworthiness(self.r_sub, c_sub, n_neighbors=self.k_eff)) if compute_trust else float("nan")

        dmat_np = dmat.cpu().numpy()
        cd_fin = dmat_np[self.iu][self.fin]
        geodesic_r = 0.0
        geodesic_spearman = float("nan")
        if len(cd_fin) > 10 and self.gd_norm > 1e-9:
            cd_c = cd_fin - cd_fin.mean()
            cd_norm = float(np.linalg.norm(cd_c))
            geodesic_r = float(np.dot(self.gd_c, cd_c) / (self.gd_norm * cd_norm)) if cd_norm > 1e-9 else 0.0
            if compute_spearman and self.gd_rank_norm > 1e-9:
                c_ord = np.argsort(cd_fin, kind="mergesort")
                c_rk = np.empty_like(c_ord, dtype=np.float32)
                c_rk[c_ord] = np.arange(len(cd_fin), dtype=np.float32)
                c_rk_c = c_rk - c_rk.mean()
                c_rk_norm = float(np.linalg.norm(c_rk_c))
                geodesic_spearman = (
                    float(np.dot(self.gd_rank_c, c_rk_c) / (self.gd_rank_norm * c_rk_norm))
                    if c_rk_norm > 1e-9
                    else 0.0
                )

        knn_t_r2, c_dpt_rho = float("nan"), float("nan")
        if self.t_sub is not None and np.var(self.t_sub) > 1e-10:
            t_nbr_pred = self.t_sub[i_c].mean(axis=1)
            knn_t_r2 = float(1.0 - np.mean((self.t_sub - t_nbr_pred) ** 2) / np.var(self.t_sub))
            rows = np.repeat(np.arange(self.m), self.k_eff)
            gc_sp = sparse.csr_matrix((np.maximum(d_c.ravel(), 1e-6), (rows, i_c.ravel())), shape=(self.m, self.m))
            gc_sp = 0.5 * (gc_sp + gc_sp.T)
            roots = np.argsort(self.t_sub)[: min(5, self.m)]
            d_mat = shortest_path(gc_sp, directed=False, indices=roots)
            rhos = []
            for r_row in np.atleast_2d(d_mat):
                fin_d = np.isfinite(r_row)
                if fin_d.sum() > 20 and np.std(r_row[fin_d]) > 1e-9:
                    rhos.append(float(abs(spearmanr(self.t_sub[fin_d], r_row[fin_d]).statistic)))
            if rhos:
                c_dpt_rho = float(np.median(rhos))

        out = {
            "n_eval_cells": self.m,
            "connected_frac": round(self.connected_frac, 4),
            "knn_pres": round(knn_pres, 4),
            "trust": round(trust, 4) if np.isfinite(trust) else float("nan"),
            "geodesic_r": round(geodesic_r, 4),
            "geodesic_spearman": round(geodesic_spearman, 4) if np.isfinite(geodesic_spearman) else float("nan"),
            "knn_t_r2": round(knn_t_r2, 4) if np.isfinite(knn_t_r2) else float("nan"),
            "c_dpt_rho": round(c_dpt_rho, 4) if np.isfinite(c_dpt_rho) else float("nan"),
        }
        if compute_multi_k:
            for k in self.multi_ks:
                ov_k = float(
                    np.mean(
                        [len(rs & set(row.tolist())) / float(k) for rs, row in zip(self.ref_sets_multi[k], i_c_all[:, :k])]
                    )
                )
                out[f"knn_{k}"] = round(ov_k, 4)
        return out


class CachedDiffusionEvaluator:
    """Orthogonal PCA-30 PHATE diffusion-potential geometry evaluator (Moon et al., Nat. Biotechnol. 2019).

    Differs from training cosine alignment in all three components:
      1. Feature space: train-fitted PCA-30 (instead of 2,000-HVG gene-centered cosine space).
      2. Similarity kernel: dense adaptive Gaussian kernel (k=5, alpha=40.0, PHATE default decay, no hard 15-NN edge cutoff).
      3. Global operator: multi-step Markov diffusion potential -log(P^{t*}) with automatic von Neumann
         entropy knee selection for t* (instead of Dijkstra shortest paths).
    """

    def __init__(
        self,
        x_train: np.ndarray,
        x_test: np.ndarray,
        n_pcs: int = 30,
        k_decay: int = 5,
        alpha: float = 40.0,
        t_max: int = 30,
        max_sub: int = 1500,
        seed: int = 42,
    ) -> None:
        n_te = len(x_test)
        if n_te > max_sub:
            self.idx = np.random.default_rng(seed).choice(n_te, size=max_sub, replace=False)
            x_sub = x_test[self.idx]
        else:
            self.idx = None
            x_sub = x_test

        self.m = len(x_sub)
        n_comp = min(int(n_pcs), x_train.shape[0] - 1, x_train.shape[1] - 1)
        pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed).fit(x_train)
        z = pca.transform(x_sub).astype(np.float64)

        # Pairwise Euclidean distances in PCA-30 space
        sq = np.sum(z * z, axis=1, keepdims=True)
        d_mat = np.sqrt(np.maximum(sq + sq.T - 2.0 * (z @ z.T), 0.0))
        np.fill_diagonal(d_mat, 0.0)

        # Adaptive bandwidth sigma_k(i) = distance to k_decay-th nearest neighbor
        k_eff = min(int(k_decay), max(2, self.m - 2))
        sigma = np.maximum(np.partition(d_mat, k_eff, axis=1)[:, k_eff], 1e-8)
        k_dir = np.exp(-np.power(d_mat / sigma[:, None], float(alpha)))
        k_sym = 0.5 * (k_dir + k_dir.T)
        deg = np.maximum(k_sym.sum(axis=1), 1e-12)
        p_mat = k_sym / deg[:, None]

        # Automatic diffusion time t* via von Neumann entropy knee (Moon et al., 2019)
        inv_sqrt_d = 1.0 / np.sqrt(deg)
        s_sym = (k_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        eigvals = np.abs(np.linalg.eigvalsh(s_sym))
        eigvals = eigvals[eigvals > 1e-12]
        t_grid = np.arange(1, int(t_max) + 1, dtype=np.float64)
        vne = np.empty(len(t_grid), dtype=np.float64)
        for ti, tv in enumerate(t_grid):
            p_eig = np.power(eigvals, 2.0 * tv)
            p_eig /= max(float(p_eig.sum()), 1e-15)
            vne[ti] = float(-np.sum(p_eig * np.log(np.maximum(p_eig, 1e-15))))

        # Perpendicular knee distance on normalized (t, VNE) curve
        x_n = (t_grid - t_grid[0]) / max(float(t_grid[-1] - t_grid[0]), 1e-12)
        y_n = (vne - vne[-1]) / max(float(vne[0] - vne[-1]), 1e-12)
        line_vec = np.array([x_n[-1] - x_n[0], y_n[-1] - y_n[0]])
        line_len = max(float(np.linalg.norm(line_vec)), 1e-12)
        pts = np.stack([x_n - x_n[0], y_n - y_n[0]], axis=1)
        perp = np.abs(pts[:, 0] * line_vec[1] - pts[:, 1] * line_vec[0]) / line_len
        self.t_opt = int(max(2, t_grid[int(np.argmax(perp))]))

        # Multi-step Markov transition and diffusion potential distance matrix
        p_t = np.linalg.matrix_power(p_mat, self.t_opt)
        u_pot = -np.log(np.maximum(p_t, 1e-7))
        sq_u = np.sum(u_pot * u_pot, axis=1, keepdims=True)
        d_pot = np.sqrt(np.maximum(sq_u + sq_u.T - 2.0 * (u_pot @ u_pot.T), 0.0))

        self.iu = np.triu_indices(self.m, k=1)
        self.dp_vec = d_pot[self.iu].astype(np.float32)
        self.dp_c = self.dp_vec - float(self.dp_vec.mean())
        self.dp_norm = float(np.linalg.norm(self.dp_c))

        order = np.argsort(self.dp_vec, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float32)
        ranks[order] = np.arange(len(self.dp_vec), dtype=np.float32)
        self.dp_rank_c = ranks - float(ranks.mean())
        self.dp_rank_norm = float(np.linalg.norm(self.dp_rank_c))

    @torch.no_grad()
    def evaluate(self, c_repr: np.ndarray) -> dict:
        c_sub = c_repr[self.idx] if self.idx is not None else c_repr
        ct = torch.as_tensor(c_sub, dtype=torch.float32, device=DEV)
        d_lat = torch.cdist(ct, ct, p=2.0).cpu().numpy()[self.iu]

        dl_c = d_lat - float(d_lat.mean())
        dl_norm = float(np.linalg.norm(dl_c))
        diff_r = float(np.dot(self.dp_c, dl_c) / (self.dp_norm * dl_norm)) if dl_norm > 1e-9 else 0.0

        ord_l = np.argsort(d_lat, kind="mergesort")
        rk_l = np.empty_like(ord_l, dtype=np.float32)
        rk_l[ord_l] = np.arange(len(d_lat), dtype=np.float32)
        rk_l_c = rk_l - float(rk_l.mean())
        rk_l_norm = float(np.linalg.norm(rk_l_c))
        diff_sp = float(np.dot(self.dp_rank_c, rk_l_c) / (self.dp_rank_norm * rk_l_norm)) if rk_l_norm > 1e-9 else 0.0
        return {
            "n_eval_cells": self.m,
            "t_opt": self.t_opt,
            "diff_demap": round(diff_sp, 4),
            "diff_pearson": round(diff_r, 4),
        }


def diffusion_potential_demap(
    x_train: np.ndarray,
    x_test: np.ndarray,
    emb_coords: np.ndarray,
    n_pcs: int = 30,
    k_decay: int = 5,
    alpha: float = 40.0,
    t_max: int = 30,
    max_sub: int = 1500,
    seed: int = 42,
) -> float:
    """Compute orthogonal PCA-30 PHATE diffusion-potential Spearman correlation (Diff-DEMaP)."""
    ev = CachedDiffusionEvaluator(
        x_train, x_test, n_pcs=n_pcs, k_decay=k_decay, alpha=alpha, t_max=t_max, max_sub=max_sub, seed=seed
    )
    return float(ev.evaluate(emb_coords)["diff_demap"])


def evaluate_oos_transfer(
    c_tr_repr: np.ndarray,
    c_te_repr: np.ndarray,
    t_tr: np.ndarray | None = None,
    t_te: np.ndarray | None = None,
    y_tr: np.ndarray | None = None,
    y_te: np.ndarray | None = None,
    theta_tr: np.ndarray | None = None,
    theta_te: np.ndarray | None = None,
) -> dict:
    out: dict[str, float] = {}
    if t_tr is not None and t_te is not None:
        nn = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(c_tr_repr)
        _, idx = nn.kneighbors(c_te_repr)
        t_pred = t_tr[idx].mean(axis=1)
        out["oos_t_rho"] = round(float(abs(spearmanr(t_te, t_pred).statistic)), 4)
        out["oos_t_r2"] = round(float(1.0 - np.mean((t_te - t_pred) ** 2) / max(np.var(t_te), 1e-10)), 4)
    if theta_tr is not None and theta_te is not None:
        y_sc_tr = np.column_stack([np.cos(theta_tr), np.sin(theta_tr)])
        pred_sc = row_l2(Ridge(alpha=1.0).fit(c_tr_repr, y_sc_tr).predict(c_te_repr))
        true_sc = np.column_stack([np.cos(theta_te), np.sin(theta_te)])
        out["oos_circle_cos"] = round(float(np.mean(np.sum(pred_sc * true_sc, axis=1))), 4)
    if y_tr is not None and y_te is not None and len(np.unique(y_tr)) > 1:
        clf = KNeighborsClassifier(n_neighbors=15).fit(c_tr_repr, y_tr)
        yp = clf.predict(c_te_repr)
        out["oos_knn_acc"] = round(float(accuracy_score(y_te, yp)), 4)
        out["oos_macro_f1"] = round(float(f1_score(y_te, yp, average="macro", zero_division=0)), 4)
    return out


def stratified_bootstrap_r2(
    c_tr_repr: np.ndarray,
    c_te_repr: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    strata_te: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Held-out 15-NN extrapolation with stratified test-cell bootstrap 95% CI.

    Resamples test cells with replacement within each stratum (stage or cell type) so the
    response support is preserved. Captures finite-test-cell sampling uncertainty only,
    NOT cross-donor or cross-embryo biological replicate variance.
    """
    nn = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(c_tr_repr)
    _, idx = nn.kneighbors(c_te_repr)
    pred = y_tr[idx].mean(axis=1)
    y = np.asarray(y_te, dtype=np.float64)
    se = (y - pred) ** 2
    r2_pt = 1.0 - float(np.mean(se) / max(float(np.var(y)), 1e-10))
    rho_pt = float(spearmanr(y, pred).statistic)
    mae_pt = float(np.mean(np.abs(y - pred)))

    uniq_s = np.unique(strata_te)
    s_groups = [np.where(strata_te == s)[0] for s in uniq_s]
    rng = np.random.default_rng(seed)
    boot_r2 = []
    for _ in range(n_boot):
        b_idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in s_groups])
        v_b = float(np.var(y[b_idx]))
        if v_b > 1e-10:
            boot_r2.append(1.0 - float(np.mean(se[b_idx]) / v_b))
    ci_lo, ci_hi = (
        (float(np.quantile(boot_r2, 0.025)), float(np.quantile(boot_r2, 0.975))) if boot_r2 else (r2_pt, r2_pt)
    )
    return {
        "r2": round(r2_pt, 4),
        "spearman_rho": round(rho_pt, 4),
        "mae": round(mae_pt, 4),
        "strat_ci_lo": round(ci_lo, 4),
        "strat_ci_hi": round(ci_hi, 4),
    }


def linear_ridge_probe_r2(
    c_tr_repr: np.ndarray,
    c_te_repr: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
) -> dict:
    """Strict train-fitted RidgeCV linear probe for unseen-cell continuous target extrapolation."""
    reg = RidgeCV(alphas=np.logspace(-3, 2, 11), fit_intercept=True)
    reg.fit(np.asarray(c_tr_repr, dtype=np.float64), np.asarray(y_tr, dtype=np.float64))
    pred = reg.predict(np.asarray(c_te_repr, dtype=np.float64))
    y = np.asarray(y_te, dtype=np.float64)
    r2_pt = float(r2_score(y, pred))
    mae_pt = float(np.mean(np.abs(y - pred)))
    rho_pt = float(spearmanr(y, pred).statistic)
    return {
        "ridge_r2": round(r2_pt, 4),
        "ridge_mae": round(mae_pt, 4),
        "ridge_spearman": round(rho_pt, 4),
    }


# Backward-compatible alias pointing to statistically valid stratified bootstrap
cluster_block_bootstrap_r2 = stratified_bootstrap_r2


def h_intrinsic_summary(h_bar: np.ndarray, gene_names: np.ndarray) -> dict:
    k_prog, n_genes = h_bar.shape
    sim = cosine_matrix(h_bar, h_bar)
    off = ~np.eye(k_prog, dtype=bool)
    off_cos = float(np.abs(sim[off]).mean()) if k_prog > 1 else 0.0
    l1 = np.abs(h_bar).sum(axis=1)
    l2 = np.maximum(np.linalg.norm(h_bar, axis=1), 1e-12)
    hoyer = float(np.mean((np.sqrt(n_genes) - (l1 / l2)) / max(np.sqrt(n_genes) - 1.0, 1.0)))
    upper = [str(g).upper() for g in gene_names]
    is_hk = np.asarray([gn.startswith(("MT-", "RPL", "RPS")) for gn in upper], dtype=bool)
    freq: dict[int, int] = {}
    for p in range(k_prog):
        for gi in np.argsort(h_bar[p])[-50:].tolist():
            freq[gi] = freq.get(gi, 0) + 1
    hk_ge4 = sum(1 for gi, cnt in freq.items() if cnt >= 4 and is_hk[gi])
    return {"offdiag_cos": round(off_cos, 4), "hoyer": round(hoyer, 4), "hk_contam_ge4": int(hk_ge4)}


def marker_specificity_continuous(h_bar: np.ndarray, gene_names: np.ndarray, dataset_name: str) -> dict:
    """Threshold-free continuous canonical marker specificity across K programs.

    Computes:
      - mean_max_share: mean across curated markers of max_k H_{kg} / sum_l H_{lg}
      - mean_tau: Yanai et al. (2005, Bioinformatics) Tau specificity index in [0, 1]
      - median_rank_pct: median within-dominant-program gene-rank percentile in [0, 1]
    """
    markers = CANONICAL_MARKERS.get(dataset_name, ())
    if not markers:
        return {}
    g_map = {str(g).upper(): i for i, g in enumerate(gene_names)}
    k_prog, n_genes = h_bar.shape
    present = [g_map[m.upper()] for m in markers if m.upper() in g_map]
    if not present:
        return {}

    shares, taus, rank_pcts = [], [], []
    for gi in present:
        col = np.maximum(h_bar[:, gi].astype(np.float64), 0.0)
        c_max = float(col.max())
        c_sum = float(col.sum())
        shares.append(c_max / max(c_sum, 1e-12))
        if k_prog > 1 and c_max > 1e-12:
            taus.append(float(np.sum(1.0 - col / c_max) / float(k_prog - 1)))
        else:
            taus.append(0.0)
        p_dom = int(np.argmax(col))
        row_p = h_bar[p_dom]
        # Fraction of genes strictly below or equal to marker weight in its dominant program
        rank_pcts.append(float(np.mean(row_p <= row_p[gi])))

    return {
        "markers_found": len(present),
        "mean_max_share": round(float(np.mean(shares)), 4),
        "mean_tau": round(float(np.mean(taus)), 4),
        "median_rank_pct": round(float(np.median(rank_pcts)), 4),
    }


def _svd_mean_canonical_corr(z_mat: np.ndarray, c_mat: np.ndarray) -> float:
    """Exact SVD principal-angle mean canonical correlation (Bjorck & Golub 1973; Raghu et al. 2017)."""

    def _orth_basis(mat: np.ndarray) -> np.ndarray:
        xc = np.asarray(mat, dtype=np.float64) - np.asarray(mat, dtype=np.float64).mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(xc, full_matrices=False)
        keep = s > max(1e-8 * float(s[0]) if len(s) else 0.0, 1e-10)
        return u[:, keep]

    qz = _orth_basis(z_mat)
    qc = _orth_basis(c_mat)
    k_eff = min(qz.shape[1], qc.shape[1], c_mat.shape[1])
    if k_eff <= 0:
        return 0.0
    sv = np.clip(np.linalg.svd(qz.T @ qc, compute_uv=False), 0.0, 1.0)
    return float(np.mean(sv[:k_eff]))


def align_and_score_synthetic(
    c_tr: np.ndarray,
    c_te: np.ndarray,
    h_est: np.ndarray,
    c_star_tr: np.ndarray,
    c_star_te: np.ndarray,
    h_star: np.ndarray,
) -> dict:
    """Zero-leakage synthetic dictionary & rotation-invariant subspace recovery.

    Bit-for-bit identical to locked baseline evaluator:
      - Dictionary H*: Hungarian cosine matching on L1-normalized rows -> cos_mean, cos_min,
        cos_median, dead_factors, plus multi-threshold recovery indicators tau in {0.70..0.90}.
      - Subspace R^2: RidgeCV(alphas=10^-3..10^2) fitted STRICTLY on (c_bar_tr -> c_star_tr),
        evaluated on unseen (c_bar_te -> c_star_te) via uniform-average R^2.
      - Subspace CCA: post-hoc SVD principal-angle canonical correlation on (c_bar_te, c_star_te).
    """
    c_bar_tr, h_bar, dead = l1_normalize_ch(c_tr, h_est)
    c_bar_te, _, _ = l1_normalize_ch(c_te, h_est)
    c_ref_tr, h_ref, _ = l1_normalize_ch(c_star_tr, h_star)
    c_ref_te, _, _ = l1_normalize_ch(c_star_te, h_star)

    sim = cosine_matrix(h_ref, h_bar)
    ri, ci = linear_sum_assignment(-sim)
    perm = ci[np.argsort(ri)]
    h_al = h_bar[perm]
    diag_cos = np.diag(cosine_matrix(h_ref, h_al))
    cos_min = float(diag_cos.min())

    # 1. Strict held-out multi-output RidgeCV R^2 (fitted strictly on training split)
    reg = RidgeCV(alphas=np.logspace(-3, 2, 11), fit_intercept=True)
    reg.fit(c_bar_tr.astype(np.float64), c_ref_tr.astype(np.float64))
    c_pred_te = reg.predict(c_bar_te.astype(np.float64))
    sub_r2 = float(r2_score(c_ref_te.astype(np.float64), c_pred_te, multioutput="uniform_average"))

    # 2. Post-hoc SVD principal-angle canonical correlation (geometric subspace alignment)
    sub_cca = _svd_mean_canonical_corr(c_bar_te, c_ref_te)

    out = {
        "cos_mean": round(float(diag_cos.mean()), 4),
        "cos_median": round(float(np.median(diag_cos)), 4),
        "cos_min": round(cos_min, 4),
        "dead_factors": int(dead),
        "subspace_r2_c": round(sub_r2, 4),
        "subspace_cca_c": round(sub_cca, 4),
    }
    # Multi-threshold recovery indicators for supplementary sensitivity curve (operational diagnostic)
    for tau_pct in (70, 75, 80, 85, 90):
        out[f"rec_ge_{tau_pct}"] = int(cos_min >= (tau_pct / 100.0) and dead == 0)
    return out


def stability_multik(h_runs: list[np.ndarray], ks: tuple[int, ...] = (20, 50, 100)) -> dict:
    """Pairwise cross-seed Hungarian-matched cosine stability and Top-K Jaccard across K in ks."""
    if len(h_runs) < 2:
        out = {"cos_stab": float("nan")}
        for k in ks:
            out[f"j{k}"] = float("nan")
        return out
    h_norms = [l1_normalize_ch(np.ones((1, h.shape[0]), dtype=np.float32), h)[1] for h in h_runs]
    k_prog, n_genes = h_norms[0].shape
    cos_vals: list[float] = []
    j_map: dict[int, list[float]] = {k: [] for k in ks}
    for i in range(len(h_norms)):
        for j in range(i + 1, len(h_norms)):
            sim = cosine_matrix(h_norms[i], h_norms[j])
            ri, ci = linear_sum_assignment(-sim)
            order = ci[np.argsort(ri)]
            cos_vals.append(float(np.mean(np.diag(sim[:, order]))))
            for k in ks:
                k_eff = min(int(k), n_genes)
                for p in range(k_prog):
                    sa = set(np.argsort(h_norms[i][p])[-k_eff:].tolist())
                    sb = set(np.argsort(h_norms[j][order[p]])[-k_eff:].tolist())
                    j_map[k].append(len(sa & sb) / max(len(sa | sb), 1))
    out = {"cos_stab": round(float(np.mean(cos_vals)), 4)}
    for k in ks:
        out[f"j{k}"] = round(float(np.mean(j_map[k])), 4)
    return out


def stability_j50(h_runs: list[np.ndarray]) -> dict:
    res = stability_multik(h_runs, ks=(20, 50, 100))
    return res


def stability_signed_multik(w_runs: list[np.ndarray], ks: tuple[int, ...] = (20, 50, 100)) -> dict:
    """Sign-invariant cross-seed Hungarian stability for signed linear decoders (LDVAE/PCA).

    Matches latent programs across seeds by |cos(w_a, w_b)| and aligns factor polarity before
    evaluating top-K overlap on both absolute loadings |w| (j50_abs) and sign-aligned positive
    poles (j50_pos), eliminating artificial penalties from latent sign flips.
    """
    if len(w_runs) < 2:
        out = {"cos_stab": float("nan"), "j50_pos": float("nan")}
        for k in ks:
            out[f"j{k}"] = float("nan")
        return out
    w_unit = []
    for w in w_runs:
        wf = np.asarray(w, dtype=np.float64)
        w_unit.append(wf / np.maximum(np.linalg.norm(wf, axis=1, keepdims=True), 1e-12))
    k_prog, n_genes = w_unit[0].shape
    cos_vals: list[float] = []
    j_abs: dict[int, list[float]] = {k: [] for k in ks}
    j_pos50: list[float] = []
    for i in range(len(w_unit)):
        for j in range(i + 1, len(w_unit)):
            sim = w_unit[i] @ w_unit[j].T
            ri, ci = linear_sum_assignment(-np.abs(sim))
            order = ci[np.argsort(ri)]
            diag_s = np.diag(sim[:, order])
            cos_vals.append(float(np.mean(np.abs(diag_s))))
            for p in range(k_prog):
                sgn = 1.0 if diag_s[p] >= 0.0 else -1.0
                wa, wb = w_unit[i][p], sgn * w_unit[j][order[p]]
                for k in ks:
                    k_eff = min(int(k), n_genes)
                    sa = set(np.argsort(np.abs(wa))[-k_eff:].tolist())
                    sb = set(np.argsort(np.abs(wb))[-k_eff:].tolist())
                    j_abs[k].append(len(sa & sb) / max(len(sa | sb), 1))
                k50 = min(50, n_genes)
                sa_p = set(np.argsort(wa)[-k50:].tolist())
                sb_p = set(np.argsort(wb)[-k50:].tolist())
                j_pos50.append(len(sa_p & sb_p) / max(len(sa_p | sb_p), 1))
    out = {"cos_stab": round(float(np.mean(cos_vals)), 4), "j50_pos": round(float(np.mean(j_pos50)), 4)}
    for k in ks:
        out[f"j{k}"] = round(float(np.mean(j_abs[k])), 4)
    return out


# Curated mouse -> human canonical ortholog alias table for major many-to-one paralogs
# lost under naive .upper() mapping (pancreatic hormones, hemoglobins, MHC-II, histones).
_MOUSE_TO_HUMAN_ORTHOLOGS: dict[str, str] = {
    "INS1": "INS", "INS2": "INS",
    "HBA-A1": "HBA1", "HBA-A2": "HBA2",
    "HBB-B1": "HBB", "HBB-B2": "HBB", "HBB-BS": "HBB", "HBB-BT": "HBB", "HBB-BH1": "HBG1", "HBB-Y": "HBE1",
    "H2-AA": "HLA-DQA1", "H2-AB1": "HLA-DQB1", "H2-EB1": "HLA-DRB1", "H2-DMA": "HLA-DMA", "H2-DMB1": "HLA-DMB",
    "H2-D1": "HLA-A", "H2-K1": "HLA-B", "H2-Q7": "HLA-C",
    "TRPA1": "TRPA1", "PRSS1": "PRSS1", "PRSS2": "PRSS2", "TRY4": "PRSS1", "TRY5": "PRSS2",
    "CTRB1": "CTRB1", "AMY2A5": "AMY2A", "REG3B": "REG3A", "REG3G": "REG3G",
    "LYZ1": "LYZ", "LYZ2": "LYZ", "CAR1": "CA1", "CAR2": "CA2", "CAR3": "CA3",
    "PRTN3": "PRTN3", "ELANE": "ELANE", "CTSGA": "CTSG", "NGP": "CAMP",
    "S100A8": "S100A8", "S100A9": "S100A9", "CCL3": "CCL3", "CCL4": "CCL4",
    "IFITM1": "IFITM1", "IFITM2": "IFITM2", "IFITM3": "IFITM3",
    "TUBA1A": "TUBA1A", "TUBA1B": "TUBA1B", "TUBB5": "TUBB", "TUBB4B": "TUBB4B",
    "HIST1H2AP": "H2AC20", "HIST1H2BC": "H2BC4", "HIST1H1B": "H1-5", "HIST1H2AE": "H2AC8",
    "CCNB1": "CCNB1", "CCNA2": "CCNA2", "CDK1": "CDK1", "MKI67": "MKI67", "TOP2A": "TOP2A",
    "NEUROG3": "NEUROG3", "PDX1": "PDX1", "SOX9": "SOX9", "GHRL": "GHRL", "GCG": "GCG", "SST": "SST", "PPY": "PPY",
    "GATA1": "GATA1", "GATA2": "GATA2", "KLF1": "KLF1", "CEBPA": "CEBPA", "CEBPE": "CEBPE", "IRF8": "IRF8", "SPI1": "SPI1",
}


def load_pathway_libraries(gene_names: np.ndarray, species: str = "human") -> dict[str, dict[str, set[int]]]:
    """Load offline GMT/TSV gene sets restricted strictly to the 2,000-HVG background universe.

    For human cohorts (``species='human'``), symbols match directly. For mouse cohorts
    (``species='mouse'``), curated many-to-one paralogs (e.g., Ins1/Ins2 -> INS, Hba-a1/Hbb-bs
    -> HBA1/HBB, H2-Aa/Ab1/Eb1 -> HLA-DQA1/DQB1/DRB1, Car1/2 -> CA1/2, Lyz1/2 -> LYZ) are
    mapped explicitly alongside standard 1-to-1 ortholog symbols.
    """
    g_map: dict[str, set[int]] = {}
    for i, g in enumerate(gene_names):
        gu = str(g).upper()
        g_map.setdefault(gu, set()).add(i)
        if species == "mouse" and gu in _MOUSE_TO_HUMAN_ORTHOLOGS:
            g_map.setdefault(_MOUSE_TO_HUMAN_ORTHOLOGS[gu], set()).add(i)

    libs: dict[str, dict[str, set[int]]] = {}
    for db_name, fname in (("GO_BP", "go_bp_2023_human.gmt"), ("Reactome", "reactome_2022_human.gmt")):
        p = PRIORS_DIR / fname
        if p.exists():
            sets: dict[str, set[int]] = {}
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                idx: set[int] = set()
                for g in parts[2:]:
                    gu = g.upper()
                    if gu in g_map:
                        idx.update(g_map[gu])
                if 8 <= len(idx) <= 500:
                    sets[parts[0]] = idx
            libs[db_name] = sets
    hm_path = PRIORS_DIR / "msigdb_hallmark_human.tsv"
    if hm_path.exists():
        df = pd.read_csv(hm_path, sep="\t")
        hm_sets: dict[str, set[int]] = {}
        for src, grp in df.groupby("source"):
            idx_h: set[int] = set()
            for g in grp["target"].tolist():
                gu = str(g).upper()
                if gu in g_map:
                    idx_h.update(g_map[gu])
            if len(idx_h) >= 5:
                hm_sets[str(src)] = idx_h
        libs["Hallmark"] = hm_sets
    return libs


def run_unified_ora(
    h_bar: np.ndarray,
    libs: dict[str, dict[str, set[int]]],
    top_l: int = 50,
    q_thresh: float = 0.05,
    min_or: float = 2.0,
    overlap_collapse_thresh: float = 0.50,
) -> dict:
    """Pooled-family fixed-denominator BH-FDR ORA with OR >= 2.0 & Enrichment-Map redundancy collapse.

    Statistical guardrails:
      1. Fixed background universe = all G=2,000 modeled HVGs.
      2. Single pooled multiple-testing family across all K programs and all three libraries
         (M_total = K * sum_d |DB_d|), preventing cross-library multiplicity inflation.
      3. Effect-size filter (Odds Ratio >= min_or, default 2.0) + overlap >= 2.
      4. Greedy GO-DAG / cross-DB redundancy collapse via Szymkiewicz-Simpson overlap >= 0.50
         (Merico et al. 2010), yielding independent non-redundant functional themes (ora_theme_uniq).
      5. Program coverage fraction (ora_prog_cov): fraction of K programs with >= 1 significant
         effect-size-passing enriched pathway.
    """
    k_prog, n_bg = h_bar.shape
    p_mat = np.zeros((k_prog, n_bg), dtype=np.int32)
    for p_idx in range(k_prog):
        p_mat[p_idx, np.argsort(h_bar[p_idx])[-top_l:]] = 1
    p_sp = sparse.csr_matrix(p_mat)

    all_keys: list[tuple[str, str]] = []
    all_sets: list[set[int]] = []
    indptr, indices, sizes_list = [0], [], []
    for db, terms in libs.items():
        for tn, tset in terms.items():
            all_keys.append((db, tn))
            all_sets.append(tset)
            sizes_list.append(len(tset))
            indices.extend(tset)
            indptr.append(len(indices))

    n_terms_total = len(all_keys)
    if n_terms_total == 0:
        return {"ora_theme_uniq": 0, "ora_prog_cov": 0.0, "ora_or_uniq": 0}

    sizes = np.asarray(sizes_list, dtype=np.int32)
    t_sp = sparse.csr_matrix(
        (np.ones(len(indices), dtype=np.int32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(n_terms_total, n_bg),
    )
    ov_mat = (p_sp @ t_sp.T).toarray()
    p_hits, t_hits = np.where(ov_mat >= 2)
    if not len(p_hits):
        return {"ora_theme_uniq": 0, "ora_prog_cov": 0.0, "ora_or_uniq": 0}

    ovs = ov_mat[p_hits, t_hits].astype(np.int32)
    t_sz = sizes[t_hits]
    pvals = hypergeom.sf(ovs - 1, n_bg, t_sz, top_l)

    # Single pooled fixed-denominator BH-FDR across all K * sum(|DB_d|) hypotheses
    m_total = k_prog * n_terms_total
    full_p = np.ones(m_total, dtype=np.float64)
    full_p[: len(pvals)] = pvals
    qvals = multipletests(full_p, method="fdr_bh")[1][: len(pvals)]

    # Exact 2x2 Odds Ratio: (a * d) / (b * c)
    a = ovs.astype(np.float64)
    b = float(top_l) - a
    c = t_sz.astype(np.float64) - a
    d = float(n_bg) - a - b - c
    denom = b * c
    ors = np.where(denom > 0.0, (a * np.maximum(d, 0.0)) / np.maximum(denom, 1e-12), np.inf)

    keep = np.where((qvals < q_thresh) & (ors >= min_or))[0]
    if not len(keep):
        return {"ora_theme_uniq": 0, "ora_prog_cov": 0.0, "ora_or_uniq": 0}

    enriched_progs = {int(p_hits[idx]) for idx in keep}
    best_by_term: dict[int, float] = {}
    for idx in keep:
        ti = int(t_hits[idx])
        qv = float(qvals[idx])
        if ti not in best_by_term or qv < best_by_term[ti]:
            best_by_term[ti] = qv

    ordered_ti = sorted(best_by_term.keys(), key=lambda ti: (best_by_term[ti], all_keys[ti][0], all_keys[ti][1]))
    rep_sets: list[set[int]] = []
    for ti in ordered_ti:
        gset = all_sets[ti]
        if not any(len(gset & rset) / float(min(len(gset), len(rset))) >= overlap_collapse_thresh for rset in rep_sets):
            rep_sets.append(gset)

    return {
        "ora_theme_uniq": len(rep_sets),
        "ora_prog_cov": round(len(enriched_progs) / float(max(k_prog, 1)), 4),
        "ora_or_uniq": len({all_keys[ti][1] for ti in best_by_term}),
    }


run_fixed_ora_and_themes = run_unified_ora


@torch.no_grad()
def gap_train_cross_demap(
    ref_coords_all: np.ndarray,
    emb_coords_all: np.ndarray,
    gap_mask: np.ndarray,
    k_nbr: int = 15,
    max_tr: int = 800,
    max_gap: int = 400,
    seed: int = 42,
) -> dict:
    """Compute pure Gap-to-Train cross-pair DEMaP (0% Train-Train pairs) plus full/gap-only DEMaP.

    Constructs the reference 15-NN geodesic graph on a balanced union of training and held-out
    gap cells, then evaluates the Spearman correlation strictly across pairs (i in gap, j in train)
    so train-train distances cannot dilute missing-stage extrapolation fidelity.
    """
    gm = np.asarray(gap_mask, dtype=bool)
    tr_idx_all = np.where(~gm)[0]
    gp_idx_all = np.where(gm)[0]
    rng = np.random.default_rng(int(seed))
    tr_sub = rng.choice(tr_idx_all, size=min(int(max_tr), len(tr_idx_all)), replace=False) if len(tr_idx_all) > max_tr else tr_idx_all
    gp_sub = rng.choice(gp_idx_all, size=min(int(max_gap), len(gp_idx_all)), replace=False) if len(gp_idx_all) > max_gap else gp_idx_all
    sub_idx = np.sort(np.concatenate([tr_sub, gp_sub]))
    is_gp = gm[sub_idx]

    r_sub = np.asarray(ref_coords_all[sub_idx], dtype=np.float32)
    c_sub = np.asarray(emb_coords_all[sub_idx], dtype=np.float32)
    m = len(sub_idx)
    k_eff = min(int(k_nbr), max(2, m - 2))

    d_ref, i_ref = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(r_sub).kneighbors(r_sub)
    rows = np.repeat(np.arange(m), k_eff)
    g_sp = sparse.csr_matrix((np.maximum(d_ref[:, 1:].ravel(), 1e-6), (rows, i_ref[:, 1:].ravel())), shape=(m, m))
    g_sp = 0.5 * (g_sp + g_sp.T)
    geo_mat = shortest_path(g_sp, directed=False)

    ct = torch.as_tensor(c_sub, dtype=torch.float32, device=DEV)
    lat_mat = torch.cdist(ct, ct, p=2.0).cpu().numpy()

    iu = np.triu_indices(m, k=1)
    g_vec = geo_mat[iu]
    l_vec = lat_mat[iu]
    fin = np.isfinite(g_vec)
    cross = (is_gp[iu[0]] != is_gp[iu[1]]) & fin
    gp_only = (is_gp[iu[0]] & is_gp[iu[1]]) & fin

    def _sp(mask: np.ndarray) -> float:
        if int(mask.sum()) < 20:
            return float("nan")
        r = float(spearmanr(g_vec[mask], l_vec[mask]).statistic)
        return round(r, 4) if np.isfinite(r) else float("nan")

    return {
        "gap_train_demap": _sp(cross),
        "gap_only_demap": _sp(gp_only),
        "full_balanced_demap": _sp(fin),
        "n_cross_pairs": int(cross.sum()),
    }


def rare_celltype_recall_summary(
    c_tr_repr: np.ndarray,
    c_te_repr: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    y_full_for_freq: np.ndarray | None = None,
    rare_thresh: float = 0.02,
    k_nbr: int = 15,
) -> dict:
    """Evaluate overall and rare (<2% prevalence) cell-type 15-NN recall and Macro-F1."""
    y_tr_s = np.asarray(y_tr, dtype=str)
    y_te_s = np.asarray(y_te, dtype=str)
    y_ref = np.asarray(y_full_for_freq, dtype=str) if y_full_for_freq is not None else np.concatenate([y_tr_s, y_te_s])

    clf = KNeighborsClassifier(n_neighbors=int(k_nbr)).fit(c_tr_repr, y_tr_s)
    y_pred = clf.predict(c_te_repr)

    acc = float(accuracy_score(y_te_s, y_pred))
    macro_f1 = float(f1_score(y_te_s, y_pred, average="macro", zero_division=0))

    uniq, cnts = np.unique(y_ref, return_counts=True)
    freq_map = {str(u): float(c) / float(len(y_ref)) for u, c in zip(uniq, cnts)}
    te_classes = np.unique(y_te_s)
    rare_recalls, rare_f1s, rare_names = [], [], []
    all_recalls = []
    for cls in te_classes:
        m_cls = y_te_s == cls
        rec_c = float(np.mean(y_pred[m_cls] == cls)) if np.any(m_cls) else float("nan")
        f1_c = float(f1_score((y_te_s == cls).astype(int), (y_pred == cls).astype(int), zero_division=0))
        all_recalls.append(rec_c)
        if freq_map.get(str(cls), 1.0) < float(rare_thresh):
            rare_recalls.append(rec_c)
            rare_f1s.append(f1_c)
            rare_names.append(str(cls))

    return {
        "celltype_acc": round(acc, 4),
        "celltype_macro_f1": round(macro_f1, 4),
        "celltype_mean_recall": round(float(np.mean(all_recalls)), 4) if all_recalls else float("nan"),
        "rare_n_classes": len(rare_names),
        "rare_classes": ";".join(rare_names),
        "rare_recall": round(float(np.mean(rare_recalls)), 4) if rare_recalls else float("nan"),
        "rare_f1": round(float(np.mean(rare_f1s)), 4) if rare_f1s else float("nan"),
    }
