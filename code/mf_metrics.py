"""Dual-axis manifold geometry + biological program interpretability metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path
from scipy.stats import hypergeom, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.manifold import trustworthiness
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from statsmodels.stats.multitest import multipletests

from mf_data import PRIORS_DIR, l1_normalize_ch


def _prepare_manifold_repr(c_mat: np.ndarray, is_unconstrained: bool = False) -> np.ndarray:
    c = np.asarray(c_mat, dtype=np.float32)
    if is_unconstrained:
        return c
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def _reference_pca_coords(x_train: np.ndarray, x_test: np.ndarray | None = None, n_pcs: int = 30, seed: int = 42):
    n_comp = min(n_pcs, x_train.shape[0] - 1, x_train.shape[1] - 1)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    z_tr = pca.fit_transform(x_train).astype(np.float32)
    z_tr /= np.maximum(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-12)
    if x_test is None:
        return z_tr
    z_te = pca.transform(x_test).astype(np.float32)
    z_te /= np.maximum(np.linalg.norm(z_te, axis=1, keepdims=True), 1e-12)
    return z_tr, z_te


def evaluate_manifold_geometry(
    c_repr: np.ndarray,
    ref_coords: np.ndarray,
    t_ref: np.ndarray | None = None,
    labels_ref: np.ndarray | None = None,
    theta_ref: np.ndarray | None = None,
    k_nbr: int = 15,
    max_sub: int = 1500,
    seed: int = 42,
) -> dict:
    """Measure local kNN preservation, Trustworthiness, geodesic correlation, trajectory smoothness & pseudotime ordering."""
    n = len(c_repr)
    if n > max_sub:
        idx = np.random.default_rng(seed).choice(n, size=max_sub, replace=False)
        c_sub = c_repr[idx]
        r_sub = ref_coords[idx]
        t_sub = t_ref[idx] if t_ref is not None else None
        lbl_sub = labels_ref[idx] if labels_ref is not None else None
        th_sub = theta_ref[idx] if theta_ref is not None else None
    else:
        c_sub, r_sub, t_sub, lbl_sub, th_sub = c_repr, ref_coords, t_ref, labels_ref, theta_ref

    k_eff = min(k_nbr, max(2, len(c_sub) - 2))
    nn_ref = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(r_sub)
    d_ref, i_ref = nn_ref.kneighbors(r_sub)
    nn_c = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(c_sub)
    d_c, i_c = nn_c.kneighbors(c_sub)

    # 1. Local kNN preservation
    pres_list = []
    for row_a, row_b in zip(i_ref[:, 1:], i_c[:, 1:]):
        pres_list.append(len(set(row_a.tolist()) & set(row_b.tolist())) / float(k_eff))
    knn_pres = float(np.mean(pres_list))

    # 2. Trustworthiness (penalizes false neighbors pushed close in C)
    trust = float(trustworthiness(r_sub, c_sub, n_neighbors=k_eff))

    # 3. Geodesic distance correlation (kNN graph shortest-path in reference space vs pairwise dist in C)
    m = len(c_sub)
    rows = np.repeat(np.arange(m), k_eff)
    cols = i_ref[:, 1:].ravel()
    vals = np.maximum(d_ref[:, 1:].ravel(), 1e-6)
    g_sp = sparse.csr_matrix((vals, (rows, cols)), shape=(m, m))
    g_sp = 0.5 * (g_sp + g_sp.T)
    geo_d = shortest_path(g_sp, directed=False)
    # Use upper triangle finite pairs
    iu = np.triu_indices(m, k=1)
    gd_vec = geo_d[iu]
    fin = np.isfinite(gd_vec)
    if fin.sum() > 10:
        cd_mat = np.linalg.norm(c_sub[:, None, :] - c_sub[None, :, :], axis=-1)
        cd_vec = cd_mat[iu][fin]
        gd_fin = gd_vec[fin]
        geodesic_r = float(np.corrcoef(gd_fin, cd_vec)[0, 1]) if (gd_fin.std() > 1e-9 and cd_vec.std() > 1e-9) else 0.0
    else:
        geodesic_r = 0.0

    # 4. Latent kNN pseudotime consistency (R^2) and trajectory smoothness
    knn_t_r2 = float("nan")
    traj_jump = float("nan")
    c_dpt_rho = float("nan")
    if t_sub is not None and np.var(t_sub) > 1e-10:
        t_nbr_pred = t_sub[i_c[:, 1:]].mean(axis=1)
        knn_t_r2 = float(1.0 - np.mean((t_sub - t_nbr_pred) ** 2) / np.var(t_sub))

        # Order along t_sub (or theta if circular!) and measure consecutive jump normalized by global spread
        order = np.argsort(th_sub if th_sub is not None else t_sub)
        c_ord = c_sub[order]
        diffs = np.linalg.norm(np.diff(c_ord, axis=0), axis=1)
        spread = max(float(np.sqrt(np.sum(np.var(c_sub, axis=0)))), 1e-8)
        traj_jump = float(np.mean(diffs) / spread)

        # Shortest-path geodesic pseudotime inside learned C-manifold from median across earliest 5 root cells
        rows_c = np.repeat(np.arange(m), k_eff)
        cols_c = i_c[:, 1:].ravel()
        vals_c = np.maximum(d_c[:, 1:].ravel(), 1e-6)
        gc_sp = sparse.csr_matrix((vals_c, (rows_c, cols_c)), shape=(m, m))
        gc_sp = 0.5 * (gc_sp + gc_sp.T)
        roots = np.argsort(t_sub)[: min(5, m)]
        d_mat = shortest_path(gc_sp, directed=False, indices=roots)
        rhos = []
        for r_row in np.atleast_2d(d_mat):
            fin_d = np.isfinite(r_row)
            if fin_d.sum() > 20 and np.std(r_row[fin_d]) > 1e-9:
                rhos.append(float(abs(spearmanr(t_sub[fin_d], r_row[fin_d]).statistic)))
        if rhos:
            c_dpt_rho = float(np.median(rhos))

    # 5. Latent kNN branch / stage accuracy
    knn_stage_acc = float("nan")
    if lbl_sub is not None:
        nbr_lbl = lbl_sub[i_c[:, 1:]]
        hits = np.mean(nbr_lbl == lbl_sub[:, None], axis=1)
        knn_stage_acc = float(np.mean(hits))

    return {
        "knn_pres": round(knn_pres, 4),
        "trust": round(trust, 4),
        "geodesic_r": round(geodesic_r, 4),
        "knn_t_r2": round(knn_t_r2, 4) if np.isfinite(knn_t_r2) else float("nan"),
        "c_dpt_rho": round(c_dpt_rho, 4) if np.isfinite(c_dpt_rho) else float("nan"),
        "traj_jump": round(traj_jump, 4) if np.isfinite(traj_jump) else float("nan"),
        "knn_stage_acc": round(knn_stage_acc, 4) if np.isfinite(knn_stage_acc) else float("nan"),
    }


def evaluate_oos_manifold_transfer(
    c_tr_repr: np.ndarray,
    c_te_repr: np.ndarray,
    t_tr: np.ndarray | None = None,
    t_te: np.ndarray | None = None,
    y_tr: np.ndarray | None = None,
    y_te: np.ndarray | None = None,
    theta_tr: np.ndarray | None = None,
    theta_te: np.ndarray | None = None,
) -> dict:
    """Measure how cleanly unseen test cells land on the training manifold."""
    out: dict[str, float] = {}
    if t_tr is not None and t_te is not None:
        nn = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(c_tr_repr)
        _, idx = nn.kneighbors(c_te_repr)
        t_pred = t_tr[idx].mean(axis=1)
        out["oos_t_rho"] = round(float(abs(spearmanr(t_te, t_pred).statistic)), 4)
        out["oos_t_r2"] = round(float(1.0 - np.mean((t_te - t_pred) ** 2) / max(np.var(t_te), 1e-10)), 4)

    if theta_tr is not None and theta_te is not None:
        y_sc_tr = np.column_stack([np.cos(theta_tr), np.sin(theta_tr)])
        reg = Ridge(alpha=1.0).fit(c_tr_repr, y_sc_tr)
        pred_sc = reg.predict(c_te_repr)
        pred_sc /= np.maximum(np.linalg.norm(pred_sc, axis=1, keepdims=True), 1e-12)
        true_sc = np.column_stack([np.cos(theta_te), np.sin(theta_te)])
        cos_ang = np.sum(pred_sc * true_sc, axis=1)
        out["oos_circle_cos"] = round(float(np.mean(cos_ang)), 4)

    if y_tr is not None and y_te is not None and len(np.unique(y_tr)) > 1:
        clf = KNeighborsClassifier(n_neighbors=15).fit(c_tr_repr, y_tr)
        out["oos_knn_acc"] = round(float(accuracy_score(y_te, clf.predict(c_te_repr))), 4)
    return out


# =============================================================================
# H Interpretability, Ground-Truth Recovery, ORA & Cross-Seed Stability
# =============================================================================
def cosine_matrix(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    ua = ha / np.maximum(np.linalg.norm(ha, axis=1, keepdims=True), 1e-12)
    ub = hb / np.maximum(np.linalg.norm(hb, axis=1, keepdims=True), 1e-12)
    return (ua @ ub.T).astype(np.float32)


def h_intrinsic_summary(h_bar: np.ndarray, gene_names: np.ndarray) -> dict:
    k_prog, n_genes = h_bar.shape
    sim = cosine_matrix(h_bar, h_bar)
    off_mask = ~np.eye(k_prog, dtype=bool)
    off_cos = float(np.abs(sim[off_mask]).mean()) if k_prog > 1 else 0.0
    l1 = np.abs(h_bar).sum(axis=1)
    l2 = np.maximum(np.linalg.norm(h_bar, axis=1), 1e-12)
    hoyer = float(np.mean((np.sqrt(n_genes) - (l1 / l2)) / max(np.sqrt(n_genes) - 1.0, 1.0)))

    top_sets = [set(np.argsort(h_bar[p])[-50:].tolist()) for p in range(k_prog)]
    union_cov = len(set().union(*top_sets))
    freq: dict[int, int] = {}
    for ts in top_sets:
        for gi in ts:
            freq[gi] = freq.get(gi, 0) + 1
    hk_cnt = 0
    for gi, cnt in freq.items():
        gn = str(gene_names[gi]).upper()
        if cnt >= 4 and (gn.startswith("MT-") or gn.startswith("RPL") or gn.startswith("RPS")):
            hk_cnt += 1
    return {
        "offdiag_cos": round(off_cos, 4),
        "hoyer": round(hoyer, 4),
        "top50_cov": union_cov,
        "hk_contam": hk_cnt,
    }


def strict_hk_audit(h_bar: np.ndarray, gene_names: np.ndarray, b_hk: np.ndarray | None = None) -> dict:
    """Strict housekeeping (ge2, ge4, mass fraction) and dissociation-stress (HSP/FOS/JUN) audit."""
    k_prog, _ = h_bar.shape
    upper_names = [str(g).upper() for g in gene_names]
    is_hk = np.asarray([gn.startswith(("MT-", "RPL", "RPS")) for gn in upper_names], dtype=bool)
    is_stress = np.asarray([gn.startswith(("HSP", "FOS", "JUN")) for gn in upper_names], dtype=bool)

    top_sets = [np.argsort(h_bar[p])[-50:].tolist() for p in range(k_prog)]
    freq: dict[int, int] = {}
    for ts in top_sets:
        for gi in ts:
            freq[gi] = freq.get(gi, 0) + 1
    hk_ge4 = sum(1 for gi, cnt in freq.items() if cnt >= 4 and is_hk[gi])
    hk_ge2 = sum(1 for gi, cnt in freq.items() if cnt >= 2 and is_hk[gi])
    hk_ge1 = sum(1 for gi, cnt in freq.items() if cnt >= 1 and is_hk[gi])
    stress_ge2 = sum(1 for gi, cnt in freq.items() if cnt >= 2 and is_stress[gi])
    hk_h_mass = float(h_bar[:, is_hk].sum(axis=1).mean()) if is_hk.any() else 0.0

    b_top50_frac = float("nan")
    b_hk_mass = float("nan")
    if b_hk is not None and is_hk.any():
        bv = np.maximum(b_hk.ravel(), 0.0)
        b_top = np.argsort(bv)[-50:]
        b_top50_frac = float(is_hk[b_top].mean())
        b_hk_mass = float(bv[is_hk].sum() / max(float(bv.sum()), 1e-12))

    return {
        "hk_contam_ge4": int(hk_ge4),
        "hk_contam_ge2": int(hk_ge2),
        "hk_top50_unique": int(hk_ge1),
        "stress_contam_ge2": int(stress_ge2),
        "hk_h_mass_frac": round(hk_h_mass, 4),
        "b_top50_hk_frac": round(b_top50_frac, 4) if np.isfinite(b_top50_frac) else float("nan"),
        "b_hk_mass_frac": round(b_hk_mass, 4) if np.isfinite(b_hk_mass) else float("nan"),
    }


def align_and_score_synthetic(c_te: np.ndarray, h_est: np.ndarray, c_star_te: np.ndarray, h_star: np.ndarray) -> dict:
    c_bar, h_bar, dead = l1_normalize_ch(c_te, h_est)
    c_ref, h_ref, _ = l1_normalize_ch(c_star_te, h_star)
    sim = cosine_matrix(h_ref, h_bar)
    ri, ci = linear_sum_assignment(-sim)
    perm = ci[np.argsort(ri)]
    h_al = h_bar[perm]
    c_al = c_bar[:, perm]
    diag_cos = np.diag(cosine_matrix(h_ref, h_al))
    cos_min = float(diag_cos.min())
    phi_est = c_al / np.maximum(c_al.sum(axis=1, keepdims=True), 1e-12)
    phi_ref = c_ref / np.maximum(c_ref.sum(axis=1, keepdims=True), 1e-12)
    return {
        "c_aligned": c_al,
        "h_aligned": h_al,
        "cos_mean": round(float(diag_cos.mean()), 4),
        "cos_min": round(cos_min, 4),
        "e_h": round(float(np.linalg.norm(h_al - h_ref) / max(np.linalg.norm(h_ref), 1e-12)), 4),
        "e_c_oos": round(float(np.linalg.norm(phi_est - phi_ref) / max(np.linalg.norm(phi_ref), 1e-12)), 4),
        "collapsed": int(cos_min < 0.80 or dead > 0),
        "dead_factors": dead,
    }


def load_pathway_libraries(gene_names: np.ndarray) -> dict[str, dict[str, set[int]]]:
    g_map = {str(g).upper(): i for i, g in enumerate(gene_names)}
    libs: dict[str, dict[str, set[int]]] = {}
    for db_name, fname in (("GO_BP", "go_bp_2023_human.gmt"), ("Reactome", "reactome_2022_human.gmt")):
        p = PRIORS_DIR / fname
        if p.exists():
            sets: dict[str, set[int]] = {}
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                idx = {g_map[g.upper()] for g in parts[2:] if g.upper() in g_map}
                if 8 <= len(idx) <= 500:
                    sets[parts[0]] = idx
            libs[db_name] = sets
    hm_path = PRIORS_DIR / "msigdb_hallmark_human.tsv"
    if hm_path.exists():
        df = pd.read_csv(hm_path, sep="\t")
        hm_sets: dict[str, set[int]] = {}
        for src, grp in df.groupby("source"):
            idx = {g_map[str(g).upper()] for g in grp["target"].tolist() if str(g).upper() in g_map}
            if len(idx) >= 5:
                hm_sets[str(src)] = idx
        libs["Hallmark"] = hm_sets
    return libs


_ORA_CSR_CACHE: dict[tuple[int, int, int], tuple[list[str], np.ndarray, sparse.csr_matrix]] = {}


def run_traceable_ora(
    h_bar: np.ndarray,
    gene_names: np.ndarray,
    libs: dict[str, dict[str, set[int]]],
    top_l: int = 50,
    q_thresh: float = 0.05,
    dataset_name: str | None = None,
    return_details: bool = False,
) -> dict | tuple[dict, list[dict]]:
    k_prog, n_bg = h_bar.shape
    p_mat = np.zeros((k_prog, n_bg), dtype=np.int32)
    for p_idx in range(k_prog):
        p_mat[p_idx, np.argsort(h_bar[p_idx])[-top_l:]] = 1
    p_sp = sparse.csr_matrix(p_mat)

    rows = []
    for db, terms in libs.items():
        if not terms:
            continue
        cache_key = (id(terms), n_bg, len(terms))
        cached = _ORA_CSR_CACHE.get(cache_key)
        if cached is None:
            term_names = list(terms.keys())
            indptr = [0]
            indices = []
            term_sizes = np.empty(len(term_names), dtype=np.int32)
            for ti, tn in enumerate(term_names):
                tset = terms[tn]
                term_sizes[ti] = len(tset)
                indices.extend(tset)
                indptr.append(len(indices))
            t_sp = sparse.csr_matrix(
                (np.ones(len(indices), dtype=np.int32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
                shape=(len(term_names), n_bg),
            )
            cached = (term_names, term_sizes, t_sp)
            _ORA_CSR_CACHE[cache_key] = cached
        term_names, term_sizes, t_sp = cached
        if not term_names:
            continue
        ov_mat = (p_sp @ t_sp.T).toarray()
        p_hits, t_hits = np.where(ov_mat >= 2)
        if not len(p_hits):
            continue
        ovs = ov_mat[p_hits, t_hits].astype(np.int32)
        pvals = hypergeom.sf(ovs - 1, n_bg, term_sizes[t_hits], top_l)
        _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        sig = np.where(qvals < q_thresh)[0]
        for idx in sig:
            row = {
                "database": db,
                "program": int(p_hits[idx]),
                "term": term_names[int(t_hits[idx])],
                "overlap": int(ovs[idx]),
                "q_value": float(qvals[idx]),
            }
            if dataset_name is not None:
                row["dataset"] = dataset_name
            rows.append(row)
    df = pd.DataFrame(rows)
    if not len(df):
        summ = {"ora_uniq": 0, "ora_dup": 0.0}
        return (summ, rows) if return_details else summ
    uniq = int(df["term"].nunique())
    summ = {"ora_uniq": uniq, "ora_dup": round(len(df) / max(uniq, 1), 2)}
    return (summ, rows) if return_details else summ


def stability_j50(h_runs: list[np.ndarray]) -> dict:
    if len(h_runs) < 2:
        return {"cos_stab": float("nan"), "j50": float("nan")}
    h_norms = [l1_normalize_ch(np.ones((1, h.shape[0]), dtype=np.float32), h)[1] for h in h_runs]
    k_prog = h_norms[0].shape[0]
    cos_vals, j_vals = [], []
    for i in range(len(h_norms)):
        for j in range(i + 1, len(h_norms)):
            sim = cosine_matrix(h_norms[i], h_norms[j])
            ri, ci = linear_sum_assignment(-sim)
            order = ci[np.argsort(ri)]
            cos_vals.append(float(np.mean(np.diag(sim[:, order]))))
            for p in range(k_prog):
                sa = set(np.argsort(h_norms[i][p])[-50:].tolist())
                sb = set(np.argsort(h_norms[j][order[p]])[-50:].tolist())
                j_vals.append(len(sa & sb) / max(len(sa | sb), 1))
    return {"cos_stab": round(float(np.mean(cos_vals)), 4), "j50": round(float(np.mean(j_vals)), 4)}


def evaluate_kang_manifold_extras(
    c_tr_bar: np.ndarray,
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    c_te_bar: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    c_mix_bar: np.ndarray,
    mix_a: np.ndarray,
    mix_b: np.ndarray,
) -> dict:
    k_prog = c_tr_bar.shape[1]
    tr_bin = (s_tr == "stim").astype(int)
    te_bin = (s_te == "stim").astype(int)
    aucs = [float(roc_auc_score(tr_bin, c_tr_bar[:, j])) for j in range(k_prog)]
    ifn_idx = int(np.argmax(aucs))
    ifn_auc = float(roc_auc_score(te_bin, c_te_bar[:, ifn_idx]))

    # Within-stim cell-type variance leaking into IFN program
    stim_mask = s_te == "stim"
    ifn_st = c_te_bar[stim_mask, ifn_idx]
    y_st = y_te[stim_mask]
    ss_tot = float(np.sum((ifn_st - ifn_st.mean()) ** 2))
    ss_bet = sum(float((y_st == ct).sum()) * ((float(ifn_st[y_st == ct].mean()) - float(ifn_st.mean())) ** 2) for ct in np.unique(y_st))
    ifn_ct_eta2 = ss_bet / max(ss_tot, 1e-12)

    stim_cols = [j for j, a in enumerate(aucs) if a > 0.75] or [ifn_idx]
    lin_cols = [j for j in range(k_prog) if j not in stim_cols] or [j for j in range(k_prog) if j != ifn_idx]
    tr_ctrl = s_tr == "ctrl"
    te_ctrl = s_te == "ctrl"

    def _u(mat: np.ndarray) -> np.ndarray:
        sub = mat[:, lin_cols]
        return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)

    u_tr_c = _u(c_tr_bar[tr_ctrl])
    u_te_c = _u(c_te_bar[te_ctrl])
    types = np.unique(y_tr)
    cents = np.vstack([u_tr_c[y_tr[tr_ctrl] == t].mean(axis=0) for t in types])
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    t2i = {t: i for i, t in enumerate(types)}
    sims = u_te_c @ cents.T
    margins = []
    for i, yt in enumerate(y_te[te_ctrl]):
        yi = t2i[yt]
        oth = np.delete(sims[i], yi)
        margins.append(float(sims[i, yi] - oth.max()))

    # Physical count mixture directional cosine
    u_mix = _u(c_mix_bar)
    mix_cos = []
    for i in range(len(u_mix)):
        va = cents[t2i[mix_a[i]]]
        vb = cents[t2i[mix_b[i]]]
        v_sum = va + vb
        v_sum /= max(float(np.linalg.norm(v_sum)), 1e-12)
        mix_cos.append(float(np.dot(u_mix[i], v_sum)))

    return {
        "ifn_auc": round(ifn_auc, 4),
        "ifn_ct_eta2": round(ifn_ct_eta2, 4),
        "ctrl_margin": round(float(np.mean(margins)), 4),
        "mix_cos": round(float(np.mean(mix_cos)), 4),
    }


def evaluate_norman_perturbation_manifold(c_tr_u: np.ndarray, y_tr: np.ndarray, c_te_u: np.ndarray, y_te: np.ndarray) -> dict:
    """Measure additive perturbation vector direction fidelity on Norman2019 CRISPRa manifold."""
    ctrl_tr = y_tr == "ctrl"
    mu0 = c_tr_u[ctrl_tr].mean(axis=0)
    singles: dict[str, np.ndarray] = {}
    for p in np.unique(y_tr):
        if p == "ctrl" or "+" in str(p):
            continue
        m = y_tr == p
        if int(m.sum()) >= 5:
            singles[str(p)] = c_tr_u[m].mean(axis=0) - mu0

    combo_cos = []
    for p in np.unique(y_te):
        ps = str(p)
        if "+" not in ps:
            continue
        parts = ps.split("+")
        if len(parts) != 2 or parts[0] not in singles or parts[1] not in singles:
            continue
        m = y_te == p
        if int(m.sum()) < 5:
            continue
        pred_dir = singles[parts[0]] + singles[parts[1]]
        obs_dir = c_te_u[m].mean(axis=0) - mu0
        pn = float(np.linalg.norm(pred_dir))
        on = float(np.linalg.norm(obs_dir))
        if pn > 1e-9 and on > 1e-9:
            combo_cos.append(float(np.dot(pred_dir, obs_dir) / (pn * on)))
    return {
        "combo_cos": round(float(np.mean(combo_cos)), 4) if combo_cos else float("nan"),
        "n_combos": len(combo_cos),
    }
