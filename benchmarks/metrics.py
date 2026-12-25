"""Dual-axis C (cell manifold geometry) + H (gene program interpretability) evaluation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path
from scipy.stats import hypergeom, norm, rankdata, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.manifold import trustworthiness
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from statsmodels.stats.multitest import multipletests

from scmanifold_nmf import l1_normalize_ch

from .data import PRIORS_DIR


def prepare_manifold_repr(c_mat: np.ndarray, is_unconstrained: bool = False) -> np.ndarray:
    """Row L2-normalize non-negative cell usages onto the unit sphere; leave signed PCA coordinates raw."""
    c = np.asarray(c_mat, dtype=np.float32)
    if is_unconstrained:
        return c
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def reference_pca_coords(
    x_train: np.ndarray,
    x_test: np.ndarray,
    n_pcs: int = 30,
    seed: int = 42,
    l2_normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 30-PC reference space strictly on X_train and project X_test."""
    n_comp = min(n_pcs, x_train.shape[0] - 1, x_train.shape[1] - 1)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    z_tr = pca.fit_transform(x_train).astype(np.float32)
    z_te = pca.transform(x_test).astype(np.float32)
    if l2_normalize:
        z_tr /= np.maximum(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-12)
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
    """Evaluate local kNN preservation, Trustworthiness, global geodesic correlation & C-manifold pseudotime."""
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
    d_ref, i_ref = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(r_sub).kneighbors(r_sub)
    d_c, i_c = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(c_sub).kneighbors(c_sub)

    knn_pres = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / float(k_eff) for a, b in zip(i_ref[:, 1:], i_c[:, 1:])]))
    trust = float(trustworthiness(r_sub, c_sub, n_neighbors=k_eff))

    m = len(c_sub)
    rows = np.repeat(np.arange(m), k_eff)
    g_sp = sparse.csr_matrix((np.maximum(d_ref[:, 1:].ravel(), 1e-6), (rows, i_ref[:, 1:].ravel())), shape=(m, m))
    g_sp = 0.5 * (g_sp + g_sp.T)
    geo_d = shortest_path(g_sp, directed=False)
    iu = np.triu_indices(m, k=1)
    gd_vec = geo_d[iu]
    fin = np.isfinite(gd_vec)
    if fin.sum() > 10:
        cd_vec = np.linalg.norm(c_sub[:, None, :] - c_sub[None, :, :], axis=-1)[iu][fin]
        gd_fin = gd_vec[fin]
        geodesic_r = float(np.corrcoef(gd_fin, cd_vec)[0, 1]) if (gd_fin.std() > 1e-9 and cd_vec.std() > 1e-9) else 0.0
    else:
        geodesic_r = 0.0

    knn_t_r2 = float("nan")
    traj_jump = float("nan")
    c_dpt_rho = float("nan")
    if t_sub is not None and np.var(t_sub) > 1e-10:
        t_nbr_pred = t_sub[i_c[:, 1:]].mean(axis=1)
        knn_t_r2 = float(1.0 - np.mean((t_sub - t_nbr_pred) ** 2) / np.var(t_sub))

        order = np.argsort(th_sub if th_sub is not None else t_sub)
        diffs = np.linalg.norm(np.diff(c_sub[order], axis=0), axis=1)
        spread = max(float(np.sqrt(np.sum(np.var(c_sub, axis=0)))), 1e-8)
        traj_jump = float(np.mean(diffs) / spread)

        gc_sp = sparse.csr_matrix((np.maximum(d_c[:, 1:].ravel(), 1e-6), (rows, i_c[:, 1:].ravel())), shape=(m, m))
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

    knn_stage_acc = float("nan")
    if lbl_sub is not None:
        knn_stage_acc = float(np.mean(lbl_sub[i_c[:, 1:]] == lbl_sub[:, None]))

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
        pred_sc = Ridge(alpha=1.0).fit(c_tr_repr, y_sc_tr).predict(c_te_repr)
        pred_sc /= np.maximum(np.linalg.norm(pred_sc, axis=1, keepdims=True), 1e-12)
        true_sc = np.column_stack([np.cos(theta_te), np.sin(theta_te)])
        out["oos_circle_cos"] = round(float(np.mean(np.sum(pred_sc * true_sc, axis=1))), 4)

    if y_tr is not None and y_te is not None and len(np.unique(y_tr)) > 1:
        if set(np.unique(y_tr).tolist()) & set(np.unique(y_te).tolist()):
            clf = KNeighborsClassifier(n_neighbors=15).fit(c_tr_repr, y_tr)
            y_pred = clf.predict(c_te_repr)
            out["oos_knn_acc"] = round(float(accuracy_score(y_te, y_pred)), 4)
            out["oos_macro_f1"] = round(float(f1_score(y_te, y_pred, average="macro", zero_division=0)), 4)
    return out


def cosine_matrix(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    ua = ha / np.maximum(np.linalg.norm(ha, axis=1, keepdims=True), 1e-12)
    ub = hb / np.maximum(np.linalg.norm(hb, axis=1, keepdims=True), 1e-12)
    return (ua @ ub.T).astype(np.float32)


def h_intrinsic_summary(h_bar: np.ndarray, gene_names: np.ndarray) -> dict:
    """Dictionary orthogonality (offdiag_cos), Hoyer sparsity, and top-50 gene coverage."""
    k_prog, n_genes = h_bar.shape
    sim = cosine_matrix(h_bar, h_bar)
    off_mask = ~np.eye(k_prog, dtype=bool)
    off_cos = float(np.abs(sim[off_mask]).mean()) if k_prog > 1 else 0.0
    l1 = np.abs(h_bar).sum(axis=1)
    l2 = np.maximum(np.linalg.norm(h_bar, axis=1), 1e-12)
    hoyer = float(np.mean((np.sqrt(n_genes) - (l1 / l2)) / max(np.sqrt(n_genes) - 1.0, 1.0)))
    top_sets = [set(np.argsort(h_bar[p])[-50:].tolist()) for p in range(k_prog)]
    return {
        "offdiag_cos": round(off_cos, 4),
        "hoyer": round(hoyer, 4),
        "top50_cov": len(set().union(*top_sets)),
    }


def strict_hk_audit(
    h_bar: np.ndarray,
    gene_names: np.ndarray,
    b_basal: np.ndarray | None = None,
    ambient_genes: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """Audit housekeeping (MT-/RPL/RPS) and optional tissue-ambient contamination across H and basal offset b."""
    k_prog, _ = h_bar.shape
    upper_names = [str(g).upper() for g in gene_names]
    is_hk = np.asarray([gn.startswith(("MT-", "RPL", "RPS")) for gn in upper_names], dtype=bool)

    freq: dict[int, int] = {}
    for p in range(k_prog):
        for gi in np.argsort(h_bar[p])[-50:].tolist():
            freq[gi] = freq.get(gi, 0) + 1

    hk_ge4 = sum(1 for gi, cnt in freq.items() if cnt >= 4 and is_hk[gi])
    hk_ge2 = sum(1 for gi, cnt in freq.items() if cnt >= 2 and is_hk[gi])
    hk_h_mass = float(h_bar[:, is_hk].sum(axis=1).mean()) if is_hk.any() else 0.0

    b_top50_frac = float("nan")
    b_hk_mass = float("nan")
    if b_basal is not None and is_hk.any():
        bv = np.maximum(b_basal.ravel(), 0.0)
        b_top50_frac = float(is_hk[np.argsort(bv)[-50:]].mean())
        b_hk_mass = float(bv[is_hk].sum() / max(float(bv.sum()), 1e-12))

    out = {
        "hk_contam_ge4": int(hk_ge4),
        "hk_contam_ge2": int(hk_ge2),
        "hk_h_mass_frac": round(hk_h_mass, 4),
        "b_top50_hk_frac": round(b_top50_frac, 4) if np.isfinite(b_top50_frac) else float("nan"),
        "b_hk_mass_frac": round(b_hk_mass, 4) if np.isfinite(b_hk_mass) else float("nan"),
    }

    if ambient_genes:
        amb_set = {str(g).upper() for g in ambient_genes}
        is_amb = np.asarray([gn in amb_set for gn in upper_names], dtype=bool)
        out["ambient_h_mass_frac"] = round(float(h_bar[:, is_amb].sum(axis=1).mean()), 4) if is_amb.any() else 0.0
        if b_basal is not None and is_amb.any():
            bv = np.maximum(b_basal.ravel(), 0.0)
            out["b_ambient_mass_frac"] = round(float(bv[is_amb].sum() / max(float(bv.sum()), 1e-12)), 4)
            out["b_top20_ambient_cnt"] = int(is_amb[np.argsort(bv)[-20:]].sum())
        else:
            out["b_ambient_mass_frac"] = float("nan")
            out["b_top20_ambient_cnt"] = 0
    return out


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


def collapse_redundant_pathways(
    sig_rows: list[dict],
    libs: dict[str, dict[str, set[int]]],
    overlap_thresh: float = 0.50,
) -> dict:
    """Collapse GO-DAG / gene-overlap redundant pathways into independent biological themes.

    Sorts unique significant terms by best q-value ascending and greedily merges any term whose
    Szymkiewicz-Simpson overlap coefficient |A & B| / min(|A|, |B|) >= overlap_thresh with an
    existing representative theme.
    """
    if not sig_rows:
        return {"n_themes": 0, "themes": []}

    best_by_key: dict[tuple[str, str], float] = {}
    for r in sig_rows:
        key = (str(r["database"]), str(r["term"]))
        qv = float(r["q_value"])
        if key not in best_by_key or qv < best_by_key[key]:
            best_by_key[key] = qv

    ordered = sorted(best_by_key.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
    rep_sets: list[set[int]] = []
    themes: list[dict] = []
    for (db, term), qv in ordered:
        gset = libs.get(db, {}).get(term)
        if not gset:
            continue
        merged = False
        for ti, rset in enumerate(rep_sets):
            denom = min(len(gset), len(rset))
            if denom > 0 and (len(gset & rset) / float(denom)) >= overlap_thresh:
                themes[ti]["n_merged"] += 1
                merged = True
                break
        if not merged:
            rep_sets.append(gset)
            themes.append({"database": db, "term": term, "q_value": qv, "n_merged": 1})
    return {"n_themes": len(themes), "themes": themes}


def pathway_background_coverage(gene_names: np.ndarray) -> dict:
    """Audit gene-ID / cross-species symbol mapping coverage against all local prior libraries."""
    n_total = len(gene_names)
    g_map = {str(g).upper(): i for i, g in enumerate(gene_names)}
    libs = load_pathway_libraries(gene_names)
    tf_sets = load_collectri_regulons(gene_names)

    out: dict[str, float | int] = {"n_hvg": int(n_total)}
    union_pw: set[int] = set()
    for db_name, terms in libs.items():
        covered = set().union(*terms.values()) if terms else set()
        union_pw |= covered
        out[f"{db_name}_terms"] = len(terms)
        out[f"{db_name}_mapped_genes"] = len(covered)
        out[f"{db_name}_cov_frac"] = round(len(covered) / max(n_total, 1), 4)
    out["union_pw_mapped_genes"] = len(union_pw)
    out["union_pw_cov_frac"] = round(len(union_pw) / max(n_total, 1), 4)
    out["union_pw_unmapped_frac"] = round(1.0 - len(union_pw) / max(n_total, 1), 4)

    tf_cov = set().union(*tf_sets.values()) if tf_sets else set()
    out["CollecTRI_regulons"] = len(tf_sets)
    out["CollecTRI_mapped_genes"] = len(tf_cov)
    out["CollecTRI_cov_frac"] = round(len(tf_cov) / max(n_total, 1), 4)
    return out


def run_traceable_ora(
    h_bar: np.ndarray,
    gene_names: np.ndarray,
    libs: dict[str, dict[str, set[int]]],
    top_l: int = 50,
    q_thresh: float = 0.05,
    dataset_name: str | None = None,
    return_details: bool = False,
    fixed_denom: bool = False,
    min_overlap_strict: int = 3,
    min_fold_strict: float = 2.0,
    overlap_collapse_thresh: float = 0.50,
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
        ov_mat = (p_sp @ t_sp.T).toarray()
        p_hits, t_hits = np.where(ov_mat >= 2)
        if not len(p_hits):
            continue
        ovs = ov_mat[p_hits, t_hits].astype(np.int32)
        ms = term_sizes[t_hits].astype(np.int32)
        pvals = hypergeom.sf(ovs - 1, n_bg, ms, top_l)
        if fixed_denom:
            m_total = k_prog * len(term_names)
            full_p = np.ones(m_total, dtype=np.float64)
            full_p[: len(pvals)] = pvals
            qvals = multipletests(full_p, method="fdr_bh")[1][: len(pvals)]
        else:
            _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        for idx in np.where(qvals < q_thresh)[0]:
            k_hit = int(ovs[idx])
            m_sz = int(ms[idx])
            fold = (k_hit / float(top_l)) / max(m_sz / float(n_bg), 1e-12)
            b_cell = max(top_l - k_hit, 0)
            c_cell = max(m_sz - k_hit, 0)
            d_cell = max(n_bg - top_l - m_sz + k_hit, 0)
            if b_cell > 0 and c_cell > 0:
                odds = (k_hit * d_cell) / float(b_cell * c_cell)
            else:
                odds = ((k_hit + 0.5) * (d_cell + 0.5)) / float((b_cell + 0.5) * (c_cell + 0.5))
            row = {
                "database": db,
                "program": int(p_hits[idx]),
                "term": term_names[int(t_hits[idx])],
                "overlap": k_hit,
                "term_size": m_sz,
                "overlap_ratio": f"{k_hit}/{m_sz}",
                "fold_enrichment": round(float(fold), 2),
                "odds_ratio": round(float(odds), 2),
                "q_value": float(qvals[idx]),
            }
            if dataset_name is not None:
                row["dataset"] = dataset_name
            rows.append(row)

    df = pd.DataFrame(rows)
    if not len(df):
        summ = {
            "ora_uniq": 0,
            "ora_dup": 0.0,
            "ora_strict_uniq": 0,
            "ora_theme_uniq": 0,
            "ora_strict_theme_uniq": 0,
        }
        return (summ, rows) if return_details else summ
    uniq = int(df["term"].nunique())
    strict_rows = [r for r in rows if r["overlap"] >= min_overlap_strict and r["fold_enrichment"] >= min_fold_strict]
    strict_uniq = len({r["term"] for r in strict_rows})
    theme_all = collapse_redundant_pathways(rows, libs, overlap_thresh=overlap_collapse_thresh)["n_themes"]
    theme_strict = collapse_redundant_pathways(strict_rows, libs, overlap_thresh=overlap_collapse_thresh)["n_themes"]
    summ = {
        "ora_uniq": uniq,
        "ora_dup": round(len(df) / max(uniq, 1), 2),
        "ora_strict_uniq": int(strict_uniq),
        "ora_theme_uniq": int(theme_all),
        "ora_strict_theme_uniq": int(theme_strict),
    }
    return (summ, rows) if return_details else summ


def run_rankfree_enrichment(
    h_bar: np.ndarray,
    gene_names: np.ndarray,
    libs: dict[str, dict[str, set[int]]],
    q_thresh: float = 0.05,
    min_auroc: float = 0.60,
    overlap_collapse_thresh: float = 0.50,
) -> dict:
    """Threshold-free full-gene Mann-Whitney U enrichment with fixed-denominator BH-FDR and theme collapse.

    Evaluates all G ranked loadings per program (zero arbitrary top-L cutoff, deterministic exact ties)
    and enforces both fixed-denominator BH-FDR (M = K * |DB|) and an effect-size gate (AUROC >= min_auroc).
    """
    k_prog, n_bg = h_bar.shape
    ranks = np.empty((k_prog, n_bg), dtype=np.float64)
    tie_corr = np.empty(k_prog, dtype=np.float64)
    bg_denom = float(n_bg * max(n_bg - 1, 1))
    for p in range(k_prog):
        r = rankdata(h_bar[p], method="average")
        ranks[p] = r
        _, counts = np.unique(r, return_counts=True)
        tie_term = float(np.sum(counts * (counts * counts - 1.0))) / max(bg_denom, 1.0)
        tie_corr[p] = max((n_bg + 1.0) - tie_term, 1e-12)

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
        n1 = term_sizes.astype(np.float64)[None, :]
        n2 = float(n_bg) - n1
        valid_mask = (n1 >= 5.0) & (n2 >= 5.0)

        r_sum = ranks @ t_sp.T  # shape (K, n_terms)
        u_stat = r_sum - (n1 * (n1 + 1.0)) / 2.0
        n1n2 = np.maximum(n1 * n2, 1.0)
        auroc = u_stat / n1n2
        mu_u = 0.5 * n1n2
        var_u = np.maximum((n1n2 / 12.0) * tie_corr[:, None], 1e-12)
        z_stat = (u_stat - mu_u - 0.5) / np.sqrt(var_u)
        pvals = np.where(valid_mask, norm.sf(z_stat), 1.0)
        qvals = multipletests(pvals.ravel(), method="fdr_bh")[1].reshape(pvals.shape)

        p_hits, t_hits = np.where((qvals < q_thresh) & (auroc >= min_auroc))
        for pi, ti in zip(p_hits.tolist(), t_hits.tolist()):
            rows.append({
                "database": db,
                "program": int(pi),
                "term": term_names[int(ti)],
                "auroc": round(float(auroc[pi, ti]), 4),
                "q_value": float(qvals[pi, ti]),
            })

    if not rows:
        return {"rankfree_uniq": 0, "rankfree_theme_uniq": 0, "rankfree_dup": 0.0}
    uniq = len({r["term"] for r in rows})
    themes = collapse_redundant_pathways(rows, libs, overlap_thresh=overlap_collapse_thresh)["n_themes"]
    return {
        "rankfree_uniq": int(uniq),
        "rankfree_theme_uniq": int(themes),
        "rankfree_dup": round(len(rows) / max(uniq, 1), 2),
    }


def load_collectri_regulons(
    gene_names: np.ndarray,
    min_size: int = 8,
    max_size: int = 500,
) -> dict[str, set[int]]:
    """Load CollecTRI human TF-target regulons intersected with the dataset HVG background."""
    p = PRIORS_DIR / "collectri_human.tsv"
    if not p.exists():
        return {}
    g_map = {str(g).upper(): i for i, g in enumerate(gene_names)}
    df = pd.read_csv(p, sep="\t", usecols=["source_genesymbol", "target_genesymbol"])
    tf_sets: dict[str, set[int]] = {}
    for tf, grp in df.groupby("source_genesymbol"):
        idx = {g_map[str(g).upper()] for g in grp["target_genesymbol"].tolist() if str(g).upper() in g_map}
        if min_size <= len(idx) <= max_size:
            tf_sets[str(tf)] = idx
    return tf_sets


def run_collectri_tf_audit(
    h_bar: np.ndarray,
    gene_names: np.ndarray,
    tf_sets: dict[str, set[int]],
    top_l: int = 50,
    q_thresh: float = 0.05,
) -> dict:
    """Strict fixed-denominator BH-FDR enrichment of CollecTRI master TF regulons."""
    if not tf_sets:
        return {"tf_uniq": 0, "tf_dup": 0.0, "top_tfs": "None"}
    k_prog, n_bg = h_bar.shape
    tf_names = list(tf_sets.keys())
    p_mat = np.zeros((k_prog, n_bg), dtype=np.int32)
    for p_idx in range(k_prog):
        p_mat[p_idx, np.argsort(h_bar[p_idx])[-top_l:]] = 1
    p_sp = sparse.csr_matrix(p_mat)

    indptr = [0]
    indices: list[int] = []
    sizes = np.empty(len(tf_names), dtype=np.int32)
    for ti, tn in enumerate(tf_names):
        s = tf_sets[tn]
        sizes[ti] = len(s)
        indices.extend(s)
        indptr.append(len(indices))
    t_sp = sparse.csr_matrix(
        (np.ones(len(indices), dtype=np.int32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(tf_names), n_bg),
    )

    ov_mat = (p_sp @ t_sp.T).toarray()
    p_hits, t_hits = np.where(ov_mat >= 2)
    if not len(p_hits):
        return {"tf_uniq": 0, "tf_dup": 0.0, "top_tfs": "None"}

    ovs = ov_mat[p_hits, t_hits].astype(np.int32)
    pvals = hypergeom.sf(ovs - 1, n_bg, sizes[t_hits], top_l)
    m_total = k_prog * len(tf_names)
    full_p = np.ones(m_total, dtype=np.float64)
    full_p[: len(pvals)] = pvals
    qvals = multipletests(full_p, method="fdr_bh")[1][: len(pvals)]

    sig = [
        (int(p_hits[i]), tf_names[int(t_hits[i])], float(qvals[i]))
        for i in np.where(qvals < q_thresh)[0]
    ]
    if not sig:
        return {"tf_uniq": 0, "tf_dup": 0.0, "top_tfs": "None"}
    sig.sort(key=lambda x: x[2])
    uniq = len({x[1] for x in sig})
    top_str = ", ".join(f"P{p}:{tf}({q:.1e})" for p, tf, q in sig[:5])
    return {
        "tf_uniq": uniq,
        "tf_dup": round(len(sig) / max(uniq, 1), 2),
        "top_tfs": top_str,
    }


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


def evaluate_kang_ifn_decoupling(
    c_tr_bar: np.ndarray,
    s_tr: np.ndarray,
    c_te_bar: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    lib_tr: np.ndarray | None = None,
    lib_te: np.ndarray | None = None,
    row_normalize: bool = False,
    allow_signed: bool = False,
    donors_te: np.ndarray | None = None,
) -> dict:
    """Measure cross-donor IFN-beta detection AUC and within-stim cell-type leakage eta^2.

    For count-scale models (cNMF, scHPF), passing per-cell total UMI counts (lib_tr, lib_te)
    projects usages onto the exact same log1p(CP10K) scale as log-normalized models, removing
    inter-lineage library-size confounding without introducing compositional row-sum closure bias.
    For signed unconstrained models (LDVAE, PCA), setting allow_signed=True checks both +z_k
    and -z_k directions on training donors so sign convention never penalizes AUC.
    """
    tr_bin = (s_tr == "stim").astype(int)
    te_bin = (s_te == "stim").astype(int)

    if lib_tr is not None and lib_te is not None:
        c_tr_eval = np.log1p(np.maximum(c_tr_bar, 0.0) * (1e4 / np.maximum(lib_tr.reshape(-1, 1), 1.0)))
        c_te_eval = np.log1p(np.maximum(c_te_bar, 0.0) * (1e4 / np.maximum(lib_te.reshape(-1, 1), 1.0)))
    else:
        c_tr_eval = np.asarray(c_tr_bar, dtype=np.float64)
        c_te_eval = np.asarray(c_te_bar, dtype=np.float64)

    if row_normalize:
        c_tr_eval = c_tr_eval / np.maximum(c_tr_eval.sum(axis=1, keepdims=True), 1e-12)
        c_te_eval = c_te_eval / np.maximum(c_te_eval.sum(axis=1, keepdims=True), 1e-12)

    raw_aucs = [float(roc_auc_score(tr_bin, c_tr_eval[:, j])) for j in range(c_tr_eval.shape[1])]
    if allow_signed:
        eff_aucs = [max(a, 1.0 - a) for a in raw_aucs]
        ifn_idx = int(np.argmax(eff_aucs))
        sign = 1.0 if raw_aucs[ifn_idx] >= 0.5 else -1.0
    else:
        ifn_idx = int(np.argmax(raw_aucs))
        sign = 1.0

    def _eta2(vals: np.ndarray, labels: np.ndarray) -> float:
        ss_tot = float(np.sum((vals - vals.mean()) ** 2))
        ss_bet = sum(
            float((labels == ct).sum()) * ((float(vals[labels == ct].mean()) - float(vals.mean())) ** 2)
            for ct in np.unique(labels)
        )
        return ss_bet / max(ss_tot, 1e-12)

    ifn_score_te = sign * c_te_eval[:, ifn_idx]
    ifn_auc = float(roc_auc_score(te_bin, ifn_score_te))

    st_m = s_te == "stim"
    eta2_aligned = _eta2(ifn_score_te[st_m], y_te[st_m])
    eta2_raw = _eta2(sign * np.asarray(c_te_bar, dtype=np.float64)[st_m, ifn_idx], y_te[st_m])

    out: dict = {
        "ifn_idx": ifn_idx,
        "ifn_auc": round(ifn_auc, 4),
        "ifn_ct_eta2": round(eta2_aligned, 4),
        "ifn_ct_eta2_raw": round(eta2_raw, 4),
    }

    if donors_te is not None:
        per_donor: dict[str, dict[str, float]] = {}
        for d in sorted(np.unique(donors_te).tolist()):
            dm = donors_te == d
            d_auc = float(roc_auc_score(te_bin[dm], ifn_score_te[dm]))
            d_st = dm & st_m
            d_eta2 = _eta2(ifn_score_te[d_st], y_te[d_st])
            per_donor[str(d)] = {"ifn_auc": round(d_auc, 4), "ifn_ct_eta2": round(d_eta2, 4)}
        out["per_donor"] = per_donor
    return out


def bootstrap_r2_and_paired_wilcoxon(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    ref_model: str = "scManifold-NMF",
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict]:
    """Compute per-cell bootstrap 95% CI on R^2 and BH-adjusted paired Wilcoxon p-values on squared errors."""
    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    var_y = max(float(np.var(y)), 1e-10)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))

    ref_se = (y - np.asarray(preds_by_model[ref_model], dtype=np.float64)) ** 2
    rows: list[dict] = []
    p_indices: list[int] = []
    raw_pvals: list[float] = []

    for mname, pred in preds_by_model.items():
        p_arr = np.asarray(pred, dtype=np.float64)
        se = (y - p_arr) ** 2
        r2_pt = 1.0 - float(np.mean(se) / var_y)
        # Paired bootstrap over cells
        y_b = y[boot_idx]
        se_b = se[boot_idx]
        var_b = np.maximum(np.var(y_b, axis=1), 1e-10)
        r2_b = 1.0 - (np.mean(se_b, axis=1) / var_b)
        ci_lo, ci_hi = float(np.quantile(r2_b, 0.025)), float(np.quantile(r2_b, 0.975))
        rho_pt = float(spearmanr(y, p_arr).statistic)

        pval = float("nan")
        if mname != ref_model:
            diff = se - ref_se  # > 0 means baseline has larger error than ref_model
            if float(np.max(np.abs(diff))) > 1e-12:
                pval = float(wilcoxon(ref_se, se, alternative="two-sided").pvalue)
            else:
                pval = 1.0
            p_indices.append(len(rows))
            raw_pvals.append(pval)

        rows.append({
            "model": mname,
            "r2": round(r2_pt, 4),
            "r2_ci_lo": round(ci_lo, 4),
            "r2_ci_hi": round(ci_hi, 4),
            "spearman_rho": round(rho_pt, 4),
            "wilcoxon_p_vs_ours": pval,
            "wilcoxon_q_vs_ours": float("nan"),
        })

    if raw_pvals:
        qvals = multipletests(raw_pvals, method="fdr_bh")[1]
        for idx, q in zip(p_indices, qvals):
            rows[idx]["wilcoxon_q_vs_ours"] = float(q)
    return rows
