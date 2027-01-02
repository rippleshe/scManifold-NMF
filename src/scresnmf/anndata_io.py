"""Native AnnData / Scanpy integration for scResNMF.

Follows AnnData 0.13+ and Scanpy 1.12+ contracts:
  - Copy-on-write / view-safe mutation checks (never mutates views or touches layers[None]).
  - Input scale contract warning when raw un-normalized integer counts are passed.
  - Strict gene-name alignment via `var_names` during out-of-sample projection.
  - Native single-pass sparse CSR projection on unseen query AnnData objects.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from .manifold import ScResNMF


def _get_anndata_matrix(adata: Any, layer: str | None = None):
    if layer is not None:
        if layer not in adata.layers:
            avail = [k for k in adata.layers.keys() if k is not None]
            raise KeyError(f"Layer '{layer}' not found in adata.layers (available: {avail}).")
        return adata.layers[layer]
    return adata.X


def _warn_if_raw_counts(mat: np.ndarray | sparse.spmatrix, layer: str | None) -> None:
    if sparse.issparse(mat):
        data = mat.data
        if data.size == 0:
            return
        sample = data[: min(data.size, 20000)]
    else:
        arr = np.asarray(mat)
        if arr.size == 0:
            return
        sample = arr.ravel()[: min(arr.size, 20000)]

    max_val = float(np.max(sample))
    if max_val <= 15.0:
        return
    if bool(np.allclose(sample, np.rint(sample), atol=1e-4)):
        src_desc = f"adata.layers['{layer}']" if layer is not None else "adata.X"
        warnings.warn(
            f"{src_desc} appears to contain raw un-normalized integer counts (max={max_val:.1f}). "
            "scResNMF expects library-normalized log1p(CP10K) expression "
            "(e.g., sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)).",
            UserWarning,
            stacklevel=3,
        )


def _align_query_matrix(
    adata_query: Any,
    train_genes: list[str],
    layer: str | None = None,
    allow_missing_genes: bool = False,
) -> tuple[np.ndarray | sparse.csr_matrix, int]:
    q_genes = [str(g) for g in adata_query.var_names.tolist()]
    if len(set(q_genes)) != len(q_genes):
        raise ValueError("adata_query.var_names contains duplicate gene names; deduplicate before transform.")

    x_q = _get_anndata_matrix(adata_query, layer=layer)
    if q_genes == train_genes:
        return (x_q.tocsr() if sparse.issparse(x_q) else np.asarray(x_q, dtype=np.float32)), 0

    q_index = {g: i for i, g in enumerate(q_genes)}
    missing = [g for g in train_genes if g not in q_index]
    if missing and not allow_missing_genes:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"adata_query is missing {len(missing)}/{len(train_genes)} training genes "
            f"(e.g., {preview}). Pass allow_missing_genes=True to zero-fill missing genes."
        )

    n_obs = int(adata_query.n_obs)
    n_tr_g = len(train_genes)
    if not missing:
        col_order = np.asarray([q_index[g] for g in train_genes], dtype=np.int64)
        if sparse.issparse(x_q):
            return x_q.tocsc()[:, col_order].tocsr().astype(np.float32, copy=False), 0
        return np.ascontiguousarray(np.asarray(x_q, dtype=np.float32)[:, col_order]), 0

    present_tr = [ti for ti, g in enumerate(train_genes) if g in q_index]
    present_q = [q_index[train_genes[ti]] for ti in present_tr]
    if sparse.issparse(x_q):
        sub = x_q.tocsc()[:, present_q].tocoo()
        remapped_cols = np.asarray(present_tr, dtype=np.int64)[sub.col]
        aligned = sparse.csr_matrix(
            (sub.data.astype(np.float32, copy=False), (sub.row, remapped_cols)),
            shape=(n_obs, n_tr_g),
            dtype=np.float32,
        )
        return aligned, len(missing)

    arr_q = np.asarray(x_q, dtype=np.float32)
    aligned_dense = np.zeros((n_obs, n_tr_g), dtype=np.float32)
    aligned_dense[:, present_tr] = arr_q[:, present_q]
    return aligned_dense, len(missing)


def _write_adata_obs_slots(adata: Any, c_mat: np.ndarray, key_added: str) -> None:
    c_f32 = np.asarray(c_mat, dtype=np.float32)
    c_sum = c_f32.sum(axis=1, keepdims=True)
    c_prop = np.zeros_like(c_f32, dtype=np.float32)
    np.divide(c_f32, np.maximum(c_sum, 1e-12), out=c_prop, where=c_sum > 1e-12)
    adata.obsm[f"X_{key_added}"] = c_f32
    adata.obsm[f"X_{key_added}_prop"] = c_prop


def fit_anndata(
    adata: Any,
    n_components: int = 10,
    layer: str | None = None,
    key_added: str = "scresnmf",
    copy: bool = False,
    **kwargs: Any,
) -> tuple["ScResNMF", Any]:
    """Fit ScResNMF on an AnnData object and write standard scverse slots."""
    from .manifold import ScResNMF

    if copy or getattr(adata, "is_view", False):
        if getattr(adata, "is_view", False) and not copy:
            warnings.warn(
                "Input AnnData is a view; materializing a copy before writing results "
                "(AnnData 0.13 copy-on-write safety).",
                UserWarning,
                stacklevel=2,
            )
        adata = adata.copy()

    var_names = [str(g) for g in adata.var_names.tolist()]
    if len(set(var_names)) != len(var_names):
        raise ValueError("adata.var_names must be unique before fitting scResNMF.")

    x_mat = _get_anndata_matrix(adata, layer=layer)
    _warn_if_raw_counts(x_mat, layer=layer)

    model = ScResNMF(n_components=n_components, **kwargs).fit(x_mat)
    model.feature_names_in_ = np.asarray(var_names, dtype=np.str_)

    c_train = model.transform(x_mat)
    dead = int(np.sum((c_train.sum(axis=0) <= 1e-12) | (model.components_.sum(axis=1) <= 1e-10)))
    _write_adata_obs_slots(adata, c_train, key_added=key_added)
    adata.varm[f"{key_added}_H"] = model.components_.T.astype(np.float32)
    adata.varm[f"{key_added}_H_bary"] = model.barycenters_.T.astype(np.float32)
    adata.varm[f"{key_added}_W"] = model.projection_.astype(np.float32)

    meta = {
        "n_components": int(n_components),
        "alpha_auto": float(getattr(model, "alpha_", 0.0)),
        "layer": layer,
        "var_names": var_names,
        "dead_factors": dead,
    }
    for k, v in kwargs.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            meta[k] = v
    adata.uns[key_added] = meta
    return model, adata


def transform_anndata(
    model: "ScResNMF",
    adata_query: Any,
    layer: str | None = None,
    key_added: str = "scresnmf",
    allow_missing_genes: bool = False,
    copy: bool = False,
) -> Any:
    """Project an unseen query AnnData onto a fitted ScResNMF model in a single pass."""
    if not hasattr(model, "projection_"):
        raise RuntimeError("Model must be fitted before calling transform_anndata().")

    if copy or getattr(adata_query, "is_view", False):
        if getattr(adata_query, "is_view", False) and not copy:
            warnings.warn(
                "Query AnnData is a view; materializing a copy before writing projections.",
                UserWarning,
                stacklevel=2,
            )
        adata_query = adata_query.copy()

    x_raw = _get_anndata_matrix(adata_query, layer=layer)
    _warn_if_raw_counts(x_raw, layer=layer)

    n_missing = 0
    feat_names = getattr(model, "feature_names_in_", None)
    if feat_names is not None:
        x_aligned, n_missing = _align_query_matrix(
            adata_query,
            train_genes=feat_names.tolist(),
            layer=layer,
            allow_missing_genes=allow_missing_genes,
        )
        if n_missing > 0:
            warnings.warn(
                f"{n_missing}/{len(feat_names)} training genes were absent in "
                "adata_query and zero-filled prior to projection.",
                UserWarning,
                stacklevel=2,
            )
    else:
        if adata_query.n_vars != model.projection_.shape[0]:
            raise ValueError(
                f"Query gene count ({adata_query.n_vars}) does not match fitted model "
                f"({model.projection_.shape[0]})."
            )
        x_aligned = x_raw.tocsr() if sparse.issparse(x_raw) else np.asarray(x_raw, dtype=np.float32)

    c_query = model.transform(x_aligned)
    _write_adata_obs_slots(adata_query, c_query, key_added=key_added)
    adata_query.uns[f"{key_added}_query"] = {
        "n_components": int(model.n_components),
        "n_missing_genes": int(n_missing),
        "layer": layer,
    }
    return adata_query


def get_program_markers(
    adata: Any,
    key: str = "scresnmf",
    n_genes: int = 15,
    score: str = "expression",
) -> dict[str, list[tuple[str, float]]]:
    """Return top marker genes for each NNLS program P0..P{K-1}.

    score='expression' ranks directly by NNLS dictionary loadings H*_{kg};
    score='specificity' ranks by relative share H*_{kg} / sum_l H*_{lg}.
    """
    h_key = f"{key}_H"
    if h_key not in adata.varm:
        raise KeyError(f"'{h_key}' not found in adata.varm. Fit scResNMF first.")
    h_gk = np.asarray(adata.varm[h_key], dtype=np.float32)
    if score == "expression":
        rank_mat = h_gk / np.maximum(h_gk.sum(axis=0, keepdims=True), 1e-12)
    elif score == "specificity":
        rank_mat = h_gk / np.maximum(h_gk.sum(axis=1, keepdims=True), 1e-12)
    else:
        raise ValueError("score must be 'expression' or 'specificity'.")
    genes = [str(g) for g in adata.var_names.tolist()]
    k_prog = h_gk.shape[1]
    n_top = min(int(n_genes), len(genes))
    out: dict[str, list[tuple[str, float]]] = {}
    for p in range(k_prog):
        order = np.argsort(rank_mat[:, p])[::-1][:n_top]
        out[f"P{p}"] = [(genes[i], round(float(rank_mat[i, p]), 6)) for i in order]
    return out
