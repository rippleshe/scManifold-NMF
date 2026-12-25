"""Native AnnData / Scanpy integration for scManifold-NMF (lazy optional dependency).

Follows AnnData 0.13+ and Scanpy 1.12+ contracts:
  - Copy-on-write / view-safe mutation checks (never mutates views or touches layers[None]).
  - Input scale contract warning when raw un-normalized integer counts are passed.
  - Strict gene-name alignment via `var_names` during out-of-sample projection so silent
    gene-order mismatches are impossible.
  - Native single-pass sparse CSR projection on unseen query AnnData objects.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from .graph import GraphBundle

if TYPE_CHECKING:
    from .model import ScManifoldNMF


def _get_anndata_matrix(adata: Any, layer: str | None = None):
    """Safely extract expression matrix from AnnData without triggering layers[None] bugs."""
    if layer is not None:
        if layer not in adata.layers:
            avail = [k for k in adata.layers.keys() if k is not None]
            raise KeyError(f"Layer '{layer}' not found in adata.layers (available: {avail}).")
        return adata.layers[layer]
    return adata.X


def _warn_if_raw_counts(mat: np.ndarray | sparse.spmatrix, layer: str | None) -> None:
    """Guard against silent scale mismatch (passing raw UMI counts instead of log1p-CP10K)."""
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
    is_integer_like = bool(np.allclose(sample, np.rint(sample), atol=1e-4))
    if is_integer_like:
        src_desc = f"adata.layers['{layer}']" if layer is not None else "adata.X"
        warnings.warn(
            f"{src_desc} appears to contain raw un-normalized integer counts (max={max_val:.1f}). "
            "scManifold-NMF expects library-normalized log1p(CP10K) expression "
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
    """Align query AnnData columns strictly to training gene order (zero silent drift)."""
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

    # Zero-fill missing genes cleanly while keeping sparse CSR when query is sparse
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


def _write_adata_obs_slots(
    adata: Any,
    c_bar: np.ndarray,
    key_added: str,
) -> None:
    c_f32 = np.asarray(c_bar, dtype=np.float32)
    c_unit = (c_f32 / np.maximum(np.linalg.norm(c_f32, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    adata.obsm[f"X_{key_added}"] = c_f32
    adata.obsm[f"X_{key_added}_unit"] = c_unit


def fit_anndata(
    adata: Any,
    n_components: int = 10,
    layer: str | None = None,
    key_added: str = "scmanifold_nmf",
    lambda_man: float = 1.0,
    ortho_beta: float = 0.25,
    lambda_b: float = 1.0,
    basal_mode: str = "closed_form",
    kkt_steps: int = 4,
    gamma_prox: float = 0.25,
    k_nbr: int = 15,
    steps: int = 280,
    seed: int = 42,
    device: str | None = None,
    bundle: GraphBundle | None = None,
    copy: bool = False,
) -> tuple["ScManifoldNMF", Any]:
    """Fit ScManifoldNMF on an AnnData object and write standard scverse slots.

    Writes:
      - `adata.obsm[f"X_{key_added}"]`      : (N, K) non-negative cell program usages (L1-aligned).
      - `adata.obsm[f"X_{key_added}_unit"]` : (N, K) L2-normalized spherical manifold coordinates
        ready for `sc.pp.neighbors(adata, use_rep=f"X_{key_added}_unit")`.
      - `adata.varm[f"{key_added}_H"]`      : (G, K) gene program loadings (`H_bar.T`).
      - `adata.var[f"{key_added}_basal"]`   : (G,) non-negative closed-form ridge basal offset `b`.
      - `adata.uns[key_added]`              : training metadata, hyperparameters, and ordered `var_names`.
    """
    from .model import ScManifoldNMF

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
        raise ValueError("adata.var_names must be unique before fitting scManifold-NMF.")

    x_mat = _get_anndata_matrix(adata, layer=layer)
    _warn_if_raw_counts(x_mat, layer=layer)

    model = ScManifoldNMF(
        n_components=n_components,
        lambda_man=lambda_man,
        ortho_beta=ortho_beta,
        lambda_b=lambda_b,
        basal_mode=basal_mode,
        kkt_steps=kkt_steps,
        gamma_prox=gamma_prox,
        k_nbr=k_nbr,
        steps=steps,
        seed=seed,
        device=device,
    )
    model.fit(x_mat, bundle=bundle)
    model.feature_names_in_ = np.asarray(var_names, dtype=np.str_)

    assert model._fit_res is not None
    _write_adata_obs_slots(adata, model._fit_res["c_bar"], key_added=key_added)
    adata.varm[f"{key_added}_H"] = model.components_.T.astype(np.float32)
    if model.basal_offset_ is not None:
        adata.var[f"{key_added}_basal"] = model.basal_offset_.astype(np.float32)

    adata.uns[key_added] = {
        "n_components": int(n_components),
        "lambda_man": float(lambda_man),
        "ortho_beta": float(ortho_beta),
        "lambda_b": float(lambda_b),
        "basal_mode": str(basal_mode),
        "kkt_steps": int(kkt_steps),
        "gamma_prox": float(gamma_prox),
        "k_nbr": int(k_nbr),
        "steps": int(steps),
        "seed": int(seed),
        "layer": layer,
        "var_names": var_names,
        "elapsed_seconds": float(model._fit_res["elapsed_seconds"]),
        "dead_factors": int(model._fit_res["dead_factors"]),
    }
    return model, adata


def transform_anndata(
    model: "ScManifoldNMF",
    adata_query: Any,
    layer: str | None = None,
    key_added: str = "scmanifold_nmf",
    allow_missing_genes: bool = False,
    copy: bool = False,
) -> Any:
    """Project an unseen query AnnData onto a fitted ScManifoldNMF model in a single pass.

    Automatically enforces gene-name order alignment against `model.feature_names_in_`
    and uses native sparse CSR CPU projection whenever the query matrix is sparse.
    """
    if model._fit_res is None:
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
    if model.feature_names_in_ is not None:
        x_aligned, n_missing = _align_query_matrix(
            adata_query,
            train_genes=model.feature_names_in_.tolist(),
            layer=layer,
            allow_missing_genes=allow_missing_genes,
        )
        if n_missing > 0:
            warnings.warn(
                f"{n_missing}/{len(model.feature_names_in_)} training genes were absent in "
                "adata_query and zero-filled prior to projection.",
                UserWarning,
                stacklevel=2,
            )
    else:
        if adata_query.n_vars != model.components_.shape[1]:
            raise ValueError(
                f"Query gene count ({adata_query.n_vars}) does not match fitted model "
                f"({model.components_.shape[1]})."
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
    key: str = "scmanifold_nmf",
    n_genes: int = 15,
) -> dict[str, list[tuple[str, float]]]:
    """Return top-loaded marker genes and L1-normalized weights for each program P0..P{K-1}."""
    h_key = f"{key}_H"
    if h_key not in adata.varm:
        raise KeyError(f"'{h_key}' not found in adata.varm. Fit scManifold-NMF first.")
    h_gk = np.asarray(adata.varm[h_key], dtype=np.float32)
    genes = [str(g) for g in adata.var_names.tolist()]
    k_prog = h_gk.shape[1]
    n_top = min(int(n_genes), len(genes))
    out: dict[str, list[tuple[str, float]]] = {}
    for p in range(k_prog):
        order = np.argsort(h_gk[:, p])[::-1][:n_top]
        out[f"P{p}"] = [(genes[i], round(float(h_gk[i, p]), 6)) for i in order]
    return out
