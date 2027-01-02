"""Full-transcriptome CP10K preprocessing for all real single-cell benchmark cohorts.

Implements the unified split-first, full-transcriptome CP10K protocol:
  1. Partition cells into stratified 70/10/20% train/validation/test splits
     (or donor-blocked 5/1/2 splits for multi-donor cohorts such as Kang2018).
  2. Perform cell-independent full-transcriptome library-size normalization
     (CP10K across all detected genes per cell) and log(1 + x) transformation.
     Because each cell's library size depends solely on its own transcriptome,
     this introduces zero cross-cell leakage while preventing post-HVG
     compositional distortion.
  3. Filter genes (min_cells >= 10) and select G = 2,000 highly variable genes
     strictly on training cells, then slice all splits onto that exact training
     gene index while preserving raw integer UMI counts in ``layers["counts"]``.
  4. Write unified artifacts matching ``benchmarks/data.py``:
     ``model_input.h5ad``, ``split_manifest.csv``, ``labels_for_evaluation.csv``,
     and ``manifest.json``.

Usage:
    python benchmarks/prepare_all_real_datasets.py --dataset pancreas --raw path/to/endocrinogenesis_day15.h5ad
    python benchmarks/prepare_all_real_datasets.py --dataset kang2018 --raw path/to/kang2018_raw.h5ad
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "jbhi"


def _to_csr_f32(mat) -> sparse.csr_matrix:
    if sparse.issparse(mat):
        return mat.tocsr().astype(np.float32)
    return sparse.csr_matrix(np.asarray(mat, dtype=np.float32))


def full_transcriptome_cp10k_train_hvg(
    counts_full: sparse.csr_matrix,
    gene_names_full: np.ndarray,
    tr_mask: np.ndarray,
    n_hvg: int = 2000,
    min_cells: int = 10,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, float]:
    """Normalize full-transcriptome counts per cell (CP10K + log1p), then select train-only HVGs.

    Returns ``(x_log1p_hvg, counts_hvg, hvg_global_idx, median_hvg_expm1_sum)``.
    """
    counts_csr = _to_csr_f32(counts_full)
    if counts_csr.nnz > 0 and float(counts_csr.data.min()) < 0.0:
        counts_csr = counts_csr.copy()
        np.maximum(counts_csr.data, 0.0, out=counts_csr.data)

    # 1. Cell-independent full-transcriptome CP10K + log1p across ALL genes (zero leakage).
    lib_size = np.asarray(counts_csr.sum(axis=1)).ravel().astype(np.float64)
    scale = np.where(lib_size > 0.0, 1e4 / np.maximum(lib_size, 1e-12), 0.0).astype(np.float32)
    x_cp10k_full = sparse.diags(scale) @ counts_csr
    x_log1p_full = x_cp10k_full.tocsr().copy()
    x_log1p_full.data = np.log1p(x_log1p_full.data).astype(np.float32)

    # 2. Filter genes and select 2,000 HVGs strictly on training cells.
    tr_idx = np.where(tr_mask)[0]
    cnt_tr = counts_csr[tr_idx]
    gene_nnz = np.asarray((cnt_tr > 0).sum(axis=0)).ravel()
    kept_genes = np.where(gene_nnz >= int(min_cells))[0]
    if len(kept_genes) < min(int(n_hvg), counts_csr.shape[1]):
        kept_genes = np.where(gene_nnz >= 1)[0]

    ad_tr = ad.AnnData(X=x_log1p_full[tr_idx][:, kept_genes].tocsr())
    ad_tr.var_names = pd.Index([str(g) for g in gene_names_full[kept_genes]])
    ad_tr.layers["counts"] = cnt_tr[:, kept_genes].tocsr()
    n_top = min(int(n_hvg), ad_tr.n_vars)
    try:
        sc.pp.highly_variable_genes(ad_tr, n_top_genes=n_top, flavor="seurat_v3", layer="counts")
    except Exception:
        sc.pp.highly_variable_genes(ad_tr, n_top_genes=n_top, flavor="seurat")
    hvg_local = np.where(ad_tr.var["highly_variable"].values)[0]
    hvg_global = kept_genes[hvg_local]

    # 3. Slice full-transcriptome log1p and raw counts onto exact training HVG index.
    x_log1p_hvg = x_log1p_full[:, hvg_global].tocsr().astype(np.float32)
    counts_hvg = counts_csr[:, hvg_global].tocsr().astype(np.float32)
    hvg_cp10k_sum = np.asarray(x_cp10k_full[:, hvg_global].sum(axis=1)).ravel()
    med_hvg_sum = float(np.median(hvg_cp10k_sum))
    return x_log1p_hvg, counts_hvg, hvg_global, med_hvg_sum


def _write_unified_cohort(
    out_dir: Path,
    x_log1p_hvg: sparse.csr_matrix,
    counts_hvg: sparse.csr_matrix,
    obs_df: pd.DataFrame,
    var_names: np.ndarray,
    splits: np.ndarray,
    meta: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ad_out = ad.AnnData(
        X=x_log1p_hvg,
        obs=obs_df.copy(),
        var=pd.DataFrame(index=pd.Index([str(g) for g in var_names])),
    )
    ad_out.layers["counts"] = counts_hvg
    ad_out.write_h5ad(str(out_dir / "model_input.h5ad"))

    split_df = pd.DataFrame({"cell_id": obs_df.index.astype(str), "split": splits.astype(str)})
    split_df.to_csv(out_dir / "split_manifest.csv", index=False)

    lbl_df = obs_df.copy()
    lbl_df.insert(0, "cell_id", obs_df.index.astype(str))
    lbl_df["split"] = splits.astype(str)
    lbl_df.to_csv(out_dir / "labels_for_evaluation.csv", index=False)

    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_stratified_cohort(
    raw_h5ad: Path,
    out_dir: Path,
    stratify_col: str | None = None,
    n_hvg: int = 2000,
    min_cells: int = 10,
    seed: int = 42,
) -> None:
    """Split a raw AnnData cohort 70/10/20% and apply full-transcriptome CP10K + train-only HVGs."""
    adata = sc.read_h5ad(str(raw_h5ad))
    adata.var_names_make_unique()
    n_cells = adata.n_obs
    idx = np.arange(n_cells)
    strat = adata.obs[stratify_col].astype(str).values if (stratify_col and stratify_col in adata.obs) else None

    tr_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat)
    strat_tmp = strat[tmp_idx] if strat is not None else None
    va_idx, te_idx = train_test_split(tmp_idx, test_size=2.0 / 3.0, random_state=seed, stratify=strat_tmp)

    splits = np.empty(n_cells, dtype=object)
    splits[tr_idx] = "train"
    splits[va_idx] = "validation"
    splits[te_idx] = "test"

    counts = _to_csr_f32(adata.layers["counts"] if "counts" in adata.layers else adata.X)
    genes_all = np.asarray(adata.var_names.astype(str).tolist(), dtype=object)
    x_hvg, cnt_hvg, hvg_idx, med_sum = full_transcriptome_cp10k_train_hvg(
        counts, genes_all, splits == "train", n_hvg=n_hvg, min_cells=min_cells
    )
    meta = {
        "source": str(raw_h5ad.name),
        "n_cells": int(n_cells),
        "n_genes_full": int(counts.shape[1]),
        "n_hvg": int(len(hvg_idx)),
        "full_transcriptome_cp10k": True,
        "median_hvg_expm1_sum": round(med_sum, 2),
        "split_counts": {k: int((splits == k).sum()) for k in ("train", "validation", "test")},
    }
    _write_unified_cohort(out_dir, x_hvg, cnt_hvg, adata.obs, genes_all[hvg_idx], splits, meta)


def prepare_donor_split_cohort(
    raw_h5ad: Path,
    out_dir: Path,
    donor_col: str = "donor",
    val_donors: tuple[str, ...] = ("1039",),
    test_donors: tuple[str, ...] = ("101", "107"),
    n_hvg: int = 2000,
    min_cells: int = 10,
) -> None:
    """Split a multi-donor cohort by donor (5 train / 1 val / 2 test) with full-transcriptome CP10K."""
    adata = sc.read_h5ad(str(raw_h5ad))
    adata.var_names_make_unique()
    col = donor_col if donor_col in adata.obs else "patient"
    donors = adata.obs[col].astype(str).values
    splits = np.full(adata.n_obs, "train", dtype=object)
    splits[np.isin(donors, list(val_donors))] = "validation"
    splits[np.isin(donors, list(test_donors))] = "test"

    counts = _to_csr_f32(adata.layers["counts"] if "counts" in adata.layers else adata.X)
    genes_all = np.asarray(adata.var_names.astype(str).tolist(), dtype=object)
    x_hvg, cnt_hvg, hvg_idx, med_sum = full_transcriptome_cp10k_train_hvg(
        counts, genes_all, splits == "train", n_hvg=n_hvg, min_cells=min_cells
    )
    meta = {
        "source": str(raw_h5ad.name),
        "n_cells": int(adata.n_obs),
        "n_genes_full": int(counts.shape[1]),
        "n_hvg": int(len(hvg_idx)),
        "full_transcriptome_cp10k": True,
        "median_hvg_expm1_sum": round(med_sum, 2),
        "val_donors": list(val_donors),
        "test_donors": list(test_donors),
        "split_counts": {k: int((splits == k).sum()) for k in ("train", "validation", "test")},
    }
    _write_unified_cohort(out_dir, x_hvg, cnt_hvg, adata.obs, genes_all[hvg_idx], splits, meta)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-transcriptome CP10K + train-only HVG preparation.")
    parser.add_argument("--dataset", required=True, choices=["pancreas", "pancreas_e12_e15", "bonemarrow", "paul15", "kang2018"])
    parser.add_argument("--raw", required=True, type=Path, help="Path to raw full-gene .h5ad file.")
    parser.add_argument("--stratify-col", default=None, help="Optional obs column for stratified splitting.")
    parser.add_argument("--n-hvg", type=int, default=2000)
    args = parser.parse_args()

    out_dir = DATA_DIR / ("kang2018_donor_strict" if args.dataset == "kang2018" else args.dataset)
    if args.dataset == "kang2018":
        prepare_donor_split_cohort(args.raw, out_dir, n_hvg=args.n_hvg)
    else:
        prepare_stratified_cohort(args.raw, out_dir, stratify_col=args.stratify_col, n_hvg=args.n_hvg)
    print(f"[DONE] Prepared full-transcriptome CP10K splits in {out_dir}")


if __name__ == "__main__":
    main()
