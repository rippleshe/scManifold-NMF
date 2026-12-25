"""Rebuild strictly zero-leakage cross-donor Kang2018 (GSE96583 batch2) from official NCBI GEO raw counts.

Strict donor-first protocol:
  1. Download official NCBI GEO GSE96583 batch2 raw counts (GSM2560248 ctrl, GSM2560249 stim),
     gene list (GSE96583_batch2.genes.tsv.gz), and singlet metadata (GSE96583_batch2.total.tsne.df.tsv.gz).
  2. Filter to singlets with valid cell-type & donor annotations (matching existing 24,673 cells).
  3. Split donors FIRST:
       - train: donors {1015, 1016, 1244, 1256, 1488} (zero overlap with val/test)
       - validation: donor 1039
       - test: donors {101, 107}
  4. Fit gene filter (min_cells >= 3) and Seurat v3 top-2,000 HVG selection STRICTLY on the
     5 training donors ONLY (never touching validation donor 1039 or test donors 101 & 107).
  5. Preserve raw UMI counts in layers['counts'] and compute normalize_total(target_sum=1e4) + log1p
     per cell independently -> X. Save to data/kang2018_donor_strict/.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as sio
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "_cache" / "gse96583_batch2"
OUT_DIR = DATA_DIR / "kang2018_donor_strict"

URLS = {
    "ctrl_mtx": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_2.1.mtx.gz",
    "ctrl_barcodes": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_barcodes.tsv.gz",
    "stim_mtx": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_2.2.mtx.gz",
    "stim_barcodes": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_barcodes.tsv.gz",
    "genes": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.genes.tsv.gz",
    "meta": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.total.tsne.df.tsv.gz",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_all() -> dict[str, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, url in URLS.items():
        dst = CACHE_DIR / Path(url).name
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"Downloading {url} -> {dst.name} ...", flush=True)
            urllib.request.urlretrieve(url, dst)
        paths[key] = dst
    return paths


def _read_mtx_gz(path: Path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as f:
        mat = sio.mmread(f)
    # GEO 10x mtx is (genes x cells) -> transpose to (cells x genes)
    return mat.T.tocsr().astype(np.float32)


def _read_lines_gz(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main() -> None:
    paths = _download_all()

    genes_raw = [line.split("\t") for line in _read_lines_gz(paths["genes"])]
    gene_symbols = [parts[1] if len(parts) > 1 else parts[0] for parts in genes_raw]

    bc_ctrl = _read_lines_gz(paths["ctrl_barcodes"])
    bc_stim = _read_lines_gz(paths["stim_barcodes"])
    x_ctrl = _read_mtx_gz(paths["ctrl_mtx"])
    x_stim = _read_mtx_gz(paths["stim_mtx"])
    assert x_ctrl.shape == (len(bc_ctrl), len(gene_symbols)), f"ctrl shape mismatch: {x_ctrl.shape}"
    assert x_stim.shape == (len(bc_stim), len(gene_symbols)), f"stim shape mismatch: {x_stim.shape}"

    x_all = sparse.vstack([x_ctrl, x_stim], format="csr")
    obs_barcodes = bc_ctrl + bc_stim
    obs_stim = ["ctrl"] * len(bc_ctrl) + ["stim"] * len(bc_stim)

    meta = pd.read_csv(paths["meta"], sep="\t")
    print("GEO metadata columns:", list(meta.columns), "rows:", len(meta), flush=True)
    # Align metadata rows cleanly with concatenated (ctrl + stim) barcodes
    if len(meta) != len(obs_barcodes):
        raise RuntimeError(f"Metadata row count {len(meta)} != total barcodes {len(obs_barcodes)}")

    # Match legacy singlet selection when available; otherwise apply direct GEO singlet filter
    ref_lbl_path = DATA_DIR / "kang2018" / "labels_for_evaluation.csv"
    geo_keys = list(zip(obs_barcodes, obs_stim))
    key_to_pos = {k: i for i, k in enumerate(geo_keys)}

    matched_pos = []
    ref_lbl = pd.read_csv(ref_lbl_path) if ref_lbl_path.exists() else None
    if ref_lbl is not None:
        for row in ref_lbl.itertuples(index=False):
            k = (str(row.cell_id), str(row.stim))
            if k in key_to_pos:
                matched_pos.append(key_to_pos[k])
    if ref_lbl is None or len(matched_pos) != len(ref_lbl):
        singlet_mask = (meta["multiplets"].astype(str) == "singlet") & meta["cell"].notna() & meta["ind"].notna()
        matched_pos = np.where(singlet_mask.values)[0].tolist()
        labels_out = pd.DataFrame({
            "cell_id": [obs_barcodes[i] for i in matched_pos],
            "cell_type": meta["cell"].astype(str).values[matched_pos],
            "stim": [obs_stim[i] for i in matched_pos],
            "donor": meta["ind"].astype(int).astype(str).values[matched_pos],
        })
        print(f"Used GEO singlet filter: n={len(labels_out)}", flush=True)
    else:
        labels_out = ref_lbl[["cell_id", "cell_type", "stim", "donor"]].copy()
        labels_out["donor"] = labels_out["donor"].astype(str)
        print(f"Exact 1-to-1 barcode+stim match with existing 24,673 singlets verified! (n={len(matched_pos)})", flush=True)

    x_sub = x_all[matched_pos].tocsr()
    # Deduplicate gene symbols cleanly (same as scanpy var_names_make_unique)
    adata_full = ad.AnnData(
        X=x_sub,
        obs=pd.DataFrame(
            {
                "cell_type": labels_out["cell_type"].astype(str).values,
                "stim": labels_out["stim"].astype(str).values,
                "donor": labels_out["donor"].astype(str).values,
            },
            index=pd.Index(labels_out["cell_id"].astype(str).values, name="cell_id"),
        ),
        var=pd.DataFrame(index=pd.Index(gene_symbols, name="gene")),
    )
    adata_full.var_names_make_unique()
    adata_full.obs_names_make_unique()

    # STRICT DONOR-FIRST SPLIT BEFORE ANY GENE FILTERING OR HVG SELECTION
    donors = labels_out["donor"].astype(str).values
    split = np.full(len(donors), "train", dtype=object)
    split[donors == "1039"] = "validation"
    split[np.isin(donors, ["101", "107"])] = "test"
    split = split.astype(str)

    tr_mask = split == "train"
    tr_donors = sorted(set(donors[tr_mask].tolist()))
    va_donors = sorted(set(donors[split == "validation"].tolist()))
    te_donors = sorted(set(donors[split == "test"].tolist()))
    assert set(tr_donors).isdisjoint(va_donors) and set(tr_donors).isdisjoint(te_donors) and set(va_donors).isdisjoint(te_donors)

    # 1. Filter min_cells >= 3 STRICTLY on training donors only
    ad_tr = adata_full[tr_mask].copy()
    sc.pp.filter_genes(ad_tr, min_cells=3)
    # 2. Seurat v3 top 2,000 HVGs STRICTLY on raw counts of training donors only
    sc.pp.highly_variable_genes(ad_tr, flavor="seurat_v3", n_top_genes=2000, subset=False)
    hvg_genes = ad_tr.var_names[ad_tr.var["highly_variable"].values].tolist()
    assert len(hvg_genes) == 2000, f"Expected 2000 HVGs, got {len(hvg_genes)}"

    legacy_path = DATA_DIR / "kang2018" / "model_input.h5ad"
    hvg_overlap = None
    if legacy_path.exists():
        legacy_ad = ad.read_h5ad(legacy_path)
        hvg_overlap = len(set(hvg_genes) & set(legacy_ad.var_names.tolist()))
        print(f"Strict train-donor HVG count: {len(hvg_genes)} (overlap with legacy random-split HVGs: {hvg_overlap}/2000)", flush=True)
    else:
        print(f"Strict train-donor HVG count: {len(hvg_genes)}", flush=True)

    # Subset ALL cells to train-selected HVGs; keep raw counts in layers['counts']; compute per-cell log1p(CP10K)
    adata_out = adata_full[:, hvg_genes].copy()
    counts_csr = adata_out.X.tocsr().astype(np.float32)
    adata_out.layers["counts"] = counts_csr.copy()
    # Cell-independent library normalization: matches existing data pipeline (hvg/full = 1.000)
    sc.pp.normalize_total(adata_out, target_sum=1e4)
    sc.pp.log1p(adata_out)
    adata_out.X = sparse.csr_matrix(adata_out.X, dtype=np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    adata_out.write_h5ad(OUT_DIR / "model_input.h5ad", compression="gzip")

    labels_save = labels_out.copy()
    labels_save["cell_id"] = adata_out.obs_names.tolist()
    labels_save.to_csv(OUT_DIR / "labels_for_evaluation.csv", index=False)

    split_df = pd.DataFrame({"cell_id": adata_out.obs_names.tolist(), "split": split})
    split_df.to_csv(OUT_DIR / "split_manifest.csv", index=False)

    manifest = {
        "dataset": "Kang2018 GSE96583 batch2 singlets (Ctrl vs IFN-beta PBMC) — Strict Train-Donor HVG",
        "geo_accession": "GSE96583",
        "geo_samples": ["GSM2560248 (ctrl)", "GSM2560249 (stim)"],
        "raw_genes_total": int(adata_full.n_vars),
        "n_cells": int(adata_out.n_obs),
        "n_hvg": 2000,
        "hvg_protocol": "donor-first split -> min_cells>=3 & seurat_v3 top-2000 HVGs fitted strictly on 5 train donors only",
        "hvg_overlap_with_legacy_random_split": (int(hvg_overlap) if hvg_overlap is not None else None),
        "donors": {"train": tr_donors, "validation": va_donors, "test": te_donors},
        "split_counts": {
            "train": int((split == "train").sum()),
            "validation": int((split == "validation").sum()),
            "test": int((split == "test").sum()),
        },
        "normalization": "per-cell normalize_total(target_sum=1e4) + log1p on 2000 HVGs; raw UMI counts in layers['counts']",
        "source_sha256": {k: _sha256(p) for k, p in paths.items()},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved strict zero-leakage kang2018_donor dataset -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
