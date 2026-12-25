"""Download and construct strictly leak-free external biological validation datasets (raw UMI counts).

Builds 3 independent, authoritative NCBI GEO datasets (CPU/network only — zero GPU usage):
  1. szabo2019_tcell   (GSE126030, Szabo et al., Nature Communications 2019):
     4 independent human donors x 4 physical organs (Lung, Bone marrow, Lymph node, Blood) x
     paired Resting vs anti-CD3/CD28 T-cell activation. Raw UMI counts, 100% physical metadata.
  2. haber2017_salmhelm (GSE92332, Haber et al., Nature 2017):
     Mouse small intestinal epithelium (Control vs Salmonella & H. polygyrus Day3/Day10) across
     8 original author epithelial lineages and mouse replicate batches. Raw UMI counts.
  3. pancreas_e12_e15  (GSE132188, Bastidas-Ponce et al., Development 2019):
     Full 4 real physical embryonic sampling days (E12.5, E13.5, E14.5, E15.5) raw 10x UMI counts
     for physical wall-clock developmental time extrapolation (zero pseudotime circularity).

Strict AnnData 0.13 / Scanpy 1.12 contracts:
  - Raw integer UMI counts preserved in `adata.layers["counts"]` (CSR float32).
  - Log1p(CP10K) normalized expression in `adata.X` (CSR float32).
  - Train/val/test split performed BEFORE gene filtering & Seurat v3 top-2000 HVG selection.
  - SHA-256 provenance recorded in each dataset's `manifest.json`.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests
import scanpy as sc
from scipy import io as sio
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, chunk_size: int = 1 << 20) -> Path:
    import subprocess

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"  [CACHE] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    print(f"  [DL] {url} -> {dst.name} ...", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    # Use system curl.exe with auto-resume and stall detection (much faster & more resilient on NCBI FTP)
    cmd = [
        "curl.exe", "-f", "-L", "-C", "-",
        "--retry", "5", "--retry-delay", "3",
        "--connect-timeout", "20", "--speed-limit", "10240", "--speed-time", "30",
        "-sS", "-o", str(tmp), url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback cleanly to requests if curl fails
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink()
        with requests.get(url, stream=True, timeout=(20, 60)) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
    tmp.replace(dst)
    print(f"  [OK] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dst


def _finalize_h5ad_with_train_hvg(
    adata_raw: ad.AnnData,
    split_arr: np.ndarray,
    out_dir: Path,
    manifest_extra: dict,
    n_top_genes: int = 2000,
    min_cells_gene: int = 3,
    min_genes_cell: int = 200,
) -> None:
    """Strictly split -> filter cells -> train-only gene filter + Seurat v3 HVG -> save H5AD + CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    adata_raw = adata_raw.copy()
    adata_raw.obs["split"] = split_arr.astype(str)

    # Cell QC (strictly per-cell, zero cross-cell leakage)
    n_genes_per_cell = np.asarray((adata_raw.X > 0).sum(axis=1)).ravel()
    total_counts = np.asarray(adata_raw.X.sum(axis=1)).ravel()
    keep_cells = (n_genes_per_cell >= min_genes_cell) & (total_counts >= 500)
    adata_raw = adata_raw[keep_cells].copy()

    # Save full-gene raw-count cache for donor-fold CV scripts (e.g., fold-wise train-donor HVG!)
    full_path = out_dir / "full_raw_counts.h5ad"
    adata_raw.write_h5ad(full_path, compression="gzip")

    tr_mask = adata_raw.obs["split"].values == "train"
    ad_tr = adata_raw[tr_mask].copy()
    sc.pp.filter_genes(ad_tr, min_cells=min_cells_gene)
    sc.pp.highly_variable_genes(ad_tr, flavor="seurat_v3", n_top_genes=n_top_genes, subset=False)
    hvgs = ad_tr.var_names[ad_tr.var["highly_variable"].values].tolist()
    del ad_tr

    ad_sub = adata_raw[:, hvgs].copy()
    raw_csr = sparse.csr_matrix(ad_sub.X, dtype=np.float32)
    ad_sub.layers["counts"] = raw_csr.copy()

    # CP10K log1p normalization strictly using full-transcriptome library size from adata_raw (or HVG-aligned?)
    # Match existing Kang2018 & Scanpy contract: normalize_total(1e4) + log1p on the 2000-HVG count slice
    # Wait: check rebuild_kang2018_donor_strict.py convention — standard CP10K on HVG slice or full?
    # Using full-cell total UMI counts preserves exact physical molecule fractions across subsets!
    lib = np.maximum(np.asarray(adata_raw.X.sum(axis=1), dtype=np.float64).ravel(), 1.0)
    scale = (1e4 / lib).astype(np.float32)
    x_norm = raw_csr.multiply(scale[:, None]).tocsr()
    x_norm.data = np.log1p(x_norm.data).astype(np.float32)
    ad_sub.X = x_norm

    ad_sub.uns["matrix_semantics"] = {
        "X": "log1p(CP10K using full-transcriptome library size)",
        "layers.counts": "raw integer UMI counts on train-only top-2000 Seurat v3 HVGs",
    }
    ad_sub.write_h5ad(out_dir / "model_input.h5ad", compression="gzip")

    lbl_df = ad_sub.obs.copy()
    lbl_df.insert(0, "cell_id", ad_sub.obs_names.astype(str))
    lbl_df.to_csv(out_dir / "labels_for_evaluation.csv", index=False, encoding="utf-8")

    sp_df = pd.DataFrame({"cell_id": ad_sub.obs_names.astype(str), "split": ad_sub.obs["split"].astype(str).values})
    sp_df.to_csv(out_dir / "split_manifest.csv", index=False, encoding="utf-8")

    manifest = {
        **manifest_extra,
        "n_cells": int(ad_sub.n_obs),
        "n_genes_hvg": int(ad_sub.n_vars),
        "n_genes_full": int(adata_raw.n_vars),
        "split_counts": {k: int(v) for k, v in pd.Series(ad_sub.obs["split"].values).value_counts().items()},
        "model_input_sha256": _sha256(out_dir / "model_input.h5ad"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [SAVED] {out_dir.name}: {ad_sub.n_obs} cells x {ad_sub.n_vars} HVGs (full={adata_raw.n_vars}), splits={manifest['split_counts']}", flush=True)


# =============================================================================
# 1. GSE126030 (Szabo et al., Nature Communications 2019) — 4 Human Donors x 4 Organs x anti-CD3/CD28
# =============================================================================
def build_szabo2019() -> None:
    print("\n=== [1/3] Building GSE126030 (Szabo et al., Nature Communications 2019) ===", flush=True)
    out_dir = DATA_DIR / "szabo2019_tcell"
    if (out_dir / "model_input.h5ad").exists() and (out_dir / "full_raw_counts.h5ad").exists():
        print("  [SKIP] szabo2019_tcell already built.", flush=True)
        return

    cdir = CACHE_DIR / "gse126030"
    tar_path = _download("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126030/suppl/GSE126030_RAW.tar", cdir / "GSE126030_RAW.tar")
    mat_path = _download("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126030/matrix/GSE126030_series_matrix.txt.gz", cdir / "GSE126030_series_matrix.txt.gz")

    # Parse exact sample metadata programmatically from GEO series matrix
    txt = gzip.decompress(mat_path.read_bytes()).decode("utf-8", errors="ignore")
    titles, gsms, donors, tissues, stims = [], [], [], [], []
    for line in txt.splitlines():
        if line.startswith("!Sample_title"):
            titles = [s.strip('"') for s in line.split("\t")[1:]]
        elif line.startswith("!Sample_geo_accession"):
            gsms = [s.strip('"') for s in line.split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            vals = [s.strip('"') for s in line.split("\t")[1:]]
            if vals and vals[0].startswith("donor:"):
                donors = [v.split(":", 1)[1].strip() for v in vals]
            elif vals and vals[0].startswith("tissue:"):
                tissues = [v.split(":", 1)[1].strip() for v in vals]
            elif vals and vals[0].startswith("stimulation:"):
                stims = ["stim" if "CD3" in v else "ctrl" for v in vals]

    meta_by_gsm = {
        gsm: {"sample": t, "donor": d, "tissue": tis, "stim": st}
        for gsm, t, d, tis, st in zip(gsms, titles, donors, tissues, stims)
    }
    print(f"  Parsed {len(meta_by_gsm)} samples from GSE126030 series matrix.", flush=True)

    # Extract and load each gzipped count matrix as sparse CSR (capped at 2,000 cells/sample max if huge)
    rng = np.random.default_rng(2027)
    adatas: list[ad.AnnData] = []
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".txt.gz")]
        for m in sorted(members, key=lambda x: x.name):
            gsm = m.name.split("_")[0]
            if gsm not in meta_by_gsm:
                continue
            info = meta_by_gsm[gsm]
            raw_bytes = tf.extractfile(m).read()
            df = pd.read_csv(io.BytesIO(gzip.decompress(raw_bytes)), sep="\t")
            # Szabo matrices have columns: Accession, Gene, cell1, cell2, ...
            if not pd.api.types.is_numeric_dtype(df.iloc[:, 1]):
                gene_names = df.iloc[:, 1].astype(str).values
                mat_df = df.iloc[:, 2:]
            else:
                gene_names = df.iloc[:, 0].astype(str).values
                mat_df = df.iloc[:, 1:]

            # Subsample per sample if > 1800 cells so total ~24,000 balanced across all 16 donor x organ x stim
            n_c = mat_df.shape[1]
            if n_c > 1800:
                keep_idx = np.sort(rng.choice(n_c, size=1800, replace=False))
                mat_df = mat_df.iloc[:, keep_idx]

            # Transpose to cells x genes CSR float32 (exact raw UMI integers)
            vals = np.maximum(mat_df.to_numpy(dtype=np.float32).T, 0.0)
            csr = sparse.csr_matrix(vals)
            cell_ids = [f"{info['sample']}_{c}" for c in mat_df.columns]
            a = ad.AnnData(
                X=csr,
                obs=pd.DataFrame({
                    "sample": info["sample"],
                    "donor": info["donor"],
                    "tissue": info["tissue"],
                    "stim": info["stim"],
                    "cell_type": info["tissue"],  # Physical organ-of-origin (100% experimental metadata!)
                }, index=cell_ids),
                var=pd.DataFrame(index=pd.Index(gene_names, name="gene")),
            )
            a.var_names_make_unique()
            adatas.append(a)
            print(f"    loaded {gsm} ({info['donor']} | {info['tissue']} | {info['stim']}): {a.n_obs} cells x {a.n_vars} genes", flush=True)

    adata = ad.concat(adatas, axis=0, join="inner")
    # Default main split: Train = Tissue donor 1 + Blood donor A; Test = Tissue donor 2 + Blood donor B
    # (Full 2-fold cross-donor CV swaps both halves cleanly in run_external_bio_validation.py!)
    donors_vec = adata.obs["donor"].astype(str).values
    split = np.where(np.isin(donors_vec, ["Tissue donor 2", "Blood donor B"]), "test", "train")
    _finalize_h5ad_with_train_hvg(
        adata, split, out_dir,
        manifest_extra={
            "source": "NCBI GEO GSE126030 (Szabo et al., Nature Communications 2019)",
            "source_tar_sha256": _sha256(tar_path),
            "perturbation": "anti-CD3/CD28 T Cell Activator vs Resting (none)",
            "confounder_metadata": "4 physical anatomical organs (Lung, Bone marrow, Lymph node, Blood) across 4 human donors",
        },
    )


# =============================================================================
# 2. GSE92332_SalmHelm (Haber et al., Nature 2017) — Intestinal Epithelium Pathogen Infection
# =============================================================================
def build_haber2017() -> None:
    print("\n=== [2/3] Building GSE92332_SalmHelm (Haber et al., Nature 2017) ===", flush=True)
    out_dir = DATA_DIR / "haber2017_salmhelm"
    if (out_dir / "model_input.h5ad").exists() and (out_dir / "full_raw_counts.h5ad").exists():
        print("  [SKIP] haber2017_salmhelm already built.", flush=True)
        return

    cdir = CACHE_DIR / "gse92332"
    gz_path = _download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92332/suppl/GSE92332_SalmHelm_UMIcounts.txt.gz",
        cdir / "GSE92332_SalmHelm_UMIcounts.txt.gz",
    )
    df = pd.read_csv(gz_path, sep="\t", index_col=0)
    genes = df.index.astype(str).values
    cols = df.columns.astype(str).tolist()
    # Format: B1_AAACATACCACAAC_Control_Enterocyte.Progenitor
    batches, conds, ctypes = [], [], []
    for c in cols:
        parts = c.split("_")
        batches.append(parts[0])
        conds.append(parts[2] if len(parts) >= 4 else "Unknown")
        ctypes.append("_".join(parts[3:]) if len(parts) >= 4 else "Unknown")

    csr = sparse.csr_matrix(np.maximum(df.to_numpy(dtype=np.float32).T, 0.0))
    adata = ad.AnnData(
        X=csr,
        obs=pd.DataFrame({
            "batch": batches,
            "condition": conds,
            "stim": ["ctrl" if x == "Control" else "stim" for x in conds],
            "cell_type": ctypes,
        }, index=cols),
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    )
    adata.var_names_make_unique()
    print("  Haber condition x batch table:", flush=True)
    print(pd.crosstab(adata.obs["condition"], adata.obs["batch"]).to_string(), flush=True)

    # Strict mouse-batch holdout if each condition has >=2 batches; otherwise stratified 70/10/20
    ctab = pd.crosstab(adata.obs["condition"], adata.obs["batch"])
    test_batches = []
    for cond_name in ctab.index:
        present_b = [b for b in ctab.columns if ctab.loc[cond_name, b] > 0]
        if len(present_b) >= 2:
            test_batches.append(sorted(present_b)[-1])
    if len(test_batches) == len(ctab.index):
        split = np.where(adata.obs["batch"].isin(test_batches).values, "test", "train")
        split_desc = f"strict mouse-batch holdout (test batches={test_batches})"
    else:
        rng = np.random.default_rng(2027)
        split = np.full(adata.n_obs, "train", dtype=object)
        strata = (adata.obs["condition"].astype(str) + "_" + adata.obs["cell_type"].astype(str)).values
        for st in np.unique(strata):
            idx = np.where(strata == st)[0].copy()
            rng.shuffle(idx)
            n_te = max(1, int(round(0.25 * len(idx))))
            split[idx[:n_te]] = "test"
        split = split.astype(str)
        split_desc = "stratified 75/25 holdout"

    _finalize_h5ad_with_train_hvg(
        adata, split, out_dir,
        manifest_extra={
            "source": "NCBI GEO GSE92332_SalmHelm_UMIcounts.txt.gz (Haber et al., Nature 2017)",
            "source_gz_sha256": _sha256(gz_path),
            "split_protocol": split_desc,
            "perturbation": "Control vs Salmonella & H. polygyrus (Day 3 / Day 10) infection across 8 epithelial cell types",
        },
    )


# =============================================================================
# 3. GSE132188 (Bastidas-Ponce et al., Development 2019) — Full 4 Real Embryonic Days E12.5–E15.5
# =============================================================================
def build_pancreas_e12_e15() -> None:
    print("\n=== [3/3] Building GSE132188 Pancreas E12.5–E15.5 (Real Physical Embryonic Days) ===", flush=True)
    out_dir = DATA_DIR / "pancreas_e12_e15"
    if (out_dir / "model_input.h5ad").exists() and (out_dir / "full_raw_counts.h5ad").exists():
        print("  [SKIP] pancreas_e12_e15 already built.", flush=True)
        return

    cdir = CACHE_DIR / "gse132188"
    tar_path = _download("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132188/suppl/GSE132188_RAW.tar", cdir / "GSE132188_RAW.tar")

    day_map = {
        "E12_5": 12.5,
        "E13_5": 13.5,
        "E14_5": 14.5,
        "E15_5": 15.5,
    }
    rng = np.random.default_rng(2027)
    adatas: list[ad.AnnData] = []
    with tarfile.open(tar_path, "r") as outer_tf:
        for m in sorted(outer_tf.getmembers(), key=lambda x: x.name):
            if not m.name.endswith(".tar.gz"):
                continue
            day_tag = next((k for k in day_map if k in m.name), None)
            if day_tag is None:
                continue
            day_val = day_map[day_tag]
            inner_bytes = outer_tf.extractfile(m).read()
            with tarfile.open(fileobj=io.BytesIO(inner_bytes), mode="r:gz") as inner_tf:
                names = inner_tf.getnames()
                mtx_n = next(n for n in names if n.endswith(".mtx") or n.endswith(".mtx.gz"))
                bc_n = next(n for n in names if "barcodes" in n)
                gn_n = next(n for n in names if "genes" in n or "features" in n)

                def _read_member(nm: str) -> bytes:
                    b = inner_tf.extractfile(nm).read()
                    return gzip.decompress(b) if nm.endswith(".gz") else b

                mtx = sio.mmread(io.BytesIO(_read_member(mtx_n))).T.tocsr().astype(np.float32)
                bcs = [ln.strip() for ln in _read_member(bc_n).decode("utf-8").splitlines() if ln.strip()]
                gns_raw = [ln.strip().split("\t") for ln in _read_member(gn_n).decode("utf-8").splitlines() if ln.strip()]
                gns = [p[1] if len(p) > 1 else p[0] for p in gns_raw]

                # Basic per-cell QC BEFORE stratified subsample per embryonic day
                n_g = np.asarray((mtx > 0).sum(axis=1)).ravel()
                tot = np.asarray(mtx.sum(axis=1)).ravel()
                ok = np.where((n_g >= 500) & (tot >= 1500))[0]
                # Cap at 3,500 cells per embryonic day -> 14,000 total balanced across E12.5, E13.5, E14.5, E15.5
                if len(ok) > 3500:
                    ok = np.sort(rng.choice(ok, size=3500, replace=False))

                a = ad.AnnData(
                    X=mtx[ok].tocsr(),
                    obs=pd.DataFrame({
                        "embryonic_day_str": day_tag,
                        "embryonic_day": np.full(len(ok), day_val, dtype=np.float32),
                        "cell_type": day_tag,  # Physical developmental day label
                    }, index=[f"{day_tag}_{bcs[i]}" for i in ok]),
                    var=pd.DataFrame(index=pd.Index(gns, name="gene")),
                )
                a.var_names_make_unique()
                adatas.append(a)
                print(f"    loaded {day_tag} (day={day_val}): {a.n_obs} cells (from {len(bcs)} raw) x {a.n_vars} genes", flush=True)

    adata = ad.concat(adatas, axis=0, join="inner")
    # Stratified 70% train / 10% val / 20% test within each physical embryonic day
    days = adata.obs["embryonic_day_str"].values
    split = np.empty(adata.n_obs, dtype=object)
    for d in np.unique(days):
        idx = np.where(days == d)[0].copy()
        rng.shuffle(idx)
        n_tr = int(round(0.70 * len(idx)))
        n_va = int(round(0.10 * len(idx)))
        split[idx[:n_tr]] = "train"
        split[idx[n_tr : n_tr + n_va]] = "validation"
        split[idx[n_tr + n_va :]] = "test"

    _finalize_h5ad_with_train_hvg(
        adata, split.astype(str), out_dir,
        manifest_extra={
            "source": "NCBI GEO GSE132188_RAW.tar (Bastidas-Ponce et al., Development 2019)",
            "source_tar_sha256": _sha256(tar_path),
            "physical_ground_truth": "Real embryonic sampling days E12.5, E13.5, E14.5, E15.5 (zero expression-derived pseudotime)",
        },
        min_genes_cell=500,
    )


if __name__ == "__main__":
    build_szabo2019()
    build_haber2017()
    build_pancreas_e12_e15()
    print("\n[DONE] All 3 external raw-UMI-count GEO datasets built cleanly.", flush=True)
