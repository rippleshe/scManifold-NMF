"""Kang2018 eight-donor leave-one-donor-out evaluation against published baselines."""

from __future__ import annotations
import sys
import gzip
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
from scipy import io as sio, sparse
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.run_jbhi import (
    ROOT,
    OUT_DIR,
    FROZEN,
    VIZ_DIR,
    PRIMARY,
    CONTROLS,
    fit_projection,
    _cleanup,
)
from benchmarks.jbhi.baselines import (
    fit_gnmf_baseline,
    fit_scpnmf_baseline,
    infer_gnmf_oos,
    infer_scpnmf_oos,
)
from benchmarks.jbhi.prepare_all_real_datasets import full_transcriptome_cp10k_train_hvg
from benchmarks.jbhi.metrics import (
    CachedManifoldEvaluator,
    hvg_cosine_ref,
    reference_pca_coords,
    row_l2,
    rare_celltype_recall_summary,
    h_intrinsic_summary,
)

DONORS_ALL: tuple[str, ...] = (
    "101",
    "107",
    "1015",
    "1016",
    "1039",
    "1244",
    "1256",
    "1488",
)
K_DIM = 12
FOLD_SEED = 42


def _read_mtx_gz(path: Path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as f:
        mat = sio.mmread(f)
    return mat.T.tocsr().astype(np.float32)


def _read_lines_gz(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_full_kang2018_35k() -> tuple[sparse.csr_matrix, np.ndarray, pd.DataFrame]:
    """Load all 24,673 singlets x 35,635 genes from read-only GEO GSE96583 batch2 files."""
    cache = ROOT / "data" / "_cache" / "gse96583_batch2"
    genes_raw = [
        line.split("\t")
        for line in _read_lines_gz(cache / "GSE96583_batch2.genes.tsv.gz")
    ]
    gene_symbols = [parts[1] if len(parts) > 1 else parts[0] for parts in genes_raw]

    bc_ctrl = _read_lines_gz(cache / "GSM2560248_barcodes.tsv.gz")
    bc_stim = _read_lines_gz(cache / "GSM2560249_barcodes.tsv.gz")
    x_ctrl = _read_mtx_gz(cache / "GSM2560248_2.1.mtx.gz")
    x_stim = _read_mtx_gz(cache / "GSM2560249_2.2.mtx.gz")
    x_all = sparse.vstack([x_ctrl, x_stim], format="csr")
    obs_barcodes = bc_ctrl + bc_stim
    obs_stim = ["ctrl"] * len(bc_ctrl) + ["stim"] * len(bc_stim)

    meta = pd.read_csv(cache / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t")
    assert len(meta) == len(obs_barcodes), (
        f"Metadata length {len(meta)} != barcodes {len(obs_barcodes)}"
    )

    singlet_mask = (
        (meta["multiplets"].astype(str) == "singlet")
        & meta["cell"].notna()
        & meta["ind"].notna()
    )
    matched_pos = np.where(singlet_mask.values)[0]

    # Make unique gene names identical to Scanpy var_names_make_unique
    ad_tmp = ad.AnnData(
        X=sparse.csr_matrix((1, len(gene_symbols)), dtype=np.float32),
        var=pd.DataFrame(index=pd.Index(gene_symbols, name="gene")),
    )
    ad_tmp.var_names_make_unique()
    uniq_genes = np.asarray(ad_tmp.var_names.astype(str).tolist(), dtype=object)

    counts_full = x_all[matched_pos].tocsr().astype(np.float32)
    obs_df = pd.DataFrame(
        {
            "cell_id": [obs_barcodes[i] for i in matched_pos],
            "cell_type": meta["cell"].astype(str).values[matched_pos],
            "stim": [obs_stim[i] for i in matched_pos],
            "donor": meta["ind"].astype(int).astype(str).values[matched_pos],
        }
    )
    assert len(obs_df) == 24673, f"Expected 24,673 singlets, got {len(obs_df)}"
    assert sorted(obs_df["donor"].unique().tolist()) == sorted(DONORS_ALL)
    return counts_full, uniq_genes, obs_df


def _stratified_cap_indices(
    n_tr: int,
    strata: np.ndarray,
    cap: int = 10500,
    seed: int = 42,
) -> np.ndarray:
    if n_tr <= cap:
        return np.arange(n_tr, dtype=np.int64)
    rng = np.random.default_rng(seed)
    picked = []
    for st in np.unique(strata):
        c_i = np.where(strata == st)[0]
        take = max(min(len(c_i), 40), int(round(cap * len(c_i) / n_tr)))
        picked.append(rng.choice(c_i, size=min(take, len(c_i)), replace=False))
    return np.sort(np.concatenate(picked))


def main():
    path = FROZEN / "audit_kang8donor_lodo_by_donor.csv"
    frozen = pd.read_csv(path)
    frozen = frozen[frozen.model.isin(CONTROLS)]
    rows = []
    counts_all, genes_all, obs_all = load_full_kang2018_35k()
    regimes = (
        ("Kang2018_Ctrl_LODO", obs_all["stim"].values == "ctrl"),
        ("Kang2018_CtrlStim_LODO", np.ones(len(obs_all), dtype=bool)),
    )

    for reg_name, reg_mask in regimes:
        reg_idx = np.where(reg_mask)[0]
        cnt_reg = counts_all[reg_idx]
        obs_reg = obs_all.iloc[reg_idx].reset_index(drop=True)
        donors_reg = obs_reg["donor"].values
        y_reg = obs_reg["cell_type"].values
        stim_reg = obs_reg["stim"].values

        for d_idx, test_donor in enumerate(DONORS_ALL):
            print(reg_name, test_donor, flush=True)
            te_mask = donors_reg == test_donor
            tr_mask = ~te_mask

            # Strict per-fold full-transcriptome CP10K + 7-donor train-only 2,000 HVG selection
            x_log_hvg, cnt_hvg, hvg_idx, med_hvg_sum = (
                full_transcriptome_cp10k_train_hvg(
                    cnt_reg, genes_all, tr_mask=tr_mask, n_hvg=2000, min_cells=10
                )
            )
            g_names_fold = genes_all[hvg_idx]

            x_tr_full = x_log_hvg[tr_mask].toarray().astype(np.float32)
            x_te = x_log_hvg[te_mask].toarray().astype(np.float32)

            y_tr_full = y_reg[tr_mask]
            y_te = y_reg[te_mask]
            stim_tr_full = stim_reg[tr_mask]

            # Stratified 10.5k cap for Ctrl+Stim (matches original protocol; Ctrl is already 9.6k-11.9k)
            if reg_name == "Kang2018_CtrlStim_LODO" and len(x_tr_full) > 10500:
                strata = np.asarray(
                    [f"{c}__{s}" for c, s in zip(y_tr_full, stim_tr_full)]
                )
                cap_idx = _stratified_cap_indices(
                    len(x_tr_full), strata, cap=10500, seed=FOLD_SEED + d_idx
                )
                x_tr = x_tr_full[cap_idx]

                y_tr = y_tr_full[cap_idx]
            else:
                x_tr = x_tr_full

                y_tr = y_tr_full

            # Evaluators built strictly from training stats -> held-out donor
            ev_hvg = CachedManifoldEvaluator(
                hvg_cosine_ref(x_tr, x_te), max_sub=1500, seed=FOLD_SEED
            )
            ev_pca = CachedManifoldEvaluator(
                reference_pca_coords(x_tr, x_te, 30, FOLD_SEED)[1],
                max_sub=1500,
                seed=FOLD_SEED,
            )

            model = fit_projection(x_tr, K_DIM, FOLD_SEED)
            c_tr_u = row_l2(model["c_tr_raw"])
            query = model["encoder"].transform(x_te)
            c_te_u = row_l2(query)
            gh = ev_hvg.evaluate(
                c_te_u,
                compute_trust=False,
                compute_spearman=True,
                compute_multi_k=False,
            )
            gp = ev_pca.evaluate(
                c_te_u,
                compute_trust=False,
                compute_spearman=True,
                compute_multi_k=False,
            )
            rr = rare_celltype_recall_summary(
                c_tr_u,
                c_te_u,
                y_tr,
                y_te,
                y_full_for_freq=y_tr_full,
                rare_thresh=0.02,
                k_nbr=15,
            )
            sil = float(silhouette_score(c_te_u, y_te, metric="euclidean"))
            hi = h_intrinsic_summary(model["h_bar"], g_names_fold)
            rec_r = np.corrcoef(
                x_te.ravel(), model["encoder"].inverse_transform(query).ravel()
            )[0, 1]
            rows.append(
                {
                    "regime": reg_name,
                    "heldout_donor": test_donor,
                    "model": PRIMARY,
                    "n_tr": len(x_tr),
                    "n_te": len(x_te),
                    "k_dim": K_DIM,
                    "hvg_demap": gh["geodesic_spearman"],
                    "pca30_demap": gp["geodesic_spearman"],
                    "knn_15": gh["knn_pres"],
                    "celltype_acc": rr["celltype_acc"],
                    "celltype_macro_f1": rr["celltype_macro_f1"],
                    "rare_recall": rr["rare_recall"],
                    "rare_f1": rr["rare_f1"],
                    "silhouette": round(sil, 4),
                    "offdiag_cos": hi["offdiag_cos"],
                    "recon_r": rec_r,
                }
            )

            if reg_name == "Kang2018_Ctrl_LODO" and test_donor == "1256":
                import umap

                umap_cfg = dict(n_neighbors=15, min_dist=0.35, metric="euclidean", random_state=FOLD_SEED)
                u_scresnmf = umap.UMAP(**umap_cfg).fit_transform(c_te_u).astype(np.float32)

                sp_fit = fit_scpnmf_baseline(x_tr, latent_dim=K_DIM, seed=FOLD_SEED)
                sp_te = row_l2(infer_scpnmf_oos(sp_fit, x_te)["c_bar"])
                u_scpnmf = umap.UMAP(**umap_cfg).fit_transform(sp_te).astype(np.float32)
                del sp_fit, sp_te

                gn_fit = fit_gnmf_baseline(x_tr, latent_dim=K_DIM, seed=FOLD_SEED)
                gn_te = row_l2(infer_gnmf_oos(gn_fit, x_te)["c_bar"])
                u_gnmf = umap.UMAP(**umap_cfg).fit_transform(gn_te).astype(np.float32)
                del gn_fit, gn_te

                np.savez_compressed(
                    VIZ_DIR / "fig5_donor_1256_cache.npz",
                    donor1256__scResNMF__umap2d=u_scresnmf,
                    donor1256__scPNMF__umap2d=u_scpnmf,
                    donor1256__GNMF__umap2d=u_gnmf,
                    donor1256__scResNMF__h_bar=model["h_bar"].astype(np.float32),
                    donor1256__scResNMF__c_te=c_te_u.astype(np.float32),
                    donor1256__genes=np.asarray(g_names_fold, dtype=np.str_),
                    donor1256__y_te=np.asarray(y_te, dtype=np.str_),
                )

            del model
            _cleanup()
    df = pd.concat([pd.DataFrame(rows), frozen], ignore_index=True)
    if (
        df.groupby(["regime", "heldout_donor"])[["n_tr", "n_te", "k_dim"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Fold sizes or ranks differ from the reference benchmark.")
    df.to_csv(OUT_DIR / path.name, index=False)
    df.groupby(["regime", "model"]).mean(numeric_only=True).to_csv(
        OUT_DIR / "donor_means.csv", float_format="%.6f"
    )


if __name__ == "__main__":
    main()
