"""Stage 3 Raw-Count Ambient RNA Validation (E6a + E6b) — Strictly Zero Plotting.

Validates the representation-space log-additive basal model against physical raw-UMI-count
ambient mixing (without claiming b is a dedicated droplet decontaminator):
  E6a: Physical raw-count soup spike-in on real Kang2018_donor & Pancreas raw UMI counts
       BEFORE normalize_total(1e4) + log1p:
         U_tilde_ig = Binomial(U_ig, 1 - rho) + Poisson(rho * lib_i * a_soup_g)
       sweeping known physical contamination ratio rho in {0.00, 0.05, 0.10, 0.20, 0.30}
       (3 seeds: 42, 43, 44). Measures:
         - monotonic dose-response of b(rho) and delta_b = b(rho) - b(0) vs true log1p(1e4 * rho * a_soup)
         - foreground dictionary fidelity cos(H(rho), H_clean)
         - downstream biological stability (Kang2018 IFN AUC/eta^2; Pancreas S/G2M R^2).
  E6b: Independent zero-spike-in real-data raw-count ectopic audit on Pancreas & Kang2018:
       quantifies ectopic raw CP10K in non-producer lineages and decomposes total basal mass
       into housekeeping vs ectopic ambient vs other low-dispersion expression.
"""
from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
from sklearn.neighbors import NearestNeighbors

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
from benchmarks.baselines import (
    fit_cnmf_baseline,
    fit_gnmf_baseline,
    fit_nmf_cd_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_nmf_cd_oos,
)
from benchmarks.data import _norm_log1p, load_real_dataset
from benchmarks.metrics import (
    cosine_matrix,
    evaluate_kang_ifn_decoupling,
    prepare_manifold_repr,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
SEEDS_3 = (42, 43, 44)


def _mix_raw_counts_physical(
    counts: np.ndarray,
    a_soup: np.ndarray,
    rho: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Physical raw-UMI ambient mixing preserving expected cell library size:
      U_tilde_ig = Binomial(U_ig, 1 - rho) + Poisson(rho * lib_i * a_soup_g).
    """
    if rho <= 0.0:
        return counts.astype(np.float32, copy=True)
    cnt_int = np.maximum(np.rint(counts), 0).astype(np.int64)
    lib = np.maximum(cnt_int.sum(axis=1, keepdims=True).astype(np.float64), 1.0)
    endog = rng.binomial(cnt_int, 1.0 - float(rho))
    amb = rng.poisson(float(rho) * lib * a_soup[None, :])
    return (endog + amb).astype(np.float32)


def _knn_r2(c_tr: np.ndarray, c_te: np.ndarray, y_tr: np.ndarray, y_te: np.ndarray, k_nbr: int = 15) -> float:
    nn = NearestNeighbors(n_neighbors=k_nbr, n_jobs=1).fit(c_tr)
    _, idx = nn.kneighbors(c_te)
    pred = y_tr[idx].mean(axis=1)
    return round(float(1.0 - np.mean((y_te - pred) ** 2) / max(float(np.var(y_te)), 1e-10)), 4)


def _matched_h_cos(h_ref: np.ndarray, h_cur: np.ndarray) -> float:
    sim = cosine_matrix(h_ref, h_cur)
    ri, ci = linear_sum_assignment(-sim)
    return round(float(np.mean(sim[ri, ci])), 4)


def run_e6a_rawcount_spikein() -> None:
    print("\n=== [E6a] Physical Raw-UMI Ambient Soup Spike-In (Pancreas & Kang2018, 3 seeds) ===", flush=True)
    rows: list[dict] = []
    rhos = (0.00, 0.05, 0.10, 0.20, 0.30)

    for rnm, k in (("pancreas", 10), ("kang2018_donor", 12)):
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        cnt_tr_clean = ds["counts"][tr]
        cnt_te_clean = ds["counts"][te]
        # True physical pseudobulk ambient soup profile strictly from training raw UMI counts
        gene_sums = np.maximum(cnt_tr_clean.sum(axis=0, dtype=np.float64), 0.0)
        a_soup = gene_sums / max(float(gene_sums.sum()), 1e-12)
        y_te = ds["y_all"][te]
        lbl_df = ds["labels_df"]

        for sd in SEEDS_3:
            clean_h_by_model: dict[str, np.ndarray] = {}
            clean_b_by_model: dict[str, np.ndarray] = {}

            for rho in rhos:
                rng = np.random.default_rng(sd * 1000 + int(round(rho * 100)))
                u_tr = _mix_raw_counts_physical(cnt_tr_clean, a_soup, rho, rng)
                u_te = _mix_raw_counts_physical(cnt_te_clean, a_soup, rho, rng)
                x_tr = _norm_log1p(u_tr)
                x_te = _norm_log1p(u_te)
                lib_tr = u_tr.sum(axis=1)
                lib_te = u_te.sum(axis=1)
                true_log_soup = np.log1p(1e4 * float(rho) * a_soup)

                bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

                for mname in ("scManifold-NMF (MU b)", "scManifold-NMF (Closed-Form b*)", "scManifold-NMF (w/o Basal)", "GNMF", "cNMF", "NMF-CD"):
                    if mname == "scManifold-NMF (MU b)":
                        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, basal_mode="mu")
                        inf = infer_oos(fit, x_te, device=DEV)
                        use_lib = False
                    elif mname == "scManifold-NMF (Closed-Form b*)":
                        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, basal_mode="closed_form")
                        inf = infer_oos(fit, x_te, device=DEV)
                        use_lib = False
                    elif mname == "scManifold-NMF (w/o Basal)":
                        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **BASE_PARAMS, use_bias=False)
                        inf = infer_oos(fit, x_te, device=DEV)
                        use_lib = False
                    elif mname == "GNMF":
                        fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=sd, device=DEV)
                        inf = infer_gnmf_oos(fit, x_te, steps=300)
                        use_lib = False
                    elif mname == "cNMF":
                        fit = fit_cnmf_baseline(u_tr, latent_dim=k, n_restarts=20, seed=sd, device=DEV)
                        inf = infer_cnmf_oos(fit, u_te, steps=500)
                        use_lib = True
                    else:
                        fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=sd)
                        inf = infer_nmf_cd_oos(fit, x_te)
                        use_lib = False

                    if rho == 0.0:
                        clean_h_by_model[mname] = fit["h_bar"].copy()
                        if fit.get("b_basal") is not None:
                            clean_b_by_model[mname] = fit["b_basal"].copy()

                    h_cos_clean = _matched_h_cos(clean_h_by_model[mname], fit["h_bar"])
                    b_vec = fit.get("b_basal")
                    b_sum = float(b_vec.sum()) if b_vec is not None else float("nan")
                    expm1_b_sum = float(np.expm1(b_vec).sum()) if b_vec is not None else float("nan")
                    b_vs_soup_rho = float(spearmanr(np.expm1(b_vec), a_soup).statistic) if b_vec is not None else float("nan")

                    db_soup_spearman = float("nan")
                    db_soup_pearson = float("nan")
                    db_sum = float("nan")
                    if b_vec is not None and rho > 0.0 and mname in clean_b_by_model:
                        delta_b = b_vec - clean_b_by_model[mname]
                        db_sum = float(delta_b.sum())
                        if delta_b.std() > 1e-12 and true_log_soup.std() > 1e-12:
                            db_soup_spearman = float(spearmanr(delta_b, true_log_soup).statistic)
                            db_soup_pearson = float(pearsonr(delta_b, true_log_soup).statistic)

                    rec: dict = {
                        "dataset": rnm, "rho_ambient": rho, "model": mname, "seed": sd,
                        "h_cos_vs_clean": h_cos_clean,
                        "b_sum": round(b_sum, 3) if np.isfinite(b_sum) else float("nan"),
                        "expm1_b_sum": round(expm1_b_sum, 1) if np.isfinite(expm1_b_sum) else float("nan"),
                        "delta_b_sum": round(db_sum, 3) if np.isfinite(db_sum) else float("nan"),
                        "b_vs_raw_soup_spearman": round(b_vs_soup_rho, 4) if np.isfinite(b_vs_soup_rho) else float("nan"),
                        "delta_b_vs_logsoup_spearman": round(db_soup_spearman, 4) if np.isfinite(db_soup_spearman) else float("nan"),
                        "delta_b_vs_logsoup_pearson": round(db_soup_pearson, 4) if np.isfinite(db_soup_pearson) else float("nan"),
                    }

                    c_tr_r = prepare_manifold_repr(fit["c_bar"], False)
                    c_te_r = prepare_manifold_repr(inf["c_bar"], False)
                    if rnm == "pancreas":
                        s_tr = lbl_df["S_score"].values[tr].astype(np.float64)
                        s_te = lbl_df["S_score"].values[te].astype(np.float64)
                        g_tr = lbl_df["G2M_score"].values[tr].astype(np.float64)
                        g_te = lbl_df["G2M_score"].values[te].astype(np.float64)
                        rec["bio_metric_1"] = _knn_r2(c_tr_r, c_te_r, s_tr, s_te)
                        rec["bio_metric_2"] = _knn_r2(c_tr_r, c_te_r, g_tr, g_te)
                    else:
                        dec = evaluate_kang_ifn_decoupling(
                            fit["c_bar"], ds["stim"][tr], inf["c_bar"], y_te, ds["stim"][te],
                            lib_tr=(lib_tr if use_lib else None), lib_te=(lib_te if use_lib else None),
                        )
                        rec["bio_metric_1"] = dec["ifn_auc"]
                        rec["bio_metric_2"] = dec["ifn_ct_eta2"]
                    rows.append(rec)
            print(f"  [E6a] {rnm} seed={sd} done.", flush=True)
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e6a_rawcount_spikein_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df.columns if c not in ("dataset", "rho_ambient", "model", "seed")]
    summ = df.groupby(["dataset", "rho_ambient", "model"], sort=False)[num_cols].mean().reset_index()
    summ.to_csv(OUT_DIR / "e6a_rawcount_spikein_summary.csv", index=False, encoding="utf-8-sig")
    print(summ[["dataset", "rho_ambient", "model", "h_cos_vs_clean", "b_sum", "delta_b_vs_logsoup_pearson", "bio_metric_1", "bio_metric_2"]].round(4).to_string(index=False))
    gc.collect()
    torch.cuda.empty_cache()


def run_e6b_real_ectopic_audit() -> None:
    print("\n=== [E6b] Zero-Spike-In Real-Data Raw-Count Ectopic & Basal Mass Decomposition ===", flush=True)
    hk_prefixes = ("RPL", "RPS", "MT-", "MRPL", "MRPS", "EEF", "EIF", "TUBA", "TUBB", "TMSB", "ATP5", "NDUF", "COX", "UQCR")
    hk_exact = {"ACTB", "ACTG1", "B2M", "FTH1", "FTL", "MALAT1", "UBA52", "UBC", "GAPDH", "TPT1", "NACA", "PTMA", "GNAS", "OAZ1", "PPIA", "HSP90AA1", "HSP90AB1", "HSPA8", "H3F3A", "H3F3B", "FAU", "RACK1", "BTF3"}

    specs = [
        (
            "pancreas", 10,
            ["Beta", "Alpha", "Delta", "Epsilon"],  # pure endocrine non-acinar cells
            ["Ctrb1", "Clps", "Pnliprp1", "Cela3b", "Cpa1", "Prss2", "Try5", "Pnlip", "Ctrl", "Cela2a"],
            ["Ins1", "Gcg", "Sst", "Ghrl", "Neurog3", "Top2a", "Mki67"],
        ),
        (
            "kang2018_donor", 12,
            ["CD4 T cells", "CD8 T cells", "B cells", "NK cells", "CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells"],  # non-erythroid/non-megakaryocyte
            ["HBB", "HBA1", "HBA2", "HBD", "PPBP", "PF4"],
            ["ISG15", "IFIT1", "MX1", "CD3D", "MS4A1", "S100A8", "NKG7"],
        ),
    ]

    summary_rows: list[dict] = []
    gene_rows: list[dict] = []

    for rnm, k, non_prod_cts, ectopic_markers, fg_markers in specs:
        ds = load_real_dataset(rnm, load_counts=True)
        tr = ds["split"] == "train"
        x_tr = ds["x_log1p"][tr]
        cnt_tr = ds["counts"][tr]
        y_tr = ds["y_all"][tr]
        genes = ds["gene_names"]
        g_map = {str(g).upper(): i for i, g in enumerate(genes)}

        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **BASE_PARAMS)
        b_vec = fit["b_basal"]
        x_mean = np.maximum(x_tr.mean(axis=0), 1e-8)

        # Raw pseudobulk soup log1p(CP10K)
        g_sums = cnt_tr.sum(axis=0, dtype=np.float64)
        raw_soup_logcp10k = np.log1p(1e4 * g_sums / max(float(g_sums.sum()), 1e-12))

        # Non-producer lineage raw CP10K & detection rate
        np_mask = np.isin(y_tr, non_prod_cts)
        cnt_np = cnt_tr[np_mask]
        lib_np = np.maximum(cnt_np.sum(axis=1, keepdims=True), 1.0)
        cp10k_np = cnt_np * (1e4 / lib_np)
        ect_mean_cp10k = cp10k_np.mean(axis=0)
        ect_det_rate = (cnt_np > 0).mean(axis=0)

        low_r = bnd.r_disp < 1.0
        rho_all = float(spearmanr(b_vec, raw_soup_logcp10k).statistic)
        rho_low = float(spearmanr(b_vec[low_r], raw_soup_logcp10k[low_r]).statistic)

        # Decompose total sum(b_g) into HK/OXPHOS vs known ectopic ambient vs other low-dispersion genes
        ect_upper = {g.upper() for g in ectopic_markers}
        is_ect = np.asarray([str(g).upper() in ect_upper for g in genes], dtype=bool)
        is_hk = np.asarray([(str(g).upper().startswith(hk_prefixes) or str(g).upper() in hk_exact) and (not is_ect[i]) for i, g in enumerate(genes)], dtype=bool)
        is_other = ~(is_ect | is_hk)
        b_tot = max(float(b_vec.sum()), 1e-12)

        summary_rows.append({
            "dataset": rnm,
            "b_vs_raw_soup_spearman_all2000": round(rho_all, 4),
            "b_vs_raw_soup_spearman_low_r": round(rho_low, 4),
            "b_mass_frac_hk_ribosomal_oxphos": round(float(b_vec[is_hk].sum() / b_tot), 4),
            "b_mass_frac_known_ectopic_ambient": round(float(b_vec[is_ect].sum() / b_tot), 4),
            "b_mass_frac_other_low_disp_genes": round(float(b_vec[is_other].sum() / b_tot), 4),
            "n_hk_genes_in_hvg": int(is_hk.sum()),
            "n_ectopic_markers_in_hvg": int(is_ect.sum()),
        })

        # Gene-level contrast table: ectopic ambient vs canonical HK vs foreground lineage markers
        top_hk_idx = np.where(is_hk)[0]
        top_hk_genes = [str(genes[i]) for i in top_hk_idx[np.argsort(b_vec[top_hk_idx])[-6:][::-1]]]
        for cat, glist in (("Ectopic_Ambient", ectopic_markers), ("Housekeeping_Top", top_hk_genes), ("Foreground_Marker", fg_markers)):
            for gn in glist:
                gi = g_map.get(gn.upper())
                if gi is None:
                    continue
                gene_rows.append({
                    "dataset": rnm, "category": cat, "gene": str(genes[gi]),
                    "r_disp": round(float(bnd.r_disp[gi]), 4),
                    "raw_nonproducer_cp10k": round(float(ect_mean_cp10k[gi]), 3),
                    "raw_nonproducer_det_frac": round(float(ect_det_rate[gi]), 4),
                    "mean_log1p_x": round(float(x_mean[gi]), 4),
                    "b_basal": round(float(b_vec[gi]), 4),
                    "b_over_x_mean": round(float(b_vec[gi] / x_mean[gi]), 4),
                    "h_bar_max_weight": round(float(fit["h_bar"][:, gi].max()), 5),
                })

    df_s = pd.DataFrame(summary_rows)
    df_g = pd.DataFrame(gene_rows)
    df_s.to_csv(OUT_DIR / "e6b_real_basal_decomposition.csv", index=False, encoding="utf-8-sig")
    df_g.to_csv(OUT_DIR / "e6b_gene_level_ectopic_audit.csv", index=False, encoding="utf-8-sig")
    print(df_s.to_string(index=False))
    print("\n--- Sample Gene-Level Contrast (E6b) ---")
    print(df_g.groupby(["dataset", "category"], sort=False)[["r_disp", "raw_nonproducer_det_frac", "b_over_x_mean", "h_bar_max_weight"]].median().round(4).to_string())


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_e6a_rawcount_spikein()
    run_e6b_real_ectopic_audit()
    print(f"\n[DONE] Stage 3 raw-count ambient audit (E6a + E6b) finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)
