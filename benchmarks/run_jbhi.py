"""Evaluate scResNMF against published single-cell factorization baselines. Run as a script."""

from pathlib import Path
import sys
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = ROOT / "results" / "study"
FROZEN = ROOT / "results" / "frozen"
VIZ_DIR = OUT_DIR / "viz_cache"
VIZ_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scresnmf.manifold import ScResNMF, deconvolve_programs, memberships
from benchmarks.jbhi.baselines import fit_schpf_baseline, infer_schpf_oos
from benchmarks.validate_first_principles import fit_candidate as _fit_val_cand, transform_np as _transform_np
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from benchmarks.jbhi.data import (
    NOISE_SPECS,
    SYNTHETIC_DATASETS,
    apply_nb_noise,
    generate_complex_manifold,
    load_real_dataset,
)
from benchmarks.jbhi.metrics import (
    CachedDiffusionEvaluator,
    CachedManifoldEvaluator,
    align_and_score_synthetic,
    h_intrinsic_summary,
    hvg_cosine_ref,
    linear_ridge_probe_r2,
    load_pathway_libraries,
    marker_specificity_continuous,
    rare_celltype_recall_summary,
    reference_pca_coords,
    row_l2,
    run_unified_ora,
    stability_multik,
    stratified_bootstrap_r2,
)
from benchmarks.jbhi.protocol import (
    DEV,
    REAL_SEEDS,
    SIM_SEEDS,
    SkPCA,
    _cleanup,
    _empirical_distance_curve,
    _global_pearson,
    _mds_align,
    _orient_lr,
)

CONTROLS = ["GNMF", "scPNMF", "cNMF", "scHPF", "NMF-CD", "LDVAE", "PCA"]
REAL_RANKS = {
        "pancreas": 10,
        "pancreas_e12_e15": 12,
        "bonemarrow": 12,
        "paul15": 12,
        "embryoid_body": 14,
    }
PRIMARY = "scResNMF"


def fit_projection(x, k, seed, **settings):
    model = ScResNMF(k, seed=seed, device=DEV, **settings).fit(x)
    h = model.components_
    hb = model.barycenters_
    return {
        "encoder": model,
        "h_raw": h,
        "h_bar": h / h.sum(axis=1, keepdims=True).clip(min=1e-12),
        "bary_raw": hb,
        "bary_bar": hb / hb.sum(axis=1, keepdims=True).clip(min=1e-12),
        "c_tr_raw": model.transform(x),
    }


def holdout():
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from benchmarks.jbhi.metrics import gap_train_cross_demap
    from benchmarks.jbhi.protocol import (
        _load_full_raw_real_for_gaps,
        _zero_leakage_hvg_split,
        _gap_knn,
        _gap_global_r2,
        _match_dict,
    )

    rows_hold, rows_hgap = [], []
    with np.load(
        FROZEN / "viz_cache/fig2_sandwich_gap_cache.npz", allow_pickle=True
    ) as cache:
        vis2 = {
            k: cache[k]
            for k in cache
            if len(k.split("__")) == 3 or k.split("__")[2] in CONTROLS
        }
    with np.load(FROZEN / "viz_cache/figS3_h_gap_cache.npz") as cache:
        vis_hg = {k: cache[k] for k in cache if k.split("__")[1] in CONTROLS}

    # Seven synthetic holdouts use only genes expressed in the retained cells.
    syn_specs = [
        ("sim_hier_tree", ("gap_start", "gap_mid", "gap_end")),
        ("sim_cycle_exit", ("gap_mid",)),
        ("sim_swiss_roll", ("gap_start", "gap_mid", "gap_end")),
    ]
    for ds_name, reg_list in syn_specs:
        for reg_key in reg_list:
            for sd in SIM_SEEDS:
                ds = generate_complex_manifold(
                    ds_name, seed=sd, n_cells=3000, n_genes=800, noise_level="L0_Clean"
                )
                k_dim = ds["k_true"]
                gm = ds[reg_key]
                tr_g = ~gm
                print(ds_name, reg_key, sd, flush=True)
                nz = ds["x_all"][tr_g].sum(axis=0) > 0
                x_tr, x_gp = ds["x_all"][tr_g][:, nz], ds["x_all"][gm][:, nz]

                if sd == 100:
                    rng = np.random.default_rng(42)
                    sub_i = np.sort(
                        np.concatenate(
                            [
                                rng.choice(
                                    np.where(tr_g)[0],
                                    min(900, int(tr_g.sum())),
                                    replace=False,
                                ),
                                rng.choice(
                                    np.where(gm)[0],
                                    min(300, int(gm.sum())),
                                    replace=False,
                                ),
                            ]
                        )
                    )
                fit = fit_projection(x_tr, k_dim, sd)
                c_gp = fit["encoder"].transform(x_gp)
                c_tr_u, c_gp_u = row_l2(fit["c_tr_raw"]), row_l2(c_gp)
                gp_rec_r = round(_global_pearson(x_gp, c_gp @ fit["h_raw"]), 4)
                emb = np.zeros((len(gm), k_dim), dtype=np.float32)
                emb[tr_g], emb[gm] = c_tr_u, c_gp_u
                cross_d = gap_train_cross_demap(
                    ds["geom_all"], emb, gm, k_nbr=15, max_tr=800, max_gap=400, seed=sd
                )
                g_knn = _gap_knn(ds["geom_all"], emb, gm, k=15)
                g_r2 = _gap_global_r2(
                    c_tr_u,
                    c_gp_u,
                    ds["geom_all"][tr_g],
                    ds["geom_all"][gm],
                    ds["geom_all"],
                )
                rows_hold.append(
                    {
                        "dataset": ds_name,
                        "regime": reg_key,
                        "seed": sd,
                        "model": PRIMARY,
                        "gap_train_demap": cross_d["gap_train_demap"],
                        "gap_only_demap": cross_d["gap_only_demap"],
                        "demap_all": cross_d["full_balanced_demap"],
                        "gap_knn15": round(g_knn, 4),
                        "gap_global_r2": round(g_r2, 4),
                        "gap_recon_r": gp_rec_r,
                        "gap_day_mae": float("nan"),
                        "all_day_rho": float("nan"),
                    }
                )
                if sd == 100:
                    vis2[f"{ds_name}__{reg_key}__{PRIMARY}__mds2d"] = _mds_align(
                        emb[sub_i], ds["geom_all"][sub_i], seed=42
                    )

                if ds_name == "sim_hier_tree" and reg_key == "gap_mid":
                    full = fit_projection(ds["x_all"][:, nz], k_dim, sd)
                    cm, cmin, j50, ctr, sim_m = _match_dict(full["h_bar"], fit["h_bar"])
                    hi = h_intrinsic_summary(
                        fit["h_bar"],
                        np.asarray([f"G{i}" for i in range(x_tr.shape[1])]),
                    )
                    rows_hgap.append(
                        {
                            "scenario": "HierTree_MidBridge",
                            "seed": sd,
                            "model": PRIMARY,
                            "cos_mean": round(cm, 4),
                            "cos_min": round(cmin, 4),
                            "j50": round(j50, 4),
                            "diag_offdiag_ratio": round(ctr, 3),
                            "h_gap_offdiag": hi["offdiag_cos"],
                            "gap_cell_pearson": gp_rec_r,
                        }
                    )
                    if sd == 100:
                        vis_hg[f"HierTree_MidBridge__{PRIMARY}__sim"] = sim_m

                    del full
                del fit, c_gp
                _cleanup()

                # Complete missing published scHPF baseline on the 7 synthetic holdouts (35 runs)
                # so all 7 methods have symmetric 65/65 holdout coverage.
                cnt_tr = ds["cnt_all"][tr_g][:, nz]
                cnt_gp = ds["cnt_all"][gm][:, nz]
                hpf_fit = fit_schpf_baseline(cnt_tr, latent_dim=k_dim, seed=sd, device=DEV)
                hpf_gp = infer_schpf_oos(hpf_fit, cnt_gp, seed=sd)
                c_tr_h = row_l2(hpf_fit["c_bar"])
                c_gp_h = row_l2(hpf_gp["c_bar"])
                emb_h = np.zeros((len(gm), k_dim), dtype=np.float32)
                emb_h[tr_g], emb_h[gm] = c_tr_h, c_gp_h
                cross_h = gap_train_cross_demap(
                    ds["geom_all"], emb_h, gm, k_nbr=15, max_tr=800, max_gap=400, seed=sd
                )
                g_knn_h = _gap_knn(ds["geom_all"], emb_h, gm, k=15)
                g_r2_h = _gap_global_r2(
                    c_tr_h,
                    c_gp_h,
                    ds["geom_all"][tr_g],
                    ds["geom_all"][gm],
                    ds["geom_all"],
                )
                gp_rec_h = round(
                    _global_pearson(
                        x_gp,
                        np.log1p(np.maximum(hpf_gp["c_raw"] @ hpf_fit["h_raw"], 0.0)),
                    ),
                    4,
                )
                rows_hold.append(
                    {
                        "dataset": ds_name,
                        "regime": reg_key,
                        "seed": sd,
                        "model": "scHPF",
                        "gap_train_demap": cross_h["gap_train_demap"],
                        "gap_only_demap": cross_h["gap_only_demap"],
                        "demap_all": cross_h["full_balanced_demap"],
                        "gap_knn15": round(g_knn_h, 4),
                        "gap_global_r2": round(g_r2_h, 4),
                        "gap_recon_r": gp_rec_h,
                        "gap_day_mae": float("nan"),
                        "all_day_rho": float("nan"),
                    }
                )
                del hpf_fit, hpf_gp
                _cleanup()

    real_gap_defs = [
        ("pancreas", "gap_mid_Bridge", 10, None),
        ("gse132188", "gap_start_E12.5", 12, 12.5),
        ("gse132188", "gap_mid_E13.5", 12, 13.5),
        ("gse132188", "gap_mid_E14.5", 12, 14.5),
        ("gse132188", "gap_end_E15.5", 12, 15.5),
        ("embryoid_body", "gap_mid_Day12_15", 14, 13.5),
    ]

    ds = load_real_dataset("pancreas_e12_e15")
    gse_full_genes = ds["gene_names"]
    gse_x = ds["x_log1p"][ds["split"] == "train"]
    for dsn, reg_key, k_dim, hide_day in real_gap_defs:
        print(dsn, reg_key, flush=True)
        cnt_full, g_full, lbl_df = _load_full_raw_real_for_gaps(dsn)
        if dsn == "pancreas":
            gm = np.isin(
                lbl_df["cell_type"].astype(str).values,
                ["Ngn3 high EP", "Pre-endocrine"],
            )
            t_all = None
        else:
            t_all = lbl_df["embryonic_day"].values.astype(np.float32)
            gm = np.isclose(t_all, float(hide_day))
        tr_g = ~gm

        # Select variable genes on training cells only.
        x_all, cnt_all, hvg_names = _zero_leakage_hvg_split(
            cnt_full, g_full, gm, n_hvgs=2000
        )

        x_tr, x_gp = x_all[tr_g], x_all[gm]
        del cnt_full, cnt_all
        ref_all = hvg_cosine_ref(x_tr, x_all)
        # Shared gene intersection for GSE132188 Hide E13.5 H_gap vs H_full comparison
        shared_full_idx = shared_gap_idx = None
        if dsn == "gse132188" and reg_key == "gap_mid_E13.5":
            f_map = {g: i for i, g in enumerate(gse_full_genes.astype(str))}
            g_map = {g: i for i, g in enumerate(hvg_names.astype(str))}
            shared_genes = [g for g in gse_full_genes.astype(str) if g in g_map]
            shared_full_idx = np.asarray(
                [f_map[g] for g in shared_genes], dtype=np.int64
            )
            shared_gap_idx = np.asarray(
                [g_map[g] for g in shared_genes], dtype=np.int64
            )

        for sd in REAL_SEEDS:
            fit = fit_projection(x_tr, k_dim, sd)
            c_gp = fit["encoder"].transform(x_gp)
            c_tr_u, c_gp_u = row_l2(fit["c_tr_raw"]), row_l2(c_gp)
            gp_rec_r = round(_global_pearson(x_gp, c_gp @ fit["h_raw"]), 4)
            emb = np.zeros((len(gm), k_dim), dtype=np.float32)
            emb[tr_g], emb[gm] = c_tr_u, c_gp_u
            cross_d = gap_train_cross_demap(
                ref_all, emb, gm, k_nbr=15, max_tr=800, max_gap=400, seed=42
            )
            # Gap 15-NN on balanced subset for speed on 14k/15k cohorts
            rng_k = np.random.default_rng(42)
            tr_sub_k = rng_k.choice(
                np.where(tr_g)[0], min(2000, int(tr_g.sum())), replace=False
            )
            gp_sub_k = rng_k.choice(
                np.where(gm)[0], min(600, int(gm.sum())), replace=False
            )
            sub_k = np.sort(np.concatenate([tr_sub_k, gp_sub_k]))
            g_knn = _gap_knn(ref_all[sub_k], emb[sub_k], gm[sub_k], k=15)
            gap_mae = all_rho = float("nan")
            if t_all is not None:
                reg_t = RidgeCV(alphas=np.logspace(-3, 2, 11)).fit(c_tr_u, t_all[tr_g])
                pred_all = np.zeros(len(t_all), dtype=np.float32)
                pred_all[tr_g] = reg_t.predict(c_tr_u)
                pred_all[gm] = reg_t.predict(c_gp_u)
                all_rho = round(float(spearmanr(t_all, pred_all).statistic), 4)
                knn_t = KNeighborsRegressor(n_neighbors=15, weights="distance").fit(
                    c_tr_u, t_all[tr_g]
                )
                gap_mae = round(
                    float(np.mean(np.abs(knn_t.predict(c_gp_u) - t_all[gm]))), 4
                )
            rows_hold.append(
                {
                    "dataset": dsn,
                    "regime": reg_key,
                    "seed": sd,
                    "model": PRIMARY,
                    "gap_train_demap": cross_d["gap_train_demap"],
                    "gap_only_demap": cross_d["gap_only_demap"],
                    "demap_all": cross_d["full_balanced_demap"],
                    "gap_knn15": round(g_knn, 4),
                    "gap_global_r2": float("nan"),
                    "gap_recon_r": gp_rec_r,
                    "gap_day_mae": gap_mae,
                    "all_day_rho": all_rho,
                }
            )
            if shared_full_idx is not None:
                hf_sub = fit_projection(gse_x, k_dim, sd)["h_bar"][:, shared_full_idx]
                hg_sub = fit["h_bar"][:, shared_gap_idx]
                cm, cmin, j50, ctr, sim_m = _match_dict(hf_sub, hg_sub)
                hi = h_intrinsic_summary(fit["h_bar"], hvg_names)
                rows_hgap.append(
                    {
                        "scenario": "GSE132188_HideE13.5",
                        "seed": sd,
                        "model": PRIMARY,
                        "cos_mean": round(cm, 4),
                        "cos_min": round(cmin, 4),
                        "j50": round(j50, 4),
                        "diag_offdiag_ratio": round(ctr, 3),
                        "h_gap_offdiag": hi["offdiag_cos"],
                        "gap_cell_pearson": gp_rec_r,
                    }
                )
                if sd == 42:
                    vis_hg[f"GSE132188_HideE13.5__{PRIMARY}__sim"] = sim_m
            del fit, c_gp
        _cleanup()

    for name, records in (
        ("holdout_3regimes_5s", rows_hold),
        ("dictionary_gap_fidelity_5s", rows_hgap),
    ):
        base = pd.read_csv(FROZEN / f"{name}.csv")
        out_df = pd.concat(
            [pd.DataFrame(records), base[base.model.isin(CONTROLS)]], ignore_index=True
        )
        if name == "holdout_3regimes_5s":
            out_df = out_df.drop_duplicates(
                subset=["dataset", "regime", "seed", "model"], keep="last"
            )
            split_tbl = out_df.copy()
            split_tbl["group"] = np.where(
                split_tbl["dataset"].str.startswith("sim_"), "synth7", "real6"
            )
            piv_s = split_tbl.pivot_table(
                index="model",
                columns="group",
                values=["gap_train_demap", "demap_all"],
                aggfunc="mean",
            )
            piv_s.columns = [f"{a}_{b}" for a, b in piv_s.columns]
            piv_s["all13_gap_train_demap"] = out_df.groupby("model")["gap_train_demap"].mean()
            piv_s["all13_demap_all"] = out_df.groupby("model")["demap_all"].mean()
            piv_s["n_rows"] = out_df.groupby("model")["gap_train_demap"].count()
            piv_s.to_csv(OUT_DIR / "holdout_summary_split.csv", float_format="%.6f")
        out_df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    np.savez_compressed(VIZ_DIR / "fig2_sandwich_gap_cache.npz", **vis2)
    np.savez_compressed(VIZ_DIR / "figS3_h_gap_cache.npz", **vis_hg)


def synthetic():
    rows = []
    with np.load(
        FROZEN / "viz_cache/fig1_synth_mds_cache.npz", allow_pickle=True
    ) as original:
        vis = {
            key: original[key]
            for key in original
            if len(key.split("__")) == 2 or key.split("__")[-2] in CONTROLS
        }
    base = pd.read_csv(FROZEN / "sim4_clean_and_noise_5s.csv")
    base = base[base.model.isin(CONTROLS)]
    for ds_name in SYNTHETIC_DATASETS:
        print(ds_name, flush=True)
        for sd in SIM_SEEDS:
            ds_base = generate_complex_manifold(
                ds_name, seed=sd, n_cells=3000, n_genes=800, noise_level="L0_Clean"
            )
            k_dim = ds_base["k_true"]
            tr, te = ds_base["tr_mask"], ds_base["te_mask"]
            ev = CachedManifoldEvaluator(
                ds_base["geom_all"][te],
                t_ref=ds_base["t_all"][te],
                labels_ref=ds_base["y_all"][te],
                seed=sd,
            )
            for n_lbl, (bcv, log_lib, lib_sd) in NOISE_SPECS.items():
                cnt_all, x_all = apply_nb_noise(
                    ds_base["cnt_det"],
                    bcv=bcv,
                    log_lib=log_lib,
                    lib_sd=lib_sd,
                    seed=sd + 1900,
                )
                zf = float((cnt_all == 0).mean())
                x_tr, x_te = x_all[tr], x_all[te]

                nz = x_tr.sum(axis=0) > 0
                x_tr, x_te = x_tr[:, nz], x_te[:, nz]
                fit = fit_projection(x_tr, k_dim, sd)
                c_te = fit["encoder"].transform(x_te)
                c_te_u = row_l2(c_te)
                gs = ev.evaluate(
                    c_te_u,
                    compute_trust=True,
                    compute_spearman=True,
                    compute_multi_k=False,
                )
                hi = h_intrinsic_summary(
                    fit["h_bar"], np.asarray([f"G{i}" for i in range(x_tr.shape[1])])
                )
                pred = c_te @ fit["h_raw"]
                mse = round(float(np.mean((pred - x_te) ** 2)), 5)
                rec_r = round(_global_pearson(x_te, pred), 4)
                rec = align_and_score_synthetic(
                    fit["c_tr_raw"],
                    c_te,
                    fit["h_bar"],
                    ds_base["c_star_all"][tr],
                    ds_base["c_star_all"][te],
                    ds_base["h_star"][:, nz],
                )
                rows.append(
                    {
                        "dataset": ds_name,
                        "seed": sd,
                        "noise": n_lbl,
                        "zero_frac": round(zf, 4),
                        "model": PRIMARY,
                        "demap": gs["geodesic_spearman"],
                        "geodesic_r": gs["geodesic_r"],
                        "knn_15": gs["knn_pres"],
                        "trust": gs["trust"],
                        "offdiag_cos": hi["offdiag_cos"],
                        "hoyer": hi["hoyer"],
                        "test_mse": mse,
                        "recon_r": rec_r,
                        "cos_mean": rec["cos_mean"],
                        "subspace_r2_c": rec["subspace_r2_c"],
                        "subspace_cca_c": rec["subspace_cca_c"],
                    }
                )
                if sd == 100 and n_lbl in ("L0_Clean", "L1_ModNB"):
                    vis[f"{ds_name}__{n_lbl}__{PRIMARY}__mds2d"] = _mds_align(
                        c_te_u, ds_base["geom_all"][te], seed=42
                    )
                del fit, c_te
                _cleanup()
    pd.concat([pd.DataFrame(rows), base], ignore_index=True).to_csv(
        OUT_DIR / "sim4_clean_and_noise_5s.csv", index=False
    )
    np.savez_compressed(VIZ_DIR / "fig1_synth_mds_cache.npz", **vis)


def real():
    rows = []
    stab_rows = []
    comp_rows = []
    comp_stab_rows = []
    dist_viz, pca_viz, h_viz = {}, {}, {}
    for dsn, k_dim in REAL_RANKS.items():
        print(dsn, flush=True)
        ds = load_real_dataset(dsn)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        g_names = ds["gene_names"]
        y_all, y_tr, y_te = ds["y_all"], ds["y_all"][tr], ds["y_all"][te]
        dpt_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        has_time = dsn in ("embryoid_body", "pancreas_e12_e15")
        if has_time:
            t_tr = ds["labels_df"]["embryonic_day"].values[tr].astype(np.float64)
            t_te = ds["labels_df"]["embryonic_day"].values[te].astype(np.float64)
            tstr_tr = ds["labels_df"]["embryonic_day_str"].astype(str).values[tr]
            tstr_te = ds["labels_df"]["embryonic_day_str"].astype(str).values[te]
        else:
            t_tr = t_te = tstr_tr = tstr_te = None

        hvg_te = hvg_cosine_ref(x_tr, x_te)
        _, pca_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        ev_hvg = CachedManifoldEvaluator(
            hvg_te,
            t_ref=t_te if has_time else dpt_te,
            labels_ref=y_te,
            max_sub=1500,
            seed=42,
        )
        ev_pca = CachedManifoldEvaluator(
            pca_te,
            t_ref=t_te if has_time else dpt_te,
            labels_ref=y_te,
            max_sub=1500,
            seed=42,
        )
        ev_phate = CachedDiffusionEvaluator(
            x_tr, x_te, n_pcs=30, k_decay=5, alpha=40.0, t_max=30, max_sub=1500, seed=42
        )
        libs = (
            load_pathway_libraries(
                g_names,
                species="human" if dsn in ("embryoid_body", "bonemarrow") else "mouse",
            )
            if dsn in ("embryoid_body", "pancreas", "bonemarrow", "paul15")
            else None
        )
        rng_v = np.random.default_rng(42)
        sub_p = np.sort(
            rng_v.choice(len(x_te), size=min(1500, len(x_te)), replace=False)
        )
        t_vis = (
            t_te
            if has_time
            else (
                dpt_te if dpt_te is not None else np.zeros(len(x_te), dtype=np.float32)
            )
        )
        pca_viz[f"{dsn}__t_te"] = np.asarray(t_vis[sub_p], dtype=np.float32)
        if dsn in ("pancreas", "embryoid_body"):
            h_viz[f"{dsn}__genes"] = g_names
            h_viz[f"{dsn}__t_te"] = np.asarray(t_vis, dtype=np.float32)

        for mname, settings in ((PRIMARY, {}), ("No alignment", {"align": False})):
            h_runs = []
            bary_runs = []
            for sd in REAL_SEEDS:
                print(dsn, mname, sd, flush=True)
                fit = fit_projection(x_tr, k_dim, sd, **settings)
                c_tr = fit["c_tr_raw"]
                c_te = fit["encoder"].transform(x_te)
                h = fit["h_bar"]
                bary_raw = fit["bary_raw"]
                bary_bar = fit["bary_bar"]
                pred = c_te @ fit["h_raw"]
                del fit
                c_tr_u = row_l2(c_tr)
                c_te_u = row_l2(c_te)
                mse = float(np.mean((pred - x_te) ** 2))
                rec_r = _global_pearson(x_te, pred)
                del pred
                gh = ev_hvg.evaluate(
                    c_te_u,
                    compute_trust=True,
                    compute_spearman=True,
                    compute_multi_k=False,
                )
                gp = ev_pca.evaluate(
                    c_te_u,
                    compute_trust=False,
                    compute_spearman=True,
                    compute_multi_k=False,
                )
                gph = ev_phate.evaluate(c_te_u)
                hi = h_intrinsic_summary(h, g_names)
                ms = (
                    marker_specificity_continuous(h, g_names, dsn)
                    if dsn in ("pancreas", "embryoid_body", "paul15")
                    else {}
                )
                ora = (
                    run_unified_ora(h, libs)
                    if libs is not None
                    else {"ora_theme_uniq": float("nan"), "ora_prog_cov": float("nan")}
                )
                h_runs.append(h)

                day_r2 = day_mae = day_sp = ridge_r2 = ridge_mae = day_f1 = float("nan")
                if has_time:
                    sb = stratified_bootstrap_r2(
                        c_tr_u, c_te_u, t_tr, t_te, tstr_te, n_boot=300, seed=sd
                    )
                    rp = linear_ridge_probe_r2(c_tr_u, c_te_u, t_tr, t_te)
                    day_r2, day_mae, day_sp = sb["r2"], sb["mae"], sb["spearman_rho"]
                    ridge_r2, ridge_mae = rp["ridge_r2"], rp["ridge_mae"]
                    if dsn == "pancreas_e12_e15":
                        day_f1 = round(
                            float(
                                f1_score(
                                    tstr_te,
                                    KNeighborsClassifier(n_neighbors=15)
                                    .fit(c_tr_u, tstr_tr)
                                    .predict(c_te_u),
                                    average="macro",
                                    zero_division=0,
                                )
                            ),
                            4,
                        )

                # Rare (<2%) and overall cell-type 15-NN recall (skip GSE132188 whose cell_type == day string)
                if dsn != "pancreas_e12_e15":
                    rr = rare_celltype_recall_summary(
                        c_tr_u,
                        c_te_u,
                        y_tr,
                        y_te,
                        y_full_for_freq=y_tr,
                        rare_thresh=0.02,
                        k_nbr=15,
                    )
                else:
                    rr = {
                        "celltype_acc": float("nan"),
                        "celltype_macro_f1": float("nan"),
                        "rare_recall": float("nan"),
                        "rare_f1": float("nan"),
                    }

                rec_row = {
                    "dataset": dsn,
                    "seed": sd,
                    "model": mname,
                    "hvg_demap": gh["geodesic_spearman"],
                    "hvg_geo_r": gh["geodesic_r"],
                    "pca30_demap": gp["geodesic_spearman"],
                    "phate_demap": gph["diff_demap"],
                    "knn_15": gh["knn_pres"],
                    "trust": gh["trust"],
                    "day_r2": day_r2,
                    "day_mae": day_mae,
                    "day_spearman": day_sp,
                    "ridge_r2": ridge_r2,
                    "ridge_mae": ridge_mae,
                    "day_macro_f1": day_f1,
                    "test_mse": mse,
                    "recon_r": rec_r,
                    "offdiag_cos": hi["offdiag_cos"],
                    "hoyer": hi["hoyer"],
                    "marker_share": ms.get("mean_max_share", float("nan")),
                    "marker_tau": ms.get("mean_tau", float("nan")),
                    "ora_theme": ora["ora_theme_uniq"],
                    "ora_cov": ora["ora_prog_cov"],
                    "celltype_acc": rr["celltype_acc"],
                    "celltype_macro_f1": rr["celltype_macro_f1"],
                    "rare_recall": rr["rare_recall"],
                    "rare_f1": rr["rare_f1"],
                }
                rows.append(rec_row)
                comp_rows.append(dict(rec_row, model="Recon only" if mname == "No alignment" else PRIMARY))

                if mname == PRIMARY:
                    bary_runs.append(bary_bar)
                    hi_b = h_intrinsic_summary(bary_bar, g_names)
                    ms_b = (
                        marker_specificity_continuous(bary_bar, g_names, dsn)
                        if dsn in ("pancreas", "embryoid_body", "paul15")
                        else {}
                    )
                    ora_b = (
                        run_unified_ora(bary_bar, libs)
                        if libs is not None
                        else {"ora_theme_uniq": float("nan"), "ora_prog_cov": float("nan")}
                    )
                    b_mse = float(np.mean((c_te @ bary_raw - x_te) ** 2))
                    comp_rows.append(
                        dict(
                            rec_row,
                            model="Raw barycenter",
                            test_mse=b_mse,
                            offdiag_cos=hi_b["offdiag_cos"],
                            hoyer=hi_b["hoyer"],
                            marker_share=ms_b.get("mean_max_share", float("nan")),
                            marker_tau=ms_b.get("mean_tau", float("nan")),
                            ora_theme=ora_b["ora_theme_uniq"],
                            ora_cov=ora_b["ora_prog_cov"],
                        )
                    )

                # Visual caches (seed 42)
                if sd == 42 and dsn != "paul15" and mname == PRIMARY:
                    c_sub = c_te_u[ev_hvg.idx] if ev_hvg.idx is not None else c_te_u
                    with torch.no_grad():
                        dmat = (
                            torch.cdist(
                                torch.as_tensor(c_sub, device=DEV),
                                torch.as_tensor(c_sub, device=DEV),
                            )
                            .cpu()
                            .numpy()
                        )
                    dy_raw = dmat[ev_hvg.iu][ev_hvg.fin]
                    dens, bx, by, b25, b75 = _empirical_distance_curve(
                        ev_hvg.gd_fin, dy_raw, n_grid=72
                    )
                    dist_viz[f"{dsn}__{mname}__dens"] = dens
                    dist_viz[f"{dsn}__{mname}__bx"] = bx
                    dist_viz[f"{dsn}__{mname}__by"] = by
                    dist_viz[f"{dsn}__{mname}__b25"] = b25
                    dist_viz[f"{dsn}__{mname}__b75"] = b75
                    p2 = (
                        SkPCA(n_components=2, random_state=42)
                        .fit_transform(c_te_u[sub_p])
                        .astype(np.float32)
                    )
                    pca_viz[f"{dsn}__{mname}__pca2d"] = _orient_lr(p2, t_vis[sub_p])
                if (
                    sd == 42
                    and dsn in ("pancreas", "embryoid_body")
                    and mname == PRIMARY
                ):
                    h_viz[f"{dsn}__{mname}__h_bar"] = h.astype(np.float32)
                    h_viz[f"{dsn}__{mname}__c_te_bar"] = c_te
                del c_tr, c_te
                _cleanup()
            st_cur = stability_multik(h_runs, ks=(20, 50, 100))
            stab_rows.append(dict(dataset=dsn, model=mname, **st_cur))
            comp_stab_rows.append(
                dict(dataset=dsn, model="Recon only" if mname == "No alignment" else PRIMARY, **st_cur)
            )
            if mname == PRIMARY:
                comp_stab_rows.append(
                    dict(dataset=dsn, model="Raw barycenter", **stability_multik(bary_runs, ks=(20, 50, 100)))
                )

        # 4th component-ablation tier: 1-step cosine alignment (no multi-hop resolvent)
        cos_runs = []
        for sd in REAL_SEEDS:
            print(dsn, "1-step Cosine", sd, flush=True)
            res_c = _fit_val_cand(x_tr, k_dim, sd, "C0_CosKL")
            c_tr_c = _transform_np(x_tr, res_c["proj"])
            c_te_c = _transform_np(x_te, res_c["proj"])
            h_c = res_c["h_bar"]
            cos_runs.append(h_c)
            mse_c = float(np.mean((c_te_c @ res_c["h_raw"] - x_te) ** 2))
            gh_c = ev_hvg.evaluate(c_te_c, compute_trust=False, compute_spearman=True, compute_multi_k=False)
            gp_c = ev_pca.evaluate(c_te_c, compute_trust=False, compute_spearman=True, compute_multi_k=False)
            gph_c = ev_phate.evaluate(c_te_c)
            hi_c = h_intrinsic_summary(h_c, g_names)
            ms_c = marker_specificity_continuous(h_c, g_names, dsn) if dsn in ("pancreas", "embryoid_body", "paul15") else {}
            ora_c = run_unified_ora(h_c, libs) if libs is not None else {"ora_theme_uniq": float("nan"), "ora_prog_cov": float("nan")}
            day_r2_c = stratified_bootstrap_r2(c_tr_c, c_te_c, t_tr, t_te, tstr_te, n_boot=300, seed=sd)["r2"] if has_time else float("nan")
            rr_c = (
                rare_celltype_recall_summary(c_tr_c, c_te_c, y_tr, y_te, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
                if dsn != "pancreas_e12_e15"
                else {"celltype_acc": float("nan"), "celltype_macro_f1": float("nan"), "rare_recall": float("nan"), "rare_f1": float("nan")}
            )
            comp_rows.append(
                {
                    "dataset": dsn,
                    "seed": sd,
                    "model": "1-step Cosine",
                    "hvg_demap": gh_c["geodesic_spearman"],
                    "hvg_geo_r": gh_c["geodesic_r"],
                    "pca30_demap": gp_c["geodesic_spearman"],
                    "phate_demap": gph_c["diff_demap"],
                    "knn_15": gh_c["knn_pres"],
                    "trust": float("nan"),
                    "day_r2": day_r2_c,
                    "day_mae": float("nan"),
                    "day_spearman": float("nan"),
                    "ridge_r2": float("nan"),
                    "ridge_mae": float("nan"),
                    "day_macro_f1": float("nan"),
                    "test_mse": mse_c,
                    "recon_r": float("nan"),
                    "offdiag_cos": hi_c["offdiag_cos"],
                    "hoyer": hi_c["hoyer"],
                    "marker_share": ms_c.get("mean_max_share", float("nan")),
                    "marker_tau": ms_c.get("mean_tau", float("nan")),
                    "ora_theme": ora_c["ora_theme_uniq"],
                    "ora_cov": ora_c["ora_prog_cov"],
                    "celltype_acc": rr_c["celltype_acc"],
                    "celltype_macro_f1": rr_c["celltype_macro_f1"],
                    "rare_recall": rr_c["rare_recall"],
                    "rare_f1": rr_c["rare_f1"],
                }
            )
            del res_c, c_tr_c, c_te_c
            _cleanup()
        comp_stab_rows.append(dict(dataset=dsn, model="1-step Cosine", **stability_multik(cos_runs, ks=(20, 50, 100))))

    pd.DataFrame(rows).to_csv(OUT_DIR / "scresnmf_runs.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(OUT_DIR / "scresnmf_stability.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "real5_component_ablation.csv", index=False)
    pd.DataFrame(comp_stab_rows).to_csv(OUT_DIR / "real5_component_ablation_stab.csv", index=False)
    for name, cache in zip(
        ("fig3_real_dist_cache", "fig3_real_pca_cache", "fig4_dictionary_H_cache"),
        (dist_viz, pca_viz, h_viz),
    ):
        with np.load(
            FROZEN / "viz_cache" / f"{name}.npz", allow_pickle=True
        ) as original:
            cache.update(
                {
                    key: original[key]
                    for key in original
                    if key.split("__")[1] in CONTROLS
                }
            )
        np.savez_compressed(VIZ_DIR / f"{name}.npz", **cache)
    for name, records in (("real5_full_5s", rows), ("real5_stability_5s", stab_rows)):
        base = pd.read_csv(FROZEN / f"{name}.csv")
        base = base[base.model.isin(CONTROLS)]
        pd.concat([pd.DataFrame(records), base], ignore_index=True).to_csv(
            OUT_DIR / f"{name}.csv", index=False
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "suite", choices=["real", "synth", "holdout", "all"], default="all", nargs="?"
    )
    suite = parser.parse_args().suite
    if suite in ("real", "all"):
        real()
    if suite in ("synth", "all"):
        synthetic()
    if suite in ("holdout", "all"):
        holdout()
