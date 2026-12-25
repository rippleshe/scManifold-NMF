"""Unified, leak-free 3-seed benchmark suite for scManifold-NMF (ISMB/ECCB 2027).

Compares scManifold-NMF against 5 non-negative baselines (cNMF, scHPF, scPNMF, GNMF, NMF-CD),
1 modern deep inductive linear-decoder VAE (LDVAE / scvi-tools LinearSCVI), and 1 unconstrained
linear reference (PCA) under identical train/test splits, seeds, end-to-end training timers
(including graph construction), and evaluation metrics.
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

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
from benchmarks.baselines import (
    fit_cnmf_baseline,
    fit_gnmf_baseline,
    fit_ldvae_baseline,
    fit_nmf_cd_baseline,
    fit_pca_baseline,
    fit_schpf_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_ldvae_oos,
    infer_nmf_cd_oos,
    infer_pca_oos,
    infer_schpf_oos,
    infer_scpnmf_oos,
)
from benchmarks.data import REAL_DATASET_SPECS, SYNTHETIC_DATASETS, generate_manifold_sim, load_real_dataset
from benchmarks.metrics import (
    align_and_score_synthetic,
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_collectri_regulons,
    load_pathway_libraries,
    prepare_manifold_repr,
    reference_pca_coords,
    run_collectri_tf_audit,
    run_traceable_ora,
    stability_j50,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIM_SEEDS = (100, 101, 102)
REAL_SEEDS = (42, 43, 44)
MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
MODELS = ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE", "PCA")


def _fit_and_infer(
    model_name: str,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    cnt_tr: np.ndarray,
    cnt_te: np.ndarray,
    k: int,
    seed: int,
    bundle=None,
    graph_s: float = 0.0,
) -> tuple[dict, dict, bool]:
    """Fit model strictly on train split and project test split out-of-sample.

    End-to-end training wall-clock time (`elapsed_seconds`) strictly includes graph
    construction (`graph_s`) for scManifold-NMF, matching GNMF's inclusive timing.
    """
    if model_name == "scManifold-NMF":
        fit = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bundle, seed=seed, device=DEV, **MAIN_PARAMS)
        fit["graph_s"] = round(float(graph_s), 3)
        fit["elapsed_seconds"] = round(float(fit["elapsed_seconds"]) + float(graph_s), 3)
        inf = infer_oos(fit, x_te, device=DEV)
        return fit, inf, False
    if model_name == "cNMF":
        fit = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device=DEV)
        inf = infer_cnmf_oos(fit, cnt_te, steps=500)
        return fit, inf, False
    if model_name == "scHPF":
        fit = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_schpf_oos(fit, cnt_te, seed=seed)
        return fit, inf, False
    if model_name == "scPNMF":
        fit = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device=DEV)
        inf = infer_scpnmf_oos(fit, x_te)
        return fit, inf, False
    if model_name == "GNMF":
        fit = fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=seed, device=DEV)
        inf = infer_gnmf_oos(fit, x_te, steps=300)
        return fit, inf, False
    if model_name == "NMF-CD":
        fit = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_nmf_cd_oos(fit, x_te)
        return fit, inf, False
    if model_name == "LDVAE":
        fit = fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=seed, device=DEV)
        inf = infer_ldvae_oos(fit, cnt_te)
        return fit, inf, True
    if model_name == "PCA":
        fit = fit_pca_baseline(x_tr, latent_dim=k, seed=seed)
        inf = infer_pca_oos(fit, x_te)
        return fit, inf, True
    raise ValueError(f"Unknown model: {model_name}")


def _eval_split(
    fit_res: dict,
    inf_res: dict,
    is_unconstrained: bool,
    ref_tr: np.ndarray,
    ref_te: np.ndarray,
    t_tr: np.ndarray | None,
    t_te: np.ndarray | None,
    y_tr: np.ndarray | None,
    y_te: np.ndarray | None,
    theta_tr: np.ndarray | None = None,
    theta_te: np.ndarray | None = None,
    gene_names: np.ndarray | None = None,
    libs: dict | None = None,
    seed: int = 42,
) -> dict:
    c_tr_raw = fit_res["c_manifold_tr"] if is_unconstrained else fit_res["c_bar"]
    c_te_raw = inf_res["c_manifold"] if is_unconstrained else inf_res["c_bar"]
    c_tr_repr = prepare_manifold_repr(c_tr_raw, is_unconstrained=is_unconstrained)
    c_te_repr = prepare_manifold_repr(c_te_raw, is_unconstrained=is_unconstrained)

    g_te = evaluate_manifold_geometry(c_te_repr, ref_te, t_ref=t_te, labels_ref=y_te, theta_ref=theta_te, seed=seed)
    oos = evaluate_oos_manifold_transfer(
        c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr, y_te=y_te, theta_tr=theta_tr, theta_te=theta_te
    )
    infer_s = inf_res.get("infer_seconds", inf_res.get("elapsed_seconds", float("nan")))
    out = {**g_te, **oos, "train_s": fit_res["elapsed_seconds"], "infer_s": infer_s}
    if gene_names is not None and "h_bar" in fit_res:
        out.update(h_intrinsic_summary(fit_res["h_bar"], gene_names))
        out.update(strict_hk_audit(fit_res["h_bar"], gene_names, b_basal=fit_res.get("b_basal")))
    if libs is not None and gene_names is not None and "h_bar" in fit_res:
        out.update(run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05, fixed_denom=False))
        ora_fix = run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05, fixed_denom=True)
        out["ora_fix_uniq"] = ora_fix["ora_uniq"]
        out["ora_fix_dup"] = ora_fix["ora_dup"]
    return out


def run_synthetic_suite() -> pd.DataFrame:
    print("\n=== [1/2] 4 NB Synthetic Continuous-Manifold Benchmarks (3 seeds: 100, 101, 102) ===", flush=True)
    rows = []
    for sname in SYNTHETIC_DATASETS:
        for sd in SIM_SEEDS:
            ds = generate_manifold_sim(sname, seed=sd)
            if sname == "trajectory_corr":
                ref_tr = prepare_manifold_repr(ds["c_star_tr"], False)
                ref_te = prepare_manifold_repr(ds["c_star_te"], False)
            else:
                ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]

            if DEV == "cuda":
                torch.cuda.synchronize()
            tg0 = time.perf_counter()
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, device=DEV)
            if DEV == "cuda":
                torch.cuda.synchronize()
            graph_s = time.perf_counter() - tg0
            for mname in MODELS:
                fit, inf, is_unc = _fit_and_infer(
                    mname, ds["x_tr"], ds["x_te"], ds["cnt_tr"], ds["cnt_te"],
                    k=ds["k_true"], seed=sd, bundle=bnd, graph_s=graph_s,
                )
                ev = _eval_split(
                    fit, inf, is_unc, ref_tr, ref_te,
                    ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"],
                    theta_tr=ds.get("theta_tr"), theta_te=ds.get("theta_te"), seed=sd,
                )
                if mname == "scManifold-NMF":
                    ev["graph_s"] = fit.get("graph_s", 0.0)
                syn = align_and_score_synthetic(inf["c_bar"], fit["h_raw"], ds["c_star_te"], ds["h_star"])
                ev.update({k_: syn[k_] for k_ in ("cos_mean", "cos_min", "e_h", "e_c_oos", "collapsed", "dead_factors")})
                if sname == "trajectory_corr":
                    c_al = syn["c_aligned"]
                    rho_true = float(np.corrcoef(ds["c_star_te"][:, 6], ds["c_star_te"][:, 7])[0, 1])
                    rho_est = float(np.corrcoef(c_al[:, 6], c_al[:, 7])[0, 1]) if c_al[:, 6].std() > 1e-9 and c_al[:, 7].std() > 1e-9 else 0.0
                    ev["rho_abs_err"] = round(abs(rho_true - rho_est), 4)
                ev["dataset"] = sname
                ev["model"] = mname
                ev["seed"] = sd
                rows.append(ev)
        print(f"  [SIM] {sname} (3 seeds x {len(MODELS)} methods) done.", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sim_by_seed.csv", index=False, encoding="utf-8-sig")
    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ.to_csv(OUT_DIR / "sim_summary.csv", index=False, encoding="utf-8-sig")
    print(summ[["dataset", "model", "knn_pres", "geodesic_r", "knn_t_r2", "cos_mean", "cos_min", "collapsed", "train_s"]].round(4).to_string(index=False))
    return summ


def run_real_suite() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [2/2] 5 Core Real Benchmarks (3 seeds: 42, 43, 44) ===", flush=True)
    rows = []
    kang_rows = []
    h_dual_rows = []
    tf_rows = []
    stab_records: dict[tuple[str, str], dict] = {}
    case_dir = OUT_DIR / "case_studies"
    case_dir.mkdir(parents=True, exist_ok=True)

    for rnm, k in REAL_DATASET_SPECS:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        if "counts" in ds and ds["counts"] is not None:
            cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
        else:
            cnt_tr, cnt_te = np.expm1(x_tr), np.expm1(x_te)
        lib_tr = cnt_tr.sum(axis=1)
        lib_te = cnt_te.sum(axis=1)

        z_tr, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        tf_sets = load_collectri_regulons(ds["gene_names"]) if rnm in ("bonemarrow", "kang2018_donor") else {}
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        # Build zero-PCA training manifold graph once and time it explicitly for inclusive train_s
        if DEV == "cuda":
            torch.cuda.synchronize()
        tg0 = time.perf_counter()
        bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
        if DEV == "cuda":
            torch.cuda.synchronize()
        graph_s = time.perf_counter() - tg0
        donors_te = ds["batch_key"][te] if ds["batch_key"] is not None else None
        h_runs_by_model: dict[str, list[np.ndarray]] = {m: [] for m in MODELS}
        kang_donor_rows: list[dict] = []

        for sd in REAL_SEEDS:
            for mname in MODELS:
                fit, inf, is_unc = _fit_and_infer(
                    mname, x_tr, x_te, cnt_tr, cnt_te, k=k, seed=sd, bundle=bnd, graph_s=graph_s,
                )
                h_runs_by_model[mname].append(fit["h_bar"].copy())
                ev = _eval_split(
                    fit, inf, is_unc, z_tr, z_te, t_tr, t_te, y_tr, y_te,
                    gene_names=ds["gene_names"], libs=libs, seed=sd,
                )
                ev["dataset"] = rnm
                ev["model"] = mname
                ev["seed"] = sd
                if mname == "scManifold-NMF":
                    ev["graph_s"] = fit.get("graph_s", 0.0)
                if rnm == "kang2018_donor" and ds["stim"] is not None and mname != "PCA":
                    is_count_model = mname in ("cNMF", "scHPF")
                    kd = evaluate_kang_ifn_decoupling(
                        fit["c_bar"], ds["stim"][tr], inf["c_bar"], y_te, ds["stim"][te],
                        lib_tr=(lib_tr if is_count_model else None),
                        lib_te=(lib_te if is_count_model else None),
                        row_normalize=False,
                        allow_signed=(mname == "LDVAE"),
                        donors_te=donors_te,
                    )
                    ev["ifn_auc"] = kd["ifn_auc"]
                    ev["ifn_ct_eta2"] = kd["ifn_ct_eta2"]
                    ev["ifn_ct_eta2_raw"] = kd["ifn_ct_eta2_raw"]
                    kang_rows.append(ev.copy())
                    for d_id, d_met in kd.get("per_donor", {}).items():
                        kang_donor_rows.append({
                            "dataset": rnm, "donor": d_id, "model": mname, "seed": sd,
                            "ifn_auc": d_met["ifn_auc"], "ifn_ct_eta2": d_met["ifn_ct_eta2"],
                        })
                rows.append(ev)

                # Synchronously record H-axis dual-protocol (Physical H + Native gene scores + LDVAE Pos/Abs) & CollecTRI
                if mname != "PCA":
                    if mname == "LDVAE":
                        h_entries = [
                            ("LDVAE (Pos H)", fit["h_bar"], None),
                            ("LDVAE (Abs |W|)", fit["h_abs_bar"], None),
                        ]
                    else:
                        h_entries = [(f"{mname} (Physical H)", fit["h_bar"], fit.get("b_basal"))]
                        if mname == "cNMF":
                            h_entries.append(("cNMF (Native h_sc)", fit["h_sc_bar"], None))
                        elif mname == "scHPF":
                            h_entries.append(("scHPF (Native gene_score)", fit["h_gene_score"], None))
                    for h_lbl, h_mat, b_vec in h_entries:
                        hi = h_intrinsic_summary(h_mat, ds["gene_names"])
                        hk = strict_hk_audit(h_mat, ds["gene_names"], b_basal=b_vec)
                        o_std = run_traceable_ora(h_mat, ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
                        o_fix = run_traceable_ora(h_mat, ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=True)
                        h_dual_rows.append({
                            "dataset": rnm, "model": h_lbl, "seed": sd,
                            "offdiag_cos": hi["offdiag_cos"], "hk_contam_ge4": hk["hk_contam_ge4"],
                            "ora_uniq": o_std["ora_uniq"], "ora_dup": o_std["ora_dup"],
                            "ora_fix_uniq": o_fix["ora_uniq"], "ora_fix_dup": o_fix["ora_dup"],
                        })
                        if sd == 42 and tf_sets:
                            tf_res = run_collectri_tf_audit(h_mat, ds["gene_names"], tf_sets, top_l=50, q_thresh=0.05)
                            tf_rows.append({"dataset": rnm, "model": h_lbl, **tf_res})

        if kang_donor_rows:
            pd.DataFrame(kang_donor_rows).to_csv(OUT_DIR / "kang_per_donor_by_seed.csv", index=False, encoding="utf-8-sig")

        for mname in MODELS:
            stab_records[(rnm, mname)] = stability_j50(h_runs_by_model[mname])

        print(f"  [REAL] {rnm} (K={k}, n_tr={x_tr.shape[0]}, n_te={x_te.shape[0]}, graph_s={graph_s:.2f}s) done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te, bnd
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "real_by_seed.csv", index=False, encoding="utf-8-sig")

    num_cols = [c for c in df.columns if c not in ("dataset", "model", "seed")]
    summ = df.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    summ["j50"] = [stab_records[(r.dataset, r.model)]["j50"] for r in summ.itertuples(index=False)]
    summ["cos_stab"] = [stab_records[(r.dataset, r.model)]["cos_stab"] for r in summ.itertuples(index=False)]
    summ.to_csv(OUT_DIR / "real_summary.csv", index=False, encoding="utf-8-sig")

    df_kang = pd.DataFrame(kang_rows)
    k_num = [c for c in df_kang.columns if c not in ("dataset", "model", "seed")]
    k_summ = df_kang.groupby(["dataset", "model"], sort=False)[k_num].mean().reset_index()
    k_summ.to_csv(OUT_DIR / "kang_donor_summary.csv", index=False, encoding="utf-8-sig")

    df_h = pd.DataFrame(h_dual_rows)
    df_h.to_csv(OUT_DIR / "fairness_h_axis_by_seed.csv", index=False, encoding="utf-8-sig")
    h_cols = ["offdiag_cos", "hk_contam_ge4", "ora_uniq", "ora_dup", "ora_fix_uniq", "ora_fix_dup"]
    df_h_sum = df_h.groupby(["dataset", "model"], sort=False)[h_cols].mean().reset_index()
    df_h_sum.to_csv(OUT_DIR / "fairness_h_axis_dual_protocol.csv", index=False, encoding="utf-8-sig")
    if tf_rows:
        pd.DataFrame(tf_rows).to_csv(case_dir / "collectri_tf_audit.csv", index=False, encoding="utf-8-sig")

    show = ["dataset", "model", "knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_contam_ge4", "ora_fix_uniq", "j50", "train_s"]
    print("\n--- Real Summary (5 Core Datasets x 7 Methods) ---")
    print(summ[show].round(4).to_string(index=False))
    print("\n--- Kang2018 Cross-Donor IFN-beta Decoupling (Library-Depth Aligned log1p-CP10K Scale) ---")
    print(k_summ[["dataset", "model", "ifn_auc", "ifn_ct_eta2", "ifn_ct_eta2_raw", "knn_pres", "geodesic_r", "offdiag_cos"]].round(4).to_string(index=False))
    return summ, k_summ


if __name__ == "__main__":
    if "--skip-sim" not in sys.argv:
        run_synthetic_suite()
    if "--skip-real" not in sys.argv:
        run_real_suite()
    print("\n[DONE] Unified benchmarks saved to results/", flush=True)
