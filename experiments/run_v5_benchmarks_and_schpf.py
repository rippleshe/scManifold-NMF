"""Step 3.1 + 3.2: Full 3-seed v5 Benchmark & Native-Count scHPF Baseline Suite.

Evaluates:
  - scManifold-NMF (v5): zero-PCA, 3-hyperparam (lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0),
    use_geo_loss=False, closed-form ridge basal offset (enforce_basal_cap=False).
  - scHPF (Levitin et al., MSB 2019): exact GPU Gamma-Poisson CAVI on raw UMI counts.

Across:
  - 4 NB synthetic continuous-manifold benchmarks (3 seeds: 100, 101, 102)
  - 7 core real datasets (3 seeds: 42, 43, 44):
      paul15, pancreas, bonemarrow, baron2016, hca, kang2018_donor, pbmc68k
Merges apples-to-apples with frozen literature baselines from results_v4/ into results_v5/.
"""
from __future__ import annotations

import gc
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "experiments"))

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
from schpf_baseline import fit_schpf_baseline, infer_schpf_oos
from mf_data import generate_manifold_sim, load_real_dataset
from mf_metrics import (
    _prepare_manifold_repr,
    _reference_pca_coords,
    align_and_score_synthetic,
    evaluate_kang_manifold_extras,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V4_DIR = ROOT / "results_v4"
OUT_DIR = ROOT / "results_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V5_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, use_geo_loss=False, enforce_basal_cap=False)


def _eval_split(
    fit_res: dict,
    inf_res: dict,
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
    c_tr_repr = _prepare_manifold_repr(fit_res["c_bar"], is_unconstrained=False)
    c_te_repr = _prepare_manifold_repr(inf_res["c_bar"], is_unconstrained=False)
    g_te = evaluate_manifold_geometry(c_te_repr, ref_te, t_ref=t_te, labels_ref=y_te, theta_ref=theta_te, seed=seed)
    y_tr_oos, y_te_oos = y_tr, y_te
    if y_tr is not None and y_te is not None and not (set(np.unique(y_tr).tolist()) & set(np.unique(y_te).tolist())):
        y_tr_oos = y_te_oos = None
    oos = evaluate_oos_manifold_transfer(
        c_tr_repr, c_te_repr, t_tr=t_tr, t_te=t_te, y_tr=y_tr_oos, y_te=y_te_oos, theta_tr=theta_tr, theta_te=theta_te
    )
    infer_s = inf_res.get("infer_seconds", inf_res.get("elapsed_seconds", float("nan")))
    out = {**g_te, **oos, "train_s": fit_res["elapsed_seconds"], "infer_s": infer_s}
    if gene_names is not None and "h_bar" in fit_res:
        out.update(h_intrinsic_summary(fit_res["h_bar"], gene_names))
        out.update(strict_hk_audit(fit_res["h_bar"], gene_names, b_hk=fit_res.get("b_hk")))
    if libs is not None and gene_names is not None and "h_bar" in fit_res:
        out.update(run_traceable_ora(fit_res["h_bar"], gene_names, libs, top_l=50, q_thresh=0.05))
    return out


def run_synthetic_suite() -> pd.DataFrame:
    print("\n=== [3.1/3.2] Synthetic 4 NB Manifolds (3 seeds: 100, 101, 102) ===", flush=True)
    rows = []
    for sname in ("sim_bifurcation", "sim_cycle", "trajectory_corr", "sim_realspan_hk"):
        for sd in (100, 101, 102):
            ds = generate_manifold_sim(sname, seed=sd)
            if sname in ("sim_bifurcation", "sim_cycle", "sim_realspan_hk"):
                ref_tr, ref_te = ds["geom_tr"], ds["geom_te"]
            else:
                ref_tr = _prepare_manifold_repr(ds["c_star_tr"], False)
                ref_te = _prepare_manifold_repr(ds["c_star_te"], False)

            # 1. scManifold-NMF (v5)
            bnd = build_manifold_graph(ds["x_tr"], k_nbr=15, two_pass=True, compute_geodesics=False, seed=sd, device=DEV)
            fit_v5 = fit_scmanifold_nmf(ds["x_tr"], latent_dim=ds["k_true"], bundle=bnd, seed=sd, device=DEV, **V5_PARAMS)
            inf_v5 = infer_oos(fit_v5, ds["x_te"], device=DEV)

            # 2. scHPF (raw UMI counts)
            fit_hpf = fit_schpf_baseline(ds["cnt_tr"], latent_dim=ds["k_true"], seed=sd, device=DEV)
            inf_hpf = infer_schpf_oos(fit_hpf, ds["cnt_te"], seed=sd)

            for mname, fit, inf in (("scManifold-NMF-v5", fit_v5, inf_v5), ("scHPF", fit_hpf, inf_hpf)):
                ev = _eval_split(
                    fit, inf, ref_tr, ref_te, ds["t_tr"], ds["t_te"], ds["y_tr"], ds["y_te"],
                    theta_tr=ds.get("theta_tr"), theta_te=ds.get("theta_te"), seed=sd,
                )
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
        print(f"  [SIM] {sname} done.", flush=True)
        torch.cuda.empty_cache()

    df_new = pd.DataFrame(rows)
    df_new.to_csv(OUT_DIR / "sim_v5_schpf_by_seed.csv", index=False, encoding="utf-8-sig")

    # Merge with frozen baselines from results_v4/sim_manifolds_summary.csv
    num_cols = [c for c in df_new.columns if c not in ("dataset", "model", "seed")]
    summ_new = df_new.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()
    v4_sim = V4_DIR / "sim_manifolds_summary.csv"
    if v4_sim.exists():
        old = pd.read_csv(v4_sim)
        old = old[old["model"] != "Graph-KKT-MU"].copy()
        summ = pd.concat([summ_new, old], ignore_index=True, sort=False)
    else:
        summ = summ_new
    summ.to_csv(OUT_DIR / "sim_v5_summary.csv", index=False, encoding="utf-8-sig")
    print(summ[["dataset", "model", "knn_pres", "geodesic_r", "knn_t_r2", "cos_mean", "collapsed", "train_s"]].round(4).to_string(index=False))
    return summ


def run_real_suite() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [3.1/3.2] Core Real Benchmarks (3 seeds: 42, 43, 44) ===", flush=True)
    real_specs = [
        ("paul15", 12, "real_trajectories_summary.csv"),
        ("pancreas", 10, "real_trajectories_summary.csv"),
        ("bonemarrow", 12, "real_trajectories_summary.csv"),
        ("baron2016", 14, "real_baron_summary.csv"),
        ("hca", 16, "real_hca_summary.csv"),
        ("kang2018_donor", 12, "real_kang_donor_summary.csv"),
        ("pbmc68k", 16, "real_pbmc68k_summary.csv"),
    ]
    rows = []
    kang_rows = []

    for rnm, k, _ in real_specs:
        ds = load_real_dataset(rnm, load_counts=True)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
        if "counts" in ds and ds["counts"] is not None:
            cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
            count_src = "raw_umi"
        else:
            cnt_tr, cnt_te = np.expm1(x_tr), np.expm1(x_te)
            count_src = "expm1_fallback"

        z_tr, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
        libs = load_pathway_libraries(ds["gene_names"])
        t_tr = ds["dpt_pseudotime"][tr] if ds["dpt_pseudotime"] is not None else None
        t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
        y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]

        for sd in (42, 43, 44):
            bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=sd, device=DEV)
            fit_v5 = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=sd, device=DEV, **V5_PARAMS)
            inf_v5 = infer_oos(fit_v5, x_te, device=DEV)

            fit_hpf = fit_schpf_baseline(cnt_tr, latent_dim=k, seed=sd, device=DEV)
            inf_hpf = infer_schpf_oos(fit_hpf, cnt_te, seed=sd)

            for mname, fit, inf in (("scManifold-NMF-v5", fit_v5, inf_v5), ("scHPF", fit_hpf, inf_hpf)):
                ev = _eval_split(
                    fit, inf, z_tr, z_te, t_tr, t_te, y_tr, y_te,
                    gene_names=ds["gene_names"], libs=libs, seed=sd,
                )
                ev["dataset"] = rnm
                ev["model"] = mname
                ev["seed"] = sd
                ev["count_src"] = count_src
                if rnm == "kang2018_donor" and ds["stim"] is not None:
                    from sklearn.metrics import roc_auc_score
                    c_tr_b, c_te_b = fit["c_bar"], inf["c_bar"]
                    tr_bin = (ds["stim"][tr] == "stim").astype(int)
                    te_bin = (ds["stim"][te] == "stim").astype(int)
                    tr_aucs = [float(roc_auc_score(tr_bin, c_tr_b[:, j])) for j in range(c_tr_b.shape[1])]
                    ifn_idx = int(np.argmax(tr_aucs))
                    ifn_auc = float(roc_auc_score(te_bin, c_te_b[:, ifn_idx]))
                    st_m = ds["stim"][te] == "stim"
                    ifn_st = c_te_b[st_m, ifn_idx]
                    y_st = y_te[st_m]
                    ss_tot = float(np.sum((ifn_st - ifn_st.mean()) ** 2))
                    ss_bet = sum(float((y_st == ct).sum()) * ((float(ifn_st[y_st == ct].mean()) - float(ifn_st.mean())) ** 2) for ct in np.unique(y_st))
                    ev["ifn_auc"] = round(ifn_auc, 4)
                    ev["ifn_ct_eta2"] = round(ss_bet / max(ss_tot, 1e-12), 4)
                    kang_rows.append(ev.copy())
                rows.append(ev)
        print(f"  [REAL] {rnm} (K={k}, {count_src}) done.", flush=True)
        del ds, x_tr, x_te, cnt_tr, cnt_te
        gc.collect()
        torch.cuda.empty_cache()

    df_real = pd.DataFrame(rows)
    df_real.to_csv(OUT_DIR / "real_v5_schpf_by_seed.csv", index=False, encoding="utf-8-sig")

    num_cols = [c for c in df_real.columns if c not in ("dataset", "model", "seed", "count_src")]
    summ_new = df_real.groupby(["dataset", "model"], sort=False)[num_cols].mean().reset_index()

    # Merge frozen baselines from results_v4/
    old_frames = []
    seen_files = set()
    for rnm, _, fname in real_specs:
        if fname in seen_files:
            continue
        seen_files.add(fname)
        p = V4_DIR / fname
        if p.exists():
            odf = pd.read_csv(p)
            if "dataset" not in odf.columns:
                odf["dataset"] = rnm
            odf = odf[odf["model"] != "Graph-KKT-MU"].copy()
            old_frames.append(odf)

    if old_frames:
        old_all = pd.concat(old_frames, ignore_index=True, sort=False)
        summ = pd.concat([summ_new, old_all], ignore_index=True, sort=False)
    else:
        summ = summ_new
    summ.to_csv(OUT_DIR / "real_v5_summary.csv", index=False, encoding="utf-8-sig")

    # Save Kang donor summary
    df_kang = pd.DataFrame(kang_rows)
    if len(df_kang):
        k_num = [c for c in df_kang.columns if c not in ("dataset", "model", "seed", "count_src")]
        k_summ = df_kang.groupby(["dataset", "model"], sort=False)[k_num].mean().reset_index()
        p_kd = V4_DIR / "real_kang_donor_summary.csv"
        if p_kd.exists():
            okd = pd.read_csv(p_kd)
            okd = okd[okd["model"] != "Graph-KKT-MU"].copy()
            k_summ = pd.concat([k_summ, okd], ignore_index=True, sort=False)
        k_summ.to_csv(OUT_DIR / "kang_donor_v5_summary.csv", index=False, encoding="utf-8-sig")
    else:
        k_summ = pd.DataFrame()

    show_cols = [c for c in ("dataset", "model", "knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_strict_ge4", "ora_uniq", "train_s") if c in summ.columns]
    print("\n--- Real Summary (v5 vs scHPF vs key baselines) ---")
    sub = summ[summ["model"].isin(["scManifold-NMF-v5", "scHPF", "cNMF", "scPNMF", "NMF-CD", "LinearSCVI", "PCA"])]
    print(sub[show_cols].round(4).to_string(index=False))
    return summ, k_summ


if __name__ == "__main__":
    if "--skip-sim" not in sys.argv:
        run_synthetic_suite()
    run_real_suite()
    print("\n[DONE] Step 3.1 + 3.2 complete -> results_v5/", flush=True)
