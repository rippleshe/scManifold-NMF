"""Export exact zero-leakage C-manifold UMAPs, H dictionaries, and basal vectors across all 8 methods.

Covers 3 flagship real single-cell benchmarks (seed=42, identical zero-leakage protocol):
  1. pancreas        (K=10, 741 OOS test cells; developmental stages + DPT + S/G2M scores)
  2. bonemarrow      (K=12, 1,156 OOS test cells; Palantir pseudotime & differentiation potential)
  3. kang2018_donor  (K=12, 3,066 OOS unseen-donor cells 101 & 107; immune lineages + IFN-beta)

Saves compact cache to results/case_studies/viz_cache_all_methods.npz and metadata JSON to
results/case_studies/viz_cache_summary.json for fast, reproducible publication plotting.
"""
from __future__ import annotations

import json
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
import torch
import umap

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
from benchmarks.data import load_real_dataset
from benchmarks.metrics import (
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    evaluate_oos_manifold_transfer,
    h_intrinsic_summary,
    prepare_manifold_repr,
    reference_pca_coords,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results" / "case_studies"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)
METHODS = ("scManifold-NMF", "GNMF", "scPNMF", "cNMF", "scHPF", "NMF-CD", "LDVAE", "PCA")
MKEY = {
    "scManifold-NMF": "ours",
    "GNMF": "gnmf",
    "scPNMF": "scpnmf",
    "cNMF": "cnmf",
    "scHPF": "schpf",
    "NMF-CD": "nmfcd",
    "LDVAE": "ldvae",
    "PCA": "pca",
}


def _compute_umap(c_repr: np.ndarray, seed: int = 42) -> np.ndarray:
    emb = umap.UMAP(
        n_neighbors=15,
        min_dist=0.35,
        metric="euclidean",
        random_state=seed,
    ).fit_transform(np.asarray(c_repr, dtype=np.float32))
    return np.asarray(emb, dtype=np.float32)


def run_dataset(ds_name: str, k: int, seed: int = 42) -> tuple[dict[str, np.ndarray], dict]:
    t0 = time.perf_counter()
    print(f"\n=== Extracting visualization cache: {ds_name} (K={k}, seed={seed}) ===", flush=True)
    ds = load_real_dataset(ds_name, load_counts=True)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
    cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
    y_te = ds["y_all"][te]
    t_te = ds["dpt_pseudotime"][te] if ds["dpt_pseudotime"] is not None else None
    _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=seed)

    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)

    fits = {
        "scManifold-NMF": fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=seed, device=DEV, **MAIN_PARAMS),
        "GNMF": fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=seed, device=DEV),
        "scPNMF": fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device=DEV),
        "cNMF": fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device=DEV),
        "scHPF": fit_schpf_baseline(cnt_tr, latent_dim=k, max_iter=500, seed=seed, device=DEV),
        "NMF-CD": fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed),
        "LDVAE": fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=seed, device=DEV),
        "PCA": fit_pca_baseline(x_tr, latent_dim=k, seed=seed),
    }
    infs = {
        "scManifold-NMF": infer_oos(fits["scManifold-NMF"], x_te, device=DEV),
        "GNMF": infer_gnmf_oos(fits["GNMF"], x_te, steps=300),
        "scPNMF": infer_scpnmf_oos(fits["scPNMF"], x_te),
        "cNMF": infer_cnmf_oos(fits["cNMF"], cnt_te),
        "scHPF": infer_schpf_oos(fits["scHPF"], cnt_te, seed=seed),
        "NMF-CD": infer_nmf_cd_oos(fits["NMF-CD"], x_te),
        "LDVAE": infer_ldvae_oos(fits["LDVAE"], cnt_te),
        "PCA": infer_pca_oos(fits["PCA"], x_te),
    }

    p = "kang" if ds_name == "kang2018_donor" else ds_name
    arrays: dict[str, np.ndarray] = {
        f"{p}_genes": ds["gene_names"],
        f"{p}_y_te": y_te,
        f"{p}_b_basal": np.asarray(fits["scManifold-NMF"]["b_basal"], dtype=np.float32),
        f"{p}_r_disp": np.asarray(bnd.r_disp, dtype=np.float32),
        f"{p}_x_tr_mean": np.asarray(x_tr.mean(axis=0), dtype=np.float32),
    }
    if t_te is not None:
        arrays[f"{p}_dpt"] = np.asarray(t_te, dtype=np.float32)

    labels_df = ds["labels_df"]
    if ds_name == "pancreas":
        arrays[f"{p}_S_score"] = np.asarray(labels_df["S_score"].values[te], dtype=np.float32)
        arrays[f"{p}_G2M_score"] = np.asarray(labels_df["G2M_score"].values[te], dtype=np.float32)
    elif ds_name == "bonemarrow":
        arrays[f"{p}_palantir_pt"] = np.asarray(labels_df["palantir_pseudotime"].values[te], dtype=np.float32)
        arrays[f"{p}_palantir_dp"] = np.asarray(labels_df["palantir_diff_potential"].values[te], dtype=np.float32)
    elif ds_name == "kang2018_donor":
        arrays[f"{p}_stim_te"] = ds["stim"][te]
        arrays[f"{p}_donor_te"] = ds["batch_key"][te]

    summary: dict[str, dict] = {}
    lib_tr = cnt_tr.sum(axis=1)
    lib_te = cnt_te.sum(axis=1)
    s_tr = ds["stim"][tr] if ds["stim"] is not None else None
    s_te = ds["stim"][te] if ds["stim"] is not None else None

    for mname in METHODS:
        mk = MKEY[mname]
        fit, inf = fits[mname], infs[mname]
        is_unc = mname in ("LDVAE", "PCA")
        c_tr_raw = fit["c_manifold_tr"] if is_unc else fit["c_bar"]
        c_te_raw = inf["c_manifold"] if is_unc else inf["c_bar"]
        c_tr_repr = prepare_manifold_repr(c_tr_raw, is_unconstrained=is_unc)
        c_te_repr = prepare_manifold_repr(c_te_raw, is_unconstrained=is_unc)

        g = evaluate_manifold_geometry(c_te_repr, z_te, t_ref=t_te, labels_ref=y_te, seed=seed)
        hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
        um = _compute_umap(c_te_repr, seed=seed)

        arrays[f"{p}_{mk}_umap"] = um
        arrays[f"{p}_{mk}_h_bar"] = np.asarray(fit["h_bar"], dtype=np.float32)
        if not is_unc:
            c_prop = (inf["c_bar"] / np.maximum(inf["c_bar"].sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
            arrays[f"{p}_{mk}_c_prop"] = c_prop
        else:
            arrays[f"{p}_{mk}_c_repr"] = np.asarray(c_te_repr, dtype=np.float32)
            if "h_abs_bar" in fit:
                arrays[f"{p}_{mk}_h_abs_bar"] = np.asarray(fit["h_abs_bar"], dtype=np.float32)
        if mname == "cNMF" and "h_sc_bar" in fit:
            arrays[f"{p}_{mk}_h_sc_bar"] = np.asarray(fit["h_sc_bar"], dtype=np.float32)

        rec: dict = {
            "knn_pres": round(float(g["knn_pres"]), 4),
            "geodesic_r": round(float(g["geodesic_r"]), 4),
            "offdiag_cos": round(float(hi["offdiag_cos"]), 4),
        }

        if ds_name == "pancreas":
            trf_s = evaluate_oos_manifold_transfer(
                c_tr_repr, c_te_repr,
                t_tr=labels_df["S_score"].values[tr].astype(np.float32),
                t_te=labels_df["S_score"].values[te].astype(np.float32),
            )
            trf_g2m = evaluate_oos_manifold_transfer(
                c_tr_repr, c_te_repr,
                t_tr=labels_df["G2M_score"].values[tr].astype(np.float32),
                t_te=labels_df["G2M_score"].values[te].astype(np.float32),
            )
            rec["S_r2"] = round(float(trf_s["oos_t_r2"]), 4)
            rec["G2M_r2"] = round(float(trf_g2m["oos_t_r2"]), 4)
        elif ds_name == "bonemarrow":
            trf_pt = evaluate_oos_manifold_transfer(
                c_tr_repr, c_te_repr,
                t_tr=labels_df["palantir_pseudotime"].values[tr].astype(np.float32),
                t_te=labels_df["palantir_pseudotime"].values[te].astype(np.float32),
            )
            trf_dp = evaluate_oos_manifold_transfer(
                c_tr_repr, c_te_repr,
                t_tr=labels_df["palantir_diff_potential"].values[tr].astype(np.float32),
                t_te=labels_df["palantir_diff_potential"].values[te].astype(np.float32),
            )
            rec["palantir_pt_r2"] = round(float(trf_pt["oos_t_r2"]), 4)
            rec["palantir_dp_r2"] = round(float(trf_dp["oos_t_r2"]), 4)
        elif ds_name == "kang2018_donor":
            is_cnt = mname in ("cNMF", "scHPF")
            kd = evaluate_kang_ifn_decoupling(
                fit["c_bar"], s_tr, inf["c_bar"], y_te, s_te,
                lib_tr=(lib_tr if is_cnt else None),
                lib_te=(lib_te if is_cnt else None),
                row_normalize=False,
                allow_signed=is_unc,
                donors_te=ds["batch_key"][te],
            )
            rec["ifn_idx"] = int(kd["ifn_idx"])
            rec["ifn_auc"] = round(float(kd["ifn_auc"]), 4)
            rec["ifn_eta2"] = round(float(kd["ifn_ct_eta2"]), 4)
            # Save per-cell IFN score (oriented positive for stimulated cells) for UMAP overlay
            raw_ifn = inf["c_bar"][:, int(kd["ifn_idx"])].astype(np.float32)
            if is_cnt:
                raw_ifn = np.log1p(np.maximum(raw_ifn, 0.0) * (1e4 / np.maximum(lib_te, 1.0))).astype(np.float32)
            elif is_unc:
                if raw_ifn[s_te == "stim"].mean() < raw_ifn[s_te == "ctrl"].mean():
                    raw_ifn = -raw_ifn
            arrays[f"{p}_{mk}_ifn_score"] = raw_ifn

        summary[mname] = rec
        print(f"  {mname:16s}: {rec}", flush=True)

    print(f"  Done {ds_name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return arrays, summary


def main() -> None:
    all_arrays: dict[str, np.ndarray] = {}
    all_summary: dict[str, dict] = {}
    for ds_name, k in (("pancreas", 10), ("bonemarrow", 12), ("kang2018_donor", 12)):
        arrs, summ = run_dataset(ds_name, k, seed=42)
        all_arrays.update(arrs)
        all_summary[ds_name] = summ
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    np.savez_compressed(OUT_DIR / "viz_cache_all_methods.npz", **all_arrays)
    (OUT_DIR / "viz_cache_summary.json").write_text(
        json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[DONE] Saved {len(all_arrays)} arrays to {OUT_DIR / 'viz_cache_all_methods.npz'}", flush=True)


if __name__ == "__main__":
    main()
