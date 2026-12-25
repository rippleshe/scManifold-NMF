"""Quantitative Biological Case Studies (Data & Traceable Tables Only — Zero Plotting).

Extracts traceable gene program tables, basal offset top-20 genes, and decoupling metrics for:
  1. Pancreas E15.5 Endocrinogenesis (K=10, strict OOS test split)
  2. Kang2018 Cross-Donor IFN-beta Stimulation (K=12, unseen donors 101 & 107)

Outputs to results/case_studies/:
  - pancreas_programs.csv
  - pancreas_basal_top20.csv
  - kang_programs.csv
  - case_studies_summary.json
"""
from __future__ import annotations

import json
import os
import sys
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
    fit_schpf_baseline,
    fit_scpnmf_baseline,
    infer_cnmf_oos,
    infer_gnmf_oos,
    infer_ldvae_oos,
    infer_nmf_cd_oos,
    infer_schpf_oos,
    infer_scpnmf_oos,
)
from benchmarks.data import load_real_dataset
from benchmarks.metrics import (
    collapse_redundant_pathways,
    evaluate_kang_ifn_decoupling,
    evaluate_manifold_geometry,
    h_intrinsic_summary,
    load_pathway_libraries,
    prepare_manifold_repr,
    reference_pca_coords,
    run_traceable_ora,
    strict_hk_audit,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "results" / "case_studies"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAIN_PARAMS = dict(lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, kkt_steps=4)


def _extract_program_table(
    method: str,
    dataset: str,
    h_bar: np.ndarray,
    c_te_bar: np.ndarray,
    y_te: np.ndarray,
    gene_names: np.ndarray,
    ora_rows: list[dict],
    libs: dict,
    top_n: int = 15,
) -> pd.DataFrame:
    ora_by_p: dict[int, list[dict]] = {}
    for r in ora_rows:
        ora_by_p.setdefault(int(r["program"]), []).append(r)

    c_prop = c_te_bar / np.maximum(c_te_bar.sum(axis=1, keepdims=True), 1e-12)
    cts = np.unique(y_te)
    records = []
    for p in range(h_bar.shape[0]):
        top_genes = [str(gene_names[i]) for i in np.argsort(h_bar[p])[::-1][:top_n]]
        ct_means = sorted(((ct, float(c_prop[y_te == ct, p].mean())) for ct in cts), key=lambda kv: kv[1], reverse=True)
        top_ct_str = ", ".join(f"{ct} ({val:.2f})" for ct, val in ct_means[:2])
        p_ora = sorted(ora_by_p.get(p, []), key=lambda x: x["q_value"])
        if p_ora:
            best = p_ora[0]
            top_pw = f"{best['database']}:{best['term']} (q={best['q_value']:.1e})"
            ov_ratio = best.get("overlap_ratio", str(best["overlap"]))
            fold_enr = best.get("fold_enrichment", float("nan"))
            odds_r = best.get("odds_ratio", float("nan"))
            top_q = best["q_value"]
            n_themes = collapse_redundant_pathways(p_ora, libs, overlap_thresh=0.50)["n_themes"]
        else:
            top_pw, ov_ratio, fold_enr, odds_r, top_q, n_themes = "None", "0/0", float("nan"), float("nan"), float("nan"), 0
        records.append({
            "dataset": dataset,
            "method": method,
            "program": f"P{p}",
            "top_cell_types": top_ct_str,
            "top15_markers": ", ".join(top_genes),
            "top_pathway": top_pw,
            "overlap_ratio": ov_ratio,
            "fold_enrichment": fold_enr,
            "odds_ratio": odds_r,
            "top_q_value": top_q,
            "n_sig_pathways": len(p_ora),
            "n_indep_themes": n_themes,
        })
    return pd.DataFrame(records)


def run_pancreas_case_study() -> dict:
    print("\n=== [Case Study 1] Pancreas E15.5 Endocrinogenesis (K=10, Strict OOS) ===", flush=True)
    ds = load_real_dataset("pancreas", load_counts=True)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
    cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
    y_te, t_te = ds["y_all"][te], ds["dpt_pseudotime"][te]
    _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
    libs = load_pathway_libraries(ds["gene_names"])
    k = 10

    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
    fits = {
        "scManifold-NMF": (fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **MAIN_PARAMS), None),
        "cNMF": (fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=42, device=DEV), None),
        "scHPF": (fit_schpf_baseline(cnt_tr, latent_dim=k, seed=42, device=DEV), None),
        "scPNMF": (fit_scpnmf_baseline(x_tr, latent_dim=k, seed=42, device=DEV), None),
        "GNMF": (fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=42, device=DEV), None),
        "NMF-CD": (fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=42), None),
        "LDVAE": (fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=42, device=DEV), None),
    }
    infs = {
        "scManifold-NMF": infer_oos(fits["scManifold-NMF"][0], x_te, device=DEV),
        "cNMF": infer_cnmf_oos(fits["cNMF"][0], cnt_te),
        "scHPF": infer_schpf_oos(fits["scHPF"][0], cnt_te, seed=42),
        "scPNMF": infer_scpnmf_oos(fits["scPNMF"][0], x_te),
        "GNMF": infer_gnmf_oos(fits["GNMF"][0], x_te, steps=300),
        "NMF-CD": infer_nmf_cd_oos(fits["NMF-CD"][0], x_te),
        "LDVAE": infer_ldvae_oos(fits["LDVAE"][0], cnt_te),
    }

    # Export top-20 basal offset genes
    b_vec = fits["scManifold-NMF"][0]["b_basal"]
    top_b = np.argsort(b_vec)[::-1][:20]
    b_df = pd.DataFrame({
        "rank": np.arange(1, 21),
        "gene": [str(ds["gene_names"][i]) for i in top_b],
        "b_weight": np.round(b_vec[top_b], 4),
        "train_mean": np.round(x_tr[:, top_b].mean(axis=0), 4),
        "r_disp": np.round(bnd.r_disp[top_b], 4),
    })
    b_df.to_csv(OUT_DIR / "pancreas_basal_top20.csv", index=False, encoding="utf-8-sig")

    prog_tables = []
    metrics_out = {}
    for mname in ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE"):
        fit = fits[mname][0]
        inf = infs[mname]
        is_unc = (mname == "LDVAE")
        c_repr = prepare_manifold_repr(inf["c_manifold"] if is_unc else inf["c_bar"], is_unconstrained=is_unc)
        g = evaluate_manifold_geometry(c_repr, z_te, t_ref=t_te, labels_ref=y_te, seed=42)
        hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
        hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
        ora_sum = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
        ora_fix, ora_fix_rows = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, return_details=True, fixed_denom=True)
        c_for_tbl = np.maximum(inf["c_bar"], 0.0) if is_unc else inf["c_bar"]
        prog_tables.append(_extract_program_table(mname, "pancreas", fit["h_bar"], c_for_tbl, y_te, ds["gene_names"], ora_fix_rows, libs))
        metrics_out[mname] = {
            "knn_pres": g["knn_pres"],
            "geodesic_r": g["geodesic_r"],
            "c_dpt_rho": g["c_dpt_rho"],
            "offdiag_cos": hi["offdiag_cos"],
            "hk_contam_ge4": hk["hk_contam_ge4"],
            "ora_uniq": ora_sum["ora_uniq"],
            "ora_fix_uniq": ora_fix["ora_uniq"],
            "ora_strict_uniq": ora_fix["ora_strict_uniq"],
            "ora_theme_uniq": ora_fix["ora_theme_uniq"],
        }
        print(f"  {mname:16s}: {metrics_out[mname]}", flush=True)

    pd.concat(prog_tables, ignore_index=True).to_csv(OUT_DIR / "pancreas_programs.csv", index=False, encoding="utf-8-sig")
    print(f"  Basal top-10 genes: {', '.join(b_df['gene'].tolist()[:10])}", flush=True)

    import umap
    u_pan = prepare_manifold_repr(infs["scManifold-NMF"]["c_bar"], False)
    pan_umap = umap.UMAP(n_neighbors=15, min_dist=0.35, metric="euclidean", random_state=42).fit_transform(u_pan).astype(np.float32)
    c_pan_bar = infs["scManifold-NMF"]["c_bar"]
    c_pan_prop = (c_pan_bar / np.maximum(c_pan_bar.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    emb_pan = {
        "pan_umap": pan_umap,
        "pan_dpt": t_te.astype(np.float32),
        "pan_stage": np.asarray(y_te, dtype=np.str_),
        "pan_c_prop": c_pan_prop,
    }
    return {"metrics": metrics_out, "basal_top10": b_df["gene"].tolist()[:10]}, emb_pan


def run_kang_case_study() -> dict:
    print("\n=== [Case Study 2] Kang2018 Cross-Donor IFN-beta (K=12, Unseen Donors 101 & 107) ===", flush=True)
    ds = load_real_dataset("kang2018_donor", load_counts=True)
    tr, te = ds["split"] == "train", ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr = ds["counts"][tr] if "counts" in ds else np.expm1(x_tr)
    cnt_te = ds["counts"][te] if "counts" in ds else np.expm1(x_te)
    lib_tr = cnt_tr.sum(axis=1)
    lib_te = cnt_te.sum(axis=1)
    y_te, s_tr, s_te = ds["y_all"][te], ds["stim"][tr], ds["stim"][te]
    _, z_te = reference_pca_coords(x_tr, x_te, n_pcs=30, seed=42)
    libs = load_pathway_libraries(ds["gene_names"])
    k = 12

    bnd = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, device=DEV)
    fits = {
        "scManifold-NMF": fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bnd, seed=42, device=DEV, **MAIN_PARAMS),
        "cNMF": fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=42, device=DEV),
        "scHPF": fit_schpf_baseline(cnt_tr, latent_dim=k, seed=42, device=DEV),
        "scPNMF": fit_scpnmf_baseline(x_tr, latent_dim=k, seed=42, device=DEV),
        "GNMF": fit_gnmf_baseline(x_tr, latent_dim=k, graph_gamma=0.20, ortho_beta=0.25, seed=42, device=DEV),
        "NMF-CD": fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=42),
        "LDVAE": fit_ldvae_baseline(cnt_tr, latent_dim=k, max_epochs=250, batch_size=256, seed=42, device=DEV),
    }
    infs = {
        "scManifold-NMF": infer_oos(fits["scManifold-NMF"], x_te, device=DEV),
        "cNMF": infer_cnmf_oos(fits["cNMF"], cnt_te),
        "scHPF": infer_schpf_oos(fits["scHPF"], cnt_te, seed=42),
        "scPNMF": infer_scpnmf_oos(fits["scPNMF"], x_te),
        "GNMF": infer_gnmf_oos(fits["GNMF"], x_te, steps=300),
        "NMF-CD": infer_nmf_cd_oos(fits["NMF-CD"], x_te),
        "LDVAE": infer_ldvae_oos(fits["LDVAE"], cnt_te),
    }

    prog_tables = []
    metrics_out = {}
    ours_ifn_idx = 1
    donors_te = ds["batch_key"][te] if ds["batch_key"] is not None else None
    for mname in ("scManifold-NMF", "cNMF", "scHPF", "scPNMF", "GNMF", "NMF-CD", "LDVAE"):
        fit, inf = fits[mname], infs[mname]
        is_unc = (mname == "LDVAE")
        c_repr = prepare_manifold_repr(inf["c_manifold"] if is_unc else inf["c_bar"], is_unconstrained=is_unc)
        g = evaluate_manifold_geometry(c_repr, z_te, labels_ref=y_te, seed=42)
        hi = h_intrinsic_summary(fit["h_bar"], ds["gene_names"])
        hk = strict_hk_audit(fit["h_bar"], ds["gene_names"], b_basal=fit.get("b_basal"))
        ora_sum = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, fixed_denom=False)
        ora_fix, ora_fix_rows = run_traceable_ora(fit["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05, return_details=True, fixed_denom=True)
        is_cnt = mname in ("cNMF", "scHPF")
        kd = evaluate_kang_ifn_decoupling(
            fit["c_bar"], s_tr, inf["c_bar"], y_te, s_te,
            lib_tr=(lib_tr if is_cnt else None),
            lib_te=(lib_te if is_cnt else None),
            row_normalize=False,
            allow_signed=is_unc,
            donors_te=donors_te,
        )
        if mname == "scManifold-NMF":
            ours_ifn_idx = int(kd["ifn_idx"])
        c_for_tbl = np.maximum(inf["c_bar"], 0.0) if is_unc else inf["c_bar"]
        prog_tables.append(_extract_program_table(mname, "kang2018_donor", fit["h_bar"], c_for_tbl, y_te, ds["gene_names"], ora_fix_rows, libs))
        metrics_out[mname] = {
            "ifn_program": f"P{kd['ifn_idx']}",
            "ifn_auc": kd["ifn_auc"],
            "ifn_ct_eta2": kd["ifn_ct_eta2"],
            "ifn_ct_eta2_raw": kd["ifn_ct_eta2_raw"],
            "per_donor": kd.get("per_donor", {}),
            "knn_pres": g["knn_pres"],
            "geodesic_r": g["geodesic_r"],
            "offdiag_cos": hi["offdiag_cos"],
            "hk_contam_ge4": hk["hk_contam_ge4"],
            "ora_uniq": ora_sum["ora_uniq"],
            "ora_fix_uniq": ora_fix["ora_uniq"],
            "ora_strict_uniq": ora_fix["ora_strict_uniq"],
            "ora_theme_uniq": ora_fix["ora_theme_uniq"],
        }
        print(f"  {mname:16s}: {metrics_out[mname]}", flush=True)

    pd.concat(prog_tables, ignore_index=True).to_csv(OUT_DIR / "kang_programs.csv", index=False, encoding="utf-8-sig")

    import umap
    u_kang = prepare_manifold_repr(infs["scManifold-NMF"]["c_bar"], False)
    kang_umap = umap.UMAP(n_neighbors=15, min_dist=0.35, metric="euclidean", random_state=42).fit_transform(u_kang).astype(np.float32)
    c_kang_bar = infs["scManifold-NMF"]["c_bar"]
    c_kang_prop = (c_kang_bar / np.maximum(c_kang_bar.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    emb_kang = {
        "kang_umap": kang_umap,
        "kang_stim": np.asarray(s_te, dtype=np.str_),
        "kang_ct": np.asarray(y_te, dtype=np.str_),
        "kang_c_prop": c_kang_prop,
        "kang_ifn_idx": np.asarray(ours_ifn_idx, dtype=np.int32),
    }
    return {"metrics": metrics_out}, emb_kang


if __name__ == "__main__":
    pan_res, emb_pan = run_pancreas_case_study()
    kang_res, emb_kang = run_kang_case_study()
    summary = {
        "pancreas": pan_res,
        "kang2018_donor": kang_res,
    }
    (OUT_DIR / "case_studies_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "case_study_embeddings.npz", **emb_pan, **emb_kang)
    print(f"\n[DONE] Case study tables & embeddings saved to {OUT_DIR}", flush=True)
