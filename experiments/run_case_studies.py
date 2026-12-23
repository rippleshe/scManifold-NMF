"""Step 2 Biological Case Studies: Pancreas E15.5 Endocrinogenesis & Kang2018 Cross-Donor IFN-beta.

Directly contrasts scManifold-NMF (v5, closed-form ridge basal offset, no loss_geo)
against cNMF, scPNMF, and NMF-CD on strict OOS test splits, outputting traceable
gene program tables, quantitative decoupling metrics, and publication-ready Fig 4.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code"))

from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos
from mf_data import load_real_dataset
from mf_baselines import (
    fit_cnmf_baseline,
    infer_cnmf_oos,
    fit_scpnmf_baseline,
    infer_linear_oos,
    fit_nmf_cd_baseline,
    infer_nmf_cd_oos,
)
from mf_metrics import (
    _prepare_manifold_repr,
    _reference_pca_coords,
    evaluate_manifold_geometry,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    strict_hk_audit,
)

OUT_DIR = ROOT / "results_v5_case_studies"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)


def compute_umap_2d(repr_mat: np.ndarray, seed: int = 42) -> np.ndarray:
    """Compute leak-free 2D UMAP coordinates strictly from a method's OOS test representation."""
    import anndata as ad
    import scanpy as sc

    ad_tmp = ad.AnnData(X=repr_mat.astype(np.float32))
    ad_tmp.obsm["X_rep"] = repr_mat.astype(np.float32)
    sc.pp.neighbors(ad_tmp, n_neighbors=15, use_rep="X_rep", metric="euclidean", random_state=seed)
    sc.tl.umap(ad_tmp, random_state=seed, min_dist=0.35)
    return np.asarray(ad_tmp.obsm["X_umap"], dtype=np.float32)


def extract_program_table(
    method: str,
    dataset: str,
    h_bar: np.ndarray,
    c_te_bar: np.ndarray,
    y_te: np.ndarray,
    gene_names: np.ndarray,
    ora_rows: list[dict],
    top_n: int = 15,
) -> pd.DataFrame:
    """Build a traceable per-program table with top markers, enriched cell types, and top pathway."""
    ora_by_p: dict[int, list[dict]] = {}
    for r in ora_rows:
        ora_by_p.setdefault(int(r["program"]), []).append(r)

    # Normalize cell usages to proportions for interpretable enrichment
    c_prop = c_te_bar / np.maximum(c_te_bar.sum(axis=1, keepdims=True), 1e-12)
    cts = np.unique(y_te)

    records = []
    for p in range(h_bar.shape[0]):
        top_idx = np.argsort(h_bar[p])[::-1][:top_n]
        top_genes = [str(gene_names[i]) for i in top_idx]

        # Top enriched cell types by mean usage proportion
        ct_means = {ct: float(c_prop[y_te == ct, p].mean()) for ct in cts}
        sorted_cts = sorted(ct_means.items(), key=lambda kv: kv[1], reverse=True)
        top_ct_str = ", ".join(f"{ct} ({val:.2f})" for ct, val in sorted_cts[:2])

        p_ora = sorted(ora_by_p.get(p, []), key=lambda x: x["q_value"])
        top_pathway = f"{p_ora[0]['database']}:{p_ora[0]['term']} (q={p_ora[0]['q_value']:.1e})" if p_ora else "None"

        records.append({
            "dataset": dataset,
            "method": method,
            "program": f"P{p}",
            "top_cell_types": top_ct_str,
            "top15_markers": ", ".join(top_genes),
            "top_pathway": top_pathway,
            "n_sig_pathways": len(p_ora),
        })
    return pd.DataFrame(records)


def eval_kang_decoupling(
    c_tr_bar: np.ndarray,
    s_tr: np.ndarray,
    c_te_bar: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    y_tr: np.ndarray,
) -> dict:
    """Evaluate cross-donor IFN-beta decoupling on held-out donors."""
    k_prog = c_tr_bar.shape[1]
    tr_bin = (s_tr == "stim").astype(int)
    te_bin = (s_te == "stim").astype(int)
    tr_aucs = [float(roc_auc_score(tr_bin, c_tr_bar[:, j])) for j in range(k_prog)]
    ifn_idx = int(np.argmax(tr_aucs))
    ifn_auc = float(roc_auc_score(te_bin, c_te_bar[:, ifn_idx]))

    # Within-stim cell-type variance leaking into IFN program
    stim_mask = s_te == "stim"
    ifn_st = c_te_bar[stim_mask, ifn_idx]
    y_st = y_te[stim_mask]
    ss_tot = float(np.sum((ifn_st - ifn_st.mean()) ** 2))
    ss_bet = sum(
        float((y_st == ct).sum()) * ((float(ifn_st[y_st == ct].mean()) - float(ifn_st.mean())) ** 2)
        for ct in np.unique(y_st)
    )
    ifn_ct_eta2 = ss_bet / max(ss_tot, 1e-12)

    # Lineage cosine margin on ctrl cells using non-IFN programs
    stim_cols = [j for j, a in enumerate(tr_aucs) if a > 0.75] or [ifn_idx]
    lin_cols = [j for j in range(k_prog) if j not in stim_cols] or [j for j in range(k_prog) if j != ifn_idx]
    tr_ctrl = s_tr == "ctrl"
    te_ctrl = s_te == "ctrl"

    def _u(mat: np.ndarray) -> np.ndarray:
        sub = mat[:, lin_cols]
        return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)

    u_tr_c = _u(c_tr_bar[tr_ctrl])
    u_te_c = _u(c_te_bar[te_ctrl])
    types = np.unique(y_tr)
    cents = np.vstack([u_tr_c[y_tr[tr_ctrl] == t].mean(axis=0) for t in types])
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    t2i = {t: i for i, t in enumerate(types)}
    sims = u_te_c @ cents.T
    margins = []
    for i, yt in enumerate(y_te[te_ctrl]):
        yi = t2i[yt]
        oth = np.delete(sims[i], yi)
        margins.append(float(sims[i, yi] - oth.max()))

    return {
        "ifn_idx": ifn_idx,
        "ifn_auc": round(ifn_auc, 4),
        "ifn_ct_eta2": round(ifn_ct_eta2, 4),
        "ctrl_margin": round(float(np.mean(margins)), 4),
    }


def run_pancreas_case(seed: int = 42) -> dict:
    print("\n=== Case Study A: Pancreas E15.5 Endocrinogenesis (K=10) ===")
    ds = load_real_dataset("pancreas", load_counts=True)
    tr = ds["split"] == "train"
    te = ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
    y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
    t_te = ds["dpt_pseudotime"][te]
    gene_names = ds["gene_names"]
    libs = load_pathway_libraries(gene_names)
    _, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=seed)
    k = 10

    # 1. scManifold-NMF v5
    bundle = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=seed, device="cuda")
    fit_v5 = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bundle, lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, seed=seed, device="cuda")
    oos_v5 = infer_oos(fit_v5, x_te)

    # 2. cNMF (faithful 20 restarts)
    fit_cnmf = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device="cuda")
    oos_cnmf = infer_cnmf_oos(fit_cnmf, cnt_te)

    # 3. scPNMF
    fit_scp = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device="cuda")
    oos_scp = infer_linear_oos(fit_scp, x_te)

    models = {
        "scManifold-NMF (v5)": (fit_v5, oos_v5),
        "cNMF": (fit_cnmf, oos_cnmf),
        "scPNMF": (fit_scp, oos_scp),
    }

    metrics = {}
    prog_dfs = []
    umaps = {}
    c_te_dict = {}

    for mname, (fres, ores) in models.items():
        c_te_bar = ores["c_bar"]
        h_bar = fres["h_bar"]
        c_repr = _prepare_manifold_repr(c_te_bar, is_unconstrained=False)
        gm = evaluate_manifold_geometry(c_repr, z_te, t_ref=t_te, labels_ref=y_te)
        dr = h_intrinsic_summary(h_bar, gene_names)
        hk = strict_hk_audit(h_bar, gene_names, b_hk=fres.get("b_basal"))
        ora_sum, ora_rows = run_traceable_ora(h_bar, gene_names, libs, return_details=True)

        metrics[mname] = {
            "knn_pres": gm["knn_pres"],
            "geodesic_r": gm["geodesic_r"],
            "dpt_rho": gm["c_dpt_rho"],
            "off_cos": dr["offdiag_cos"],
            "hk_top50_ge4": hk["hk_contam_ge4"],
            "hk_top50_mass": hk["hk_h_mass_frac"],
            "ora_uniq": ora_sum["ora_uniq"],
            "ora_dup": ora_sum["ora_dup"],
            "train_s": fres["elapsed_seconds"],
        }
        print(f"  [{mname:20s}] knn={gm['knn_pres']:.4f} geo={gm['geodesic_r']:.4f} dpt={gm['c_dpt_rho']:.4f} "
              f"off={dr['offdiag_cos']:.4f} hk4={hk['hk_contam_ge4']} ora={ora_sum['ora_uniq']} ({fres['elapsed_seconds']}s)")

        df_p = extract_program_table(mname, "pancreas", h_bar, c_te_bar, y_te, gene_names, ora_rows)
        prog_dfs.append(df_p)
        umaps[mname] = compute_umap_2d(c_repr, seed=seed)
        c_te_dict[mname] = c_te_bar

    pd.concat(prog_dfs, ignore_index=True).to_csv(OUT_DIR / "pancreas_programs.csv", index=False)

    # Inspect constitutive basal offset b on pancreas
    b_vec = fit_v5["b_basal"].ravel()
    top_b_idx = np.argsort(b_vec)[::-1][:20]
    basal_df = pd.DataFrame({
        "gene": gene_names[top_b_idx],
        "b_basal": np.round(b_vec[top_b_idx], 4),
        "x_mean": np.round(x_tr.mean(axis=0)[top_b_idx], 4),
        "r_disp": np.round(bundle.r_disp[top_b_idx], 4),
    })
    basal_df.to_csv(OUT_DIR / "pancreas_basal_top20.csv", index=False)
    print("  Top-10 constitutive basal genes absorbed by b:", ", ".join(basal_df["gene"].head(10).tolist()))

    return {
        "metrics": metrics,
        "umaps": umaps,
        "c_te": c_te_dict,
        "y_te": y_te,
        "t_te": t_te,
        "prog_df_v5": prog_dfs[0],
        "basal_top10": basal_df["gene"].head(10).tolist(),
    }


def run_kang_case(seed: int = 42) -> dict:
    print("\n=== Case Study B: Kang2018 Cross-Donor IFN-beta (K=12, held-out donors 101 & 107) ===")
    ds = load_real_dataset("kang2018_donor", load_counts=True)
    tr = ds["split"] == "train"
    te = ds["split"] == "test"
    x_tr, x_te = ds["x_log1p"][tr], ds["x_log1p"][te]
    cnt_tr, cnt_te = ds["counts"][tr], ds["counts"][te]
    y_tr, y_te = ds["y_all"][tr], ds["y_all"][te]
    s_tr, s_te = ds["stim"][tr], ds["stim"][te]
    gene_names = ds["gene_names"]
    libs = load_pathway_libraries(gene_names)
    _, z_te = _reference_pca_coords(x_tr, x_te, n_pcs=30, seed=seed)
    k = 12

    # 1. scManifold-NMF v5
    bundle = build_manifold_graph(x_tr, k_nbr=15, two_pass=True, compute_geodesics=False, seed=seed, device="cuda")
    fit_v5 = fit_scmanifold_nmf(x_tr, latent_dim=k, bundle=bundle, lambda_man=1.0, ortho_beta=0.25, lambda_b=1.0, seed=seed, device="cuda")
    oos_v5 = infer_oos(fit_v5, x_te)

    # 2. cNMF
    fit_cnmf = fit_cnmf_baseline(cnt_tr, latent_dim=k, n_restarts=20, seed=seed, device="cuda")
    oos_cnmf = infer_cnmf_oos(fit_cnmf, cnt_te)

    # 3. NMF-CD (standard log1p NMF)
    fit_nmf = fit_nmf_cd_baseline(x_tr, latent_dim=k, seed=seed)
    oos_nmf = infer_nmf_cd_oos(fit_nmf, x_te)

    # 4. scPNMF
    fit_scp = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed, device="cuda")
    oos_scp = infer_linear_oos(fit_scp, x_te)

    models = {
        "scManifold-NMF (v5)": (fit_v5, oos_v5),
        "cNMF": (fit_cnmf, oos_cnmf),
        "NMF-CD": (fit_nmf, oos_nmf),
        "scPNMF": (fit_scp, oos_scp),
    }

    metrics = {}
    prog_dfs = []
    ifn_scores = {}

    for mname, (fres, ores) in models.items():
        c_tr_bar = fres["c_bar"]
        c_te_bar = ores["c_bar"]
        h_bar = fres["h_bar"]
        c_repr = _prepare_manifold_repr(c_te_bar, is_unconstrained=False)
        gm = evaluate_manifold_geometry(c_repr, z_te, t_ref=None, labels_ref=y_te)
        dr = h_intrinsic_summary(h_bar, gene_names)
        hk = strict_hk_audit(h_bar, gene_names, b_hk=fres.get("b_basal"))
        ora_sum, ora_rows = run_traceable_ora(h_bar, gene_names, libs, return_details=True)
        kd = eval_kang_decoupling(c_tr_bar, s_tr, c_te_bar, y_te, s_te, y_tr)

        ifn_idx = kd["ifn_idx"]
        top_ifn_genes = [str(gene_names[i]) for i in np.argsort(h_bar[ifn_idx])[::-1][:10]]

        metrics[mname] = {
            "knn_pres": gm["knn_pres"],
            "geodesic_r": gm["geodesic_r"],
            "off_cos": dr["offdiag_cos"],
            "ifn_idx": ifn_idx,
            "ifn_auc": kd["ifn_auc"],
            "ifn_ct_eta2": kd["ifn_ct_eta2"],
            "ctrl_margin": kd["ctrl_margin"],
            "hk_top50_ge4": hk["hk_contam_ge4"],
            "ora_uniq": ora_sum["ora_uniq"],
            "top_ifn_markers": ", ".join(top_ifn_genes),
            "train_s": fres["elapsed_seconds"],
        }
        print(f"  [{mname:20s}] ifn_auc={kd['ifn_auc']:.4f} eta2={kd['ifn_ct_eta2']:.4f} margin={kd['ctrl_margin']:.4f} "
              f"knn={gm['knn_pres']:.4f} off={dr['offdiag_cos']:.4f} | P{ifn_idx}: {', '.join(top_ifn_genes[:6])}")

        df_p = extract_program_table(mname, "kang2018_donor", h_bar, c_te_bar, y_te, gene_names, ora_rows)
        prog_dfs.append(df_p)

        # Store normalized IFN program usage for plotting (scaled to [0, 1] by 99th percentile for fair visual comparison)
        raw_ifn = c_te_bar[:, ifn_idx]
        scale = max(float(np.percentile(raw_ifn, 99)), 1e-6)
        ifn_scores[mname] = np.clip(raw_ifn / scale, 0.0, 1.25)

    pd.concat(prog_dfs, ignore_index=True).to_csv(OUT_DIR / "kang_programs.csv", index=False)
    return {
        "metrics": metrics,
        "ifn_scores": ifn_scores,
        "y_te": y_te,
        "s_te": s_te,
    }


def plot_fig4(panc: dict, kang: dict) -> None:
    """Generate publication-ready multi-panel Figure 4 (PNG 300dpi + Vector PDF)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.0, 1.0, 1.22], hspace=0.36, wspace=0.28)

    # --- Row 1: Pancreas OOS UMAPs (a, b, c) + v5 Program Specificity Heatmap (d) ---
    stage_order = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Pre-endocrine", "Beta", "Alpha", "Delta", "Epsilon"]
    present_stages = [s for s in stage_order if s in set(panc["y_te"])]
    extra_stages = [s for s in np.unique(panc["y_te"]) if s not in present_stages]
    all_stages = present_stages + extra_stages
    palette = dict(zip(all_stages, sns.color_palette("tab10", n_colors=len(all_stages))))

    panel_labels_r1 = ["a", "b", "c"]
    for idx, mname in enumerate(["scManifold-NMF (v5)", "cNMF", "scPNMF"]):
        ax = fig.add_subplot(gs[0, idx])
        coords = panc["umaps"][mname]
        for st in all_stages:
            mask = panc["y_te"] == st
            ax.scatter(coords[mask, 0], coords[mask, 1], s=7, alpha=0.82, c=[palette[st]], label=st, linewidths=0)
        m = panc["metrics"][mname]
        title_str = f"{panel_labels_r1[idx]}. {mname}\nkNN={m['knn_pres']:.3f} | DPT $\\rho$={m['dpt_rho']:.3f} | OffCos={m['off_cos']:.3f}"
        ax.set_title(title_str, fontweight="bold" if idx == 0 else "normal", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("OOS UMAP 1")
        if idx == 0:
            ax.set_ylabel("OOS UMAP 2")
        if idx == 2:
            ax.legend(loc="center left", bbox_to_anchor=(-2.35, -0.17), ncol=4, frameon=False, markerscale=1.8, handletextpad=0.3, columnspacing=0.9)

    # Panel d: v5 Program x Stage Specificity Heatmap
    ax_hm = fig.add_subplot(gs[0, 3])
    c_v5 = panc["c_te"]["scManifold-NMF (v5)"]
    c_prop = c_v5 / np.maximum(c_v5.sum(axis=1, keepdims=True), 1e-12)
    mat = np.zeros((c_prop.shape[1], len(all_stages)), dtype=np.float32)
    for j, st in enumerate(all_stages):
        mat[:, j] = c_prop[panc["y_te"] == st].mean(axis=0)
    # Row-wise z-score for clean visual specificity
    mat_z = (mat - mat.mean(axis=1, keepdims=True)) / np.maximum(mat.std(axis=1, keepdims=True), 1e-6)
    # Sort programs by peak developmental stage
    prog_order = np.argsort(np.argmax(mat_z, axis=1))
    mat_z_ord = mat_z[prog_order]
    prog_df_v5 = panc["prog_df_v5"]
    ylabels = []
    for p in prog_order:
        top3 = ", ".join(prog_df_v5.loc[p, "top15_markers"].split(", ")[:3])
        ylabels.append(f"P{p}: {top3}")

    sns.heatmap(
        mat_z_ord,
        ax=ax_hm,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.5,
        vmax=2.3,
        xticklabels=all_stages,
        yticklabels=ylabels,
        cbar_kws={"label": "Row z-score", "shrink": 0.8},
    )
    ax_hm.set_title("d. scManifold-NMF (v5) Program Specificity", fontweight="bold", pad=6)
    ax_hm.set_xticklabels(ax_hm.get_xticklabels(), rotation=38, ha="right")
    ax_hm.set_yticklabels(ax_hm.get_yticklabels(), rotation=0, fontsize=7.0)

    # --- Row 2: Kang2018 Cross-Donor IFN-beta Decoupling (e, f, g) + Quantitative Trade-off (h) ---
    # Select major PBMC lineages (>= 30 cells in test) for crisp violin/box comparison
    y_k = kang["y_te"]
    s_k = kang["s_te"]
    ct_counts = pd.Series(y_k).value_counts()
    major_cts = ct_counts[ct_counts >= 40].index.tolist()[:6]

    panel_labels_r2 = ["e", "f", "g"]
    for idx, mname in enumerate(["scManifold-NMF (v5)", "cNMF", "NMF-CD"]):
        ax = fig.add_subplot(gs[1, idx])
        mask = np.isin(y_k, major_cts)
        df_plot = pd.DataFrame({
            "Cell Type": y_k[mask],
            "Condition": np.where(s_k[mask] == "stim", "IFN-$\\beta$", "Ctrl"),
            "IFN Program": kang["ifn_scores"][mname][mask],
        })
        sns.boxplot(
            data=df_plot,
            x="Cell Type",
            y="IFN Program",
            hue="Condition",
            order=major_cts,
            hue_order=["Ctrl", "IFN-$\\beta$"],
            palette={"Ctrl": "#9ecae1", "IFN-$\\beta$": "#de2d26"},
            fliersize=0.8,
            linewidth=0.8,
            ax=ax,
        )
        m = kang["metrics"][mname]
        ax.set_title(
            f"{panel_labels_r2[idx]}. {mname} (Unseen Donors)\nIFN AUC={m['ifn_auc']:.3f} | Lineage Leakage $\\eta^2$={m['ifn_ct_eta2']:.3f}",
            fontweight="bold" if idx == 0 else "normal",
            pad=6,
        )
        ax.set_xlabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7.3)
        ax.set_ylim(-0.04, 1.30)
        if idx == 0:
            ax.set_ylabel("Scaled IFN-$\\beta$ Program Activity")
            ax.legend(title="", loc="upper right", frameon=False)
        else:
            ax.set_ylabel("")
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    # Panel h: Kang2018 Decoupling Summary (AUC vs 1 - eta2)
    ax_sum = fig.add_subplot(gs[1, 3])
    methods_k = ["scManifold-NMF (v5)", "cNMF", "NMF-CD", "scPNMF"]
    colors_k = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    x_vals = [kang["metrics"][m]["ifn_ct_eta2"] for m in methods_k]
    y_vals = [kang["metrics"][m]["ifn_auc"] for m in methods_k]
    s_vals = [max(80, 500 * kang["metrics"][m]["knn_pres"]) for m in methods_k]

    for m, xv, yv, sv, col in zip(methods_k, x_vals, y_vals, s_vals, colors_k):
        ax_sum.scatter(xv, yv, s=sv, c=col, alpha=0.9, edgecolors="black", linewidths=0.9, zorder=4)
        offset_y = -0.028 if m == "scManifold-NMF (v5)" else 0.015
        offset_x = 0.015 if xv < 0.35 else -0.04
        ax_sum.annotate(
            f"{m}\n(kNN={kang['metrics'][m]['knn_pres']:.3f})",
            (xv, yv),
            xytext=(xv + offset_x, yv + offset_y),
            fontsize=7.3,
            fontweight="bold" if m == "scManifold-NMF (v5)" else "normal",
            color=col,
        )
    ax_sum.set_xlabel("Within-Stim Lineage Leakage $\\eta^2$ (lower is cleaner)")
    ax_sum.set_ylabel("Cross-Donor IFN-$\\beta$ ROC-AUC (higher is better)")
    ax_sum.set_title("h. Cross-Donor Perturbation Decoupling", fontweight="bold", pad=6)
    ax_sum.invert_xaxis()
    ax_sum.grid(True, linestyle="--", alpha=0.35)
    ax_sum.set_ylim(min(y_vals) - 0.08, 1.03)

    fig.suptitle(
        "Biological Case Studies: Developmental Trajectory Resolution (Pancreas E15.5) & Cross-Donor Perturbation Decoupling (Kang2018)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(FIG_DIR / "Fig4_v5_case_studies.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig4_v5_case_studies.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved publication figures to {FIG_DIR / 'Fig4_v5_case_studies.png'} and .pdf")


def main() -> None:
    panc = run_pancreas_case(seed=42)
    kang = run_kang_case(seed=42)
    plot_fig4(panc, kang)

    summary = {
        "pancreas": {
            "metrics": panc["metrics"],
            "basal_top10": panc["basal_top10"],
        },
        "kang2018_donor": {
            "metrics": kang["metrics"],
        },
    }
    (OUT_DIR / "case_studies_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary JSON and marker tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
