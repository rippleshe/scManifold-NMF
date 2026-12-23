"""Summarize all Step 3 CSV outputs in results_v5/ into clean Markdown tables.

Run after `run_v5_benchmarks_and_schpf.py` and `run_v5_ablations_and_audits.py` finish:
    python experiments/summarize_v5_results.py
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_v5"
OUT_MD = RES_DIR / "STEP3_SUMMARY_TABLES.md"


def _fmt_md(df: pd.DataFrame, cols: list[str], title: str) -> str:
    keep = [c for c in cols if c in df.columns]
    if not keep or len(df) == 0:
        return f"## {title}\n\n*(No matching rows or columns)*\n"
    sub = df[keep].copy()
    for c in sub.columns:
        if pd.api.types.is_float_dtype(sub[c]):
            sub[c] = sub[c].round(4)
    header = "| " + " | ".join(sub.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
    rows = ["| " + " | ".join(str(x) for x in r) + " |" for r in sub.itertuples(index=False, name=None)]
    return f"## {title}\n\n" + "\n".join([header, sep] + rows) + "\n"


def main() -> None:
    sections: list[str] = ["# `scManifold-NMF` v5 — Step 3 Results Summary\n"]

    files = [
        ("sim_v5_summary.csv", "1. 4 NB Synthetic Benchmarks (v5 vs scHPF vs Baselines)",
         ["dataset", "model", "knn_pres", "trust", "geodesic_r", "knn_t_r2", "cos_mean", "cos_min", "collapsed", "train_s"]),
        ("real_v5_summary.csv", "2. 7 Core Real Benchmarks (v5 vs scHPF vs Baselines)",
         ["dataset", "model", "knn_pres", "trust", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_strict_ge4", "ora_uniq", "train_s"]),
        ("kang_donor_v5_summary.csv", "3. Kang2018 Cross-Donor IFN-beta Decoupling",
         ["dataset", "model", "ifn_auc", "ifn_ct_eta2", "knn_pres", "geodesic_r", "offdiag_cos", "hk_strict_ge4"]),
        ("ablation_v5_summary.csv", "4. Clean 5-Row Structural Ablation (3 seeds)",
         ["dataset", "variant", "knn_pres", "geodesic_r", "c_dpt_rho", "offdiag_cos", "hk_strict_ge4", "ora_uniq", "cos_mean", "collapsed"]),
        ("kkt_depth_T_sensitivity.csv", "5. Unrolled KKT Depth Sensitivity (T in {0, 1, 2, 4, 6})",
         ["dataset", "T_kkt", "knn_pres", "geodesic_r", "c_dpt_rho", "test_mse", "offdiag_cos", "ora_uniq", "cos_mean", "train_s"]),
        ("rank_selection_K_guide.csv", "6. Unsupervised Rank K Selection Guide",
         ["dataset", "K", "val_mse", "j50_stability", "cos_stability", "offdiag_cos", "dup_ratio", "knn_pres", "ora_uniq"]),
        ("fairness_dual_protocol_audit.csv", "7. Dual-Protocol Coordinate Fairness Audit (Spherical L2 vs Native Raw)",
         ["dataset", "protocol", "model", "knn_pres", "trust", "geodesic_r", "c_dpt_rho"]),
    ]

    found = 0
    for fname, title, cols in files:
        p = RES_DIR / fname
        if not p.exists():
            sections.append(f"## {title}\n\n*(Pending: `{fname}` not yet generated)*\n")
            continue
        found += 1
        df = pd.read_csv(p)
        if fname in ("sim_v5_summary.csv", "real_v5_summary.csv"):
            focus = ["scManifold-NMF-v5", "scHPF", "cNMF", "scPNMF", "NMF-CD", "LinearSCVI", "GNMF", "PCA", "DiffusionMap"]
            df = df[df["model"].isin(focus)].copy()
        sections.append(_fmt_md(df, cols, title))

    OUT_MD.write_text("\n".join(sections), encoding="utf-8")
    print(f"[OK] Summarized {found}/{len(files)} tables -> {OUT_MD}")


if __name__ == "__main__":
    main()
