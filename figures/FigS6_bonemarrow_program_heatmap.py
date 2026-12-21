"""Supp Fig S6: BoneMarrow CD34+ learned program specificity heatmap and pathway enrichment."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.85,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    res = here.parent / "results"
    bz = np.load(res / "repr_bonemarrow.npz", allow_pickle=True)
    c_te = bz["Graph_KKT_MU_raw_c_te"]
    t_te = bz["t_te"]
    y_te = bz["y_te"]
    mk_b = pd.read_csv(res / "real_program_markers.csv")
    mk_b = mk_b[mk_b["dataset"] == "bonemarrow"].sort_values("program")
    ora_b = pd.read_csv(res / "real_ora_details.csv")
    ora_b = ora_b[ora_b["dataset"] == "bonemarrow"].copy()

    # Order clusters by mean Palantir pseudotime
    clusters = np.unique(y_te).tolist()
    clusters.sort(key=lambda cl: float(t_te[y_te == cl].mean()))
    k_prog = c_te.shape[1]
    mat = np.zeros((k_prog, len(clusters)), dtype=np.float32)
    for j, cl in enumerate(clusters):
        mat[:, j] = c_te[y_te == cl].mean(axis=0)
    mat_norm = mat / np.maximum(mat.max(axis=1, keepdims=True), 1e-8)
    prog_order = np.argsort(np.argmax(mat_norm, axis=1), kind="stable")
    mat_ord = mat_norm[prog_order]

    cl_names = {
        "0": "C0 (HSC)", "1": "C1 (MPP)", "4": "C4 (GMP)", "6": "C6 (MonoP)", "2": "C2 (MEP)",
        "3": "C3 (Gran)", "5": "C5 (CLP)", "9": "C9 (Mega)", "7": "C7 (DC)", "8": "C8 (Ery)",
    }
    x_labels = [cl_names.get(str(c), str(c)) for c in clusters]
    y_labels = []
    for p in prog_order:
        genes = str(mk_b[mk_b["program"] == p]["top_genes"].iloc[0]).split(",")[:2]
        y_labels.append(f"P{p}: {','.join(genes)}")

    ora_b["mlog10q"] = -np.log10(np.maximum(ora_b["q_value"].values, 1e-30))
    chosen = []
    seen = set()
    for p in prog_order:
        sub = ora_b[ora_b["program"] == p].sort_values("q_value")
        for _, r in sub.iterrows():
            tn = str(r["term"]).split(" (GO:")[0].replace("_", " ").title()
            if tn not in seen:
                seen.add(tn)
                short_tn = tn[:21] + ".." if len(tn) > 23 else tn
                chosen.append((f"P{p}: {short_tn}", float(r["mlog10q"])))
                break
    chosen = chosen[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 4.30), gridspec_kw={"width_ratios": [1.0, 1.0]})
    im = ax1.imshow(mat_ord, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax1.set_xticks(np.arange(len(x_labels)))
    ax1.set_xticklabels(x_labels, rotation=32, ha="right")
    ax1.set_yticks(np.arange(k_prog))
    ax1.set_yticklabels(y_labels)
    ax1.set_title("(a) BoneMarrow Activation", pad=6)
    ax1.set_xlabel("CD34+ Differentiation Cluster")

    cax = fig.add_axes([0.195, 0.095, 0.25, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=8.0, direction="in")
    cb.set_label("Relative Mean Usage", fontsize=8.3, fontweight="bold")

    ypos = np.arange(len(chosen))
    vals = [c[1] for c in chosen]
    ax2.hlines(ypos, 0.0, vals, color="#0072B2", linewidth=1.8)
    ax2.scatter(vals, ypos, color="#0072B2", edgecolor="#0F172A", s=34, zorder=4)
    ax2.axvline(-np.log10(0.05), color="#DC2626", ls="--", lw=0.9)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([c[0] for c in chosen])
    ax2.set_ylim(-0.6, len(chosen) - 0.4)
    ax2.set_xlim(0.0, max(vals) * 1.15)
    ax2.set_xlabel(r"$-\log_{10}(\mathrm{FDR}\ q)$")
    ax2.set_title("(b) Enriched Pathways", pad=6)
    ax2.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.195, right=0.985, top=0.91, bottom=0.335, wspace=0.78)
    out_pdf = here / "FigS6_bonemarrow_program_heatmap.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
