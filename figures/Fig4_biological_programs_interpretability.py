"""Main Fig 4: Pancreas E15.5 learned program lineage specificity and pathway enrichment."""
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
        "ytick.labelsize": 8.2,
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
    pz = np.load(res / "repr_pancreas.npz", allow_pickle=True)
    c_te = pz["Graph_KKT_MU_raw_c_te"]
    y_te = pz["y_te"]
    mk = pd.read_csv(res / "real_program_markers.csv")
    mk_p = mk[mk["dataset"] == "pancreas"].sort_values("program")
    ora = pd.read_csv(res / "real_ora_details.csv")
    ora_p = ora[ora["dataset"] == "pancreas"].copy()

    stage_order = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Fev+", "Beta", "Alpha", "Delta", "Epsilon"]
    stages = [s for s in stage_order if s in set(y_te.tolist())]
    k_prog = c_te.shape[1]
    mat = np.zeros((k_prog, len(stages)), dtype=np.float32)
    for j, st in enumerate(stages):
        mat[:, j] = c_te[y_te == st].mean(axis=0)
    mat_norm = mat / np.maximum(mat.max(axis=1, keepdims=True), 1e-8)

    # Order programs by peak developmental stage
    peak_st = np.argmax(mat_norm, axis=1)
    prog_order = np.argsort(peak_st, kind="stable")
    mat_ord = mat_norm[prog_order]

    y_labels = []
    for p in prog_order:
        genes = str(mk_p[mk_p["program"] == p]["top_genes"].iloc[0]).split(",")[:3]
        y_labels.append(f"P{p}: {','.join(genes)}")

    # Pick top representative non-redundant FDR term per program for Panel B
    ora_p["mlog10q"] = -np.log10(np.maximum(ora_p["q_value"].values, 1e-30))
    chosen = []
    seen_terms = set()
    for p in prog_order:
        sub = ora_p[ora_p["program"] == p].sort_values("q_value")
        for _, row in sub.iterrows():
            tn = str(row["term"]).split(" (GO:")[0].replace("PANCREAS_BETA_CELLS", "Pancreas Beta Cells").replace("EPITHELIAL_MESENCHYMAL_TRANSITION", "EMT Transition")
            if tn not in seen_terms:
                seen_terms.add(tn)
                short_tn = tn[:21] + ".." if len(tn) > 23 else tn
                chosen.append((f"P{p}: {short_tn}", float(row["mlog10q"])))
                break
    chosen = chosen[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 4.20), gridspec_kw={"width_ratios": [1.0, 1.0]})
    im = ax1.imshow(mat_ord, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax1.set_xticks(np.arange(len(stages)))
    ax1.set_xticklabels(stages, rotation=32, ha="right")
    ax1.set_yticks(np.arange(k_prog))
    ax1.set_yticklabels(y_labels)
    ax1.set_title("(a) Program Stage Usage", pad=6)
    ax1.set_xlabel("Pancreas E15.5 Stage")

    cax = fig.add_axes([0.19, 0.095, 0.25, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=8.0, direction="in")
    cb.set_label("Relative Mean Usage", fontsize=8.3, fontweight="bold")

    labels_b = [c[0] for c in chosen]
    vals_b = [c[1] for c in chosen]
    ypos = np.arange(len(chosen))
    ax2.hlines(ypos, 0.0, vals_b, color="#0072B2", linewidth=1.8)
    ax2.scatter(vals_b, ypos, color="#0072B2", edgecolor="#0F172A", s=34, zorder=4)
    ax2.axvline(-np.log10(0.05), color="#DC2626", linestyle="--", linewidth=0.9)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(labels_b)
    ax2.set_ylim(-0.6, len(chosen) - 0.4)
    ax2.set_xlim(0.0, max(vals_b) * 1.15)
    ax2.set_xlabel(r"$-\log_{10}(\mathrm{FDR}\ q)$")
    ax2.set_title("(b) Top Program Pathways", pad=6)
    ax2.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.175, right=0.985, top=0.91, bottom=0.335, wspace=0.78)
    out_pdf = here / "Fig4_biological_programs_interpretability.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
