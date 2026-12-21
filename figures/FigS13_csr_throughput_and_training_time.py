"""Supp Fig S13: Training wall time across eight benchmarks and 1-CPU CSR inference throughput (50k -> 1M)."""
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
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.85,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    res = here.parent / "results"
    traj_seed = pd.read_csv(res / "real_trajectories_by_seed.csv")
    tm = pd.read_csv(res / "timing_csr_50k_to_1m.csv")

    atlas_map = [
        ("Paul15", traj_seed[traj_seed["dataset"] == "paul15"]),
        ("Pancreas", traj_seed[traj_seed["dataset"] == "pancreas"]),
        ("BoneM.", traj_seed[traj_seed["dataset"] == "bonemarrow"]),
        ("Baron", pd.read_csv(res / "real_baron_by_seed.csv")),
        ("HCA", pd.read_csv(res / "real_hca_by_seed.csv")),
        ("Kang", pd.read_csv(res / "real_kang_by_seed.csv")),
        ("PBMC", pd.read_csv(res / "real_pbmc68k_by_seed.csv")),
        ("Norman", pd.read_csv(res / "real_norman_unseen_by_seed.csv")),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.008, 3.35), gridspec_kw={"width_ratios": [1.42, 1.0]})

    x = np.arange(len(atlas_map))
    for m, col, mk, ls in [
        ("Graph-KKT-MU", "#0072B2", "o", "-"),
        ("cNMF", "#E69F00", "s", "--"),
        ("LinearSCVI", "#CC79A7", "D", "-."),
        ("NMF-CD", "#56B4E9", "P", ":"),
    ]:
        ys = np.array([float(df[df["model"] == m]["train_s"].mean()) for _, df in atlas_map])
        sd = np.array([float(df[df["model"] == m]["train_s"].std() if len(df[df["model"] == m]) > 1 else 0.0) for _, df in atlas_map])
        lo = np.maximum(ys - sd, 1.0)
        hi = ys + sd
        ax1.fill_between(x, lo, hi, color=col, alpha=0.14, linewidth=0.0)
        ax1.plot(x, ys, color=col, marker=mk, ms=4.8, lw=1.7 if m == "Graph-KKT-MU" else 1.25, ls=ls, label="Ours" if m == "Graph-KKT-MU" else m)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[0] for a in atlas_map], rotation=32, ha="right")
    ax1.set_yscale("log")
    ax1.set_ylim(3.0, 900.0)
    ax1.set_ylabel("Training Time (s, log scale)")
    ax1.set_title("(a) Training Speed Across Real Atlases", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, columnspacing=0.8)
    ax1.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    scales = [50000, 1000000]
    models_t = [
        ("Graph-KKT-MU (CSR 1-CPU)", "Ours", "#0072B2", "o", "-"),
        ("NMF-CD (CSR 1-CPU)", "NMF-CD", "#56B4E9", "P", ":"),
        ("NNDSVD-Ortho (CSR 300-NNLS)", "300-NNLS", "#334155", "s", "--"),
    ]
    xb = np.arange(len(scales))
    for mfull, mshort, col, mk, ls in models_t:
        vals = [float(tm[(tm["n_cells"] == sc) & (tm["model"] == mfull)]["median_s"].iloc[0]) for sc in scales]
        ax2.plot(xb, vals, color=col, marker=mk, ms=6.0, lw=1.7 if "Ours" in mshort else 1.35, ls=ls, label=mshort)
        for xi, v in zip(xb, vals):
            ax2.annotate(f"{v:.2f}s" if v < 10 else f"{v:.1f}s", (xi, v), xytext=(0, -13 if "Ours" in mshort else 7), textcoords="offset points", ha="center", fontsize=8.1, color=col, fontweight="bold" if "Ours" in mshort else "normal")

    ax2.set_xticks(xb)
    ax2.set_xlim(-0.35, 1.35)
    ax2.set_xticklabels(["50k Test Cells", "1M Streaming"])
    ax2.set_yscale("log")
    ax2.set_ylim(0.015, 180.0)
    ax2.set_ylabel("1-CPU Latency (s, log scale)")
    ax2.set_title("(b) Sparse CSR Streaming Latency", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=3, columnspacing=0.8)
    ax2.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.89, bottom=0.33, wspace=0.33)
    out_pdf = here / "FigS13_csr_throughput_and_training_time.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
