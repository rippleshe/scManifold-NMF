"""Supp Fig S2: Validation-only hyperparameter stability surface across lambda_man and ortho_beta."""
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
        "legend.fontsize": 8.3,
    })


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    res = here.parent / "results_v4"
    df = pd.read_csv(res / "tune_v4_grid.csv")
    sel = pd.read_csv(res / "tune_v4_selected.csv").iloc[0]
    sel_lam = float(sel["lambda_man"])
    sel_beta = float(sel["ortho_beta"])

    agg = df.groupby(["lambda_man", "ortho_beta"], as_index=False)[
        ["geodesic_r", "offdiag_cos", "rel_mse_loss", "hk_contam"]
    ].mean()

    betas = [(0.12, "#94A3B8", "--"), (0.25, "#0072B2", "-"), (0.40, "#009E73", "-.")]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 2.80))

    for bv, col, ls in betas:
        sub = agg[np.isclose(agg["ortho_beta"], bv)].sort_values("lambda_man")
        lbl = rf"$\beta={bv:.2f}$" + (" (selected)" if np.isclose(bv, sel_beta) else "")
        ax1.plot(sub["lambda_man"], sub["geodesic_r"], marker="o", ms=4.5, lw=1.5, ls=ls, color=col, label=lbl)
        ax2.plot(sub["lambda_man"], sub["offdiag_cos"], marker="s", ms=4.5, lw=1.5, ls=ls, color=col)
        ax3.plot(sub["lambda_man"], sub["rel_mse_loss"] * 100.0, marker="^", ms=4.5, lw=1.5, ls=ls, color=col)

    for ax in (ax1, ax2, ax3):
        ax.axvline(sel_lam, color="#DC2626", linestyle=":", linewidth=1.0)
        ax.set_xlabel(r"Manifold Weight $\lambda_{\mathrm{man}}$")
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    ax1.set_title("(a) Mean Val Geodesic r", pad=6)
    ax1.set_ylabel(r"Geodesic $r\uparrow$")
    ax2.set_title("(b) Program Crosstalk", pad=6)
    ax2.set_ylabel(r"$\mathrm{OffCos}\downarrow$")
    ax3.set_title("(c) Reconstruction Trade-off", pad=6)
    ax3.set_ylabel(r"Rel. Val MSE Loss (%)$\downarrow$")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.27, wspace=0.38)
    out_pdf = here / "FigS2_hyperparam_landscape.pdf"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_pdf.with_suffix(".png"), format="png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
