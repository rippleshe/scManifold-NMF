"""Supp Fig S1: Exact MM objective descent and KKT complementary slackness decay across six datasets."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

DS_META = [
    ("sim_bifurcation", "Sim-Bifurcation", "#0072B2", "o", "-"),
    ("sim_realspan_hk", "Sim-RealSpan-HK", "#009E73", "s", "--"),
    ("paul15", "Paul15", "#E69F00", "^", "-."),
    ("pancreas", "Pancreas E15.5", "#D55E00", "D", "-"),
    ("bonemarrow", "BoneMarrow CD34+", "#CC79A7", "v", "--"),
    ("baron2016", "Baron2016 Donor", "#334155", "P", ":"),
]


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
    df = pd.read_csv(here.parent / "results_v4" / "convergence_audit.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.008, 2.85))
    for ds, label, col, mk, ls in DS_META:
        sub = df[df["dataset"] == ds].sort_values("round")
        val_rel = sub["val_mse"].values / max(float(sub["val_mse"].iloc[0]), 1e-8)
        ax1.plot(sub["round"], val_rel, color=col, marker=mk, markevery=6, ms=4.2, ls=ls, linewidth=1.35, label=label)
        ax2.plot(sub["round"], sub["comp_slack_w"], color=col, marker=mk, markevery=6, ms=4.2, ls=ls, linewidth=1.35)
        ax3.plot(sub["round"], sub["comp_slack_h"], color=col, marker=mk, markevery=6, ms=4.2, ls=ls, linewidth=1.35)

    for ax in (ax1, ax2, ax3):
        ax.axvline(182, color="#64748B", ls=":", lw=0.9, zorder=1)
        ax.set_xlabel("Training Step")
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    ax1.set_title("(a) Validation MSE (Normalized)", pad=6)
    ax1.set_ylabel(r"$\mathrm{MSE}_{\mathrm{val}} / \mathrm{MSE}_1$")

    ax2.set_title("(b) W-Encoder KKT Residual", pad=6)
    ax2.set_ylabel(r"$\|W \odot \nabla_W \mathcal{L}\|_F / (\|W\|_F \|\nabla_W \mathcal{L}\|_F)$")
    ax2.set_yscale("log")

    ax3.set_title("(c) H-Dictionary KKT Residual", pad=6)
    ax3.set_ylabel(r"$\|H \odot \nabla_H \mathcal{L}\|_F / (\|H\|_F \|\nabla_H \mathcal{L}\|_F)$")
    ax3.set_yscale("log")
    ax3.text(186, float(df["comp_slack_h"].max()) * 0.85, r"$H$ freeze", fontsize=7.6, color="#475569")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), columnspacing=1.1)
    fig.subplots_adjust(left=0.095, right=0.968, top=0.88, bottom=0.29, wspace=0.45)
    out_pdf = here / "FigS1_kkt_convergence_audit.pdf"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_pdf.with_suffix(".png"), format="png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
