"""Stage-wise generalization of the original encoder and tied foreground projection."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "results" / "jbhi"
NAME = "holdout_3regimes_5s.csv"
LABELS = {
    "sim_hier_tree": "Tree",
    "sim_cycle_exit": "Cycle",
    "sim_swiss_roll": "Swiss roll",
    "pancreas": "Pancreas",
    "gse132188": "GSE132188",
    "embryoid_body": "Embryoid",
}
METHODS = {
    "scManifold-NMF": ("Original", "#475569", "s"),
    "Projective": ("Tied dictionary", "#1D4ED8", "o"),
    "scPNMF": ("scPNMF", "#D97706", "^"),
    "PCA": ("PCA", "#0F766E", "D"),
}


def main():
    base = pd.read_csv(ROOT / NAME)
    tied = pd.read_csv(ROOT / "projective" / NAME)
    df = pd.concat(
        [base[base.model.isin(METHODS)], tied[tied.model == "Projective"]],
        ignore_index=True,
    )
    stats = df.groupby(["dataset", "regime", "model"], sort=False).gap_train_demap.agg(
        ["mean", "std"]
    )
    stats.to_csv(ROOT / "gap_comparison.csv", float_format="%.6f")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.75,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(15 / 2.54, 9.6 / 2.54), sharex=True)
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.15, top=0.83, wspace=0.67)
    for panel, ax in enumerate(axes):
        subset = df[df.dataset.str.startswith("sim_") == (panel == 0)]
        pairs = subset[["dataset", "regime"]].drop_duplicates()
        labels = []
        ax.axvline(0, ls="--", color="#64748B", lw=0.7)
        for i, (ds, regimen) in enumerate(pairs.itertuples(index=False, name=None)):
            label = regimen.split("_")[-1].replace("Day12_15", "Day 12–15")
            if ds == "embryoid_body":
                label = "Day 12–15"
            labels.append(f"{LABELS[ds]}   {label}")
            for j, (method, (_, color, mark)) in enumerate(METHODS.items()):
                row = stats.loc[(ds, regimen, method)]
                ax.errorbar(
                    row["mean"],
                    i + (j - 1.5) * 0.18,
                    xerr=row["std"],
                    fmt=mark,
                    color=color,
                    markersize=4,
                    markeredgecolor="white",
                    markeredgewidth=0.35,
                    capsize=1.4,
                    linewidth=0.75,
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        ax.tick_params(direction="in", labelsize=7.5)
        ax.grid(axis="y", color="#CBD5E1", lw=0.5, ls=":")
        ax.set_title(
            ["(a) Synthetic gaps", "(b) Real gaps"][panel],
            loc="left",
            fontsize=9,
            fontweight="bold",
        )
    handles = [
        Line2D([], [], color=c, marker=m, lw=0, markersize=5, label=l)
        for l, c, m in METHODS.values()
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False, handletextpad=0.25
    )
    fig.text(
        0.57, 0.04, "Gap-to-training DEMaP  (mean ± SD across five seeds)", ha="center"
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS6_stage_transfer.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
