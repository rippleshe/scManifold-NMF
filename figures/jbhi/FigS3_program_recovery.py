"""Foreground directions, activity-weighted profiles and the shared mean."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "study"
METHODS = {
    "Tied foreground": ("Tied direction", "#475569"),
    "Same codes, means": ("Same codes, means", "#D97706"),
    "Repeated mean": ("Repeated mean", "#94A3B8"),
    "scManifold-NMF": ("SCM", "#1D4ED8"),
    "Oracle training": ("Oracle activities", "#0F766E"),
}


def main():
    df = pd.read_csv(RES / "program_diagnostics.csv")
    avg = df.drop(columns="seed").groupby("model").mean(numeric_only=True)
    avg.to_csv(RES / "program_summary.csv", float_format="%.6f")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15 / 2.54, 9 / 2.54), sharey=True)
    fig.subplots_adjust(
        left=0.235, right=0.98, bottom=0.125, top=0.92, wspace=0.17, hspace=0.43
    )
    specs = {
        "offdiag_cos": "(a) Between-program cosine",
        "cos_mean": "(b) Full-profile match",
        "contrast_cos": "(c) Centered match",
        "marker_ap": "(d) Specific marker AP",
    }
    labels, colors = zip(*METHODS.values())
    for ax, (metric, title) in zip(axes.flat, specs.items()):
        sub = (
            df.groupby(["model", "dataset"])[metric].mean().unstack().loc[list(METHODS)]
        )
        for i, (method, values) in enumerate(sub.iterrows()):
            m = avg.loc[method, metric]
            ax.barh(
                i, m, color=colors[i], height=0.55, edgecolor="#0F172A", linewidth=0.45
            )
            ax.scatter(
                values,
                np.full(len(values), i),
                s=7,
                c="white",
                edgecolor="#0F172A",
                lw=0.4,
                zorder=2,
            )
            ax.text(
                max(m, values.max()) + 0.035,
                i,
                f"{m:.3f}",
                fontsize=7.0,
                ha="left",
                va="center",
            )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(0, 1.30)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        ax.tick_params(direction="in", labelsize=7.5)
        ax.grid(axis="x", ls=":", lw=0.45, color="#CBD5E1")
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
    fig.text(
        0.605,
        0.027,
        "Bars: all 60 runs     Circles: means for the four topologies",
        ha="center",
        fontsize=7.5,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"FigS3_program_recovery.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
