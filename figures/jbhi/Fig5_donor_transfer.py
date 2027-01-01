"""Donor transfer across regimes. Each thin segment pairs the same test donor."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results" / "study"
SCM = "scManifold-NMF"
CAV = "scCavNMF"
INK, BLUE, RED = "#0F172A", "#1D4ED8", "#B91C1C"
MODELS = [SCM, CAV, "scPNMF", "GNMF", "cNMF", "NMF-CD", "LDVAE", "PCA"]


def main():
    df = pd.read_csv(next(RES.glob("audit_kang8donor*csv")))
    df["heldout_donor"] = df.heldout_donor.astype(str)
    paired = df[df.model.isin([SCM, CAV])].pivot(
        index=["regime", "heldout_donor"],
        columns="model",
        values=["rare_f1", "rare_recall", "hvg_demap", "celltype_macro_f1"],
    )
    delta = paired.xs(SCM, level=1, axis=1) - paired.xs(CAV, level=1, axis=1)
    delta.to_csv(RES / "donor_deltas.csv", float_format="%.6f")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "axes.edgecolor": INK,
            "text.color": INK,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(15 / 2.54, 11.8 / 2.54))
    fig.subplots_adjust(
        top=0.88, bottom=0.105, left=0.14, right=0.98, hspace=0.39, wspace=0.29
    )
    for i, reg in enumerate(sorted(df.regime.unique(), key=lambda x: "Stim" in x)):
        a, b = axs[i]
        v = df[df.regime == reg]
        title = ["Control cells", "Control and stimulated cells"][i]
        for j, method in enumerate(MODELS):
            scores = v[v.model == method].rare_f1
            col = BLUE if method == SCM else RED if method == CAV else "#64748B"
            a.hlines(j, 0, scores.mean(), lw=1.25, color=col)
            a.scatter(
                scores,
                j + np.linspace(-0.16, 0.16, len(scores)),
                s=9,
                c=col,
                alpha=0.52,
                lw=0,
            )
            a.scatter(
                scores.mean(),
                j,
                s=23,
                c=col,
                edgecolors="white",
                linewidth=0.4,
                zorder=4,
            )
            a.text(
                1.005,
                j,
                f"{scores.mean():.3f}",
                ha="left",
                va="center",
                fontsize=7.4,
                color=col,
            )
        a.set_yticks(range(len(MODELS)), ["SCM"] + MODELS[1:])
        a.set_ylim(7.5, -0.5)
        a.set_xlim(0, 1.20)
        a.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        a.set_xlabel("Rare-type macro F1")
        a.set_title(
            f"({chr(97 + 2 * i)})  {title}", loc="left", fontsize=8.5, fontweight="bold"
        )
        axdat = delta.loc[reg]
        idx = np.arange(len(axdat))
        for j, metric in enumerate(["rare_f1", "hvg_demap"]):
            vals = axdat[metric]
            b.scatter(
                vals,
                idx + (j - 0.5) * 0.28,
                c=[BLUE, "#C2410C"][j],
                marker=["o", "D"][j],
                s=17,
                linewidths=0.35,
                edgecolors="white",
                zorder=3,
            )
        b.axvline(0, ls="--", lw=0.7, color="#64748B")
        b.set_yticks(idx, axdat.index)
        b.set_ylim(len(idx) - 0.5, -0.5)
        b.set_xlim(
            min(-0.075, delta.rare_f1.min() - 0.04),
            max(0.1, delta.rare_f1.max() + 0.04),
        )
        b.set_xlabel("SCM minus scCavNMF")
        b.set_title(
            f"({chr(98 + 2 * i)})  Paired donor differences",
            loc="left",
            fontsize=8.5,
            fontweight="bold",
        )
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.grid(axis="y", ls=":", lw=0.5, color="#CBD5E1")
            ax.tick_params(direction="in", labelsize=7.4)
    handles = [
        Line2D([], [], color=c, marker=m, ls="", markersize=5, label=l)
        for l, c, m in (
            ("SCM rare F1", BLUE, "o"),
            ("scCavNMF rare F1", RED, "o"),
            ("Other controls", "#64748B", "o"),
            ("DEMaP difference", "#C2410C", "D"),
        )
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="upper center",
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.25,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig5_donor_transfer.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
