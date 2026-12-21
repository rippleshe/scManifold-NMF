"""Main Fig 1: Vector architecture schematic of Occam-Dirichlet purified Graph-KKT-MU."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
    })


def _box(ax, x: float, y: float, w: float, h: float, title: str, formula: str, fc: str, ec: str) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + 0.5 * w, y + 0.66 * h, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A", zorder=3)
    ax.text(x + 0.5 * w, y + 0.28 * h, formula, ha="center", va="center", fontsize=8.6, color="#1E293B", zorder=3)


def _arrow(ax, p1: tuple[float, float], p2: tuple[float, float], color: str = "#334155", rad: float = 0.0, ls: str = "-") -> None:
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3",
        linewidth=1.15, linestyle=ls, color=color, zorder=4,
    )
    ax.add_patch(arr)


def main() -> None:
    _apply_style()
    here = Path(__file__).resolve().parent
    fig, ax = plt.subplots(figsize=(7.008, 3.35))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()

    # Stage headers
    headers = [
        (0.145, "1. Train-Only Precomputation", "#F1F5F9", "#64748B"),
        (0.500, "2. Alternating Monotonic MM Training", "#EFF6FF", "#0072B2"),
        (0.855, "3. Graph-Free OOS Inference", "#ECFDF5", "#009E73"),
    ]
    for cx, txt, fc, ec in headers:
        ax.text(
            cx, 0.94, txt, ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#0F172A", bbox=dict(boxstyle="round,pad=0.3", facecolor=fc, edgecolor=ec, linewidth=0.9),
        )

    # Column 1: Train Precomputation
    _box(ax, 0.02, 0.65, 0.25, 0.19, "Train Expression Input", r"$X \in \mathbb{R}_{\geq 0}^{N \times G}$ (HVG, log1p)", "#F8FAFC", "#64748B")
    _box(ax, 0.02, 0.37, 0.25, 0.19, "Normalized Manifold Graph", r"$L_{\mathrm{sym}} = I_N - \tilde{S}$ (15-NN PCA)", "#F8FAFC", "#64748B")
    _box(ax, 0.02, 0.09, 0.25, 0.19, "Static Gene Grams (1x)", r"$Q = \frac{1}{N}X^\top X,\; Q_S = \frac{1}{N}X^\top \tilde{S} X$", "#F1F5F9", "#475569")

    # Column 2: Alternating MM
    _box(ax, 0.33, 0.65, 0.34, 0.19, "Monotonic W-Encoder Update", r"$W \leftarrow W \odot \frac{Q H^\top + \gamma_C Q_S W}{Q W (H H^\top + \gamma_C I_K)}$", "#EFF6FF", "#0072B2")
    _box(ax, 0.33, 0.37, 0.34, 0.19, "Parameter-Free 2-Step KKT Gate", r"$C_0 = X W,\; C \leftarrow C \odot \frac{X H^\top}{C(H H^\top)}$", "#DBEAFE", "#0072B2")
    _box(ax, 0.33, 0.09, 0.34, 0.19, "Orthogonal Program Dictionary H", r"$H \leftarrow H \odot \frac{\frac{1}{N} C^\top X + \beta H}{\frac{1}{N}(C^\top C)H + \beta(HH^\top)H}$", "#EFF6FF", "#0072B2")

    # Column 3: Graph-Free OOS
    _box(ax, 0.73, 0.65, 0.25, 0.19, "Unseen Test Cells (Zero Graph)", r"$X_{\mathrm{te}} \in \mathbb{R}_{\geq 0}^{M \times G}$ (no kNN/NNLS)", "#F0FDF4", "#009E73")
    _box(ax, 0.73, 0.37, 0.25, 0.19, "Single-Pass CSR Projection", r"$C_{\mathrm{te}} = \mathrm{KKT}_2(X_{\mathrm{te}} W, H)$", "#DCFCE7", "#009E73")
    _box(ax, 0.73, 0.09, 0.25, 0.19, "Normalized Dual Outputs", r"$\mathcal{N}_{L_1}(C_{\mathrm{te}}, H)$ (0.78 s / 1M CSR)", "#ECFDF5", "#047857")

    # Connections
    _arrow(ax, (0.145, 0.64), (0.145, 0.57))
    _arrow(ax, (0.145, 0.36), (0.145, 0.29))
    _arrow(ax, (0.275, 0.185), (0.325, 0.71), color="#0072B2", rad=0.14)
    _arrow(ax, (0.50, 0.64), (0.50, 0.57), color="#0072B2")
    _arrow(ax, (0.50, 0.36), (0.50, 0.29), color="#0072B2")
    _arrow(ax, (0.675, 0.185), (0.675, 0.74), color="#0072B2", rad=-0.22, ls="--")
    _arrow(ax, (0.675, 0.745), (0.725, 0.465), color="#047857", rad=-0.12, ls=":")
    _arrow(ax, (0.675, 0.185), (0.725, 0.45), color="#047857", rad=0.12, ls=":")
    _arrow(ax, (0.855, 0.64), (0.855, 0.57), color="#047857")
    _arrow(ax, (0.855, 0.36), (0.855, 0.29), color="#047857")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    out_pdf = here / "Fig1_method_architecture.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
