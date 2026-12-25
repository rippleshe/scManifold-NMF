"""Fig1: Pure-Dataflow Editable Vector Architecture Flowchart of scManifold-NMF.

Generates a cleanly layered, Illustrator/Inkscape-editable SVG
(`Fig1_method_overview.svg`) following top-journal flat vector conventions
(3:2 canvas, 178 mm double-column width; zero scatter plots, zero ablation bars,
pure computational dataflow across training and out-of-sample inference), and
exports matching vector PDF + 642 DPI PNG via headless Chrome/Edge.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
W_VB, H_VB = 1500, 1000  # 3:2 canvas -> 178 mm x 118.67 mm

# Restrained academic pastel palette (flat journal editorial style)
C_INK = "#1E242B"
C_SUB = "#374151"
C_EDGE_NOISY = "#9AA5B1"
C_EDGE_CLEAN = "#3E4C59"

C_BLUE_BG = "#EEF4FA"
C_BLUE_BD = "#84A3C4"
C_BLUE_DARK = "#2B5B84"
C_BLUE_CELL = "#B9D5EC"

C_ROSE_CELL = "#F4C2C7"
C_ROSE_NODE = "#E899A2"

C_AMBER_BG = "#FDF5EB"
C_AMBER_BD = "#D4A373"
C_AMBER_CELL = "#F7CB96"
C_AMBER_DARK = "#C87121"

C_MINT_BG = "#EEF7F2"
C_MINT_BD = "#7EB49C"
C_TEAL_CELL = "#A6D9CE"
C_TEAL_DARK = "#1F7A6E"

C_YELLOW_CELL = "#F9E7B4"
C_PANEL_SUB = "#F8FAFC"

FONT_SERIF = "'Times New Roman', 'STIX Two Text', 'TeX Gyre Termes', Georgia, serif"


def _t(
    x: float,
    y: float,
    content: str,
    size: float = 17.5,
    weight: str = "400",
    style: str = "normal",
    anchor: str = "middle",
    fill: str = C_INK,
    extra: str = "",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'font-style="{style}" text-anchor="{anchor}" fill="{fill}" {extra}>{content}</text>'
    )


def _i(s: str) -> str:
    return f'<tspan font-style="italic">{s}</tspan>'


def _bi(s: str) -> str:
    return f'<tspan font-style="italic" font-weight="700">{s}</tspan>'


def _b(s: str) -> str:
    return f'<tspan font-weight="700">{s}</tspan>'


def _sub(s: str, dy: float = 3.8, size_pct: str = "70%", italic: bool = False) -> str:
    st = ' font-style="italic"' if italic else ' font-style="normal"'
    return f'<tspan dy="{dy:.1f}" font-size="{size_pct}"{st}>{s}</tspan><tspan dy="{-dy:.1f}">&#8203;</tspan>'


def _sup(s: str, dy: float = -5.8, size_pct: str = "68%", italic: bool = False) -> str:
    st = ' font-style="italic"' if italic else ' font-style="normal"'
    return f'<tspan dy="{dy:.1f}" font-size="{size_pct}"{st}>{s}</tspan><tspan dy="{-dy:.1f}">&#8203;</tspan>'


def _rect(
    x: float,
    y: float,
    w: float,
    h: float,
    rx: float = 12,
    fill: str = "#FFFFFF",
    stroke: str = C_INK,
    sw: float = 1.5,
    dash: str = "",
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" ry="{rx:.1f}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw:.2f}"{d}/>'
    )


def _arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = C_INK,
    sw: float = 1.65,
    marker: str = "arrow-dark",
    dash: str = "",
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{sw:.2f}"{d} marker-end="url(#{marker})"/>'
    )


def _badge(x: float, y: float, w: float, h: float, label: str) -> str:
    return "\n".join([
        _rect(x, y, w, h, rx=10, fill="#FFFFFF", stroke=C_INK, sw=1.7),
        _t(x + w / 2, y + h * 0.67, escape(label), size=20.0, weight="700"),
    ])


def _tilde_over(cx: float, y_top: float, w: float = 11.0, sw: float = 1.35, color: str = C_INK) -> str:
    x0 = cx - w / 2
    x1 = cx + w / 2
    return (
        f'<path d="M {x0:.1f},{y_top + 1.5:.1f} '
        f'Q {x0 + w * 0.25:.1f},{y_top - 2.2:.1f} {cx:.1f},{y_top + 0.5:.1f} '
        f'T {x1:.1f},{y_top - 0.5:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"/>'
    )


def _bar_over(cx: float, y_top: float, w: float = 9.0, sw: float = 1.25, color: str = C_INK) -> str:
    return (
        f'<line x1="{cx - w / 2:.1f}" y1="{y_top:.1f}" x2="{cx + w / 2:.1f}" y2="{y_top:.1f}" '
        f'stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"/>'
    )


def _draw_matrix_grid(
    x0: float,
    y0: float,
    cell: float,
    rows: int,
    cols: int,
    colors: dict[tuple[int, int], str],
    group_id: str,
) -> str:
    parts = [f'<g id="{group_id}">']
    w, h = cols * cell, rows * cell
    parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.2"/>')
    for r in range(rows):
        for c in range(cols):
            fc = colors.get((r, c), "#FFFFFF")
            if fc != "#FFFFFF":
                parts.append(
                    f'<rect x="{x0 + c * cell:.1f}" y="{y0 + r * cell:.1f}" '
                    f'width="{cell:.1f}" height="{cell:.1f}" fill="{fc}"/>'
                )
    for r in range(1, rows):
        yy = y0 + r * cell
        parts.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + w:.1f}" y2="{yy:.1f}" stroke="#7B8794" stroke-width="0.65"/>')
    for c in range(1, cols):
        xx = x0 + c * cell
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0 + h:.1f}" stroke="#7B8794" stroke-width="0.65"/>')
    parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{C_INK}" stroke-width="1.3"/>')
    parts.append("</g>")
    return "\n".join(parts)


def _x_colors_7x7(include_basal: bool = True, include_fg: bool = True) -> dict[tuple[int, int], str]:
    d: dict[tuple[int, int], str] = {}
    if include_basal:
        for r in range(7):
            d[(r, 2)] = C_AMBER_CELL if r % 2 == 0 else "#FCE2C1"
            d[(r, 5)] = C_AMBER_CELL if r % 2 == 1 else "#FCE2C1"
    if include_fg:
        fg = [
            (0, 0, C_BLUE_CELL), (0, 1, C_BLUE_CELL), (1, 0, C_BLUE_CELL), (2, 1, "#D7E8F6"),
            (1, 3, C_ROSE_CELL), (2, 3, C_ROSE_CELL), (3, 4, C_ROSE_CELL), (2, 4, "#F9DCE0"),
            (4, 0, C_TEAL_CELL), (5, 0, C_TEAL_CELL), (5, 1, "#CDEAE4"),
            (4, 6, C_BLUE_CELL), (5, 4, C_TEAL_CELL), (6, 3, C_ROSE_CELL), (6, 6, C_TEAL_CELL),
        ]
        for r, c, col in fg:
            d[(r, c)] = col
    return d


def _x_colors_5x5(include_basal: bool = True, include_fg: bool = True) -> dict[tuple[int, int], str]:
    d: dict[tuple[int, int], str] = {}
    if include_basal:
        for r in range(5):
            d[(r, 1)] = C_AMBER_CELL if r % 2 == 0 else "#FCE2C1"
            d[(r, 4)] = C_AMBER_CELL if r % 2 == 1 else "#FCE2C1"
    if include_fg:
        fg = [
            (0, 0, C_BLUE_CELL), (1, 0, C_BLUE_CELL),
            (1, 2, C_ROSE_CELL), (2, 2, C_ROSE_CELL), (2, 3, "#F9DCE0"),
            (3, 0, C_TEAL_CELL), (4, 0, C_TEAL_CELL), (3, 3, C_TEAL_CELL), (4, 2, C_BLUE_CELL),
        ]
        for r, c, col in fg:
            d[(r, c)] = col
    return d


def build_panel_a() -> str:
    parts = ['<g id="panel-a-architecture">']
    # Outer dashed frame + title badge
    parts.append(_rect(20, 26, 1460, 326, rx=20, fill="#FFFFFF", stroke=C_INK, sw=1.8, dash="10 6"))
    parts.append(_badge(48, 8, 338, 36, "(a) scManifold-NMF Architecture"))

    # =========================================================================
    # Upper Lane: Training Pipeline (y = 54 .. 236)
    # =========================================================================
    parts.append('<g id="training-lane">')
    parts.append(_rect(38, 54, 1424, 184, rx=14, fill="#FAFBFD", stroke="#CBD5E1", sw=1.25))
    parts.append(_t(54, 74, "Training", size=15.5, weight="700", anchor="start", fill=C_BLUE_DARK))

    # 1. Single Training Input Matrix X (N x G)
    mx0, my0, mc = 70, 98, 14.4  # 7*14.4 = 100.8 px
    parts.append(_t(mx0 + 50.4, my0 - 7, "genes", size=14.2, fill=C_SUB))
    parts.append(
        f'<text x="{mx0 - 11:.1f}" y="{my0 + 50.4:.1f}" font-size="14.2" fill="{C_SUB}" '
        f'text-anchor="middle" transform="rotate(-90 {mx0 - 11:.1f} {my0 + 50.4:.1f})">cells</text>'
    )
    parts.append(_draw_matrix_grid(mx0, my0, mc, 7, 7, _x_colors_7x7(True, True), "train-input-X"))
    parts.append(_t(mx0 + 50.4, my0 + 120, f"Training {_bi('X')} ({_i('N')} &#215; {_i('G')})", size=15.8))

    # Split curved arrows from Training X to Graph (upper) & Encoder (lower)
    parts.append(
        f'<path d="M 176,148 C 206,148 204,100 238,100" fill="none" stroke="{C_INK}" '
        f'stroke-width="1.7" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(
        f'<path d="M 176,148 C 206,148 204,188 238,188" fill="none" stroke="{C_INK}" '
        f'stroke-width="1.7" marker-end="url(#arrow-dark)"/>'
    )

    # 2a. Upper Branch: Zero-PCA 2-Pass Graph
    gx, gy, gw, gh = 246, 66, 224, 68
    parts.append('<g id="overview-graph-box">')
    parts.append(_rect(gx, gy, gw, gh, rx=11, fill=C_BLUE_BG, stroke=C_BLUE_BD, sw=1.55))
    parts.append(_t(gx + gw / 2, gy + 26, "Zero-PCA 2-Pass Graph", size=16.8, weight="700"))
    parts.append(_t(gx + gw / 2, gy + 51, f"Outputs: {_bi('S')},  {_bi('X')},  {_i('r')}{_sub('g', 3.0, '70%', True)}", size=16, fill=C_SUB))
    parts.append(_tilde_over(gx + gw / 2 + 35.8, gy + 36.0, w=10.5, sw=1.3))
    parts.append("</g>")

    # 2b. Lower Branch: Inductive Prox-KKT Encoder
    ex, ey, ew, eh = 246, 154, 224, 68
    parts.append('<g id="overview-encoder-box">')
    parts.append(_rect(ex, ey, ew, eh, rx=11, fill=C_BLUE_BG, stroke=C_BLUE_DARK, sw=1.65))
    parts.append(_t(ex + ew / 2, ey + 27, "Prox-KKT Encoder", size=16.8, weight="700"))
    parts.append(_t(ex + ew / 2, ey + 51, f"{_bi('X')} &#8594; {_bi('W')} &#8594; {_i('T')}-step &#8594; {_bi('C')}", size=16, fill=C_SUB))
    parts.append("</g>")

    # 3. Additive Foreground + Basal Factorization Zone (x=526..1076)
    fx, fy, fw, fh = 526, 66, 550, 160
    parts.append('<g id="overview-factorization-zone">')
    parts.append(_rect(fx, fy, fw, fh, rx=12, fill="#FFFFFF", stroke="#94A3B8", sw=1.35))
    parts.append(_t(fx + fw / 2, fy + 22, "Additive Factorization &amp; Alternating Fit", size=16.4, weight="700", fill=C_SUB))

    # Supervision dashed arrow from Graph box into Factorization Zone
    parts.append(_arrow(470, 100, 520, 100, color=C_BLUE_DARK, sw=1.5, marker="arrow-blue", dash="5 3"))
    parts.append(_t(496, 92, f"{_bi('S')}, {_bi('X')}, {_i('r')}", size=13.5, fill=C_BLUE_DARK))
    parts.append(_tilde_over(497.5, 79.5, w=8.8, sw=1.1, color=C_BLUE_DARK))

    # Solid main dataflow arrow from Encoder box into C matrix
    parts.append(_arrow(470, 188, 548, 188, sw=1.7))

    # Visual matrices inside Factorization Zone: C (N x K) x H (K x G) + 1_N b^T (zero overlap with title!)
    cx0, cy0, cw, ch = 556, 114, 44, 84
    parts.append(_t(cx0 + cw / 2, cy0 - 7, f"{_bi('C')} ({_i('N')}&#215;{_i('K')})", size=14.4))
    parts.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="{C_BLUE_CELL}" stroke="{C_INK}" stroke-width="1.25"/>')
    for i in range(1, 4):
        xx = cx0 + i * (cw / 4)
        parts.append(f'<line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy0 + ch}" stroke="#5A7694" stroke-width="0.8"/>')
    parts.append(_t(cx0 + cw / 2, cy0 + ch + 16, "Cell Loadings", size=13.8, fill=C_SUB))

    parts.append(_t(620, 162, "&#215;", size=21))

    # Wide H (K x G)
    hx0, hy0, hw, hh = 640, 134, 108, 44
    parts.append(_t(hx0 + hw / 2, hy0 - 9, f"{_bi('H')} ({_i('K')}&#215;{_i('G')})", size=14.4))
    for r, fc in enumerate([C_BLUE_CELL, C_ROSE_CELL, C_TEAL_CELL, C_YELLOW_CELL]):
        parts.append(f'<rect x="{hx0}" y="{hy0 + r * 11:.1f}" width="{hw}" height="11" fill="{fc}"/>')
    for r in range(1, 4):
        parts.append(f'<line x1="{hx0}" y1="{hy0 + r * 11:.1f}" x2="{hx0 + hw}" y2="{hy0 + r * 11:.1f}" stroke="#5B6770" stroke-width="0.8"/>')
    parts.append(f'<rect x="{hx0}" y="{hy0}" width="{hw}" height="{hh}" fill="none" stroke="{C_INK}" stroke-width="1.25"/>')
    parts.append(_t(hx0 + hw / 2, cy0 + ch + 16, "Gene Programs", size=13.8, fill=C_SUB))

    parts.append(_t(768, 162, "+", size=21))

    # Tall amber 1_N b^T
    bx0, by0, bw, bh = 788, 114, 44, 84
    parts.append(_t(bx0 + bw / 2, by0 - 7, f"{_b('1')}{_sub('N', 2.8, '68%', True)}{_bi('b')}{_sup('&#8868;', -5.0, '66%')}", size=14.8))
    for i, fc in enumerate([C_AMBER_CELL, "#FCE2C1", C_AMBER_CELL, "#FCE2C1"]):
        parts.append(f'<rect x="{bx0 + i * 11:.1f}" y="{by0}" width="11" height="{bh}" fill="{fc}"/>')
    for i in range(1, 4):
        parts.append(f'<line x1="{bx0 + i * 11:.1f}" y1="{by0}" x2="{bx0 + i * 11:.1f}" y2="{by0 + bh}" stroke="#A47449" stroke-width="0.8"/>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="{C_INK}" stroke-width="1.25"/>')
    parts.append(_t(bx0 + bw / 2, by0 + bh + 16, "Basal Offset", size=13.8, fill=C_SUB))

    # Compact Alternating Objectives summary box on right inside Factorization Zone
    lx, ly, lw, lh = 858, 98, 202, 112
    parts.append(_rect(lx, ly, lw, lh, rx=9, fill=C_MINT_BG, stroke=C_MINT_BD, sw=1.3))
    parts.append(_t(lx + lw / 2, ly + 22, "Alternating Objectives", size=14.8, weight="700"))
    parts.append(_t(lx + lw / 2, ly + 47, f"{_bi('W')}: Recon + Manifold ({_bi('S')}, {_bi('X')})", size=14.0, fill=C_SUB))
    parts.append(_tilde_over(lx + lw / 2 + 72.5, ly + 34.0, w=8.8, sw=1.1))
    parts.append(_t(lx + lw / 2, ly + 71, f"{_bi('H')}: Soft-Ortho MU (&#946;)", size=14.0, fill=C_SUB))
    parts.append(_t(lx + lw / 2, ly + 95, f"{_bi('b')}: Exact Closed-Form (&#955;{_sub('b', 2.8, '70%', True)}, {_i('r')})", size=14.0, fill=C_SUB))
    parts.append("</g>")

    # Arrow from Factorization Zone to Learned Parameters box
    parts.append(_arrow(1076, 146, 1126, 146, sw=1.7))

    # 4. Learned Parameters card (x=1134..1440)
    px, py, pw, ph = 1134, 66, 306, 160
    parts.append('<g id="overview-learned-params">')
    parts.append(_rect(px, py, pw, ph, rx=12, fill="#FFFFFF", stroke=C_INK, sw=1.55))
    parts.append(_t(px + pw / 2, py + 24, "Fitted Model Parameters", size=16.6, weight="700"))
    pills = [
        (py + 37, C_BLUE_BG, C_BLUE_BD, f"Inductive Encoder  {_bi('W')} ({_i('G')} &#215; {_i('K')})"),
        (py + 77, C_MINT_BG, C_MINT_BD, f"Gene Programs  {_bi('H')} ({_i('K')} &#215; {_i('G')})"),
        (py + 117, C_AMBER_BG, C_AMBER_BD, f"Constitutive Basal  {_bi('b')} ({_i('G')} &#215; 1)"),
    ]
    for p_y, p_fc, p_ec, p_lbl in pills:
        parts.append(_rect(px + 18, p_y, pw - 36, 30, rx=7, fill=p_fc, stroke=p_ec, sw=1.2))
        parts.append(_t(px + pw / 2, p_y + 20.5, p_lbl, size=14.8))
    parts.append("</g>")
    parts.append("</g>")  # end training-lane

    # =========================================================================
    # Lower Lane: Independent Out-of-Sample Inference (y = 266 .. 340)
    # =========================================================================
    parts.append('<g id="oos-inference-lane">')
    parts.append(_rect(38, 266, 1424, 74, rx=13, fill=C_MINT_BG, stroke=C_MINT_BD, sw=1.45, dash="8 5"))
    parts.append(_t(56, 297, "Out-of-Sample", size=15.5, weight="700", anchor="start", fill=C_TEAL_DARK))
    parts.append(_t(56, 317, "Inference", size=15.5, weight="700", anchor="start", fill=C_TEAL_DARK))

    # Separate Input: Unseen Cells X_new (M x G)
    parts.append(_draw_matrix_grid(204, 277, 10.2, 5, 5, _x_colors_5x5(True, True), "oos-input-Xnew"))
    parts.append(_t(350, 298, f"Unseen Cells {_bi('X')}{_sub('new', 3.2, '70%')}", size=16.0, weight="700"))
    parts.append(_t(350, 320, f"({_i('M')} &#215; {_i('G')}, sparse CSR)", size=14.8, fill=C_SUB))

    parts.append(_arrow(440, 303, 514, 303, sw=1.7))

    # Frozen Prox-KKT Encoder box receiving "Freeze (W, H, b)" cleanly via pill on wire
    ox, oy, ow, oh = 522, 275, 342, 56
    parts.append(_rect(ox, oy, ow, oh, rx=10, fill="#FFFFFF", stroke=C_INK, sw=1.55))
    parts.append(_t(ox + ow / 2, oy + 24, f"Frozen Prox-KKT Encoder ({_bi('W')}, {_bi('H')}, {_bi('b')})", size=16.2, weight="700"))
    parts.append(_t(ox + ow / 2, oy + 45, f"Single-pass sparse SpMM + {_i('T')}-step KKT projection", size=14.6, fill=C_SUB))

    # Clean orthogonal dashed "Freeze (W, H, b)" wire + crisp white label pill centered on y=252
    parts.append(
        f'<path d="M 1287,226 L 1287,252 L 788,252 L 788,269" '
        f'fill="none" stroke="{C_TEAL_DARK}" stroke-width="1.6" stroke-dasharray="6 4" marker-end="url(#arrow-teal)"/>'
    )
    parts.append(_rect(968, 241, 146, 22, rx=7, fill="#FFFFFF", stroke=C_MINT_BD, sw=1.1))
    parts.append(_t(1041, 256.5, f"Freeze ({_bi('W')}, {_bi('H')}, {_bi('b')})", size=13.8, weight="700", fill=C_TEAL_DARK))

    parts.append(_arrow(864, 303, 932, 303, sw=1.7))

    # Output C_new (M x K)
    parts.append(_rect(940, 277, 24, 52, rx=2, fill=C_BLUE_CELL, stroke=C_INK, sw=1.25))
    parts.append('<line x1="948" y1="277" x2="948" y2="329" stroke="#5A7694" stroke-width="0.8"/>')
    parts.append('<line x1="956" y1="277" x2="956" y2="329" stroke="#5A7694" stroke-width="0.8"/>')
    parts.append(_t(1042, 298, f"Cell Activities {_bi('C')}{_sub('new', 3.2, '70%')}", size=16.0, weight="700"))
    parts.append(_t(1042, 320, f"({_i('M')} &#215; {_i('K')})", size=14.8, fill=C_SUB))

    parts.append(_arrow(1122, 303, 1180, 303, sw=1.7))

    # Downstream biological representation box
    parts.append(_rect(1188, 277, 252, 52, rx=10, fill="#FFFFFF", stroke=C_INK, sw=1.55))
    parts.append(_t(1314, 299, "Cell Manifold Geometry", size=15.8, weight="700"))
    parts.append(_t(1314, 319, "&amp; Pure Gene Programs", size=15.8, weight="700"))
    parts.append("</g>")

    parts.append("</g>")
    return "\n".join(parts)


def build_panel_b() -> str:
    parts = ['<g id="panel-b-graph-and-basal">']
    parts.append(_rect(20, 384, 718, 594, rx=20, fill="#FFFFFF", stroke=C_INK, sw=1.8, dash="10 6"))
    parts.append(_badge(48, 366, 466, 36, "(b) Zero-PCA 2-Pass Graph & Basal Separation"))

    # =========================================================================
    # 4-Step Serpentine Computational Flow (ZERO scatter plots!)
    # Step 1 (top-left) -> Step 2 (top-right) -> Step 3 (bottom-left) -> Step 4 (bottom-right)
    # =========================================================================
    cw, ch = 294, 232
    xL, xR = 46, 418
    yT, yB = 420, 720

    # --- Step 1: Pearson Sphere & Initial Graph (S_0) ---
    parts.append('<g id="step1-initial-graph">')
    parts.append(_rect(xL, yT, cw, ch, rx=14, fill=C_BLUE_BG, stroke=C_BLUE_BD, sw=1.5))
    parts.append(_t(xL + cw / 2, yT + 27, f"1. Pearson Sphere &amp; Initial Graph ({_bi('S')}{_sub('0', 3.2, '70%')})", size=16.5, weight="700"))

    noisy_nodes = [
        (106, 536, C_ROSE_NODE), (124, 520, C_ROSE_NODE), (138, 548, C_ROSE_NODE),
        (152, 532, C_ROSE_NODE), (164, 554, C_ROSE_NODE), (177, 522, C_ROSE_NODE),
        (190, 536, C_AMBER_CELL), (202, 524, C_AMBER_CELL), (205, 550, C_AMBER_CELL),
        (222, 508, "#8BB2DF"), (234, 488, "#8BB2DF"), (246, 504, "#8BB2DF"),
        (256, 478, "#8BB2DF"), (270, 494, "#8BB2DF"), (282, 476, "#8BB2DF"),
        (224, 566, "#7CC7BC"), (238, 586, "#7CC7BC"), (252, 564, "#7CC7BC"),
        (264, 592, "#7CC7BC"), (276, 574, "#7CC7BC"), (288, 590, "#7CC7BC"),
        (108, 560, "#9BB8D8"), (120, 506, "#9BB8D8"),
    ]
    for i in range(len(noisy_nodes)):
        dists = sorted((math.hypot(noisy_nodes[i][0] - noisy_nodes[j][0], noisy_nodes[i][1] - noisy_nodes[j][1]), j) for j in range(len(noisy_nodes)) if j != i)
        for _, j in dists[:3]:
            if i < j:
                parts.append(f'<line x1="{noisy_nodes[i][0]}" y1="{noisy_nodes[i][1]}" x2="{noisy_nodes[j][0]}" y2="{noisy_nodes[j][1]}" stroke="{C_EDGE_NOISY}" stroke-width="1.0" opacity="0.85"/>')
    for i, j in [(1, 10), (3, 15), (4, 17), (10, 15), (12, 18), (21, 7)]:
        parts.append(f'<line x1="{noisy_nodes[i][0]}" y1="{noisy_nodes[i][1]}" x2="{noisy_nodes[j][0]}" y2="{noisy_nodes[j][1]}" stroke="#B0BAC5" stroke-width="0.95" stroke-dasharray="3 2"/>')
    for nx, ny, fc in noisy_nodes:
        parts.append(f'<circle cx="{nx}" cy="{ny}" r="5.6" fill="{fc}" stroke="{C_INK}" stroke-width="1.1"/>')

    parts.append(_t(xL + cw / 2, yT + ch - 18, f"Center genes &amp; L{_sub('2', 2.8, '70%')}-norm cells &#8594; {_bi('X')}{_sub('u', 2.8, '70%', True)}, {_bi('S')}{_sub('0', 2.8, '70%')}", size=14.6, fill=C_SUB))
    parts.append("</g>")

    # Horizontal arrow Step 1 -> Step 2
    parts.append(_arrow(xL + cw + 4, yT + ch / 2, xR - 6, yT + ch / 2, sw=1.7))
    parts.append(_t((xL + cw + xR) / 2, yT + ch / 2 - 22, "1-step", size=14.2))
    parts.append(_t((xL + cw + xR) / 2, yT + ch / 2 - 6, "diffusion", size=14.2))

    # --- Step 2: Denoised Symmetric Graph (S, X̃) ---
    parts.append('<g id="step2-denoised-graph">')
    parts.append(_rect(xR, yT, cw, ch, rx=14, fill=C_BLUE_BG, stroke=C_BLUE_BD, sw=1.5))
    parts.append(_t(xR + cw / 2, yT + 27, f"2. Denoised Cell Graph ({_bi('S')}, {_bi('X')})", size=16.5, weight="700"))
    parts.append(_tilde_over(663.5, yT + 11.2, w=10.5, sw=1.35))

    # Smooth translucent branch ribbons
    parts.append('<path d="M 480,536 L 560,536" stroke="#F6CDD2" stroke-width="20" stroke-linecap="round" opacity="0.68"/>')
    parts.append('<path d="M 560,536 Q 586,506 632,478" fill="none" stroke="#C4DBF0" stroke-width="20" stroke-linecap="round" opacity="0.72"/>')
    parts.append('<path d="M 560,536 Q 586,566 632,592" fill="none" stroke="#BEE4DC" stroke-width="20" stroke-linecap="round" opacity="0.72"/>')

    clean_stem = [(482, 536), (508, 536), (534, 536), (560, 536)]
    clean_up = [(580, 514), (598, 498), (615, 486), (632, 476)]
    clean_dn = [(580, 558), (598, 574), (615, 584), (632, 594)]
    for a, b in zip(clean_stem[:-1], clean_stem[1:]):
        parts.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{C_EDGE_CLEAN}" stroke-width="1.45"/>')
    for branch in (clean_up, clean_dn):
        pts = [clean_stem[-1]] + branch
        for a, b in zip(pts[:-1], pts[1:]):
            parts.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{C_EDGE_CLEAN}" stroke-width="1.45"/>')
    for idx, (nx, ny) in enumerate(clean_stem):
        parts.append(f'<circle cx="{nx}" cy="{ny}" r="6.4" fill="{C_ROSE_NODE if idx < 3 else C_AMBER_CELL}" stroke="{C_INK}" stroke-width="1.2"/>')
    for nx, ny in clean_up:
        parts.append(f'<circle cx="{nx}" cy="{ny}" r="6.4" fill="#82AAD9" stroke="{C_INK}" stroke-width="1.2"/>')
    for nx, ny in clean_dn:
        parts.append(f'<circle cx="{nx}" cy="{ny}" r="6.4" fill="#6EC2B5" stroke="{C_INK}" stroke-width="1.2"/>')

    parts.append(_t(xR + cw / 2, yT + ch - 18, f"Symmetric {_bi('S')} = {_bi('D')}{_sup('&#8722;1/2', -5.2, '66%')}{_bi('W')}{_sub('sym', 2.8, '66%')}{_bi('D')}{_sup('&#8722;1/2', -5.2, '66%')}", size=14.6, fill=C_SUB))
    parts.append("</g>")

    # Serpentine orthogonal connector from bottom of Step 2 (x=565, y=652) -> top of Step 3 (x=193, y=720)
    parts.append('<g id="serpentine-connector">')
    parts.append(
        f'<path d="M 565,652 L 565,686 L 193,686 L 193,714" '
        f'fill="none" stroke="{C_INK}" stroke-width="1.7" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(_rect(284, 672, 190, 26, rx=7, fill="#FFFFFF", stroke="#CBD5E1", sw=1.1))
    parts.append(_t(379, 690, f"Graph-smoothed {_bi('SX')}", size=14.8, weight="700", fill=C_SUB))
    parts.append("</g>")

    # --- Step 3: Spatial Gene Dispersion (r_g) via clean gene-cell tile strips (NO scatter plot!) ---
    parts.append('<g id="step3-spatial-dispersion">')
    parts.append(_rect(xL, yB, cw, ch, rx=14, fill=C_AMBER_BG, stroke=C_AMBER_BD, sw=1.5))
    parts.append(_t(xL + cw / 2, yB + 27, f"3. Spatial Gene Dispersion ({_i('r')}{_sub('g', 3.2, '70%', True)})", size=16.5, weight="700"))

    # Strip 1: Uniform Housekeeping / Ambient gene across 12 manifold cells
    sx0, stw, sth = xL + 28, 19.8, 22.0
    sy1 = yB + 56
    parts.append(_t(xL + cw / 2, sy1 - 7, f"Constitutive / Low-Dispersion ({_i('r')}{_sub('g', 2.8, '70%', True)} &#8810; 1)", size=14.2, weight="700", fill=C_AMBER_DARK))
    hk_shades = ["#F6C080", "#F8CA92", "#F5BC78", "#F7C588", "#F6C282", "#F8CA92", "#F5BE7A", "#F7C486", "#F6C080", "#F8C990", "#F5BC78", "#F7C588"]
    for idx, fc in enumerate(hk_shades):
        parts.append(f'<rect x="{sx0 + idx * stw:.1f}" y="{sy1}" width="{stw:.1f}" height="{sth}" fill="{fc}" stroke="#9C6B3B" stroke-width="0.7"/>')
    parts.append(f'<rect x="{sx0:.1f}" y="{sy1}" width="{12 * stw:.1f}" height="{sth}" fill="none" stroke="{C_INK}" stroke-width="1.2"/>')

    # Strip 2: Localized Lineage Marker gene across 12 manifold cells
    sy2 = yB + 114
    parts.append(_t(xL + cw / 2, sy2 - 7, f"Lineage Marker Gene  ({_i('r')}{_sub('g', 2.8, '70%', True)} &#8811; 1)", size=14.6, weight="700", fill=C_TEAL_DARK))
    mk_shades = ["#FFFFFF", "#FFFFFF", "#F8FCFB", "#FFFFFF", "#FFFFFF", "#FFFFFF", "#E6F4F1", "#85CDC1", "#2F9689", "#74C4B7", "#F2FAF8", "#FFFFFF"]
    for idx, fc in enumerate(mk_shades):
        parts.append(f'<rect x="{sx0 + idx * stw:.1f}" y="{sy2}" width="{stw:.1f}" height="{sth}" fill="{fc}" stroke="#5C857F" stroke-width="0.7"/>')
    parts.append(f'<rect x="{sx0:.1f}" y="{sy2}" width="{12 * stw:.1f}" height="{sth}" fill="none" stroke="{C_INK}" stroke-width="1.2"/>')
    parts.append(_t(xL + cw / 2, sy2 + sth + 15, "cells ordered along manifold &#8594;", size=13.0, style="italic", fill=C_SUB))

    # Crisp dispersion formula at bottom of Step 3
    fy3 = yB + ch - 28
    parts.append(_t(166, fy3 + 5, f"{_i('r')}{_sub('g', 3.2, '70%', True)} =", size=16.5, anchor="end"))
    parts.append(f'<line x1="174" y1="{fy3}" x2="274" y2="{fy3}" stroke="{C_INK}" stroke-width="1.15"/>')
    parts.append(_t(224, fy3 - 5.5, f"CV(({_bi('SX')}){_sub('g', 2.8, '70%', True)})", size=14.2))
    parts.append(_t(224, fy3 + 15.0, "med", size=14.2))
    parts.append("</g>")

    # Horizontal arrow Step 3 -> Step 4
    parts.append(_arrow(xL + cw + 4, yB + ch / 2, xR - 6, yB + ch / 2, sw=1.7))
    parts.append(_t((xL + cw + xR) / 2, yB + ch / 2 - 22, "Ridge", size=14.2))
    parts.append(_t((xL + cw + xR) / 2, yB + ch / 2 - 6, "shrinkage", size=14.2))

    # --- Step 4: Closed-Form Ridge Basal Separation ---
    parts.append('<g id="step4-basal-separation">')
    parts.append(_rect(xR, yB, cw, ch, rx=14, fill=C_MINT_BG, stroke=C_MINT_BD, sw=1.5))
    parts.append(_t(xR + cw / 2, yB + 27, "4. Ridge Basal Separation", size=16.5, weight="700"))

    # Visual matrix subtraction: X - 1_N b^(0)T -> X_res
    my4, cell4 = yB + 66, 13.0  # 5*13 = 65 px
    parts.append(_draw_matrix_grid(xR + 18, my4, cell4, 5, 5, _x_colors_5x5(True, True), "step4-mat-X"))
    parts.append(_t(xR + 50.5, my4 - 8, _bi("X"), size=15.5))

    parts.append(_t(xR + 97, my4 + 38, "&#8722;", size=21))

    parts.append(_draw_matrix_grid(xR + 112, my4, cell4, 5, 5, _x_colors_5x5(True, False), "step4-mat-basal"))
    parts.append(_t(xR + 144.5, my4 - 8, f"{_b('1')}{_sub('N', 2.8, '68%', True)}{_bi('b')}{_sup('(0)&#8868;', -5.0, '64%')}", size=14.8))

    parts.append(_arrow(xR + 181, my4 + 32.5, xR + 206, my4 + 32.5, sw=1.5))

    parts.append(_draw_matrix_grid(xR + 212, my4, cell4, 5, 5, _x_colors_5x5(False, True), "step4-mat-res"))
    parts.append(_t(xR + 244.5, my4 - 8, f"{_bi('X')}{_sub('res', 3.0, '68%')}", size=15.5))
    parts.append(_t(xR + 244.5, my4 + 80, "for foreground", size=12.8, style="italic", fill=C_TEAL_DARK))

    # Closed-form ridge basal formula cleanly at bottom
    fy4 = yB + ch - 30
    parts.append(_t(xR + 124, fy4 + 5, f"{_i('b')}{_sub('g', 3.5, '68%', True)}{_sup('(0)', -5.8, '66%')} =", size=16.5, anchor="end"))
    parts.append(f'<line x1="{xR + 132}" y1="{fy4}" x2="{xR + 224}" y2="{fy4}" stroke="{C_INK}" stroke-width="1.15"/>')
    parts.append(_t(xR + 178, fy4 - 6, f"{_i('x')}{_sub('g', 2.8, '70%', True)}", size=15.8))
    parts.append(_bar_over(xR + 175.0, fy4 - 17.5, w=8.2, sw=1.2))
    parts.append(_t(xR + 178, fy4 + 17, f"1 + &#955;{_sub('b', 2.8, '70%', True)}{_i('r')}{_sub('g', 3.0, '68%', True)}{_sup('2', -5.2, '66%')}", size=15.2))
    parts.append("</g>")

    parts.append("</g>")
    return "\n".join(parts)


def build_panel_c() -> str:
    parts = ['<g id="panel-c-prox-kkt-and-fit">']
    parts.append(_rect(764, 384, 716, 594, rx=20, fill="#FFFFFF", stroke=C_INK, sw=1.8, dash="10 6"))
    parts.append(_badge(792, 366, 488, 36, "(c) Prox-KKT Unrolled Layer & Block Alternating Fit"))

    # =========================================================================
    # Band 1: Linear Proposal (y = 420 .. 508)
    # =========================================================================
    bx, bw = 788, 668
    parts.append('<g id="band1-linear-proposal">')
    parts.append(_rect(bx, 420, bw, 92, rx=13, fill=C_BLUE_BG, stroke="#698CB0", sw=1.45, dash="8 5"))
    parts.append(_t(bx + 18, 444, "Linear Proposal", size=17.0, weight="700", anchor="start", fill=C_BLUE_DARK))

    ym1 = 474
    # [X (M x G)]
    parts.append(_rect(828, ym1 - 22, 92, 44, rx=8, fill="#FFFFFF", stroke=C_INK, sw=1.4))
    parts.append(_t(874, ym1 + 5, f"{_bi('X')} ({_i('M')}&#215;{_i('G')})", size=16.0))
    parts.append(_arrow(920, ym1, 974, ym1, sw=1.6))

    # [Linear Encoder W (W != H^T)]
    parts.append(_rect(982, ym1 - 24, 186, 48, rx=8, fill="#FFFFFF", stroke=C_INK, sw=1.45))
    parts.append(_t(1075, ym1 - 2, f"Linear Encoder {_bi('W')}", size=16.0, weight="700"))
    parts.append(_t(1075, ym1 + 17, f"({_bi('W')} &#8800; {_bi('H')}{_sup('&#8868;', -5.0, '66%')}, {_bi('W')} &#8805; 0)", size=14.6, fill=C_SUB))
    parts.append(_arrow(1168, ym1, 1226, ym1, sw=1.6))

    # [C^(0) = XW]
    parts.append(_rect(1234, ym1 - 22, 166, 44, rx=8, fill="#FFFFFF", stroke=C_BLUE_DARK, sw=1.55))
    parts.append(_t(1317, ym1 + 6, f"{_bi('C')}{_sup('(0)', -5.8, '68%')} = {_bi('XW')}", size=17.0, weight="700", fill=C_BLUE_DARK))
    parts.append("</g>")

    # =========================================================================
    # Band 2: Unrolled Prox-KKT Multiplicative Block (y = 534 .. 758)
    # =========================================================================
    parts.append('<g id="band2-prox-kkt-circuit">')
    parts.append(_rect(bx, 534, bw, 224, rx=13, fill=C_BLUE_BG, stroke="#698CB0", sw=1.45, dash="8 5"))
    parts.append(_t(bx + 18, 560, f"Prox-KKT Unrolled Block  ({_i('t')} = 1, &#8230;, {_i('T')})", size=17.0, weight="700", anchor="start", fill=C_BLUE_DARK))

    # Clean vertical entry arrow from C^(0) (1317, 496) splitting to:
    #   (i) Left C^(t-1) initialization node (854, 622)
    #   (ii) Proximal skip-anchor γ C^(0) into Numerator box (1120, 578)
    parts.append(
        f'<path d="M 1317,496 L 1317,522 L 854,522 L 854,596" '
        f'fill="none" stroke="{C_INK}" stroke-width="1.6" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(
        f'<path d="M 1317,522 L 1317,558 L 1168,558 L 1168,574" '
        f'fill="none" stroke="{C_BLUE_DARK}" stroke-width="1.65" marker-end="url(#arrow-blue)"/>'
    )
    parts.append(_rect(1224, 545, 76, 22, rx=6, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.1))
    parts.append(_t(1262, 561, f"&#947; {_bi('C')}{_sup('(0)', -5.0, '68%')}", size=14.8, weight="700", fill=C_BLUE_DARK))

    # Left node: C^(t-1)
    parts.append(_rect(812, 602, 84, 44, rx=8, fill="#FFFFFF", stroke=C_INK, sw=1.45))
    parts.append(_t(854, 630, f"{_bi('C')}{_sup('(t&#8722;1)', -5.8, '66%', True)}", size=17.0))

    # Numerator box (top center)
    parts.append(_rect(976, 580, 316, 40, rx=8, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.4))
    parts.append(_t(1134, 606, f"{_bi('XH')}{_sup('&#8868;', -5.5, '68%')} + &#947; {_bi('C')}{_sup('(0)', -5.5, '68%')}", size=16.5))

    # Denominator box (bottom center)
    parts.append(_rect(976, 636, 316, 42, rx=8, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.4))
    parts.append(
        _t(
            1134,
            663,
            f"{_bi('C')}{_sup('(t&#8722;1)', -5.5, '65%', True)}({_bi('HH')}{_sup('&#8868;', -5.5, '65%')} + &#947;{_bi('I')}{_sub('K', 2.8, '65%', True)}) + {_b('1')}{_sub('M', 2.8, '65%', True)}{_bi('b')}{_sup('&#8868;', -5.5, '65%')}{_bi('H')}{_sup('&#8868;', -5.5, '65%')}",
            size=15.0,
        )
    )

    # Feed C^(t-1) right into Denominator box AND up/around into Hadamard operator ⊙
    parts.append(
        f'<path d="M 896,624 L 930,624 L 930,657 L 970,657" '
        f'fill="none" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#arrow-dark)"/>'
    )

    # Ratio operator node (÷) on right of Num/Den (cx=1332, cy=629)
    parts.append(f'<path d="M 1292,600 L 1332,600 L 1332,610" fill="none" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'<path d="M 1292,657 L 1332,657 L 1332,648" fill="none" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'<circle cx="1332" cy="629" r="14" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.5"/>')
    parts.append(_t(1332, 635, "&#247;", size=20.0, weight="700"))

    # Hadamard multiply node (⊙) cleanly at y=704; loop-back arrow cleanly below at y=744 with pill on loop-back!
    parts.append(_arrow(1332, 643, 1332, 684, sw=1.55))
    parts.append(
        f'<path d="M 854,646 L 854,704 L 1312,704" '
        f'fill="none" stroke="{C_INK}" stroke-width="1.55" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(f'<circle cx="1332" cy="704" r="14" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.5"/>')
    parts.append(_t(1332, 710, "&#8857;", size=19.0, weight="700"))

    # Output node C^(t) to the right of ⊙
    parts.append(_arrow(1346, 704, 1372, 704, sw=1.55))
    parts.append(_rect(1378, 682, 62, 44, rx=8, fill="#FFFFFF", stroke=C_BLUE_DARK, sw=1.55))
    parts.append(_t(1409, 710, f"{_bi('C')}{_sup('(t)', -5.8, '68%', True)}", size=17.0, weight="700", fill=C_BLUE_DARK))

    # Loop-back iteration arrow from bottom of C^(t) back to C^(t-1), with clean pill centered on y=742
    parts.append(
        f'<path d="M 1409,726 L 1409,742 L 832,742 L 832,652" '
        f'fill="none" stroke="{C_BLUE_DARK}" stroke-width="1.55" stroke-dasharray="5 3" marker-end="url(#arrow-blue)"/>'
    )
    parts.append(_rect(1018, 729, 212, 24, rx=7, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.15))
    parts.append(_t(1124, 746, f"Repeat {_i('T')} = 4 steps &#8594; {_bi('C')}{_sup('(T)', -4.8, '68%', True)}", size=14.4, weight="700", fill=C_BLUE_DARK))
    parts.append("</g>")

    # =========================================================================
    # Band 3: Block Alternating Training (y = 776 .. 958)
    # =========================================================================
    parts.append('<g id="band3-alternating-updates">')
    parts.append(_rect(bx, 776, bw, 182, rx=13, fill=C_MINT_BG, stroke="#75A892", sw=1.45, dash="8 5"))
    parts.append(_t(bx + 18, 801, "Block Alternating Updates", size=17.0, weight="700", anchor="start", fill=C_TEAL_DARK))

    # Downward arrow from Band 2 C^(T) into Band 3
    parts.append(_arrow(1124, 758, 1124, 809, sw=1.6))

    # Card 1: Encoder W Update
    c1x, c1y, c1w, c1h = 824, 814, 596, 56
    parts.append(_rect(c1x, c1y, c1w, c1h, rx=9, fill="#FFFFFF", stroke=C_INK, sw=1.4))
    parts.append(_t(c1x + 18, c1y + 34, f"Encoder {_bi('W')} (AdamW):", size=15.8, weight="700", anchor="start"))

    # Centered formula on right half of Card 1
    fy_w = c1y + 30
    parts.append(_t(1090, fy_w + 4, f"{_i('L')}{_sub('rec', 3.0, '68%')} +", size=15.8, anchor="end"))
    parts.append(f'<line x1="1096" y1="{fy_w - 1}" x2="1136" y2="{fy_w - 1}" stroke="{C_INK}" stroke-width="1.15"/>')
    parts.append(_t(1116, fy_w - 5.2, f"&#955;{_sub('man', 2.4, '68%')}", size=13.8))
    parts.append(_t(1116, fy_w + 12.2, "2", size=13.8))
    parts.append(_t(1142, fy_w + 4, f"({_i('L')}{_sub('lap', 3.0, '68%')}({_bi('S')}) + {_i('L')}{_sub('loc', 3.0, '68%')}(", size=15.8, anchor="start"))
    parts.append(_t(1240.0, fy_w + 4, _bi("X"), size=15.8, anchor="middle"))
    parts.append(_tilde_over(1240.6, fy_w - 10.2, w=10.2, sw=1.3))
    parts.append(_t(1247.0, fy_w + 4, "))", size=15.8, anchor="start"))
    parts.append(_t(1406, fy_w + 4, f"({_bi('W')} &#8805; 0)", size=14.6, fill=C_SUB, anchor="end"))

    # Bidirectional alternating arrows between Card 1 and Card 2
    parts.append(_arrow(1096, c1y + c1h + 2, 1096, c1y + c1h + 20, sw=1.55))
    parts.append(_arrow(1148, c1y + c1h + 20, 1148, c1y + c1h + 2, sw=1.55))

    # Card 2: Dictionary H & Basal b Update
    c2x, c2y, c2w, c2h = 824, c1y + c1h + 23, 596, 52
    parts.append(_rect(c2x, c2y, c2w, c2h, rx=9, fill="#FFFFFF", stroke=C_INK, sw=1.4))
    parts.append(_t(c2x + 18, c2y + 32, f"Programs {_bi('H')} &amp; Exact Basal {_bi('b')}{_sup('&#8902;', -5.0, '72%')}:", size=15.5, weight="700", anchor="start"))
    parts.append(
        _t(
            1406,
            c2y + 32,
            f"Soft-ortho {_bi('H')} (&#946;)  +  Closed-form {_bi('b')}{_sup('&#8902;', -5.0, '70%')} (&#955;{_sub('b', 3.0, '68%', True)}, {_i('r')}{_sub('g', 3.0, '68%', True)})  &#8594;  unit {_bi('H')}",
            size=14.4,
            fill=C_SUB,
            anchor="end",
        )
    )
    parts.append("</g>")

    parts.append("</g>")
    return "\n".join(parts)


def build_zoom_connectors() -> str:
    # Clean whitespace separation between Panel (a) and detailed Panels (b)/(c), zero badge crossing
    return ""


def generate_svg() -> str:
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_VB} {H_VB}" '
        f'width="178mm" height="118.67mm" font-family="{FONT_SERIF}">',
        "  <defs>",
        '    <marker id="arrow-dark" viewBox="0 0 10 10" refX="7.5" refY="5" '
        'markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">',
        f'      <path d="M 0,1.2 L 9,5 L 0,8.8 L 2.2,5 Z" fill="{C_INK}"/>',
        "    </marker>",
        '    <marker id="arrow-blue" viewBox="0 0 10 10" refX="7.5" refY="5" '
        'markerWidth="7.2" markerHeight="7.2" orient="auto-start-reverse">',
        f'      <path d="M 0,1.2 L 9,5 L 0,8.8 L 2.2,5 Z" fill="{C_BLUE_DARK}"/>',
        "    </marker>",
        '    <marker id="arrow-teal" viewBox="0 0 10 10" refX="7.5" refY="5" '
        'markerWidth="7.2" markerHeight="7.2" orient="auto-start-reverse">',
        f'      <path d="M 0,1.2 L 9,5 L 0,8.8 L 2.2,5 Z" fill="{C_TEAL_DARK}"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{W_VB}" height="{H_VB}" fill="#FFFFFF"/>',
        build_panel_a(),
        build_zoom_connectors(),
        build_panel_b(),
        build_panel_c(),
        "</svg>",
    ]
    return "\n".join(svg_parts)


def _find_chromium() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("chromium"),
        shutil.which("msedge"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def export_pdf_and_png(svg_path: Path, pdf_path: Path, png_path: Path) -> None:
    browser = _find_chromium()
    if browser is None:
        raise RuntimeError("No headless Chrome/Edge found to render SVG to PDF/PNG.")

    svg_text = svg_path.read_text(encoding="utf-8")
    html_png = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
html, body {{ margin: 0; padding: 0; width: {W_VB}px; height: {H_VB}px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: {W_VB}px; height: {H_VB}px; }}
</style></head><body>{svg_text}</body></html>"""

    html_pdf = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page {{ size: 178mm 118.67mm; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: 178mm; height: 118.67mm; overflow: hidden; background: #fff; }}
svg {{ display: block; width: 178mm; height: 118.67mm; }}
</style></head><body>{svg_text}</body></html>"""

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p_html_png = td_path / "render_png.html"
        p_html_pdf = td_path / "render_pdf.html"
        p_html_png.write_text(html_png, encoding="utf-8")
        p_html_pdf.write_text(html_pdf, encoding="utf-8")

        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size={W_VB},{H_VB}",
                "--force-device-scale-factor=3",
                f"--screenshot={png_path}",
                p_html_png.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                p_html_pdf.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> None:
    svg_path = OUT / "Fig1_method_overview.svg"
    pdf_path = OUT / "Fig1_method_overview.pdf"
    png_path = OUT / "Fig1_method_overview.png"

    svg_code = generate_svg()
    svg_path.write_text(svg_code, encoding="utf-8")
    export_pdf_and_png(svg_path, pdf_path, png_path)
    print(f"Generated:\n  {svg_path}\n  {pdf_path}\n  {png_path}")


if __name__ == "__main__":
    main()
