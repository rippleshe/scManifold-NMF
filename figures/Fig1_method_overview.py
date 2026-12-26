"""Fig1: Pure-Dataflow Editable Vector Architecture Flowchart of Graph-Free scManifold-NMF v2.0.

Generates a cleanly layered, Illustrator/Inkscape-editable SVG (`Fig1_method_overview.svg`)
following top-journal flat vector conventions (3:2 canvas, 178 mm double-column width;
zero scatter plots, zero ablation bars, pure computational dataflow across training and
out-of-sample inference), and exports matching vector PDF + high-DPI PNG via headless Edge/Chrome.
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
        _t(x + w / 2, y + h * 0.67, escape(label), size=19.8, weight="700"),
    ])


def _hat_over(cx: float, y_top: float, w: float = 10.0, sw: float = 1.3, color: str = C_INK) -> str:
    return (
        f'<polyline points="{cx - w / 2:.1f},{y_top + 2.5:.1f} {cx:.1f},{y_top - 2.0:.1f} '
        f'{cx + w / 2:.1f},{y_top + 2.5:.1f}" fill="none" stroke="{color}" '
        f'stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _bar_over(cx: float, y_top: float, w: float = 8.4, sw: float = 1.2, color: str = C_INK) -> str:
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
    parts.append(_rect(20, 26, 1460, 326, rx=20, fill="#FFFFFF", stroke=C_INK, sw=1.8, dash="10 6"))
    parts.append(_badge(48, 8, 434, 36, "(a) Graph-Free scManifold-NMF Architecture"))

    # Upper Lane: Training Pipeline
    parts.append('<g id="training-lane">')
    parts.append(_rect(38, 54, 1424, 184, rx=14, fill="#FAFBFD", stroke="#CBD5E1", sw=1.25))
    parts.append(_t(54, 74, "Training (Zero Graph)", size=15.2, weight="700", anchor="start", fill=C_BLUE_DARK))

    mx0, my0, mc = 70, 98, 14.4
    parts.append(_t(mx0 + 50.4, my0 - 7, "genes", size=14.2, fill=C_SUB))
    parts.append(
        f'<text x="{mx0 - 11:.1f}" y="{my0 + 50.4:.1f}" font-size="14.2" fill="{C_SUB}" '
        f'text-anchor="middle" transform="rotate(-90 {mx0 - 11:.1f} {my0 + 50.4:.1f})">cells</text>'
    )
    parts.append(_draw_matrix_grid(mx0, my0, mc, 7, 7, _x_colors_7x7(True, True), "train-input-X"))
    parts.append(_t(mx0 + 50.4, my0 + 120, f"Training {_bi('X')} ({_i('N')} &#215; {_i('G')})", size=15.6))

    parts.append(
        f'<path d="M 176,148 C 206,148 204,100 238,100" fill="none" stroke="{C_INK}" '
        f'stroke-width="1.7" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(
        f'<path d="M 176,148 C 206,148 204,188 238,188" fill="none" stroke="{C_INK}" '
        f'stroke-width="1.7" marker-end="url(#arrow-dark)"/>'
    )

    # 2a. Upper Branch: Graph-Free Spherical Target & Relative Dispersion (NO kNN graph!)
    gx, gy, gw, gh = 246, 66, 226, 68
    parts.append('<g id="overview-sphere-box">')
    parts.append(_rect(gx, gy, gw, gh, rx=11, fill=C_BLUE_BG, stroke=C_BLUE_BD, sw=1.55))
    parts.append(_t(gx + gw / 2, gy + 26, "Spherical Stats (No Graph)", size=16.0, weight="700"))
    parts.append(_t(gx + gw / 2, gy + 51, f"Unit {_bi('X')}  &amp;  Rel. CV {_i('r')}{_sub('g', 3.0, '70%', True)}", size=15.6, fill=C_SUB))
    parts.append(_hat_over(gx + gw / 2 - 27.0, gy + 36.2, w=7.6, sw=1.2))
    parts.append("</g>")

    # 2b. Lower Branch: Inductive Prox-KKT Encoder
    ex, ey, ew, eh = 246, 154, 226, 68
    parts.append('<g id="overview-encoder-box">')
    parts.append(_rect(ex, ey, ew, eh, rx=11, fill=C_BLUE_BG, stroke=C_BLUE_DARK, sw=1.65))
    parts.append(_t(ex + ew / 2, ey + 27, "Prox-KKT Encoder", size=16.6, weight="700"))
    parts.append(_t(ex + ew / 2, ey + 51, f"{_bi('X')} &#8594; {_bi('W')} &#8594; {_i('T')}-step &#8594; {_bi('C')}", size=15.8, fill=C_SUB))
    parts.append("</g>")

    # 3. Additive Foreground + Basal Factorization Zone
    fx, fy, fw, fh = 540, 66, 516, 160
    parts.append('<g id="overview-factorization-zone">')
    parts.append(_rect(fx, fy, fw, fh, rx=12, fill="#FFFFFF", stroke="#94A3B8", sw=1.35))
    parts.append(_t(fx + fw / 2, fy + 24, f"Additive Foreground + Basal Model  ({_bi('X')} &#8776; {_bi('CH')} + {_b('1')}{_sub('N', 2.8, '68%', True)}{_bi('b')}{_sup('&#8902;&#8868;', -5.0, '66%')})", size=15.8, weight="700", fill=C_SUB))

    parts.append(_arrow(472, 100, 534, 100, color=C_BLUE_DARK, sw=1.5, marker="arrow-blue", dash="5 3"))
    parts.append(_t(503, 92, f"{_bi('X')}, {_i('r')}{_sub('g', 2.5, '70%', True)}", size=13.6, fill=C_BLUE_DARK))
    parts.append(_hat_over(493.2, 79.0, w=7.2, sw=1.1, color=C_BLUE_DARK))

    parts.append(_arrow(472, 188, 598, 188, sw=1.7))

    cx0, cy0, cw, ch = 606, 114, 54, 84
    parts.append(_t(cx0 + cw / 2, cy0 - 7, f"{_bi('C')}({_bi('W')}; {_bi('H')}, {_bi('b')})", size=14.5))
    parts.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="{C_BLUE_CELL}" stroke="{C_INK}" stroke-width="1.25"/>')
    for i in range(1, 4):
        xx = cx0 + i * (cw / 4)
        parts.append(f'<line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy0 + ch}" stroke="#5A7694" stroke-width="0.8"/>')
    parts.append(_t(cx0 + cw / 2, cy0 + ch + 16, f"Loadings ({_i('N')}&#215;{_i('K')})", size=13.6, fill=C_SUB))

    parts.append(_t(686, 162, "&#215;", size=22))

    hx0, hy0, hw, hh = 712, 134, 132, 44
    parts.append(_t(hx0 + hw / 2, hy0 - 9, f"{_bi('H')} ({_i('K')}&#215;{_i('G')})", size=14.8))
    for r, fc in enumerate([C_BLUE_CELL, C_ROSE_CELL, C_TEAL_CELL, C_YELLOW_CELL]):
        parts.append(f'<rect x="{hx0}" y="{hy0 + r * 11:.1f}" width="{hw}" height="11" fill="{fc}"/>')
    for r in range(1, 4):
        parts.append(f'<line x1="{hx0}" y1="{hy0 + r * 11:.1f}" x2="{hx0 + hw}" y2="{hy0 + r * 11:.1f}" stroke="#5B6770" stroke-width="0.8"/>')
    parts.append(f'<rect x="{hx0}" y="{hy0}" width="{hw}" height="{hh}" fill="none" stroke="{C_INK}" stroke-width="1.25"/>')
    parts.append(_t(hx0 + hw / 2, cy0 + ch + 16, "Stiefel Gene Programs", size=13.6, fill=C_SUB))

    parts.append(_t(874, 162, "+", size=22))

    bx0, by0, bw, bh = 902, 114, 54, 84
    parts.append(_t(bx0 + bw / 2, by0 - 7, f"{_b('1')}{_sub('N', 2.8, '68%', True)}{_bi('b')}{_sup('&#8902;&#8868;', -5.0, '66%')}", size=14.8))
    for i, fc in enumerate([C_AMBER_CELL, "#FCE2C1", C_AMBER_CELL, "#FCE2C1"]):
        parts.append(f'<rect x="{bx0 + i * (bw / 4):.1f}" y="{by0}" width="{bw / 4:.2f}" height="{bh}" fill="{fc}"/>')
    for i in range(1, 4):
        parts.append(f'<line x1="{bx0 + i * (bw / 4):.1f}" y1="{by0}" x2="{bx0 + i * (bw / 4):.1f}" y2="{by0 + bh}" stroke="#A47449" stroke-width="0.8"/>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="{C_INK}" stroke-width="1.25"/>')
    parts.append(_t(bx0 + bw / 2, by0 + bh + 16, f"Exact Basal ({_i('G')}&#215;1)", size=13.6, fill=C_SUB))
    parts.append("</g>")

    parts.append(_arrow(1056, 146, 1118, 146, sw=1.7))

    # 4. Learned Parameters card
    px, py, pw, ph = 1126, 66, 314, 160
    parts.append('<g id="overview-learned-params">')
    parts.append(_rect(px, py, pw, ph, rx=12, fill="#FFFFFF", stroke=C_INK, sw=1.55))
    parts.append(_t(px + pw / 2, py + 24, "Fitted Model Parameters", size=16.6, weight="700"))
    pills = [
        (py + 37, C_BLUE_BG, C_BLUE_BD, f"Inductive Encoder  {_bi('W')} ({_i('G')} &#215; {_i('K')})"),
        (py + 77, C_MINT_BG, C_MINT_BD, f"Stiefel Dictionary  {_bi('H')} ({_i('K')} &#215; {_i('G')})"),
        (py + 117, C_AMBER_BG, C_AMBER_BD, f"Constitutive Basal  {_bi('b')}{_sup('&#8902;', -4.8, '70%')} ({_i('G')} &#215; 1)"),
    ]
    for p_y, p_fc, p_ec, p_lbl in pills:
        parts.append(_rect(px + 18, p_y, pw - 36, 30, rx=7, fill=p_fc, stroke=p_ec, sw=1.2))
        parts.append(_t(px + pw / 2, p_y + 20.5, p_lbl, size=14.6))
    parts.append("</g>")
    parts.append("</g>")

    # Lower Lane: Independent Out-of-Sample Inference
    parts.append('<g id="oos-inference-lane">')
    parts.append(_rect(38, 266, 1424, 74, rx=13, fill=C_MINT_BG, stroke=C_MINT_BD, sw=1.45, dash="8 5"))
    parts.append(_t(56, 297, "Out-of-Sample", size=15.5, weight="700", anchor="start", fill=C_TEAL_DARK))
    parts.append(_t(56, 317, "Inference", size=15.5, weight="700", anchor="start", fill=C_TEAL_DARK))

    parts.append(_draw_matrix_grid(204, 277, 10.2, 5, 5, _x_colors_5x5(True, True), "oos-input-Xnew"))
    parts.append(_t(350, 298, f"Unseen Cells {_bi('X')}{_sub('new', 3.2, '70%')}", size=16.0, weight="700"))
    parts.append(_t(350, 320, f"({_i('M')} &#215; {_i('G')}, sparse CSR)", size=14.8, fill=C_SUB))

    parts.append(_arrow(440, 303, 514, 303, sw=1.7))

    ox, oy, ow, oh = 522, 275, 342, 56
    parts.append(_rect(ox, oy, ow, oh, rx=10, fill="#FFFFFF", stroke=C_INK, sw=1.55))
    parts.append(_t(ox + ow / 2, oy + 24, f"Frozen Prox-KKT Encoder ({_bi('W')}, {_bi('H')}, {_bi('b')}{_sup('&#8902;', -4.5, '70%')})", size=16.0, weight="700"))
    parts.append(_t(ox + ow / 2, oy + 45, f"Linear proposal + {_i('T')}-step KKT refinement (zero graph)", size=14.4, fill=C_SUB))

    parts.append(
        f'<path d="M 1287,226 L 1287,252 L 788,252 L 788,269" '
        f'fill="none" stroke="{C_TEAL_DARK}" stroke-width="1.6" stroke-dasharray="6 4" marker-end="url(#arrow-teal)"/>'
    )
    parts.append(_rect(964, 241, 154, 22, rx=7, fill="#FFFFFF", stroke=C_MINT_BD, sw=1.1))
    parts.append(_t(1041, 256.5, f"Freeze ({_bi('W')}, {_bi('H')}, {_bi('b')}{_sup('&#8902;', -4.0, '70%')})", size=13.8, weight="700", fill=C_TEAL_DARK))

    parts.append(_arrow(864, 303, 932, 303, sw=1.7))

    parts.append(_rect(940, 277, 24, 52, rx=2, fill=C_BLUE_CELL, stroke=C_INK, sw=1.25))
    parts.append('<line x1="948" y1="277" x2="948" y2="329" stroke="#5A7694" stroke-width="0.8"/>')
    parts.append('<line x1="956" y1="277" x2="956" y2="329" stroke="#5A7694" stroke-width="0.8"/>')
    parts.append(_t(1042, 298, f"Cell Activities {_bi('C')}{_sub('new', 3.2, '70%')}", size=16.0, weight="700"))
    parts.append(_t(1042, 320, f"({_i('M')} &#215; {_i('K')})", size=14.8, fill=C_SUB))

    parts.append(_arrow(1122, 303, 1180, 303, sw=1.7))

    parts.append(_rect(1188, 277, 252, 52, rx=10, fill="#FFFFFF", stroke=C_INK, sw=1.55))
    parts.append(_t(1314, 299, "Continuous Cell Manifold", size=15.6, weight="700"))
    parts.append(_t(1314, 319, "&amp; Pure Gene Programs", size=15.6, weight="700"))
    parts.append("</g>")
    parts.append("</g>")
    return "\n".join(parts)


def _draw_unit_sphere(
    cx: float,
    cy: float,
    r: float,
    pts: list[tuple[float, float, str]],
    nonneg_orthant: bool = False,
) -> str:
    """Clean editorial flat-vector sphere with latitude/longitude ellipses & curved trajectory points."""
    out = [
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.45"/>',
        f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{r:.1f}" ry="{r * 0.34:.1f}" fill="none" stroke="#B6C4D4" stroke-width="1.0" stroke-dasharray="4 3"/>',
        f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{r * 0.36:.1f}" ry="{r:.1f}" fill="none" stroke="#B6C4D4" stroke-width="1.0" stroke-dasharray="4 3"/>',
    ]
    if nonneg_orthant:
        # Highlight non-negative orthant wedge on S_+^{K-1}
        out.append(
            f'<path d="M {cx:.1f},{cy:.1f} L {cx + r * 0.92:.1f},{cy - r * 0.36:.1f} '
            f'A {r:.1f},{r:.1f} 0 0,0 {cx - r * 0.15:.1f},{cy - r * 0.98:.1f} Z" '
            f'fill="{C_MINT_BG}" opacity="0.65"/>'
        )
    # Draw smooth geodesic arcs between consecutive trajectory nodes
    for a, b in zip(pts[:-1], pts[1:]):
        out.append(f'<line x1="{cx + a[0]:.1f}" y1="{cy + a[1]:.1f}" x2="{cx + b[0]:.1f}" y2="{cy + b[1]:.1f}" stroke="{C_EDGE_CLEAN}" stroke-width="1.25" opacity="0.7"/>')
    # Draw soft pairwise vMF probability arcs from focus node pts[2]
    fx, fy = cx + pts[2][0], cy + pts[2][1]
    for j in (1, 3, 4):
        tx, ty = cx + pts[j][0], cy + pts[j][1]
        out.append(
            f'<line x1="{fx:.1f}" y1="{fy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
            f'stroke="{C_BLUE_DARK}" stroke-width="1.35" stroke-dasharray="3 2" opacity="0.75"/>'
        )
    for dx, dy, fc in pts:
        out.append(f'<circle cx="{cx + dx:.1f}" cy="{cy + dy:.1f}" r="5.6" fill="{fc}" stroke="{C_INK}" stroke-width="1.15"/>')
    return "\n".join(out)


def build_panel_b() -> str:
    parts = ['<g id="panel-b-vmf-and-basal">']
    parts.append(_rect(20, 384, 718, 594, rx=20, fill="#FFFFFF", stroke=C_INK, sw=1.8, dash="10 6"))
    parts.append(_badge(48, 366, 566, 36, "(b) Graph-Free Spherical vMF-KL & Exact Basal Separation"))

    # =========================================================================
    # Top Half: Graph-Free Spherical vMF-KL Geometry (y = 420 .. 678)
    # =========================================================================
    parts.append('<g id="b-top-vmf-kl">')
    parts.append(_rect(46, 420, 666, 258, rx=14, fill=C_BLUE_BG, stroke=C_BLUE_BD, sw=1.5))
    parts.append(_t(379, 446, "1. Graph-Free Spherical Probability Alignment (Mini-Batch vMF-KL)", size=16.6, weight="700", fill=C_BLUE_DARK))

    # Left sphere: Centered Expression Unit Sphere S^{G-1}
    pts_x = [(-38, 12, C_ROSE_NODE), (-18, 4, C_ROSE_NODE), (0, -2, C_AMBER_CELL), (22, -24, "#82AAD9"), (40, -34, "#82AAD9"), (24, 18, "#6EC2B5"), (42, 28, "#6EC2B5")]
    parts.append(_draw_unit_sphere(178, 536, 62, pts_x, nonneg_orthant=False))
    parts.append(_t(178, 616, f"Centered Expression  {_bi('x')}{_sub('i', 2.8, '70%', True)} &#8712; S{_sup('G&#8722;1', -5.2, '66%', True)}", size=14.4, fill=C_SUB))
    parts.append(_hat_over(213.5, 603.5, w=6.8, sw=1.15, color=C_SUB))
    parts.append(_t(178, 642, f"{_i('P')}{_sub('j|i', 3.0, '68%', True)} = softmax{_sub('j&#8800;i', 3.0, '62%', True)}({_i('&#964;')} {_bi('x')}{_sub('i', 2.6, '66%', True)}{_sup('&#8868;', -4.8, '64%')}{_bi('x')}{_sub('j', 2.6, '66%', True)})", size=14.4, weight="700", fill=C_INK))
    parts.append(_hat_over(220.5, 629.5, w=6.6, sw=1.1))
    parts.append(_hat_over(241.5, 629.5, w=6.6, sw=1.1))

    # Right sphere: Non-Negative Program Sphere S_+^{K-1}
    pts_u = [(-34, 8, C_ROSE_NODE), (-16, 2, C_ROSE_NODE), (2, -4, C_AMBER_CELL), (20, -26, "#82AAD9"), (36, -38, "#82AAD9"), (26, 16, "#6EC2B5"), (40, 26, "#6EC2B5")]
    parts.append(_draw_unit_sphere(580, 536, 62, pts_u, nonneg_orthant=True))
    norm_l = '|<tspan dx="-0.4">|</tspan>'
    parts.append(_t(580, 616, f"Program Direction  {_bi('u')}{_sub('i', 2.8, '70%', True)} = {_bi('c')}{_sub('i', 2.8, '70%', True)} / {norm_l}{_bi('c')}{_sub('i', 2.8, '70%', True)}{norm_l}{_sub('2', 2.8, '66%')}", size=14.4, fill=C_SUB))
    parts.append(_t(580, 642, f"{_i('Q')}{_sub('j|i', 3.0, '68%', True)} = softmax{_sub('j&#8800;i', 3.0, '62%', True)}({_i('&#964;')} {_bi('u')}{_sub('i', 2.6, '66%', True)}{_sup('&#8868;', -4.8, '64%')}{_bi('u')}{_sub('j', 2.6, '66%', True)})", size=14.4, weight="700", fill=C_INK))

    # Center KL Divergence Box linking P and Q
    parts.append(_arrow(254, 536, 300, 536, color=C_BLUE_DARK, sw=1.65, marker="arrow-blue"))
    parts.append(_arrow(504, 536, 458, 536, color=C_BLUE_DARK, sw=1.65, marker="arrow-blue"))
    parts.append(_rect(306, 496, 146, 80, rx=11, fill="#FFFFFF", stroke=C_BLUE_DARK, sw=1.6))
    parts.append(_t(379, 524, f"min  {_i('D')}{_sub('KL', 3.0, '68%')}({_i('P')} &#8214; {_i('Q')})", size=16.2, weight="700", fill=C_BLUE_DARK))
    parts.append(_t(379, 548, "No kNN graph", size=13.8, fill=C_SUB))
    parts.append(_t(379, 566, "No kernel bandwidth", size=13.8, fill=C_SUB))

    parts.append(_t(379, 667, "Single-term probability alignment preserves local neighborhoods and global partition geometry", size=13.6, style="italic", fill=C_SUB))
    parts.append("</g>")

    # =========================================================================
    # Bottom Half: Parameter-Free Dispersion & Closed-Form Basal (y = 702 .. 958)
    # =========================================================================
    cw, ch = 294, 256
    xL, xR, yB = 46, 418, 702

    # Bottom-Left: Direct Relative Dispersion r_g (NO graph smoothing!)
    parts.append('<g id="b-bottom-dispersion">')
    parts.append(_rect(xL, yB, cw, ch, rx=14, fill=C_AMBER_BG, stroke=C_AMBER_BD, sw=1.5))
    parts.append(_t(xL + cw / 2, yB + 27, f"2. Direct Relative Dispersion ({_i('r')}{_sub('g', 3.2, '70%', True)})", size=16.0, weight="700"))

    sx0, stw, sth = xL + 28, 19.8, 22.0
    sy1 = yB + 62
    parts.append(_t(xL + cw / 2, sy1 - 8, f"Constitutive / Low-CV  ({_i('r')}{_sub('g', 2.8, '70%', True)} &#8810; 1)", size=14.2, weight="700", fill=C_AMBER_DARK))
    hk_shades = ["#F6C080", "#F8CA92", "#F5BC78", "#F7C588", "#F6C282", "#F8CA92", "#F5BE7A", "#F7C486", "#F6C080", "#F8C990", "#F5BC78", "#F7C588"]
    for idx, fc in enumerate(hk_shades):
        parts.append(f'<rect x="{sx0 + idx * stw:.1f}" y="{sy1}" width="{stw:.1f}" height="{sth}" fill="{fc}" stroke="#9C6B3B" stroke-width="0.7"/>')
    parts.append(f'<rect x="{sx0:.1f}" y="{sy1}" width="{12 * stw:.1f}" height="{sth}" fill="none" stroke="{C_INK}" stroke-width="1.2"/>')

    sy2 = yB + 124
    parts.append(_t(xL + cw / 2, sy2 - 8, f"Dynamic Marker Gene  ({_i('r')}{_sub('g', 2.8, '70%', True)} &#8811; 1)", size=14.4, weight="700", fill=C_TEAL_DARK))
    mk_shades = ["#FFFFFF", "#FFFFFF", "#F8FCFB", "#FFFFFF", "#FFFFFF", "#FFFFFF", "#E6F4F1", "#85CDC1", "#2F9689", "#74C4B7", "#F2FAF8", "#FFFFFF"]
    for idx, fc in enumerate(mk_shades):
        parts.append(f'<rect x="{sx0 + idx * stw:.1f}" y="{sy2}" width="{stw:.1f}" height="{sth}" fill="{fc}" stroke="#5C857F" stroke-width="0.7"/>')
    parts.append(f'<rect x="{sx0:.1f}" y="{sy2}" width="{12 * stw:.1f}" height="{sth}" fill="none" stroke="{C_INK}" stroke-width="1.2"/>')
    parts.append(_t(xL + cw / 2, sy2 + sth + 16, "computed directly on training X (zero graph)", size=13.0, style="italic", fill=C_SUB))

    fy3 = yB + ch - 30
    parts.append(_t(152, fy3 + 5, f"{_i('r')}{_sub('g', 3.2, '70%', True)} =", size=16.5, anchor="end"))
    parts.append(f'<line x1="160" y1="{fy3}" x2="296" y2="{fy3}" stroke="{C_INK}" stroke-width="1.15"/>')
    parts.append(_t(228, fy3 - 5.5, f"CV({_bi('X')}{_sub(':,g', 2.8, '70%', True)})", size=14.4))
    parts.append(_t(228, fy3 + 16.0, f"median{_sub('j', 2.6, '70%', True)} CV({_bi('X')}{_sub(':,j', 2.6, '70%', True)})", size=14.0))
    parts.append("</g>")

    # Horizontal arrow Step 2 -> Step 3
    parts.append(_arrow(xL + cw + 4, yB + ch / 2, xR - 6, yB + ch / 2, sw=1.7))
    parts.append(_t((xL + cw + xR) / 2, yB + ch / 2 - 22, "Exact", size=14.0))
    parts.append(_t((xL + cw + xR) / 2, yB + ch / 2 - 6, "1-step", size=14.0))

    # Bottom-Right: Parameter-Free Closed-Form Ridge Basal
    parts.append('<g id="b-bottom-basal">')
    parts.append(_rect(xR, yB, cw, ch, rx=14, fill=C_MINT_BG, stroke=C_MINT_BD, sw=1.5))
    parts.append(_t(xR + cw / 2, yB + 27, "3. Parameter-Free Closed Basal", size=16.0, weight="700"))

    my4, cell4 = yB + 74, 13.0
    parts.append(_draw_matrix_grid(xR + 18, my4, cell4, 5, 5, _x_colors_5x5(True, True), "step4-mat-X"))
    parts.append(_t(xR + 50.5, my4 - 8, _bi("X"), size=15.5))
    parts.append(_t(xR + 97, my4 + 38, "&#8722;", size=21))
    parts.append(_draw_matrix_grid(xR + 112, my4, cell4, 5, 5, _x_colors_5x5(True, False), "step4-mat-basal"))
    parts.append(_t(xR + 144.5, my4 - 8, f"{_b('1')}{_sub('N', 2.8, '68%', True)}{_bi('b')}{_sup('&#8902;&#8868;', -5.0, '64%')}", size=14.8))
    parts.append(_arrow(xR + 181, my4 + 32.5, xR + 206, my4 + 32.5, sw=1.5))
    parts.append(_draw_matrix_grid(xR + 212, my4, cell4, 5, 5, _x_colors_5x5(False, True), "step4-mat-res"))
    parts.append(_t(xR + 244.5, my4 - 8, f"{_bi('CH')}", size=15.5))
    parts.append(_t(xR + 244.5, my4 + 81, "pure foreground", size=12.8, style="italic", fill=C_TEAL_DARK))

    fy4 = yB + ch - 30
    parts.append(_t(xR + 94, fy4 + 5, f"{_i('b')}{_sub('g', 3.5, '68%', True)}{_sup('&#8902;', -5.5, '68%')} =", size=16.2, anchor="end"))
    parts.append(f'<line x1="{xR + 102}" y1="{fy4}" x2="{xR + 266}" y2="{fy4}" stroke="{C_INK}" stroke-width="1.15"/>')
    parts.append(_t(xR + 184, fy4 - 6, f"[{_i('x')}{_sub('g', 2.8, '70%', True)} &#8722; ({_i('c')}{_bi('H')}){_sub('g', 2.8, '70%', True)}]{_sub('+', 2.8, '70%')}", size=14.6))
    parts.append(_bar_over(xR + 157.5, fy4 - 16.5, w=6.8, sw=1.15))
    parts.append(_bar_over(xR + 196.5, fy4 - 16.5, w=6.4, sw=1.15))
    parts.append(_t(xR + 184, fy4 + 17, f"1 + {_i('r')}{_sub('g', 3.0, '68%', True)}{_sup('2', -4.2, '66%')}", size=15.2))
    parts.append("</g>")

    parts.append("</g>")
    return "\n".join(parts)


def build_panel_c() -> str:
    parts = ['<g id="panel-c-prox-kkt-and-fit">']
    parts.append(_rect(764, 384, 716, 594, rx=20, fill="#FFFFFF", stroke=C_INK, sw=1.8, dash="10 6"))
    parts.append(_badge(792, 366, 594, 36, "(c) Prox-KKT Inductive Coding & Unified Alternating Fit"))

    bx, bw = 788, 668
    # Band 1: Linear Proposal
    parts.append('<g id="band1-linear-proposal">')
    parts.append(_rect(bx, 420, bw, 92, rx=13, fill=C_BLUE_BG, stroke="#698CB0", sw=1.45, dash="8 5"))
    parts.append(_t(bx + 18, 444, "Linear Proposal", size=17.0, weight="700", anchor="start", fill=C_BLUE_DARK))

    ym1 = 474
    parts.append(_rect(828, ym1 - 22, 92, 44, rx=8, fill="#FFFFFF", stroke=C_INK, sw=1.4))
    parts.append(_t(874, ym1 + 5, f"{_bi('X')} ({_i('M')}&#215;{_i('G')})", size=16.0))
    parts.append(_arrow(920, ym1, 974, ym1, sw=1.6))

    parts.append(_rect(982, ym1 - 24, 186, 48, rx=8, fill="#FFFFFF", stroke=C_INK, sw=1.45))
    parts.append(_t(1075, ym1 - 2, f"Linear Encoder {_bi('W')}", size=16.0, weight="700"))
    parts.append(_t(1075, ym1 + 17, f"({_bi('W')} &#8800; {_bi('H')}{_sup('&#8868;', -5.0, '66%')}, {_bi('W')} &#8805; 0)", size=14.6, fill=C_SUB))
    parts.append(_arrow(1168, ym1, 1226, ym1, sw=1.6))

    parts.append(_rect(1234, ym1 - 22, 166, 44, rx=8, fill="#FFFFFF", stroke=C_BLUE_DARK, sw=1.55))
    parts.append(_t(1317, ym1 + 6, f"{_bi('C')}{_sup('(0)', -5.8, '68%')} = {_bi('XW')}", size=17.0, weight="700", fill=C_BLUE_DARK))
    parts.append("</g>")

    # Band 2: Prox-KKT Unrolled Block
    parts.append('<g id="band2-prox-kkt-circuit">')
    parts.append(_rect(bx, 534, bw, 224, rx=13, fill=C_BLUE_BG, stroke="#698CB0", sw=1.45, dash="8 5"))
    parts.append(_t(bx + 18, 560, f"Prox-KKT Unrolled Block  ({_i('t')} = 1, &#8230;, {_i('T')})", size=17.0, weight="700", anchor="start", fill=C_BLUE_DARK))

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

    parts.append(_rect(812, 602, 84, 44, rx=8, fill="#FFFFFF", stroke=C_INK, sw=1.45))
    parts.append(_t(854, 630, f"{_bi('C')}{_sup('(t&#8722;1)', -5.8, '66%', True)}", size=17.0))

    parts.append(_rect(976, 580, 316, 40, rx=8, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.4))
    parts.append(_t(1134, 606, f"{_bi('XH')}{_sup('&#8868;', -5.5, '68%')} + &#947; {_bi('C')}{_sup('(0)', -5.5, '68%')}", size=16.5))

    parts.append(_rect(976, 636, 316, 42, rx=8, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.4))
    parts.append(
        _t(
            1134,
            663,
            f"{_bi('C')}{_sup('(t&#8722;1)', -5.5, '65%', True)}({_bi('HH')}{_sup('&#8868;', -5.5, '65%')} + &#947;{_bi('I')}{_sub('K', 2.8, '65%', True)}) + {_b('1')}{_sub('M', 2.8, '65%', True)}{_bi('b')}{_sup('&#8868;', -5.5, '65%')}{_bi('H')}{_sup('&#8868;', -5.5, '65%')}",
            size=15.0,
        )
    )

    parts.append(
        f'<path d="M 896,624 L 930,624 L 930,657 L 970,657" '
        f'fill="none" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(f'<path d="M 1292,600 L 1332,600 L 1332,610" fill="none" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'<path d="M 1292,657 L 1332,657 L 1332,648" fill="none" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'<circle cx="1332" cy="629" r="14" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.5"/>')
    parts.append(_t(1332, 635, "&#247;", size=20.0, weight="700"))

    parts.append(_arrow(1332, 643, 1332, 684, sw=1.55))
    parts.append(
        f'<path d="M 854,646 L 854,704 L 1312,704" '
        f'fill="none" stroke="{C_INK}" stroke-width="1.55" marker-end="url(#arrow-dark)"/>'
    )
    parts.append(f'<circle cx="1332" cy="704" r="14" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.5"/>')
    parts.append(_t(1332, 710, "&#8857;", size=19.0, weight="700"))

    parts.append(_arrow(1346, 704, 1372, 704, sw=1.55))
    parts.append(_rect(1378, 682, 62, 44, rx=8, fill="#FFFFFF", stroke=C_BLUE_DARK, sw=1.55))
    parts.append(_t(1409, 710, f"{_bi('C')}{_sup('(t)', -5.8, '68%', True)}", size=17.0, weight="700", fill=C_BLUE_DARK))

    parts.append(
        f'<path d="M 1409,726 L 1409,742 L 832,742 L 832,652" '
        f'fill="none" stroke="{C_BLUE_DARK}" stroke-width="1.55" stroke-dasharray="5 3" marker-end="url(#arrow-blue)"/>'
    )
    parts.append(_rect(998, 729, 252, 24, rx=7, fill="#FFFFFF", stroke=C_BLUE_BD, sw=1.15))
    parts.append(_t(1124, 746, f"Repeat {_i('T')} = 4 steps &#8594; {_bi('C')}({_bi('W')}; {_bi('H')}, {_bi('b')})", size=14.4, weight="700", fill=C_BLUE_DARK))
    parts.append("</g>")

    # Band 3: Single Unified Alternating Loop (Zero Warmup, Zero Schedule)
    parts.append('<g id="band3-alternating-updates">')
    parts.append(_rect(bx, 776, bw, 182, rx=13, fill=C_MINT_BG, stroke="#75A892", sw=1.45, dash="8 5"))
    parts.append(_t(bx + 18, 801, "Unified Alternating Loop (Zero Warmup / Freeze)", size=16.6, weight="700", anchor="start", fill=C_TEAL_DARK))

    parts.append(_arrow(1124, 758, 1124, 809, sw=1.6))

    # Card 1: Encoder W (Adam)
    c1x, c1y, c1w, c1h = 824, 814, 596, 56
    parts.append(_rect(c1x, c1y, c1w, c1h, rx=9, fill="#FFFFFF", stroke=C_INK, sw=1.4))
    parts.append(_t(c1x + 18, c1y + 34, f"Encoder {_bi('W')} (Adam):", size=15.8, weight="700", anchor="start"))
    parts.append(
        _t(
            1178,
            c1y + 34,
            f"{_i('L')}{_sub('rec', 3.0, '68%')} + &#955; {_i('D')}{_sub('KL', 3.0, '68%')}({_i('P')}{_sub('vMF', 2.8, '64%')}({_bi('X')}) &#8214; {_i('Q')}{_sub('vMF', 2.8, '64%')}({_bi('U')}))",
            size=15.6,
            anchor="middle",
        )
    )
    parts.append(_hat_over(1202.0, c1y + 19.8, w=7.6, sw=1.2))
    parts.append(_t(1406, c1y + 34, f"({_bi('W')} &#8805; 0)", size=14.6, fill=C_SUB, anchor="end"))

    parts.append(_arrow(1096, c1y + c1h + 2, 1096, c1y + c1h + 20, sw=1.55))
    parts.append(_arrow(1148, c1y + c1h + 20, 1148, c1y + c1h + 2, sw=1.55))

    # Card 2: Self-Normalizing Stiefel H & Exact Basal b*
    c2x, c2y, c2w, c2h = 824, c1y + c1h + 23, 596, 52
    parts.append(_rect(c2x, c2y, c2w, c2h, rx=9, fill="#FFFFFF", stroke=C_INK, sw=1.4))
    parts.append(_t(c2x + 18, c2y + 32, f"Stiefel {_bi('H')} &amp; Basal {_bi('b')}{_sup('&#8902;', -5.0, '72%')}:", size=15.6, weight="700", anchor="start"))
    norm_l2 = '|<tspan dx="-0.4">|</tspan>'
    parts.append(
        _t(
            1406,
            c2y + 32,
            f"Self-norm {norm_l2}{_bi('HH')}{_sup('&#8868;', -4.8, '66%')} &#8722; {_bi('I')}{_sub('K', 2.6, '66%', True)}{norm_l2}{_sub('F', 3.0, '64%')}{_sup('2', -4.8, '64%')} (&#946;)  +  Exact {_bi('b')}{_sup('&#8902;', -4.8, '68%')} (1 + {_i('r')}{_sub('g', 2.6, '64%', True)}{_sup('2', -4.2, '64%')})",
            size=14.4,
            fill=C_SUB,
            anchor="end",
        )
    )
    parts.append("</g>")

    parts.append("</g>")
    return "\n".join(parts)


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
