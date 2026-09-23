#!/usr/bin/env python
"""Generate the doped-spectra workflow figure.

Deliberately a continuation of ``doped``'s own workflow figure: the same
hexagon/arrow visual language and the same left-to-right stage flow, picking
up exactly where that one stops (relaxed bulk + defect supercells) and
carrying on to a spectrum that can be put next to an experiment.

Everything is drawn as vector SVG; the only raster element is the package
logo, embedded as a base64 data URI so the SVG is self-contained.

    python scripts/workflow_figure.py            # -> assets/workflow.svg (+ .png)
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import subprocess
from pathlib import Path

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
# The four stage hues are doped's own (so the two figures read as one
# sequence); the ink and the data colours are this package's house style
# (_spectra_style.PALETTE).
PINK = "#EFA3C3"
PURPLE = "#A98FD4"
CYAN = "#4FC3E7"
TEAL = "#85CFBE"

INK = "#16243C"  # logo navy -- headings
BODY = "#2C3E50"  # bullet text
MUTED = "#7A8894"  # captions, axis labels

BLUE = "#0072B2"  # PALETTE["blue"] -- bulk / reference data
VERMILION = "#D55E00"  # PALETTE["vermilion"] -- defect data
GREY = "#7A8288"
GRID = "#D9DEE5"
LATTICE = "#B3506F"

FONT = "Montserrat, 'DejaVu Sans', 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrains Mono', 'DejaVu Sans Mono', Menlo, monospace"

W, H = 1840, 690

out: list[str] = []


def add(s: str) -> None:
    out.append(s)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def hexagon(cx: float, cy: float, w: float, h: float, colour: str, sw: float = 6.0) -> None:
    """A doped-style hexagon: flat top and bottom, points left and right."""
    dx, dy = w / 2.0, h / 2.0
    inset = w * 0.25
    pts = [
        (cx - dx, cy),
        (cx - dx + inset, cy - dy),
        (cx + dx - inset, cy - dy),
        (cx + dx, cy),
        (cx + dx - inset, cy + dy),
        (cx - dx + inset, cy + dy),
    ]
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    add(
        f'<polygon points="{d}" fill="none" stroke="{colour}" stroke-width="{sw}" '
        f'stroke-linejoin="round"/>'
    )


def arrow(points: list[tuple[float, float]], colour: str, width: float = 15.0,
          head: float = 26.0) -> None:
    """A thick banded arrow with a solid triangular head, doped-style."""
    (x0, y0), (x1, y1) = points[-2], points[-1]
    ang = math.atan2(y1 - y0, x1 - x0)
    # stop the shaft short of the head so the join stays crisp
    sx, sy = x1 - head * 0.78 * math.cos(ang), y1 - head * 0.78 * math.sin(ang)
    shaft = list(points[:-1]) + [(sx, sy)]
    d = " ".join(
        ("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(shaft)
    )
    add(
        f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="butt"/>'
    )
    hw = head * 0.62
    tip = (x1, y1)
    left = (x1 - head * math.cos(ang) - hw * math.sin(ang),
            y1 - head * math.sin(ang) + hw * math.cos(ang))
    right = (x1 - head * math.cos(ang) + hw * math.sin(ang),
             y1 - head * math.sin(ang) - hw * math.cos(ang))
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (tip, left, right))
    add(f'<polygon points="{pts}" fill="{colour}"/>')


def text(x: float, y: float, s: str, size: float = 18, colour: str = BODY,
         weight: str = "400", anchor: str = "start", family: str = FONT,
         opacity: float = 1.0, spacing: float = 0.0) -> None:
    add(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" fill="{colour}" text-anchor="{anchor}" '
        f'opacity="{opacity}" letter-spacing="{spacing}">{esc(s)}</text>'
    )


def stage(cx: float, cy: float, colour: str, title: str, bullets: list[str],
          text_x: float, title_y: float) -> None:
    hexagon(cx, cy, 340, 340, colour)
    text(text_x, title_y, title, size=25, colour=INK, weight="700")
    y = title_y + 42
    for b in bullets:
        add(f'<circle cx="{text_x + 4:.1f}" cy="{y - 6:.1f}" r="2.8" fill="{BODY}"/>')
        for i, line in enumerate(b.split("\n")):
            text(text_x + 17, y + i * 22, line, size=17.5, colour=BODY)
        y += 28 + 22 * (b.count("\n"))


# --------------------------------------------------------------------------
# Mini-plot helpers
# --------------------------------------------------------------------------
def gaussian(x: float, x0: float, fwhm: float) -> float:
    sigma = fwhm / (2 * math.sqrt(2 * math.log(2)))
    return math.exp(-((x - x0) ** 2) / (2 * sigma**2))


def polyline(pts: list[tuple[float, float]], colour: str, width: float = 2.0,
             dash: str | None = None, opacity: float = 1.0) -> None:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    add(
        f'<polyline points="{d}" fill="none" stroke="{colour}" stroke-width="{width}" '
        f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}"{extra}/>'
    )


def axes(x0: float, y0: float, w: float, h: float) -> None:
    """L-shaped spines, house style (top/right off, thin, charcoal)."""
    add(
        f'<path d="M{x0:.1f},{y0 - h:.1f} L{x0:.1f},{y0:.1f} L{x0 + w:.1f},{y0:.1f}" '
        f'fill="none" stroke="{INK}" stroke-width="1.4" opacity="0.8"/>'
    )


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def build(logo_b64: str) -> str:
    out.clear()
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    )
    add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

    # ---------------------------------------------------------------- inflow
    text(14, 172, "from doped —", size=13.5, colour=MUTED, weight="600")
    text(14, 190, "relaxed supercells", size=13.5, colour=MUTED)
    arrow([(16, 215), (140, 215)], TEAL, width=14, head=24)

    # --------------------------------------------------------------- stage 1
    stage(
        310, 215, PINK, "Set Up Calculations",
        [
            "One command per technique",
            "VASP, FEFF or GPAW inputs",
            "Absorber and site selection",
            "Every INCAR tag written out",
            "Manifest: setup → parse",
        ],
        text_x=178, title_y=138,
    )
    arrow([(385, 372), (495, 445), (578, 445)], PINK)

    # ------------------------------------------------- techniques (fan-out)
    px, py, pw, ph = 498, 34, 224, 228
    add(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="#F6F9FB" '
        f'stroke="{GRID}" stroke-width="1.4"/>'
    )
    text(px + 16, py + 26, "Eight spectroscopies", size=15.5, colour=INK, weight="700")
    text(px + 16, py + 45, "one setup → parse → plot", size=12.5, colour=MUTED)

    def spark(x: float, y: float, kind: str) -> None:
        """A 34x13 thumbnail of what that technique's spectrum looks like."""
        w_, h_ = 34.0, 13.0
        if kind == "sticks2":  # IR
            for xx, hh in ((0.25, 1.0), (0.62, 0.45)):
                polyline([(x + xx * w_, y), (x + xx * w_, y - hh * h_)], INK, 2.0, opacity=0.75)
        elif kind == "sticks3":  # Raman
            for xx, hh in ((0.18, 0.38), (0.5, 1.0), (0.78, 0.25)):
                polyline([(x + xx * w_, y), (x + xx * w_, y - hh * h_)], INK, 2.0, opacity=0.75)
        elif kind == "narrow":  # NMR
            pts = [(x + t / 40 * w_, y - h_ * gaussian(t / 40, 0.45, 0.06)) for t in range(41)]
            polyline(pts, INK, 1.7, opacity=0.75)
        elif kind == "doublet":  # XPS
            pts = [
                (x + t / 40 * w_,
                 y - h_ * (0.95 * gaussian(t / 40, 0.38, 0.14) + 0.6 * gaussian(t / 40, 0.68, 0.14)))
                for t in range(41)
            ]
            polyline(pts, INK, 1.7, opacity=0.75)
        elif kind == "edge":  # XANES
            pts = []
            for t in range(41):
                u = t / 40
                step = 0.55 / (1 + math.exp(-(u - 0.38) / 0.045))
                pts.append((x + u * w_, y - h_ * (step + 0.45 * gaussian(u, 0.45, 0.1))))
            polyline(pts, INK, 1.7, opacity=0.75)
        elif kind == "chi":  # EXAFS
            pts = [
                (x + t / 40 * w_,
                 y - h_ * 0.5 - h_ * 0.42 * math.sin(t / 40 * 11) * math.exp(-t / 40 * 1.1))
                for t in range(41)
            ]
            polyline(pts, INK, 1.7, opacity=0.75)
        elif kind == "absorption":  # UV-Vis / EELS
            pts = []
            for t in range(41):
                u = t / 40
                pts.append((x + u * w_, y - h_ * min(1.0, max(0.0, (u - 0.3)) ** 0.6 * 1.5)))
            polyline(pts, INK, 1.7, opacity=0.75)
        elif kind == "dos":  # photoemission
            pts = [
                (x + t / 40 * w_,
                 y - h_ * (0.9 * gaussian(t / 40, 0.3, 0.2) + 0.5 * gaussian(t / 40, 0.72, 0.3)))
                for t in range(41)
            ]
            polyline(pts, INK, 1.7, opacity=0.75)
        elif kind == "broad":  # PL
            pts = [(x + t / 40 * w_, y - h_ * gaussian(t / 40, 0.5, 0.42)) for t in range(41)]
            polyline(pts, INK, 1.7, opacity=0.75)

    rows = [
        ("sticks2", "IR"),
        ("sticks3", "Raman"),
        ("narrow", "NMR"),
        ("doublet", "XPS"),
        ("edge", "XANES"),
        ("chi", "EXAFS"),
        ("absorption", "UV-Vis / EELS"),
        ("dos", "Photoemission"),
        ("broad", "Photoluminescence"),
    ]
    ry = py + 70
    for kind, label in rows:
        spark(px + 18, ry, kind)
        text(px + 62, ry, label, size=13.5, colour=BODY)
        ry += 17.4

    # --------------------------------------------------------------- stage 2
    stage(
        740, 445, PURPLE, "Run & Parse",
        [
            "Your cluster, your DFT",
            "OUTCAR, xmu.dat, .gpw",
            "One Spectrum per technique",
            "Broadening and alignment",
        ],
        text_x=612, title_y=390,
    )
    arrow([(838, 352), (898, 215), (922, 215)], PURPLE)

    # --------------------------------------------------------------- stage 3
    stage(
        1090, 215, CYAN, "Bulk vs Defect",
        [
            "Difference windows, no tuning",
            "Peak → atom, peak → mode",
            "Shift vs distance to defect",
            "Symmetry breaking vs new lines",
        ],
        text_x=958, title_y=150,
    )
    arrow([(1172, 326), (1206, 376), (1244, 414)], CYAN)

    # --------------------------------------------------------------- stage 4
    stage(
        1400, 445, TEAL, "Report & Compare",
        [
            "Every technique in one pass",
            "Figures + summary.md",
            "One house style throughout",
            "Bulk and defect side by side",
        ],
        text_x=1272, title_y=390,
    )
    text(1512, 232, "Meet", size=19, colour=INK, weight="600", anchor="end")
    text(1512, 256, "experiment", size=19, colour=INK, weight="600", anchor="end")
    arrow([(1512, 320), (1586, 212), (1600, 194)], TEAL)

    # ------------------------------------------------ inset: bulk vs defect
    ix, iy, iw, ih = 962, 596, 196, 118
    text(ix - 4, iy - ih - 34, "bulk vs defect, same window", size=13, colour=INK, weight="600")
    axes(ix, iy, iw + 16, ih + 10)

    def curve(peaks: list[tuple[float, float, float]], colour: str, width: float = 2.2,
              opacity: float = 1.0) -> None:
        pts = []
        for t in range(161):
            u = 120 + t / 160 * 80  # cm^-1
            v = sum(a * gaussian(u, c, f) for c, a, f in peaks)
            pts.append((ix + (u - 120) / 80 * iw, iy - v * ih))
        polyline(pts, colour, width, opacity=opacity)

    curve([(139.3, 0.95, 7.0)], BLUE)
    curve([(139.3, 0.34, 9.0), (153.6, 0.86, 6.0), (168.0, 0.16, 8.0)], VERMILION)
    # peak annotations
    polyline([(ix + (153.6 - 120) / 80 * iw, iy - 0.92 * ih),
              (ix + (153.6 - 120) / 80 * iw, iy - 1.06 * ih)], MUTED, 1.0, dash="3 3")
    text(ix + (153.6 - 120) / 80 * iw + 4, iy - 1.09 * ih, "Te–Te dimer", size=11.5, colour=MUTED)
    add(f'<rect x="{ix + iw - 58:.1f}" y="{iy - ih + 34:.1f}" width="9" height="2.4" fill="{BLUE}"/>')
    text(ix + iw - 45, iy - ih + 39, "bulk", size=11, colour=MUTED)
    add(f'<rect x="{ix + iw - 58:.1f}" y="{iy - ih + 52:.1f}" width="9" height="2.4" fill="{VERMILION}"/>')
    text(ix + iw - 45, iy - ih + 57, "defect", size=11, colour=MUTED)
    text(ix + iw / 2 + 8, iy + 20, "wavenumber (cm⁻¹)", size=11.5, colour=MUTED, anchor="middle")
    add(
        f'<text x="{ix - 12:.1f}" y="{iy - ih / 2:.1f}" font-family="{FONT}" font-size="11.5" '
        f'fill="{MUTED}" text-anchor="middle" transform="rotate(-90 {ix - 12:.1f} {iy - ih / 2:.1f})">'
        f'intensity</text>'
    )

    # ------------------------------------------- inset: shift vs distance
    sx, sy, sw_, sh = 1310, 186, 186, 104
    text(sx - 6, sy - sh - 36, "core-level shift vs distance", size=13, colour=INK, weight="600")
    add(
        f'<rect x="{sx:.1f}" y="{sy - sh * 0.52:.1f}" width="{sw_ + 14:.1f}" height="{sh * 0.1:.1f}" '
        f'fill="{TEAL}" opacity="0.22"/>'
    )
    axes(sx, sy, sw_ + 14, sh)
    polyline([(sx, sy - sh * 0.47), (sx + sw_ + 14, sy - sh * 0.47)], GREY, 1.0, dash="4 4")
    far = [(4.6, 0.04), (5.1, -0.03), (5.6, 0.02), (6.2, -0.05), (6.6, 0.03),
           (7.1, -0.02), (7.6, 0.01), (8.2, -0.03), (8.8, 0.02)]

    def sxy(d: float, s: float) -> tuple[float, float]:
        return sx + (d - 2.4) / 7.0 * sw_, sy - sh * (0.47 + s / 0.7 * 0.45)

    for d, s in far:
        x_, y_ = sxy(d, s)
        add(f'<circle cx="{x_:.1f}" cy="{y_:.1f}" r="3.2" fill="{GREY}" opacity="0.75"/>')
    for d, s in ((2.9, 0.53), (3.0, -0.47)):
        x_, y_ = sxy(d, s)
        add(f'<circle cx="{x_:.1f}" cy="{y_:.1f}" r="4.6" fill="{VERMILION}"/>')
    x_, y_ = sxy(2.9, 0.53)
    text(x_ + 9, y_ - 2, "+0.53 eV", size=11.5, colour=VERMILION, weight="600")
    x_, y_ = sxy(3.0, -0.47)
    text(x_ + 9, y_ + 12, "−0.47 eV", size=11.5, colour=VERMILION, weight="600")
    text(sx + sw_ + 10, sy - sh * 0.47 - 7, "bulk-like", size=11, colour=MUTED, anchor="end")
    text(sx + sw_ / 2 + 7, sy + 20, "distance from defect (Å)", size=11.5, colour=MUTED,
         anchor="middle")
    add(
        f'<text x="{sx - 12:.1f}" y="{sy - sh / 2:.1f}" font-family="{FONT}" font-size="11.5" '
        f'fill="{MUTED}" text-anchor="middle" transform="rotate(-90 {sx - 12:.1f} {sy - sh / 2:.1f})">'
        f'shift</text>'
    )

    # -------------------------------------------------- faded lattice motif
    lat_cx, lat_cy = 236, 482
    add('<g opacity="0.95">')
    spacing = 44
    # the vacant site, and the two neighbours that relax into a dimer
    vacancy = (0, 0)
    dimer_sites = {(0, -1), (1, -1)}
    special = {vacancy} | dimer_sites
    for i in range(-4, 5):
        for j in range(-2, 3):
            x_ = lat_cx + i * spacing
            y_ = lat_cy + j * spacing
            r = math.hypot(i / 4.2, j / 2.6)
            op = max(0.0, 0.85 * (1 - r**1.5))
            if op <= 0.02 or (i, j) in special:
                continue
            # bonds to the right / down neighbour, faded the same way
            for di, dj in ((1, 0), (0, 1)):
                ni, nj = i + di, j + dj
                if ni > 4 or nj > 2 or (ni, nj) in special:
                    continue
                r2 = math.hypot(ni / 4.2, nj / 2.6)
                op2 = max(0.0, 0.85 * (1 - r2**1.5))
                if op2 <= 0.02:
                    continue
                polyline(
                    [(x_, y_), (lat_cx + ni * spacing, lat_cy + nj * spacing)],
                    LATTICE, 2.0, opacity=min(op, op2) * 0.55,
                )
            add(f'<circle cx="{x_:.1f}" cy="{y_:.1f}" r="6.5" fill="{LATTICE}" opacity="{op:.2f}"/>')
    add(
        f'<circle cx="{lat_cx:.1f}" cy="{lat_cy:.1f}" r="10" fill="none" stroke="{LATTICE}" '
        f'stroke-width="2" stroke-dasharray="4 4" opacity="0.85"/>'
    )
    # the pair pulled off their lattice sites and towards each other
    mid = lat_cx + spacing / 2
    d1 = (mid - 12, lat_cy - spacing)
    d2 = (mid + 12, lat_cy - spacing)
    polyline([d1, d2], INK, 3.2, opacity=0.92)
    for cxx, cyy in (d1, d2):
        add(f'<circle cx="{cxx:.1f}" cy="{cyy:.1f}" r="8" fill="{INK}" opacity="0.92"/>')
    add("</g>")
    text(100, 596, "one defect — every technique it shows up in", size=13.5, colour=MUTED)

    # ------------------------------------------------------------ CLI strip
    cx0, cy0, cw, ch = 96, 614, 372, 42
    add(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="9" fill="{INK}"/>')
    for k, colour in enumerate(("#F4736A", "#F5BF4F", "#66C17E")):
        add(f'<circle cx="{cx0 + 18 + k * 15:.1f}" cy="{cy0 + 21:.1f}" r="4.4" fill="{colour}"/>')
    text(cx0 + 74, cy0 + 27, "spec xps setup · parse · plot", size=16, colour="#E8EAED",
         family=MONO)

    # ---------------------------------------------------------------- logo
    lw = 232
    lh = lw * 941 / 1672
    add(
        f'<image x="{1596}" y="{78}" width="{lw:.1f}" height="{lh:.1f}" '
        f'xlink:href="data:image/png;base64,{logo_b64}"/>'
    )

    # ------------------------------------------------- what comes out of it
    rx0, ry0, rw, rh = 1600, 292, 206, 228
    add(
        f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="10" fill="#ffffff" '
        f'stroke="{GRID}" stroke-width="1.6"/>'
    )
    text(rx0 + 16, ry0 + 26, "summary.md", size=13, colour=INK, weight="600", family=MONO)
    polyline([(rx0 + 16, ry0 + 38), (rx0 + rw - 16, ry0 + 38)], GRID, 1.4)
    rows_out = [
        ("IR", "8.76 → 8.08"),
        ("Raman", "153.6 cm⁻¹"),
        ("XPS", "+0.53 / −0.47 eV"),
        ("NMR", "~42,000 ppm"),
        ("Photoemission", "gap state"),
    ]
    yy = ry0 + 66
    for label, value in rows_out:
        text(rx0 + 16, yy, label, size=12, colour=INK, weight="600")
        text(rx0 + rw - 16, yy, value, size=12, colour=MUTED, anchor="end")
        yy += 28
    add(
        f'<text x="{rx0 + 16}" y="{ry0 + rh - 16}" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}">v<tspan baseline-shift="sub" font-size="8">Cd</tspan>'
        f'<tspan baseline-shift="super" font-size="8">0</tspan> in CdTe, one command</text>'
    )

    # -------------------------------------------------------------- badges
    right = 1806
    by = 596
    add(f'<rect x="{right - 174}" y="{by}" width="118" height="26" rx="4" fill="{INK}"/>')
    add(f'<rect x="{right - 56}" y="{by}" width="56" height="26" rx="4" fill="{BLUE}"/>')
    text(right - 115, by + 18, "Open Source", size=12.5, colour="#ffffff", anchor="middle",
         weight="600")
    text(right - 28, by + 18, "MIT", size=12.5, colour="#ffffff", anchor="middle", weight="600")
    add(f'<rect x="{right - 214}" y="{by + 34}" width="92" height="26" rx="4" fill="{INK}"/>')
    add(f'<rect x="{right - 122}" y="{by + 34}" width="122" height="26" rx="4" fill="{TEAL}"/>')
    text(right - 168, by + 52, "BUILT ON", size=12, colour="#ffffff", anchor="middle", weight="600")
    text(right - 61, by + 52, "VASP · FEFF · GPAW", size=10.5, colour=INK, anchor="middle",
         weight="700")

    add("</svg>")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logo", default="assets/logo.png")
    ap.add_argument("--out", default="assets/workflow.svg")
    ap.add_argument("--png", action="store_true", help="also render a PNG with inkscape")
    args = ap.parse_args()

    logo_path = Path(args.logo)
    data = logo_path.read_bytes()
    try:  # keep the embedded copy small; the figure only needs ~470 px of it
        from PIL import Image

        im = Image.open(io.BytesIO(data))
        im.thumbnail((560, 560), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
    except Exception:  # pragma: no cover - Pillow missing: embed the original
        pass

    svg = build(base64.b64encode(data).decode("ascii"))
    out_path = Path(args.out)
    out_path.write_text(svg, encoding="utf-8")
    print(f"wrote {out_path} ({len(svg) / 1024:.0f} kB)")

    if args.png:
        png = out_path.with_suffix(".png")
        subprocess.run(
            ["inkscape", str(out_path), f"--export-filename={png}", "--export-dpi=192"],
            check=True, capture_output=True,
        )
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
