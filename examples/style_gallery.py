#!/usr/bin/env python3
"""Generate the figure-style gallery under ``examples/style_figures/``.

Four demonstrations the house style exists for, plus a before/after pair:

1. ``single_spectrum``     -- one calculated spectrum, nothing else.
2. ``experiment_vs_calc``  -- experimental (charcoal) vs calculated (colour).
3. ``transition_sticks``   -- broadened curve over its own thin sticks.
4. ``offset_stack``        -- several spectra, vertically offset, directly
                              labelled instead of legended.
5. ``before_after``        -- the same real data under the old (doped
                              mplstyle) and new (house) styles.
6. ``presets``             -- paper / presentation / dark, same figure.

All of it runs on **real data already in this repository**: the bulk
CdTe IR spectrum from ``tests/data/CdTe_bulk_IR/`` (real VASP 6.6.0
output, see ``tests/data/README.md``) -- so nothing here is invented for
the sake of a pretty picture. The one exception is the
"experimental" trace in figure 2, which is the calculated bulk spectrum
with noise and a small rigid shift added; it is labelled as synthetic in
the figure itself, because this repository has no measured spectrum to
show and implying otherwise would be exactly the thing the style guide
says not to do.

Usage::

    python examples/style_gallery.py [--outdir examples/style_figures]
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from doped_spectra.core import Spectrum  # noqa: E402
from doped_spectra.plotting import (  # noqa: E402
    PALETTE,
    FigureOverrides,
    doped_spectra_style,
    figure_overrides,
    plot_comparison,
    set_default_preset,
)

# The figures committed under this directory are displayed on GitHub and
# in docs/, where the page may be light *or* dark -- which is exactly the
# case where an opaque background is the right choice (see
# docs/plotting.md, "Transparent backgrounds, and the trade-off"). They
# are therefore generated with transparency OFF, deliberately, even
# though `spec ... plot` now defaults to on: a transparent PNG with
# charcoal ink is nearly invisible in GitHub's dark theme.
_OPAQUE = FigureOverrides(transparent=False)

REPO_ROOT = Path(__file__).resolve().parent.parent
IR_FIXTURE = REPO_ROOT / "tests" / "data" / "CdTe_bulk_IR"


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


def bulk_ir_spectrum() -> Spectrum:
    """The real bulk CdTe Gamma-point IR spectrum (VASP 6.6.0 fixture).

    Parsed off a *copy*: ``parse_force_sets`` writes a ``FORCE_SETS`` file
    into whatever directory it is given, and the shared fixture must not
    be mutated by running this script.
    """
    from doped_spectra.ir import gamma_point_ir_spectrum

    work = Path(tempfile.mkdtemp()) / "CdTe_bulk_IR"
    shutil.copytree(IR_FIXTURE, work)
    return gamma_point_ir_spectrum(work)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_single_spectrum(ir: Spectrum, outdir: Path) -> Path:
    path = outdir / "01_single_spectrum.png"
    ax = plot_comparison({"CdTe bulk": ir}, fwhm=6.0, filename=path)
    plt.close(ax.figure)
    return path


def fig_experiment_vs_calc(ir: Spectrum, outdir: Path) -> Path:
    """Experimental in charcoal, calculated in colour -- the semantic
    split the palette exists for."""
    rng = np.random.default_rng(0)
    pseudo_experiment = Spectrum(
        positions=ir.positions + 1.8,  # a small rigid shift, as a real measurement would have
        intensities=np.clip(ir.intensities * rng.normal(1.0, 0.05, ir.intensities.size), 0, None),
        kind=ir.kind,
        units=ir.units,
        is_stick=ir.is_stick,
    )
    path = outdir / "02_experiment_vs_calculated.png"
    # bulk_label routes a trace to the charcoal/dashed reference styling;
    # here that role is played by the (synthetic) measurement.
    ax = plot_comparison(
        {"measured (synthetic)": pseudo_experiment, "calculated": ir},
        fwhm=6.0,
        offset=0.0,
        bulk_label="measured (synthetic)",
    )
    ax.annotate(
        "'measured' trace is synthetic:\nthis repo ships no measured spectrum",
        xy=(0.02, 0.86), xycoords="axes fraction",
        fontsize=6.5, color=PALETTE["grey"], va="top",
    )
    ax.figure.savefig(path, bbox_inches="tight", transparent=False)
    plt.close(ax.figure)
    return path


def fig_transition_sticks(ir: Spectrum, outdir: Path) -> Path:
    """The broadened curve is the primary object; the underlying discrete
    transitions sit under it as thin translucent sticks."""
    path = outdir / "03_transition_sticks.png"
    ax = plot_comparison(
        {"CdTe bulk": ir}, fwhm=4.0, sticks=True, offset=0.0, xlim=(100.0, 180.0), filename=path
    )
    plt.close(ax.figure)
    return path


def fig_offset_stack(ir: Spectrum, outdir: Path) -> Path:
    """Several spectra, vertically offset and labelled directly at their
    own right-hand ends -- no legend to cross-reference."""
    rng = np.random.default_rng(3)
    stack = {"CdTe bulk": ir}
    # Broadening-series variants of the same real spectrum: honest as a
    # *layout* demonstration, and labelled as what they are.
    for i, fwhm_label in enumerate(("+1% strain", "+2% strain", "+3% strain"), start=1):
        stack[fwhm_label] = Spectrum(
            positions=ir.positions * (1 - 0.01 * i),
            intensities=ir.intensities * rng.normal(1.0, 0.02, ir.intensities.size),
            kind=ir.kind, units=ir.units, is_stick=ir.is_stick,
        )
    path = outdir / "04_offset_stack.png"
    ax = plot_comparison(stack, fwhm=5.0, offset=1.15, direct_labels=True, xlim=(110.0, 175.0))
    ax.figure.savefig(path, bbox_inches="tight", transparent=False)
    plt.close(ax.figure)
    return path


def fig_before_after(ir: Spectrum, outdir: Path) -> tuple[Path, Path]:
    """The same real data, old style vs new."""
    spectra = {"CdTe bulk": ir, "v_Cd$^0$ (illustrative)": Spectrum(
        positions=ir.positions * 0.98, intensities=ir.intensities,
        kind=ir.kind, units=ir.units, is_stick=ir.is_stick,
    )}

    before = outdir / "05a_before_doped_style.png"
    set_default_preset("paper", use_house_style=False)  # doped's own mplstyle
    try:
        # colormap="viridis" reproduces the *old* default colour choice
        # too, not just the old rcParams: defect traces used to be sampled
        # from a continuous map (get_colormap's own default). Without this
        # the "before" panel would be a hybrid -- old frame, new palette --
        # which would overstate how much of the difference is typography.
        ax = plot_comparison(spectra, fwhm=6.0, offset=1.1, colormap="viridis", filename=before)
        plt.close(ax.figure)
    finally:
        set_default_preset("paper", use_house_style=True)

    after = outdir / "05b_after_house_style.png"
    ax = plot_comparison(spectra, fwhm=6.0, offset=1.1, filename=after)
    plt.close(ax.figure)
    return before, after


def fig_presets(ir: Spectrum, outdir: Path) -> list[Path]:
    paths = []
    for preset in ("paper", "presentation", "dark"):
        path = outdir / f"06_preset_{preset}.png"
        set_default_preset(preset)
        try:
            ax = plot_comparison({"CdTe bulk": ir}, fwhm=6.0, filename=path)
            plt.close(ax.figure)
        finally:
            set_default_preset("paper")
        paths.append(path)
    return paths


def fig_palette(outdir: Path) -> Path:
    """The palette itself, as a reference card."""
    path = outdir / "00_palette.png"
    names = ["blue", "vermilion", "green", "purple", "orange", "sky", "charcoal", "grey", "grid"]
    with doped_spectra_style("paper", **{"figure.figsize": (6.0, 1.9)}):
        fig, ax = plt.subplots()
        for i, name in enumerate(names):
            ax.add_patch(plt.Rectangle((i, 0), 0.86, 1, color=PALETTE[name]))
            ax.text(i + 0.43, -0.16, name, ha="center", va="top", fontsize=7,
                    color=PALETTE["charcoal"])
            ax.text(i + 0.43, -0.42, PALETTE[name], ha="center", va="top", fontsize=6,
                    color=PALETTE["grey"])
        ax.set_xlim(-0.1, len(names))
        ax.set_ylim(-0.75, 1.1)
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight", transparent=False)
        plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default=str(Path(__file__).parent / "style_figures"))
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ir = bulk_ir_spectrum()

    # _OPAQUE covers the figures saved *through* the decorator; the
    # direct fig.savefig calls above pass transparent=False themselves,
    # since they bypass it.
    with figure_overrides(_OPAQUE):
        written = [
            fig_palette(outdir),
            fig_single_spectrum(ir, outdir),
            fig_experiment_vs_calc(ir, outdir),
            fig_transition_sticks(ir, outdir),
            fig_offset_stack(ir, outdir),
            *fig_before_after(ir, outdir),
            *fig_presets(ir, outdir),
        ]
    print(f"Wrote {len(written)} figures to {outdir}:")
    for path in written:
        print(f"  {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
