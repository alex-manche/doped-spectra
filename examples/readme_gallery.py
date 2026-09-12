#!/usr/bin/env python3
"""Generate the README's spectrum gallery under ``assets/spectra/``.

The README's showcase is **spectra** -- what this package produces and
what a spectroscopist recognises at a glance -- not analysis views (mode
character, shift-vs-distance). Those are still in the repository, but
where their explanation is: ``examples/CdTe/walkthrough.ipynb`` sections
4b/4d/4e and ``examples/02_mode_character.ipynb``.

Every figure here is generated from **real calculation output**, never
synthesised, and each function's docstring names its source. Two classes
of source, both real, but only one of them shipped in this repository:

* **In-repo** (``tests/data/``, ``examples/CdTe/cdte_figures/``): the
  bulk CdTe IR fixture and the v_Cd(0) Raman mode list. These regenerate
  on any clone, with no arguments.
* **Out-of-repo** (too large to ship, or on another machine): the
  Na4Fe3(PO4)2(P2O7) ``vasprun.xml.gz`` (12 MB), and the FEFF XANES/
  EXAFS output directories. Passed in by path; a figure whose data is
  absent is **skipped with a message**, never faked, and the README's
  gallery simply does not carry it. ``assets/spectra/README.md`` records
  which data produced each committed PNG.

Usage::

    python examples/readme_gallery.py                     # in-repo figures only
    python examples/readme_gallery.py \\
        --pdos-vasprun /path/to/Bulk_static/vasprun.xml.gz \\
        --xanes-dir /path/to/bulk_xanes --xanes-defect-dir /path/to/vCd0_xanes \\
        --exafs-dir /path/to/bulk_exafs --exafs-defect-dir /path/to/vCd0_exafs

Thumbnail legibility is a hard requirement (these are viewed at ~400 px
wide in a GitHub table): the house "paper" preset's 9 pt type on a
3.5 in figure survives that, a "presentation" preset's does not, and
every figure below is sized in that spirit -- wide enough for its axis
labels not to be cut, never wider.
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
RAMAN_NPZ = REPO_ROOT / "examples" / "CdTe" / "cdte_figures" / "vCd0_raman.npz"


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


def bulk_ir_spectrum() -> Spectrum:
    """The real bulk CdTe Gamma-point IR spectrum (VASP 6.6.0 fixture,
    ``tests/data/README.md``): one triply-degenerate active mode at
    139.29 cm^-1, the other 186 exactly zero.

    Parsed off a *copy*, as in ``style_gallery.py``: ``parse_force_sets``
    writes a ``FORCE_SETS`` file into whatever directory it is given, and
    the shared fixture must not be mutated by running this script.
    """
    from doped_spectra.ir import gamma_point_ir_spectrum

    work = Path(tempfile.mkdtemp()) / "CdTe_bulk_IR"
    shutil.copytree(IR_FIXTURE, work)
    return gamma_point_ir_spectrum(work)


def vcd0_raman_spectrum() -> Spectrum:
    """The real v_Cd(0) Raman modes selected by ``raman.character_filter``
    (9 of 186, ``min_weight=0.1`` on the Te-Te dimer) -- frequencies and
    intensities as computed, shipped in ``cdte_figures/vCd0_raman.npz``.

    Not a complete Raman spectrum of the defect cell, and the walkthrough
    (section 5, "The Raman spectrum in Section 4c is not a complete
    spectrum") is explicit about that -- so the README caption says
    "dimer-selected modes", not "the Raman spectrum".
    """
    data = np.load(RAMAN_NPZ)
    return Spectrum(
        positions=data["freqs"], intensities=data["ints"],
        kind="raman", units="cm-1", is_stick=True,
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_ir_raman(outdir: Path) -> Path:
    """IR (bulk CdTe) beside Raman (v_Cd(0)) on one shared wavenumber
    axis -- the package's single most legible result.

    Two panels rather than one overlay because they are two different
    physical quantities (dipole vs. polarizability derivative), and one
    y-axis carrying both would be meaningless; a shared x-axis is what
    makes the point, since the whole story is *which* line each technique
    sees, at nearly the same frequency.

    Titles instead of legends: one trace per panel, so a legend would
    spend a corner of a thumbnail restating the title.
    """
    ir, raman = bulk_ir_spectrum(), vcd0_raman_spectrum()
    path = outdir / "ir_raman_vCd0.png"

    with doped_spectra_style("paper", **{"figure.figsize": (6.2, 2.6)}):
        fig, (ax_ir, ax_raman) = plt.subplots(1, 2, sharex=True)
        # One colour per technique, set after the fact: `colormap` takes a
        # matplotlib colormap (via doped's own get_colormap), not a colour,
        # and a one-entry ListedColormap to say "this single line is blue"
        # is more indirection than the same thing said directly.
        plot_comparison({"CdTe bulk": ir}, fwhm=4.0, offset=0.0, ax=ax_ir, xlim=(20, 185))
        plot_comparison(
            {r"v$_{Cd}^{0}$": raman}, fwhm=4.0, offset=0.0, ax=ax_raman, xlim=(20, 185)
        )
        panels = (
            (ax_ir, "IR — CdTe bulk", "blue"),
            (ax_raman, r"Raman — v$_{Cd}^{0}$", "vermilion"),
        )
        for ax, title, colour in panels:
            for line in ax.get_lines():
                line.set_color(PALETTE[colour])
            for collection in ax.collections:  # the underlying stick segments
                collection.set_color(PALETTE[colour])
            ax.set_title(title, fontsize=9)
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        ax_ir.annotate(
            "139.3 cm$^{-1}$\none active mode\n(186 exactly silent)",
            xy=(0.04, 0.94), xycoords="axes fraction", va="top",
            fontsize=7, color=PALETTE["grey"],
        )
        ax_raman.annotate(
            "153.6 cm$^{-1}$\nTe-Te dimer stretch\n81% of the intensity",
            xy=(0.04, 0.94), xycoords="axes fraction", va="top",
            fontsize=7, color=PALETTE["grey"],
        )
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight", transparent=False)
        plt.close(fig)
    return path


def fig_photoemission(vasprun_path: Path, outdir: Path) -> Path:
    """Valence-band photoemission of Na4Fe3(PO4)2(P2O7) at Al K-alpha,
    element-decomposed -- the second material in this repository's
    figures, and the system on which ``photoemission.py``'s two real
    pitfalls (unoccupied-side weight, semi-core POTCARs) were found.

    ``xmin`` is set 14 eV below E_F deliberately, not left to auto-range:
    this calculation used a ``Na_pv`` POTCAR, so Na 2p semi-core states
    sit ~20-25 eV below E_F with a large photoionisation cross-section
    and would otherwise dominate the normalised spectrum entirely (the
    pitfall ``_warn_if_semicore_suspected`` exists for). ``occupied_only``
    stays at its default ``True``: the PBE+U gap here is ~3 eV, wide
    enough that unoccupied minority-spin Fe 3d weight would otherwise
    appear *inside the gap* in a supposedly photoemission spectrum.

    The per-element traces come from the returned ``Spectrum``'s own
    ``metadata["pdos_by_element_orbital"]`` (already resampled, broadened
    and cross-section weighted, and re-sorted in lockstep with
    ``positions``), so they are the same numbers the total is summed
    from -- not a second, separately computed decomposition.
    """
    from doped_spectra.photoemission import photoemission_spectrum
    from pymatgen.io.vasp.outputs import Vasprun

    efermi = Vasprun(str(vasprun_path), parse_eigen=False, parse_potcar_file=False).efermi
    spectrum = photoemission_spectrum(
        vasprun_path, weighting="alka", gaussian=0.5,
        xmin=efermi - 14.0, xmax=efermi + 2.0,
    )
    by_element = spectrum.metadata["pdos_by_element_orbital"]
    scale = spectrum.intensities.max()
    path = outdir / "photoemission_Na4Fe3PO4_2P2O7.png"

    with doped_spectra_style("paper", **{"figure.figsize": (4.0, 2.9)}):
        fig, ax = plt.subplots()
        ax.plot(
            spectrum.positions, spectrum.intensities / scale,
            color=PALETTE["charcoal"], lw=1.6, label="total",
        )
        # Na omitted from the plot, not from the total: its weighted
        # valence contribution peaks at 0.5% of the total, i.e. a line
        # indistinguishable from the axis that costs a legend entry.
        for element, colour in (("Fe", "blue"), ("O", "orange"), ("P", "green")):
            if element not in by_element:
                continue
            summed = sum(by_element[element].values())
            ax.plot(
                spectrum.positions, np.asarray(summed) / scale,
                color=PALETTE[colour], lw=1.1, label=element,
            )
        ax.set_xlim(14, -2)  # binding-energy convention: high BE on the left
        ax.set_xlabel("Binding energy (eV)")
        ax.set_ylabel("Weighted PDOS (arb. units)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight", transparent=False)
        plt.close(fig)
    return path


def fig_xanes(bulk_dir: Path, defect_dir: Path | None, outdir: Path) -> Path:
    """FEFF XANES mu(E) -- bulk CdTe, and the defect cell's absorbers if
    a second directory is given.

    Parsed through ``xas.parse_xas_calculation`` (the same code path
    ``spec xanes parse`` runs), so the multiplicity weighting and the
    ``aligned``/absolute-energy stamping are the package's own, not
    re-derived here.
    """
    from doped_spectra.plotting import plot_xas_comparison
    from doped_spectra.xas import parse_xas_calculation

    spectra = {"CdTe bulk": parse_xas_calculation(bulk_dir)["total"]}
    if defect_dir is not None:
        spectra[r"v$_{Cd}^{0}$"] = parse_xas_calculation(defect_dir)["total"]

    # `filename=` rather than saving by hand: plot_xas_comparison is
    # @styled_plot-decorated, so it creates its figure inside its own style
    # context (an outer figsize override would not reach it) and saves in
    # the same one -- the package's own path, at its own paper geometry.
    path = outdir / "xanes_CdTe.png"
    ax = plot_xas_comparison(spectra, bulk_label="CdTe bulk", filename=str(path))
    plt.close(ax.figure)
    return path


def fig_exafs(bulk_dir: Path, defect_dir: Path | None, outdir: Path) -> Path:
    """FEFF EXAFS |chi(R)| -- the first-shell peak whose amplitude tracks
    the absorber's coordination number, which is how a vacancy shows up
    directly in an EXAFS observable.

    ``plot_exafs_r`` does the k -> R transform itself (IFEFFIT
    conventions, ``docs/exafs.md``) and prints its own "peaks are not
    bond lengths" caveat onto the figure -- neither is re-implemented
    here.
    """
    from doped_spectra.plotting import plot_exafs_r
    from doped_spectra.xas import parse_xas_calculation

    spectra = {"CdTe bulk": parse_xas_calculation(bulk_dir)["total"]}
    if defect_dir is not None:
        spectra[r"v$_{Cd}^{0}$"] = parse_xas_calculation(defect_dir)["total"]

    path = outdir / "exafs_chi_r_CdTe.png"
    ax = plot_exafs_r(
        spectra, bulk_label="CdTe bulk", k_weight=2, k_range=(3.0, 15.0),
        filename=str(path),
    )
    plt.close(ax.figure)
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--outdir", default=str(REPO_ROOT / "assets" / "spectra"),
        help="Where to write the PNGs (default: assets/spectra/)",
    )
    parser.add_argument(
        "--pdos-vasprun", default=None,
        help="LORBIT=11 vasprun.xml(.gz) for the photoemission figure -- not in "
             "this repository (12 MB); the Na4Fe3(PO4)2(P2O7) bulk static run",
    )
    parser.add_argument(
        "--xanes-dir", default=None,
        help="'spec xanes setup' output directory (bulk), with FEFF's xmu.dat "
             "present in each site-*/",
    )
    parser.add_argument("--xanes-defect-dir", default=None, help="Optional defect counterpart")
    parser.add_argument(
        "--exafs-dir", default=None,
        help="'spec exafs setup' output directory (bulk), with chi.dat present",
    )
    parser.add_argument("--exafs-defect-dir", default=None, help="Optional defect counterpart")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    skipped: list[str] = []
    # _OPAQUE covers the XANES/EXAFS figures, which are saved through the
    # decorator (filename=); fig_ir_raman and fig_photoemission call
    # savefig themselves and pass transparent=False directly.
    with figure_overrides(_OPAQUE):
        written = [fig_ir_raman(outdir)]

        if args.pdos_vasprun:
            written.append(fig_photoemission(Path(args.pdos_vasprun), outdir))
        else:
            skipped.append("photoemission (needs --pdos-vasprun)")

        for name, flag, defect_flag, builder in (
            ("XANES", args.xanes_dir, args.xanes_defect_dir, fig_xanes),
            ("EXAFS", args.exafs_dir, args.exafs_defect_dir, fig_exafs),
        ):
            if flag:
                written.append(
                    builder(Path(flag), Path(defect_flag) if defect_flag else None, outdir)
                )
            else:
                skipped.append(
                    f"{name} (needs --{name.lower()}-dir, i.e. finished FEFF output)"
                )

    for path in written:
        print(f"wrote {path.relative_to(REPO_ROOT) if REPO_ROOT in path.parents else path}")
    for note in skipped:
        # Loud, because a silently missing gallery entry is how a README
        # ends up promising a figure that was never generated.
        print(f"SKIPPED: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
