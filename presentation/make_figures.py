#!/usr/bin/env python3
"""Regenerate every figure for the SMTG talk, at slide legibility.

Run from the repository root::

    python presentation/make_figures.py                 # in-repo figures
    python presentation/make_figures.py --list-remote   # what BlueBEAR still owes

Why this exists rather than reusing what is already committed
-------------------------------------------------------------
``assets/spectra/*.png`` and ``examples/CdTe/cdte_figures/*.png`` are real
and correct, but they are sized for a **journal column** (the house
``paper`` preset: 3.5 in wide, 9 pt type) and deliberately drawn on an
**opaque** ground so they survive GitHub's dark theme. Neither property
suits a projector. Everything here is regenerated instead, in the house
``presentation`` preset -- 7.0 x 4.4 in, 14 pt base type, 2.6 pt curves --
and saved transparent with ``bbox_inches="tight"`` so nothing is clipped
and the slide's own background shows through.

Two classes of figure, and the split is the point
--------------------------------------------------
**Local** figures regenerate on any clone, from data committed in this
repository, and are produced by this script. **Remote** figures need
calculation output that lives on BlueBEAR; this script does not invent
them and does not fall back to anything plausible. It prints, for each,
the exact directory to look in and the exact command to run there. Those
commands are ``spec ... plot`` invocations carrying the same style flags
this script applies, so a figure regenerated on BlueBEAR and copied back
matches the local ones rather than looking like a different talk.

A remote path written as ``<CONFIRM>`` is a placeholder, not a guess that
happens to look confident: only the FEFF image path below is recorded
anywhere in this repository, so every calculation directory has to be
filled in by whoever knows where the jobs ran.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from doped_spectra.core import Spectrum  # noqa: E402
from doped_spectra.plotting import (  # noqa: E402
    PALETTE,
    doped_spectra_style,
    plot_comparison,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTDIR = Path(__file__).resolve().parent / "figures"

IR_FIXTURE = REPO_ROOT / "tests" / "data" / "CdTe_bulk_IR"
RAMAN_NPZ = REPO_ROOT / "examples" / "CdTe" / "cdte_figures" / "vCd0_raman.npz"
NMR_VCD0_OUTCAR = REPO_ROOT / "tests" / "data" / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR"

# Bulk CdTe Te shielding, including G=0, from tests/data/CdTe_bulk_LCHIMAG_OUTCAR
# (pinned in tests/test_nmr.py). The reference line the defect is read against.
BULK_TE_SIGMA_PPM = -35384.8817
BULK_CD_SIGMA_PPM = 3513.6763

# The v_Cd(0) cell is Cd31 Te32 in POSCAR order, so ions 32-63 (1-based)
# are Te -- 0-based 31..62. Taken from the OUTCAR's own "POSCAR: Cd31 Te32".
VCD0_TE_SLICE = slice(31, 63)

# The one BlueBEAR path this repository actually records
# (examples/feff_bluebear_submit.sh).
BLUEBEAR_PROJECT = "/rds/projects/s/scanlodo-nexgenna"

# Saved transparent: the opposite choice from examples/readme_gallery.py,
# and for the opposite reason -- these are projected onto a slide whose
# background the speaker chooses, not embedded in a README read in two
# themes. See docs/plotting.md, "Transparent backgrounds, and the trade-off".
_SAVE = dict(bbox_inches="tight", transparent=True)


def _slide(**overrides):
    """The house ``presentation`` preset, optionally resized.

    Everything legibility-related (14 pt base type, 2.6 pt curves, 5 pt
    ticks) comes from the preset rather than being re-specified here, so
    these figures stay consistent with `spec ... plot --style-preset
    presentation` run anywhere else.
    """
    return doped_spectra_style("presentation", **overrides)


# ---------------------------------------------------------------------------
# Local data
# ---------------------------------------------------------------------------


def bulk_ir_spectrum() -> Spectrum:
    """Real bulk CdTe Gamma-point IR spectrum (VASP 6.6.0 + Phonopy).

    Parsed off a copy: ``parse_force_sets`` writes a ``FORCE_SETS`` file
    into the directory it is given, and the shared test fixture must not
    be mutated by running this script.
    """
    from doped_spectra.ir import gamma_point_ir_spectrum

    work = Path(tempfile.mkdtemp()) / "CdTe_bulk_IR"
    shutil.copytree(IR_FIXTURE, work)
    return gamma_point_ir_spectrum(work)


def vcd0_raman_spectrum() -> Spectrum:
    """The 9 v_Cd(0) modes ``raman.character_filter`` selected on the
    Te-Te dimer (min_weight=0.1), as computed.

    NOT a complete Raman spectrum of the defect cell -- the walkthrough's
    section 5 is explicit about that, and the slide caption says
    "dimer-selected modes" for the same reason.
    """
    data = np.load(RAMAN_NPZ)
    return Spectrum(
        positions=data["freqs"],
        intensities=data["ints"],
        kind="raman",
        units="cm-1",
        is_stick=True,
    )


def vcd0_te_shieldings() -> np.ndarray:
    """Isotropic shieldings (ppm, including G=0) of the 32 Te sites of
    the real v_Cd(0) LCHIMAG calculation."""
    from doped_spectra.nmr import parse_nmr_calculation

    work = Path(tempfile.mkdtemp()) / "nmr"
    work.mkdir(parents=True)
    shutil.copy(NMR_VCD0_OUTCAR, work / "OUTCAR")
    result = parse_nmr_calculation(work)
    return np.array([site.sigma_iso_ppm for site in result.sites])[VCD0_TE_SLICE]


# ---------------------------------------------------------------------------
# Local figures
# ---------------------------------------------------------------------------


def fig_ir_selection_rule(outdir: Path) -> Path:
    """Bulk CdTe IR: 3 of 189 modes carry everything, the rest are
    exactly zero.

    The baseline the defect is read against, and the slide that makes
    "intensity redistribution" mean something later -- you cannot see a
    triplet spread over 180 lines unless you have first seen that in the
    perfect crystal there are only three.
    """
    ir = bulk_ir_spectrum()
    freqs = np.asarray(ir.positions)
    ints = np.asarray(ir.intensities)
    active = ints > 1e-6
    path = outdir / "01_ir_bulk_selection_rule.png"

    with _slide():
        fig, ax = plt.subplots()
        ax.vlines(freqs[~active], 0, 0.02, color=PALETTE["grey"], linewidth=1.2)
        ax.vlines(
            freqs[active], 0, ints[active], color=PALETTE["blue"], linewidth=4.0,
        )
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax.set_ylabel("IR intensity (arb.)")
        ax.set_xlim(0, 200)
        ax.set_ylim(0, 3.4)
        ax.annotate(
            f"{int(active.sum())} active modes at {freqs[active][0]:.1f} cm$^{{-1}}$\n"
            f"intensity {ints[active][0]:.2f} each, {ints.sum():.2f} total\n"
            f"{int((~active).sum())} modes exactly silent",
            xy=(0.03, 0.95), xycoords="axes fraction", va="top", fontsize=14,
            color=PALETTE["charcoal"],
        )
        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


def fig_ir_raman_contrast(outdir: Path) -> Path:
    """THE slide. IR (bulk) beside Raman (v_Cd(0)) on one shared
    wavenumber axis.

    Two panels rather than an overlay because they are two different
    physical quantities -- dipole derivative against polarisability
    derivative -- and a single y-axis carrying both would mean nothing.
    The shared x-axis is what carries the argument: the two techniques
    are looking at almost the same frequency and disagree completely
    about whether anything is there.
    """
    ir, raman = bulk_ir_spectrum(), vcd0_raman_spectrum()
    r_f, r_i = np.asarray(raman.positions), np.asarray(raman.intensities)
    top = int(np.argmax(r_i))
    path = outdir / "02_ir_raman_contrast.png"

    with _slide(**{"figure.figsize": (11.0, 4.4)}):
        fig, (ax_ir, ax_raman) = plt.subplots(1, 2, sharex=True)
        plot_comparison({"IR": ir}, fwhm=4.0, offset=0.0, ax=ax_ir, xlim=(20, 200))
        plot_comparison(
            {"Raman": raman}, fwhm=4.0, offset=0.0, ax=ax_raman, xlim=(20, 200)
        )
        for ax, title, colour in (
            (ax_ir, "IR — CdTe bulk", "blue"),
            (ax_raman, r"Raman — v$_{Cd}^{0}$ (dimer-selected modes)", "vermilion"),
        ):
            for line in ax.get_lines():
                line.set_color(PALETTE[colour])
            for collection in ax.collections:
                collection.set_color(PALETTE[colour])
            ax.set_title(title, fontsize=15)
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        ax_ir.annotate(
            "139.3 cm$^{-1}$\nthe only active mode",
            xy=(0.04, 0.95), xycoords="axes fraction", va="top", fontsize=14,
            color=PALETTE["charcoal"],
        )
        ax_raman.annotate(
            f"{r_f[top]:.1f} cm$^{{-1}}$\nTe–Te stretch\n"
            f"{100 * r_i[top] / r_i.sum():.0f}% of the intensity",
            xy=(0.04, 0.95), xycoords="axes fraction", va="top", fontsize=14,
            color=PALETTE["charcoal"],
        )
        fig.tight_layout()
        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


def fig_raman_dominance(outdir: Path) -> Path:
    """The same 9 modes as bare sticks, to put a number on "dominates".

    **Linear y-axis, with an inset for the rest.** An earlier version of
    this figure used a log axis so that all nine modes were visible at
    once, and that was the wrong call: the whole message is a *ratio* --
    153.58 cm-1 carries 9.6x the runner-up -- and a log axis is precisely
    the transform that makes a factor of ten look like a small step. The
    linear axis shows the ratio as the room will describe it afterwards
    ("one line, everything else on the floor"); the inset is there so
    that "everything else" is still readable rather than merely absent.
    """
    raman = vcd0_raman_spectrum()
    freqs, ints = np.asarray(raman.positions), np.asarray(raman.intensities)
    order = np.argsort(-ints)
    top, second = order[0], order[1]
    path = outdir / "03_raman_dimer_modes.png"

    with _slide():
        fig, ax = plt.subplots()
        colours = [
            PALETTE["vermilion"] if i == top else PALETTE["grey"]
            for i in range(len(freqs))
        ]
        ax.vlines(freqs, 0, ints, colors=colours, linewidth=4.0)
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax.set_ylabel("Raman intensity (arb.)")
        ax.set_xlim(20, 175)
        ax.set_ylim(0, ints[top] * 1.28)
        ax.annotate(
            f"{freqs[top]:.1f} cm$^{{-1}}$: {ints[top]:.0f}\n"
            f"{100 * ints[top] / ints.sum():.0f}% of the total, "
            f"{ints[top] / ints[second]:.1f}× the next",
            xy=(0.03, 0.97), xycoords="axes fraction", va="top", fontsize=14,
            color=PALETTE["charcoal"],
        )

        # The inset carries the eight modes the linear axis flattens --
        # and *only* those eight. Including the dimer mode too would put
        # a clipped bar through the top of the inset and invite the
        # runner-up's label to be read as belonging to it, which is the
        # opposite of what the inset is for.
        rest = np.array([i for i in range(len(freqs)) if i != top])
        inset = ax.inset_axes([0.09, 0.34, 0.40, 0.34])
        inset.vlines(
            freqs[rest], 0, ints[rest], colors=PALETTE["grey"], linewidth=3.0
        )
        inset.set_xlim(20, 140)
        inset.set_ylim(0, ints[second] * 1.30)
        inset.set_title("the other eight, rescaled", fontsize=12, pad=4)
        inset.tick_params(labelsize=11)
        inset.set_yticks([0, 100, 200])
        inset.annotate(
            f"{freqs[second]:.1f} cm$^{{-1}}$: {ints[second]:.0f}",
            xy=(freqs[second], ints[second]), xytext=(-6, 0),
            textcoords="offset points", ha="right", va="top",
            fontsize=11, color=PALETTE["charcoal"],
        )
        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


def fig_nmr_dimer(outdir: Path) -> Path:
    """v_Cd(0) Te shieldings against the bulk Te line.

    Generated from ``tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR``, which
    is a real v_Cd(0) LCHIMAG calculation committed in this repository --
    so this figure, unlike the others on that slide, needs nothing from
    BlueBEAR.

    **Read the numbers off this figure, not off an older note.** The
    values it draws are the ones in that OUTCAR; see
    ``figure_manifest.md`` for the discrepancy against the shifts quoted
    in the talk brief, which this fixture does not reproduce.
    """
    sigma = vcd0_te_shieldings() / 1000.0  # kppm: 45,000 ppm of range needs it
    bulk = BULK_TE_SIGMA_PPM / 1000.0
    dimer = np.argsort(sigma)[-2:]  # the two most extreme Te sites
    path = outdir / "04_nmr_vCd0_te_shieldings.png"

    with _slide():
        fig, ax = plt.subplots()
        others = np.setdiff1d(np.arange(len(sigma)), dimer)
        ax.vlines(sigma[others], 0, 1, color=PALETTE["grey"], linewidth=2.5)
        ax.vlines(sigma[dimer], 0, 1, color=PALETTE["vermilion"], linewidth=5.0)
        ax.axvline(bulk, color=PALETTE["blue"], linewidth=2.6, linestyle="--")

        ax.set_xlabel(r"$\sigma_{\mathrm{iso}}$ (10$^3$ ppm, including G=0)")
        ax.set_ylabel("Te sites")
        ax.set_yticks([])
        ax.set_xlim(-42, 12)
        ax.set_ylim(0, 2.4)
        ax.set_xticks([-40, -30, -20, -10, 0, 10])

        # Both labels are anchored inside the axes, pushed off the marks
        # they name, and kept on separate rows: at this x-range the bulk
        # line sits 4% from the left spine, so a label centred on it runs
        # off the figure, and a single annotation row puts the two blocks
        # through each other.
        ax.annotate(
            f"bulk Te\n{BULK_TE_SIGMA_PPM:,.0f} ppm",
            xy=(bulk, 1.02), xytext=(-41, 1.45), ha="left", va="top",
            fontsize=14, color=PALETTE["blue"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=2.0),
        )
        ax.annotate(
            f"Te–Te dimer\n{sigma[dimer].max() * 1000:,.0f} and "
            f"{sigma[dimer].min() * 1000:,.0f} ppm\n"
            f"{(sigma[dimer].max() - bulk) * 1000:,.0f} ppm from bulk",
            xy=(sigma[dimer].max(), 1.02), xytext=(-4, 2.35), ha="right", va="top",
            fontsize=14, color=PALETTE["vermilion"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=2.0),
        )
        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figures that need BlueBEAR data but are built here, not by `spec ... plot`
# ---------------------------------------------------------------------------
#
# Two of the remote figures cannot be a CLI one-liner: they project onto a
# *subset of atoms* (photoemission) or onto *one absorber site* (XANES),
# and neither is exposed as a flag. They live here so that when the data
# is mounted -- or the script is run on BlueBEAR -- they come out in the
# same preset as everything else instead of in matplotlib's defaults.
#
# NOTE these two have never been executed against the real files (the
# data is not on this machine). The APIs they call are the documented
# ones, but treat the first run as a run to check, not a rerun.

VCD0_DIMER_SITES = [37, 55]  # the Te-Te pair, 2.83 A
VCD0_UNPAIRED_TE_SITES = [44, 50]  # the two Te that did not pair
SIGMA_STAR_WINDOW_EV = (-1.5, -0.5)  # binding energy: ABOVE E_F, unoccupied


def fig_pdos_dimer_gap_state(vasprun: Path, outdir: Path) -> Path:
    """The unoccupied sigma* state of the Te-Te dimer.

    **`occupied_only=False` is the whole point of this figure**, and its
    absence is what made the first version show nothing: the state is
    *empty*, so the default occupied-side truncation removes exactly the
    feature being plotted. That default is right for a photoemission
    spectrum and wrong here, because this figure is not a photoemission
    spectrum -- see the caption it is given.

    The y axis is deliberately not called an intensity. What is drawn is
    the site-projected DOS with Galore's cross-section weighting still
    applied (the same quantity the original ~50x ratio was computed
    from); the weighting cancels in a ratio between two subsets of the
    same element, so the number is unaffected either way, but calling a
    weighted quantity a "spectrum" on the unoccupied side would be the
    same category error twice over.
    """
    from doped_spectra.photoemission import atom_subset_photoemission_spectrum

    common = dict(weighting="he2", occupied_only=False, align_to_efermi=True)
    dimer = atom_subset_photoemission_spectrum(
        vasprun, site_indices=VCD0_DIMER_SITES, **common
    )
    unpaired = atom_subset_photoemission_spectrum(
        vasprun, site_indices=VCD0_UNPAIRED_TE_SITES, **common
    )

    def _integral(spectrum) -> float:
        x = np.asarray(spectrum.positions)
        y = np.asarray(spectrum.intensities)
        lo, hi = SIGMA_STAR_WINDOW_EV
        mask = (x >= lo) & (x <= hi)
        return float(np.trapezoid(y[mask], x[mask])) if mask.sum() > 1 else 0.0

    i_dimer, i_unpaired = _integral(dimer), _integral(unpaired)
    ratio = i_dimer / i_unpaired if i_unpaired > 0 else float("inf")
    path = outdir / "08_pdos_dimer_gap_state.png"

    with _slide():
        fig, ax = plt.subplots()
        ax.plot(
            dimer.positions, dimer.intensities,
            color=PALETTE["vermilion"], label="Te–Te dimer (37, 55)",
        )
        ax.plot(
            unpaired.positions, unpaired.intensities,
            color=PALETTE["blue"], label="unpaired Te (44, 50)",
        )
        ax.axvline(0.0, color=PALETTE["grey"], linewidth=1.5)
        ax.axvspan(*SIGMA_STAR_WINDOW_EV, color=PALETTE["vermilion"], alpha=0.10)
        ax.set_xlabel("Binding energy (eV)")
        ax.set_ylabel("Te-projected weight (arb.)")
        ax.set_xlim(-2.5, 6.0)
        ax.legend(loc="upper right", frameon=False)
        ax.annotate(
            f"$\\sigma^*$, unoccupied\n{ratio:.0f}× the unpaired Te\n"
            f"over {SIGMA_STAR_WINDOW_EV[0]} to {SIGMA_STAR_WINDOW_EV[1]} eV",
            xy=(-1.0, 0.0), xytext=(-2.3, 0.75), textcoords="axes fraction",
            ha="left", va="top", fontsize=14, color=PALETTE["vermilion"],
        )
        ax.annotate(
            "← empty states  |  filled states →",
            xy=(0.5, -0.22), xycoords="axes fraction", ha="center",
            fontsize=12, color=PALETTE["grey"],
        )
        fig.savefig(path, **_SAVE)
        plt.close(fig)
    print(
        f"  sigma* window integral: dimer {i_dimer:.4g}, "
        f"unpaired {i_unpaired:.4g}, ratio {ratio:.1f}x"
    )
    return path


def fig_xanes_site37_vs_bulk(defect_dir: Path, bulk_dir: Path, outdir: Path) -> Path:
    """XANES of absorber site 37 overlaid on bulk.

    The bulk-only version of this figure showed an edge and some
    oscillations with nothing to compare them against, which is not an
    argument. Site 37 is the one absorber of the seven that departs from
    bulk, so the overlay *is* the result; without it the slide is
    decorative and should be cut (see figure_manifest.md).

    ``parse_xas_calculation`` returns ``{"sites": {index: Spectrum},
    "total": Spectrum}``, so the per-site pick is an API call rather than
    a CLI flag -- there is no ``--site`` on ``spec xanes parse``.
    """
    from doped_spectra.xas import parse_xas_calculation

    defect = parse_xas_calculation(defect_dir)
    bulk = parse_xas_calculation(bulk_dir)
    if 37 not in defect["sites"]:
        raise SystemExit(
            f"site 37 is not in {defect_dir}'s manifest; available: "
            f"{sorted(defect['sites'])}"
        )
    path = outdir / "05_xanes_site37_vs_bulk.png"

    with _slide():
        fig, ax = plt.subplots()
        ax.plot(
            bulk["total"].positions, bulk["total"].intensities,
            color=PALETTE["blue"], label="CdTe bulk",
        )
        ax.plot(
            defect["sites"][37].positions, defect["sites"][37].intensities,
            color=PALETTE["vermilion"], label=r"v$_{Cd}^{0}$, absorber site 37",
        )
        ax.set_xlabel("Energy (eV)")
        ax.set_ylabel(r"$\mu(E)$ (arb.)")
        ax.legend(loc="lower right", frameon=False)
        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Schematics (no calculation data -- these explain the method)
# ---------------------------------------------------------------------------


# NOTE Greek letters and symbols are written as mathtext ($\\varepsilon$,
# $\\checkmark$, ...) rather than as literal unicode: the house font
# (Montserrat) has no Greek block and no check/multiplication glyphs, so
# literals render as empty boxes -- visible only once projected.
def _box(ax, xy, w, h, text, *, face, edge, fontsize=13, weight="normal", text_colour=None):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=face, edgecolor=edge, linewidth=2.0, zorder=2,
        )
    )
    ax.text(
        xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
        fontsize=fontsize, fontweight=weight, zorder=3,
        color=text_colour if text_colour is not None else PALETTE["charcoal"],
    )


def fig_cost_families(outdir: Path) -> Path:
    """Slide A's schematic: the two cost families, and XAS off to one side.

    The split that actually decides what is affordable on 200 atoms is
    not technique-by-technique -- it is whether a technique needs the
    **phonons**. IR, Raman and PL do, so they cost one VASP run per
    displacement (order 6N for a cell of N atoms, before symmetry
    reduction); XPS, NMR and photoemission are single static runs on the
    cell you already relaxed. XAS sits outside that arithmetic entirely
    because on the FEFF route it never enters VASP at all.

    Drawn rather than tabulated because the point is a shape: three
    lanes of very different cost, from one starting box.
    """
    path = outdir / "11_cost_families.png"

    with _slide(**{"figure.figsize": (11.0, 5.2)}):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4.6)
        ax.axis("off")

        _box(ax, (3.3, 3.9), 3.4, 0.58, "relaxed defect supercell",
             face="none", edge=PALETTE["charcoal"], fontsize=14, weight="bold")

        lanes = (
            (0.25, PALETTE["vermilion"], "needs phonons",
             "6N displaced supercells\n(one VASP run each)",
             ["IR   Born charges (LEPSILON)",
              r"Raman   d$\varepsilon$/dQ, finite differences",
              "PL   1D configuration coordinate"]),
            (3.65, PALETTE["blue"], "single static run",
             "one VASP run\non the cell you have",
             ["XPS   core eigenvalues",
              "NMR   LCHIMAG / LEFG",
              "Photoemission   PDOS + cross-sections"]),
            (7.05, PALETTE["grey"], "outside VASP",
             "finite cluster per absorber\n(FEFF, no supercell)",
             [r"XANES   $\mu$(E), full multiple scattering",
              r"EXAFS   $\chi$(k), path expansion"]),
        )
        for x, colour, title, cost, members in lanes:
            ax.annotate(
                "", xy=(x + 1.35, 3.28), xytext=(5.0, 3.86),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.4),
            )
            _box(ax, (x, 2.54), 2.86, 0.72, title + "\n" + cost,
                 face="none", edge=colour, fontsize=11.5, weight="bold",
                 text_colour=colour)
            for i, member in enumerate(members):
                ax.text(x + 0.05, 2.18 - 0.44 * i, member, fontsize=12,
                        va="center", ha="left", color=PALETTE["charcoal"])

        ax.text(1.6, 0.42,
                r"cost $\approx$ 6N $\times$ one static" "\n"
                "before symmetry reduction",
                ha="center", va="center", fontsize=12.5, color=PALETTE["vermilion"])
        ax.text(5.0, 0.52, r"cost $\approx$ one static",
                ha="center", va="center", fontsize=12.5, color=PALETTE["blue"])
        ax.text(8.4, 0.42, "seconds to minutes,\nno plane waves",
                ha="center", va="center", fontsize=12.5, color=PALETTE["grey"])

        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


# Slide B's grid. Three states, deliberately kept distinct -- the point of
# the slide is that "it does not work on metals" is several different
# statements, not one.
_WORKS, _PHYSICS, _REFUSED = "works", "physics", "refused"

# (technique, insulator, semiconductor, metal). Every "metal" verdict is
# sourced in outline.md's slide B notes.
_METAL_GRID = (
    ("XPS  (core levels)", _WORKS, _WORKS, _WORKS),
    ("XAS / EXAFS  (FEFF)", _WORKS, _WORKS, _WORKS),
    ("Photoemission  (PDOS)", _WORKS, _WORKS, _PHYSICS),
    ("IR  (Born charges)", _WORKS, _WORKS, _PHYSICS),
    (r"Raman  (d$\varepsilon$/dQ)", _WORKS, _WORKS, _PHYSICS),
    ("PL  (1D config. coord.)", _WORKS, _WORKS, _PHYSICS),
    ("NMR  (LCHIMAG)", _WORKS, _WORKS, _REFUSED),
)


def fig_metal_grid(outdir: Path) -> Path:
    """Slide B's schematic: technique x material class, three states.

    Built so the nuance survives a glance, because the sentence people
    remember is "it does not work on metals" and that sentence is wrong.
    XPS and XAS work perfectly well; photoemission, IR, Raman and PL each
    hit a *different* physical limit; only NMR is refused outright, and
    that refusal is VASP's own rather than this package's.
    """
    path = outdir / "12_metals_grid.png"
    columns = ("insulator", "semiconductor", "metal")
    fills = {
        _WORKS: (PALETTE["blue"], "works", None, r"$\checkmark$"),
        _PHYSICS: (PALETTE["orange"], "physical limit", "//", "!"),
        _REFUSED: (PALETTE["vermilion"], "refused by the code", "xx", r"$\times$"),
    }

    with _slide(**{"figure.figsize": (11.0, 5.4)}):
        fig, ax = plt.subplots()
        n_rows = len(_METAL_GRID)
        # Column pitch > cell width: "semiconductor" is far wider than a
        # 1.0-wide cell at header size, and at pitch 1.0 the three headers
        # ran into each other.
        pitch = 1.5
        ax.set_xlim(-5.6, 3 * pitch + 0.2)
        ax.set_ylim(-1.0, n_rows + 0.4)
        ax.axis("off")

        for j, column in enumerate(columns):
            ax.text(j * pitch + 0.47, n_rows - 0.06, column, ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color=PALETTE["charcoal"])

        for i, row in enumerate(_METAL_GRID):
            label, states = row[0], row[1:]
            y = n_rows - 1 - i
            ax.text(-0.2, y + 0.5, label, ha="right", va="center",
                    fontsize=13, color=PALETTE["charcoal"])
            for j, state in enumerate(states):
                colour, _text, hatch, mark = fills[state]
                # Hatch and glyph as well as colour: projectors wash out a
                # red/orange distinction, and so does colour-blindness.
                ax.add_patch(
                    plt.Rectangle((j * pitch + 0.03, y + 0.08), 0.88, 0.84,
                                  facecolor=colour, edgecolor="none", hatch=hatch)
                )
                ax.text(j * pitch + 0.47, y + 0.5, mark, ha="center", va="center",
                        fontsize=17, fontweight="bold", color="white")

        for k, state in enumerate((_WORKS, _PHYSICS, _REFUSED)):
            colour, text, hatch, _mark = fills[state]
            x, y = k * 2.3 - 2.0, -0.62
            ax.add_patch(
                plt.Rectangle((x, y), 0.28, 0.28, facecolor=colour,
                              edgecolor="none", hatch=hatch)
            )
            ax.text(x + 0.36, y + 0.14, text, ha="left", va="center",
                    fontsize=12.5, color=PALETTE["charcoal"])

        fig.savefig(path, **_SAVE)
        plt.close(fig)
    return path


LOCAL_FIGURES = (
    fig_ir_selection_rule,
    fig_ir_raman_contrast,
    fig_raman_dominance,
    fig_nmr_dimer,
    fig_cost_families,
    fig_metal_grid,
)


# ---------------------------------------------------------------------------
# Remote figures: named, never faked
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RemoteFigure:
    """A figure whose data is not in this repository.

    ``command`` is run **on BlueBEAR**, in the directory ``data``
    describes; the resulting PNG is copied back into
    ``presentation/figures/``. Every command carries
    ``--style-preset presentation --transparent`` so that what comes back
    matches what this script draws locally.
    """

    filename: str
    slide: str
    data: str
    path: str
    command: str
    caption: str


REMOTE_FIGURES = (
    RemoteFigure(
        filename="05_xanes_site37_vs_bulk.png",
        slide="3 — XANES",
        data="finished FEFF10 XANES output, defect and bulk (`site-*/xmu.dat`)",
        path=f"{BLUEBEAR_PROJECT}/feff_vCd0/  (+ the matching bulk run)",
        command=(
            "python presentation/make_figures.py \\\n"
            "        --xanes-dir feff_vCd0/ --xanes-bulk-dir <bulk XANES dir>"
        ),
        caption="Absorber site 37 overlaid on bulk — the one site of seven that "
        "departs from bulk. Cut this slide if the overlay cannot be "
        "produced: bulk alone has nothing to compare against, and the "
        "EXAFS carries the same message better.",
    ),
    RemoteFigure(
        filename="06_exafs_r_dimer_vs_bulk.png",
        slide="3 — EXAFS",
        data="finished FEFF10 EXAFS output, defect and bulk (`site-*/chi.dat`)",
        path=f"{BLUEBEAR_PROJECT}/feff_vCd0/  (+ the matching bulk run)",
        command=(
            "spec exafs plot --mode r --input vCd0_exafs.json "
            "--bulk bulk_exafs.json --style-preset presentation --transparent "
            "-o 06_exafs_r_dimer_vs_bulk.png"
        ),
        caption="First-shell chi(R) peak at 2.55 A (R uncorrected for phase "
        "shift), amplitude 3.50 -> 2.61: 4-fold to 3-fold coordination. "
        "ALREADY CORRECT — do not regenerate.",
    ),
    RemoteFigure(
        filename="07_xps_te3d_zoom.png",
        slide="3 — XPS",
        data="v_Cd(0) `ICORELEVEL=1` OUTCAR + the relaxed CONTCAR",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/v_Cd_0_XPS/",
        command=(
            "spec xps plot --mode distance --input v_Cd_0_XPS/ "
            "--style-preset presentation --transparent "
            "-o 07_xps_te3d_zoom.png"
        ),
        caption="Te 3d shifts of +0.53 eV (site 37) and -0.47 eV (site 44) -- "
        "opposite signs on a homonuclear pair -- converging to 0 beyond "
        "7 A (mean +0.0056 eV). ALREADY CORRECT.",
    ),
    RemoteFigure(
        filename="08_pdos_dimer_gap_state.png",
        slide="3 — photoemission",
        data="v_Cd(0) `LORBIT=11` `vasprun.xml(.gz)`",
        path=f"{BLUEBEAR_PROJECT}/validation/pdos_vCd0/vasprun.xml.gz",
        command=(
            "python presentation/make_figures.py \\\n"
            "        --pdos-vcd0 validation/pdos_vCd0/vasprun.xml.gz"
        ),
        caption="The UNOCCUPIED sigma* state of the dimer, ~1 eV above E_F, "
        "~50x the weight of the unpaired Te over -1.5..-0.5 eV binding "
        "energy. An electronic-structure prediction probed by inverse "
        "photoemission or XAS -- NOT a measurable XPS/UPS spectrum.",
    ),
    RemoteFigure(
        filename="09_nfpp_xps_alka.png",
        slide="4 — portability",
        data="Na4Fe3(PO4)2(P2O7) **host** `LORBIT=11` `vasprun.xml.gz`",
        path=f"{BLUEBEAR_PROJECT}/michael_archive/pyrophosphate/Host/relax/vasprun.xml.gz",
        command=(
            "spec photoemission parse --dir . --weighting alka "
            "--xmin -10 --xmax 2 -o nfpp_host_alka.json\n"
            "    spec photoemission plot --input nfpp_host_alka.json "
            '--label "Na$_4$Fe$_3$(PO$_4$)$_2$(P$_2$O$_7$) host, XPS Al K$\\alpha$" '
            "--style-preset presentation --transparent "
            "-o 09_nfpp_xps_alka.png"
        ),
        caption="Na4Fe3(PO4)2(P2O7) host, XPS Al Ka: Fe 3d dominates "
        "(0.246 vs 0.126). NO DEFECT ANYWHERE in this calculation.",
    ),
    RemoteFigure(
        filename="10_nfpp_ups_he2.png",
        slide="4 — portability",
        data="the same Na4Fe3(PO4)2(P2O7) **host** `vasprun.xml.gz`",
        path=f"{BLUEBEAR_PROJECT}/michael_archive/pyrophosphate/Host/relax/vasprun.xml.gz",
        command=(
            "spec photoemission parse --dir . --weighting he2 "
            "--xmin -10 --xmax 2 -o nfpp_host_he2.json\n"
            "    spec photoemission plot --input nfpp_host_he2.json "
            '--label "Na$_4$Fe$_3$(PO$_4$)$_2$(P$_2$O$_7$) host, UPS He-II" '
            "--style-preset presentation --transparent "
            "-o 10_nfpp_ups_he2.png"
        ),
        caption="The same host at He-II: O 2p dominates instead (3582 vs 978). "
        "Same DOS, different cross-sections.",
    ),
)


def print_remote_instructions(skip: set[str] | None = None) -> None:
    skip = skip or set()
    print("\n" + "=" * 72)
    print("REMOTE FIGURES — data on BlueBEAR, not generated here")
    print("=" * 72)
    print(
        "\nRun each command in the directory named under `path`, then copy the\n"
        "PNG back into presentation/figures/. `<CONFIRM>` marks a path this\n"
        "repository does not record — fill it in before running.\n"
    )
    for figure in REMOTE_FIGURES:
        if figure.filename in skip:
            continue
        print(f"--- {figure.filename}   [slide {figure.slide}]")
        print(f"    data:    {figure.data}")
        print(f"    path:    {figure.path}")
        print(f"    run:     {figure.command}")
        print(f"    caption: {figure.caption}\n")


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--outdir", type=Path, default=OUTDIR)
    parser.add_argument(
        "--list-remote",
        action="store_true",
        help="only print the BlueBEAR figures and their commands",
    )
    parser.add_argument(
        "--pdos-vcd0", type=Path, default=None,
        help="v_Cd(0) LORBIT=11 vasprun.xml(.gz) -- builds figure 08",
    )
    parser.add_argument(
        "--xanes-dir", type=Path, default=None,
        help="finished FEFF XANES directory for v_Cd(0) -- with "
             "--xanes-bulk-dir, builds figure 05",
    )
    parser.add_argument(
        "--xanes-bulk-dir", type=Path, default=None,
        help="finished FEFF XANES directory for bulk CdTe",
    )
    args = parser.parse_args()

    if args.list_remote:
        print_remote_instructions()
        return

    args.outdir.mkdir(parents=True, exist_ok=True)
    for builder in LOCAL_FIGURES:
        path = builder(args.outdir)
        print(f"wrote {path}")

    built = set()
    if args.pdos_vcd0:
        print(f"wrote {fig_pdos_dimer_gap_state(args.pdos_vcd0, args.outdir)}")
        built.add("08_pdos_dimer_gap_state.png")
    if args.xanes_dir and args.xanes_bulk_dir:
        print(
            "wrote "
            f"{fig_xanes_site37_vs_bulk(args.xanes_dir, args.xanes_bulk_dir, args.outdir)}"
        )
        built.add("05_xanes_site37_vs_bulk.png")
    elif args.xanes_dir or args.xanes_bulk_dir:
        raise SystemExit("--xanes-dir and --xanes-bulk-dir go together")

    print_remote_instructions(skip=built)


if __name__ == "__main__":
    main()
