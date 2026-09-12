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

    A log y-axis, because the point is a ratio (9.6x over the runner-up)
    and a linear axis showing one line and eight invisible ones makes the
    ratio unreadable rather than obvious.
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
        ax.vlines(freqs, 1e-2, ints, colors=colours, linewidth=4.0)
        ax.set_yscale("log")
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax.set_ylabel("Raman intensity (arb.)")
        ax.set_xlim(20, 175)
        ax.set_ylim(1e-2, 1e4)
        ax.annotate(
            f"{freqs[top]:.1f} cm$^{{-1}}$: {ints[top]:.0f}\n"
            f"{100 * ints[top] / ints.sum():.0f}% of the total, "
            f"{ints[top] / ints[second]:.1f}× the next\n"
            f"(next: {freqs[second]:.1f} cm$^{{-1}}$, {ints[second]:.1f})",
            xy=(0.03, 0.95), xycoords="axes fraction", va="top", fontsize=14,
            color=PALETTE["charcoal"],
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


LOCAL_FIGURES = (
    fig_ir_selection_rule,
    fig_ir_raman_contrast,
    fig_raman_dominance,
    fig_nmr_dimer,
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
        filename="05_ir_redistribution.png",
        slide="3 — IR",
        data="v_Cd(0) Phonopy force sets + LEPSILON Born charges (the "
        "`v_Cd_0_IR/` tree `examples/CdTe/setup_ir.py` writes)",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/v_Cd_0_IR/",
        command=(
            "spec ir plot --input v_Cd_0_IR/ --style-preset presentation "
            "--transparent --figsize 11 4.4 -o 05_ir_redistribution.png"
        ),
        caption="The bulk's single T2 triplet (8.76 total) redistributed over "
        "~180 modes of the defect cell (8.08 total): no new oscillator "
        "strength, just symmetry breaking.",
    ),
    RemoteFigure(
        filename="06_mode_character.png",
        slide="3 — mode character",
        data="the same v_Cd(0) Phonopy run, via `phonons.mode_character` / "
        "`rank_modes_by_character`",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/v_Cd_0_IR/",
        command=(
            "spec raman plot --mode character --input v_Cd_0_IR/ "
            "--style-preset presentation --transparent "
            "-o 06_mode_character.png"
        ),
        caption="Mode 173 (153.58 cm⁻¹): weight 0.891 on the two dimer atoms, "
        "stretch character 1.0, participation ratio 0.04 — frequency "
        "alone would have picked the wrong modes.",
    ),
    RemoteFigure(
        filename="07_xps_shifts_vs_distance.png",
        slide="3 — XPS",
        data="v_Cd(0) `ICORELEVEL=1` OUTCAR + the relaxed CONTCAR",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/v_Cd_0_XPS/",
        command=(
            "spec xps plot --mode distance --input v_Cd_0_XPS/ "
            "--style-preset presentation --transparent "
            "-o 07_xps_shifts_vs_distance.png"
        ),
        caption="Te 3d core-level shifts: +0.53 eV (site 37) and −0.47 eV "
        "(site 44) on the two dimer atoms — opposite signs on a "
        "homonuclear pair — converging to 0 beyond 7 Å (mean +0.0056 eV).",
    ),
    RemoteFigure(
        filename="08_photoemission_vCd0.png",
        slide="3 — photoemission",
        data="v_Cd(0) `LORBIT=11` `vasprun.xml(.gz)` (too large to commit)",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/v_Cd_0_pdos/vasprun.xml.gz",
        command=(
            "spec photoemission plot --input vasprun.xml.gz --regime he2 "
            "--style-preset presentation --transparent "
            "-o 08_photoemission_vCd0.png"
        ),
        caption="The unoccupied σ* state in the gap at −1.0 eV, carried by the "
        "dimer (~50× the weight of the unpaired Te atoms).",
    ),
    RemoteFigure(
        filename="09_xanes_exafs_vCd0.png",
        slide="3 — XANES/EXAFS",
        data="finished FEFF10 output directories (`site-*/xmu.dat` for XANES, "
        "`site-*/chi.dat` for EXAFS), bulk and defect",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/{{bulk,vCd0}}_{{xanes,exafs}}/  "
        f"(FEFF image: {BLUEBEAR_PROJECT}/software/feff10/feff10.sif, "
        "run via examples/feff_bluebear_submit.sh)",
        command=(
            "spec xanes plot --input vCd0_xanes/ --bulk bulk_xanes/ "
            "--style-preset presentation --transparent "
            "-o 09a_xanes_vCd0.png\n"
            "    spec exafs plot --mode r --input vCd0_exafs/ --bulk bulk_exafs/ "
            "--style-preset presentation --transparent "
            "-o 09b_exafs_chi_r_vCd0.png"
        ),
        caption="Site 37 is the only absorber that departs from bulk; the "
        "first-shell χ(R) peak at 2.55 Å (R uncorrected for phase shift) "
        "drops 3.50 → 2.61 in amplitude, consistent with 4-fold → 3-fold "
        "coordination.",
    ),
    RemoteFigure(
        filename="10_nfpp_ups_vs_xps.png",
        slide="4 — portability",
        data="Na4Fe3(PO4)2(P2O7) bulk `LORBIT=11` `vasprun.xml.gz` (12 MB; the "
        "same file behind `assets/spectra/photoemission_Na4Fe3PO4_2P2O7.png`)",
        path=f"{BLUEBEAR_PROJECT}/<CONFIRM>/NFPP_Bulk_static/vasprun.xml.gz",
        command=(
            "spec photoemission plot --input vasprun.xml.gz --regime he2 "
            "--xmin -10 --xmax 2 --style-preset presentation --transparent "
            "-o 10a_nfpp_ups.png\n"
            "    spec photoemission plot --input vasprun.xml.gz --regime alka "
            "--xmin -10 --xmax 2 --style-preset presentation --transparent "
            "-o 10b_nfpp_xps.png"
        ),
        caption="Same DOS, two photon energies: O 2p dominates at He II "
        "(3582 vs 978) and Fe 3d takes over at Al Kα (0.246 vs 0.126) — "
        "the cross-section crossover, not a change in the electronic "
        "structure.",
    ),
)


def print_remote_instructions() -> None:
    print("\n" + "=" * 72)
    print("REMOTE FIGURES — data on BlueBEAR, not generated here")
    print("=" * 72)
    print(
        "\nRun each command in the directory named under `path`, then copy the\n"
        "PNG back into presentation/figures/. `<CONFIRM>` marks a path this\n"
        "repository does not record — fill it in before running.\n"
    )
    for figure in REMOTE_FIGURES:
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
    args = parser.parse_args()

    if args.list_remote:
        print_remote_instructions()
        return

    args.outdir.mkdir(parents=True, exist_ok=True)
    for builder in LOCAL_FIGURES:
        path = builder(args.outdir)
        print(f"wrote {path.relative_to(REPO_ROOT)}")

    print_remote_instructions()


if __name__ == "__main__":
    main()
