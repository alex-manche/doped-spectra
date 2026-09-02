#!/usr/bin/env python3
"""Generate a matrix of ICORELEVEL=2 (SCH XAS) INCAR variants on a
*primitive* (2-atom) CdTe cell, to cheaply test hypotheses for why the
64-atom-supercell Te K-edge spectrum comes out 998/1000 exactly zero --
see ../../docs/xas-diagnosis.md for the research this is built from, and
README.md (next to this file) for what to run and what to look for in
each variant's OUTCAR.

Deliberately calls this project's own, UNMODIFIED production functions
(``doped_spectra.xas.generate_xas_calculation``, ``doped_spectra.optical.
generate_optical_calculation``) rather than hand-writing INCARs -- every
variant is exactly what the real pipeline would write, varying only the
``incar_settings``/``kpoints``/``nbands`` overrides each hypothesis needs.
This is a diagnostic tool, not a code change: nothing under
doped_spectra/ is touched by running this.

Needs a REAL POTCAR (Cd then Te blocks, or vice versa -- order doesn't
matter, ``write_absorber_potcar`` looks each element up by symbol) --
never fabricated here, since POTCARs are licensed VASP data. Run this
directly on the machine/account that has one (e.g. BlueBEAR), not
somewhere it needs to be copied to afterwards.

Usage
-----
    python generate_variants.py --potcar /path/to/POTCAR --output-dir xas_diagnostics_out
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Kpoints

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `import doped_spectra` without an install

from doped_spectra import optical, xas  # noqa: E402
from doped_spectra.vasp_electrons import neutral_nelect, resolve_nbands  # noqa: E402


def primitive_cdte() -> Structure:
    """2-atom zinc-blende CdTe primitive cell (a=6.48 Angstrom conventional
    cubic constant, matching every other real/synthetic CdTe structure
    already used throughout this project's tests/tutorial/notebooks) --
    a VASP run on this is seconds, not the tens of minutes a 64-atom
    ICORELEVEL=2 calculation takes, which is the whole point: sweep many
    tag combinations cheaply before trusting any one of them on the real
    supercell.
    """
    conventional = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    primitive = conventional.get_primitive_structure()
    assert len(primitive) == 2, f"expected a 2-atom primitive cell, got {len(primitive)}"
    return primitive


def _te_index(structure: Structure) -> int:
    (index,) = [i for i, site in enumerate(structure) if site.specie.symbol == "Te"]
    return index


def _write_variant_notes(output_dir: Path, name: str, hypothesis: str, incar_overrides: dict, extra: str = "") -> None:
    lines = [
        f"# Variant: {name}",
        "",
        f"**Hypothesis tested**: {hypothesis}",
        "",
        f"**INCAR overrides applied on top of the production default**: `{incar_overrides!r}`",
    ]
    if extra:
        lines += ["", extra]
    (output_dir / "NOTES.md").write_text("\n".join(lines) + "\n")


def generate(potcar_path: Path, output_dir: Path) -> None:
    structure = primitive_cdte()
    te_index = _te_index(structure)
    gen_nelect = neutral_nelect(structure, potcar_path)
    occupied_bands = gen_nelect / 2.0
    generous_nbands, _ = resolve_nbands(structure, potcar_path, None, technique="this diagnostic")
    # A deliberately NARROW band count -- occupied + a modest ~15-band pad
    # (enough for a small near-edge window on a 2-atom cell), the opposite
    # of resolve_nbands' "generously doubled/tripled" heuristic -- see
    # docs/xas-diagnosis.md point 3 under "Is the SCH approach itself
    # wrong?" for why that heuristic (borrowed from LOPTICS) is suspected
    # to be actively counterproductive for a deep-edge SCH spectrum.
    narrow_nbands = int(occupied_bands) + 15

    print(f"Primitive CdTe: {len(structure)} atoms, NELECT={gen_nelect:g}, "
          f"occupied bands~{occupied_bands:.1f}, resolve_nbands()={generous_nbands}, "
          f"narrow variant nbands={narrow_nbands}")

    output_dir.mkdir(parents=True, exist_ok=True)

    def xas_variant(name: str, hypothesis: str, incar_settings: dict, *, nbands=None, kpoints=None, notes: str = "") -> None:
        variant_dir = output_dir / name
        if variant_dir.exists():
            shutil.rmtree(variant_dir)
        xas.generate_xas_calculation(
            structure, potcar_path, "Te", variant_dir,
            edge="K", nbands=nbands if nbands is not None else generous_nbands,
            incar_settings=incar_settings, kpoints=kpoints,
        )
        _write_variant_notes(variant_dir, name, hypothesis, incar_settings, notes)
        print(f"  wrote {variant_dir}")

    # -------------------------------------------------------------------
    # 00: plain LOPTICS, no core hole at all -- tests whether this VASP
    # build/environment writes and lets us parse a "frequency dependent
    # IMAGINARY DIELECTRIC FUNCTION" OUTCAR block at all, fully decoupled
    # from anything ICORELEVEL/core-hole-specific. Uses optical.py's own
    # production function (a *different*, independently "written and
    # tested against VASP 6.6.0" code path) rather than xas.py, on
    # purpose -- if this comes out empty too, the problem is generic to
    # this environment/build, not specific to SCH/core-hole physics.
    # -------------------------------------------------------------------
    control_dir = output_dir / "00_control_loptics_no_corehole"
    if control_dir.exists():
        shutil.rmtree(control_dir)
    optical.generate_optical_calculation(
        structure, control_dir, kpoints=Kpoints.gamma_automatic((6, 6, 6)),
        nbands=generous_nbands,
    )
    _write_variant_notes(
        control_dir, "00_control_loptics_no_corehole",
        "Plumbing control: does this VASP build/OUTCAR-parsing pipeline "
        "produce ANY non-trivial dielectric function at all, independent "
        "of core-hole physics?",
        {},
        "Uses optical.generate_optical_calculation (production, unmodified), "
        "not xas.py -- a completely independent code path sharing only the "
        "OUTCAR block/parser (doped_spectra.dielectric).",
    )
    print(f"  wrote {control_dir}")

    # -------------------------------------------------------------------
    # 01: ICORELEVEL=1 with CH_LSPEC still on -- mirrors the official
    # LiCl tutorial's own "INCAR.no_CH" comparison variant exactly
    # (change only ICORELEVEL, keep CLNT/CLN/CLL/CLZ/CH_LSPEC/CH_NEDOS/
    # CH_SIGMA). Tests whether something specific to the ICORELEVEL=2/XCH
    # final-state machinery (as opposed to CH_LSPEC's spectrum-writing
    # machinery in general) is where this breaks.
    # -------------------------------------------------------------------
    xas_variant(
        "01_control_icorelevel1_chlspec",
        "Is the problem specific to ICORELEVEL=2 (final-state/XCH), or "
        "does the simpler ICORELEVEL=1 initial-state route already show "
        "the same all-zero symptom with the same CH_LSPEC machinery?",
        {"ICORELEVEL": 1, "CH_NEDOS": 5000},
    )

    # -------------------------------------------------------------------
    # 02: exact current production defaults -- reproduce the failure at
    # the cheap 2-atom scale FIRST, before changing anything. If this does
    # NOT reproduce here, that is itself the most important finding: it
    # would mean the bug is specific to the 64-atom supercell (POTCAR
    # ordering, NELECT, absorber-splitting) rather than a generic
    # CH_NEDOS/NBANDS resolution problem -- see docs/xas-diagnosis.md.
    # -------------------------------------------------------------------
    xas_variant(
        "02_baseline_reproduction",
        "Does the current production default (CH_NEDOS=1000, CH_SIGMA=0.3, "
        "generous NBANDS, Gamma-only) reproduce the all-zero symptom even "
        "on a 2-atom cell?",
        {},
    )

    # -------------------------------------------------------------------
    # 03/04: CH_NEDOS sweep at fixed (generous) NBANDS -- the primary
    # hypothesis (docs/xas-diagnosis.md point 1-2): the grid is too coarse
    # for how far NBANDS pushes its implicit upper bound.
    # -------------------------------------------------------------------
    xas_variant(
        "03_ch_nedos_5000",
        "Matches the current (2026) official LiCl tutorial's own value "
        "(5x this project's default) for a SHALLOWER edge than Te K -- "
        "does more grid resolution alone recover a non-trivial spectrum?",
        {"CH_NEDOS": 5000},
    )
    xas_variant(
        "04_ch_nedos_20000",
        "Dose-response check on the CH_NEDOS hypothesis: does going "
        "further (20000, an order of magnitude past this project's "
        "default) keep helping, plateau, or make no difference (which "
        "would argue against the resolution hypothesis)?",
        {"CH_NEDOS": 20000},
    )

    # -------------------------------------------------------------------
    # 05: narrow NBANDS instead of "generous" -- tests whether this
    # project's resolve_nbands heuristic (borrowed from LOPTICS) is
    # actively counterproductive for XAS specifically, by needlessly
    # stretching the grid.
    # -------------------------------------------------------------------
    xas_variant(
        "05_narrow_nbands",
        f"NBANDS={narrow_nbands} (occupied + ~15, NOT the 'generously "
        f"doubled/tripled' {generous_nbands} resolve_nbands() recommends) "
        "combined with CH_NEDOS=5000 -- does a NARROWLY targeted band "
        "count (just enough for a modest near-edge window) resolve the "
        "spectrum more cleanly than a wide one, supporting the hypothesis "
        "that 'generous NBANDS' is the wrong model for XAS?",
        {"CH_NEDOS": 5000},
        nbands=narrow_nbands,
    )

    # -------------------------------------------------------------------
    # 06: CH_SIGMA per the wiki's literal recommendation (<=0.001), not
    # every tutorial's actual value (0.3) -- see docs/xas-diagnosis.md's
    # "Not confirmed" section for why this is a genuinely open question,
    # not an assumed fix.
    # -------------------------------------------------------------------
    xas_variant(
        "06_ch_sigma_tiny",
        "VASP wiki's literal CH_SIGMA guidance (<=0.001 eV, 'broaden "
        "yourself in post-processing') vs. every official tutorial's own "
        "INCAR (0.3, this project's current default) -- with CH_NEDOS=5000 "
        "held fixed against variant 03, does the tiny value help, hurt, or "
        "make no visible difference?",
        {"CH_NEDOS": 5000, "CH_SIGMA": 0.001},
    )

    # -------------------------------------------------------------------
    # 07: denser k-mesh -- re-test k-point convergence at the cheap
    # primitive-cell scale (the user already tried 2x2x2 on the 64-atom
    # supercell without success; a primitive cell needs a proportionally
    # much denser mesh for equivalent Brillouin-zone sampling).
    # -------------------------------------------------------------------
    xas_variant(
        "07_kmesh_dense",
        "Denser k-mesh (6x6x6 on the 2-atom primitive cell, roughly "
        "equivalent real-space sampling to a much finer mesh on the "
        "64-atom supercell) combined with CH_NEDOS=5000 -- does k-point "
        "sampling matter here at all, independent of the grid-resolution "
        "hypothesis?",
        {"CH_NEDOS": 5000},
        kpoints=Kpoints.gamma_automatic((6, 6, 6)),
    )

    # -------------------------------------------------------------------
    # 08: FCH instead of XCH -- cheap to rule out, not expected to affect
    # whether the grid is empty (it changes NELECT/background charge, not
    # the energy-grid construction), but free to check alongside everything
    # else.
    # -------------------------------------------------------------------
    variant_dir = output_dir / "08_fch_method"
    if variant_dir.exists():
        shutil.rmtree(variant_dir)
    xas.generate_xas_calculation(
        structure, potcar_path, "Te", variant_dir,
        edge="K", method="fch",
        incar_settings={"CH_NEDOS": 5000}, nbands=generous_nbands,
    )
    _write_variant_notes(
        variant_dir, "08_fch_method",
        "Does the excited-electron treatment (FCH: remove the electron, "
        "uniform background charge) matter at all here, independent of "
        "the grid-resolution hypothesis? Not expected to fix an empty "
        "spectrum by itself -- included because it is nearly free to test.",
        {"CH_NEDOS": 5000, "method": "fch"},
    )
    print(f"  wrote {variant_dir}")

    print(f"\nWrote {len(list(output_dir.iterdir()))} variants under {output_dir}")
    print("See README.md next to this script for what to run and what to check in each OUTCAR.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potcar", required=True, type=Path, help="Real POTCAR with Cd and Te blocks (any order)")
    parser.add_argument("--output-dir", default=Path("xas_diagnostics_out"), type=Path)
    args = parser.parse_args()

    if not args.potcar.exists():
        parser.error(f"--potcar {args.potcar} does not exist")

    generate(args.potcar, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
