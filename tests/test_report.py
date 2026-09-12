"""Tests for doped_spectra.report.analyse_defect -- the no-manual-
tuning, run-on-whatever's-available orchestration layer built on
windows.interesting_windows.

Uses the same synthetic-OUTCAR strategy as tests/test_xps.py (own copy of
the fixture builders, matching this codebase's existing per-test-file
convention rather than a shared import) to get one real, full
generate_xps_calculation -> parse_xps_calculation round trip through
analyse_defect, since XPS's setup/parse layer is the cheapest of the
seven techniques to build a genuine synthetic fixture for.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

from doped_spectra.report import TechniqueResult, analyse_defect  # noqa: E402
from doped_spectra.xps import generate_xps_calculation  # noqa: E402

_MINIMAL_OUTCAR_HEADER = """ vasp.6.6.0 complex

 executed on             LinuxIFC date 2024.01.01  00:00:00

 number of bands    NBANDS=     64

 total plane-waves  NPLWV =     100000

 IBRION =     -1
   ISPIN  =      1    spin polarized calculation?
   LNONCOLLINEAR =      F non collinear calculations
   LSORBIT =      F    spin-orbit coupling

  band No.  band energies     occupation
      1      -5.0000      2.00000
      2       5.0000      0.00000

"""


def _fake_core_state_outcar(natoms: int, eigenvalues: list[dict[str, float]]) -> str:
    header = (
        _MINIMAL_OUTCAR_HEADER
        + f"\n   number of dos      NEDOS =    301   number of ions     NIONS ="
        f"      {natoms}\n"
    )
    lines = [" the core state eigenenergies are"]
    for i, levels in enumerate(eigenvalues, start=1):
        parts = " ".join(f"{ao}   {val:.4f}" for ao, val in levels.items())
        lines.append(f"      {i}- {parts}")
    lines.append(" E-fermi :   0.1302     XC(G=0):  -7.9677    alpha+bet : -5.0607")
    return header + "\n".join(lines) + "\n"


_DEFECT_FRAC_COORDS = [0.0, 0.0, 0.0]


@pytest.fixture
def cdte_64():
    """A v_Cd(0) 2x2x2 CdTe supercell (63 atoms), not the pristine 64 --
    see xas.py's own test suite for the identical construction. This
    matters here specifically: the *pristine* cell has only one
    inequivalent Cd site and one inequivalent Te site (full symmetry), so
    self-referencing (the only mode this module's nmr/xps adapters use)
    has no "other site of the same species" left to build a reference
    mean from at all. Removing one Cd breaks that symmetry into several
    Te (and Cd) distance-from-defect classes, exactly like a real defect
    supercell.
    """
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    structure.remove_sites([0])
    return structure


def _write_xps_calculation(structure, output_dir: Path, perturbed_site: int | None = None) -> Path:
    """A full generate_xps_calculation round trip: every atom gets the
    same baseline 3d binding energy except ``perturbed_site`` (an atom
    *index*, not an inequivalent-site index), which sits several eV off
    -- an isolated, defect-like outlier among an otherwise uniform "bulk"
    of identical sites, i.e. exactly the shape windows.interesting_
    windows's outlier method is meant to catch. If ``perturbed_site`` is
    ``None``, every atom is identical (no outlier -- used for the "just
    check it runs" tests).
    """
    generate_xps_calculation(
        structure, output_dir, method="initial_state", defect_frac_coords=_DEFECT_FRAC_COORDS
    )
    eigenvalues = [{"1s": -571.9, "3d": -11.9} for _ in range(len(structure))]
    if perturbed_site is not None:
        eigenvalues[perturbed_site] = {"1s": -571.9, "3d": -14.9}  # +3 eV binding energy
    (output_dir / "OUTCAR").write_text(_fake_core_state_outcar(len(structure), eigenvalues))
    return output_dir


def test_runs_on_a_single_available_technique(cdte_64, tmp_path):
    """Item 1's explicit requirement: only XPS available -- must not fail
    on the complete absence of every other technique (ir/raman/nmr/xas/
    optical/photoemission)."""
    xps_dir = _write_xps_calculation(cdte_64, tmp_path / "xps")
    output_dir = tmp_path / "report"

    result = analyse_defect(
        bulk_dirs=None,
        defect_dirs={"xps": xps_dir},
        defect_frac_coords=_DEFECT_FRAC_COORDS,
        output_dir=output_dir,
        structure=cdte_64,
    )

    assert result["skipped"] == {}
    assert set(result["techniques"]) == {"xps"}
    assert result["summary_path"] == output_dir / "summary.md"
    assert result["summary_path"].exists()
    assert "xps" in result["summary_path"].read_text()


def test_finds_the_outlier_site_and_writes_a_zoom_figure(cdte_64, tmp_path):
    # Atom 35 is the inequivalent Te representative closest to the vacancy
    # (5.37 Angstrom, vs. 7.06-8.42 Angstrom for the others) -- confirmed
    # directly against generate_xps_calculation's own returned entries for
    # this exact fixture.
    xps_dir = _write_xps_calculation(cdte_64, tmp_path / "xps", perturbed_site=35)
    output_dir = tmp_path / "report"

    result = analyse_defect(
        bulk_dirs=None,
        defect_dirs={"xps": xps_dir},
        defect_frac_coords=_DEFECT_FRAC_COORDS,
        output_dir=output_dir,
        structure=cdte_64,
    )

    xps_entry = result["techniques"]["xps"]
    assert len(xps_entry["windows"]) >= 1
    assert xps_entry["figures"][0] == output_dir / "xps_overview.png"
    assert xps_entry["figures"][0].exists()
    # One zoom figure per window, in the same order.
    assert len(xps_entry["figures"]) == 1 + len(xps_entry["windows"])
    for fig in xps_entry["figures"][1:]:
        assert fig.exists()

    summary_text = result["summary_path"].read_text()
    assert "site 35" in summary_text  # the perturbed site's own atomic assignment


def test_skips_a_technique_that_fails_to_parse_without_aborting_the_others(cdte_64, tmp_path):
    xps_dir = _write_xps_calculation(cdte_64, tmp_path / "xps")
    output_dir = tmp_path / "report"

    result = analyse_defect(
        bulk_dirs=None,
        # "nmr" points at a directory with no manifest/OUTCAR at all --
        # nmr.parse_nmr_calculation must raise, and analyse_defect must
        # record that and move on rather than propagating it.
        defect_dirs={"xps": xps_dir, "nmr": tmp_path / "does_not_exist"},
        defect_frac_coords=_DEFECT_FRAC_COORDS,
        output_dir=output_dir,
        structure=cdte_64,
    )

    assert "xps" in result["techniques"]
    assert "nmr" in result["skipped"]
    assert result["skipped"]["nmr"]  # a non-empty reason string
    assert "nmr" in result["summary_path"].read_text()


def test_unrequested_techniques_are_neither_run_nor_reported_as_skipped(cdte_64, tmp_path):
    xps_dir = _write_xps_calculation(cdte_64, tmp_path / "xps")
    result = analyse_defect(
        bulk_dirs=None,
        defect_dirs={"xps": xps_dir},
        defect_frac_coords=_DEFECT_FRAC_COORDS,
        output_dir=tmp_path / "report",
        structure=cdte_64,
    )
    # "ir"/"raman"/... were never asked for -- absent from both dicts, not
    # a "skipped, here's why" entry (that's reserved for a technique that
    # *was* requested but failed).
    assert set(result["skipped"]) <= {"ir", "raman", "nmr", "xas", "optical", "photoemission"}
    for kind in ("ir", "raman", "xas", "optical", "photoemission"):
        assert kind not in result["techniques"]
        assert kind not in result["skipped"]


def test_max_zooms_caps_figures_and_windows(cdte_64, tmp_path):
    generate_xps_calculation(
        cdte_64, tmp_path / "xps", method="initial_state", defect_frac_coords=_DEFECT_FRAC_COORDS
    )
    eigenvalues = [{"1s": -571.9, "3d": -11.9} for _ in range(len(cdte_64))]
    # Three outliers at real inequivalent-site representative indices
    # (0=Cd, 31 and 35=Te -- confirmed against generate_xps_calculation's
    # own returned entries for this fixture; any other atom index would
    # never actually be looked up), well separated in binding energy from
    # each other and from the baseline, so each gets its own window.
    for i, delta in zip((0, 31, 35), (2.0, 5.0, -3.0)):
        eigenvalues[i] = {"1s": -571.9, "3d": -11.9 - delta}
    (tmp_path / "xps" / "OUTCAR").write_text(_fake_core_state_outcar(len(cdte_64), eigenvalues))

    result = analyse_defect(
        bulk_dirs=None,
        defect_dirs={"xps": tmp_path / "xps"},
        defect_frac_coords=_DEFECT_FRAC_COORDS,
        output_dir=tmp_path / "report",
        structure=cdte_64,
        max_zooms=1,
    )

    entry = result["techniques"]["xps"]
    assert len(entry["windows"]) == 1
    assert len(entry["figures"]) == 2  # overview + exactly one zoom


def test_technique_result_is_a_plain_dataclass():
    # Public per module docstring's own documented return contract.
    from doped_spectra.core import Spectrum

    spectrum = Spectrum(positions=[1.0], intensities=[1.0], kind="xps", units="eV", is_stick=True)
    result = TechniqueResult(kind="xps", spectrum=spectrum)
    assert result.reference is None
    assert result.site_info is None


# ---------------------------------------------------------------------------
# nmr against a separate bulk directory (the non-self-referencing branch)
# ---------------------------------------------------------------------------


def _write_nmr_calculation(structure, output_dir: Path) -> Path:
    """A full generate_nmr_calculation round trip with a synthetic LCHIMAG
    OUTCAR -- one isotropic CSA block per ion, own copy of the builder per
    this file's stated convention (see the module docstring)."""
    from doped_spectra.nmr import generate_nmr_calculation

    generate_nmr_calculation(structure, output_dir, calc_type="shielding")
    lines = [
        " --------------------------------------------------------------------------",
        "  CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))",
        "  for chemical shielding  (including the isotropic core contribution)",
        " --------------------------------------------------------------------------",
        "                EXCLUDING G=0 CONTRIBUTION              INCLUDING G=0 CONTRIBUTION        ",
        " --------------------------------------------------------------------------",
        " ion  BDIR            X           Y           Z                X           Y           Z",
        "         (   iso_shield        span        skew ) (   iso_shield        span        skew )",
        " --------------------------------------------------------------------------",
    ]
    for i in range(1, len(structure) + 1):
        iso = 100.0 + i
        lines.append(f"   {i}     1    {iso:.4f}      0.0000      0.0000        {iso:.4f}      0.0000      0.0000")
        lines.append(f"         2       0.0000   {iso:.4f}      0.0000          0.0000   {iso:.4f}      0.0000")
        lines.append(f"         3       0.0000      0.0000   {iso:.4f}           0.0000      0.0000   {iso:.4f}")
        lines.append(f"         (    {iso:.4f}      0.0000      0.0000 ) (    {iso:.4f}      0.0000      0.0000 )")
        lines.append("")
    lines += [
        " --------------------------------------------------------------------------",
        " IF SPAN.EQ.0, THEN SKEW IS ILL-DEFINED",
        " --------------------------------------------------------------------------",
    ]
    text = _MINIMAL_OUTCAR_HEADER + " LCHIMAG   =      T\n" + "\n".join(lines) + "\n"
    (output_dir / "OUTCAR").write_text(text)
    return output_dir


def test_nmr_bulk_reference_does_not_get_the_defect_structure(cdte_64, tmp_path):
    """``structure`` is the *defect* supercell, so ``_adapt_nmr`` must not
    forward it to the separate bulk directory's parse -- that directory has
    its own POSCAR with a different site count (64 pristine vs 63 here).

    Regression: it used to be passed to both parses, so the bulk parse
    indexed a 63-entry species list with the pristine cell's 64th ion
    (``IndexError``, surfacing as a silently skipped technique) -- and where
    the counts happened to match, it mislabelled the reference species so
    ``nmr_shifts``' per-species means mixed Cd with Te.
    """
    pristine = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    pristine.make_supercell([2, 2, 2])
    assert len(pristine) == len(cdte_64) + 1

    defect_dir = _write_nmr_calculation(cdte_64, tmp_path / "defect_nmr")
    bulk_dir = _write_nmr_calculation(pristine, tmp_path / "bulk_nmr")

    result = analyse_defect(
        bulk_dirs={"nmr": bulk_dir},
        defect_dirs={"nmr": defect_dir},
        defect_frac_coords=None,  # forces the bulk-reference branch
        output_dir=tmp_path / "report",
        structure=cdte_64,
    )

    assert result["skipped"] == {}
    assert set(result["techniques"]) == {"nmr"}
