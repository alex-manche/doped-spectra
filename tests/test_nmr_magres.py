"""Tests for the Magres (``NMRCAR.magres``) shielding path and the
OUTCAR-format guards around it.

There is no real ``NMRCAR.magres`` in this project (VASP 6.6.0 writes
one; nobody has run it here yet), so the reader is exercised two ways,
neither of which pretends to be that file:

1. **A round trip through ASE's own writer** -- ``write_magres`` then
   ``read_magres`` -- which pins *this package's* handling of what ASE
   returns (array shapes, units, per-species atom labels) without
   guessing at the format's byte layout.
2. **Against the real OUTCAR**, by building a Magres file whose values
   are the real CdTe fixture's own shieldings and checking that the
   cross-check accepts it -- and that a perturbed one is refused. That
   is the mechanism which will pin the first real Magres file the moment
   one exists.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase.io.magres")

from doped_spectra._magres import (  # noqa: E402
    MAGRES_FILENAME,
    read_magres_shielding,
)
from doped_spectra.nmr import parse_nmr_calculation  # noqa: E402

_REAL_LCHIMAG_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_LCHIMAG_OUTCAR"

# The real fixture's own values, pinned in tests/test_nmr.py.
_REAL_CD_SIGMA_ISO_PPM = 3513.6763
_REAL_TE_SIGMA_ISO_PPM = -35384.8817


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_magres(path: Path, species: list[str], isos: list[float], units: str = "ppm") -> Path:
    """A Magres file with isotropic ``ms`` tensors, written by ASE's own
    writer so the format is never hand-assembled here."""
    from ase import Atoms
    from ase.io.magres import write_magres

    atoms = Atoms(
        symbols=species,
        positions=[[1.0 * index, 0.0, 0.0] for index in range(len(species))],
        cell=np.eye(3) * 30.0,
        pbc=True,
    )
    atoms.new_array("ms", np.array([np.eye(3) * iso for iso in isos]))
    atoms.info["magres_units"] = {"ms": units}
    with open(path, "w", encoding="utf-8") as handle:
        write_magres(handle, atoms)
    return path


def _real_cdte_dir(tmp_path: Path) -> tuple[Path, list[str], list[float]]:
    """The real 64-atom CdTe LCHIMAG OUTCAR in its own directory, plus the
    species/shielding sequence a matching Magres file would carry (ions
    1-32 Cd, 33-64 Te -- the ordering pinned in tests/test_nmr.py)."""
    directory = tmp_path / "cdte"
    directory.mkdir()
    shutil.copy(_REAL_LCHIMAG_OUTCAR, directory / "OUTCAR")
    species = ["Cd"] * 32 + ["Te"] * 32
    isos = [_REAL_CD_SIGMA_ISO_PPM] * 32 + [_REAL_TE_SIGMA_ISO_PPM] * 32
    return directory, species, isos


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------


def test_magres_round_trip_through_ase(tmp_path):
    path = _write_magres(tmp_path / MAGRES_FILENAME, ["Cd", "Te"], [3513.6763, -35384.8817])
    data = read_magres_shielding(path)

    assert data["units"] == "ppm"
    assert data["species"] == ["Cd", "Te"]
    assert data["cs_tensor_ppm"].shape == (2, 3, 3)
    assert data["sigma_iso_ppm"] == pytest.approx([3513.6763, -35384.8817])
    # The format is versioned, and that version is provenance.
    assert data["magres_version"] is not None
    assert "magres" in data["magres_version"]


def test_magres_reader_refuses_units_it_has_not_been_checked_against(tmp_path):
    path = _write_magres(tmp_path / MAGRES_FILENAME, ["Cd"], [1.0], units="Hartree")
    # Either layer may refuse: ASE's own reader validates the format's
    # declared units first ("Unrecognized units: ms Hartree"), and
    # _magres.py keeps its own check as defence in depth. What matters is
    # that nothing converts on an assumption.
    with pytest.raises((ValueError, RuntimeError), match="[Uu]nits"):
        read_magres_shielding(path)


def test_magres_reader_refuses_a_file_with_no_shielding(tmp_path):
    """An EFG-only or truncated Magres file: nothing to read as a
    shielding, so say so rather than returning an empty site list."""
    from ase import Atoms
    from ase.io.magres import write_magres

    atoms = Atoms("Cd", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 10.0, pbc=True)
    path = tmp_path / MAGRES_FILENAME
    with open(path, "w", encoding="utf-8") as handle:
        write_magres(handle, atoms)

    with pytest.raises(ValueError, match="no 'ms'"):
        read_magres_shielding(path)


# ---------------------------------------------------------------------------
# Cross-checking against the real OUTCAR
# ---------------------------------------------------------------------------


def test_auto_crosschecks_the_outcar_against_a_matching_magres(tmp_path):
    """Both sources present and agreeing: the OUTCAR's (richer, pinned)
    values are returned, and the metadata records that a cross-check
    actually ran rather than merely that a file was there."""
    directory, species, isos = _real_cdte_dir(tmp_path)
    _write_magres(directory / MAGRES_FILENAME, species, isos)

    result = parse_nmr_calculation(directory)

    assert result.metadata["shielding_source"] == "outcar+magres"
    assert "agreed on 64 site(s)" in result.metadata["magres_crosscheck"]
    assert result.sites[0].sigma_iso_ppm == pytest.approx(_REAL_CD_SIGMA_ISO_PPM)
    # The OUTCAR path still fills both conventions and the summary
    # fields -- using Magres as a check costs nothing.
    assert result.sites[0].sigma_iso_ppm_excl_g0 is not None
    assert result.sites[0].span_ppm is not None


def test_disagreeing_sources_are_refused_rather_than_ranked(tmp_path):
    """One site perturbed well beyond the tolerance. Neither source is
    "the winner": a disagreement means one is being read wrongly."""
    directory, species, isos = _real_cdte_dir(tmp_path)
    isos = list(isos)
    isos[7] += 12.0
    _write_magres(directory / MAGRES_FILENAME, species, isos)

    with pytest.raises(ValueError, match="disagree on sigma_iso"):
        parse_nmr_calculation(directory)


def test_crosscheck_tolerates_printing_precision(tmp_path):
    """The OUTCAR prints 4 decimals, so the two sources can differ in the
    last digit; that must not raise."""
    directory, species, isos = _real_cdte_dir(tmp_path)
    isos = [iso + 0.00004 for iso in isos]
    _write_magres(directory / MAGRES_FILENAME, species, isos)

    result = parse_nmr_calculation(directory)
    assert result.metadata["shielding_source"] == "outcar+magres"


def test_crosscheck_tolerance_scales_with_the_shielding(tmp_path):
    """A flat absolute tolerance is wrong for a heavy nucleus: VASP's own
    NMRCAR.magres printing precision is unknown here, and a
    significant-figure format would put its rounding *above* a 0.05 ppm
    floor on the -35385 ppm 125Te shielding in this fixture. A false
    refusal there teaches the reflex of switching the cross-check off,
    which is worse than no cross-check.

    0.2 ppm on Te (|sigma| ~ 35385, tolerance ~ 0.354) is inside its
    tolerance; the same 0.2 ppm on Cd (|sigma| ~ 3514, tolerance = the
    0.05 floor) is not."""
    from doped_spectra.nmr import _crosscheck_tolerance_ppm

    assert _crosscheck_tolerance_ppm(_REAL_TE_SIGMA_ISO_PPM) == pytest.approx(0.3538, abs=1e-3)
    assert _crosscheck_tolerance_ppm(_REAL_CD_SIGMA_ISO_PPM) == pytest.approx(0.05)
    assert _crosscheck_tolerance_ppm(0.0) == pytest.approx(0.05)  # floor, never zero

    directory, species, isos = _real_cdte_dir(tmp_path)
    perturbed = [iso + (0.2 if symbol == "Te" else 0.0) for symbol, iso in zip(species, isos)]
    _write_magres(directory / MAGRES_FILENAME, species, perturbed)
    assert parse_nmr_calculation(directory).metadata["shielding_source"] == "outcar+magres"

    perturbed = [iso + (0.2 if symbol == "Cd" else 0.0) for symbol, iso in zip(species, isos)]
    _write_magres(directory / MAGRES_FILENAME, species, perturbed)
    with pytest.raises(ValueError, match="disagree on sigma_iso"):
        parse_nmr_calculation(directory)


def test_crosscheck_names_the_worst_offender_not_the_largest_shielding(tmp_path):
    """Ranked by how far each site exceeds *its own* tolerance: a small
    absolute disagreement on Cd must be reported ahead of a larger, but
    within-tolerance, one on Te."""
    directory, species, isos = _real_cdte_dir(tmp_path)
    perturbed = list(isos)
    perturbed[0] += 0.5  # Cd, site 0: well past its 0.05 ppm floor
    perturbed[40] += 0.3  # Te, site 40: inside its ~0.354 ppm tolerance
    _write_magres(directory / MAGRES_FILENAME, species, perturbed)

    with pytest.raises(ValueError, match="site 0 is"):
        parse_nmr_calculation(directory)


def test_atom_count_mismatch_between_sources_is_refused(tmp_path):
    directory, species, isos = _real_cdte_dir(tmp_path)
    _write_magres(directory / MAGRES_FILENAME, species[:10], isos[:10])

    with pytest.raises(ValueError, match="not two views of the same calculation"):
        parse_nmr_calculation(directory)


# ---------------------------------------------------------------------------
# Magres as the source
# ---------------------------------------------------------------------------


def test_forcing_magres_fills_one_convention_and_leaves_the_other_none(tmp_path):
    """Amendment B, pinned: the Magres file carries the INCLUDING-G=0
    convention only, so the parallel EXCLUDING fields stay ``None`` --
    the two-convention shape stays in the model (``nmr_shifts`` still
    refuses to mix conventions) instead of being collapsed into one
    number. span/skew are also ``None``: they are VASP's own summary of
    the tensor, not in a Magres file, and are not derived here."""
    directory, species, isos = _real_cdte_dir(tmp_path)
    _write_magres(directory / MAGRES_FILENAME, species, isos)

    result = parse_nmr_calculation(directory, shielding_source="magres")

    assert result.metadata["shielding_source"] == "magres"
    assert result.g0_convention == "including"
    site = result.sites[0]
    assert site.sigma_iso_ppm == pytest.approx(_REAL_CD_SIGMA_ISO_PPM)
    assert site.cs_tensor_ppm is not None
    assert site.sigma_iso_ppm_excl_g0 is None
    assert site.cs_tensor_ppm_excl_g0 is None
    assert site.span_ppm is None
    assert site.skew is None


def test_magres_atom_order_mismatch_is_refused(tmp_path):
    """Magres indexes atoms per species, so a permuted list is a real
    possibility -- and putting one atom's shielding on another's site is
    something nothing downstream could catch."""
    from pymatgen.core import Lattice, Structure

    directory, species, isos = _real_cdte_dir(tmp_path)
    permuted = ["Te"] * 32 + ["Cd"] * 32
    _write_magres(directory / MAGRES_FILENAME, permuted, isos)

    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])

    with pytest.raises(ValueError, match="atom order does not match"):
        parse_nmr_calculation(directory, structure=structure, shielding_source="magres")


def test_magres_is_the_fallback_when_the_outcar_block_is_unusable(tmp_path):
    """No CSA block, but a Magres file: read it, and *say* so."""
    directory = tmp_path / "no_csa"
    directory.mkdir()
    (directory / "OUTCAR").write_text(
        " vasp.6.6.0 complex\n"
        " LCHIMAG   =      T\n"
        "   ISPIN  =      1    spin polarized calculation?\n"
        "   LNONCOLLINEAR =      F non collinear calculations\n"
        "   LSORBIT =      F    spin-orbit coupling\n\n"
        "  band No.  band energies     occupation\n"
        "      1      -5.0000      2.00000\n"
        "      2       5.0000      0.00000\n\n"
    )
    _write_magres(directory / MAGRES_FILENAME, ["Cd", "Te"], [10.0, 20.0])

    with pytest.warns(UserWarning, match="no readable CSA tensor block"):
        result = parse_nmr_calculation(directory)

    assert result.metadata["shielding_source"] == "magres"
    assert [site.sigma_iso_ppm for site in result.sites] == pytest.approx([10.0, 20.0])


def test_forcing_magres_without_the_file_raises(tmp_path):
    directory, _species, _isos = _real_cdte_dir(tmp_path)
    with pytest.raises(FileNotFoundError, match=MAGRES_FILENAME):
        parse_nmr_calculation(directory, shielding_source="magres")


def test_forcing_outcar_ignores_a_present_magres_file(tmp_path):
    """The escape hatch in the other direction: no cross-check, no
    Magres read, and the metadata says plain "outcar"."""
    directory, species, isos = _real_cdte_dir(tmp_path)
    isos = list(isos)
    isos[3] += 500.0  # would fail the cross-check if one ran
    _write_magres(directory / MAGRES_FILENAME, species, isos)

    result = parse_nmr_calculation(directory, shielding_source="outcar")
    assert result.metadata["shielding_source"] == "outcar"


def test_unknown_shielding_source_is_refused(tmp_path):
    """Checked eagerly: the error must not depend on which files exist."""
    directory, _species, _isos = _real_cdte_dir(tmp_path)
    with pytest.raises(ValueError, match='must be "auto", "outcar" or "magres"'):
        parse_nmr_calculation(directory, shielding_source="whatever")
    with pytest.raises(ValueError, match='must be "auto", "outcar" or "magres"'):
        parse_nmr_calculation(tmp_path / "nonexistent", shielding_source="whatever")


# ---------------------------------------------------------------------------
# OUTCAR-format guards
# ---------------------------------------------------------------------------


def test_lnmrleg_output_is_refused_not_sign_flipped(tmp_path):
    """LNMRLEG=.TRUE. is VASP's pre-6.6.0 format, which prints the
    chemical *shift* (negated shielding). This parser reads the
    iso_shield column with no sign flip, so reading a legacy block would
    invert every value -- silently. Refused."""
    directory, _species, _isos = _real_cdte_dir(tmp_path)
    outcar = directory / "OUTCAR"
    # Inserted into the INCAR echo at the top of the file, where VASP
    # would have written it (matching a literal from further down the
    # real OUTCAR is brittle -- an earlier version of this test silently
    # replaced nothing and passed for the wrong reason).
    outcar.write_text(outcar.read_text().replace(" INCAR:", " INCAR:\n   LNMRLEG = .TRUE.", 1))
    assert "LNMRLEG" in outcar.read_text()

    with pytest.raises(ValueError, match="LNMRLEG"):
        parse_nmr_calculation(directory)


def test_lnmrleg_false_is_not_refused(tmp_path):
    """The default. A guard that also fired on ``.FALSE.`` would make
    every explicit non-legacy run unreadable."""
    directory, _species, _isos = _real_cdte_dir(tmp_path)
    outcar = directory / "OUTCAR"
    outcar.write_text(outcar.read_text().replace(" INCAR:", " INCAR:\n   LNMRLEG = .FALSE.", 1))
    assert "LNMRLEG" in outcar.read_text()

    result = parse_nmr_calculation(directory)
    assert result.sites[0].sigma_iso_ppm == pytest.approx(_REAL_CD_SIGMA_ISO_PPM)


def test_older_vasp_version_warns_but_still_parses(tmp_path):
    directory, _species, _isos = _real_cdte_dir(tmp_path)
    outcar = directory / "OUTCAR"
    outcar.write_text(outcar.read_text().replace("vasp.6.6.0", "vasp.6.4.3", 1))

    with pytest.warns(UserWarning, match="pinned against 6.6.0 output"):
        result = parse_nmr_calculation(directory)
    assert result.metadata["vasp_version"] == "6.4.3"
    assert result.sites[0].sigma_iso_ppm == pytest.approx(_REAL_CD_SIGMA_ISO_PPM)


def test_vasp_version_is_recorded_for_a_current_run(tmp_path):
    directory, _species, _isos = _real_cdte_dir(tmp_path)
    result = parse_nmr_calculation(directory)
    assert result.metadata["vasp_version"] == "6.6.0"
    assert result.metadata["shielding_source"] == "outcar"
