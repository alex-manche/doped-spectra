"""Tests for the ``LHYPERFINE`` parsing path: the three tables VASP
prints, the separate core-polarisation term, and the ``NGYROMAG`` guard.

No real LHYPERFINE OUTCAR exists in this project, so the fixtures here
are hand-built in VASP's documented layout -- the same standing risk the
EFG path carries, recorded in ``nmr.py``'s module docstring rather than
papered over. What *is* pinned here is everything around the numbers:
that A_1c is never folded into A_tot silently, and that an OUTCAR whose
NGYROMAG cannot be trusted is refused rather than scaled by a guess.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra.nmr import (
    gyromagnetic_ratio_from_moment,
    ngyromag_for,
    parse_nmr_calculation,
)
from doped_spectra.nmr_validity import NMRValidityError

# One Fe(III)-like site pair plus a P site, with a deliberately large,
# opposite-sign core term: A_1c is what this file exists to keep visible.
_CONTACT_ROWS = [
    # (A_pw, A_1PS, A_1AE, A_1c, A_tot)
    (0.056, 0.056, 3.321, -0.900, 3.377),
    (0.056, 0.056, 3.321, -0.900, 3.377),
    (-0.002, -0.002, -0.051, 0.010, -0.055),
]
_DIPOLAR_ROWS = [
    (-0.120, 0.450, -0.780, 0.010, 0.030, 0.050),
    (-0.120, 0.450, -0.780, 0.010, 0.030, 0.050),
    (0.001, 0.002, -0.003, 0.000, 0.000, 0.000),
]
_TOTAL_ROWS = [
    (2.600, 2.590, 3.900, 0.003),
    (2.600, 2.590, 3.900, 0.003),
    (-0.050, -0.052, -0.060, 0.030),
]


def _ngyromag(incar) -> list[float]:
    """NGYROMAG read back from a written INCAR, as floats. pymatgen
    2025.10.7 does not know it is a list tag: it returns the raw string,
    or a single float for one species."""
    value = incar["NGYROMAG"]
    if isinstance(value, str):
        return [float(v) for v in value.split()]
    return [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)]


def _hyperfine_outcar(
    *,
    ngyromag: str | None = "11.262 17.235",
    moments: list[float] | None = None,
    total_magnetisation: float | None = None,
    ions_per_type: str = "2  1",
    contact_rows=_CONTACT_ROWS,
    dipolar_rows=_DIPOLAR_ROWS,
    total_rows=_TOTAL_ROWS,
) -> str:
    """An LHYPERFINE OUTCAR in VASP's documented layout.

    The three table headers are written exactly as the wiki (and
    pymatgen's ``read_fermi_contact_shift``, which reads them) documents
    them -- including the ``(convention: |A_zz| > |A_xx| > |A_yy|)``
    line, which is part of the header pymatgen matches on.

    ``moments`` writes the per-site ``magnetization (x)`` table: a
    hyperfine calculation is spin-polarised by construction ("Spin
    -polarized calculations ISPIN = 2 must be used", VASP wiki), and
    nmr_validity refuses ``HYPERFINE`` unless real local moments are
    actually there.

    ``total_magnetisation`` defaults to the **sum of the moments**, i.e.
    a self-consistent file. That matters: nmr_validity treats a non-zero
    total as one-way proof of magnetism, so a fixture that wrote a large
    total alongside negligible per-site moments would be internally
    contradictory and would test the wrong branch (an earlier version of
    this builder did exactly that). Pass an explicit value only to model
    a real disagreement -- e.g. ``0.0`` for the antiferromagnetic
    cancellation that makes the total uninformative.
    """
    moments = [4.21, 4.21, 0.01] if moments is None else moments
    if total_magnetisation is None:
        total_magnetisation = float(sum(moments))
    lines = [
        " vasp.6.6.0 06Mar2026 (build Mar 23 2026 15:18:43) complex",
        "",
        " INCAR:",
        "   LHYPERFINE = True",
        "   ISPIN = 2",
    ]
    if ngyromag is not None:
        lines.append(f"   NGYROMAG = {ngyromag}")
    lines += [
        "",
        " number of bands    NBANDS=     64",
        "",
        " total plane-waves  NPLWV =     100000",
        "",
        f"   number of dos      NEDOS =    301   number of ions     NIONS =      {len(contact_rows)}",
        f"   ions per type =              {ions_per_type}",
        "   ISPIN  =      2    spin polarized calculation?",
        "   LNONCOLLINEAR =      F non collinear calculations",
        "   LSORBIT =      F    spin-orbit coupling",
        "",
        f" number of electron    120.0000000 magnetization     {total_magnetisation:.7f}",
        "",
        "  band No.  band energies     occupation",
        "      1      -5.0000      1.00000",
        "      2       5.0000      0.00000",
        "",
    ]
    if moments:
        lines += [
            " magnetization (x)",
            "",
            "# of ion       s       p       d       tot",
            "------------------------------------------",
        ]
        for index, moment in enumerate(moments, start=1):
            lines.append(f"    {index}        0.001   0.004   {moment - 0.005:.3f}   {moment:.3f}")
        lines += [
            "--------------------------------------------------",
            f"tot          0.003   0.012   {sum(moments) - 0.015:.3f}   {sum(moments):.3f}",
            "",
        ]

    lines += [
        " Fermi contact (isotropic) hyperfine coupling parameter (MHz)",
        " -------------------------------------------------------------",
        " ion      A_pw      A_1PS     A_1AE     A_1c      A_tot",
        " -------------------------------------------------------------",
    ]
    for index, row in enumerate(contact_rows, start=1):
        lines.append(f"   {index}   " + "   ".join(f"{value:9.3f}" for value in row))
    lines += [
        " -------------------------------------------------------------",
        "",
        " Dipolar hyperfine coupling parameters (MHz)",
        " ---------------------------------------------------",
        " ion      A_xx      A_yy      A_zz      A_xy      A_xz      A_yz",
        " ---------------------------------------------------",
    ]
    for index, row in enumerate(dipolar_rows, start=1):
        lines.append(f"   {index}   " + "   ".join(f"{value:9.3f}" for value in row))
    lines += [
        " ---------------------------------------------------",
        "",
        " Total hyperfine coupling parameters after diagonalization (MHz)",
        " (convention: |A_zz| > |A_xx| > |A_yy|)",
        " ---------------------------------------------------",
        " ion      A_xx      A_yy      A_zz     asymmetry (A_yy - A_xx)/ A_zz",
        " ---------------------------------------------------",
    ]
    for index, row in enumerate(total_rows, start=1):
        lines.append(f"   {index}   " + "   ".join(f"{value:9.3f}" for value in row))
    lines += [" ---------------------------------------------------", ""]
    return "\n".join(lines) + "\n"


@pytest.fixture
def cdte_structure():
    """Cd then Te -- the two negative-gamma species this package's own
    target system is made of, which is why the sign tests use it."""
    return Structure(
        Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


@pytest.fixture
def fe2p_structure():
    """Two Fe and one P, matching the fixtures' ions-per-type and the
    NGYROMAG order (Fe then P)."""
    return Structure(
        Lattice.cubic(6.0),
        ["Fe", "Fe", "P"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
    )


def _write(tmp_path: Path, **kwargs) -> Path:
    directory = tmp_path / "hyperfine"
    directory.mkdir(exist_ok=True)
    (directory / "OUTCAR").write_text(_hyperfine_outcar(**kwargs))
    return directory


# ---------------------------------------------------------------------------
# The happy path, and the core term
# ---------------------------------------------------------------------------


def test_hyperfine_is_recognised_and_parsed(tmp_path, fe2p_structure):
    directory = _write(tmp_path)
    result = parse_nmr_calculation(directory, structure=fe2p_structure)

    assert result.calc_type == "hyperfine"
    assert result.metadata["nmr_validity"]["observable"] == "hyperfine"
    assert result.metadata["nmr_validity"]["system_class"] == "magnetic_insulator"
    assert len(result.sites) == 3

    site = result.sites[0]
    assert site.species == "Fe"
    assert site.a_pw_mhz == pytest.approx(0.056)
    assert site.a_1ps_mhz == pytest.approx(0.056)
    assert site.a_1ae_mhz == pytest.approx(3.321)
    assert site.a_1c_mhz == pytest.approx(-0.900)
    assert site.a_tot_mhz == pytest.approx(3.377)


def test_core_term_is_reported_separately_and_never_folded_in(tmp_path, fe2p_structure):
    """The whole point of the two fields: VASP's A_tot excludes A_1c ("We
    have chosen NOT to include the core contributions A1c in Atot"), and
    A_1c here is a quarter of the coupling with the opposite sign. The
    parser reports both and chooses neither."""
    result = parse_nmr_calculation(_write(tmp_path), structure=fe2p_structure)
    site = result.sites[0]

    assert site.a_tot_mhz == pytest.approx(3.377)  # VASP's own column
    assert site.a_tot_plus_1c_mhz == pytest.approx(3.377 - 0.900)  # with core
    assert site.a_tot_plus_1c_mhz == pytest.approx(site.a_tot_mhz + site.a_1c_mhz)
    # ... and the difference is large enough that picking silently would
    # matter: >20% here.
    assert abs(site.a_1c_mhz / site.a_tot_mhz) > 0.2
    # The metadata says which convention each field is, in words.
    assert "NOT to include" in result.metadata["hyperfine_core_term"]


def test_dipolar_tensor_is_assembled_symmetrically(tmp_path, fe2p_structure):
    result = parse_nmr_calculation(_write(tmp_path), structure=fe2p_structure)
    tensor = result.sites[0].a_dipolar_tensor_mhz

    assert tensor.shape == (3, 3)
    assert np.allclose(tensor, tensor.T)
    assert tensor[0, 0] == pytest.approx(-0.120)
    assert tensor[2, 2] == pytest.approx(-0.780)
    assert tensor[0, 1] == pytest.approx(0.010)
    assert tensor[1, 2] == pytest.approx(0.050)


def test_diagonalised_total_is_stored_verbatim(tmp_path, fe2p_structure):
    """Stored as VASP printed it, in VASP's own labelling convention --
    not re-sorted here, because re-deriving principal components under a
    named convention is separate work with its own tests."""
    result = parse_nmr_calculation(_write(tmp_path), structure=fe2p_structure)
    site = result.sites[0]

    assert site.a_total_principal_mhz == pytest.approx([2.600, 2.590, 3.900])
    assert site.a_total_asymmetry == pytest.approx(0.003)


def _last_row_of_three(text: str, edit) -> str:
    """``text`` with the last line whose first field is ``3`` (the third
    site's row in the last table it appears in) passed through ``edit``."""
    lines = text.splitlines()
    last = max(i for i, line in enumerate(lines) if line.split()[:1] == ["3"])
    lines[last] = edit(lines[last])
    return "\n".join(lines) + "\n"


def test_a_species_at_ngyromag_zero_parses(tmp_path, fe2p_structure):
    """A species with no sourced ratio is written at NGYROMAG = 0 (the Ti,
    Nb or Mo dopant of a real NFPP run), and VASP prints its sites'
    asymmetry, (A_yy - A_xx)/A_zz with A_zz = 0, as NaN. That row once
    emptied all three tables through pymatgen's reader, and the finished
    run was refused as having no contact table."""
    text = _hyperfine_outcar(
        ngyromag="11.262 0.0",
        contact_rows=[*_CONTACT_ROWS[:2], (0.0,) * 5],
        dipolar_rows=[*_DIPOLAR_ROWS[:2], (0.0,) * 6],
        total_rows=[*_TOTAL_ROWS[:2], (0.0,) * 4],
    )
    # As VASP 6.6.0 writes it: "  33       0.000     0.000     0.000         NaN".
    text = _last_row_of_three(text, lambda line: line.rsplit(None, 1)[0] + "         NaN")
    directory = tmp_path / "ngyromag_zero"
    directory.mkdir()
    (directory / "OUTCAR").write_text(text)

    result = parse_nmr_calculation(directory, structure=fe2p_structure)

    assert len(result.sites) == 3
    fe, zero = result.sites[0], result.sites[2]
    assert fe.a_tot_mhz == pytest.approx(3.377)
    assert fe.a_total_principal_mhz == pytest.approx([2.600, 2.590, 3.900])
    assert zero.gyromagnetic_ratio_mhz_per_t == 0.0
    assert zero.a_tot_mhz == 0.0
    assert zero.a_total_principal_mhz == pytest.approx([0.0, 0.0, 0.0])
    assert np.isnan(zero.a_total_asymmetry)  # verbatim, as printed
    assert result.metadata["n_total_rows"] == 3


def test_an_unreadable_row_in_a_later_table_is_refused(tmp_path, fe2p_structure):
    """NaN is accepted where VASP prints it, the asymmetry, and nowhere
    else. A row that does not read leaves its table short, and the parse
    refuses rather than leave those sites without it."""
    row = "   3       0.001       0.002      -0.003"  # the third dipolar row, as _hyperfine_outcar writes it
    text = _hyperfine_outcar()
    assert text.count(row) == 1
    text = text.replace(row, row.replace("0.001", "*****"))  # VASP's overflow
    directory = tmp_path / "unreadable"
    directory.mkdir()
    (directory / "OUTCAR").write_text(text)

    with pytest.raises(ValueError, match="Dipolar hyperfine coupling parameters"):
        parse_nmr_calculation(directory, structure=fe2p_structure)


def test_gyromagnetic_ratio_is_recorded_per_site(tmp_path, fe2p_structure):
    """Without it the MHz values have no meaning, so which ratio scaled
    which site is part of the result, not an assumption."""
    result = parse_nmr_calculation(_write(tmp_path), structure=fe2p_structure)

    assert [site.gyromagnetic_ratio_mhz_per_t for site in result.sites] == pytest.approx(
        [11.262, 11.262, 17.235]
    )
    assert result.metadata["ngyromag_mhz_per_t"] == pytest.approx([11.262, 17.235])


# ---------------------------------------------------------------------------
# The NGYROMAG guard
# ---------------------------------------------------------------------------


def test_missing_ngyromag_is_refused(tmp_path, fe2p_structure):
    """VASP's default is NTYP*1.0, so an absent tag means every A value
    was scaled by 1 MHz/T and is meaningless -- and unrecoverable after
    the fact, since the ratio is baked into the printed numbers."""
    directory = _write(tmp_path, ngyromag=None)
    with pytest.raises(ValueError, match="no NGYROMAG"):
        parse_nmr_calculation(directory, structure=fe2p_structure)


def test_all_default_ngyromag_is_refused(tmp_path, fe2p_structure):
    """Explicitly writing the default is indistinguishable from omitting
    it, and no stable nucleus has gamma/2pi = 1 MHz/T."""
    directory = _write(tmp_path, ngyromag="1.0 1.0")
    with pytest.raises(ValueError, match="VASP's own default"):
        parse_nmr_calculation(directory, structure=fe2p_structure)


def test_wrong_length_ngyromag_is_refused(tmp_path, fe2p_structure):
    """The tag is positional in POTCAR order, so a mismatched list means
    the ratios were applied to the wrong species -- silently."""
    directory = _write(tmp_path, ngyromag="11.262")
    with pytest.raises(ValueError, match="positional"):
        parse_nmr_calculation(directory, structure=fe2p_structure)


def test_ngyromag_length_is_checked_against_the_outcar_without_a_structure(tmp_path):
    """No structure supplied: fall back to VASP's own "ions per type"
    line rather than skipping the check."""
    directory = _write(tmp_path, ngyromag="11.262 17.235 1.5")
    with pytest.raises(ValueError, match="3 value\\(s\\) but this calculation has 2"):
        parse_nmr_calculation(directory)


def test_ngyromag_repeat_syntax_is_expanded(tmp_path):
    """VASP accepts "2*11.262" in an INCAR and echoes it verbatim."""
    directory = _write(tmp_path, ngyromag="2*11.262", ions_per_type="2  1")
    # Two values for two species after expansion... which is what the
    # repeat syntax means, so this must pass the length check.
    result = parse_nmr_calculation(directory)
    assert result.metadata["ngyromag_mhz_per_t"] == pytest.approx([11.262, 11.262])


# ---------------------------------------------------------------------------
# The sign of the gyromagnetic ratio, along the whole chain
# ---------------------------------------------------------------------------
#
# 113Cd and 125Te both have a NEGATIVE gamma, VASP accepts signed
# NGYROMAG values, and a dropped sign (a stray abs(), a table storing
# magnitudes) flips every hyperfine coupling for that species without
# changing a single magnitude -- so no test that checks values would
# notice. Hence a test per link, not just one at the entry point.


def test_sign_survives_the_derivation_from_a_nuclear_moment():
    """Link 1: mu < 0 -> gamma/2pi < 0."""
    negative = gyromagnetic_ratio_from_moment(-0.6222, 0.5)  # a negative-mu nucleus
    positive = gyromagnetic_ratio_from_moment(+0.6222, 0.5)
    assert negative < 0 < positive
    assert negative == pytest.approx(-positive)


def test_sign_survives_ngyromag_for(cdte_structure):
    """Link 2: the POSCAR-order helper must not normalise anything."""
    values = ngyromag_for(cdte_structure, {"Cd": -9.478, "Te": -13.545})
    assert values == pytest.approx([-9.478, -13.545])
    assert all(value < 0 for value in values)


def test_sign_survives_the_incar_round_trip(cdte_structure, tmp_path):
    """Link 3: into the INCAR and back out of the file, via pymatgen's
    own writer/reader rather than a string check."""
    from pymatgen.io.vasp.inputs import Incar

    from doped_spectra.inputs import nmr_hyperfine_incar

    incar = nmr_hyperfine_incar(ngyromag_for(cdte_structure, {"Cd": -9.478, "Te": -13.545}))
    path = tmp_path / "INCAR"
    incar.write_file(path)
    assert "-9.478" in path.read_text()
    assert _ngyromag(Incar.from_file(path)) == pytest.approx([-9.478, -13.545])


def test_sign_survives_the_parse_back_to_per_site_ratios(tmp_path, fe2p_structure):
    """Link 4: the OUTCAR's INCAR echo -> the per-site ratio recorded on
    each NMRSiteResult."""
    directory = _write(tmp_path, ngyromag="-9.478 -13.545", ions_per_type="2  1")
    result = parse_nmr_calculation(directory, structure=fe2p_structure)

    assert result.metadata["ngyromag_mhz_per_t"] == pytest.approx([-9.478, -13.545])
    assert [site.gyromagnetic_ratio_mhz_per_t for site in result.sites] == pytest.approx(
        [-9.478, -9.478, -13.545]
    )


def test_negative_ratios_are_not_mistaken_for_the_1_0_default(tmp_path, fe2p_structure):
    """The default-detection guard compares |value - 1.0|, i.e. a
    distance from VASP's placeholder -- not a magnitude. A ratio of
    exactly -1.0 is a strange but explicit choice and must be accepted,
    where +1.0 is refused."""
    result = parse_nmr_calculation(
        _write(tmp_path, ngyromag="-1.0 -1.0"), structure=fe2p_structure
    )
    assert result.metadata["ngyromag_mhz_per_t"] == pytest.approx([-1.0, -1.0])

    with pytest.raises(ValueError, match="VASP's own default"):
        parse_nmr_calculation(
            _write(tmp_path, ngyromag="1.0 1.0"), structure=fe2p_structure
        )


def test_negative_a_iso_values_survive_the_parse(tmp_path, fe2p_structure):
    """Link 5: and the couplings themselves. A_tot and A_1c both change
    sign here, and a_tot_plus_1c_mhz must be the signed sum -- not a sum
    of magnitudes, which would be indistinguishable for a same-sign
    pair and wrong for an opposite-sign one."""
    flipped = [(-a_pw, -a_1ps, -a_1ae, -a_1c, -a_tot) for a_pw, a_1ps, a_1ae, a_1c, a_tot in _CONTACT_ROWS]
    result = parse_nmr_calculation(
        _write(tmp_path, contact_rows=flipped), structure=fe2p_structure
    )

    site = result.sites[0]
    assert site.a_tot_mhz == pytest.approx(-3.377)
    assert site.a_1c_mhz == pytest.approx(+0.900)
    assert site.a_tot_plus_1c_mhz == pytest.approx(-3.377 + 0.900)
    # ... i.e. the core term still moves the total *towards* zero here,
    # the same way it moved it away in the unflipped fixture.
    assert abs(site.a_tot_plus_1c_mhz) < abs(site.a_tot_mhz)


# ---------------------------------------------------------------------------
# Validity interaction
# ---------------------------------------------------------------------------


def test_hyperfine_on_a_collapsed_magnetic_state_is_refused(tmp_path, fe2p_structure):
    """A_iso from a calculation whose moments fell to zero: the numbers
    parse, the physics is empty, and the conclusion ("no paramagnetic
    shift") would be wrong. nmr_validity refuses before any parsing."""
    directory = _write(tmp_path, moments=[0.002, 0.002, 0.001])
    with pytest.raises(NMRValidityError, match="HYPERFINE unavailable"):
        parse_nmr_calculation(directory, structure=fe2p_structure)


def test_hyperfine_without_a_moment_table_is_refused(tmp_path, fe2p_structure):
    """ISPIN=2 and no LORBIT, with a total magnetisation of zero -- the
    antiferromagnetic case, where the total is genuinely uninformative.
    The spin state S a contact shift needs cannot be established."""
    directory = _write(tmp_path, moments=[], total_magnetisation=0.0)
    with pytest.raises(NMRValidityError, match="LORBIT=11"):
        parse_nmr_calculation(directory, structure=fe2p_structure)


def test_truncated_hyperfine_output_is_refused(tmp_path, fe2p_structure):
    """The contact table is the one indispensable block."""
    directory = tmp_path / "truncated"
    directory.mkdir()
    text = _hyperfine_outcar()
    text = text[: text.index(" Fermi contact")] + " Fermi contact (isotropic) hyperfine coupling parameter (MHz)\n"
    (directory / "OUTCAR").write_text(text)

    with pytest.raises(ValueError, match="no 'Fermi contact"):
        parse_nmr_calculation(directory, structure=fe2p_structure, force=True)
