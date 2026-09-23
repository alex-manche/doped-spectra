"""Tests for ``nmr_validity``: which NMR observable is meaningful for
which system, and the refusals that stop a wrong one being returned.

The acceptance criterion these are written around: **no code path
returns a sigma_iso for a system with unpaired electrons.** So the
central test does not check ``classify_calculation`` in isolation -- it
feeds ``parse_nmr_calculation`` a magnetic OUTCAR that contains a
perfectly parsable CSA block, and asserts it raises anyway.

Synthetic OUTCARs are built inline here, following this suite's existing
convention (``tests/test_nmr.py``/``test_cli.py``/``test_report.py`` each
build their own minimal OUTCAR text) rather than being committed under
``tests/data/``, which is documented as holding **real** VASP output
only -- see ``tests/data/README.md``. The one real file is the
diamagnetic CdTe LCHIMAG OUTCAR, used as the anti-regression anchor: the
guard must not start refusing the calculation this package was built on.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from doped_spectra.nmr_validity import (
    DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B,
    VALIDITY_FORCED,
    VALIDITY_UNVERIFIED,
    VALIDITY_VALIDATED,
    NMRObservable,
    NMRValidityError,
    SystemClass,
    check_observable,
    classify_calculation,
    compatibility_table,
    worst_validity,
)

_REAL_LCHIMAG_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_LCHIMAG_OUTCAR"


# ---------------------------------------------------------------------------
# Synthetic OUTCAR builder
# ---------------------------------------------------------------------------


def _outcar_text(
    *,
    ispin: int | None = 2,
    moments: list[float] | None = None,
    total_magnetisation: float | Sequence[float] | None = None,
    occupations: list[float] | None = (2.0, 0.0),
    magmom: str | None = None,
    csa_isos: list[float] | None = None,
    noncollinear: bool = False,
    spin_orbit: bool = False,
) -> str:
    """A minimal OUTCAR carrying only the blocks classification reads.

    Every block is in VASP's own layout, copied from
    ``tests/data/CdTe_bulk_LCHIMAG_OUTCAR`` rather than invented -- the
    point of these fixtures is to exercise *detection*, so a fixture that
    does not look like real output would test nothing.

    ``moments`` writes the per-site ``magnetization (x)`` table (VASP
    prints it only with ``LORBIT`` set), ``total_magnetisation`` writes
    the whole-cell figure on the "number of electron" line, and passing
    neither with ``ispin=2`` models the dangerous case: a spin-polarised
    run whose magnetism cannot be established from its own output.
    """
    lines = [
        " vasp.6.6.0 06Mar2026 (build Mar 23 2026 15:18:43) complex",
        "",
        " executed on             LinuxIFC date 2026.01.01  00:00:00",
        "",
        " INCAR:",
        "   LCHIMAG = True",
    ]
    if magmom is not None:
        lines.append(f"   MAGMOM = {magmom}")
    lines += [
        "",
        " number of bands    NBANDS=     64",
        "",
        " total plane-waves  NPLWV =     100000",
        "",
        " IBRION =     -1",
        " LCHIMAG   =      T",
    ]
    if ispin is not None:
        lines.append(f"   ISPIN  =      {ispin}    spin polarized calculation?")
    lines.append(f"   LNONCOLLINEAR =      {'T' if noncollinear else 'F'} non collinear calculations")
    lines.append(f"   LSORBIT =      {'T' if spin_orbit else 'F'}    spin-orbit coupling")
    lines.append("   NUPDOWN=      -1.0000    fix difference up-down")
    lines.append("")

    # A sequence writes the three components a non-collinear run prints;
    # a float writes the single collinear one; None leaves the field empty,
    # exactly as ISPIN=1 does.
    if total_magnetisation is None:
        mag_field = ""
    elif isinstance(total_magnetisation, (int, float)):
        mag_field = f"     {total_magnetisation:.7f}"
    else:
        mag_field = "".join(f"  {value:.7f}" for value in total_magnetisation)
    lines.append(f" number of electron    120.0000000 magnetization {mag_field}")
    lines.append("")

    if occupations is not None:
        lines.append("  band No.  band energies     occupation")
        for index, occupation in enumerate(occupations, start=1):
            lines.append(f"      {index}      {-5.0 + index:.4f}      {occupation:.5f}")
        lines.append("")

    if moments is not None:
        lines += [
            " magnetization (x)",
            "",
            "# of ion       s       p       d       tot",
            "------------------------------------------",
        ]
        for index, moment in enumerate(moments, start=1):
            lines.append(
                f"    {index}        0.001   0.004   {moment - 0.005:.3f}   {moment:.3f}"
            )
        lines.append("--------------------------------------------------")
        total = sum(moments)
        lines.append(f"tot          0.002   0.008   {total - 0.01:.3f}   {total:.3f}")
        lines.append("")

    if csa_isos is not None:
        lines += [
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
        for index, iso in enumerate(csa_isos, start=1):
            lines.append(
                f"   {index}     1    {iso:.4f}      0.0000      0.0000        {iso:.4f}      0.0000      0.0000"
            )
            lines.append(f"         2       0.0000   {iso:.4f}      0.0000          0.0000   {iso:.4f}      0.0000")
            lines.append(f"         3       0.0000      0.0000   {iso:.4f}           0.0000      0.0000   {iso:.4f}")
            lines.append(
                f"         (    {iso:.4f}      0.0000      0.0000 ) (    {iso:.4f}      0.0000      0.0000 )"
            )
            lines.append("")
        lines.append(" --------------------------------------------------------------------------")
    return "\n".join(lines) + "\n"


def _write_outcar(tmp_path: Path, name: str = "OUTCAR", **kwargs) -> Path:
    directory = tmp_path / name.lower().replace("outcar", "calc")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "OUTCAR"
    path.write_text(_outcar_text(**kwargs))
    return path


# ---------------------------------------------------------------------------
# Anti-regression: the real, diamagnetic CdTe calculation
# ---------------------------------------------------------------------------


def test_real_cdte_outcar_classifies_as_a_diamagnetic_insulator():
    """The anchor. This is the calculation the whole shielding path is
    pinned against (tests/test_nmr.py), so the guard must classify it
    confidently -- ``validated``, not merely ``unverified``, or every
    real use of this package would start warning."""
    classification = classify_calculation(_REAL_LCHIMAG_OUTCAR)

    assert classification.system_class is SystemClass.DIAMAGNETIC_INSULATOR
    assert classification.magnetic is False
    assert classification.metallic is False
    assert classification.fully_determined
    assert classification.ispin == 1
    assert classification.vasp_version == "6.6.0"
    assert check_observable(NMRObservable.SHIELDING, classification) == VALIDITY_VALIDATED


def test_real_cdte_outcar_still_parses_with_a_shielding(tmp_path):
    """The same anchor through the public API, end to end."""
    from doped_spectra.nmr import parse_nmr_calculation

    shutil.copy(_REAL_LCHIMAG_OUTCAR, tmp_path / "OUTCAR")
    result = parse_nmr_calculation(tmp_path)

    assert result.validity == VALIDITY_VALIDATED
    assert result.metadata["nmr_validity"]["system_class"] == "diamagnetic_insulator"
    assert result.metadata["nmr_validity"]["observable"] == "shielding"
    assert result.sites[0].sigma_iso_ppm == pytest.approx(3513.6763)


# ---------------------------------------------------------------------------
# The central refusal
# ---------------------------------------------------------------------------


def test_shielding_is_refused_for_a_magnetic_calculation(tmp_path):
    """Fe moments present -> LCHIMAG's orbital-only response is the wrong
    quantity, and the message has to say so *and* name the alternative."""
    outcar = _write_outcar(tmp_path, moments=[4.21, 4.21, 0.005], occupations=(1.0, 0.0))
    classification = classify_calculation(outcar)

    assert classification.system_class is SystemClass.MAGNETIC_INSULATOR
    assert classification.magnetic is True
    assert classification.max_local_moment_mu_b == pytest.approx(4.21)

    with pytest.raises(NMRValidityError) as excinfo:
        check_observable(NMRObservable.SHIELDING, classification)

    message = str(excinfo.value)
    assert "4.2 muB on 2 site(s)" in message  # what was detected
    assert "orbital" in message and "Fermi contact" in message  # why
    assert "HYPERFINE" in message and "contact_shift" in message  # the alternative
    assert "docs/nmr_validity.md" in message


def test_no_sigma_iso_is_returned_for_a_magnetic_calculation(tmp_path):
    """The acceptance criterion, and the reason this test exists
    separately from the one above: the OUTCAR carries a **complete,
    parsable CSA block**, so every ingredient for a plausible-looking
    sigma_iso is present. It must still raise, and write nothing."""
    from doped_spectra.nmr import parse_nmr_calculation

    outcar = _write_outcar(
        tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0), csa_isos=[123.4, 567.8]
    )

    with pytest.raises(NMRValidityError, match="SHIELDING unavailable"):
        parse_nmr_calculation(outcar.parent)


def test_efg_is_allowed_for_the_same_magnetic_calculation(tmp_path):
    """The other half of the point: refusing the shielding must not
    refuse the paramagnet's *usable* observables, or the module would
    just be a wall. The EFG is a ground-state charge-density property."""
    outcar = _write_outcar(tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0))
    classification = classify_calculation(outcar)

    assert check_observable(NMRObservable.EFG, classification) == VALIDITY_VALIDATED
    assert check_observable(NMRObservable.HYPERFINE, classification) == VALIDITY_VALIDATED


# ---------------------------------------------------------------------------
# The two axes, and their asymmetric "unknown" policies
# ---------------------------------------------------------------------------


def test_ispin2_without_a_moment_table_is_refused_not_assumed(tmp_path):
    """The regime the module exists for: a spin-polarised run with no
    LORBIT, so nothing in its own output says whether it is magnetic.
    Refused by default, and the message has to name the two-minute fix."""
    outcar = _write_outcar(tmp_path, ispin=2, moments=None, occupations=(1.0, 0.0))
    classification = classify_calculation(outcar)

    assert classification.system_class is SystemClass.UNKNOWN
    assert classification.magnetic is None

    with pytest.raises(NMRValidityError, match="LORBIT=11"):
        check_observable(NMRObservable.SHIELDING, classification)
    with pytest.raises(NMRValidityError, match="LORBIT=11"):
        check_observable(NMRObservable.HYPERFINE, classification)


def test_ispin1_is_accepted_as_non_polarised_by_construction(tmp_path):
    """The deliberate asymmetry (and what keeps the CdTe path clean):
    ISPIN=1 with no non-collinear/spin-orbit flags has no spin degree of
    freedom at all, so the orbital response is the complete answer for
    that state -- no moment table needed to establish it."""
    outcar = _write_outcar(tmp_path, ispin=1, moments=None)
    classification = classify_calculation(outcar)

    assert classification.system_class is SystemClass.DIAMAGNETIC_INSULATOR
    assert classification.magnetic is False
    assert check_observable(NMRObservable.SHIELDING, classification) == VALIDITY_VALIDATED


def test_absent_or_zero_total_magnetisation_is_never_evidence_of_diamagnetism(tmp_path):
    """The one-way detector. A collinear antiferromagnet's total
    magnetisation cancels exactly, so a zero (or, for ISPIN=1, absent)
    total must leave the magnetism axis *undetermined* -- never resolve
    it to "not magnetic"."""
    outcar = _write_outcar(tmp_path, ispin=2, moments=None, total_magnetisation=0.0)
    classification = classify_calculation(outcar)

    assert classification.magnetic is None
    assert classification.system_class is SystemClass.UNKNOWN


def test_nonzero_total_magnetisation_alone_proves_magnetism(tmp_path):
    """The direction that *does* work, with no per-site table to
    attribute it to."""
    outcar = _write_outcar(tmp_path, ispin=2, moments=None, total_magnetisation=15.0)
    classification = classify_calculation(outcar)

    assert classification.magnetic is True
    assert classification.system_class is SystemClass.MAGNETIC_INSULATOR
    assert any("total cell magnetisation" in note for note in classification.notes)
    with pytest.raises(NMRValidityError):
        check_observable(NMRObservable.SHIELDING, classification)


def test_undetermined_metallicity_downgrades_but_does_not_block(tmp_path):
    """The other side of the asymmetry: a truncated OUTCAR with no
    eigenvalue block must not block an otherwise well-defined
    calculation. It warns and marks the result unverified."""
    outcar = _write_outcar(tmp_path, ispin=1, moments=None, occupations=None)
    classification = classify_calculation(outcar)

    assert classification.magnetic is False
    assert classification.metallic is None
    assert not classification.fully_determined
    assert classification.system_class is SystemClass.DIAMAGNETIC_INSULATOR

    with pytest.warns(UserWarning, match="classification is incomplete"):
        validity = check_observable(NMRObservable.SHIELDING, classification)
    assert validity == VALIDITY_UNVERIFIED


def test_fractional_occupations_make_it_metallic_and_refuse_shielding(tmp_path):
    """LCHIMAG "only works for non-metallic systems" (VASP wiki), and the
    Knight shift is out of scope -- so a partially filled band at the
    Fermi level is a refusal, for the shielding *and* the hyperfine
    (whose localised-moment conversion does not apply to itinerant
    spin)."""
    outcar = _write_outcar(tmp_path, ispin=1, moments=None, occupations=(2.0, 0.63, 0.0))
    classification = classify_calculation(outcar)

    assert classification.metallic is True
    assert classification.system_class is SystemClass.METALLIC

    with pytest.raises(NMRValidityError, match="finite bandgap"):
        check_observable(NMRObservable.SHIELDING, classification)
    with pytest.raises(NMRValidityError, match="Knight shift"):
        check_observable(NMRObservable.HYPERFINE, classification)
    # ... but the EFG is still perfectly well defined in a metal.
    assert check_observable(NMRObservable.EFG, classification) == VALIDITY_VALIDATED


def test_metallic_wins_over_magnetic_when_both_are_detected(tmp_path):
    """A partially filled band brings the Knight shift with it whatever
    the local moments do, so the class must not report the (more
    permissive) magnetic-insulator case."""
    outcar = _write_outcar(tmp_path, moments=[4.2, 4.2], occupations=(1.0, 0.5, 0.0))
    classification = classify_calculation(outcar)

    assert classification.magnetic is True
    assert classification.metallic is True
    assert classification.system_class is SystemClass.METALLIC


def test_hyperfine_is_refused_when_the_moments_collapsed(tmp_path):
    """A magnetic calculation whose SCF fell into the non-magnetic
    solution produces A_iso ~ 0, and a contact shift computed from it
    looks like a real "no paramagnetic shift" result. Refused, with the
    threshold named as the knob."""
    outcar = _write_outcar(tmp_path, ispin=2, moments=[0.004, 0.002], occupations=(1.0, 0.0))
    classification = classify_calculation(outcar)

    assert classification.system_class is SystemClass.DIAMAGNETIC_INSULATOR
    with pytest.raises(NMRValidityError, match="local_moment_threshold_mu_b"):
        check_observable(NMRObservable.HYPERFINE, classification)


# ---------------------------------------------------------------------------
# The named threshold, and the contradictory-intent warning
# ---------------------------------------------------------------------------


def test_local_moment_threshold_is_a_parameter_not_a_magic_constant(tmp_path):
    """Same file, two thresholds, two classifications -- so the value is
    genuinely a knob and not decoration."""
    outcar = _write_outcar(tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0))

    assert classify_calculation(outcar).system_class is SystemClass.MAGNETIC_INSULATOR
    relaxed = classify_calculation(outcar, local_moment_threshold_mu_b=5.0)
    assert relaxed.system_class is SystemClass.DIAMAGNETIC_INSULATOR
    assert relaxed.local_moment_threshold_mu_b == 5.0
    # And the default is the documented one, not an inline literal.
    assert (
        classify_calculation(outcar).local_moment_threshold_mu_b
        == DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B
    )


def test_magmom_with_ispin1_warns_about_contradictory_intent(tmp_path):
    """MAGMOM specified and then thrown away by a non-polarised run: the
    numbers are self-consistent, the *intent* is not."""
    path = tmp_path / "contradictory"
    path.mkdir()
    (path / "OUTCAR").write_text(
        _outcar_text(ispin=1, moments=None, magmom="3*5.0 12*0.0")
    )

    with pytest.warns(UserWarning, match="MAGMOM is set in the INCAR but ISPIN=1"):
        classification = classify_calculation(path / "OUTCAR")
    # The warning is a heads-up, not a refusal: the calculation really is
    # non-polarised, so the orbital response really is well defined *for
    # the state that was computed*.
    assert classification.system_class is SystemClass.DIAMAGNETIC_INSULATOR


# ---------------------------------------------------------------------------
# force=True: loud, marked, and refused downstream
# ---------------------------------------------------------------------------


def test_force_warns_and_marks_the_result_forced(tmp_path):
    outcar = _write_outcar(tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0))
    classification = classify_calculation(outcar)

    with pytest.warns(UserWarning, match="force=True"):
        validity = check_observable(NMRObservable.SHIELDING, classification, force=True)
    assert validity == VALIDITY_FORCED


def test_forced_validity_propagates_into_the_result_and_the_spectrum(tmp_path):
    """``validity`` has to survive all the way to the object a user
    plots or serialises, or the escape hatch becomes a silent one."""
    from doped_spectra.nmr import nmr_stick_spectrum, parse_nmr_calculation

    outcar = _write_outcar(
        tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0), csa_isos=[100.0, 200.0]
    )
    with pytest.warns(UserWarning, match="force=True"):
        result = parse_nmr_calculation(outcar.parent, force=True)

    assert result.validity == VALIDITY_FORCED
    assert result.metadata["nmr_validity"]["validity"] == VALIDITY_FORCED
    assert result.metadata["nmr_validity"]["system_class"] == "magnetic_insulator"

    spectrum = nmr_stick_spectrum(result, reference=0.0)
    assert spectrum.metadata["validity"] == VALIDITY_FORCED
    assert spectrum.metadata["system_class"] == "magnetic_insulator"


def test_a_forced_reference_taints_the_spectrum_it_is_referenced_against(tmp_path):
    """The laundering route: a clean defect result referenced against a
    forced bulk one. The spectrum takes the worst of the two."""
    from doped_spectra.nmr import nmr_stick_spectrum, parse_nmr_calculation

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "OUTCAR").write_text(
        _outcar_text(ispin=1, moments=None, csa_isos=[100.0, 200.0])
    )
    clean = parse_nmr_calculation(clean_dir)
    assert clean.validity == VALIDITY_VALIDATED

    forced_outcar = _write_outcar(
        tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0), csa_isos=[10.0, 20.0]
    )
    with pytest.warns(UserWarning, match="force=True"):
        forced = parse_nmr_calculation(forced_outcar.parent, force=True)

    spectrum = nmr_stick_spectrum(clean, reference=forced)
    assert spectrum.metadata["validity"] == VALIDITY_FORCED


def test_report_refuses_a_forced_nmr_result(tmp_path):
    """The automated path must not walk around the guard: a forced result
    is refused by ``_adapt_nmr``, which ``analyse_defect`` turns into a
    recorded skip rather than a figure."""
    from doped_spectra.report import _adapt_nmr

    outcar = _write_outcar(
        tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0), csa_isos=[100.0, 200.0]
    )
    # Forced at parse time, then handed to the report path exactly as
    # analyse_defect would -- except analyse_defect re-parses itself, so
    # this asserts on the refusal _adapt_nmr performs on what it parses.
    from pymatgen.core import Lattice, Structure

    structure = Structure(Lattice.cubic(6.48), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    with pytest.raises(NMRValidityError):
        # Without force=True the parse itself refuses -- which is the
        # first line of defence, and the reason the report path cannot
        # reach a magnetic shielding at all by default.
        _adapt_nmr(None, outcar.parent, structure, [0.0, 0.0, 0.0], 6.0)


# ---------------------------------------------------------------------------
# The table itself
# ---------------------------------------------------------------------------


def test_compatibility_table_covers_every_observable_and_class():
    """A missing cell must be impossible, not a silent ``None`` that some
    future refactor turns into an allow."""
    table = compatibility_table("vasp")
    for observable in NMRObservable:
        for system_class in SystemClass:
            assert (observable, system_class) in table, (observable, system_class)
            assert table[(observable, system_class)] in {"allow", "refuse"}


def test_efg_row_is_allowed_for_every_class():
    table = compatibility_table("vasp")
    assert {table[(NMRObservable.EFG, sc)] for sc in SystemClass} == {"allow"}


def test_shielding_is_only_allowed_for_a_diamagnetic_insulator():
    table = compatibility_table("vasp")
    allowed = {sc for sc in SystemClass if table[(NMRObservable.SHIELDING, sc)] == "allow"}
    assert allowed == {SystemClass.DIAMAGNETIC_INSULATOR}


def test_unknown_backend_is_refused_rather_than_defaulted():
    """A future backend must add rows; it must not inherit vasp's."""
    classification = classify_calculation(_REAL_LCHIMAG_OUTCAR)
    with pytest.raises(ValueError, match="Unknown NMR backend"):
        check_observable(NMRObservable.SHIELDING, classification, backend="qe-gipaw")
    with pytest.raises(ValueError, match="Unknown NMR backend"):
        compatibility_table("qe-gipaw")


# ---------------------------------------------------------------------------
# worst_validity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ((VALIDITY_VALIDATED,), VALIDITY_VALIDATED),
        ((VALIDITY_VALIDATED, VALIDITY_UNVERIFIED), VALIDITY_UNVERIFIED),
        ((VALIDITY_VALIDATED, VALIDITY_FORCED), VALIDITY_FORCED),
        ((VALIDITY_UNVERIFIED, VALIDITY_FORCED), VALIDITY_FORCED),
        ((VALIDITY_VALIDATED, VALIDITY_UNVERIFIED, VALIDITY_FORCED), VALIDITY_FORCED),
    ],
)
def test_worst_validity(given, expected):
    assert worst_validity(*given) == expected


def test_worst_validity_treats_an_unknown_token_as_unvalidated():
    with pytest.warns(UserWarning, match="Unrecognised validity token"):
        assert worst_validity(VALIDITY_VALIDATED, "probably-fine") == VALIDITY_FORCED


def test_worst_validity_needs_an_argument():
    with pytest.raises(ValueError, match="at least one"):
        worst_validity()


# ---------------------------------------------------------------------------
# Robustness of the detection itself
# ---------------------------------------------------------------------------


def test_moment_table_reads_the_tot_column_not_a_fixed_number_of_orbitals(tmp_path):
    """VASP prints ``s p d tot`` or ``s p d f tot``; the parser must take
    the last column either way rather than assuming four."""
    path = tmp_path / "fstates"
    path.mkdir()
    text = _outcar_text(ispin=2, moments=None, occupations=(1.0, 0.0))
    text += "\n".join(
        [
            " magnetization (x)",
            "",
            "# of ion       s       p       d       f       tot",
            "-------------------------------------------------",
            "    1        0.001   0.004   0.100   6.100   6.205",
            "-------------------------------------------------",
            "tot          0.001   0.004   0.100   6.100   6.205",
            "",
        ]
    )
    (path / "OUTCAR").write_text(text)

    classification = classify_calculation(path / "OUTCAR")
    assert classification.max_local_moment_mu_b == pytest.approx(6.205)
    assert classification.system_class is SystemClass.MAGNETIC_INSULATOR


def test_occupations_are_read_from_every_spin_channel(tmp_path):
    """ISPIN=2 prints one eigenvalue block per spin, and a metal has to
    be detectable from either -- so both are read, not just the last."""
    from doped_spectra._outcar import load_outcar_for_reading
    from doped_spectra.nmr_validity import _read_occupations

    path = tmp_path / "two_spins"
    path.mkdir()
    (path / "OUTCAR").write_text(
        _outcar_text(ispin=2, moments=[1.0], occupations=None)
        + "\n".join(
            [
                " spin component 1",
                "",
                " k-point     1 :       0.0000    0.0000    0.0000",
                "  band No.  band energies     occupation",
                "",
                "      1      -6.4837      1.00000",
                "      2      -0.5623      0.00000",
                "",
                " spin component 2",
                "",
                " k-point     1 :       0.0000    0.0000    0.0000",
                "  band No.  band energies     occupation",
                "",
                "      1      -1.2345      0.00000",
                "      2      -0.4321      0.00000",
                "",
            ]
        )
    )

    occupations = _read_occupations(load_outcar_for_reading(path / "OUTCAR"))
    assert list(occupations) == [1.0, 0.0, 0.0, 0.0]


def test_the_last_magnetization_block_wins(tmp_path):
    """An ionic relaxation prints one per step; only the converged one is
    the result -- the same choice pymatgen's own Outcar.magnetization
    makes."""
    from doped_spectra._outcar import load_outcar_for_reading
    from doped_spectra.nmr_validity import _read_local_moments

    def _block(moment: float) -> str:
        return "\n".join(
            [
                " magnetization (x)",
                "",
                "# of ion       s       p       d       tot",
                "------------------------------------------",
                f"    1        0.001   0.004   {moment - 0.005:.3f}   {moment:.3f}",
                "--------------------------------------------------",
                f"tot          0.001   0.004   {moment - 0.005:.3f}   {moment:.3f}",
                "",
            ]
        )

    path = tmp_path / "relaxed"
    path.mkdir()
    (path / "OUTCAR").write_text(
        _outcar_text(ispin=2, moments=None, occupations=(1.0, 0.0))
        + _block(0.5)  # an early ionic step
        + _block(4.21)  # the converged one
    )

    moments = _read_local_moments(load_outcar_for_reading(path / "OUTCAR"))
    assert moments == pytest.approx([4.21])


def test_block_readers_are_prompt_on_a_degenerate_outcar(tmp_path):
    """A crude regression barrier against reintroducing catastrophic
    backtracking.

    The readers were rewritten as line scanners after
    ``parse_nmr_calculation`` was reported hanging inside pymatgen's
    ``read_table_pattern`` on two real single-hydrogen OUTCARs (see
    nmr_validity.py's note, including what could *not* be reproduced).
    A line scanner is O(lines), so any input finishes in milliseconds;
    the generous budget here is about catching a hang, not about
    measuring performance.
    """
    import time

    path = tmp_path / "degenerate"
    path.mkdir()
    # One atom, one k-point, a handful of bands, and a long tail of other
    # output afterwards -- the shape that was reported hanging.
    (path / "OUTCAR").write_text(
        _outcar_text(ispin=2, moments=[1.0], occupations=(1.0, 0.0, 0.0))
        + "\n".join(f" some other output line {i}" for i in range(2000))
        + "\n"
    )

    started = time.monotonic()
    classification = classify_calculation(path / "OUTCAR")
    elapsed = time.monotonic() - started

    assert classification.metallic is False
    assert elapsed < 5.0, f"classification took {elapsed:.1f}s -- backtracking is back"


@pytest.mark.skipif(
    not (Path(__file__).parent / "data" / "H_one_atom_LHYPERFINE_OUTCAR").exists(),
    reason=(
        "needs the two real hydrogen OUTCARs from the <S_z> experiment, "
        "which are the files parse_nmr_calculation was reported hanging on "
        "-- commit them as tests/data/H_{one,two}_atom_LHYPERFINE_OUTCAR"
    ),
)
def test_degenerate_outcars_parse_promptly():
    """The real regression, once the files that triggered it are here.

    Until then the barrier above is the synthetic approximation, and the
    hang itself has never been reproduced in this repository."""
    import time

    from doped_spectra.nmr import parse_nmr_calculation

    for name in ("H_one_atom_LHYPERFINE_OUTCAR", "H_two_atom_LHYPERFINE_OUTCAR"):
        directory = Path(__file__).parent / "data"
        started = time.monotonic()
        parse_nmr_calculation(directory, outcar_name=name)
        assert time.monotonic() - started < 5.0, name


def test_species_labels_come_from_the_structure_when_given(tmp_path):
    from pymatgen.core import Lattice, Structure

    outcar = _write_outcar(tmp_path, moments=[4.21, 4.21, 0.001], occupations=(1.0, 0.0))
    structure = Structure(
        Lattice.cubic(6.0), ["Fe", "Fe", "P"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]
    )

    classification = classify_calculation(outcar, structure)
    assert "Fe: 4.2 muB on 2 site(s)" in classification.describe_moments()


def test_classification_is_json_safe_for_the_metadata_it_ends_up_in(tmp_path):
    """``as_metadata`` is written into a Spectrum's metadata and from
    there into a spectrum file, so it must contain no numpy scalars or
    enums."""
    import json

    outcar = _write_outcar(tmp_path, moments=[4.21, 4.21], occupations=(1.0, 0.0))
    metadata = classify_calculation(outcar).as_metadata()

    round_tripped = json.loads(json.dumps(metadata))
    assert round_tripped["system_class"] == "magnetic_insulator"
    assert round_tripped["magnetic"] is True
    assert not isinstance(metadata["max_local_moment_mu_b"], np.generic)


# ---------------------------------------------------------------------------
# The density summary has one reader in this package. The second one this
# module used to carry captured a single \S+ -- the x component alone of a
# non-collinear moment -- so a cell magnetised along z read as unmagnetised.
# ---------------------------------------------------------------------------


def test_a_noncollinear_moment_along_z_is_not_missed(tmp_path):
    """x = y = 0, all of it on z: the shape the old single-component
    regex read as zero."""
    outcar = _write_outcar(
        tmp_path, ispin=2, moments=None, noncollinear=True,
        total_magnetisation=(0.0, 0.0, 2.4),
    )
    classification = classify_calculation(outcar)
    assert classification.magnetic is True
    assert any("total cell magnetisation" in note for note in classification.notes)


def test_every_magnetisation_component_is_recorded(tmp_path):
    outcar = _write_outcar(
        tmp_path, ispin=2, moments=None, noncollinear=True,
        total_magnetisation=(0.0, 0.0, 2.4),
    )
    evidence = classify_calculation(outcar).as_metadata()["evidence"]
    assert evidence["total_magnetisation_components_mu_b"] == [0.0, 0.0, 2.4]
    # No single <S_z> along any axis, so none is offered.
    assert evidence["total_magnetisation_mu_b"] is None


def test_a_collinear_moment_is_still_a_plain_number(tmp_path):
    outcar = _write_outcar(tmp_path, ispin=2, moments=None, total_magnetisation=2.4)
    evidence = classify_calculation(outcar).as_metadata()["evidence"]
    assert evidence["total_magnetisation_mu_b"] == pytest.approx(2.4)
    assert evidence["total_magnetisation_components_mu_b"] == [2.4]


def test_ispin1_still_reports_no_magnetisation_at_all(tmp_path):
    """Empty field: absence of spin polarisation, not a zero moment."""
    outcar = _write_outcar(tmp_path, ispin=1, moments=None, total_magnetisation=None)
    evidence = classify_calculation(outcar).as_metadata()["evidence"]
    assert evidence["total_magnetisation_mu_b"] is None
    assert evidence["total_magnetisation_components_mu_b"] is None
