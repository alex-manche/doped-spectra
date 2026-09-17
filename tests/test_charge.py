"""Potential alignment: the charge selects the route, and the two
libraries' sign conventions disagree.

The sign test below (``test_doped_negates_vasp_core_potentials``) is the
one that matters most and the only one that can be written against real
output today. A correction of the wrong sign does not break anything
visible -- it moves every spectrum by twice the right amount, in the
wrong direction -- so it has to be pinned by redundancy rather than by
reading, exactly like ``ir.born_charge_sum``.

What is *not* testable here, and why: the full two-route cross-check (an
entry carrying both ``corrections_metadata`` and its OUTCARs) needs a
charged defect, and ``doped`` populates ``corrections_metadata`` only for
parsed entries with a non-zero charge, a dielectric, and the right files.
Every OUTCAR fixture in ``tests/data/`` is neutral, and the repo's
``doped_json`` fixture is built in memory. See ``docs/roadmap.md``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import charge
from doped_spectra.charge import _ZVAL_SUMMARY_RE
from doped_spectra.xas import core_level_shift_from_outcar

_DATA = Path(__file__).parent / "data"
_BULK_OUTCAR = _DATA / "CdTe_bulk_LCHIMAG_OUTCAR"
_VCD0_OUTCAR = _DATA / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR"
_NFPP_OUTCAR = _DATA / "NFPP_bulk_LEFG_OUTCAR"
# A core-hole cell: its modified POTCAR splits the absorber into its own
# species, so it exercises the ions-per-type/ZVAL pairing hardest.
_XAS_OUTCAR = _DATA / "CdTe_bulk_XAS_TeK_OUTCAR"


@pytest.fixture
def cdte_bulk():
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    return structure


@pytest.fixture
def cdte_vcd(cdte_bulk):
    defective = cdte_bulk.copy()
    defective.remove_sites([0])
    return defective


# ---------------------------------------------------------------------------
# The sign convention, pinned by redundancy against real output
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _BULK_OUTCAR.exists(), reason=f"{_BULK_OUTCAR} not present")
def test_doped_negates_vasp_core_potentials():
    """``doped.utils.parsing.get_core_potentials_from_outcar`` returns
    ``-1 * read_avg_core_poten()[-1]`` (parsing.py:221), while
    ``xas.core_level_shift_from_outcar`` reads the same block un-negated. That factor is why pydefect's eFNV energy term is
    ``-average_potential_diff * q`` and pymatgen's FNV is
    ``+mean_alignments * q``, and it is why charge.py negates the eFNV
    value on the way in. If doped ever drops the negation, every charged
    alignment this package reads would silently flip sign -- so it is
    pinned here, against a real OUTCAR, rather than trusted."""
    doped_parsing = pytest.importorskip("doped.utils.parsing")

    theirs = np.asarray(doped_parsing.get_core_potentials_from_outcar(_BULK_OUTCAR))
    ours = np.array([
        core_level_shift_from_outcar(_BULK_OUTCAR, i) for i in range(len(theirs))
    ])

    assert ours.size == 64
    np.testing.assert_allclose(theirs, -ours, atol=1e-8)


# ---------------------------------------------------------------------------
# Charge deduction: it selects the route, so it refuses rather than guesses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outcar",
    [
        pytest.param(_BULK_OUTCAR, id="cdte_bulk_64"),
        pytest.param(_VCD0_OUTCAR, id="cdte_vCd0_63"),
        pytest.param(_NFPP_OUTCAR, id="nfpp_208_four_species"),
        pytest.param(_XAS_OUTCAR, id="cdte_core_hole_split_potcar"),
    ],
)
def test_charge_from_outcar_on_every_real_fixture(outcar):
    """All of them are neutral, and the core-hole one is the awkward case:
    its absorber sits in its own species with its own ZVAL, so counts and
    ZVALs only pair up if both are read in POTCAR order."""
    if not outcar.exists():
        pytest.skip(f"{outcar} not present")
    assert charge.charge_from_outcar(outcar) == 0


def test_charge_from_outcar_refuses_rather_than_assuming_neutral(tmp_path):
    """The failure mode this guards: defaulting to zero would silently
    pick the far-field OUTCAR route on a charged cell."""
    stub = tmp_path / "OUTCAR"
    stub.write_text("   ions per type =              32  32\n   ZVAL   =  12.00  6.00\n")
    with pytest.raises(ValueError, match="Cannot determine the net charge"):
        charge.charge_from_outcar(stub)


def test_charge_from_outcar_refuses_a_non_integer_result(tmp_path):
    stub = tmp_path / "OUTCAR"
    stub.write_text(
        "   NELECT =     575.4000    total number of electrons\n"
        "   ions per type =              32  32\n"
        "   ZVAL   =  12.00  6.00\n"
    )
    with pytest.raises(ValueError, match="not an integer to within"):
        charge.charge_from_outcar(stub)


# doped/ShakeNBreak name a charged defect's POSCAR after its charge state,
# so every charged OUTCAR they produce carries this string -- twice, in the
# title line and in the INCAR echo.
#
# Both shapes below are transcribed from real ShakeNBreak-written POSCARs
# (its own test data, tests/data/vasp/CdTe/): the plain charged-defect
# name "vac_1_Cd[0. 0. 0.]_KV=-dNELECT=-1", and the distorted-structure
# name "-55.0%_Bond__vac_1_Cd[0. 0. 0.]_-dNELECT=0__num_neighbours=2",
# where dNELECT sits mid-string with no "_KV=-" prefix. The second matters
# because a ShakeNBreak run directory is full of them, so the trap is not
# confined to the undistorted calculation.
_DNELECT_TITLE = "   POSCAR: vac_1_Cd[0. 0. 0.]_KV=-dNELECT=-2\n"
_DNELECT_ECHO = "   POSCAR =  vac_1_Cd[0. 0. 0.]_KV=-dNELECT=-2\n"
_DNELECT_DISTORTED = (
    "   POSCAR =  -55.0%_Bond__vac_1_Cd[0. 0. 0.]_-dNELECT=-2__num_neighbours=2\n"
)


def _outcar_header(source: Path, keep_lines: int = 650) -> list[str]:
    """The header slice of a real OUTCAR: every line before the first
    ionic step, which is where all three charge fields live."""
    with open(source, errors="replace") as handle:
        return [line for _, line in zip(range(keep_lines), handle)]


@pytest.mark.skipif(not _VCD0_OUTCAR.exists(), reason=f"{_VCD0_OUTCAR} not present")
def test_charge_from_outcar_on_a_charged_cell_named_dnelect(tmp_path):
    """The first non-zero-charge test of this function, and the one that
    catches a substring match on the POSCAR *title*.

    Built from the real v_Cd(0) OUTCAR -- same composition as the file
    this came from, 31 Cd + 32 Te -- with NELECT raised to 566 and
    doped/ShakeNBreak's own naming restored: "..._KV=-dNELECT=-2" appears
    before the real NELECT line, exactly as it does in a generated
    charged defect.

    ``"NELECT" in line`` matched that title, read the charge state as the
    electron count, and returned 564 - (-2) = 566 in place of -2. Every
    OUTCAR validated against until now was neutral, so none of them
    carried the string -- the bug fired only on the files this function
    exists for.

    Both of ShakeNBreak's real naming shapes are included, including the
    distorted-structure one where ``dNELECT`` sits mid-string with no
    ``_KV=-`` prefix (see the constants above for where they come from).

    TODO(real charged fixture): this is assembled from a real *neutral*
    header plus real ShakeNBreak title lines, not lifted from a single
    real charged OUTCAR. The genuine article --
    ``V_Cd_Zenodo/vac_1_Cd_-2/vasp_ncl/OUTCAR`` (VASP 5.4.4, the doped
    tutorial dataset) -- is not present in this environment, the same
    status ``docs/techniques.md`` records for the other Zenodo archive.
    Its first ~400 lines carry all three fields and would replace the
    assembly here outright; see ``tests/data/README.md``.
    """
    lines = _outcar_header(_VCD0_OUTCAR)
    rewritten = [
        "     NELECT =     566.0000    total number of electrons\n"
        if "total number of electrons" in line
        else line
        for line in lines
    ]
    charged = tmp_path / "OUTCAR"
    charged.write_text(
        _DNELECT_TITLE + _DNELECT_ECHO + _DNELECT_DISTORTED + "".join(rewritten)
    )

    text = charged.read_text()
    # If these ever stop being present the test silently stops biting.
    assert text.count("dNELECT=-2") == 3
    assert text.index("dNELECT=-2") < text.index("total number of electrons")

    assert charge.charge_from_outcar(charged) == -2


@pytest.mark.skipif(not _VCD0_OUTCAR.exists(), reason=f"{_VCD0_OUTCAR} not present")
def test_zval_is_read_from_the_summary_line_not_the_per_species_blocks(tmp_path):
    """The per-species POTCAR blocks carry ZVAL too ("POMASS = 112.411;
    ZVAL = 12.000  mass and valenz"), and there are as many of them as
    species. Only the summary line is wanted, and it is excluded by
    requiring the whole line to be "ZVAL = <numbers>" -- by construction,
    not by where the name happens to sit."""
    lines = _outcar_header(_VCD0_OUTCAR)
    per_species = [l for l in lines if "ZVAL" in l and "POMASS" in l]
    summary = [l for l in lines if _ZVAL_SUMMARY_RE.fullmatch(l.rstrip("\n"))]
    assert len(per_species) == 2  # Cd and Te
    assert len(summary) == 1

    # Dropping only the summary line must break it, even with both
    # per-species lines still there.
    without_summary = tmp_path / "OUTCAR"
    without_summary.write_text("".join(l for l in lines if l not in summary))
    assert "ZVAL" in without_summary.read_text()
    with pytest.raises(ValueError, match="ZVAL"):
        charge.charge_from_outcar(without_summary)


@pytest.mark.skipif(not _VCD0_OUTCAR.exists(), reason=f"{_VCD0_OUTCAR} not present")
def test_the_header_scan_stops_at_the_first_ionic_step(tmp_path):
    """A structural stop, not a line budget: NFPP's header alone runs to
    1127 lines, so any round number is either too small for some real file
    or large enough to be meaningless. Anything written after the first
    step must not be reachable -- here, a decoy NELECT line."""
    lines = _outcar_header(_VCD0_OUTCAR)
    decoyed = tmp_path / "OUTCAR"
    decoyed.write_text(
        "".join(l for l in lines if "total number of electrons" not in l)
        + "--------------------------- Iteration      1(   1)  ---------------------------\n"
        + "   NELECT =     999.0000    total number of electrons\n"
    )
    with pytest.raises(ValueError, match="NELECT"):
        charge.charge_from_outcar(decoyed)


def _amputate_potcar_header(source: Path, destination: Path, keep_lines: int = 650) -> None:
    """A pruned-for-archiving OUTCAR, built from a real one: the header
    slice that carries all three fields, with every ZVAL line dropped.

    That is what stripping the POTCAR block does -- it takes the
    per-species ``POMASS =...; ZVAL =...`` lines and the summary ``ZVAL``
    line with it, while NELECT and 'ions per type' are written elsewhere
    and survive. Derived from real VASP text rather than hand-written, so
    the line shapes are the ones that actually occur.
    """
    with open(source, errors="replace") as handle:
        head = [line for _, line in zip(range(keep_lines), handle)]
    destination.write_text("".join(l for l in head if "ZVAL" not in l))


@pytest.mark.skipif(not _VCD0_OUTCAR.exists(), reason=f"{_VCD0_OUTCAR} not present")
def test_charge_from_outcar_refuses_an_outcar_with_its_potcar_header_amputated(tmp_path):
    """The real failure this regression exists for: an archived
    ``vac_1_Cd_-2/vasp_ncl/OUTCAR``, pruned of its POTCAR header, made
    charge_from_outcar return a number instead of refusing.

    The control half matters as much as the refusal: the same slice with
    its ZVAL lines intact must still give the right answer, so what is
    being pinned is the amputation and not the slicing.
    """
    intact = tmp_path / "intact_OUTCAR"
    with open(_VCD0_OUTCAR, errors="replace") as handle:
        intact.write_text("".join(line for _, line in zip(range(650), handle)))
    assert charge.charge_from_outcar(intact) == 0

    pruned = tmp_path / "pruned_OUTCAR"
    _amputate_potcar_header(_VCD0_OUTCAR, pruned)
    assert "NELECT" in pruned.read_text()  # the field that survives pruning
    assert "ZVAL" not in pruned.read_text()

    with pytest.raises(ValueError) as exc:
        charge.charge_from_outcar(pruned)
    message = str(exc.value)
    assert "ZVAL" in message          # which field is missing
    assert "truncated" in message or "pruned" in message
    assert "charge=" in message       # what to do instead


def test_charge_from_outcar_refuses_fields_that_are_present_but_empty(tmp_path):
    """The hole the archived file fell through, in isolation.

    An empty list is not ``None``, so it passed every check: the
    length comparison held (0 == 0), the sum over an empty pairing was
    zero, and ``0 - NELECT`` came out an integer. The function returned
    ``-NELECT`` -- a plausible-looking charge for a 63-atom cell, and
    simply wrong.
    """
    stub = tmp_path / "OUTCAR"
    stub.write_text(
        "   NELECT =     566.0000    total number of electrons\n"
        "   ions per type =\n"
        "   ZVAL   =\n"
    )
    with pytest.raises(ValueError, match="carrying no values"):
        charge.charge_from_outcar(stub)


def test_charge_from_outcar_refuses_mismatched_type_counts(tmp_path):
    stub = tmp_path / "OUTCAR"
    stub.write_text(
        "   NELECT =     576.0000    total number of electrons\n"
        "   ions per type =              32  32  8\n"
        "   ZVAL   =  12.00  6.00\n"
    )
    with pytest.raises(ValueError, match="ion type"):
        charge.charge_from_outcar(stub)


# ---------------------------------------------------------------------------
# The far field
# ---------------------------------------------------------------------------


def test_wigner_seitz_radius_of_a_cubic_supercell(cdte_bulk):
    # 2x2x2 of a 6.48 Angstrom cube: half the 12.96 Angstrom edge.
    assert charge.wigner_seitz_radius(cdte_bulk) == pytest.approx(6.48)


def test_far_field_is_the_complement_of_sites_within(cdte_bulk):
    from doped_spectra.geometry import sites_within

    far, radius = charge.far_field_site_indices(cdte_bulk, (0.0, 0.0, 0.0), radius=5.0)
    near = sites_within(cdte_bulk, (0.0, 0.0, 0.0), 5.0)
    assert radius == 5.0
    assert set(far).isdisjoint(near)
    assert len(far) + len(near) == len(cdte_bulk)


def test_far_field_refuses_when_too_few_sites_remain(cdte_bulk):
    with pytest.raises(ValueError, match="too few for a meaningful far-field"):
        charge.far_field_site_indices(cdte_bulk, (0.0, 0.0, 0.0), radius=11.0)


# ---------------------------------------------------------------------------
# The q == 0 route, end to end on real output
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _VCD0_OUTCAR.exists(), reason=f"{_VCD0_OUTCAR} not present")
def test_alignment_from_outcars_on_the_real_neutral_pair(cdte_bulk, cdte_vcd):
    """Real v_Cd(0) against real bulk CdTe. Both neutral, so V_model = 0
    and the far-field average *is* C -- this is the route's exact domain,
    not an approximation to it."""
    alignment = charge.potential_alignment_from_outcars(
        _VCD0_OUTCAR, _BULK_OUTCAR, cdte_vcd, cdte_bulk, (0.0, 0.0, 0.0)
    )

    assert alignment.method == "outcar_far_field"
    assert alignment.charge == 0
    assert alignment.radius_ang == pytest.approx(6.48)
    assert alignment.n_sites == 32
    # Two neutral cells of the same host: a small residual offset, not a
    # volt. Pinned loosely -- what is being locked is the order of
    # magnitude and the sign, not a converged physical value.
    assert -0.2 < alignment.delta_v_eV < 0.0
    assert alignment.delta_v_eV == pytest.approx(-0.06295, abs=1e-4)


@pytest.mark.skipif(not _VCD0_OUTCAR.exists(), reason=f"{_VCD0_OUTCAR} not present")
def test_alignment_metadata_is_json_safe_and_carries_its_units(cdte_bulk, cdte_vcd):
    import json

    alignment = charge.potential_alignment_from_outcars(
        _VCD0_OUTCAR, _BULK_OUTCAR, cdte_vcd, cdte_bulk, (0.0, 0.0, 0.0)
    )
    md = alignment.as_metadata()
    assert md["aligned"] is True
    assert md["alignment_shift_eV"] == alignment.delta_v_eV
    assert md["alignment_method"] == "outcar_far_field"
    assert md["alignment_radius_ang"] == pytest.approx(6.48)
    json.dumps(md)


def test_outcar_route_refuses_a_charged_cell(cdte_bulk, cdte_vcd):
    """The decision this whole module turns on. The message has to explain
    the decomposition, not just forbid -- the user's next move depends on
    understanding that this route would return C + <V_model>."""
    with pytest.raises(ValueError) as exc:
        charge.potential_alignment_from_outcars(
            _VCD0_OUTCAR, _BULK_OUTCAR, cdte_vcd, cdte_bulk, (0.0, 0.0, 0.0),
            charge=-2,
        )
    message = str(exc.value)
    assert "q = -2" in message
    assert "C + <V_model>" in message
    assert "potential_alignment_from_entry" in message
    assert "--alignment" in message


def test_outcar_route_refuses_a_species_missing_from_the_bulk_far_field(
    cdte_bulk, cdte_vcd
):
    """Referencing per species is the point: Cd and Te core potentials
    differ by far more than any alignment, so a mean over a mixed set
    would track the species ratio instead of the physics."""
    substituted = cdte_vcd.copy()
    for i, site in enumerate(substituted):
        if site.specie.symbol == "Cd":
            substituted.replace(i, "Zn")
    with pytest.raises(ValueError, match="far field but not in the bulk"):
        charge.potential_alignment_from_outcars(
            _VCD0_OUTCAR, _BULK_OUTCAR, substituted, cdte_bulk, (0.0, 0.0, 0.0),
            charge=0,
        )


# ---------------------------------------------------------------------------
# The q != 0 route: read C out of what doped already computed
# ---------------------------------------------------------------------------


class _FakeEntry:
    def __init__(self, corrections_metadata, charge_state=-2, name="v_Cd_-2"):
        self.corrections_metadata = corrections_metadata
        self.charge_state = charge_state
        self.name = name
        # Deliberately populated and deliberately never read: it is
        # E_Madelung + q*C, the wrong quantity for a spectrum.
        self.corrections = {"kumagai_charge_correction": 0.71}


def _efnv(average_potential_diff, charge_state=-2):
    pydefect = pytest.importorskip("pydefect.corrections.efnv_correction")
    site = pydefect.PotentialSite(
        specie="Cd", distance=6.0,
        potential=average_potential_diff, pc_potential=0.0,
    )
    return pydefect.ExtendedFnvCorrection(
        charge=charge_state, point_charge_correction=0.55,
        defect_region_radius=5.0, sites=[site], defect_coords=(0.0, 0.0, 0.0),
    )


def test_alignment_from_entry_kumagai_flips_the_sign_back():
    """doped feeds pydefect negated potentials, so its
    average_potential_diff is in the opposite convention to
    xas.core_level_shift_from_outcar. charge.py puts it back."""
    entry = _FakeEntry({
        "kumagai_charge_correction": {"pydefect_ExtendedFnvCorrection": _efnv(0.08)},
        # doped writes its own error estimate alongside, under the same
        # name plus a suffix. It must not be mistaken for a method.
        "kumagai_charge_correction_error": 0.01,
    })
    alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.method == "kumagai_efnv"
    assert alignment.delta_v_eV == pytest.approx(-0.08)
    assert alignment.charge == -2


def test_alignment_from_entry_freysoldt_takes_mean_alignments_as_is():
    entry = _FakeEntry({
        "freysoldt_charge_correction": {
            "electrostatic": 0.55,      # Madelung, must not be read
            "potential": -0.16,         # q*C, must not be read
            "alignments": {0: 0.07, 1: 0.09, 2: 0.08},
            "mean_alignments": 0.08,
            "plot_data": {},
        },
        "freysoldt_charge_correction_error": 0.01,
    })
    alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.method == "freysoldt_fnv"
    assert alignment.delta_v_eV == pytest.approx(0.08)


def test_alignment_from_entry_accepts_pymatgens_own_shorter_key():
    """pymatgen's DefectEntry.get_freysoldt_correction writes 'freysoldt';
    doped's writes 'freysoldt_charge_correction'. An entry can carry
    either depending on which code path corrected it."""
    entry = _FakeEntry({"freysoldt": {"mean_alignments": 0.05}})
    assert charge.potential_alignment_from_entry(entry).delta_v_eV == pytest.approx(0.05)


def test_alignment_from_entry_raises_on_an_unknown_correction_key():
    """If doped grows a third method, the wrong failure would be to
    quietly report 'no alignment available'."""
    entry = _FakeEntry({"some_new_scheme_charge_correction": {"mean_alignments": 0.05}})
    with pytest.raises(ValueError, match="does not know how to read"):
        charge.potential_alignment_from_entry(entry)


def test_alignment_from_entry_ignores_error_suffix_keys():
    """The literal rule 'raise on any unrecognised key' would fire on
    almost every genuinely corrected entry: doped writes
    '<method>_error' alongside every correction it applies."""
    entry = _FakeEntry({
        "kumagai_charge_correction": {"pydefect_ExtendedFnvCorrection": _efnv(0.08)},
        "kumagai_charge_correction_error": 0.01,
        "freysoldt_charge_correction_error": 0.02,
    })
    assert charge.potential_alignment_from_entry(entry).method == "kumagai_efnv"


def test_alignment_from_entry_says_why_an_empty_metadata_is_normal():
    entry = _FakeEntry({})
    with pytest.raises(ValueError, match="carries no corrections_metadata"):
        charge.potential_alignment_from_entry(entry)


def test_manual_alignment_is_the_escape_hatch():
    """A charged cell with no corrections_metadata is a dead end for every
    automatic route. This package will not invent C, but it applies and
    records one."""
    alignment = charge.manual_alignment(-0.21)
    assert alignment.delta_v_eV == pytest.approx(-0.21)
    assert alignment.method == "manual"
    assert alignment.as_metadata()["aligned"] is True


# ---------------------------------------------------------------------------
# Range check: two plausibility windows, because q == 0 and q != 0 are
# different quantities of different size
# ---------------------------------------------------------------------------


def test_implausible_alignment_warns_but_still_applies():
    entry = _FakeEntry({"freysoldt": {"mean_alignments": 12.0}})
    with pytest.warns(UserWarning, match="do not share an energy reference"):
        alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.delta_v_eV == pytest.approx(12.0)


def test_a_charged_alignment_that_is_suspiciously_tiny_warns():
    entry = _FakeEntry({"freysoldt": {"mean_alignments": 1e-9}})
    with pytest.warns(UserWarning, match="read from the wrong place"):
        charge.potential_alignment_from_entry(entry)


def test_the_neutral_window_is_looser_at_the_bottom_and_tighter_at_the_top():
    """0.1 eV is unremarkable between two neutral cells and would be
    suspiciously small for a charged one; 0.8 eV is the other way round.
    A single window could not say both."""
    neutral = _FakeEntry({"freysoldt": {"mean_alignments": 0.1}}, charge_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        charge.potential_alignment_from_entry(neutral)
    assert not [w for w in caught if "Potential alignment" in str(w.message)]

    charged = _FakeEntry({"freysoldt": {"mean_alignments": 0.8}}, charge_state=-2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        charge.potential_alignment_from_entry(charged)
    assert not [w for w in caught if "Potential alignment" in str(w.message)]

    loud = _FakeEntry({"freysoldt": {"mean_alignments": 0.8}}, charge_state=0)
    with pytest.warns(UserWarning, match="two \\*neutral\\* cells"):
        charge.potential_alignment_from_entry(loud)
