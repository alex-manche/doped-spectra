"""Potential alignment: the charge selects the route, and the two
libraries' sign conventions disagree.

The sign test below (``test_doped_negates_vasp_core_potentials``) is the
one that matters most and the only one that can be written against real
output today. A correction of the wrong sign does not break anything
visible -- it moves every spectrum by twice the right amount, in the
wrong direction -- so it has to be pinned by redundancy rather than by
reading, exactly like ``ir.born_charge_sum``.

Every route now runs on real output: the ``q = 0`` far-field average on
the v_Cd(0)/bulk OUTCAR pair, the ``q != 0`` FNV read on an archived
``DefectsParser`` entry, and the ``q != 0`` eFNV read on a pair
recomputed with ``LVHAR=.TRUE.`` so both schemes could be run on the same
potentials (``tests/data/CdTe_vCd-2_charged_pair/``).

That pair also settles the sign convention by redundancy rather than by
reading: eFNV and FNV compute ``C`` by different routes and agree in
sign, -14.755 meV against -7.530 meV. One arm of that comparison is a
recorded constant rather than a replay -- FNV needs the two LOCPOTs,
48 MB each -- and ``test_the_two_schemes_agree_in_sign_and_magnitude``
says so, along with how to reproduce it.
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
_XPS_OUTCAR = _DATA / "CdTe_bulk_ICORELEVEL1_OUTCAR"
# The real charged defect: v_Cd(-2) in CdTe, doped/ShakeNBreak-generated,
# and the file the two charge_from_outcar bugs were found on. See
# tests/data/README.md for its provenance.
_VCD2_OUTCAR = _DATA / "CdTe_vCd-2_dNELECT_head_OUTCAR"
_VCD2_JSON = _DATA / "CdTe_vCd-2_fnv_parsed.json"
# The charged pair recomputed so that *both* correction schemes could run
# on the same potentials: static PBE SCF, LVHAR=.TRUE., 2026-09-18. See
# tests/data/README.md.
_PAIR = _DATA / "CdTe_vCd-2_charged_pair"
_PAIR_DEFECT_OUTCAR = _PAIR / "defect" / "OUTCAR"
_PAIR_BULK_OUTCAR = _PAIR / "bulk" / "OUTCAR"
_PAIR_JSON = _PAIR / "parsed_entry.json"

# FNV's C for this same pair, pinned rather than recomputed: the Freysoldt
# scheme needs the two LOCPOTs (48 MB each), which cannot be shipped. Both
# numbers were produced once from the same potentials -- see the module
# docstring and tests/data/README.md for how to reproduce this arm.
_PAIR_FNV_DELTA_V_EV = -0.007529786113336999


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


def _outcar_header(source: Path, keep_lines: int = 650) -> list[str]:
    """The header slice of a real OUTCAR: every line before the first
    ionic step, which is where all three charge fields live."""
    with open(source, errors="replace") as handle:
        return [line for _, line in zip(range(keep_lines), handle)]


@pytest.mark.skipif(not _VCD2_OUTCAR.exists(), reason=f"{_VCD2_OUTCAR} not present")
def test_charge_from_outcar_on_the_real_charged_defect():
    """The function's only non-zero-charge test on real output, and the
    file both of its bugs were found on: v_Cd(-2) in CdTe, 31 Cd + 32 Te,
    NELECT 566 against a neutral 564.

    ``"NELECT" in line`` matched the POSCAR *title* -- doped/ShakeNBreak
    name a charged defect "vac_1_Cd[0. 0. 0.]_KV=-dNELECT=-2", and that
    string sits at lines 189 and 332, both before the real NELECT at 388.
    The old regex captured -2 as the electron count and returned
    564 - (-2) = 566 in place of -2. Every OUTCAR validated against before
    this one was neutral, so none carried the string: the bug fired only
    on the files this function exists for.
    """
    text = _VCD2_OUTCAR.read_text()
    # If the extract ever stops carrying the trap, this stops testing it.
    assert text.count("dNELECT=-2") == 2
    assert text.index("dNELECT=-2") < text.index("total number of electrons")

    assert charge._scan_outcar_header(_VCD2_OUTCAR) == (566.0, [31, 32], [12.0, 6.0])
    assert charge.charge_from_outcar(_VCD2_OUTCAR) == -2


def test_charge_from_outcar_ignores_shakenbreaks_distorted_naming(tmp_path):
    """ShakeNBreak's *distorted* structures are named differently --
    "-55.0%_Bond__vac_1_Cd[0. 0. 0.]_-dNELECT=0__num_neighbours=2", with
    dNELECT mid-string and no "_KV=-" prefix (shape taken from
    ShakeNBreak's own test data). A run directory is full of those, so the
    trap was never confined to the undistorted calculation, and the real
    extract above only carries the other form.
    """
    lines = _outcar_header(_VCD2_OUTCAR)
    decoy = "   POSCAR =  -55.0%_Bond__vac_1_Cd[0. 0. 0.]_-dNELECT=-2__num_neighbours=2\n"
    distorted = tmp_path / "OUTCAR"
    distorted.write_text(decoy + "".join(lines))
    assert charge.charge_from_outcar(distorted) == -2


@pytest.mark.skipif(not _VCD2_OUTCAR.exists(), reason=f"{_VCD2_OUTCAR} not present")
def test_zval_is_read_from_the_summary_line_not_the_per_species_blocks(tmp_path):
    """The per-species POTCAR blocks carry ZVAL too ("POMASS = 112.411;
    ZVAL = 12.000  mass and valenz"), and there are as many of them as
    species. Only the summary line is wanted, and it is excluded by
    requiring the whole line to be "ZVAL = <numbers>" -- by construction,
    not by where the name happens to sit."""
    lines = _outcar_header(_VCD2_OUTCAR)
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


@pytest.mark.skipif(not _VCD2_OUTCAR.exists(), reason=f"{_VCD2_OUTCAR} not present")
def test_the_header_scan_stops_at_the_first_ionic_step(tmp_path):
    """A structural stop, not a line budget: NFPP's header alone runs to
    1127 lines, so any round number is either too small for some real file
    or large enough to be meaningless. Anything written after the first
    step must not be reachable -- here, a decoy NELECT line."""
    lines = _outcar_header(_VCD2_OUTCAR)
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


@pytest.mark.skipif(not _VCD2_OUTCAR.exists(), reason=f"{_VCD2_OUTCAR} not present")
def test_charge_from_outcar_refuses_an_outcar_with_its_potcar_header_amputated(tmp_path):
    """The other real failure, on the same file: an archived copy of this
    OUTCAR pruned of its POTCAR header made charge_from_outcar return a
    number instead of refusing.

    The control half matters as much as the refusal: the same file with
    its ZVAL lines intact must still give -2, so what is being pinned is
    the amputation and not the reading.
    """
    assert charge.charge_from_outcar(_VCD2_OUTCAR) == -2

    pruned = tmp_path / "pruned_OUTCAR"
    _amputate_potcar_header(_VCD2_OUTCAR, pruned)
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
    with pytest.warns(UserWarning, match="standard error on its own estimates"):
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

    with pytest.warns(UserWarning, match="standard error on its own estimates"):
        alignment = charge.potential_alignment_from_outcars(
            _VCD0_OUTCAR, _BULK_OUTCAR, cdte_vcd, cdte_bulk, (0.0, 0.0, 0.0)
        )
    md = alignment.as_metadata()
    assert md["aligned"] is True
    assert md["alignment_shift_eV"] == alignment.delta_v_eV
    assert md["alignment_method"] == "outcar_far_field"
    assert md["alignment_radius_ang"] == pytest.approx(6.48)
    assert md["alignment_spread_sem_eV"] == pytest.approx(alignment.spread_sem_eV)
    assert md["alignment_spread_sd_eV"] == pytest.approx(alignment.spread_sd_eV)
    # The optimistic bar is the smaller one, always.
    assert alignment.spread_sem_eV < alignment.spread_sd_eV
    assert md["alignment_axis_range_eV"] is None  # FNV-only key
    assert md["alignment_plateau_shift_eV"] is None  # eFNV-only key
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


def test_an_icorelevel_outcar_has_no_core_potentials_and_the_refusal_names_the_run_that_has(cdte_bulk):
    """VASP leaves the "average (electrostatic) potential at core" block out
    of an ICORELEVEL run, in 6.6.0 as in every older version seen. Both real core-level fixtures are
    complete runs without it, and they are the OUTCARs an XPS or XAS
    comparison has to hand: NFPP's tier 1 (2026-10-27) took the far field
    from each cell's EFG run instead. The refusal used to call the block
    "present in any completed calculation"."""
    with pytest.raises(ValueError) as refusal:
        charge.potential_alignment_from_outcars(
            _XPS_OUTCAR, _BULK_OUTCAR, cdte_bulk, cdte_bulk, (0.0, 0.0, 0.0), charge=0,
        )
    message = str(refusal.value)
    assert _XPS_OUTCAR.name in message
    assert "ICORELEVEL = 1 run" in message and "VASP leaves that block out of those" in message
    assert "EFG (LEFG)" in message and "same cell at the same geometry" in message
    assert "any completed calculation" not in message

    # The by-site reader of the same block, on the real core-hole run.
    with pytest.raises(ValueError, match=r"ICORELEVEL = 2 run.*without the core hole"):
        core_level_shift_from_outcar(_XAS_OUTCAR, 0)


def test_an_outcar_cut_short_of_its_core_potentials_is_not_called_a_core_level_run(tmp_path):
    cut = tmp_path / "OUTCAR"
    lines = _BULK_OUTCAR.read_text(errors="replace").splitlines(keepends=True)
    first = next(i for i, line in enumerate(lines) if "potential at core" in line)
    cut.write_text("".join(lines[:first]))
    with pytest.raises(ValueError) as refusal:
        core_level_shift_from_outcar(cut, 0, allow_unconverged=True)
    message = str(refusal.value)
    assert "stopped before" in message and "ICORELEVEL" not in message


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


@pytest.mark.skipif(not _VCD2_JSON.exists(), reason=f"{_VCD2_JSON} not present")
def test_alignment_from_the_real_fnv_parsed_entry():
    """The q != 0 route end to end on real doped output: v_Cd(-2) in CdTe
    as DefectsParser wrote it, dielectric 9.13.

    Three things are pinned at once, and the arithmetic between them is
    what makes this more than a value check:

    * ``corrections`` holds 0.737646 eV -- Madelung 0.683515 plus
      alignment 0.054131, summed into one scalar *energy*. That is the
      number this package must never read.
    * ``mean_alignments`` is -0.0270655 eV: C itself, before the
      multiplication by q. ``mean_alignments * q`` reproduces the
      metadata's own ``potential`` term exactly, which is the proof that
      what is being read is the potential and not the energy.
    * FNV, not eFNV, because this run's OUTCAR has no "average
      (electrostatic) potential at core" block for doped to build site
      potentials from -- so the kumagai_efnv branch stays covered only by
      a synthetic object (see the module docstring).

    The entry also carries a real ``freysoldt_charge_correction_error``
    key, so the ``*_error`` skip rule is exercised on genuine doped output
    rather than only on a hand-built dict.
    """
    from monty.serialization import loadfn

    pytest.importorskip("doped")
    entry = loadfn(str(_VCD2_JSON))["vac_1_Cd_-2"]
    assert entry.charge_state == -2

    metadata = entry.corrections_metadata["freysoldt_charge_correction"]
    assert set(entry.corrections_metadata) == {
        "freysoldt_charge_correction",
        "freysoldt_charge_correction_error",
    }

    alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.method == "freysoldt_fnv"
    assert alignment.charge == -2
    assert alignment.delta_v_eV == pytest.approx(-0.027065515891402225, abs=1e-12)

    # C * q is the energy term doped recorded -- so this is C, not q*C.
    assert alignment.delta_v_eV * entry.charge_state == pytest.approx(
        metadata["potential"], abs=1e-12
    )
    # ...and Madelung + q*C is the scalar in `corrections`, the one that
    # cannot be un-summed and is therefore never read.
    assert metadata["electrostatic"] + metadata["potential"] == pytest.approx(
        entry.corrections["freysoldt_charge_correction"], abs=1e-9
    )
    # The three axes agree to ~1e-6 eV, so the mean is not hiding a
    # divergent direction.
    per_axis = [float(v) for v in metadata["alignments"].values()]
    assert max(per_axis) - min(per_axis) < 1e-5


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
# The two-route cross-check, on one pair of real calculations
# ---------------------------------------------------------------------------


def _pair_entry():

    pytest.importorskip("doped")
    from doped_spectra.from_doped import _loadfn_with_versions

    # The real decoding path, with the version diagnosis on failure.
    return _loadfn_with_versions(_PAIR_JSON)["v_Cd_-2"]


@pytest.mark.skipif(not _PAIR_JSON.exists(), reason=f"{_PAIR_JSON} not present")
def test_alignment_from_the_real_efnv_parsed_entry():
    """The eFNV/Kumagai branch on real output, which until this fixture
    existed was covered only by a synthetic ExtendedFnvCorrection.

    What made it possible: the archived charged run had no "average
    (electrostatic) potential at core" block, so doped had no site
    potentials and fell back to FNV. This pair was recomputed with
    LVHAR=.TRUE. so both schemes could run on the same potentials.
    """
    entry = _pair_entry()
    assert entry.charge_state == -2
    assert set(entry.corrections_metadata) == {
        "kumagai_charge_correction",
        "kumagai_charge_correction_error",
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alignment = charge.potential_alignment_from_entry(entry)
    # A healthy charged cell: in particular, no plateau warning.
    assert not [w for w in caught if "Potential alignment" in str(w.message)]
    assert alignment.method == "kumagai_efnv"
    assert alignment.charge == -2
    assert alignment.delta_v_eV == pytest.approx(-0.014754826648457880, abs=1e-12)
    # 14 more sites with the region at 5.04 Angstrom move the correction
    # by +0.011 eV, 1.9 standard errors.
    assert alignment.plateau_shift_eV == pytest.approx(-0.0057079, abs=1e-6)
    assert alignment.spread_sem_eV == pytest.approx(0.00297945330555051, abs=1e-12)
    # doped records the standard error here; the scatter it was computed
    # over is 17.1 meV, larger than C itself.
    assert alignment.spread_sd_eV == pytest.approx(0.017116, abs=1e-5)
    # eFNV averages over sites, not directions, so there is no per-axis
    # counterpart to record.
    assert alignment.axis_range_eV is None

    efnv = entry.corrections_metadata["kumagai_charge_correction"][
        "pydefect_ExtendedFnvCorrection"
    ]
    # The sign flip, stated as an identity rather than as a value.
    assert alignment.delta_v_eV == pytest.approx(-efnv.average_potential_diff)
    assert efnv.point_charge_correction == pytest.approx(0.6838856430390526, abs=1e-9)
    assert entry.corrections["kumagai_charge_correction"] == pytest.approx(
        0.7133952963359684, abs=1e-9
    )


@pytest.mark.skipif(
    not _PAIR_DEFECT_OUTCAR.exists(), reason=f"{_PAIR_DEFECT_OUTCAR} not present"
)
def test_the_outcar_route_refuses_this_pair_even_though_it_could_read_it():
    """Both OUTCARs here *do* carry core potentials -- unlike the archived
    run -- so the far-field route could compute a number. It refuses
    anyway, because at q != 0 that number would be C + <V_model> rather
    than C, and the two differ by the image-charge term. The refusal is
    about validity, not about missing data, and the message has to say
    which.
    """
    assert charge.charge_from_outcar(_PAIR_DEFECT_OUTCAR) == -2
    assert charge.charge_from_outcar(_PAIR_BULK_OUTCAR) == 0
    for outcar in (_PAIR_DEFECT_OUTCAR, _PAIR_BULK_OUTCAR):
        assert "average (electrostatic) potential at core" in outcar.read_text()

    defect = Structure.from_file(str(_PAIR / "defect" / "POSCAR"))
    bulk = Structure.from_file(str(_PAIR / "bulk" / "POSCAR"))
    with pytest.raises(ValueError) as exc:
        charge.potential_alignment_from_outcars(
            _PAIR_DEFECT_OUTCAR, _PAIR_BULK_OUTCAR, defect, bulk, (0.0, 0.0, 0.0)
        )
    message = str(exc.value)
    assert "the far-field OUTCAR route is only valid at q = 0" in message
    assert "C + <V_model>" in message


@pytest.mark.skipif(not _PAIR_JSON.exists(), reason=f"{_PAIR_JSON} not present")
def test_the_two_schemes_agree_in_sign_and_magnitude():
    """The redundancy that settles the sign convention by measurement.

    eFNV and FNV compute C by genuinely different routes -- site
    potentials beyond a Wigner-Seitz radius against planar averages in a
    window, negated potentials against un-negated ones -- so agreement
    between them is evidence about the convention, not a tautology. They
    give -14.755 meV and -7.530 meV: the **same sign**. Under the opposite
    reading of doped's negation eFNV would land at +14.755 meV, and every
    spectrum aligned through that branch would move the wrong way.

    **One arm is pinned, not replayed.** FNV needs the two LOCPOTs (48 MB
    each), which are not shippable, so its C is the recorded constant
    ``_PAIR_FNV_DELTA_V_EV``. Both numbers were produced once from the
    same potentials; ``tests/data/README.md`` records how to reproduce
    that arm (LVHAR=.TRUE., then ``get_freysoldt_correction`` with
    ``defect_locpot``/``bulk_locpot`` passed by hand -- parsing does not
    load them when it takes the eFNV route).

    The assertion is agreement *within the dispersions*, not equality to a
    tight tolerance, and that is the honest form: the two differ by
    7.2 meV against a site-to-site scatter of 17 meV and a standard error
    of 3.0 meV. Demanding more would be demanding that a 64-atom supercell
    know its own alignment better than it does.
    """
    import numpy as np

    entry = _pair_entry()
    efnv_alignment = charge.potential_alignment_from_entry(entry)
    dv_efnv = efnv_alignment.delta_v_eV
    dv_fnv = _PAIR_FNV_DELTA_V_EV

    assert np.sign(dv_efnv) == np.sign(dv_fnv)

    efnv = entry.corrections_metadata["kumagai_charge_correction"][
        "pydefect_ExtendedFnvCorrection"
    ]
    far = [s.diff_pot for s in efnv.sites if s.distance > efnv.defect_region_radius]
    site_scatter = float(np.std(far, ddof=1))
    difference = abs(dv_efnv - dv_fnv)

    # Well inside the site-to-site scatter the two schemes sample, and a
    # couple of standard errors of the mean -- which is what "the same
    # number, measured two ways, in a cell this size" looks like.
    assert difference < site_scatter
    assert difference < 4 * efnv_alignment.spread_sem_eV
    assert difference == pytest.approx(0.007225, abs=1e-5)


# ---------------------------------------------------------------------------
# Range check: two plausibility windows, because q == 0 and q != 0 are
# different quantities of different size
# ---------------------------------------------------------------------------


def test_implausible_alignment_warns_but_still_applies():
    entry = _FakeEntry({"freysoldt": {"mean_alignments": 12.0}})
    with pytest.warns(UserWarning, match="do not share an energy reference"):
        alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.delta_v_eV == pytest.approx(12.0)


def test_an_exactly_zero_alignment_warns():
    """The only low-magnitude case worth flagging. A small C is the
    healthy outcome -- it is what is left after the model potential is
    subtracted, so the better the correction scheme works the smaller it
    gets, and the real v_Cd(-2) fixture sits at 27 meV. But a value
    indistinguishable from exactly zero means a field that was never
    computed."""
    entry = _FakeEntry({"freysoldt": {"mean_alignments": 1e-9}})
    with pytest.warns(UserWarning, match="indistinguishable from exactly zero"):
        charge.potential_alignment_from_entry(entry)


def test_a_small_but_real_alignment_does_not_warn():
    """27 meV is the measured value on the real charged fixture. An
    earlier lower bound of 0.05 eV would have warned on it, which is
    backwards: it is the healthy case."""
    entry = _FakeEntry({"freysoldt": {"mean_alignments": -0.027065515891402225}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        charge.potential_alignment_from_entry(entry)
    assert not [w for w in caught if "Potential alignment" in str(w.message)]


@pytest.mark.skipif(not _VCD2_JSON.exists(), reason=f"{_VCD2_JSON} not present")
def test_spread_and_axis_range_on_the_real_fnv_entry():
    """C's own error bar, on real output, from two different statistics.

    doped's own error estimate for FNV is a *standard deviation* -- 5.63
    meV, from the variance of the sampling window -- not a standard error,
    which is what it records for eFNV. The window size is in the metadata
    (``nobs = 15``), so the standard error follows: 1.46 meV. Both are
    recorded, and the difference between the two statistics is exactly
    what made them look consistent across branches when they were not.

    ``axis_range_eV`` is the peak-to-peak of the three per-axis estimates:
    1.4e-6 eV, four orders of magnitude tighter than either, because
    planar averages smooth what the within-window variance keeps.
    """
    from monty.serialization import loadfn

    pytest.importorskip("doped")
    entry = loadfn(str(_VCD2_JSON))["vac_1_Cd_-2"]
    alignment = charge.potential_alignment_from_entry(entry)

    error = entry.corrections_metadata["freysoldt_charge_correction_error"]
    # doped records the error in *energy* space (times |q|); the alignment
    # is a potential, so the two are only comparable after dividing.
    # doped's recorded number is the standard deviation on this branch.
    assert alignment.spread_sd_eV == pytest.approx(error / 2, abs=1e-12)
    assert alignment.spread_sd_eV == pytest.approx(0.005634968600286995, abs=1e-12)
    payload = entry.corrections_metadata["freysoldt_charge_correction"]
    nobs = payload["plot_data"]["0"]["pot_corr_uncertainty_md"]["stats"]["nobs"]
    assert nobs == 15
    assert alignment.spread_sem_eV == pytest.approx(
        alignment.spread_sd_eV / np.sqrt(nobs), abs=1e-12
    )
    assert alignment.axis_range_eV == pytest.approx(1.4261364591483527e-06, abs=1e-12)

    # The warning runs on the standard error, so it stays quiet at 5.4%;
    # on the standard deviation the same entry would read 21%.
    assert alignment.spread_sem_eV / abs(alignment.delta_v_eV) == pytest.approx(0.054, abs=0.005)
    assert alignment.spread_sd_eV / abs(alignment.delta_v_eV) == pytest.approx(0.208, abs=0.01)


def test_a_spread_comparable_to_the_alignment_warns():
    """The check that needs no calibration: C is a constant offset by
    construction, so its own estimates have to agree. When they scatter by
    as much as C itself, the far field is not flat -- and that is true
    whatever C's magnitude happens to be, which is exactly what a
    magnitude bound cannot say."""
    entry = _FakeEntry({
        "freysoldt": {
            "mean_alignments": 0.02,
            "alignments": {"0": 0.0, "1": 0.02, "2": 0.04},
            # nobs is what turns doped's recorded standard deviation into
            # the standard error the check runs on: 0.24/|q|=2 -> sd 0.12,
            # over 4 points -> sem 0.06, three times C itself.
            "plot_data": {
                str(i): {"pot_corr_uncertainty_md": {"stats": {"nobs": 4}}}
                for i in range(3)
            },
        },
        "freysoldt_error": 0.24,
    })
    with pytest.warns(UserWarning, match=r"standard error on its own estimates is .* \(300% of the value\)"):
        alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.spread_sd_eV == pytest.approx(0.12)
    assert alignment.spread_sem_eV == pytest.approx(0.06)
    assert alignment.axis_range_eV == pytest.approx(0.04)


def test_a_tiny_spread_on_a_tiny_alignment_does_not_warn():
    """The ratio alone would fire on two nearly identical cells, where C
    and its scatter are both near zero. The absolute floor is what stops
    that being reported as a problem."""
    entry = _FakeEntry({
        "freysoldt": {
            "mean_alignments": 0.0006,
            # 16 window points: sd 0.4 meV -> sem 0.1 meV, a ratio of 0.17
            # and below the absolute floor either way.
            "plot_data": {"0": {"pot_corr_uncertainty_md": {"stats": {"nobs": 16}}}},
        },
        "freysoldt_error": 0.0008,
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        charge.potential_alignment_from_entry(entry)
    assert not [w for w in caught if "standard error on its own" in str(w.message)]


def test_spread_is_absent_rather_than_invented_when_doped_recorded_none():
    """No error key, no spread: the diagnostic is reported when it exists
    and simply missing when it does not, never estimated from one number."""
    entry = _FakeEntry({"freysoldt": {"mean_alignments": 0.02}})
    alignment = charge.potential_alignment_from_entry(entry)
    assert alignment.spread_sem_eV is None
    assert alignment.spread_sd_eV is None
    assert alignment.as_metadata()["alignment_spread_sem_eV"] is None


def test_the_upper_bound_is_tighter_for_a_neutral_pair():
    """Only the upper bounds differ by charge, and they differ because the
    two quantities do: at q != 0 C is a finite-size artefact, at q == 0 it
    is the residual mismatch between two nearly identical cells, which has
    no reason to reach a volt. There is no lower bound on either -- a
    small C is the healthy case (see _ALIGNMENT_MAX_NEUTRAL_EV)."""
    quiet = _FakeEntry({"freysoldt": {"mean_alignments": 0.8}}, charge_state=-2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        charge.potential_alignment_from_entry(quiet)
    assert not [w for w in caught if "Potential alignment" in str(w.message)]

    loud = _FakeEntry({"freysoldt": {"mean_alignments": 0.8}}, charge_state=0)
    with pytest.warns(UserWarning, match=r"two \*neutral\* cells"):
        charge.potential_alignment_from_entry(loud)
