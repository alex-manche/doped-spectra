"""``from_doped``: the doped -> doped_spectra adapter.

The point of these tests is that the convenience route produces
*exactly* what the file route produces -- byte for byte, manifest
included -- and that the file route is untouched by its existence.

Fixtures are built in memory. A real ``DefectsGenerator`` run takes
seconds and pulls in symmetry analysis this module does not use; the
only doped machinery under test here is the ``DefectEntry`` attribute
contract, which a hand-built entry exercises just as well.
"""

from __future__ import annotations

import filecmp
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

doped = pytest.importorskip("doped")

from doped_spectra import from_doped  # noqa: E402


def _bulk_supercell(oxidation_states: bool = False) -> Structure:
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    if oxidation_states:
        # What doped's own bulk_supercell comes back as -- see
        # from_doped's module docstring, "Oxidation states".
        structure.add_oxidation_state_by_element({"Cd": 2, "Te": -2})
    return structure


def _defect_supercell() -> Structure:
    structure = _bulk_supercell()
    structure.remove_sites([0])  # v_Cd at the origin
    return structure


# Minimal POTCAR text: what vasp_electrons.neutral_nelect reads (one block
# per species, its ZVAL and the end-of-dataset marker), nothing else. With
# these ZVALs the v_Cd cell (Cd31Te32) holds 31*12 + 32*6 = 564 electrons
# when neutral, so charge state -2 is NELECT = 566.
_FAKE_CDTE_POTCAR = (
    "  PAW_PBE Cd 06Sep2000\n   POMASS =  112.411; ZVAL   =   12.000    mass and valenz\n"
    " End of Dataset\n"
    "  PAW_PBE Te 08Apr2002\n   POMASS =  127.600; ZVAL   =    6.000    mass and valenz\n"
    " End of Dataset\n"
)


@pytest.fixture
def potcar(tmp_path):
    path = tmp_path / "POTCAR"
    path.write_text(_FAKE_CDTE_POTCAR)
    return path


def _nelect(incar_path):
    from pymatgen.io.vasp.inputs import Incar

    return Incar.from_file(incar_path).get("NELECT")


@pytest.fixture
def entry():
    """A minimal ``DefectEntry``, built directly rather than generated.

    ``bulk_supercell`` is deliberately oxidation-state-decorated and
    ``defect_supercell`` is not, mirroring what doped 3.2.1 actually
    returns -- that asymmetry is the thing ``defect_context`` exists to
    absorb, so a fixture without it would test nothing.
    """
    from doped.core import Defect, DefectEntry
    from pymatgen.core.entries import ComputedStructureEntry
    from pymatgen.analysis.defects.core import Vacancy

    bulk = _bulk_supercell()
    defect_structure = _defect_supercell()
    defect = Vacancy(structure=bulk, site=bulk[0])
    entry = DefectEntry(
        defect=Defect.from_pmg_defect(defect) if hasattr(Defect, "from_pmg_defect") else defect,
        charge_state=0,
        sc_entry=ComputedStructureEntry(defect_structure, energy=-1.0),
        sc_defect_frac_coords=(0.0, 0.0, 0.0),
        name="v_Cd_0",
    )
    entry.defect_supercell = defect_structure
    entry.bulk_supercell = _bulk_supercell(oxidation_states=True)
    entry.wyckoff = "4a"
    return entry


# ---------------------------------------------------------------------------
# defect_context
# ---------------------------------------------------------------------------


def test_context_carries_what_the_cli_used_to_ask_for(entry):
    """The whole motivation: ``--defect-frac-coords 0 0 0`` is typed by
    hand today, and the entry already knows it."""
    context = from_doped.defect_context(entry)
    assert context.defect_frac_coords == (0.0, 0.0, 0.0)
    assert context.charge_state == 0
    assert context.label == "v_Cd_0"
    assert context.wyckoff == "4a"
    assert len(context.structure) == 63


def test_context_strips_oxidation_states_from_the_bulk_reference(entry):
    """doped's ``bulk_supercell`` comes back as ``Cd2+``/``Te2-`` while a
    CONTCAR read from disk is plain ``Cd``/``Te``.

    Left alone, the two routes would disagree on species identity -- so
    a bulk reference from doped would not compare equal to the same
    structure loaded from a file. Verified in both directions: the
    fixture really is decorated, and the context really is not.
    """
    assert entry.bulk_supercell[0].specie.oxi_state == 2  # the fixture is decorated
    context = from_doped.defect_context(entry)
    assert context.bulk_structure is not None
    assert all(
        getattr(site.specie, "oxi_state", None) is None for site in context.bulk_structure
    )
    assert {str(s.specie) for s in context.bulk_structure} == {"Cd", "Te"}
    # ...and the defect structure, which was never decorated, is unharmed.
    assert {str(s.specie) for s in context.structure} == {"Cd", "Te"}


def test_context_accepts_a_relaxed_structure_in_place_of_the_generated_one(entry):
    """``defect_supercell`` is the *unrelaxed* generated cell unless the
    entry came from parsed output. Substituting a relaxed CONTCAR must
    keep every other fact from the entry."""
    relaxed = _defect_supercell()
    relaxed.translate_sites([5], [0.01, 0.0, 0.0], frac_coords=True)
    context = from_doped.defect_context(entry, structure=relaxed)
    assert context.defect_frac_coords == (0.0, 0.0, 0.0)  # still the entry's
    assert context.charge_state == 0
    assert not np.allclose(
        context.structure.frac_coords, entry.defect_supercell.frac_coords
    )


def test_context_refuses_an_entry_with_no_structure_at_all(entry):
    entry.defect_supercell = None
    with pytest.raises(ValueError, match="no defect_supercell"):
        from_doped.defect_context(entry)


# ---------------------------------------------------------------------------
# The round trip that matters
# ---------------------------------------------------------------------------


def test_doped_route_writes_byte_identical_inputs_to_the_file_route(entry, tmp_path):
    """entry -> context -> generate_nmr_calculation must produce exactly
    what the file route produces, manifest included.

    This is the regression that protects the whole design claim: the
    adapter supplies arguments, it does not change behaviour. A manifest
    difference would show up here even though every INCAR tag matched,
    which is why the comparison is over the whole directory rather than
    over the INCAR alone.
    """
    from doped_spectra.nmr import generate_nmr_calculation

    via_doped, via_files = tmp_path / "doped", tmp_path / "files"
    from_doped.for_calculation(entry, generate_nmr_calculation, output_dir=via_doped)

    contcar = tmp_path / "CONTCAR"
    from_doped.defect_context(entry).structure.to(filename=str(contcar), fmt="poscar")
    generate_nmr_calculation(Structure.from_file(contcar), output_dir=via_files)

    written = sorted(p.name for p in via_doped.iterdir())
    assert written == sorted(p.name for p in via_files.iterdir())
    assert written  # not vacuously true
    for name in written:
        assert filecmp.cmp(via_doped / name, via_files / name, shallow=False), name


def test_for_calculation_passes_defect_coords_only_where_they_are_accepted(entry, tmp_path):
    """``generate_xas_calculation`` takes ``defect_frac_coords``;
    ``generate_nmr_calculation`` does not (NMR uses them at parse time).
    Passing them blindly would be a TypeError, so the helper reads the
    signature rather than assuming a common interface."""
    import inspect

    from doped_spectra.nmr import generate_nmr_calculation
    from doped_spectra.xas import generate_xas_calculation

    assert "defect_frac_coords" not in inspect.signature(generate_nmr_calculation).parameters
    assert "defect_frac_coords" in inspect.signature(generate_xas_calculation).parameters

    # The NMR one must not raise -- that is the actual assertion.
    from_doped.for_calculation(entry, generate_nmr_calculation, output_dir=tmp_path / "nmr")

    captured = {}

    def fake_xas(structure, **kwargs):
        captured.update(kwargs)
        return {}

    fake_xas.__module__ = "doped_spectra.xas"
    fake_xas.__signature__ = inspect.signature(generate_xas_calculation)
    from_doped.for_calculation(
        entry, fake_xas, technique="xas",
        potcar_path=None, absorber_species="Te", output_dir=tmp_path / "xas",
    )
    assert captured["defect_frac_coords"] == (0.0, 0.0, 0.0)


def test_explicit_kwargs_win_over_the_entry(entry, tmp_path):
    """The adapter fills gaps; it never overrides a deliberate choice."""
    import inspect

    captured = {}

    def fake(structure, defect_frac_coords=None, output_dir=None):
        captured["structure"] = structure
        captured["defect_frac_coords"] = defect_frac_coords
        return {}

    fake.__module__ = "doped_spectra.xas"
    from_doped.for_calculation(
        entry, fake, technique="xas",
        defect_frac_coords=(0.5, 0.5, 0.5), output_dir=tmp_path,
    )
    assert captured["defect_frac_coords"] == (0.5, 0.5, 0.5)


# ---------------------------------------------------------------------------
# The charge-state guard: the first thing a DefectEntry makes checkable
# ---------------------------------------------------------------------------


def test_ir_is_refused_on_a_charged_supercell(entry, tmp_path, potcar):
    """Documented as a caveat in ``inputs.born_charges_incar`` since the
    beginning and never enforceable, because nothing in this package
    knew the charge state. A DefectEntry does.

    Raises rather than warns: DFPT with a jellium background returns
    plausible-looking Born charges, so a warning would be attached to a
    result that looks fine.
    """
    from doped_spectra.ir import generate_ir_calculation

    entry.charge_state = -2
    context = from_doped.defect_context(entry)
    assert context.is_charged

    with pytest.raises(ValueError, match="charge state -2"):
        from_doped.for_calculation(
            entry, generate_ir_calculation, technique="ir", output_dir=tmp_path
        )
    # ...and it is an override, not a wall -- but the override does not
    # waive the electron count: the cell still has to run at charge -2,
    # in the Born-charge step as much as in the displaced cells.
    forced = tmp_path / "forced"
    from_doped.for_calculation(
        entry, generate_ir_calculation, technique="ir",
        allow_charged=True, potcar_path=potcar, output_dir=forced,
    )
    assert _nelect(forced / "born_charges" / "INCAR") == 566
    displaced = sorted(forced.glob("phonon_displacements/disp-*/INCAR"))
    assert displaced
    assert {_nelect(path) for path in displaced} == {566}


# ---------------------------------------------------------------------------
# Mixed theory: a hybrid structure probed by a semilocal route
# ---------------------------------------------------------------------------


def _hybrid(entry):
    """An entry whose source calculation used a hybrid, i.e. one parsed
    from output that carried LHFCALC."""
    entry.calculation_metadata = {
        "run_metadata": {"defect_incar": {"LHFCALC": True, "AEXX": 0.25, "ENCUT": 450}}
    }
    return from_doped.defect_context(entry)


def test_hybrid_source_is_detected_from_the_source_incar(entry):
    context = _hybrid(entry)
    assert context.is_hybrid_source
    assert context.hybrid_tags == ("LHFCALC", "AEXX")


@pytest.mark.parametrize(
    ("technique", "calc_type"),
    [("nmr", "shielding"), ("ir", None), ("raman", None)],
)
def test_semilocal_only_techniques_are_refused_on_a_hybrid_structure(
    entry, technique, calc_type
):
    """A hybrid geometry read by a semilocal probe describes a state
    neither functional predicts -- and for a polaron the distortion that
    localises it is exactly what the functional decided. The result looks
    normal, so this refuses rather than warns."""
    context = _hybrid(entry)
    with pytest.raises(ValueError) as exc:
        context.check_technique(technique, calc_type=calc_type)
    message = str(exc.value)
    assert "LHFCALC, AEXX" in message          # which tags, not just "a hybrid"
    assert "--allow-mixed-theory" in message   # the way out
    assert "polaron" in message                # why it is a refusal


@pytest.mark.parametrize(
    ("technique", "calc_type"),
    [
        pytest.param("nmr", "efg", id="efg_is_a_ground_state_property"),
        pytest.param("nmr", "hyperfine", id="hyperfine_allows_hybrids_on_purpose"),
        pytest.param("xps", None, id="xps"),
        pytest.param("optical", None, id="optical"),
        pytest.param("photoemission", None, id="photoemission"),
        pytest.param("xas", None, id="xas"),
    ],
)
def test_techniques_that_are_fine_with_a_hybrid_structure(entry, technique, calc_type):
    """The list is narrow on purpose, and each exclusion is checked
    against the code rather than assumed: nmr_hyperfine_incar *allows*
    LHFCALC deliberately (hybrids are the usual choice in the
    paramagnetic-NMR literature), EFG needs no linear response, and none
    of the others has a hybrid restriction at all."""
    _hybrid(entry).check_technique(technique, calc_type=calc_type)


def test_the_mixed_theory_refusal_names_what_to_do_instead(entry):
    """Like the charged-cell one, it has to teach: LCALCEPS exists and is
    affordable for IR's one dielectric calculation but not for Raman's
    6N of them, and that difference decides what a reader should do."""
    context = _hybrid(entry)
    with pytest.raises(ValueError) as ir_exc:
        context.check_technique("ir")
    with pytest.raises(ValueError) as raman_exc:
        context.check_technique("raman")

    assert "LCALCEPS" in str(ir_exc.value)
    assert "expensive but not impossible" in str(ir_exc.value)
    assert "6N displaced cells" in str(raman_exc.value)
    assert "prohibitive" in str(raman_exc.value)

    with pytest.raises(ValueError) as nmr_exc:
        context.check_technique("nmr", calc_type="shielding")
    # It has to say which *other* NMR routes still work.
    assert "efg" in str(nmr_exc.value)


def test_allow_mixed_theory_is_an_override_not_a_wall(entry, tmp_path):
    from doped_spectra.nmr import generate_nmr_calculation

    hybrid_entry = entry
    _hybrid(hybrid_entry)
    with pytest.raises(ValueError, match="no hybrid route"):
        from_doped.for_calculation(
            hybrid_entry, generate_nmr_calculation, technique="nmr",
            calc_type="shielding", output_dir=tmp_path / "refused",
        )
    from_doped.for_calculation(
        hybrid_entry, generate_nmr_calculation, technique="nmr",
        calc_type="shielding", allow_mixed_theory=True,
        output_dir=tmp_path / "forced",
    )


def test_every_violated_guard_needs_its_own_flag(entry):
    """A flag that names one reason must never disable a guard that names
    another. Raising on the first violation made the order of the checks
    an invisible dependency: --allow-charged waved through a hybrid
    refusal the user had never been shown."""
    entry.charge_state = -2
    context = _hybrid(entry)

    kinds = [v.kind for v in context.technique_violations("ir")]
    assert kinds == ["charged", "mixed_theory"]

    with pytest.raises(ValueError) as exc:
        context.check_technique("ir")
    message = str(exc.value)
    # Both are reported together, not one at a time.
    assert "2 independent reasons" in message
    assert "charge state -2" in message
    assert "no hybrid route" in message
    assert "--allow-charged --allow-mixed-theory" in message
    # ...and --allow-charged alone is no longer enough, because it names
    # one reason and there are two.
    with pytest.raises(ValueError, match="no hybrid route"):
        context.check_technique("ir", allow_charged=True)
    with pytest.raises(ValueError, match="charge state -2"):
        context.check_technique("ir", allow_mixed_theory=True)
    context.check_technique("ir", allow_charged=True, allow_mixed_theory=True)


def test_the_ir_refusal_gives_the_whole_recipe(entry):
    """The message used to end at "compute it on the neutral defect and
    state the approximation", which stopped being useful advice the moment
    ir.gamma_point_ir_spectrum grew born_from=. A refusal that names a way
    forward has to name all of it -- including the part that is easiest to
    get wrong, which is that the donor is a single point at *this* cell's
    geometry, not an independently relaxed neutral defect."""
    entry.charge_state = -2
    context = from_doped.defect_context(entry)

    with pytest.raises(ValueError) as exc:
        context.check_technique("ir")
    message = str(exc.value)

    assert "--allow-charged" in message      # step 1
    assert "NELECT" in message               # step 2, the part people miss
    assert "no relaxation" in message
    assert "--born-from" in message          # step 3
    assert "docs/pitfalls.md" in message     # where the long version lives


def test_the_raman_refusal_says_why_irs_way_out_does_not_transfer(entry):
    """Same reason string, deliberately different advice: Raman
    intensities come from deps/dQ, so which cell is displaced is a setup
    decision. Offering --born-from here would be a wrong answer."""
    entry.charge_state = -2
    context = from_doped.defect_context(entry)

    with pytest.raises(ValueError) as exc:
        context.check_technique("raman")
    message = str(exc.value)

    assert "does not transfer" in message
    assert "deps/dQ" in message
    assert "--born-from" not in message


def test_the_guard_only_covers_techniques_that_actually_break(entry, tmp_path, potcar):
    """NMR on a charged cell is fine -- the shielding is a property of
    the converged density. Guarding everything would be as wrong as
    guarding nothing. (It still needs the electron count, which is a
    different matter: see the NELECT tests below.)"""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    assert "nmr" not in from_doped.CHARGED_CELL_UNSUPPORTED
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr",
        potcar_path=potcar, output_dir=tmp_path / "nmr",
    )
    assert _nelect(tmp_path / "nmr" / "INCAR") == 566


# ---------------------------------------------------------------------------
# The electron count: how VASP is told the charge state
# ---------------------------------------------------------------------------
#
# The failure this closes: NELECT was listed as "not propagated" and
# nothing else wrote it, so every calculation set up from a charged entry
# ran at the NEUTRAL electron count -- a different defect, with no error
# and nothing in the outputs to say so.


def test_a_charged_entry_with_no_electron_count_is_refused(entry, tmp_path):
    """A generated entry carries no INCAR, so with no POTCAR either there
    is nothing to compute NELECT from. Refused, for every technique --
    including those the charge guard is happy with."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    with pytest.raises(ValueError, match="runs the NEUTRAL cell"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr", output_dir=tmp_path / "nmr"
        )
    assert not (tmp_path / "nmr" / "INCAR").exists()


def test_a_neutral_entry_keeps_vasps_default_count(entry, tmp_path, potcar):
    """Neutral is VASP's default, so nothing is written -- with or without
    a POTCAR -- and byte-identity with the file route is kept."""
    from doped_spectra.nmr import generate_nmr_calculation

    assert entry.charge_state == 0
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr", output_dir=tmp_path / "a"
    )
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr",
        potcar_path=potcar, output_dir=tmp_path / "b",
    )
    assert _nelect(tmp_path / "a" / "INCAR") is None
    assert _nelect(tmp_path / "b" / "INCAR") is None


def test_the_source_nelect_is_reused_for_the_same_cell(entry, tmp_path):
    """A parsed entry's own NELECT is the count its structure was relaxed
    with; reusing it needs no POTCAR, and the provenance says it was not
    checked against one."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    _with_source_incar(entry, ISPIN=1, NELECT=566)
    context = from_doped.defect_context(entry)
    settings, provenance = context.resolve_electron_count()
    assert settings == {"NELECT": 566.0}
    assert "NOT checked" in provenance["source"]

    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr", output_dir=tmp_path / "nmr"
    )
    assert _nelect(tmp_path / "nmr" / "INCAR") == 566


def test_a_source_run_at_the_wrong_charge_state_is_refused(entry, tmp_path, potcar):
    """The failure seen on NFPP's first series: a charged state run with
    the neutral electron count. Its structure and energy describe another
    defect, and reproducing its NELECT would carry that into every
    spectrum -- so with a POTCAR to check against, it is refused."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    _with_source_incar(entry, ISPIN=1, NELECT=564)  # the neutral count
    with pytest.raises(ValueError, match="not run at the charge state its entry claims"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr",
            potcar_path=potcar, output_dir=tmp_path / "nmr",
        )
    # An explicit NELECT is a deliberate choice: it wins, with a warning.
    with pytest.warns(UserWarning, match="was given explicitly"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr", potcar_path=potcar,
            incar_settings={"NELECT": 564}, output_dir=tmp_path / "explicit",
        )
    assert _nelect(tmp_path / "explicit" / "INCAR") == 564


def test_the_source_nelect_is_not_reused_for_another_cell(entry, tmp_path, potcar):
    """``structure=`` may substitute a different cell (here, one more Te
    removed). The source count belongs to the source cell, so it is
    recomputed from the POTCAR -- and refused without one."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    _with_source_incar(entry, ISPIN=1, NELECT=566)
    other = _defect_supercell()
    other.remove_sites([len(other) - 1])  # Cd31Te31: 558 neutral, 560 at -2

    with pytest.raises(ValueError, match="not the cell the source calculation ran on"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr", structure=other,
            output_dir=tmp_path / "refused",
        )
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr", structure=other,
        potcar_path=potcar, output_dir=tmp_path / "nmr",
    )
    assert _nelect(tmp_path / "nmr" / "INCAR") == 560


def test_inherit_incar_false_still_writes_the_electron_count(entry, tmp_path, potcar):
    """Turning off inheritance drops the source's physics preferences, not
    the charge state: NELECT is what makes the cell the defect it is."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    _with_source_incar(entry, ISPIN=1, ENCUT=520.0)
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr", inherit_incar=False,
        potcar_path=potcar, output_dir=tmp_path / "nmr",
    )
    from pymatgen.io.vasp.inputs import Incar

    incar = Incar.from_file(tmp_path / "nmr" / "INCAR")
    assert incar["NELECT"] == 566
    assert "ENCUT" not in incar


# ---------------------------------------------------------------------------
# NUPDOWN: a fixed moment has to be reachable with whole electrons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nelect", "nupdown", "ok"),
    [
        (564, 0, True), (565, 1, True), (566, 4, True),
        (565, 0, False), (566, 3, False),  # different parities
        (4, 6, False),                     # more moment than electrons
        (565.5, 0, True),                  # fractional: deliberate, not checked
        (None, 1, True), (566, None, True),
    ],
)
def test_check_spin_constraint(nelect, nupdown, ok):
    if ok:
        from_doped.check_spin_constraint(nelect, nupdown)
    else:
        with pytest.raises(ValueError, match="parities|exceeds"):
            from_doped.check_spin_constraint(nelect, nupdown)


def test_an_inherited_nupdown_of_the_wrong_parity_is_refused(entry, tmp_path, potcar):
    """NUPDOWN carried from a calculation with another electron count
    leaves half an electron in each spin channel. VASP runs it."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -1  # 565 electrons with this POTCAR
    _with_source_incar(entry, ISPIN=2, NUPDOWN=0)
    with pytest.raises(ValueError, match="different parities"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr", calc_type="efg",
            potcar_path=potcar, output_dir=tmp_path / "refused",
        )
    # Setting it explicitly for this count is the way out.
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr", calc_type="efg",
        potcar_path=potcar, incar_settings={"NUPDOWN": 1}, output_dir=tmp_path / "efg",
    )


def test_a_parity_nupdown_on_a_magnetic_source_warns(entry):
    """doped writes NUPDOWN = 0 or 1 from the electron-count parity. On a
    ferromagnet that pins the total moment near zero and can quench the
    local moments -- inherited silently, it would be reproduced in every
    spectrum. A warning, not a refusal: a low-spin state can be meant."""
    n = len(entry.defect_supercell)
    magmom = [4.0] * 24 + [0.0] * (n - 24)
    _with_source_incar(entry, ISPIN=2, MAGMOM=magmom, NUPDOWN=0)
    with pytest.warns(UserWarning, match="NUPDOWN=0"):
        settings, _ = from_doped.inherited_incar_settings(entry, entry.defect_supercell)
    assert settings["NUPDOWN"] == 0  # still inherited: warned, not changed

    # A NUPDOWN that matches the MAGMOM total stays quiet.
    _with_source_incar(entry, ISPIN=2, MAGMOM=magmom, NUPDOWN=96)
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        from_doped.inherited_incar_settings(entry, entry.defect_supercell)
    assert not [w for w in caught if "NUPDOWN" in str(w.message)]


# ---------------------------------------------------------------------------
# load_defect_entries / summarise_entries
# ---------------------------------------------------------------------------


def test_load_accepts_the_several_shapes_doped_writes(entry, tmp_path):
    """A user should not have to know whether their JSON holds a
    DefectThermodynamics, a generator, a dict or one entry."""
    from monty.serialization import dumpfn

    as_dict = tmp_path / "dict.json"
    dumpfn({"v_Cd_0": entry}, str(as_dict))
    assert list(from_doped.load_defect_entries(as_dict)) == ["v_Cd_0"]

    as_list = tmp_path / "list.json"
    dumpfn([entry], str(as_list))
    assert list(from_doped.load_defect_entries(as_list)) == ["v_Cd_0"]

    single = tmp_path / "one.json"
    dumpfn(entry, str(single))
    assert list(from_doped.load_defect_entries(single)) == ["v_Cd_0"]


def test_load_refuses_a_json_that_is_not_defect_entries(tmp_path):
    from monty.serialization import dumpfn

    path = tmp_path / "nope.json"
    dumpfn({"a": 1}, str(path))
    with pytest.raises(ValueError, match="not DefectEntry objects"):
        from_doped.load_defect_entries(path)


def test_summary_does_not_call_a_generated_entry_parsed(entry):
    """The obvious test is wrong, which is why this exists: a generated
    entry's ``sc_entry_energy`` is ``0.0``, not ``None``, so "has an
    energy" marks everything as parsed. ``bulk_entry``/
    ``calculation_metadata`` are the fields that actually distinguish
    them (checked against doped 3.2.1)."""
    assert entry.sc_entry_energy is not None  # the trap
    assert entry.bulk_entry is None
    assert not entry.calculation_metadata

    (row,) = from_doped.summarise_entries({"v_Cd_0": entry})
    assert row["has_calculation"] is False
    assert row["energy_eV"] is None
    assert row["charge_state"] == 0


# ---------------------------------------------------------------------------
# INCAR propagation, and the setup-time magnetism guard
# ---------------------------------------------------------------------------
#
# The failure this closes, observed on NFPP (Na4Fe3(PO4)2(P2O7) with 24
# high-spin Fe(II)): `spec nmr setup` wrote an INCAR with NO ISPIN at
# all, because inputs._BASE sets none. VASP defaults to ISPIN=1, the run
# finishes without error, and the shieldings describe a non-magnetic
# electronic structure that does not exist. Silent, not loud.
#
# The source calculation's INCAR had ISPIN=2 and MAGMOM=32*0 24*4 32*0
# 120*0. The information existed and was thrown away in transit.


def _with_source_incar(entry, **incar):
    entry.calculation_metadata = {"run_metadata": {"defect_incar": dict(incar)}}
    return entry


MAGNETIC_INCAR = {
    "ISPIN": 2,
    "MAGMOM": [0.0] * 32 + [4.0] * 24 + [0.0] * 7,  # NFPP's own, truncated
    "LDAU": True,
    "LDAUU": [0, 4, 0, 0],
    "LDAUL": [-1, 2, -1, -1],
    "LMAXMIX": 4,
    "ENCUT": 520.0,
    # ...and tags that must NOT travel:
    "IBRION": 2,
    "NSW": 200,
    "EDIFF": 1e-05,
    "NCORE": 16,
    "ISMEAR": -5,
    "LWAVE": True,
}


def test_base_incar_really_sets_none_of_the_propagated_tags():
    """The premise, asserted rather than trusted: if a future change gave
    inputs._BASE an ISPIN, this whole mechanism would be papering over
    something already fixed, and this test says so."""
    from doped_spectra.inputs import nmr_shielding_incar

    incar = nmr_shielding_incar()
    for tag in ("ISPIN", "MAGMOM", "LDAU", "ENCUT"):
        assert tag not in incar, tag


def test_magnetism_is_read_from_the_source_incar_not_the_composition(entry):
    """The explicit instruction: no hardcoded element list. The same
    structure is magnetic or not according to what the calculation was
    told to do, and nothing else."""
    assert from_doped.magnetic_state({})[0] == "unknown"
    assert from_doped.magnetic_state({"ISPIN": 1})[0] == "non_magnetic"
    assert from_doped.magnetic_state({"ISPIN": 2, "MAGMOM": [0.0, 0.0]})[0] == "non_magnetic"
    assert from_doped.magnetic_state({"ISPIN": 2, "MAGMOM": [0.0, 4.0]})[0] == "magnetic"
    # ISPIN=2 with no MAGMOM is genuinely undetermined, not "magnetic".
    assert from_doped.magnetic_state({"ISPIN": 2})[0] == "unknown"


def test_nmr_shielding_is_refused_on_a_magnetic_entry(entry, tmp_path):
    """LCHIMAG computes the orbital term only; on a magnet the shift is
    dominated by Fermi contact, which it does not contain. Raises, for
    the same reason the charged-cell guard raises: the run completes and
    the numbers look normal."""
    from doped_spectra.nmr import generate_nmr_calculation

    _with_source_incar(entry, **{"ISPIN": 2, "MAGMOM": [4.0] * len(entry.defect_supercell)})
    context = from_doped.defect_context(entry)
    assert context.magnetism[0] == "magnetic"

    with pytest.raises(ValueError, match="LCHIMAG is the wrong quantity"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr", output_dir=tmp_path
        )


def test_efg_and_hyperfine_are_not_refused_on_a_magnetic_entry(entry, tmp_path):
    """The EFG is a ground-state charge-density property and is fine on a
    magnet; hyperfine *requires* one. Guarding all three calc types would
    be as wrong as guarding none."""
    from doped_spectra.nmr import generate_nmr_calculation

    _with_source_incar(entry, **{"ISPIN": 2, "MAGMOM": [4.0] * len(entry.defect_supercell)})

    # EFG goes all the way through.
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr",
        calc_type="efg", output_dir=tmp_path / "efg",
    )

    # Hyperfine stops for a *different* and entirely correct reason --
    # it needs gyromagnetic ratios, and VASP's default of 1.0 per
    # species would make every coupling meaningless. Asserted on the
    # message, because "it raised" would pass even if the magnetism
    # guard had wrongly fired here.
    with pytest.raises(ValueError, match="requires ngyromag"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr",
            calc_type="hyperfine", output_dir=tmp_path / "hyperfine",
        )


def test_unknown_magnetism_warns_and_names_what_it_cannot_know(entry, tmp_path):
    """No source INCAR: warn, do not guess. The message may point at
    d/f-block elements present, but must say that is not a
    determination -- low-spin Fe(II) is diamagnetic."""
    from doped_spectra.nmr import generate_nmr_calculation

    assert not entry.calculation_metadata  # generated, never parsed
    with pytest.warns(UserWarning, match="could not be checked"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr", output_dir=tmp_path
        )


def test_propagated_tags_are_carried_and_the_rest_are_not(entry):
    _with_source_incar(entry, **MAGNETIC_INCAR)
    settings, provenance = from_doped.inherited_incar_settings(
        entry, entry.defect_supercell
    )

    assert settings["ISPIN"] == 2
    assert settings["ENCUT"] == 520.0
    assert settings["LDAU"] is True
    assert settings["LDAUU"] == [0, 4, 0, 0]
    assert settings["LMAXMIX"] == 4

    # Relaxation control, numerics and parallelisation stay behind...
    for tag in ("IBRION", "NSW", "EDIFF", "NCORE", "ISMEAR", "LWAVE"):
        assert tag not in settings, tag
    # ...and each is recorded with a reason rather than silently dropped.
    skipped = " ".join(provenance["skipped"]) + " ".join(provenance["skipped"].values())
    for tag in ("IBRION", "NCORE", "EDIFF"):
        assert tag in skipped, tag


def test_magmom_of_the_wrong_length_is_dropped_not_reshaped(entry):
    """A moment list written for a different cell is a different magnetic
    state, not a coarser input. ISPIN survives -- losing that too would
    reintroduce the silent non-spin-polarised run this exists to stop."""
    _with_source_incar(entry, ISPIN=2, MAGMOM=[4.0] * 999)
    with pytest.warns(UserWarning, match="Not carrying MAGMOM"):
        settings, provenance = from_doped.inherited_incar_settings(
            entry, entry.defect_supercell
        )
    assert "MAGMOM" not in settings
    assert settings["ISPIN"] == 2
    assert "MAGMOM" in provenance["skipped"]


def test_the_source_functional_travels_so_an_r2scan_entry_never_gets_pbe(entry, tmp_path):
    """Neither GGA nor METAGGA used to travel. An r2SCAN (or PBEsol) source
    then got an INCAR with no functional tag, which VASP reads as the
    POTCAR's own PBE: the run finishes, and describes another functional
    than the structure was relaxed at."""
    import warnings

    from pymatgen.io.vasp import Incar

    from doped_spectra.nmr import generate_nmr_calculation

    _with_source_incar(entry, ISPIN=1, METAGGA="R2scan")
    # Carried, and said: no route here has been run at a meta-GGA.
    with pytest.warns(UserWarning, match="meta-GGA"):
        settings, provenance = from_doped.inherited_incar_settings(
            entry, entry.defect_supercell
        )
    assert settings["METAGGA"] == "R2scan"
    assert "untested" in provenance["inherited"]["METAGGA"]

    # ...all the way into the file VASP reads.
    with pytest.warns(UserWarning, match="meta-GGA"):
        from_doped.for_calculation(
            entry, generate_nmr_calculation, technique="nmr",
            calc_type="efg", output_dir=tmp_path,
        )
    (written,) = tmp_path.rglob("INCAR")
    assert str(Incar.from_file(written)["METAGGA"]).upper() == "R2SCAN"

    # A GGA other than the POTCAR's travels too, and needs no warning.
    _with_source_incar(entry, ISPIN=1, GGA="PS")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        settings, provenance = from_doped.inherited_incar_settings(
            entry, entry.defect_supercell
        )
    assert settings["GGA"] == "PS"
    assert "GGA" in provenance["inherited"]


def test_hybrid_tags_warn_rather_than_being_inherited_or_ignored(entry):
    """Propagating them would be physically right and practically wrong:
    LCHIMAG's GIPAW response is semilocal and LEPSILON refuses hybrids
    outright. So neither carried nor silently dropped."""
    _with_source_incar(entry, ISPIN=1, LHFCALC=True, HFSCREEN=0.2, AEXX=0.25)
    with pytest.warns(UserWarning, match="hybrid functional"):
        settings, provenance = from_doped.inherited_incar_settings(
            entry, entry.defect_supercell
        )
    assert "LHFCALC" not in settings
    assert "hybrid" in provenance["skipped"]


def test_inherited_settings_sit_below_an_explicit_override(entry, tmp_path):
    """Priority: package defaults < source calculation < caller."""
    from doped_spectra.nmr import generate_nmr_calculation

    _with_source_incar(entry, ISPIN=1, ENCUT=520.0)
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr",
        output_dir=tmp_path, incar_settings={"ENCUT": 700.0},
    )
    from pymatgen.io.vasp.inputs import Incar

    incar = Incar.from_file(tmp_path / "INCAR")
    assert incar["ENCUT"] == 700.0  # the caller's
    assert incar["ISPIN"] == 1  # the source calculation's


def test_ldauprint_is_set_to_zero_unless_given(entry):
    _with_source_incar(entry, LDAU=True, LDAUPRINT=2)
    context = from_doped.defect_context(entry)
    assert "LDAUPRINT" not in context.inherited_incar

    settings, record = from_doped.defect_incar_settings(context, context.inherited_incar)
    assert settings["LDAUPRINT"] == 0
    assert record["LDAUPRINT"]["replaced"] == 2

    settings, record = from_doped.defect_incar_settings(
        context, {**context.inherited_incar, "LDAUPRINT": 2}, {"LDAUPRINT"}
    )
    assert settings["LDAUPRINT"] == 2
    assert record["LDAUPRINT"]["set_explicitly"]

    # No +U and no LDAUPRINT: nothing to write (VASP's default is 0).
    settings, record = from_doped.defect_incar_settings(context, {"ISPIN": 2})
    assert "LDAUPRINT" not in settings and not record


def test_for_calculation_writes_ldauprint_zero(entry, tmp_path):
    from pymatgen.io.vasp.inputs import Incar

    from doped_spectra.xps import generate_xps_calculation

    _with_source_incar(entry, LDAU=True, LDAUPRINT=2)
    from_doped.for_calculation(entry, generate_xps_calculation, output_dir=tmp_path / "a")
    assert Incar.from_file(tmp_path / "a" / "INCAR")["LDAUPRINT"] == 0

    from_doped.for_calculation(
        entry, generate_xps_calculation, output_dir=tmp_path / "b",
        incar_settings={"LDAUPRINT": 1},
    )
    assert Incar.from_file(tmp_path / "b" / "INCAR")["LDAUPRINT"] == 1


def test_for_calculation_feff_takes_no_incar_and_drops_the_net_charge(entry, tmp_path):
    """FEFF refuses incar_settings, so the source INCAR is not passed; and
    the charged supercell is written as a neutral cluster."""
    from doped_spectra.xas import generate_xas_calculation

    _with_source_incar(entry, ISPIN=2, LDAU=True, LDAUPRINT=2)
    entry.charge_state = -2
    charged = entry.defect_supercell.copy()
    charged.set_charge(-2)
    entry.defect_supercell = charged
    with pytest.warns(UserWarning, match="net charge of -2"):
        info = from_doped.for_calculation(
            entry, generate_xas_calculation, technique="xas",
            potcar_path=None, absorber_species="Te", backend="feff",
            max_radius=3.0, cluster_radius=4.0, output_dir=tmp_path / "feff",
        )
    assert info["entries"]


def test_for_calculation_tells_feff_what_the_source_did_about_spin(entry, tmp_path):
    """FEFF takes no INCAR, so the source's ISPIN and MAGMOM cannot be
    inherited; they arrive as the fact that FEFF is being run without the
    spin the source had, which is warned about and recorded."""
    import yaml

    from doped_spectra.xas import generate_xas_calculation

    _with_source_incar(entry, **MAGNETIC_INCAR)
    with pytest.warns(UserWarning, match="without spin"):
        from_doped.for_calculation(
            entry, generate_xas_calculation, technique="xas",
            potcar_path=None, absorber_species="Te", backend="feff",
            max_radius=3.0, cluster_radius=4.0, output_dir=tmp_path / "feff",
        )
    provenance = yaml.safe_load((tmp_path / "feff" / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["spin_treatment"] == "none"
    assert provenance["source_magnetism"] == "magnetic"
    assert provenance["source_magnetism_why"] == from_doped.magnetic_state(MAGNETIC_INCAR)[1]


def test_a_generated_entry_inherits_nothing_and_says_so(entry):
    """The common case, and it must not pretend: an entry that was never
    parsed from output carries no INCAR, so every setting is a default
    and the provenance record says that explicitly."""
    settings, provenance = from_doped.inherited_incar_settings(
        entry, entry.defect_supercell
    )
    assert settings == {}
    assert provenance["source"] is None
    assert "*" in provenance["skipped"]


# ---------------------------------------------------------------------------
# What else the source calculation decided: its k-mesh and its POTCARs
# (found on the group's Li2NiO3, 2026-11-03: a 2x2x2 source written as
# Gamma-only, and a Ni POTCAR of another date accepted, both silently)
# ---------------------------------------------------------------------------


def _with_run_metadata(entry, **run_metadata):
    entry.calculation_metadata = {"run_metadata": dict(run_metadata)}


def test_source_kpoints_reads_an_unshifted_automatic_mesh_only(entry):
    from pymatgen.io.vasp.inputs import Kpoints

    _with_run_metadata(entry, defect_kpoints=Kpoints.gamma_automatic((2, 2, 2)).as_dict())
    assert from_doped.source_kpoints(entry) == {"style": "Gamma", "mesh": (2, 2, 2)}
    _with_run_metadata(entry, defect_kpoints=Kpoints.monkhorst_automatic((3, 3, 2)))  # the object, as loadfn gives
    assert from_doped.source_kpoints(entry) == {"style": "Monkhorst", "mesh": (3, 3, 2)}
    _with_run_metadata(entry, defect_kpoints=Kpoints.gamma_automatic((2, 2, 2), shift=(0.5, 0.5, 0.5)).as_dict())
    assert from_doped.source_kpoints(entry) is None  # a shifted mesh is not three integers
    explicit = Kpoints(comment="list", num_kpts=2, style=Kpoints.supported_modes.Reciprocal,
                       kpts=[[0, 0, 0], [0.5, 0, 0]], kpts_weights=[1, 1])
    _with_run_metadata(entry, defect_kpoints=explicit.as_dict())
    assert from_doped.source_kpoints(entry) is None
    _with_run_metadata(entry)
    assert from_doped.source_kpoints(entry) is None


def test_for_calculation_takes_the_source_mesh_unless_one_is_given(entry, tmp_path):
    from pymatgen.io.vasp.inputs import Kpoints

    from doped_spectra.xps import generate_xps_calculation

    _with_run_metadata(entry, defect_incar={"ISPIN": 1}, defect_kpoints=Kpoints.gamma_automatic((2, 2, 2)).as_dict())
    from_doped.for_calculation(entry, generate_xps_calculation, technique="xps", output_dir=tmp_path / "a")
    assert Kpoints.from_file(tmp_path / "a" / "KPOINTS").kpts == [(2, 2, 2)]
    from_doped.for_calculation(entry, generate_xps_calculation, technique="xps", output_dir=tmp_path / "b",
                               kpoints=Kpoints.gamma_automatic((1, 1, 1)))
    assert Kpoints.from_file(tmp_path / "b" / "KPOINTS").kpts == [(1, 1, 1)]


def test_a_potcar_of_another_variant_than_the_source_is_refused(entry, tmp_path, potcar):
    _with_run_metadata(entry, defect_incar={"ISPIN": 1}, defect_potcar_symbols=[
        {"titel": "PAW_PBE Cd 06Sep2000", "hash": "x"}, {"titel": "PAW_PBE Te 08Apr2002", "hash": "y"}])
    context = from_doped.defect_context(entry)
    assert context.check_potcar(potcar)["status"] == "same as the source calculation's"

    other = tmp_path / "POTCAR_other"
    other.write_text(_FAKE_CDTE_POTCAR.replace("Cd 06Sep2000", "Cd 02Aug2007"))  # same ZVAL
    with pytest.raises(ValueError, match="Cd: PAW_PBE Cd 02Aug2007 given, PAW_PBE Cd 06Sep2000 in the source"):
        context.check_potcar(other)
    with pytest.warns(UserWarning, match="not the one its source calculation ran with"):
        record = context.check_potcar(other, allow_mismatch=True)
    assert record["status"].startswith("differs") and set(record["differ"]) == {"Cd"}

    from doped_spectra.xps import generate_xps_calculation

    with pytest.raises(ValueError, match="not the one its source calculation ran with"):
        from_doped.for_calculation(entry, generate_xps_calculation, technique="xps", potcar_path=other,
                                   output_dir=tmp_path / "xps")
    _with_source_incar(entry, ISPIN=1)  # no POTCAR record: nothing to check against
    assert from_doped.defect_context(entry).check_potcar(other)["status"].startswith("not checked")


def test_potcar_titels_reads_titel_lines_or_each_datasets_first_line(tmp_path, potcar):
    assert from_doped.potcar_titels(potcar) == ("PAW_PBE Cd 06Sep2000", "PAW_PBE Te 08Apr2002")
    real = tmp_path / "POTCAR_real"
    real.write_text("  PAW_PBE Ni_pv 02Aug2007\n 10.0\n   TITEL  = PAW_PBE Ni_pv 02Aug2007\n End of Dataset\n")
    assert from_doped.potcar_titels(real) == ("PAW_PBE Ni_pv 02Aug2007",)


def test_an_odd_electron_count_without_spin_polarisation_is_refused():
    with pytest.raises(ValueError, match="half-filled band"):
        from_doped.check_spin_constraint(677, 1, ispin=1)
    from_doped.check_spin_constraint(676, None, ispin=1)  # even: fine
    from_doped.check_spin_constraint(677, 1, ispin=2)  # spin-polarised, right parity: fine


def test_an_inherited_nupdown_is_dropped_at_ispin_1_and_a_typed_one_kept():
    settings = {"ISPIN": 1, "NUPDOWN": 1, "NELECT": 676}
    assert "ISPIN=1" in from_doped.drop_nupdown_without_spin(settings)
    assert "NUPDOWN" not in settings
    typed = {"ISPIN": 1, "NUPDOWN": 0}
    assert from_doped.drop_nupdown_without_spin(typed, {"NUPDOWN": 0}) is None and typed["NUPDOWN"] == 0
    polarised = {"ISPIN": 2, "NUPDOWN": 1}
    assert from_doped.drop_nupdown_without_spin(polarised) is None and polarised["NUPDOWN"] == 1


def test_a_fixed_moment_or_an_odd_count_is_read_as_magnetic():
    assert from_doped.magnetic_state({"ISPIN": 2, "NUPDOWN": 1})[0] == "magnetic"
    assert from_doped.magnetic_state({"ISPIN": 2, "NELECT": 677})[0] == "magnetic"
    # NUPDOWN = 0 decides nothing: an antiferromagnet has it too.
    assert from_doped.magnetic_state({"ISPIN": 2, "NUPDOWN": 0, "NELECT": 676})[0] == "unknown"
