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
    from_doped.defect_context(entry).structure.to(filename=str(contcar))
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


def test_ir_is_refused_on_a_charged_supercell(entry, tmp_path):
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
    # ...and it is an override, not a wall.
    from_doped.for_calculation(
        entry, generate_ir_calculation, technique="ir",
        allow_charged=True, output_dir=tmp_path / "forced",
    )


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


def test_the_guard_only_covers_techniques_that_actually_break(entry, tmp_path):
    """NMR on a charged cell is fine -- the shielding is a property of
    the converged density. Guarding everything would be as wrong as
    guarding nothing."""
    from doped_spectra.nmr import generate_nmr_calculation

    entry.charge_state = -2
    assert "nmr" not in from_doped.CHARGED_CELL_UNSUPPORTED
    from_doped.for_calculation(
        entry, generate_nmr_calculation, technique="nmr", output_dir=tmp_path
    )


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
# high-spin Fe(III)): `spec nmr setup` wrote an INCAR with NO ISPIN at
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
