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
