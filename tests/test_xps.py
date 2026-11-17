"""Round-trip tests of the XPS setup/parse layer (generate_xps_calculation /
parse_xps_calculation / xps_manifest.yaml), mirroring tests/test_nmr.py's
synthetic-OUTCAR strategy and tests/test_xas.py's POTCAR-splitting checks.

Builds a minimal but format-correct fake POTCAR (same helper as
tests/test_xas.py) and a fake "the core state eigenenergies are" OUTCAR
block, verified against pymatgen.io.vasp.outputs.Outcar.
read_core_state_eigen's own parsing logic while writing this file, not
guessed.

The ICORELEVEL=1 (initial-state) half of that block format is separately
pinned against a real VASP 6.6.0 CdTe bulk (64 atoms) OUTCAR under
``tests/data/CdTe_bulk_ICORELEVEL1_OUTCAR`` -- see
``test_pin_against_real_outcar_initial_state`` below and
``tests/data/README.md`` for provenance. ICORELEVEL=2 (final-state) is
still unpinned -- see ``test_pin_against_real_outcar_final_state``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import yaml

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

import doped_spectra.xps as xps_module  # noqa: E402
from doped_spectra.inputs import xps_initial_state_incar  # noqa: E402
from doped_spectra.xps import (  # noqa: E402
    XPSResult,
    XPSSiteResult,
    core_level_shifts,
    generate_xps_calculation,
    parse_xps_calculation,
    shifts_vs_distance,
    xps_stick_spectrum,
)

_REAL_ICORELEVEL1_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_ICORELEVEL1_OUTCAR"

# Real VASP 6.6.0 CdTe bulk 3d binding energies, pinned directly against
# _REAL_ICORELEVEL1_OUTCAR by test_pin_against_real_outcar_initial_state
# below -- reused here (not re-derived) as the ground truth for the
# core_level_shifts/shifts_vs_distance species-referencing regression
# tests, since they need real numbers where Cd and Te sit ~164 eV apart
# for reasons that have nothing to do with any defect.
_REAL_CD_3D_BE = 387.5652
_REAL_TE_3D_BE = 551.7828


def _cdte_supercell():
    """32 Cd (indices 0-31) + 32 Te (indices 32-63), same cell as
    test_pin_against_real_outcar_initial_state."""
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    return structure

# ---------------------------------------------------------------------------
# Synthetic POTCAR / OUTCAR builders
# ---------------------------------------------------------------------------

_MINIMAL_OUTCAR_HEADER = """ vasp.6.4.0 complex

 executed on             LinuxIFC date 2024.01.01  00:00:00

 number of bands    NBANDS=     64

 total plane-waves  NPLWV =     100000

 IBRION =     -1
"""


def _fake_potcar_block(element: str, zval: float) -> str:
    return (
        f" PAW_PBE {element} 06Sep2000\n"
        f"   {zval:.10f}\n"
        " parameters from PSCTR are:\n"
        f"   VRHFIN ={element}: fake\n"
        f"   POMASS =  100.000; ZVAL   =   {zval:.3f}    mass and valenz\n"
        " End of Dataset\n"
    )


def _fake_potcar(zvals: dict[str, float]) -> str:
    return "".join(_fake_potcar_block(el, z) for el, z in zvals.items())


def _fake_core_state_outcar(
    natoms: int,
    eigenvalues: list[dict[str, float]],
    electrons: float | None = None,
    magnetisation: float | Sequence[float] | None = None,
    nelect: float | None = None,
) -> str:
    """``eigenvalues``: one dict per atom, ``{AO_label: eigenvalue}``.

    ``electrons`` writes VASP's own ``number of electron ... magnetization
    ...`` density summary -- what the calculation actually converged to.
    Left out by default, which is what an OUTCAR truncated before any
    charge density was written looks like. ``magnetisation=None`` with an
    ``electrons`` value writes the field empty, exactly as ISPIN=1 does; a
    sequence writes several components, as a non-collinear run does.

    ``nelect`` writes the header's ``NELECT = ... total number of
    electrons`` -- what the run was *asked* for, and the reference
    parse_xps_calculation checks each density against on its own. Also
    left out by default: without it there is nothing to check against, so
    every test written before this existed keeps its old behaviour.
    """
    header = (
        _MINIMAL_OUTCAR_HEADER
        + (f"   NELECT = {nelect:12.4f}    total number of electrons\n"
           if nelect is not None else "")
        + f"\n   number of dos      NEDOS =    301   number of ions     NIONS ="
        f"      {natoms}\n"
    )
    lines = []
    if electrons is not None:
        components = ([] if magnetisation is None
                      else [magnetisation] if isinstance(magnetisation, (int, float))
                      else list(magnetisation))
        mag = "".join(f"{component:14.7f}" for component in components)
        lines.append(f" number of electron {electrons:15.7f} magnetization{mag}")
    lines.append(" the core state eigenenergies are")
    for i, levels in enumerate(eigenvalues, start=1):
        parts = " ".join(f"{ao}   {val:.4f}" for ao, val in levels.items())
        lines.append(f"      {i}- {parts}")
    lines.append(" E-fermi :   0.1302     XC(G=0):  -7.9677    alpha+bet : -5.0607")
    lines.append(" General timing and accounting informations for this job:")
    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cdte():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


@pytest.fixture
def fake_potcar_path(tmp_path):
    path = tmp_path / "POTCAR"
    path.write_text(_fake_potcar({"Cd": 12.0, "Te": 6.0}))
    return path


# ---------------------------------------------------------------------------
# Setup layer: initial_state
# ---------------------------------------------------------------------------


def _two_site_result() -> XPSResult:
    """A minimal XPSResult; two of them are two *different* calculations as
    far as core_level_shifts is concerned, which is what the cross-
    supercell warning keys off."""
    return XPSResult(
        method="initial_state",
        sites=[
            XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=_REAL_CD_3D_BE, multiplicity=1),
            XPSSiteResult(index=1, species="Cd", level="3d", binding_energy_eV=_REAL_CD_3D_BE + 0.4, multiplicity=1),
        ],
        structure=Structure.from_spacegroup(
            "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
        ),
    )


def test_the_reference_mean_is_over_atoms_not_reported_sites():
    """A bulk set up on its inequivalent sites reports 4 O at 500 eV and 8
    at 501 eV as two sites. Their reference is the atoms' mean, 500 + 2/3,
    as the same bulk set up on every atom gives it, not the two sites'
    500.5."""
    def by_site():
        return XPSResult(method="initial_state", sites=[
            XPSSiteResult(index=0, species="O", level="1s", binding_energy_eV=500.0, multiplicity=4),
            XPSSiteResult(index=4, species="O", level="1s", binding_energy_eV=501.0, multiplicity=8),
        ])

    by_atom = XPSResult(method="initial_state", sites=[
        XPSSiteResult(index=i, species="O", level="1s", binding_energy_eV=500.0 if i < 4 else 501.0, multiplicity=1)
        for i in range(12)
    ])
    for reference in (by_site(), by_atom):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a separate result, unaligned: not the point here
            shifts = core_level_shifts(by_site(), reference, "1s")
        assert shifts[0] == pytest.approx(-2 / 3) and shifts[4] == pytest.approx(1 / 3)


def test_core_level_shifts_warns_when_referencing_another_supercell_unaligned():
    """The gap this closes predates any charged-cell work: `spec xps parse
    --reference <bulk dir>` has always compared two separate supercells
    with alignment_shift=0 and said nothing. Two supercells do not share an
    energy zero, so the offset rides on every shift."""
    result = _two_site_result()
    reference = _two_site_result()  # a *different* object: the bulk run

    with pytest.warns(UserWarning, match="do not share an energy zero"):
        core_level_shifts(result, reference, "3d")


def test_core_level_shifts_is_quiet_when_self_referencing():
    """Sites within one calculation already share an energy zero, so the
    warning must not fire on the internal-referencing path -- which is the
    recommended mode for defect work."""
    result = _two_site_result()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        core_level_shifts(
            result, result, "3d",
            reference_radius=1.0, defect_frac_coords=(0.0, 0.0, 0.0),
        )
    assert not [w for w in caught if "energy zero" in str(w.message)]


def test_core_level_shifts_is_quiet_once_an_alignment_is_given():
    result = _two_site_result()
    reference = _two_site_result()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        core_level_shifts(result, reference, "3d", alignment_shift=-0.21)
    assert not [w for w in caught if "energy zero" in str(w.message)]


def test_generate_xps_initial_state_layout(cdte, tmp_path):
    info = generate_xps_calculation(cdte, tmp_path / "xps", method="initial_state")

    for name in ("POSCAR", "INCAR", "KPOINTS"):
        assert (tmp_path / "xps" / name).exists()
    incar_text = (tmp_path / "xps" / "INCAR").read_text()
    assert "ICORELEVEL = 1" in incar_text
    assert "CLNT" not in incar_text  # ICORELEVEL=1 needs none of the CLNT/CLN/CLL/CLZ tags

    # CdTe pristine: one inequivalent Cd site + one inequivalent Te site.
    assert {e["species"] for e in info["entries"]} == {"Cd", "Te"}
    assert all(e["dir"] == "." for e in info["entries"])
    assert all(e["multiplicity"] == 4 for e in info["entries"])

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["method"] == "initial_state"
    assert isinstance(manifest["provenance"]["poscar_sha256"], str)
    # Default kpoints is Gamma-only 1x1x1 -> vasp_gam (see vasp_binary.py).
    assert manifest["provenance"]["vasp_binary"] == "vasp_gam"


def test_generate_xps_initial_state_species_filter(cdte, tmp_path):
    info = generate_xps_calculation(
        cdte, tmp_path / "xps", method="initial_state", species=["Cd"]
    )
    assert {e["species"] for e in info["entries"]} == {"Cd"}


def test_generate_xps_calculation_invalid_method(cdte, tmp_path):
    with pytest.raises(ValueError, match="method"):
        generate_xps_calculation(cdte, tmp_path / "xps", method="something_else")


def test_xps_initial_state_incar():
    incar = xps_initial_state_incar()
    assert incar["ICORELEVEL"] == 1
    assert "CLNT" not in incar
    assert "CLN" not in incar


# ---------------------------------------------------------------------------
# Setup layer: final_state -- code reuse (item 6: must fail if duplicated)
# ---------------------------------------------------------------------------


def test_generate_xps_final_state_requires_args(cdte, tmp_path):
    with pytest.raises(ValueError, match="absorber_species"):
        generate_xps_calculation(cdte, tmp_path / "xps", method="final_state")


def test_generate_xps_final_state_unknown_level(cdte, fake_potcar_path, tmp_path):
    with pytest.raises(ValueError, match="level"):
        generate_xps_calculation(
            cdte, tmp_path / "xps", method="final_state",
            absorber_species="Te", level="5g", potcar_path=fake_potcar_path,
        )


def test_generate_xps_final_state_actually_calls_xas_generate_xas_calculation(
    cdte, fake_potcar_path, tmp_path, monkeypatch
):
    """The critical reuse check (item 6): generate_xps_calculation's
    final_state path must call xas.generate_xas_calculation itself, not a
    reimplementation of the same site-enumeration/POSCAR-POTCAR-splitting
    logic. Verified two ways: (a) the real xas function is actually
    invoked (proven by wrapping it and recording the call -- fails if
    xps.py stops importing/calling it), and (b) xps.py's own module
    namespace has no site-splitting helpers of its own (fails if someone
    "reuses" by copy-pasting xas.py's private helpers into xps.py instead
    of importing them).
    """
    calls = []
    real = xps_module.generate_xas_calculation

    def _wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(xps_module, "generate_xas_calculation", _wrapped)

    generate_xps_calculation(
        cdte, tmp_path / "xps", method="final_state",
        absorber_species="Te", level="3d", potcar_path=fake_potcar_path,
    )

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is cdte  # the actual structure was forwarded, not a copy/reimplementation
    assert kwargs["edge"] == "M45"  # 3d -> M45 translation actually happened
    assert kwargs["method"] == "xch"  # default core_hole_method forwarded as xas's `method`

    # No private absorber-splitting helpers reimplemented in xps.py itself.
    for helper in ("_species_blocks", "_split_potcar_blocks", "write_absorber_poscar", "write_absorber_potcar"):
        assert not hasattr(xps_module, helper) or getattr(xps_module, helper) is getattr(
            __import__("doped_spectra.xas", fromlist=["x"]), helper, object()
        ), f"xps.py appears to define its own {helper} instead of reusing xas.py's"


def test_generate_xps_final_state_warns_that_it_runs_at_ispin1(cdte, fake_potcar_path, tmp_path):
    """ICORELEVEL=2 runs are what a delta-SCF binding energy is taken
    from, a total-energy difference: ISPIN=1 is flagged, with the switch
    that avoids it (docs/pitfalls.md, "Known issues")."""
    with pytest.warns(UserWarning, match="--force-ispin2") as record:
        generate_xps_calculation(
            cdte, tmp_path / "xps", method="final_state",
            absorber_species="Te", level="3d", potcar_path=fake_potcar_path,
        )
    message = next(str(w.message) for w in record if "--force-ispin2" in str(w.message))
    assert "delta-SCF" in message


def test_generate_xps_initial_state_does_not_warn_about_ispin(cdte, tmp_path):
    """Core eigenvalues, not total energies: nothing for the ISPIN=1
    defect to corrupt, so no warning."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generate_xps_calculation(cdte, tmp_path / "xps", method="initial_state")
    assert not [w for w in caught if "--force-ispin2" in str(w.message)]


def test_generate_xps_final_state_under_force_ispin2(cdte, fake_potcar_path, tmp_path):
    """The split-absorber POSCAR reorders atoms but keeps their number, so
    one zero moment per atom is still the right MAGMOM -- and no warning."""
    import warnings

    from doped_spectra.inputs import force_ispin2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with force_ispin2(cdte):
            info = generate_xps_calculation(
                cdte, tmp_path / "xps", method="final_state",
                absorber_species="Te", level="3d", potcar_path=fake_potcar_path,
            )
    assert not [w for w in caught if "--force-ispin2" in str(w.message)]
    text = (tmp_path / "xps" / info["entries"][0]["dir"] / "INCAR").read_text()
    assert "ISPIN = 2" in text
    assert f"MAGMOM = {len(cdte)}*0.0" in text


def test_generate_xps_final_state_layout_and_incar(cdte, fake_potcar_path, tmp_path):
    info = generate_xps_calculation(
        cdte, tmp_path / "xps", method="final_state",
        absorber_species="Te", level="3d", potcar_path=fake_potcar_path, cl_z=1.0,
    )
    assert len(info["entries"]) == 1
    entry = info["entries"][0]
    assert entry["level"] == "3d"
    assert entry["species"] == "Te"

    d = tmp_path / "xps" / entry["dir"]
    for name in ("POSCAR", "POTCAR", "INCAR", "KPOINTS"):
        assert (d / name).exists()

    incar_text = (d / "INCAR").read_text()
    assert "ICORELEVEL = 2" in incar_text
    assert "CLN = 3" in incar_text  # n=3 for 3d
    assert "CLL = 2" in incar_text  # l=2 for 3d

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["method"] == "final_state"
    assert manifest["provenance"]["level"] == "3d"
    assert manifest["provenance"]["edge"] == "M45"
    # NOT the reused xas.py manifest: this directory is an XPS
    # calculation that borrows XAS's core-hole machinery, and a directory
    # carrying both answers to two technique readers at once, which
    # read_manifest has no way to arbitrate. generate_xas_calculation is
    # called with write_manifest=False; what it used to be read for
    # (vasp_binary) now comes back in its return value.
    assert not (tmp_path / "xps" / "xas_manifest.yaml").exists()
    # vasp_binary is computed by (and read back from) the reused
    # xas.generate_xas_calculation call, not re-derived here.
    assert manifest["provenance"]["vasp_binary"] == "vasp_gam"


def test_generate_xps_final_state_truncates_far_sites(fake_potcar_path, tmp_path):
    defective = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    defective.make_supercell([2, 2, 2])
    defective.remove_sites([0])

    info = generate_xps_calculation(
        defective, tmp_path / "xps", method="final_state",
        absorber_species="Te", level="3d", potcar_path=fake_potcar_path,
        defect_frac_coords=[0.0, 0.0, 0.0], max_radius=6.0,
    )
    dirs_written = {e["dir"] for e in info["entries"] if e["is_representative"]}
    assert len(dirs_written) < len(info["entries"])


# ---------------------------------------------------------------------------
# Parse layer
# ---------------------------------------------------------------------------


def test_round_trip_initial_state(cdte, tmp_path):
    info = generate_xps_calculation(cdte, tmp_path / "xps", method="initial_state")
    root = tmp_path / "xps"

    eigenvalues = []
    for i in range(len(cdte)):
        base = -571.9 if i < 4 else -700.1
        eigenvalues.append({"1s": base, "3d": base + 560.0})
    (root / "OUTCAR").write_text(_fake_core_state_outcar(len(cdte), eigenvalues))

    result = parse_xps_calculation(root, levels=["3d"], structure=cdte)
    assert result.method == "initial_state"
    assert len(result.sites) == 2  # one Cd site + one Te site (both inequivalent reps)

    cd = next(s for s in result.sites if s.species == "Cd")
    te = next(s for s in result.sites if s.species == "Te")
    assert cd.level == "3d"
    assert cd.binding_energy_eV == pytest.approx(-(-571.9 + 560.0))
    assert te.binding_energy_eV == pytest.approx(-(-700.1 + 560.0))
    assert cd.multiplicity == 4
    assert te.multiplicity == 4


def test_round_trip_initial_state_no_level_filter_gets_all_levels(cdte, tmp_path):
    info = generate_xps_calculation(cdte, tmp_path / "xps", method="initial_state")
    root = tmp_path / "xps"
    eigenvalues = [{"1s": -571.9, "3d": -11.9} for _ in range(len(cdte))]
    (root / "OUTCAR").write_text(_fake_core_state_outcar(len(cdte), eigenvalues))

    result = parse_xps_calculation(root, structure=cdte)
    levels_seen = {s.level for s in result.sites}
    assert levels_seen == {"1s", "3d"}


def test_round_trip_final_state(cdte, fake_potcar_path, tmp_path):
    info = generate_xps_calculation(
        cdte, tmp_path / "xps", method="final_state",
        absorber_species="Te", level="3d", potcar_path=fake_potcar_path,
    )
    entry = info["entries"][0]
    root = tmp_path / "xps"
    d = root / entry["dir"]

    # 8 atoms in the split-absorber structure's file order: 4 Cd, 3 Te
    # (regular), 1 Te (absorber, always last -- see xas.write_absorber_poscar).
    eigenvalues = [{"1s": -571.9, "3d": -11.9} for _ in range(4)]
    eigenvalues += [{"1s": -700.1, "3d": -140.1} for _ in range(3)]
    eigenvalues.append({"1s": -700.1, "3d": -145.1})  # absorber, final-state relaxed
    (d / "OUTCAR").write_text(_fake_core_state_outcar(8, eigenvalues))

    result = parse_xps_calculation(root)
    assert result.method == "final_state"
    assert len(result.sites) == 1
    site = result.sites[0]
    assert site.species == "Te"
    assert site.level == "3d"
    assert site.binding_energy_eV == pytest.approx(145.1)  # the absorber's (last atom's) value


def test_parse_xps_calculation_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_xps_calculation(tmp_path / "does_not_exist")


def test_parse_xps_calculation_bad_schema_version_raises(tmp_path):
    root = tmp_path / "xps"
    root.mkdir()
    (root / "xps_manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 999, "provenance": {"method": "initial_state"}, "entries": []})
    )
    with pytest.raises(ValueError, match="schema_version"):
        parse_xps_calculation(root)


def test_parse_xps_calculation_warns_on_structure_mismatch(cdte, tmp_path):
    generate_xps_calculation(cdte, tmp_path / "xps", method="initial_state")
    root = tmp_path / "xps"
    eigenvalues = [{"3d": -571.9} for _ in range(len(cdte))]
    (root / "OUTCAR").write_text(_fake_core_state_outcar(len(cdte), eigenvalues))

    other_structure = Structure(Lattice.cubic(6.00), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    with pytest.warns(UserWarning, match="does not match"):
        parse_xps_calculation(root, structure=other_structure)


# ---------------------------------------------------------------------------
# Referencing (item 6: reference site -> zero shift)
# ---------------------------------------------------------------------------


def test_core_level_shifts_absolute_reference_gives_zero_for_matching_value():
    sites = [
        XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=11.9, multiplicity=4),
        XPSSiteResult(index=1, species="Te", level="3d", binding_energy_eV=140.1, multiplicity=4),
    ]
    result = XPSResult(method="initial_state", sites=sites)

    shifts = core_level_shifts(result, reference=11.9, level="3d")
    assert shifts[0] == pytest.approx(0.0)
    assert shifts[1] == pytest.approx(140.1 - 11.9)


def test_core_level_shifts_internal_bulk_reference_gives_zero_for_bulk_itself():
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    n = len(structure)

    bulk_sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=100.0, multiplicity=1)
        for i in range(n)
    ]
    bulk = XPSResult(method="initial_state", sites=bulk_sites, structure=structure)

    # A "defect" result identical to bulk except one perturbed site.
    defect_sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=100.0, multiplicity=1)
        for i in range(n)
    ]
    defect_sites[0].binding_energy_eV = 102.5
    defect = XPSResult(method="initial_state", sites=defect_sites, structure=structure)

    # Cross-supercell referencing, so the unaligned warning is expected
    # here (these are synthetic results on one shared structure, but
    # core_level_shifts cannot know that -- see its own warning).
    with pytest.warns(UserWarning, match="do not share an energy zero"):
        shifts = core_level_shifts(defect, bulk, level="3d")
    assert shifts[0] == pytest.approx(2.5)
    assert shifts[1] == pytest.approx(0.0)  # unperturbed site referenced against bulk -> zero


def test_core_level_shifts_self_referencing_excludes_near_sites():
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    n = len(structure)

    sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=100.0, multiplicity=1)
        for i in range(n)
    ]
    sites[0].binding_energy_eV = 200.0  # the "defect" site itself
    result = XPSResult(method="initial_state", sites=sites, structure=structure)
    defect_frac = structure[0].frac_coords

    shifts = core_level_shifts(
        result, result, level="3d", reference_radius=0.5, defect_frac_coords=defect_frac
    )
    assert shifts[0] == pytest.approx(100.0)  # 200 - 100 (mean of all-but-site-0, all == 100)
    assert shifts[1] == pytest.approx(0.0)


def test_core_level_shifts_requires_defect_info_for_self_referencing():
    sites = [XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=1.0, multiplicity=1)]
    result = XPSResult(method="initial_state", sites=sites)
    with pytest.raises(ValueError, match="defect_frac_coords"):
        core_level_shifts(result, result, level="3d", reference_radius=3.0)


def test_core_level_shifts_alignment_shift_applied():
    sites = [XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=10.0, multiplicity=1)]
    result = XPSResult(method="initial_state", sites=sites)
    shifts = core_level_shifts(result, reference=10.0, level="3d", alignment_shift=1.5)
    assert shifts[0] == pytest.approx(1.5)


def test_core_level_shifts_unknown_level_raises():
    sites = [XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=10.0, multiplicity=1)]
    result = XPSResult(method="initial_state", sites=sites)
    with pytest.raises(ValueError, match="4f"):
        core_level_shifts(result, reference=0.0, level="4f")


# ---------------------------------------------------------------------------
# Real-data regression: species must never be averaged together (item 6:
# the vCd0-vs-bulk validation run that surfaced this -- Cd and Te sites
# both reporting "3d" got referenced against a single Cd+Te-mixed mean,
# producing ~+98 eV/-66 eV "shifts" for every site regardless of distance).
# ---------------------------------------------------------------------------


def test_core_level_shifts_never_mixes_species_real_data():
    """A Cd/Te-mixed XPSResult (both species report "3d", exactly as the
    real ICORELEVEL=1 OUTCAR does -- see
    test_pin_against_real_outcar_initial_state) referenced against a real
    bulk XPSResult must give shifts of at most a few eV, never the ~164 eV
    that separates Cd's and Te's raw 3d binding energies. The historical
    bug averaged both species into one reference mean, so every Cd site
    came out ~+98 eV and every Te site ~-66 eV, identical regardless of
    distance to the defect.
    """
    structure = _cdte_supercell()
    n = len(structure)

    def _be(i: int) -> float:
        return _REAL_CD_3D_BE if structure[i].specie.symbol == "Cd" else _REAL_TE_3D_BE

    bulk_sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=_be(i), multiplicity=1)
        for i in range(n)
    ]
    bulk = XPSResult(method="initial_state", sites=bulk_sites, structure=structure)

    # A "defect" result: real bulk values, with a couple of sites (one Cd,
    # one Te) perturbed by a physically plausible defect-induced shift
    # (order of tenths of eV -- not tens/hundreds).
    defect_sites = [
        XPSSiteResult(index=s.index, species=s.species, level=s.level, binding_energy_eV=s.binding_energy_eV, multiplicity=s.multiplicity)
        for s in bulk_sites
    ]
    defect_sites[0].binding_energy_eV += -0.3  # a Cd site (index 0)
    defect_sites[32].binding_energy_eV += 0.4  # a Te site (index 32)
    defect = XPSResult(method="initial_state", sites=defect_sites, structure=structure)

    shifts = core_level_shifts(defect, bulk, level="3d")
    assert len(shifts) == n
    for idx, shift in shifts.items():
        assert abs(shift) < 5.0, (
            f"site {idx} ({defect_sites[idx].species}) shift {shift} eV is "
            "not physically plausible for a core-level shift -- looks like "
            "species got averaged together instead of referenced within "
            "species"
        )
    assert shifts[0] == pytest.approx(-0.3)
    assert shifts[32] == pytest.approx(0.4)
    assert shifts[1] == pytest.approx(0.0)  # unperturbed Cd site
    assert shifts[33] == pytest.approx(0.0)  # unperturbed Te site


def _with_dopant(structure, index: int, species: str = "Zn") -> list:
    """Sites of ``structure`` with ``index`` relabelled as a dopant that
    the bulk reference does not contain."""
    def _be(i: int) -> float:
        return _REAL_CD_3D_BE if structure[i].specie.symbol == "Cd" else _REAL_TE_3D_BE

    return [
        XPSSiteResult(
            index=i, species=species if i == index else structure[i].specie.symbol,
            level="3d", binding_energy_eV=1000.0 if i == index else _be(i), multiplicity=1,
        )
        for i in range(len(structure))
    ]


def test_a_dopant_absent_from_the_reference_is_skipped_with_a_warning():
    """A dopant has no counterpart in a bulk reference. Its shift is
    undefined and left out, with a warning; the host species are
    referenced as usual rather than the whole parse being refused."""
    structure = _cdte_supercell()
    bulk = XPSResult(method="initial_state", sites=_with_dopant(structure, -1)[:-1], structure=structure)
    defect = XPSResult(method="initial_state", sites=_with_dopant(structure, 0), structure=structure)

    with pytest.warns(UserWarning, match=r"level '3d' for Zn, so its shifts are not reported"):
        shifts = core_level_shifts(defect, bulk, level="3d", alignment_shift=1e-12)
    assert 0 not in shifts
    assert len(shifts) == len(structure) - 1
    assert all(abs(v) < 1e-9 for v in shifts.values())


def test_a_dopant_is_skipped_when_self_referencing_too():
    """Self-referenced, the dopant's only site is the defect, inside the
    reference radius, so it has no reference either."""
    structure = _cdte_supercell()
    defect = XPSResult(method="initial_state", sites=_with_dopant(structure, 0), structure=structure)
    with pytest.warns(UserWarning, match="for Zn"):
        shifts = core_level_shifts(
            defect, defect, level="3d", reference_radius=3.0,
            defect_frac_coords=structure[0].frac_coords,
        )
    assert 0 not in shifts and len(shifts) == len(structure) - 1


def _dopant_only_level(structure, index: int = 0) -> list:
    """Host Cd/Te sites reporting only 4d, and an Nb dopant at ``index``
    reporting only 3d: a level no host atom has."""
    sites = []
    for i, site in enumerate(structure):
        if i == index:
            sites.append(XPSSiteResult(index=i, species="Nb", level="3d", binding_energy_eV=205.0, multiplicity=1))
        else:
            sites.append(XPSSiteResult(index=i, species=site.specie.symbol, level="4d", binding_energy_eV=10.0, multiplicity=1))
    return sites


def test_a_level_only_the_dopant_has_is_dropped_not_refused():
    """Nb's 3d has no host counterpart at all, so the bulk reference has no
    site at that level. That used to refuse ("No reference sites with
    level '3d' available"); it is now the same skip as any dopant."""
    structure = _cdte_supercell()
    bulk_sites = [
        XPSSiteResult(index=i, species=s.specie.symbol, level="4d", binding_energy_eV=10.0, multiplicity=1)
        for i, s in enumerate(structure)
    ]
    bulk = XPSResult(method="initial_state", sites=bulk_sites, structure=structure)
    defect = XPSResult(method="initial_state", sites=_dopant_only_level(structure), structure=structure)

    with pytest.warns(UserWarning, match=r"level '3d' for Nb, so its shifts are not reported"):
        assert core_level_shifts(defect, bulk, level="3d", alignment_shift=1e-12) == {}
    # The host's own level is referenced as usual.
    shifts = core_level_shifts(defect, bulk, level="4d", alignment_shift=1e-12)
    assert len(shifts) == len(structure) - 1


def test_a_level_only_the_dopant_has_is_dropped_when_self_referencing():
    structure = _cdte_supercell()
    defect = XPSResult(method="initial_state", sites=_dopant_only_level(structure), structure=structure)
    with pytest.warns(UserWarning, match="for Nb"):
        shifts = core_level_shifts(
            defect, defect, level="3d", reference_radius=3.0,
            defect_frac_coords=structure[0].frac_coords,
        )
    assert shifts == {}


def test_a_self_referencing_radius_covering_the_cell_is_refused():
    """That is the radius, not a dopant: no level has any reference."""
    structure = _cdte_supercell()
    defect = XPSResult(method="initial_state", sites=_dopant_only_level(structure), structure=structure)
    with pytest.raises(ValueError, match="reaches every site"):
        core_level_shifts(
            defect, defect, level="4d", reference_radius=50.0,
            defect_frac_coords=structure[0].frac_coords,
        )


def test_shifts_vs_distance_never_mixes_species_real_data():
    """Same check as above, through the public shifts_vs_distance
    deliverable (self-referencing): every row's shift must stay within a
    few eV, and Cd rows/Te rows must not bleed into each other's
    reference mean."""
    structure = _cdte_supercell()
    n = len(structure)
    defect_frac = structure[0].frac_coords

    def _be(i: int) -> float:
        return _REAL_CD_3D_BE if structure[i].specie.symbol == "Cd" else _REAL_TE_3D_BE

    sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=_be(i), multiplicity=1)
        for i in range(n)
    ]
    sites[0].binding_energy_eV += -0.3  # the "defect" Cd site itself
    result = XPSResult(method="initial_state", sites=sites, structure=structure)

    rows = shifts_vs_distance(result, structure, defect_frac, level="3d", reference_radius=4.0)
    assert len(rows) == n
    for row in rows:
        assert abs(row["shift_eV"]) < 5.0, (
            f"site {row['site_index']} ({row['species']}) shift "
            f"{row['shift_eV']} eV is not physically plausible"
        )


def test_shifts_vs_distance_external_reference_differs_from_self_referencing():
    """reference=<external bulk XPSResult> and reference=None (self-
    referencing) must give DIFFERENT numbers -- the historical bug ignored
    whatever ``reference`` was passed whenever ``reference_radius`` was
    also in effect (shifts_vs_distance's default), so both modes silently
    fell back to self-referencing and returned identical shifts either
    way. A test that only checks self-referencing (or only checks that an
    external reference gives a sane zero-shift-for-bulk answer, as the
    pre-existing tests did) would not have caught this.
    """
    structure = _cdte_supercell()
    n = len(structure)
    defect_frac = structure[0].frac_coords

    def _be(i: int) -> float:
        return _REAL_CD_3D_BE if structure[i].specie.symbol == "Cd" else _REAL_TE_3D_BE

    bulk_sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=_be(i), multiplicity=1)
        for i in range(n)
    ]
    bulk = XPSResult(method="initial_state", sites=bulk_sites, structure=structure)

    # "Defect" result: every site uniformly offset by +0.2 eV relative to
    # the separate bulk calculation (mimics the whole-cell energy-zero
    # mismatch between two different supercells) -- self-referencing
    # (mean over the defect result's own far sites, itself offset by
    # +0.2) must land near 0.0, external referencing (mean over the
    # separate, unperturbed bulk) must land near +0.2.
    defect_sites = [
        XPSSiteResult(index=s.index, species=s.species, level=s.level, binding_energy_eV=s.binding_energy_eV + 0.2, multiplicity=s.multiplicity)
        for s in bulk_sites
    ]
    defect = XPSResult(method="initial_state", sites=defect_sites, structure=structure)

    rows_self = shifts_vs_distance(defect, structure, defect_frac, level="3d", reference_radius=4.0)
    rows_external = shifts_vs_distance(
        defect, structure, defect_frac, level="3d", reference=bulk, reference_radius=4.0
    )

    self_by_index = {r["site_index"]: r["shift_eV"] for r in rows_self}
    external_by_index = {r["site_index"]: r["shift_eV"] for r in rows_external}

    assert self_by_index != external_by_index
    for idx in self_by_index:
        assert self_by_index[idx] == pytest.approx(0.0, abs=1e-9)
        assert external_by_index[idx] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# shifts_vs_distance / xps_stick_spectrum
# ---------------------------------------------------------------------------


def test_shifts_vs_distance_periodic_images_and_level_tag():
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    n = len(structure)

    sites = [
        XPSSiteResult(index=i, species=structure[i].specie.symbol, level="3d", binding_energy_eV=100.0, multiplicity=1)
        for i in range(n)
    ]
    result = XPSResult(method="initial_state", sites=sites, structure=structure)
    defect_frac = np.array([0.0, 0.0, 0.0])

    rows = shifts_vs_distance(result, structure, defect_frac, level="3d", reference_radius=1.0)
    assert len(rows) == n
    assert all(r["level"] == "3d" for r in rows)
    distances = [r["distance_ang"] for r in rows]
    assert distances == sorted(distances)
    for row in rows:
        site = structure[row["site_index"]]
        expected, _ = structure.lattice.get_distance_and_image(defect_frac, site.frac_coords)
        assert row["distance_ang"] == pytest.approx(expected)


def test_xps_stick_spectrum():
    sites = [
        XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=11.9, multiplicity=4),
        XPSSiteResult(index=1, species="Te", level="3d", binding_energy_eV=140.1, multiplicity=4),
        XPSSiteResult(index=1, species="Te", level="4d", binding_energy_eV=40.7, multiplicity=4),
    ]
    result = XPSResult(method="initial_state", sites=sites)

    spec = xps_stick_spectrum(result, level="3d")
    assert spec.kind == "xps"
    assert spec.units == "eV"
    assert len(spec.positions) == 2
    np.testing.assert_allclose(sorted(spec.positions), [11.9, 140.1])
    np.testing.assert_allclose(spec.intensities, [4.0, 4.0])

    spec_all = xps_stick_spectrum(result, level=None)
    assert len(spec_all.positions) == 3


def test_xps_stick_spectrum_no_matching_level_raises():
    sites = [XPSSiteResult(index=0, species="Cd", level="3d", binding_energy_eV=1.0, multiplicity=1)]
    result = XPSResult(method="initial_state", sites=sites)
    with pytest.raises(ValueError):
        xps_stick_spectrum(result, level="4f")


# ---------------------------------------------------------------------------
# Real-output pin-down: VASP 6.6.0, CdTe bulk, 64 atoms -- see
# tests/data/README.md for full provenance.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _REAL_ICORELEVEL1_OUTCAR.exists(), reason=f"{_REAL_ICORELEVEL1_OUTCAR} not present"
)
def test_pin_against_real_outcar_initial_state(tmp_path):
    """Non-regression check, ICORELEVEL=1: every Cd site reports the same
    3d binding energy, every Te site reports the same (different) 3d
    binding energy, matching the real OUTCAR exactly."""
    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])  # 32 Cd (0-31) + 32 Te (32-63)

    # Direct check against every atom (not just generate_xps_calculation's
    # one-representative-per-symmetry-class manifest, see below): all 32 Cd
    # identical, all 32 Te identical, matching each other but not the other
    # species.
    from pymatgen.io.vasp.outputs import Outcar

    eigs = Outcar(_REAL_ICORELEVEL1_OUTCAR).read_core_state_eigen()
    assert len(eigs) == 64
    cd_3d = {round(-float(atom["3d"][-1]), 4) for atom in eigs[:32]}
    te_3d = {round(-float(atom["3d"][-1]), 4) for atom in eigs[32:]}
    assert cd_3d == {387.5652}
    assert te_3d == {551.7828}

    # End-to-end through generate_xps_calculation/parse_xps_calculation
    # (bulk CdTe: one inequivalent Cd site + one inequivalent Te site).
    root = tmp_path / "xps"
    generate_xps_calculation(structure, root, method="initial_state")
    (root / "OUTCAR").write_text(_REAL_ICORELEVEL1_OUTCAR.read_text())

    result = parse_xps_calculation(root, levels=["3d"])
    assert result.method == "initial_state"
    assert len(result.sites) == 2  # one Cd site, one Te site

    by_species = {s.species: s.binding_energy_eV for s in result.sites}
    assert by_species["Cd"] == pytest.approx(387.5652)
    assert by_species["Te"] == pytest.approx(551.7828)


@pytest.mark.skip(
    reason=(
        "TODO: no real ICORELEVEL=2 (final-state) XPS OUTCAR is pinned "
        "yet. tests/data/CdTe_bulk_XAS_TeK_OUTCAR is itself an "
        "ICORELEVEL=2 OUTCAR (xps.py's final_state route reuses xas.py's "
        "machinery verbatim) and its \"the core state eigenenergies are\" "
        "block is unaffected by the empty-spectrum NBANDS bug documented "
        "there (core-level eigenvalues don't depend on unoccupied bands) "
        "-- reusing it here is a real option for whoever picks this up, "
        "rather than requiring a dedicated new fixture."
    )
)
def test_pin_against_real_outcar_final_state():
    raise NotImplementedError


# ---------------------------------------------------------------------------
# final_state: the absorber split changes NTYP and the atom order, so the
# caller's per-species / per-atom INCAR settings have to travel with it
# ---------------------------------------------------------------------------


@pytest.fixture
def three_species(tmp_path):
    """Nb8 O16 Li1, written Nb / O / Li -- three species, so a per-species
    tag has three values and the split must make it four, and 25 atoms so
    a per-atom tag can be told apart from a per-species one by length."""
    import numpy as np

    rng = np.random.default_rng(0)
    species = ["Nb"] * 8 + ["O"] * 16 + ["Li"]
    structure = Structure(Lattice.cubic(12.0), species, rng.random((25, 3)))
    return structure


@pytest.fixture
def three_species_potcar(tmp_path):
    from test_xas import _fake_potcar

    path = tmp_path / "POTCAR"
    path.write_text(_fake_potcar({"Nb": 13.0, "O": 6.0, "Li": 3.0}))
    return path


def _final_state(structure, potcar, out, **incar):
    from doped_spectra.xps import generate_xps_calculation

    return generate_xps_calculation(
        structure, out, method="final_state", absorber_species="Nb",
        level="3d", potcar_path=potcar, max_radius=None,
        incar_settings=incar or None,
    )


def test_final_state_duplicates_per_species_tags_for_the_split_absorber(
    three_species, three_species_potcar, tmp_path
):
    """The absorber gets its own species block, so LDAU* need NTYP+1
    values. Left alone they stay at NTYP and the absorber -- the one atom
    the calculation is about -- silently gets no Hubbard U."""
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "fs"
    _final_state(
        three_species, three_species_potcar, out,
        LDAUL="2 -1 -1", LDAUU="4.0 0.0 0.0", LDAUJ="0.0 0.0 0.0",
    )
    site_dir = sorted(out.glob("site-*"))[0]

    species_line = (site_dir / "POSCAR").read_text().splitlines()[5].split()
    assert species_line == ["Nb", "Nb", "O", "Li"]  # four blocks

    incar = Incar.from_file(site_dir / "INCAR")
    assert incar["LDAUL"] == [2, 2, -1, -1]
    assert incar["LDAUU"] == [4.0, 4.0, 0.0, 0.0]
    assert incar["LDAUJ"] == [0.0, 0.0, 0.0, 0.0]


def test_final_state_reorders_per_atom_tags_onto_the_right_atoms(
    three_species, three_species_potcar, tmp_path
):
    """MAGMOM is per atom in POSCAR order, and the split moves the
    absorber to its own trailing block. Written unchanged it names a
    different atom in every directory."""
    from pymatgen.io.vasp.inputs import Incar, Poscar

    # One marked atom, the *last* Nb, so a wrong permutation is visible.
    marked = 7
    magmom = " ".join("1.0" if i == marked else "0.0" for i in range(len(three_species)))

    out = tmp_path / "fs"
    info = _final_state(three_species, three_species_potcar, out, MAGMOM=magmom)

    for entry in info["entries"]:
        if entry["dir"] is None:
            continue
        site_dir = out / entry["dir"]
        incar = Incar.from_file(site_dir / "INCAR")
        written = Poscar.from_file(str(site_dir / "POSCAR")).structure

        assert len(incar["MAGMOM"]) == len(three_species)
        hot = [i for i, m in enumerate(incar["MAGMOM"]) if m == 1.0]
        assert len(hot) == 1
        # The moment must still sit on the same physical atom -- matched by
        # coordinates, since its index changed.
        np.testing.assert_allclose(
            written[hot[0]].frac_coords, three_species[marked].frac_coords, atol=1e-9
        )


def test_final_state_remaps_tags_given_as_arrays_and_tuples(
    three_species, three_species_potcar, tmp_path
):
    """An array is a list of values as much as a list is. Taken for a
    scalar, "which the split does not touch", an array LDAUL went to the
    INCAR one value short and in brackets, and an array MAGMOM unpermuted."""
    from pymatgen.io.vasp.inputs import Incar

    marked = 7
    moments = [1.0 if i == marked else 0.0 for i in range(len(three_species))]
    as_text, as_arrays = tmp_path / "text", tmp_path / "arrays"
    _final_state(
        three_species, three_species_potcar, as_text,
        LDAUL="2 -1 -1", LDAUU="4.0 0.0 0.0", MAGMOM=" ".join(map(str, moments)),
    )
    _final_state(
        three_species, three_species_potcar, as_arrays,
        LDAUL=np.array([2, -1, -1]), LDAUU=(4.0, 0.0, 0.0), MAGMOM=np.array(moments),
    )
    site_dirs = sorted(path.name for path in as_text.glob("site-*"))
    assert site_dirs and site_dirs == sorted(path.name for path in as_arrays.glob("site-*"))
    for name in site_dirs:
        expected = Incar.from_file(as_text / name / "INCAR")
        written = Incar.from_file(as_arrays / name / "INCAR")
        assert written["LDAUL"] == expected["LDAUL"] == [2, 2, -1, -1]
        assert written["LDAUU"] == expected["LDAUU"]
        assert written["MAGMOM"] == expected["MAGMOM"]


def test_final_state_raises_rather_than_writing_a_tag_it_cannot_remap(
    three_species, three_species_potcar, tmp_path
):
    """A list whose length matches neither the species count nor the atom
    count cannot be rewritten for the split cell, and writing it unchanged
    would leave numbers describing a cell that no longer exists."""
    with pytest.raises(ValueError, match="LDAUU"):
        _final_state(
            three_species, three_species_potcar, tmp_path / "fs",
            LDAUU="4.0 0.0",  # two values for three species
        )


def test_final_state_leaves_scalar_incar_settings_alone(
    three_species, three_species_potcar, tmp_path
):
    from pymatgen.io.vasp.inputs import Incar

    out = tmp_path / "fs"
    _final_state(three_species, three_species_potcar, out, ENCUT=520, LREAL="Auto")
    incar = Incar.from_file(sorted(out.glob("site-*"))[0] / "INCAR")
    assert incar["ENCUT"] == 520
    assert incar["LREAL"] == "Auto"


_TNB2O5_POLARON = Path(__file__).parent / "data" / "TNb2O5_Li_polaron"


def test_the_absorber_split_on_a_real_nupdown_1_polaron_cell_writes_the_hand_corrected_inputs(tmp_path):
    """The real cell the split was fixed for (ce6f274): Li1Nb64O160 with a Nb
    3d polaron on Nb 62 (1-based), PBE+U on Nb, ISPIN 2, NUPDOWN 1. Its nine
    final-state Nb 3d sites were set up before the package rewrote per-species
    and per-atom tags for the split absorber, and were corrected by hand:
    LDAUL/U/J gain the absorber's own block, and MAGMOM's 1.0 follows the
    polaron to atom 61, or to 64 where the polaron is the absorber. The setup
    now writes those INCARs itself, apart from NCORE, added by hand to eight of
    the nine. NUPDOWN was not passed to that setup, and is not here."""
    from pymatgen.io.vasp.inputs import Incar

    cell = Structure.from_file(_TNB2O5_POLARON / "CONTCAR")
    relax = Incar.from_file(_TNB2O5_POLARON / "INCAR_relax")
    setup = yaml.safe_load((_TNB2O5_POLARON / "provenance.yaml").read_text())["setup"]
    potcar = tmp_path / "POTCAR"
    potcar.write_text(_fake_potcar({"Nb": 11.0, "O": 6.0, "Li": 3.0}))  # Nb_pv, O, Li_sv valences
    inherited = {
        tag: relax[tag]
        for tag in ("ENCUT", "ISPIN", "ISYM", "LASPH", "LMAXMIX", "MAGMOM", "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ")
    }
    out = tmp_path / "xps_final"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generate_xps_calculation(
            cell, out, method=setup["method"], absorber_species=setup["absorber_species"], level=setup["level"],
            potcar_path=potcar, cl_z=setup["cl_z"], core_hole_method=setup["core_hole_method"],
            defect_frac_coords=setup["defect_frac_coords"], max_radius=setup["max_radius"],
            incar_settings=inherited,
        )

    sites = sorted(p.name for p in (_TNB2O5_POLARON / "xps_final").iterdir())
    assert len(sites) == 9
    assert sorted(p.name for p in out.glob("site-*")) == sites
    for site in sites:
        corrected = dict(Incar.from_file(_TNB2O5_POLARON / "xps_final" / site / "INCAR"))
        corrected.pop("NCORE", None)
        assert dict(Incar.from_file(out / site / "INCAR")) == corrected, site
        species, counts = (out / site / "POSCAR").read_text().splitlines()[5:7]
        assert (species.split(), counts.split()) == (["Nb", "Nb", "O", "Li"], ["63", "1", "160", "1"])


def test_final_state_writes_exactly_one_manifest(
    three_species, three_species_potcar, tmp_path
):
    """It reuses xas.generate_xas_calculation's machinery, which used to
    leave its own xas_manifest.yaml behind: a directory answering to two
    technique readers at once, which read_manifest cannot arbitrate."""
    out = tmp_path / "fs"
    info = _final_state(three_species, three_species_potcar, out)

    assert sorted(p.name for p in out.glob("*.yaml")) == ["xps_manifest.yaml"]
    # ...and the value that used to be read back out of the XAS manifest
    # is still recorded.
    manifest = yaml.safe_load((out / "xps_manifest.yaml").read_text())
    assert manifest["provenance"]["vasp_binary"]
    assert info["manifest_path"].name == "xps_manifest.yaml"


# ---------------------------------------------------------------------------
# Multi-site final_state sets: refuse calculations that converged to
# different electronic states. Modelled directly on the real nine-site
# core-hole set that prompted the check -- same cell, same nominal NELECT
# (1668), three OUTCARs whose final density integrates to 2498.4 / 1900.6 /
# 1948.0 electrons, and total magnetisations of 0.000 / +2.000 / -1.726 /
# -1.904 muB among the rest. One of the diverged three carried a complete
# "General timing" footer, so "the job finished" caught none of it.
# ---------------------------------------------------------------------------

_NOMINAL_NELECT = 1668.0


def _write_final_state_set(
    root: Path,
    densities: list[tuple[float | None, float | Sequence[float] | None]],
    level: str = "3d",
    nelect: float | None = None,
) -> Path:
    """A hand-written ``final_state`` directory, one site per entry in
    ``densities`` (``(electrons, magnetisation)``, either ``None`` to omit
    the line/field). Written by hand rather than through
    generate_xps_calculation because bulk CdTe yields a one-site set, and
    the whole point here is a set of several."""
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, (electrons, magnetisation) in enumerate(densities):
        dir_name = f"site-{index:03d}"
        (root / dir_name).mkdir(exist_ok=True)
        # 2 atoms: one regular, one absorber (always last -- see
        # xas.write_absorber_poscar).
        eigenvalues = [{level: -140.1}, {level: -145.1 - index}]
        (root / dir_name / "OUTCAR").write_text(
            _fake_core_state_outcar(2, eigenvalues, electrons, magnetisation, nelect)
        )
        entries.append(
            {
                "site_index": index,
                "species": "Te",
                "multiplicity": 1,
                "distance_to_defect": float(index) + 1.0,
                "dir": dir_name,
                "level": level,
            }
        )

    return _write_final_state_manifest(root, entries, level)


def _write_final_state_manifest(root: Path, entries: list[dict], level: str = "3d") -> Path:
    manifest = {
        "schema_version": xps_module._MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.xps.generate_xps_calculation",
            "method": "final_state",
            "absorber_species": "Te",
            "level": level,
            "edge": "M45",
            "cl_z": 1.0,
            "core_hole_method": "xch",
            "poscar_sha256": None,
            "max_radius": None,
            "defect_frac_coords": None,
            "vasp_binary": "vasp_std",
        },
        "entries": entries,
    }
    manifest_path = root / "xps_manifest.yaml"
    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return manifest_path


def test_final_state_set_that_agrees_parses(tmp_path):
    """The control: same electron count, same magnetisation, nothing
    refused and nothing warned about."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root, [(_NOMINAL_NELECT, 0.0), (_NOMINAL_NELECT + 2e-6, 0.0), (_NOMINAL_NELECT, 0.0)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = parse_xps_calculation(root)
    assert len(result.sites) == 3


def test_final_state_refuses_diverged_electron_counts(tmp_path):
    """The reported case: nominal NELECT 1668 everywhere, three densities
    diverged to 2498.4 / 1900.6 / 1948.0 electrons."""
    root = tmp_path / "xps"
    densities = [(_NOMINAL_NELECT, 0.0)] * 6
    densities += [(2498.4, 0.0), (1900.6, 0.0), (1948.0, 0.0)]
    _write_final_state_set(root, densities)

    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)

    # Per-site values, the way potential_alignment_from_outcars' messages
    # do it -- the diverged counts and the good one must all be readable
    # off the message, not just the fact that something disagreed.
    assert "2498.4000" in message
    assert "1900.6000" in message
    assert "1948.0000" in message
    assert "1668.0000" in message
    for index in range(9):
        assert f"site {index}:" in message
        assert f"site-{index:03d}/OUTCAR" in message
    # And it must say a finished-looking OUTCAR is not evidence.
    assert "General timing" in message


def test_final_state_refuses_different_magnetic_solutions(tmp_path):
    """Same electron count everywhere, but four different total moments:
    different electronic states of the same system, so the core levels are
    not comparable even though nothing diverged."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root,
        [
            (_NOMINAL_NELECT, 0.0),
            (_NOMINAL_NELECT, 2.0),
            (_NOMINAL_NELECT, -1.726),
            (_NOMINAL_NELECT, -1.904),
        ],
    )
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)
    assert "total magnetisation spans" in message
    assert "+2.0000" in message
    assert "-1.9040" in message


def test_final_state_refusal_collects_both_reasons(tmp_path):
    """Both checks violated -> both named, one bullet each (the guard
    convention: collect every violated reason, don't stop at the first)."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(_NOMINAL_NELECT, 0.0), (2498.4, 2.0)])
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)
    assert "final electron count spans" in message
    assert "total magnetisation spans" in message


def test_final_state_refuses_mixed_ispin(tmp_path):
    """One run polarised, one not: not the same calculation of the same
    system, and an empty magnetisation field is not a zero moment."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(_NOMINAL_NELECT, None), (_NOMINAL_NELECT, 1.0)])
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    assert "ISPIN=2" in str(excinfo.value)


def test_final_state_refuses_when_only_some_outcars_report_a_count(tmp_path):
    root = tmp_path / "xps"
    _write_final_state_set(root, [(_NOMINAL_NELECT, 0.0), (None, None)])
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    assert "others report none at all" in str(excinfo.value)


def test_final_state_all_ispin1_is_not_a_disagreement(tmp_path):
    """ISPIN=1 everywhere: every magnetisation field empty. That is the
    ordinary non-magnetic set, not evidence of anything."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root, [(_NOMINAL_NELECT, None), (_NOMINAL_NELECT, None), (_NOMINAL_NELECT, None)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = parse_xps_calculation(root)
    assert len(result.sites) == 3


def test_final_state_warns_when_no_outcar_reports_a_count(tmp_path):
    """Every OUTCAR truncated before any charge density: the check cannot
    run. Said out loud, but not refused -- there is no evidence either
    way, and this is also what a hand-built fixture looks like."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(None, None), (None, None)])
    with pytest.warns(UserWarning, match="could not be checked"):
        result = parse_xps_calculation(root)
    assert len(result.sites) == 2


def test_final_state_single_site_set_is_exempt_from_the_cross_site_checks(tmp_path):
    """One calculation is not a set: there is no second solution for it to
    disagree with. With no NELECT header there is nothing to check it
    against on its own either, so nothing is refused -- see
    ``test_single_calculation_is_refused_when_its_own_density_drifted``
    for the same one-site directory once its header is there."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(2498.4, 2.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = parse_xps_calculation(root)
    assert len(result.sites) == 1


def test_final_state_tolerances_are_a_deliberate_escape_hatch(tmp_path):
    """Refusing by default is the point, but a caller who has established
    the spread is physical can say so."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(_NOMINAL_NELECT, 0.0), (_NOMINAL_NELECT, 0.5)])
    with pytest.raises(ValueError):
        parse_xps_calculation(root)
    result = parse_xps_calculation(root, magnetisation_tol_mu_b=1.0)
    assert len(result.sites) == 2


def test_initial_state_has_no_cross_site_checks(cdte, tmp_path):
    """One OUTCAR, nothing to cross-check -- and with no NELECT header,
    nothing to check it against on its own either, so an initial_state
    directory parses exactly as before. The NELECT check does reach it:
    see ``test_initial_state_refuses_a_density_that_drifted``."""
    root = tmp_path / "xps"
    generate_xps_calculation(cdte, root, method="initial_state")
    eigenvalues = [{"3d": -387.5} for _ in range(len(cdte))]
    (root / "OUTCAR").write_text(
        _fake_core_state_outcar(len(cdte), eigenvalues, electrons=2498.4, magnetisation=2.0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = parse_xps_calculation(root, levels=["3d"])
    assert len(result.sites) == 2


# ---------------------------------------------------------------------------
# The absolute check: each density against the NELECT its own OUTCAR header
# records. Cross-site comparison cannot see a set that drifted *uniformly* --
# it agrees with itself perfectly -- and cannot see a single calculation at
# all. The reference is in the file, so it is used.
# ---------------------------------------------------------------------------


def test_read_final_density_pins_a_real_outcar():
    """The tolerances' justification, pinned against the real fixture it
    cites rather than against the synthetic builder."""
    from doped_spectra._outcar import read_final_density

    density = read_final_density(Path("tests/data/CdTe_bulk_ICORELEVEL1_OUTCAR"))
    assert density.nelect == 576.0
    # The *last* summary line, not the first: this file has 8 at 576.0000000
    # before the density converges and 26 at 576.0000022 after.
    assert density.electrons == 576.0000022
    # ISPIN=1 writes the field and leaves it empty -- not a zero moment.
    assert density.magnetisation is None
    assert density.electron_count_error == pytest.approx(2.2e-6, abs=1e-9)
    assert abs(density.electron_count_error) < xps_module.ELECTRON_COUNT_TOL_E / 1000


def test_final_state_refuses_a_set_that_drifted_uniformly(tmp_path):
    """Every site diverged the same way: the spread across the set is
    exactly zero, so cross-site comparison sees nothing wrong. Each one
    still disagrees with the NELECT it was handed."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root, [(2498.4, 0.0)] * 3, nelect=_NOMINAL_NELECT
    )
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)
    assert "does not integrate to the electron count" in message
    # The set-internal check must not be the one that fired.
    assert "final electron count spans" not in message
    for index in range(3):
        assert f"site {index} (2498.4000 against a header NELECT of 1668.0000" in message


def test_single_calculation_is_refused_when_its_own_density_drifted(tmp_path):
    """No second calculation needed: NELECT is in the file."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(2498.4, 2.0)], nelect=_NOMINAL_NELECT)
    with pytest.raises(ValueError, match="does not integrate to the electron count"):
        parse_xps_calculation(root)


def test_final_state_accepts_integration_noise_against_nelect(tmp_path):
    """The control: the drift a converged density really shows (2.2e-6 on
    this repo's own fixtures) is three orders of magnitude inside the
    tolerance."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root,
        [(_NOMINAL_NELECT + 2.2e-6, 0.0), (_NOMINAL_NELECT + 8e-7, 0.0)],
        nelect=_NOMINAL_NELECT,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = parse_xps_calculation(root)
    assert len(result.sites) == 2


def test_initial_state_refuses_a_density_that_drifted(cdte, tmp_path):
    """An initial_state directory is one calculation, but that does not
    make a diverged density harmless: every binding energy in it is read
    off the wrong charge density."""
    root = tmp_path / "xps"
    generate_xps_calculation(cdte, root, method="initial_state")
    eigenvalues = [{"3d": -387.5} for _ in range(len(cdte))]
    (root / "OUTCAR").write_text(
        _fake_core_state_outcar(len(cdte), eigenvalues, electrons=2498.4,
                                magnetisation=2.0, nelect=_NOMINAL_NELECT)
    )
    with pytest.raises(ValueError, match="does not integrate to the electron count"):
        parse_xps_calculation(root, levels=["3d"])

    # ... and the same directory with a converged density parses.
    (root / "OUTCAR").write_text(
        _fake_core_state_outcar(len(cdte), eigenvalues, electrons=_NOMINAL_NELECT + 2.2e-6,
                                magnetisation=2.0, nelect=_NOMINAL_NELECT)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(parse_xps_calculation(root, levels=["3d"]).sites) == 2


# ---------------------------------------------------------------------------
# Non-collinear magnetisation: VASP prints three components, and reading
# only the first would call a moment along x the total moment -- and would
# call +2z and -2z the same magnetic state.
# ---------------------------------------------------------------------------


def test_noncollinear_magnetisation_is_read_as_a_vector(tmp_path):
    """Same magnitude, opposite direction: |m| alone cannot tell these
    apart, and the first component alone says they are identical."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root, [(_NOMINAL_NELECT, (0.0, 0.0, 2.0)), (_NOMINAL_NELECT, (0.0, 0.0, -2.0))]
    )
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)
    assert "total magnetisation spans 4" in message
    # The vector is shown as a vector, not silently reduced to one number.
    assert "(+0.0000, +0.0000, +2.0000)" in message
    assert "(+0.0000, +0.0000, -2.0000)" in message


def test_noncollinear_set_that_agrees_parses(tmp_path):
    root = tmp_path / "xps"
    _write_final_state_set(
        root, [(_NOMINAL_NELECT, (0.0, 0.0, 2.0)), (_NOMINAL_NELECT, (0.0, 0.0, 2.0))]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(parse_xps_calculation(root).sites) == 2


def test_refuses_a_mixture_of_collinear_and_noncollinear(tmp_path):
    """One number and three numbers are not two readings of one quantity."""
    root = tmp_path / "xps"
    _write_final_state_set(
        root, [(_NOMINAL_NELECT, 2.0), (_NOMINAL_NELECT, (0.0, 0.0, 2.0))]
    )
    with pytest.raises(ValueError, match="LNONCOLLINEAR"):
        parse_xps_calculation(root)


# ---------------------------------------------------------------------------
# The escape hatch has to exist on the CLI too, or refusing by default
# simply strands anyone who is not calling the Python API.
# ---------------------------------------------------------------------------


def test_cli_parse_exposes_the_tolerances(tmp_path, capsys):
    from doped_spectra.cli import main

    root = tmp_path / "xps"
    _write_final_state_set(root, [(2498.4, 0.0)] * 2, nelect=_NOMINAL_NELECT)
    common = ["xps", "parse", "--dir", str(root), "--defect-frac-coords", "0", "0", "0"]

    assert main(common) != 0
    assert "does not integrate to the electron count" in capsys.readouterr().err

    # Raised deliberately: the density check no longer fires. This hand-built
    # directory has no structure, so the parse then stops for an unrelated
    # reason -- which reason it is is the whole assertion.
    main([*common, "--electron-count-tol", "1000"])
    stderr = capsys.readouterr().err
    assert "does not integrate to the electron count" not in stderr
    assert "defect_frac_coords and result.structure are required" in stderr


# ---------------------------------------------------------------------------
# Making the refusal actionable: which rows are the odd ones out, and which
# sites a shared calculation actually covers.
# ---------------------------------------------------------------------------


def test_refusal_marks_and_names_the_rows_that_differ(tmp_path):
    """Nine rows and a spread is not actionable on its own -- "re-run the
    sites that disagree" has to point somewhere. Six sites at the nominal
    count, three diverged, and no NELECT header, so only the set-internal
    check fires and the odd ones out are found against the median."""
    root = tmp_path / "xps"
    densities = [(_NOMINAL_NELECT, 0.0)] * 6
    densities += [(2498.4, 0.0), (1900.6, 0.0), (1948.0, 0.0)]
    _write_final_state_set(root, densities)

    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)

    assert "The odd one(s) out, against the rest of the set: site 6, site 7, site 8" in message
    marked = [line for line in message.splitlines() if "differs from the rest" in line]
    assert len(marked) == 3
    assert all(f"site {index}:" in line for index, line in zip((6, 7, 8), marked))
    # The six that agree are not accused of anything.
    for index in range(6):
        assert not any(f"site {index}:" in line for line in marked)


def test_two_row_refusal_marks_neither_row(tmp_path):
    """An outlier needs a majority to be an outlier from. With two rows
    there is none, and marking both would only repeat the table."""
    root = tmp_path / "xps"
    _write_final_state_set(root, [(_NOMINAL_NELECT, 0.0), (2498.4, 0.0)])
    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)
    assert "final electron count spans" in message
    assert "differs from the rest" not in message
    assert "The odd one(s) out" not in message


def test_refusal_names_every_site_sharing_one_calculation(tmp_path):
    """Truncated-out sites read their representative's OUTCAR. Naming only
    whichever of them the manifest listed first points the reader at a site
    that was never calculated -- so name them all, representative first."""
    root = tmp_path / "xps"
    (root / "site-007").mkdir(parents=True)
    (root / "site-007" / "OUTCAR").write_text(
        _fake_core_state_outcar(2, [{"3d": -140.1}, {"3d": -145.1}],
                                electrons=2498.4, nelect=_NOMINAL_NELECT)
    )
    _write_final_state_manifest(root, [
        # The site that was *not* calculated is listed first.
        {"site_index": 2, "species": "Te", "multiplicity": 1, "level": "3d",
         "distance_to_defect": 9.0, "dir": "site-007",
         "is_representative": False, "shares_dir_with": 7},
        {"site_index": 7, "species": "Te", "multiplicity": 1, "level": "3d",
         "distance_to_defect": 8.0, "dir": "site-007",
         "is_representative": True, "shares_dir_with": None},
    ])

    with pytest.raises(ValueError) as excinfo:
        parse_xps_calculation(root)
    message = str(excinfo.value)
    assert "sites 7, 2" in message      # representative first
    assert "site 2:" not in message     # never labelled by the borrower alone


def test_an_outcar_without_core_levels_is_refused_for_what_it_is(cdte, tmp_path):
    """A run with ICORELEVEL = 0 prints no core levels. It used to parse to
    no sites, and the refusal came one step later, blaming the reference
    ("Check that the reference is the same host"); 0 of 257 Y2Ti2O5S2
    OUTCARs on the group store have core levels, so it is not rare."""
    generate_xps_calculation(cdte, tmp_path / "xps", method="initial_state")
    (tmp_path / "xps" / "OUTCAR").write_text(
        _MINIMAL_OUTCAR_HEADER
        + "   ICORELEVEL =      0    core level shift\n"
        + f"   number of dos      NEDOS =    301   number of ions     NIONS =      {len(cdte)}\n"
        + " General timing and accounting informations for this job:\n"
    )
    with pytest.raises(ValueError, match="no core-level eigenenergies .* it ran with ICORELEVEL = 0"):
        parse_xps_calculation(tmp_path / "xps", structure=cdte)
