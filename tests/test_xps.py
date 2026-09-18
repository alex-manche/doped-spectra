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


def _fake_core_state_outcar(natoms: int, eigenvalues: list[dict[str, float]]) -> str:
    """``eigenvalues``: one dict per atom, ``{AO_label: eigenvalue}``."""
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
