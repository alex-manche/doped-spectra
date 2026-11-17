"""Tests for ``xas.py``'s FEFF backend (``backend="feff"``) and its
``_feff.py`` mechanics, alongside non-regression checks that the VASP
backend's behaviour and manifest are untouched.

No FEFF binary is needed (or available in CI): the round trip writes real
input files via ``pymatgen.io.feff``, then a **synthetic ``xmu.dat``** in
the format ``pymatgen.io.feff.outputs.Xmu`` parses (six whitespace
-separated columns plus ``#`` comment lines -- checked against that
class's own ``np.loadtxt``-based reader while writing this file, the same
strategy ``tests/test_xas.py`` uses for VASP OUTCAR blocks), and synthetic
logs whose SCF endings are FEFF10's own lines (``src/POT/potsub.f90``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

from doped_spectra._convergence import UnconvergedScfWarning, scf_gate  # noqa: E402
from doped_spectra._feff import (  # noqa: E402
    COREHOLE_CHOICES,
    normalise_corehole,
    read_xmu_spectrum,
    write_feff_input,
)
from doped_spectra.backends.feff import feff_scf_check  # noqa: E402
from doped_spectra.xas import (  # noqa: E402
    generate_xas_calculation,
    parse_xas_calculation,
    require_aligned,
)

_REAL_XAS_MANIFEST = Path(__file__).parent / "data" / "CdTe_bulk_XAS_manifest.yaml"


@pytest.fixture
def cdte():
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


@pytest.fixture
def fake_potcar(tmp_path):
    """A minimal, format-correct POTCAR (own copy, per this suite's
    per-file-fixture convention -- see tests/test_xas.py's own builder) so
    the VASP-backend tests below don't depend on validation happening to
    run before any POTCAR is read."""
    blocks = []
    for element, zval in (("Cd", 12.0), ("Te", 6.0)):
        blocks.append(
            f" PAW_PBE {element} 06Sep2000\n"
            f"   {zval:.10f}\n"
            " parameters from PSCTR are:\n"
            f"   VRHFIN ={element}: fake\n"
            f"   POMASS =  100.000; ZVAL   =   {zval:.3f}    mass and valenz\n"
            " End of Dataset\n"
        )
    path = tmp_path / "POTCAR"
    path.write_text("".join(blocks))
    return path


@pytest.fixture
def vcd(cdte):
    """v_Cd(0): a 2x2x2 CdTe supercell with one Cd removed (63 atoms) --
    several inequivalent Te sites at different distances from the vacancy,
    so the distance-truncation path has something to truncate."""
    structure = cdte.copy()
    structure.make_supercell([2, 2, 2])
    structure.remove_sites([0])
    return structure


def _write_fake_xmu(site_dir: Path, edge_energy: float = 31810.0, npts: int = 21) -> np.ndarray:
    """A synthetic ``xmu.dat`` in FEFF's own column order: absolute energy,
    E - E_fermi, k, mu, mu0, chi. Returns the ``mu`` column so a test can
    assert the parsed spectrum is exactly it."""
    energies = np.linspace(edge_energy - 10.0, edge_energy + 40.0, npts)
    relative = energies - edge_energy
    k = np.sqrt(np.abs(relative))
    mu = 0.5 + 0.4 * np.sin(relative / 8.0)
    mu0 = np.full(npts, 0.5)
    chi = mu - mu0
    rows = np.column_stack([energies, relative, k, mu, mu0, chi])
    with open(site_dir / "xmu.dat", "w") as file:
        file.write("# synthetic xmu.dat (no FEFF binary needed for this test)\n")
        file.write("#  omega    e    k    mu    mu0    chi\n")
        np.savetxt(file, rows, fmt="%.6f")
    return mu


# ---------------------------------------------------------------------------
# _feff.py: input writing
# ---------------------------------------------------------------------------


def test_write_feff_input_writes_a_full_feff_input_set(cdte, tmp_path):
    info = write_feff_input(cdte, 4, tmp_path / "site", cluster_radius=5.0)

    for name in ("feff.inp", "HEADER", "PARAMETERS", "POTENTIALS", "ATOMS"):
        assert (tmp_path / "site" / name).exists(), name
    # The cluster is finite and cut at the requested radius, so it holds
    # the absorber plus however many neighbours fell inside -- not the
    # whole periodic structure.
    assert info["n_cluster_atoms"] > 1
    assert info["cluster_radius"] == 5.0


def test_cluster_radius_controls_how_many_atoms_are_included(cdte, tmp_path):
    small = write_feff_input(cdte, 4, tmp_path / "small", cluster_radius=4.0)
    large = write_feff_input(cdte, 4, tmp_path / "large", cluster_radius=7.0)
    assert large["n_cluster_atoms"] > small["n_cluster_atoms"]


@pytest.mark.parametrize(
    ("given", "written"),
    [("FSR", "FSR"), ("RPA", "RPA"), ("NONE", "NONE"), ("NOHOLE", "NONE"), ("rpa", "RPA")],
)
def test_corehole_aliases_and_case(given, written):
    assert normalise_corehole(given) == written


def test_corehole_rejects_anything_feff_would_stop_on():
    # FEFF's own rdinp.f90 hard-stops on an invalid COREHOLE value, so
    # this has to fail in Python, before a job is ever queued.
    with pytest.raises(ValueError, match="corehole must be one of"):
        normalise_corehole("SCREENED")


def test_physical_choices_reach_the_feff_input_file(cdte, tmp_path):
    write_feff_input(
        cdte, 4, tmp_path / "site",
        edge="L3", cluster_radius=5.0, corehole="NOHOLE", scf_radius=4.0,
        exchange=(0, 0.0, 0.0, 2), user_tags={"FMS": 9.0},
    )
    params = (tmp_path / "site" / "PARAMETERS").read_text()

    assert "COREHOLE NONE" in params  # the NOHOLE alias, translated
    assert "EDGE L3" in params  # FEFF's finer edge labels pass through
    assert "EXCHANGE 0 0.0 0.0 2" in params
    assert "FMS 9.0" in params  # the escape-hatch tag
    # Only SCF's *first* field (the self-consistency radius) is replaced;
    # the rest keep the input set's defaults. Regression: reading that
    # default as a list of characters produced "SCF 4.0 . 5   0   3 0 ...".
    scf_line = next(line for line in params.splitlines() if line.startswith("SCF "))
    assert scf_line.split() == ["SCF", "4", "0", "30", ".2", "1"]


def _scf_line(site_dir) -> list[str]:
    params = (site_dir / "PARAMETERS").read_text()
    return next(line for line in params.splitlines() if line.startswith("SCF ")).split()


@pytest.fixture
def ti_in_feo():
    """Ti on an Fe site of rock-salt FeO: a transition-metal absorber
    among transition metals, the case that failed to converge."""
    structure = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.33), ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    structure.make_supercell([2, 2, 2])
    structure.replace(0, "Ti")
    return structure


def test_a_transition_metal_absorber_gets_gentler_scf_mixing(ti_in_feo, tmp_path):
    write_feff_input(ti_in_feo, 0, tmp_path / "ti", cluster_radius=5.0)
    assert _scf_line(tmp_path / "ti") == ["SCF", "4.5", "0", "100", "0.05", "3"]

    # The radius override still only touches the first field.
    write_feff_input(ti_in_feo, 0, tmp_path / "ti4", cluster_radius=5.0, scf_radius=4.0)
    assert _scf_line(tmp_path / "ti4") == ["SCF", "4", "0", "100", "0.05", "3"]

    # An explicit SCF card wins outright.
    write_feff_input(ti_in_feo, 0, tmp_path / "own", cluster_radius=5.0,
                     user_tags={"SCF": "5.0 0 60 0.1 2"})
    assert _scf_line(tmp_path / "own") == ["SCF", "5.0", "0", "60", "0.1", "2"]


def test_a_main_group_absorber_keeps_the_input_set_scf(ti_in_feo, tmp_path):
    oxygen = next(i for i, site in enumerate(ti_in_feo) if site.specie.symbol == "O")
    write_feff_input(ti_in_feo, oxygen, tmp_path / "o", cluster_radius=5.0)
    assert _scf_line(tmp_path / "o") == ["SCF", "4.5", "0", "30", ".2", "1"]


def test_the_manifest_records_the_scf_card(ti_in_feo, tmp_path):
    out = tmp_path / "xas"
    generate_xas_calculation(
        ti_in_feo, None, "Ti", out, backend="feff", cluster_radius=5.0,
        defect_frac_coords=ti_in_feo[0].frac_coords, max_radius=1.0,
    )
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["scf"] == "4.5 0 100 0.05 3"
    assert "transition metal" in provenance["scf_why"]


def _cards(feff_inp: Path) -> list[str]:
    """``feff.inp``'s card lines, comments and the ATOMS/POTENTIALS tables aside."""
    return [line.strip() for line in feff_inp.read_text().splitlines()
            if line[:1].isalpha() and line.split()[0].isupper()]


def test_a_xanes_input_is_pymatgens_without_its_ldos_card(cdte, tmp_path):
    """LDOS (one FMS pass per potential type, never read here) is left out
    of a XANES input, and nothing else changes: the rest is pymatgen's own
    set, card for card."""
    from pymatgen.io.feff.sets import MPXANESSet

    info = write_feff_input(cdte, 4, tmp_path / "ours", cluster_radius=5.0)
    MPXANESSet(4, cdte, edge="K", radius=5.0, user_tag_settings={"COREHOLE": "FSR"}).write_input(
        str(tmp_path / "pymatgen"))
    ours, theirs = (tmp_path / "ours" / "feff.inp").read_text(), (tmp_path / "pymatgen" / "feff.inp").read_text()
    assert info["dropped_cards"] == ["LDOS"] and "LDOS" not in info["tags"]
    assert not [card for card in _cards(tmp_path / "ours" / "feff.inp") if card.startswith("LDOS")]
    assert [line for line in theirs.splitlines() if not line.startswith("LDOS")] == ours.splitlines()


def test_a_user_ldos_tag_puts_it_back_and_exafs_drops_nothing(cdte, tmp_path):
    info = write_feff_input(cdte, 4, tmp_path / "ldos", cluster_radius=5.0, user_tags={"LDOS": "-30. 15. .1"})
    assert info["dropped_cards"] == [] and "LDOS -30. 15. .1" in _cards(tmp_path / "ldos" / "feff.inp")
    info = write_feff_input(cdte, 4, tmp_path / "exafs", cluster_radius=5.0, spectrum="EXAFS")
    assert info["dropped_cards"] == []


def test_the_manifest_records_the_cards_left_out(cdte, tmp_path):
    for region, tags, dropped in (("XANES", None, ["LDOS"]), ("EXAFS", None, []),
                                  ("XANES", {"LDOS": "-30. 15. .1"}, [])):
        out = tmp_path / f"{region}_{bool(tags)}"
        generate_xas_calculation(cdte, None, "Te", out, backend="feff", cluster_radius=5.0,
                                 feff_spectrum=region, feff_tags=tags)
        assert yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]["dropped_cards"] == dropped


def test_write_feff_input_rejects_a_bad_site_index(cdte, tmp_path):
    with pytest.raises(IndexError):
        write_feff_input(cdte, len(cdte), tmp_path / "site")


def test_write_feff_input_rejects_an_unknown_spectrum(cdte, tmp_path):
    with pytest.raises(ValueError, match="spectrum must be one of"):
        write_feff_input(cdte, 4, tmp_path / "site", spectrum="EELS")


# ---------------------------------------------------------------------------
# _feff.py: xmu.dat parsing
# ---------------------------------------------------------------------------


def test_read_xmu_returns_absolute_energies_and_mu(cdte, tmp_path):
    site = tmp_path / "site"
    write_feff_input(cdte, 4, site, cluster_radius=5.0)
    mu = _write_fake_xmu(site)

    energies, intensity = read_xmu_spectrum(site)

    # `mu` (total absorption), not `mu0` (structureless background) and
    # not `chi` (background-subtracted fine structure) -- see
    # read_xmu_spectrum's docstring for why. atol matches the synthetic
    # file's own "%.6f" precision, not a tolerance on the parsing itself.
    np.testing.assert_allclose(intensity, mu, atol=1e-6)
    # ... and specifically not the other two columns, which this fixture
    # deliberately makes distinguishable (mu0 is flat, chi is mu - mu0).
    assert not np.allclose(intensity, 0.5, atol=1e-3)
    assert not np.allclose(intensity, mu - 0.5, atol=1e-3)
    # Absolute energies (column 1), not Fermi-relative ones (column 2):
    # the absolute scale is what makes FEFF spectra mutually comparable
    # without an alignment step.
    assert energies.min() > 31000.0


def test_read_xmu_says_which_file_is_missing(cdte, tmp_path):
    site = tmp_path / "site"
    write_feff_input(cdte, 4, site, cluster_radius=5.0)
    with pytest.raises(FileNotFoundError, match="xmu.dat"):
        read_xmu_spectrum(site)

    _write_fake_xmu(site)
    (site / "feff.inp").unlink()
    with pytest.raises(FileNotFoundError, match="feff.inp"):
        read_xmu_spectrum(site)


# ---------------------------------------------------------------------------
# Round trip: generate -> (synthetic) FEFF output -> parse
# ---------------------------------------------------------------------------


def _write_fake_dielectric_outcar(path: Path, npts: int = 21) -> None:
    """A minimal VASP OUTCAR carrying just the block
    ``dielectric.read_frequency_dependent_dielectric_function`` reads --
    own copy, matching tests/test_xas.py's builder, so the VASP half of
    the cross-backend tests below needs nothing from that file."""
    energies = np.linspace(31800.0, 31850.0, npts)
    imag = 0.5 + 0.4 * np.sin((energies - 31810.0) / 8.0)
    lines = [
        " frequency dependent      IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects)",
        "------------------------------------------------------",
        "    E(ev)      X         Y         Z         XY        YZ        ZX",
    ]
    lines += [f"  {e:.4f}   {y:.4f}   {y:.4f}   {y:.4f}   0.0000   0.0000   0.0000" for e, y in zip(energies, imag)]
    lines += [
        "------------------------------------------------------",
        " frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, no local field effects)",
        "    E(ev)      X         Y         Z         XY        YZ        ZX",
    ]
    lines += [f"  {e:.4f}   1.0000   1.0000   1.0000   0.0000   0.0000   0.0000" for e in energies]
    lines.append("------------------------------------------------------")
    path.write_text("\n".join(lines) + "\n")


def _run_fake_feff(xas_dir: Path) -> None:
    for site_dir in sorted(p for p in xas_dir.iterdir() if p.is_dir()):
        _write_fake_xmu(site_dir)


def test_feff_round_trip(vcd, tmp_path):
    out = tmp_path / "xas"
    info = generate_xas_calculation(vcd, None, "Te", out, edge="K", backend="feff", cluster_radius=5.0)

    assert info["backend"] == "feff"
    # NBANDS is a VASP concept; it must not appear in a FEFF result.
    assert "nbands" not in info
    assert (out / "xas_manifest.yaml").exists()
    site_dirs = sorted(p.name for p in out.iterdir() if p.is_dir())
    assert site_dirs, "no site directories written"
    for name in site_dirs:
        assert (out / name / "feff.inp").exists()
        # No VASP inputs anywhere in a FEFF directory.
        assert not (out / name / "INCAR").exists()
        assert not (out / name / "POTCAR").exists()
        assert not (out / name / "KPOINTS").exists()

    _run_fake_feff(out)
    result = parse_xas_calculation(out)

    assert set(result["sites"]) == {e["site_index"] for e in info["entries"]}
    total = result["total"]
    assert total.kind == "xas"
    assert total.units == "eV"
    assert total.is_stick is False  # a dense curve, as for the VASP backend
    assert total.metadata["backend"] == "feff"
    assert np.all(np.isfinite(total.intensities))


def test_feff_manifest_records_the_backend_and_its_physical_choices(vcd, tmp_path):
    out = tmp_path / "xas"
    generate_xas_calculation(
        vcd, None, "Te", out, edge="K", backend="feff",
        cluster_radius=6.0, corehole="RPA", scf_radius=4.0, feff_spectrum="EXAFS",
    )
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]

    assert provenance["backend"] == "feff"
    assert provenance["cluster_radius"] == 6.0
    assert provenance["corehole"] == "RPA"
    assert provenance["scf_radius"] == 4.0
    assert provenance["feff_spectrum"] == "EXAFS"
    # VASP-only keys are omitted rather than written as misleading nulls,
    # so a FEFF manifest can't be misread as a VASP run without NBANDS.
    for vasp_only in ("nbands", "vasp_binary", "cl_z", "method", "nelect_neutral"):
        assert vasp_only not in provenance


def test_feff_manifest_records_cluster_size_per_site(vcd, tmp_path):
    """The same radius pulls in a different number of atoms at different
    sites (a Te next to the vacancy has one fewer neighbour), which is why
    this is a per-entry field rather than provenance."""
    out = tmp_path / "xas"
    info = generate_xas_calculation(
        vcd, None, "Te", out, backend="feff", cluster_radius=5.0,
        defect_frac_coords=[0.0, 0.0, 0.0], max_radius=6.5,
    )
    counts = {e["site_index"]: e.get("n_cluster_atoms") for e in info["entries"] if e["is_representative"]}
    assert all(c is not None and c > 1 for c in counts.values())


def test_feff_reuses_the_shared_distance_truncation(vcd, tmp_path):
    """Item 2: site enumeration and truncation are technique-level, shared
    with the VASP backend -- far sites share one representative directory
    instead of each getting their own calculation."""
    out = tmp_path / "xas"
    info = generate_xas_calculation(
        vcd, None, "Te", out, backend="feff", cluster_radius=5.0,
        defect_frac_coords=[0.0, 0.0, 0.0], max_radius=6.5,
    )
    entries = info["entries"]
    shared = [e for e in entries if not e["is_representative"]]
    assert shared, "expected at least one truncated-out site for this fixture"
    n_dirs = len([p for p in out.iterdir() if p.is_dir()])
    assert n_dirs < len(entries)
    # Every truncated site still appears in the manifest, pointing at the
    # representative's directory.
    for entry in shared:
        assert entry["shares_dir_with"] is not None
        assert entry["dir"] is not None

    _run_fake_feff(out)
    result = parse_xas_calculation(out)
    assert set(result["sites"]) == {e["site_index"] for e in entries}


def test_feff_writes_a_charged_supercell_as_a_neutral_cluster(vcd, tmp_path):
    """pymatgen's FEFF writer refuses a Structure with a net charge, which
    a charged defect supercell carries. The cluster has no counterpart for
    it, so the inputs are written without it, with a warning, and the
    manifest records the charge that was dropped."""
    charged = vcd.copy()
    charged.set_charge(-2)
    out = tmp_path / "xas"
    with pytest.warns(UserWarning, match="net charge of -2"):
        generate_xas_calculation(
            charged, None, "Te", out, backend="feff", cluster_radius=5.0,
            defect_frac_coords=[0.0, 0.0, 0.0], max_radius=3.0,
        )
    manifest = yaml.safe_load((out / "xas_manifest.yaml").read_text())
    assert manifest["provenance"]["net_charge_dropped"] == -2.0
    assert all((out / e["dir"] / "feff.inp").exists() for e in manifest["entries"])
    assert charged.charge == -2  # the caller's structure is untouched


def test_feff_manifest_of_a_neutral_structure_records_no_dropped_charge(vcd, tmp_path):
    out = tmp_path / "xas"
    generate_xas_calculation(vcd, None, "Te", out, backend="feff", cluster_radius=5.0)
    manifest = yaml.safe_load((out / "xas_manifest.yaml").read_text())
    assert "net_charge_dropped" not in manifest["provenance"]


# --- spin: FEFF runs without it, and the manifest says so (G3) ---------


@pytest.fixture
def nfpp_like():
    """Na, Fe, P and O in one cell, with a dopant on an Fe site: the
    composition of the NFPP campaign, whose Fe is high-spin in the DFT and
    whose FEFF clusters were all run without spin."""
    structure = Structure(
        Lattice.orthorhombic(6.2, 6.9, 5.0), ["Na", "Na", "Fe", "Fe", "P", "P", "O", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.0], [0.75, 0.75, 0.5], [0.1, 0.6, 0.25],
         [0.6, 0.1, 0.75], [0.2, 0.45, 0.2], [0.7, 0.95, 0.7], [0.45, 0.2, 0.7], [0.95, 0.7, 0.2]],
    )
    structure.make_supercell([2, 2, 2])
    structure.replace(2, "Ti")
    return structure


def _spin_warnings(records) -> list[str]:
    return [str(w.message) for w in records if "without spin" in str(w.message)]


def test_every_feff_manifest_records_that_spin_is_not_treated(nfpp_like, tmp_path, recwarn):
    """FEFF is run here without a SPIN card and with zero spin amplitudes
    on POTENTIALS, whatever the source calculation did. The manifest says
    so, and says what is known about the source -- nothing, for a bare
    structure, which is not grounds for a warning."""
    out = tmp_path / "xas"
    generate_xas_calculation(nfpp_like, None, "Ti", out, backend="feff", cluster_radius=4.0)
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["spin_treatment"] == "none"
    assert provenance["source_magnetism"] == "unknown"
    assert "SPIN" not in (out / "site-002" / "PARAMETERS").read_text()
    assert not _spin_warnings(recwarn)


def test_a_magnetic_source_warns_that_feff_runs_without_spin(nfpp_like, tmp_path):
    out = tmp_path / "xas"
    reason = "the source calculation set ISPIN=2 with non-zero MAGMOM"
    with pytest.warns(UserWarning, match="without spin") as caught:
        generate_xas_calculation(
            nfpp_like, None, "Ti", out, backend="feff", cluster_radius=4.0,
            source_magnetism=("magnetic", reason),
        )
    (message,) = _spin_warnings(caught)
    assert reason in message and "spin_treatment" in message
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["spin_treatment"] == "none"
    assert provenance["source_magnetism"] == "magnetic"
    assert provenance["source_magnetism_why"] == reason


def test_moments_on_the_structure_count_as_a_magnetic_source(nfpp_like, tmp_path):
    """A structure read with its moments (an OUTCAR's, a Materials Project
    entry's) says the source was magnetic without an INCAR to ask."""
    moments = [4.3 if site.specie.symbol == "Fe" else 0.0 for site in nfpp_like]
    nfpp_like.add_site_property("magmom", moments)
    out = tmp_path / "xas"
    with pytest.warns(UserWarning, match="without spin"):
        generate_xas_calculation(nfpp_like, None, "Ti", out, backend="feff", cluster_radius=4.0)
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["source_magnetism"] == "magnetic"
    assert "magmom" in provenance["source_magnetism_why"]


def test_a_non_magnetic_source_does_not_warn_about_spin(nfpp_like, tmp_path, recwarn):
    out = tmp_path / "xas"
    generate_xas_calculation(
        nfpp_like, None, "Ti", out, backend="feff", cluster_radius=4.0,
        source_magnetism=("non_magnetic", "the source calculation set ISPIN=1"),
    )
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert (provenance["spin_treatment"], provenance["source_magnetism"]) == ("none", "non_magnetic")
    assert not _spin_warnings(recwarn)


def test_a_spin_card_of_the_users_is_recorded_with_what_it_lacks(nfpp_like, tmp_path):
    """SPIN can be set with feff_tags, but the POTENTIALS card written
    here has a spin amplitude of zero on every potential, so the record
    names both, and the magnetic source still warns."""
    out = tmp_path / "xas"
    with pytest.warns(UserWarning, match="without spin"):
        generate_xas_calculation(
            nfpp_like, None, "Ti", out, backend="feff", cluster_radius=4.0,
            feff_tags={"SPIN": "2"}, source_magnetism=("magnetic", "ISPIN=2 with non-zero MAGMOM"),
        )
    provenance = yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["spin_treatment"].startswith("SPIN 2")
    assert "spinph" in provenance["spin_treatment"]


def test_parsed_feff_spectra_carry_the_spin_record(vcd, tmp_path):
    out = tmp_path / "xas"
    result = generate_xas_calculation(vcd, None, "Te", out, backend="feff", cluster_radius=5.0)
    for entry in result["entries"]:
        if entry["is_representative"]:
            _write_fake_xmu(out / entry["dir"])
    parsed = parse_xas_calculation(out)
    assert parsed["total"].metadata["spin_treatment"] == "none"
    assert all(s.metadata["spin_treatment"] == "none" for s in parsed["sites"].values())


def test_the_other_backends_refuse_source_magnetism(vcd, tmp_path, fake_potcar):
    """It is the FEFF route's record: VASP inherits ISPIN and MAGMOM
    through its INCAR instead."""
    with pytest.raises(ValueError, match="does not use source_magnetism"):
        generate_xas_calculation(
            vcd, fake_potcar, "Te", tmp_path / "xas", backend="vasp",
            source_magnetism=("magnetic", "ISPIN=2"),
        )


def test_defect_coords_without_a_radius_says_what_to_add(vcd, tmp_path):
    with pytest.raises(ValueError, match=r"Add max_radius \(CLI: --max-radius\)"):
        generate_xas_calculation(
            vcd, None, "Te", tmp_path / "xas", backend="feff",
            defect_frac_coords=[0.0, 0.0, 0.0],
        )


def test_multiplicity_weighting_is_shared_with_the_vasp_backend(vcd, tmp_path):
    """Item 3: the weighted total uses the same code path as VASP -- with
    one identical spectrum per site, the multiplicity-weighted mean is
    that spectrum, whatever the weights are."""
    out = tmp_path / "xas"
    generate_xas_calculation(vcd, None, "Te", out, backend="feff", cluster_radius=5.0)
    _run_fake_feff(out)  # identical xmu.dat in every site directory

    result = parse_xas_calculation(out)
    any_site = result["sites"][sorted(result["sites"])[0]]
    np.testing.assert_allclose(result["total"].intensities, any_site.intensities)
    assert result["total"].metadata["total_multiplicity"] == sum(
        s.metadata["multiplicity"] for s in result["sites"].values()
    )


# ---------------------------------------------------------------------------
# Alignment: the one place the two backends deliberately differ
# ---------------------------------------------------------------------------


def test_feff_spectra_are_stamped_aligned_and_do_not_warn(vcd, tmp_path, recwarn):
    out = tmp_path / "xas"
    generate_xas_calculation(vcd, None, "Te", out, backend="feff", cluster_radius=5.0)
    _run_fake_feff(out)
    result = parse_xas_calculation(out)

    total = result["total"]
    assert total.metadata["aligned"] is True
    assert total.metadata["alignment_method"] == "feff_absolute"
    assert "shift" in total.metadata["alignment_note"]

    # require_aligned is unchanged; it simply has nothing to complain
    # about for a spectrum on an absolute energy scale.
    require_aligned({"defect": total}, "test")
    assert [w for w in recwarn.list if "without a recorded energy alignment" in str(w.message)] == []


def test_vasp_spectra_still_warn_when_unaligned(tmp_path):
    """Non-regression: FEFF's alignment stamp must not have leaked into
    the VASP path, whose spectra genuinely are not comparable unaligned."""
    from doped_spectra.core import Spectrum

    unaligned = Spectrum(
        positions=[1.0, 2.0], intensities=[1.0, 1.0], kind="xas", units="eV",
        is_stick=False, metadata={"aligned": False},
    )
    with pytest.warns(UserWarning, match="without a recorded energy alignment"):
        require_aligned({"defect": unaligned}, "test")


# ---------------------------------------------------------------------------
# Cross-backend argument hygiene + VASP non-regression
# ---------------------------------------------------------------------------


def test_feff_backend_rejects_a_potcar(vcd, tmp_path):
    with pytest.raises(ValueError, match="does not take a potcar_path"):
        generate_xas_calculation(vcd, tmp_path / "POTCAR", "Te", tmp_path / "xas", backend="feff")


@pytest.mark.parametrize(
    "vasp_only_kwargs",
    [{"nbands": 500}, {"cl_z": 0.5}, {"method": "fch"}, {"incar_settings": {"ENCUT": 500}}],
)
def test_feff_backend_rejects_vasp_only_arguments(vcd, tmp_path, vasp_only_kwargs):
    with pytest.raises(ValueError, match="does not use"):
        generate_xas_calculation(
            vcd, None, "Te", tmp_path / "xas", backend="feff", **vasp_only_kwargs
        )


@pytest.mark.parametrize(
    "feff_only_kwargs",
    [{"cluster_radius": 5.0}, {"corehole": "RPA"}, {"scf_radius": 4.0}, {"feff_spectrum": "EXAFS"},
     {"feff_site_scf": {32: "linear"}}],
)
def test_vasp_backend_rejects_feff_only_arguments(vcd, tmp_path, fake_potcar, feff_only_kwargs):
    with pytest.raises(ValueError, match="does not use"):
        generate_xas_calculation(
            vcd, fake_potcar, "Te", tmp_path / "xas", **feff_only_kwargs
        )


def test_unknown_backend_is_rejected(vcd, tmp_path):
    with pytest.raises(ValueError, match="backend must be"):
        generate_xas_calculation(vcd, None, "Te", tmp_path / "xas", backend="ocean")


def test_vasp_backend_still_requires_a_potcar(vcd, tmp_path):
    with pytest.raises(ValueError, match="requires potcar_path"):
        generate_xas_calculation(vcd, None, "Te", tmp_path / "xas")


def test_real_vasp_manifest_without_a_backend_field_still_reads_as_vasp(tmp_path):
    """The committed real fixture predates the backend field entirely --
    it must keep parsing as VASP (this is why the field was added
    additively, without a schema_version bump)."""
    manifest = yaml.safe_load(_REAL_XAS_MANIFEST.read_text())
    assert "backend" not in manifest["provenance"]
    assert manifest["schema_version"] == 1

    root = tmp_path / "xas"
    (root / "site-032").mkdir(parents=True)
    (root / "xas_manifest.yaml").write_text(_REAL_XAS_MANIFEST.read_text())
    # A FEFF-shaped read would look for xmu.dat; a VASP-shaped one looks
    # for OUTCAR. Assert on *which* file it complains about, since that is
    # the observable difference between the two code paths.
    with pytest.raises(FileNotFoundError, match="OUTCAR"):
        parse_xas_calculation(root)


def test_manifest_recording_an_unknown_backend_fails_clearly(tmp_path):
    root = tmp_path / "xas"
    root.mkdir()
    (root / "xas_manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "provenance": {"backend": "ocean", "absorber_species": "Te", "edge": "K"},
                "entries": [],
            }
        )
    )
    with pytest.raises(ValueError, match="records backend='ocean'"):
        parse_xas_calculation(root)


def test_cli_feff_round_trip_autodetects_the_backend_on_parse(vcd, tmp_path):
    """Item 5: `spec xas setup --backend feff` -> (FEFF) -> `spec xas
    parse` with no --backend flag, since the manifest carries it."""
    from doped_spectra import cli

    contcar = tmp_path / "CONTCAR"
    vcd.to(filename=str(contcar), fmt="poscar")
    out = tmp_path / "xas"

    rc = cli.main(
        [
            "xas", "setup", "--structure", str(contcar), "--absorber-species", "Te",
            "--backend", "feff", "--cluster-radius", "5.0", "--output-dir", str(out),
        ]
    )
    assert rc == 0

    _run_fake_feff(out)

    spectrum_json = tmp_path / "xas_spectrum.json"
    rc = cli.main(["xas", "parse", "--dir", str(out), "--output", str(spectrum_json)])
    assert rc == 0

    import json

    data = json.loads(spectrum_json.read_text())
    assert data["kind"] == "xas"
    assert data["units"] == "eV"
    assert data["is_stick"] is False
    assert data["metadata"]["backend"] == "feff"
    assert data["metadata"]["aligned"] is True


# ---------------------------------------------------------------------------
# Regression: `dir: null` for a truncated-out site, and the `spec xas plot
# --bulk` comparison that tripped over it
# ---------------------------------------------------------------------------


def _vacancy_at(cdte, site_index):
    """A 2x2x2 supercell with ``site_index`` removed, plus the fractional
    coordinates it used to sit at."""
    structure = cdte.copy()
    structure.make_supercell([2, 2, 2])
    coords = [float(c) for c in structure[site_index].frac_coords]
    structure.remove_sites([site_index])
    return structure, coords


@pytest.mark.parametrize("backend_kwargs", [{"backend": "feff", "cluster_radius": 4.0}, {"backend": "vasp"}])
def test_truncated_site_ordered_before_its_representative_gets_a_dir(
    cdte, fake_potcar, tmp_path, backend_kwargs
):
    """Regression, both backends: the representative is the highest
    -*multiplicity* far site, not the lowest-indexed one, so a far site
    could be written into the manifest before the representative's
    directory existed -- recording ``dir: null``, which parse then hit as
    ``root / None`` ("unsupported operand type(s) for /: 'PosixPath' and
    'NoneType'").

    This exact configuration (vacancy at site 3, max_radius=3.0) produces
    far sites [31, 32, 34] with multiplicities 4/12/12: site 31 is built
    first, the representative is 32.
    """
    structure, coords = _vacancy_at(cdte, 3)
    kwargs = dict(backend_kwargs)
    potcar = None if kwargs.get("backend") == "feff" else fake_potcar

    info = generate_xas_calculation(
        structure, potcar, "Te", tmp_path / "xas",
        defect_frac_coords=coords, max_radius=3.0, **kwargs
    )

    assert [e for e in info["entries"] if not e["is_representative"]], (
        "fixture no longer truncates anything -- this regression needs a shared representative"
    )
    assert all(e["dir"] is not None for e in info["entries"])
    # And every recorded directory actually exists on disk.
    for entry in info["entries"]:
        assert (tmp_path / "xas" / entry["dir"]).is_dir()


def test_parse_explains_a_manifest_with_a_null_dir(tmp_path):
    """Directories written by the buggy version are still on people's
    disks: parse must say what happened, not raise a bare TypeError."""
    root = tmp_path / "xas"
    root.mkdir()
    (root / "xas_manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "provenance": {"backend": "feff", "absorber_species": "Te", "edge": "K"},
                "entries": [
                    {
                        "site_index": 31, "species": "Te", "multiplicity": 4, "dir": None,
                        "is_representative": False, "shares_dir_with": 32,
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="no directory recorded for site"):
        parse_xas_calculation(root)


@pytest.mark.parametrize("backend", ["feff", "vasp"])
def test_cli_plot_bulk_comparison_on_both_backends(cdte, fake_potcar, tmp_path, backend, monkeypatch):
    """`spec xas plot --input defect.json --bulk bulk.json` end to end:
    the reported failure. Runs on both backends, since the manifest bug
    behind it was backend-independent."""
    import matplotlib

    matplotlib.use("Agg")
    from doped_spectra import cli

    defect_structure, coords = _vacancy_at(cdte, 3)
    common = {"cluster_radius": 4.0} if backend == "feff" else {}
    potcar = None if backend == "feff" else fake_potcar

    # bulk: no defect coords recorded at all; defect: truncated, which is
    # what produced a shared representative (and the null dir).
    generate_xas_calculation(cdte, potcar, "Te", tmp_path / "bulk", backend=backend, **common)
    generate_xas_calculation(
        defect_structure, potcar, "Te", tmp_path / "defect", backend=backend,
        defect_frac_coords=coords, max_radius=3.0, **common
    )

    for run in ("bulk", "defect"):
        for site_dir in sorted(p for p in (tmp_path / run).iterdir() if p.is_dir()):
            if backend == "feff":
                _write_fake_xmu(site_dir)
            else:
                _write_fake_dielectric_outcar(site_dir / "OUTCAR")
        assert cli.main(["xas", "parse", "--dir", str(tmp_path / run),
                         "--output", str(tmp_path / f"{run}.json")]) == 0

    rc = cli.main(
        [
            "xas", "plot", "--input", str(tmp_path / "defect.json"),
            "--bulk", str(tmp_path / "bulk.json"), "--output", str(tmp_path / "cmp.png"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cmp.png").exists()


# ---------------------------------------------------------------------------
# Legend labels (bug 2): what the manifest recorded, not a blanket "defect"
# ---------------------------------------------------------------------------


def _labels_of_last_figure():
    import matplotlib.pyplot as plt

    legend = plt.gcf().axes[0].get_legend()
    return [text.get_text() for text in legend.get_texts()]


def test_bulk_only_plot_is_not_labelled_defect(cdte, tmp_path):
    """A bulk calculation (no defect_frac_coords, no max_radius in the
    manifest) used to be labelled "defect" in the legend -- straight into
    a figure caption."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from doped_spectra import cli

    generate_xas_calculation(cdte, None, "Te", tmp_path / "bulk", backend="feff", cluster_radius=4.0)
    for site_dir in sorted(p for p in (tmp_path / "bulk").iterdir() if p.is_dir()):
        _write_fake_xmu(site_dir)
    cli.main(["xas", "parse", "--dir", str(tmp_path / "bulk"), "--output", str(tmp_path / "bulk.json")])

    plt.close("all")
    assert cli.main(["xas", "plot", "--input", str(tmp_path / "bulk.json"),
                     "--output", str(tmp_path / "bulk.png")]) == 0
    labels = _labels_of_last_figure()
    assert "defect" not in labels
    # ... and what it says instead is true and useful: the absorber/edge
    # the manifest does know.
    assert labels == ["Te K"]


def test_defect_plot_is_still_labelled_defect(cdte, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from doped_spectra import cli

    structure, coords = _vacancy_at(cdte, 3)
    generate_xas_calculation(
        structure, None, "Te", tmp_path / "defect", backend="feff", cluster_radius=4.0,
        defect_frac_coords=coords, max_radius=3.0,
    )
    for site_dir in sorted(p for p in (tmp_path / "defect").iterdir() if p.is_dir()):
        _write_fake_xmu(site_dir)
    cli.main(["xas", "parse", "--dir", str(tmp_path / "defect"), "--output", str(tmp_path / "d.json")])

    plt.close("all")
    assert cli.main(["xas", "plot", "--input", str(tmp_path / "d.json"),
                     "--output", str(tmp_path / "d.png")]) == 0
    assert _labels_of_last_figure() == ["defect"]


def test_labels_are_overridable_for_a_publication_figure(cdte, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from doped_spectra import cli

    structure, coords = _vacancy_at(cdte, 3)
    generate_xas_calculation(cdte, None, "Te", tmp_path / "bulk", backend="feff", cluster_radius=4.0)
    generate_xas_calculation(
        structure, None, "Te", tmp_path / "defect", backend="feff", cluster_radius=4.0,
        defect_frac_coords=coords, max_radius=3.0,
    )
    for run in ("bulk", "defect"):
        for site_dir in sorted(p for p in (tmp_path / run).iterdir() if p.is_dir()):
            _write_fake_xmu(site_dir)
        cli.main(["xas", "parse", "--dir", str(tmp_path / run), "--output", str(tmp_path / f"{run}.json")])

    plt.close("all")
    rc = cli.main(
        [
            "xas", "plot", "--input", str(tmp_path / "defect.json"),
            "--bulk", str(tmp_path / "bulk.json"),
            "--label", "v$_{Cd}^0$", "--bulk-label", "CdTe bulk",
            "--output", str(tmp_path / "pub.png"),
        ]
    )
    assert rc == 0
    assert sorted(_labels_of_last_figure()) == sorted(["CdTe bulk", "v$_{Cd}^0$"])


def test_two_bulk_spectra_keep_two_distinct_traces(cdte, tmp_path):
    """Both sides deriving the same default label would collapse the two
    traces into one dict key -- the second silently replacing the first."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from doped_spectra import cli

    generate_xas_calculation(cdte, None, "Te", tmp_path / "bulk", backend="feff", cluster_radius=4.0)
    for site_dir in sorted(p for p in (tmp_path / "bulk").iterdir() if p.is_dir()):
        _write_fake_xmu(site_dir)
    cli.main(["xas", "parse", "--dir", str(tmp_path / "bulk"), "--output", str(tmp_path / "b.json")])

    plt.close("all")
    rc = cli.main(["xas", "plot", "--input", str(tmp_path / "b.json"), "--bulk", str(tmp_path / "b.json"),
                   "--output", str(tmp_path / "two.png")])
    assert rc == 0
    assert len(_labels_of_last_figure()) == 2


def test_corehole_choices_match_what_feff_accepts():
    # NONE/RPA/FSR are FEFF's own accepted values (rdinp.f90), NOHOLE is
    # this package's alias for NONE.
    assert set(COREHOLE_CHOICES) == {"FSR", "RPA", "NONE", "NOHOLE"}


def test_a_feff_setup_writes_its_cell_and_its_spectra_can_be_summed(cdte, vcd, tmp_path):
    """The sample sum reads each calculation's cell beside its manifest
    (sample.xas_excess). A FEFF setup wrote none -- its site directories
    hold clusters -- so a FEFF bulk and defect could not be summed at all
    ("no vasprun.xml"; found on the NFPP FEFF campaign, 2026-11-03). The
    cell is written as the manifest's poscar_sha256 was taken."""
    import hashlib

    import yaml

    from doped_spectra import sample

    bulk = cdte.copy()
    bulk.make_supercell([2, 2, 2])
    bulk_dir, defect_dir = tmp_path / "bulk", tmp_path / "defect"
    generate_xas_calculation(bulk, None, "Te", bulk_dir, edge="K", backend="feff", cluster_radius=5.0)
    vacancy = [float(x) for x in bulk[0].frac_coords]  # the site the vcd fixture removed
    generate_xas_calculation(vcd, None, "Te", defect_dir, edge="K", backend="feff", cluster_radius=5.0,
                             defect_frac_coords=vacancy, max_radius=5.0)
    for directory in (bulk_dir, defect_dir):
        manifest = yaml.safe_load((directory / "xas_manifest.yaml").read_text())
        written = hashlib.sha256((directory / "POSCAR").read_text().encode()).hexdigest()
        assert written == manifest["provenance"]["poscar_sha256"]
        _run_fake_feff(directory)  # the same xmu.dat at every site

    excess, per_absorber = sample.xas_excess(defect_dir, bulk_dir, radius=5.0)
    assert excess.metadata["absorbers_within_radius"] == 4  # v_Cd's four Te neighbours
    assert np.abs(excess.intensities).max() == pytest.approx(0.0, abs=1e-30)  # identical spectra, no excess
    assert np.all(np.isfinite(per_absorber.intensities))


def test_a_feff_sum_past_the_setup_radius_is_refused(tmp_path):
    """End to end, from FEFF setups: a Te vacancy set up with max_radius
    4.5 A in a bulk whose Te are two inequivalent sites. Summed within that
    radius it goes through; summed at 9 A, absorbers at 7.07 and 8.28 A
    would read the far-site calculation, which may be the other bulk site,
    so it is refused rather than counted against their own bulk sites."""
    from doped_spectra import sample

    cell = Structure(Lattice.orthorhombic(5.0, 5.0, 7.0), ["Te", "Te", "Cd"],
                     [[0, 0, 0], [0.5, 0.5, 0.35], [0, 0, 0.5]])
    bulk = cell * (3, 3, 1)
    vacancy = [float(x) for x in bulk[0].frac_coords]
    defect = bulk.copy()
    defect.remove_sites([0])
    bulk_dir, defect_dir = tmp_path / "bulk", tmp_path / "defect"
    generate_xas_calculation(bulk, None, "Te", bulk_dir, edge="K", backend="feff", cluster_radius=4.0)
    generate_xas_calculation(defect, None, "Te", defect_dir, edge="K", backend="feff", cluster_radius=4.0,
                             defect_frac_coords=vacancy, max_radius=4.5)
    for directory in (bulk_dir, defect_dir):
        _run_fake_feff(directory)

    excess, _ = sample.xas_excess(defect_dir, bulk_dir, radius=4.5)
    assert excess.metadata["referenced_to"] == "each absorber's own bulk site"
    with pytest.raises(ValueError, match=r"within R = 9 A of the defect have no calculation of their own.*"
                                         r"below 7\.07 A, or set the defect up again with --max-radius 9"):
        sample.xas_excess(defect_dir, bulk_dir, radius=9.0)


def test_feff_folders_sum_site_by_site_against_their_own_bulk_sites(tmp_path):
    """End to end, from FEFF setups: a bulk whose Te are two inequivalent
    sites, and a Te vacancy in it. With the same spectrum at every site, an
    absorber unchanged from its own bulk site adds nothing, and the vacancy
    takes one absorber's spectrum away: the excess is exactly minus one
    spectrum per defect, where the bulk's mean gave zero."""
    from doped_spectra import sample

    cell = Structure(Lattice.orthorhombic(5.0, 5.0, 7.0), ["Te", "Te", "Cd"],
                     [[0, 0, 0], [0.5, 0.5, 0.35], [0, 0, 0.5]])
    bulk = cell * (2, 1, 1)  # Te sites {0, 1} and {2, 3}
    vacancy = [float(x) for x in bulk[1].frac_coords]
    defect = bulk.copy()
    defect.remove_sites([1])
    bulk_dir, defect_dir = tmp_path / "bulk", tmp_path / "defect"
    generate_xas_calculation(bulk, None, "Te", bulk_dir, edge="K", backend="feff", cluster_radius=4.0)
    generate_xas_calculation(defect, None, "Te", defect_dir, edge="K", backend="feff", cluster_radius=4.0,
                             defect_frac_coords=vacancy, max_radius=6.0)
    for directory in (bulk_dir, defect_dir):
        _run_fake_feff(directory)

    excess, per_absorber = sample.xas_excess(defect_dir, bulk_dir, radius=6.0)
    density = excess.metadata["absorber_density_cm-3"]
    assert excess.metadata["referenced_to"] == "each absorber's own bulk site"
    assert excess.metadata["absorbers_within_radius"] == 3 and excess.metadata["removed_per_defect"] == 1
    assert excess.metadata["pairing"]["removed"] == [1]
    assert excess.intensities * density == pytest.approx(-per_absorber.intensities, abs=1e-12)


# ---------------------------------------------------------------------------
# SCF convergence, from FEFF's log (backends/feff.py, "Did the SCF converge?")
# ---------------------------------------------------------------------------

# How FEFF10's potentials module ends its SCF loop (src/POT/potsub.f90),
# with what it writes just before.
_SCF_ENDINGS = {
    "converged": [
        "Electronic configuration", "  type     l     N_el", "     0     0    0.502",
        "Charge transfer:  type  charge ", "        0   -0.123", "Convergence reached in   22 iterations.",
        "Done with module: potentials.",
    ],
    "ran_out": [":WARNING Convergence not reached; ran out of iterations.", "Done with module: potentials."],
    "bad_counts": [
        "Found bad counts.", "  Occupation number in getorb is     6.000",
        "Core-valence separation energy:  ecv=   -61.500 eV", "Bad counts found repeatedly - pot will exit now.",
    ],
}
_RAN_OUT = ":WARNING Convergence not reached; ran out of iterations."
_GAVE_UP = "Bad counts found repeatedly - pot will exit now."


def _scf_lines(ending: str, distances=(0.83, 0.0102, 0.0008)) -> list[str]:
    lines = ["Core-valence separation energy:  ecv=   -55.500 eV",
             "Initial Fermi level:              mu=     3.974 eV"]
    for iteration, distance in enumerate(distances, 1):
        lines += [f"     SCF ITERATION NUMBER{iteration:3d}",
                  f"New Fermi level:    mu=  -6.984 eV  Charge distance={distance:8.4f} "
                  f"(partial c.d.={distance / 4:8.4f})"]
    return lines + _SCF_ENDINGS[ending]


def _write_fake_feff_log(site_dir: Path, ending: str, name: str = "feff.log") -> None:
    """The SCF part of a FEFF10 log, ending ``"converged"``, ``"ran_out"``
    or ``"bad_counts"``, in FEFF's own words."""
    (site_dir / name).write_text("\n".join(_scf_lines(ending)) + "\n")


def _feff_setup(vcd, tmp_path, ending: str = "converged", **kwargs) -> tuple[Path, list[Path]]:
    """A FEFF setup with a spectrum and a log ending ``ending`` at every site."""
    out = tmp_path / "xas"
    generate_xas_calculation(vcd, None, "Te", out, edge="K", backend="feff", cluster_radius=5.0, **kwargs)
    _run_fake_feff(out)
    sites = sorted(p for p in out.iterdir() if p.is_dir())
    for site_dir in sites:
        _write_fake_feff_log(site_dir, ending)
    return out, sites


def test_a_converged_feff_scf_is_read_and_recorded(vcd, tmp_path):
    out, sites = _feff_setup(vcd, tmp_path)
    result = parse_xas_calculation(out)
    assert {s.metadata["feff_scf"] for s in result["sites"].values()} == {"converged"}
    assert result["total"].metadata["feff_scf"] == "converged"
    assert "scf_convergence" not in result["total"].metadata


def test_a_feff_scf_that_ran_out_of_iterations_is_refused(vcd, tmp_path):
    """FEFF writes xmu.dat after ":WARNING Convergence not reached" and
    exits 0 (NFPP Ti_Fe_C1_O2.04_+1/P/site-071, parsed and summed before
    this check); only its log says so."""
    out, sites = _feff_setup(vcd, tmp_path)
    _write_fake_feff_log(sites[0], "ran_out")
    with pytest.raises(ValueError) as refused:
        parse_xas_calculation(out)
    message = str(refused.value)
    assert f"did not converge in 1 of {len(sites)} FEFF sites" in message
    assert f"{sites[0]}: FEFF's SCF ran out of iterations, last charge distance 0.0008" in message
    assert f'(feff.log: "{_RAN_OUT}")' in message
    assert "allow_unconverged=True" in message and "--allow-unconverged" in message


def test_allow_unconverged_reads_the_feff_site_warns_and_records_it(vcd, tmp_path):
    out, sites = _feff_setup(vcd, tmp_path)
    _write_fake_feff_log(sites[0], "ran_out")
    with pytest.warns(UnconvergedScfWarning, match=f"{sites[0].name}: FEFF's SCF ran out of iterations"):
        result = parse_xas_calculation(out, allow_unconverged=True)

    total = result["total"]
    record = total.metadata["scf_convergence"]
    assert record["allow_unconverged"] is True
    assert record["unconverged"] == [{
        "run": str(sites[0]), "source": "feff.log", "code": "FEFF", "outcome": "ran_out_of_iterations",
        "line": _RAN_OUT, "last_charge_distance": 0.0008,
    }]
    assert total.metadata["feff_scf"] == {
        "ran_out_of_iterations": [sites[0].name], "converged": [s.name for s in sites[1:]],
    }
    assert {s.metadata["feff_scf"] for s in result["sites"].values()} == {"ran_out_of_iterations", "converged"}
    assert all(s.metadata["scf_convergence"] == record for s in result["sites"].values())


def test_the_cli_refuses_the_feff_site_and_allow_unconverged_records_it(vcd, tmp_path, capsys):
    import json

    from doped_spectra import cli

    out, sites = _feff_setup(vcd, tmp_path)
    _write_fake_feff_log(sites[0], "ran_out")
    output = tmp_path / "xas_spectrum.json"
    assert cli.main(["xas", "parse", "--dir", str(out), "--output", str(output)]) == 1
    assert "FEFF's SCF ran out of iterations" in capsys.readouterr().err
    assert not output.exists()

    with pytest.warns(UnconvergedScfWarning, match=sites[0].name):
        assert cli.main(["xas", "parse", "--dir", str(out), "--allow-unconverged", "--output", str(output)]) == 0
    record = json.loads(output.read_text())["metadata"]["scf_convergence"]
    assert record["allow_unconverged"] is True
    assert [(r["run"], r["outcome"]) for r in record["unconverged"]] == [(str(sites[0]), "ran_out_of_iterations")]


def test_an_exafs_site_that_ran_out_is_refused_too(vcd, tmp_path):
    out, sites = _feff_setup(vcd, tmp_path, ending="converged", feff_spectrum="EXAFS")
    _write_fake_feff_log(sites[-1], "ran_out")
    with pytest.raises(ValueError, match=rf"{sites[-1].name}: FEFF's SCF ran out of iterations"):
        parse_xas_calculation(out)
    with pytest.warns(UnconvergedScfWarning):
        total = parse_xas_calculation(out, allow_unconverged=True)["total"]
    assert total.kind == "exafs" and total.metadata["chi_source"] == "xmu.dat"
    assert total.metadata["feff_scf"]["ran_out_of_iterations"] == [sites[-1].name]


def test_a_site_whose_feff_scf_gave_up_names_feffs_reason(vcd, tmp_path):
    """FEFF exits 0 after "Bad counts found repeatedly" with no pot.bin and
    no xmu.dat (22 sites of the NFPP campaign). The error says that, not
    "run FEFF first"; allow_unconverged has nothing to read."""
    out, sites = _feff_setup(vcd, tmp_path)
    _write_fake_feff_log(sites[0], "bad_counts")
    (sites[0] / "xmu.dat").unlink()

    for allow in (False, True):
        with pytest.raises(FileNotFoundError) as missing:
            parse_xas_calculation(out, allow_unconverged=allow)
        message = str(missing.value)
        assert f'FEFF ran here, but its SCF gave up (feff.log: "{_GAVE_UP}")' in message
        assert "run FEFF in this directory first" not in message
    with pytest.raises(FileNotFoundError, match="Bad counts found repeatedly"):
        read_xmu_spectrum(sites[0])

    (sites[0] / "feff.log").unlink()  # no log: nothing to say but the old advice
    with pytest.raises(FileNotFoundError, match="run FEFF in this directory first"):
        parse_xas_calculation(out)


def test_a_spectrum_beside_a_log_that_gave_up_is_refused(vcd, tmp_path):
    """FEFF wrote no potentials in the run that log describes, so an
    xmu.dat there is left from another run."""
    out, sites = _feff_setup(vcd, tmp_path)
    _write_fake_feff_log(sites[0], "bad_counts")
    with pytest.raises(ValueError, match=rf"{sites[0].name}: FEFF's SCF gave up, so the spectrum here is not "
                                         r"from this log's run"):
        parse_xas_calculation(out)


def test_a_feff_site_without_a_log_is_read_and_marked_not_checked(vcd, tmp_path):
    """Hand-made folders and test fixtures have no log: read as before, as a
    VASP directory with no OSZICAR/OUTCAR/vasprun.xml is, and marked."""
    out = tmp_path / "xas"
    generate_xas_calculation(vcd, None, "Te", out, edge="K", backend="feff", cluster_radius=5.0)
    _run_fake_feff(out)
    result = parse_xas_calculation(out)
    assert {s.metadata["feff_scf"] for s in result["sites"].values()} == {"not_checked"}
    assert result["total"].metadata["feff_scf"] == "not_checked"
    assert "scf_convergence" not in result["total"].metadata


def test_feffs_own_log1_dat_is_read_when_there_is_no_feff_log(vcd, tmp_path):
    out, sites = _feff_setup(vcd, tmp_path)
    (sites[0] / "feff.log").unlink()
    _write_fake_feff_log(sites[0], "ran_out", name="log1.dat")
    with pytest.raises(ValueError, match=r'\(log1\.dat: ":WARNING Convergence not reached'):
        parse_xas_calculation(out)


def test_the_last_scf_ending_in_the_log_decides(tmp_path):
    """FEFF can run its SCF more than once (a ramped SCF radius); the last
    run made the potentials."""
    (tmp_path / "feff.log").write_text("\n".join(_scf_lines("ran_out") + _scf_lines("converged", (0.5, 0.0001))))
    check = feff_scf_check(tmp_path)
    assert (check.outcome, check.log, check.charge_distance) == ("converged", "feff.log", 0.0001)
    assert check.line == "Convergence reached in   22 iterations."

    (tmp_path / "feff.log").write_text("\n".join(_scf_lines("converged") + _scf_lines("ran_out", (0.5, 0.02))))
    check = feff_scf_check(tmp_path)
    assert (check.outcome, check.charge_distance) == ("ran_out_of_iterations", 0.02)

    # A log with no SCF ending (no SCF card, or cut short) defers to FEFF's
    # own log1.dat; with neither, the site is not checked.
    (tmp_path / "feff.log").write_text("Calculating atomic potentials ...\n")
    assert feff_scf_check(tmp_path).outcome == "not_checked"
    _write_fake_feff_log(tmp_path, "bad_counts", name="log1.dat")
    check = feff_scf_check(tmp_path)
    assert (check.outcome, check.log, check.line) == ("bad_counts", "log1.dat", _GAVE_UP)


def test_an_overflowing_charge_distance_is_not_a_number(tmp_path):
    lines = _scf_lines("ran_out")
    lines[-3] = "New Fermi level:    mu=  -6.984 eV  Charge distance=******** (partial c.d.=  0.0002)"
    (tmp_path / "feff.log").write_text("\n".join(lines))
    check = feff_scf_check(tmp_path)
    assert check.outcome == "ran_out_of_iterations" and check.charge_distance is None
    assert "charge distance" not in check.describe()


def test_a_feff_sample_sum_refuses_an_unconverged_site_unless_allowed(tmp_path):
    """The sample sum parses inside its own scf_gate (sample.build_excesses),
    so the FEFF check reaches it: refused by default, and with the gate
    allowing, the site is listed in the sum's provenance."""
    from doped_spectra import sample

    cell = Structure(Lattice.orthorhombic(5.0, 5.0, 7.0), ["Te", "Te", "Cd"],
                     [[0, 0, 0], [0.5, 0.5, 0.35], [0, 0, 0.5]])
    bulk = cell * (2, 1, 1)
    vacancy = [float(x) for x in bulk[1].frac_coords]
    defect = bulk.copy()
    defect.remove_sites([1])
    bulk_dir, defect_dir = tmp_path / "bulk", tmp_path / "defect"
    generate_xas_calculation(bulk, None, "Te", bulk_dir, edge="K", backend="feff", cluster_radius=4.0)
    generate_xas_calculation(defect, None, "Te", defect_dir, edge="K", backend="feff", cluster_radius=4.0,
                             defect_frac_coords=vacancy, max_radius=6.0)
    for directory in (bulk_dir, defect_dir):
        _run_fake_feff(directory)
    unconverged = sorted(p for p in defect_dir.iterdir() if p.is_dir())[0]
    _write_fake_feff_log(unconverged, "ran_out")

    with pytest.raises(ValueError, match="FEFF's SCF ran out of iterations"):
        sample.xas_excess(defect_dir, bulk_dir, radius=6.0)
    with scf_gate(True) as gate:
        sample.xas_excess(defect_dir, bulk_dir, radius=6.0)
    (record,) = gate.provenance()["scf_convergence"]["unconverged"]
    assert record["run"] == str(unconverged) and record["outcome"] == "ran_out_of_iterations"


# ---------------------------------------------------------------------------
# One site's own SCF card (NFPP: 22 of 1,114 sites needed linear mixing
# before Broyden, and got it by a hand-edited feff.inp with a sidecar)
# ---------------------------------------------------------------------------

_LINEAR = "4.5 0 100 0.1 20"
_DEFAULT = "4.5 0 30 .2 1"


def _scf_card(site_dir: Path) -> str:
    return next(card for card in _cards(site_dir / "feff.inp") if card.startswith("SCF "))[4:].strip()


def _entries(out: Path) -> dict[int, dict]:
    return {e["site_index"]: e for e in yaml.safe_load((out / "xas_manifest.yaml").read_text())["entries"]}


def test_one_site_gets_its_own_scf_card_and_the_manifest_says_so(vcd, tmp_path):
    plain, own = tmp_path / "plain", tmp_path / "own"
    info = generate_xas_calculation(vcd, None, "Te", plain, backend="feff", cluster_radius=5.0)
    # Unasked, nothing changes but the record: every entry names the card
    # its feff.inp carries, the folder's.
    assert {e["scf"] for e in info["entries"]} == {_DEFAULT}
    assert not [e for e in info["entries"] if "scf_why" in e]

    first, second = sorted(_entries(plain))[:2]
    generate_xas_calculation(vcd, None, "Te", own, backend="feff", cluster_radius=5.0,
                             feff_site_scf={first: _LINEAR})
    entries = _entries(own)
    assert _scf_card(own / entries[first]["dir"]) == _LINEAR
    assert entries[first]["scf"] == _LINEAR and "feff_site_scf" in entries[first]["scf_why"]
    # Every other site is as it was, byte for byte, and the folder's card too.
    for index, entry in entries.items():
        if index == first:
            continue
        assert entry["scf"] == _DEFAULT and "scf_why" not in entry
        assert (own / entry["dir"] / "feff.inp").read_bytes() == (plain / entry["dir"] / "feff.inp").read_bytes()
    provenance = yaml.safe_load((own / "xas_manifest.yaml").read_text())["provenance"]
    assert provenance["scf"] == _DEFAULT and provenance["scf_why"] == "the input set's default"
    # The site's card wins over a folder-wide --feff-tag SCF for that site only.
    both = tmp_path / "both"
    generate_xas_calculation(vcd, None, "Te", both, backend="feff", cluster_radius=5.0,
                             feff_tags={"SCF": "5.0 0 60 0.1 2"}, feff_site_scf={first: _LINEAR})
    entries = _entries(both)
    assert _scf_card(both / entries[first]["dir"]) == _LINEAR
    assert _scf_card(both / entries[second]["dir"]) == "5.0 0 60 0.1 2" == entries[second]["scf"]


def test_linear_names_the_card_measured_in_nfpp_and_keeps_the_radius(vcd, ti_in_feo, tmp_path):
    """``"linear"``: 20 linear-mixing steps at 0.1 before Broyden, 100
    iterations, the card that converged the 22 NFPP sites that gave up on
    bad counts (jobs 61388083, 61551513). The radius stays the site's."""
    index = sorted(e["site_index"] for e in generate_xas_calculation(
        vcd, None, "Te", tmp_path / "plain", backend="feff", cluster_radius=5.0)["entries"])[0]
    for name, kwargs, card in (("default", {}, _LINEAR), ("radius", {"scf_radius": 4.0}, "4 0 100 0.1 20")):
        out = tmp_path / name
        generate_xas_calculation(vcd, None, "Te", out, backend="feff", cluster_radius=5.0,
                                 feff_site_scf={index: "linear"}, **kwargs)
        entry = _entries(out)[index]
        assert _scf_card(out / entry["dir"]) == card == entry["scf"]
        assert "linear mixing" in entry["scf_why"]
    # A transition-metal absorber's gentler Broyden card is replaced too.
    out = tmp_path / "ti"
    generate_xas_calculation(ti_in_feo, None, "Ti", out, backend="feff", cluster_radius=5.0,
                             feff_site_scf={0: " Linear "})
    assert _scf_card(out / "site-000") == _LINEAR
    assert yaml.safe_load((out / "xas_manifest.yaml").read_text())["provenance"]["scf"] == "4.5 0 100 0.05 3"


def test_a_far_site_takes_the_card_of_the_folder_it_reads(vcd, tmp_path):
    kwargs = dict(backend="feff", cluster_radius=5.0, defect_frac_coords=[0.0, 0.0, 0.0], max_radius=6.5)
    info = generate_xas_calculation(vcd, None, "Te", tmp_path / "plain", **kwargs)
    far = [e for e in info["entries"] if not e["is_representative"]]
    assert far, "fixture no longer truncates anything"
    representative = far[0]["shares_dir_with"]
    assert {e["scf"] for e in info["entries"]} == {_DEFAULT}

    out = tmp_path / "own"
    generate_xas_calculation(vcd, None, "Te", out, feff_site_scf={representative: "linear"}, **kwargs)
    entries = _entries(out)
    for entry in far:
        assert entries[entry["site_index"]]["scf"] == _LINEAR
    near = [e for e in entries.values() if e["is_representative"] and e["site_index"] != representative]
    assert near and {e["scf"] for e in near} == {_DEFAULT}

    # A far site has no input of its own to change: the error names the ones that do.
    with pytest.raises(ValueError, match=rf"site {far[0]['site_index']}\b.*no FEFF calculation of its own") as refused:
        generate_xas_calculation(vcd, None, "Te", tmp_path / "far", feff_site_scf={far[0]["site_index"]: "linear"},
                                 **kwargs)
    assert str(representative) in str(refused.value)
    assert not (tmp_path / "far").exists()


@pytest.mark.parametrize("card, problem", [
    ("4.5,0,100,0.1,20", "numbers"), ("4.5 0 100 0.1 20 7", "at most 5"), ("", "empty"), ("broyden", "numbers"),
])
def test_a_site_scf_card_feff_could_not_read_is_refused(vcd, tmp_path, card, problem):
    index = sorted(e["site_index"] for e in generate_xas_calculation(
        vcd, None, "Te", tmp_path / "plain", backend="feff", cluster_radius=5.0)["entries"])[0]
    with pytest.raises(ValueError, match=problem):
        generate_xas_calculation(vcd, None, "Te", tmp_path / "xas", backend="feff", cluster_radius=5.0,
                                 feff_site_scf={index: card})
    assert not (tmp_path / "xas").exists()


def test_a_site_that_is_not_an_absorber_cannot_be_given_a_card(vcd, tmp_path):
    cadmium = next(i for i, site in enumerate(vcd) if site.specie.symbol == "Cd")
    with pytest.raises(ValueError, match=f"site {cadmium}\\b.*no FEFF calculation of its own"):
        generate_xas_calculation(vcd, None, "Te", tmp_path / "xas", backend="feff", cluster_radius=5.0,
                                 feff_site_scf={cadmium: "linear"})


def test_each_spectrum_records_the_card_its_input_carries(vcd, tmp_path, recwarn):
    out, sites = _feff_setup(vcd, tmp_path)
    result = parse_xas_calculation(out)
    assert {s.metadata["scf_card"] for s in result["sites"].values()} == {_DEFAULT}
    assert result["total"].metadata["scf_card"] == _DEFAULT

    index = sorted(_entries(out))[0]
    out, sites = _feff_setup(vcd, tmp_path / "own", feff_site_scf={index: "linear"})
    result = parse_xas_calculation(out)
    name = _entries(out)[index]["dir"]
    assert result["sites"][index].metadata["scf_card"] == _LINEAR
    by_card = result["total"].metadata["scf_card"]
    assert by_card[_LINEAR] == [name]
    assert sorted(by_card[_DEFAULT]) == sorted(p.name for p in sites if p.name != name)
    assert not [w for w in recwarn if "SCF" in str(w.message)]


def test_a_feff_inp_edited_after_setup_warns_and_its_card_is_the_one_recorded(vcd, tmp_path):
    """What the NFPP rerun did: the failed sites' feff.inp were rewritten
    by hand, so the manifest named a card that did not run."""
    out, sites = _feff_setup(vcd, tmp_path)
    edited = sites[0] / "feff.inp"
    text = edited.read_text()
    line = next(line for line in text.splitlines() if line.startswith("SCF "))
    edited.write_text(text.replace(line, f"SCF {_LINEAR}"))

    with pytest.warns(UserWarning, match=f"{sites[0].name}/feff.inp carries SCF {_LINEAR}") as caught:
        result = parse_xas_calculation(out)
    message = next(str(w.message) for w in caught if "feff.inp carries SCF" in str(w.message))
    assert f"records {_DEFAULT}" in message and "--feff-site-scf" in message and "feff_site_scf" in message
    index = next(i for i, e in _entries(out).items() if e["dir"] == sites[0].name)
    assert result["sites"][index].metadata["scf_card"] == _LINEAR
    assert result["total"].metadata["scf_card"][_LINEAR] == [sites[0].name]


def test_an_older_manifest_and_a_card_written_another_way_do_not_warn(vcd, tmp_path, recwarn):
    out, sites = _feff_setup(vcd, tmp_path)
    manifest = yaml.safe_load((out / "xas_manifest.yaml").read_text())
    for entry in manifest["entries"]:  # as written before the per-site field
        entry.pop("scf")
    (out / "xas_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    # ".2" and "0.20" are one number to FEFF, so one card in the record.
    edited = sites[0] / "feff.inp"
    edited.write_text(edited.read_text().replace(f"SCF {_DEFAULT}", "SCF 4.50 0 30 0.20 1"))
    result = parse_xas_calculation(out)
    assert not [w for w in recwarn if "feff.inp carries SCF" in str(w.message)]
    assert {s.metadata["scf_card"] for s in result["sites"].values()} == {_DEFAULT}
    assert result["total"].metadata["scf_card"] == _DEFAULT


def test_a_card_set_on_a_folder_that_has_run_changes_that_sites_input_alone(vcd, tmp_path):
    """How a campaign uses it: parse names the sites that gave up, setup is
    run again on the same folder with their cards, and the job script runs
    the sites left without xmu.dat. The others keep their input byte for
    byte, and their spectrum."""
    out, sites = _feff_setup(vcd, tmp_path)
    inputs = {s.name: (s / "feff.inp").read_bytes() for s in sites}
    spectra = {s.name: (s / "xmu.dat").read_bytes() for s in sites}
    own = _entries(out)[32]["dir"]
    assert own == "site-032"
    generate_xas_calculation(
        vcd, None, "Te", out, edge="K", backend="feff", cluster_radius=5.0, feff_site_scf={32: "linear"}
    )
    for site in sites:
        assert (site / "xmu.dat").read_bytes() == spectra[site.name]
        assert ((site / "feff.inp").read_bytes() == inputs[site.name]) == (site.name != own)
    assert _scf_card(out / own) == _LINEAR


def test_a_site_folder_with_no_feff_inp_is_recorded_with_the_manifests_card(vcd, tmp_path, recwarn):
    """Only reachable through chi.dat: the XANES reader needs feff.inp
    beside xmu.dat. A chi.dat copied back without its input has nothing to
    compare, so the manifest's card is all there is, and that is no warning."""
    out = tmp_path / "exafs"
    generate_xas_calculation(
        vcd, None, "Te", out, backend="feff", cluster_radius=5.0, feff_spectrum="EXAFS", feff_site_scf={32: "linear"}
    )
    k = np.arange(0.0, 18.0, 0.05)
    chi = np.sin(5.6 * k) * np.exp(-0.01 * k**2)
    own = _entries(out)[32]["dir"]
    for site in sorted(p for p in out.iterdir() if p.is_dir()):
        np.savetxt(site / "chi.dat", np.column_stack([k, chi, np.abs(chi), np.zeros_like(k)]), fmt="%.6f")
        _write_fake_feff_log(site, "converged")
        (site / "feff.inp").unlink()
    result = parse_xas_calculation(out)
    assert not [w for w in recwarn if "feff.inp carries SCF" in str(w.message)]
    cards = result["total"].metadata["scf_card"]
    assert cards[_LINEAR] == [own]
    assert own not in cards[_DEFAULT] and len(cards[_DEFAULT]) == len(_entries(out)) - 1


def test_the_refusals_name_the_per_site_card(vcd, tmp_path):
    out, sites = _feff_setup(vcd, tmp_path)
    _write_fake_feff_log(sites[0], "ran_out")
    with pytest.raises(ValueError, match="--feff-site-scf"):
        parse_xas_calculation(out)
    _write_fake_feff_log(sites[0], "bad_counts")
    (sites[0] / "xmu.dat").unlink()
    with pytest.raises(FileNotFoundError, match="--feff-site-scf"):
        parse_xas_calculation(out)
