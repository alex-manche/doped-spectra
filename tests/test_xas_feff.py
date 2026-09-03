"""Tests for ``xas.py``'s FEFF backend (``backend="feff"``) and its
``_feff.py`` mechanics, alongside non-regression checks that the VASP
backend's behaviour and manifest are untouched.

No FEFF binary is needed (or available in CI): the round trip writes real
input files via ``pymatgen.io.feff``, then a **synthetic ``xmu.dat``** in
the format ``pymatgen.io.feff.outputs.Xmu`` parses (six whitespace
-separated columns plus ``#`` comment lines -- checked against that
class's own ``np.loadtxt``-based reader while writing this file, the same
strategy ``tests/test_xas.py`` uses for VASP OUTCAR blocks).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

from doped_spectra._feff import (  # noqa: E402
    COREHOLE_CHOICES,
    normalise_corehole,
    read_xmu_spectrum,
    write_feff_input,
)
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
    [{"cluster_radius": 5.0}, {"corehole": "RPA"}, {"scf_radius": 4.0}, {"feff_spectrum": "EXAFS"}],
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
    vcd.to(filename=str(contcar))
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


def test_corehole_choices_match_what_feff_accepts():
    # NONE/RPA/FSR are FEFF's own accepted values (rdinp.f90), NOHOLE is
    # this package's alias for NONE.
    assert set(COREHOLE_CHOICES) == {"FSR", "RPA", "NONE", "NOHOLE"}
