"""The paramagnetic pipeline: a parsed LHYPERFINE directory -> contact
shifts -> a Spectrum, and the CLI mode that drives it.

``tests/test_paramagnetic.py`` pins the physics (the <S_z> normalisation,
the four Curie forms). This file pins the *wiring*: that a hyperfine
directory actually reaches a spectrum file, that nothing along the way
invents a value ``paramagnetic.contact_shift`` refuses to invent, and
that the omission of the orbital term survives into the written metadata
where a later reader can see it.

The end-to-end check uses the two **real** hydrogen OUTCARs from the
<S_z> experiment (``tests/data/H_{one,two}_atom_LHYPERFINE_OUTCAR``).
They are the same physical atom in two cells that VASP normalises
differently, so a pipeline that gets the normalisation right must return
the same shift for both -- and one that drops or inverts the <S_z> factor
returns two numbers a factor of four apart.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar

import doped_spectra.nmr as nmr_module
from doped_spectra.cli import main
from doped_spectra.nmr import (
    paramagnetic_shifts,
    paramagnetic_stick_spectrum,
    parse_nmr_calculation,
)

_DATA = Path(__file__).parent / "data"
_REAL_H = _DATA / "H_one_atom_LHYPERFINE_OUTCAR"


def _ngyromag(incar) -> list[float]:
    """NGYROMAG read back from a written INCAR, as floats. pymatgen
    2025.10.7 does not know it is a list tag: it returns the raw string,
    or a single float for one species."""
    value = incar["NGYROMAG"]
    if isinstance(value, str):
        return [float(v) for v in value.split()]
    return [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)]

pytestmark = pytest.mark.skipif(
    not _REAL_H.exists(),
    reason="needs the two real hydrogen OUTCARs from the <S_z> experiment",
)

# Spin-only hydrogen: one unpaired electron, g at the free-electron value
# because for H that is what it is. Both stated rather than defaulted, as
# the conversion requires.
_H_CONVERSION = dict(
    spin=0.5,
    g_electron=2.0023193,
    temperature_k=300.0,
    include_core_polarisation=True,
    orbital_shift_ppm=0.0,
    orbital_shift_source="omitted",
)


def _hydrogen_cell(n_atoms: int) -> Structure:
    coords = [[0, 0, 0]] if n_atoms == 1 else [[0, 0, 0], [0.5, 0.5, 0.5]]
    return Structure(Lattice.cubic(10.0), ["H"] * n_atoms, coords)


def _hydrogen_directory(tmp_path: Path, n_atoms: int, *, magnetic_order="FM") -> Path:
    """A real H LHYPERFINE OUTCAR, its cell, and the manifest field the
    conversion refuses to proceed without."""
    name = "H_one_atom_LHYPERFINE_OUTCAR" if n_atoms == 1 else "H_two_atom_LHYPERFINE_OUTCAR"
    directory = tmp_path / f"h{n_atoms}"
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(_DATA / name, directory / "OUTCAR")
    Poscar(_hydrogen_cell(n_atoms)).write_file(directory / "POSCAR")
    manifest = {
        "schema_version": nmr_module._MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.nmr.generate_nmr_calculation",
            "calc_type": "hyperfine",
            "poscar_sha256": None,
            "quad_efg": None,
            "ngyromag": [42.577478461],
            "magnetic_order": magnetic_order,
            "vasp_binary": "vasp_std",
            "vasp_binary_reason": "test",
        },
    }
    with open(directory / "nmr_manifest.yaml", "w") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return directory


def _parsed(tmp_path: Path, n_atoms: int, **kwargs):
    directory = _hydrogen_directory(tmp_path, n_atoms, **kwargs)
    return parse_nmr_calculation(directory, structure=_hydrogen_cell(n_atoms))


# ---------------------------------------------------------------------------
# The end-to-end check the <S_z> experiment exists for
# ---------------------------------------------------------------------------


def test_the_two_hydrogen_cells_give_the_same_shift(tmp_path):
    """Same atom, two cells, two different VASP normalisations. A_VASP
    differs by a factor of two (1456.186 vs 728.116 MHz) and <S_z> by a
    factor of two the other way, so the shift must come out the same.

    Dropping the <S_z> factor gives two numbers a factor of two apart;
    dividing by 2<S_z> instead of multiplying by <S_z>/S gives a factor
    of four. Both are the failure this test exists to catch, and neither
    is visible in the one-atom cell alone.
    """
    one = paramagnetic_shifts(
        _parsed(tmp_path, 1), n_magnetic_centres=1, **_H_CONVERSION,
    )
    two = paramagnetic_shifts(
        _parsed(tmp_path, 2), n_magnetic_centres=2, **_H_CONVERSION,
    )
    assert one.shape == (1,) and two.shape == (2,)
    # 3.2e-5 apart in A_ion, per paramagnetic.py's own measurement.
    np.testing.assert_allclose(two, np.full(2, one[0]), rtol=1e-4)
    assert np.isfinite(one).all()


def test_the_shift_scales_as_one_over_temperature(tmp_path):
    result = _parsed(tmp_path, 1)
    warm = paramagnetic_shifts(
        result, n_magnetic_centres=1, **{**_H_CONVERSION, "temperature_k": 300.0}
    )
    hot = paramagnetic_shifts(
        result, n_magnetic_centres=1, **{**_H_CONVERSION, "temperature_k": 600.0}
    )
    np.testing.assert_allclose(warm / hot, 2.0, rtol=1e-12)


def test_s_z_cell_is_taken_from_the_calculation_not_the_caller(tmp_path):
    """<S_z> is not a modelling choice -- it is what the SCF converged to,
    and it is in the OUTCAR. Asking the user to retype it is asking them
    to get it wrong."""
    spectrum = paramagnetic_stick_spectrum(
        _parsed(tmp_path, 2), n_magnetic_centres=2, **_H_CONVERSION,
    )
    inputs = spectrum.metadata["paramagnetic"]
    assert inputs["s_z_cell"] == pytest.approx(1.0)  # total magnetisation 2.0 / 2
    assert inputs["s_z_cell_source"] == "converged total magnetisation / 2"

    # And an explicit value still wins, recorded as such.
    override = paramagnetic_stick_spectrum(
        _parsed(tmp_path, 2), n_magnetic_centres=4, s_z_cell=2.0, **_H_CONVERSION,
    )
    assert override.metadata["paramagnetic"]["s_z_cell_source"] == "given"


# ---------------------------------------------------------------------------
# What it refuses
# ---------------------------------------------------------------------------


def test_refuses_a_result_that_is_not_hyperfine(tmp_path):
    result = _parsed(tmp_path, 1)
    result.calc_type = "shielding"
    with pytest.raises(ValueError, match="calc_type='hyperfine'"):
        paramagnetic_shifts(result, n_magnetic_centres=1, **_H_CONVERSION)


def test_refuses_a_result_with_no_recorded_magnetic_order(tmp_path):
    """A manifest written before magnetic_order existed cannot say whether
    the cell was ferromagnetically ordered, and only an FM cell can be
    rescaled. Refused rather than assumed."""
    result = _parsed(tmp_path, 1, magnetic_order=None)
    with pytest.raises(ValueError, match="no magnetic_order"):
        paramagnetic_shifts(result, n_magnetic_centres=1, **_H_CONVERSION)


def test_refuses_an_antiferromagnetic_cell(tmp_path):
    result = _parsed(tmp_path, 2, magnetic_order="AFM")
    with pytest.raises(ValueError, match="only \\['FM'\\]"):
        paramagnetic_shifts(result, n_magnetic_centres=2, **_H_CONVERSION)


def test_a_wrong_centre_count_is_refused_not_rescaled(tmp_path):
    """<S_z>/S must equal the number of aligned centres for an FM cell."""
    with pytest.raises(ValueError, match="n_magnetic_centres"):
        paramagnetic_shifts(_parsed(tmp_path, 2), n_magnetic_centres=3, **_H_CONVERSION)


def _with_centres(result, centres):
    """Replace the local moments nmr_validity read with ``centres``:
    ``[(species, moment_mu_b, n_sites), ...]``."""
    sites, index = [], 0
    for species, moment, count in centres:
        for _ in range(count):
            sites.append({"index": index, "species": species, "moment_mu_b": moment})
            index += 1
    result.metadata["nmr_validity"]["magnetic_sites"] = sites
    return result


def test_mixed_magnetic_centres_warn_and_are_recorded(tmp_path):
    """NFPP with an antiparallel Ti dopant: one S cannot describe the cell.
    The conversion still runs (it is right for the host centres) but says
    how far off the dopant's share is, and records the centres it saw."""
    result = _with_centres(_parsed(tmp_path, 2), [("Fe", 3.7, 23), ("Ti", -0.9, 1), ("O", 0.2, 40)])
    with pytest.warns(UserWarning, match=r"not all alike: Fe: 23 sites at \+3.7 muB; Ti: 1 site at -0.9 muB") as caught:
        spectrum = paramagnetic_stick_spectrum(result, n_magnetic_centres=2, **_H_CONVERSION)
    message = str(next(w.message for w in caught if "not all alike" in str(w.message)))
    assert "(S'+1)/(S+1)" in message and "wrong sign" in message

    inputs = spectrum.metadata["paramagnetic"]
    assert inputs["mixed_magnetic_centres"].startswith("Fe: 23 sites")
    assert [c["species"] for c in inputs["magnetic_centres"]] == ["Fe", "Ti"]  # O is a ligand moment
    assert "(S'+1)/(S+1)" in inputs["single_spin_model"]


def test_uniform_centres_do_not_warn_but_record_the_model(tmp_path):
    result = _with_centres(_parsed(tmp_path, 2), [("Fe", 3.7, 24), ("O", 0.25, 40)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spectrum = paramagnetic_stick_spectrum(result, n_magnetic_centres=2, **_H_CONVERSION)
    assert not [w for w in caught if "not all alike" in str(w.message)]
    inputs = spectrum.metadata["paramagnetic"]
    assert inputs["mixed_magnetic_centres"] is None
    assert inputs["single_spin_model"].startswith("every magnetic centre treated as S = 0.5")


def test_sites_with_no_coupling_are_nan_not_zero(tmp_path):
    result = _parsed(tmp_path, 2)
    result.sites[1].a_tot_mhz = None
    shifts = paramagnetic_shifts(result, n_magnetic_centres=2, **_H_CONVERSION)
    assert np.isfinite(shifts[0]) and np.isnan(shifts[1])


def test_an_nmr_silent_nucleus_is_nan_not_an_error(tmp_path):
    result = _parsed(tmp_path, 2)
    result.sites[1].gyromagnetic_ratio_mhz_per_t = 0.0
    shifts = paramagnetic_shifts(result, n_magnetic_centres=2, **_H_CONVERSION)
    assert np.isfinite(shifts[0]) and np.isnan(shifts[1])


# ---------------------------------------------------------------------------
# The spectrum, and what it has to carry
# ---------------------------------------------------------------------------


def test_the_omitted_orbital_term_survives_into_the_spectrum(tmp_path):
    """0.0 with no explanation is indistinguishable from a forgotten
    term, so the source is recorded and `complete` says what it means."""
    spectrum = paramagnetic_stick_spectrum(
        _parsed(tmp_path, 1), n_magnetic_centres=1, **_H_CONVERSION,
    )
    assert spectrum.kind == "nmr" and spectrum.units == "ppm" and spectrum.is_stick
    assert spectrum.metadata["shift_kind"] == "paramagnetic_contact"
    assert spectrum.metadata["paramagnetic"]["orbital_shift_source"] == "omitted"
    assert spectrum.metadata["paramagnetic"]["complete"] is False

    stated = paramagnetic_stick_spectrum(
        _parsed(tmp_path, 1), n_magnetic_centres=1,
        **{**_H_CONVERSION, "orbital_shift_ppm": 31.0,
           "orbital_shift_source": "LCHIMAG on the diamagnetic analogue"},
    )
    assert stated.metadata["paramagnetic"]["complete"] is True
    assert stated.positions[0] - spectrum.positions[0] == pytest.approx(31.0)


def test_the_spectrum_records_every_site_it_was_built_from(tmp_path):
    spectrum = paramagnetic_stick_spectrum(
        _parsed(tmp_path, 2), n_magnetic_centres=2, **_H_CONVERSION,
    )
    sites = spectrum.metadata["paramagnetic_sites"]
    assert len(sites) == 2
    assert sites[0]["species"] == "H"
    # A_ion = A_VASP * <S_z>/S = 728.116 * 1.0/0.5
    assert sites[0]["a_ion_mhz"] == pytest.approx(1456.232)


def test_a_selection_with_no_finite_shift_is_refused(tmp_path):
    result = _parsed(tmp_path, 1)
    result.sites[0].a_tot_mhz = None
    with pytest.raises(ValueError, match="No finite paramagnetic shifts"):
        paramagnetic_stick_spectrum(result, n_magnetic_centres=1, **_H_CONVERSION)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_base(directory: Path) -> list[str]:
    return ["nmr", "parse", "--dir", str(directory), "--paramagnetic"]


def _cli_conversion() -> list[str]:
    return [
        "--spin", "0.5", "--g-electron", "2.0023193", "--temperature", "300",
        "--n-magnetic-centres", "1", "--core-polarisation",
        "--orbital-shift", "0", "--orbital-shift-source", "omitted",
    ]


def test_cli_writes_a_paramagnetic_spectrum(tmp_path):
    directory = _hydrogen_directory(tmp_path, 1)
    output = tmp_path / "pnmr.json"
    assert main([*_cli_base(directory), *_cli_conversion(), "--output", str(output)]) == 0
    data = json.loads(output.read_text())
    assert data["metadata"]["shift_kind"] == "paramagnetic_contact"
    assert data["metadata"]["paramagnetic"]["complete"] is False
    assert len(data["positions"]) == 1


def test_cli_lists_every_missing_required_flag_at_once(tmp_path, capsys):
    directory = _hydrogen_directory(tmp_path, 1)
    assert main([*_cli_base(directory), "--spin", "0.5"]) != 0
    stderr = capsys.readouterr().err
    for flag in ("--g-electron", "--temperature", "--n-magnetic-centres",
                 "--orbital-shift", "--orbital-shift-source"):
        assert flag in stderr


def test_cli_refuses_referencing_flags_with_paramagnetic(tmp_path, capsys):
    directory = _hydrogen_directory(tmp_path, 1)
    assert main([*_cli_base(directory), *_cli_conversion(),
                 "--reference", str(directory)]) != 0
    assert "does not apply with --paramagnetic" in capsys.readouterr().err


def test_cli_still_refuses_core_polarisation_left_unsaid(tmp_path, capsys):
    """VASP excludes A_1c from A_tot, so including it or not is a real
    choice about which literature convention is being matched."""
    directory = _hydrogen_directory(tmp_path, 1)
    flags = [f for f in _cli_conversion() if f != "--core-polarisation"]
    assert main([*_cli_base(directory), *flags]) != 0
    assert "--core-polarisation" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The setup half: reachable from the CLI, or the parse half has no input
# ---------------------------------------------------------------------------


def test_cli_setup_writes_a_hyperfine_calculation(tmp_path):
    structure = tmp_path / "H.json"
    _hydrogen_cell(1).to(filename=str(structure))
    out = tmp_path / "setup"
    assert main([
        "nmr", "setup", "--structure", str(structure), "--calc-type", "hyperfine",
        "--ngyromag", "42.577478461", "--magnetic-order", "FM",
        "--incar", "ISPIN=2", "--output-dir", str(out),
    ]) == 0
    incar = (out / "INCAR").read_text()
    assert "LHYPERFINE = True" in incar and "NGYROMAG = 42.577478461" in incar
    manifest = yaml.safe_load((out / "nmr_manifest.yaml").read_text())
    assert manifest["provenance"]["calc_type"] == "hyperfine"
    assert manifest["provenance"]["magnetic_order"] == "FM"


@pytest.mark.parametrize("flags,expected", [
    (["--calc-type", "hyperfine", "--ngyromag", "42.6"], "--magnetic-order"),
    (["--calc-type", "efg", "--ngyromag", "42.6"], "hyperfine only"),
])
def test_cli_setup_refuses_a_half_specified_hyperfine_run(tmp_path, capsys, flags, expected):
    structure = tmp_path / "H.json"
    _hydrogen_cell(1).to(filename=str(structure))
    assert main(["nmr", "setup", "--structure", str(structure),
                 "--output-dir", str(tmp_path / "out"), *flags]) != 0
    assert expected in capsys.readouterr().err


def _iron_oxide_cell(order: tuple[str, str] = ("Fe", "O")) -> Structure:
    """The small magnetic structure: a two-site Fe/O cell carrying a
    moment on iron. Plumbing, not a physical FeO polymorph."""
    cell = Structure(Lattice.cubic(4.3), list(order), [[0, 0, 0], [0.5, 0.5, 0.5]])
    cell.add_site_property("magmom", [4.0 if s == "Fe" else 0.0 for s in order])
    return cell


@pytest.mark.parametrize("order", [("Fe", "O"), ("O", "Fe")])
def test_cli_setup_takes_ngyromag_from_the_species(tmp_path, order):
    """No --ngyromag: one ratio per species from the package's table, in
    POTCAR order whichever way round the cell lists them, and ISPIN=2."""
    from pymatgen.io.vasp.inputs import Incar

    structure = tmp_path / "FeO.json"
    _iron_oxide_cell(order).to(filename=str(structure))
    out = tmp_path / "setup"
    assert main([
        "nmr", "setup", "--structure", str(structure), "--calc-type", "hyperfine",
        "--magnetic-order", "FM", "--output-dir", str(out),
    ]) == 0

    incar = Incar.from_file(out / "INCAR")
    expected = [nmr_module.GYROMAGNETIC_RATIOS_MHZ_PER_T[s] for s in order]
    assert incar["LHYPERFINE"] is True
    assert incar["ISPIN"] == 2
    assert _ngyromag(incar) == pytest.approx(expected, rel=1e-8)
    # Iron's ratio is small and oxygen's negative: the sign survives too.
    assert _ngyromag(incar)[list(order).index("O")] < 0
    manifest = yaml.safe_load((out / "nmr_manifest.yaml").read_text())
    assert manifest["provenance"]["ngyromag"] == pytest.approx(expected, rel=1e-8)


def test_cli_setup_refuses_a_species_the_table_does_not_cover(tmp_path, capsys):
    """Mn has no sourced moment in nmr.NUCLEAR_MOMENTS, so there is no
    ratio to take: refused, pointing at --ngyromag, rather than left to
    VASP's 1.0 placeholder."""
    structure = tmp_path / "MnO.json"
    Structure(Lattice.cubic(4.4), ["Mn", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).to(filename=str(structure))
    out = tmp_path / "setup"
    assert main([
        "nmr", "setup", "--structure", str(structure), "--calc-type", "hyperfine",
        "--magnetic-order", "FM", "--output-dir", str(out),
    ]) == 2
    err = capsys.readouterr().err
    assert "['Mn']" in err
    assert "pass --ngyromag with one value per species in POTCAR order (Mn O)" in err
    assert not out.exists() or not any(out.iterdir())


def test_cli_setup_keeps_hyperfine_at_ispin2(tmp_path, capsys):
    """ISPIN=2 is mandatory for LHYPERFINE, so asking for ISPIN=1 is
    refused rather than written."""
    structure = tmp_path / "FeO.json"
    _iron_oxide_cell().to(filename=str(structure))
    assert main([
        "nmr", "setup", "--structure", str(structure), "--calc-type", "hyperfine",
        "--magnetic-order", "FM", "--ispin", "1", "--output-dir", str(tmp_path / "out"),
    ]) == 1
    assert "LHYPERFINE requires ISPIN=2" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# A hyperfine-only run without --paramagnetic: contact shifts, not a
# request for a shielding reference
# ---------------------------------------------------------------------------


def test_cli_setup_then_parse_without_paramagnetic(tmp_path):
    """Setup with NGYROMAG left to the table writes what the real run was
    given (CODATA's proton ratio), and parsing that directory without
    --paramagnetic gives the same spectrum --paramagnetic does."""
    from pymatgen.io.vasp.inputs import Incar

    structure = tmp_path / "H.json"
    _hydrogen_cell(1).to(filename=str(structure))
    directory = tmp_path / "h1"
    assert main([
        "nmr", "setup", "--structure", str(structure), "--calc-type", "hyperfine",
        "--magnetic-order", "FM", "--output-dir", str(directory),
    ]) == 0
    assert _ngyromag(Incar.from_file(directory / "INCAR")) == [42.577478461]
    shutil.copy(_REAL_H, directory / "OUTCAR")  # stands in for running VASP

    implicit = tmp_path / "implicit.json"
    explicit = tmp_path / "explicit.json"
    base = ["nmr", "parse", "--dir", str(directory), *_cli_conversion()]
    assert main([*base, "--output", str(implicit)]) == 0
    assert main([*base, "--paramagnetic", "--output", str(explicit)]) == 0
    implicit_data = json.loads(implicit.read_text())
    assert implicit_data["positions"] == json.loads(explicit.read_text())["positions"]
    assert implicit_data["metadata"]["shift_kind"] == "paramagnetic_contact"


def test_cli_hyperfine_run_asks_for_conversion_inputs_not_a_reference(tmp_path, capsys):
    directory = _hydrogen_directory(tmp_path, 1)
    assert main(["nmr", "parse", "--dir", str(directory)]) == 2
    err = capsys.readouterr().err
    assert "is a hyperfine (LHYPERFINE) calculation with no shielding" in err
    assert "--spin" in err and "--orbital-shift-source" in err
    assert "needs either --defect-frac-coords" not in err
    assert not (directory / "nmr_spectrum.json").exists()


def test_cli_hyperfine_run_ignores_a_reference_with_a_warning(tmp_path):
    directory = _hydrogen_directory(tmp_path, 1)
    output = tmp_path / "pnmr.json"
    with pytest.warns(UserWarning, match="--reference ignored"):
        rc = main(["nmr", "parse", "--dir", str(directory), *_cli_conversion(),
                   "--reference", str(directory), "--output", str(output)])
    assert rc == 0
    assert len(json.loads(output.read_text())["positions"]) == 1


def test_cli_hyperfine_run_refuses_rows_output(tmp_path, capsys):
    directory = _hydrogen_directory(tmp_path, 1)
    structure = tmp_path / "H.json"
    _hydrogen_cell(1).to(filename=str(structure))
    rows = tmp_path / "rows.json"
    assert main(["nmr", "parse", "--dir", str(directory), *_cli_conversion(),
                 "--structure", str(structure), "--defect-frac-coords", "0", "0", "0",
                 "--rows-output", str(rows)]) == 2
    assert "Drop --rows-output" in capsys.readouterr().err
    assert not rows.exists()
    assert not (directory / "nmr_spectrum.json").exists()


def test_a_noncollinear_cell_has_no_single_sz_to_offer(tmp_path):
    """VASP prints three magnetisation components for a non-collinear
    run. There is no quantisation axis to undo its normalisation along,
    so the conversion says so instead of flattening the vector."""
    result = _parsed(tmp_path, 1)
    evidence = result.metadata["nmr_validity"]["evidence"]
    evidence["total_magnetisation_mu_b"] = None
    evidence["total_magnetisation_components_mu_b"] = [0.0, 0.0, 1.0]

    with pytest.raises(ValueError, match="non-collinear magnetisation"):
        paramagnetic_shifts(result, n_magnetic_centres=1, **_H_CONVERSION)

    # Stated deliberately, it still goes through.
    shifts = paramagnetic_shifts(
        result, n_magnetic_centres=1, s_z_cell=0.5, **_H_CONVERSION
    )
    assert np.isfinite(shifts).all()
