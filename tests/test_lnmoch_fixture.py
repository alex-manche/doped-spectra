"""The group's La2Ti2Se2O5 runs (Ln-M-O-Ch, "latiose": PBEsol, 11 atoms,
body-centred tetragonal with c along z, point symmetry D4h; VASP 5.4.4),
trimmed into tests/data/La2Ti2Se2O5_latiose by
scripts/lnmoch_fixtures/extract_fixture.py. reference.json is what the
readers returned on the untrimmed originals; the script refuses to write the
fixture unless the trimmed copies read the same."""

from __future__ import annotations

import gzip
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from doped_spectra import optical, xrd

_DATA = Path(__file__).parent / "data" / "La2Ti2Se2O5_latiose"
_REFERENCE = json.loads((_DATA / "reference.json").read_text())


def _unpacked(name: str, into: Path, keep: tuple[str, ...] | None = None) -> Path:
    """A fixture run with its .gz files unpacked, as the readers want them by
    name; ``keep`` limits which of those go in."""
    into.mkdir()
    for path in (_DATA / name).iterdir():
        target = path.name[:-3] if path.suffix == ".gz" else path.name
        if path.suffix != ".gz":
            shutil.copyfile(path, into / target)
        elif keep is None or target in keep:
            with gzip.open(path, "rb") as src, open(into / target, "wb") as out:
                shutil.copyfileobj(src, out)
    return into


def _per_frequency(positions, intensities) -> dict[float, float]:
    """Intensities summed over modes of one frequency: how a degenerate pair
    shares its intensity depends on the eigensolver, the sum does not."""
    totals: dict[float, float] = {}
    for position, intensity in zip(positions, intensities):
        key = round(float(position), 2)
        totals[key] = totals.get(key, 0.0) + float(intensity)
    return totals


@pytest.mark.parametrize("route", ["vasprun.xml", "OUTCAR"])
def test_dfpt_eps_ion_is_rebuilt_to_0p05_percent_by_either_route(route, tmp_path):
    """eps_ion rebuilt from the parsed modes and Born charges against the one
    VASP printed: 0.045% apart on this run, whether the Hessian and the Born
    charges come from vasprun.xml or, without it, from the OUTCAR. The two
    routes give the same modes."""
    pytest.importorskip("phonopy")
    from doped_spectra import ir

    run = _unpacked("dfpt_IBRION8", tmp_path / "run", None if route == "vasprun.xml" else ("OUTCAR",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spectrum = ir.gamma_point_ir_spectrum(run)

    check = spectrum.metadata["eps_ion_check"]
    assert check["status"] == "passed"
    assert check["relative_deviation"] < 5e-4
    reference = _REFERENCE["ir_dfpt" if route == "vasprun.xml" else "ir_dfpt_outcar_only"]
    other = _REFERENCE["ir_dfpt_outcar_only" if route == "vasprun.xml" else "ir_dfpt"]
    assert len(spectrum.positions) == 30
    np.testing.assert_allclose(spectrum.positions, reference["frequencies_cm1"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(spectrum.positions, other["frequencies_cm1"], rtol=0, atol=1e-3)
    ours = _per_frequency(spectrum.positions, spectrum.intensities)
    pinned = _per_frequency(reference["frequencies_cm1"], reference["intensities"])
    assert ours.keys() == pinned.keys()
    np.testing.assert_allclose(list(ours.values()), list(pinned.values()), rtol=1e-6, atol=1e-9)


def test_a_tetragonal_elastic_tensor_lands_in_voigt_order():
    """IBRION = 6, ISIF = 3. VASP orders the shears XY YZ ZX and Voigt order is
    yz xz xy. On cubic CdTe the three shear constants are equal, so a wrong
    reordering would not show; here the out-of-plane shears C44 = C55
    (42.4 GPa) and the in-plane C66 (106.7 GPa) differ."""
    c = xrd.read_elastic_moduli(_DATA / "elastic_IBRION6" / "OUTCAR.gz")

    np.testing.assert_allclose(c, _REFERENCE["elastic_GPa"], rtol=0, atol=1e-9)
    # Equal by symmetry, to VASP's finite-difference noise (2e-4 GPa for C44, C55).
    assert c[0, 0] == pytest.approx(c[1, 1], abs=0.01) and c[0, 2] == pytest.approx(c[1, 2], abs=0.01)
    assert c[3, 3] == pytest.approx(c[4, 4], abs=0.01)
    assert c[5, 5] == pytest.approx(106.72, abs=0.01) and c[3, 3] == pytest.approx(42.37, abs=0.01)
    assert c[2, 2] == pytest.approx(129.03, abs=0.01) and c[0, 0] == pytest.approx(221.33, abs=0.01)
    coupling = c.copy()
    coupling[:3, :3] = 0.0
    np.fill_diagonal(coupling, 0.0)
    assert np.abs(coupling).max() < 0.05


def test_a_vasp_5_4_4_loptics_outcar_is_read_with_every_nedos_point(tmp_path):
    """VASP 5.4.4 prints the whole NEDOS = 2000 grid to OUTCAR; 6.6.0 prints
    every 10th point, which the reader warns of. Not here. CSHIFT = 0 and
    ICORELEVEL = 1 in this run."""
    run = _unpacked("loptics", tmp_path / "run")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        diel = optical.parse_optical_calculation(run)

    assert not [w for w in caught if "of the run's NEDOS" in str(w.message)]
    assert "outcar_energy_grid" not in diel.metadata

    reference = _REFERENCE["loptics"]
    eps = np.asarray(diel.eps)
    assert eps.shape[0] == reference["points"] == 2000
    assert [diel.energies_eV[0], diel.energies_eV[-1]] == pytest.approx(reference["energies_eV"])
    imag_max = [float(np.nanmax(eps[:, k, k].imag)) for k in range(3)]
    np.testing.assert_allclose(imag_max, reference["eps_imag_diag_max"], rtol=1e-9)
    np.testing.assert_allclose([eps[0, k, k].real for k in range(3)], reference["eps_real_diag_first"], rtol=1e-9)
    np.testing.assert_allclose(eps[:, 0, 0], eps[:, 1, 1], rtol=1e-9)  # xx = yy in a D4h cell


def test_a_vasp_5_4_4_icorelevel_1_outcar_is_refused_as_a_core_level_run(tmp_path):
    """The LOPTICS run also set ICORELEVEL = 1, and VASP 5.4.4 leaves the core
    potentials out of it as 6.6.0 does: the refusal names the kind of run and
    words it for every version, not for 6.6.0 alone."""
    from doped_spectra.xas import core_level_shift_from_outcar

    run = _unpacked("loptics", tmp_path / "run")
    with pytest.raises(ValueError) as refusal:
        core_level_shift_from_outcar(run / "OUTCAR", 0)
    message = str(refusal.value)
    assert "This is an ICORELEVEL = 1 run" in message
    assert "every version seen, 5.3.5 to 6.6.0" in message


def test_a_phonopy_setup_without_its_outputs_is_refused_with_what_it_holds():
    """The same dataset's phonons/331: phonopy -d's SPOSCAR and the run inputs,
    with the displacement outputs archived away. The refusal used to say only
    "run generate_ir_calculation first"."""
    pytest.importorskip("phonopy")
    from doped_spectra import ir

    with pytest.raises(FileNotFoundError) as refusal:
        ir.gamma_point_ir_spectrum(_DATA / "phonopy_setup")
    message = str(refusal.value)
    assert "It holds: INCAR, KPOINTS, POSCAR, SPOSCAR." in message
    assert "IBRION = 5-8" in message
    assert "phonopy -d" in message
