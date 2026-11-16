"""Round-trip and formula-validation tests for doped_spectra.optical,
mirroring tests/test_xas.py's synthetic-OUTCAR strategy and tests/
test_xps.py's non-duplication check.

Formula validation (item 7 of the task this module was built for) is
deliberately done against values computed by hand from a single-oscillator
Lorentz dielectric model via INDEPENDENT routes -- not by re-deriving the
same sqrt-based n/k formula optical.py itself uses, which would only prove
internal consistency, not correctness. See
test_alpha_matches_independent_nk_solution et al. below for exactly what
"independent" means in each case.

TODO(first real 6.6.0 output): pin dielectric.py's OUTCAR table-formatting
assumptions against a real VASP 6.6.0 LOPTICS OUTCAR (add it under
tests/data/, mirroring the vasprun.xml/OUTCAR TODOs in
ir.py/raman.py/nmr.py/xas.py/xps.py). See test_pin_against_real_outcar.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Kpoints

yaml = pytest.importorskip("yaml")

import doped_spectra.optical as optical_module  # noqa: E402
import doped_spectra.xas as xas_module  # noqa: E402
from doped_spectra.core import Spectrum  # noqa: E402
from doped_spectra.inputs import optical_incar  # noqa: E402
from doped_spectra.optical import (  # noqa: E402
    DielectricFunction,
    absorption_coefficient,
    energy_loss_function,
    generate_optical_calculation,
    parse_optical_calculation,
    reflectivity,
    subgap_absorption,
)

_HC_EV_CM = optical_module._HC_EV_CM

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


def _fake_dielectric_outcar(energies: np.ndarray, eps: np.ndarray) -> str:
    """``eps``: complex array (nE,) -- written isotropically (xx=yy=zz,
    off-diagonals 0) to both the IMAGINARY and REAL OUTCAR blocks."""
    lines = [
        " frequency dependent      IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects)",
        "------------------------------------------------------",
        "    E(ev)      X         Y         Z         XY        YZ        ZX",
    ]
    for e, v in zip(energies, eps):
        lines.append(f"  {e:.6f}   {v.imag:.6f}   {v.imag:.6f}   {v.imag:.6f}   0.000000   0.000000   0.000000")
    lines.append("------------------------------------------------------")
    lines.append(" frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, no local field effects)")
    lines.append("    E(ev)      X         Y         Z         XY        YZ        ZX")
    for e, v in zip(energies, eps):
        lines.append(f"  {e:.6f}   {v.real:.6f}   {v.real:.6f}   {v.real:.6f}   0.000000   0.000000   0.000000")
    lines.append("------------------------------------------------------")
    return _MINIMAL_OUTCAR_HEADER + "\n".join(lines) + "\n"


def _lorentz_eps(energies: np.ndarray, eps_inf=6.0, e0=2.0, gamma=0.3, strength=4.0) -> np.ndarray:
    """Single-oscillator Lorentz model: eps(E) = eps_inf + E0^2*strength /
    (E0^2 - E^2 - i*Gamma*E) -- a standard, simple textbook dielectric
    function used here purely as test input, not implemented in
    optical.py itself."""
    return eps_inf + (e0**2 * strength) / (e0**2 - energies**2 - 1j * gamma * energies)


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


@pytest.fixture
def dense_kpoints():
    return Kpoints.gamma_automatic((4, 4, 4))


# ---------------------------------------------------------------------------
# inputs.optical_incar
# ---------------------------------------------------------------------------


def test_optical_incar_defaults():
    incar = optical_incar(nbands=100)
    assert incar["LOPTICS"] is True
    assert incar["NBANDS"] == 100
    assert incar["NEDOS"] == 3000
    assert incar["CSHIFT"] == pytest.approx(0.1)


def test_optical_incar_rejects_nonpositive_nbands():
    with pytest.raises(ValueError, match="nbands"):
        optical_incar(nbands=0)


# ---------------------------------------------------------------------------
# Setup layer
# ---------------------------------------------------------------------------


def test_generate_optical_calculation_layout(cdte, fake_potcar_path, dense_kpoints, tmp_path):
    info = generate_optical_calculation(
        cdte, tmp_path / "optical", kpoints=dense_kpoints, potcar_path=fake_potcar_path
    )
    for name in ("POSCAR", "POTCAR", "INCAR", "KPOINTS"):
        assert (tmp_path / "optical" / name).exists()

    # 4 Cd (ZVAL=12) + 4 Te (ZVAL=6) -> NELECT=72, occupied=36, nbands=3*36=108.
    assert info["nbands"] == 108

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["nbands"] == 108
    assert manifest["provenance"]["nbands_recommended"] == 108
    assert isinstance(manifest["provenance"]["poscar_sha256"], str)
    # dense_kpoints is a real 4x4x4 mesh, not a single Gamma point -> vasp_std.
    assert manifest["provenance"]["vasp_binary"] == "vasp_std"


def test_generate_optical_calculation_kpoints_required(cdte, fake_potcar_path, tmp_path):
    with pytest.raises(TypeError):
        generate_optical_calculation(cdte, tmp_path / "optical", potcar_path=fake_potcar_path)


def test_generate_optical_calculation_requires_nbands_or_potcar(cdte, dense_kpoints, tmp_path):
    with pytest.raises(ValueError, match="nbands"):
        generate_optical_calculation(cdte, tmp_path / "optical", kpoints=dense_kpoints)


def test_generate_optical_calculation_warns_on_low_nbands(cdte, fake_potcar_path, dense_kpoints, tmp_path):
    with pytest.warns(UserWarning, match="nbands"):
        info = generate_optical_calculation(
            cdte, tmp_path / "optical", kpoints=dense_kpoints,
            potcar_path=fake_potcar_path, nbands=10,
        )
    assert info["nbands"] == 10  # the user's explicit choice is still respected


def test_generate_optical_calculation_explicit_nbands_no_potcar(cdte, dense_kpoints, tmp_path):
    # No potcar_path -> no recommendation possible, no warning, nbands used as-is.
    info = generate_optical_calculation(
        cdte, tmp_path / "optical", kpoints=dense_kpoints, nbands=50
    )
    assert info["nbands"] == 50
    assert not (tmp_path / "optical" / "POTCAR").exists()


# ---------------------------------------------------------------------------
# Parse layer
# ---------------------------------------------------------------------------


def test_round_trip_parse(cdte, fake_potcar_path, dense_kpoints, tmp_path):
    generate_optical_calculation(
        cdte, tmp_path / "optical", kpoints=dense_kpoints, potcar_path=fake_potcar_path
    )
    root = tmp_path / "optical"

    energies = np.linspace(0.1, 5.0, 40)
    eps = _lorentz_eps(energies)
    (root / "OUTCAR").write_text(_fake_dielectric_outcar(energies, eps))

    diel = parse_optical_calculation(root)
    # atol only: the fake OUTCAR round-trips through "%.6f" text, same
    # precision VASP itself writes, so bit-exact equality isn't expected.
    np.testing.assert_allclose(diel.energies_eV, energies, atol=1e-5)
    np.testing.assert_allclose(diel.eps1_iso, eps.real, atol=1e-5)
    np.testing.assert_allclose(diel.eps2_iso, eps.imag, atol=1e-5)
    assert diel.eps.shape == (len(energies), 3, 3)


def test_parse_optical_calculation_missing_outcar_raises(cdte, fake_potcar_path, dense_kpoints, tmp_path):
    generate_optical_calculation(
        cdte, tmp_path / "optical", kpoints=dense_kpoints, potcar_path=fake_potcar_path
    )
    with pytest.raises(FileNotFoundError):
        parse_optical_calculation(tmp_path / "optical")


def test_parse_optical_calculation_bad_schema_version_raises(tmp_path):
    root = tmp_path / "optical"
    root.mkdir()
    (root / "optical_manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 999, "provenance": {}})
    )
    energies = np.linspace(0.1, 2.0, 10)
    (root / "OUTCAR").write_text(_fake_dielectric_outcar(energies, _lorentz_eps(energies)))
    with pytest.raises(ValueError, match="schema_version"):
        parse_optical_calculation(root)


def test_parse_optical_calculation_warns_on_structure_mismatch(
    cdte, fake_potcar_path, dense_kpoints, tmp_path
):
    generate_optical_calculation(
        cdte, tmp_path / "optical", kpoints=dense_kpoints, potcar_path=fake_potcar_path
    )
    root = tmp_path / "optical"
    energies = np.linspace(0.1, 2.0, 10)
    (root / "OUTCAR").write_text(_fake_dielectric_outcar(energies, _lorentz_eps(energies)))

    other_structure = Structure(Lattice.cubic(6.00), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    with pytest.warns(UserWarning, match="does not match"):
        parse_optical_calculation(root, structure=other_structure)


def test_parse_optical_calculation_without_manifest(tmp_path):
    root = tmp_path / "bare_optical"
    root.mkdir()
    energies = np.linspace(0.1, 2.0, 10)
    (root / "OUTCAR").write_text(_fake_dielectric_outcar(energies, _lorentz_eps(energies)))

    diel = parse_optical_calculation(root)
    assert diel.metadata["optical_manifest_path"] is None
    assert len(diel.energies_eV) == 10


def test_legacy_optical_manifest_and_local_field_guard(tmp_path):
    (tmp_path / "optical_manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "provenance": {}})
    )
    energies = np.linspace(.1, 2., 10)
    (tmp_path / "OUTCAR").write_text(_fake_dielectric_outcar(energies, _lorentz_eps(energies)))
    diel = parse_optical_calculation(tmp_path)
    assert diel.metadata["backend"] == "vasp"
    assert diel.metadata["local_field_effects"] is False
    with pytest.raises(ValueError, match="no local-field effects"):
        parse_optical_calculation(tmp_path, local_field_effects=True)


def _with_nedos(outcar_text: str, nedos: int) -> str:
    """The fake OUTCAR with NEDOS in its parameter listing, as VASP prints it."""
    line = f"   number of dos      NEDOS = {nedos:6d}   number of ions     NIONS =      2\n"
    return outcar_text.replace(" total plane-waves", line + "\n total plane-waves", 1)


def test_an_outcar_with_every_10th_point_is_read_with_a_warning_that_says_so(
    cdte, fake_potcar_path, dense_kpoints, tmp_path
):
    """VASP 6.6.0 prints the LOPTICS table to OUTCAR at every 10th of its
    NEDOS energies and all of them only to vasprun.xml, which is not read
    for optics. Found on NFPP's tier-1 runs (2026-10-27): 300 rows for
    NEDOS = 3000, 0.17 eV apart in the bulk against CSHIFT = 0.1 eV, and
    nothing said so. The layout here is that one's; the file is synthetic."""
    root = tmp_path / "optical"
    generate_optical_calculation(cdte, root, kpoints=dense_kpoints, potcar_path=fake_potcar_path)
    energies = np.linspace(0.0, 51.0, 300, endpoint=False)  # NEDOS = 3000 over 51 eV, every 10th
    (root / "OUTCAR").write_text(_with_nedos(_fake_dielectric_outcar(energies, _lorentz_eps(energies)), 3000))

    with pytest.warns(UserWarning, match=r"300 of the run's NEDOS = 3000 energies, 0\.17 eV apart") as caught:
        diel = parse_optical_calculation(root)
    message = next(str(w.message) for w in caught if "NEDOS" in str(w.message))
    assert "CSHIFT = 0.1 eV" in message and "vasprun.xml" in message
    # Read all the same, on the grid the file holds, and the record says which.
    assert len(diel.energies_eV) == 300
    grid = diel.metadata["outcar_energy_grid"]
    assert (grid["points_read"], grid["nedos"]) == (300, 3000)
    assert grid["step_eV"] == pytest.approx(0.17)


@pytest.mark.parametrize("nedos", [300, None])
def test_an_outcar_with_every_point_or_no_nedos_line_is_read_without_that_warning(nedos, tmp_path):
    root = tmp_path / "optical"
    root.mkdir()
    energies = np.linspace(0.0, 51.0, 300, endpoint=False)
    text = _fake_dielectric_outcar(energies, _lorentz_eps(energies))
    (root / "OUTCAR").write_text(text if nedos is None else _with_nedos(text, nedos))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        diel = parse_optical_calculation(root)
    assert "outcar_energy_grid" not in diel.metadata


# ---------------------------------------------------------------------------
# Formula validation against INDEPENDENT analytical routes (item 7)
# ---------------------------------------------------------------------------


def test_nk_extraction_matches_defining_equations_directly():
    """n/k satisfy eps = (n + i*k)^2 by definition, i.e.
    n^2 - k^2 = eps1 and 2*n*k = eps2 -- solved here directly (a quartic
    in n via substitution, NOT via the sqrt((|eps|+-eps1)/2) shortcut
    absorption_coefficient/reflectivity use internally) for several
    (eps1, eps2) pairs, independent of optical.py's own implementation.
    """
    cases = [(10.0, 2.0), (-1.0, 2.0), (5.0, 0.5), (2.0, 8.0)]
    energies = np.array([1.0] * len(cases))
    eps1 = np.array([c[0] for c in cases])
    eps2 = np.array([c[1] for c in cases])
    diel = DielectricFunction(
        energies_eV=energies,
        eps=np.zeros((len(cases), 3, 3), dtype=complex),
        eps1_iso=eps1,
        eps2_iso=eps2,
    )

    for i, (e1, e2) in enumerate(cases):
        # Solve x = n^2: x - (e2/2)^2/x = e1 => x^2 - e1*x - (e2/2)^2 = 0.
        a, b, c = 1.0, -e1, -((e2 / 2.0) ** 2)
        x = (-b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)  # positive root: n^2 > 0
        n_expected = np.sqrt(x)
        k_expected = (e2 / 2.0) / n_expected
        # Cross-check the solution actually satisfies the defining equations.
        assert n_expected**2 - k_expected**2 == pytest.approx(e1, abs=1e-8)
        assert 2 * n_expected * k_expected == pytest.approx(e2, abs=1e-8)

        alpha_expected = 4.0 * np.pi * k_expected * energies[i] / _HC_EV_CM
        r_expected = ((n_expected - 1) ** 2 + k_expected**2) / ((n_expected + 1) ** 2 + k_expected**2)

        alpha = absorption_coefficient(diel).intensities[i]
        r = reflectivity(diel).intensities[i]
        assert alpha == pytest.approx(alpha_expected, rel=1e-8)
        assert r == pytest.approx(r_expected, rel=1e-8)


def test_alpha_and_reflectivity_transparent_dielectric_limit():
    """For a lossless (eps2=0) dielectric, k=0 exactly -> alpha=0, and
    R reduces to the textbook transparent-medium normal-incidence formula
    R=(sqrt(eps1)-1)^2/(sqrt(eps1)+1)^2 -- a standard, independently
    recalled limiting case, not derived from optical.py's own formula.
    """
    eps1 = np.array([1.0, 4.0, 9.0, 16.0])
    energies = np.array([1.0, 1.0, 1.0, 1.0])
    diel = DielectricFunction(
        energies_eV=energies,
        eps=np.zeros((4, 3, 3), dtype=complex),
        eps1_iso=eps1,
        eps2_iso=np.zeros_like(eps1),
    )

    alpha = absorption_coefficient(diel).intensities
    np.testing.assert_allclose(alpha, 0.0, atol=1e-10)

    r = reflectivity(diel).intensities
    n = np.sqrt(eps1)
    r_expected = (n - 1) ** 2 / (n + 1) ** 2
    np.testing.assert_allclose(r, r_expected, atol=1e-10)


def test_energy_loss_function_matches_direct_complex_inversion():
    """Im(-1/eps) computed via plain complex division (1 line, no algebra)
    -- an independent numerical route to cross-check energy_loss_
    function's eps2/(eps1^2+eps2^2) implementation."""
    rng = np.random.default_rng(0)
    eps1 = rng.uniform(-5, 15, size=20)
    eps2 = rng.uniform(0.1, 10, size=20)
    energies = np.linspace(0.5, 5.0, 20)
    diel = DielectricFunction(
        energies_eV=energies,
        eps=np.zeros((20, 3, 3), dtype=complex),
        eps1_iso=eps1,
        eps2_iso=eps2,
    )

    expected = (-1.0 / (eps1 + 1j * eps2)).imag
    loss = energy_loss_function(diel).intensities
    np.testing.assert_allclose(loss, expected, rtol=1e-10)


def test_energy_loss_function_zero_dielectric_does_not_divide_by_zero():
    diel = DielectricFunction(
        energies_eV=np.array([1.0]),
        eps=np.zeros((1, 3, 3), dtype=complex),
        eps1_iso=np.array([0.0]),
        eps2_iso=np.array([0.0]),
    )
    loss = energy_loss_function(diel).intensities
    assert loss[0] == 0.0  # no NaN/inf from the 0/0


def test_component_selection():
    energies = np.array([1.0, 2.0])
    eps = np.zeros((2, 3, 3), dtype=complex)
    eps[:, 0, 0] = 10.0 + 1j  # xx
    eps[:, 1, 1] = 5.0 + 2j  # yy
    eps[:, 2, 2] = 3.0 + 3j  # zz
    diel = DielectricFunction(
        energies_eV=energies,
        eps=eps,
        eps1_iso=(10.0 + 5.0 + 3.0) / 3.0 * np.ones(2),
        eps2_iso=(1.0 + 2.0 + 3.0) / 3.0 * np.ones(2),
    )

    alpha_xx = absorption_coefficient(diel, component="xx")
    alpha_zz = absorption_coefficient(diel, component="zz")
    assert alpha_xx.intensities[0] != alpha_zz.intensities[0]
    assert alpha_xx.metadata["component"] == "xx"

    with pytest.raises(ValueError, match="component"):
        absorption_coefficient(diel, component="xy")


# ---------------------------------------------------------------------------
# subgap_absorption (item 4)
# ---------------------------------------------------------------------------


def test_subgap_absorption_detects_defect_peak():
    energies = np.linspace(0.1, 3.0, 300)
    gap = 1.5

    bulk_alpha = np.where(energies > gap, (energies - gap) * 1.0e4, 0.0)
    defect_peak = 500.0 * np.exp(-((energies - 1.0) ** 2) / (2 * 0.05**2))
    defect_alpha = bulk_alpha + defect_peak

    bulk = Spectrum(energies, bulk_alpha, kind="optical", units="eV", is_stick=False)
    defect = Spectrum(energies, defect_alpha, kind="optical", units="eV", is_stick=False)

    result = subgap_absorption(defect, bulk, gap_energy=gap)
    assert np.all(result["energies_eV"] < gap)
    assert result["integrated_excess_absorption_cm-1_eV"] > 0.0
    # Peak of the excess should sit right where the synthetic defect state was put.
    peak_idx = np.argmax(result["excess_alpha_cm-1"])
    assert result["energies_eV"][peak_idx] == pytest.approx(1.0, abs=0.02)


def test_subgap_absorption_no_defect_gives_near_zero_excess():
    energies = np.linspace(0.1, 3.0, 300)
    gap = 1.5
    alpha = np.where(energies > gap, (energies - gap) * 1.0e4, 0.0)
    bulk = Spectrum(energies, alpha, kind="optical", units="eV", is_stick=False)
    identical = Spectrum(energies, alpha.copy(), kind="optical", units="eV", is_stick=False)

    result = subgap_absorption(identical, bulk, gap_energy=gap)
    np.testing.assert_allclose(result["excess_alpha_cm-1"], 0.0, atol=1e-8)
    assert result["integrated_excess_absorption_cm-1_eV"] == pytest.approx(0.0, abs=1e-8)


def test_subgap_absorption_no_energies_below_gap_raises():
    energies = np.linspace(2.0, 3.0, 10)
    spec = Spectrum(energies, np.ones_like(energies), kind="optical", units="eV", is_stick=False)
    with pytest.raises(ValueError, match="gap_energy"):
        subgap_absorption(spec, spec, gap_energy=1.0)


# ---------------------------------------------------------------------------
# Non-duplication of dielectric-function parsing (item 1)
# ---------------------------------------------------------------------------


def test_xas_and_optical_share_the_same_dielectric_parser(monkeypatch):
    """xas.py's SCH intensities and optical.py's DielectricFunction must
    both go through dielectric.read_frequency_dependent_dielectric_
    function. XAS now delegates this I/O to the VASP backend.
    """
    import doped_spectra.dielectric as dielectric_module
    from doped_spectra.backends import vasp

    calls = []
    real = dielectric_module.read_frequency_dependent_dielectric_function

    def _wrapped(path):
        calls.append(path)
        return real(path)

    # Patch the references where the shared parser is actually called.
    monkeypatch.setattr(vasp, "read_frequency_dependent_dielectric_function", _wrapped)

    energies = np.linspace(0.1, 2.0, 10)
    eps = _lorentz_eps(energies)
    outcar_text = _fake_dielectric_outcar(energies, eps)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        outcar_path = Path(tmp) / "OUTCAR"
        outcar_path.write_text(outcar_text)

        xas_module._isotropic_imaginary_spectrum(outcar_path)
        optical_module.parse_optical_calculation(tmp)

    assert len(calls) == 2  # one from each module, through the same wrapped function


# ---------------------------------------------------------------------------
# Explicit placeholder for the real-OUTCAR pin-down (see module + file TODOs)
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason=(
        "TODO: pin dielectric.py's OUTCAR table-formatting assumptions "
        "against a real VASP 6.6.0 LOPTICS OUTCAR. Add it under "
        "tests/data/ once available, matching the vasprun.xml/OUTCAR "
        "TODOs in ir.py/raman.py/nmr.py/xas.py/xps.py."
    )
)
def test_pin_against_real_outcar():
    raise NotImplementedError
