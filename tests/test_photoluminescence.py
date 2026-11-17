"""Tests for doped_spectra.photoluminescence -- the 1D configuration-
coordinate model (CCM). See that module's docstring part 0 for exactly
what is delegated to doped.utils.configurations vs. cross-checked against
nonrad vs. implemented directly here, and part 5 for the (4.8 GB, not
fetched -- see test_pin_against_real_cc_diagram_v_cd below) Zenodo
validation status.

``doped`` itself is a hard dependency of this package (not gated), so
``delta_Q``/``generate_cc_calculation`` are tested unconditionally.
``nonrad`` is not a runtime dependency of photoluminescence.py at all
(see its module docstring part 0) -- tests that cross-check against it
are gated with ``requires_nonrad``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Kpoints

yaml = pytest.importorskip("yaml")

import doped_spectra.photoluminescence as pl  # noqa: E402
from doped_spectra.core import Spectrum  # noqa: E402

requires_nonrad = pytest.mark.skipif(not pl.nonrad_available(), reason="nonrad not installed")


def test_a_failed_doped_import_blames_the_version_only_when_it_is_too_old(monkeypatch):
    """doped 3.2.1 is new enough, so an import that fails under it is not a
    version problem. Seen in CI at the dependency floors: pymatgen 2025.10.7
    with pymatgen-analysis-defects 2026.10.24 stops doped importing at all."""
    import importlib.metadata
    import sys

    monkeypatch.setitem(sys.modules, "doped.utils.configurations", None)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "3.2.1")
    with pytest.raises(ImportError) as new_enough:
        pl._require_doped()
    assert "from doped 3.2.1, which has it" in str(new_enough.value)
    assert "pip install" not in str(new_enough.value)

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "3.2.0")
    with pytest.raises(ImportError) as too_old:
        pl._require_doped()
    assert "installed doped version: 3.2.0" in str(too_old.value)
    assert 'pip install "doped>=3.2.1"' in str(too_old.value)


@pytest.fixture
def cdte() -> Structure:
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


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


# ---------------------------------------------------------------------------
# delta_Q -- delegates to doped.utils.configurations.get_dQ
# ---------------------------------------------------------------------------


def test_delta_Q_zero_for_identical_structures(cdte):
    assert pl.delta_Q(cdte, cdte) == pytest.approx(0.0, abs=1e-8)


def test_delta_Q_matches_doped_get_dQ_directly(cdte):
    from doped.utils.configurations import get_dQ

    rattled = cdte.copy()
    rattled.translate_sites([0], [0.01, 0.0, 0.0], frac_coords=True)

    assert pl.delta_Q(cdte, rattled, reorient=False) == pytest.approx(get_dQ(cdte, rattled))


def test_delta_Q_positive_for_displaced_structure(cdte):
    rattled = cdte.copy()
    rattled.translate_sites([0], [0.02, 0.0, 0.0], frac_coords=True)
    assert pl.delta_Q(rattled, cdte, reorient=False) > 0


# ---------------------------------------------------------------------------
# huang_rhys_factor / relaxation_energy
# ---------------------------------------------------------------------------


def test_huang_rhys_and_relaxation_energy_round_trip_direct_calculation():
    """E_rel computed via huang_rhys_factor+relaxation_energy must match
    E_rel = 0.5*omega_raw^2*dQ^2 computed directly in the fit's own raw
    units -- the exact cross-check performed (and confirmed exact) while
    designing this module, formalised here."""
    from scipy import constants as const

    hbar_evs = const.hbar / const.e
    ev2j = const.e
    amu2kg = const.physical_constants["atomic mass constant"][0]
    angs2m = 1e-10

    omega_raw = 0.05
    dQ = 1.7
    hbar_omega_eV = hbar_evs * omega_raw * math.sqrt(ev2j / (angs2m**2 * amu2kg))
    E_rel_direct = 0.5 * omega_raw**2 * dQ**2

    S = pl.huang_rhys_factor(dQ, hbar_omega_eV)
    E_rel = pl.relaxation_energy(S, hbar_omega_eV)
    assert E_rel == pytest.approx(E_rel_direct, rel=1e-10)


def test_huang_rhys_factor_zero_for_zero_delta_Q():
    assert pl.huang_rhys_factor(0.0, 0.03) == 0.0


@requires_nonrad
def test_huang_rhys_factor_matches_nonrad_convention():
    """nonrad.ccd.get_omega_from_PES's own internal (pre-conversion)
    "raw" omega, combined with its own eV conversion, must give the same
    S as huang_rhys_factor -- verifying we didn't just agree with
    ourselves in test_huang_rhys_and_relaxation_energy_round_trip."""
    import nonrad.constants as nrc

    omega_raw = 0.04
    dQ = 2.1
    hbar_omega_eV = nrc.HBAR * omega_raw * math.sqrt(nrc.EV2J / (nrc.ANGS2M**2 * nrc.AMU2KG))
    E_rel_direct = 0.5 * omega_raw**2 * dQ**2

    S = pl.huang_rhys_factor(dQ, hbar_omega_eV)
    assert pl.relaxation_energy(S, hbar_omega_eV) == pytest.approx(E_rel_direct, rel=1e-10)


# ---------------------------------------------------------------------------
# effective_frequency
# ---------------------------------------------------------------------------


def _synthetic_parabola(omega_raw, Q0, E0, n=11, span=2.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.linspace(Q0 - span, Q0 + span, n)
    E = 0.5 * omega_raw**2 * (Q - Q0) ** 2 + E0
    if noise:
        E = E + rng.normal(0, noise, size=E.shape)
    return Q, E


def test_effective_frequency_recovers_exact_parabola():
    omega_raw, Q0, E0 = 0.05, 0.3, 1.234
    Q, E = _synthetic_parabola(omega_raw, Q0, E0)

    fit = pl.effective_frequency(Q, E)

    assert fit["Q0"] == pytest.approx(Q0, abs=1e-8)
    assert fit["E0"] == pytest.approx(E0, abs=1e-8)
    assert fit["anharmonicity_rms_eV"] == pytest.approx(0.0, abs=1e-10)
    expected_hbar_omega = pl._HBAR_EVS * omega_raw * math.sqrt(pl._EV2J / (pl._ANGS2M**2 * pl._AMU2KG))
    assert fit["effective_frequency_eV"] == pytest.approx(expected_hbar_omega, rel=1e-8)


def test_effective_frequency_with_fixed_Q0():
    omega_raw, Q0, E0 = 0.06, -0.5, 0.0
    Q, E = _synthetic_parabola(omega_raw, Q0, E0)

    fit = pl.effective_frequency(Q, E, Q0=Q0)

    assert fit["Q0"] == Q0
    assert fit["E0"] == pytest.approx(E0, abs=1e-8)
    expected_hbar_omega = pl._HBAR_EVS * omega_raw * math.sqrt(pl._EV2J / (pl._ANGS2M**2 * pl._AMU2KG))
    assert fit["effective_frequency_eV"] == pytest.approx(expected_hbar_omega, rel=1e-8)


def test_effective_frequency_flags_anharmonicity():
    Q, E = _synthetic_parabola(0.05, 0.0, 0.0, n=15, span=3.0)
    E = E + 0.05 * np.sin(3 * Q)  # deliberately non-parabolic wiggle

    fit = pl.effective_frequency(Q, E)
    assert fit["anharmonicity_rms_eV"] > 0.005


def test_effective_frequency_rejects_non_convex_data():
    Q = np.linspace(-2, 2, 9)
    E = -0.5 * 0.05**2 * Q**2  # upside-down (concave) parabola
    with pytest.raises(ValueError, match="convex"):
        pl.effective_frequency(Q, E)


def test_effective_frequency_rejects_too_few_points():
    with pytest.raises(ValueError, match="3"):
        pl.effective_frequency(np.array([0.0, 1.0]), np.array([0.0, 1.0]))


def test_effective_frequency_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        pl.effective_frequency(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]))


@requires_nonrad
def test_effective_frequency_matches_nonrad_get_omega_from_PES():
    import nonrad.ccd as nrc

    omega_raw, Q0, E0 = 0.045, 0.2, 3.0
    Q, E = _synthetic_parabola(omega_raw, Q0, E0, n=13)

    ours = pl.effective_frequency(Q, E)
    theirs = nrc.get_omega_from_PES(Q, E)

    assert ours["effective_frequency_eV"] == pytest.approx(theirs, rel=1e-6)


# ---------------------------------------------------------------------------
# evaluate_harmonic_pes
# ---------------------------------------------------------------------------


def test_evaluate_harmonic_pes_round_trips_fit():
    omega_raw, Q0, E0 = 0.05, 0.3, 1.234
    Q, E = _synthetic_parabola(omega_raw, Q0, E0)
    fit = pl.effective_frequency(Q, E)

    recomputed = pl.evaluate_harmonic_pes(Q, fit["effective_frequency_eV"], fit["Q0"], fit["E0"])
    np.testing.assert_allclose(recomputed, fit["fitted_energies_eV"], atol=1e-8)
    np.testing.assert_allclose(recomputed, E, atol=1e-8)


# ---------------------------------------------------------------------------
# pl_spectrum
# ---------------------------------------------------------------------------


def test_pl_spectrum_basic_shape():
    spec = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=1.5, effective_frequency_eV=0.04)
    assert isinstance(spec, Spectrum)
    assert spec.kind == "pl"
    assert spec.units == "eV"
    assert spec.is_stick is False
    assert np.all(np.diff(spec.positions) > 0)
    assert spec.intensities.sum() > 0


def test_pl_spectrum_zero_T_weights_sum_to_one():
    spec = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=3.2, effective_frequency_eV=0.03, temperature=0.0)
    assert spec.metadata["vibronic_weights"].sum() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("temperature", [50.0, 150.0, 300.0, 600.0])
def test_pl_spectrum_finite_T_weights_sum_to_one(temperature):
    spec = pl.pl_spectrum(
        E_ZPL=2.0, huang_rhys=2.3, effective_frequency_eV=0.035, temperature=temperature
    )
    assert spec.metadata["vibronic_weights"].sum() == pytest.approx(1.0, abs=1e-6)


def test_pl_spectrum_low_T_limit_matches_zero_T_poissonian():
    """The closed-form thermal generating function must reduce to the
    plain T=0 Poissonian formula in the low-T limit -- checked
    numerically (module docstring part 2), not just algebraically."""
    # T=30K (not T->0 literally): hbar*omega/(kB*T) ~ 13.5 here, giving a
    # tiny but numerically well-behaved n_bar (~1e-6) -- an extremely low
    # T (e.g. 1 K) pushes n_bar down to ~1e-176, which starts stressing
    # floating point (((n_bar+1)/n_bar)**(p/2) individually overflowing
    # before being multiplied by a correspondingly tiny Bessel value) in
    # ways that aren't a physically meaningful check of anything.
    S, hw = 2.3, 0.035
    zero_T = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=S, effective_frequency_eV=hw, temperature=0.0)
    low_T = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=S, effective_frequency_eV=hw, temperature=30.0)

    zero_T_weights = dict(zip(np.round(zero_T.metadata["vibronic_lines_eV"], 6), zero_T.metadata["vibronic_weights"]))
    low_T_weights = dict(zip(np.round(low_T.metadata["vibronic_lines_eV"], 6), low_T.metadata["vibronic_weights"]))
    for line, weight in zero_T_weights.items():
        if weight < 1e-8:
            continue
        assert low_T_weights[line] == pytest.approx(weight, rel=1e-3)


def test_pl_spectrum_zero_huang_rhys_gives_pure_zpl_line():
    spec = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=0.0, effective_frequency_eV=0.03, temperature=0.0)
    weights = spec.metadata["vibronic_weights"]
    assert weights[0] == pytest.approx(1.0)
    assert np.allclose(weights[1:], 0.0)
    peak_energy = spec.positions[np.argmax(spec.intensities)]
    assert peak_energy == pytest.approx(2.0, abs=0.01)


def test_pl_spectrum_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="huang_rhys"):
        pl.pl_spectrum(E_ZPL=2.0, huang_rhys=-1.0, effective_frequency_eV=0.03)
    with pytest.raises(ValueError, match="effective_frequency_eV"):
        pl.pl_spectrum(E_ZPL=2.0, huang_rhys=1.0, effective_frequency_eV=0.0)
    with pytest.raises(ValueError, match="temperature"):
        pl.pl_spectrum(E_ZPL=2.0, huang_rhys=1.0, effective_frequency_eV=0.03, temperature=-10.0)


def test_pl_spectrum_n_max_override_reduces_terms():
    spec = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=1.0, effective_frequency_eV=0.03, n_max=5)
    assert spec.metadata["n_max"] == 5
    assert len(spec.metadata["vibronic_lines_eV"]) == 6  # p = 0..5


# ---------------------------------------------------------------------------
# generate_cc_calculation
# ---------------------------------------------------------------------------


def test_generate_cc_calculation_layout(tmp_path, cdte):
    excited = cdte.copy()
    excited.translate_sites([0], [0.01, 0.0, 0.0], frac_coords=True)
    potcar_path = tmp_path / "POTCAR"
    potcar_path.write_text(_fake_potcar({"Cd": 12.0, "Te": 6.0}))

    out = pl.generate_cc_calculation(
        cdte, excited, tmp_path / "cc", n_points=5, potcar_path=potcar_path
    )

    assert out["manifest_path"].exists()
    assert len(out["entries"]) == 5
    for entry in out["entries"]:
        for branch_key in ("ground_dir", "excited_dir"):
            d = out["output_dir"] / entry[branch_key]
            for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR"):
                assert (d / name).exists(), f"missing {name} in {d}"

    manifest = yaml.safe_load(out["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["n_points"] == 5


def test_generate_cc_calculation_warns_that_its_energies_run_at_ispin1(tmp_path, cdte):
    """The PES is fitted to total energies, the one quantity the ISPIN=1
    defect on the affected VASP 6.6.0 build corrupts (docs/pitfalls.md,
    "Known issues") -- so writing ISPIN=1 here says so, and points to the
    switch."""
    with pytest.warns(UserWarning, match="--force-ispin2") as record:
        pl.generate_cc_calculation(cdte, cdte, tmp_path / "cc", n_points=3)
    message = next(str(w.message) for w in record if "--force-ispin2" in str(w.message))
    assert "total energy" in message
    assert "DOPED_SPECTRA_FORCE_ISPIN2=1" in message


def test_generate_cc_calculation_warns_if_either_branch_is_ispin1(tmp_path, cdte):
    with pytest.warns(UserWarning, match="--force-ispin2"):
        pl.generate_cc_calculation(
            cdte, cdte, tmp_path / "cc", n_points=3,
            ground_incar_settings={"ISPIN": 2}, excited_incar_settings={"ISPIN": 1},
        )


def test_generate_cc_calculation_is_quiet_once_spin_polarised(tmp_path, cdte):
    """Under force_ispin2 every point runs ISPIN=2 with zero moments, and
    there is nothing left to warn about."""
    import warnings

    from doped_spectra.inputs import force_ispin2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with force_ispin2(cdte):
            out = pl.generate_cc_calculation(cdte, cdte, tmp_path / "cc", n_points=3)
    assert not [w for w in caught if "--force-ispin2" in str(w.message)]
    for entry in out["entries"]:
        for branch_key in ("ground_dir", "excited_dir"):
            text = (out["output_dir"] / entry[branch_key] / "INCAR").read_text()
            assert "ISPIN = 2" in text
            assert f"MAGMOM = {len(cdte)}*0.0" in text


def test_generate_cc_calculation_spans_extrapolation_range(tmp_path, cdte):
    excited = cdte.copy()
    excited.translate_sites([0], [0.01, 0.0, 0.0], frac_coords=True)

    out = pl.generate_cc_calculation(
        cdte, excited, tmp_path / "cc", n_points=5, q_range=(-0.5, 1.5)
    )
    fractions = sorted(e["q_fraction"] for e in out["entries"])
    assert fractions[0] == pytest.approx(-0.5)
    assert fractions[-1] == pytest.approx(1.5)
    assert any(f < 0 for f in fractions)
    assert any(f > 1 for f in fractions)


def test_generate_cc_calculation_rejects_too_few_points(tmp_path, cdte):
    with pytest.raises(ValueError, match="n_points"):
        pl.generate_cc_calculation(cdte, cdte, tmp_path / "cc", n_points=2)


def test_generate_cc_calculation_rejects_bad_q_range(tmp_path, cdte):
    with pytest.raises(ValueError, match="q_range"):
        pl.generate_cc_calculation(cdte, cdte, tmp_path / "cc", q_range=(1.0, -1.0))


def test_generate_cc_calculation_accepts_potcar_already_at_destination(tmp_path, cdte):
    """Regression coverage for the same class of bug fixed package-wide:
    potcar_path already inside output_dir must not raise
    shutil.SameFileError (doped_spectra._files.copy_potcar_if_needed)."""
    excited = cdte.copy()
    excited.translate_sites([0], [0.01, 0.0, 0.0], frac_coords=True)
    output_dir = tmp_path / "cc"
    output_dir.mkdir()
    potcar_path = output_dir / "POTCAR"
    potcar_path.write_text(_fake_potcar({"Cd": 12.0, "Te": 6.0}))

    out = pl.generate_cc_calculation(cdte, excited, output_dir, n_points=3, potcar_path=potcar_path)
    assert (out["output_dir"] / out["entries"][0]["ground_dir"] / "POTCAR").exists()


# ---------------------------------------------------------------------------
# parse_cc_calculation (via a monkeypatched _read_final_energy -- see
# that function's own docstring for why a full synthetic vasprun.xml
# isn't needed)
# ---------------------------------------------------------------------------


def test_parse_cc_calculation_round_trip(tmp_path, cdte, monkeypatch):
    excited = cdte.copy()
    excited.translate_sites([0], [0.02, 0.0, 0.0], frac_coords=True)

    out = pl.generate_cc_calculation(cdte, excited, tmp_path / "cc", n_points=7, q_range=(-0.5, 1.5))
    full_dQ = out["delta_Q_amu_sqrt_angstrom"]

    ground_omega, ground_Q0, ground_E0 = 0.05, 0.0, -100.0
    excited_omega, excited_Q0, excited_E0 = 0.045, full_dQ, -97.7

    def _fake_energy(vasprun_path):
        vasprun_path = str(vasprun_path)
        entry = next(e for e in out["entries"] if e["ground_dir"] in vasprun_path or e["excited_dir"] in vasprun_path)
        Q = entry["delta_Q_amu_sqrt_angstrom"]
        if entry["ground_dir"] in vasprun_path:
            return 0.5 * ground_omega**2 * (Q - ground_Q0) ** 2 + ground_E0
        return 0.5 * excited_omega**2 * (Q - excited_Q0) ** 2 + excited_E0

    monkeypatch.setattr(pl, "_read_final_energy", _fake_energy)

    result = pl.parse_cc_calculation(tmp_path / "cc")

    assert result["ground"]["Q0"] == pytest.approx(ground_Q0, abs=1e-6)
    assert result["ground"]["E0"] == pytest.approx(ground_E0, abs=1e-6)
    assert result["ground"]["anharmonic"] is False
    assert result["excited"]["Q0"] == pytest.approx(excited_Q0, abs=1e-6)
    assert result["excited"]["E0"] == pytest.approx(excited_E0, abs=1e-6)
    assert result["E_ZPL_from_PES_eV"] == pytest.approx(excited_E0 - ground_E0, abs=1e-6)
    assert result["delta_Q_amu_sqrt_angstrom"] == pytest.approx(full_dQ)


def test_parse_cc_calculation_warns_on_anharmonic_branch(tmp_path, cdte, monkeypatch):
    excited = cdte.copy()
    excited.translate_sites([0], [0.02, 0.0, 0.0], frac_coords=True)
    out = pl.generate_cc_calculation(cdte, excited, tmp_path / "cc", n_points=9, q_range=(-0.5, 1.5))

    def _fake_energy(vasprun_path):
        vasprun_path = str(vasprun_path)
        entry = next(e for e in out["entries"] if e["ground_dir"] in vasprun_path or e["excited_dir"] in vasprun_path)
        Q = entry["delta_Q_amu_sqrt_angstrom"]
        if entry["ground_dir"] in vasprun_path:
            return 0.5 * 0.05**2 * Q**2 + 0.005 * np.sin(4 * Q)  # deliberately non-parabolic
        return 0.5 * 0.045**2 * (Q - 1.0) ** 2

    monkeypatch.setattr(pl, "_read_final_energy", _fake_energy)

    with pytest.warns(UserWarning, match="anharmonic"):
        result = pl.parse_cc_calculation(tmp_path / "cc")
    assert result["ground"]["anharmonic"] is True


def test_parse_cc_calculation_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pl.parse_cc_calculation(tmp_path / "does_not_exist")


def test_parse_cc_calculation_wrong_schema_version_raises(tmp_path):
    d = tmp_path / "cc"
    d.mkdir()
    (d / "cc_manifest.yaml").write_text(yaml.safe_dump({"schema_version": 999, "entries": []}))
    with pytest.raises(ValueError, match="schema_version"):
        pl.parse_cc_calculation(d)


# ---------------------------------------------------------------------------
# Plotting smoke tests
# ---------------------------------------------------------------------------


def test_plot_configuration_coordinate_diagram_smoke():
    import matplotlib

    matplotlib.use("Agg")
    from doped_spectra.plotting import plot_configuration_coordinate_diagram

    Q_g, E_g = _synthetic_parabola(0.05, 0.0, 0.0)
    Q_e, E_e = _synthetic_parabola(0.045, 1.5, 2.0)
    fit_g, fit_e = pl.effective_frequency(Q_g, E_g), pl.effective_frequency(Q_e, E_e)
    cc_result = {
        "ground": {"Q": Q_g, "energies_eV": E_g, "anharmonic": False, **fit_g},
        "excited": {"Q": Q_e, "energies_eV": E_e, "anharmonic": False, **fit_e},
        "delta_Q_amu_sqrt_angstrom": 1.5,
        "E_ZPL_from_PES_eV": fit_e["E0"] - fit_g["E0"],
    }

    ax = plot_configuration_coordinate_diagram(cc_result)
    assert ax.get_legend() is not None
    assert ax.get_xlabel()
    assert ax.get_ylabel()


def test_plot_pl_spectrum_smoke():
    import matplotlib

    matplotlib.use("Agg")
    from doped_spectra.plotting import plot_pl_spectrum

    spec = pl.pl_spectrum(E_ZPL=2.0, huang_rhys=1.5, effective_frequency_eV=0.04, temperature=150.0)
    ax = plot_pl_spectrum(spec)
    assert ax.get_xlabel()
    assert len(ax.lines) >= 1


def test_plot_pl_spectrum_skips_vibronic_lines_without_metadata():
    import matplotlib

    matplotlib.use("Agg")
    from doped_spectra.plotting import plot_pl_spectrum

    e = np.linspace(1.0, 3.0, 100)
    spec = Spectrum(positions=e, intensities=np.exp(-((e - 2.0) ** 2)), kind="pl", units="eV", is_stick=False)
    ax = plot_pl_spectrum(spec)  # no vibronic_lines_eV in metadata -- must not raise
    assert len(ax.lines) == 1


# ---------------------------------------------------------------------------
# TODO(real fixture)
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason="TODO: pin delta_Q/huang_rhys_factor/effective_frequency against real "
    "CC_templated_NB_V_Cd_*.ipynb output from Kavanagh et al.'s Zenodo archive "
    "(DOI 10.5281/zenodo.4541602) -- checked directly while writing this module: "
    "NOT already present in this environment (searched the whole filesystem, no "
    "match), and the single downloadable archive is 4.8 GB, not fetched here. "
    "Also note (module docstring part 4): the published V_Cd carrier-capture PES "
    "is explicitly flagged anharmonic by the paper itself, so even once fetched, "
    "only a metastability/anharmonicity-free portion of that dataset (if any) "
    "would be a fair target for this module's harmonic fit."
)
def test_pin_against_real_cc_diagram_v_cd():
    raise NotImplementedError
