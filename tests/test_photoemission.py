"""Round-trip and behaviour tests for doped_spectroscopy.photoemission.

Galore itself (GPL v3, optional -- see photoemission.py's module
docstring part 1) is imported lazily inside photoemission.py, never at
module import time, so ``import doped_spectroscopy.photoemission`` must
never fail even when Galore isn't installed --
test_import_without_galore checks this directly, and
test_require_galore_raises_when_absent simulates absence via
monkeypatching ``importlib.util.find_spec`` (Galore actually *is*
installed in this dev/CI environment, and uninstalling it here would be
destructive and would break every other test in this file, so absence is
simulated rather than arranged for real).

Tests that need Galore's real broadening/photoionisation-cross-section
weighting maths are gated with ``requires_galore``
(``pytest.mark.skipif``), and use a hand-built ``pymatgen.
electronic_structure.dos.CompleteDos`` (monkeypatching
``photoemission._load_vasprun_dos``) rather than a full synthetic
vasprun.xml -- vasprun.xml's PDOS parsing is pymatgen's own well-tested
code (not something this module reimplements, see the module docstring
part 2), so there is nothing project-specific to gain from re-deriving a
valid ``<partial>`` DOS block by hand; the ``CompleteDos`` object it
would eventually produce is the actual interface point.

TODO(real PDOS fixture): none of tests/data/'s existing fixtures has a
usable LORBIT=11 PDOS vasprun.xml (checked: no ``<partial>`` DOS block
is currently tracked anywhere under tests/data/) -- see
test_pin_against_real_pdos_vasprun below, mirroring the analogous
skipped TODO tests in test_nmr.py/test_xps.py/test_xas.py/test_optical.py.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Kpoints

yaml = pytest.importorskip("yaml")

import doped_spectroscopy.photoemission as pe  # noqa: E402
from doped_spectroscopy.core import Spectrum  # noqa: E402

GALORE_AVAILABLE = importlib.util.find_spec("galore") is not None
requires_galore = pytest.mark.skipif(not GALORE_AVAILABLE, reason="galore not installed")


# ---------------------------------------------------------------------------
# Fixtures / synthetic-data builders
# ---------------------------------------------------------------------------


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


def _synthetic_complete_dos(structure: Structure, extra_peak_site_indices=(), extra_peak_center=1.0,
                             extra_peak_amplitude=0.6, efermi=0.0, npts=300):
    """A minimal, hand-built ``CompleteDos`` for ``structure``: every site
    gets a broad 's'+'p' background; sites in ``extra_peak_site_indices``
    additionally get a narrow Gaussian peak at ``extra_peak_center`` (eV,
    already in the "relative to E_F" convention, i.e. what
    ``align_to_efermi`` would produce) on their 'p' orbital -- the
    synthetic stand-in for "a defect state introduced in the gap, mostly
    on these atoms", exercising both the whole-cell (``photoemission_
    spectrum``) and atom-subset (``atom_subset_photoemission_spectrum``)
    code paths against a spectrum with a feature that IS/ISN'T visible
    depending which atoms are summed.
    """
    from pymatgen.electronic_structure.core import Orbital, Spin
    from pymatgen.electronic_structure.dos import CompleteDos, Dos

    energies = np.linspace(-6.0, 6.0, npts) + efermi
    rel = energies - efermi

    def _background(center, width=1.0, amp=0.3):
        return amp * np.exp(-((rel - center) ** 2) / (2 * width**2)) + 0.02

    pdoss = {}
    for i, site in enumerate(structure):
        s_density = _background(-4.0, amp=0.25)
        p_density = _background(-2.5, amp=0.35)
        if i in extra_peak_site_indices:
            p_density = p_density + extra_peak_amplitude * np.exp(
                -((rel - extra_peak_center) ** 2) / (2 * 0.15**2)
            )
        pdoss[site] = {
            Orbital.s: {Spin.up: s_density},
            Orbital.px: {Spin.up: p_density},
        }

    total_density = {Spin.up: sum(
        pdoss[site][orb][Spin.up] for site in pdoss for orb in pdoss[site]
    )}
    total_dos = Dos(efermi, energies, total_density)
    return CompleteDos(structure, total_dos, pdoss)


# ---------------------------------------------------------------------------
# Galore-absent behaviour (item 6: no error at import time, clean skip)
# ---------------------------------------------------------------------------


def test_import_without_galore_never_raises():
    """The module itself must be importable with no Galore-dependent code
    running at import time -- already true by construction (this test
    file's own successful collection proves the plain import works), but
    checked explicitly and independently of whether Galore happens to be
    installed in this environment."""
    import doped_spectroscopy.photoemission  # noqa: F401


def test_photoemission_available_reflects_environment():
    assert pe.photoemission_available() is GALORE_AVAILABLE


def test_require_galore_raises_clean_importerror_when_absent(monkeypatch):
    monkeypatch.setattr(pe.importlib.util, "find_spec", lambda name: None)
    assert pe.photoemission_available() is False
    with pytest.raises(ImportError, match="photoemission"):
        pe._require_galore()


@pytest.mark.parametrize(
    "func_name",
    ["photoemission_spectrum", "atom_subset_photoemission_spectrum"],
)
def test_public_functions_raise_clean_importerror_when_galore_absent(monkeypatch, func_name):
    monkeypatch.setattr(pe.importlib.util, "find_spec", lambda name: None)
    func = getattr(pe, func_name)
    with pytest.raises(ImportError, match="galore\\[vasp\\]|photoemission"):
        if func_name == "atom_subset_photoemission_spectrum":
            func("does_not_matter.xml", [0])
        else:
            func("does_not_matter.xml")


# ---------------------------------------------------------------------------
# Setup: generate_pdos_calculation
# ---------------------------------------------------------------------------


def test_generate_pdos_calculation_writes_files_and_manifest(tmp_path, cdte):
    potcar_path = tmp_path / "POTCAR"
    potcar_path.write_text(_fake_potcar({"Cd": 12.0, "Te": 6.0}))
    kpoints = Kpoints.gamma_automatic((4, 4, 4))

    out = pe.generate_pdos_calculation(
        cdte, tmp_path / "pdos", kpoints, potcar_path=potcar_path
    )

    output_dir = out["output_dir"]
    assert (output_dir / "POSCAR").exists()
    assert (output_dir / "INCAR").exists()
    assert (output_dir / "KPOINTS").exists()
    assert (output_dir / "POTCAR").exists()

    incar_text = (output_dir / "INCAR").read_text()
    assert "LORBIT" in incar_text
    assert "ISMEAR" in incar_text

    manifest = yaml.safe_load(out["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    prov = manifest["provenance"]
    assert prov["ismear"] == -5  # real (non-Gamma-only) k-mesh -> tetrahedra kept
    assert prov["nbands"] == out["nbands"]
    assert prov["vasp_binary"] == "vasp_std"


def test_generate_pdos_calculation_falls_back_to_gaussian_on_gamma_only(tmp_path, cdte):
    potcar_path = tmp_path / "POTCAR"
    potcar_path.write_text(_fake_potcar({"Cd": 12.0, "Te": 6.0}))
    kpoints = Kpoints.gamma_automatic((1, 1, 1))

    with pytest.warns(UserWarning, match="single Gamma point"):
        out = pe.generate_pdos_calculation(
            cdte, tmp_path / "pdos_gamma", kpoints, potcar_path=potcar_path
        )

    manifest = yaml.safe_load(out["manifest_path"].read_text())
    assert manifest["provenance"]["ismear"] == 0  # tetrahedra unusable at a single k-point


def test_generate_pdos_calculation_accepts_potcar_already_at_destination(tmp_path, cdte):
    """Regression test: a natural way to call generate_pdos_calculation is
    to have already placed the POTCAR directly at output_dir/POTCAR before
    calling -- src and dst then resolve to the same file, which used to
    raise shutil.SameFileError (see doped_spectroscopy._files.
    copy_potcar_if_needed, now used here instead of a bare shutil.copy)."""
    output_dir = tmp_path / "pdos"
    output_dir.mkdir()
    potcar_path = output_dir / "POTCAR"
    potcar_path.write_text(_fake_potcar({"Cd": 12.0, "Te": 6.0}))
    kpoints = Kpoints.gamma_automatic((4, 4, 4))

    out = pe.generate_pdos_calculation(cdte, output_dir, kpoints, potcar_path=potcar_path)

    assert (out["output_dir"] / "POTCAR").exists()


def test_generate_pdos_calculation_requires_nbands_or_potcar(tmp_path, cdte):
    kpoints = Kpoints.gamma_automatic((4, 4, 4))
    with pytest.raises(ValueError):
        pe.generate_pdos_calculation(cdte, tmp_path / "pdos_bad", kpoints)


# ---------------------------------------------------------------------------
# Parsing (whole-cell + atom-subset), gated on real Galore being importable
# ---------------------------------------------------------------------------


@requires_galore
def test_photoemission_spectrum_round_trip(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte, efermi=0.7)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.7, cdte))

    spectrum = pe.photoemission_spectrum("fake_vasprun.xml", weighting="alka", gaussian=0.3)

    assert isinstance(spectrum, Spectrum)
    assert spectrum.kind == "photoemission"
    assert spectrum.units == "eV"
    assert spectrum.metadata["efermi_eV"] == 0.7
    assert spectrum.metadata["aligned_to_efermi"] is True
    assert spectrum.metadata["flipx"] is True
    assert spectrum.intensities.sum() > 0
    assert "Cd" in spectrum.metadata["pdos_by_element_orbital"]
    assert "Te" in spectrum.metadata["pdos_by_element_orbital"]


@requires_galore
@pytest.mark.parametrize("weighting", ["he2", "alka", "yeh_haxpes", None])
def test_photoemission_spectrum_weightings(monkeypatch, cdte, weighting):
    """The three named regimes (UPS/XPS/HAXPES) and the unweighted case
    -- see the module docstring part 3 for what each represents. The
    fourth regime (an arbitrary-keV HAXPES energy, Scofield fit) is
    covered separately by
    test_arbitrary_kev_weighting_xfails_under_numpy2 below -- it is
    currently broken by a confirmed Galore/NumPy>=2.0 incompatibility
    unrelated to this module (see the module docstring's "Known
    environment issues" box)."""
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    spectrum = pe.photoemission_spectrum("fake_vasprun.xml", weighting=weighting, gaussian=0.3)
    assert spectrum.intensities.sum() > 0
    assert spectrum.metadata["weighting"] == weighting


@requires_galore
@pytest.mark.xfail(
    reason="Galore's get_cross_sections_scofield (the arbitrary-keV/"
    "HAXPES weighting path) calls numpy.fromstring in binary mode, "
    "removed in numpy>=2.0 -- a confirmed Galore/numpy incompatibility, "
    "not a bug in this module; see photoemission.py's module docstring, "
    "'Known environment issues'.",
    strict=False,
)
def test_arbitrary_keV_weighting(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    spectrum = pe.photoemission_spectrum("fake_vasprun.xml", weighting=6.0, gaussian=0.3)
    assert spectrum.intensities.sum() > 0


@requires_galore
def test_photoemission_spectrum_rejects_out_of_range_scofield_energy(monkeypatch, cdte):
    """He(II)'s 40.8 eV UPS energy is below Galore's 1 keV Scofield floor
    -- passing it as a bare float must fail loudly (from Galore itself),
    not silently give a wrong/empty spectrum; the correct route for UPS
    is the "he2" tabulated preset (REGIMES["UPS"])."""
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    with pytest.raises(ValueError):
        pe.photoemission_spectrum("fake_vasprun.xml", weighting=0.0408)


@requires_galore
def test_photoemission_spectrum_flipx_negates_aligned_axis(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte, efermi=0.5)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.5, cdte))

    flipped = pe.photoemission_spectrum("fake.xml", weighting=None, flipx=True, align_to_efermi=True)
    unflipped = pe.photoemission_spectrum("fake.xml", weighting=None, flipx=False, align_to_efermi=True)

    # flipped.positions is the negation of unflipped.positions as a SET,
    # not index-by-index -- both are returned in ascending order (see
    # test_photoemission_spectrum_flipx_returns_ascending_positions
    # below), and negating an ascending array reverses it, so comparing
    # sorted values (rather than raw arrays) is what actually matches the
    # documented contract.
    np.testing.assert_allclose(np.sort(flipped.positions), np.sort(-unflipped.positions))


@requires_galore
def test_photoemission_spectrum_flipx_returns_ascending_positions(monkeypatch, cdte):
    """Regression test: flipx=True (the default) used to return strictly
    *descending* positions (Galore's own energy grid is ascending;
    negating it for the binding-energy convention leaves it descending),
    which silently breaks numpy.interp/trapz-based downstream code (e.g.
    compare_bulk_defect_pdos's gap_excess) rather than raising -- see
    photoemission.py's module docstring, "Fermi-level referencing"."""
    dos = _synthetic_complete_dos(cdte, efermi=0.5)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.5, cdte))

    flipped = pe.photoemission_spectrum("fake.xml", weighting=None, flipx=True, align_to_efermi=True)

    assert np.all(np.diff(flipped.positions) > 0)
    # intensities must be reordered in lockstep, not just positions.
    assert flipped.intensities.shape == flipped.positions.shape


@requires_galore
def test_photoemission_spectrum_flipx_reorders_intensities_in_lockstep(monkeypatch, cdte):
    """The sort must move intensities together with positions, not just
    make positions ascending while leaving intensities in their old
    (now-mismatched) order -- checked via a distinctive peak's location,
    not just array shapes."""
    dos = _synthetic_complete_dos(cdte, extra_peak_site_indices=[0], extra_peak_center=1.0)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    unflipped = pe.photoemission_spectrum("fake.xml", weighting=None, flipx=False, align_to_efermi=False)
    flipped = pe.photoemission_spectrum("fake.xml", weighting=None, flipx=True, align_to_efermi=False)

    peak_energy_unflipped = unflipped.positions[np.argmax(unflipped.intensities)]
    peak_energy_flipped = flipped.positions[np.argmax(flipped.intensities)]
    assert peak_energy_flipped == pytest.approx(-peak_energy_unflipped, abs=0.05)


@requires_galore
def test_atom_subset_photoemission_spectrum_isolates_extra_peak(monkeypatch, cdte):
    """The atom-subset projection (module docstring part 4) should show
    the extra in-gap peak when it's on the summed sites, and should NOT
    when it isn't -- the whole point of projecting onto a defect motif
    instead of the whole cell."""
    te_indices = [i for i, s in enumerate(cdte) if s.specie.symbol == "Te"]
    cd_indices = [i for i, s in enumerate(cdte) if s.specie.symbol == "Cd"]
    dos = _synthetic_complete_dos(cdte, extra_peak_site_indices=te_indices[:1], extra_peak_center=1.0)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    # Single-site vs. single-site (same subset size): the one Te site
    # carrying the synthetic extra peak vs. one Cd site that doesn't.
    on_peak = pe.atom_subset_photoemission_spectrum(
        "fake.xml", site_indices=te_indices[:1], weighting=None, align_to_efermi=False, flipx=False,
    )
    off_peak = pe.atom_subset_photoemission_spectrum(
        "fake.xml", site_indices=cd_indices[:1], weighting=None, align_to_efermi=False, flipx=False,
    )

    window = (on_peak.positions > 0.5) & (on_peak.positions < 1.5)
    assert on_peak.intensities[window].max() > off_peak.intensities[window].max()
    assert on_peak.metadata["projection"] == "atom_subset"
    assert on_peak.metadata["site_indices"] == te_indices[:1]


@requires_galore
def test_atom_subset_photoemission_spectrum_rejects_bad_index(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    with pytest.raises(IndexError):
        pe.atom_subset_photoemission_spectrum("fake.xml", site_indices=[999])


@requires_galore
def test_compare_bulk_defect_pdos_flags_gap_excess(monkeypatch, cdte):
    te_indices = [i for i, s in enumerate(cdte) if s.specie.symbol == "Te"]
    bulk_dos = _synthetic_complete_dos(cdte)
    defect_dos = _synthetic_complete_dos(cdte, extra_peak_site_indices=te_indices[:2], extra_peak_center=1.0)

    def _fake_load(path):
        return (defect_dos, 0.0, cdte) if "defect" in str(path) else (bulk_dos, 0.0, cdte)

    monkeypatch.setattr(pe, "_load_vasprun_dos", _fake_load)

    result = pe.compare_bulk_defect_pdos(
        "bulk.xml", "defect.xml", gap_window=(-1.5, 1.5), weighting=None,
        align_to_efermi=False, flipx=False,
    )

    assert result["bulk"].metadata["role"] == "bulk"
    assert result["defect"].metadata["role"] == "defect"
    assert "gap_excess" in result
    assert result["gap_excess"]["integrated_excess"] > 0  # the extra defect peak shows up as excess


@requires_galore
def test_compare_bulk_defect_pdos_rejects_bad_gap_window(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    with pytest.raises(ValueError):
        pe.compare_bulk_defect_pdos("bulk.xml", "defect.xml", gap_window=(2.0, 1.0))


@requires_galore
def test_three_regime_spectra_returns_ups_xps_haxpes(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    spectra = pe.three_regime_spectra("fake.xml", gaussian=0.3)

    assert set(spectra) == {"UPS", "XPS", "HAXPES"}
    for name, spectrum in spectra.items():
        assert spectrum.metadata["regime"] == name
        assert spectrum.intensities.sum() > 0
    # Different photoionisation cross-sections -> different absolute
    # scales (the reason plot_photoemission_regimes always normalises).
    totals = {name: s.intensities.sum() for name, s in spectra.items()}
    assert len(set(totals.values())) == 3


# ---------------------------------------------------------------------------
# Plotting (smoke tests -- full styling coverage lives in test_plotting.py
# equivalents for the other techniques, if any; here we just check the
# functions run and return an Axes without needing a display)
# ---------------------------------------------------------------------------


@requires_galore
def test_plot_photoemission_comparison_smoke(monkeypatch, cdte):
    import matplotlib

    matplotlib.use("Agg")
    from doped_spectroscopy.plotting import plot_photoemission_comparison

    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    bulk = pe.photoemission_spectrum("bulk.xml", weighting="alka")
    defect = pe.photoemission_spectrum("defect.xml", weighting="alka")

    ax = plot_photoemission_comparison(
        {"bulk": bulk, "defect": defect}, bulk_label="bulk", gap_window=(-1.0, 1.0)
    )
    assert ax.get_legend() is not None


@requires_galore
def test_plot_photoemission_regimes_smoke(monkeypatch, cdte):
    import matplotlib

    matplotlib.use("Agg")
    from doped_spectroscopy.plotting import plot_photoemission_regimes

    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    spectra = pe.three_regime_spectra("fake.xml")

    ax = plot_photoemission_regimes(spectra)
    assert ax.get_legend() is not None


# ---------------------------------------------------------------------------
# TODO(real fixture)
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason="TODO: no tests/data/ fixture has a LORBIT=11 PDOS vasprun.xml "
    "yet (checked: no <partial> DOS block currently tracked). Add one "
    "(e.g. a small CdTe bulk PDOS run) and pin photoemission_spectrum's "
    "output against it directly, mirroring test_nmr.py's "
    "test_pin_against_real_lefg_outcar / test_xps.py's "
    "test_pin_against_real_outcar_final_state."
)
def test_pin_against_real_pdos_vasprun():
    raise NotImplementedError
