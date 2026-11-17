"""Round-trip and behaviour tests for doped_spectra.photoemission.

Galore itself (GPL v3, optional -- see photoemission.py's module
docstring part 1) is imported lazily inside photoemission.py, never at
module import time, so ``import doped_spectra.photoemission`` must
never fail even when Galore isn't installed --
test_import_without_galore checks this directly, and
test_require_galore_raises_when_absent simulates absence by evicting
``galore`` from ``sys.modules`` and making the next import of it fail
(Galore actually *is* installed in this dev/CI environment, and
uninstalling it here would be destructive and would break every other
test in this file, so absence is simulated rather than arranged for
real). The pkg_resources-specific case raises its ``ModuleNotFoundError``
at the import boundary directly, rather than making ``pkg_resources``
unimportable and leaving Galore's own module body to trip over it -- see
``_simulate_pkg_resources_missing`` for why that indirection was only
valid against a Galore build that still has the bug. This is a real
change from an earlier version of
these tests, which monkeypatched ``importlib.util.find_spec`` instead --
that only worked because ``photoemission_available``/``_require_galore``
themselves used to call ``find_spec`` rather than actually attempting
``import galore``; see those functions' own docstrings for why a bare
``find_spec`` check turned out not to be enough (it says a module is
importable without ever executing it, so it can't see an ``ImportError``
buried inside the module's own top-level code).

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

import builtins
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Kpoints

yaml = pytest.importorskip("yaml")

import doped_spectra.photoemission as pe  # noqa: E402
from doped_spectra.core import Spectrum  # noqa: E402

# photoemission_available() actually attempts `import galore` (see its own
# docstring for why find_spec alone isn't reliable here) -- reused for the
# skip gate too, so a galore that's on disk but broken (e.g. the
# pkg_resources bug _require_galore gives an actionable message for) skips
# these tests instead of failing them outright.
GALORE_AVAILABLE = pe.photoemission_available()
requires_galore = pytest.mark.skipif(not GALORE_AVAILABLE, reason="galore not installed")


def _version_tuple(distribution: str) -> tuple[int, ...] | None:
    import re
    from importlib.metadata import PackageNotFoundError, version

    try:
        return tuple(int(part) for part in re.findall(r"\d+", version(distribution))[:3])
    except PackageNotFoundError:
        return None


# Galore's arbitrary-keV (Scofield) path read its fit coefficients with
# numpy.fromstring in binary mode up to the 0.9.2 PyPI release; NumPy 2.0
# removed that, and Galore's master (and 0.10.0) read them with
# numpy.frombuffer. A version number does not say which an environment has:
# the audit's environment reports galore 0.9.2 and has the frombuffer fix
# (a build from master), so a version condition turned a working install
# into a strict XPASS. The condition is therefore the defect itself: does
# the installed Galore raise NumPy's "binary mode of fromstring" error on
# the call this test makes? Only that upstream defect is expected to fail;
# every other outcome, including any other exception, must pass or fail on
# its own merits (strict=True).
def _scofield_has_the_fromstring_defect() -> bool:
    try:
        from galore.cross_sections import get_cross_sections_scofield
    except ImportError:
        return False
    # Called directly: galore.get_cross_sections catches this ValueError and
    # re-raises a generic "Weighting not understood", which hides the cause.
    try:
        get_cross_sections_scofield(6.0, elements=["Te"])  # keV, as the test asks
    except ValueError as exc:
        return "fromstring" in str(exc)
    return False


_SCOFIELD_BROKEN = _scofield_has_the_fromstring_defect()


def _evict_galore_from_sys_modules(monkeypatch):
    """Force the next ``import galore`` to actually re-execute galore's
    module body (not just return the already-imported, cached module) --
    needed for both ``_simulate_galore_absent`` (below) and the
    pkg_resources-specific simulation, which both rely on a *fresh* import
    actually failing, not a cached success being returned unconditionally.
    """
    for name in list(sys.modules):
        if name == "galore" or name.startswith("galore."):
            monkeypatch.delitem(sys.modules, name, raising=False)


def _simulate_galore_absent(monkeypatch):
    """Make the next ``import galore`` raise ``ModuleNotFoundError``,
    simulating Galore genuinely not being installed."""
    _evict_galore_from_sys_modules(monkeypatch)
    monkeypatch.setitem(sys.modules, "galore", None)


def _simulate_pkg_resources_missing(monkeypatch):
    """Make the next ``import galore`` raise ``ModuleNotFoundError: No
    module named 'pkg_resources'`` -- the exact failure Galore 0.9.2's own
    ``cross_sections.py`` produces from its top-level ``from pkg_resources
    import resource_filename`` when pkg_resources isn't importable.

    Raised directly at the import boundary, rather than by making
    ``pkg_resources`` itself unimportable and relying on Galore's module
    body to trip over it. That indirection only reproduced the bug when the
    *installed* Galore actually still had it -- and it is already fixed on
    Galore's master branch (commit 1e66eb9, which switched to
    ``importlib.resources``), while a Galore installed from there still
    reports version 0.9.2, because upstream never tagged a release
    afterwards. On such an install ``import galore`` simply succeeded,
    ``photoemission_available()`` returned True, and this test failed while
    ``_require_galore`` was working exactly as intended.

    What is under test is how *this* package reacts to that ImportError --
    Galore's own behaviour is Galore's business -- so the exception is
    injected instead of being coaxed out of a third party, which keeps the
    test true whichever Galore build happens to be installed. Mirrors
    tests/test_ir.py's ``_make_phonopy_import_fail``.
    """
    _evict_galore_from_sys_modules(monkeypatch)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "galore" or name.startswith("galore."):
            raise ModuleNotFoundError(
                "No module named 'pkg_resources'", name="pkg_resources"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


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
# Low-level unit tests: _truncate_occupied_dos / _warn_if_semicore_suspected
# ---------------------------------------------------------------------------


@requires_galore
def test_truncate_occupied_dos_zeroes_above_efermi_only(cdte):
    dos = _synthetic_complete_dos(cdte, efermi=0.5)
    truncated = pe._truncate_occupied_dos(dos, efermi=0.5)

    above = truncated.energies > 0.5
    below = ~above
    assert np.all(truncated.get_densities()[above] == 0.0)
    assert np.any(truncated.get_densities()[below] > 0.0)  # occupied side untouched


@requires_galore
def test_truncate_occupied_dos_does_not_mutate_original(cdte):
    dos = _synthetic_complete_dos(cdte, efermi=0.5)
    original_densities = dos.get_densities().copy()

    pe._truncate_occupied_dos(dos, efermi=0.5)

    np.testing.assert_array_equal(dos.get_densities(), original_densities)


@requires_galore
def test_truncate_occupied_dos_noop_when_nothing_above_efermi(cdte):
    # Built with a low embedded energy grid (-6..6), then truncated
    # against a much higher efermi -- decoupling the two is what puts
    # the whole grid comfortably below the truncation cutoff.
    dos = _synthetic_complete_dos(cdte, efermi=0.0)
    truncated = pe._truncate_occupied_dos(dos, efermi=200.0)
    assert truncated is dos  # short-circuited, no copy made


def _dos_with_deep_state(cdte, deep_energy=-50.0, deep_amplitude=10.0):
    """A CompleteDos spanning a wide range (-60..10 eV) with a small
    valence-like background near E_F=0 plus an isolated peak at
    ``deep_energy`` -- the stand-in for a semi-core POTCAR's Fe 3p/Na
    2p/O 2s-like states (module docstring: Fe 3p observed at ~-50 eV)."""
    from pymatgen.electronic_structure.core import Orbital, Spin
    from pymatgen.electronic_structure.dos import CompleteDos, Dos

    energies = np.linspace(-60.0, 10.0, 1400)
    valence = 0.3 * np.exp(-((energies - (-2.0)) ** 2) / (2 * 1.0**2))
    deep = deep_amplitude * np.exp(-((energies - deep_energy) ** 2) / (2 * 0.3**2))
    density = valence + deep
    pdoss = {site: {Orbital.s: {Spin.up: density.copy()}} for site in cdte}
    total_dos = Dos(0.0, energies, {Spin.up: density * len(cdte)})
    return CompleteDos(cdte, total_dos, pdoss)


def test_warn_if_semicore_suspected_fires_on_deep_structure(cdte):
    dos = _dos_with_deep_state(cdte)
    with pytest.warns(UserWarning, match="semi-core"):
        pe._warn_if_semicore_suspected(dos, efermi=0.0, xmin=None, caller="test_caller")


def test_warn_if_semicore_suspected_silent_without_deep_structure(cdte):
    dos = _synthetic_complete_dos(cdte, efermi=0.0)  # only -6..6 eV, nothing deep
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pe._warn_if_semicore_suspected(dos, efermi=0.0, xmin=None, caller="test_caller")


def test_warn_if_semicore_suspected_silent_when_xmin_given(cdte):
    dos = _dos_with_deep_state(cdte)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # xmin given -> caller already restricted the window explicitly
        pe._warn_if_semicore_suspected(dos, efermi=0.0, xmin=-15.0, caller="test_caller")


# ---------------------------------------------------------------------------
# Galore-absent behaviour (item 6: no error at import time, clean skip)
# ---------------------------------------------------------------------------


def test_import_without_galore_never_raises():
    """The module itself must be importable with no Galore-dependent code
    running at import time -- already true by construction (this test
    file's own successful collection proves the plain import works), but
    checked explicitly and independently of whether Galore happens to be
    installed in this environment."""
    import doped_spectra.photoemission  # noqa: F401


def test_photoemission_available_reflects_environment():
    assert pe.photoemission_available() is GALORE_AVAILABLE


def test_require_galore_raises_clean_importerror_when_absent(monkeypatch):
    _simulate_galore_absent(monkeypatch)
    assert pe.photoemission_available() is False
    with pytest.raises(ImportError, match="photoemission"):
        pe._require_galore()


@pytest.mark.parametrize(
    "func_name",
    ["photoemission_spectrum", "atom_subset_photoemission_spectrum"],
)
def test_public_functions_raise_clean_importerror_when_galore_absent(monkeypatch, func_name):
    _simulate_galore_absent(monkeypatch)
    func = getattr(pe, func_name)
    with pytest.raises(ImportError, match="galore\\[vasp\\]|photoemission"):
        if func_name == "atom_subset_photoemission_spectrum":
            func("does_not_matter.xml", [0])
        else:
            func("does_not_matter.xml")


def test_require_galore_gives_actionable_message_for_missing_pkg_resources(monkeypatch):
    """The bug this task fixes, pinned directly: galore installed but its
    own top-level ``from pkg_resources import resource_filename`` (still
    present as of its latest PyPI release, 0.9.2) fails -- must give an
    actionable message (setuptools pin / git-install workaround), not a
    bare ``ModuleNotFoundError: No module named 'pkg_resources'`` bubbling
    up from inside galore's own code with no indication of the real cause.
    """
    _simulate_pkg_resources_missing(monkeypatch)
    assert pe.photoemission_available() is False
    with pytest.raises(ImportError, match="pkg_resources") as excinfo:
        pe._require_galore()
    message = str(excinfo.value)
    assert "setuptools<81" in message
    assert "git+https://github.com/SMTG-Bham/galore.git" in message
    # The original ModuleNotFoundError must still be chained, not swallowed.
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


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
    raise shutil.SameFileError (see doped_spectra._files.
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
    covered separately by test_arbitrary_keV_weighting below -- broken
    by a Galore/NumPy>=2.0 incompatibility unrelated to this module on
    Galore < 0.10.0, fixed in 0.10.0 (see the module docstring's "Known
    environment issues" box)."""
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    spectrum = pe.photoemission_spectrum("fake_vasprun.xml", weighting=weighting, gaussian=0.3)
    assert spectrum.intensities.sum() > 0
    assert spectrum.metadata["weighting"] == weighting


@requires_galore
@pytest.mark.xfail(
    condition=_SCOFIELD_BROKEN,
    reason="the installed Galore's get_cross_sections_scofield (the arbitrary-keV/"
    "HAXPES weighting path) calls numpy.fromstring in binary mode, "
    "removed in numpy>=2.0 -- an upstream Galore/numpy defect (PyPI 0.9.2), "
    "fixed on Galore's master and in 0.10.0, not a bug in this module; see "
    "photoemission.py's module docstring, 'Known environment issues'.",
    strict=True,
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
    # extra_peak_center=1.0 (default) sits above E_F -- occupied_only=False
    # here since this test is about sort/lockstep behaviour, not about
    # occupied_only's own truncation (which would remove this peak).
    dos = _synthetic_complete_dos(cdte, extra_peak_site_indices=[0], extra_peak_center=1.0)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    unflipped = pe.photoemission_spectrum(
        "fake.xml", weighting=None, flipx=False, align_to_efermi=False, occupied_only=False
    )
    flipped = pe.photoemission_spectrum(
        "fake.xml", weighting=None, flipx=True, align_to_efermi=False, occupied_only=False
    )

    peak_energy_unflipped = unflipped.positions[np.argmax(unflipped.intensities)]
    peak_energy_flipped = flipped.positions[np.argmax(flipped.intensities)]
    assert peak_energy_flipped == pytest.approx(-peak_energy_unflipped, abs=0.05)


# ---------------------------------------------------------------------------
# occupied_only: UPS/XPS/HAXPES only ever probe occupied electrons -- see
# the module docstring's "Occupied-only truncation" section for the real
# bug (Na4Fe3(PO4)2(P2O7), PBE+U gap 3.0 eV) this fixes.
# ---------------------------------------------------------------------------


@requires_galore
def test_photoemission_spectrum_occupied_only_removes_unoccupied_states(monkeypatch, cdte):
    """Reproduces the reported bug directly: a wide-gap system with a
    large, purely-unoccupied peak inside the gap (the synthetic stand-in
    for Na4Fe3(PO4)2(P2O7)'s empty minority-spin Fe 3d peak at -3.29 eV
    inside a 3.0 eV gap) must not survive when occupied_only=True
    (default), and must survive when occupied_only=False."""
    dos = _synthetic_complete_dos(
        cdte, extra_peak_site_indices=[0], extra_peak_center=1.5, extra_peak_amplitude=5.0
    )
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    truncated = pe.photoemission_spectrum(
        "fake.xml", weighting=None, gaussian=0.2, align_to_efermi=False, flipx=False,
    )  # occupied_only=True is the default
    full = pe.photoemission_spectrum(
        "fake.xml", weighting=None, gaussian=0.2, align_to_efermi=False, flipx=False, occupied_only=False,
    )

    window = (truncated.positions > 1.0) & (truncated.positions < 2.0)
    assert truncated.intensities[window].max() < 0.05  # spurious unoccupied peak is gone
    assert full.intensities[window].max() > 1.0  # ...but present without truncation
    assert truncated.metadata["occupied_only"] is True
    assert full.metadata["occupied_only"] is False


@requires_galore
def test_atom_subset_photoemission_spectrum_occupied_only_default_true(monkeypatch, cdte):
    """occupied_only must default to True (and be forwarded correctly)
    on the atom-subset entry point too, not just the whole-cell one."""
    dos = _synthetic_complete_dos(
        cdte, extra_peak_site_indices=[0], extra_peak_center=1.5, extra_peak_amplitude=5.0
    )
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    spectrum = pe.atom_subset_photoemission_spectrum(
        "fake.xml", site_indices=[0], weighting=None, gaussian=0.2,
        align_to_efermi=False, flipx=False,
    )
    window = (spectrum.positions > 1.0) & (spectrum.positions < 2.0)
    assert spectrum.intensities[window].max() < 0.05
    assert spectrum.metadata["occupied_only"] is True


@requires_galore
def test_compare_bulk_defect_pdos_occupied_only_removes_unoccupied_gap_state(monkeypatch, cdte):
    """gap_excess must not mistake an unoccupied in-gap state for a
    genuine (occupied) defect state -- occupied_only=True (default) must
    remove it before the excess is even computed."""
    bulk_dos = _synthetic_complete_dos(cdte)
    defect_dos = _synthetic_complete_dos(
        cdte, extra_peak_site_indices=[0], extra_peak_center=1.5, extra_peak_amplitude=5.0
    )

    def _fake_load(path):
        return (defect_dos, 0.0, cdte) if "defect" in str(path) else (bulk_dos, 0.0, cdte)

    monkeypatch.setattr(pe, "_load_vasprun_dos", _fake_load)

    result = pe.compare_bulk_defect_pdos(
        "bulk.xml", "defect.xml", gap_window=(1.0, 2.0), weighting=None,
        align_to_efermi=False, flipx=False,
    )  # occupied_only=True is the default
    assert result["gap_excess"]["excess_intensity"].max() < 0.05


@requires_galore
def test_photoemission_spectrum_truncation_precedes_broadening(monkeypatch, cdte):
    """Order-of-operations regression test (module docstring: 'Order of
    operations matters'): truncating at E_F must happen BEFORE
    Gaussian broadening, not after. Broadening a uniform (flat) DOS and
    THEN cropping above E_F would leave the value right at E_F equal to
    the (un-suppressed) full plateau, with a hard discontinuity just
    past it. Truncating first (this module's actual order) instead
    convolves a genuine step function with the Gaussian kernel -- by
    the symmetry of that convolution, the value exactly AT E_F must be
    about half the deep-occupied plateau value, decaying smoothly to
    zero above it -- the physically expected zero-temperature Fermi edge
    broadened by instrumental resolution, verified here numerically
    (not just "some truncation happened somewhere")."""
    from pymatgen.electronic_structure.core import Orbital, Spin
    from pymatgen.electronic_structure.dos import CompleteDos, Dos

    npts = 1200
    energies = np.linspace(-6.0, 6.0, npts)
    flat = np.full(npts, 2.0)  # uniform DOS on both sides of E_F=0
    pdoss = {site: {Orbital.s: {Spin.up: flat.copy()}} for site in cdte}
    total_dos = Dos(0.0, energies, {Spin.up: flat * len(cdte)})
    dos = CompleteDos(cdte, total_dos, pdoss)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    spectrum = pe.photoemission_spectrum(
        "fake.xml", weighting=None, gaussian=1.0, align_to_efermi=False, flipx=False, sampling=0.01,
    )  # occupied_only=True is the default

    at_ef = spectrum.intensities[np.argmin(np.abs(spectrum.positions - 0.0))]
    deep_occupied = spectrum.intensities[np.argmin(np.abs(spectrum.positions - (-3.0)))]
    well_above = spectrum.intensities[np.argmin(np.abs(spectrum.positions - 3.0))]

    assert at_ef == pytest.approx(deep_occupied / 2, rel=0.02)
    assert well_above < deep_occupied * 1e-4


@requires_galore
def test_atom_subset_photoemission_spectrum_isolates_extra_peak(monkeypatch, cdte):
    """The atom-subset projection (module docstring part 4) should show
    the extra in-gap peak when it's on the summed sites, and should NOT
    when it isn't -- the whole point of projecting onto a defect motif
    instead of the whole cell."""
    te_indices = [i for i, s in enumerate(cdte) if s.specie.symbol == "Te"]
    cd_indices = [i for i, s in enumerate(cdte) if s.specie.symbol == "Cd"]
    # extra_peak_center=1.0 (default) sits above E_F -- occupied_only=False
    # below since this test is about atom-subset isolation, not about
    # occupied_only's own truncation (which would remove this peak).
    dos = _synthetic_complete_dos(cdte, extra_peak_site_indices=te_indices[:1], extra_peak_center=1.0)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    # Single-site vs. single-site (same subset size): the one Te site
    # carrying the synthetic extra peak vs. one Cd site that doesn't.
    on_peak = pe.atom_subset_photoemission_spectrum(
        "fake.xml", site_indices=te_indices[:1], weighting=None, align_to_efermi=False, flipx=False,
        occupied_only=False,
    )
    off_peak = pe.atom_subset_photoemission_spectrum(
        "fake.xml", site_indices=cd_indices[:1], weighting=None, align_to_efermi=False, flipx=False,
        occupied_only=False,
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
    # extra_peak_center=1.0 (default) sits above E_F -- occupied_only=False
    # below since this test is about gap_excess detection, not about
    # occupied_only's own truncation (which would remove this peak; that
    # interaction is covered separately, see test_compare_bulk_defect_
    # pdos_occupied_only_removes_unoccupied_gap_state below).
    defect_dos = _synthetic_complete_dos(cdte, extra_peak_site_indices=te_indices[:2], extra_peak_center=1.0)

    def _fake_load(path):
        return (defect_dos, 0.0, cdte) if "defect" in str(path) else (bulk_dos, 0.0, cdte)

    monkeypatch.setattr(pe, "_load_vasprun_dos", _fake_load)

    result = pe.compare_bulk_defect_pdos(
        "bulk.xml", "defect.xml", gap_window=(-1.5, 1.5), weighting=None,
        align_to_efermi=False, flipx=False, occupied_only=False,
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
    from doped_spectra.plotting import plot_photoemission_comparison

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
    from doped_spectra.plotting import plot_photoemission_regimes

    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    spectra = pe.three_regime_spectra("fake.xml")

    ax = plot_photoemission_regimes(spectra)
    assert ax.get_legend() is not None


# ---------------------------------------------------------------------------
# Spin: the channels are summed, the spectrum says so, and they can be asked
# for separately (FINALISE 1.4, G5)
# ---------------------------------------------------------------------------


def _two_channel_dos(structure: Structure, npts=600):
    """A spin-polarised ``CompleteDos``: the same broad background in both
    channels, a peak 1 eV below E_F in spin up only, and one 3 eV below it
    in spin down only, both on the first site's p orbital."""
    from pymatgen.electronic_structure.core import Orbital, Spin
    from pymatgen.electronic_structure.dos import CompleteDos, Dos

    energies = np.linspace(-6.0, 6.0, npts)

    def _peak(center, width, amp):
        return amp * np.exp(-((energies - center) ** 2) / (2 * width**2))

    pdoss = {}
    for i, site in enumerate(structure):
        p_up = p_down = _peak(-2.5, 1.0, 0.2) + 0.01
        if i == 0:
            p_up, p_down = p_up + _peak(-1.0, 0.15, 0.6), p_down + _peak(-3.0, 0.15, 0.6)
        s = _peak(-4.0, 1.0, 0.1) + 0.01
        pdoss[site] = {Orbital.s: {Spin.up: s, Spin.down: s.copy()},
                       Orbital.px: {Spin.up: p_up, Spin.down: p_down}}
    total = {spin: sum(pdoss[site][orb][spin] for site in pdoss for orb in pdoss[site])
             for spin in (Spin.up, Spin.down)}
    return CompleteDos(structure, Dos(0.0, energies, total), pdoss)


@requires_galore
def test_a_spin_polarised_dos_is_summed_and_the_spectrum_says_so(monkeypatch, cdte):
    dos = _two_channel_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    for spectrum in (pe.photoemission_spectrum("fake.xml"),
                     pe.atom_subset_photoemission_spectrum("fake.xml", site_indices=[0])):
        assert spectrum.metadata["spin_channels"] == 2
        assert spectrum.metadata["spin_treatment"] == "summed"
        assert "intensities_by_spin" not in spectrum.metadata


@requires_galore
def test_one_spin_channel_is_recorded_and_cannot_be_resolved(monkeypatch, cdte):
    dos = _synthetic_complete_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))
    spectrum = pe.photoemission_spectrum("fake.xml")
    assert spectrum.metadata["spin_channels"] == 1
    assert spectrum.metadata["spin_treatment"] == "not spin-polarised"
    with pytest.raises(ValueError, match="one spin channel"):
        pe.photoemission_spectrum("fake.xml", spin_resolved=True)
    with pytest.raises(ValueError, match="one spin channel"):
        pe.atom_subset_photoemission_spectrum("fake.xml", site_indices=[0], spin_resolved=True)


@requires_galore
@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("weighting", ["alka", None])
def test_spin_resolved_output_is_the_two_channels_of_the_same_total(monkeypatch, cdte, subset, weighting):
    """The total does not change; the two channels add up to it; and each
    holds the peak that was put in it, at its binding energy."""
    dos = _two_channel_dos(cdte)
    monkeypatch.setattr(pe, "_load_vasprun_dos", lambda path: (dos, 0.0, cdte))

    def spectrum(**kwargs):
        if subset:
            return pe.atom_subset_photoemission_spectrum("fake.xml", site_indices=[0, 1], weighting=weighting,
                                                         gaussian=0.2, **kwargs)
        return pe.photoemission_spectrum("fake.xml", weighting=weighting, gaussian=0.2, **kwargs)

    summed, resolved = spectrum(), spectrum(spin_resolved=True)
    np.testing.assert_allclose(resolved.positions, summed.positions)
    np.testing.assert_allclose(resolved.intensities, summed.intensities)
    assert resolved.metadata["spin_treatment"] == "summed, with each channel in intensities_by_spin"
    channels = resolved.metadata["intensities_by_spin"]
    assert set(channels) == {"up", "down"}
    up, down = np.asarray(channels["up"]), np.asarray(channels["down"])
    scale = np.max(np.abs(resolved.intensities))
    np.testing.assert_allclose(up + down, resolved.intensities, rtol=0, atol=1e-9 * scale)
    assert resolved.positions[np.argmax(up - down)] == pytest.approx(1.0, abs=0.05)
    assert resolved.positions[np.argmax(down - up)] == pytest.approx(3.0, abs=0.05)


# ---------------------------------------------------------------------------
# TODO(real fixture)
# ---------------------------------------------------------------------------


_LI2NIO3_PDOS = Path(__file__).parent / "data" / "Li2NiO3_hse_prim_PDOS"


@requires_galore
@pytest.mark.parametrize("weighting", ["alka", "he2", None])
def test_pin_against_real_pdos_vasprun(weighting):
    """The group's Li2NiO3 HSE run (24 atoms, ISPIN = 2, LORBIT = 11, NEDOS =
    2000; VASP 6.4.2), its vasprun.xml without the band projections:
    scripts/li2nio3_fixtures/extract_pdos_fixture.py checked that the cut
    changes no spectrum, and wrote the original's to reference.json. The
    unweighted spectrum's peak, 45.65 eV down, is the Li_sv POTCAR's Li 1s."""
    pinned = json.loads((_LI2NIO3_PDOS / "reference.json").read_text())[str(weighting)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spectrum = pe.photoemission_spectrum(_LI2NIO3_PDOS / "vasprun.xml.gz", weighting=weighting)

    x, y = np.asarray(spectrum.positions, dtype=float), np.asarray(spectrum.intensities, dtype=float)
    assert x.size == pinned["grid_eV"]["count"]
    assert x[0] == pytest.approx(pinned["grid_eV"]["first"], abs=1e-9)
    assert x[1] - x[0] == pytest.approx(pinned["grid_eV"]["step"], abs=1e-12)
    np.testing.assert_allclose(y[::10], pinned["every_10th_intensity"], rtol=1e-8, atol=1e-12)
    integral = float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())
    assert integral == pytest.approx(pinned["integral"], rel=1e-9)
    assert x[np.argmax(y)] == pytest.approx(pinned["peak_eV"], abs=1e-9)


# ---------------------------------------------------------------------------
# Why photoemission needs no --alignment (see doped_spectra/charge.py)
# ---------------------------------------------------------------------------


def test_fermi_alignment_cancels_a_rigid_potential_shift():
    """A property, not an accident, and one an "improvement" to the Fermi
    alignment could quietly break.

    Every VASP calculation fixes its own electrostatic zero, and the
    offset between two of them is what ``charge.py`` exists to remove. But
    the DOS grid and ``efermi`` come from the *same* vasprun and therefore
    carry the *same* offset, so ``E - E_F`` is invariant under it. That is
    why ``photoemission parse`` has no ``--alignment`` flag: adding one
    would be a pure double-count on the default path.

    ``--no-align`` is the exception -- nothing subtracts anything there --
    which is exactly what the second half of this test pins.
    """
    from doped_spectra.photoemission import _finalise_spectrum

    energies = np.linspace(-6.0, 2.0, 41)
    densities = np.exp(-((energies + 2.0) ** 2))
    efermi = 0.35
    delta_v = -0.72  # a rigid shift of this calculation's potential zero

    def _pdos(shift):
        return {"Cd": {"energy": energies + shift, "s": densities.copy()}}

    aligned = _finalise_spectrum(_pdos(0.0), efermi, True, True, {})
    shifted = _finalise_spectrum(_pdos(delta_v), efermi + delta_v, True, True, {})
    np.testing.assert_allclose(aligned.positions, shifted.positions, atol=1e-12)
    np.testing.assert_allclose(aligned.intensities, shifted.intensities, atol=1e-12)

    # Without the Fermi reference the offset survives in full, which is
    # the one case where the charged-cell caveat does apply.
    raw = _finalise_spectrum(_pdos(0.0), efermi, False, True, {})
    raw_shifted = _finalise_spectrum(_pdos(delta_v), efermi + delta_v, False, True, {})
    assert not np.allclose(raw.positions, raw_shifted.positions, atol=1e-6)
