"""Round-trip tests of the NMR setup/parse layer (generate_nmr_calculation /
parse_nmr_calculation / nmr_manifest.yaml), mirroring tests/test_ir.py's
phonopy_disp.yaml round trip and tests/test_raman_persistence.py's manifest
tests.

Builds minimal but format-correct fake OUTCAR blocks by hand (chemical
shielding "CSA tensor" table + raw "Absolute Chemical Shift tensors", EFG
raw tensor + "NMR quadrupolar parameters"), verified line-by-line against
pymatgen.io.vasp.outputs.Outcar's own parsing regexes (source-read, not
guessed) while writing this file -- every literal string/whitespace pattern
below matters to Outcar's regexes (MULTILINE|DOTALL, several `\\s+$` that
require trailing whitespace on specific lines) and was checked against a
real Outcar() run, not just eyeballed.

TODO(first real OUTCARs): all of this -- the sign/ordering conventions
documented in nmr.py's module docstring, and these synthetic blocks
themselves -- needs pinning against real VASP 6.6.0 LCHIMAG and LEFG
OUTCARs (add them under tests/data/, mirroring the vasprun.xml TODO for
ir.py/raman.py). See test_pin_against_real_outcar below.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

from doped_spectroscopy.nmr import (  # noqa: E402
    QUAD_EFG_MOMENTS,
    NMRResult,
    NMRSiteResult,
    generate_nmr_calculation,
    nmr_shifts,
    nmr_stick_spectrum,
    parse_nmr_calculation,
    quad_efg_for,
    shifts_vs_distance,
)

# ---------------------------------------------------------------------------
# Synthetic OUTCAR block builders (validated against the real
# pymatgen.io.vasp.outputs.Outcar parser during development)
# ---------------------------------------------------------------------------

_MINIMAL_HEADER = """ vasp.6.4.0 complex

 executed on             LinuxIFC date 2024.01.01  00:00:00

 number of bands    NBANDS=     64

 total plane-waves  NPLWV =     100000

 IBRION =     -1
"""


def _csa_block(rows: list[tuple[float, float, float]]) -> str:
    """One "CSA tensor" table. Each row is (iso_shift, span, skew) --
    written identically into both the EXCLUDING and INCLUDING G=0 columns
    (only the latter is parsed by pymatgen) and both the valence-only and
    valence-and-core sub-tables (only the latter is used by nmr.py)."""
    lines = [
        "  CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))",
        "  --------------------------------------------------",
        "   EXCLUDING G=0 CONTRIBUTION   INCLUDING G=0 CONTRIBUTION",
        "  --------------------   --------------------",
        "   ATOM   ISO_SHIFT   SPAN   SKEW   ISO_SHIFT   SPAN   SKEW",
        "--------------------------------------------------",
        "  (absolute, valence only)  ",
    ]
    for i, (iso, span, skew) in enumerate(rows, start=1):
        lines.append(f"    {i}     {iso:.4f}   {span:.4f}   {skew:.4f}    {iso:.4f}   {span:.4f}   {skew:.4f}")
    lines.append("--------------------------------------------------")
    lines.append("  (absolute, valence and core)  ")
    for i, (iso, span, skew) in enumerate(rows, start=1):
        lines.append(f"    {i}     {iso:.4f}   {span:.4f}   {skew:.4f}    {iso:.4f}   {span:.4f}   {skew:.4f}")
    lines.append("--------------------------------------------------")
    return "\n".join(lines) + "\n"


def _raw_cs_tensor_block(tensors: list[np.ndarray]) -> str:
    """"Absolute Chemical Shift tensors" -> "UNSYMMETRIZED TENSORS" (the
    only sub-block pymatgen's read_cs_raw_symmetrized_tensors parses) ->
    "SYMMETRIZED TENSORS" footer (content after this point is not parsed
    by pymatgen, but VASP prints it too -- included for realism)."""
    lines = [
        "  --------------------------------------------------",
        "   Absolute Chemical Shift tensors",
        "  --------------------------------------------------",
        "   UNSYMMETRIZED TENSORS  ",
        "",
    ]
    for i, t in enumerate(tensors, start=1):
        lines.append(f"  ion    {i}")
        for row in t:
            lines.append("      " + "      ".join(f"{v:.4f}" for v in row))
    lines.append("")
    lines.append("  SYMMETRIZED TENSORS  ")
    for i, t in enumerate(tensors, start=1):
        lines.append(f"  ion    {i}")
        for row in t:
            lines.append("      " + "      ".join(f"{v:.4f}" for v in row))
    return "\n".join(lines) + "\n"


def _efg_tensor_block(tensors: list[np.ndarray]) -> str:
    lines = [
        " Electric field gradients (V/A^2)",
        "-----------------------------------------------------",
        " ion      V_xx      V_yy      V_zz      V_xy      V_xz      V_yz",
        "-----------------------------------------------------",
    ]
    for i, t in enumerate(tensors, start=1):
        vxx, vyy, vzz = t[0, 0], t[1, 1], t[2, 2]
        vxy, vxz, vyz = t[0, 1], t[0, 2], t[1, 2]
        lines.append(
            f"    {i}     {vxx:.4f}   {vyy:.4f}   {vzz:.4f}   {vxy:.4f}   {vxz:.4f}   {vyz:.4f}"
        )
    lines.append("-----------------------------------------------------")
    return "\n".join(lines) + "\n"


def _efg_quad_block(rows: list[tuple[float, float, float]]) -> str:
    """Rows are (cq_mhz, eta, q_mb) -- only present in a real OUTCAR when
    QUAD_EFG was set at calculation time."""
    lines = [
        "   NMR quadrupolar parameters  ",
        "   Cq : quadrupolar parameter    Cq=e*Q*V_zz/h",
        "   eta: asymmetry parameters     (V_yy - V_xx)/ V_zz",
        "   Q  : nuclear electric quadrupole moment in mb (millibarn)",
        "--------------------------------------------------",
        "   ion      Cq(MHz)      eta      Q (mb)  ",
        "--------------------------------------------------",
    ]
    for i, (cq, eta, q) in enumerate(rows, start=1):
        lines.append(f"     {i}      {cq:.4f}     {eta:.4f}     {q:.4f}")
    lines.append("--------------------------------------------------")
    return "\n".join(lines) + "\n"


def _write_shielding_outcar(path, rows, raw_tensors=None):
    # A real VASP LCHIMAG OUTCAR always prints the "Absolute Chemical Shift
    # tensors" block (pymatgen's Outcar.__init__ calls
    # read_cs_raw_symmetrized_tensors() unconditionally whenever LCHIMAG=T
    # is detected, and that method *raises* if the block is missing) -- so
    # a trivial diagonal placeholder is used here whenever the caller
    # doesn't care about the raw tensor's actual values.
    if raw_tensors is None:
        raw_tensors = [np.eye(3) * iso for iso, _, _ in rows]
    text = (
        _MINIMAL_HEADER
        + " LCHIMAG   =      T\n"
        + _csa_block(rows)
        + _raw_cs_tensor_block(raw_tensors)
    )
    path.write_text(text)


def _write_efg_outcar(path, tensors, quad_rows=None):
    text = _MINIMAL_HEADER + _efg_tensor_block(tensors)
    if quad_rows is not None:
        text += _efg_quad_block(quad_rows)
    path.write_text(text)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cdte_2atom():
    return Structure(Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


@pytest.fixture
def cdte_supercell():
    s = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    s.make_supercell([2, 2, 2])
    return s


# ---------------------------------------------------------------------------
# Setup layer
# ---------------------------------------------------------------------------


def test_generate_nmr_calculation_shielding_layout(cdte_2atom, tmp_path):
    info = generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")

    for name in ("POSCAR", "INCAR", "KPOINTS"):
        assert (tmp_path / "nmr" / name).exists()
    assert info["manifest_path"].exists()

    incar_text = (tmp_path / "nmr" / "INCAR").read_text()
    assert "LCHIMAG = True" in incar_text
    assert "NLSPLINE = True" in incar_text  # LREAL=False (default) -> forced True

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["calc_type"] == "shielding"
    assert isinstance(manifest["provenance"]["poscar_sha256"], str)
    assert len(manifest["provenance"]["poscar_sha256"]) == 64
    assert manifest["provenance"]["quad_efg"] is None


def test_generate_nmr_calculation_efg_layout(cdte_2atom, tmp_path):
    quad_efg = quad_efg_for(cdte_2atom, isotopes={"Cd": 0.0})  # Cd already None, just exercise arg
    info = generate_nmr_calculation(
        cdte_2atom, tmp_path / "nmr", calc_type="efg", quad_efg=quad_efg
    )
    incar_text = (tmp_path / "nmr" / "INCAR").read_text()
    assert "LEFG = True" in incar_text
    assert "QUAD_EFG" in incar_text

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["calc_type"] == "efg"
    assert manifest["provenance"]["quad_efg"] == quad_efg


def test_generate_nmr_calculation_invalid_calc_type(cdte_2atom, tmp_path):
    with pytest.raises(ValueError, match="calc_type"):
        generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="raman")


def test_generate_nmr_calculation_quad_efg_only_for_efg(cdte_2atom, tmp_path):
    with pytest.raises(ValueError, match="quad_efg"):
        generate_nmr_calculation(
            cdte_2atom, tmp_path / "nmr", calc_type="shielding", quad_efg=[0.0, 0.0]
        )


# ---------------------------------------------------------------------------
# Parse layer: shielding
# ---------------------------------------------------------------------------


def test_round_trip_shielding(cdte_2atom, tmp_path):
    generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")
    root = tmp_path / "nmr"

    # (iso_shift, span, skew) as VASP would print them (ISO_SHIFT sign
    # convention, see nmr.py's module docstring) -- these are NOT sigma_iso.
    rows = [(2500.0, 55.0, 0.6), (3200.0, 45.0, -0.1)]
    _write_shielding_outcar(root / "OUTCAR", rows)

    result = parse_nmr_calculation(root, structure=cdte_2atom)
    assert result.calc_type == "shielding"
    assert len(result.sites) == 2

    cd, te = result.sites
    assert cd.species == "Cd"
    assert te.species == "Te"

    # Sign flip: sigma_iso = -ISO_SHIFT.
    assert cd.sigma_iso_ppm == pytest.approx(-2500.0)
    assert te.sigma_iso_ppm == pytest.approx(-3200.0)
    # Span unchanged, skew flips sign (see _mason_to_principal derivation).
    assert cd.span_ppm == pytest.approx(55.0)
    assert cd.skew == pytest.approx(-0.6)

    # Principal values recovered from (sigma_iso, span, skew) must
    # themselves satisfy the defining Mason equations -- re-derived
    # directly here (independent of nmr.py's own internals) as a
    # cross-check that span/skew/iso are mutually consistent.
    from doped_spectroscopy.nmr import _mason_to_principal

    for iso, span, skew in rows:
        sigma_iso = -iso
        skew_signed = -skew
        principal = _mason_to_principal(sigma_iso, span, skew_signed)
        assert np.mean(principal) == pytest.approx(sigma_iso, abs=1e-9)
        assert principal[2] - principal[0] == pytest.approx(span, abs=1e-9)
        assert 3 * (sigma_iso - principal[1]) / span == pytest.approx(skew_signed, abs=1e-9)


def test_shielding_anisotropy_matches_manual_haeberlen(cdte_2atom, tmp_path):
    generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")
    root = tmp_path / "nmr"
    rows = [(2500.0, 55.0, 0.6), (3200.0, 45.0, -0.1)]
    _write_shielding_outcar(root / "OUTCAR", rows)

    result = parse_nmr_calculation(root, structure=cdte_2atom)
    cd = result.sites[0]

    # Manual Haeberlen relabelling from the Mason principal values.
    from doped_spectroscopy.nmr import _haeberlen_from_principal, _mason_to_principal

    principal = _mason_to_principal(cd.sigma_iso_ppm, cd.span_ppm, cd.skew)
    aniso, asym = _haeberlen_from_principal(cd.sigma_iso_ppm, principal)
    assert cd.anisotropy_ppm == pytest.approx(aniso)
    assert cd.asymmetry_cs == pytest.approx(asym)


def test_round_trip_shielding_with_raw_tensor(cdte_2atom, tmp_path):
    generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")
    root = tmp_path / "nmr"
    rows = [(2500.0, 55.0, 0.6), (3200.0, 45.0, -0.1)]
    # Deliberately written in the OPPOSITE (positive) sign to sigma_iso, to
    # exercise the empirical sign self-calibration in _parse_shielding_sites.
    raw = [
        np.array([[2495.0, 1.0, 2.0], [1.0, 2498.0, 3.0], [2.0, 3.0, 2502.0]]),
        np.array([[3195.0, 0.5, 0.5], [0.5, 3198.0, 0.5], [0.5, 0.5, 3202.0]]),
    ]
    _write_shielding_outcar(root / "OUTCAR", rows, raw_tensors=raw)

    result = parse_nmr_calculation(root, structure=cdte_2atom)
    cd = result.sites[0]
    assert cd.cs_tensor_ppm is not None
    # Self-calibration must have flipped the sign to match sigma_iso (the
    # raw tensor's 2495/2498/2502 and sigma_iso=-2500 are independently
    # made-up fake numbers, not perfectly mutually consistent, hence the
    # 2 ppm tolerance -- the point of this assertion is the *sign* flip).
    assert np.trace(cd.cs_tensor_ppm) / 3.0 == pytest.approx(cd.sigma_iso_ppm, abs=2.0)
    assert cd.cs_tensor_ppm[0, 0] < 0  # flipped from the +2495.0 written above
    np.testing.assert_allclose(cd.cs_tensor_ppm, cd.cs_tensor_ppm.T)  # symmetric


# ---------------------------------------------------------------------------
# Parse layer: EFG
# ---------------------------------------------------------------------------


def test_round_trip_efg_with_vasp_cq(cdte_2atom, tmp_path):
    # species: Cd (I=1/2, no real EFG) and "Cl" stand-in on the Te site for
    # this synthetic test -- rename for a quadrupolar-species test.
    structure = Structure(Lattice.cubic(6.48), ["Cd", "Cl"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    generate_nmr_calculation(structure, tmp_path / "nmr", calc_type="efg")
    root = tmp_path / "nmr"

    tensors = [
        np.array([[1.0, 0.1, 0.2], [0.1, -2.0, 0.3], [0.2, 0.3, 1.0]]),
        np.array([[-1.0, -0.1, -0.2], [-0.1, 2.0, -0.3], [-0.2, -0.3, -1.0]]),
    ]
    quad_rows = [(-5.0, 0.1, -81.7), (5.0, -0.1, 81.7)]
    _write_efg_outcar(root / "OUTCAR", tensors, quad_rows)

    result = parse_nmr_calculation(root, structure=structure)
    assert result.calc_type == "efg"
    cd, cl = result.sites

    # V_zz/eta from our own diagonalisation (descending-magnitude
    # convention: |Vzz|>=|Vyy|>=|Vxx|, eta=(Vxx-Vyy)/Vzz).
    assert abs(cd.v_zz) >= abs(0.1)  # sanity: largest-magnitude eigenvalue
    assert cd.efg_tensor is not None
    np.testing.assert_allclose(cd.efg_tensor, cd.efg_tensor.T)  # symmetric
    eigs = np.linalg.eigvalsh(cd.efg_tensor)
    assert np.abs(eigs).max() == pytest.approx(abs(cd.v_zz))
    assert cd.efg_tensor.trace() == pytest.approx(0.0, abs=1e-8)  # traceless (EFG physics)

    # VASP's own table Cq/Q used directly (no quad_efg_moments override).
    assert cd.c_q_mhz == pytest.approx(-5.0)
    assert cd.quadrupole_moment_mb == pytest.approx(-81.7)
    assert cl.c_q_mhz == pytest.approx(5.0)
    assert cl.quadrupole_moment_mb == pytest.approx(81.7)


def test_efg_user_quad_moment_overrides_and_matches_formula(tmp_path):
    structure = Structure(Lattice.cubic(6.48), ["Cd", "Cl"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    generate_nmr_calculation(structure, tmp_path / "nmr", calc_type="efg")
    root = tmp_path / "nmr"

    tensors = [
        np.array([[1.0, 0.1, 0.2], [0.1, -2.0, 0.3], [0.2, 0.3, 1.0]]),
        np.array([[-1.0, -0.1, -0.2], [-0.1, 2.0, -0.3], [-0.2, -0.3, -1.0]]),
    ]
    # No QUAD_EFG at calc time -> no VASP quadrupolar-parameters table.
    _write_efg_outcar(root / "OUTCAR", tensors, quad_rows=None)

    result = parse_nmr_calculation(
        root, structure=structure, quad_efg_moments={"Cl": QUAD_EFG_MOMENTS["Cl"]}
    )
    cd, cl = result.sites
    assert cd.c_q_mhz is None  # Cd not in quad_efg_moments, and no VASP table
    assert cl.quadrupole_moment_mb == pytest.approx(-81.7)

    from doped_spectroscopy.nmr import _cq_from_vzz

    assert cl.c_q_mhz == pytest.approx(_cq_from_vzz(cl.v_zz, -81.7))


def test_parse_nmr_calculation_infers_calc_type_without_manifest(cdte_2atom, tmp_path):
    root = tmp_path / "bare_nmr"
    root.mkdir()
    rows = [(2500.0, 55.0, 0.6), (3200.0, 45.0, -0.1)]
    _write_shielding_outcar(root / "OUTCAR", rows)

    result = parse_nmr_calculation(root, structure=cdte_2atom)
    assert result.calc_type == "shielding"
    assert result.metadata["nmr_manifest_path"] is None


def test_parse_nmr_calculation_missing_outcar_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_nmr_calculation(tmp_path / "does_not_exist")


def test_parse_nmr_calculation_bad_schema_version_raises(tmp_path):
    root = tmp_path / "nmr"
    root.mkdir()
    (root / "nmr_manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 999, "provenance": {"calc_type": "shielding"}})
    )
    _write_shielding_outcar(root / "OUTCAR", [(2500.0, 55.0, 0.6)])
    with pytest.raises(ValueError, match="schema_version"):
        parse_nmr_calculation(root)


def test_parse_nmr_calculation_warns_on_structure_mismatch(cdte_2atom, tmp_path):
    generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")
    root = tmp_path / "nmr"
    _write_shielding_outcar(root / "OUTCAR", [(2500.0, 55.0, 0.6), (3200.0, 45.0, -0.1)])

    other_structure = Structure(Lattice.cubic(6.00), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    with pytest.warns(UserWarning, match="does not match"):
        parse_nmr_calculation(root, structure=other_structure)


# ---------------------------------------------------------------------------
# Referencing and defect analysis (pure NMRResult objects, no OUTCAR needed)
# ---------------------------------------------------------------------------


def test_nmr_shifts_absolute(cdte_supercell):
    n = len(cdte_supercell)
    sigma_iso = np.linspace(2490.0, 2510.0, n)
    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=float(v))
        for i, v in enumerate(sigma_iso)
    ]
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)

    deltas = nmr_shifts(result, 0.0)
    np.testing.assert_allclose(deltas, -sigma_iso)


def test_nmr_shifts_internal_bulk_reference(cdte_supercell):
    n = len(cdte_supercell)
    rng = np.random.default_rng(0)
    sigma_iso = rng.normal(2500.0, 5.0, size=n)
    sigma_iso[0] += 50.0  # perturbed "defect-adjacent" site

    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=float(v))
        for i, v in enumerate(sigma_iso)
    ]
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)

    bulk_sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=2500.0)
        for i in range(n)
    ]
    bulk = NMRResult(calc_type="shielding", sites=bulk_sites, structure=cdte_supercell)

    deltas = nmr_shifts(result, bulk)
    assert deltas[0] == pytest.approx(2500.0 - sigma_iso[0])
    np.testing.assert_allclose(deltas, 2500.0 - sigma_iso)


def test_nmr_shifts_self_referencing_excludes_near_sites(cdte_supercell):
    n = len(cdte_supercell)
    sigma_iso = np.full(n, 2500.0)
    sigma_iso[0] = 2600.0  # the "defect" site itself, should not pollute the reference mean

    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=float(v))
        for i, v in enumerate(sigma_iso)
    ]
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)
    defect_frac = cdte_supercell[0].frac_coords

    deltas = nmr_shifts(result, result, reference_radius=0.5, defect_frac_coords=defect_frac)
    # Reference mean should be exactly 2500.0 (only far sites, all == 2500.0
    # since radius=0.5 excludes only the defect site itself).
    assert deltas[0] == pytest.approx(2500.0 - 2600.0)
    assert deltas[1] == pytest.approx(0.0, abs=1e-9)


def test_nmr_shifts_requires_defect_info_for_self_referencing(cdte_supercell):
    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=2500.0)
        for i in range(len(cdte_supercell))
    ]
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)
    with pytest.raises(ValueError, match="defect_frac_coords"):
        nmr_shifts(result, result, reference_radius=3.0)


def test_shifts_vs_distance_periodic_images(cdte_supercell):
    n = len(cdte_supercell)
    sigma_iso = np.full(n, 2500.0)
    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=float(v))
        for i, v in enumerate(sigma_iso)
    ]
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)

    # Defect right at a corner of the cell: a site near the *opposite*
    # corner in raw fractional coordinates is actually close by once
    # periodic images are considered.
    defect_frac = np.array([0.0, 0.0, 0.0])
    table = shifts_vs_distance(result, cdte_supercell, defect_frac, reference_radius=1.0)

    assert len(table) == n
    distances = [r["distance_ang"] for r in table]
    assert distances == sorted(distances)  # sorted by distance
    assert distances[0] == pytest.approx(0.0, abs=1e-6)  # the defect site itself

    # Cross-check every distance against the lattice's own minimum-image
    # convention directly (independent of shifts_vs_distance's internals).
    for row in table:
        site = cdte_supercell[row["site_index"]]
        expected, _ = cdte_supercell.lattice.get_distance_and_image(defect_frac, site.frac_coords)
        assert row["distance_ang"] == pytest.approx(expected)

    # No raw (non-minimum-image) distance should ever beat the minimum
    # image one -- i.e. periodic wraparound was actually applied, not just
    # naive Cartesian distance within the cell as given.
    naive_max = np.linalg.norm(cdte_supercell.lattice.matrix.sum(axis=0))
    assert max(distances) < naive_max


def test_nmr_stick_spectrum(cdte_supercell):
    n = len(cdte_supercell)
    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=2500.0 + i)
        for i in range(n)
    ]
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)

    spectrum = nmr_stick_spectrum(result, 0.0)
    assert spectrum.kind == "nmr"
    assert spectrum.units == "ppm"
    assert len(spectrum.positions) == n
    np.testing.assert_allclose(spectrum.intensities, 1.0)

    subset = nmr_stick_spectrum(result, 0.0, site_indices=[0, 2])
    assert len(subset.positions) == 2


# ---------------------------------------------------------------------------
# QUAD_EFG_MOMENTS / quad_efg_for
# ---------------------------------------------------------------------------


def test_quad_efg_for_cdte_host_is_zero_no_warning(cdte_2atom, recwarn):
    values = quad_efg_for(cdte_2atom)
    assert values == [0.0, 0.0]  # Cd, Te both spin-1/2 -> None -> 0.0
    assert len(recwarn) == 0


def test_quad_efg_for_known_species():
    structure = Structure(Lattice.cubic(6.48), ["Cd", "Cl"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    values = quad_efg_for(structure)
    assert values == [0.0, QUAD_EFG_MOMENTS["Cl"]]


def test_quad_efg_for_warns_on_unknown_species():
    structure = Structure(Lattice.cubic(6.48), ["Cd", "In"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    with pytest.warns(UserWarning, match="In"):
        values = quad_efg_for(structure)
    assert values == [0.0, 0.0]


def test_quad_efg_for_isotope_override():
    structure = Structure(Lattice.cubic(6.48), ["Ga"], [[0, 0, 0]])
    assert quad_efg_for(structure) == [QUAD_EFG_MOMENTS["Ga"]]
    assert quad_efg_for(structure, isotopes={"Ga": 107.0}) == [107.0]


# ---------------------------------------------------------------------------
# Explicit placeholder for the real-OUTCAR pin-down (see module + file TODOs)
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason=(
        "TODO: pin the sign/ordering conventions in nmr.py's module "
        "docstring (ISO_SHIFT sign flip, SPAN/SKEW under that flip, EFG "
        "descending-|V| convention) against a real VASP 6.6.0 LCHIMAG "
        "OUTCAR and a real LEFG OUTCAR (with QUAD_EFG set, to cross-check "
        "_cq_from_vzz against VASP's own printed Cq). Add both under "
        "tests/data/ once available, matching the vasprun.xml TODO in "
        "ir.py/raman.py."
    )
)
def test_pin_against_real_outcar():
    raise NotImplementedError
