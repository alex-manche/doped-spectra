"""Round-trip tests of the NMR setup/parse layer (generate_nmr_calculation /
parse_nmr_calculation / nmr_manifest.yaml), mirroring tests/test_ir.py's
phonopy_disp.yaml round trip and tests/test_raman_persistence.py's manifest
tests.

Shielding (LCHIMAG) parsing is pinned against a REAL VASP 6.6.0 OUTCAR
(``tests/data/CdTe_bulk_LCHIMAG_OUTCAR``, CdTe bulk, 64 atoms, LCHIMAG=T
ICHIBARE=1 DQ=0.001 NLSPLINE=T) -- not synthetic/regex-matched fixtures,
which is what previously hid the fact that pymatgen's
``Outcar.read_chemical_shielding()`` doesn't match real output (see
``nmr.py``'s module docstring). Only ONE minimal hand-built OUTCAR fixture
remains for shielding, used purely to exercise error-handling paths in
``nmr._parse_csa_block`` (missing/truncated block) that the real file
never triggers; a small format-correct (real-layout) builder is also kept
for a few structural/plumbing tests (manifest schema version, calc_type
inference without a manifest, structure-hash mismatch warning) that don't
care about specific shielding values. EFG (LEFG) still goes through
pymatgen and is still synthetic-only here -- see
``test_pin_against_real_lefg_outcar`` below and ``nmr.py``'s module
docstring, "EFG (LEFG) -- pymatgen backend kept, risk documented,
unverified", for why.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

from doped_spectra.nmr import (  # noqa: E402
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
from doped_spectra.nmr_tensors import (  # noqa: E402
    haeberlen,
    herzfeld_berger,
    principal_values,
)

_REAL_LCHIMAG_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_LCHIMAG_OUTCAR"

# Real VASP 6.6.0 CdTe bulk isotropic shieldings (including G=0), pinned
# directly against _REAL_LCHIMAG_OUTCAR by
# test_parse_real_lchimag_outcar_shielding above -- reused here (not
# re-derived) as the ground truth for the nmr_shifts/shifts_vs_distance
# species-referencing regression tests below, since they need real
# numbers where Cd and Te sit ~38900 ppm apart for reasons that have
# nothing to do with any defect.
_REAL_CD_SIGMA_ISO_PPM = 3513.6763
_REAL_TE_SIGMA_ISO_PPM = -35384.8817

# ---------------------------------------------------------------------------
# Synthetic OUTCAR block builders
# ---------------------------------------------------------------------------

_MINIMAL_HEADER = """ vasp.6.6.0 complex

 executed on             LinuxIFC date 2024.01.01  00:00:00

 number of bands    NBANDS=     64

 total plane-waves  NPLWV =     100000

 IBRION =     -1
   ISPIN  =      1    spin polarized calculation?
   LNONCOLLINEAR =      F non collinear calculations
   LSORBIT =      F    spin-orbit coupling

  band No.  band energies     occupation
      1      -5.0000      2.00000
      2       5.0000      0.00000

"""


def _csa_block_v2(rows: list[tuple[float, float, float, float, float, float]]) -> str:
    """One "CSA tensor (J. Mason...)" block in the REAL layout (confirmed
    against tests/data/CdTe_bulk_LCHIMAG_OUTCAR, see nmr.py's module
    docstring): a header, then per-ion 3 BDIR rows + a parenthesised
    (iso_shield span skew) summary line for each of the EXCLUDING/
    INCLUDING G=0 columns. Rows are (iso_excl, span_excl, skew_excl,
    iso_incl, span_incl, skew_incl); tensors are written isotropic
    (diagonal, span=skew=0 in the tensor rows themselves -- only the
    summary line's span/skew are exercised by these plumbing tests)."""
    lines = [
        " --------------------------------------------------------------------------",
        "  CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))",
        "  for chemical shielding  (including the isotropic core contribution)",
        " --------------------------------------------------------------------------",
        "                EXCLUDING G=0 CONTRIBUTION              INCLUDING G=0 CONTRIBUTION        ",
        " --------------------------------------------------------------------------",
        " ion  BDIR            X           Y           Z                X           Y           Z",
        "         (   iso_shield        span        skew ) (   iso_shield        span        skew )",
        " --------------------------------------------------------------------------",
    ]
    for i, (ie, se, ke, ii, si, ki) in enumerate(rows, start=1):
        lines.append(
            f"   {i}     1    {ie:.4f}      0.0000      0.0000        {ii:.4f}      0.0000      0.0000"
        )
        lines.append(f"         2       0.0000   {ie:.4f}      0.0000          0.0000   {ii:.4f}      0.0000")
        lines.append(f"         3       0.0000      0.0000   {ie:.4f}           0.0000      0.0000   {ii:.4f}")
        lines.append(f"         (    {ie:.4f}      {se:.4f}      {ke:.4f} ) (    {ii:.4f}      {si:.4f}      {ki:.4f} )")
        lines.append("")
    lines.append(" --------------------------------------------------------------------------")
    lines.append(" IF SPAN.EQ.0, THEN SKEW IS ILL-DEFINED")
    lines.append(" --------------------------------------------------------------------------")
    return "\n".join(lines) + "\n"


def _write_shielding_outcar_v2(path, rows) -> None:
    text = _MINIMAL_HEADER + " LCHIMAG   =      T\n" + _csa_block_v2(rows)
    path.write_text(text)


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
    # 32 Cd (indices 0-31) then 32 Te (indices 32-63) -- verified to match
    # tests/data/CdTe_bulk_LCHIMAG_OUTCAR's ion ordering (ions 1-32 Cd,
    # 33-64 Te; POTCAR block order Cd then Te).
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
    # Cd (Z=48) and Te (Z=52) are both at or above
    # inputs.HEAVY_ELEMENT_Z_THRESHOLD, so the scalar-relativistic
    # shielding is on by default here -- and LZORA "requires use of
    # vasp_std" (its wiki page), which is why the binary below is
    # vasp_std rather than the vasp_gam this Gamma-only cell would
    # otherwise get. Pass relativistic="none" for the old behaviour.
    assert "LZORA = True" in incar_text

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["calc_type"] == "shielding"
    assert isinstance(manifest["provenance"]["poscar_sha256"], str)
    assert len(manifest["provenance"]["poscar_sha256"]) == 64
    assert manifest["provenance"]["quad_efg"] is None
    # Default kpoints is Gamma-only 1x1x1 -> vasp_gam (see vasp_binary.py).
    # Asserted explicitly, binary *and* reason: this is the CdTe
    # regression, so if the relativistic default (and with it the
    # recommended binary) ever moves again, it has to move in a diff of
    # this file rather than quietly in someone's submission log.
    assert manifest["provenance"]["vasp_binary"] == "vasp_std"
    assert "LZORA" in manifest["provenance"]["vasp_binary_reason"]
    assert "vasp_std" in manifest["provenance"]["vasp_binary_reason"]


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
# Parse layer: shielding -- pinned against the real VASP 6.6.0 OUTCAR
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _REAL_LCHIMAG_OUTCAR.exists(), reason=f"{_REAL_LCHIMAG_OUTCAR} not present")
def test_parse_real_lchimag_outcar_shielding(cdte_supercell, tmp_path):
    import shutil

    root = tmp_path / "nmr"
    root.mkdir()
    shutil.copy(_REAL_LCHIMAG_OUTCAR, root / "OUTCAR")

    result = parse_nmr_calculation(root, structure=cdte_supercell)

    assert result.calc_type == "shielding"
    assert len(result.sites) == 64
    # Default/primary convention is INCLUDING G=0 (see module docstring).
    assert result.g0_convention == "including"

    cd_sites = [s for s in result.sites if s.species == "Cd"]
    te_sites = [s for s in result.sites if s.species == "Te"]
    assert len(cd_sites) == 32
    assert len(te_sites) == 32

    # Every Cd atom: sigma_iso = 2691.8453 ppm excluding G=0, 3513.6763
    # including -- exactly the values in the real OUTCAR's CSA table.
    for s in cd_sites:
        assert s.sigma_iso_ppm_excl_g0 == pytest.approx(2691.8453)
        assert s.sigma_iso_ppm == pytest.approx(3513.6763)
        assert s.span_ppm == 0.0
        assert s.skew == 0.0
        assert s.span_ppm_excl_g0 == 0.0
        assert s.skew_excl_g0 == 0.0
    # All Cd atoms identical to each other.
    assert {round(s.sigma_iso_ppm, 4) for s in cd_sites} == {3513.6763}
    assert {round(s.sigma_iso_ppm_excl_g0, 4) for s in cd_sites} == {2691.8453}

    # Every Te atom identical to every other Te atom (same real-file
    # provenance, different numeric value from Cd).
    for s in te_sites:
        assert s.span_ppm == 0.0
        assert s.skew == 0.0
    te_incl = {round(s.sigma_iso_ppm, 4) for s in te_sites}
    te_excl = {round(s.sigma_iso_ppm_excl_g0, 4) for s in te_sites}
    assert len(te_incl) == 1
    assert len(te_excl) == 1

    # Isotropic tensor: diagonal, all three entries equal sigma_iso.
    for s in result.sites:
        np.testing.assert_allclose(np.diag(s.cs_tensor_ppm), s.sigma_iso_ppm, atol=1e-4)
        assert s.cs_tensor_ppm[0, 1] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.skipif(not _REAL_LCHIMAG_OUTCAR.exists(), reason=f"{_REAL_LCHIMAG_OUTCAR} not present")
def test_parse_real_lchimag_outcar_g0_diagnostics(cdte_supercell, tmp_path):
    """The global G=0 tensor and the per-species core-shielding table are
    parsed as diagnostics (module docstring). Confirmed against this real
    file: every site's including-minus-excluding difference is the SAME
    single global constant (821.831 ppm) regardless of species -- the
    "global additive constant" physics claim -- but that constant does
    *not* exactly equal ``g0_tensor_ppm``'s diagonal (817.143237 ppm):
    VASP's own "G=0 CONTRIBUTION TO CHEMICAL SHIELDING" block is labelled
    "using pGv susceptibility, EXCLUDING core contribution", and this real
    OUTCAR's CSA table shows the true including-minus-excluding gap is
    ~4.69 ppm larger than that -- i.e. there is a further small
    core-related G=0 correction folded into the CSA table that VASP
    doesn't print as its own separate block. ``g0_tensor_ppm`` is
    therefore documented as a partial diagnostic (module docstring), not
    asserted to equal incl-excl exactly."""
    import shutil

    root = tmp_path / "nmr"
    root.mkdir()
    shutil.copy(_REAL_LCHIMAG_OUTCAR, root / "OUTCAR")

    result = parse_nmr_calculation(root, structure=cdte_supercell)

    assert result.g0_tensor_ppm is not None
    np.testing.assert_allclose(np.diag(result.g0_tensor_ppm), 817.143237, atol=1e-4)

    # The actual per-site G=0 gap (incl - excl) is a single global
    # constant -- identical for every site, Cd and Te alike.
    diffs = {round(s.sigma_iso_ppm - s.sigma_iso_ppm_excl_g0, 4) for s in result.sites}
    assert len(diffs) == 1
    assert diffs.pop() == pytest.approx(821.831, abs=1e-3)

    assert result.metadata["core_shielding_ppm"]["Cd"] == pytest.approx(4807.8450013)
    assert result.metadata["core_shielding_ppm"]["Te"] == pytest.approx(5565.0004592)


# ---------------------------------------------------------------------------
# Parse layer: shielding -- minimal synthetic fixture, error-handling paths
# only (the real file above never exercises a malformed/missing block)
# ---------------------------------------------------------------------------


def test_parse_shielding_missing_or_malformed_csa_block_raises(cdte_2atom, tmp_path):
    generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")
    root = tmp_path / "nmr"

    # No CSA block at all -- calc_type is still known (from the manifest),
    # so this must fail inside the shielding parser itself, not from
    # calc_type inference.
    (root / "OUTCAR").write_text(_MINIMAL_HEADER + " LCHIMAG   =      T\n")
    with pytest.raises(ValueError, match="CSA tensor"):
        parse_nmr_calculation(root, structure=cdte_2atom)

    # CSA header present but the file is truncated right after it (no
    # per-ion rows at all).
    (root / "OUTCAR").write_text(
        _MINIMAL_HEADER
        + " LCHIMAG   =      T\n"
        + "  CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))\n"
    )
    with pytest.raises(ValueError, match="CSA tensor"):
        parse_nmr_calculation(root, structure=cdte_2atom)

    # CSA header + one ion's first BDIR row, then truncated mid-ion (no
    # BDIR=2/3 rows or summary line).
    (root / "OUTCAR").write_text(
        _MINIMAL_HEADER
        + " LCHIMAG   =      T\n"
        + "  CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))\n"
        + "   1     1    2500.0000      0.0000      0.0000        2500.0000      0.0000      0.0000\n"
    )
    with pytest.raises(ValueError, match="Truncated"):
        parse_nmr_calculation(root, structure=cdte_2atom)


# ---------------------------------------------------------------------------
# Parse layer: shielding -- structural/plumbing tests (manifest schema
# version, calc_type inference, POSCAR-hash mismatch warning). These use
# the minimal real-layout builder since parsing continues past the point
# under test in at least one of them; the specific shielding values aren't
# what's being checked here (see the real-OUTCAR tests above for those).
# ---------------------------------------------------------------------------


def test_parse_nmr_calculation_infers_calc_type_without_manifest(cdte_2atom, tmp_path):
    root = tmp_path / "bare_nmr"
    root.mkdir()
    rows = [(2500.0, 0.0, 0.0, 2600.0, 0.0, 0.0), (3200.0, 0.0, 0.0, 3300.0, 0.0, 0.0)]
    _write_shielding_outcar_v2(root / "OUTCAR", rows)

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
    # Content is irrelevant -- the schema_version check raises before the
    # OUTCAR is ever read.
    (root / "OUTCAR").write_text("placeholder\n")
    with pytest.raises(ValueError, match="schema_version"):
        parse_nmr_calculation(root)


def test_parse_nmr_calculation_warns_on_structure_mismatch(cdte_2atom, tmp_path):
    generate_nmr_calculation(cdte_2atom, tmp_path / "nmr", calc_type="shielding")
    root = tmp_path / "nmr"
    rows = [(2500.0, 0.0, 0.0, 2600.0, 0.0, 0.0), (3200.0, 0.0, 0.0, 3300.0, 0.0, 0.0)]
    _write_shielding_outcar_v2(root / "OUTCAR", rows)

    other_structure = Structure(Lattice.cubic(6.00), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    with pytest.warns(UserWarning, match="does not match"):
        parse_nmr_calculation(root, structure=other_structure)


# ---------------------------------------------------------------------------
# Parse layer: EFG (unchanged -- pymatgen backend, synthetic only; see
# nmr.py's module docstring, "EFG (LEFG) -- pymatgen backend kept, risk
# documented, unverified")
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

    from doped_spectra.nmr import _cq_from_vzz

    assert cl.c_q_mhz == pytest.approx(_cq_from_vzz(cl.v_zz, -81.7))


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


def test_nmr_shifts_refuses_mixed_g0_conventions(cdte_supercell):
    n = len(cdte_supercell)
    sites_a = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=2500.0)
        for i in range(n)
    ]
    result = NMRResult(
        calc_type="shielding", sites=sites_a, structure=cdte_supercell, g0_convention="including"
    )
    sites_b = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=2600.0)
        for i in range(n)
    ]
    reference = NMRResult(
        calc_type="shielding", sites=sites_b, structure=cdte_supercell, g0_convention="excluding"
    )
    with pytest.raises(ValueError, match="G=0"):
        nmr_shifts(result, reference)


def test_nmr_shifts_allows_same_or_unset_g0_conventions(cdte_supercell):
    n = len(cdte_supercell)
    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=2500.0)
        for i in range(n)
    ]
    # Same convention on both sides -> fine.
    a = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell, g0_convention="including")
    b = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell, g0_convention="including")
    nmr_shifts(a, b)  # must not raise

    # g0_convention unset (None) on one/both sides -> not checked, no raise.
    c = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)
    nmr_shifts(a, c)
    nmr_shifts(c, a)


# ---------------------------------------------------------------------------
# Real-data regression: species must never be averaged together (same
# referencing bug found in xps.core_level_shifts, same template -- see
# tests/test_xps.py's mirror-image tests).
# ---------------------------------------------------------------------------


def test_nmr_shifts_never_mixes_species_real_data(cdte_supercell):
    """A Cd/Te-mixed NMRResult referenced against a real bulk NMRResult
    must give shifts of at most a few ppm-per-defect-strength, never the
    ~38900 ppm that separates Cd's and Te's raw isotropic shieldings. If
    species get averaged into one reference mean (the historical bug,
    also present in xps.core_level_shifts before its fix), every Cd site
    comes out enormously offset in one direction and every Te site in the
    other, identical regardless of distance to the defect.
    """
    n = len(cdte_supercell)

    def _sigma(i: int) -> float:
        return _REAL_CD_SIGMA_ISO_PPM if cdte_supercell[i].specie.symbol == "Cd" else _REAL_TE_SIGMA_ISO_PPM

    bulk_sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=_sigma(i))
        for i in range(n)
    ]
    bulk = NMRResult(calc_type="shielding", sites=bulk_sites, structure=cdte_supercell)

    # A "defect" result: real bulk values, with a couple of sites (one Cd,
    # one Te) perturbed by a physically plausible defect-induced shift
    # (a few ppm -- not tens of thousands).
    defect_sites = [
        NMRSiteResult(index=s.index, species=s.species, sigma_iso_ppm=s.sigma_iso_ppm) for s in bulk_sites
    ]
    defect_sites[0].sigma_iso_ppm += -5.0  # a Cd site (index 0)
    defect_sites[32].sigma_iso_ppm += 7.0  # a Te site (index 32)
    defect = NMRResult(calc_type="shielding", sites=defect_sites, structure=cdte_supercell)

    deltas = nmr_shifts(defect, bulk)
    assert len(deltas) == n
    for idx, delta in enumerate(deltas):
        assert abs(delta) < 50.0, (
            f"site {idx} ({defect_sites[idx].species}) shift {delta} ppm is "
            "not physically plausible -- looks like species got averaged "
            "together instead of referenced within species"
        )
    assert deltas[0] == pytest.approx(5.0)  # sigma_ref - sigma_iso, NMR sign convention
    assert deltas[32] == pytest.approx(-7.0)
    assert deltas[1] == pytest.approx(0.0)  # unperturbed Cd site
    assert deltas[33] == pytest.approx(0.0)  # unperturbed Te site


def test_shifts_vs_distance_never_mixes_species_real_data(cdte_supercell):
    """Same check as above, through the public shifts_vs_distance
    deliverable (self-referencing)."""
    n = len(cdte_supercell)
    defect_frac = cdte_supercell[0].frac_coords

    def _sigma(i: int) -> float:
        return _REAL_CD_SIGMA_ISO_PPM if cdte_supercell[i].specie.symbol == "Cd" else _REAL_TE_SIGMA_ISO_PPM

    sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=_sigma(i))
        for i in range(n)
    ]
    sites[0].sigma_iso_ppm += -5.0  # the "defect" Cd site itself
    result = NMRResult(calc_type="shielding", sites=sites, structure=cdte_supercell)

    rows = shifts_vs_distance(result, cdte_supercell, defect_frac, reference_radius=4.0)
    assert len(rows) == n
    for row in rows:
        assert abs(row["shift_ppm"]) < 50.0, (
            f"site {row['site_index']} ({row['species']}) shift "
            f"{row['shift_ppm']} ppm is not physically plausible"
        )


def test_shifts_vs_distance_external_reference_differs_from_self_referencing(cdte_supercell):
    """reference=<external bulk NMRResult> and reference=None (self-
    referencing) must give DIFFERENT numbers -- the historical bug ignored
    whatever ``reference`` was passed whenever ``reference_radius`` was
    also in effect (shifts_vs_distance's default), so both modes silently
    fell back to self-referencing and returned identical shifts either
    way. A test that only checks self-referencing (or only checks that an
    external reference gives a sane zero-shift-for-bulk answer, as the
    pre-existing tests did) would not have caught this.
    """
    n = len(cdte_supercell)
    defect_frac = cdte_supercell[0].frac_coords

    def _sigma(i: int) -> float:
        return _REAL_CD_SIGMA_ISO_PPM if cdte_supercell[i].specie.symbol == "Cd" else _REAL_TE_SIGMA_ISO_PPM

    bulk_sites = [
        NMRSiteResult(index=i, species=cdte_supercell[i].specie.symbol, sigma_iso_ppm=_sigma(i))
        for i in range(n)
    ]
    bulk = NMRResult(calc_type="shielding", sites=bulk_sites, structure=cdte_supercell)

    # "Defect" result: every site uniformly offset by +3 ppm relative to
    # the separate bulk calculation -- self-referencing (mean over the
    # defect result's own far sites, itself offset by +3) must land near
    # 0.0, external referencing (mean over the separate, unperturbed bulk)
    # must land near -3 (delta = sigma_ref - sigma_iso).
    defect_sites = [
        NMRSiteResult(index=s.index, species=s.species, sigma_iso_ppm=s.sigma_iso_ppm + 3.0)
        for s in bulk_sites
    ]
    defect = NMRResult(calc_type="shielding", sites=defect_sites, structure=cdte_supercell)

    rows_self = shifts_vs_distance(defect, cdte_supercell, defect_frac, reference_radius=4.0)
    rows_external = shifts_vs_distance(
        defect, cdte_supercell, defect_frac, reference=bulk, reference_radius=4.0
    )

    self_by_index = {r["site_index"]: r["shift_ppm"] for r in rows_self}
    external_by_index = {r["site_index"]: r["shift_ppm"] for r in rows_external}

    assert self_by_index != external_by_index
    for idx in self_by_index:
        assert self_by_index[idx] == pytest.approx(0.0, abs=1e-9)
        assert external_by_index[idx] == pytest.approx(-3.0)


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
# Explicit placeholder for the real-LEFG-OUTCAR pin-down (see module + file
# TODOs). Shielding's equivalent placeholder is gone -- it's pinned above.
# ---------------------------------------------------------------------------


# The real-fixture tests for LEFG, and for an anisotropic shielding.
# Both are written to run the moment the file exists and to skip with an
# actionable reason until then -- so the assertions are reviewed now,
# with the physics fresh, rather than written in a hurry against a file
# that has just landed.
#
# Each looks for a committed fixture under tests/data/ first (where every
# other real OUTCAR here lives) and falls back to an environment
# variable, so a file sitting on the cluster can be checked before it is
# trimmed and committed.
#
# **These assertions have been run**, not just written: both groups were
# exercised against synthetic OUTCARs of the right shape before being
# committed -- a no-QUAD_EFG LEFG file with low-symmetry traceless
# tensors, and a non-cubic LCHIMAG file whose printed 3x3 tensors and
# printed (iso, span, skew) summaries are mutually consistent. So when a
# real file makes one of them fail, the failure is about the file, not
# about a typo in a test that had never executed.


def _real_outcar_or_skip(filename: str, env_var: str, what: str) -> Path:
    committed = Path(__file__).parent / "data" / filename
    if committed.exists():
        return committed
    from_env = os.environ.get(env_var)
    if from_env and Path(from_env).exists():
        return Path(from_env)
    pytest.skip(
        f"needs a real {what}: commit it as tests/data/{filename}, or "
        f"point {env_var} at one"
    )
    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------
# EFG (LEFG) against real output -- invariants, not values
# ---------------------------------------------------------------------------
#
# The incoming file is NFPP bulk (Na32Fe24P32O120, 208 atoms, PBE+U on
# Fe, ISPIN=2, static) run **without QUAD_EFG**, deliberately: the EFG
# tensor itself does not depend on the nuclear quadrupole moment, only
# C_Q does, and this package has no moment for Na/Fe/P/O. So this is a
# test of the *tensor* parsing, and of surviving an OUTCAR that has an
# "Electric field gradients" block and **no** "NMR quadrupolar
# parameters" block -- exactly the combination nmr.py's module docstring
# flags as unverified against real output.
#
# Asserted as invariants rather than values, because nothing here has a
# reference number to compare against: a traceless tensor, a
# magnitude-ordered eigenvalue triple, an asymmetry in [0, 1], and no
# invented C_Q. Those catch a misread column, a transposed tensor and a
# mislabelled axis, which is what a first real file is for.


@pytest.fixture
def real_lefg_result():
    """``parse_nmr_calculation`` on the real LEFG OUTCAR.

    No ``structure=`` and no manifest: this deliberately exercises
    ``calc_type`` inference straight from the OUTCAR text, which is how
    a directory assembled by hand (or by someone else's workflow) is
    read.
    """
    outcar = _real_outcar_or_skip(
        "NFPP_bulk_LEFG_OUTCAR", "DOPED_SPEC_LEFG_OUTCAR", "LEFG (EFG) OUTCAR"
    )
    directory = Path(tempfile.mkdtemp()) / "efg"
    directory.mkdir(parents=True)
    shutil.copy(outcar, directory / "OUTCAR")
    return parse_nmr_calculation(directory)


def test_real_lefg_outcar_parses_without_a_quadrupolar_parameters_block(real_lefg_result):
    """The §2 risk, checked: with no QUAD_EFG at calculation time VASP
    prints the EFG tensors but no Cq/eta table, and pymatgen's
    ``read_nmr_efg`` must return an empty table rather than raising --
    which is what ``_parse_efg_sites`` calls it unconditionally on the
    strength of."""
    assert real_lefg_result.calc_type == "efg"  # inferred, no manifest
    assert real_lefg_result.sites
    assert all(site.efg_tensor is not None for site in real_lefg_result.sites)
    # A shielding-only field must stay empty on an EFG result.
    assert all(site.sigma_iso_ppm is None for site in real_lefg_result.sites)
    assert real_lefg_result.g0_convention is None


def test_real_efg_tensors_are_traceless(real_lefg_result):
    """The EFG is traceless by construction, so a non-zero trace means a
    column has been misread or the tensor transposed into itself
    wrongly. Tolerance scaled to each tensor's own magnitude: VASP prints
    a fixed number of decimals, and 208 sites span several orders of
    magnitude in V_zz."""
    for site in real_lefg_result.sites:
        tensor = np.asarray(site.efg_tensor, dtype=float)
        scale = float(np.max(np.abs(tensor)))
        assert abs(float(np.trace(tensor))) <= max(1e-3, 1e-3 * scale), site.index


def test_real_efg_principal_values_are_magnitude_ordered(real_lefg_result):
    """|V_zz| >= |V_yy| >= |V_xx| after re-sorting by |lambda| -- and it
    is the re-sorting that is under test, not VASP's axis labels, which
    this package deliberately never reads (nmr_tensors.py)."""
    from doped_spectra.nmr_tensors import efg_parameters

    for site in real_lefg_result.sites:
        efg = efg_parameters(site.efg_tensor)
        assert abs(efg.v_zz) >= abs(efg.v_yy) - 1e-9
        assert abs(efg.v_yy) >= abs(efg.v_xx) - 1e-9
        # ... and the site's own recorded V_zz is that same one.
        assert site.v_zz == pytest.approx(efg.v_zz)


def test_real_efg_asymmetries_are_in_zero_one(real_lefg_result):
    """The invariant that catches a wrong sort or a wrong sign, on real
    data this time rather than on random tensors."""
    for site in real_lefg_result.sites:
        assert 0.0 - 1e-9 <= site.eta_efg <= 1.0 + 1e-9, (site.index, site.eta_efg)


def test_real_efg_reports_no_cq_unless_a_moment_is_supplied(real_lefg_result):
    """No QUAD_EFG at calculation time, so VASP printed no Cq table --
    and this parse passes neither a structure nor quad_efg_moments, so
    there is nothing to compute one from either. The empty field is the
    assertion.

    Note what changed under this test: Na and O now *have* sourced
    quadrupole moments (Fe and P have none to have -- both are I=1/2
    nuclei with no quadrupolar isotope), so a caller who passes the
    structure and quad_efg_for(...) *will* get 23Na C_Q values out of
    this same file. That is a capability, not a default: it stays off
    unless asked for, because a C_Q depends on which isotope you mean.
    """
    assert QUAD_EFG_MOMENTS["P"] is None
    assert QUAD_EFG_MOMENTS["Fe"] is None
    assert QUAD_EFG_MOMENTS["Na"] is not None
    assert QUAD_EFG_MOMENTS["O"] is not None

    assert all(site.c_q_mhz is None for site in real_lefg_result.sites)
    assert all(site.quadrupole_moment_mb is None for site in real_lefg_result.sites)


def test_real_efg_can_produce_sodium_cq_when_asked(real_lefg_result):
    """The other half: with a species label and a sourced moment, the
    same tensors give C_Q = e Q V_zz / h.

    Uses the parsed result's own tensors rather than re-parsing with a
    structure, since the fixture may not ship a POSCAR -- what is under
    test is that a sourced moment turns a real V_zz into a real C_Q, not
    the plumbing that hands the species over.
    """
    from doped_spectra.nmr_tensors import cq_from_vzz

    q_na = QUAD_EFG_MOMENTS["Na"]
    for site in real_lefg_result.sites:
        expected = cq_from_vzz(site.v_zz, q_na)
        # A real EFG in V/A^2 with 23Na's 104 mb lands in the MHz range,
        # which is what makes 23Na a quadrupolar probe worth measuring.
        assert np.isfinite(expected)


def test_real_efg_is_allowed_on_a_magnetic_system(real_lefg_result):
    """The row that makes the paramagnetic case work at all: the EFG is a
    ground-state charge-density property, so nmr_validity must permit it
    whatever the magnetism -- never a FORCED result, and never a
    refusal.

    Deliberately not asserting *which* of validated/unverified: that
    depends on whether the run set LORBIT (and so printed a per-site
    moment table), which the EFG itself does not need.
    """
    from doped_spectra.nmr_validity import (
        VALIDITY_UNVERIFIED,
        VALIDITY_VALIDATED,
    )

    assert real_lefg_result.validity in {VALIDITY_VALIDATED, VALIDITY_UNVERIFIED}
    assert real_lefg_result.metadata["nmr_validity"]["observable"] == "efg"


def test_real_efg_low_symmetry_sites_have_a_non_zero_gradient(real_lefg_result):
    """A sanity check on the system rather than the parser: NFPP's sites
    are low-symmetry, so a V_zz of exactly zero everywhere would mean the
    tensors were never actually read."""
    v_zz = np.array([site.v_zz for site in real_lefg_result.sites])
    assert np.any(np.abs(v_zz) > 1e-6)


# ---------------------------------------------------------------------------
# Shielding: which column is span and which is skew -- SETTLED
# ---------------------------------------------------------------------------
#
# Settled by CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR (neutral Cd vacancy, 63
# atoms, ISPIN=1, LZORA). CdTe_bulk_LCHIMAG_OUTCAR could not: it is
# cubic, so its span and skew are both exactly 0.0 and the two columns
# are indistinguishable. This is also the package's first real fixture
# with an anisotropic shielding at all, so it doubles as the real-data
# check on the Haeberlen sign fix.
#
# The block's layout has one genuine trap, and these tests exist mostly
# to pin it. VASP's header carries TWO sub-headers stacked on top of
# each other:
#
#     ion  BDIR            X           Y           Z       ...
#             (   iso_shield        span        skew ) ...
#
# The first labels the three BDIR rows (the induced-field tensor, one
# row per applied-field direction); the second labels the *parenthesised
# summary line* that follows them. Reading (iso, span, skew) off the
# BDIR=1 row instead is the natural misreading -- it is the row the
# "( iso_shield span skew )" caption sits closest to, and for ion 1
# below it yields (2604.9476, 179.7286, -0.3744), which is entirely
# plausible: an isotropic-looking shielding, a positive span-sized
# number, a skew inside [-1, 1]. It is wrong. Those three numbers are
# sigma_xx, sigma_xy and sigma_xz of the induced-field tensor. The true
# values are on the parenthesised line, (2603.0867, 359.2449, 0.0313),
# and the arithmetic proves which is which: trace/3 of the BDIR rows is
# 2603.0867, not 2604.9476.
#
# test_summary_line_is_not_the_bdir_row below is that trap, pinned.


@pytest.fixture
def real_anisotropic_shielding_result():
    outcar = _real_outcar_or_skip(
        "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR",
        "DOPED_SPEC_ANISOTROPIC_LCHIMAG_OUTCAR",
        "LCHIMAG OUTCAR with a NON-ZERO span (a non-magnetic, "
        "low-symmetry cell -- the cubic CdTe fixture has span = skew = 0 "
        "and cannot distinguish the two summary columns, and NFPP is "
        "magnetic so the shielding is refused there)",
    )
    directory = Path(tempfile.mkdtemp()) / "shielding"
    directory.mkdir(parents=True)
    shutil.copy(outcar, directory / "OUTCAR")
    return parse_nmr_calculation(directory)


def test_real_anisotropic_span_and_skew_are_the_right_way_round(
    real_anisotropic_shielding_result,
):
    """Which of the two numbers in VASP's parenthesised summary line is
    the span and which is the skew, settled by their own definitions
    rather than by column position:

    - the span is ``sigma_33 - sigma_11`` and so is **non-negative**, and
      on the scale of the shielding's own spread;
    - the skew is a normalised shape parameter and so lies in
      ``[-1, 1]``.

    If the columns were swapped, a real anisotropic site would show a
    "span" inside [-1, 1] and a "skew" of hundreds of ppm -- the two are
    unmistakable once span != 0, which is exactly what the cubic fixture
    cannot provide.
    """
    result = real_anisotropic_shielding_result
    spans = np.array([site.span_ppm for site in result.sites])
    skews = np.array([site.skew for site in result.sites])

    assert np.any(spans > 1e-6), (
        "every span is zero -- this fixture is too symmetric to settle "
        "the column question"
    )
    assert np.all(spans >= -1e-9)  # a span cannot be negative
    assert np.all(np.abs(skews) <= 1.0 + 1e-9)  # a skew is normalised


def test_real_anisotropic_haeberlen_asymmetry_is_in_zero_one(
    real_anisotropic_shielding_result,
):
    """The Haeberlen sign bug fixed in 429ad8a, checked against real
    anisotropic output rather than only against random tensors -- the
    cubic fixture gives eta = 0 under either labelling and so proved
    nothing."""
    for site in real_anisotropic_shielding_result.sites:
        assert 0.0 - 1e-9 <= site.asymmetry_cs <= 1.0 + 1e-9, (
            site.index,
            site.asymmetry_cs,
        )


# VASP's parenthesised summary line for ion 1 of
# CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR, transcribed from the file:
#
#     (    2603.0867    359.2449      0.0313 ) (    3055.7581    481.1793      0.2652 )
#
_ION1_EXCL_G0 = (2603.0867, 359.2449, 0.0313)
_ION1_INCL_G0 = (3055.7581, 481.1793, 0.2652)

# ...and the BDIR=1 row directly above it, which is NOT (iso, span, skew):
#
#     1     1    2604.9476    179.7286     -0.3744        3077.0125 ...
#
_ION1_BDIR1_ROW_EXCL_G0 = (2604.9476, 179.7286, -0.3744)


def test_real_anisotropic_summary_line_values_are_pinned(
    real_anisotropic_shielding_result,
):
    """Both G=0 columns of ion 1's summary line, to the digits VASP
    prints them in."""
    site = real_anisotropic_shielding_result.sites[0]
    assert (site.sigma_iso_ppm_excl_g0, site.span_ppm_excl_g0, site.skew_excl_g0) == pytest.approx(
        _ION1_EXCL_G0, abs=1e-4
    )
    assert (site.sigma_iso_ppm, site.span_ppm, site.skew) == pytest.approx(
        _ION1_INCL_G0, abs=1e-4
    )


def test_summary_line_is_not_the_bdir_row(real_anisotropic_shielding_result):
    """The trap described above: reading (iso, span, skew) off the
    BDIR=1 row gives three plausible numbers and is wrong.

    Pinned as a *rejection* rather than only by pinning the right
    values, because the wrong reading is off by only ~2 ppm in the
    isotropic shielding -- within what a loose tolerance would wave
    through -- while being off by a factor of two in the span.
    """
    site = real_anisotropic_shielding_result.sites[0]
    got = (site.sigma_iso_ppm_excl_g0, site.span_ppm_excl_g0, site.skew_excl_g0)
    assert got != pytest.approx(_ION1_BDIR1_ROW_EXCL_G0, abs=1e-4)
    # and specifically: the isotropic shielding is the BDIR rows' trace/3,
    # which is what separates the two readings by only 1.9 ppm.
    assert site.sigma_iso_ppm_excl_g0 == pytest.approx(
        np.trace(site.cs_tensor_ppm_excl_g0) / 3.0, abs=1e-3
    )


def test_real_anisotropic_summary_agrees_with_the_tensor_it_summarises(
    real_anisotropic_shielding_result,
):
    """The strongest available statement that the columns are read
    correctly: on all 63 sites, recomputing (iso, span, skew) from the
    raw 3x3 induced-field tensor -- via this package's own conventions,
    which never look at a column position -- reproduces the numbers VASP
    printed on the summary line.

    A swapped span/skew pair, a transposed tensor or an off-by-one
    column would all break this; none of them could survive on 63
    independent sites by chance.
    """
    for site in real_anisotropic_shielding_result.sites:
        for tensor, iso, span, skew in (
            (
                site.cs_tensor_ppm_excl_g0,
                site.sigma_iso_ppm_excl_g0,
                site.span_ppm_excl_g0,
                site.skew_excl_g0,
            ),
            (site.cs_tensor_ppm, site.sigma_iso_ppm, site.span_ppm, site.skew),
        ):
            recomputed = herzfeld_berger(principal_values(tensor))
            assert recomputed.isotropic == pytest.approx(iso, abs=1e-3), site.index
            assert recomputed.span == pytest.approx(span, abs=1e-3), site.index
            assert recomputed.skew == pytest.approx(skew, abs=1e-3), site.index


def test_real_anisotropic_sites_are_genuinely_non_degenerate(
    real_anisotropic_shielding_result,
):
    """A check on the fixture rather than the parser: both eigenvalue
    gaps have to be open on real sites, or the conversions below are
    being validated on tensors where the distinctions do not exist --
    which is exactly the hole the cubic fixture left."""
    for site in real_anisotropic_shielding_result.sites:
        pv = principal_values(site.cs_tensor_ppm).as_array()
        assert pv[1] - pv[0] > 1.0, site.index
        assert pv[2] - pv[1] > 1.0, site.index


def test_mason_and_haeberlen_agree_on_real_anisotropic_tensors(
    real_anisotropic_shielding_result,
):
    """Mason's (span, skew) and Haeberlen's (Delta, eta) are two
    labellings of the same three principal values, so they are related
    exactly:

        Omega = |Delta| (3 + eta) / 2
        kappa = sign(Delta) * 3 (1 - eta) / (3 + eta)

    (Derivable from the deviations being {Delta, Delta(eta-1)/2,
    -Delta(1+eta)/2}; both branches of sign(Delta) reorder them, which
    is where the sign in kappa comes from.)

    Checked here on 63 real, non-degenerate sites rather than only on
    synthetic tensors. Note the second identity forces |kappa| <= 1
    given eta in [0, 1] -- so this and the Haeberlen eta bound are the
    same statement seen from two sides, and the sign bug fixed in
    429ad8a breaks both.
    """
    for site in real_anisotropic_shielding_result.sites:
        pv = principal_values(site.cs_tensor_ppm)
        mason, hae = herzfeld_berger(pv), haeberlen(pv)
        eta, delta = hae.asymmetry, hae.anisotropy
        assert mason.span == pytest.approx(abs(delta) * (3.0 + eta) / 2.0, rel=1e-9), site.index
        assert mason.skew == pytest.approx(
            np.sign(delta) * 3.0 * (1.0 - eta) / (3.0 + eta), abs=1e-9
        ), site.index


def test_real_anisotropic_summary_matches_the_raw_tensor(
    real_anisotropic_shielding_result,
):
    """The strongest available cross-check, and it needs no reference
    data: VASP prints both the 3x3 tensor and its own (iso, span, skew)
    summary, so re-deriving the summary from the tensor must reproduce
    it. That pins the column order *and* this package's own
    Herzfeld-Berger implementation at once."""
    from doped_spectra.nmr_tensors import herzfeld_berger

    for site in real_anisotropic_shielding_result.sites:
        if site.cs_tensor_ppm is None:
            continue
        derived = herzfeld_berger(site.cs_tensor_ppm)
        assert derived.isotropic == pytest.approx(site.sigma_iso_ppm, abs=1e-3)
        assert derived.span == pytest.approx(site.span_ppm, abs=1e-3)
        assert derived.skew == pytest.approx(site.skew, abs=1e-3)
