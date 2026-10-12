"""Round-trip tests of the XAS setup/parse layer (generate_xas_calculation /
parse_xas_calculation / xas_manifest.yaml / align_spectra), mirroring
tests/test_ir.py's phonopy_disp.yaml round trip and tests/test_nmr.py's
synthetic-OUTCAR strategy.

Builds a minimal but format-correct fake POTCAR (checked against
vasp_electrons.split_potcar_blocks, not pymatgen's PotcarSingle -- see
vasp_electrons.py's split_potcar_blocks docstring for why) and fake OUTCAR "frequency
dependent IMAGINARY DIELECTRIC FUNCTION" / "average (electrostatic)
potential at core" blocks, verified line-by-line against
pymatgen.io.vasp.outputs.Outcar's own parsing (read_freq_dielectric,
read_avg_core_poten) while writing this file, not guessed.

A real VASP 6.6.0 ICORELEVEL=2 OUTCAR is available under
``tests/data/CdTe_bulk_XAS_TeK_OUTCAR`` (Te K edge, CdTe bulk, 64 atoms --
see ``tests/data/README.md`` for full provenance) and exercised by
``test_parse_real_outcar_smoke`` below -- but its spectrum itself is
essentially empty (998/1000 zero, the rest ~1e-9 numerical noise): it was
run at VASP's ground-state-default NBANDS (346 for NELECT=577, ~57
unoccupied bands), the exact under-converged-NBANDS bug ``vasp_electrons.
resolve_nbands``/``generate_xas_calculation`` now defaults against (see
vasp_electrons.py's ``NBANDS_MULTIPLIER`` comment) -- so this fixture is **not**
suitable for pinning real spectrum *values* (isotropic-averaging
convention, exact table formatting beyond "parses without error", ...),
only for confirming the parser doesn't choke on real output. See
``test_pin_against_real_outcar_spectrum_values`` below for the still-open
TODO once a properly NBANDS/k-mesh-converged real OUTCAR exists.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

yaml = pytest.importorskip("yaml")

_REAL_XAS_OUTCAR = Path(__file__).parent / "data" / "CdTe_bulk_XAS_TeK_OUTCAR"
_REAL_XAS_MANIFEST = Path(__file__).parent / "data" / "CdTe_bulk_XAS_manifest.yaml"

from doped_spectra.core import Spectrum  # noqa: E402
from doped_spectra.inputs import xas_sch_incar  # noqa: E402
from doped_spectra.xas import (  # noqa: E402
    align_spectra,
    core_level_shift_from_outcar,
    generate_xas_calculation,
    inequivalent_absorber_sites,
    make_absorber_structure,
    neutral_nelect,
    parse_xas_calculation,
    require_aligned,
    resolve_nbands,
    split_potcar_blocks,
    write_absorber_poscar,
    write_absorber_potcar,
)

# ---------------------------------------------------------------------------
# Synthetic POTCAR / OUTCAR builders (validated against the real pymatgen
# parsers during development)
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


def _fake_dielectric_outcar(
    energies: np.ndarray,
    imag_xyz,
    electrons: float | None = None,
    nelect: float | None = None,
    magnetisation=None,
) -> str:
    """``imag_xyz``: (nE, 3) array-like of (xx, yy, zz) imaginary
    components (xy/yz/zx fixed at 0 for simplicity).

    ``nelect`` writes the header's ``NELECT = ... total number of
    electrons`` and ``electrons`` VASP's ``number of electron ...
    magnetization ...`` density summary -- the pair parse_xas_calculation
    checks a VASP directory with. Both left out by default, which is what
    an OUTCAR pruned down to its dielectric block looks like, and what
    every test written before this check existed writes."""
    lines = [
        " frequency dependent      IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects)",
        "------------------------------------------------------",
        "    E(ev)      X         Y         Z         XY        YZ        ZX",
    ]
    for e, (xx, yy, zz) in zip(energies, imag_xyz):
        lines.append(f"  {e:.4f}   {xx:.4f}   {yy:.4f}   {zz:.4f}   0.0000   0.0000   0.0000")
    lines.append("------------------------------------------------------")
    lines.append(" frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, no local field effects)")
    lines.append("    E(ev)      X         Y         Z         XY        YZ        ZX")
    for e in energies:
        lines.append(f"  {e:.4f}   1.0000   1.0000   1.0000   0.0000   0.0000   0.0000")
    lines.append("------------------------------------------------------")
    if electrons is not None:
        components = ([] if magnetisation is None
                      else [magnetisation] if isinstance(magnetisation, (int, float))
                      else list(magnetisation))
        mag = "".join(f"{component:14.7f}" for component in components)
        lines.append(f" number of electron {electrons:15.7f} magnetization{mag}")
    header = _MINIMAL_OUTCAR_HEADER + (
        f"   NELECT = {nelect:12.4f}    total number of electrons\n"
        if nelect is not None else ""
    )
    return header + "\n".join(lines) + "\n"


def _fmt_pot_line(entries: list[tuple[int, float]]) -> str:
    return "".join(f"{idx:8d}{val:9.4f}" for idx, val in entries)


def _fake_core_potential_outcar(potentials: list[float]) -> str:
    lines = ["   the norm of the test charge is    0.00000"]
    entries = list(enumerate(potentials, start=1))
    for i in range(0, len(entries), 5):
        lines.append(_fmt_pot_line(entries[i : i + 5]))
    lines.append(" E-fermi :   1.2345     XC(G=0): ...")
    return _MINIMAL_OUTCAR_HEADER + "\n".join(lines) + "\n"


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


# ---------------------------------------------------------------------------
# Site enumeration (item 7: pristine + v_Cd multiplicities)
# ---------------------------------------------------------------------------


def test_require_aligned_refuses_a_charged_cell_rather_than_warning():
    """On a charged supercell the artefact is of order a volt while the
    edge shifts being compared are of order 0.1 eV, so a warning that can
    be scrolled past is not enough. The charge comes off the Spectrum's
    own metadata, which parse_xas_calculation records -- no caller has to
    thread a flag through plotting for this to fire."""
    charged = Spectrum(
        positions=np.array([1.0, 2.0]), intensities=np.array([1.0, 1.0]),
        kind="xas", units="eV", is_stick=False, metadata={"aligned": False, "cell_charge": -2},
    )
    with pytest.raises(ValueError, match="refusing to compare spectra from a charged"):
        require_aligned({"defect": charged}, "test")


def test_require_aligned_still_only_warns_on_a_neutral_cell():
    """The existing behaviour, unchanged: an unaligned neutral comparison
    is questionable, not wrong."""
    neutral = Spectrum(
        positions=np.array([1.0, 2.0]), intensities=np.array([1.0, 1.0]),
        kind="xas", units="eV", is_stick=False, metadata={"aligned": False, "cell_charge": 0},
    )
    with pytest.warns(UserWarning, match="without a recorded energy alignment"):
        require_aligned({"defect": neutral}, "test")


def test_require_aligned_charged_override_is_explicit():
    charged = Spectrum(
        positions=np.array([1.0, 2.0]), intensities=np.array([1.0, 1.0]),
        kind="xas", units="eV", is_stick=False, metadata={"aligned": False, "cell_charge": -2},
    )
    with pytest.warns(UserWarning):
        require_aligned({"defect": charged}, "test", charged=False)


def test_align_spectra_refuses_to_align_twice():
    """Two alignments are the same quantity by different routes, not two
    corrections. Applying both would double it, so it is made impossible
    rather than documented."""
    spectrum = Spectrum(
        positions=np.array([1.0, 2.0]), intensities=np.array([1.0, 1.0]),
        kind="xas", units="eV", is_stick=False, metadata={},
    )
    once = align_spectra({"a": spectrum}, {"a": -0.2})
    assert once["a"].metadata["alignment_shift_eV"] == pytest.approx(-0.2)

    with pytest.raises(ValueError, match="not additive"):
        align_spectra(once, {"a": -0.3})


def test_inequivalent_sites_pristine(cdte):
    sites = inequivalent_absorber_sites(cdte, "Te")
    assert len(sites) == 1  # all Te equivalent in pristine zinc-blende
    assert sites[0][1] == 4


def test_inequivalent_sites_around_v_cd(cdte):
    defective = cdte.copy()
    defective.make_supercell([2, 2, 2])
    defective.remove_sites([0])  # v_Cd
    sites = inequivalent_absorber_sites(defective, "Te")
    # Removing a Cd breaks the symmetry that made every Te equivalent in the
    # pristine cell -- several distance-from-defect classes should appear.
    assert len(sites) > 1
    assert sum(mult for _, mult in sites) == defective.composition["Te"]


def test_make_absorber_structure(cdte):
    reordered, idx = make_absorber_structure(cdte, 0)
    assert idx == len(cdte) - 1
    assert reordered[idx].specie.symbol == "Cd"
    assert len(reordered) == len(cdte)


# ---------------------------------------------------------------------------
# INCAR (item 0: CLNT fix, CH_SIGMA/CH_NEDOS, xch/fch)
# ---------------------------------------------------------------------------


def test_xas_incar_edge_validation():
    with pytest.raises(ValueError, match="edge"):
        xas_sch_incar(clnt=1, edge="M5")


def test_xas_incar_clnt_must_be_positive():
    with pytest.raises(ValueError, match="clnt"):
        xas_sch_incar(clnt=0)


def test_xas_incar_defaults():
    incar = xas_sch_incar(clnt=2)
    assert incar["CLNT"] == 2
    assert incar["CH_SIGMA"] == 0.3
    assert incar["CH_NEDOS"] == 1000
    assert incar["ICORELEVEL"] == 2
    assert "NELECT" not in incar  # xch: VASP handles it automatically


def test_xas_incar_fch_requires_nelect():
    """FCH runs at the ground count, "the value as it was used without
    ICORELEVEL=2" (VASP wiki, Supercell core-hole calculations). It used
    to be written as nelect - cl_z = 71: a core hole and a valence hole."""
    with pytest.raises(ValueError, match="nelect"):
        xas_sch_incar(clnt=1, method="fch")
    incar = xas_sch_incar(clnt=1, method="fch", nelect=72.0, cl_z=1.0)
    assert incar["NELECT"] == 72.0


def test_xas_incar_xch_with_an_explicit_count_writes_the_excited_electron_in():
    """An explicit NELECT replaces VASP's automatic +CLZ instead of being
    increased by it, so a charged cell's XCH count is ground + CLZ --
    writing the ground count alone would silently be the FCH state."""
    incar = xas_sch_incar(clnt=1, method="xch", nelect=74.0, cl_z=1.0)
    assert incar["NELECT"] == 75.0
    assert incar["CLZ"] == 1.0


def test_xas_incar_refuses_an_ambiguous_nelect_override():
    """Ground or excited count? Asked for as nelect= instead of guessed."""
    with pytest.raises(ValueError, match="ground-state count as nelect="):
        xas_sch_incar(clnt=1, method="xch", user_incar_settings={"NELECT": 73})


def test_vasps_default_core_hole_count_comes_from_the_raised_absorber_zval():
    """The evidence behind the two counts above, pinned on the one real
    ICORELEVEL=2 OUTCAR in tests/data (VASP 6.6.0, no NELECT in its INCAR):
    VASP raises the absorber's ZVAL by CLZ and its default NELECT is the
    sum over those raised ZVALs. The +CLZ is therefore part of the
    *default* count, and a NELECT written in the INCAR replaces it."""
    header = _REAL_XAS_OUTCAR.read_text().split("Iteration", 1)[0]
    incar_echo = header.split(" INCAR:", 1)[1].split("POTCAR:", 1)[0]
    assert "NELECT" not in incar_echo and "CLZ = 1.0" in incar_echo
    ions = next(line for line in header.splitlines() if "ions per type" in line)
    zval = next(line for line in header.splitlines() if line.strip().startswith("ZVAL   ="))
    nelect = next(line for line in header.splitlines() if line.strip().startswith("NELECT ="))
    counts = [int(x) for x in ions.split("=")[1].split()]
    zvals = [float(x) for x in zval.split("=")[1].split()]
    assert counts == [32, 31, 1]
    assert zvals == [12.0, 6.0, 7.0]  # the absorber's Te: 6 + CLZ
    assert float(nelect.split("=")[1].split()[0]) == 577.0
    assert sum(c * z for c, z in zip(counts, zvals)) == 577.0  # = 576 neutral + CLZ


def test_xas_incar_unknown_method():
    with pytest.raises(ValueError, match="method"):
        xas_sch_incar(clnt=1, method="bse")


# ---------------------------------------------------------------------------
# POSCAR/POTCAR correspondence (item 1: the hard part)
# ---------------------------------------------------------------------------


def test_write_absorber_poscar_splits_species_block(cdte, tmp_path):
    idx, _ = inequivalent_absorber_sites(cdte, "Te")[0]
    reordered, absorber_idx = make_absorber_structure(cdte, idx)
    info = write_absorber_poscar(reordered, absorber_idx, tmp_path / "POSCAR")

    assert info["blocks"] == [("Cd", 4), ("Te", 3), ("Te", 1)]
    assert info["clnt"] == 3

    lines = (tmp_path / "POSCAR").read_text().splitlines()
    # Line 6/7 (1-indexed) are the species/count lines in a standard POSCAR.
    assert lines[5].split() == ["Cd", "Te", "Te"]
    assert lines[6].split() == ["4", "3", "1"]
    n_coord_lines = len(lines) - 8  # header, scale, 3x lattice, species, counts, "Direct"
    assert n_coord_lines == len(cdte)


def test_write_absorber_potcar_matches_poscar_blocks(cdte, fake_potcar_path, tmp_path):
    idx, _ = inequivalent_absorber_sites(cdte, "Te")[0]
    reordered, absorber_idx = make_absorber_structure(cdte, idx)
    info = write_absorber_poscar(reordered, absorber_idx, tmp_path / "POSCAR")
    write_absorber_potcar(fake_potcar_path, info["blocks"], tmp_path / "POTCAR")

    potcar_blocks = split_potcar_blocks((tmp_path / "POTCAR").read_text())
    assert [el for el, _ in potcar_blocks] == [sym for sym, _ in info["blocks"]]
    assert len(potcar_blocks) == 3  # Cd, Te, Te -- the absorber's element duplicated
    # The duplicated Te block must be byte-identical to the original.
    assert potcar_blocks[1][1] == potcar_blocks[2][1]


def test_write_absorber_potcar_missing_species_raises(cdte, tmp_path):
    idx, _ = inequivalent_absorber_sites(cdte, "Te")[0]
    reordered, absorber_idx = make_absorber_structure(cdte, idx)
    info = write_absorber_poscar(reordered, absorber_idx, tmp_path / "POSCAR")

    potcar_path = tmp_path / "POTCAR_incomplete"
    potcar_path.write_text(_fake_potcar({"Cd": 12.0}))  # no Te block
    with pytest.raises(ValueError, match="Te"):
        write_absorber_potcar(potcar_path, info["blocks"], tmp_path / "POTCAR")


def test_neutral_nelect(cdte, fake_potcar_path):
    assert neutral_nelect(cdte, fake_potcar_path) == pytest.approx(4 * 12.0 + 4 * 6.0)


def test_resolve_nbands_computes_generous_default(cdte, fake_potcar_path):
    nbands, recommended = resolve_nbands(cdte, fake_potcar_path, nbands=None)
    assert nbands == 108  # ceil(3 * 72 / 2)
    assert recommended == 108


def test_resolve_nbands_respects_explicit_value_no_warning(cdte, fake_potcar_path, recwarn):
    nbands, recommended = resolve_nbands(cdte, fake_potcar_path, nbands=200)
    assert nbands == 200
    assert recommended == 108
    assert len(recwarn) == 0


def test_resolve_nbands_warns_on_low_explicit_value(cdte, fake_potcar_path):
    with pytest.warns(UserWarning, match="nbands"):
        nbands, _ = resolve_nbands(cdte, fake_potcar_path, nbands=10)
    assert nbands == 10


def test_resolve_nbands_raises_without_nbands_or_potcar(cdte):
    with pytest.raises(ValueError, match="nbands"):
        resolve_nbands(cdte, None, nbands=None)


def test_resolve_nbands_no_potcar_but_explicit_nbands_ok(cdte):
    nbands, recommended = resolve_nbands(cdte, None, nbands=50)
    assert nbands == 50
    assert recommended is None


# ---------------------------------------------------------------------------
# Setup layer: generate_xas_calculation (item 2: manifest, truncation)
# ---------------------------------------------------------------------------


def test_generate_xas_calculation_layout_pristine(cdte, fake_potcar_path, tmp_path):
    info = generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas", edge="K")

    assert len(info["entries"]) == 1  # all Te equivalent
    entry = info["entries"][0]
    assert entry["multiplicity"] == 4
    assert entry["is_representative"] is True
    for name in ("POSCAR", "POTCAR", "INCAR", "KPOINTS"):
        assert (tmp_path / "xas" / entry["dir"] / name).exists()

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["provenance"]["absorber_species"] == "Te"
    assert manifest["provenance"]["edge"] == "K"
    assert manifest["provenance"]["method"] == "xch"
    assert isinstance(manifest["provenance"]["poscar_sha256"], str)


# ---------------------------------------------------------------------------
# NBANDS: a real ICORELEVEL=2 run left at VASP's ground-state default
# (NBANDS=346 for NELECT=577) produced a spectrum that was 998/1000 zero
# (tests/data/CdTe_bulk_XAS_TeK_OUTCAR) -- generate_xas_calculation must
# compute a generous default via the same logic optical.py uses
# (vasp_electrons.resolve_nbands, not duplicated).
# ---------------------------------------------------------------------------


def test_generate_xas_calculation_computes_generous_nbands_default(cdte, fake_potcar_path, tmp_path):
    # 4 Cd (ZVAL=12) + 4 Te (ZVAL=6) -> NELECT=72, occupied=36, nbands=3*36=108
    # -- same fixture/arithmetic as test_optical.py's equivalent check, since
    # this is the exact same resolve_nbands logic, not a separate copy.
    info = generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas")
    assert info["nbands"] == 108

    entry = info["entries"][0]
    incar_text = (tmp_path / "xas" / entry["dir"] / "INCAR").read_text()
    assert "NBANDS = 108" in incar_text

    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["nbands"] == 108
    assert manifest["provenance"]["nbands_recommended"] == 108


def test_generate_xas_calculation_warns_on_low_nbands(cdte, fake_potcar_path, tmp_path):
    with pytest.warns(UserWarning, match="nbands"):
        info = generate_xas_calculation(
            cdte, fake_potcar_path, "Te", tmp_path / "xas", nbands=10
        )
    assert info["nbands"] == 10  # the user's explicit choice is still respected


def test_generate_xas_calculation_no_warning_for_generous_explicit_nbands(
    cdte, fake_potcar_path, tmp_path, recwarn
):
    from pymatgen.io.vasp.inputs import Kpoints

    # Dense kpoints too, so only the nbands-too-low warning is even in play
    # (a Gamma-only kpoints would also warn, for an unrelated reason, and
    # its message happens to mention "nbands" in passing too).
    generate_xas_calculation(
        cdte, fake_potcar_path, "Te", tmp_path / "xas", nbands=200,
        kpoints=Kpoints.gamma_automatic((2, 2, 2)),
    )
    nbands_warnings = [w for w in recwarn if "is less than" in str(w.message)]
    assert not nbands_warnings


# ---------------------------------------------------------------------------
# Gamma-only k-mesh warning + vasp_binary manifest field
# ---------------------------------------------------------------------------


def test_generate_xas_calculation_warns_on_gamma_only_kmesh(cdte, fake_potcar_path, tmp_path):
    with pytest.warns(UserWarning, match="Gamma"):
        generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas")


def test_generate_xas_calculation_no_gamma_warning_for_dense_kmesh(
    cdte, fake_potcar_path, tmp_path, recwarn
):
    from pymatgen.io.vasp.inputs import Kpoints

    generate_xas_calculation(
        cdte, fake_potcar_path, "Te", tmp_path / "xas",
        kpoints=Kpoints.gamma_automatic((2, 2, 2)),
    )
    gamma_warnings = [w for w in recwarn if "Gamma" in str(w.message)]
    assert not gamma_warnings


def test_generate_xas_calculation_manifest_records_vasp_binary_gam_by_default(
    cdte, fake_potcar_path, tmp_path
):
    with pytest.warns(UserWarning, match="Gamma"):
        info = generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas")
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["vasp_binary"] == "vasp_gam"


def test_generate_xas_calculation_manifest_records_vasp_std_for_dense_kmesh(
    cdte, fake_potcar_path, tmp_path
):
    from pymatgen.io.vasp.inputs import Kpoints

    info = generate_xas_calculation(
        cdte, fake_potcar_path, "Te", tmp_path / "xas",
        kpoints=Kpoints.gamma_automatic((2, 2, 2)),
    )
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["vasp_binary"] == "vasp_std"


def test_generate_xas_calculation_truncates_far_sites(fake_potcar_path, tmp_path):
    defective = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    defective.make_supercell([2, 2, 2])
    defective.remove_sites([0])

    defect_frac = [0.0, 0.0, 0.0]
    info = generate_xas_calculation(
        defective, fake_potcar_path, "Te", tmp_path / "xas",
        defect_frac_coords=defect_frac, max_radius=6.0,
    )

    dirs_written = {e["dir"] for e in info["entries"] if e["is_representative"]}
    all_dirs_referenced = {e["dir"] for e in info["entries"]}
    assert all_dirs_referenced == dirs_written  # shared entries point at a written dir
    assert len(dirs_written) < len(info["entries"])  # truncation actually reduced calc count

    shared = [e for e in info["entries"] if not e["is_representative"]]
    assert shared  # at least one site shares a directory
    for e in shared:
        assert e["distance_to_defect"] > 6.0
        assert e["shares_dir_with"] is not None


def test_generate_xas_calculation_no_truncation_without_radius(cdte, fake_potcar_path, tmp_path):
    info = generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas")
    assert all(e["is_representative"] for e in info["entries"])
    assert all(e["distance_to_defect"] is None for e in info["entries"])


def test_generate_xas_calculation_requires_both_distance_args(cdte, fake_potcar_path, tmp_path):
    with pytest.raises(ValueError, match="defect_frac_coords"):
        generate_xas_calculation(
            cdte, fake_potcar_path, "Te", tmp_path / "xas", max_radius=5.0
        )


def test_generate_xas_calculation_fch_sets_nelect(cdte, fake_potcar_path, tmp_path):
    info = generate_xas_calculation(
        cdte, fake_potcar_path, "Te", tmp_path / "xas", method="fch", cl_z=1.0
    )
    incar_text = (tmp_path / "xas" / info["entries"][0]["dir"] / "INCAR").read_text()
    assert "NELECT = 72.0" in incar_text  # 4*12 + 4*6: the ground count


@pytest.mark.parametrize(("method", "expected"), [("xch", 75.0), ("fch", 74.0)])
def test_a_charged_cells_nelect_is_read_as_its_ground_count(
    cdte, fake_potcar_path, tmp_path, method, expected
):
    """A NELECT in incar_settings (what the doped route passes for a
    charged entry) is the cell's ground count, 74 for charge -2 here. It
    used to be written verbatim, which for XCH dropped the excited
    electron (an explicit NELECT switches VASP's +CLZ off), and for FCH
    overrode the core-hole count altogether."""
    info = generate_xas_calculation(
        cdte, fake_potcar_path, "Te", tmp_path / "xas", method=method, cl_z=1.0,
        incar_settings={"NELECT": 74},
    )
    incar_text = (tmp_path / "xas" / info["entries"][0]["dir"] / "INCAR").read_text()
    assert f"NELECT = {expected}" in incar_text
    manifest = yaml.safe_load((tmp_path / "xas" / "xas_manifest.yaml").read_text())
    assert manifest["provenance"]["nelect_neutral"] == 72.0
    assert manifest["provenance"]["nelect_ground"] == 74.0
    assert manifest["provenance"]["nelect_final_state"] == expected


def test_a_neutral_xch_cell_still_leaves_nelect_to_vasp(cdte, fake_potcar_path, tmp_path):
    """Unchanged: VASP's own default is the right XCH count for a neutral
    cell, so nothing is written (and the manifest says what VASP will use)."""
    info = generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas")
    incar_text = (tmp_path / "xas" / info["entries"][0]["dir"] / "INCAR").read_text()
    assert "NELECT" not in incar_text
    manifest = yaml.safe_load((tmp_path / "xas" / "xas_manifest.yaml").read_text())
    assert manifest["provenance"]["nelect_final_state"] == 73.0


@pytest.mark.parametrize(("method", "nupdown", "ok"), [
    ("xch", 2, False), ("xch", 1, True), ("xch", 3, True),  # 72 + 1 = 73: odd
    ("fch", 2, True), ("fch", 1, False),                     # 72: even
])
def test_a_fixed_moment_has_to_fit_the_core_hole_count(
    cdte, fake_potcar_path, tmp_path, method, nupdown, ok
):
    """NUPDOWN set for the ground state (72 electrons, NUPDOWN 2) cannot be
    met by XCH's 73: the excited electron's spin channel is a physical
    choice, so it is asked for. FCH keeps 72, so the ground NUPDOWN fits."""
    def run():
        return generate_xas_calculation(
            cdte, fake_potcar_path, "Te", tmp_path / f"{method}{nupdown}", method=method,
            incar_settings={"ISPIN": 2, "NUPDOWN": nupdown},
        )
    if ok:
        run()
    else:
        with pytest.raises(ValueError, match="NUPDOWN"):
            run()


# ---------------------------------------------------------------------------
# Parse layer (item 4)
# ---------------------------------------------------------------------------


def test_round_trip_parse_pristine(cdte, fake_potcar_path, tmp_path):
    info = generate_xas_calculation(cdte, fake_potcar_path, "Te", tmp_path / "xas", edge="K")
    entry = info["entries"][0]

    energies = np.linspace(31800.0, 31820.0, 25)
    imag = np.stack([1.0 + 0.5 * np.sin((energies - 31800) / 3.0)] * 3, axis=1)
    (tmp_path / "xas" / entry["dir"] / "OUTCAR").write_text(
        _fake_dielectric_outcar(energies, imag)
    )

    result = parse_xas_calculation(tmp_path / "xas")
    assert set(result["sites"]) == {entry["site_index"]}
    site_spectrum = result["sites"][entry["site_index"]]
    assert site_spectrum.kind == "xas"
    assert site_spectrum.units == "eV"
    np.testing.assert_allclose(site_spectrum.positions, energies)
    # atol only: the fake OUTCAR round-trips through "%.4f" text, same
    # precision VASP itself writes, so bit-exact equality isn't expected.
    np.testing.assert_allclose(site_spectrum.intensities, imag[:, 0], atol=1e-4)  # isotropic, all equal here
    assert site_spectrum.metadata["multiplicity"] == 4
    assert site_spectrum.metadata["aligned"] is False

    total = result["total"]
    # Single-site case: total must equal that site's spectrum exactly.
    np.testing.assert_allclose(total.positions, energies)
    np.testing.assert_allclose(total.intensities, imag[:, 0], atol=1e-4)
    assert total.metadata["total_multiplicity"] == 4


def test_round_trip_parse_weights_by_multiplicity(fake_potcar_path, tmp_path):
    defective = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    defective.make_supercell([2, 2, 2])
    defective.remove_sites([0])

    info = generate_xas_calculation(defective, fake_potcar_path, "Te", tmp_path / "xas")
    energies = np.linspace(31800.0, 31820.0, 10)

    expected_num = np.zeros_like(energies)
    expected_denom = 0
    for entry in info["entries"]:
        outcar_path = tmp_path / "xas" / entry["dir"] / "OUTCAR"
        if not outcar_path.exists():
            level = 1.0 + 0.1 * entry["site_index"]
            imag = np.stack([np.full_like(energies, level)] * 3, axis=1)
            outcar_path.write_text(_fake_dielectric_outcar(energies, imag))
        level = 1.0 + 0.1 * entry["site_index"]
        expected_num += entry["multiplicity"] * level
        expected_denom += entry["multiplicity"]

    result = parse_xas_calculation(tmp_path / "xas")
    np.testing.assert_allclose(
        result["total"].intensities, expected_num / expected_denom, atol=1e-4
    )


def test_parse_xas_calculation_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_xas_calculation(tmp_path / "does_not_exist")


def test_parse_xas_calculation_bad_schema_version_raises(tmp_path):
    root = tmp_path / "xas"
    root.mkdir()
    (root / "xas_manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 999, "provenance": {}, "entries": []})
    )
    with pytest.raises(ValueError, match="schema_version"):
        parse_xas_calculation(root)


# ---------------------------------------------------------------------------
# Periodic distances (reused sites_within/get_distance_and_image machinery,
# cross-checked here the same way tests/test_nmr.py does)
# ---------------------------------------------------------------------------


def test_distance_to_defect_uses_periodic_images(fake_potcar_path, tmp_path):
    defective = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    defective.make_supercell([2, 2, 2])
    defective.remove_sites([0])

    defect_frac = np.array([0.0, 0.0, 0.0])
    info = generate_xas_calculation(
        defective, fake_potcar_path, "Te", tmp_path / "xas",
        defect_frac_coords=defect_frac, max_radius=100.0,  # no truncation, just annotate
    )
    for entry in info["entries"]:
        site = defective[entry["site_index"]]
        expected, _ = defective.lattice.get_distance_and_image(defect_frac, site.frac_coords)
        assert entry["distance_to_defect"] == pytest.approx(expected)
        # Sanity: minimum-image distance must never exceed a naive Cartesian
        # distance computed without wraparound.
        naive = np.linalg.norm(defective.lattice.get_cartesian_coords(site.frac_coords))
        assert entry["distance_to_defect"] <= naive + 1e-8


# ---------------------------------------------------------------------------
# Alignment (item 5: the critical part)
# ---------------------------------------------------------------------------


def test_core_level_shift_from_outcar(tmp_path):
    outcar_path = tmp_path / "OUTCAR"
    outcar_path.write_text(_fake_core_potential_outcar([-857.5, -857.5, -394.7, -394.7]))
    shift = core_level_shift_from_outcar(outcar_path, reference_site_index=2)
    assert shift == pytest.approx(-394.7)


def test_core_level_shift_from_outcar_out_of_range(tmp_path):
    outcar_path = tmp_path / "OUTCAR"
    outcar_path.write_text(_fake_core_potential_outcar([-857.5]))
    with pytest.raises(IndexError):
        core_level_shift_from_outcar(outcar_path, reference_site_index=5)


def test_align_spectra_stamps_metadata_and_shifts(cdte, fake_potcar_path, tmp_path):
    from doped_spectra.core import Spectrum

    e = np.linspace(0.0, 10.0, 5)
    s_bulk = Spectrum(e, np.ones_like(e), kind="xas", units="eV", is_stick=False)
    s_defect = Spectrum(e, np.ones_like(e), kind="xas", units="eV", is_stick=False)

    aligned = align_spectra(
        {"bulk": s_bulk, "defect": s_defect},
        shifts={"bulk": 0.0, "defect": -2.5},
        note="reference site 12, both far from defect/absorber",
    )
    assert aligned["bulk"].metadata["aligned"] is True
    assert aligned["defect"].metadata["aligned"] is True
    assert aligned["defect"].metadata["alignment_method"] == "mean_electrostatic_potential"
    assert aligned["defect"].metadata["alignment_note"].startswith("reference site")
    np.testing.assert_allclose(aligned["defect"].positions, e - 2.5)
    # Original (unaligned) spectra must be untouched (shifted() copies).
    np.testing.assert_allclose(s_defect.positions, e)


def test_align_spectra_missing_shift_raises():
    from doped_spectra.core import Spectrum

    s = Spectrum(np.array([1.0]), np.array([1.0]), kind="xas", units="eV", is_stick=False)
    with pytest.raises(ValueError, match="a"):
        align_spectra({"a": s, "b": s}, shifts={"a": 0.0})


def test_require_aligned_warns_on_unaligned_and_silent_when_aligned():
    from doped_spectra.core import Spectrum

    s_unaligned = Spectrum(np.array([1.0]), np.array([1.0]), kind="xas", units="eV", is_stick=False)
    with pytest.warns(UserWarning, match="not on a common energy scale|alignment"):
        require_aligned({"a": s_unaligned}, "some_caller")

    s_aligned = Spectrum(
        np.array([1.0]), np.array([1.0]), kind="xas", units="eV", is_stick=False,
        metadata={"aligned": True},
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        require_aligned({"a": s_aligned}, "some_caller")  # must not raise/warn


def test_plot_xas_comparison_refuses_silent_unaligned_comparison():
    from doped_spectra.core import Spectrum
    from doped_spectra.plotting import plot_xas_comparison

    e = np.linspace(0, 10, 5)
    s_unaligned = Spectrum(e, np.ones_like(e), kind="xas", units="eV", is_stick=False)
    with pytest.warns(UserWarning):
        plot_xas_comparison({"a": s_unaligned, "b": s_unaligned})


# ---------------------------------------------------------------------------
# Real-output: VASP 6.6.0, CdTe bulk, 64 atoms, Te K edge -- see
# tests/data/README.md for full provenance. Deliberately NOT a value
# regression test on the spectrum itself (see module docstring): this
# fixture's spectrum is essentially empty (998/1000 zero, the rest ~1e-9
# noise), a direct real-world illustration of the under-converged-NBANDS
# bug this task's xas.resolve_nbands/generate_xas_calculation fix targets.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_REAL_XAS_OUTCAR.exists() and _REAL_XAS_MANIFEST.exists()),
    reason=f"{_REAL_XAS_OUTCAR} / {_REAL_XAS_MANIFEST} not present",
)
def test_parse_real_outcar_smoke(tmp_path):
    """The parser must read this real OUTCAR without error and produce a
    well-formed (if physically uninformative) Spectrum -- see the module
    docstring for why no value assertions are made on the spectrum itself.
    """
    root = tmp_path / "xas"
    root.mkdir()
    (root / "xas_manifest.yaml").write_text(_REAL_XAS_MANIFEST.read_text())
    site_dir = root / "site-032"
    site_dir.mkdir()
    (site_dir / "OUTCAR").write_text(_REAL_XAS_OUTCAR.read_text())

    result = parse_xas_calculation(root)

    assert set(result["sites"]) == {32}
    site_spectrum = result["sites"][32]
    assert site_spectrum.kind == "xas"
    assert site_spectrum.units == "eV"
    assert len(site_spectrum.positions) == 1000
    assert np.all(np.isfinite(site_spectrum.positions))
    assert np.all(np.isfinite(site_spectrum.intensities))
    # Te K edge (~31.6 keV, per the manifest's edge="K"/absorber_species="Te").
    assert site_spectrum.positions.min() > 25000.0
    assert 31000.0 < site_spectrum.positions.max() < 33000.0
    assert site_spectrum.metadata["multiplicity"] == 32

    total = result["total"]
    np.testing.assert_allclose(total.positions, site_spectrum.positions)
    np.testing.assert_allclose(total.intensities, site_spectrum.intensities)


@pytest.mark.skip(
    reason=(
        "TODO: pin real spectrum *values* (isotropic-averaging convention "
        "(xx+yy+zz)/3, exact table formatting beyond 'parses without "
        "error', CLNT/CH_* tag behaviour) against a real VASP 6.6.0 "
        "ICORELEVEL=2 OUTCAR that actually has a non-trivial spectrum -- "
        "tests/data/CdTe_bulk_XAS_TeK_OUTCAR (test_parse_real_outcar_smoke "
        "above) does not qualify, its spectrum is essentially empty (see "
        "module docstring): re-run with a converged NBANDS (xas."
        "resolve_nbands, now the default) and a denser-than-Gamma-only "
        "k-mesh first."
    )
)
def test_pin_against_real_outcar_spectrum_values():
    raise NotImplementedError


# ---------------------------------------------------------------------------
# The same footing the XPS parse insists on. A site-resolved spectrum set is
# one cell with the absorber moved; a site that converged to a different
# electronic state puts a different system's spectrum into the weighted
# total, and moves its own edge for a reason that is not chemistry.
# ---------------------------------------------------------------------------

_XAS_NELECT = 1668.0


def _multi_site_xas(tmp_path, fake_potcar_path, densities, nelect=None):
    """A parsed-ready VASP XAS directory, one (electrons, magnetisation)
    pair per calculated directory."""
    defective = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    defective.make_supercell([2, 2, 2])
    defective.remove_sites([0])
    info = generate_xas_calculation(defective, fake_potcar_path, "Te", tmp_path / "xas")

    energies = np.linspace(31800.0, 31820.0, 10)
    directories = sorted({entry["dir"] for entry in info["entries"]})
    assert len(directories) >= len(densities), "fixture needs at least that many sites"
    # Directories the caller did not describe repeat the first one, so the
    # only differences in the set are the deliberate ones.
    described = list(densities) + [densities[0]] * (len(directories) - len(densities))
    for dir_name, (electrons, magnetisation) in zip(directories, described):
        imag = np.stack([np.full_like(energies, 1.0)] * 3, axis=1)
        (tmp_path / "xas" / dir_name / "OUTCAR").write_text(
            _fake_dielectric_outcar(energies, imag, electrons, nelect, magnetisation)
        )
    return tmp_path / "xas", len(directories)


def test_parse_refuses_a_site_whose_density_drifted(fake_potcar_path, tmp_path):
    root, n = _multi_site_xas(
        tmp_path, fake_potcar_path,
        [(_XAS_NELECT, None), (2498.4, None)], nelect=_XAS_NELECT,
    )
    with pytest.raises(ValueError) as excinfo:
        parse_xas_calculation(root)
    message = str(excinfo.value)
    assert "does not integrate to the electron count" in message
    # The message must talk about spectra, not core-level shifts.
    assert "weighted total" in message
    assert "parse_xas_calculation" in message and "spec xas parse" in message


def test_parse_refuses_sites_in_different_magnetic_states(fake_potcar_path, tmp_path):
    root, _ = _multi_site_xas(
        tmp_path, fake_potcar_path, [(_XAS_NELECT, 0.0), (_XAS_NELECT, 2.0)],
    )
    with pytest.raises(ValueError, match="total magnetisation spans"):
        parse_xas_calculation(root)


def test_parse_accepts_sites_that_converged(fake_potcar_path, tmp_path):
    """Integration noise against each site's own NELECT, and the same
    magnetic solution everywhere."""
    root, _ = _multi_site_xas(
        tmp_path, fake_potcar_path,
        [(_XAS_NELECT + 2.2e-6, 0.0), (_XAS_NELECT + 8e-7, 0.0)], nelect=_XAS_NELECT,
    )
    result = parse_xas_calculation(root)
    assert result["total"].metadata["backend"] == "vasp"


def test_parse_tolerances_are_an_escape_hatch(fake_potcar_path, tmp_path):
    root, _ = _multi_site_xas(
        tmp_path, fake_potcar_path, [(_XAS_NELECT, 0.0), (_XAS_NELECT, 2.0)],
    )
    with pytest.raises(ValueError):
        parse_xas_calculation(root)
    assert parse_xas_calculation(root, magnetisation_tol_mu_b=10.0)["total"] is not None


def test_parse_says_so_when_no_outcar_carries_a_density(fake_potcar_path, tmp_path):
    """Every OUTCAR pruned to its dielectric block -- which is what this
    file's own fixtures are. Not refused; said out loud."""
    root, _ = _multi_site_xas(tmp_path, fake_potcar_path, [(None, None), (None, None)])
    with pytest.warns(UserWarning, match="could not be checked"):
        parse_xas_calculation(root)


def test_cli_xas_parse_exposes_the_tolerances(fake_potcar_path, tmp_path, capsys):
    from doped_spectra.cli import main

    root, _ = _multi_site_xas(
        tmp_path, fake_potcar_path, [(_XAS_NELECT, 0.0), (_XAS_NELECT, 2.0)],
    )
    assert main(["xas", "parse", "--dir", str(root)]) != 0
    assert "total magnetisation spans" in capsys.readouterr().err

    assert main(["xas", "parse", "--dir", str(root), "--magnetisation-tol", "10"]) == 0
    assert "total magnetisation spans" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# require_aligned's message: which of the compared spectra are the problem,
# and which of those are not separate calculations at all.
# ---------------------------------------------------------------------------


def _spectrum(**metadata):
    return Spectrum(
        positions=np.array([1.0, 2.0]), intensities=np.array([1.0, 1.0]),
        kind="xas", units="eV", is_stick=False,
        metadata={"cell_charge": 0, **metadata},
    )


def test_require_aligned_counts_the_ones_that_are_fine():
    """A bare list of labels does not say whether the other spectra in the
    overlay were checked and passed, or were never looked at."""
    spectra = {
        "bulk": _spectrum(aligned=True),
        "site 4": _spectrum(aligned=True),
        "site 7": _spectrum(aligned=False),
    }
    with pytest.warns(UserWarning, match="without a recorded energy alignment") as record:
        require_aligned(spectra, "test")
    message = str(record[0].message)
    assert "'site 7'" in message
    assert "(1 of the 3 being compared)" in message


def test_require_aligned_says_nothing_about_counts_when_none_are_aligned():
    """"3 of the 3" tells the reader nothing they cannot already see."""
    spectra = {name: _spectrum(aligned=False) for name in ("a", "b", "c")}
    with pytest.warns(UserWarning, match="without a recorded energy alignment") as record:
        require_aligned(spectra, "test")
    assert "being compared" not in str(record[0].message)


def test_require_aligned_flags_labels_that_share_one_calculation():
    """A truncated-out far site reads its representative's OUTCAR. Telling
    the reader to align it separately sends them after a directory that
    was never written."""
    spectra = {
        "site 7": _spectrum(aligned=False, site_index=7, shares_dir_with=None),
        "site 2": _spectrum(aligned=False, site_index=2, shares_dir_with=7),
    }
    with pytest.warns(UserWarning, match="without a recorded energy alignment") as record:
        require_aligned(spectra, "test")
    message = str(record[0].message)
    assert "'site 2' (reads site 7's calculation)" in message
    # The representative itself is not annotated -- it *is* the calculation.
    assert "'site 7' (reads" not in message


def test_require_aligned_charged_refusal_names_charges_and_sharers():
    spectra = {
        "site 7": _spectrum(aligned=False, cell_charge=-2, shares_dir_with=None),
        "site 2": _spectrum(aligned=False, cell_charge=-2, shares_dir_with=7),
    }
    with pytest.raises(ValueError) as excinfo:
        require_aligned(spectra, "test")
    message = str(excinfo.value)
    assert "'site 7' (net charge -2)" in message
    assert "'site 2' (net charge -2) (reads site 7's calculation)" in message
