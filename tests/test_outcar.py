"""Tests for doped_spectra._outcar.load_outcar_for_reading -- the
shared bypass of pymatgen's Outcar.__init__ eager parse, used everywhere
this package reads one specific OUTCAR block (dielectric.py, xas.py's
core_level_shift_from_outcar, xps.py's core-state-eigen reads, nmr.py's
EFG path, ir.py's LEPSILON OUTCAR fallback) rather than reconstructing the
whole object's usual all-or-nothing state.

Every fixture here is deliberately a single OUTCAR block and *nothing
else* -- no "total plane-waves NPLWV=" line, no NBANDS, no energies -- to
prove the point: a bare ``pymatgen.io.vasp.outputs.Outcar(path)`` crashes
on these (``IndexError``, confirmed below), because its ``__init__``
unconditionally requires fields none of this package's own readers ever
asked for; ``load_outcar_for_reading`` must not.
"""

from __future__ import annotations

import pytest
from pymatgen.io.vasp.outputs import Outcar

from doped_spectra._outcar import load_outcar_for_reading, read_optional_table

# No "total plane-waves NPLWV=" line anywhere below -- see the module
# docstring for why that's the point, not an oversight.
_HEADER = " vasp.6.4.0 complex\n\n executed on LinuxIFC date 2024.01.01\n"


def test_raises_file_not_found_for_missing_outcar(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_outcar_for_reading(tmp_path / "does_not_exist")


def test_bare_outcar_construction_crashes_on_these_fixtures(tmp_path):
    """The bug this module exists to route around, pinned directly: a
    real, current pymatgen ``Outcar(path)`` construction on any of the
    single-block fixtures below raises ``IndexError`` from deep inside
    ``__init__`` (its own "total plane-waves NPLWV=" line is required
    unconditionally, with no guard for zero matches) -- before any of
    this package's own ``read_*`` calls even get a chance to run. If a
    future pymatgen release fixes this, this test (not the ones below)
    is the one that will start failing -- see this module's docstring
    and _outcar.py's for what to reconsider then.
    """
    path = tmp_path / "OUTCAR"
    path.write_text(_HEADER + " IBRION =     -1\n")
    with pytest.raises(IndexError):
        Outcar(path)


def test_read_freq_dielectric(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        _HEADER
        + " frequency dependent      IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects)\n"
        "------------------------------------------------------\n"
        "    E(ev)      X         Y         Z         XY        YZ        ZX\n"
        "  1.0000   0.1000   0.1000   0.1000   0.0000   0.0000   0.0000\n"
        "------------------------------------------------------\n"
        " frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, no local field effects)\n"
        "    E(ev)      X         Y         Z         XY        YZ        ZX\n"
        "  1.0000   1.0000   1.0000   1.0000   0.0000   0.0000   0.0000\n"
        "------------------------------------------------------\n"
    )
    outcar = load_outcar_for_reading(path)
    outcar.read_freq_dielectric()
    assert list(outcar.dielectric_energies) == [1.0]
    assert outcar.dielectric_tensor_function.shape == (1, 3, 3)


def test_read_avg_core_poten(tmp_path):
    entries = [(1, -10.1234), (2, -20.5678)]
    line = "".join(f"{idx:8d}{val:9.4f}" for idx, val in entries)
    path = tmp_path / "OUTCAR"
    path.write_text(
        _HEADER + "   the norm of the test charge is    0.00000\n"
        f"{line}\n"
        " E-fermi :   1.2345     XC(G=0): ...\n"
    )
    outcar = load_outcar_for_reading(path)
    potentials = outcar.read_avg_core_poten()
    assert potentials == [[-10.1234, -20.5678]]


def test_read_core_state_eigen(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        _HEADER + " NIONS =      2\n\n"
        " the core state eigen\n"
        "    1   1s  -100.0000   2s  -10.0000\n"
        "    2   1s  -200.0000\n"
        " E-fermi :   1.2345     XC(G=0): ...\n"
    )
    outcar = load_outcar_for_reading(path)
    eigs = outcar.read_core_state_eigen()
    assert eigs[0]["1s"] == [-100.0]
    assert eigs[1]["1s"] == [-200.0]


def test_read_nmr_efg_tensor(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        _HEADER + " Electric field gradients (V/A^2)\n"
        "-----------------------------------------------------\n"
        " ion      V_xx      V_yy      V_zz      V_xy      V_xz      V_yz\n"
        "-----------------------------------------------------\n"
        "    1     1.0000   2.0000   -3.0000   0.0000   0.0000   0.0000\n"
        "-----------------------------------------------------\n"
    )
    outcar = load_outcar_for_reading(path)
    tensors = outcar.read_nmr_efg_tensor()
    assert len(tensors) == 1
    import numpy as np

    np.testing.assert_allclose(tensors[0], [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -3.0]])
    # No "NMR quadrupolar parameters" table in this fixture: reading it
    # must report nothing found rather than fail. pymatgen 2025.10.7's own
    # read_nmr_efg raises IndexError here, which is what
    # read_optional_table exists for (nmr.py reads it the same way).
    read_optional_table(outcar, "read_nmr_efg", "efg", [])
    assert outcar.data.get("efg") in (None, [])


def test_read_optional_table_treats_a_missing_section_as_empty(tmp_path):
    """Whatever the pymatgen version: no hyperfine table means an empty
    one, for nmr.py to refuse with its own reason."""
    path = tmp_path / "OUTCAR"
    path.write_text(_HEADER)
    outcar = load_outcar_for_reading(path)
    read_optional_table(outcar, "read_fermi_contact_shift", "fermi_contact_shift", {})
    assert not (outcar.data.get("fermi_contact_shift") or {}).get("fch")


def test_read_lepsilon(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        _HEADER + " MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)\n"
        "------------------------------------------------------\n"
        "           9.000000    0.000000    0.000000\n"
        "           0.000000    9.000000    0.000000\n"
        "           0.000000    0.000000    9.000000\n"
        "------------------------------------------------------\n"
        "\n"
        " BORN EFFECTIVE CHARGES (including local field effects) (in |e|, cummulative output)\n"
        " -------------------------------------------------\n"
        " ion    1\n"
        "    1     2.00000    0.00000    0.00000\n"
        "    2     0.00000    2.00000    0.00000\n"
        "    3     0.00000    0.00000    2.00000\n"
        " -------------------------------------------------\n"
    )
    outcar = load_outcar_for_reading(path)
    outcar.read_lepsilon()
    assert outcar.dielectric_tensor == [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]
    assert len(outcar.born) == 1


# ---------------------------------------------------------------------------
# read_final_density, and the one NELECT pattern it shares with charge.py.
# Two readers of one line drifted once already (nmr_validity carried a
# third, which captured only the x component of a non-collinear moment);
# these pin what the shared definition has to reject.
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

from doped_spectra._outcar import NELECT_HEADER_RE, read_final_density  # noqa: E402

_DATA = Path(__file__).parent / "data"


def test_the_nelect_pattern_carries_both_guards():
    """Either guard alone rejects the title doped/ShakeNBreak writes, so
    neither is ever the only thing between a charge state and an electron
    count. Keeping both is the point, not redundancy to trim."""
    good = "   NELECT =     566.0000    total number of electrons"
    assert NELECT_HEADER_RE.search(good).group(1) == "566.0000"

    # The real trap, caught by the trailing-description guard: the POSCAR
    # title carries no such description.
    assert NELECT_HEADER_RE.search(" POSCAR: vac_1_Cd[0. 0. 0.]_KV=-dNELECT=-2") is None
    # The case the field-start guard is there for: same title shape, but
    # followed by the words that would otherwise let it through.
    assert NELECT_HEADER_RE.search("  dNELECT = -2   total number of electrons") is None


@pytest.mark.skipif(
    not (_DATA / "CdTe_vCd-2_dNELECT_head_OUTCAR").exists(),
    reason="needs the real charged-defect OUTCAR head",
)
def test_read_final_density_is_not_fooled_by_the_poscar_title():
    """v_Cd(-2) in CdTe: "dNELECT=-2" appears twice in the header, both
    times before the real NELECT at 566."""
    density = read_final_density(_DATA / "CdTe_vCd-2_dNELECT_head_OUTCAR")
    assert density.nelect == 566.0
    # A head-only extract: no charge density was ever written to it.
    assert density.electrons is None
