"""Per-group paramagnetic contact shifts from spin-flip pairs
(``paramagnetic_flip.py``, docs/paramagnetic.md section 1).

The cells are stand-ins for parsed LHYPERFINE runs, built from couplings
per unit spin chosen by hand: each centre i of each calculation carries
S_z = m_i, and each nucleus n gets VASP's printed coupling

    A_VASP,n = sum_i a_{n,i} m_i / <S_z>_cell,  <S_z>_cell = sum_i m_i

(VASP normalises by the cell's total <S_z>; paramagnetic.py). What is
tested is that the shift comes back as

    delta_n = sum_i a_{n,i} S_i(S_i+1) g_e mu_B / (3 k_B T gamma_n/2pi)

-- every centre with its own S, every centre along the field -- from the
reference and the flip alone, and that a pair that is not a pair is
refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from scipy.constants import Boltzmann, physical_constants

from doped_spectra import cli, nmr, sample
from doped_spectra.defects_file import read_defects_file
from doped_spectra.nmr import NMRResult, NMRSiteResult, paramagnetic_shifts, paramagnetic_stick_spectrum

MU_B = physical_constants["Bohr magneton"][0]
GAMMA_LI7 = 16.548  # MHz/T, 7Li gamma/2pi (IUPAC 2001, Harris et al., Pure Appl. Chem. 73, 1795)
G_E, T = 2.0023, 300.0
#: Local moments (muB) the stand-in OUTCARs report: high-spin Fe(II) and
#: Fe(III) and a d1 dopant carry somewhat less than 2S in the PAW sphere.
MOMENT = {"Fe": 3.7, "Ti": 0.9, "Fe3": 4.2}
#: Two Fe(II) host centres (S = 2), a Ti dopant (S = 1/2), two Li nuclei.
SPECIES = ["Fe", "Fe", "Ti", "Li", "Li"]
COORDS = [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.25, 0.25, 0.25], [0.75, 0.6, 0.3]]
#: a_{n,i}, MHz per unit spin of centre i (columns Fe0, Fe1, Ti2), per Li nucleus.
COUPLINGS = {3: [0.3, 0.1, 0.4], 4: [-0.05, 0.2, -0.6]}
CONVERSION = dict(g_electron=G_E, temperature_k=T, orbital_shift_ppm=0.0, orbital_shift_source="omitted")


def _curie(spin):
    """g_e mu_B S(S+1) / (3 k_B T), 1/T."""
    return G_E * MU_B * spin * (spin + 1) / (3 * Boltzmann * T)


def _structure(species=SPECIES, coords=COORDS):
    return Structure(Lattice.cubic(8.0), species, coords)


def _cell(spins_z, *, couplings=COUPLINGS, structure=None, moments=None, core_fraction=0.0,
          calc_type="hyperfine", magnetic_order="other"):
    """A parsed hyperfine run whose centres carry ``spins_z`` (S_z per
    centre, in SPECIES order) and whose nuclei see ``couplings``: VASP's
    A_tot, A_1c as it would print them (A_1c the ``core_fraction`` of the
    whole), <S_z> = sum of the spins, and each centre's local moment."""
    structure = structure or _structure()
    s_z = float(sum(spins_z))
    centres = [i for i, sp in enumerate(structure) if sp.specie.symbol != "Li"]
    sites = []
    for i, site in enumerate(structure):
        if i in couplings:
            a_vasp = sum(a * m for a, m in zip(couplings[i], spins_z)) / s_z
            sites.append(NMRSiteResult(index=i, species="Li", a_tot_mhz=(1 - core_fraction) * a_vasp,
                                       a_1c_mhz=core_fraction * a_vasp, gyromagnetic_ratio_mhz_per_t=GAMMA_LI7))
        else:
            sites.append(NMRSiteResult(index=i, species=site.specie.symbol, a_tot_mhz=1.0, a_1c_mhz=0.0,
                                       gyromagnetic_ratio_mhz_per_t=None))
    if moments is None:
        moments = [np.sign(m) * MOMENT[structure[i].specie.symbol] for i, m in zip(centres, spins_z)]
    magnetic = [{"index": i, "species": structure[i].specie.symbol, "moment_mu_b": float(m)}
                for i, m in zip(centres, moments)]
    metadata = {"magnetic_order": magnetic_order,
                "nmr_validity": {"evidence": {"total_magnetisation_mu_b": 2 * s_z}, "magnetic_sites": magnetic}}
    return NMRResult(calc_type=calc_type, sites=sites, structure=structure, metadata=metadata)


#: The reference: both Fe up, the Ti dopant antiparallel to them.
REFERENCE = (2.0, 2.0, -0.5)
#: The flip: the Ti dopant reversed, along the Fe.
TI_FLIP = (2.0, 2.0, 0.5)
GROUPS = {"Fe": 2.0, "Ti": 0.5}


def _hand(n):
    """delta_n by hand: sum_i a_{n,i} S_i(S_i+1), each over gamma, times
    g_e mu_B / (3 k_B T), in ppm."""
    spins = (2.0, 2.0, 0.5)
    return sum(a * s * (s + 1) for a, s in zip(COUPLINGS[n], spins)) / GAMMA_LI7 * _curie(1.0) / 2 * 1e6


# ---------------------------------------------------------------------------
# The hand-worked example
# ---------------------------------------------------------------------------


def test_two_groups_dopant_antiparallel_gives_the_hand_shift_with_its_sign():
    """Fe(II) S=2 host plus a Ti S=1/2 antiparallel in the reference.

    Li 3: a = (0.3, 0.1, 0.4) MHz per unit spin. Reference U = 0.3*2 + 0.1*2
    + 0.4*(-1/2) = 0.6 MHz at <S_z> = 3.5; the Ti flip U = 1.0 at <S_z> =
    4.5. So c_Ti = (0.6 - 1.0) / (2 * (-1) * 1/2) = 0.4 and c_Fe = 0.4.
    delta = (0.4 * 2*3 + 0.4 * (1/2)(3/2)) / 16.548 T * 2.0023 mu_B /
    (3 k_B 300 K) = 2.7 / 16.548 * 1.4944e-3 /T * 1e6 = 243.8 ppm.

    The dopant's term is +0.4 * 0.75 = +0.3 (of 2.7), positive although the
    dopant was antiparallel in the reference: entered with its reference
    sign it would be 2.1 (189.6 ppm), and entered as a_i m_i (S + 1) with
    the host's S = 2 it would be 2.4 - 0.6 = 1.8."""
    reference, flip = _cell(REFERENCE), _cell(TI_FLIP)
    spectrum = paramagnetic_stick_spectrum(reference, flips={"Ti": flip}, group_spins=GROUPS,
                                           include_core_polarisation=False, **CONVERSION)
    shifts = paramagnetic_shifts(reference, flips={"Ti": flip}, group_spins=GROUPS,
                                 include_core_polarisation=False, **CONVERSION)
    assert np.isnan(shifts[:3]).all()
    assert shifts[3] == pytest.approx(243.8, abs=0.1)
    assert shifts[3] == pytest.approx(_hand(3), rel=1e-12)
    # Li 4: c_Fe = 0.15, c_Ti = -0.6: 0.15 * 6 - 0.6 * 0.75 = +0.45.
    assert shifts[4] == pytest.approx(0.45 / GAMMA_LI7 * _curie(1.0) / 2 * 1e6, rel=1e-12)
    assert shifts[4] == pytest.approx(_hand(4), rel=1e-12)

    record = spectrum.metadata["paramagnetic"]
    assert record["group_spins"] == GROUPS
    assert record["groups"]["Fe"]["sites"] == [0, 1] and record["groups"]["Ti"]["sites"] == [2]
    assert record["groups"]["Ti"]["sign_in_reference"] == "-"
    assert record["remainder_group"] == "Fe"
    couplings = record["couplings_per_unit_spin_mhz"]
    assert couplings[3]["Fe"] == pytest.approx(0.4, rel=1e-12)
    assert couplings[3]["Ti"] == pytest.approx(0.4, rel=1e-12)
    assert couplings[4]["Fe"] == pytest.approx(0.15, rel=1e-12)
    assert couplings[4]["Ti"] == pytest.approx(-0.6, rel=1e-12)
    site = next(s for s in spectrum.metadata["paramagnetic_sites"] if s["index"] == 3)
    dopant_ppm = 0.4 * _curie(0.5) / GAMMA_LI7 * 1e6
    assert site["contact_ppm_by_group"]["Ti"] == pytest.approx(dopant_ppm, rel=1e-12) and dopant_ppm > 0
    check = record["flip_pair_checks"]["Ti"]
    assert check["flipped_group"] == "Ti" and check["n_reversed"] == 1 and check["largest_displacement_ang"] == 0
    assert record["configurations"]["reference"]["s_z"] == pytest.approx(3.5)
    assert record["configurations"]["Ti"]["s_z"] == pytest.approx(4.5)
    assert sorted(spectrum.positions) == pytest.approx(sorted(shifts[3:]))


def test_the_core_term_enters_every_calculation_of_the_pair():
    """A_1c carries 30 % of each coupling: with it the hand value comes back,
    without it 70 % of it (every U scales alike)."""
    reference, flip = _cell(REFERENCE, core_fraction=0.3), _cell(TI_FLIP, core_fraction=0.3)
    kwargs = dict(flips={"Ti": flip}, group_spins=GROUPS, **CONVERSION)
    with_core = paramagnetic_shifts(reference, include_core_polarisation=True, **kwargs)
    without = paramagnetic_shifts(reference, include_core_polarisation=False, **kwargs)
    assert with_core[3] == pytest.approx(_hand(3), rel=1e-12)
    assert without[3] == pytest.approx(0.7 * _hand(3), rel=1e-12)


def test_three_groups_with_a_hole_by_site_index_two_flips():
    """Fe(II) S=2, one Fe(III) hole S=5/2 (given by site index, the rest of
    the Fe by species) and the Ti dopant: three groups, two flips, every
    coupling back and the hand shift."""
    species = ["Fe", "Fe", "Ti", "Fe", "Li", "Li"]
    coords = COORDS[:3] + [[0, 0, 0.5]] + COORDS[3:]
    structure = _structure(species, coords)
    couplings = {4: [0.3, 0.1, 0.4, -0.2], 5: [0.05, 0.02, -0.3, 0.5]}
    spins = (2.0, 2.0, 0.5, 2.5)
    reference = (2.0, 2.0, -0.5, 2.5)
    moments = [3.7, 3.7, -0.9, 4.2]

    def cell(spins_z):
        return _cell(spins_z, couplings=couplings, structure=structure,
                     moments=[np.sign(m) * abs(x) for m, x in zip(spins_z, moments)])

    flips = {"Ti": cell((2.0, 2.0, 0.5, 2.5)), "hole": cell((2.0, 2.0, -0.5, -2.5))}
    shifts, records, inputs = nmr._paramagnetic_shifts_by_model(
        cell(reference), flips=flips, group_spins={"Fe": 2.0, "Ti": 0.5, "hole": 2.5},
        group_sites={"hole": [3]}, include_core_polarisation=False, **CONVERSION)
    assert inputs["groups"]["Fe"]["sites"] == [0, 1] and inputs["groups"]["hole"]["sites"] == [3]
    for n in (4, 5):
        hand = sum(a * s * (s + 1) for a, s in zip(couplings[n], spins)) / GAMMA_LI7 * _curie(1.0) / 2 * 1e6
        assert shifts[n] == pytest.approx(hand, rel=1e-10)
        assert inputs["couplings_per_unit_spin_mhz"][n]["hole"] == pytest.approx(couplings[n][3], rel=1e-10)
        assert inputs["couplings_per_unit_spin_mhz"][n]["Fe"] == pytest.approx(sum(couplings[n][:2]), rel=1e-10)


def test_flipping_every_group_is_a_consistency_check_on_additivity():
    """Three Fe(II), one group each, every group flipped: four rows for
    three unknowns. Additive couplings fit with a residual at round-off and
    the hand shift; a flip whose coupling is off by 0.01 MHz in U does not,
    and is refused when a residual bound is given."""
    structure = _structure(["Fe", "Fe", "Fe", "Li", "Li"])
    couplings = {3: [0.3, 0.1, 0.25], 4: [-0.05, 0.2, 0.1]}

    def cell(spins_z, couplings=couplings):
        return _cell(spins_z, couplings=couplings, structure=structure)

    groups = {"A": 2.0, "B": 2.0, "C": 2.0}
    sites = {"A": [0], "B": [1], "C": [2]}
    flips = {"A": cell((-2.0, 2.0, 2.0)), "B": cell((2.0, -2.0, 2.0)), "C": cell((2.0, 2.0, -2.0))}
    shifts, _, inputs = nmr._paramagnetic_shifts_by_model(cell((2.0, 2.0, 2.0)), flips=flips, group_spins=groups,
                                                          group_sites=sites, include_core_polarisation=False,
                                                          **CONVERSION)
    assert inputs["n_configurations"] == 4 and inputs["remainder_group"] is None
    assert inputs["max_abs_residual_mhz"] < 1e-12
    assert shifts[3] == pytest.approx(0.65 / GAMMA_LI7 * _curie(2.0) * 1e6, rel=1e-12)

    # 0.01 MHz more U at Li 3 in the C flip: U = A <S_z>, <S_z> = 2.
    off = cell((2.0, 2.0, -2.0))
    off.sites[3].a_tot_mhz += 0.01 / 2.0
    flips["C"] = off
    with pytest.raises(ValueError, match="does not fit"):
        nmr._paramagnetic_shifts_by_model(cell((2.0, 2.0, 2.0)), flips=flips, group_spins=groups, group_sites=sites,
                                          include_core_polarisation=False, max_residual_mhz=1e-3, **CONVERSION)


# ---------------------------------------------------------------------------
# One group: today's single-S result
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("law, theta", [("curie", None), ("curie_weiss", -40.0)])
def test_a_single_group_reproduces_the_single_s_conversion(law, theta):
    """Two aligned Fe(II), no dopant: one group, no flip. Every site's
    shift equals nmr.paramagnetic_shifts with --spin 2 --n-magnetic-centres 2."""
    structure = _structure(["Fe", "Fe", "Li", "Li"], [COORDS[0], COORDS[1], COORDS[3], COORDS[4]])
    result = _cell((2.0, 2.0), couplings={2: [0.3, 0.1], 3: [-0.05, 0.2]}, structure=structure,
                   magnetic_order="FM")
    common = dict(include_core_polarisation=False, law=law, theta_k=theta, **CONVERSION)
    single = paramagnetic_shifts(result, spin=2.0, n_magnetic_centres=2, **common)
    grouped = paramagnetic_shifts(result, group_spins={"Fe": 2.0}, **common)
    np.testing.assert_array_equal(np.isnan(single), np.isnan(grouped))
    np.testing.assert_allclose(grouped, single, rtol=1e-12, atol=0)
    assert np.isfinite(grouped[2:]).all()


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _shifts(reference, flips, **kwargs):
    return paramagnetic_shifts(reference, flips=flips, **{"group_spins": GROUPS,
                                                          "include_core_polarisation": False,
                                                          **CONVERSION, **kwargs})


def test_a_flip_that_collapsed_back_is_refused():
    """The Ti run converged back to the reference's direction; or an Fe
    went along with it."""
    collapsed = _cell(REFERENCE)
    with pytest.raises(ValueError, match="(?s)not the reference with group 'Ti' reversed.*should have reversed"):
        _shifts(_cell(REFERENCE), {"Ti": collapsed})
    dragged = _cell((2.0, 2.0, 0.5), moments=[3.7, -3.7, 0.9])
    with pytest.raises(ValueError, match="site 1.*should have kept its direction"):
        _shifts(_cell(REFERENCE), {"Ti": dragged})


def test_a_flip_that_changed_a_moment_is_refused():
    shrunk = _cell(TI_FLIP, moments=[3.7, 3.7, 0.3])
    with pytest.raises(ValueError, match="changed by more than 0.5 muB"):
        _shifts(_cell(REFERENCE), {"Ti": shrunk})


def test_mismatched_cells_are_refused():
    moved = list(map(list, COORDS))
    moved[3] = [0.25, 0.25, 0.26]  # 0.08 A
    with pytest.raises(ValueError, match="sits 0.08 A from its place"):
        _shifts(_cell(REFERENCE), {"Ti": _cell(TI_FLIP, structure=_structure(coords=moved))})
    reordered = _structure(["Fe", "Ti", "Fe", "Li", "Li"], [COORDS[0], COORDS[2], COORDS[1], *COORDS[3:]])
    with pytest.raises(ValueError, match="atoms in the reference's order"):
        _shifts(_cell(REFERENCE), {"Ti": _cell(TI_FLIP, structure=reordered)})


def test_a_group_spin_the_cell_did_not_converge_to_is_refused():
    """Ti given S = 3/2 when the cells' <S_z> say 1/2."""
    with pytest.raises(ValueError, match=r"converged to <S_z> = 3.5.*= 2\.5"):
        _shifts(_cell(REFERENCE), {"Ti": _cell(TI_FLIP)}, group_spins={"Fe": 2.0, "Ti": 1.5})


def test_a_flip_with_net_spin_down_is_refused():
    """Reversing the larger group leaves <S_z> negative: what VASP divides
    by then was not established, so the smaller group is the one to flip."""
    with pytest.raises(ValueError, match="net <S_z> = -4.5, not positive"):
        _shifts(_cell(REFERENCE), {"Fe": _cell((-2.0, -2.0, -0.5))})


def test_missing_flip_for_a_mixed_cell_is_refused():
    """Three groups and one flip; a centre in no group; and the single-S
    conversion of a mixed cell, which names the flip input."""
    species = ["Fe", "Fe", "Ti", "Fe", "Li", "Li"]
    structure = _structure(species, COORDS[:3] + [[0, 0, 0.5]] + COORDS[3:])
    couplings = {4: [0.3, 0.1, 0.4, -0.2], 5: [0.05, 0.02, -0.3, 0.5]}
    reference = _cell((2.0, 2.0, -0.5, 2.5), couplings=couplings, structure=structure,
                      moments=[3.7, 3.7, -0.9, 4.2])
    flip = _cell((2.0, 2.0, 0.5, 2.5), couplings=couplings, structure=structure, moments=[3.7, 3.7, 0.9, 4.2])
    with pytest.raises(ValueError, match=r"groups \['Fe', 'hole'\] have no flip calculation"):
        paramagnetic_shifts(reference, flips={"Ti": flip}, group_spins={"Fe": 2.0, "Ti": 0.5, "hole": 2.5},
                            group_sites={"hole": [3]}, include_core_polarisation=False, **CONVERSION)
    with pytest.raises(ValueError, match=r"1 magnetic centre\(s\) of the reference are in no group: 2 \(Ti"):
        _shifts(_cell(REFERENCE), {}, group_spins={"Fe": 2.0})
    with pytest.raises(ValueError, match="not all alike.*--flip GROUP=DIR.*flip_dirs"):
        paramagnetic_shifts(_cell(REFERENCE), spin=2.0, n_magnetic_centres=3, include_core_polarisation=False,
                            **CONVERSION)


def test_a_measured_susceptibility_is_not_divided_between_groups():
    with pytest.raises(ValueError, match="cannot be used per group"):
        _shifts(_cell(REFERENCE), {"Ti": _cell(TI_FLIP)}, law="mu_eff")
    with pytest.raises(ValueError, match="belong to the single-S conversion"):
        _shifts(_cell(REFERENCE), {"Ti": _cell(TI_FLIP)}, spin=2.0)


# ---------------------------------------------------------------------------
# spec sample --technique paramagnetic_nmr, flip_dirs per state
# ---------------------------------------------------------------------------


@pytest.fixture
def cells(monkeypatch, tmp_path):
    """bulk: three aligned Fe(II); ti: one of them replaced by Ti,
    antiparallel; ti_flip: the same cell with Ti reversed."""
    bulk_structure = _structure(["Fe", "Fe", "Fe", "Li", "Li"])
    bulk_couplings = {3: [0.3, 0.1, 0.25], 4: [-0.05, 0.2, 0.1]}
    table = {"bulk": _cell((2.0, 2.0, 2.0), couplings=bulk_couplings, structure=bulk_structure,
                           magnetic_order="FM"),
             "ti": _cell(REFERENCE), "ti_flip": _cell(TI_FLIP)}
    monkeypatch.setattr(sample, "_read_nmr_cell", lambda directory: table[Path(directory).name])
    for name in table:
        (tmp_path / name).mkdir()
    return table, tmp_path


def _file(tmp_path, **extra):
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"defects": {"Ti_Fe": {
        "concentration": 1e19, "dark_charge": 0, "defect_frac_coords": COORDS[2],
        "dirs": {"paramagnetic_nmr": {0: "ti"}}, **extra}}}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


OPTIONS = {"species": "Li", "linewidth": 1.0, "radius": 20.0, "spin": 2.0, "g_electron": G_E,
           "include_core_polarisation": "no", "orbital_shift_ppm": 0.0, "orbital_shift_source": "omitted",
           "temperature_k": T}


def test_sample_route_takes_flip_dirs_per_state(cells):
    """The Ti state's Li shifts are the hand values; the bulk's stay the
    single-S ones of its three Fe(II) (--spin 2)."""
    _, tmp_path = cells
    file = _file(tmp_path, group_spins={0: {"Fe": 2, "Ti": 0.5}}, flip_dirs={0: {"Ti": "ti_flip"}})
    _, excess = sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk", file, options=dict(OPTIONS))
    delta = excess["Ti_Fe"][0]
    contact = delta.metadata["contact_ppm"]
    assert contact["defect"][3] == pytest.approx(_hand(3), rel=1e-12)
    assert contact["defect"][4] == pytest.approx(_hand(4), rel=1e-12)
    bulk_hand = (0.3 + 0.1 + 0.25) / GAMMA_LI7 * _curie(2.0) * 1e6
    assert contact["bulk"][3] == pytest.approx(bulk_hand, rel=1e-12)
    record = delta.metadata["paramagnetic"]["defect"]
    assert record["group_spins"] == {"Fe": 2.0, "Ti": 0.5}
    assert record["flip_dirs"] == {"Ti": str(tmp_path / "ti_flip")}
    assert record["flip_pair_checks"]["Ti"]["n_reversed"] == 1
    assert record["couplings_per_unit_spin_mhz"][3]["Ti"] == pytest.approx(0.4, rel=1e-12)


def test_sample_route_refuses_a_mixed_state_without_flips(cells):
    _, tmp_path = cells
    with pytest.raises(ValueError, match="not all alike.*flip_dirs"):
        sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk", _file(tmp_path), options=dict(OPTIONS))
    from doped_spectra.defects_file import DefectsFileError

    with pytest.raises(DefectsFileError, match="flip_dirs or group_sites but no group_spins"):
        sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk",
                              _file(tmp_path, flip_dirs={0: {"Ti": "ti_flip"}}), options=dict(OPTIONS))
    with pytest.raises(DefectsFileError, match="both spin and group_spins"):
        sample.build_excesses("paramagnetic_nmr", tmp_path / "bulk",
                              _file(tmp_path, spin={0: 2}, group_spins={0: {"Fe": 2, "Ti": 0.5}}),
                              options=dict(OPTIONS))


# ---------------------------------------------------------------------------
# spec nmr parse --group-spin --flip
# ---------------------------------------------------------------------------

PARSE = ["--paramagnetic", "--g-electron", str(G_E), "--temperature", str(T), "--no-core-polarisation",
         "--orbital-shift", "0", "--orbital-shift-source", "omitted"]


@pytest.fixture
def parsed(monkeypatch, tmp_path):
    table = {"ref": _cell(REFERENCE), "flip": _cell(TI_FLIP)}
    monkeypatch.setattr(nmr, "parse_nmr_calculation", lambda directory, **_: table[Path(directory).name])
    return tmp_path


def test_cli_group_spins_and_flip_reach_the_conversion(parsed, capsys):
    out = parsed / "spectrum.json"
    status = cli.main(["nmr", "parse", "--dir", str(parsed / "ref"), *PARSE, "--group-spin", "Fe=2",
                       "--group-spin", "Ti=0.5", "--flip", f"Ti={parsed / 'flip'}", "--output", str(out)])
    assert status == 0, capsys.readouterr().err
    written = json.loads(out.read_text())
    assert sorted(written["positions"]) == pytest.approx(sorted([_hand(3), _hand(4)]), rel=1e-12)
    record = written["metadata"]["paramagnetic"]
    assert record["group_spins"] == GROUPS and record["flip_dirs"] == {"Ti": str(parsed / "flip")}
    assert record["couplings_per_unit_spin_mhz"]["3"]["Ti"] == pytest.approx(0.4, rel=1e-12)

    # Sites by index give the same groups.
    status = cli.main(["nmr", "parse", "--dir", str(parsed / "ref"), *PARSE, "--group-spin", "host=2",
                       "--group-spin", "Ti=0.5", "--group-sites", "host=0,1", "--flip", f"Ti={parsed / 'flip'}",
                       "--output", str(out)])
    assert status == 0, capsys.readouterr().err
    assert json.loads(out.read_text())["metadata"]["paramagnetic"]["groups"]["host"]["sites"] == [0, 1]


def test_cli_refuses_single_s_flags_with_groups_and_names_flips_for_mixed_cells(parsed, capsys):
    status = cli.main(["nmr", "parse", "--dir", str(parsed / "ref"), *PARSE, "--group-spin", "Fe=2",
                       "--group-spin", "Ti=0.5", "--flip", f"Ti={parsed / 'flip'}", "--spin", "2"])
    assert status == 2 and "belong to the single-S conversion" in capsys.readouterr().err
    status = cli.main(["nmr", "parse", "--dir", str(parsed / "ref"), *PARSE, "--flip", f"Ti={parsed / 'flip'}"])
    assert status == 2 and "need --group-spin" in capsys.readouterr().err
    status = cli.main(["nmr", "parse", "--dir", str(parsed / "ref"), *PARSE, "--spin", "2",
                       "--n-magnetic-centres", "3"])
    assert status == 1 and "--flip GROUP=DIR" in capsys.readouterr().err
