"""A defect's dark state from doped's thermodynamics:
from_doped.dark_defect_state, and its hand-off to SRH and defect TAS
(from_doped.py's module docstring, "The dark state of a defect").

The thermodynamics is doped's own CdTe example (tests/data/README.md),
with intrinsic defects on an HSE-level gap of 1.499 eV. The checks are
against doped's own numbers where doped computes them: its Fermi level,
its concentrations, and its transition levels. The fractions are also
checked against the Boltzmann ratio, with degeneracy factors, where
doped floors its concentrations.

The TAS fixture host is PBE, gap 0.67 eV, so it is refused by default.
The positive cases use it with its conduction bands moved up to doped's
gap, as a stand-in for a host on doped's functional. That tests the
bookkeeping, not the spectrum.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import physical_constants

from doped_spectra import cli, from_doped, srh, tas
from doped_spectra.core import Spectrum

DATA = Path(__file__).parent / "data"
THERMO = DATA / "CdTe_doped_thermo" / "CdTe_LZ_thermo_wout_meta.json.gz"
HOST = DATA / "CdTe_prim_LOPTICS" / "lvel_isym0"
K_B = physical_constants["Boltzmann constant in eV/K"][0]

pytest.importorskip("doped")


@pytest.fixture(scope="module")
def thermo():
    from doped.thermodynamics import DefectThermodynamics

    return DefectThermodynamics.from_json(str(THERMO))


@pytest.fixture(scope="module")
def quenched(thermo):
    """v_Cd in Te-rich CdTe, annealed at 873 K and measured at 300 K: p-type."""
    return from_doped.dark_defect_state(thermo, "v_Cd", limit="CdTe-Te", annealing_temperature=873)


@pytest.fixture(scope="module")
def host():
    return tas.parse_tas_calculation(HOST)


@pytest.fixture(scope="module")
def host_on_dopeds_scale(host, thermo):
    valence, _, _ = tas._band_edges(host)
    conduction = np.broadcast_to(~valence[:, None, :], host.eigenvalues_eV.shape)
    shift = thermo.band_gap - host.band_gap_eV
    return dataclasses.replace(host, eigenvalues_eV=np.where(conduction, host.eigenvalues_eV + shift,
                                                             host.eigenvalues_eV))


def _dopeds_fractions(thermo, defect, fermi_level, temperature=300):
    frame = thermo.get_equilibrium_concentrations(temperature=temperature, limit="CdTe-Te", fermi_level=fermi_level,
                                                  per_charge=True, skip_formatting=True)
    concentrations = frame.loc[defect]["Concentration (cm^-3)"]
    return {int(q): c / concentrations.sum() for q, c in concentrations.items()}


# ---------------------------------------------------------------------------
# The charge states
# ---------------------------------------------------------------------------


def test_the_charge_states_are_dopeds_own_fractions(thermo):
    state = from_doped.dark_defect_state(thermo, "v_Cd", fermi_level=0.4, limit="CdTe-Te")
    for q, f in _dopeds_fractions(thermo, "v_Cd", 0.4).items():
        assert state.populations[q] == pytest.approx(f, rel=1e-9)
    assert sum(state.populations.values()) == pytest.approx(1.0)
    assert state.metadata["fermi_level_from"] == "given"
    assert state.electron_density_cm3 is None  # doped did not solve for anything


def test_the_levels_are_single_electron_ones_and_the_degeneracies_count(thermo):
    """v_Cd is negative-U: doped's stable level is (0/-2), and its
    single-electron (0/-1) and (-1/-2) levels are metastable. The chain
    needs the latter. Degeneracy factors of 6, 8 and 1 then enter each
    link's ratio."""
    state = from_doped.dark_defect_state(thermo, "v_Cd", fermi_level=0.4, limit="CdTe-Te")
    doped_levels = thermo.get_transition_levels(all=True).loc["v_Cd"]["eV from VBM"]
    assert state.transition_levels[0] == pytest.approx(doped_levels["ε(0/-1*)"], abs=1e-3)  # doped rounds
    assert state.transition_levels[-1] == pytest.approx(doped_levels["ε(-1*/-2)"], abs=1e-3)
    assert state.transition_levels[0] > state.transition_levels[-1]  # negative U
    assert state.metadata["degeneracy_factors"] == {"0": 6.0, "-1": 8.0, "-2": 1.0}
    kT = K_B * 300
    for upper, (g_upper, g_lower) in {0: (6.0, 8.0), -1: (8.0, 1.0)}.items():
        ratio = state.populations[upper - 1] / state.populations[upper]
        assert ratio == pytest.approx(g_lower / g_upper * np.exp((0.4 - state.transition_levels[upper]) / kT), rel=1e-9)


def test_rare_charge_states_keep_their_fraction_where_doped_floors_its_concentration(thermo):
    """doped floors concentrations at 1e-150 per site. At 100 K v_Te(-2)
    falls far below that, so doped's own fraction for it is the floor's;
    this one keeps the Boltzmann ratio."""
    state = from_doped.dark_defect_state(thermo, "v_Te", fermi_level=0.4, limit="CdTe-Te", temperature=100)
    assert _dopeds_fractions(thermo, "v_Te", 0.4, temperature=100)[-2] > 1e20 * state.populations[-2]
    g = state.metadata["degeneracy_factors"]
    ratio = state.populations[-2] / state.populations[-1]
    assert ratio == pytest.approx(g["-2"] / g["-1"] * np.exp((0.4 - state.transition_levels[-1]) / (K_B * 100)),
                                  rel=1e-9)


# ---------------------------------------------------------------------------
# The Fermi level and the concentration
# ---------------------------------------------------------------------------


def test_the_equilibrium_fermi_level_is_dopeds(thermo):
    state = from_doped.dark_defect_state(thermo, "v_Cd", limit="CdTe-Te")
    fermi_level, electrons, holes = thermo.get_equilibrium_fermi_level(limit="CdTe-Te", temperature=300,
                                                                        return_concs=True)
    assert state.fermi_level_eV == pytest.approx(fermi_level, abs=1e-9)
    assert (state.electron_density_cm3, state.hole_density_cm3) == pytest.approx((electrons, holes))
    frame = thermo.get_equilibrium_concentrations(temperature=300, limit="CdTe-Te", fermi_level=fermi_level,
                                                  per_charge=True, skip_formatting=True)
    assert state.defect_concentration_cm3 == pytest.approx(frame.loc["v_Cd"]["Concentration (cm^-3)"].sum())
    assert state.metadata["fermi_level_from"] == "equilibrium"


def test_the_quenched_fermi_level_and_frozen_concentration_are_dopeds(thermo, quenched):
    fermi_level, electrons, holes, frame = thermo.get_fermi_level_and_concentrations(
        annealing_temperature=873, quenched_temperature=300, limit="CdTe-Te", per_charge=True, skip_formatting=True)
    concentrations = frame.loc["v_Cd"]["Concentration (cm^-3)"]
    assert quenched.fermi_level_eV == pytest.approx(fermi_level, abs=1e-9)
    assert quenched.defect_concentration_cm3 == pytest.approx(concentrations.sum())
    for q, c in concentrations.items():
        assert quenched.populations[int(q)] == pytest.approx(c / concentrations.sum(), rel=1e-6)
    assert quenched.metadata["annealing_temperature_K"] == 873
    assert quenched.hole_density_cm3 > 1e3 * quenched.electron_density_cm3  # Te-rich and annealed: p-type


# ---------------------------------------------------------------------------
# Totals fixed through the anneal and the quench (a dopant at its measured
# concentration)
# ---------------------------------------------------------------------------


def _annealing_totals(thermo, fermi_level, temperature=873):
    frame = thermo.get_equilibrium_concentrations(temperature=temperature, limit="CdTe-Te", fermi_level=fermi_level,
                                                  per_charge=False, skip_formatting=True)
    return {str(name): float(total) for name, total in frame["Concentration (cm^-3)"].items()}


def test_fixing_a_defect_at_dopeds_own_total_gives_dopeds_quench(thermo):
    """The fixed point: a total fixed at what doped's own anneal gives it
    changes nothing, so the result must be doped's public anneal-then-quench,
    at both temperatures."""
    fermi_level, electrons, holes, frame, hot_fermi_level, *_ = thermo.get_fermi_level_and_concentrations(
        annealing_temperature=873, quenched_temperature=300, limit="CdTe-Te", per_charge=True, skip_formatting=True,
        return_annealing_values=True)
    own = _annealing_totals(thermo, hot_fermi_level)["v_Cd"]
    record = from_doped.anneal_with_fixed_totals(thermo, {"v_Cd": own}, annealing_temperature=873, limit="CdTe-Te")
    assert record["annealing_fermi_level_eV"] == pytest.approx(hot_fermi_level, abs=1e-7)
    assert record["fermi_level_eV"] == pytest.approx(fermi_level, abs=1e-7)
    assert (record["electron_density_cm-3"], record["hole_density_cm-3"]) == pytest.approx((electrons, holes),
                                                                                           rel=1e-5)
    for (defect, charge), row in frame.iterrows():
        label = f"{int(charge):+d}" if charge else "0"
        assert record["concentrations_cm-3"][defect][label] == pytest.approx(row["Concentration (cm^-3)"], rel=1e-5)
    assert record["annealing_temperature_K"] == 873 and record["temperature_K"] == 300
    json.dumps(record)


def test_a_fixed_total_is_held_and_the_free_defects_see_it_during_the_anneal(thermo):
    """v_Cd, an acceptor, held at 1e17 cm^-3 (35 times what Te-rich CdTe
    gives it at 873 K). It is there during the anneal, so the Fermi level
    falls and every free defect freezes in at the level the anneal then
    has: not at the one it would have without it, which is what fixing a
    concentration after the anneal (doped 3.2.1's fixed_defects) gives."""
    free = from_doped.dark_defect_state(thermo, "v_Cd", limit="CdTe-Te", annealing_temperature=873)
    record = from_doped.anneal_with_fixed_totals(thermo, {"v_Cd": 1e17}, annealing_temperature=873, limit="CdTe-Te")
    assert record["fixed_cm-3"] == {"v_Cd": 1e17}
    assert record["totals_cm-3"]["v_Cd"] == pytest.approx(1e17, rel=1e-12)
    assert sum(record["concentrations_cm-3"]["v_Cd"].values()) == pytest.approx(1e17, rel=1e-9)
    assert free.defect_concentration_cm3 < 1e17 / 30

    hot = record["annealing_fermi_level_eV"]
    unpinned_hot = thermo.get_equilibrium_fermi_level(limit="CdTe-Te", temperature=873)
    assert hot == pytest.approx(unpinned_hot - 0.246, abs=2e-3)  # more acceptors: lower (0.719 to 0.473 eV)
    with_it, without_it = _annealing_totals(thermo, hot), _annealing_totals(thermo, unpinned_hot)
    for defect, total in record["totals_cm-3"].items():
        if defect != "v_Cd":
            assert total == pytest.approx(with_it[defect], rel=1e-6)
    # The compensating donors are what the difference is for. One with the 2+ state alone freezes in at the
    # Boltzmann factor of twice that shift (696 times the dopant-free anneal's); Te_Cd, 1+ and neutral there, at 1.3.
    donor = "Te_i_Td_Te2.83_b"
    assert set(record["concentrations_cm-3"][donor]) == {"+2"}
    boltzmann = np.exp(2 * (unpinned_hot - hot) / (8.617333262e-5 * 873))
    assert record["totals_cm-3"][donor] / without_it[donor] == pytest.approx(boltzmann, rel=1e-3)
    assert boltzmann == pytest.approx(696, rel=0.02)
    assert record["totals_cm-3"]["Te_Cd"] / without_it["Te_Cd"] == pytest.approx(1.31, abs=0.01)

    # Charge neutral at both temperatures, to the solver's tolerance.
    charged = sum(abs(int(q)) * c for charges in record["concentrations_cm-3"].values() for q, c in charges.items())
    scale = charged + record["electron_density_cm-3"] + record["hole_density_cm-3"]
    assert abs(record["net_charge_cm-3"]) < 1e-6 * scale
    assert abs(record["annealing_net_charge_cm-3"]) < 1e-6 * scale
    assert record["fermi_level_eV"] < free.fermi_level_eV  # and still lower after the quench


def test_the_dark_state_takes_fixed_totals(thermo, tmp_path):
    """dark_defect_state, and a defects file's doped block, solve the Fermi
    level at the fixed totals: the state is charge neutral at the measured
    concentration, where a bare 'concentration' is an imposed one."""
    from doped_spectra.defects_file import read_defects_file

    record = from_doped.anneal_with_fixed_totals(thermo, {"v_Cd": 1e17}, annealing_temperature=873, limit="CdTe-Te")
    state = from_doped.dark_defect_state(thermo, "v_Cd", limit="CdTe-Te", annealing_temperature=873,
                                         fixed_concentrations={"v_Cd": 1e17})
    assert state.fermi_level_eV == pytest.approx(record["fermi_level_eV"], abs=1e-12)
    assert state.defect_concentration_cm3 == pytest.approx(1e17)
    assert state.metadata["fermi_level_from"] == "quenched"
    assert state.metadata["fixed_concentrations_cm-3"] == {"v_Cd": 1e17}
    assert state.metadata["annealing_fermi_level_eV"] == pytest.approx(record["annealing_fermi_level_eV"])
    other = from_doped.dark_defect_state(thermo, "Te_Cd", limit="CdTe-Te", annealing_temperature=873,
                                         fixed_concentrations={"v_Cd": 1e17})
    assert other.defect_concentration_cm3 == pytest.approx(record["totals_cm-3"]["Te_Cd"])

    with pytest.raises(ValueError, match="annealing_temperature"):
        from_doped.dark_defect_state(thermo, "v_Cd", limit="CdTe-Te", fixed_concentrations={"v_Cd": 1e17})
    with pytest.raises(ValueError, match="fermi_level"):
        from_doped.dark_defect_state(thermo, "v_Cd", fermi_level=0.4, fixed_concentrations={"v_Cd": 1e17})
    with pytest.raises(ValueError, match="no defect to fix"):  # an empty one is not "nothing asked"
        from_doped.dark_defect_state(thermo, "v_Cd", limit="CdTe-Te", annealing_temperature=873,
                                     fixed_concentrations={})

    def defects_file(doped, **defect):
        path = tmp_path / "d.yaml"
        path.write_text(json.dumps({
            "doped": {"thermodynamics": str(THERMO), "chempot_limit": "CdTe-Te", "annealing_temperature": 873,
                      **doped},
            "defects": {"v_Cd": {"dirs": {0: "a", -1: "b", -2: "c"}, **defect}}}))
        return read_defects_file(path, defect_keys={"dirs"})

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # nothing imposed: the total is the one neutrality was solved at
        dark = defects_file({"fixed_concentrations": {"v_Cd": 1e17}}).dark_state("v_Cd", temperature=300.0,
                                                                                keep={0, -1, -2})
    assert dark.concentration_cm3 == pytest.approx(1e17)
    assert dark.population["neutrality"] == "solved at the fixed totals"
    assert dark.population["fixed_concentrations_cm-3"] == {"v_Cd": 1e17}
    assert "fixed" in dark.population["totals"]
    assert dark.fractions() == pytest.approx({q: f for q, f in state.populations.items() if q in (0, -1, -2)},
                                             rel=1e-3)
    # The same number as a bare concentration is still an imposed one, and a different one is imposed on top.
    with pytest.warns(UserWarning, match="NOT re-solved"):
        imposed = defects_file({}, concentration=1e17).dark_state("v_Cd", temperature=300.0, keep={0, -1, -2})
    assert imposed.population["neutrality"].startswith("externally_imposed")
    assert imposed.fractions()[-2] != pytest.approx(dark.fractions()[-2], rel=0.05)
    with pytest.warns(UserWarning, match="NOT re-solved"):
        defects_file({"fixed_concentrations": {"v_Cd": 1e17}}, concentration=3e17).dark_state(
            "v_Cd", temperature=300.0, keep={0, -1, -2})
    from doped_spectra.defects_file import DefectsFileError

    with pytest.raises(DefectsFileError, match="fixed_concentrations"):
        defects_file({"fixed_concentrations": {"v_Cd": "a lot"}})
    with pytest.raises(DefectsFileError, match="names v_Cd_0, not in the DefectThermodynamics; it has v_Cd"):
        defects_file({"fixed_concentrations": {"v_Cd_0": 1e17}})
    # Never dropped quietly: without an anneal, or with the Fermi level given (a scan's), it is refused.
    with pytest.raises(ValueError, match="annealing_temperature"):
        defects_file({"fixed_concentrations": {"v_Cd": 1e17}, "annealing_temperature": None}).dark_state(
            "v_Cd", temperature=300.0)
    with pytest.raises(ValueError, match="give one or the other"):
        defects_file({"fixed_concentrations": {"v_Cd": 1e17}}).dark_state(
            "v_Cd", temperature=300.0, overrides={"dark_fermi_level": 0.4})
    hotter = defects_file({"fixed_concentrations": {"v_Cd": 1e17}}).dark_state(
        "v_Cd", temperature=300.0, overrides={"annealing_temperature": 973})  # a scan's anneal keeps the total
    assert hotter.concentration_cm3 == pytest.approx(1e17)
    assert hotter.record["fermi_level_eV"] != pytest.approx(dark.record["fermi_level_eV"], abs=1e-3)


def test_fixed_totals_that_cannot_be_held_are_refused(thermo):
    from doped.thermodynamics import DefectThermodynamics

    fix = from_doped.anneal_with_fixed_totals
    with pytest.raises(ValueError, match="'v_Cd_0' is not a defect in this DefectThermodynamics; it has v_Cd"):
        fix(thermo, {"v_Cd_0": 1e17}, annealing_temperature=873, limit="CdTe-Te")
    for bad in (0.0, -1e17, float("nan")):
        with pytest.raises(ValueError, match="positive concentration"):
            fix(thermo, {"v_Cd": bad}, annealing_temperature=873, limit="CdTe-Te")
    with pytest.raises(ValueError, match="no defect to fix"):
        fix(thermo, {}, annealing_temperature=873, limit="CdTe-Te")
    with pytest.raises(ValueError, match="temperature"):
        fix(thermo, {"v_Cd": 1e17}, annealing_temperature=0, limit="CdTe-Te")
    entries = list(thermo.defect_entries.values())
    with pytest.raises(ValueError, match="needs the bulk DOS"):
        fix(DefectThermodynamics(entries, chempots=thermo.chempots), {"v_Cd": 1e17}, annealing_temperature=873)
    with pytest.raises(ValueError, match="needs chemical potentials"):
        fix(DefectThermodynamics(entries, bulk_dos=thermo.bulk_dos), {"v_Cd": 1e17}, annealing_temperature=873)


def test_fixed_totals_agree_with_dopeds_py_sc_fermi_route(thermo):
    """The route the NFPP concentrations came from
    (studies/2026-10-19_nfpp_concentrations/concentrations.py
    --fixed-anneal): doped's py-sc-fermi backend through two private
    FermiSolver methods. Skipped where py-sc-fermi is not installed; with
    py-sc-fermi 2.2.2 and doped 3.2.1 the two agree to 1e-7 eV and to 7e-7
    of every total, at 1e16, 1e17 and 1e18 cm^-3."""
    pytest.importorskip("py_sc_fermi")
    from doped.thermodynamics import FermiSolver

    pinned = {"v_Cd": 1e17}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = FermiSolver(defect_thermodynamics=thermo, backend="py-sc-fermi")
        limits = thermo.chempots["limits_wrt_el_refs"]["CdTe-Te"]
        el_refs = thermo.chempots["elemental_refs"]
        hot = solver._generate_defect_system(single_chempot_dict=limits, el_refs=el_refs, temperature=873,
                                             fixed_defects=pinned)
        frozen = {name: conc for name, conc in hot.concentration_dict().items()
                  if name not in ("Fermi Energy", "n0", "p0", "Dopant") and name not in pinned}
        cold = solver._generate_defect_system(single_chempot_dict=limits, el_refs=el_refs, temperature=873)
        for species in cold.defect_species:
            if species.name in frozen:
                species.fix_concentration(frozen[species.name] / 1e24 * cold.volume)
        solver._fix_defect_concentrations(cold, pinned)
        cold.temperature = 300
        theirs = cold.concentration_dict(decomposed=True)
        their_totals, their_anneal = cold.concentration_dict(), hot.concentration_dict()
    record = from_doped.anneal_with_fixed_totals(thermo, pinned, annealing_temperature=873, limit="CdTe-Te")
    assert record["annealing_fermi_level_eV"] == pytest.approx(float(their_anneal["Fermi Energy"]), abs=1e-5)
    assert record["fermi_level_eV"] == pytest.approx(float(their_totals["Fermi Energy"]), abs=1e-5)
    for defect, ours in record["concentrations_cm-3"].items():
        assert record["totals_cm-3"][defect] == pytest.approx(their_totals[defect], rel=1e-4), defect
        for charge, concentration in theirs[defect].items():
            label = f"{int(charge):+d}" if int(charge) else "0"
            if ours[label] > 1e-3 * record["totals_cm-3"][defect]:
                assert ours[label] == pytest.approx(concentration, rel=1e-4), (defect, charge)


def test_what_doped_cannot_give_is_refused(thermo, tmp_path):
    from doped.thermodynamics import DefectThermodynamics

    with pytest.raises(ValueError, match="is not a defect in this DefectThermodynamics; it has v_Cd"):
        from_doped.dark_defect_state(thermo, "v_Cd_0")
    with pytest.raises(ValueError, match="give one or the other"):
        from_doped.dark_defect_state(thermo, "v_Cd", fermi_level=0.4, annealing_temperature=873)
    entries = list(thermo.defect_entries.values())
    with pytest.raises(ValueError, match="needs the bulk DOS"):
        from_doped.dark_defect_state(DefectThermodynamics(entries, chempots=thermo.chempots), "v_Cd")
    bare = DefectThermodynamics(entries, bulk_dos=thermo.bulk_dos)
    with pytest.raises(ValueError, match="needs chemical potentials"):
        from_doped.dark_defect_state(bare, "v_Cd")
    # A given Fermi level still gives the fractions, but no concentration.
    assert from_doped.dark_defect_state(bare, "v_Cd", fermi_level=0.4).defect_concentration_cm3 is None
    with pytest.raises(ValueError, match="not a doped DefectThermodynamics"):
        from_doped.dark_defect_state(DATA / "CdTe_vCd-2_fnv_parsed.json", "v_Cd")


def test_restricting_to_the_states_a_calculation_follows(quenched):
    assert quenched.restricted_to([0, -1, -2]).populations == pytest.approx(quenched.populations, rel=1e-15)
    with pytest.raises(ValueError, match="more than max_dropped"):
        quenched.restricted_to([0, -1])  # v_Cd(-2) holds 3% in the dark
    kept = quenched.restricted_to([0, -1], max_dropped=0.05)
    assert sum(kept.populations.values()) == pytest.approx(1.0)
    assert kept.metadata["dropped_fraction"] == pytest.approx(quenched.populations[-2])
    with pytest.raises(ValueError, match=r"no v_Cd entry in charge state\(s\) \+1"):
        quenched.restricted_to([1, 0])


# ---------------------------------------------------------------------------
# The TAS host's energy scale
# ---------------------------------------------------------------------------


def test_the_host_must_share_dopeds_energy_scale(quenched, host, host_on_dopeds_scale):
    with pytest.raises(ValueError, match="one functional's energy scale"):
        quenched.check_host_gap(host.band_gap_eV)  # PBE, against doped's HSE-level gap
    assert abs(quenched.check_host_gap(host_on_dopeds_scale.band_gap_eV)) < 1e-9
    intrinsic = dataclasses.replace(quenched, fermi_level_eV=0.795)  # mid-gap on doped's scale
    with pytest.raises(ValueError, match="not inside the TAS host's gap"):
        intrinsic.check_host_gap(host.band_gap_eV, tolerance=1.0)


def test_srh_and_defect_tas_take_dopeds_dark_state(quenched, host_on_dopeds_scale):
    """With doped's degeneracy factors in the dark state, detailed balance
    still holds by construction: no pump, no change."""
    host = host_on_dopeds_scale
    electron, hole = {0: 1e-8, -1: 1e-9}, {-1: 1e-7, -2: 1e-6}
    n_x, fermi_level = quenched.defect_concentration_cm3, quenched.fermi_level_eV
    background = tas.dark_carrier_densities(host, 300, fermi_level)
    dark = quenched.restricted_to([0, -1, -2]).populations
    rest = srh.steady_state_trapping(n_x, dark, 0.0, electron, hole, background=background)
    for q, f in dark.items():
        assert rest.populations[q] == pytest.approx(f, rel=1e-9, abs=1e-15)

    pumped = srh.steady_state_trapping(n_x, dark, 1e17, electron, hole, background=background)
    sigma = {q: _sigma(center, 1e-15) for q, center in ((0, 0.40), (-1, 0.55), (-2, 0.30))}
    md = tas.defect_transient_absorption(host, sigma, n_x, dark, pumped, 300, 1e17,
                                         dark_fermi_level=fermi_level).metadata
    assert md["free_hole_density_cm-3"] == pytest.approx(pumped.free_hole_density_cm3, rel=1e-12)
    assert md["dark_populations"]["-1"] == pytest.approx(quenched.populations[-1])


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def _sigma(center, amplitude):
    grid = np.linspace(0.0, 10.0, 2001)
    return Spectrum(grid, amplitude * np.exp(-(((grid - center) / 0.15) ** 2)), kind="optical", units="eV",
                    is_stick=False, metadata={"quantity": "absorption_cross_section", "intensity_units": "cm^2",
                                              "supercell_defect_concentration_cm-3": 4.6e20})


def test_spec_tas_defect_from_doped_thermodynamics(tmp_path):
    flags = []
    for charge, center in ((0, 0.40), (-1, 0.55), (-2, 0.30)):
        path = tmp_path / f"sigma_{charge}.json"
        cli._write_spectrum_json(_sigma(center, 1e-15), path)
        flags += ["--cross-section", str(charge), str(path)]
    common = ["tas", "defect", "--host", str(HOST), *flags, "--carrier-density", "1e18"]
    doped = ["--doped-thermodynamics", str(THERMO), "--defect", "v_Cd", "--chempot-limit", "CdTe-Te",
             "--annealing-temperature", "873"]
    capture = ["--electron-capture", "0", "1e-8", "--electron-capture", "-1", "1e-9",
               "--hole-capture", "-1", "1e-7", "--hole-capture", "-2", "1e-6"]
    output = tmp_path / "doped.json"

    # The fixture host is PBE, doped's gap HSE-level: refused, as it should be.
    assert cli.main([*common, *doped, *capture, "--output", str(output)]) == 1
    # Told to look past that, it runs: this checks the plumbing only.
    assert cli.main([*common, *doped, *capture, "--gap-tolerance", "0.9", "--output", str(output)]) == 0
    md = json.loads(output.read_text())["metadata"]
    record = md["doped_dark_state"]
    assert record["defect"] == "v_Cd" and record["fermi_level_from"] == "quenched"
    assert md["defect_concentration_cm-3"] == pytest.approx(record["defect_concentration_cm-3"])
    assert md["dark_fermi_level_eV"] == pytest.approx(record["fermi_level_eV"])
    assert md["srh"]["thermal_emission"] is True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cli.main([*common, "--defect", "v_Cd", "--dark-charge", "0",
                         "--defect-concentration", "1e16"]) == 2  # --defect alone
        assert cli.main([*common, "--doped-thermodynamics", str(THERMO)]) == 2  # no --defect
        assert cli.main([*common, *doped, "--dark-charge", "0"]) == 2
        assert cli.main([*common, *doped, "--transition-level", "0", "0.5", *capture]) == 2
        assert cli.main([*common, "--defect-concentration", "1e16"]) == 2  # no dark state at all
        assert cli.main([*common, "--dark-charge", "0"]) == 2  # no concentration
