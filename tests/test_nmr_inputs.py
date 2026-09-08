"""Tests for the three NMR input sets: shielding (LCHIMAG), EFG (LEFG)
and hyperfine (LHYPERFINE).

They are three distinct sets, not one parameterised set with a flag,
because their hard constraints point in opposite directions -- ISPIN=2
is *forbidden* for the shielding and *mandatory* for the hyperfine -- and
that opposition is what most of these tests assert.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra.inputs import (
    HEAVY_ELEMENT_Z_THRESHOLD,
    nmr_efg_incar,
    nmr_hyperfine_incar,
    nmr_shielding_incar,
)
from doped_spectra.nmr import (
    generate_nmr_calculation,
    gyromagnetic_ratio_from_moment,
    ngyromag_for,
)

# Values supplied by the caller in every test below, never taken from a
# table in the package: nmr.GYROMAGNETIC_RATIOS_MHZ_PER_T is
# deliberately empty until a citable compilation is wired in, and these
# fixtures must not quietly become that compilation.
_TEST_RATIOS = {"Fe": 1.3758, "P": 17.235, "Cd": -9.4498, "Te": -13.5454, "Si": -8.4653}


@pytest.fixture
def cdte():
    return Structure(Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]])


@pytest.fixture
def silicon():
    return Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])


@pytest.fixture
def fe2p():
    return Structure(
        Lattice.cubic(6.0), ["Fe", "Fe", "P"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]
    )


# ---------------------------------------------------------------------------
# Shielding: the ISPIN guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [{"ISPIN": 2}, {"LNONCOLLINEAR": True}, {"LSORBIT": True}],
)
def test_shielding_refuses_a_spin_polarised_calculation(settings):
    """The input-time half of nmr_validity's guard: don't just refuse to
    *parse* an orbital shielding of a magnetic cell, refuse to write one.
    VASP would run it and return a shielding missing the dominant term."""
    with pytest.raises(ValueError, match="only the \\*orbital\\* contribution"):
        nmr_shielding_incar(settings)


def test_shielding_keeps_its_existing_constraints():
    """Unchanged: metallic smearing and hybrids are still refused."""
    with pytest.raises(ValueError, match="metallic smearing"):
        nmr_shielding_incar({"ISMEAR": 1})
    with pytest.raises(ValueError, match="hybrid functionals"):
        nmr_shielding_incar({"LHFCALC": True})


# ---------------------------------------------------------------------------
# Shielding: the relativistic treatment
# ---------------------------------------------------------------------------


def test_heavy_elements_get_zora_by_default(cdte):
    """Cd (48) and Te (52) are both above the threshold."""
    incar = nmr_shielding_incar(structure=cdte)
    assert incar["LZORA"] is True
    assert "LSOSHIFT" not in incar  # never automatic -- needs vasp_ncl


def test_light_elements_do_not(silicon):
    assert "LZORA" not in nmr_shielding_incar(structure=silicon)


def test_no_structure_means_no_guess():
    """"auto" with nothing to decide from sets nothing, rather than
    picking a default that would silently apply to every element."""
    assert "LZORA" not in nmr_shielding_incar()


def test_relativistic_can_be_forced_either_way(cdte, silicon):
    assert nmr_shielding_incar(structure=silicon, relativistic="zora")["LZORA"] is True
    assert "LZORA" not in nmr_shielding_incar(structure=cdte, relativistic="none")


def test_z_threshold_is_a_parameter(cdte):
    """Named and overridable, because it is a chosen convention (period 5
    and heavier) rather than a sourced criterion."""
    assert HEAVY_ELEMENT_Z_THRESHOLD == 37
    assert "LZORA" not in nmr_shielding_incar(structure=cdte, heavy_element_z_threshold=90)
    assert nmr_shielding_incar(structure=cdte, heavy_element_z_threshold=1)["LZORA"] is True


def test_unknown_relativistic_mode_is_refused(cdte):
    with pytest.raises(ValueError, match='must be "auto", "zora" or "none"'):
        nmr_shielding_incar(structure=cdte, relativistic="dirac")


def test_zora_plus_spin_orbit_shift_warns(cdte):
    """VASP: "We do not recommend using LZORA = T and LSOSHIFT = T
    together, since it gives worse results, although being formally
    correct" -- formally correct, so a warning rather than a refusal."""
    with pytest.warns(UserWarning, match="do not recommend"):
        incar = nmr_shielding_incar(structure=cdte, spin_orbit_shift=True)
    assert incar["LZORA"] is True and incar["LSOSHIFT"] is True


def test_spin_orbit_shift_alone_does_not_warn(cdte, recwarn):
    incar = nmr_shielding_incar(structure=cdte, relativistic="none", spin_orbit_shift=True)
    assert incar["LSOSHIFT"] is True
    assert "LZORA" not in incar
    assert [w for w in recwarn.list if "do not recommend" in str(w.message)] == []


def test_zora_forces_vasp_std_even_at_gamma(cdte, tmp_path):
    """LZORA "requires use of vasp_std" (wiki), so a Gamma-only heavy
    -element shielding must not be dispatched to vasp_gam -- which is
    what it would have been before."""
    import yaml

    info = generate_nmr_calculation(cdte, tmp_path / "nmr", calc_type="shielding")
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["vasp_binary"] == "vasp_std"
    # The manifest carries *why*, not just what: an unexplained
    # vasp_std on a Gamma-only cell is a submission-time surprise.
    assert "LZORA" in manifest["provenance"]["vasp_binary_reason"]

    info = generate_nmr_calculation(
        cdte, tmp_path / "nmr_norel", calc_type="shielding",
        incar_settings={"LZORA": False},
    )
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["vasp_binary"] == "vasp_gam"
    assert "Gamma" in manifest["provenance"]["vasp_binary_reason"]


def test_relativistic_none_reproduces_the_pre_6_6_0_inputs(cdte, tmp_path):
    """LZORA does not exist before VASP 6.6.0, so relativistic="none" has
    to reproduce exactly what this package wrote before the tag was
    added -- including the vasp_gam dispatch a Gamma-only cell used to
    get. That is what makes an already-launched calculation
    reproducible."""
    import yaml

    incar = nmr_shielding_incar(structure=cdte, relativistic="none")
    assert "LZORA" not in incar and "LSOSHIFT" not in incar

    info = generate_nmr_calculation(
        cdte, tmp_path / "pre660", calc_type="shielding",
        incar_settings={"LZORA": False},
    )
    manifest = yaml.safe_load(info["manifest_path"].read_text())
    assert manifest["provenance"]["vasp_binary"] == "vasp_gam"


# ---------------------------------------------------------------------------
# EFG: spin polarisation is fine here
# ---------------------------------------------------------------------------


def test_efg_accepts_spin_polarisation():
    """The deliberate asymmetry with the shielding set: the EFG is a
    ground-state charge-density property, so a paramagnet is no
    obstacle."""
    incar = nmr_efg_incar(user_incar_settings={"ISPIN": 2, "MAGMOM": "3*5.0"})
    assert incar["LEFG"] is True
    assert incar["ISPIN"] == 2
    assert incar["EDIFF"] == 1e-8  # tight density convergence, from _BASE


# ---------------------------------------------------------------------------
# Hyperfine
# ---------------------------------------------------------------------------


def test_hyperfine_sets_the_tags_vasps_own_example_does(fe2p):
    """Pinned against VASP's "Calculating the hyperfine-coupling
    constant" page: PREC=Accurate, ISMEAR=0/SIGMA=0.01, LHYPERFINE,
    NGYROMAG, LASPH, ISPIN=2 (with a tighter EDIFF than its stated
    minimum of 1e-6)."""
    incar = nmr_hyperfine_incar(ngyromag_for(fe2p, _TEST_RATIOS))

    assert incar["LHYPERFINE"] is True
    assert incar["ISPIN"] == 2
    assert incar["NGYROMAG"] == pytest.approx([1.3758, 17.235])
    assert incar["PREC"] == "Accurate"
    assert incar["ISMEAR"] == 0 and incar["SIGMA"] == 0.01
    assert incar["LASPH"] is True
    assert incar["EDIFF"] <= 1e-6
    # ENCUT is the user's convergence, never this package's guess.
    assert "ENCUT" not in incar


def test_hyperfine_needs_ngyromag():
    with pytest.raises(ValueError, match="one gyromagnetic ratio"):
        nmr_hyperfine_incar([])


def test_hyperfine_refuses_a_non_spin_polarised_request(fe2p):
    with pytest.raises(ValueError, match="requires ISPIN=2"):
        nmr_hyperfine_incar(ngyromag_for(fe2p, _TEST_RATIOS), {"ISPIN": 1})


def test_hyperfine_post_scf_reads_a_converged_wavecar(fe2p):
    incar = nmr_hyperfine_incar(ngyromag_for(fe2p, _TEST_RATIOS), post_scf=True)
    assert incar["ISTART"] == 1
    assert incar["NELM"] == 1


def test_hyperfine_allows_a_hybrid_functional(fe2p):
    """Unlike the shielding set: hybrids are the common choice in the
    paramagnetic-NMR literature, and the functional changes the answer,
    so the choice is the caller's and is not pre-empted here."""
    incar = nmr_hyperfine_incar(ngyromag_for(fe2p, _TEST_RATIOS), {"LHFCALC": True})
    assert incar["LHFCALC"] is True


# ---------------------------------------------------------------------------
# NGYROMAG: sourced or refused
# ---------------------------------------------------------------------------


def test_ngyromag_is_one_value_per_species_in_poscar_order(fe2p):
    """Positional in POTCAR order, one per *species* (not per atom) --
    two Fe and one P give two values."""
    assert ngyromag_for(fe2p, _TEST_RATIOS) == pytest.approx([1.3758, 17.235])


def test_ngyromag_refuses_to_invent_a_missing_ratio(fe2p):
    """The package's own table is empty on purpose: an unsourced ratio
    would rescale every coupling by a wrong constant without failing."""
    with pytest.raises(NotImplementedError, match="No nuclear gyromagnetic ratio"):
        ngyromag_for(fe2p)
    with pytest.raises(NotImplementedError, match=r"\['P'\]"):
        ngyromag_for(fe2p, {"Fe": 1.3758})


def test_the_shipped_ratio_table_holds_only_codata_sourced_hydrogen():
    """The guard doing its job: this test previously pinned the table as
    *empty*, on the rule that whichever commit populated it had to change
    this test and say where the values came from. This is that commit,
    and the answer is CODATA -- 1H is a bare proton, so its gyromagnetic
    ratio is a fundamental constant rather than a nuclear-data-table
    entry.

    The four isotopes that actually need a compilation are asserted
    *absent*, so nothing can drift in beside 1H without landing here."""
    from scipy.constants import physical_constants

    from doped_spectra.nmr import (
        GYROMAGNETIC_RATIOS_MHZ_PER_T,
        proton_gyromagnetic_ratio_mhz_per_t,
    )

    assert set(GYROMAGNETIC_RATIOS_MHZ_PER_T) == {"H"}
    assert GYROMAGNETIC_RATIOS_MHZ_PER_T["H"] == pytest.approx(
        physical_constants["proton gyromag. ratio in MHz/T"][0]
    )
    assert GYROMAGNETIC_RATIOS_MHZ_PER_T["H"] == pytest.approx(42.577478461)
    # ... and emphatically NOT the shielded-proton value (a proton in
    # water, 42.576385 MHz/T), which differs in the fifth digit.
    assert GYROMAGNETIC_RATIOS_MHZ_PER_T["H"] != pytest.approx(
        physical_constants["shielded proton gyromag. ratio in MHz/T"][0]
    )
    assert proton_gyromagnetic_ratio_mhz_per_t() == GYROMAGNETIC_RATIOS_MHZ_PER_T["H"]

    for species in ("Na", "P", "Cd", "Te", "Fe"):
        assert species not in GYROMAGNETIC_RATIOS_MHZ_PER_T


def test_hydrogen_needs_no_supplied_ratio():
    """The usability consequence, and the reason this entry is worth
    having: the <S_z> experiment's inputs generate with no hand-entered
    number at all."""
    from pymatgen.core import Lattice as _Lattice
    from pymatgen.core import Structure as _Structure

    from doped_spectra.nmr import proton_gyromagnetic_ratio_mhz_per_t

    single_h = _Structure(_Lattice.cubic(10.0), ["H"], [[0.0, 0.0, 0.0]])
    assert ngyromag_for(single_h) == pytest.approx(
        [proton_gyromagnetic_ratio_mhz_per_t()]
    )


def test_gyromagnetic_ratio_from_moment_uses_codata():
    """gamma/2pi = mu * (mu_N/h) / I, with mu_N/h from scipy.constants --
    so a caller with a sourced mu and I gets the conversion done here
    rather than by hand."""
    from scipy.constants import physical_constants

    mu_n_over_h = physical_constants["nuclear magneton in MHz/T"][0]

    # Spin-1/2: gamma/2pi = 2 * mu * (mu_N/h).
    assert gyromagnetic_ratio_from_moment(1.0, 0.5) == pytest.approx(2 * mu_n_over_h)
    # Linear in mu, and the sign is kept (113Cd, 125Te, 57Fe are negative).
    assert gyromagnetic_ratio_from_moment(-1.0, 0.5) == pytest.approx(-2 * mu_n_over_h)
    # Inversely proportional to I.
    assert gyromagnetic_ratio_from_moment(2.0, 1.5) == pytest.approx(
        gyromagnetic_ratio_from_moment(2.0, 3.0) * 2
    )


def test_gyromagnetic_ratio_refuses_spin_zero():
    with pytest.raises(ValueError, match="NMR silent"):
        gyromagnetic_ratio_from_moment(1.0, 0.0)


# ---------------------------------------------------------------------------
# generate_nmr_calculation: hyperfine plumbing and the magnetic order
# ---------------------------------------------------------------------------


def test_hyperfine_setup_records_ngyromag_and_the_magnetic_order(fe2p, tmp_path):
    import yaml

    info = generate_nmr_calculation(
        fe2p,
        tmp_path / "hf",
        calc_type="hyperfine",
        ngyromag=ngyromag_for(fe2p, _TEST_RATIOS),
        magnetic_order="FM",
    )
    provenance = yaml.safe_load(info["manifest_path"].read_text())["provenance"]

    assert provenance["calc_type"] == "hyperfine"
    assert provenance["ngyromag"] == pytest.approx([1.3758, 17.235])
    assert provenance["magnetic_order"] == "FM"
    assert "LHYPERFINE = True" in (tmp_path / "hf" / "INCAR").read_text()


def test_magnetic_order_is_required_and_validated(fe2p, tmp_path):
    """Required rather than defaulted: the contact-shift conversion is
    only valid for the order A_iso was computed in, and <S_z> does not
    mean the same thing in an AFM cell."""
    ngyromag = ngyromag_for(fe2p, _TEST_RATIOS)

    with pytest.raises(ValueError, match="requires magnetic_order"):
        generate_nmr_calculation(
            fe2p, tmp_path / "a", calc_type="hyperfine", ngyromag=ngyromag
        )
    with pytest.raises(ValueError, match="requires magnetic_order"):
        generate_nmr_calculation(
            fe2p, tmp_path / "b", calc_type="hyperfine", ngyromag=ngyromag,
            magnetic_order="ferromagnetic",  # not one of the accepted tokens
        )
    for order in ("FM", "AFM", "other"):
        generate_nmr_calculation(
            fe2p, tmp_path / order, calc_type="hyperfine", ngyromag=ngyromag,
            magnetic_order=order,
        )


def test_hyperfine_only_arguments_are_refused_elsewhere(fe2p, tmp_path):
    """An argument silently ignored for the wrong calc_type is how a
    setting that was supposed to matter goes missing."""
    for kwargs in (
        {"ngyromag": [1.0, 2.0]},
        {"magnetic_order": "FM"},
        {"post_scf": True},
    ):
        with pytest.raises(ValueError, match="only meaningful for calc_type='hyperfine'"):
            generate_nmr_calculation(fe2p, tmp_path / "x", calc_type="efg", **kwargs)


def test_unknown_calc_type_lists_all_three(fe2p, tmp_path):
    with pytest.raises(ValueError, match="'shielding', 'efg' or 'hyperfine'"):
        generate_nmr_calculation(fe2p, tmp_path / "y", calc_type="knight")
