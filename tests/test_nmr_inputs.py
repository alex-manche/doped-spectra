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


def test_ngyromag_refuses_to_invent_a_ratio_it_has_no_moment_for(silicon):
    """The table only covers species with a sourced (mu, I). Anything
    else raises, naming it -- an unsourced ratio would rescale every
    coupling by a wrong constant without ever failing.

    Silicon is the example: 29Si is NMR-active and negative-gamma, but
    its moment has not been read into NUCLEAR_MOMENTS, so it is absent
    rather than approximated."""
    from doped_spectra.nmr import NUCLEAR_MOMENTS

    assert "Si" not in NUCLEAR_MOMENTS
    with pytest.raises(NotImplementedError, match=r"\['Si'\]"):
        ngyromag_for(silicon)
    # ... and an explicit override is always accepted.
    assert ngyromag_for(silicon, {"Si": -8.4653}) == pytest.approx([-8.4653])


def test_the_ratio_table_is_derived_from_sourced_nuclear_moments():
    """The guard doing its job across three commits: this test pinned the
    table as *empty*, then as 1H-only, on the rule that whichever commit
    populated it had to change this test and say where the values came
    from. This is that commit.

    Every entry is **derived** from NUCLEAR_MOMENTS' (mu, I) rather than
    transcribed from a gamma table -- so there is no second-hand list of
    gamma values to disagree with itself (secondary compilations differ
    at ~0.1%; 31P is 17.235 by one route and 17.2514 by another).
    """
    from doped_spectra.nmr import (
        GYROMAGNETIC_RATIOS_MHZ_PER_T,
        NUCLEAR_MOMENTS,
        gyromagnetic_ratio_from_moment,
    )

    assert set(GYROMAGNETIC_RATIOS_MHZ_PER_T) == set(NUCLEAR_MOMENTS)
    for element, (moment, spin) in NUCLEAR_MOMENTS.items():
        if element == "H":
            continue  # CODATA-direct, checked below
        assert GYROMAGNETIC_RATIOS_MHZ_PER_T[element] == pytest.approx(
            gyromagnetic_ratio_from_moment(moment, spin)
        )


def test_the_derivation_reproduces_codata_for_hydrogen():
    """The cross-check that validates the whole mu -> gamma route against
    a fundamental constant, and the reason 1H itself is taken from CODATA
    rather than derived: for a bare proton CODATA measures gamma/2pi
    directly, so deriving it would substitute a less direct route for a
    more direct one -- while their agreement licenses the derivation used
    for every other nucleus.

    2.3e-9 relative. Asserted at 1e-8 so a genuine change in either
    source shows up, without pinning the last digit of a CODATA release.
    """
    from doped_spectra.nmr import (
        NUCLEAR_MOMENTS,
        gyromagnetic_ratio_from_moment,
        proton_gyromagnetic_ratio_mhz_per_t,
    )

    derived = gyromagnetic_ratio_from_moment(*NUCLEAR_MOMENTS["H"])
    codata = proton_gyromagnetic_ratio_mhz_per_t()
    assert derived == pytest.approx(codata, rel=1e-8)
    # ... and it is the *free* proton, not the shielded (in-water) one.
    from scipy.constants import physical_constants

    assert codata == pytest.approx(
        physical_constants["proton gyromag. ratio in MHz/T"][0]
    )
    assert codata != pytest.approx(
        physical_constants["shielded proton gyromag. ratio in MHz/T"][0]
    )


def test_negative_moments_give_negative_ratios_from_the_table():
    """113Cd and 125Te have negative mu, so the table must carry negative
    gamma -- the sign chain tested in test_nmr_hyperfine.py starts here,
    at the table itself."""
    from doped_spectra.nmr import GYROMAGNETIC_RATIOS_MHZ_PER_T, NUCLEAR_MOMENTS

    for element in ("Cd", "Te", "O"):
        assert NUCLEAR_MOMENTS[element][0] < 0
        assert GYROMAGNETIC_RATIOS_MHZ_PER_T[element] < 0
    for element in ("H", "Na", "P", "Fe"):
        assert GYROMAGNETIC_RATIOS_MHZ_PER_T[element] > 0


def test_quadrupole_moments_cover_nfpp_with_none_where_there_is_no_isotope():
    """Na/Fe/P/O, the four NFPP species.

    Fe and P are ``None`` rather than a small number, and that is the
    physically meaningful entry: 31P is I=1/2, and iron's only NMR-active
    isotope (57Fe) is I=1/2 too while 54/56/58Fe are I=0 -- so neither
    element has *any* quadrupolar isotope, and there is no EFG signal to
    look for. ``quad_efg_for`` writes 0.0 for them and does not warn.
    """
    from doped_spectra.nmr import QUAD_EFG_MOMENTS

    # At the precision of Pyykkoe 2018 Table 2, which is where these
    # now come from: "104(1)" and "-25.58(22)" in mb. Na reads 104, not
    # 104.1 -- see QUAD_EFG_MOMENTS's comment for why that distinction
    # is worth keeping.
    assert QUAD_EFG_MOMENTS["Na"] == pytest.approx(104.0)
    assert QUAD_EFG_MOMENTS["O"] == pytest.approx(-25.58)
    assert QUAD_EFG_MOMENTS["P"] is None
    assert QUAD_EFG_MOMENTS["Fe"] is None


def test_the_new_source_reproduces_the_existing_pyykkoe_entries():
    """Why the new source is trusted at all: it reproduces the three
    numeric entries that were already here from Pyykkoe's compilation,
    exactly, and independently confirms the two ``None`` ones.

    Written as a test rather than a comment so that changing either
    number in future has to acknowledge the other."""
    from doped_spectra.nmr import QUAD_EFG_MOMENTS

    # EasySpin/Stone, in barn -> mb: -0.0817, +0.171, +0.314.
    assert QUAD_EFG_MOMENTS["Cl"] == pytest.approx(-81.7)
    assert QUAD_EFG_MOMENTS["Ga"] == pytest.approx(171.0)
    assert QUAD_EFG_MOMENTS["As"] == pytest.approx(314.0)
    # NOTE two of these are superseded in Pyykkoe's 2017 revision, which
    # was consulted directly for the NFPP entries: it gives Cl-35
    # -81.12 and As-75 311(2), both marked as new values, against the
    # -81.7 and 314.0 carried here from Stone's 2013 table. Ga agrees
    # (171(2), and 107(1) for 71Ga), which is what makes the two sources
    # cross-checkable at all. Left as they are pending a decision on
    # whether to move the whole table to the 2017 revision -- these two
    # are CdTe-dopant entries, not NFPP ones, and switching compilations
    # piecemeal is how a table ends up internally inconsistent.
    # Every NMR-active Cd/Te isotope is I<=1/2 in that source too.
    assert QUAD_EFG_MOMENTS["Cd"] is None
    assert QUAD_EFG_MOMENTS["Te"] is None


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
