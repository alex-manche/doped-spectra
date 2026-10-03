"""Fermi-contact (paramagnetic) NMR shifts, from VASP's ``LHYPERFINE``
output.

For a paramagnet the observed shift is dominated by the contact
interaction with unpaired electrons, which the orbital response
``LCHIMAG`` computes does not contain at all -- see
``docs/nmr_validity.md``. This module is the conversion from what VASP
prints to what an experiment measures.

The <S_z> normalisation, settled by experiment
-----------------------------------------------
VASP normalises the hyperfine coupling it prints by the **whole cell's**
``<S_z>``. That was an assumption until two hydrogen calculations
settled it (``scripts/nmr_sz_convention/``): one H atom in a box, then
two far apart in a doubled box, both ferromagnetically constrained.

    cell      <S_z>    A_tot (MHz)
    one_h      0.5      1456.186
    two_h      1.0       728.116

``A_tot`` halves exactly when ``<S_z>`` doubles (ratio 1.999937, and
``A * <S_z>`` agrees between the cells to 3.2e-5), on two cells whose
atoms are physically identical isolated hydrogens. So ``A_VASP`` is the
coupling **divided by the cell's total spin**, and recovering the
per-ion coupling means putting that back:

    A_ion = A_VASP * <S_z>_cell / S                       (multiply)

**Note the direction, because it is the one that hides.** Dividing by
``2<S_z>`` instead gives 1456.186 for one_h and 364.058 for two_h -- a
factor of 4 between two calculations of the same thing. The two readings
coincide exactly in the one-atom cell (where ``2<S_z>`` = 1), which is
how such a slip survives inspection; it is the *two*-atom cell that
distinguishes them. Both forms agree that the magnitude of the factor is
``<S_z>/S`` (= ``2<S_z>`` for S = 1/2); only multiplication reproduces
the physics.

Cross-checks the same two calculations give for free: ``A_ion`` comes
out 1456.19 and 1456.23 MHz for the two cells (0.003% apart) against a
free-hydrogen hyperfine splitting of ~1420 MHz -- the right quantity to
within 2.5%, a normal PAW/GGA error for the contact density -- and
``A_1c`` is exactly 0.000 for hydrogen, which has no core shell,
confirming that this package reads VASP's five contact columns in the
right order.

Curie laws
-----------
The contact shift follows the thermal average of the electron spin, so
it is a magnetic susceptibility in disguise. Three interchangeable
forms, which **must** agree in the ideal Curie regime (asserted in
``tests/test_paramagnetic.py``):

    delta_FC = B_hf * g_e mu_B S(S+1) / (3 k_B T)         "curie"
    delta_FC = B_hf * g_e mu_B S(S+1) / (3 k_B (T - Theta))  "curie_weiss"
    delta_FC = B_hf * chi_molar / (N_A mu_0 g_e mu_B)     "susceptibility"
    delta_FC = B_hf * mu_eff^2 / (3 g_e mu_B k_B T)       "mu_eff"

with the hyperfine field obtained without any ambiguity about hbar,

    B_hf [T] = A_ion [MHz] / (gamma_N/2pi [MHz/T])

because VASP prints ``A/h`` in MHz and ``NGYROMAG`` is ``gamma/2pi`` in
MHz/T -- the two share a factor of ``h`` that cancels. Every constant
comes from ``scipy.constants`` (CODATA); none is written down here.

Use the measured susceptibility when there is one: the Curie and
Curie-Weiss forms assume a spin-only, non-interacting moment, which is
exactly the assumption a real susceptibility measurement replaces.

Nothing has a default
----------------------
``spin``, ``g_electron``, ``temperature_k``, ``magnetic_order``,
``include_core_polarisation``, ``n_magnetic_centres`` and the orbital
contribution are all **required**. That is deliberate: every one of them
changes the answer, none can be inferred from the calculation alone, and
a plausible default here produces a number that looks like a result. The
orbital shift in particular has to be stated rather than omitted --
``LCHIMAG`` cannot compute it for a magnetic system, so
``orbital_shift_ppm=0.0`` with ``orbital_shift_source="omitted"`` is an
honest declaration and its absence is not.

Out of scope, and refused rather than approximated: pseudo-contact
(dipolar) shifts, zero-field splitting, orbital contributions to the
susceptibility, and anything at all for a metal (Knight shift). See
``docs/nmr_validity.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "SZ_NORMALISATION",
    "CURIE_LAWS",
    "ContactShift",
    "hyperfine_coupling_per_ion",
    "contact_shift",
    "total_shift",
]

# What VASP's printed A_iso is normalised by, established by the
# hydrogen experiment above rather than assumed. Named so that code
# reading this module does not have to rediscover it, and so that a
# future VASP release changing it has something to contradict.
SZ_NORMALISATION = "per_cell_total_sz"

# The measurement itself, kept next to the conclusion it supports.
# tests/test_paramagnetic.py asserts the conversion against these.
HYDROGEN_SZ_EXPERIMENT = {
    "one_h": {"s_z_cell": 0.5, "a_tot_mhz": 1456.186, "a_1c_mhz": 0.0},
    "two_h": {"s_z_cell": 1.0, "a_tot_mhz": 728.116, "a_1c_mhz": 0.0},
    "spin": 0.5,
    "free_hydrogen_splitting_mhz": 1420.4,  # the 21 cm line, for scale only
    "source": "scripts/nmr_sz_convention/, run on VASP 6.6.0",
}

CURIE_LAWS = ("curie", "curie_weiss", "susceptibility", "mu_eff")

_MAGNETIC_ORDERS_THAT_RESCALE = ("FM",)


@dataclass(frozen=True)
class ContactShift:
    """A contact shift and everything that went into it.

    The intermediates are returned rather than discarded because this is
    a conversion with several places to go wrong, and a number with no
    provenance is exactly what this package tries not to hand anyone.
    """

    shift_ppm: float
    law: str
    a_ion_mhz: float  # A_VASP * <S_z>/S, the per-ion coupling
    a_vasp_mhz: float  # what VASP printed for this site
    hyperfine_field_t: float  # B_hf = A_ion / (gamma/2pi)
    curie_factor_per_tesla: float  # the 1/T-dimensioned thermal factor
    include_core_polarisation: bool
    inputs: dict = field(default_factory=dict)


def hyperfine_coupling_per_ion(
    a_vasp_mhz: float, s_z_cell: float, spin: float
) -> float:
    """``A_VASP * <S_z>_cell / S`` -- the per-ion coupling, in MHz.

    The settled conversion (module docstring). ``s_z_cell`` is the
    ``<S_z>`` the calculation actually converged to (half the cell's
    total magnetisation in Bohr magnetons), not the one that was asked
    for; ``spin`` is S of the magnetic centre being probed.
    """
    if spin <= 0:
        raise ValueError(
            f"spin must be positive, got {spin} -- a site with S = 0 has no "
            "unpaired electrons and therefore no contact shift"
        )
    if s_z_cell == 0:
        raise ValueError(
            "s_z_cell is zero: the calculation converged to a cell with no "
            "net spin (an antiferromagnetic arrangement, or a collapsed "
            "moment), so VASP's normalisation cannot be undone and there is "
            "no ferromagnetic reference state to rescale from"
        )
    return float(a_vasp_mhz) * float(s_z_cell) / float(spin)


def _curie_factor_per_tesla(
    law: str,
    *,
    spin: float,
    g_electron: float,
    temperature_k: float,
    theta_k: float | None,
    chi_molar_m3_per_mol: float | None,
    mu_eff_bohr: float | None,
) -> float:
    """The thermal factor multiplying ``B_hf``, in 1/T.

    Four spellings of the same quantity (module docstring). Every
    constant is taken from ``scipy.constants`` -- CODATA -- so the only
    numbers in this function are the ones the caller supplied.
    """
    from scipy.constants import Avogadro, Boltzmann
    from scipy.constants import physical_constants

    bohr_magneton = physical_constants["Bohr magneton"][0]  # J/T
    vacuum_permeability = physical_constants["vacuum mag. permeability"][0]

    if law not in CURIE_LAWS:
        raise ValueError(f"law must be one of {list(CURIE_LAWS)}, got {law!r}")

    if law in ("curie", "curie_weiss"):
        effective_temperature = temperature_k
        if law == "curie_weiss":
            if theta_k is None:
                raise ValueError(
                    'law="curie_weiss" needs theta_k (the Weiss constant, K). '
                    "It has no default: it is a property of the material's "
                    "own magnetic interactions, and setting it to zero is "
                    'the "curie" law, which should then be asked for by name.'
                )
            effective_temperature = temperature_k - theta_k
            if effective_temperature <= 0:
                raise ValueError(
                    f"T - Theta = {effective_temperature} K is not positive "
                    f"(T = {temperature_k}, Theta = {theta_k}): the "
                    "Curie-Weiss form diverges at the ordering temperature "
                    "and is meaningless below it. This calculation is for "
                    "the paramagnetic regime."
                )
        return (
            g_electron
            * bohr_magneton
            * spin
            * (spin + 1.0)
            / (3.0 * Boltzmann * effective_temperature)
        )

    if law == "susceptibility":
        if chi_molar_m3_per_mol is None:
            raise ValueError(
                'law="susceptibility" needs chi_molar_m3_per_mol (molar '
                "magnetic susceptibility, SI, m^3/mol). This is the form to "
                "prefer when a measurement exists: it replaces the "
                "spin-only, non-interacting assumption the Curie forms make "
                "rather than adding to it."
            )
        return chi_molar_m3_per_mol / (
            Avogadro * vacuum_permeability * g_electron * bohr_magneton
        )

    # law == "mu_eff"
    if mu_eff_bohr is None:
        raise ValueError(
            'law="mu_eff" needs mu_eff_bohr (the effective moment, in Bohr '
            "magnetons)."
        )
    mu_eff = mu_eff_bohr * bohr_magneton  # J/T
    return mu_eff**2 / (3.0 * g_electron * bohr_magneton * Boltzmann * temperature_k)


def contact_shift(
    *,
    a_tot_mhz: float,
    include_core_polarisation: bool,
    a_1c_mhz: float | None = None,
    gyromagnetic_ratio_mhz_per_t: float,
    spin: float,
    g_electron: float,
    temperature_k: float,
    s_z_cell: float,
    n_magnetic_centres: int,
    magnetic_order: str,
    law: str = "curie",
    theta_k: float | None = None,
    chi_molar_m3_per_mol: float | None = None,
    mu_eff_bohr: float | None = None,
) -> ContactShift:
    """The Fermi-contact shift for one site, in ppm.

    Every argument is keyword-only and almost none has a default -- see
    the module docstring for why.

    Parameters
    ----------
    a_tot_mhz
        VASP's ``A_tot`` for this site (``NMRSiteResult.a_tot_mhz``),
        i.e. the **valence** contact coupling: VASP excludes the core
        term from it.
    include_core_polarisation
        **Required, with no default.** Whether to add ``a_1c_mhz``.
        VASP's own hyperfine tutorial states "It is important to include
        core contributions, as these can account for a significant
        portion of the Fermi contact term", so ``True`` is usually the
        physically complete choice -- but the *comparison* has to be
        made against a reference that uses the same convention, which is
        a decision about which literature value you are checking
        against, not about physics. It is therefore asked for
        explicitly, once, here rather than defaulted in a parser.
    a_1c_mhz
        The core-polarisation term (``NMRSiteResult.a_1c_mhz``).
        Required when ``include_core_polarisation`` is ``True``.
    gyromagnetic_ratio_mhz_per_t
        ``gamma/2pi`` of the observed nucleus, in MHz/T -- the same
        NGYROMAG value the calculation used
        (``NMRSiteResult.gyromagnetic_ratio_mhz_per_t``). Signed: a
        negative-gamma nucleus gives a contact shift of the opposite
        sign, which is real and must not be absorbed.
    spin
        S of the magnetic centre (e.g. 2 for high-spin Fe(II), as in
        NFPP; 5/2 for high-spin Fe(III)), not of the observed nucleus.
    g_electron
        The electron g-factor. Required rather than defaulted to the
        free-electron value: for a real ion it is not exactly 2, and the
        spin-only assumption should be stated by whoever is making it.
    temperature_k
        The temperature the shift is wanted at.
    s_z_cell
        ``<S_z>`` the calculation converged to -- half the cell's total
        magnetisation in Bohr magnetons. From the OUTCAR, not from
        NUPDOWN: what converged is what the coupling was normalised by.
    n_magnetic_centres
        How many aligned magnetic centres the cell contains. Not used in
        the arithmetic -- it is **cross-checked** against
        ``s_z_cell / spin``, which for a ferromagnetically ordered cell
        must equal it. A mismatch means the cell did not converge to the
        state being assumed, and is raised rather than rescaled.
    magnetic_order
        From the calculation's manifest
        (``NMRResult.metadata["magnetic_order"]``). Only ``"FM"``
        rescales: the standard route takes A_iso from a ferromagnetically
        ordered cell, and in an antiferromagnetic one ``<S_z>`` does not
        mean the same thing, so the same arithmetic silently produces a
        different number.
    law, theta_k, chi_molar_m3_per_mol, mu_eff_bohr
        Which Curie form, and its extra input. See ``CURIE_LAWS``.

    Returns
    -------
    ContactShift
    """
    if magnetic_order not in _MAGNETIC_ORDERS_THAT_RESCALE:
        raise ValueError(
            f"magnetic_order={magnetic_order!r}: only "
            f"{list(_MAGNETIC_ORDERS_THAT_RESCALE)} can be rescaled into the "
            "paramagnetic regime here. The conversion undoes a normalisation "
            "by the cell's total <S_z>, which assumes every centre is "
            "aligned; in an antiferromagnetic (or ferrimagnetic, or canted) "
            "cell <S_z> is not the sum of the site moments and the same "
            "arithmetic gives a different, wrong answer without failing. "
            "Re-run the hyperfine calculation ferromagnetically ordered."
        )
    if temperature_k <= 0:
        raise ValueError(f"temperature_k must be positive, got {temperature_k}")
    if gyromagnetic_ratio_mhz_per_t == 0:
        raise ValueError(
            "gyromagnetic_ratio_mhz_per_t is zero -- an NMR-silent nucleus "
            "has no shift. Check NGYROMAG was set for this species (see "
            "nmr._require_ngyromag)."
        )

    if include_core_polarisation:
        if a_1c_mhz is None:
            raise ValueError(
                "include_core_polarisation=True needs a_1c_mhz (VASP's A_1c "
                "column, NMRSiteResult.a_1c_mhz). It is not optional: VASP "
                "excludes the core term from A_tot, so it cannot be "
                "recovered from A_tot alone."
            )
        a_vasp = float(a_tot_mhz) + float(a_1c_mhz)
    else:
        a_vasp = float(a_tot_mhz)

    # The consistency check n_magnetic_centres exists for.
    implied_centres = s_z_cell / spin if spin else float("nan")
    if abs(implied_centres - n_magnetic_centres) > 1e-6:
        raise ValueError(
            f"<S_z>/S = {implied_centres:.6g} but n_magnetic_centres = "
            f"{n_magnetic_centres}: for a ferromagnetically ordered cell "
            "these must agree, so the calculation did not converge to the "
            "state this conversion assumes. Either the moment collapsed on "
            "some centres, or the order is not what was recorded, or S is "
            "not the spin state those ions are in. Refusing rather than "
            "rescaling by a factor that is known to be wrong."
        )

    a_ion = hyperfine_coupling_per_ion(a_vasp, s_z_cell, spin)

    # B_hf in tesla. A/h in MHz over gamma/2pi in MHz/T: the factor of h
    # the two share cancels, which is why this needs no hbar and no
    # 2pi -- the single most common place for a factor to appear.
    hyperfine_field_t = a_ion / gyromagnetic_ratio_mhz_per_t

    factor = _curie_factor_per_tesla(
        law,
        spin=spin,
        g_electron=g_electron,
        temperature_k=temperature_k,
        theta_k=theta_k,
        chi_molar_m3_per_mol=chi_molar_m3_per_mol,
        mu_eff_bohr=mu_eff_bohr,
    )

    return ContactShift(
        shift_ppm=hyperfine_field_t * factor * 1e6,
        law=law,
        a_ion_mhz=a_ion,
        a_vasp_mhz=a_vasp,
        hyperfine_field_t=hyperfine_field_t,
        curie_factor_per_tesla=factor,
        include_core_polarisation=include_core_polarisation,
        inputs={
            "spin": spin,
            "g_electron": g_electron,
            "temperature_k": temperature_k,
            "s_z_cell": s_z_cell,
            "n_magnetic_centres": n_magnetic_centres,
            "magnetic_order": magnetic_order,
            "gyromagnetic_ratio_mhz_per_t": gyromagnetic_ratio_mhz_per_t,
            "theta_k": theta_k,
            "chi_molar_m3_per_mol": chi_molar_m3_per_mol,
            "mu_eff_bohr": mu_eff_bohr,
            "sz_normalisation": SZ_NORMALISATION,
        },
    )


def total_shift(
    contact: ContactShift,
    *,
    orbital_shift_ppm: float,
    orbital_shift_source: str,
) -> dict:
    """``delta_total = delta_orb + delta_FC``, with the orbital term's
    provenance carried alongside it.

    Both arguments are required, including when the orbital term is
    zero. ``LCHIMAG`` cannot compute an orbital shielding for a magnetic
    system (``docs/nmr_validity.md``), so for a paramagnet the honest
    value is usually ``orbital_shift_ppm=0.0`` with
    ``orbital_shift_source="omitted"`` -- a stated omission, which is a
    different thing from an unstated one. A source of ``"omitted"`` is
    recorded in the result so that a total shift can never later be
    mistaken for a complete one.
    """
    if not orbital_shift_source:
        raise ValueError(
            "orbital_shift_source must say where the orbital term came "
            'from -- e.g. "omitted" (not computed; the usual honest answer '
            'for a paramagnet), "LCHIMAG on an analogous diamagnetic '
            'compound", or a literature reference. It is required even when '
            "the shift is 0.0, because 0.0 with no explanation is "
            "indistinguishable from a forgotten term."
        )
    return {
        "shift_ppm": float(orbital_shift_ppm) + contact.shift_ppm,
        "contact_ppm": contact.shift_ppm,
        "orbital_ppm": float(orbital_shift_ppm),
        "orbital_shift_source": orbital_shift_source,
        "law": contact.law,
        "complete": orbital_shift_source != "omitted",
    }
