"""Generation of VASP input sets for each spectroscopy, starting from a
relaxed (defect) supercell — typically the CONTCAR of a doped defect
relaxation, or a ``doped`` ``DefectEntry``.

Philosophy: mirror doped's approach — sensible, documented defaults that the
user can override with ``user_incar_settings``. All settings below target
VASP >= 6.6.1 and PBE(+U) semiconductors; hybrid caveats are flagged inline.

Everything here produces plain pymatgen ``Incar`` objects (plus displaced
structures where relevant) so it stays HPC-agnostic; job submission is up to
the user (or a later atomate2/jobflow layer).
"""

from __future__ import annotations

from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar

__all__ = [
    "phonon_incar",
    "born_charges_incar",
    "raman_dielectric_incar",
    "nmr_shielding_incar",
    "nmr_efg_incar",
    "xas_sch_incar",
]

# Tight electronic convergence common to all finite-difference/response calcs.
_BASE = {
    "PREC": "Accurate",
    "EDIFF": 1e-8,
    "LREAL": False,
    "ADDGRID": True,
    "ISMEAR": 0,
    "SIGMA": 0.01,
    "LWAVE": False,
    "LCHARG": False,
    "NELM": 200,
    "LASPH": True,  # consistent with doped defaults
}


def _merge(base: dict, extra: dict, user: dict | None) -> Incar:
    d = {**base, **extra}
    if user:
        d.update(user)
    return Incar(d)


def phonon_incar(user_incar_settings: dict | None = None) -> Incar:
    """Static-force calculation for Phonopy finite displacements.

    Use with displaced supercells from ``phonopy -d``. Symmetry is kept ON
    (Phonopy handles the reduction); forces need tight EDIFF.
    """
    extra = {"IBRION": -1, "NSW": 0}
    return _merge(_BASE, extra, user_incar_settings)


def born_charges_incar(user_incar_settings: dict | None = None) -> Incar:
    """Born effective charges + high-frequency dielectric tensor via DFPT
    (LEPSILON), needed for IR intensities and LO-TO splitting (BORN file).

    Caveats:
    - LEPSILON is *not* compatible with hybrid functionals: use
      LCALCEPS=.TRUE. (finite electric field) instead.
    - For *charged* defect supercells DFPT with a jellium background is
      delicate — a pragmatic first approach is to compute Born charges on the
      pristine cell and/or neutral defect, and document the approximation.
    """
    extra = {"IBRION": -1, "NSW": 0, "LEPSILON": True, "LPEAD": True}
    return _merge(_BASE, extra, user_incar_settings)


def raman_dielectric_incar(user_incar_settings: dict | None = None) -> Incar:
    """Dielectric-tensor calculation at a mode-displaced geometry, for the
    finite-difference Raman workflow (d(eps)/dQ along each eigendisplacement).

    Displaced POSCARs should be generated with the Phonopy-Spectroscopy
    ``raman_disp`` machinery (see ``doped_spectroscopy.raman``).
    """
    # Same physics as born_charges_incar; kept separate so defaults can
    # diverge later (e.g. LCALCEPS for hybrids only here).
    return born_charges_incar(user_incar_settings)


def nmr_shielding_incar(user_incar_settings: dict | None = None) -> Incar:
    """Chemical shielding tensors via linear response (LCHIMAG).

    Caveats: insulators only, no hybrids, needs well-converged k-mesh; use
    GIPAW-suitable PAW potentials. Convert isotropic shielding to shifts with
    a reference compound calculated at identical settings.
    """
    extra = {
        "IBRION": -1,
        "NSW": 0,
        "LCHIMAG": True,
        "DQ": 0.001,
        "ICHIBARE": 1,
        "LNMR_SYM_RED": True,
    }
    return _merge(_BASE, extra, user_incar_settings)


def nmr_efg_incar(
    quad_efg: list[float] | None = None,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Electric-field-gradient tensors (quadrupolar NMR) via LEFG.

    ``quad_efg``: nuclear quadrupole moments (in mb) per species, in POSCAR
    order — e.g. for CdTe with a quadrupolar dopant, look up values from the
    IAEA table and pass them here.
    """
    extra: dict = {"IBRION": -1, "NSW": 0, "LEFG": True}
    if quad_efg is not None:
        extra["QUAD_EFG"] = quad_efg
    return _merge(_BASE, extra, user_incar_settings)


def xas_sch_incar(
    core_species: str,
    structure: Structure,
    site_index: int,
    edge: str = "K",
    cl_z: float = 1.0,
    user_incar_settings: dict | None = None,
) -> Incar:
    """Supercell core-hole (SCH) XAS calculation for one absorbing site.

    Parameters
    ----------
    core_species
        Element symbol of the absorbing atom (e.g. ``"Te"``).
    structure
        The supercell. The absorbing atom must be an *isolated species* in
        the POSCAR for VASP to apply the core hole to it alone — see
        ``doped_spectroscopy.xas.make_absorber_structure``.
    site_index
        Index (0-based) of the absorbing site in ``structure``; used only for
        bookkeeping/validation here.
    edge
        Absorption edge: "K" -> (n=1, l=0); "L1" -> (2, 0); "L23" -> (2, 1).
    cl_z
        Core-hole charge (1.0 = full core hole; 0.5 = transition state).

    Notes
    -----
    - The POTCAR must list the absorber species separately (same element,
      its own potential block).
    - Charged-cell bookkeeping: the excited electron is kept in the
      conduction band by default; check NELECT handling and the VASP wiki
      XAS tutorial for the tags of your exact 6.6.x build before running.
    - Spectra from different supercells must be aligned (core-level /
      average electrostatic potential) before comparison — see
      ``Spectrum.shifted``.
    """
    edges = {"K": (1, 0), "L1": (2, 0), "L23": (2, 1)}
    if edge not in edges:
        raise ValueError(f"Unknown edge {edge!r}; choose from {list(edges)}")
    n, ell = edges[edge]

    if structure[site_index].specie.symbol != core_species:
        raise ValueError(
            f"Site {site_index} is {structure[site_index].specie.symbol}, "
            f"not {core_species}"
        )

    extra = {
        "IBRION": -1,
        "NSW": 0,
        "ICORELEVEL": 2,
        "CLNT": core_species,  # species the core hole is applied to
        "CLN": n,
        "CLL": ell,
        "CLZ": cl_z,
        # Spectrum output tags (check names against your 6.6.x wiki page):
        "CH_LSPEC": True,
        "CH_SIGMA": 0.5,
    }
    return _merge(_BASE, extra, user_incar_settings)
