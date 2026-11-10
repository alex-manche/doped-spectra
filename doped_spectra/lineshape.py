"""Phonon-resolved luminescence and absorption lineshapes of a defect: the
multi-dimensional model in which every phonon mode of the cell takes its
share of the geometry change.

This is the method of Lumabi's lineshape module (Bouquiaux et al., JOSS 11,
9145 (2026)), written from the papers: Alkauskas et al., New J. Phys. 16,
073026 (2014) (projections, forces route, localisation), and Jin et al.,
Phys. Rev. Materials 5, 084603 (2021) (generating function at finite
temperature). AbiPy (GPL-2.0) is a test-time reference only
(``tests/test_lineshape.py``, ``docs/licence.md``).

1. Mode displacements
---------------------
With e_nu the orthonormal eigenvectors of the mass-weighted dynamical
matrix at Gamma, and dR = R_e - R_g (excited minus ground geometry)::

    from displacements:  dQ_nu = sum_a sqrt(m_a) e_nu,a . dR_a
    from forces:         dQ_nu = -/+ (1 / omega_nu^2) sum_a (F_a / sqrt(m_a)) . e_nu,a

``dQ_nu`` is the projection of dR in both routes, which fixes the sign of
the second. In the harmonic approximation the ground-state force at the
excited geometry (point A_e) is ``F = -K_g dR``, so the sign is minus with
ground-state phonons; the excited-state force at the ground geometry
(point A_g*) is ``F = +K_e dR``, so it is plus with excited-state phonons.

Which force goes with which spectrum:

- **emission** ends in the ground state: ground-state phonons, and the
  ground-state force at A_e;
- **absorption** ends in the excited state: excited-state phonons, and
  the excited-state force at A_g*. With ground-state phonons instead it is
  the equal-mode approximation, which is recorded.

Displacements may be used only when the phonon cell is the Delta-SCF cell.
In a larger (embedded) phonon cell the displacement field of the small
cell is not that of the isolated defect, while the forces are short-ranged:
they are placed on the atoms the small cell maps to and are zero elsewhere
(Alkauskas et al. 2014; the JOSS paper states the same restriction).
``map_onto_phonon_cell`` does the mapping and refuses a failed or
ambiguous one.

The masses are the phonon calculation's own, the ones its eigenvectors are
orthonormal with. They can differ from pymatgen's in the fourth digit, so
``sum dQ_nu^2`` equals the 1D model's ``dQ^2`` to that accuracy only.

2. Huang-Rhys factors
---------------------
::

    S_nu = omega_nu dQ_nu^2 / 2 hbar        S = sum_nu S_nu
    S(hbar omega) = sum_nu S_nu delta(hbar omega - hbar omega_nu)

The three rigid translations are found by their overlap with a uniform
shift, excluded and counted. Any other mode below ``SOFT_MODE_CM1`` is
refused: the forces route divides by omega^2, so S_nu grows as omega^-3
and a mode at numerical zero would decide the result. 5 cm^-1 is the
tolerance this package already uses for "a rigid translation, numerically"
(``hessian.ACOUSTIC_TOLERANCE_CM1``); a real mode below it, or an imaginary
one, means the geometry is not a minimum of the phonon calculation.
``allow_soft_modes=True`` drops them and records how many.

Localisation: ``IPR_nu = 1 / sum_a |e_nu,a|^4`` is the number of atoms a
mode moves, and ``beta_nu = N / IPR_nu`` is 1 for a bulk-like mode and
large for a local one (Alkauskas et al. 2014).

3. The spectrum
---------------
With tau = t / hbar, energies in eV, and n_nu the Bose occupation at T::

    s(tau) = sum_nu S_nu [ (n_nu + 1) exp(-i w_nu tau) + n_nu exp(+i w_nu tau) ] exp(-sigma^2 tau^2 / 2)
    G(tau) = exp[ s(tau) - s(0) ]
    A(eps) = (1 / 2 pi) int dtau G(tau) exp(-gamma |tau|) exp(+i eps tau)

``eps`` is the energy given to the lattice, ``E_ZPL - E`` in emission and
``E - E_ZPL`` in absorption. A term ``exp(-i w tau)`` puts weight at
``eps = +w``: creating a phonon lowers the emitted photon's energy. At
T = 0 this is Alkauskas et al.'s ``G = exp[S(t) - S(0)]``; the n_nu terms
are Jin et al.'s ``C(t) + C(-t) - 2 C(0)``. ``A`` integrates to 1 at any T,
the zero-phonon line carries ``exp[-sum S_nu (2 n_nu + 1)]``, and the mean
of eps is ``sum S_nu hbar omega_nu`` at any T.

``gamma`` (eV) is the half width of the Lorentzian every line gets,
``zpl_width_eV = 2 gamma`` its full width. ``sigma`` is a Gaussian width
of the spectral function S(hbar omega) (``broadening_fwhm_eV``), which
smooths the phonon sideband and leaves the zero-phonon line alone.
``inhomogeneous_fwhm_eV`` is a Gaussian on the whole band, zero-phonon
line included (a factor ``exp(-sigma'^2 tau^2 / 2)`` on G). All three are
the caller's; nothing is chosen silently, and all are recorded.

Luminescence is ``L(E) ~ E^3 A(E_ZPL - E)``, absorption
``~ E A(E - E_ZPL)``, each normalised to unit area.

The time grid follows from what must be resolved: the energy step is a
fraction of the zero-phonon line's width, the narrowest feature, and the
energy window spans the band plus margins. The transform is repeated with
half the step and twice the window until the spectrum stops changing; the
grid and the last change are recorded, and a spectrum that does not settle
is refused. On that grid each mode's weight is shared between the two
energy points around it, so that s(tau) is one more FFT instead of a sum
over modes at every time; the refinement covers this too.

4. Not done
-----------
Different modes in the two states (Duschinsky rotation), Herzberg-Teller
terms, anharmonicity, Jahn-Teller dynamics. The harmonic identity
``sum S_nu hbar omega_nu = E_FC`` is reported against the four-point
value so that the size of what is left out can be seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure
from scipy import constants as _const
from scipy import fft

from .core import Spectrum
from .hessian import ACOUSTIC_TOLERANCE_CM1
from .phonons import gamma_eigendisplacements, participation_ratio, phonopy_to_pmg
from .photoluminescence import _KB_EV_PER_K, _RAW_OMEGA_TO_EV, huang_rhys_factor

__all__ = [
    "SOFT_MODE_CM1",
    "CM1_TO_EV",
    "PhononModes",
    "map_onto_phonon_cell",
    "mode_displacements",
    "huang_rhys_factors",
    "generating_function_lineshape",
    "multiphonon_spectrum",
    "spectral_function",
]

#: Below this a mode other than a rigid translation is refused (module
#: docstring, part 2).
SOFT_MODE_CM1 = ACOUSTIC_TOLERANCE_CM1

#: hbar omega in eV of a wavenumber in cm^-1 (h c, CODATA via scipy).
CM1_TO_EV = _const.h * _const.c * 100.0 / _const.e

_ORTHONORMAL_ATOL = 1e-6
_SAME_CELL_ATOL_ANG = 1e-3
_FORCE_POINTS = {"Ae": -1.0, "Ag_star": +1.0}


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhononModes:
    """Gamma-point modes of a cell: ``frequencies_cm1`` (nmodes,),
    orthonormal ``eigenvectors`` (nmodes, natoms, 3) of the mass-weighted
    dynamical matrix, the ``masses`` (amu) they belong to, and the
    ``structure`` they were computed at. ``source`` says where they came
    from, for the metadata."""

    frequencies_cm1: np.ndarray
    eigenvectors: np.ndarray
    masses: np.ndarray
    structure: Structure
    source: str = "given as arrays"

    def __post_init__(self):
        frequencies = np.asarray(self.frequencies_cm1, dtype=float)
        eigenvectors = np.asarray(self.eigenvectors, dtype=float)
        masses = np.asarray(self.masses, dtype=float)
        n = len(self.structure)
        if eigenvectors.shape != (len(frequencies), n, 3) or masses.shape != (n,):
            raise ValueError(
                f"{len(frequencies)} frequencies, eigenvectors of shape {eigenvectors.shape} and "
                f"{len(masses)} masses do not describe modes of a {n}-atom cell."
            )
        flat = eigenvectors.reshape(len(frequencies), -1)
        overlap = flat @ flat.T
        error = float(np.abs(overlap - np.eye(len(frequencies))).max())
        if error > _ORTHONORMAL_ATOL:
            raise ValueError(
                f"The eigenvectors are not orthonormal (largest deviation {error:.2e}). Mass-weighted "
                "eigendisplacements, e / sqrt(m), are not eigenvectors: use "
                "PhononModes.from_eigendisplacements, with the masses of the phonon calculation."
            )
        object.__setattr__(self, "frequencies_cm1", frequencies)
        object.__setattr__(self, "eigenvectors", eigenvectors)
        object.__setattr__(self, "masses", masses)

    @classmethod
    def from_eigendisplacements(cls, frequencies_cm1, eigendisplacements, structure: Structure,
                                masses=None, source: str = "eigendisplacements") -> "PhononModes":
        """From this package's own modes (``ir.gamma_modes``,
        ``phonons.gamma_eigendisplacements``): eigendisplacements
        ``e / sqrt(m)``. ``masses`` default to pymatgen's; the constructor
        refuses if the result is not orthonormal, which is what a wrong
        mass table looks like."""
        if masses is None:
            masses = [float(site.specie.atomic_mass) for site in structure]
        masses = np.asarray(masses, dtype=float)
        eigenvectors = np.asarray(eigendisplacements, dtype=float) * np.sqrt(masses)[None, :, None]
        return cls(frequencies_cm1, eigenvectors, masses, structure, source)

    @classmethod
    def from_phonopy(cls, phonon, source: str = "phonopy object") -> "PhononModes":
        """Gamma modes of a ``Phonopy`` object's supercell, which must be
        its primitive cell too: a defect cell computed as one unit."""
        if len(phonon.primitive) != len(phonon.supercell):
            raise ValueError(
                f"The Phonopy object's primitive cell has {len(phonon.primitive)} atoms and its supercell "
                f"{len(phonon.supercell)}. The lineshape needs the Gamma modes of the whole defect cell: "
                "build the object with the defect cell as unit cell and an identity supercell matrix."
            )
        frequencies, eigendisplacements = gamma_eigendisplacements(phonon)
        return cls.from_eigendisplacements(
            frequencies, eigendisplacements, phonopy_to_pmg(phonon.supercell),
            masses=phonon.supercell.masses, source=source,
        )

    @property
    def energies_eV(self) -> np.ndarray:
        return self.frequencies_cm1 * CM1_TO_EV

    def translation_weights(self) -> np.ndarray:
        """How much of each mode is a rigid translation of the cell, 0 to 1."""
        unit = np.sqrt(self.masses / self.masses.sum())
        return np.sum(np.einsum("vax,a->vx", self.eigenvectors, unit) ** 2, axis=1)

    def localisation_ratios(self) -> np.ndarray:
        """beta_nu = N / IPR_nu for every mode."""
        return np.array([1.0 / participation_ratio(vector) for vector in self.eigenvectors])


# ---------------------------------------------------------------------------
# Mapping a Delta-SCF cell onto a phonon cell
# ---------------------------------------------------------------------------


def _same_cell(a: Structure, b: Structure) -> bool:
    return len(a) == len(b) and np.allclose(a.lattice.matrix, b.lattice.matrix, atol=_SAME_CELL_ATOL_ANG, rtol=0)


def map_onto_phonon_cell(
    dscf_structure: Structure,
    phonon_structure: Structure,
    defect_frac_coords_dscf=None,
    defect_frac_coords_phonon=None,
    tolerance: float = 0.3,
) -> dict:
    """For each atom of the Delta-SCF cell, the atom of the phonon cell at
    the same place relative to the defect.

    With the same cell and no defect coordinates the atoms are matched in
    place. Otherwise give the defect's fractional coordinates in both
    cells; each atom's nearest-image vector from the defect is looked up
    around the defect of the phonon cell.

    Refused: an atom with no partner of its species within ``tolerance``
    (Angstrom), and two atoms claiming the same partner. Returns
    ``indices`` (phonon-cell index per Delta-SCF atom), ``residuals``
    (Angstrom), ``max_residual`` and ``same_cell``.

    An atom on the boundary of the Delta-SCF cell has two equally near
    images of the defect, and takes one. Its force is a force between
    periodic images in any case; this is the approximation of using a
    small cell's forces, not something the mapping can repair.
    """
    same_cell = _same_cell(dscf_structure, phonon_structure)
    if (defect_frac_coords_dscf is None) != (defect_frac_coords_phonon is None):
        raise ValueError("Give the defect's coordinates in both cells, or in neither.")
    if defect_frac_coords_dscf is None:
        if not same_cell:
            raise ValueError(
                "The phonon cell is not the Delta-SCF cell, so the defect's fractional coordinates in "
                "each are needed to place one in the other."
            )
        defect_frac_coords_dscf = defect_frac_coords_phonon = np.zeros(3)
    small, large = dscf_structure.lattice, phonon_structure.lattice
    centre_small = np.asarray(defect_frac_coords_dscf, dtype=float)
    centre_large = np.asarray(defect_frac_coords_phonon, dtype=float)

    indices = np.empty(len(dscf_structure), dtype=int)
    residuals = np.empty(len(dscf_structure))
    for i, site in enumerate(dscf_structure):
        _, image = small.get_distance_and_image(centre_small, site.frac_coords)
        offset = small.get_cartesian_coords(site.frac_coords + image - centre_small)
        target = centre_large + large.get_fractional_coords(offset)
        best, best_distance = -1, np.inf
        for j, candidate in enumerate(phonon_structure):
            if candidate.specie != site.specie:
                continue
            distance, _ = large.get_distance_and_image(target, candidate.frac_coords)
            if distance < best_distance:
                best, best_distance = j, distance
        if best_distance > tolerance:
            raise ValueError(
                f"Atom {i} ({site.specie}) of the Delta-SCF cell has no {site.specie} atom within "
                f"{tolerance} Angstrom of its place in the phonon cell (nearest: {best_distance:.3f}). The two "
                "cells are not the same defect at the same geometry, or the defect coordinates are wrong."
            )
        indices[i], residuals[i] = best, best_distance
    if len(set(indices.tolist())) != len(indices):
        repeated = sorted({int(j) for j in indices if (indices == j).sum() > 1})
        raise ValueError(
            f"Several atoms of the Delta-SCF cell map to the same atom of the phonon cell (atoms {repeated[:5]}). "
            "The mapping is ambiguous: the phonon cell is smaller than the Delta-SCF cell, or the tolerance "
            "is too loose."
        )
    return {"indices": indices, "residuals": residuals, "max_residual": float(residuals.max()),
            "same_cell": bool(same_cell), "tolerance": tolerance}


# ---------------------------------------------------------------------------
# Projections and Huang-Rhys factors
# ---------------------------------------------------------------------------


def _kept_modes(modes: PhononModes, exclude_translations: bool, allow_soft_modes: bool) -> tuple[np.ndarray, dict]:
    n_modes = len(modes.frequencies_cm1)
    keep = np.ones(n_modes, dtype=bool)
    record: dict = {"modes": n_modes, "translations_excluded": 0, "soft_modes_dropped": 0,
                    "soft_mode_threshold_cm1": SOFT_MODE_CM1}
    if exclude_translations:
        if n_modes != 3 * len(modes.structure):
            raise ValueError(
                f"{n_modes} modes for {len(modes.structure)} atoms: this is not a whole cell's spectrum, so it "
                "has no rigid translations to exclude (a clamped partial Hessian has none). Pass "
                "exclude_translations=False."
            )
        weights = modes.translation_weights()
        translations = np.argsort(weights)[-3:]
        if weights[translations].min() < 0.9:
            unstable = int((modes.frequencies_cm1 < -SOFT_MODE_CM1).sum())
            raise ValueError(
                "The three rigid translations could not be told from the other modes (the third most "
                f"translation-like mode is only {weights[translations].min():.0%} a translation). "
                + (f"{unstable} modes are imaginary, down to {modes.frequencies_cm1.min():.0f} cm^-1: these force "
                   "constants are not those of a minimum. When they were embedded, look at the seam between the "
                   "two sources (the radii, a cutoff on long-range force constants, two calculations with "
                   "different settings)." if unstable else
                   "The acoustic sum rule is badly broken in these force constants.")
            )
        worst = float(np.abs(modes.frequencies_cm1[translations]).max())
        if worst > SOFT_MODE_CM1:
            raise ValueError(
                f"A rigid translation sits at {worst:.1f} cm^-1, above {SOFT_MODE_CM1} cm^-1: the acoustic sum "
                "rule is not restored in these force constants."
            )
        keep[translations] = False
        record["translations_excluded"] = 3
        record["largest_translation_frequency_cm1"] = worst
    soft = keep & (modes.frequencies_cm1 < SOFT_MODE_CM1)
    if soft.any():
        listed = ", ".join(f"{f:.1f}" for f in np.sort(modes.frequencies_cm1[soft])[:6])
        if not allow_soft_modes:
            raise ValueError(
                f"{int(soft.sum())} mode(s) below {SOFT_MODE_CM1} cm^-1 that are not rigid translations "
                f"({listed} cm^-1; negative means imaginary). The geometry is not a minimum of the phonon "
                "calculation, and a Huang-Rhys factor grows as omega^-3 there. Fix the phonons, or pass "
                "allow_soft_modes=True to leave these modes out; that is recorded."
            )
        keep &= ~soft
        record["soft_modes_dropped"] = int(soft.sum())
        record["soft_mode_frequencies_cm1"] = np.sort(modes.frequencies_cm1[soft]).tolist()
    return keep, record


def mode_displacements(
    modes: PhononModes,
    *,
    delta_R: np.ndarray | None = None,
    forces: np.ndarray | None = None,
    forces_at: str | None = None,
    mapping: dict | None = None,
) -> np.ndarray:
    """``dQ_nu`` (amu^1/2 Angstrom) of every mode, from displacements or
    from forces (module docstring, part 1). Modes at or below zero
    frequency get ``nan`` in the forces route.

    ``delta_R`` is ``R_e - R_g`` (Angstrom) for the atoms of the Delta-SCF
    cell; ``forces`` (eV/Angstrom) likewise, with ``forces_at`` saying
    which point they are from: ``"Ae"`` (ground-state forces at the
    excited geometry, for ground-state phonons) or ``"Ag_star"``
    (excited-state forces at the ground geometry, for excited-state
    phonons). ``mapping`` is ``map_onto_phonon_cell``'s result; without it
    the arrays must already be in the phonon cell's order.
    """
    if (delta_R is None) == (forces is None):
        raise ValueError("Give delta_R or forces, one of them.")
    n = len(modes.structure)
    field = np.asarray(delta_R if delta_R is not None else forces, dtype=float)
    if mapping is not None:
        if delta_R is not None and not mapping["same_cell"]:
            raise ValueError(
                "Displacements can be used only when the phonon cell is the Delta-SCF cell: in a larger cell "
                "the displacement field of the small cell is not that of the isolated defect. Use the forces "
                "(forces=..., forces_at=...), which are short-ranged."
            )
        if field.shape != (len(mapping["indices"]), 3):
            raise ValueError(f"The array has shape {field.shape}; the mapping covers {len(mapping['indices'])} atoms.")
        placed = np.zeros((n, 3))
        placed[mapping["indices"]] = field
        field = placed
    elif field.shape != (n, 3):
        raise ValueError(
            f"The array has shape {field.shape} and the phonon cell {n} atoms. Pass the mapping "
            "(map_onto_phonon_cell) when the two cells differ."
        )
    root_mass = np.sqrt(modes.masses)[None, :, None]
    if delta_R is not None:
        return np.einsum("vax,ax->v", modes.eigenvectors * root_mass, field)
    if forces_at not in _FORCE_POINTS:
        raise ValueError(
            "forces_at must be 'Ae' (ground-state forces at the excited geometry) or 'Ag_star' (excited-state "
            f"forces at the ground geometry), got {forces_at!r}. The sign of dQ depends on it."
        )
    projection = np.einsum("vax,ax->v", modes.eigenvectors / root_mass, field)
    omega = modes.energies_eV / _RAW_OMEGA_TO_EV  # sqrt(eV / amu) / Angstrom
    out = np.full(len(omega), np.nan)
    positive = omega > 0
    out[positive] = _FORCE_POINTS[forces_at] * projection[positive] / omega[positive] ** 2
    return out


def huang_rhys_factors(
    modes: PhononModes,
    *,
    delta_R: np.ndarray | None = None,
    forces: np.ndarray | None = None,
    forces_at: str | None = None,
    mapping: dict | None = None,
    exclude_translations: bool = True,
    allow_soft_modes: bool = False,
    e_fc_eV: float | None = None,
) -> dict:
    """Partial Huang-Rhys factors of the kept modes, and the diagnostics.

    Both ``delta_R`` and ``forces`` may be given when the phonon cell is
    the Delta-SCF cell: the factors then come from the displacements, and
    ``routes`` compares the two (``S_total`` of each, and the largest
    difference in dQ_nu). ``e_fc_eV`` is the Franck-Condon shift of the
    final state from the four points; ``harmonic_identity`` reports
    ``sum S_nu hbar omega_nu`` against it.

    Returns ``energies_eV``, ``S`` and ``delta_Q`` per kept mode,
    ``localisation_ratio`` (beta), ``S_total``, ``route``, ``mode_record``
    (what was excluded), and the diagnostics above.
    """
    if delta_R is None and forces is None:
        raise ValueError("Give delta_R, forces, or both.")
    keep, record = _kept_modes(modes, exclude_translations, allow_soft_modes)
    energies = modes.energies_eV[keep]

    def factors(dq):
        return np.array([huang_rhys_factor(q, e) for q, e in zip(dq, energies)])

    by_route = {}
    if delta_R is not None:
        by_route["displacements"] = mode_displacements(modes, delta_R=delta_R, mapping=mapping)[keep]
    if forces is not None:
        by_route["forces"] = mode_displacements(modes, forces=forces, forces_at=forces_at, mapping=mapping)[keep]
    route = "displacements" if delta_R is not None else "forces"
    delta_q = by_route[route]
    s = factors(delta_q)
    result = {
        "energies_eV": energies,
        "S": s,
        "delta_Q": delta_q,
        "localisation_ratio": modes.localisation_ratios()[keep],
        "S_total": float(s.sum()),
        "delta_Q_total": float(np.sqrt(np.sum(delta_q**2))),
        "route": route,
        "forces_at": forces_at if forces is not None else None,
        "mode_record": record,
        "mapping_max_residual_ang": None if mapping is None else mapping["max_residual"],
        "same_cell": True if mapping is None else mapping["same_cell"],
        "phonon_source": modes.source,
    }
    if len(by_route) == 2:
        other = factors(by_route["forces"])
        result["routes"] = {
            "S_total_displacements": float(s.sum()),
            "S_total_forces": float(other.sum()),
            "max_abs_delta_Q_difference": float(np.abs(by_route["forces"] - by_route["displacements"]).max()),
        }
    relaxation = float(np.sum(s * energies))
    result["harmonic_identity"] = {"sum_S_hbar_omega_eV": relaxation}
    if e_fc_eV is not None:
        result["harmonic_identity"].update({"E_FC_eV": float(e_fc_eV), "difference_eV": relaxation - float(e_fc_eV)})
    return result


# ---------------------------------------------------------------------------
# The generating function
# ---------------------------------------------------------------------------


def _transform(energies, s, temperature, gamma, sigma, sigma_all, step, window_lo, n_points):
    """A(eps) on a grid of ``n_points`` starting at ``window_lo`` with
    spacing ``step``, by one FFT of G(tau)."""
    dtau = 2 * np.pi / (n_points * step)
    tau = (np.arange(n_points) - n_points // 2) * dtau
    occupation = np.zeros_like(energies)
    if temperature > 0:
        occupation = 1.0 / np.expm1(energies / (_KB_EV_PER_K * temperature))
    # s(tau) by FFT too. Each mode's weight is split between the two points of the energy grid
    # around it, which keeps its S and its S * energy; the grid is finer than any width by
    # construction, and the refinement in generating_function_lineshape covers what is left.
    position = energies / step
    lower = np.floor(position).astype(int)
    upper_share = position - lower
    if lower.max() + 1 >= n_points:
        raise ValueError("The energy window is narrower than the highest phonon energy.")
    sign = 1.0 - 2.0 * (np.arange(n_points) % 2)  # exp(i pi k): tau_0 = -N/2 dtau
    exponent = np.zeros(n_points, dtype=complex)
    for weight, transform in ((s * (occupation + 1), fft.fft), (s * occupation, lambda a: fft.ifft(a) * n_points)):
        binned = np.zeros(n_points)
        np.add.at(binned, lower, weight * (1 - upper_share))
        np.add.at(binned, lower + 1, weight * upper_share)
        exponent += transform(binned * sign)
    exponent *= np.exp(-0.5 * (sigma * tau) ** 2)
    generating = np.exp(exponent - np.sum(s * (2 * occupation + 1)))
    generating *= np.exp(-gamma * np.abs(tau) - 0.5 * (sigma_all * tau) ** 2)
    eps = window_lo + step * np.arange(n_points)
    # A(eps_k) = (dtau / 2 pi) sum_j G(tau_j) exp(i eps_k tau_j), with tau_j = (j - N/2) dtau and
    # step * dtau = 2 pi / N: an inverse FFT of G(tau) exp(i eps_0 tau), tau = 0 moved to index 0.
    spectrum = fft.ifft(fft.ifftshift(generating * np.exp(1j * window_lo * tau))) * n_points * dtau / (2 * np.pi)
    return eps, spectrum.real, dtau


def generating_function_lineshape(
    energies_eV: np.ndarray,
    huang_rhys: np.ndarray,
    *,
    zpl_width_eV: float,
    broadening_fwhm_eV: float = 0.0,
    inhomogeneous_fwhm_eV: float = 0.0,
    temperature: float = 0.0,
    resolution: float = 8.0,
    tolerance: float = 1e-3,
    max_refinements: int = 4,
) -> dict:
    """``A(eps)``, the distribution of the energy given to the lattice
    (module docstring, part 3).

    ``zpl_width_eV`` is the full width of the Lorentzian of every line.
    ``broadening_fwhm_eV`` is the Gaussian FWHM applied to S(hbar omega);
    0 keeps the sideband as sharp as the zero-phonon line.
    ``inhomogeneous_fwhm_eV`` is a Gaussian FWHM on the whole band. One of
    ``zpl_width_eV`` and ``inhomogeneous_fwhm_eV`` must be positive:
    without a decay the transform does not converge.

    Returns ``eps_eV``, ``A`` (per eV), ``grid`` (time step and count,
    energy step and window, the change at the last refinement) and
    ``integral`` (of A over the window; below 1 by the Lorentzian tails
    outside it).
    """
    energies = np.asarray(energies_eV, dtype=float)
    s = np.asarray(huang_rhys, dtype=float)
    if energies.shape != s.shape or energies.ndim != 1 or len(energies) == 0:
        raise ValueError("energies_eV and huang_rhys must be two 1D arrays of the same, non-zero length.")
    if (energies <= 0).any() or (s < 0).any() or not np.isfinite(s).all():
        raise ValueError("Mode energies must be positive and Huang-Rhys factors finite and non-negative.")
    if min(zpl_width_eV, broadening_fwhm_eV, inhomogeneous_fwhm_eV, temperature) < 0:
        raise ValueError("The widths and the temperature must not be negative.")
    if not (zpl_width_eV > 0 or inhomogeneous_fwhm_eV > 0):
        raise ValueError(
            "zpl_width_eV or inhomogeneous_fwhm_eV must be positive: the zero-phonon line needs a width, "
            "and it is the decay that makes the time integral converge."
        )

    to_sigma = 1.0 / (2 * np.sqrt(2 * np.log(2)))
    gamma = 0.5 * zpl_width_eV
    sigma = broadening_fwhm_eV * to_sigma
    sigma_all = inhomogeneous_fwhm_eV * to_sigma
    occupation = np.zeros_like(energies)
    if temperature > 0:
        occupation = 1.0 / np.expm1(energies / (_KB_EV_PER_K * temperature))
    mean = float(np.sum(s * energies))
    spread = float(np.sqrt(np.sum(s * (2 * occupation + 1) * (energies**2 + sigma**2))))
    margin = 10 * spread + 10 * energies.max() + 60 * gamma + 10 * (sigma + sigma_all)
    window_lo, window_hi = mean - margin, mean + margin
    narrowest = float(np.hypot(gamma, sigma_all))  # the zero-phonon line; the sideband is never narrower
    step = narrowest / resolution

    def run(step, lo, hi):
        n_points = fft.next_fast_len(int(np.ceil((hi - lo) / step)))
        n_points += n_points % 2  # tau = 0 must be a grid point
        return _transform(energies, s, temperature, gamma, sigma, sigma_all, step, lo, n_points)

    step *= 2  # the loop's first refinement brings it back to narrowest / resolution
    eps, spectrum, dtau = run(step, window_lo, window_hi)
    refinements = 0
    while True:
        # Half the step, and a window half as wide again: both ways a grid can be too coarse.
        quarter = (window_hi - window_lo) / 4
        step, window_lo, window_hi = step / 2, window_lo - quarter, window_hi + quarter
        finer = run(step, window_lo, window_hi)
        reference = np.interp(eps, finer[0], finer[1])
        change = float(np.abs(reference - spectrum).max() / np.abs(reference).max())
        eps, spectrum, dtau = finer
        refinements += 1
        if change < tolerance:
            break
        if refinements >= max_refinements:
            raise ValueError(
                f"The lineshape did not settle: after {refinements} refinements of the time grid it still "
                f"changes by {change:.1e} (tolerance {tolerance:g}). Widths far smaller than the phonon "
                "energies need a longer time grid: raise max_refinements, or the widths."
            )
    return {
        "eps_eV": eps,
        "A": spectrum,
        "integral": float(np.sum(spectrum) * step),
        "grid": {
            "n_points": len(eps), "time_step_per_eV": float(dtau), "energy_step_eV": float(step),
            "energy_window_eV": [float(eps[0]), float(eps[-1])], "refinements": refinements,
            "last_relative_change": change, "tolerance": tolerance,
        },
        "zpl_weight": float(np.exp(-np.sum(s * (2 * occupation + 1)))),
        "mean_eps_eV": mean,
    }


def multiphonon_spectrum(
    e_zpl_eV: float,
    factors: dict,
    *,
    zpl_width_eV: float,
    broadening_fwhm_eV: float = 0.0,
    inhomogeneous_fwhm_eV: float = 0.0,
    temperature: float = 0.0,
    process: str = "emission",
    equal_mode_approximation: bool = False,
    metadata: dict | None = None,
    **grid_options,
) -> Spectrum:
    """The luminescence (``process="emission"``, ``~ E^3 A``) or
    absorption (``"absorption"``, ``~ E A``) band, normalised to unit
    area, from ``huang_rhys_factors``'s result.

    A ``Spectrum`` on photon energy in eV: ``kind="pl"`` for emission,
    ``"optical"`` for absorption; continuous, not to be broadened again.
    Only photon energies above zero are kept. Its metadata holds every
    input, the grid, the diagnostics of ``factors``, and the bare
    lineshape ``A`` on the same grid (``lineshape_A_per_eV``).

    ``equal_mode_approximation=True`` records that the phonons are those
    of the other state than the one the transition ends in (absorption
    with ground-state phonons, usually).
    """
    if process not in ("emission", "absorption"):
        raise ValueError(f"process must be 'emission' or 'absorption', got {process!r}")
    expected = {"emission": "Ae", "absorption": "Ag_star"}[process]
    if factors["route"] == "forces" and factors["forces_at"] != expected and not equal_mode_approximation:
        raise ValueError(
            f"{process.capitalize()} ends in the {'ground' if process == 'emission' else 'excited'} state, whose "
            f"force is the one at point {expected}; these factors come from the forces at {factors['forces_at']}. "
            "Use the matching forces and phonons, or pass equal_mode_approximation=True, which is recorded."
        )
    shape = generating_function_lineshape(
        factors["energies_eV"], factors["S"], zpl_width_eV=zpl_width_eV,
        broadening_fwhm_eV=broadening_fwhm_eV, inhomogeneous_fwhm_eV=inhomogeneous_fwhm_eV,
        temperature=temperature, **grid_options,
    )
    sign = -1.0 if process == "emission" else 1.0
    photon = e_zpl_eV + sign * shape["eps_eV"]
    order = np.argsort(photon)
    photon, bare = photon[order], shape["A"][order]
    positive = photon > 0
    kept = float(np.sum(bare[positive]) * shape["grid"]["energy_step_eV"])
    if kept < 0.5:
        raise ValueError(
            f"Only {kept:.0%} of the band lies at positive photon energy: the lattice takes "
            f"{shape['mean_eps_eV']:.2f} eV on average and the zero-phonon line is {e_zpl_eV:.2f} eV. With a "
            "relaxation energy above the transition energy the two surfaces cross below the excited minimum; "
            "there is no such band to draw, and the harmonic model is far outside its range."
        )
    photon, bare = photon[positive], bare[positive]
    intensity = photon ** (3 if process == "emission" else 1) * bare
    intensity = intensity / (np.sum(intensity) * shape["grid"]["energy_step_eV"])

    summary = {key: value for key, value in factors.items()
               if key not in ("energies_eV", "S", "delta_Q", "localisation_ratio")}
    md = {
        "technique": "photoluminescence",
        "model": "multi-phonon, generating function (Alkauskas 2014; Jin 2021)",
        "process": process,
        "E_ZPL_eV": float(e_zpl_eV),
        "temperature_K": float(temperature),
        "zpl_width_eV": float(zpl_width_eV),
        "broadening_fwhm_eV": float(broadening_fwhm_eV),
        "inhomogeneous_fwhm_eV": float(inhomogeneous_fwhm_eV),
        "prefactor": "E^3" if process == "emission" else "E",
        "normalisation": "unit area over the photon energies kept",
        "equal_mode_approximation": bool(equal_mode_approximation),
        "grid": shape["grid"],
        "lineshape_integral": shape["integral"],
        "fraction_at_positive_photon_energy": kept,
        "zpl_weight": shape["zpl_weight"],
        "lineshape_A_per_eV": bare,
        "approximations": [
            "harmonic, with the same modes in both electronic states",
            "Franck-Condon: no Herzberg-Teller terms, no Duschinsky rotation",
        ],
        **summary,
        **(metadata or {}),
    }
    return Spectrum(positions=photon, intensities=intensity, kind="pl" if process == "emission" else "optical",
                    units="eV", is_stick=False, metadata=md)


def spectral_function(factors: dict, metadata: dict | None = None) -> Spectrum:
    """S(hbar omega) as sticks: one per kept mode, at its energy in meV,
    with its partial Huang-Rhys factor. ``labels`` are not used; the
    localisation ratios are in ``metadata["localisation_ratio"]``, in the
    same order, for colouring. Broaden with ``Spectrum.broadened`` (a
    Gaussian, FWHM in meV) to plot it as a curve."""
    md = {
        "technique": "photoluminescence",
        "quantity": "Huang-Rhys spectral function",
        "S_total": factors["S_total"],
        "route": factors["route"],
        "localisation_ratio": np.asarray(factors["localisation_ratio"]),
        "mode_record": factors["mode_record"],
        "phonon_source": factors["phonon_source"],
        **(metadata or {}),
    }
    return Spectrum(positions=factors["energies_eV"] * 1000.0, intensities=factors["S"], kind="huang_rhys",
                    units="meV", is_stick=True, metadata=md)
