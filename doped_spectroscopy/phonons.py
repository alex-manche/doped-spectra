"""Generic pymatgen-flavoured glue shared across techniques -- originally
just the Phonopy <-> pymatgen conversion (hence the module name), now also
home to a couple of technique-agnostic defect-geometry helpers used well
beyond the phonon-based techniques (``sites_within`` is used by
``nmr.py``/``xas.py``/``xps.py``, none of which touch Phonopy at all).

This module deliberately holds *no* per-technique workflow logic
(displacement generation, force parsing, referencing, ...) -- what's here
are the couple of things that need to stay byte-identical across every
technique that needs them:

- ``pmg_to_phonopy`` / ``phonopy_to_pmg``: structure conversion. Thin
  wrappers around ``pymatgen.io.phonopy`` rather than a hand-rolled
  ``PhonopyAtoms(...)`` construction, so site properties/oxidation states
  etc. are handled the same way pymatgen handles them everywhere else in
  this package. Phonon-technique-specific (``ir.py``/``raman.py``).
- ``THZ_TO_CM1``: frequency unit conversion. Phonon-technique-specific.
- ``frequencies_and_eigenvectors_at_q``: frequencies + eigenvectors at a
  single q-point (Gamma by default), via Phonopy's modern ``run_qpoints
  (with_eigenvectors=True)`` API, falling back to the older (now
  deprecated) ``get_frequencies_with_eigenvectors`` for a Phonopy install
  too old to have ``run_qpoints`` at all -- the version-robust way to do
  the thing ``ir.py``'s ``gamma_point_ir_spectrum`` needs (and calls this
  for, rather than doing it inline), kept here rather than duplicated
  wherever else this might be needed later (``raman.py``'s displacement
  workflow currently takes frequencies/eigendisplacements in as arguments
  rather than deriving them itself, so doesn't call this yet).
- ``localization_ratio`` / ``participation_ratio`` / ``sites_within``: mode
  -selection metrics. A low-symmetry defect supercell can have hundreds of
  Gamma-point modes; ``raman.py``'s ``mode_filter`` hook is how callers cut
  that down to a tractable number of LEPSILON calculations, and these three
  are the building blocks for the standard "frequency window + defect
  localisation" cut (see ``raman.generate_raman_displacements``'s
  docstring for a worked example). ``sites_within`` alone is also the
  "which sites count as far-from-the-defect" building block for every
  technique's internal/self-referencing mode (``nmr.nmr_shifts``,
  ``xps.core_level_shifts``, ...), independently of phonons.
- ``mode_character`` / ``rank_modes_by_character`` / ``find_shortest_pair``:
  *what kind* of motion a mode is, not just how localised it is --
  motivated by a real result on neutral v_Cd in CdTe, where the Te-Te dimer
  stretch mode sits at 153.6 cm^-1 (89% of the mode's weight on the two
  dimer atoms) while the *highest*-frequency modes in the same window
  (173.5, 167.3 cm^-1) turn out to be carried by Cd atoms 5.4 Angstrom from
  the defect -- sorting by frequency alone would pick exactly the wrong
  modes. ``mode_character`` projects the relative motion of a chosen atom
  pair onto (stretch, bend) components; ``rank_modes_by_character`` sweeps
  every mode (not just the top few by frequency) and sorts by whichever
  character component matters; ``find_shortest_pair`` locates a candidate
  dimer automatically rather than requiring its site indices by hand.
  ``raman.character_filter`` turns this into a ready-made ``mode_filter``
  for ``raman.generate_raman_displacements``/``generate_raman_calculation``.
- ``distance_table``: the shared core of every technique's "value vs.
  distance-to-defect" table (``nmr.shifts_vs_distance``,
  ``xps.shifts_vs_distance``, ...) -- geometry and table assembly only,
  factored out so each technique supplies just its own referencing logic
  (``nmr.nmr_shifts``, ``xps.core_level_shifts``) on top rather than
  reimplementing the distance/sorting/NaN-dropping bookkeeping.

pymatgen is a hard dependency of this package but Phonopy is only pulled
in by the ``phonons`` extra, so (like ``ir.py``) the Phonopy side of the
conversion is imported lazily, inside the function bodies — importing this
module must not itself require Phonopy to be installed. Everything else
here (mode-selection metrics, ``sites_within``, ``distance_table``) needs
neither Phonopy nor any other optional dependency: plain NumPy/pymatgen
array/geometry maths.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Sequence

import numpy as np
from pymatgen.core import Structure

if TYPE_CHECKING:
    from phonopy.structure.atoms import PhonopyAtoms

__all__ = [
    "pmg_to_phonopy",
    "phonopy_to_pmg",
    "THZ_TO_CM1",
    "frequencies_and_eigenvectors_at_q",
    "gamma_eigendisplacements",
    "localization_ratio",
    "participation_ratio",
    "mode_character",
    "rank_modes_by_character",
    "find_shortest_pair",
    "sites_within",
    "distance_table",
]

# 1 THz -> cm^-1, i.e. 1e10 / c with c in cm/s (CODATA-2018 speed of light).
# Matches phonopy.physical_units.get_physical_units().THzToCm; hardcoded
# (rather than resolved through Phonopy at import time) so this stays a
# plain numeric constant importable without the ``phonons`` extra -- see
# tests/test_phonons.py for a check that it hasn't drifted from Phonopy's
# own value.
THZ_TO_CM1 = 33.3564095198152


def pmg_to_phonopy(structure: Structure) -> "PhonopyAtoms":
    """Convert a pymatgen ``Structure`` to a Phonopy ``PhonopyAtoms``."""
    from pymatgen.io.phonopy import get_phonopy_structure

    return get_phonopy_structure(structure)


def phonopy_to_pmg(atoms: "PhonopyAtoms") -> Structure:
    """Convert a Phonopy ``PhonopyAtoms`` back to a pymatgen ``Structure``."""
    from pymatgen.io.phonopy import get_pmg_structure

    return get_pmg_structure(atoms)


def frequencies_and_eigenvectors_at_q(
    phonon, q: Sequence[float] = (0.0, 0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and eigenvectors at a single q-point (Gamma by
    default), via Phonopy's modern ``run_qpoints`` API, with a fallback to
    the older ``get_frequencies_with_eigenvectors`` for a Phonopy install
    too old to have ``run_qpoints`` at all.

    ``Phonopy.get_frequencies_with_eigenvectors(q)`` is deprecated as of
    the Phonopy versions checked while writing this -- its own
    deprecation warning (verified directly against the installed
    version's source, not just described): *"get_frequencies_with_
    eigenvectors() is deprecated. Use run_qpoints([q], with_eigenvectors
    =True); the returned QpointsPhonon object provides frequencies[0] and
    eigenvectors[0]."* -- so the modern path here is
    ``phonon.run_qpoints([q], with_eigenvectors=True)`` followed by
    reading ``phonon.qpoints.frequencies[0]``/``.eigenvectors[0]``, used
    whenever ``run_qpoints`` exists at all (checked via ``hasattr``, not a
    Phonopy version-string comparison -- robust to exactly which release
    introduced/will remove either method). Only falls back to the
    deprecated method for a ``Phonopy`` object old enough to lack
    ``run_qpoints`` entirely, with a warning, so silently running on the
    deprecated (and eventually removed) path doesn't go unnoticed.

    Parameters
    ----------
    phonon
        A ``phonopy.Phonopy`` object with force constants already set
        (e.g. via ``ir.parse_force_sets``/``produce_force_constants``) --
        not built or force-constant-derived here.
    q
        A single q-point, fractional reciprocal-lattice coordinates
        (default: Gamma).

    Returns
    -------
    ``(frequencies, eigenvectors)`` -- ``frequencies`` shape ``(nmodes,)``
    in THz (Phonopy's native unit; imaginary modes as negative reals --
    multiply by ``THZ_TO_CM1`` for cm^-1), ``eigenvectors`` shape
    ``(3*natoms, nmodes)``, complex, Phonopy's mass-weighted convention --
    exactly what ``run_qpoints``/``get_frequencies_with_eigenvectors``
    each already return on their own, just presented uniformly regardless
    of which one was actually called.
    """
    if hasattr(phonon, "run_qpoints"):
        phonon.run_qpoints([q], with_eigenvectors=True)
        qpoints = phonon.qpoints
        return qpoints.frequencies[0], qpoints.eigenvectors[0]

    warnings.warn(
        "Installed Phonopy has no run_qpoints() -- falling back to the "
        "deprecated Phonopy.get_frequencies_with_eigenvectors(). Upgrade "
        "Phonopy for the modern (and eventually only) API.",
        stacklevel=2,
    )
    return phonon.get_frequencies_with_eigenvectors(list(q))


# Below this maximum, a frequency array claimed to be cm^-1 is almost
# certainly actually THz (Phonopy's native unit, e.g. straight out of
# frequencies_and_eigenvectors_at_q without multiplying by THZ_TO_CM1) --
# a real, observed failure mode: raman.character_filter's freq_range check
# and generate_raman_displacements'/generate_raman_calculation's default
# "freq_cm1 > 0" filter both silently retain zero modes if fed THz values,
# since a genuine solid's highest Gamma-point (optical) phonon branch is
# essentially always well above this in cm^-1 (typically tens to hundreds)
# -- only an all-acoustic/no-optical-branch subset would legitimately sit
# below it, hence a warning (not an error): see _warn_if_looks_like_thz.
_LIKELY_THZ_MAX_CM1 = 10.0


def _warn_if_looks_like_thz(frequencies: np.ndarray, context: str) -> None:
    """Warn if ``frequencies`` (claimed to be cm^-1) looks like it's
    actually still in THz -- see ``_LIKELY_THZ_MAX_CM1``'s comment for the
    physics reasoning and the real failure mode this guards against.
    """
    freqs = np.asarray(frequencies, dtype=float)
    freqs = freqs[np.isfinite(freqs)]
    if freqs.size and freqs.max() < _LIKELY_THZ_MAX_CM1:
        warnings.warn(
            f"{context}: the largest frequency given is {freqs.max():.3g} "
            "-- suspiciously low for a solid's highest Gamma-point "
            "(optical) phonon branch if this is meant to be cm^-1 "
            "(typically tens to hundreds of cm^-1). This is consistent "
            "with accidentally passing THz values instead (Phonopy's "
            "native unit -- frequencies_and_eigenvectors_at_q does NOT "
            "convert to cm^-1; multiply by phonons.THZ_TO_CM1, or use "
            "phonons.gamma_eigendisplacements, which already returns "
            "cm^-1). Not raised as an error: a genuinely all-acoustic/"
            "very-soft frequency subset would also trigger this.",
            stacklevel=3,
        )


def gamma_eigendisplacements(phonon) -> tuple[np.ndarray, np.ndarray]:
    """Gamma-point frequencies (cm^-1) and MASS-WEIGHTED, REAL
    eigendisplacements ``(nmodes, natoms, 3)`` -- the exact unit/shape
    every downstream consumer of Gamma-point phonons in this package
    expects (``raman.character_filter``, ``raman.
    generate_raman_displacements``/``generate_raman_calculation``,
    ``mode_character``/``rank_modes_by_character`` above, ``ir.
    ir_spectrum_from_arrays``) -- so this conversion (Phonopy's raw,
    complex ``(3N, 3N)`` eigenvectors -> one real ``(natoms, 3)``
    displacement block per mode, each atom's block divided by
    ``sqrt(its mass)``; frequency THz -> cm^-1) lives in exactly one
    place, not hand-rolled by every caller -- a real, observed failure
    mode: skipping the THz->cm^-1 step silently zeroed out a
    ``mode_filter``'s frequency window (see ``_warn_if_looks_like_thz``,
    which ``rank_modes_by_character`` and ``raman.
    generate_raman_displacements`` both call on whatever frequency array
    they're actually given, precisely to catch this even when this
    function isn't the one that produced it).

    Built on ``frequencies_and_eigenvectors_at_q(phonon, (0, 0, 0))`` --
    see there for the ``run_qpoints``/``get_frequencies_with_eigenvectors``
    version fallback this inherits, and for the lower-level, any-q,
    Phonopy-native-units/shape building block if that's what's actually
    needed instead (a deliberately separate function rather than a
    ``some_flag=True`` toggle on that one, so neither caller has to guess
    which unit/shape a given call returns from the call site alone).

    Parameters
    ----------
    phonon
        A ``phonopy.Phonopy`` object with force constants already set
        (e.g. via ``ir.parse_force_sets``/``produce_force_constants``).

    Returns
    -------
    ``(freqs_cm1, eigendisplacements)`` -- ``freqs_cm1`` shape
    ``(nmodes,)`` in cm^-1 (imaginary modes as negative reals);
    ``eigendisplacements`` shape ``(nmodes, natoms, 3)``, real,
    mass-weighted.
    """
    freqs_thz, evecs = frequencies_and_eigenvectors_at_q(phonon, (0.0, 0.0, 0.0))
    freqs_cm1 = freqs_thz * THZ_TO_CM1

    masses = phonon.supercell.masses
    natoms = len(masses)
    nmodes = evecs.shape[1]
    eigendisplacements = np.empty((nmodes, natoms, 3))
    for j in range(nmodes):
        eigendisplacements[j] = (
            evecs[:, j].reshape(natoms, 3) / np.sqrt(masses)[:, None]
        ).real

    return freqs_cm1, eigendisplacements


def _per_atom_weights(eigendisplacement: np.ndarray) -> np.ndarray:
    """(natoms,) squared Cartesian norm of each atom's eigendisplacement
    vector -- the per-atom "weight" both metrics below are built from."""
    eigendisplacement = np.asarray(eigendisplacement, dtype=float)
    if eigendisplacement.ndim != 2 or eigendisplacement.shape[1] != 3:
        raise ValueError(
            f"eigendisplacement must be (natoms, 3), got shape "
            f"{eigendisplacement.shape}"
        )
    return np.sum(eigendisplacement**2, axis=-1)


def participation_ratio(eigendisplacement: np.ndarray) -> float:
    """Inverse participation ratio of a mode, a measure of how many atoms
    its eigendisplacement is spread over.

    PR = (sum_i w_i)^2 / (N * sum_i w_i^2), with w_i = |eigendisplacement_i|^2
    the per-atom squared displacement norm and N the number of atoms.

    Ranges from ``1/N`` (all the displacement on a single atom -- a
    maximally localised mode) to ``1`` (equal weight on every atom -- a
    maximally delocalised/uniform mode); see e.g. Bell & Dean's usage of
    the same quantity for vibrational modes in disordered solids.

    Does not require a ``structure`` or any notion of "defect site" --
    unlike ``localization_ratio``, it's a property of the eigendisplacement
    alone. Useful as a first, cheap filter (weed out extended, bulk-like
    modes) before a more targeted ``localization_ratio`` cut.
    """
    weights = _per_atom_weights(eigendisplacement)
    total = weights.sum()
    if total <= 0.0:
        raise ValueError("eigendisplacement has zero norm")
    n = len(weights)
    return float(total**2 / (n * np.sum(weights**2)))


def localization_ratio(
    eigendisplacement: np.ndarray, atom_indices: Sequence[int]
) -> float:
    """Fraction of a mode's total (squared) eigendisplacement norm carried
    by ``atom_indices`` -- e.g. the atoms within some radius of a defect
    (see ``sites_within``).

    ratio = sum_{i in atom_indices} w_i / sum_{all i} w_i, with
    w_i = |eigendisplacement_i|^2.

    Ranges from ``0`` (none of the mode's amplitude is on those atoms) to
    ``1`` (``atom_indices`` covers every atom the mode moves, trivially
    including the case where it's literally every atom in the structure).
    Combine with a frequency window to pick out defect-local vibrational
    modes without also having to identify them by eye.
    """
    weights = _per_atom_weights(eigendisplacement)
    total = weights.sum()
    if total <= 0.0:
        raise ValueError("eigendisplacement has zero norm")
    indices = np.asarray(list(atom_indices), dtype=int)
    if indices.size and (indices.min() < 0 or indices.max() >= len(weights)):
        raise ValueError(
            f"atom_indices out of range for {len(weights)} atoms: "
            f"{sorted(set(int(i) for i in indices if i < 0 or i >= len(weights)))}"
        )
    return float(weights[indices].sum() / total)


# Below this magnitude^2, a pair's relative eigendisplacement (u_b - u_a) is
# treated as exactly zero for stretch/bend purposes -- e.g. a rigid
# translation of the whole structure, where every atom (including the pair)
# carries the *same* eigendisplacement, so there is no internal bond
# deformation of any kind to decompose. Chosen well below the ~1e-8 scale of
# genuine floating-point noise in an eigensolver's output while still being
# comfortably above true machine epsilon.
_ZERO_RELATIVE_MOTION_SQ = 1e-16


def mode_character(
    eigendisplacement: np.ndarray, structure: Structure, atom_indices: Sequence[int]
) -> dict:
    """How a mode moves a chosen set of atoms -- not just how much
    (``localization_ratio``'s job), but *what kind* of motion.

    Motivated by a real result: on neutral v_Cd in CdTe, the Te-Te dimer's
    stretch mode is at 153.6 cm^-1 with 89% of the mode's weight on the two
    dimer atoms, while the *highest*-frequency modes in the same window
    (173.5, 167.3 cm^-1) turn out to be carried by Cd atoms 5.4 Angstrom
    from the defect -- sorting by frequency alone picks the wrong modes.
    This function is the projection step that lets you sort by *character*
    instead (see ``rank_modes_by_character``).

    Parameters
    ----------
    eigendisplacement
        (natoms, 3) real-valued (already mass-weighted or not -- this
        function only cares about relative/fractional quantities, so any
        consistent convention works) eigendisplacement of one mode, e.g.
        one entry of ``ir.gamma_point_ir_spectrum``'s eigendisplacements.
    structure
        Needed for the pair case, to get the equilibrium bond axis
        (minimum-image, periodic-image-aware -- see ``find_shortest_pair``)
        between the two atoms.
    atom_indices
        The atoms to characterise. Any length for ``weight``; exactly 2
        (a bonded/interacting pair, e.g. a dimer) for ``stretch``/``bend``.

    Returns
    -------
    dict with:

    - ``weight``: fraction of the mode's total squared eigendisplacement
      norm carried by ``atom_indices`` -- exactly ``localization_ratio``
      (reused, not reimplemented), in ``[0, 1]``.
    - ``stretch``, ``bend`` (only when ``len(atom_indices) == 2``): the
      pair's *relative* motion ``delta_u = u_b - u_a`` decomposed along
      (stretch) and perpendicular to (bend) the equilibrium bond axis
      ``a -> b``, each normalised by ``|delta_u|^2`` -- i.e. true fractions
      of the pair's relative motion, each in ``[0, 1]``, with
      ``stretch + bend == 1`` whenever the pair has any relative motion at
      all (bond-length-preserving motion is impossible for a 2-atom
      system: any deviation from pure stretch is by construction pure
      bend). Invariant to the order of ``atom_indices`` (swapping a and b
      flips the sign of both ``delta_u`` and the bond axis, which cancels
      in the squared projection). In the degenerate case of *no* relative
      motion at all (``delta_u`` ~= 0 -- e.g. a rigid translation of the
      whole structure, where the pair moves together with identical
      eigendisplacements) both are reported as exactly ``0.0`` rather than
      the ``0/0`` the formula would otherwise give -- there is no bond
      deformation of either kind to attribute, not "all bend".

      This is a genuinely normalised fraction of the pair's own relative
      motion, unlike naively dividing a projection by the *global*
      eigendisplacement norm (which mixes in every other atom's motion and
      does not bound the result to ``[0, 1]`` -- e.g. 1.325 for a mode
      where the pair's motion dominates the whole mode).
    """
    weight = localization_ratio(eigendisplacement, atom_indices)
    result: dict = {"weight": weight}

    indices = list(atom_indices)
    if len(indices) != 2:
        return result

    eigendisplacement = np.asarray(eigendisplacement, dtype=float)
    a, b = int(indices[0]), int(indices[1])
    delta_u = eigendisplacement[b] - eigendisplacement[a]
    delta_norm_sq = float(np.dot(delta_u, delta_u))

    frac_a, frac_b = structure[a].frac_coords, structure[b].frac_coords
    _, jimage = structure.lattice.get_distance_and_image(frac_a, frac_b)
    axis_vec = structure.lattice.get_cartesian_coords(jimage + frac_b - frac_a)
    axis_norm = np.linalg.norm(axis_vec)
    if axis_norm <= 0.0:
        raise ValueError(f"atoms {a} and {b} are coincident (zero bond length)")
    axis_hat = axis_vec / axis_norm

    if delta_norm_sq <= _ZERO_RELATIVE_MOTION_SQ:
        stretch, bend = 0.0, 0.0
    else:
        parallel = np.dot(delta_u, axis_hat)
        stretch = float(np.clip(parallel**2 / delta_norm_sq, 0.0, 1.0))
        bend = 1.0 - stretch

    result["stretch"] = stretch
    result["bend"] = bend
    return result


def rank_modes_by_character(
    frequencies: np.ndarray,
    eigendisplacements: np.ndarray,
    structure: Structure,
    atom_indices: Sequence[int],
    by: str = "weight",
) -> list[dict]:
    """Per-mode character table across *every* mode, sorted by ``by`` --
    the point being to sweep all of them rather than only the top few by
    frequency, since (see ``mode_character``'s docstring) the mode that
    actually carries a defect's local motion is not necessarily among the
    highest-frequency ones.

    Parameters
    ----------
    frequencies
        (nmodes,) frequencies (any consistent unit, e.g. cm^-1 from
        ``ir.gamma_point_ir_spectrum``) -- reported as-is, not used for
        selection here (see ``raman.character_filter`` for combining this
        with a frequency window).
    eigendisplacements
        (nmodes, natoms, 3), same mode ordering as ``frequencies``.
    structure, atom_indices
        Forwarded to ``mode_character`` for every mode.
    by
        Which column to sort descending by: ``"weight"`` (default),
        ``"stretch"`` or ``"bend"`` -- the latter two require
        ``atom_indices`` to be a pair (``len(atom_indices) == 2``).

    Returns
    -------
    List of dicts (one per mode, sorted by ``by`` descending):
    ``{"mode_index", "frequency_cm1", "weight", "stretch", "bend",
    "participation_ratio"}`` -- ``"stretch"``/``"bend"`` are ``None`` when
    ``atom_indices`` isn't a pair (``mode_character`` doesn't compute them
    then either). ``"frequency_cm1"`` is named for the common case but
    holds whatever unit ``frequencies`` was given in.
    """
    if by not in ("weight", "stretch", "bend"):
        raise ValueError(f"by must be 'weight', 'stretch' or 'bend', got {by!r}")

    frequencies = np.asarray(frequencies, dtype=float)
    nmodes = len(frequencies)
    if len(eigendisplacements) != nmodes:
        raise ValueError(
            f"frequencies has {nmodes} modes but eigendisplacements has "
            f"{len(eigendisplacements)}"
        )
    if by in ("stretch", "bend") and len(list(atom_indices)) != 2:
        raise ValueError(f"by={by!r} requires atom_indices to be a pair (len == 2)")

    rows = []
    for idx in range(nmodes):
        character = mode_character(eigendisplacements[idx], structure, atom_indices)
        rows.append(
            {
                "mode_index": idx,
                "frequency_cm1": float(frequencies[idx]),
                "weight": character["weight"],
                "stretch": character.get("stretch"),
                "bend": character.get("bend"),
                "participation_ratio": participation_ratio(eigendisplacements[idx]),
            }
        )
    rows.sort(key=lambda r: r[by], reverse=True)
    return rows


def find_shortest_pair(
    structure: Structure, species: str | Sequence[str] | None = None
) -> tuple[int, int, float]:
    """Closest pair of sites in ``structure`` -- periodic images included
    (minimum-image distance, ``Lattice.get_distance_and_image``) -- e.g. to
    auto-detect a defect dimer (``find_shortest_pair(structure,
    species="Te")`` for a Te-Te dimer) instead of having to identify its
    site indices by hand/by eye first.

    Parameters
    ----------
    structure
        Typically the *relaxed* (defect) supercell -- the dimer bond only
        shows up as an anomalously short distance after relaxation, not in
        an unrelaxed/ideal-lattice structure.
    species
        - ``None`` (default): any two distinct sites, regardless of
          species.
        - A single element symbol (e.g. ``"Te"``): both sites must be that
          species -- the same-species-dimer case this was written for.
        - A 2-sequence of element symbols (e.g. ``("Cd", "Cl")``): one site
          of each species, order-independent.

    Returns
    -------
    ``(i, j, distance)`` -- ``i < j``, ``distance`` in Angstrom.

    Notes
    -----
    O(N^2) over ``structure``'s sites -- fine for the supercell sizes this
    package targets (tens to low hundreds of atoms), not intended for much
    larger structures.
    """
    n = len(structure)
    if n < 2:
        raise ValueError(f"structure has fewer than 2 sites ({n})")

    required: list[str] | None = None
    if isinstance(species, str):
        required = sorted([species, species])
    elif species is not None:
        species = list(species)
        if len(species) != 2:
            raise ValueError(
                f"species must be None, a single symbol, or a 2-sequence, got {species!r}"
            )
        required = sorted(species)

    best: tuple[int, int, float] | None = None
    for i in range(n):
        sym_i = structure[i].specie.symbol
        for j in range(i + 1, n):
            sym_j = structure[j].specie.symbol
            if required is not None and sorted([sym_i, sym_j]) != required:
                continue
            d, _ = structure.lattice.get_distance_and_image(
                structure[i].frac_coords, structure[j].frac_coords
            )
            if best is None or d < best[2]:
                best = (i, j, float(d))

    if best is None:
        raise ValueError(f"No pair of sites found matching species={species!r}")
    return best


def sites_within(
    structure: Structure, center_frac_coords: Sequence[float], radius: float
) -> list[int]:
    """Indices of every site within ``radius`` (Angstrom) of
    ``center_frac_coords`` (fractional), correctly accounting for periodic
    images -- e.g. a defect near a cell edge whose neighbourhood wraps
    around to the opposite face.

    A thin wrapper around ``Structure.get_sites_in_sphere``, which already
    does the periodic-image lattice search (rather than re-implementing
    it); this just converts the fractional centre to Cartesian and
    deduplicates by site index (a small enough cell/large enough radius can
    have more than one periodic image of the same atom inside the sphere,
    which should only count once for e.g. ``localization_ratio``'s
    ``atom_indices``).

    Typical use: ``sites_within(structure, defect_site.frac_coords, 5.0)``
    to get the "defect neighbourhood" atom_indices for
    ``localization_ratio``.
    """
    center_cart = structure.lattice.get_cartesian_coords(center_frac_coords)
    neighbors = structure.get_sites_in_sphere(center_cart, radius, include_index=True)
    return sorted({int(n.index) for n in neighbors})


def distance_table(
    structure: Structure,
    center_frac_coords: Sequence[float],
    site_indices: Sequence[int],
    species: Sequence[str | None],
    values: Sequence[float],
    value_key: str = "value",
) -> list[dict]:
    """Generic per-site (distance-to-a-point, value) table -- the shared
    geometry/assembly core of every technique's "value vs.
    distance-to-defect" view (``nmr.shifts_vs_distance``,
    ``xps.shifts_vs_distance``): each technique computes its own
    referenced values (``nmr.nmr_shifts``, ``xps.core_level_shifts``, ...,
    different physics, different units, different sign conventions) and
    hands them to this function just for the distance lookup, NaN-dropping
    and sorting, so that bookkeeping exists in exactly one place rather
    than once per technique.

    Distance is the minimum-image (periodic) distance from
    ``center_frac_coords`` to each site (``Lattice.get_distance_and_image``
    ), so a defect near a cell edge is handled correctly. Rows with a
    non-finite ``value`` (NaN -- a site the technique couldn't compute a
    value for) are dropped. Returned rows are sorted by distance.

    Parameters
    ----------
    structure
        Must be indexable consistently with ``site_indices`` (i.e.
        ``structure[idx]`` is the right atom for each ``idx``).
    center_frac_coords
        Fractional coordinates of the reference point (usually a defect
        site).
    site_indices, species, values
        Parallel sequences, one entry per site: ``structure`` index,
        species label (may be ``None``), and the per-site scalar to report
        (already referenced/shifted by the caller -- this function does no
        physics, only geometry and bookkeeping).
    value_key
        Key name used for ``values`` in each returned row dict (e.g.
        ``"shift_ppm"``, ``"shift_eV"``) -- lets each technique keep its
        own, unit-bearing key name rather than a generic "value" every
        caller has to remember to rename downstream.

    Returns
    -------
    List of dicts: ``{"site_index", "species", "distance_ang", value_key}``.
    """
    if not (len(site_indices) == len(species) == len(values)):
        raise ValueError(
            f"site_indices ({len(site_indices)}), species ({len(species)}) "
            f"and values ({len(values)}) must have the same length"
        )
    center = np.asarray(center_frac_coords, dtype=float)
    rows = []
    for idx, sp, val in zip(site_indices, species, values):
        if not np.isfinite(val):
            continue
        site = structure[idx]
        distance, _ = structure.lattice.get_distance_and_image(center, site.frac_coords)
        rows.append(
            {
                "site_index": int(idx),
                "species": sp,
                "distance_ang": float(distance),
                value_key: float(val),
            }
        )
    rows.sort(key=lambda r: r["distance_ang"])
    return rows
