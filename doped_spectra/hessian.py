"""Hybrid Hessians of a defect cell: DFT force-constant rows for the atoms
near the defect, and a cheaper source, a *filler*, for the rest.

``ir.generate_ir_calculation(displace_within=R)`` moves only the atoms
within R of the defect, +/- d along x, y and z. Each of those runs gives
the forces on every atom of the cell, so it gives a whole row of the force
constants::

    Phi_(a alpha),(b beta) = -(F_(b beta)(+) - F_(b beta)(-)) / 2d

for every atom b, not only the displaced ones. What the runs cannot give
is the block between two atoms outside R. A filler supplies it:

- ``clamped``: nothing. Only the block of the displaced atoms is
  diagonalised, against a clamped crystal. This is
  ``ir.partial_hessian_modes``, unchanged, and still the default.
- ``bulk`` (``BulkFiller``): bulk force constants mapped onto the defect
  cell. This is the embedding of Razinkovas et al., Phys. Rev. B 104,
  045303 (2021), arXiv:2012.04320, Sec. V.
- ``mlip`` (``MLIPFiller``): force constants from a machine-learned
  interatomic potential, at the DFT geometry. This is the "hybrid phonons"
  scheme of Sharma et al., arXiv:2505.01403, Sec. II F and Eq. 6.

This module holds the arrays. ``ir.py`` reads the displacement runs into
a ``DisplacementRows``, and builds the modes from what is assembled here
(``ir.gamma_modes``, ``ir.gamma_point_ir_spectrum``, ``fill=``).

1. Assembly
-----------
With the bulk and mlip fillers, in this order of precedence:

- a pair farther apart than the cutoff is zero (bulk only: Razinkovas et
  al.'s r_c1, 7 A in diamond);
- a pair involving a displaced atom takes the DFT value;
- every other pair takes the filler's value.

Each DFT row gives Phi_ab and, by symmetry, Phi_ba. Between two displaced
atoms both rows give the pair, and the two are averaged; the filler's own
block is symmetrised the same way. Sharma et al.'s Eq. 6 takes the DFT
value only where the *displaced* atom is within r_c, which is not
symmetric; this is its symmetric form. Razinkovas et al. take defect-cell
values only when both atoms lie within r_c2 = 5.6 A of the defect. They
had the defect cell's full force constants; here only the rows near the
defect are computed, and every pair those rows reach is used.

2. The acoustic sum rule
------------------------
A rigid translation costs no energy, so sum_j Phi_ij = 0 for every atom i.
Mixing two sources breaks it. The self-term Phi_ii of an atom outside R
comes from the filler, while its row now holds DFT values too; a cutoff
breaks it further. As Razinkovas et al. do, the self-terms are restored
from the rest of the row, Phi_ii = -sum_(j != i) Phi_ij.

They set only the alpha = alpha components, which keeps the Hessian
symmetric. Here the whole 3x3 self-block is set to the symmetric part of
that sum, which keeps it symmetric too. The two agree when the
off-diagonal sums vanish, as they do by symmetry in a cubic bulk. The
difference matters next to a vacancy: a neighbour outside R keeps the bulk
self-term, which still holds the bond to the missing atom, off-diagonal
components included.

That leaves the antisymmetric part of each row sum, which no symmetric
self-block can take. It is zero in a crystal with an inversion centre
between every pair (diamond, Razinkovas et al.'s case), and not in one
without (zinc-blende CdTe, Pna2_1 NFPP): the real CdTe force constants
put 0.27 of the 0.49 eV/A^2 between second-neighbour Cd into an
antisymmetric part. On a translation-invariant model of v_Cd built from
them, R = 3 A (its 12 second neighbours outside) left the rigid
translations at 1.8i cm^-1 with the self-blocks alone, 0.5i at R = 5 A.
The remainder is removed by the smallest change to the pairs already
present, weighted by their size (``_remove_antisymmetric_remainder``),
which leaves zero pairs zero and the self-blocks as set. The record holds
the self-block correction, the remainder and the pair correction; a large
remainder says the defect changed a pair that reaches outside R.

3. The bulk filler
------------------
The bulk force constants come from an IR directory this package can
parse (a ``spec ir setup`` finite-displacement root, or a VASP IBRION=5-8
run), or from a ``Phonopy`` object that has them.

- **The same supercell** that doped built the defect from is the main
  case. Sites are matched with doped's own tools:
  ``get_defect_type_site_idxs_and_unrelaxed_structure`` names the defect
  (vacancy, substitution or interstitial), ``get_site_mapping_indices``
  maps every atom outside R to its bulk site, and
  ``check_atom_mapping_far_from_defect`` checks the two cells are the same
  definition.
- **A smaller bulk cell** (NFPP's 104-atom DFPT run under a 208-atom
  defect cell, say) only when the defect cell is an integer supercell of
  it, in the same orientation, and every pair that takes a bulk value is
  shorter than half that cell's smallest perpendicular width. A force
  constant of a periodic cell is summed over the periodic images of the
  pair. Below half the width there is one image in reach, so the sum is
  the pair's own value; above it, two pairs of the large cell would read
  the same, aliased number. A bulk cell larger than the defect cell is
  refused.
- **A larger target cell** than the defect cell is ``embedding.py``: the
  same site mapping and the same finishing steps
  (``finish_force_constants``), with the bulk force constants
  Fourier-interpolated into the target cell.
- **Refused**, rather than filled with a wrong number: a vacancy whose
  missing atom lies outside R, a substituent or interstitial outside R,
  a complex doped cannot name as one point defect, and any atom outside R
  more than ``BULK_MATCH_TOLERANCE_ANG`` from its bulk site. A cell with
  the bulk's composition (the pristine cell, or a polaron) has no defect
  site to check, and only the last test applies.
- **Is R large enough?** The DFT row of each displaced atom is compared
  with the bulk row of its bulk site (``dft_rows_against_bulk``). Near the
  defect they differ; at the edge of R they should agree, to a few per
  cent if the region outside R is bulk-like and the two calculations used
  the same settings.

4. What the frequencies are
---------------------------
With the bulk or mlip filler they are the modes of the whole cell, 3N of
them with three rigid translations, and no atom is held fixed. The far
field is described by the filler instead: bulk force constants, which
ignore the defect's strain field outside R, or the potential, with its own
error. ``HYBRID_HESSIAN_NOTES`` says which, wherever the frequencies go.
Grow R until the lines of interest stop moving, as for the clamped route.

5. The non-analytic correction (``nac=True``)
---------------------------------------------
Decided, and refused except in one case. Phonopy's correction subtracts the
dipole-dipole tail from the supercell force constants before adding the
macroscopic-field term back, so it needs force constants that carry that
tail. With the clamped filler there are none for the fixed atoms. The mlip
filler's come from a potential with no long-range electrostatics (the
universal models are local), and a cutoff removes the tail outright. Only
the bulk filler with no pair zeroed has a tail everywhere, the bulk's or
the DFT's, as the finite-displacement route does, and only there is it
allowed. At a bare Gamma point it does not change the spectrum on any
route (see ``ir.gamma_point_ir_spectrum``), so nothing is lost by the
refusal; LO-TO splittings belong to the finite-displacement or DFPT
routes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pymatgen.core import Lattice, Structure

if TYPE_CHECKING:
    from phonopy import Phonopy

__all__ = [
    "FILLERS",
    "HYBRID_HESSIAN_NOTES",
    "ACOUSTIC_TOLERANCE_CM1",
    "BULK_MATCH_TOLERANCE_ANG",
    "DefectRegion",
    "DisplacementRows",
    "BulkSiteMap",
    "map_onto_bulk",
    "ClampedFiller",
    "BulkFiller",
    "MLIPFiller",
    "resolve_filler",
    "assemble_hybrid_force_constants",
    "finish_force_constants",
    "perpendicular_widths",
    "supercell_matrix",
    "nac_refusal",
]

#: The fillers, by name. ``clamped`` is ``ir.partial_hessian_modes``.
FILLERS = ("clamped", "bulk", "mlip")

#: How far a rigid translation may sit from zero, in cm^-1, once the sum
#: rule is restored, before the parse warns. ``gamma_point_ir_spectrum``
#: drops modes below 5 cm^-1 by default, so an acoustic mode above that
#: would show up in the spectrum as a line.
ACOUSTIC_TOLERANCE_CM1 = 5.0

#: How far an atom outside R may sit from the bulk site it is mapped to,
#: in Angstrom. This is doped's own ``displacement_tol`` default in
#: ``check_atom_mapping_far_from_defect``. An atom the defect moved further
#: than that is not bulk-like, and belongs inside R.
BULK_MATCH_TOLERANCE_ANG = 0.5

#: What the frequencies of a hybrid Hessian are, said wherever they go.
#: The clamped filler keeps ``ir.PARTIAL_HESSIAN_NOTE``.
HYBRID_HESSIAN_NOTES = {
    "bulk": (
        "frequencies of a hybrid Hessian: DFT force constants for every pair "
        "involving an atom within the radius, bulk force constants mapped onto "
        "the defect cell for the pairs between the atoms outside it (zero beyond "
        "the cutoff, if one is set), and the acoustic sum rule restored. These "
        "are modes of the whole cell, with the crystal outside the radius "
        "described as bulk instead of held fixed"
    ),
    "mlip": (
        "frequencies of a hybrid Hessian: DFT force constants for every pair "
        "involving an atom within the radius, force constants from the machine-"
        "learned potential named under 'mlip', at the DFT geometry, for the pairs "
        "between the atoms outside it, and the acoustic sum rule restored. These "
        "are modes of the whole cell, with the crystal outside the radius "
        "described by that potential instead of held fixed"
    ),
}

# Lattices are compared as _check_born_donor in ir.py compares them,
# component by component: a rotated cell must not pass, because force
# constants are Cartesian tensors.
_LATTICE_RTOL = 5e-3
_LATTICE_ATOL_ANG = 1e-2


@dataclass(frozen=True)
class DefectRegion:
    """A defect cell, the atoms displaced within ``radius`` (Angstrom) of
    ``defect_frac_coords``, and so the atoms outside it."""

    structure: Structure
    displaced: tuple[int, ...]
    radius: float
    defect_frac_coords: tuple[float, float, float]

    def outside(self) -> list[int]:
        """The atoms outside R: the ones a filler has to describe."""
        displaced = set(self.displaced)
        return [i for i in range(len(self.structure)) if i not in displaced]


@dataclass(frozen=True)
class DisplacementRows(DefectRegion):
    """The force-constant rows a ``displace_within`` calculation gives.

    ``rows[k, b, alpha, beta]`` is Phi_(a alpha),(b beta) for the k-th
    displaced atom ``a = displaced[k]`` and every atom b of the cell, in
    eV/A^2: Phonopy's ``force_constants[a, b]`` layout.
    """

    rows: np.ndarray
    distance: float
    n_calcs: int
    poscar_sha256: str | None = None
    charge: int | None = None
    level: dict | None = None  # the runs' functional and U (backends.mlip.run_level)
    #: ``_model_checks.runs_charge_info`` over every displacement run: the
    #: charge's status (neutral, charged, unknown, unreadable) and source.
    charge_info: dict | None = None


class ClampedFiller:
    """The partial Hessian: no filler, the atoms outside R held fixed.
    ``ir.partial_hessian_modes`` does the work; this only names it."""

    name: ClassVar[str] = "clamped"

    def __repr__(self) -> str:
        return "ClampedFiller()"


def resolve_filler(fill) -> Any:
    """A filler object from ``fill``: ``None`` or ``"clamped"`` for the
    partial Hessian, or a filler object as it is. ``"bulk"`` and ``"mlip"``
    as bare strings are refused, because each needs its source."""
    if fill is None or (isinstance(fill, str) and fill.strip().lower() == "clamped"):
        return ClampedFiller()
    if isinstance(fill, str):
        name = fill.strip().lower()
        if name == "bulk":
            raise ValueError(
                "fill='bulk' needs the bulk force constants: pass "
                "BulkFiller(bulk_fc=<bulk IR directory>) (CLI: --fill bulk --bulk-fc DIR)"
            )
        if name == "mlip":
            raise ValueError(
                "fill='mlip' needs the potential: pass MLIPFiller(calculator=<ASE calculator>)"
            )
        raise ValueError(f"fill must be one of {list(FILLERS)} or a filler object, got {fill!r}")
    if getattr(fill, "name", None) not in FILLERS:
        raise ValueError(f"{fill!r} is not a filler: it has no name in {list(FILLERS)}")
    return fill


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble_hybrid_force_constants(
    rows: DisplacementRows, filler_fc: np.ndarray, cutoff: float | None = None
) -> tuple[np.ndarray, dict]:
    """The hybrid force constants of the whole cell, ``(natoms, natoms, 3,
    3)`` in eV/A^2, and a record of what was done to them.

    ``filler_fc`` holds the filler's force constants; only its block
    between the atoms outside R is used. The DFT rows replace every pair
    involving a displaced atom, the result is symmetrised, pairs beyond
    ``cutoff`` (Angstrom) are zeroed, and the acoustic sum rule is restored
    (module docstring, parts 1 and 2).
    """
    structure = rows.structure
    n = len(structure)
    displaced = list(rows.displaced)
    fc = np.array(filler_fc, dtype=float, copy=True)
    if fc.shape != (n, n, 3, 3):
        raise ValueError(f"filler force constants have shape {fc.shape}, expected {(n, n, 3, 3)}")
    dft = np.asarray(rows.rows, dtype=float)
    if dft.shape != (len(displaced), n, 3, 3):
        raise ValueError(f"DFT rows have shape {dft.shape}, expected {(len(displaced), n, 3, 3)}")

    fc[displaced] = dft
    fc[:, displaced] = dft.transpose(1, 0, 3, 2)
    return finish_force_constants(fc, structure, cutoff, displaced)


def finish_force_constants(
    fc: np.ndarray, structure: Structure, cutoff: float | None, inside: list[int]
) -> tuple[np.ndarray, dict]:
    """What every mix of two force-constant sources needs once the values
    are in place: symmetrise, zero the pairs beyond ``cutoff`` (Angstrom),
    and restore the acoustic sum rule (module docstring, part 2). ``inside``
    lists the atoms of the defect region, for the record only.

    The same-cell hybrid Hessian above and the embedding into a larger
    cell (``embedding.py``) both end here."""
    fc = 0.5 * (fc + fc.transpose(1, 0, 3, 2))

    zeroed = 0
    if cutoff is not None:
        if cutoff <= 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        far = np.asarray(structure.distance_matrix) > cutoff
        np.fill_diagonal(far, False)
        fc[far] = 0.0
        zeroed = int(far.sum() // 2)

    asr = _restore_acoustic_sum_rule(fc, list(inside))
    return fc, {"cutoff_ang": cutoff, "pairs_zeroed": zeroed, "acoustic_sum_rule": asr}


def _stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"max": 0.0, "rms": 0.0}
    return {"max": float(values.max()), "rms": float(np.sqrt(np.mean(values**2)))}


def _restore_acoustic_sum_rule(fc: np.ndarray, displaced: list[int]) -> dict:
    """Restore sum_j Phi_ij = 0 in place, keeping the matrix symmetric
    (module docstring, part 2): each self-block takes the symmetric part,
    and the antisymmetric remainder goes to the pairs. Returns the
    record."""
    n = fc.shape[0]
    index = np.arange(n)
    before = fc[index, index].copy()
    rest = fc.sum(axis=1) - before
    after = -0.5 * (rest + rest.transpose(0, 2, 1))
    fc[index, index] = after

    correction = np.linalg.norm(after - before, axis=(1, 2))
    remainder = _remove_antisymmetric_remainder(fc)
    residual = np.linalg.norm(fc.sum(axis=1), axis=(1, 2))
    scale = float(np.median(np.linalg.norm(before, axis=(1, 2))))
    inside = np.isin(index, displaced)
    return {
        "method": (
            "each 3x3 self-block set to minus the symmetric part of the sum of the "
            "rest of its row (Razinkovas et al. 2021, Sec. V, set the diagonal "
            "components only); the antisymmetric remainder, which no symmetric "
            "self-block can take, removed by the smallest change to the pairs "
            "present, weighted by their size"
        ),
        "correction_ev_per_ang2": {
            "displaced": _stats(correction[inside]),
            "outside": _stats(correction[~inside]),
        },
        "largest_correction_over_median_self_term": (
            float(correction.max() / scale) if scale > 0 else None
        ),
        **remainder,
        "residual_ev_per_ang2_max": float(residual.max()),
    }


def _axial(antisymmetric: np.ndarray) -> np.ndarray:
    """The three independent components (yz, zx, xy) of antisymmetric 3x3
    blocks, last two axes."""
    return np.stack(
        [antisymmetric[..., 1, 2], antisymmetric[..., 2, 0], antisymmetric[..., 0, 1]], axis=-1
    )


def _remove_antisymmetric_remainder(fc: np.ndarray) -> dict:
    """Once the self-blocks hold the symmetric part, each row sums to an
    antisymmetric 3x3 remainder, and a symmetric Hessian cannot take it on
    the diagonal. It comes from pair blocks that are not themselves
    symmetric, which a crystal without an inversion centre has: in the
    real zinc-blende CdTe force constants, 0.27 of the 0.49 eV/A^2 between
    second-neighbour Cd. A vacancy whose second shell lies outside R leaves
    up to that much on each of them.

    The fix adds antisymmetric blocks A_ij = -A_ji to the pairs already
    present, as small as possible with each weighted by |Phi_ij|, so that
    every row sums to zero. Their three independent components are the
    gradient flow of a potential on the graph of pairs: A_ij = w_ij
    (lambda_i - lambda_j), with L lambda = -remainder for the weighted
    graph Laplacian L. The remainders sum to zero over the cell (the
    matrix is symmetric), so a connected graph removes them exactly.
    Pairs that are zero, past a cutoff say, stay zero; the symmetric part
    of every row sum, set by the self-blocks, is untouched."""
    remainder = _axial(fc.sum(axis=1))
    largest = float(np.linalg.norm(remainder, axis=1).max()) if len(remainder) else 0.0
    record = {"antisymmetric_remainder_ev_per_ang2_max": largest}
    if largest < 1e-12:
        return {**record, "pair_correction_ev_per_ang2": {"max": 0.0, "rms": 0.0}}

    weights = np.linalg.norm(fc, axis=(2, 3))
    np.fill_diagonal(weights, 0.0)
    weights = 0.5 * (weights + weights.T)
    laplacian = np.diag(weights.sum(axis=1)) - weights
    potential = np.linalg.lstsq(laplacian, -remainder, rcond=None)[0]
    flow = weights[:, :, None] * (potential[:, None, :] - potential[None, :, :])
    pair = np.zeros_like(fc)
    for component, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        pair[..., a, b] = flow[..., component]
        pair[..., b, a] = -flow[..., component]
    fc += pair
    sizes = np.linalg.norm(pair, axis=(2, 3))
    present = sizes[weights > 0]
    return {**record, "pair_correction_ev_per_ang2": _stats(present)}


# ---------------------------------------------------------------------------
# The bulk filler
# ---------------------------------------------------------------------------


def perpendicular_widths(lattice: Lattice) -> np.ndarray:
    """The three distances between opposite faces of the cell, in
    Angstrom. Half the smallest is the longest separation a periodic
    cell's force constants can resolve without aliasing (part 3)."""
    matrix = np.asarray(lattice.matrix, dtype=float)
    volume = abs(float(np.linalg.det(matrix)))
    return np.array([
        volume / np.linalg.norm(np.cross(matrix[(i + 1) % 3], matrix[(i + 2) % 3]))
        for i in range(3)
    ])


_FORCE_CONSTANT_REASON = (
    "Force constants are Cartesian tensors mapped site by site, so the bulk calculation must be the cell "
    "doped built the defect from, or a cell that tiles it without rotation."
)


def supercell_matrix(defect_lattice: Lattice, bulk_lattice: Lattice, reason: str = _FORCE_CONSTANT_REASON) -> np.ndarray:
    """The integer matrix M with defect lattice = M @ bulk lattice (rows
    are lattice vectors), or a refusal: a defect cell that is not an
    integer supercell of the bulk cell in the same orientation cannot take
    its force constants (or, with ``reason``, whatever else needs M)."""
    defect = np.asarray(defect_lattice.matrix, dtype=float)
    bulk = np.asarray(bulk_lattice.matrix, dtype=float)
    matrix = defect @ np.linalg.inv(bulk)
    rounded = np.rint(matrix)
    if not np.allclose(rounded @ bulk, defect, rtol=_LATTICE_RTOL, atol=_LATTICE_ATOL_ANG):
        raise ValueError(
            "The defect cell is not an integer supercell of the bulk cell in the same "
            f"orientation: defect lattice = M @ bulk lattice gives M = "
            f"{np.round(matrix, 3).tolist()}. {reason} A bulk cell "
            "larger than the defect cell is not supported either."
        )
    determinant = float(np.linalg.det(rounded))
    if determinant < 0.5:
        raise ValueError(
            f"defect lattice = M @ bulk lattice with M = {rounded.astype(int).tolist()}, "
            f"determinant {determinant:g}: the bulk cell is mirrored relative to the "
            "defect cell. Use the bulk cell doped built the defect from."
        )
    return rounded.astype(int)


def _bulk_phonon(source) -> tuple["Phonopy", dict]:
    """The bulk Phonopy object with force constants, and where it came
    from: an IR directory this package can parse, or a Phonopy object."""
    if hasattr(source, "force_constants") and hasattr(source, "supercell"):
        if source.force_constants is None:
            raise ValueError("the bulk Phonopy object has no force constants: produce them first")
        return source, {"bulk_fc": "Phonopy object", "bulk_mode_source": "given"}

    from .ir import _mode_phonon, is_partial_hessian_directory

    path = Path(source)
    if not path.is_dir():
        raise FileNotFoundError(
            f"bulk_fc={path} is not a directory. It must be a bulk IR calculation: a "
            "'spec ir setup' finite-displacement root or a finished VASP IBRION=5-8 run."
        )
    if is_partial_hessian_directory(path):
        raise ValueError(
            f"bulk_fc={path} is a displace_within calculation, which has force constants "
            "only for its displaced atoms. The bulk force constants must be complete: a "
            "finite-displacement root or a VASP IBRION=5-8 run."
        )
    phonon, provenance = _mode_phonon(path, write_force_sets=False)
    return phonon, {"bulk_fc": str(path.resolve()), "bulk_mode_source": provenance["mode_source"]}


def _bulk_in_defect_cell(
    bulk: Structure, matrix: np.ndarray, defect_lattice: Lattice
) -> tuple[Structure, np.ndarray]:
    """The bulk tiled by ``matrix`` and written on the defect cell's
    lattice, and for each of its sites the bulk-cell atom it copies."""
    tiled = bulk.copy()
    tiled.make_supercell(matrix)
    frac = np.asarray(bulk.lattice.get_fractional_coords(tiled.cart_coords))
    delta = frac[:, None, :] - np.asarray(bulk.frac_coords)[None, :, :]
    delta -= np.rint(delta)
    distances = np.linalg.norm(delta @ np.asarray(bulk.lattice.matrix), axis=2)
    origin = distances.argmin(axis=1)
    if distances[np.arange(len(tiled)), origin].max() > 1e-3:
        raise RuntimeError("tiling the bulk cell lost track of its sites")  # cannot happen
    return Structure(defect_lattice, tiled.species, tiled.frac_coords), origin


def _distance_from(structure: Structure, centre, frac_coords) -> float:
    return float(structure.lattice.get_distance_and_image(centre, frac_coords)[0])


def _identify_defect(bulk_sc: Structure, rows: DefectRegion) -> dict:
    """Name the defect with doped, and refuse a defect site outside R."""
    defect = rows.structure
    if bulk_sc.composition == defect.composition:
        return {"defect_type": None, "note": "same composition as the bulk: no defect site to check"}

    from doped.utils.parsing import get_defect_type_site_idxs_and_unrelaxed_structure

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            defect_type, bulk_index, defect_index, _ = (
                get_defect_type_site_idxs_and_unrelaxed_structure(bulk_sc, defect)
            )
    except Exception as exc:  # noqa: BLE001 -- doped raises RuntimeError, among others
        raise ValueError(
            "doped could not name this cell as one vacancy, substitution or interstitial "
            f"of the bulk ({bulk_sc.composition.formula} against "
            f"{defect.composition.formula}): {exc}. The bulk filler handles single point "
            "defects, whose site it can check lies inside R. For a complex use the "
            "clamped or mlip filler."
        ) from exc

    centre, radius = rows.defect_frac_coords, rows.radius
    record: dict = {"defect_type": defect_type}
    if defect_type == "vacancy":
        site = bulk_sc[bulk_index]
        distance = _distance_from(defect, centre, site.frac_coords)
        record.update(vacancy_site_frac_coords=[float(c) for c in site.frac_coords],
                      vacancy_distance_ang=distance)
        if distance > radius:
            raise ValueError(
                f"The vacancy's missing {site.specie} sat {distance:.2f} A from the defect "
                f"position, outside R = {radius:g} A. Its neighbours outside R would keep "
                "bulk force constants that assume it is still there. Grow R past "
                f"{distance:.2f} A, or centre it on the vacancy."
            )
    else:
        site = defect[defect_index]
        distance = _distance_from(defect, centre, site.frac_coords)
        record.update(defect_site_index=int(defect_index), defect_site_distance_ang=distance)
        if defect_index not in set(rows.displaced):
            raise ValueError(
                f"The {defect_type} ({site.specie}, atom {defect_index}) sits {distance:.2f} A "
                f"from the defect position, outside R = {radius:g} A, so it was not displaced. "
                "It has no bulk force constants to borrow: it must lie inside R, with DFT "
                f"rows. Grow R past {distance:.2f} A."
            )
    return record


def _map_to_bulk(
    defect: Structure, bulk_sc: Structure, atoms: list[int]
) -> dict[int, tuple[int, float]]:
    """``{atom: (bulk site, distance)}`` from doped's
    ``get_site_mapping_indices``; an atom with no site of its species is
    left out."""
    # Left out here, before doped sees it: for a species the bulk lacks,
    # doped asks pymatgen for distances to no sites, which pymatgen
    # 2025.10.7 (the floor) cannot compute.
    host = {element.symbol for element in bulk_sc.composition.elements}
    atoms = [i for i in atoms if defect[i].specie.symbol in host]
    if not atoms:
        return {}
    from doped.utils.parsing import get_site_mapping_indices

    subset = Structure(
        defect.lattice, [defect[i].species for i in atoms], [defect[i].frac_coords for i in atoms]
    )
    # threshold=inf: doped's own warning is replaced by the check below.
    triples = get_site_mapping_indices(subset, bulk_sc, threshold=np.inf)
    return {
        atoms[k]: (int(b), float(distance))
        for distance, k, b in triples
        if b is not None and k is not None
    }


def _map_outside_atoms(
    rows: DefectRegion, bulk_sc: Structure, tolerance: float
) -> dict[int, tuple[int, float]]:
    """Every atom outside R mapped to a bulk site of its species, within
    ``tolerance``, or a refusal naming the worst one."""
    defect = rows.structure
    outside = rows.outside()
    mapping = _map_to_bulk(defect, bulk_sc, outside)
    worst, worst_distance = None, -1.0
    for i in outside:
        distance = mapping[i][1] if i in mapping else np.inf
        if distance > worst_distance:
            worst, worst_distance = i, distance
    if worst is not None and worst_distance > tolerance:
        centre = _distance_from(defect, rows.defect_frac_coords, defect[worst].frac_coords)
        what = (
            f"has no {defect[worst].specie} site in the bulk at all"
            if not np.isfinite(worst_distance)
            else f"sits {worst_distance:.2f} A from the nearest free bulk site of its species"
        )
        raise ValueError(
            f"Atom {worst} ({defect[worst].specie}), {centre:.2f} A from the defect and outside "
            f"R = {rows.radius:g} A, {what} (tolerance {tolerance:g} A). It is an interstitial "
            "or a substituent, or an atom the defect displaced too far to be described by bulk "
            f"force constants. It must lie inside R: grow R past {centre:.2f} A."
        )
    targets = [mapping[i][0] for i in outside]
    if len(set(targets)) != len(targets):
        raise RuntimeError("two atoms outside R were mapped to one bulk site")  # cannot happen
    return mapping


def _check_far_field(bulk_sc: Structure, rows: DefectRegion) -> None:
    from doped.utils.parsing import check_atom_mapping_far_from_defect

    if not check_atom_mapping_far_from_defect(
        bulk_sc, rows.structure, np.asarray(rows.defect_frac_coords), warning=False
    ):
        raise ValueError(
            "doped's check_atom_mapping_far_from_defect finds the atoms far from the defect "
            "displaced by more than 0.5 A on average from their bulk sites. The bulk and "
            "defect cells are not the same definition (a shifted origin, another setting), "
            "or the supercell is not converged: bulk force constants cannot be mapped onto it."
        )


def _rows_against_bulk(
    rows: DisplacementRows,
    mapping: dict[int, tuple[int, float]],
    origin: np.ndarray,
    bulk_fc: np.ndarray,
    half_width: float | None,
) -> list[dict]:
    """How far each displaced atom's DFT row is from the bulk row of its
    bulk site, over the atoms both rows can be compared on (part 3)."""
    defect = rows.structure
    distances = np.asarray(defect.distance_matrix)
    mapped = sorted(mapping)
    entries = []
    for k, atom in enumerate(rows.displaced):
        if atom not in mapping:
            continue
        columns = [b for b in mapped if half_width is None or distances[atom, b] < half_width]
        dft = rows.rows[k, columns]
        bulk_rows = bulk_fc[origin[mapping[atom][0]], [origin[mapping[b][0]] for b in columns]]
        norm = float(np.linalg.norm(dft))
        entries.append({
            "atom": int(atom),
            "species": defect[atom].specie.symbol,
            "distance_ang": round(_distance_from(defect, rows.defect_frac_coords, defect[atom].frac_coords), 3),
            "relative_difference": (
                round(float(np.linalg.norm(dft - bulk_rows)) / norm, 4) if norm > 0 else None
            ),
        })
    return sorted(entries, key=lambda e: e["distance_ang"])


@dataclass(frozen=True)
class BulkSiteMap:
    """Where the atoms of a defect cell sit in a bulk cell (part 3).

    ``tiled`` is the bulk tiled by ``supercell_matrix`` onto the defect
    cell's lattice, and ``origin[k]`` the bulk-cell atom its site k
    copies. ``outside`` maps every atom outside R to ``(site of tiled,
    distance in A)``; ``displaced`` maps the displaced atoms that also sit
    within ``tolerance`` of a site of their species. ``defect`` is doped's
    name for the defect. ``half_width`` is half the bulk cell's smallest
    width when it is smaller than the defect cell, else ``None``.
    """

    bulk: Structure
    supercell_matrix: np.ndarray
    n_cells: int
    tiled: Structure
    origin: np.ndarray
    outside: dict
    displaced: dict
    defect: dict
    half_width: float | None
    tolerance: float

    def bulk_atom(self, atom: int) -> int:
        """The bulk-cell atom ``atom`` of the defect cell maps to."""
        site = self.outside.get(atom) or self.displaced.get(atom)
        if site is None:
            raise KeyError(f"atom {atom} has no bulk site within {self.tolerance:g} A")
        return int(self.origin[site[0]])

    def record(self) -> dict:
        """The part of the map a spectrum's metadata keeps."""
        from ._files import poscar_sha256

        largest = max(self.outside, key=lambda i: self.outside[i][1]) if self.outside else None
        return {
            "bulk_poscar_sha256": poscar_sha256(self.bulk),
            "same_supercell": self.n_cells == 1,
            "supercell_matrix": self.supercell_matrix.tolist(),
            "half_width_ang": self.half_width,
            "match_tolerance_ang": self.tolerance,
            "largest_match_distance_ang": (
                round(self.outside[largest][1], 4) if largest is not None else None
            ),
            "largest_match_atom": largest,
            **self.defect,
        }


def map_onto_bulk(
    region: DefectRegion, bulk: Structure, tolerance: float = BULK_MATCH_TOLERANCE_ANG
) -> BulkSiteMap:
    """Map a defect cell onto a bulk cell with doped's tools, refusing
    whatever the bulk cannot describe outside R (part 3): a cell that is
    not an integer supercell of the bulk in the same orientation, a defect
    site outside R, a complex, an atom outside R more than ``tolerance``
    from its bulk site, or a cell doped's far-field check calls another
    definition. Shared by the bulk filler and the Raman tensors of
    ``atomic_raman.py``."""
    defect = region.structure
    matrix = supercell_matrix(defect.lattice, bulk.lattice)
    n_cells = int(round(np.linalg.det(matrix)))
    tiled, origin = _bulk_in_defect_cell(bulk, matrix, defect.lattice)
    identity = _identify_defect(tiled, region)
    outside = _map_outside_atoms(region, tiled, tolerance)
    _check_far_field(tiled, region)
    displaced = {
        atom: site
        for atom, site in _map_to_bulk(defect, tiled, list(region.displaced)).items()
        if site[1] <= tolerance
    }
    half_width = 0.5 * float(perpendicular_widths(bulk.lattice).min()) if n_cells > 1 else None
    return BulkSiteMap(
        bulk=bulk, supercell_matrix=matrix, n_cells=n_cells, tiled=tiled, origin=origin,
        outside=outside, displaced=displaced, defect=identity, half_width=half_width,
        tolerance=tolerance,
    )


@dataclass
class BulkFiller:
    """Bulk force constants for the pairs outside R (module docstring,
    part 3).

    ``bulk_fc``: a bulk IR directory (a ``spec ir setup`` finite-
    displacement root or a VASP IBRION=5-8 run), or a ``Phonopy`` object
    with force constants. ``cutoff`` (Angstrom): pairs farther apart are
    zero, DFT pairs included; ``None`` zeroes nothing, which a bulk cell
    smaller than the defect cell does not allow. ``match_tolerance``: how
    far an atom outside R may sit from its bulk site.
    """

    bulk_fc: Any
    cutoff: float | None = None
    match_tolerance: float = BULK_MATCH_TOLERANCE_ANG
    name: ClassVar[str] = "bulk"

    def force_constants(self, rows: DisplacementRows) -> tuple[np.ndarray, dict, float | None]:
        """``(force constants, record, cutoff)`` for ``assemble_hybrid_
        force_constants``: the bulk block between the atoms outside R."""
        from .phonons import phonopy_to_pmg

        phonon, source = _bulk_phonon(self.bulk_fc)
        bulk = phonopy_to_pmg(phonon.supercell)
        bulk_fc = np.asarray(phonon.force_constants, dtype=float)
        nb = len(bulk)
        if bulk_fc.shape != (nb, nb, 3, 3):
            raise ValueError(
                f"The bulk force constants have shape {bulk_fc.shape}, not {(nb, nb, 3, 3)}: "
                "Phonopy's compact form. Produce the full force constants "
                "(produce_force_constants(calculate_full_force_constants=True))."
            )

        sites = map_onto_bulk(rows, bulk, self.match_tolerance)
        defect = rows.structure
        outside = rows.outside()
        if sites.half_width is not None:
            pair = np.asarray(defect.distance_matrix)[np.ix_(outside, outside)]
            reach = np.inf if self.cutoff is None else self.cutoff
            used = pair[(pair > 0) & (pair <= reach)]
            longest = float(used.max()) if used.size else 0.0
            if longest >= sites.half_width:
                raise ValueError(
                    f"The bulk force constants come from a cell {sites.n_cells} times smaller "
                    f"than the defect cell, whose smallest perpendicular width is "
                    f"{2 * sites.half_width:.2f} A. A pair {longest:.2f} A apart would take the "
                    "value that cell sums over two or more of its periodic images: an aliased "
                    f"number. Give a cutoff below {sites.half_width:.2f} A (half that width), or "
                    "bulk force constants from the cell doped built the defect from."
                )

        fc = np.zeros((len(defect), len(defect), 3, 3))
        bulk_index = [sites.bulk_atom(i) for i in outside]
        fc[np.ix_(outside, outside)] = bulk_fc[np.ix_(bulk_index, bulk_index)]

        all_mapped = {**sites.outside, **sites.displaced}
        record = {
            **source,
            **sites.record(),
            "n_atoms_from_bulk": len(outside),
            "dft_rows_against_bulk": _rows_against_bulk(
                rows, all_mapped, sites.origin, bulk_fc, sites.half_width
            ),
        }
        return fc, record, self.cutoff


# ---------------------------------------------------------------------------
# The mlip filler
# ---------------------------------------------------------------------------


@dataclass
class MLIPFiller:
    """Force constants from an interatomic potential for the pairs outside
    R, by central differences of its forces at the DFT geometry (module
    docstring, part 1; Sharma et al., Eq. 6; ``backends/mlip.py``).

    ``calculator``: any ASE calculator (``backends.mlip.load_model`` loads
    one by name or path, with its ``model`` record). ``distance``: the
    displacement, in Angstrom, as the DFT runs use. ``check``: refuse a
    model whose finite-difference force constants are not reciprocal
    (``backends.mlip.check_conservative``: necessary for an energy
    gradient, not a proof; ``False`` skips it, and says so in the record).
    The charge and validation checks are ``_model_checks``', shared with
    the whole-cell route. ``relax``: also relax the cell with the
    potential, as a diagnostic of how far the DFT geometry is from its
    minimum. ``validation``: the record ``backends.mlip.validate_model``
    returned for this model; only a passing one marks the spectrum
    ``validated``. ``allow_level_mismatch``: accept a model fitted to
    another level of theory than the DFT rows (another functional, another
    U), and record the difference; otherwise it is refused
    (``backends/mlip.py``, part 1b).
    """

    calculator: Any
    distance: float = 0.01
    model: dict | None = None
    check: bool = True
    relax: bool = False
    validation: dict | None = None
    allow_level_mismatch: bool = False
    name: ClassVar[str] = "mlip"

    def force_constants(self, rows: DisplacementRows) -> tuple[np.ndarray, dict, None]:
        """``(force constants, record, None)``: the potential's rows for
        every atom outside R. Six force calls per atom outside R, plus one
        at the undisplaced geometry for the residual forces."""
        from pymatgen.io.ase import AseAtomsAdaptor

        from .backends.mlip import (
            RESIDUAL_FORCE_WARN_EV_PER_ANG,
            check_conservative,
            compare_levels,
            level_refusal,
            relax_diagnostic,
        )

        from ._model_checks import check_charge_compatibility, model_charge_capability

        if self.distance <= 0:
            raise ValueError(f"distance must be positive, got {self.distance}")
        model = self.model or {}
        # The same charge policy as the whole-cell route (ir.nep_phonon):
        # a known mismatch raises; what cannot be checked warns and is
        # recorded as unchecked (_model_checks, part 1).
        charge_check = check_charge_compatibility(
            model_charge_capability(model, self.calculator), _rows_charge_info(rows),
            route="hybrid Hessian, mlip filler", stacklevel=4,
        )
        structure = rows.structure
        levels = compare_levels(model, rows.level, sorted({site.specie.symbol for site in structure}))
        refusal = level_refusal(levels)
        if refusal and not self.allow_level_mismatch:
            raise ValueError(refusal)
        if refusal:
            levels = {**levels, "accepted": "allow_level_mismatch=True"}
        guard = (check_conservative(self.calculator, structure) if self.check
                 else {"status": "skipped (check=False, CLI --no-conservative-check)"})
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = self.calculator
        reference = np.array(atoms.get_positions(), dtype=float)
        residual = np.array(atoms.get_forces(), dtype=float)

        n = len(structure)
        fc = np.zeros((n, n, 3, 3))
        outside = rows.outside()
        try:
            for j in outside:
                for alpha in range(3):
                    forces = []
                    for sign in (1.0, -1.0):
                        positions = reference.copy()
                        positions[j, alpha] += sign * self.distance
                        atoms.set_positions(positions)
                        forces.append(np.array(atoms.get_forces(), dtype=float))
                    fc[j, :, alpha, :] = -(forces[0] - forces[1]) / (2.0 * self.distance)
        finally:
            atoms.set_positions(reference)

        residual_norms = np.linalg.norm(residual, axis=1) if n else np.zeros(1)
        largest = float(residual_norms.max())
        # The force constants the potential gives are those of the atoms
        # outside R: it is their residual force that says whether it sits
        # near its own minimum there. Inside R the DFT rows are used.
        far = residual_norms[outside] if len(outside) else np.zeros(1)
        largest_outside = float(far.max())
        if largest_outside > RESIDUAL_FORCE_WARN_EV_PER_ANG:
            warnings.warn(
                f"The potential's forces at the DFT geometry reach {largest_outside:.3g} eV/A on the "
                f"atoms outside R (atom {int(outside[int(far.argmax())])}): there the geometry is not its "
                "minimum, and the force constants it gives are taken away from it. The relaxation "
                "diagnostic (relax=True, CLI --mlip-relax) says how far its minimum is; "
                "backends/mlip.py, part 3.",
                stacklevel=3,
            )
        block = fc[np.ix_(outside, outside)]
        asymmetry = float(np.linalg.norm(block - block.transpose(1, 0, 3, 2)) / max(np.linalg.norm(block), 1e-300))

        calculator = type(self.calculator)
        record = {
            "calculator": f"{calculator.__module__}.{calculator.__qualname__}",
            "model": model or None,
            "distance_ang": self.distance,
            "force_calls": 1 + 6 * len(outside),
            "n_atoms_from_mlip": len(outside),
            "residual_force_max_ev_per_ang": largest,
            "residual_force_max_outside_ev_per_ang": largest_outside,
            "residual_force_rms_ev_per_ang": float(np.sqrt(np.mean(residual_norms**2))),
            "conservative_check": guard,
            # Measured on the raw block, before assemble_hybrid_force_constants
            # symmetrises it: a reciprocity check on these finite differences,
            # necessary for forces that are an energy gradient, not a proof.
            "force_constant_asymmetry": asymmetry,
            "training_level": levels,
            "charge_check": charge_check,
        }
        if self.relax:
            record["relaxation_diagnostic"] = relax_diagnostic(self.calculator, structure)
        record.update(_validation_record(self.validation, model, charge=charge_check["calculation"],
                                         species=sorted({site.specie.symbol for site in structure})))
        return fc, record, None


def _rows_charge_info(rows: DisplacementRows) -> dict:
    """The charge record of the displacement runs behind ``rows``: the one
    ``ir._partial_hessian_rows`` measured over every run, or, for rows made
    by hand, their ``charge``."""
    if rows.charge_info is not None:
        return rows.charge_info
    if rows.charge is None:
        return {"status": "unknown", "charge": None, "source": None,
                "detail": "DisplacementRows carries no charge"}
    return {"status": "neutral" if rows.charge == 0 else "charged", "charge": int(rows.charge),
            "source": "DisplacementRows.charge", "detail": None}


def _validation_record(validation: dict | None, model: dict, *, charge: dict | None = None,
                       species=None, route: str = "hybrid Hessian, mlip filler") -> dict:
    """Whether a spectrum from this model may say ``validated: true``: only
    with a passing record of ``backends.mlip.validate_model`` for the same
    weights, within the record's scope (backends/mlip.py, part 6;
    ``_model_checks.validation_status``). Weights with no hash on both
    sides (a factory, a file MACE did not say where it keeps) can only be
    matched by name, which is ``identity_unverifiable``, not validated."""
    from ._model_checks import validation_status

    return validation_status(validation, model, charge=charge, species=species, route=route)


# ---------------------------------------------------------------------------
# The non-analytic correction (module docstring, part 5)
# ---------------------------------------------------------------------------


def nac_refusal(filler_name: str, pairs_zeroed: int = 0) -> str | None:
    """Why ``nac=True`` is refused with this filler, or ``None`` where it
    is allowed: the bulk filler with no pair zeroed."""
    if filler_name == "clamped":
        return (
            "nac=True needs the full force constants, and a displace_within calculation "
            "has none for the atoms it held fixed."
        )
    if filler_name == "mlip":
        return (
            "nac=True is refused with the mlip filler: the potential's force constants carry "
            "no dipole-dipole tail consistent with the Born charges (the universal "
            "potentials are local), and Phonopy's correction subtracts that tail before "
            "adding the macroscopic field back. At a bare Gamma point it would not change "
            "this spectrum anyway; for LO-TO splitting use the finite-displacement or DFPT "
            "route."
        )
    if filler_name == "bulk" and pairs_zeroed:
        return (
            f"nac=True is refused here: the cutoff zeroed {pairs_zeroed} pair(s), removing "
            "the dipole-dipole tail that Phonopy's correction subtracts before adding the "
            "macroscopic field back. Without a cutoff it is allowed. At a bare Gamma point "
            "it would not change this spectrum anyway."
        )
    return None
