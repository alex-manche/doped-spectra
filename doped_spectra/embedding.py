"""Phonons of a defect in a cell larger than the one it was computed in:
defect force constants near the defect, bulk force constants everywhere
else, in a target supercell of any size.

A defect's phonons converge slowly with cell size, because the bulk modes
it couples to need a fine sampling. Its force constants do not: they
differ from the bulk's only near the defect. So the defect cell supplies
the pairs near the defect, a bulk calculation the rest, and the result is
diagonalised in a cell far larger than DFT could relax (Alkauskas et al.,
New J. Phys. 16, 073026 (2014); Razinkovas et al., Phys. Rev. B 104, 045303
(2021), Sec. V). This is Lumabi's embedding module (Bouquiaux et al., JOSS
11, 9145 (2026)), written from those papers; AbiPy (GPL-2.0) is a test-time
reference only.

It is the hybrid Hessian of ``hessian.py`` taken to a larger cell, and it
runs on that module's code: the same Phonopy source for the bulk, the same
site mapping with doped's tools and the same refusals (``map_onto_bulk``),
the same symmetrisation, cutoff and acoustic sum rule
(``finish_force_constants``). With the target equal to the defect cell and
``pair_rule="either"`` it returns that module's result exactly.

1. Bulk force constants in the target cell
------------------------------------------
``Phonopy.ph2ph`` computes the bulk dynamical matrices at the q-points
commensurate with the target cell and transforms them back to real space.
ABINIT has DFPT at any q; VASP's is Gamma-only, so here the bulk force
constants come from a supercell (finite displacements, or Gamma DFPT in a
supercell), and this step is a Fourier interpolation of them. They reach
as far as half the width of the bulk supercell they were computed in
(``bulk_range_ang`` in the record). Beyond that the interpolation adds
nothing: the target cell's force constants are those of the bulk supercell
placed in a larger box, zero past that range.

Polar hosts. If the bulk object carries Born charges and a dielectric
tensor (``nac_params``), the non-analytic term is included in the
interpolation: the dipole-dipole interaction is then summed properly at
every commensurate q != 0, and those modes carry their LO-TO splitting.
At q = 0 nothing is added, because a periodic cell has no macroscopic
field: the target cell's Gamma point has TO frequencies only, as a DFT
calculation of that cell would. The LO phonons a defect couples to are
therefore represented by the folded q != 0 modes, more finely the larger
the target. Born charges of the defect itself are not used. Without
``nac_params`` the long-range part is whatever the bulk supercell held
within its own range. On the real CdTe force constants of this repository
(64 atoms), the highest mode of a 128-atom target is 157.3 cm^-1 without
and 161.7 cm^-1 with the term; the TO at Gamma is 139.3 in both.

2. Mapping
----------
The defect cell is mapped onto the bulk with ``hessian.map_onto_bulk``
(doped's tools), which names the missing, replaced and added atoms and
refuses a defect site outside R_d or a cell that is not the bulk's. Each
bulk site of the defect cell is then found in the pristine target cell by
its nearest-image vector from the defect. The embedded structure is the
pristine target cell with:

- every mapped defect-cell atom at its relaxed position;
- the bulk sites no defect-cell atom maps to removed (a vacancy; the site
  a substituent replaced; the site of an atom displaced too far to match);
- the defect-cell atoms with no bulk site added (a substituent, an
  interstitial).

An added atom that sits on a removed site (a substituent) keeps that
site's bulk force constants for its far pairs; an interstitial has none,
and its pairs beyond R_d are zero.

3. Assignment
-------------
For each pair of atoms of the embedded cell, in this order:

- farther apart than ``r_bulk`` (R_b): zero. ``None`` zeroes nothing;
- both atoms from the defect cell and within ``r_defect`` (R_d) of the
  defect: the defect cell's force constant (``pair_rule="both"``,
  Razinkovas et al. and Lumabi). With ``pair_rule="either"`` one of the
  two within R_d is enough, which is the hybrid Hessian's rule and needs
  only the rows of the atoms within R_d;
- otherwise: the bulk value.

Both radii are distances in Angstrom: R_d from the defect position, in
the defect cell; R_b between the two atoms, in the embedded cell.

Two limits come from the defect cell being periodic. An atom is within
R_d of the defect unambiguously only if R_d is below half the cell's
smallest perpendicular width; a larger R_d is refused. And a force
constant of a periodic cell is summed over the images of the pair, so it
stands for the pair itself only when the two atoms are closer than that
half width. Two atoms on opposite sides of the defect, each within R_d,
can be up to 2 R_d apart: a defect value for such a pair would hold the
bond to the nearer image instead. It is refused; either keep R_d below a
quarter of the width, or set R_b below half of it, which is what
Razinkovas et al. do (r_c2 = 5.6 A, r_c1 = 7 A in a cell 14.2 A wide).
Lumabi's automatic radius, the largest sphere inscribed in the defect
cell, with no second radius, is not accepted here for that reason.
Neither limit applies when the target is the defect cell itself: its
force constants are then that cell's own, images included.

4. Finishing
------------
Symmetrised, and the acoustic sum rule restored on the self-terms
(``hessian.py``, part 2); the record holds the size of the correction.
The output is a Phonopy object whose unit cell is the embedded cell, so
its Gamma point is the cell's whole spectrum (``lineshape.PhononModes.
from_phonopy``).

5. Cost
-------
Building the force constants is cheap. Diagonalising them is dense:
(3N)^3 operations and about 3 (3N)^2 doubles of memory: 0.5 GB for 1500
atoms, 3.6 GB for 4096, and 64 times the work of 1000 atoms for 4000.
Above ``max_atoms`` the embedding is refused; time, not memory, is what
the default guards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure

from .hessian import (
    BULK_MATCH_TOLERANCE_ANG,
    DefectRegion,
    DisplacementRows,
    _bulk_phonon,
    finish_force_constants,
    map_onto_bulk,
    perpendicular_widths,
    supercell_matrix,
)

__all__ = ["EmbeddedPhonons", "embed_force_constants", "bulk_in_target_cell", "diagonalisation_cost", "MAX_ATOMS"]

#: Refused above this unless raised (module docstring, part 5).
MAX_ATOMS = 4000

_SITE_ATOL_ANG = 1e-2
_PAIR_RULES = ("both", "either")


def diagonalisation_cost(n_atoms: int) -> dict:
    """Memory of a dense diagonalisation of an ``n_atoms`` cell (the
    matrix, its eigenvectors and the workspace, three (3N)^2 arrays of
    doubles), and its operation count relative to 1000 atoms."""
    size = 3 * n_atoms
    return {"n_atoms": int(n_atoms), "matrix_size": size, "memory_gb": 3 * size**2 * 8 / 1e9,
            "operations_relative_to_1000_atoms": (n_atoms / 1000.0) ** 3}


@dataclass(frozen=True)
class EmbeddedPhonons:
    """The embedded cell. ``phonon`` is a Phonopy object with the embedded
    force constants and the cell as its unit cell; ``structure`` the same
    cell; ``defect_frac_coords`` the defect's position in it;
    ``from_defect[i]`` the defect-cell atom that atom i is, or -1;
    ``record`` what was done."""

    phonon: object
    structure: Structure
    defect_frac_coords: np.ndarray
    from_defect: np.ndarray
    record: dict

    def mapping(self) -> dict:
        """The defect cell's atoms in the embedded cell, in the form
        ``lineshape.huang_rhys_factors(mapping=...)`` takes: forces of the
        defect cell go to these atoms, and are zero elsewhere."""
        n_defect = int(self.from_defect.max()) + 1
        indices = np.full(n_defect, -1)
        indices[self.from_defect[self.from_defect >= 0]] = np.flatnonzero(self.from_defect >= 0)
        if (indices < 0).any():
            raise RuntimeError("a defect-cell atom is missing from the embedded cell")  # cannot happen
        return {"indices": indices, "residuals": np.zeros(n_defect), "max_residual": 0.0,
                "same_cell": bool(self.record["target_is_defect_cell"]), "tolerance": 0.0}


def _target_multiples(target) -> np.ndarray:
    multiples = np.asarray(target, dtype=int)
    if multiples.shape == (3,):
        multiples = np.diag(multiples)
    if multiples.shape != (3, 3) or round(abs(np.linalg.det(multiples))) < 1:
        raise ValueError(f"target must be three multiples of the defect cell or a 3x3 integer matrix, got {target!r}")
    return multiples


def bulk_in_target_cell(bulk_phonon, target_lattice) -> tuple[object, dict]:
    """The bulk Phonopy object Fourier-interpolated into the cell with
    ``target_lattice`` (module docstring, part 1), and a record: the
    supercell matrix, the range of the original force constants and how
    the non-analytic term was treated."""
    from .phonons import phonopy_to_pmg

    if not hasattr(bulk_phonon, "ph2ph"):
        raise ImportError(
            "Embedding needs Phonopy.ph2ph, which this Phonopy does not have (checked with phonopy 4.4.0). "
            "Upgrade phonopy."
        )
    unit = phonopy_to_pmg(bulk_phonon.unitcell)
    rows = supercell_matrix(
        target_lattice, unit.lattice,
        reason="The bulk force constants are interpolated into the target cell, which must be a whole number "
               "of the bulk calculation's unit cells, without rotation.",
    )
    with_nac = bulk_phonon.nac_params is not None
    target = bulk_phonon.ph2ph(rows.T, with_nac=with_nac)  # Phonopy's matrix acts on column vectors
    structure = phonopy_to_pmg(target.supercell)
    if not np.allclose(structure.lattice.matrix, np.asarray(target_lattice.matrix), atol=1e-2):
        raise RuntimeError("Phonopy built another cell than the target")  # cannot happen
    n = len(structure)
    if np.asarray(target.force_constants).shape != (n, n, 3, 3):
        raise ValueError("Phonopy returned compact force constants for the target cell; the full ones are needed.")
    original = phonopy_to_pmg(bulk_phonon.supercell)
    return target, {
        "bulk_supercell_matrix_in_target": rows.tolist(),
        "bulk_supercell_atoms": len(original),
        "bulk_range_ang": 0.5 * float(perpendicular_widths(original.lattice).min()),
        "interpolation": "Phonopy.ph2ph: dynamical matrices at the q-points commensurate with the target cell, "
                         "transformed back to real space",
        "non_analytic_term": (
            "included at the commensurate q != 0 (Born charges and dielectric tensor of the bulk object); none "
            "at q = 0, where a periodic cell has no macroscopic field" if with_nac else
            "none: the bulk object has no nac_params, so the long-range part is what its supercell held"
        ),
    }


def _nearest_image_offsets(structure: Structure, centre: np.ndarray, frac_coords: np.ndarray) -> np.ndarray:
    """Cartesian vectors from ``centre`` to each of ``frac_coords`` by the
    nearest image, (n, 3)."""
    lattice = structure.lattice
    out = np.empty((len(frac_coords), 3))
    for i, frac in enumerate(frac_coords):
        _, image = lattice.get_distance_and_image(centre, frac)
        out[i] = lattice.get_cartesian_coords(frac + image - centre)
    return out


def _find_sites(target: Structure, points_cart: np.ndarray, species, what: str) -> np.ndarray:
    """The site of ``target`` at each Cartesian point (modulo the lattice),
    of the given species."""
    lattice = target.lattice
    frac = np.asarray(target.frac_coords)
    symbols = np.array([site.specie.symbol for site in target])
    out = np.empty(len(points_cart), dtype=int)
    for i, (point, specie) in enumerate(zip(points_cart, species)):
        delta = frac - lattice.get_fractional_coords(point)
        delta -= np.rint(delta)
        distance = np.linalg.norm(delta @ lattice.matrix, axis=1)
        distance[symbols != specie.symbol] = np.inf
        out[i] = int(distance.argmin())
        if distance[out[i]] > _SITE_ATOL_ANG:
            raise ValueError(
                f"A {specie.symbol} bulk site of the defect cell has no counterpart in the target cell ({what}; "
                f"nearest {distance[out[i]]:.3f} A away). The defect cell and the bulk calculation do not "
                "describe the same crystal on the same origin."
            )
    if len(set(out.tolist())) != len(out):
        raise ValueError(
            "Two bulk sites of the defect cell fall on one site of the target cell: the target is smaller than "
            "the defect cell in some direction."
        )
    return out


def embed_force_constants(
    defect_fc,
    bulk_fc,
    defect_frac_coords,
    *,
    r_defect: float,
    r_bulk: float | None = None,
    target=(1, 1, 1),
    defect_structure: Structure | None = None,
    pair_rule: str = "both",
    match_tolerance: float = BULK_MATCH_TOLERANCE_ANG,
    max_atoms: int = MAX_ATOMS,
) -> EmbeddedPhonons:
    """Embed a defect's force constants in a target cell (module docstring).

    ``defect_fc``: the defect cell's force constants, as a Phonopy object
    whose supercell is the defect cell, or as ``hessian.DisplacementRows``
    (the rows of a ``--displace-within`` calculation, which hold every
    pair within its radius). ``defect_structure`` overrides the Phonopy
    object's cell, for a relaxed geometry stored elsewhere; the atoms must
    be in the same order.

    ``bulk_fc``: a bulk IR directory this package can parse, or a bulk
    Phonopy object with force constants (and ``nac_params``, for a polar
    host). ``target``: the size of the target cell in defect cells, three
    integers or a 3x3 integer matrix.

    ``r_defect``, ``r_bulk``, ``pair_rule``: part 3 of the module
    docstring. ``max_atoms``: refuse a larger target (part 5).
    """
    from phonopy import Phonopy

    from .geometry import sites_within
    from .phonons import phonopy_to_pmg, pmg_to_phonopy

    if pair_rule not in _PAIR_RULES:
        raise ValueError(f"pair_rule must be one of {_PAIR_RULES}, got {pair_rule!r}")
    if not r_defect > 0 or (r_bulk is not None and not r_bulk > 0):
        raise ValueError("r_defect, and r_bulk when given, must be positive.")
    centre = np.asarray(defect_frac_coords, dtype=float)

    # The defect cell and what it knows.
    rows = defect_fc if isinstance(defect_fc, DisplacementRows) else None
    if rows is not None:
        defect = rows.structure
        if r_defect > rows.radius + 1e-9:
            raise ValueError(
                f"r_defect = {r_defect:g} A is larger than the radius the displacement runs covered "
                f"({rows.radius:g} A): the rows beyond it were never computed."
            )
        row_of = {atom: k for k, atom in enumerate(rows.displaced)}
        source = f"displacement rows within {rows.radius:g} A"
    else:
        if not hasattr(defect_fc, "force_constants") or defect_fc.force_constants is None:
            raise ValueError("defect_fc must be a Phonopy object with force constants, or hessian.DisplacementRows.")
        defect = phonopy_to_pmg(defect_fc.supercell)
        full = np.asarray(defect_fc.force_constants, dtype=float)
        if full.shape != (len(defect), len(defect), 3, 3):
            raise ValueError(
                f"The defect force constants have shape {full.shape}; the full ({len(defect)}, {len(defect)}, 3, 3) "
                "array of the defect cell is needed."
            )
        source = "Phonopy object, full force constants"
    if defect_structure is not None:
        if len(defect_structure) != len(defect) or any(a.specie != b.specie for a, b in zip(defect_structure, defect)):
            raise ValueError("defect_structure does not have the atoms of the force constants, in their order.")
        defect = defect_structure

    multiples = _target_multiples(target)
    same_cell = bool(np.array_equal(multiples, np.eye(3, dtype=int)))
    widths = perpendicular_widths(defect.lattice)
    half_width = 0.5 * float(widths.min())
    # In the defect's own cell its force constants are that cell's, images and all: no limit applies.
    if not same_cell and r_defect >= half_width:
        raise ValueError(
            f"r_defect = {r_defect:g} A is not below half the defect cell's smallest perpendicular width "
            f"({half_width:.2f} A): beyond it an atom is as close to an image of the defect as to the defect, "
            "and the cell holds no force constants of an isolated defect there."
        )
    inside = sites_within(defect, centre, r_defect)
    region = DefectRegion(structure=defect, displaced=tuple(inside), radius=float(r_defect),
                          defect_frac_coords=tuple(float(c) for c in centre))

    # The bulk, in the defect cell (for the mapping) and in the target cell (for the values).
    bulk_phonon, bulk_source = _bulk_phonon(bulk_fc)
    target_lattice = type(defect.lattice)(multiples @ defect.lattice.matrix)
    n_expected = len(defect) * int(round(abs(np.linalg.det(multiples))))
    if n_expected > max_atoms:
        cost = diagonalisation_cost(n_expected)
        raise ValueError(
            f"The target cell would hold about {n_expected} atoms: diagonalising it takes {cost['memory_gb']:.0f} GB "
            f"and {cost['operations_relative_to_1000_atoms']:.0f} times the work of 1000 atoms. Above max_atoms = "
            f"{max_atoms} this is refused; raise max_atoms if the machine can take it."
        )
    sites = map_onto_bulk(region, phonopy_to_pmg(bulk_phonon.unitcell), match_tolerance)
    target_phonon, bulk_record = bulk_in_target_cell(bulk_phonon, target_lattice)
    pristine = phonopy_to_pmg(target_phonon.supercell)
    bulk_target_fc = np.asarray(target_phonon.force_constants, dtype=float)

    # Each bulk site of the defect cell, in the target cell.
    tiled = sites.tiled
    centre_cart = defect.lattice.get_cartesian_coords(centre)
    tiled_points = centre_cart + _nearest_image_offsets(tiled, centre, np.asarray(tiled.frac_coords))
    tiled_in_target = _find_sites(pristine, tiled_points, [site.specie for site in tiled], "placing the defect cell")

    site_of_atom = {atom: site for atom, (site, _) in {**sites.outside, **sites.displaced}.items()}
    occupied = set(site_of_atom.values())
    empty_sites = [s for s in range(len(tiled)) if s not in occupied]
    unmapped = [d for d in range(len(defect)) if d not in site_of_atom]
    distance_from_defect = np.linalg.norm(
        _nearest_image_offsets(defect, centre, np.asarray(defect.frac_coords)), axis=1)
    relaxed = centre_cart + _nearest_image_offsets(defect, centre, np.asarray(defect.frac_coords))
    for d in unmapped:
        if distance_from_defect[d] > r_defect:
            raise ValueError(
                f"Atom {d} ({defect[d].specie}) has no bulk site and sits {distance_from_defect[d]:.2f} A from the "
                f"defect, outside r_defect = {r_defect:g} A. It has no bulk force constants to borrow: grow r_defect."
            )
    empty_distance = np.linalg.norm(_nearest_image_offsets(tiled, centre, np.asarray(tiled.frac_coords)), axis=1)
    for s in empty_sites:
        if empty_distance[s] > r_defect:
            raise ValueError(
                f"The bulk {tiled[s].specie} site {empty_distance[s]:.2f} A from the defect has no atom in the "
                f"defect cell and lies outside r_defect = {r_defect:g} A. Its neighbours would keep bulk force "
                "constants that assume it is occupied: grow r_defect."
            )
    # A substituent takes the removed site it sits on, for its far pairs.
    borrowed: dict[int, int] = {}
    for d in unmapped:
        for s in empty_sites:
            if s in borrowed.values():
                continue
            if np.linalg.norm(relaxed[d] - tiled_points[s]) <= match_tolerance:
                borrowed[d] = s
                break

    # The embedded cell: pristine target sites, then the added atoms.
    atom_on_target = {int(tiled_in_target[s]): d for d, s in site_of_atom.items()}
    removed = {int(tiled_in_target[s]) for s in empty_sites}
    species, coords, from_defect, from_target = [], [], [], []
    for t, site in enumerate(pristine):
        if t in removed:
            continue
        d = atom_on_target.get(t, -1)
        species.append(defect[d].specie if d >= 0 else site.specie)
        coords.append(relaxed[d] if d >= 0 else site.coords)
        from_defect.append(d)
        from_target.append(t)
    for d in unmapped:
        species.append(defect[d].specie)
        coords.append(relaxed[d])
        from_defect.append(d)
        from_target.append(int(tiled_in_target[borrowed[d]]) if d in borrowed else -1)
    embedded = Structure(target_lattice, species, coords, coords_are_cartesian=True)
    from_defect, from_target = np.array(from_defect), np.array(from_target)
    n = len(embedded)

    # Values: bulk first, then the defect's where the rule says so.
    fc = np.zeros((n, n, 3, 3))
    has_bulk = np.flatnonzero(from_target >= 0)
    fc[np.ix_(has_bulk, has_bulk)] = bulk_target_fc[np.ix_(from_target[has_bulk], from_target[has_bulk])]

    in_cell = np.flatnonzero(from_defect >= 0)
    near = in_cell[distance_from_defect[from_defect[in_cell]] <= r_defect]
    partners = near if pair_rule == "both" else in_cell
    separation = np.asarray(embedded.distance_matrix)[np.ix_(near, partners)]
    used = separation if r_bulk is None else separation[separation <= r_bulk]
    longest = float(used.max()) if used.size else 0.0
    if not same_cell and longest >= half_width:
        raise ValueError(
            f"Two atoms that would take the defect cell's force constant are {longest:.2f} A apart, not less than "
            f"half that cell's smallest width ({half_width:.2f} A). The cell's value for such a pair is that of a "
            f"nearer periodic image. Keep r_defect below {0.5 * half_width:.2f} A (a quarter of the width), or set "
            f"r_bulk below {half_width:.2f} A so that such pairs are zeroed (Razinkovas et al. 2021, Sec. V)."
        )
    d_near, d_partners = from_defect[near], from_defect[partners]
    if rows is not None:
        block = rows.rows[[row_of[d] for d in d_near]][:, d_partners]
    else:
        block = full[np.ix_(d_near, d_partners)]
    fc[np.ix_(near, partners)] = block
    fc[np.ix_(partners, near)] = block.transpose(1, 0, 3, 2)

    fc, finish = finish_force_constants(fc, embedded, r_bulk, near.tolist())

    # primitive_matrix: Phonopy 4 otherwise looks for a smaller primitive cell, and finds one when the
    # embedded cell is pristine. The Gamma point wanted is the whole cell's.
    phonon = Phonopy(pmg_to_phonopy(embedded), supercell_matrix=np.eye(3, dtype=int),
                     primitive_matrix=np.eye(3), is_symmetry=False)
    phonon.force_constants = fc
    outside_distances = [distance for _, distance in sites.outside.values()]
    record = {
        "method": "force-constant embedding (Alkauskas 2014; Razinkovas 2021, Sec. V)",
        "defect_force_constants": source,
        "defect_atoms": len(defect),
        "target_multiples": multiples.tolist(),
        "target_is_defect_cell": same_cell,
        "embedded_atoms": n,
        "r_defect_ang": float(r_defect),
        "r_bulk_ang": None if r_bulk is None else float(r_bulk),
        "pair_rule": pair_rule,
        "defect_cell_half_width_ang": half_width,
        "atoms_within_r_defect": int(len(near)),
        "longest_defect_pair_ang": longest,
        "sites_removed": len(empty_sites),
        "atoms_added": len(unmapped),
        "added_atoms_on_a_removed_site": len(borrowed),
        "added_atoms_without_bulk_force_constants": len(unmapped) - len(borrowed),
        "largest_mapping_residual_ang": max(outside_distances) if outside_distances else 0.0,
        "match_tolerance_ang": match_tolerance,
        **bulk_source,
        **bulk_record,
        **sites.defect,
        **finish,
        "cost": diagonalisation_cost(n),
    }
    defect_in_target = target_lattice.get_fractional_coords(centre_cart)
    return EmbeddedPhonons(phonon=phonon, structure=embedded, defect_frac_coords=defect_in_target,
                           from_defect=from_defect, record=record)
