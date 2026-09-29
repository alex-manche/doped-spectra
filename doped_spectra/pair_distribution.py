"""Periodic, unweighted pair-distance diagnostics for ordered crystals.

These geometric RDFs are not X-ray/neutron scattering-weighted experimental
PDFs and are not the phase-shifted Fourier transform of EXAFS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence

import numpy as np
from pymatgen.core import Structure

from .ensemble import _population_weights

__all__ = ["PairDistribution", "radial_distribution", "average_radial_distribution"]


@dataclass
class PairDistribution:
    """Shell RDF and cumulative neighbours per central atom.

    ``radii`` are shell midpoints in angstrom; ``coordination`` is evaluated
    at each shell's OUTER edge (``bin_edges[1:]``), not at its midpoint.
    ``g_r`` is dimensionless, normalized by the target species' number density.
    """

    bin_edges: np.ndarray
    g_r: np.ndarray
    coordination: np.ndarray
    metadata: dict = field(default_factory=dict)

    @property
    def radii(self) -> np.ndarray:
        return (self.bin_edges[:-1] + self.bin_edges[1:]) / 2


def radial_distribution(
    structure: Structure, *, r_max: float = 10.0, bin_size: float = 0.1,
    species_pair: tuple[str, str] | None = None,
) -> PairDistribution:
    """Count all periodic images within ``r_max``, excluding only self at r=0.

    With ``species_pair=('Cd', 'Te')``, count Te neighbours per Cd center.
    With None, use all centers and neighbours. Same-species pairs are counted
    in both directions, exactly as unlike-species coordination requires.
    Exact spherical shell volumes include a possibly shorter final bin.
    Partially occupied structures and non-3D-periodic cells are rejected.
    Peaks exactly on a bin edge enter the bin on its right, except r_max,
    which is included in the final bin (NumPy histogram convention).
    """
    if not np.isfinite(r_max) or r_max <= 0 or not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("r_max and bin_size must be finite and positive.")
    if not len(structure) or not structure.is_ordered:
        raise ValueError("An ordered, non-empty structure is required.")
    if not all(structure.lattice.pbc) or not np.isfinite(structure.volume) or structure.volume <= 0:
        raise ValueError("A positive-volume, 3D-periodic structure is required.")
    symbols = np.array([site.specie.symbol for site in structure])
    central = np.ones(len(structure), dtype=bool)
    target = central.copy()
    if species_pair is not None:
        if isinstance(species_pair, str) or len(species_pair) != 2:
            raise ValueError("species_pair must contain two element symbols.")
        central, target = symbols == species_pair[0], symbols == species_pair[1]
        if not central.any() or not target.any():
            raise ValueError("Both elements in species_pair must be present.")
    edges = np.arange(0, r_max, bin_size)
    edges = np.append(edges, r_max)
    centers, neighbors, _, distances = structure.get_neighbor_list(r_max)
    select = central[centers] & target[neighbors] & (distances <= r_max)
    counts = np.histogram(distances[select], bins=edges)[0]
    shells = 4 * np.pi / 3 * np.diff(edges**3)
    n_centers = int(central.sum())
    density = float(target.sum() / structure.volume)
    return PairDistribution(
        edges, counts / (n_centers * density * shells), np.cumsum(counts) / n_centers,
        {"species_pair": list(species_pair) if species_pair is not None else None,
         "central_sites": n_centers, "target_density_A^-3": density,
         "r_max_A": float(r_max), "bin_size_A": float(bin_size),
         "normalization": "target_number_density", "periodic": True},
    )


def average_radial_distribution(
    structures: Sequence[Structure], weights: Sequence[float], *,
    r_max: float = 10.0, bin_size: float = 0.1,
    species_pair: tuple[str, str] | None = None,
) -> PairDistribution:
    """Population average of per-structure RDFs and coordination numbers.

    Each structure is normalized with its own target density. This averages
    configuration observables; it does not infer phase/volume fractions.
    Supply explicit weights or use ``ensemble.boltzmann_weights`` on TOTAL
    energies of comparable configurations. MD snapshots normally use equal
    weights, since equilibrium sampling already supplies their populations.
    """
    structures = list(structures)
    w = _population_weights(weights, len(structures))
    results = [(radial_distribution(s, r_max=r_max, bin_size=bin_size,
                                   species_pair=species_pair), weight)
               for s, weight in zip(structures, w) if weight > 0]
    first = results[0][0]
    return PairDistribution(
        first.bin_edges.copy(),
        sum(weight * result.g_r for result, weight in results),
        sum(weight * result.coordination for result, weight in results),
        {"species_pair": first.metadata["species_pair"],
         "normalization": "average_of_per_structure_rdf", "weights": w.tolist(),
         "contributing_indices": np.flatnonzero(w > 0).tolist(),
         "sources": [result.metadata for result, _ in results]},
    )
