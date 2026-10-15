"""Exact harmonic models for the hybrid-Hessian tests (hessian.py).

- ``spring_force_constants``: force constants of central springs, exact,
  with the acoustic sum rule by construction.
- ``write_harmonic_displacements``: a ``displace_within`` calculation whose
  runs are written from given force constants as F = -Phi u, forces on
  every atom.
- ``HarmonicCalculator``: an ASE calculator with exact force constants,
  the stand-in for an interatomic potential, so the mlip filler is tested
  with no model installed.

Not a test module (no ``test_`` prefix): test_ir.py and test_hessian.py
both import it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pymatgen.core import Structure

try:
    from ase.calculators.calculator import Calculator, all_changes
except ImportError:  # the mlip tests importorskip ASE before using it
    Calculator, all_changes = object, None


def fake_forces_vasprun(forces: np.ndarray, frac_positions: np.ndarray, version: str = "6.6.0") -> str:
    """The parts of a forces-only vasprun.xml Phonopy reads."""
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>",
             f'<generator><i type="string" name="version">{version}</i></generator>',
             "<calculation>", "<structure>", '<varray name="positions">']
    lines += [f"<v> {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} </v>" for p in frac_positions]
    lines += ["</varray>", "</structure>", '<varray name="forces">']
    lines += [f"<v> {f[0]:.10f} {f[1]:.10f} {f[2]:.10f} </v>" for f in forces]
    lines += ["</varray>", "<energy>", '<i name="e_fr_energy"> -1.0 </i>',
              '<i name="e_wo_entrp"> -1.0 </i>', '<i name="e_0_energy"> -1.0 </i>', "</energy>",
              "</calculation></modeling>"]
    return "\n".join(lines)


def spring_force_constants(structure: Structure, stiffness, reach: float) -> np.ndarray:
    """``(N, N, 3, 3)`` force constants of central springs between every
    pair of sites closer than ``reach`` (Angstrom), periodic images
    included: ``stiffness(i, j, distance)`` gives the spring constant in
    eV/A^2, 0 for none. Each spring adds k e e^T to both self-terms and
    -k e e^T to the pair."""
    n = len(structure)
    fc = np.zeros((n, n, 3, 3))
    for i in range(n):
        for neighbour in structure.get_neighbors(structure[i], reach):
            vector = neighbour.coords - structure[i].coords
            distance = float(np.linalg.norm(vector))
            k = stiffness(i, int(neighbour.index), distance)
            if not k:
                continue
            block = k * np.outer(vector, vector) / distance**2
            fc[i, int(neighbour.index)] -= block
            fc[i, i] += block
    return fc


def harmonic_forces(force_constants: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """F_i = -sum_j Phi_ij u_j."""
    return -np.einsum("ijab,jb->ia", force_constants, displacement)


def write_harmonic_displacements(
    structure: Structure,
    force_constants: np.ndarray,
    output_dir: Path,
    radius: float,
    centre,
    distance: float = 0.01,
) -> dict:
    """``generate_ir_calculation(displace_within=radius)`` on ``structure``,
    with every run's vasprun.xml written from ``force_constants``. Returns
    setup's own dict."""
    import yaml

    from doped_spectra.ir import generate_ir_calculation

    info = generate_ir_calculation(
        structure, output_dir, distance=distance, displace_within=radius, defect_frac_coords=centre,
    )
    data = yaml.safe_load((Path(output_dir) / "partial_hessian.yaml").read_text())
    for entry in data["displacements"]:
        u = np.zeros((len(structure), 3))
        u[entry["atom"], "xyz".index(entry["axis"])] = entry["sign"] * distance
        forces = harmonic_forces(force_constants, u)
        (Path(output_dir) / entry["dir"] / "vasprun.xml").write_text(
            fake_forces_vasprun(forces, structure.frac_coords)
        )
    return info


class HarmonicCalculator(Calculator):
    """An ASE calculator whose force constants are ``force_constants``
    exactly, about the positions of ``reference``: E = u.Phi.u / 2."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, reference: Structure, force_constants: np.ndarray, **kwargs):
        super().__init__(**kwargs)
        self.reference = np.asarray(reference.cart_coords, dtype=float)
        self.cell = np.asarray(reference.lattice.matrix, dtype=float)
        self.force_constants = np.asarray(force_constants, dtype=float)
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        delta = self.atoms.get_positions() - self.reference
        frac = delta @ np.linalg.inv(self.cell)
        u = (frac - np.rint(frac)) @ self.cell
        self.calls += 1
        self.results = {
            "energy": 0.5 * float(np.einsum("ia,ijab,jb->", u, self.force_constants, u)),
            "forces": harmonic_forces(self.force_constants, u),
        }
