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


def displacement_from(reference: Structure, structure: Structure) -> np.ndarray:
    """Each atom's minimum-image displacement from ``reference``, in A."""
    frac = np.asarray(structure.frac_coords) - np.asarray(reference.frac_coords)
    frac -= np.rint(frac)
    return frac @ np.asarray(reference.lattice.matrix)


class BondPolarisability:
    """A dielectric tensor that is an exact, known function of the
    geometry: eps0 I plus, for each bond, ((a_par - a_perp) b b^T + a_perp I)
    / V, with a_par and a_perp linear in the bond length about its
    reference. It depends on bond vectors only, so a rigid translation
    changes nothing (the Raman sum rule holds exactly), and the bonds carry
    the crystal's symmetry into the atomic Raman tensors.

    ``bonds(i, j, distance)`` returns ``(a_par, a_perp, da_par, da_perp)``
    for a pair of the reference within ``reach``, or ``None`` for none.
    """

    def __init__(self, reference: Structure, bonds, reach: float, eps0: float = 7.0):
        self.reference = reference
        self.eps0 = eps0
        self.pairs = []
        cart = np.asarray(reference.cart_coords)
        for i in range(len(reference)):
            for neighbour in reference.get_neighbors(reference[i], reach):
                j = int(neighbour.index)
                image = np.rint(np.asarray(neighbour.frac_coords) - reference[j].frac_coords).astype(int)
                if j < i or (j == i and tuple(image) <= (0, 0, 0)):
                    continue  # each bond once: from its lower index, or its positive image
                vector = neighbour.coords - cart[i]
                params = bonds(i, j, float(np.linalg.norm(vector)))
                if params is not None:
                    self.pairs.append((i, j, image, float(np.linalg.norm(vector)), params))

    def epsilon(self, structure: Structure) -> np.ndarray:
        u = displacement_from(self.reference, structure)
        cart = np.asarray(self.reference.cart_coords) + u
        lattice = np.asarray(self.reference.lattice.matrix)
        eps = self.eps0 * np.eye(3)
        for i, j, image, r0, (a_par, a_perp, da_par, da_perp) in self.pairs:
            vector = cart[j] + image @ lattice - cart[i]
            r = float(np.linalg.norm(vector))
            unit = vector / r
            par = a_par + da_par * (r - r0)
            perp = a_perp + da_perp * (r - r0)
            eps += ((par - perp) * np.outer(unit, unit) + perp * np.eye(3)) / self.reference.volume
        return eps

    def atomic_tensors(self, step: float = 1e-5) -> np.ndarray:
        """d(eps)/du of every atom by a tiny central difference: the model's
        exact tensors, to O(step^2)."""
        tensors = np.zeros((len(self.reference), 3, 3, 3))
        for a in range(len(self.reference)):
            for beta in range(3):
                shifted = []
                for sign in (1.0, -1.0):
                    moved = self.reference.copy()
                    moved.translate_sites([a], sign * step * np.eye(3)[beta], frac_coords=False, to_unit_cell=False)
                    shifted.append(self.epsilon(moved))
                tensors[a, beta] = (shifted[0] - shifted[1]) / (2 * step)
        return tensors


def fake_vasprun(frac_positions, forces=None, epsilon=None, epsilon_name: str = "epsilon",
                 version: str = "6.6.0") -> str:
    """A vasprun.xml with forces, a dielectric tensor, or both: what a
    --with-epsilon displacement static writes."""
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>",
             f'<generator><i type="string" name="version">{version}</i></generator>',
             "<calculation>", "<structure>", '<varray name="positions">']
    lines += [f"<v> {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} </v>" for p in frac_positions]
    lines += ["</varray>", "</structure>"]
    if forces is not None:
        lines.append('<varray name="forces">')
        lines += [f"<v> {f[0]:.10f} {f[1]:.10f} {f[2]:.10f} </v>" for f in forces]
        lines.append("</varray>")
    if epsilon is not None:
        lines.append(f'<varray name="{epsilon_name}">')
        lines += [f"<v> {r[0]:.12f} {r[1]:.12f} {r[2]:.12f} </v>" for r in epsilon]
        lines.append("</varray>")
    lines += ["<energy>", '<i name="e_fr_energy"> -1.0 </i>', '<i name="e_wo_entrp"> -1.0 </i>',
              '<i name="e_0_energy"> -1.0 </i>', "</energy>", "</calculation></modeling>"]
    return "\n".join(lines)


def finish_runs(directories, reference: Structure, force_constants=None, model=None, noise=0.0, rng=None,
                epsilon_name: str = "epsilon") -> None:
    """Write each directory's vasprun.xml from its own POSCAR: forces from
    ``force_constants`` (harmonic about ``reference``), eps from ``model``
    (a ``BondPolarisability``), with Gaussian noise of ``noise`` on eps."""
    for directory in directories:
        structure = Structure.from_file(Path(directory) / "POSCAR")
        u = displacement_from(reference, structure)
        forces = harmonic_forces(force_constants, u) if force_constants is not None else None
        eps = model.epsilon(structure) if model is not None else None
        if eps is not None and noise:
            eps = eps + rng.normal(scale=noise, size=(3, 3))
        (Path(directory) / "vasprun.xml").write_text(
            fake_vasprun(structure.frac_coords, forces, eps, epsilon_name)
        )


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


class NonConservativeCalculator(HarmonicCalculator):
    """Energy from ``force_constants``, forces from another matrix: what a
    model that predicts forces directly looks like to the guard."""

    def __init__(self, reference: Structure, force_constants: np.ndarray, force_model: np.ndarray, **kwargs):
        super().__init__(reference, force_constants, **kwargs)
        self.force_model = np.asarray(force_model, dtype=float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        delta = self.atoms.get_positions() - self.reference
        frac = delta @ np.linalg.inv(self.cell)
        u = (frac - np.rint(frac)) @ self.cell
        self.results["forces"] = harmonic_forces(self.force_model, u)


class RoundedEnergyCalculator(HarmonicCalculator):
    """A conservative model whose energy carries float32-like rounding."""

    def __init__(self, reference: Structure, force_constants: np.ndarray, offset: float = -300.0,
                 resolution: float = 1e-4, **kwargs):
        super().__init__(reference, force_constants, **kwargs)
        self.offset, self.resolution = offset, resolution

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy = self.results["energy"] + self.offset
        self.results["energy"] = round(energy / self.resolution) * self.resolution


#: Set by a test, read by ``harmonic_factory``: how the CLI's --model
#: module:function route gets a harmonic potential of a given cell.
FACTORY_MODEL: dict = {}


def harmonic_factory(device: str = "cpu", dtype: str = "float64"):
    """``--model _harmonic:harmonic_factory``: a HarmonicCalculator of the
    cell and force constants in ``FACTORY_MODEL``."""
    return HarmonicCalculator(FACTORY_MODEL["structure"], FACTORY_MODEL["force_constants"])


def exploding_factory(device: str = "cpu", dtype: str = "float64"):
    """``--model _harmonic:exploding_factory``: fails if it is ever loaded,
    so a test can show an invalid flag combination was refused first."""
    raise AssertionError("the model was loaded before the options were checked")


def with_charge_header(vasprun_text: str, nelect: float, atomtypes, *, ispin: int | None = None,
                       nupdown: float | None = None) -> str:
    """``vasprun_text`` with the ``<parameters>`` NELECT and ``<atominfo>``
    atomtypes (``[(count, element, zval), ...]``) a real run carries, in
    front of the first ionic step: what the charge reader looks for. ISPIN
    and NUPDOWN join NELECT when given, as VASP writes them."""
    rows = "".join(f"<rc><c>{n}</c><c>{el}</c><c>1.0</c><c>{z}</c><c>PAW_PBE {el}</c></rc>"
                   for n, el, z in atomtypes)
    spin = "".join(f'<i name="{name}"> {value} </i>' for name, value in (("ISPIN", ispin), ("NUPDOWN", nupdown))
                   if value is not None)
    header = (f'<parameters><separator name="electronic"><i name="NELECT"> {nelect} </i>{spin}</separator>'
              f'</parameters><atominfo><array name="atomtypes"><set>{rows}</set></array></atominfo>')
    return vasprun_text.replace("<calculation>", header + "<calculation>", 1)


def with_occupations(vasprun_text: str, occupations) -> str:
    """``vasprun_text`` with an ``<eigenvalues>`` block at the end of its
    last ionic step: ``occupations[spin][band]`` (fractions of a full band,
    as vasprun.xml writes them), one k-point."""
    spins = "".join(
        f'<set comment="spin {s}"><set comment="kpoint 1">'
        + "".join(f"<r> {-1.0 + 0.1 * b:.4f} {occ:.4f} </r>" for b, occ in enumerate(bands))
        + "</set></set>"
        for s, bands in enumerate(occupations, start=1))
    block = ("<eigenvalues><array><dimension dim=\"1\">band</dimension><dimension dim=\"2\">kpoint</dimension>"
             f"<dimension dim=\"3\">spin</dimension><field>eigene</field><field>occ</field><set>{spins}</set>"
             "</array></eigenvalues>")
    head, _, tail = vasprun_text.rpartition("</calculation>")
    return head + block + "</calculation>" + tail
