#!/usr/bin/env python3
"""A universal potential through the mlip engine, on real CdTe force
constants: what it gets right and wrong before any fine-tuning.

On the 64-atom bulk cell of tests/data/CdTe_bulk_IR (VASP 6.6.0, PBE,
ENCUT = 450 eV), whose DFT force constants are known:

1. the guard (force-constant symmetry), in float64 and in float32, on the
   64-atom cell and on a 216-atom one, beside what comparing forces with
   -dE/dx would have said, and the float32 modes against the float64 ones;
2. the time of one force call;
3. the Gamma modes from the potential alone, through the same two Phonopy
   displacements the DFT used, against the DFT modes;
4. the hybrid: DFT rows within R of a Cd site, the potential outside
   (--fill mlip), for R = 3 and 5 A, against the DFT modes;
5. the validation gate over the atoms within 3 A of that Cd, against DFT
   rows of the same atoms, with the fixture's two displaced statics as
   held-out frames.

On the relaxed v_Cd(0) cell (tests/data/CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR,
PBE): the potential's forces at the DFT geometry, everywhere and outside
5.1 A of the vacancy, and how far relaxing with it moves the atoms and the
Te-Te dimer.

The DFT displacement runs of step 5 are written from the DFT force
constants by the tests' own helper (tests/_harmonic.py), so they hold the
DFT rows exactly.

    python check.py [--model mace-mpa-0] [--device cpu] [--output result.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import numpy as np  # noqa: E402
import phonopy  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.io.ase import AseAtomsAdaptor  # noqa: E402

from doped_spectra import ir  # noqa: E402
from doped_spectra.backends.mlip import check_conservative, load_model, validate_model  # noqa: E402
from doped_spectra.geometry import sites_within  # noqa: E402
from doped_spectra.hessian import DisplacementRows, MLIPFiller, assemble_hybrid_force_constants  # noqa: E402
from doped_spectra.phonons import THZ_TO_CM1, phonopy_to_pmg, pmg_to_phonopy  # noqa: E402

BULK = REPO / "tests" / "data" / "CdTe_bulk_IR"
VCD0_OUTCAR = REPO / "tests" / "data" / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR"


def energy_gradient_discrepancy(calculator, structure: Structure, n: int = 6, rattle: float = 0.05,
                                step: float = 0.005, seed: int = 0) -> float:
    """What a guard comparing forces with -dE/dx would see: the largest
    |F + dE/dx| over ``n`` coordinates of a rattled cell, by central
    differences of the energy. Energy rounding enters it; force constants
    do not see that rounding."""
    rng = np.random.default_rng(seed)
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    base = atoms.get_positions() + rng.uniform(-rattle, rattle, size=(len(atoms), 3))
    atoms.set_positions(base)
    forces = np.array(atoms.get_forces(), dtype=float)
    worst = 0.0
    for _ in range(n):
        atom, axis = int(rng.integers(len(atoms))), int(rng.integers(3))
        energies = []
        for sign in (1.0, -1.0):
            moved = base.copy()
            moved[atom, axis] += sign * step
            atoms.set_positions(moved)
            energies.append(float(atoms.get_potential_energy()))
        worst = max(worst, abs(forces[atom, axis] + (energies[0] - energies[1]) / (2.0 * step)))
    return worst


def frequencies(structure: Structure, fc: np.ndarray) -> np.ndarray:
    """Sorted Gamma frequencies (cm^-1) of a force-constant matrix of the
    cell, by diagonalising the mass-weighted matrix."""
    from scipy.constants import atomic_mass, c, e, pi

    n = len(structure)
    weights = np.repeat(np.sqrt(np.asarray(pmg_to_phonopy(structure).masses)), 3)
    matrix = fc.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    matrix = 0.5 * (matrix + matrix.T) / np.outer(weights, weights)
    eigenvalues = np.linalg.eigvalsh(matrix)
    omega = np.sqrt(np.abs(eigenvalues) * e / (1e-20 * atomic_mass))
    return np.sort(np.sign(eigenvalues) * omega / (2 * pi * c * 100))


def against(freqs: np.ndarray, reference: np.ndarray) -> dict:
    optical = slice(3, None)
    difference = np.abs(freqs[optical] - reference[optical])
    to = int(np.argmin(np.abs(reference - 139.3)))
    return {
        "mean_abs_cm1": float(difference.mean()), "max_abs_cm1": float(difference.max()),
        "highest_cm1": float(freqs[-1]), "highest_dft_cm1": float(reference[-1]),
        "near_dft_139_cm1": float(freqs[to]), "dft_139_cm1": float(reference[to]),
        "acoustic_cm1": [round(float(f), 3) for f in freqs[:3]],
    }


def potential_force_constants(calculator) -> np.ndarray:
    """The potential's force constants of the bulk cell, through the DFT's
    own two Phonopy displacements and the same symmetrisation."""
    from ase import Atoms

    phonon = phonopy.load(BULK / "phonopy_disp.yaml", produce_fc=False, is_nac=False)
    forces = []
    for cell in phonon.supercells_with_displacements:
        atoms = Atoms(cell.symbols, cell=cell.cell, scaled_positions=cell.scaled_positions, pbc=True)
        atoms.calc = calculator
        forces.append(np.array(atoms.get_forces(), dtype=float))
    phonon.forces = np.array(forces)
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()
    return np.asarray(phonon.force_constants)


def held_out_frames() -> list:
    """The fixture's two displaced statics as ASE frames with their DFT
    forces (their ISPIN = 1 energies are not used)."""
    from pymatgen.io.vasp.outputs import Vasprun

    frames = []
    for run in sorted((BULK / "phonon_displacements").glob("disp-*/vasprun.xml")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = Vasprun(str(run), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
        atoms = AseAtomsAdaptor.get_atoms(parsed.final_structure)
        atoms.arrays["REF_forces"] = np.asarray(parsed.ionic_steps[-1]["forces"], dtype=float)
        frames.append(atoms)
    return frames


def vcd0() -> Structure:
    lines = VCD0_OUTCAR.read_text(errors="replace").splitlines()
    i = next(k for k, line in enumerate(lines) if "direct lattice vectors" in line)
    lattice = np.array([[float(x) for x in lines[i + 1 + r].split()[:3]] for r in range(3)])
    j = next(k for k, line in enumerate(lines) if "position of ions in fractional coordinates" in line)
    frac = np.array([[float(x) for x in lines[j + 1 + r].split()[:3]] for r in range(63)])
    return Structure(Lattice(lattice), ["Cd"] * 31 + ["Te"] * 32, frac)


def defect_part(calculator) -> dict:
    from ase.optimize import BFGS

    structure = vcd0()
    te = [i for i, s in enumerate(structure) if s.specie.symbol == "Te"]
    dimer = min(((i, j) for i in te for j in te if j < i), key=lambda p: structure.get_distance(*p))
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    forces = np.linalg.norm(np.array(atoms.get_forces()), axis=1)
    start = atoms.get_positions().copy()
    optimiser = BFGS(atoms, logfile=None)
    converged = bool(optimiser.run(fmax=0.01, steps=500))
    delta = atoms.get_positions() - start
    frac = delta @ np.linalg.inv(np.asarray(atoms.get_cell()))
    moved = np.linalg.norm((frac - np.rint(frac)) @ np.asarray(atoms.get_cell()), axis=1)
    centre = [0.5, 0.5, 0.5]  # the vacancy doped finds in this cell (studies/2026-10-15_vCd0_atomic_raman)
    distance = np.array([structure.lattice.get_distance_and_image(centre, site.frac_coords)[0] for site in structure])
    return {
        "dimer_atoms": [int(a) for a in dimer],
        "residual_force_max_ev_per_ang": float(forces.max()),
        "residual_force_max_outside_5.1_ang_ev_per_ang": float(forces[distance > 5.1].max()),
        "residual_force_atom": int(forces.argmax()),
        "residual_force_on_dimer_ev_per_ang": [float(forces[a]) for a in dimer],
        "relaxation": {"converged": converged, "steps": int(optimiser.nsteps),
                       "largest_move_ang": float(moved.max()), "atom_moved_most": int(moved.argmax())},
        "dimer_length_dft_ang": float(structure.get_distance(*dimer)),
        "dimer_length_relaxed_ang": float(atoms.get_distance(*dimer, mic=True)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="mace-mpa-0")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--radii", type=float, nargs="+", default=[3.0, 5.0])
    parser.add_argument("--output", type=Path, default=Path("mlip_foundation_cdte.json"))
    args = parser.parse_args()

    from _harmonic import write_harmonic_displacements

    calculator, model = load_model(args.model, device=args.device)
    bulk = phonopy_to_pmg(phonopy.load(BULK / "phonopy_disp.yaml", produce_fc=False, is_nac=False).supercell)
    centre = [float(c) for c in bulk[0].frac_coords]
    assert bulk[0].specie.symbol == "Cd"
    result: dict = {"model": model, "cell": "tests/data/CdTe_bulk_IR, 64 atoms"}

    single, _ = load_model(args.model, device=args.device, dtype="float32")
    big = Structure.from_spacegroup("F-43m", Lattice.cubic(bulk.lattice.a / 2), ["Cd", "Te"],
                                    [[0, 0, 0], [0.25, 0.25, 0.25]]) * (3, 3, 3)
    result["guard"] = {}
    for dtype, model_calculator in (("float64", calculator), ("float32", single)):
        for cell in (bulk, big):
            record = check_conservative(model_calculator, cell, tolerance=np.inf)
            result["guard"][f"{dtype}, {len(cell)} atoms"] = {
                "force_constant_asymmetry_ev_per_ang2": record["largest_asymmetry_ev_per_ang2"],
                "energy_gradient_discrepancy_ev_per_ang": energy_gradient_discrepancy(model_calculator, cell),
            }
    for label, entry in result["guard"].items():
        print(f"guard, {label}: force-constant asymmetry {entry['force_constant_asymmetry_ev_per_ang2']:.2g} "
              f"eV/A^2; F against -dE/dx {entry['energy_gradient_discrepancy_ev_per_ang']:.2g} eV/A")
    atoms = AseAtomsAdaptor.get_atoms(bulk)
    atoms.calc = calculator
    atoms.get_forces()
    times = []
    for seed in range(3):
        atoms.rattle(0.01, seed=seed)
        start = time.perf_counter()
        atoms.get_forces()
        times.append(time.perf_counter() - start)
    result["seconds_per_force_call"] = {"device": args.device, "atoms": len(bulk), "median": float(np.median(times))}
    print(f"{result['seconds_per_force_call']['median']:.2f} s per force call on {len(bulk)} atoms")

    dft_fc = np.asarray(ir.parse_force_sets(BULK, write_force_sets=False).force_constants)
    reference = frequencies(bulk, dft_fc)
    result["dft"] = {"highest_cm1": float(reference[-1]), "near_139_cm1": float(reference[np.argmin(np.abs(reference - 139.3))])}
    alone = frequencies(bulk, potential_force_constants(calculator))
    result["potential_alone"] = against(alone, reference)
    result["float32_modes_against_float64_max_cm1"] = float(
        np.abs(frequencies(bulk, potential_force_constants(single))[3:] - alone[3:]).max())
    print(f"float32 modes against float64: {result['float32_modes_against_float64_max_cm1']:.3g} cm^-1 at most")
    print(f"potential alone: modes {result['potential_alone']['mean_abs_cm1']:.2f} cm^-1 from DFT on average, "
          f"{result['potential_alone']['max_abs_cm1']:.2f} at most; DFT 139.3 -> {result['potential_alone']['near_dft_139_cm1']:.2f}")

    result["hybrid"] = {}
    for radius in args.radii:
        displaced = tuple(sites_within(bulk, centre, radius))
        rows = DisplacementRows(structure=bulk, displaced=displaced, rows=dft_fc[list(displaced)], distance=0.01,
                                radius=radius, defect_frac_coords=tuple(centre), n_calcs=6 * len(displaced))
        filler_fc, record, _ = MLIPFiller(calculator, model=model).force_constants(rows)
        hybrid, assembled = assemble_hybrid_force_constants(rows, filler_fc, None)
        entry = against(frequencies(bulk, hybrid), reference)
        entry.update(displaced=len(displaced), force_calls=record["force_calls"],
                     force_constant_asymmetry=record["force_constant_asymmetry"],
                     residual_force_max_ev_per_ang=record["residual_force_max_ev_per_ang"])
        result["hybrid"][f"{radius:g}"] = entry
        print(f"hybrid R = {radius:g} A ({len(displaced)} atoms DFT): {entry['mean_abs_cm1']:.2f} cm^-1 from DFT "
              f"on average, {entry['max_abs_cm1']:.2f} at most; acoustic {entry['acoustic_cm1']}")

    with tempfile.TemporaryDirectory() as scratch:
        near = Path(scratch) / "near"
        write_harmonic_displacements(bulk, dft_fc, near, 3.0, centre)
        gate = validate_model(calculator, near, held_out=held_out_frames(), model=model)
    result["gate_3_ang"] = {key: gate[key] for key in ("frequency_mae_cm1", "frequency_max_cm1", "overlap_median",
                                                        "overlap_min", "force_rmse_ev_per_ang", "checks", "validated")}
    print(f"gate over the 5 atoms within 3 A: validated {gate['validated']}; "
          f"{', '.join(f'{k} {gate[k]:.3g}' for k in ('frequency_mae_cm1', 'frequency_max_cm1', 'overlap_median', 'force_rmse_ev_per_ang'))}")

    result["vCd0"] = defect_part(calculator)
    defect = result["vCd0"]
    print(f"v_Cd(0): force at the DFT geometry up to {defect['residual_force_max_ev_per_ang']:.3f} eV/A "
          f"({defect['residual_force_max_outside_5.1_ang_ev_per_ang']:.3f} outside 5.1 A); relaxing moves "
          f"atoms up to {defect['relaxation']['largest_move_ang']:.3f} A; dimer {defect['dimer_length_dft_ang']:.3f} -> "
          f"{defect['dimer_length_relaxed_ang']:.3f} A")
    args.output.write_text(json.dumps(result, indent=1, default=float))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
