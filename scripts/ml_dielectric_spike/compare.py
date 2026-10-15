#!/usr/bin/env python3
"""Compare a machine-learned dielectric model with DFT: Born charges, the
electronic dielectric tensor and atomic Raman tensors, on bulk CdTe and
v_Cd(0) (docs/notes/ml_dielectric_spike.md). A spike: no CLI, nothing in
the package depends on it.

The model is an ASE calculator whose results carry ``"becs"`` (N, 3, 3),
d(dipole)/dR in e, and ``"polarizability"`` (3, 3), the dimensionless
susceptibility chi = d(dipole)/d(field) / (V eps0), as MACE-Field's
``MACECalculator(model_type="MACEField")`` computes them
(mace/modules/extensions.py, release 1.0.2; the README's table gives
e/(V A), the unit of the training label before that division). From it:

- eps_inf = 1 + chi;
- d(eps)/du of an atom by central differences of eps over +/- u, the DFT
  runs' own displacement, as ``atomic_raman.py`` takes it from VASP.

Against DFT, each part only when its data is given, and said so otherwise:

- bulk CdTe Z* and eps_inf: tests/data/CdTe_bulk_IR (VASP 6.6.0 LEPSILON,
  Z* = +/-2.335, eps_inf = 8.72), always;
- bulk atomic Raman tensors: a finished ``spec ir setup --with-epsilon``
  (``--bulk-eps``, e.g. studies/2026-10-15_vCd0_atomic_raman/runs/bulk_eps);
- v_Cd(0) Z*: a finished IR calculation of the v_Cd(0) cell with its
  ``born_charges/`` (``--defect-born``);
- v_Cd(0) atomic Raman tensors: a finished ``--displace-within
  --with-epsilon`` run (``--defect-eps``).

    python compare.py --macefield MACEField-MH-0-omat-dielectric.model --head mp-dielectric \
        [--bulk-eps DIR] [--defect-born DIR] [--defect-eps DIR]
    python compare.py --model module:function ...      # any calculator with those results
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

BULK_IR = REPO / "tests" / "data" / "CdTe_bulk_IR"


def macefield(path: str, device: str = "cpu", head: str | None = None):
    """MACE-Field's ASE calculator at zero field. Its README passes
    ``model_path``; the calculator's argument is ``model_paths``. A
    multihead model needs ``head``: the MH-0 foundation model's Born
    charges and polarisabilities are its ``mp-dielectric`` head's."""
    from mace.calculators import MACECalculator

    extra = {"head": head} if head else {}
    return MACECalculator(model_paths=path, model_type="MACEField", electric_field=[0.0, 0.0, 0.0],
                          device=device, default_dtype="float64", **extra)


def respond(calculator, structure: Structure) -> tuple[np.ndarray, np.ndarray]:
    """``(Z*, eps_inf)`` of the model for ``structure``."""
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    atoms.get_potential_energy()
    becs = np.asarray(calculator.results["becs"], dtype=float).reshape(len(structure), 3, 3)
    chi = np.asarray(calculator.results["polarizability"], dtype=float).reshape(3, 3)
    return becs, np.eye(3) + chi


def model_tensors(calculator, structure: Structure, atoms, distance: float) -> np.ndarray:
    """d(eps)/du of ``atoms``, ``[k, beta, i, j]`` in 1/A, by central
    differences over +/- ``distance``."""
    out = np.zeros((len(atoms), 3, 3, 3))
    for k, atom in enumerate(atoms):
        for beta in range(3):
            eps = []
            for sign in (1.0, -1.0):
                moved = structure.copy()
                moved.translate_sites([atom], sign * distance * np.eye(3)[beta], frac_coords=False,
                                      to_unit_cell=False)
                eps.append(respond(calculator, moved)[1])
            out[k, beta] = (eps[0] - eps[1]) / (2.0 * distance)
    return out


def born_part(calculator, ir_dir: Path, structure: Structure, label: str, centre=None) -> dict:
    from doped_spectra import ir

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dft_z, dft_eps = ir.parse_born_charges(ir_dir)
    z, eps = respond(calculator, structure)
    if z.shape != dft_z.shape:
        raise ValueError(f"{label}: the model gives Z* for {len(z)} atoms, DFT for {len(dft_z)}")
    error = np.abs(z - dft_z).max(axis=(1, 2))
    record = {
        "label": label,
        "eps_inf": {"model": np.round(eps, 4).tolist(), "dft": np.round(dft_eps, 4).tolist(),
                    "relative": float(np.linalg.norm(eps - dft_eps) / np.linalg.norm(dft_eps))},
        "z_star_largest_error_e": float(error.max()),
        "z_star_median_error_e": float(np.median(error)),
        "z_star_model_sum_e": float(np.abs(z.sum(axis=0)).max()),
        "z_star_mean_trace": {
            el: {"model": float(np.mean([np.trace(z[i]) / 3 for i, s in enumerate(structure) if s.specie.symbol == el])),
                 "dft": float(np.mean([np.trace(dft_z[i]) / 3 for i, s in enumerate(structure) if s.specie.symbol == el]))}
            for el in sorted({s.specie.symbol for s in structure})
        },
    }
    if centre is not None:
        distance = np.array([structure.lattice.get_distance_and_image(centre, s.frac_coords)[0] for s in structure])
        near = distance < 3.0
        record["z_star_largest_error_within_3_ang_e"] = float(error[near].max()) if near.any() else None
    return record


def raman_part(calculator, eps_dir: Path, label: str) -> dict:
    from doped_spectra.atomic_raman import atomic_raman_tensors

    dft = atomic_raman_tensors(eps_dir)
    atoms = np.flatnonzero(dft.known)
    distance = float(dft.record.get("distance_ang", 0.01))
    ml = model_tensors(calculator, dft.structure, atoms, distance)
    reference = dft.tensors[atoms]
    per_atom = np.sqrt(((ml - reference) ** 2).sum(axis=(1, 2, 3))) / np.maximum(
        np.sqrt((reference**2).sum(axis=(1, 2, 3))), 1e-12)
    return {
        "label": label,
        "atoms": atoms.tolist(),
        "distance_ang": distance,
        "relative_error_median": float(np.median(per_atom)),
        "relative_error_largest": float(per_atom.max()),
        "atom_largest_error": int(atoms[int(per_atom.argmax())]),
        "dft_signal_to_noise": dft.record.get("signal_to_noise"),
    }


def compare(calculator, bulk_eps: Path | None = None, defect_born: Path | None = None,
            defect_eps: Path | None = None) -> dict:
    """Every part the data given allows; ``skipped`` names the rest."""
    import phonopy
    import yaml

    from doped_spectra.phonons import phonopy_to_pmg

    bulk = phonopy_to_pmg(phonopy.load(BULK_IR / "phonopy_disp.yaml", produce_fc=False, is_nac=False).supercell)
    result = {"bulk_born": born_part(calculator, BULK_IR, bulk, "bulk CdTe, 64 atoms")}
    skipped = []
    if bulk_eps:
        result["bulk_raman"] = raman_part(calculator, Path(bulk_eps), "bulk CdTe")
    else:
        skipped.append("bulk atomic Raman tensors (--bulk-eps)")
    if defect_born:
        defect_born = Path(defect_born)
        manifest = defect_born / "partial_hessian.yaml"
        if manifest.exists():
            provenance = yaml.safe_load(manifest.read_text())["provenance"]
            cell, centre = Structure.from_dict(provenance["structure"]), provenance["defect_frac_coords"]
        else:
            cell = phonopy_to_pmg(phonopy.load(defect_born / "phonopy_disp.yaml", produce_fc=False,
                                               is_nac=False).supercell)
            centre = None
        result["defect_born"] = born_part(calculator, defect_born, cell, "v_Cd(0)", centre)
    else:
        skipped.append("v_Cd(0) Born charges (--defect-born)")
    if defect_eps:
        result["defect_raman"] = raman_part(calculator, Path(defect_eps), "v_Cd(0)")
    else:
        skipped.append("v_Cd(0) atomic Raman tensors (--defect-eps)")
    result["skipped"] = skipped
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--macefield", help="A MACE-Field model file")
    source.add_argument("--model", help="module:function returning an ASE calculator with becs and polarizability")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--head", default=None, help="For a multihead MACE-Field model, e.g. mp-dielectric")
    parser.add_argument("--bulk-eps", type=Path, default=None)
    parser.add_argument("--defect-born", type=Path, default=None)
    parser.add_argument("--defect-eps", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("ml_dielectric_comparison.json"))
    args = parser.parse_args(argv)

    if args.macefield:
        calculator = macefield(args.macefield, args.device, args.head)
    else:
        module, function = args.model.split(":", 1)
        calculator = getattr(importlib.import_module(module), function)()
    result = compare(calculator, args.bulk_eps, args.defect_born, args.defect_eps)
    args.output.write_text(json.dumps(result, indent=1))

    born = result["bulk_born"]
    print(f"bulk CdTe: eps_inf {born['eps_inf']['model'][0][0]:.3f} against {born['eps_inf']['dft'][0][0]:.3f}; "
          f"Z* errors up to {born['z_star_largest_error_e']:.3f} e; model's Z* sum {born['z_star_model_sum_e']:.2e} e")
    for key in ("bulk_raman", "defect_raman"):
        if key in result:
            part = result[key]
            print(f"{part['label']}: d(eps)/du of {len(part['atoms'])} atoms, relative error median "
                  f"{part['relative_error_median']:.1%}, largest {part['relative_error_largest']:.1%}")
    if "defect_born" in result:
        part = result["defect_born"]
        print(f"v_Cd(0): Z* errors up to {part['z_star_largest_error_e']:.3f} e, median {part['z_star_median_error_e']:.3f} e")
    for item in result["skipped"]:
        print(f"not compared: {item}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
