#!/usr/bin/env python3
"""Extract a compact v_Cd(0) hybrid-Hessian fixture from the full
finite-displacement IR run, and the full run's own result to check it
against.

The full run (BlueBEAR, under the ``cdte_ir/`` tree) is 378 statics: every
one of the 63 atoms moved +/- 0.01 A along x, y and z, plus one LEPSILON.
Each static holds the forces on every atom, so the statics of the atoms
within ``--radius`` of the vacancy are exactly what ``spec ir setup
--displace-within`` would have run. This script copies those, trimmed to
what the parse reads, into a ``displace_within`` layout, and computes the
reference from all 378 with the package's own finite-displacement route.

Nothing is written into ``--fd-dir``: the reference is parsed through a
scratch directory of symlinks, so Phonopy's FORCE_SETS lands there.

Reads
-----
    <fd-dir>/phonopy_disp.yaml
    <fd-dir>/phonon_displacements/disp-*/vasprun.xml   (OUTCAR too, if there: timings)
    <fd-dir>/born_charges/{vasprun.xml or OUTCAR}

Writes, under ``--output`` (default ``tests/data/CdTe_vCd0_IR_near``)
---------------------------------------------------------------------
    partial_hessian.yaml          the displace_within dataset of the atoms within --radius
    phonon_displacements/disp-NNN/vasprun.xml.gz
                                  each kept static, trimmed to its generator, INCAR,
                                  positions, forces and energies, gzipped
    born_charges/vasprun.xml      the Born charges and eps_inf, at full printed precision
    born_charges/POSCAR           the undisplaced cell
    reference_full_fd.json        the full 378-static result: every mode, every IR
                                  intensity, the Te-Te dimer and its stretch mode
    provenance.yaml               source paths, SHA-256 of every original file used,
                                  VASP version and build, INCAR, k-mesh, timings

Usage
-----
    python extract_fixture.py --fd-dir /rds/projects/s/scanlodo-nexgenna/cdte_ir/pbe/v_Cd_0/_IR
    python extract_fixture.py --fd-dir DIR --radius 6.0 --output tests/data/CdTe_vCd0_IR_near

The vacancy's position comes from doped's
``get_defect_type_site_idxs_and_unrelaxed_structure`` against the bulk
cell in ``--bulk-dir`` (default: the 64-atom ``tests/data/CdTe_bulk_IR``);
``--defect-frac-coords`` overrides it.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from pymatgen.core import Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Poscar  # noqa: E402

from doped_spectra import ir  # noqa: E402
from doped_spectra._files import poscar_sha256  # noqa: E402
from doped_spectra.geometry import find_shortest_pair, sites_within  # noqa: E402
from doped_spectra.phonons import phonopy_to_pmg, rank_modes_by_character  # noqa: E402

AXES = "xyz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def block(text: str, tag: str) -> str:
    """The first ``<tag>...</tag>`` block of a vasprun.xml, verbatim."""
    match = re.search(rf"<{tag}[ >].*?</{tag}>", text, flags=re.S)
    if match is None:
        raise ValueError(f"no <{tag}> block")
    return match.group(0)


def last_calculation(text: str) -> str:
    start = text.rfind("<calculation>")
    end = text.find("</calculation>", start)
    if start < 0 or end < 0:
        raise ValueError("no complete <calculation> block: is the run finished?")
    return text[start:end + len("</calculation>")]


def trimmed_forces_vasprun(source: Path) -> str:
    """The original vasprun.xml cut down to what the parse reads and what
    provenance needs: the generator, the INCAR, and from the (single)
    ionic step its structure, forces and energies, all verbatim."""
    text = source.read_text(errors="replace")
    calculation = last_calculation(text)
    kept = [
        block(calculation, "structure"),
        re.search(r'<varray name="forces"\s*>.*?</varray>', calculation, flags=re.S).group(0),
    ]
    energies = re.findall(r"<energy>.*?</energy>", calculation, flags=re.S)
    if energies:
        kept.append(energies[-1])
    return "\n".join([
        '<?xml version="1.0" encoding="ISO-8859-1"?>',
        "<modeling>",
        block(text, "generator"),
        block(text, "incar"),
        "<calculation>",
        *kept,
        "</calculation>",
        "</modeling>",
        "",
    ])


def lepsilon_vasprun(born: np.ndarray, epsilon: np.ndarray, generator: str | None) -> str:
    """The Born charges and eps_inf in the vasprun.xml form ``ir`` reads.
    VASP prints them to 5 and 6 decimals in the OUTCAR and 8 in vasprun.xml,
    so 8 decimals lose nothing."""
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>"]
    if generator:
        lines.append(generator)
    lines += ["<calculation>", '<varray name="epsilon">']
    lines += [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in epsilon]
    lines += ["</varray>", '<array name="born_charges">']
    for atom in born:
        lines += ["<set>", *[f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in atom], "</set>"]
    lines += ["</array>", "</calculation>", "</modeling>", ""]
    return "\n".join(lines)


def displacement_table(dataset: dict) -> tuple[dict, float]:
    """``{(atom, axis, sign): index}`` and the displacement length, or a
    refusal if the set is not +/- d along Cartesian x, y and z for every
    atom (the layout the hybrid Hessian reads)."""
    table, lengths = {}, []
    for k, entry in enumerate(dataset["first_atoms"]):
        vector = np.asarray(entry["displacement"], dtype=float)
        nonzero = np.flatnonzero(np.abs(vector) > 1e-8)
        if len(nonzero) != 1:
            raise ValueError(
                f"displacement {k + 1} of atom {entry['number']} is {vector.tolist()}, not along "
                "one Cartesian axis: this run cannot be read as +/- x, y, z rows"
            )
        axis = int(nonzero[0])
        table[(int(entry["number"]), axis, int(np.sign(vector[axis])))] = k
        lengths.append(abs(vector[axis]))
    if np.ptp(lengths) > 1e-8:
        raise ValueError(f"displacements of different lengths: {sorted(set(np.round(lengths, 8)))}")
    return table, float(lengths[0])


def outcar_timing(path: Path) -> dict | None:
    """Wall time, cores and core-hours from an OUTCAR, if it is there."""
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
    ranks = re.search(r"running\s+(\d+)\s+mpi-ranks,\s+with\s+(\d+)\s+threads/rank", text)
    elapsed = re.search(r"Elapsed time \(sec\):\s+([\d.]+)", text)
    if not (ranks and elapsed):
        return None
    cores = int(ranks.group(1)) * int(ranks.group(2))
    seconds = float(elapsed.group(1))
    return {"cores": cores, "elapsed_s": seconds, "core_h": cores * seconds / 3600.0,
            "scf_steps": text.count("LOOP:")}


def defect_centre(structure: Structure, bulk_dir: Path) -> tuple[list[float], str]:
    """The vacancy's position from doped, against the bulk cell."""
    import phonopy
    from doped.utils.parsing import get_defect_type_site_idxs_and_unrelaxed_structure

    from doped_spectra.hessian import supercell_matrix

    bulk = phonopy_to_pmg(phonopy.load(bulk_dir / "phonopy_disp.yaml", produce_fc=False, is_nac=False).supercell)
    matrix = supercell_matrix(structure.lattice, bulk.lattice)
    if np.abs(matrix - np.eye(3, dtype=int)).max():
        raise ValueError(f"{bulk_dir} is not the cell the defect was built from: M = {matrix.tolist()}")
    defect_type, bulk_index, _, _ = get_defect_type_site_idxs_and_unrelaxed_structure(bulk, structure)
    if defect_type != "vacancy":
        raise ValueError(f"doped calls this defect a {defect_type}, not a vacancy")
    return [float(c) for c in bulk[bulk_index].frac_coords], (
        f"doped get_defect_type_site_idxs_and_unrelaxed_structure against {bulk_dir}: "
        f"the missing {bulk[bulk_index].specie} at bulk site {bulk_index}"
    )


def full_reference(fd_dir: Path, structure: Structure) -> dict:
    """Every mode and IR intensity of the full run, through the package's
    own finite-displacement route, parsed in a scratch directory of
    symlinks so that nothing is written into ``fd_dir``."""
    from doped_spectra.ir import ir_spectrum_from_arrays

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for name in ("phonopy_disp.yaml", "phonon_displacements", "born_charges"):
            os.symlink((fd_dir / name).resolve(), scratch / name)
        freqs, eig, provenance = ir.gamma_modes(scratch)
        spectrum = ir.gamma_point_ir_spectrum(scratch)
    born, epsilon = ir.parse_born_charges(fd_dir)
    every = ir_spectrum_from_arrays(freqs, eig, born, drop_below_cm1=-1e9)
    i, j, distance = find_shortest_pair(structure, species="Te")
    table = rank_modes_by_character(freqs, eig, structure, [i, j])
    return {
        "mode_source": provenance["mode_source"],
        "n_statics": provenance.get("n_displacement_calcs"),
        "frequencies_cm1": [float(f) for f in freqs],
        "ir_intensities_every_mode": [float(x) for x in every.intensities],
        "ir_spectrum": {"positions_cm1": spectrum.positions.tolist(),
                        "intensities": spectrum.intensities.tolist(),
                        "drop_below_cm1": 5.0},
        "epsilon_electronic": np.asarray(epsilon).tolist(),
        "born_charge_sum": spectrum.metadata["born_charge_sum"],
        "dimer": {"atoms": [int(i), int(j)], "distance_ang": float(distance),
                  "modes_by_weight": [
                      {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
                      for row in table[:5]
                  ]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fd-dir", required=True, type=Path, help="The full finite-displacement IR root")
    parser.add_argument("--radius", type=float, default=6.0, help="Keep the statics of the atoms within this many Angstrom of the vacancy")
    parser.add_argument("--output", type=Path, default=REPO / "tests" / "data" / "CdTe_vCd0_IR_near")
    parser.add_argument("--bulk-dir", type=Path, default=REPO / "tests" / "data" / "CdTe_bulk_IR")
    parser.add_argument("--defect-frac-coords", type=float, nargs=3, default=None)
    parser.add_argument("--force", action="store_true", help="Replace an existing --output")
    args = parser.parse_args()

    import phonopy
    from phonopy.interface.vasp import parse_set_of_forces

    fd_dir = args.fd_dir.resolve()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        sys.exit(f"{args.output} exists and is not empty; pass --force to replace it")

    phonon = phonopy.load(fd_dir / "phonopy_disp.yaml", produce_fc=False, is_nac=False)
    structure = phonopy_to_pmg(phonon.supercell)
    table, distance = displacement_table(phonon.dataset)
    disp_dirs = sorted((fd_dir / "phonon_displacements").glob("disp-*"))
    if len(disp_dirs) != len(phonon.dataset["first_atoms"]):
        sys.exit(f"{len(disp_dirs)} disp-* directories for {len(phonon.dataset['first_atoms'])} displacements")
    missing = [(a, AXES[x], s) for a in range(len(structure)) for x in range(3) for s in (1, -1)
               if (a, x, s) not in table]
    print(f"{len(structure)} atoms, {len(disp_dirs)} statics, d = {distance} A; "
          f"{len(missing)} (atom, axis, sign) missing")

    if args.defect_frac_coords is not None:
        centre, centre_source = list(args.defect_frac_coords), "--defect-frac-coords"
    else:
        centre, centre_source = defect_centre(structure, args.bulk_dir)
    atoms = sites_within(structure, centre, args.radius)
    absent = [(a, x, s) for (a, x, s) in missing if a in atoms]
    if absent:
        sys.exit(f"the full run lacks these displacements of atoms within {args.radius} A: {absent}")
    print(f"vacancy at {np.round(centre, 4).tolist()} ({centre_source}); "
          f"{len(atoms)} atoms within {args.radius} A -> {6 * len(atoms)} statics kept")

    vaspruns = [d / "vasprun.xml" for d in disp_dirs]
    parsed = parse_set_of_forces(len(structure), vaspruns, verbose=False)
    if not parsed:
        sys.exit("Phonopy could not read the forces of every static")

    print("computing the full finite-displacement reference ...")
    reference = full_reference(fd_dir, structure)

    out = args.output
    (out / "phonon_displacements").mkdir(parents=True, exist_ok=True)
    (out / "born_charges").mkdir(exist_ok=True)
    displacements, originals = [], {}
    for atom in atoms:
        for axis in range(3):
            for sign in (1, -1):
                source = vaspruns[table[(atom, axis, sign)]]
                name = f"disp-{len(displacements) + 1:03d}"
                target = out / "phonon_displacements" / name
                target.mkdir(exist_ok=True)
                with gzip.open(target / "vasprun.xml.gz", "wt", encoding="ISO-8859-1") as handle:
                    handle.write(trimmed_forces_vasprun(source))
                displacements.append({"dir": f"phonon_displacements/{name}", "atom": int(atom),
                                      "axis": AXES[axis], "sign": sign})
                originals[f"phonon_displacements/{name}"] = {
                    "source": str(source), "sha256": sha256(source)}

    born, epsilon = ir.parse_born_charges(fd_dir)
    born_source = next(p for p in (fd_dir / "born_charges" / "vasprun.xml", fd_dir / "born_charges" / "OUTCAR") if p.exists())
    first_text = vaspruns[0].read_text(errors="replace")
    (out / "born_charges" / "vasprun.xml").write_text(lepsilon_vasprun(born, epsilon, block(first_text, "generator")))
    Poscar(structure).write_file(out / "born_charges" / "POSCAR")

    import yaml

    with open(out / "partial_hessian.yaml", "w") as handle:
        yaml.safe_dump({
            "schema_version": 1,
            "provenance": {
                "generated_by": "scripts/vCd0_hybrid_hessian/extract_fixture.py, from a full finite-displacement run",
                "displace_within_ang": float(args.radius),
                "defect_frac_coords": [float(c) for c in centre],
                "distance_ang": distance,
                "displaced_atoms": [int(a) for a in atoms],
                "note": ir.PARTIAL_HESSIAN_NOTE,
                "poscar_sha256": poscar_sha256(structure),
                "structure": json.loads(structure.to_json()),
            },
            "displacements": displacements,
        }, handle, sort_keys=False)

    reference["poscar_sha256"] = poscar_sha256(structure)
    (out / "reference_full_fd.json").write_text(json.dumps(reference, indent=1))

    timings = [t for t in (outcar_timing(d / "OUTCAR") for d in disp_dirs) if t]
    born_timing = outcar_timing(fd_dir / "born_charges" / "OUTCAR")
    generator = re.findall(r'<i name="(\w+)" type="string">([^<]*)</i>', block(first_text, "generator"))
    kpoints = disp_dirs[0] / "KPOINTS"
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    core_h = [t["core_h"] for t in timings]
    with open(out / "provenance.yaml", "w") as handle:
        yaml.safe_dump({
            "extracted": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "extracted_by": f"scripts/vCd0_hybrid_hessian/extract_fixture.py at commit {commit}",
            "source": str(fd_dir),
            "vasp": {k: v.strip() for k, v in generator},
            "incar_displacements": dict(re.findall(r'name="(\w+)">\s*([^<]*?)\s*</i>', block(first_text, "incar"))),
            "kpoints_displacements": kpoints.read_text() if kpoints.exists() else None,
            "phonopy_disp_yaml_sha256": sha256(fd_dir / "phonopy_disp.yaml"),
            "born_charges_source": {"path": str(born_source), "sha256": sha256(born_source)},
            "vacancy": {"frac_coords": centre, "from": centre_source},
            "radius_ang": float(args.radius),
            "statics_kept": originals,
            "timing_per_static": (
                {"n": len(core_h), "core_h_median": float(np.median(core_h)),
                 "core_h_min": float(min(core_h)), "core_h_max": float(max(core_h)),
                 "cores": sorted({t["cores"] for t in timings})}
                if core_h else "no OUTCARs next to the vasprun.xml files"
            ),
            "timing_born_charges": born_timing,
        }, handle, sort_keys=False)

    dimer = reference["dimer"]["modes_by_weight"][0]
    print(f"wrote {out}: dimer {reference['dimer']['atoms']} at {reference['dimer']['distance_ang']:.3f} A, "
          f"its mode at {dimer['frequency_cm1']:.2f} cm^-1 (weight {dimer['weight']:.3f}, "
          f"stretch {dimer['stretch']:.3f})")
    if core_h:
        print(f"per static: {np.median(core_h):.2f} core-h (median of {len(core_h)})")


if __name__ == "__main__":
    main()
