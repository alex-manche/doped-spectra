"""Make the three NFPP IR local-mode runs submittable, on BlueBEAR.

The runs in ``michael_archive/pyrophosphate/spectra/irloc_*`` were written
by ``spec ir setup`` on 2026-10-12 and never ran: job 57249975 was cancelled
in the queue. They also cannot run as they stand, for two reasons this
script fixes and one it refuses to paper over (README.md).

What it does
------------
1. **Identifies each run's source relaxation by geometry, not by name.**
   ``doped_provenance.yaml`` records the *values* ``spec ir setup``
   propagated but no source path, and four candidate directories exist per
   defect (``Defect_calcs``, ``_final``, ``_fm``, ``_nupup``). So the
   undisplaced cell is matched against every candidate's CONTCAR and the
   closest one wins, with the match distance recorded as evidence. A tie or
   a poor best match is an error, not a guess.
2. **Copies the displacement inputs into this folder's own ``runs/``.**
   ``michael_archive`` is left strictly read-only: every new file this work
   produces lands here instead, which is also where the rest of
   ``studies/`` puts its output.
3. **Writes a Born-charge donor run at the neutral electron count.** The
   prepared ``born_charges/`` is ``LEPSILON`` at ``NELECT = 1300``, the
   *charged* (+1) count -- the jellium problem ``ir.py`` and
   ``from_doped.CHARGED_CELL_UNSUPPORTED`` refuse, whose own recommended
   route is this cell's POSCAR with NELECT at the neutral count, single
   point, no relaxation. ``ir.gamma_point_ir_spectrum(born_from=...)`` then
   takes the modes from the charged cell and Z* from the donor. The neutral
   count comes from ``vasp_electrons.neutral_nelect`` against the source
   relaxation's own POTCAR, not from arithmetic on the charge.

The INCARs are copied unchanged. ``spec ir setup`` already wrote them with
LDAUPRINT = 0, the propagated U/ENCUT/ISPIN/MAGMOM/NUPDOWN and NELECT, and
Gamma-only KPOINTS matching the relaxations -- so there is nothing to
rewrite, and VASP's input stays byte-identical to what the package
produced.

Run it on BlueBEAR, from this folder, in the ``toolbox`` env:

    python prepare.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml
from pymatgen.core import Structure

ARCHIVE = Path("/rds/projects/s/scanlodo-nexgenna/michael_archive/pyrophosphate")

#: The POTCAR library on BlueBEAR, a folder per variant (346 of them).
#: POTCAR_SOURCE overrides it, as in the other studies job scripts.
POTCAR_LIBRARY = Path("/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54")

#: Element -> the variant NFPP production actually uses. This map is the
#: whole reason the POTCAR is not built from POSCAR line 6 directly, the way
#: the other job scripts here do it: line 6 holds bare element names
#: (``Na Nb Fe P O``), and the library is keyed by *variant*, so a bare
#: lookup would quietly take ``Na`` and ``Nb`` instead of ``Na_pv`` and
#: ``Nb_sv`` -- different pseudopotentials, and the existing TITEL check
#: strips the ``_pv``/``_sv`` suffix before comparing, so it would not
#: notice. Note Fe is plain ``Fe``, not ``Fe_pv``: that is what separates
#: the defect POTCAR family from the bulk DFPT one (README.md).
POTCAR_VARIANTS = {
    "Na": "Na_pv", "Ti": "Ti_sv", "Nb": "Nb_sv", "Mo": "Mo_sv",
    "Fe": "Fe", "P": "P", "O": "O",
}

#: The exact TITEL each variant must carry, read from the library on
#: 2026-10-21 and matching the production relaxations' POTCARs. Dates
#: included deliberately: a library holding a different revision of the
#: same variant is a different pseudopotential.
EXPECTED_TITELS = {
    "Na_pv": "PAW_PBE Na_pv 19Sep2006",
    "Ti_sv": "PAW_PBE Ti_sv 26Sep2005",
    "Nb_sv": "PAW_PBE Nb_sv 25May2007",
    "Mo_sv": "PAW_PBE Mo_sv 02Feb2006",
    "Fe": "PAW_PBE Fe 06Sep2000",
    "P": "PAW_PBE P 06Sep2000",
    "O": "PAW_PBE O 08Apr2002",
}

#: dopant -> the irloc directory written by ``spec ir setup``.
IRLOC = {
    "Ti": "irloc_Ti_Fe_C1_O2.04_+1",
    "Nb": "irloc_Nb_Fe_C1_O2.05O2.18_+1",
    "Mo": "irloc_Mo_Fe_C1_O2.04_+1",
}

#: How close a candidate CONTCAR has to be to the undisplaced cell to be
#: called its source, in Angstrom. ``spec ir setup`` takes the geometry
#: straight from the entry, so the match should be exact to the precision
#: VASP wrote the file in; 0.01 A is loose enough for that round trip and
#: far tighter than the gap between two different relaxations of the same
#: defect (a ShakeNBreak distortion moves atoms by tenths of an Angstrom).
MATCH_TOLERANCE_ANG = 0.01


def _incar(path: Path) -> dict:
    from pymatgen.io.vasp.inputs import Incar

    return dict(Incar.from_file(path))


def _largest_distance(a: Structure, b: Structure) -> float:
    """The largest min-image distance between corresponding atoms, in A.

    Corresponding, so the species sequences must already agree -- which is
    checked before this is called, since two cells of the same composition
    in a different order would otherwise give a meaningless number.
    """
    delta = b.frac_coords - a.frac_coords
    delta -= np.rint(delta)
    return float(np.linalg.norm(delta @ a.lattice.matrix, axis=1).max())


#: Tags a candidate relaxation must agree with the IR run on to be its
#: source. Geometry alone is not enough: the SnB trees hold several
#: relaxations of the *same* defect at different magnetic states
#: (``_fm``, ``_nupfm``, ``_nupup``), and for Nb the ``_nupup`` one sits
#: 0.012 A from the IR cell -- geometrically plausible, physically a
#: different state at NUPDOWN 94 against 90. The brief's rule is one
#: magnetic configuration per model and a moment check on every frame; this
#: is that rule applied at the point the input is chosen.
MATCHED_TAGS = ("NELECT", "ENCUT", "ISPIN", "NUPDOWN")

#: When several candidates agree on geometry *and* every matched tag *and*
#: have a byte-identical POTCAR, they are the same calculation under
#: different names (``Defect_calcs_final`` is a promoted copy of
#: ``Defect_calcs_nupfm`` for Nb and Mo). The tie is then benign and
#: resolved by this order, with the alternatives recorded either way.
PREFERRED = ("Defect_calcs_final", "Defect_calcs_nupfm", "Defect_calcs")


def _with_nelect(text: str, nelect: float) -> str:
    """``text`` with only its NELECT line changed.

    A textual edit, not a parse-and-rewrite, for a reason worth stating:
    round-tripping this INCAR through ``pymatgen``'s ``Incar`` and writing
    the dict back expands ``MAGMOM = 32*0.0 1*0.6 23*4.0 152*0.0`` into a
    208-element Python list and emits it as ``MAGMOM = [0.0, 0.0, ...]``.
    pymatgen reads that back happily; **VASP does not parse brackets and
    commas**, so all three donor runs would have failed on a malformed
    INCAR. Editing the one line keeps everything ``spec ir setup`` wrote
    byte-identical, which is also what we want on principle.
    """
    import re

    patched, count = re.subn(r"(?m)^(\s*NELECT\s*=\s*).*$", rf"\g<1>{nelect}", text)
    if count != 1:
        raise ValueError(f"expected exactly one NELECT line to patch, found {count}")
    return patched


def _titels(text: str) -> list[str]:
    return [" ".join(line.split()[2:5]) for line in text.splitlines() if "TITEL" in line]


def _build_potcar(structure: Structure, destination: Path, library: Path) -> list[str]:
    """Concatenate the production variants, in the POSCAR's species order.

    Built here, on BlueBEAR, from the library, and never moved off it --
    the arrangement every other job script in ``studies/`` uses. The
    species order is the structure's own, so Mo (third in its cell) and
    Ti/Nb (second in theirs) need no special case.
    """
    order, seen = [], set()
    for site in structure:
        symbol = site.specie.symbol
        if symbol not in seen:
            seen.add(symbol)
            order.append(symbol)

    unknown = [s for s in order if s not in POTCAR_VARIANTS]
    if unknown:
        raise ValueError(
            f"no production POTCAR variant recorded for {unknown}; add it to POTCAR_VARIANTS "
            "with the TITEL the production relaxations use"
        )

    blocks, titels = [], []
    for symbol in order:
        variant = POTCAR_VARIANTS[symbol]
        path = library / variant / "POTCAR"
        if not path.exists():
            raise FileNotFoundError(f"no {variant}/POTCAR in {library}")
        text = path.read_text(errors="replace")
        found = _titels(text)
        if found[:1] != [EXPECTED_TITELS[variant]]:
            raise ValueError(
                f"{path} is {found[:1]}, not the expected {EXPECTED_TITELS[variant]!r}. A "
                "different revision of the same variant is a different pseudopotential."
            )
        blocks.append(text)
        titels.extend(found)

    destination.write_text("".join(blocks))
    return titels


def _tag_disagreements(incar: dict, source_incar: dict) -> dict:
    differ = {}
    for tag in MATCHED_TAGS:
        here, there = incar.get(tag), source_incar.get(tag)
        if here is None or there is None:
            differ[tag] = {"ir_run": here, "relaxation": there}
        elif abs(float(here) - float(there)) > 1e-6:
            differ[tag] = {"ir_run": float(here), "relaxation": float(there)}
    return differ


def _find_source(dopant: str, defect: str, undisplaced: Structure, incar: dict) -> dict:
    """The relaxation ``spec ir setup`` took this cell from: the candidate
    that agrees on geometry *and* on charge, cutoff and magnetic state."""
    import hashlib

    candidates = sorted((ARCHIVE / dopant / dopant / "SnB").glob(f"**/{defect}/CONTCAR"))
    if not candidates:
        raise FileNotFoundError(f"no CONTCAR for {defect} under {ARCHIVE / dopant / dopant / 'SnB'}")

    matches, rejected = [], []
    for contcar in candidates:
        run = contcar.parent
        if not (run / "POTCAR").exists() or not (run / "INCAR").exists():
            rejected.append((str(run), "no POTCAR or no INCAR"))
            continue
        relaxed = Structure.from_file(contcar)
        if [s.specie.symbol for s in relaxed] != [s.specie.symbol for s in undisplaced]:
            rejected.append((str(run), "a different cell or atom order"))
            continue
        distance = _largest_distance(undisplaced, relaxed)
        differ = _tag_disagreements(incar, _incar(run / "INCAR"))
        if distance > MATCH_TOLERANCE_ANG:
            rejected.append((str(run), f"{distance:.4f} A away"))
        elif differ:
            rejected.append((str(run), f"same geometry, different {', '.join(differ)}: {differ}"))
        else:
            matches.append((distance, run, hashlib.sha256((run / "POTCAR").read_bytes()).hexdigest()))

    if not matches:
        shown = "; ".join(f"{p} ({why})" for p, why in rejected[:5])
        raise ValueError(
            f"{defect}: none of {len(candidates)} candidate relaxations matches this IR run on "
            f"both geometry (within {MATCH_TOLERANCE_ANG} A) and {', '.join(MATCHED_TAGS)}. "
            f"Rejected: {shown}"
        )

    potcars = {sha for _, _, sha in matches}
    if len(potcars) > 1:
        shown = "; ".join(f"{p} (POTCAR {sha[:8]})" for _, p, sha in matches)
        raise ValueError(
            f"{defect}: {len(matches)} relaxations match on geometry and physics but have "
            f"different POTCARs, so which pseudopotential set this run belongs to is not "
            f"established: {shown}"
        )
    # One calculation, possibly under several names: take the preferred one.
    matches.sort(key=lambda m: (next((i for i, name in enumerate(PREFERRED)
                                      if name in m[1].parts), len(PREFERRED)), m[0]))
    distance, source, _ = matches[0]
    return {
        "relaxation": str(source),
        "match_distance_ang": distance,
        "candidates_considered": len(candidates),
        "also_matched": [str(p) for _, p, _ in matches[1:]] or None,
        "rejected": [f"{p}: {why}" for p, why in rejected] or None,
        "matched_on": list(MATCHED_TAGS),
        "potcar_titles": _titels((source / "POTCAR").read_text(errors="replace")),
    }


def prepare(output: Path, only: list[str] | None = None) -> dict:
    from doped_spectra.vasp_electrons import neutral_nelect

    runs = output / "runs"
    lines, record = [], {}
    for dopant, folder in IRLOC.items():
        if only and dopant not in only:
            continue
        irloc = ARCHIVE / "spectra" / folder
        defect = folder[len("irloc_"):]
        undisplaced = Structure.from_file(irloc / "born_charges" / "POSCAR")
        born_incar = _incar(irloc / "born_charges" / "INCAR")
        source = _find_source(dopant, defect, undisplaced, born_incar)
        relaxation = Path(source["relaxation"])

        # One POTCAR per dopant, built from the library and then checked
        # against the production relaxation's own. Building it from the
        # library is this project's convention; checking it against
        # production is what makes the convention safe, since the two could
        # agree on variant names and differ on revision. 129 runs share
        # these three files rather than rebuilding one each.
        potcar = runs / dopant / "POTCAR"
        potcar.parent.mkdir(parents=True, exist_ok=True)
        built = _build_potcar(undisplaced, potcar, POTCAR_LIBRARY)
        produced = _titels((relaxation / "POTCAR").read_text(errors="replace"))
        if built != produced:
            potcar.unlink()
            raise ValueError(
                f"{dopant}: the POTCAR built from {POTCAR_LIBRARY} is {built}, and the "
                f"production relaxation {relaxation} used {produced}. These runs have to be "
                "in the same pseudopotential family as the geometry and energetics they "
                "belong to."
            )

        # The manifests, so the copy is a *parseable* IR calculation and not
        # just a pile of inputs. `partial_hessian.yaml` is the one that
        # matters: without it `ir.is_partial_hessian_directory` does not
        # recognise the directory at all and `spec ir parse` refuses it. It
        # names its displacement directories relatively
        # ("phonon_displacements/disp-001"), so it travels with the copy
        # unchanged; none of the three holds an absolute path.
        for name in ("partial_hessian.yaml", "ir_manifest.yaml", "doped_provenance.yaml"):
            source_yaml = irloc / name
            if source_yaml.exists():
                shutil.copy(source_yaml, runs / dopant / name)

        # The displacement statics: inputs copied, nothing rewritten.
        displacements = sorted((irloc / "phonon_displacements").glob("disp-*"))
        if not displacements:
            raise FileNotFoundError(f"{irloc} has no phonon_displacements/disp-*")
        for displacement in displacements:
            target = runs / dopant / "phonon_displacements" / displacement.name
            target.mkdir(parents=True, exist_ok=True)
            for name in ("INCAR", "KPOINTS", "POSCAR"):
                # Never overwrite an input that is already there: this has to
                # be safe to re-run against a live Slurm array, and VASP reads
                # its INCAR and POSCAR from the directory it is running in.
                # The content is identical anyway -- it comes from the same
                # source -- so there is nothing to gain by rewriting it.
                if not (target / name).exists():
                    shutil.copy(displacement / name, target / name)
            lines.append(f"{target.relative_to(output)}\t{potcar.relative_to(output)}")

        # The Born-charge donor: this cell, at the neutral electron count.
        neutral = neutral_nelect(undisplaced, potcar)
        donor = runs / dopant / "born_from"
        donor.mkdir(parents=True, exist_ok=True)
        shutil.copy(irloc / "born_charges" / "POSCAR", donor / "POSCAR")
        shutil.copy(irloc / "born_charges" / "KPOINTS", donor / "KPOINTS")
        charged = float(born_incar["NELECT"])
        (donor / "INCAR").write_text(
            _with_nelect((irloc / "born_charges" / "INCAR").read_text(), neutral)
        )
        lines.append(f"{donor.relative_to(output)}\t{potcar.relative_to(output)}")

        record[dopant] = {
            "defect": defect,
            "irloc": str(irloc),
            "displacements": len(displacements),
            "charge_from_nelect": neutral - charged,
            "nelect": {"displacements": charged, "born_from_donor": neutral},
            "born_from_note": (
                "the prepared born_charges/ is LEPSILON at the charged count, which is the "
                "jellium problem ir.py refuses; this donor is the same cell at the neutral "
                "count, which is what born_from= expects"
            ),
            **source,
        }

    (output / "dirs.txt").write_text("\n".join(lines) + "\n")
    (output / "sources.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--dopant", action="append", dest="only",
                        choices=sorted(IRLOC), help="prepare one dopant only (repeatable)")
    args = parser.parse_args()

    record = prepare(args.output, args.only)
    for dopant, entry in record.items():
        print(f"{dopant}: {entry['displacements']} displacements + 1 Born-charge donor")
        print(f"  source      {entry['relaxation']}")
        print(f"  matched to  {entry['match_distance_ang']:.5f} A "
              f"(of {entry['candidates_considered']} candidates)")
        print(f"  NELECT      {entry['nelect']['displacements']} charged, "
              f"{entry['nelect']['born_from_donor']} neutral donor "
              f"(charge {entry['charge_from_nelect']:+.0f})")
        print(f"  POTCAR      {', '.join(entry['potcar_titles'])}")
    total = sum(e["displacements"] + 1 for e in record.values())
    print(f"\ndirs.txt: {total} runs. Submit with "
          f"sbatch --array=1-{total} job.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
