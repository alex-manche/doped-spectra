"""Shared by prepare.py (login node), make_xps.py (compute node) and
dryrun.py: the settings, written once.

Nothing here is from memory. The physics tags are the NFPP tier-1 XPS runs'
(``../2026-10-23_nfpp_tier1`` in the nfpp clone, ``runs/xps/*/INCAR``, read
2026-12-03) and are listed in README.md next to the file they were read
from. INCARs are written as text: a pymatgen ``Incar`` round trip turns
MAGMOM into a bracketed list VASP cannot read.
"""

from __future__ import annotations

import gzip
import math
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

#: Element -> POTCAR variant, explicit. Never taken from POSCAR line 6 (bare
#: element names: that would quietly pick Na/Nb/Mo/Ti instead of Na_pv, Nb_sv,
#: Mo_sv, Ti_sv). Fe is plain Fe (06Sep2000), the defect family, never Fe_pv.
POTCAR_VARIANTS = {
    "Li": "Li_sv", "Na": "Na_pv", "Ti": "Ti_sv", "Nb": "Nb_sv", "Mo": "Mo_sv",
    "Fe": "Fe", "P": "P", "O": "O",
}
#: The TITEL each variant must carry, dates included (a new revision of a
#: variant is another pseudopotential). Na_pv, Ti_sv, Nb_sv, Mo_sv, Fe, P, O are
#: NFPP's (studies/2026-10-21_nfpp_irloc: README and prepare.py, checked
#: against the production relaxations there). Li_sv is not in NFPP: it is
#: the PBE.54 library's, so it can only be checked against the library.
EXPECTED_TITELS = {
    "Li_sv": "PAW_PBE Li_sv 10Sep2004",
    "Na_pv": "PAW_PBE Na_pv 19Sep2006",
    "Ti_sv": "PAW_PBE Ti_sv 26Sep2005",
    "Nb_sv": "PAW_PBE Nb_sv 25May2007",
    "Mo_sv": "PAW_PBE Mo_sv 02Feb2006",
    "Fe": "PAW_PBE Fe 06Sep2000",
    "P": "PAW_PBE P 06Sep2000",
    "O": "PAW_PBE O 08Apr2002",
}
NFPP_ELEMENTS = ("Na", "Ti", "Nb", "Mo", "Fe", "P", "O")
POTCAR_LIBRARY = Path("/rds/homes/m/manchea/POT/PBE/potpaw_PBE.54")
ARCHIVE = Path("/rds/projects/s/scanlodo-nexgenna/michael_archive/pyrophosphate")
#: Production relaxations whose POTCARs the NFPP defect cells ran with (the
#: matched source relaxations of studies/2026-10-21_nfpp_irloc), plus the
#: bulk supercell: between them every NFPP element. Read-only.
PRODUCTION_POTCARS = {
    "Ti": "Ti/Ti/SnB/Defect_calcs_nupfm/Ti_Fe_C1_O2.04_+1",
    "Nb": "Nb/Nb/SnB/Defects/Defect_calcs_final/Nb_Fe_C1_O2.04_+1",
    "Mo": "Mo/Mo/SnB/Defect_calcs_final/Mo_Fe_C1_O2.04_+1",
    "bulk": "Host/bulk_supercell_v66",
}

#: Hubbard U (eV, Dudarev) by element, on d: NFPP's (Fe 4.0, dopant 2.0).
HUBBARD_U = {"Fe": 4.0, "Ti": 2.0, "Nb": 2.0, "Mo": 2.0}

#: k-mesh rule: Gamma-centred, N_i = max(1, int(L |b_i| + 0.5)) with |b_i|
#: the reciprocal-lattice vector length (no 2 pi), L in Angstrom, as VASP's
#: automatic length mode. NFPP is Gamma-only on a 18 x 10.6 x 13 A cell, i.e.
#: N a = 13-18 A; L = 25 A is denser than that, which a metal needs.
KMESH_LENGTH = 25.0
KPAR = 8

#: Physics, as the NFPP XPS INCARs have it (tier-1, runs/xps/*/INCAR).
PHYSICS = [
    ("GGA", "PE"),
    ("PREC", "Accurate"),
    ("ENCUT", "400.0"),
    ("ISPIN", "2"),
    ("LASPH", "True"),
    ("LMAXMIX", "4"),
    ("LREAL", "False"),
    ("ADDGRID", "True"),
    ("ISMEAR", "0"),
    ("SIGMA", "0.05"),
]
#: The SCF recipe the NFPP campaign converged with (tier-1 generate.py RECIPE).
RECIPE = {"ALGO": "All", "EDIFF": "1e-06", "SIGMA": "0.05", "NELM": "500"}

RELAX_TAGS = [("IBRION", "2"), ("ISIF", "3"), ("NSW", "300"), ("EDIFFG", "-0.01"),
              ("LWAVE", "False"), ("LCHARG", "False")]


def compounds(path: Path = HERE / "compounds.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def read_poscar(path: Path) -> dict:
    """Species, counts and lattice of a VASP 5 POSCAR/CONTCAR."""
    lines = Path(path).read_text().splitlines()
    scale = float(lines[1].split()[0])
    lattice = [[float(x) * scale for x in lines[2 + i].split()[:3]] for i in range(3)]
    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    if not all(s.isalpha() for s in species):
        raise ValueError(f"{path}: line 6 is not a species line (VASP 5 format needed)")
    return {"species": species, "counts": counts, "lattice": lattice, "natoms": sum(counts)}


def kmesh(lattice, length: float = KMESH_LENGTH) -> list[int]:
    """Gamma-centred mesh from the reciprocal-lattice vector lengths."""
    a = lattice
    det = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
           - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
           + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))

    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

    b = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])]
    return [max(1, int(length * math.sqrt(sum(x * x for x in v)) / abs(det) + 0.5)) for v in b]


def kpoints_text(mesh: list[int]) -> str:
    return "Automatic kpoint scheme\n0\nGamma\n" + " ".join(map(str, mesh)) + "\n"


def magmom(compound: dict, info: dict) -> str:
    """FM seed per species, in POSCAR order, as VASP's n*value text."""
    return " ".join(f"{n}*{float(compound['magmom'].get(el, 0.0))}" for el, n in zip(info["species"], info["counts"]))


def ldau_lines(info: dict) -> list[tuple[str, str]]:
    sp = info["species"]
    return [
        ("LDAU", "True"), ("LDAUTYPE", "2"),
        ("LDAUL", " ".join("2" if el in HUBBARD_U else "-1" for el in sp)),
        ("LDAUU", " ".join(str(HUBBARD_U.get(el, 0.0)) for el in sp)),
        ("LDAUJ", " ".join("0.0" for _ in sp)),
        ("LDAUPRINT", "0"),
    ]


def incar_text(name: str, compound: dict, info: dict, stage: str) -> str:
    """The INCAR of one stage, textually. 'relax' is ISIF 3 at the NFPP physics
    and the campaign's SCF recipe; the XPS stage is written by 'spec xps setup'
    (make_xps.py) and not here."""
    if stage != "relax":
        raise ValueError(stage)
    tags = [("SYSTEM", f"{name} reference relaxation at the NFPP defect settings")]
    tags += [t for t in PHYSICS if t[0] not in ("SIGMA", "ISMEAR")]
    tags += [("MAGMOM", magmom(compound, info))]
    if compound.get("nupdown") is not None:
        tags += [("NUPDOWN", str(float(compound["nupdown"])))]
    tags += ldau_lines(info)
    tags += [("ALGO", RECIPE["ALGO"]), ("EDIFF", RECIPE["EDIFF"]), ("NELM", RECIPE["NELM"]),
             ("ISMEAR", "0"), ("SIGMA", RECIPE["SIGMA"])]
    tags += RELAX_TAGS
    tags += [("KPAR", str(KPAR))]
    return "".join(f"{k} = {v}\n" for k, v in tags)


def edit_incar(text: str, settings: dict[str, str], drop: tuple[str, ...] = ()) -> str:
    """Set (or add) each tag's line, leaving every other line as written (as
    tier-1 generate.py's edit(): no pymatgen round trip)."""
    lines = [ln for ln in text.splitlines() if ln.split("=")[0].strip().upper() not in drop]
    for tag, value in settings.items():
        at = [i for i, ln in enumerate(lines) if ln.split("=")[0].strip().upper() == tag]
        if at:
            lines[at[0]] = f"{tag} = {value}"
        else:
            lines.append(f"{tag} = {value}")
    return "\n".join(lines) + "\n"


def incar_dict(text: str) -> dict[str, str]:
    out = {}
    for ln in text.splitlines():
        if "=" in ln and not ln.lstrip().startswith(("#", "!")):
            k, v = ln.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out


# ---- POTCARs -----------------------------------------------------------------

def titels(text: str) -> list[str]:
    return [" ".join(ln.split()[2:5]) for ln in text.splitlines() if "TITEL" in ln]


def blocks(text: str) -> list[str]:
    """A POTCAR split into its datasets."""
    out, cur = [], []
    for ln in text.splitlines(keepends=True):
        cur.append(ln)
        if "End of Dataset" in ln:
            out.append("".join(cur))
            cur = []
    return out


def variant_text(library: Path, variant: str) -> str:
    """One variant's POTCAR from the library: BlueBEAR's <lib>/<variant>/POTCAR,
    or the local <lib>/POTCAR.<variant>.gz."""
    plain = library / variant / "POTCAR"
    if plain.exists():
        return plain.read_text(errors="replace")
    packed = library / f"POTCAR.{variant}.gz"
    if packed.exists():
        return gzip.open(packed, "rt", errors="replace").read()
    raise FileNotFoundError(f"no {variant} POTCAR in {library}")


def build_potcar(species: list[str], library: Path) -> tuple[str, list[str]]:
    """The POTCAR for ``species`` (POSCAR order) from the explicit map, each
    variant's TITEL checked against the expected one."""
    unknown = [s for s in species if s not in POTCAR_VARIANTS]
    if unknown:
        raise ValueError(f"no POTCAR variant recorded for {unknown}")
    parts, found = [], []
    for el in species:
        variant = POTCAR_VARIANTS[el]
        text = variant_text(library, variant)
        got = titels(text)[:1]
        if got != [EXPECTED_TITELS[variant]]:
            raise ValueError(f"{variant} in {library} is {got}, not {EXPECTED_TITELS[variant]!r}")
        parts.append(text)
        found += got
    return "".join(parts), found


def production_blocks(archive: Path) -> dict[str, tuple[str, str]]:
    """{element: (TITEL, dataset text)} over the production POTCARs (read-only)."""
    out: dict[str, tuple[str, str]] = {}
    for label, rel in PRODUCTION_POTCARS.items():
        path = archive / rel / "POTCAR"
        if not path.exists():
            raise FileNotFoundError(f"production POTCAR not found: {path}")
        for blk in blocks(path.read_text(errors="replace")):
            titel = titels(blk)[0]
            element = titel.split()[1].split("_")[0]
            if element in out and out[element][0] != titel:
                raise ValueError(f"the production POTCARs disagree on {element}: {out[element][0]} and {titel} ({label})")
            out.setdefault(element, (titel, blk))
    return out


#: Header lines the PBE.54 library adds and NFPP's older production copies lack;
#: VASP does not read them, so the datasets are compared without them.
_HEADER_ONLY = re.compile(r"\s*(SHA256|COPYR)\s*=")


def _without_headers(block: str) -> str:
    return "".join(line for line in block.splitlines(keepends=True) if not _HEADER_ONLY.match(line))


def check_against_production(built: str, archive: Path) -> dict:
    """Every element our POTCAR shares with NFPP must be NFPP's dataset line for
    line, apart from the SHA256/COPYR header lines (``_HEADER_ONLY``)."""
    prod = production_blocks(archive)
    report = {}
    for blk in blocks(built):
        titel = titels(blk)[0]
        element = titel.split()[1].split("_")[0]
        if element not in prod:
            report[element] = {"titel": titel, "shared_with_NFPP": False}
            continue
        same = _without_headers(prod[element][1]) == _without_headers(blk)
        report[element] = {"titel": titel, "shared_with_NFPP": True, "production_titel": prod[element][0],
                           "identical_dataset": same, "byte_identical": prod[element][1] == blk,
                           "compared": "every line but SHA256/COPYR headers"}
        if not same:
            raise ValueError(f"{element}: {titel} differs from NFPP's {prod[element][0]}")
    return report
