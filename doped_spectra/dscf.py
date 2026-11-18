"""Delta-SCF with constrained occupations on VASP: the four points of an
internal transition of a defect, set up in stages and parsed with checks.

This is the VASP counterpart of Lumabi's LumiWork (Bouquiaux et al., JOSS
11, 9145 (2026)), which drives ABINIT. The method is the same: fix the
occupations of the Kohn-Sham orbitals to mimic the excited state, relax in
it, and take four total energies. ``photoluminescence.four_point_model``
turns them into the 1D model. Nothing here is taken from AbiPy's source
(GPL-2.0); see ``docs/licence.md``.

1. The VASP mechanism
---------------------
Checked on the VASP wiki on 2026-11-10 (pages "Delta self-consistent
field", "FERWE", "FERDO", "LDIAG", "ISMEAR"):

- ``ISMEAR = -2`` with ``FERWE`` (spin up) and ``FERDO`` (spin down): one
  occupation per band per k-point, the band index running fastest.
- ``NBANDS`` is written explicitly. VASP may raise it to suit the parallel
  layout; the number of FERWE entries then no longer matches and VASP stops.
  Run on a number of MPI ranks (and NPAR) that divides NBANDS.
- ``LDIAG = .FALSE.`` keeps the n-th orbital in the n-th slot, so the
  occupations stay on the orbitals they were given to. The wiki allows it
  with ``ALGO = Damped`` or ``All`` and warns that Normal, Fast and VeryFast
  reorder states. It also says ``All`` "tends to reorder" during the
  minimisation, so ``algo="Damped"`` is offered; ``All`` is the default
  because the wiki's NV- example and Xiong & Hautier use it.
- Restart from the converged WAVECAR of the unconstrained ground state.
  ``ISTART = 1`` falls back to random orbitals without a word if the
  WAVECAR is missing, so the job script must test for it.

Versions. The wiki: LDIAG = .FALSE. did not preserve the order between
ionic steps from 5.4.1 to 6.4; ALGO = Damped (5.4.4 to 6.3) and All (before
5.4.1, and 6.3) converged to energies that were too high. Xiong & Hautier
(arXiv:2505.04748, HSE06, SiV0 in diamond): 6.2.1 dropped the occupations
during an ionic relaxation, and 6.4.2/6.4.3 did not converge. **6.6.0, the
build this project runs, is untested** until the pilot of the brief's P3a.
That is why every check of part 3 exists, and why the manifest names
``vasp_std``: whether the Gamma-only binary honours FERWE/FERDO is one of
the pilot's questions.

2. Stages
---------
The excited geometry is not known in advance, so the inputs are written in
stages, each reading the outputs of the one before::

    <ground run>            a relaxed ground state, ISPIN = 2, with its WAVECAR
    excited_relax/          generate_dscf_excited: relax under the constraint
    Ag/ Ag_star/            generate_dscf_statics: the four points, LORBIT = 11
    Ae_star/ Ae/
    check/                  generate_dscf_check (optional)

``Ag_star`` could be read from the first ionic step of ``excited_relax``,
and its energy is compared with it. It is still run as a static: PROCAR is
written for the last ionic step only, and the character check of part 3
needs the orbitals at the ground geometry.

First version: the Gamma point only. A k-mesh is refused unless the
occupations are given for every k-point, because an excitation named by
two band indices does not say which k-points it empties. A ground state
with ISPIN = 1 is refused too: the excitation lives in one spin channel.

3. What the parse refuses
-------------------------
The known failure of Delta-SCF is a run that converges, exits 0, and is
in another state. On every point:

- NBANDS as VASP used it equals the one written;
- the SCF converged (``_convergence``), and the relaxation finished;
- the occupations VASP printed equal the ones asked for, at every ionic
  step (first and last included);
- a static and the relaxation agree in energy at the same geometry;
- the orbitals whose occupation was changed keep their character between
  ``Ag_star`` and ``Ae_star``: their weights on the atoms (PROCAR), within
  ``radius`` of the defect when given, are compared by cosine similarity.
  Below ``CHARACTER_SIMILARITY_MIN`` the parse refuses.

Reported, not refused: where the eigenvalues are out of index order near
the changed bands (levels crossed under LDIAG = .FALSE.), and every
occupied level above an empty one of the same channel. The pair made by
the excitation itself is expected; any other is listed apart.

``allow_state_mismatch=True`` reads on past the state checks and records
which ones failed.

4. The reordering check (optional)
----------------------------------
Xiong & Hautier's test that the constrained solution is a ground state of
its own occupations: sort the orbitals of the excited run by eigenvalue,
give FERWE/FERDO in that order, and restart without the order constraint.
A run that is already converged at its first step confirms the state.
``generate_dscf_check`` writes it, with ``LDIAG = .TRUE.``, which is how
their one paragraph is read here. ``reorder_wavecar`` permutes the bands of
a WAVECAR to match; it has been tested on files written by this module's
tests only, never on one written by VASP.
"""

from __future__ import annotations

import os
import re
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .geometry import sites_within
from .vasp_binary import is_single_gamma_kpoint
from .vasp_electrons import neutral_nelect

__all__ = [
    "DscfStateError",
    "Occupations",
    "IonicStep",
    "OutcarRun",
    "GroundState",
    "read_outcar_run",
    "read_ground_state",
    "resolve_excitation",
    "check_occupations",
    "generate_dscf_excited",
    "generate_dscf_statics",
    "generate_dscf_check",
    "check_run",
    "level_ordering",
    "orbital_weights",
    "character_similarity",
    "parse_dscf_calculation",
    "parse_dscf_check",
    "reorder_wavecar",
    "MAGNETIC_MOMENT_MIN",
    "d_f_moments",
    "CHARACTER_SIMILARITY_MIN",
    "STATIC_VS_RELAX_TOL_EV",
]

_MANIFEST_NAME = "dscf_manifest.yaml"
_MANIFEST_SCHEMA_VERSION = 1

_WIKI_PAGES = [
    "https://www.vasp.at/wiki/index.php/Delta_self-consistent_field",
    "https://www.vasp.at/wiki/index.php/FERWE",
    "https://www.vasp.at/wiki/index.php/FERDO",
    "https://www.vasp.at/wiki/index.php/LDIAG",
    "https://www.vasp.at/wiki/index.php/ISMEAR",
]

#: An occupation counts as 0 or 1 within this. OUTCAR prints five decimals.
_OCC_TOL = 1e-4
#: Two levels closer than this are treated as degenerate when an excitation
#: is named as HOMO -> LUMO: which of them is meant is then not defined.
DEGENERACY_TOL_EV = 1e-3
#: Cosine similarity of an orbital's atomic weights between Ag_star and
#: Ae_star below which the parse says the state changed. Provisional: the
#: same orbital after a relaxation of ~0.1 Angstrom should stay near 1, and
#: another orbital of the defect or a band state well below; the pilot of
#: P3a is to put numbers on both.
CHARACTER_SIMILARITY_MIN = 0.8
#: How far a static may sit from the relaxation at the same geometry and
#: occupations, in eV. Both are converged to EDIFF, so a larger gap is two
#: different electronic states.
STATIC_VS_RELAX_TOL_EV = 2e-3

_SPINS = ("up", "down")
_ALGOS = ("All", "Damped")

# Tags the constrained INCAR sets itself. A value for one of the first group
# from the user is refused; the rest are replaced.
_CONSTRAINT_TAGS = ("ISMEAR", "FERWE", "FERDO", "NBANDS", "NUPDOWN", "LDIAG", "ISPIN")
_REPLACED_TAGS = (*_CONSTRAINT_TAGS, "SIGMA", "IBRION", "NSW", "ISIF", "ISTART", "ICHARG", "ALGO", "IALGO",
                  "LWAVE", "LCHARG", "LORBIT", "NELECT")


#: A d or f moment of this size (mu_B) on any atom makes the host magnetic
#: for ``generate_dscf_excited``. Half a Bohr magneton: well above the
#: induced moments around a paramagnetic defect in a closed-shell host
#: (the NV- centre's carbons carry about 0.3 in p, none in d), well below
#: any transition-metal ion with an open shell.
MAGNETIC_MOMENT_MIN = 0.5


def d_f_moments(ground_dir: str | Path, structure: Structure, incar: dict) -> dict:
    """The d and f moments of the ground state, atom by atom: from the
    OUTCAR's last "magnetization (x)" table when it has one (LORBIT set),
    else the INCAR's MAGMOM on d- and f-block elements. Returns
    ``largest`` (absolute, mu_B), ``n_magnetic`` and ``source``."""
    from monty.io import zopen

    outcar = _first_existing(Path(ground_dir), ("OUTCAR",))
    table: list[float] = []
    if outcar is not None:
        with zopen(outcar, "rt", errors="replace") as handle:
            lines = iter(handle)
            for line in lines:
                if line.strip() != "magnetization (x)":
                    continue
                columns, current = [], []
                for row in lines:
                    tokens = row.split()
                    if row.startswith("# of ion"):
                        columns = tokens[3:]
                    elif tokens and tokens[0].isdigit() and columns:
                        values = dict(zip(columns, (float(t) for t in tokens[1:])))
                        current.append(max(abs(values.get("d", 0.0)), abs(values.get("f", 0.0))))
                    elif tokens and tokens[0] == "tot":
                        break
                table = current or table
    if table:
        moments, source = np.array(table), f"{outcar.name}, magnetization (x)"
    else:
        raw = incar.get("MAGMOM")
        values = list(raw) if isinstance(raw, (list, tuple)) else []
        if len(values) == len(structure):
            moments = np.array([abs(float(m)) if site.specie.block in ("d", "f") else 0.0
                                for m, site in zip(values, structure)])
            source = "the INCAR's MAGMOM on d- and f-block elements (no magnetization table in the OUTCAR)"
        else:
            moments, source = np.zeros(len(structure)), "nothing: no magnetization table and no per-atom MAGMOM"
    return {"largest": float(moments.max()) if len(moments) else 0.0,
            "n_magnetic": int((moments >= MAGNETIC_MOMENT_MIN).sum()), "source": source}


class DscfStateError(ValueError):
    """A run is not in the electronic state it was set up for."""


# ---------------------------------------------------------------------------
# Occupations
# ---------------------------------------------------------------------------


def _run_length(values: np.ndarray) -> str:
    """``125*1 1*0 1*1 65*0``, the form of the wiki's example."""
    parts: list[str] = []
    start = 0
    values = np.asarray(values, dtype=float)
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            value = values[start]
            text = str(int(value)) if value == int(value) else repr(float(value))
            parts.append(f"{i - start}*{text}")
            start = i
    return " ".join(parts)


def _expand(text: str) -> np.ndarray:
    values: list[float] = []
    for token in str(text).split():
        if "*" in token:
            count, value = token.split("*", 1)
            values.extend([float(value)] * int(count))
        else:
            values.append(float(token))
    return np.array(values)


@dataclass(frozen=True)
class Occupations:
    """Occupations of every band, per k-point: ``up`` and ``down``, each
    (nkpts, nbands), values between 0 and 1. Bands are counted from 1 in
    every method, as VASP prints them."""

    up: np.ndarray
    down: np.ndarray

    def __post_init__(self):
        up = np.atleast_2d(np.asarray(self.up, dtype=float))
        down = np.atleast_2d(np.asarray(self.down, dtype=float))
        if up.shape != down.shape or up.ndim != 2:
            raise ValueError(f"up and down occupations have shapes {up.shape} and {down.shape}.")
        if ((up < 0) | (up > 1) | (down < 0) | (down > 1)).any():
            raise ValueError("Occupations must lie between 0 and 1 in each spin channel.")
        object.__setattr__(self, "up", up)
        object.__setattr__(self, "down", down)

    @property
    def nkpts(self) -> int:
        return self.up.shape[0]

    @property
    def nbands(self) -> int:
        return self.up.shape[1]

    def channel(self, spin: str) -> np.ndarray:
        if spin not in _SPINS:
            raise ValueError(f"spin must be 'up' or 'down', got {spin!r}")
        return self.up if spin == "up" else self.down

    def _per_kpoint(self, values: np.ndarray, what: str) -> float:
        if not np.allclose(values, values[0], atol=_OCC_TOL):
            raise ValueError(
                f"The {what} differs between k-points ({values.min():g} to {values.max():g}). "
                "Fixed occupations must hold the same number of electrons at every k-point."
            )
        return float(values[0])

    @property
    def electrons(self) -> float:
        return self._per_kpoint(self.up.sum(axis=1) + self.down.sum(axis=1), "electron count")

    @property
    def moment(self) -> float:
        """Up minus down electrons, what NUPDOWN would be."""
        return self._per_kpoint(self.up.sum(axis=1) - self.down.sum(axis=1), "moment")

    def excite(self, spin: str, from_band: int, to_band: int) -> "Occupations":
        """Move one electron of ``spin`` from ``from_band`` to ``to_band``,
        at every k-point."""
        channel = self.channel(spin).copy()
        for band in (from_band, to_band):
            if not 1 <= band <= self.nbands:
                raise ValueError(f"Band {band} is outside 1..{self.nbands}.")
        if (channel[:, from_band - 1] < 1 - _OCC_TOL).any():
            raise ValueError(f"Band {from_band} (spin {spin}) is not full, so no electron can leave it.")
        if (channel[:, to_band - 1] > _OCC_TOL).any():
            raise ValueError(f"Band {to_band} (spin {spin}) is not empty, so no electron can enter it.")
        channel[:, from_band - 1] = 0.0
        channel[:, to_band - 1] = 1.0
        return Occupations(channel, self.down) if spin == "up" else Occupations(self.up, channel)

    def incar_tags(self) -> dict[str, str]:
        """``{"FERWE": ..., "FERDO": ...}``, band index fastest, run-length
        encoded so a line stays short."""
        return {"FERWE": _run_length(self.up.ravel()), "FERDO": _run_length(self.down.ravel())}

    @classmethod
    def from_incar_tags(cls, ferwe: str, ferdo: str, nbands: int) -> "Occupations":
        up, down = _expand(ferwe), _expand(ferdo)
        for name, values in (("FERWE", up), ("FERDO", down)):
            if len(values) == 0 or len(values) % nbands:
                raise ValueError(
                    f"{name} has {len(values)} entries, not a multiple of NBANDS = {nbands}. It needs one "
                    "value per band per k-point."
                )
        return cls(up.reshape(-1, nbands), down.reshape(-1, nbands))

    @classmethod
    def from_file(cls, path: str | Path, nbands: int) -> "Occupations":
        """From a file with a ``FERWE = ...`` and a ``FERDO = ...`` line (an
        INCAR will do)."""
        tags = {}
        for line in Path(path).read_text().splitlines():
            match = re.match(r"^\s*(FERWE|FERDO)\s*=\s*(.*?)\s*(?:[#!].*)?$", line)
            if match:
                tags[match.group(1)] = match.group(2)
        missing = [name for name in ("FERWE", "FERDO") if name not in tags]
        if missing:
            raise ValueError(f"{path} has no {' or '.join(missing)} line.")
        return cls.from_incar_tags(tags["FERWE"], tags["FERDO"], nbands)

    def differs_from(self, other: "Occupations") -> list[tuple[str, int, int]]:
        """``(spin, k-point, band)``, from 1, wherever the two differ."""
        out = []
        for spin in _SPINS:
            a, b = self.channel(spin), other.channel(spin)
            if a.shape != b.shape:
                raise ValueError(f"Occupations of shapes {a.shape} and {b.shape} cannot be compared.")
            out.extend((spin, int(k) + 1, int(band) + 1) for k, band in zip(*np.nonzero(np.abs(a - b) > _OCC_TOL)))
        return out


# ---------------------------------------------------------------------------
# Reading a run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IonicStep:
    """One ionic step of an OUTCAR. ``eigenvalues`` and ``occupations`` are
    (nspin, nkpts, nbands); ``energy`` is energy(sigma->0) in eV."""

    energy: float
    eigenvalues: np.ndarray
    occupations: np.ndarray
    positions: np.ndarray | None
    forces: np.ndarray | None

    def as_occupations(self) -> Occupations:
        return Occupations(self.occupations[0], self.occupations[-1])


@dataclass(frozen=True)
class OutcarRun:
    path: Path
    nbands: int
    nkpts: int
    nions: int
    ispin: int
    nelect: float
    steps: tuple[IonicStep, ...]


# The lines VASP prints its own values on, not the echo of the INCAR above
# them: NBANDS there is the one asked for, here the one used.
_HEADER_RES = {
    "nbands": (re.compile(r"number of bands\s+NBANDS\s*=\s*(\d+)"), int),
    "nkpts": (re.compile(r"k-points\s+NKPTS\s*=\s*(\d+)"), int),
    "nions": (re.compile(r"number of ions\s+NIONS\s*=\s*(\d+)"), int),
    "ispin": (re.compile(r"ISPIN\s*=\s*(\d)\s+spin polarized"), int),
    "nelect": (re.compile(r"NELECT\s*=\s*([\d.]+)\s+total number of electrons"), float),
}
_SPIN_RE = re.compile(r"^\s*spin component\s+([12])\s*$")
_KPOINT_RE = re.compile(r"^\s*k-point\s+(\d+)\s*:")
_FINAL_ENERGY_RE = re.compile(r"energy  without entropy\s*=\s*\S+\s+energy\(sigma->0\)\s*=\s*(\S+)")


def read_outcar_run(path: str | Path) -> OutcarRun:
    """Eigenvalues, occupations, positions, forces and energy of every
    ionic step of an OUTCAR (plain or gzipped).

    pymatgen's readers keep the eigenvalues of the last step only, and a
    constraint lost during a relaxation shows in the steps between.
    """
    from monty.io import zopen

    path = Path(path)
    header: dict = {}
    steps: list[IonicStep] = []
    levels: dict[tuple[int, int], list[tuple[float, float]]] = {}
    spin = 1
    kpoint = None
    in_bands = False
    positions = forces = None

    with zopen(path, "rt", errors="replace") as handle:
        lines = iter(handle)
        for line in lines:
            if in_bands:
                tokens = line.split()
                if len(tokens) == 3:
                    try:
                        levels[(spin, kpoint)].append((float(tokens[1]), float(tokens[2])))
                        continue
                    except ValueError:
                        pass
                in_bands = False
            if len(header) < len(_HEADER_RES):
                for key, (regex, cast) in _HEADER_RES.items():
                    if key not in header and (match := regex.search(line)) is not None:
                        header[key] = cast(match.group(1))
            if (match := _SPIN_RE.match(line)) is not None:
                spin = int(match.group(1))
            elif (match := _KPOINT_RE.match(line)) is not None:
                kpoint = int(match.group(1))
            elif "band No." in line and kpoint is not None:
                if (spin, kpoint) in levels and spin == 1 and kpoint == 1:
                    levels = {}  # a new step's block, before the previous step closed
                levels[(spin, kpoint)] = []
                in_bands = True
            elif "POSITION" in line and "TOTAL-FORCE" in line:
                next(lines)
                rows = []
                for row in lines:
                    tokens = row.split()
                    if len(tokens) != 6:
                        break
                    rows.append([float(t) for t in tokens])
                table = np.array(rows)
                positions, forces = table[:, :3], table[:, 3:]
            elif (match := _FINAL_ENERGY_RE.search(line)) is not None:
                steps.append(_close_step(path, header, levels, float(match.group(1)), positions, forces))
                levels, spin, kpoint = {}, 1, None
                positions = forces = None

    missing = [key for key in _HEADER_RES if key not in header]
    if missing:
        raise ValueError(f"{path}: no {', '.join(missing)} in the header. Is this an OUTCAR?")
    if not steps:
        raise ValueError(f"{path}: no completed ionic step (no final energy was printed).")
    return OutcarRun(path=path, steps=tuple(steps), **header)


def _close_step(path, header, levels, energy, positions, forces) -> IonicStep:
    nspin, nk, nb = header.get("ispin"), header.get("nkpts"), header.get("nbands")
    if None in (nspin, nk, nb):
        raise ValueError(f"{path}: an ionic step ended before the header gave ISPIN, NKPTS and NBANDS.")
    eigenvalues = np.empty((nspin, nk, nb))
    occupations = np.empty((nspin, nk, nb))
    for s in range(nspin):
        for k in range(nk):
            rows = levels.get((s + 1, k + 1))
            if rows is None or len(rows) != nb:
                found = "none" if rows is None else str(len(rows))
                raise ValueError(
                    f"{path}: spin {s + 1}, k-point {k + 1} has {found} band rows where NBANDS = {nb} were "
                    "expected. The eigenvalue block could not be read; nothing is assumed about it."
                )
            eigenvalues[s, k], occupations[s, k] = np.array(rows).T
    return IonicStep(energy=energy, eigenvalues=eigenvalues, occupations=occupations,
                     positions=positions, forces=forces)


@dataclass(frozen=True)
class GroundState:
    """The ground state an excitation is defined on. ``eigenvalues`` is
    (2, nkpts, nbands), up then down."""

    occupations: Occupations
    eigenvalues: np.ndarray
    nelect: float
    source: str


def _first_existing(directory: Path, names) -> Path | None:
    for name in names:
        for candidate in (directory / name, directory / f"{name}.gz"):
            if candidate.exists():
                return candidate
    return None


def read_ground_state(path: str | Path) -> GroundState:
    """Band energies and occupations of a converged ground-state run:
    its directory (OUTCAR, then vasprun.xml, then EIGENVAL), or one of
    those files.

    Refused: ISPIN = 1 (no spin channel to excite in; rerun with ISPIN = 2,
    which this project does anyway), and fractional occupations (a metal,
    or a smearing wider than the gap: there is no single orbital to empty).
    """
    path = Path(path)
    if path.is_dir():
        found = _first_existing(path, ("OUTCAR", "vasprun.xml", "EIGENVAL"))
        if found is None:
            raise FileNotFoundError(f"{path} has no OUTCAR, vasprun.xml or EIGENVAL.")
        path = found
    name = path.name.upper()
    if "OUTCAR" in name:
        run = read_outcar_run(path)
        ispin, nelect = run.ispin, run.nelect
        eigenvalues, occupations = run.steps[-1].eigenvalues, run.steps[-1].occupations
    else:
        from pymatgen.electronic_structure.core import Spin

        if "EIGENVAL" in name:
            from pymatgen.io.vasp.outputs import Eigenval

            data = Eigenval(str(path))
            by_spin, nelect = data.eigenvalues, float(data.nelect)
        else:
            from pymatgen.io.vasp.outputs import Vasprun

            data = Vasprun(str(path), parse_dos=False, parse_eigen=True, parse_potcar_file=False)
            by_spin, nelect = data.eigenvalues, float(data.parameters["NELECT"])
        ispin = len(by_spin)
        stacked = np.array([by_spin[spin] for spin in (Spin.up, Spin.down) if spin in by_spin])
        eigenvalues, occupations = stacked[..., 0], stacked[..., 1]
    if ispin != 2:
        raise ValueError(
            f"{path} is a non-spin-polarised run (ISPIN = 1). A Delta-SCF excitation empties an orbital of "
            "one spin channel, so the ground state must be run with ISPIN = 2 (with MAGMOM = N*0 for a "
            "closed shell), on the same geometry."
        )
    fractional = np.abs(occupations - np.round(occupations)) > _OCC_TOL
    if fractional.any():
        raise ValueError(
            f"{path} has {int(fractional.sum())} partially occupied levels. Delta-SCF moves a whole "
            "electron between two orbitals; a ground state with fractional occupations (a metal, or a "
            "smearing wider than the gap) does not define them. Rerun with a smaller SIGMA, or give the "
            "occupations explicitly."
        )
    return GroundState(Occupations(occupations[0], occupations[1]), eigenvalues, nelect, str(path))


def resolve_excitation(ground: GroundState, excitation) -> tuple[str, int, int]:
    """``(spin, from_band, to_band)`` from that triple, or from
    ``"homo-lumo:up"`` / ``"homo-lumo:down"``.

    The shorthand is refused when the highest occupied or the lowest empty
    level of that channel is degenerate (within ``DEGENERACY_TOL_EV``):
    which orbital is meant is then a choice, and it is the user's. The e
    levels of the NV- centre are the standard case.
    """
    if ground.occupations.nkpts != 1:
        raise ValueError(
            f"The ground state has {ground.occupations.nkpts} k-points. An excitation named by bands is "
            "supported at the Gamma point only; give the occupations of every k-point explicitly instead."
        )
    if isinstance(excitation, str):
        match = re.fullmatch(r"homo-lumo:(up|down)", excitation.strip().lower())
        if match is None:
            raise ValueError(f"excitation must be (spin, from_band, to_band) or 'homo-lumo:up|down', got {excitation!r}")
        spin = match.group(1)
        occ = ground.occupations.channel(spin)[0]
        eig = ground.eigenvalues[_SPINS.index(spin), 0]
        filled, empty = np.flatnonzero(occ > 0.5), np.flatnonzero(occ < 0.5)
        if len(filled) == 0 or len(empty) == 0:
            raise ValueError(f"Spin {spin} has no occupied or no empty band; raise NBANDS in the ground-state run.")
        homo = filled[np.argmax(eig[filled])]
        lumo = empty[np.argmin(eig[empty])]
        for label, band, pool in (("highest occupied", homo, filled), ("lowest empty", lumo, empty)):
            close = [int(b) + 1 for b in pool if abs(eig[b] - eig[band]) < DEGENERACY_TOL_EV]
            if len(close) > 1:
                raise ValueError(
                    f"The {label} level of spin {spin} is degenerate: bands {close} lie within "
                    f"{DEGENERACY_TOL_EV:g} eV. Name the excitation by its bands, (spin, from_band, to_band). "
                    "The excited state will be Jahn-Teller active: run it without symmetry (ISYM = 0)."
                )
        return spin, int(homo) + 1, int(lumo) + 1
    try:
        spin, from_band, to_band = excitation
        spin, from_band, to_band = str(spin).lower(), int(from_band), int(to_band)
    except (TypeError, ValueError):
        raise ValueError(
            f"excitation must be (spin, from_band, to_band) or 'homo-lumo:up|down', got {excitation!r}"
        ) from None
    if spin not in _SPINS:
        raise ValueError(f"spin must be 'up' or 'down', got {spin!r}")
    return spin, from_band, to_band


def check_occupations(
    occupations: Occupations, *, nelect: float, ground_moment: float, nbands: int, nkpts: int,
    allow_spin_flip: bool = False,
) -> None:
    """Refuse occupations that do not describe the cell: the wrong number
    of entries, of electrons, or (without ``allow_spin_flip``) a moment
    other than the ground state's. NUPDOWN is not written with
    ``ISMEAR = -2``; this check stands in for it."""
    if (occupations.nkpts, occupations.nbands) != (nkpts, nbands):
        raise ValueError(
            f"The occupations cover {occupations.nkpts} k-point(s) x {occupations.nbands} bands; the run has "
            f"{nkpts} x {nbands}. FERWE and FERDO need one value per band per k-point."
        )
    if abs(occupations.electrons - nelect) > _OCC_TOL:
        raise ValueError(
            f"The occupations hold {occupations.electrons:g} electrons and the cell has NELECT = {nelect:g}. "
            "An excitation moves electrons between bands; it does not change their number."
        )
    if not allow_spin_flip and abs(occupations.moment - ground_moment) > _OCC_TOL:
        raise ValueError(
            f"The occupations have {occupations.moment:g} more up than down electrons; the ground state "
            f"has {ground_moment:g}. That is a spin flip. If it is meant, pass allow_spin_flip=True; it "
            "is recorded in the manifest."
        )


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def _write_incar(settings: dict, path: Path) -> None:
    """Write ``settings``, with FERWE and FERDO as given. pymatgen expands
    ``125*1`` into 125 numbers; VASP reads the short form."""
    literal = {key: settings[key] for key in ("FERWE", "FERDO") if key in settings}
    text = Incar({key: value for key, value in settings.items() if key not in literal}).get_str()
    text += "".join(f"{key} = {value}\n" for key, value in literal.items())
    path.write_text(text)


def _copy_wavecar(source_dir: Path, target_dir: Path, copy: bool = True) -> str:
    """Copy ``source_dir/WAVECAR`` into ``target_dir`` when it is there.
    A copy, not a link: these runs write their own WAVECAR, and through a
    link that would overwrite the one they started from. The return value
    goes into the manifest."""
    source = source_dir / "WAVECAR"
    target = target_dir / "WAVECAR"
    if target.is_symlink() or target.exists():
        target.unlink()
    if source.exists() and source.stat().st_size > 0:
        if not copy:
            return f"to be copied from {source} (not copied: copy_wavecar=False)"
        shutil.copy(source, target)
        return f"copied from {source}"
    return (
        f"NOT PRESENT: copy {source} here before the run. With ISTART = 1 and no WAVECAR VASP starts "
        "from random orbitals without stopping"
    )


def _dump_manifest(root: Path, manifest: dict) -> Path:
    import yaml

    path = root / _MANIFEST_NAME
    with open(path, "w") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return path


def _load_manifest(root: Path) -> dict:
    return read_manifest(root / _MANIFEST_NAME, _MANIFEST_SCHEMA_VERSION,
                         not_found_hint="run generate_dscf_excited first")


def _user_settings(user_incar_settings: dict | None) -> dict:
    user = {str(key).upper(): value for key, value in (user_incar_settings or {}).items()}
    refused = sorted(set(user) & set(_CONSTRAINT_TAGS))
    if refused:
        raise ValueError(
            f"{', '.join(refused)} cannot be overridden: the constrained occupations fix them. Change the "
            "excitation or the ground-state run instead."
        )
    return user


def _constrained_incar(ground_incar: dict, tags: dict, nbands: int, nelect: float, algo: str, extra: dict,
                       user: dict) -> dict:
    settings = {key: value for key, value in ground_incar.items() if key not in _REPLACED_TAGS}
    settings.update({
        "ISPIN": 2, "ISMEAR": -2, "NBANDS": nbands, "NELECT": nelect, "LDIAG": False, "ALGO": algo,
        "ISTART": 1, "LCHARG": False, **extra, **user, **tags,
    })
    return settings


def generate_dscf_excited(
    ground_dir: str | Path,
    output_dir: str | Path,
    excitation=None,
    occupations: Occupations | str | Path | None = None,
    *,
    algo: str = "All",
    allow_spin_flip: bool = False,
    nsw: int = 200,
    potcar_path: str | Path | None = None,
    user_incar_settings: dict | None = None,
    copy_wavecar: bool = True,
    allow_magnetic: bool = False,
) -> dict:
    """Stage 1: the relaxation in the excited state, from the ground
    geometry and WAVECAR. Writes ``output_dir/excited_relax`` and
    ``dscf_manifest.yaml``.

    ``ground_dir`` holds a converged, relaxed ground state of the same
    cell: INCAR, KPOINTS, CONTCAR, OUTCAR (or vasprun.xml / EIGENVAL), and
    the WAVECAR. Its INCAR is inherited (ENCUT, LDAU*, MAGMOM, NELECT, ...);
    the tags of module docstring part 1 replace its own.

    Give ``excitation`` ((spin, from_band, to_band), bands from 1, or
    ``"homo-lumo:down"``) or ``occupations`` (an ``Occupations``, or a file
    with FERWE and FERDO lines), not both.

    Refused on a magnetic host: a cell whose ground state has a d or f
    moment of ``MAGNETIC_MOMENT_MIN`` or more on any atom
    (``d_f_moments``). Delta-SCF on d-d transitions with DFT+U and many
    open shells is not a validated use of this workflow: the constrained
    orbital sits among dozens of near-degenerate ones of the same
    character, and the checks of part 3 cannot tell them apart.
    ``allow_magnetic=True`` goes ahead and records it.

    A hybrid functional in the ground INCAR is kept (never added), warned
    about and recorded: Xiong & Hautier found convergence to wrong states
    with HSE06 on every VASP 6 version they tried.
    """
    if (excitation is None) == (occupations is None):
        raise ValueError("Give either excitation or occupations, one of them.")
    if algo not in _ALGOS:
        raise ValueError(f"algo must be one of {_ALGOS}: the wiki allows LDIAG = .FALSE. with those only.")
    user = _user_settings(user_incar_settings)

    ground_dir, output_dir = Path(ground_dir), Path(output_dir)
    for name in ("INCAR", "KPOINTS", "CONTCAR"):
        if not (ground_dir / name).exists():
            raise FileNotFoundError(f"{ground_dir / name} not found: ground_dir must be a finished VASP run.")
    require_scf_converged([ground_dir], what="ground-state run", final_only=True)
    ground = read_ground_state(ground_dir)
    ground_incar = {str(k).upper(): v for k, v in Incar.from_file(ground_dir / "INCAR").items()}
    kpoints = Kpoints.from_file(ground_dir / "KPOINTS")
    structure = Structure.from_file(ground_dir / "CONTCAR")
    nbands, nkpts = ground.occupations.nbands, ground.occupations.nkpts

    moments = d_f_moments(ground_dir, structure, ground_incar)
    if moments["largest"] >= MAGNETIC_MOMENT_MIN and not allow_magnetic:
        many = moments["n_magnetic"] > 1
        raise ValueError(
            f"The ground state is magnetic: {moments['n_magnetic']} atom{'s carry' if many else ' carries'} a d or "
            f"f moment of {MAGNETIC_MOMENT_MIN} mu_B or more (largest {moments['largest']:.2f}, from "
            f"{moments['source']}). "
            + ("Delta-SCF among many open d or f shells, usually with +U, is not a validated case here: the state "
               "checks cannot tell one near-degenerate d orbital from another. " if many else
               "Delta-SCF on a localised d or f electron (a small polaron, say), usually with +U, is not a validated "
               "case here: the occupied d orbital can rotate among its near-degenerate partners on the same atom, "
               "which the character check does not see. ")
            + "Pass allow_magnetic=True (--allow-magnetic) to go ahead; it is recorded."
        )
    hybrid = [tag for tag in ("LHFCALC", "HFSCREEN", "AEXX") if ground_incar.get(tag) not in (None, False, "")]
    if ground_incar.get("LHFCALC") in (None, False):
        hybrid = []
    if hybrid:
        warnings.warn(
            "The ground state used a hybrid functional, and the constrained runs inherit it. Hybrid Delta-SCF "
            "in VASP is known to converge to wrong states (Xiong & Hautier, arXiv:2505.04748: only a patched "
            "5.4.4, restarted from PBE orbitals, was reliable). Run the reordering check (stage 'check'), and "
            "consider converging the constrained state with PBE first and restarting from its WAVECAR.",
            stacklevel=2,
        )

    how: dict
    if excitation is not None:
        if not is_single_gamma_kpoint(kpoints) or nkpts != 1:
            raise ValueError(
                f"The ground state has {nkpts} k-point(s) and a KPOINTS that is not a single Gamma point. "
                "An excitation named by bands is supported at Gamma only. Give occupations for every "
                "k-point, or use a Gamma-only supercell."
            )
        spin, from_band, to_band = resolve_excitation(ground, excitation)
        target = ground.occupations.excite(spin, from_band, to_band)
        how = {"spin": spin, "from_band": from_band, "to_band": to_band, "given_as": str(excitation)}
    else:
        target = occupations if isinstance(occupations, Occupations) else Occupations.from_file(occupations, nbands)
        how = {"given_as": "explicit occupations" if isinstance(occupations, Occupations) else str(occupations)}
    check_occupations(target, nelect=ground.nelect, ground_moment=ground.occupations.moment,
                      nbands=nbands, nkpts=nkpts, allow_spin_flip=allow_spin_flip)
    changed = target.differs_from(ground.occupations)
    if not changed:
        raise ValueError("The occupations asked for are the ground state's: there is no excitation.")
    how["changed"] = [list(item) for item in changed]

    if "NELECT" in ground_incar and abs(float(ground_incar["NELECT"]) - ground.nelect) > _OCC_TOL:
        raise ValueError(
            f"The ground INCAR has NELECT = {ground_incar['NELECT']} and its output {ground.nelect:g}. "
            "They are not the same run."
        )

    relax_dir = output_dir / "excited_relax"
    relax_dir.mkdir(parents=True, exist_ok=True)
    settings = _constrained_incar(
        ground_incar, target.incar_tags(), nbands, ground.nelect, algo,
        {"IBRION": 2, "NSW": nsw, "ISIF": 2, "LWAVE": True}, user,
    )
    _write_incar(settings, relax_dir / "INCAR")
    Poscar(structure).write_file(relax_dir / "POSCAR")
    kpoints.write_file(relax_dir / "KPOINTS")
    potcar = Path(potcar_path) if potcar_path is not None else ground_dir / "POTCAR"
    potcar_record = "not copied: the job must provide it"
    charge = None
    if potcar.exists():
        copy_potcar_if_needed(potcar, relax_dir / "POTCAR")
        potcar_record = f"copied from {potcar}"
        charge = neutral_nelect(structure, potcar) - ground.nelect
    wavecar = _copy_wavecar(ground_dir, relax_dir, copy_wavecar)

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.dscf",
            "method": "Delta-SCF with constrained occupations (ISMEAR = -2, FERWE/FERDO, LDIAG = .FALSE.)",
            "vasp_wiki_pages": _WIKI_PAGES,
            "ground_dir": str(ground_dir.resolve()),
            "ground_state_read_from": ground.source,
            "ground_poscar_sha256": poscar_sha256(structure),
            "potcar": str(potcar.resolve()) if potcar.exists() else None,
            "nbands": nbands,
            "nkpts": nkpts,
            "nelect": ground.nelect,
            "charge_from_potcar": charge,
            "ground_moment": ground.occupations.moment,
            "excited_moment": target.moment,
            "spin_flip_allowed": bool(allow_spin_flip),
            "excitation": how,
            "ground_occupations": ground.occupations.incar_tags(),
            "excited_occupations": target.incar_tags(),
            "algo": algo,
            "hybrid_functional": hybrid or None,
            "magnetic_host": {**moments, "allowed": bool(allow_magnetic and moments["largest"] >= MAGNETIC_MOMENT_MIN)},
            "isym": ground_incar.get("ISYM", "VASP default"),
            "user_incar_settings": {key: str(value) for key, value in user.items()},
            "vasp_binary": "vasp_std",
            "vasp_binary_reason": "FERWE/FERDO with the Gamma-only binary is untested on this project's build",
            "nbands_note": (
                f"run on a number of MPI ranks (and NPAR) that divides NBANDS = {nbands}; otherwise VASP "
                "raises NBANDS and stops on the FERWE/FERDO count"
            ),
        },
        "stages": {"excited": {"dir": "excited_relax", "potcar": potcar_record, "wavecar": wavecar}},
    }
    manifest_path = _dump_manifest(output_dir, manifest)
    return {"output_dir": output_dir, "manifest_path": manifest_path, "stage_dirs": [relax_dir],
            "occupations": target, "excitation": how}


def _manifest_occupations(manifest: dict) -> tuple[Occupations, Occupations]:
    provenance = manifest["provenance"]
    nbands = provenance["nbands"]
    ground = Occupations.from_incar_tags(**{k.lower(): v for k, v in provenance["ground_occupations"].items()},
                                         nbands=nbands)
    excited = Occupations.from_incar_tags(**{k.lower(): v for k, v in provenance["excited_occupations"].items()},
                                          nbands=nbands)
    return ground, excited


def _changed_bands(manifest: dict) -> dict[str, list[int]]:
    """Bands (from 1) whose occupation the excitation changed, per spin."""
    out: dict[str, list[int]] = {"up": [], "down": []}
    for spin, _, band in manifest["provenance"]["excitation"]["changed"]:
        if band not in out[spin]:
            out[spin].append(int(band))
    return out


def generate_dscf_statics(output_dir: str | Path, user_incar_settings: dict | None = None,
                          copy_wavecar: bool = True) -> dict:
    """Stage 2: the four statics, with ``LORBIT = 11``.

    ``Ag`` and ``Ae`` run the ground state's own INCAR; ``Ag_star`` and
    ``Ae_star`` the constrained one. ``Ae`` and ``Ae_star`` sit at the
    CONTCAR of ``excited_relax``.

    The relaxation is checked first, as the parse will check it: there is
    no point in four statics on a geometry relaxed in the wrong state.
    """
    user = _user_settings(user_incar_settings)
    output_dir = Path(output_dir)
    manifest = _load_manifest(output_dir)
    provenance = manifest["provenance"]
    ground_dir = Path(provenance["ground_dir"])
    relax_dir = output_dir / manifest["stages"]["excited"]["dir"]
    ground_occ, excited_occ = _manifest_occupations(manifest)

    contcar = relax_dir / "CONTCAR"
    if not contcar.exists() or contcar.stat().st_size == 0:
        raise FileNotFoundError(f"{contcar} not found or empty: run the excited-state relaxation first.")
    require_scf_converged([relax_dir], what="excited-state relaxation")
    relaxation = read_outcar_run(_require_outcar(relax_dir))
    check_run(relaxation, excited_occ, nbands=provenance["nbands"], label="excited_relax")
    relax_incar = {str(k).upper(): v for k, v in Incar.from_file(relax_dir / "INCAR").items()}
    _check_relaxed(relaxation, relax_incar, "excited_relax")

    ground_structure = Structure.from_file(ground_dir / "CONTCAR")
    if poscar_sha256(ground_structure) != provenance["ground_poscar_sha256"]:
        raise ValueError(f"{ground_dir / 'CONTCAR'} changed since the excited-state stage was set up.")
    excited_structure = Structure.from_file(contcar)
    ground_incar = {str(k).upper(): v for k, v in Incar.from_file(ground_dir / "INCAR").items()}
    kpoints = Kpoints.from_file(ground_dir / "KPOINTS")

    static = {"IBRION": -1, "NSW": 0, "LORBIT": 11}
    ground_settings = {key: value for key, value in ground_incar.items()
                       if key not in ("IBRION", "NSW", "ISIF", "ISTART", "ICHARG", "LWAVE", "LCHARG", "LORBIT", "NBANDS")}
    ground_settings.update({"NBANDS": provenance["nbands"], "ISTART": 1, "LWAVE": False, "LCHARG": False,
                            **static, **user})
    constrained = _constrained_incar(
        relax_incar, excited_occ.incar_tags(), provenance["nbands"], provenance["nelect"], provenance["algo"],
        {**static, "LWAVE": True}, user,
    )
    points = {
        "Ag": (ground_structure, ground_settings, ground_dir, "ground state, ground geometry"),
        "Ag_star": (ground_structure, constrained, ground_dir, "excited state, ground geometry"),
        "Ae_star": (excited_structure, constrained, relax_dir, "excited state, excited geometry"),
        "Ae": (excited_structure, ground_settings, ground_dir, "ground state, excited geometry"),
    }
    potcar = Path(provenance["potcar"]) if provenance.get("potcar") else None
    records = {}
    for name, (structure, settings, wavecar_from, what) in points.items():
        directory = output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        _write_incar(settings, directory / "INCAR")
        Poscar(structure).write_file(directory / "POSCAR")
        kpoints.write_file(directory / "KPOINTS")
        if potcar is not None and potcar.exists():
            copy_potcar_if_needed(potcar, directory / "POTCAR")
        records[name] = {"dir": name, "what": what, "poscar_sha256": poscar_sha256(structure),
                         "wavecar": _copy_wavecar(wavecar_from, directory, copy_wavecar)}
    manifest["stages"]["statics"] = records
    manifest["provenance"]["excited_poscar_sha256"] = poscar_sha256(excited_structure)
    manifest_path = _dump_manifest(output_dir, manifest)
    return {"output_dir": output_dir, "manifest_path": manifest_path,
            "stage_dirs": [output_dir / name for name in points]}


def generate_dscf_check(output_dir: str | Path, nsw: int = 5, copy_wavecar: bool = True) -> dict:
    """The reordering check of module docstring part 4, from ``Ae_star``.
    Writes ``check/``; reorders the WAVECAR too when ``Ae_star/WAVECAR``
    is there, and otherwise records the permutation for
    ``reorder_wavecar``."""
    output_dir = Path(output_dir)
    manifest = _load_manifest(output_dir)
    if "statics" not in manifest["stages"]:
        raise ValueError("Run generate_dscf_statics, and the statics, before the reordering check.")
    provenance = manifest["provenance"]
    source = output_dir / "Ae_star"
    run = read_outcar_run(_require_outcar(source))
    _, excited_occ = _manifest_occupations(manifest)
    check_run(run, excited_occ, nbands=provenance["nbands"], label="Ae_star")
    last = run.steps[-1]
    order = np.argsort(last.eigenvalues, axis=-1, kind="stable")  # new slot -> old band, from 0
    reordered = np.take_along_axis(last.occupations, order, axis=-1)
    occupations = Occupations(reordered[0], reordered[1])

    directory = output_dir / "check"
    directory.mkdir(parents=True, exist_ok=True)
    settings = {str(k).upper(): v for k, v in Incar.from_file(source / "INCAR").items()}
    settings.update({"LDIAG": True, "IBRION": 2, "NSW": nsw, "ISIF": 2, "LWAVE": False, "LORBIT": 11,
                     **occupations.incar_tags()})
    _write_incar(settings, directory / "INCAR")
    for name in ("POSCAR", "KPOINTS", "POTCAR"):
        if (source / name).exists():
            shutil.copy(source / name, directory / name)
    wavecar = source / "WAVECAR"
    target = directory / "WAVECAR"
    if target.is_symlink() or target.exists():
        target.unlink()
    if copy_wavecar and wavecar.exists() and wavecar.stat().st_size > 0:
        reorder_wavecar(wavecar, target, order)
        wavecar_record = f"reordered from {wavecar}"
    else:
        wavecar_record = (
            f"NOT PRESENT: run doped_spectra.dscf.reorder_wavecar({str(wavecar)!r}, {str(target)!r}, order) "
            "with the order below before the run"
        )
    manifest["stages"]["check"] = {
        "dir": "check", "wavecar": wavecar_record,
        "band_order": (order + 1).tolist(),
        "occupations": occupations.incar_tags(),
        "reference_energy_eV": last.energy,
    }
    manifest_path = _dump_manifest(output_dir, manifest)
    return {"output_dir": output_dir, "manifest_path": manifest_path, "stage_dirs": [directory],
            "band_order": order + 1}


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _require_outcar(directory: Path) -> Path:
    found = _first_existing(directory, ("OUTCAR",))
    if found is None:
        raise FileNotFoundError(f"{directory} has no OUTCAR: has this stage been run?")
    return found


def check_run(run: OutcarRun, expected: Occupations, *, nbands: int, label: str) -> dict:
    """NBANDS and, at every ionic step, the occupations of ``run`` against
    ``expected``. Raises ``DscfStateError`` at the first step that differs."""
    if run.nbands != nbands:
        raise DscfStateError(
            f"{label}: VASP ran with NBANDS = {run.nbands}, and the INCAR asked for {nbands}. The occupations "
            "were written for the latter, band by band. Rerun on a number of MPI ranks (and NPAR) that "
            f"divides {nbands}."
        )
    if run.ispin != 2:
        raise DscfStateError(f"{label}: the run is not spin-polarised (ISPIN = {run.ispin}).")
    for index, step in enumerate(run.steps):
        differing = step.as_occupations().differs_from(expected)
        if differing:
            spin, kpoint, band = differing[0]
            found = step.as_occupations().channel(spin)[kpoint - 1, band - 1]
            wanted = expected.channel(spin)[kpoint - 1, band - 1]
            raise DscfStateError(
                f"{label}: at ionic step {index + 1} of {len(run.steps)}, band {band} (spin {spin}, k-point "
                f"{kpoint}) has occupation {found:g} where {wanted:g} was asked for ({len(differing)} levels "
                "differ). The run left the constrained state: its energies and geometry describe another "
                "one. See dscf.py's module docstring, part 1, for the VASP versions known to do this."
            )
    return {"nbands": run.nbands, "ionic_steps": len(run.steps), "occupations_kept_at_every_step": True}


def _check_counts(run: OutcarRun, expected: Occupations, *, nbands: int, label: str) -> dict:
    """For a ground-state point: integer occupations and the ground
    state's electron count in each channel. Which bands hold them is the
    ground state's business at that geometry."""
    if run.nbands != nbands:
        raise DscfStateError(f"{label}: VASP ran with NBANDS = {run.nbands}; the setup wrote {nbands}.")
    last = run.steps[-1].occupations
    if (np.abs(last - np.round(last)) > _OCC_TOL).any():
        raise DscfStateError(
            f"{label}: the ground state has partially occupied levels at this geometry, so its energy is "
            "not that of one electronic configuration."
        )
    for spin, index in (("up", 0), ("down", -1)):
        found, wanted = last[index].sum(axis=-1), expected.channel(spin).sum(axis=-1)
        if not np.allclose(found, wanted, atol=_OCC_TOL):
            raise DscfStateError(
                f"{label}: {found[0]:g} spin-{spin} electrons where the relaxed ground state has {wanted[0]:g}. "
                "The moment changed between the two geometries; fix it (NUPDOWN) or treat the two as "
                "different states."
            )
    return {"nbands": run.nbands, "ionic_steps": len(run.steps)}


def _check_relaxed(run: OutcarRun, incar: dict, label: str) -> dict:
    """Refuse a relaxation that ran out of steps above its own force
    criterion."""
    last = run.steps[-1]
    max_force = None if last.forces is None else float(np.linalg.norm(last.forces, axis=1).max())
    record = {"ionic_steps": len(run.steps), "max_force_eV_per_ang": max_force}
    nsw = int(incar.get("NSW", 0))
    ediffg = float(incar.get("EDIFFG", 0.0))
    if nsw and len(run.steps) >= nsw and ediffg < 0 and max_force is not None and max_force > abs(ediffg):
        raise ValueError(
            f"{label}: the relaxation used all NSW = {nsw} steps and its largest force is {max_force:.3f} "
            f"eV/Angstrom, above EDIFFG = {ediffg:g}. The geometry is not the state's minimum; continue "
            "the relaxation from its CONTCAR and WAVECAR."
        )
    return record


def level_ordering(step: IonicStep, changed: dict[str, list[int]], window: int = 3) -> dict:
    """Where the eigenvalues stand against the band indices and the
    occupations, at the Gamma point (the first k-point).

    - ``out_of_order``: per spin, the neighbouring bands near the changed
      ones whose eigenvalues decrease with the index. Under LDIAG = .FALSE.
      that is a level crossing since the ground state.
    - ``expected_inversions``: occupied levels above an empty one where
      one of the two is a changed band. The excitation makes these.
    - ``other_inversions``: any other occupied level above an empty one
      of its channel. Nothing in the setup asked for these.
    """
    out: dict = {"out_of_order": {}, "expected_inversions": [], "other_inversions": []}
    for index, spin in ((0, "up"), (-1, "down")):
        eig, occ = step.eigenvalues[index, 0], step.occupations[index, 0]
        bands = changed.get(spin, [])
        pairs = []
        if bands:
            lo = max(min(bands) - 1 - window, 0)
            hi = min(max(bands) + window, len(eig))
            pairs = [[i + 1, i + 2] for i in range(lo, hi - 1) if eig[i] > eig[i + 1] + _OCC_TOL]
        out["out_of_order"][spin] = pairs
        filled, empty = np.flatnonzero(occ > 0.5), np.flatnonzero(occ < 0.5)
        if len(filled) == 0 or len(empty) == 0:
            continue
        lowest_empty = eig[empty].min()
        for band in filled[eig[filled] > lowest_empty + _OCC_TOL]:
            for hole in empty[eig[empty] < eig[band] - _OCC_TOL]:
                item = {"spin": spin, "occupied_band": int(band) + 1, "empty_band": int(hole) + 1,
                        "eV": float(eig[band] - eig[hole])}
                expected = (int(band) + 1 in bands) or (int(hole) + 1 in bands)
                out["expected_inversions" if expected else "other_inversions"].append(item)
    out["flagged"] = bool(out["other_inversions"]) or any(out["out_of_order"].values())
    return out


def orbital_weights(procar_path: str | Path, changed: dict[str, list[int]]) -> dict[tuple[str, int], np.ndarray]:
    """``{(spin, band): weight on each atom}`` from a PROCAR (LORBIT = 11),
    at the first k-point, summed over l and m."""
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.vasp.outputs import Procar

    data = Procar(str(procar_path)).data
    out = {}
    for spin, key in (("up", Spin.up), ("down", Spin.down)):
        for band in changed.get(spin, []):
            if key not in data:
                raise ValueError(f"{procar_path} has no spin-{spin} block: was the run spin-polarised?")
            out[(spin, band)] = np.asarray(data[key][0, band - 1]).sum(axis=-1)
    return out


def character_similarity(a: np.ndarray, b: np.ndarray, atoms=None) -> float:
    """Cosine similarity of two orbitals' atomic weights, over ``atoms``
    (indices) when given. 1 for the same distribution, 0 for no atom in
    common."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if atoms is not None:
        a, b = a[list(atoms)], b[list(atoms)]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else 0.0


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def parse_dscf_calculation(
    root: str | Path,
    *,
    defect_frac_coords=None,
    radius: float | None = None,
    allow_state_mismatch: bool = False,
    allow_unconverged: bool = False,
) -> dict:
    """The four points of a finished Delta-SCF calculation, checked as in
    module docstring part 3, and the 1D model built on them.

    ``defect_frac_coords`` and ``radius`` (Angstrom) restrict the
    character check to the atoms near the defect, and give the model its
    distances; without them every atom is compared.

    Returns ``four_points`` (a ``photoluminescence.FourPoints``), ``model``
    (``four_point_model``), ``checks`` and ``metadata`` (where every number
    came from, and what was overridden).
    """
    from . import photoluminescence as pl

    if (defect_frac_coords is None) != (radius is None):
        raise ValueError("Give defect_frac_coords and radius together, or neither.")
    root = Path(root)
    manifest = _load_manifest(root)
    if "statics" not in manifest["stages"]:
        raise ValueError(f"{root}: the statics stage has not been set up (generate_dscf_statics).")
    provenance = manifest["provenance"]
    nbands = provenance["nbands"]
    ground_occ, excited_occ = _manifest_occupations(manifest)
    changed = _changed_bands(manifest)
    relax_dir = root / manifest["stages"]["excited"]["dir"]
    names = ("Ag", "Ag_star", "Ae_star", "Ae")
    overridden: list[str] = []

    def state_failure(message: str) -> None:
        if not allow_state_mismatch:
            raise DscfStateError(message + " (allow_state_mismatch=True reads on, and records this.)")
        overridden.append(message)

    with scf_gate(allow_unconverged) as gate:
        require_scf_converged([relax_dir, *(root / name for name in names)], what="Delta-SCF runs")

    runs = {name: read_outcar_run(_require_outcar(root / name)) for name in names}
    relaxation = read_outcar_run(_require_outcar(relax_dir))
    structures = {name: Structure.from_file(root / name / "POSCAR") for name in names}
    for name in names:
        if poscar_sha256(structures[name]) != manifest["stages"]["statics"][name]["poscar_sha256"]:
            raise ValueError(f"{root / name / 'POSCAR'} is not the geometry the setup wrote.")

    checks: dict = {"excited_relax": check_run(relaxation, excited_occ, nbands=nbands, label="excited_relax")}
    relax_incar = {str(k).upper(): v for k, v in Incar.from_file(relax_dir / "INCAR").items()}
    checks["excited_relax"].update(_check_relaxed(relaxation, relax_incar, "excited_relax"))
    for name in names:
        constrained = name.endswith("_star")
        check = (check_run if constrained else _check_counts)(
            runs[name], excited_occ if constrained else ground_occ, nbands=nbands, label=name)
        check["level_ordering"] = level_ordering(runs[name].steps[-1], changed)
        checks[name] = check

    # A static against the relaxation, same geometry and occupations.
    for name, step, which in (("Ag_star", relaxation.steps[0], "first"), ("Ae_star", relaxation.steps[-1], "last")):
        difference = runs[name].steps[-1].energy - step.energy
        checks[name]["energy_minus_relaxation_eV"] = difference
        if abs(difference) > STATIC_VS_RELAX_TOL_EV:
            state_failure(
                f"{name}: the static is {difference:+.4f} eV from the relaxation's {which} ionic step, at the "
                f"same geometry and occupations (tolerance {STATIC_VS_RELAX_TOL_EV:g} eV). One of the two is "
                "in another electronic state."
            )

    atoms = None if radius is None else sites_within(structures["Ag"], defect_frac_coords, radius)
    character: dict = {"atoms_compared": "all" if atoms is None else len(atoms), "radius_ang": radius,
                       "threshold": CHARACTER_SIMILARITY_MIN, "orbitals": []}
    procars = {name: _first_existing(root / name, ("PROCAR",)) for name in ("Ag_star", "Ae_star")}
    if None in procars.values():
        missing = [name for name, path in procars.items() if path is None]
        state_failure(
            f"No PROCAR in {', '.join(missing)}, so the character of the constrained orbitals cannot be "
            "compared. Rerun with LORBIT = 11."
        )
        character["done"] = False
    else:
        weights = {name: orbital_weights(path, changed) for name, path in procars.items()}
        for (spin, band), at_ground in weights["Ag_star"].items():
            at_excited = weights["Ae_star"][(spin, band)]
            similarity = character_similarity(at_ground, at_excited, atoms)
            record = {"spin": spin, "band": band, "similarity": similarity}
            if atoms is not None:
                record["weight_within_radius"] = {
                    "Ag_star": float(at_ground[atoms].sum() / at_ground.sum()) if at_ground.sum() else 0.0,
                    "Ae_star": float(at_excited[atoms].sum() / at_excited.sum()) if at_excited.sum() else 0.0,
                }
            character["orbitals"].append(record)
            if similarity < CHARACTER_SIMILARITY_MIN:
                state_failure(
                    f"Band {band} (spin {spin}) changed character between Ag_star and Ae_star: the cosine "
                    f"similarity of its atomic weights is {similarity:.2f}, below {CHARACTER_SIMILARITY_MIN}. "
                    "The relaxation ended in another excited state than the one it started in."
                )
        character["done"] = True
    checks["character"] = character

    four_points = pl.FourPoints(
        ground_structure=structures["Ag"], excited_structure=structures["Ae_star"],
        E_Ag=runs["Ag"].steps[-1].energy, E_Ag_star=runs["Ag_star"].steps[-1].energy,
        E_Ae_star=runs["Ae_star"].steps[-1].energy, E_Ae=runs["Ae"].steps[-1].energy,
        forces_Ag_star=runs["Ag_star"].steps[-1].forces, forces_Ae=runs["Ae"].steps[-1].forces,
        transition="dscf",
    )
    model = pl.four_point_model(four_points, defect_frac_coords=defect_frac_coords)
    metadata = {
        "technique": "photoluminescence",
        "transition": "dscf",
        "energy": "energy(sigma->0) of each OUTCAR's last ionic step",
        "energies_eV": {name: runs[name].steps[-1].energy for name in names},
        "sources": {name: str(runs[name].path) for name in names},
        "ground_poscar_sha256": provenance["ground_poscar_sha256"],
        "excited_poscar_sha256": provenance["excited_poscar_sha256"],
        "nelect": provenance["nelect"],
        "nbands": nbands,
        "excitation": provenance["excitation"],
        "ground_occupations": provenance["ground_occupations"],
        "excited_occupations": provenance["excited_occupations"],
        "spin_flip_allowed": provenance["spin_flip_allowed"],
        "algo": provenance["algo"],
        "mass_table": pl.MASS_TABLE,
        "approximations": [
            "Delta-SCF: one Kohn-Sham configuration stands for the excited state",
            "1D model: one effective mode along the line between the two geometries, harmonic",
        ],
        "state_checks_overridden": overridden,
        **gate.provenance(),
    }
    return {"four_points": four_points, "model": model, "checks": checks, "metadata": metadata}


def parse_dscf_check(root: str | Path, energy_tol_eV: float = 1e-3) -> dict:
    """Read the reordering check. ``passed`` when the run kept the
    reordered occupations, stopped after one ionic step, and its energy is
    within ``energy_tol_eV`` of ``Ae_star``'s. The number of SCF steps of
    that ionic step is reported; the paper's criterion is "a single step"."""
    root = Path(root)
    manifest = _load_manifest(root)
    stage = manifest["stages"].get("check")
    if stage is None:
        raise ValueError(f"{root}: the reordering check has not been set up (generate_dscf_check).")
    nbands = manifest["provenance"]["nbands"]
    directory = root / stage["dir"]
    require_scf_converged([directory], what="reordering check")
    run = read_outcar_run(_require_outcar(directory))
    expected = Occupations.from_incar_tags(stage["occupations"]["FERWE"], stage["occupations"]["FERDO"], nbands)
    kept = True
    try:
        check_run(run, expected, nbands=nbands, label="check")
    except DscfStateError:
        kept = False
    from ._convergence import scf_convergence

    loops = [loop.steps for check in scf_convergence(directory) for loop in check.loops]
    difference = run.steps[0].energy - stage["reference_energy_eV"]
    return {
        "passed": bool(kept and len(run.steps) == 1 and abs(difference) < energy_tol_eV),
        "occupations_kept": kept,
        "ionic_steps": len(run.steps),
        "scf_steps_first_ionic_step": loops[0] if loops else None,
        "energy_minus_Ae_star_eV": difference,
        "energy_tol_eV": energy_tol_eV,
    }


# ---------------------------------------------------------------------------
# WAVECAR
# ---------------------------------------------------------------------------

_WAVECAR_TAGS = (45200, 45210, 53300, 53310)


def reorder_wavecar(source: str | Path, target: str | Path, order: np.ndarray) -> dict:
    """Write ``target``, the WAVECAR ``source`` with its bands permuted:
    slot ``j`` of spin ``s``, k-point ``k`` takes band ``order[s, k, j]``
    (from 0) of the source.

    Layout assumed (the one pymatgen's ``Wavecar`` reads): fixed-length
    records; record 1 holds the record length, ISPIN and a format tag;
    record 2 NKPTS, NBANDS and the cell; then, for each spin and k-point,
    one record with the plane-wave count, the k-vector and (Re e, Im e,
    occupation) for each band, followed by one record of coefficients per
    band. Anything else is refused. **Not tested on a WAVECAR written by
    VASP** (module docstring, part 4).
    """
    source, target = Path(source), Path(target)
    order = np.asarray(order, dtype=int)
    size = source.stat().st_size
    with open(source, "rb") as src:
        recl, nspin, tag = (int(round(x)) for x in np.frombuffer(src.read(24), dtype="<f8"))
        if tag not in _WAVECAR_TAGS or recl < 48 or nspin not in (1, 2) or size % recl:
            raise ValueError(f"{source} does not look like a WAVECAR (record length {recl}, ISPIN {nspin}, tag {tag}).")
        src.seek(recl)
        nkpts, nbands = (int(round(x)) for x in np.frombuffer(src.read(16), dtype="<f8"))
        if size != recl * (2 + nspin * nkpts * (nbands + 1)):
            raise ValueError(
                f"{source} is {size} bytes; {nspin} spin(s) x {nkpts} k-point(s) x {nbands} bands of record "
                f"length {recl} would be {recl * (2 + nspin * nkpts * (nbands + 1))}. The layout is not the "
                "one this function knows, so nothing is written."
            )
        if order.shape != (nspin, nkpts, nbands) or (np.sort(order, axis=-1) != np.arange(nbands)).any():
            raise ValueError(
                f"order must be a permutation of {nbands} bands for each of {nspin} spin(s) and {nkpts} "
                f"k-point(s); got shape {order.shape}."
            )
        if (4 + 3 * nbands) * 8 > recl:
            raise ValueError(f"{source}: the band table does not fit one record; unknown layout.")
        with open(target, "wb") as dst:
            src.seek(0)
            dst.write(src.read(2 * recl))
            for s in range(nspin):
                for k in range(nkpts):
                    base = (2 + (s * nkpts + k) * (nbands + 1)) * recl
                    src.seek(base)
                    header = bytearray(src.read(recl))
                    table = np.frombuffer(bytes(header[32:32 + 24 * nbands]), dtype="<f8").reshape(nbands, 3)
                    header[32:32 + 24 * nbands] = table[order[s, k]].tobytes()
                    dst.write(header)
                    for old in order[s, k]:
                        src.seek(base + (1 + int(old)) * recl)
                        dst.write(src.read(recl))
    return {"record_length": recl, "nspin": nspin, "nkpts": nkpts, "nbands": nbands, "format_tag": tag}
