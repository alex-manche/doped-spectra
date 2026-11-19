"""Did a VASP run's electronic SCF converge? Decided from the run's own
files, before anything reads its forces or properties.

Why this exists
---------------
VASP exits normally when it reaches NELM without meeting EDIFF. The
outputs are complete, down to the "General timing" footer, and Slurm
says COMPLETED. The forces, dielectric tensors, Born charges, EFGs,
hyperfine tensors, core levels and optical data in them are then those
of whatever density the last step had. On 2026-10-24, 123 of the 126
displacement statics of the NFPP IR local-mode array (BlueBEAR job
58424556) ended at NELM = 200 with a last energy change of 1e-6 to 5e-3
eV against EDIFF 1e-8, and nothing in the package noticed. A Hessian
built from those forces is noise.

How it is decided
-----------------
VASP stops an SCF loop early only when the loop has converged. So a loop
with fewer steps than NELM converged. A loop that ran all NELM steps
converged only if its last step met EDIFF anyway: |dE| and |d eps| below
EDIFF in OSZICAR, as VASP's own test reads, or the OUTCAR's "aborting loop
because EDIFF is reached" line. Every loop in the file is judged: each
ionic step of a relaxation (each is a set of training forces) and each
linear-response loop of a LEPSILON run. A reader that uses only a
relaxation's last ionic step (``xrd.elastic_dipole``'s stresses) judges
only the last loop (``final_only``); ``mlip_training_data`` drops the
ionic steps at NELM and keeps the rest.

The evidence, in order:

1. ``OSZICAR``, against NELM and EDIFF from the ``INCAR`` beside it
   (VASP's defaults, 60 and 1e-4, for a tag the INCAR does not set). If
   there is no INCAR, the values the run recorded in its OUTCAR or
   vasprun.xml.
2. ``vasprun.xml``, against its own ``<parameters>``. Its ``<scstep>``
   list per ionic step is the step count. A LEPSILON run appends its
   linear-response steps to the same list, so there the ground-state loop
   ends at its first step with the full energy breakdown, as pymatgen's
   ``Vasprun.converged_electronic`` reads it.
3. ``OUTCAR``, against its own header: its ``Iteration`` lines, energy
   changes and "aborting loop" lines.

A reader that reads a particular file (a renamed vasprun.xml, say) puts
that file second, after OSZICAR. A gzipped copy of any of the three is
read as well. A directory with none of them, or only a pruned one (no
steps, or no NELM), cannot be judged and is read as before: the test
fixtures built by hand are like that, and real runs are not.

One step by design
------------------
A run with NELM = 1 asked for one step. It is not an SCF and is not
judged. The package's own two cases:

- the second stage of a two-stage optical run (ALGO = Exact, NELM = 1,
  ISTART = 1): one exact diagonalisation with many empty bands, on the
  ground state of stage 1;
- ``inputs.nmr_hyperfine_incar(post_scf=True)``: ISTART = 1, NELM = 1, the
  hyperfine tensors of an already converged WAVECAR.

Such a step is only as good as the ground state it read. When that ground
state was run in the same directory and kept as ``OSZICAR.stage1``,
``OUTCAR.stage1`` or ``vasprun.xml.stage1`` (with ``INCAR.stage1``), as
studies/2026-10-23_nfpp_tier1's job.sh keeps it, it is judged too,
like any run. A ground state run anywhere else cannot be seen from here.

Opting out
----------
``allow_unconverged=True`` (CLI ``--allow-unconverged``) reads the runs
anyway. It warns, and the runs it let through go into the provenance of
whatever is built from them, under ``scf_convergence``.

Every public reader takes the argument and opens a ``scf_gate`` with it;
the readers it calls, down to a bulk filler's force constants, check
under that gate rather than taking the argument themselves. An enclosing
gate that allows unconverged runs allows them for every reader inside it,
as ``numpy.errstate`` does for floating-point errors, and the runs let
through come back to it for its provenance. So a parse function that
owns the provenance does not have to know which of its readers read
which run.

FEFF sites go through the same gate. FEFF writes ``xmu.dat`` after an
SCF that ran out of iterations, and says so only in its log;
``backends/feff.py`` reads that log and hands the sites to
``refuse_or_let_through``, as ``require_scf_converged`` does with VASP
runs. So ``--allow-unconverged`` and the ``scf_convergence`` record
cover both.
"""

from __future__ import annotations

import contextvars
import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

from ._outcar import _FLOAT, _float

__all__ = [
    "ScfLoop",
    "ScfCheck",
    "ScfGate",
    "scf_convergence",
    "scf_gate",
    "require_scf_converged",
    "refuse_or_let_through",
    "UnconvergedScfWarning",
]

# VASP's own defaults for an INCAR that does not set them.
NELM_DEFAULT = 60
EDIFF_DEFAULT = 1e-4

# How many unconverged runs a refusal lists one by one; the rest are counted.
_LISTED = 10


class UnconvergedScfWarning(UserWarning):
    """Unconverged runs read anyway, with ``allow_unconverged=True``."""


@dataclass(frozen=True)
class ScfLoop:
    """One SCF loop: its step count and how its last step ended.

    ``last_de``/``last_deps`` are the last step's total-energy and
    band-structure-energy changes (eV), ``None`` where the file does not
    print them. ``reached_ediff`` is the OUTCAR's own statement ("aborting
    loop because EDIFF is reached"), ``None`` from the other files."""

    steps: int
    last_de: float | None = None
    last_deps: float | None = None
    reached_ediff: bool | None = None

    def converged(self, nelm: int, ediff: float) -> bool:
        if self.steps < nelm:
            return True
        if self.reached_ediff is not None:
            return self.reached_ediff
        if self.last_de is None:
            return False
        return abs(self.last_de) < ediff and (self.last_deps is None or abs(self.last_deps) < ediff)


@dataclass(frozen=True)
class ScfCheck:
    """What one run's files say about its SCF.

    ``source`` is the file the loops were read from; ``nelm`` and
    ``ediff`` the values they are judged against, and ``settings_from``
    the file those came from."""

    source: Path
    loops: tuple[ScfLoop, ...]
    nelm: int
    ediff: float
    settings_from: Path

    @property
    def run(self) -> Path:
        return self.source.parent

    @property
    def single_step(self) -> bool:
        """NELM = 1: one step by design, not an SCF (module docstring)."""
        return self.nelm == 1

    @property
    def unconverged_loops(self) -> list[int]:
        """0-based indices of the loops that reached NELM short of EDIFF."""
        if self.single_step:
            return []
        return [i for i, loop in enumerate(self.loops) if not loop.converged(self.nelm, self.ediff)]

    @property
    def converged(self) -> bool:
        return not self.unconverged_loops

    def describe(self) -> str:
        """``<run>: 200 SCF steps, NELM = 200, last dE 3.1e-03 eV against
        EDIFF 1e-08 (OSZICAR)``, for its first unconverged loop."""
        bad = self.unconverged_loops
        index = bad[0] if bad else len(self.loops) - 1
        loop = self.loops[index]
        where = f"SCF loop {index + 1} of {len(self.loops)}" if len(self.loops) > 1 else "SCF"
        de = "not printed" if loop.last_de is None else f"{loop.last_de:.1e} eV"
        more = f"; {len(bad) - 1} more loop(s) like it" if len(bad) > 1 else ""
        return (
            f"{self.run}: {where} ran {loop.steps} steps, NELM = {self.nelm}, last dE {de} "
            f"against EDIFF {self.ediff:.0e} ({self.source.name}{more})"
        )

    def record(self) -> dict:
        """JSON-ready, for the provenance of anything built from this run."""
        bad = self.unconverged_loops
        loop = self.loops[bad[0] if bad else -1]
        return {
            "run": str(self.run),
            "source": self.source.name,
            "loops": len(self.loops),
            "unconverged_loops": len(bad),
            "steps": loop.steps,
            "nelm": self.nelm,
            "last_de_ev": loop.last_de,
            "ediff_ev": self.ediff,
        }


# ---------------------------------------------------------------------------
# Settings: NELM and EDIFF
# ---------------------------------------------------------------------------

_INCAR_TAG_RE = re.compile(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$")


def _incar_settings(path: Path) -> tuple[int, float]:
    """NELM and EDIFF as VASP read them from this INCAR."""
    tags: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        line = re.split(r"[#!]", line, maxsplit=1)[0]
        for statement in line.split(";"):
            match = _INCAR_TAG_RE.match(statement)
            if match:
                tags[match.group(1).upper()] = match.group(2)
    nelm = int(float(tags["NELM"].split()[0])) if "NELM" in tags else NELM_DEFAULT
    ediff = _float(tags["EDIFF"].split()[0]) if "EDIFF" in tags else EDIFF_DEFAULT
    return nelm, ediff


# The OUTCAR's parameter block ("   NELM   =    200;   NELMIN=  2; ...",
# "   EDIFF  = 0.1E-07   stopping-criterion for ELM"), and VASP 6's echo of
# the INCAR at the top ("   NELM = 200"). EDIFFG does not match.
_OUTCAR_NELM_RE = re.compile(r"^\s*NELM\s*=\s*(\d+)")
_OUTCAR_EDIFF_RE = re.compile(rf"^\s*EDIFF\s*=\s*({_FLOAT})")
_ITERATION_RE = re.compile(r"Iteration\s+(\d+)\s*\(\s*(\d+)\s*\)")
_ENERGY_CHANGE_RE = re.compile(rf"total energy-change \(2\. order\)\s*:\s*({_FLOAT})\s*\(\s*({_FLOAT})\s*\)")
_ABORT_RE = re.compile(r"aborting loop")


def _outcar_settings(path: Path) -> tuple[int, float] | None:
    from monty.io import zopen

    nelm = ediff = None
    with zopen(path, "rt", errors="replace") as handle:
        for line in handle:
            if _ITERATION_RE.search(line):
                break
            if (match := _OUTCAR_NELM_RE.match(line)) is not None:
                nelm = int(match.group(1))
            elif (match := _OUTCAR_EDIFF_RE.match(line)) is not None:
                ediff = _float(match.group(1))
    if nelm is None or ediff is None:
        return None
    return nelm, ediff


# ---------------------------------------------------------------------------
# The three readers: loops, plus the settings each file records itself
# ---------------------------------------------------------------------------

# "DAV:   1    -0.425437836349E+03   -0.42544E+03   -0.27495E+04  6496   0.973E+02"
# The prefix names the algorithm (DAV, RMM, CG, SDA, DMP, ...); its width
# varies, so it is matched loosely. The numbers are found rather than split,
# since VASP's fixed-width fields can run into each other. ALGO = All
# writes some steps with " trl" in the label's place and no colon
# (" trl  11 ..."); a reader of labelled steps alone ends such a loop a
# step or more early, and a run that stopped at NELM on one passes.
_OSZICAR_STEP_RE = re.compile(r"^\s*(?:[A-Za-z][A-Za-z ]{0,3}:\s*|[A-Za-z]{3}\s+)(\d+)\s+(.*)$")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[EeDd][-+]?\d+)?")
_IONIC_STEP_RE = re.compile(r"\bF=")


def _oszicar_loops(path: Path) -> list[ScfLoop]:
    """Every SCF loop in an OSZICAR. A loop ends at an ionic step's
    ``F=`` line, or where the step count starts again (a linear-response
    loop)."""
    from monty.io import zopen

    loops: list[ScfLoop] = []
    current: list[tuple[int, float | None, float | None]] = []

    def close() -> None:
        if current:
            steps, de, deps = current[-1]
            loops.append(ScfLoop(steps=steps, last_de=de, last_deps=deps))
            current.clear()

    with zopen(path, "rt", errors="replace") as handle:
        for line in handle:
            match = _OSZICAR_STEP_RE.match(line)
            if match is None:
                if _IONIC_STEP_RE.search(line):
                    close()
                continue
            step = int(match.group(1))
            if current and step <= current[-1][0]:
                close()
            numbers = [_float(raw) for raw in _NUMBER_RE.findall(match.group(2))[:3]]
            de = numbers[1] if len(numbers) > 1 else None
            deps = numbers[2] if len(numbers) > 2 else None
            current.append((step, de, deps))
    close()
    return loops


def _outcar_loops(path: Path) -> list[ScfLoop]:
    """Every SCF loop in an OUTCAR, from its ``Iteration  I(  N)`` lines.
    A ground-state loop prints its energy change per step; a
    linear-response loop does not, and is judged on its steps and its
    "aborting loop" line."""
    from monty.io import zopen

    loops: list[ScfLoop] = []
    steps = 0
    de = deps = None
    reached: bool | None = None

    def close() -> None:
        if steps:
            loops.append(ScfLoop(steps=steps, last_de=de, last_deps=deps, reached_ediff=bool(reached)))

    with zopen(path, "rt", errors="replace") as handle:
        for line in handle:
            if (match := _ITERATION_RE.search(line)) is not None:
                step = int(match.group(2))
                if steps and step <= steps:
                    close()
                    de = deps = None
                    reached = None
                steps = step
            elif (match := _ENERGY_CHANGE_RE.search(line)) is not None:
                de, deps = _float(match.group(1)), _float(match.group(2))
            elif _ABORT_RE.search(line):
                # VASP 6 also writes "aborting loop EDIFF was not reached
                # (unconverged)"; VASP 5 writes nothing then.
                reached = "EDIFF is reached" in line
    close()
    return loops


# What every <scstep> but the first and last of a loop carries.
_PARTIAL_ENERGY = {"e_fr_energy", "e_wo_entrp", "e_0_energy"}


def _vasprun_scan(path: Path) -> tuple[list[ScfLoop], tuple[int, float] | None]:
    """The SCF loops of a vasprun.xml, one per ``<calculation>``, and the
    NELM and EDIFF its parameters record."""
    import xml.etree.ElementTree as ET

    from monty.io import zopen

    values: dict[str, str] = {}
    loops: list[ScfLoop] = []
    scsteps: list[tuple[frozenset, float | None]] = []
    in_calculation = False
    try:
        with zopen(path, "rb") as handle:
            for event, element in ET.iterparse(handle, events=("start", "end")):
                if event == "start":
                    if element.tag == "calculation":
                        in_calculation = True
                        scsteps = []
                    continue
                if element.tag == "i" and not in_calculation:
                    name = element.attrib.get("name")
                    if name in ("NELM", "EDIFF", "LEPSILON") and element.text:
                        values[name] = element.text.strip()
                elif element.tag == "scstep":
                    energy = element.find("energy")
                    names = frozenset(i.attrib.get("name") for i in energy.findall("i")) if energy is not None else frozenset()
                    free = energy.find("i[@name='e_fr_energy']") if energy is not None else None
                    scsteps.append((names, _float(free.text.split()[0]) if free is not None and free.text else None))
                    element.clear()
                elif element.tag == "calculation":
                    in_calculation = False
                    if scsteps:
                        loops.append(_vasprun_loop(scsteps, _true(values.get("LEPSILON"))))
                    element.clear()
    except ET.ParseError:
        # A run still going, or killed: what was written before the break
        # stands, as it does for the other two files.
        if in_calculation and scsteps:
            loops.append(_vasprun_loop(scsteps, _true(values.get("LEPSILON"))))
    if "NELM" not in values or "EDIFF" not in values:
        return loops, None
    return loops, (int(float(values["NELM"])), _float(values["EDIFF"]))


def _true(logical: str | None) -> bool:
    return (logical or "F").strip().upper().lstrip(".").startswith("T")


def _vasprun_loop(scsteps: list[tuple[frozenset, float | None]], lepsilon: bool) -> ScfLoop:
    steps = len(scsteps)
    if lepsilon:
        # The ground-state loop ends at its first step, after the first,
        # that carries the full energy breakdown; LEPSILON's linear-response
        # steps follow it in the same list (pymatgen's reading).
        for index in range(1, len(scsteps)):
            if scsteps[index][0] != _PARTIAL_ENERGY:
                steps = index + 1
                break
    energies = [energy for _, energy in scsteps[:steps]]
    last_de = energies[-1] - energies[-2] if len(energies) > 1 and None not in energies[-2:] else None
    return ScfLoop(steps=steps, last_de=last_de)


# ---------------------------------------------------------------------------
# One run (and its stages)
# ---------------------------------------------------------------------------


def _existing(directory: Path, name: str) -> Path | None:
    for candidate in (directory / name, directory / f"{name}.gz"):
        if candidate.exists():
            return candidate
    return None


def _kind(path: Path) -> str | None:
    name = path.name.upper()
    for kind in ("OSZICAR", "OUTCAR"):
        if kind in name:
            return kind
    return "vasprun.xml" if "VASPRUN" in name or name.endswith((".XML", ".XML.GZ")) else None


def _judge(directory: Path, suffix: str, preferred: Path | None) -> ScfCheck | None:
    """The first file of ``directory`` (names ending in ``suffix``) that
    can tell, in the order of the module docstring."""
    candidates: list[tuple[str, Path]] = []
    oszicar = _existing(directory, f"OSZICAR{suffix}")
    if oszicar is not None:
        candidates.append(("OSZICAR", oszicar))
    if preferred is not None and _kind(preferred) not in (None, "OSZICAR"):
        candidates.append((_kind(preferred), preferred))
    for kind in ("vasprun.xml", "OUTCAR"):
        path = _existing(directory, f"{kind}{suffix}")
        if path is not None and all(path != seen for _, seen in candidates):
            candidates.append((kind, path))

    for kind, path in candidates:
        if not path.exists():
            continue
        if kind == "OSZICAR":
            loops = _oszicar_loops(path)
            settings, settings_from = _oszicar_settings(directory, suffix)
        elif kind == "OUTCAR":
            loops = _outcar_loops(path)
            settings, settings_from = _outcar_settings(path), path
        else:
            loops, settings = _vasprun_scan(path)
            settings_from = path
        if loops and settings is not None:
            nelm, ediff = settings
            return ScfCheck(path, tuple(loops), nelm, ediff, settings_from)
    return None


def _oszicar_settings(directory: Path, suffix: str) -> tuple[tuple[int, float] | None, Path | None]:
    incar = directory / f"INCAR{suffix}"
    if incar.exists():
        return _incar_settings(incar), incar
    outcar = _existing(directory, f"OUTCAR{suffix}")
    if outcar is not None and (settings := _outcar_settings(outcar)) is not None:
        return settings, outcar
    vasprun = _existing(directory, f"vasprun.xml{suffix}")
    if vasprun is not None:
        return _vasprun_scan(vasprun)[1], vasprun
    return None, None


_STAGE_RE = re.compile(r"^(?:OSZICAR|OUTCAR|vasprun\.xml)(\.stage\d+)(?:\.gz)?$")


def scf_convergence(path: str | Path) -> list[ScfCheck]:
    """What the run at ``path`` (its directory, or a file in it that a
    reader reads) says about its SCF: one ``ScfCheck`` for each earlier
    stage kept as ``*.stageN`` and one for the run itself. Empty when
    nothing there can tell (module docstring), and for a path that does
    not exist: its directory's files may belong to another run."""
    path = Path(path)
    if not path.exists():
        return []
    directory, preferred = (path, None) if path.is_dir() else (path.parent, path)
    suffixes = sorted({m.group(1) for p in directory.iterdir() if (m := _STAGE_RE.match(p.name))})
    checks = []
    for suffix in [*suffixes, ""]:
        check = _judge(directory, suffix, preferred if not suffix else None)
        if check is not None:
            checks.append(check)
    return checks


# ---------------------------------------------------------------------------
# Refusing, or letting through and recording
# ---------------------------------------------------------------------------


class ScfGate:
    """What ``require_scf_converged`` (and the FEFF backend's log check)
    does inside a ``with`` block of this gate: refuse, or (``allow``) let
    unconverged runs through into ``overridden``.

    A gate can be entered more than once, so a function whose readers sit
    in several places wraps each and reports once. An enclosing gate that
    allows unconverged runs allows them here too, and receives the runs
    let through when each block ends."""

    def __init__(self, allow_unconverged: bool = False):
        self.requested = bool(allow_unconverged)
        self.allow = self.requested
        self.overridden: list[ScfCheck] = []
        self._entries: list[tuple[contextvars.Token, ScfGate | None, int]] = []

    def __enter__(self) -> "ScfGate":
        outer = _GATE.get()
        self.allow = self.requested or (outer is not None and outer.allow)
        self._entries.append((_GATE.set(self), outer, len(self.overridden)))
        return self

    def __exit__(self, *exc) -> None:
        token, outer, start = self._entries.pop()
        _GATE.reset(token)
        if outer is not None:
            outer.overridden.extend(self.overridden[start:])

    def provenance(self) -> dict:
        """``{"scf_convergence": ...}`` when unconverged runs were allowed,
        listing the ones let through (each once); ``{}`` otherwise."""
        if not self.allow:
            return {}
        seen: dict[Path, ScfCheck] = {}
        for check in self.overridden:
            seen.setdefault(check.source.resolve(), check)
        return {"scf_convergence": {"allow_unconverged": True,
                                    "unconverged": [check.record() for check in seen.values()]}}


_GATE: contextvars.ContextVar[ScfGate | None] = contextvars.ContextVar("scf_gate", default=None)


def scf_gate(allow_unconverged: bool = False) -> ScfGate:
    """``with scf_gate(allow_unconverged) as gate:`` around a reader's
    reads; ``gate.provenance()`` for what it builds."""
    return ScfGate(allow_unconverged)


def require_scf_converged(
    paths: Iterable[str | Path], what: str = "VASP runs", final_only: bool = False,
) -> list[ScfCheck]:
    """Refuse (``ValueError``) when any run among ``paths`` (directories,
    or the files a reader reads) stopped at NELM short of EDIFF.

    Inside a ``scf_gate(allow_unconverged=True)`` block they are read
    anyway: a warning names them, and they are returned and kept on the
    gate for its provenance. ``what`` names the runs in the messages
    ("displacement runs", "LEPSILON runs", ...). ``final_only`` judges
    only each run's last SCF loop: for a reader of a relaxation's final
    ionic step, whose earlier steps it never uses."""
    paths = list(paths)
    checks = [check for path in paths for check in scf_convergence(path)]
    if final_only:
        checks = [replace(check, loops=check.loops[-1:]) for check in checks]
    return refuse_or_let_through(
        [check for check in checks if not check.converged],
        lambda runs: (
            f"The electronic SCF did not converge in {runs} of {len(paths)} {what}: "
            "VASP stopped at NELM short of EDIFF, so what they print belongs to an "
            "unfinished density."
        ),
        "VASP exits normally at NELM, so the job looks finished. Rerun these with "
        "an SCF that converges (docs/pitfalls.md, 'VASP exits 0 at NELM'), or read them anyway "
        "with allow_unconverged=True (CLI: --allow-unconverged), which is recorded.",
    )


def refuse_or_let_through(failed: list, headline: Callable[[int], str], remedy: str) -> list:
    """The end of every SCF check: refuse ``failed`` (``ValueError``), or,
    inside a ``scf_gate(allow_unconverged=True)`` block, warn and keep
    them on the gate for its provenance.

    ``require_scf_converged`` ends here, and so does the FEFF backend's
    check of its sites' logs (``backends.feff.require_feff_scf_converged``),
    so one gate and one ``--allow-unconverged`` cover both codes. Each of
    ``failed`` needs ``source`` (a path), ``run``, ``describe()`` and
    ``record()``, as ``ScfCheck`` has. ``headline(runs)`` opens the
    message, for the number of runs left once those the gate already let
    through are dropped; ``remedy`` closes a refusal."""
    gate = _GATE.get()
    if failed and gate is not None and gate.allow:
        # A run already let through by this gate is not warned about twice.
        seen = {check.source.resolve() for check in gate.overridden}
        failed = [check for check in failed if check.source.resolve() not in seen]
    if not failed:
        return []
    lines = [check.describe() for check in failed[:_LISTED]]
    if len(failed) > _LISTED:
        lines.append(f"... and {len(failed) - _LISTED} more")
    summary = headline(len({check.run for check in failed})) + "\n  " + "\n  ".join(lines)
    if gate is None or not gate.allow:
        raise ValueError(summary + "\n" + remedy)
    warnings.warn(summary + "\nRead anyway (allow_unconverged=True); recorded.",
                  UnconvergedScfWarning, stacklevel=3)
    gate.overridden.extend(failed)
    return failed
