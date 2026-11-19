"""Minimal, non-eager construction of pymatgen's ``Outcar`` -- for the
handful of ``Outcar.read_*`` methods this package actually calls
(``read_freq_dielectric``, ``read_avg_core_poten``, ``read_core_state_
eigen``, ``read_nmr_efg_tensor``, ``read_lepsilon``), never the object's
own eager, all-or-nothing ``__init__`` parse.

Why this exists
----------------
``pymatgen.io.vasp.outputs.Outcar.__init__`` unconditionally parses the
whole OUTCAR the moment it's constructed -- NBANDS, "total plane-waves
NPLWV=", final energies, magnetisation, drift, ... -- **none of which any
reader in this package needs**: every caller here constructs an ``Outcar``
purely to call one specific ``read_*`` method afterwards. A real, observed
break (confirmed directly, not assumed): as of pymatgen 2026.5.4 (the
current latest at the time this was written), ``Outcar.__init__`` indexes
straight into the "total plane-waves NPLWV=" regex match
(``self.data["nplwv"][0][0]``) with no guard for zero matches, raising a
bare ``IndexError: list index out of range`` if that exact line is
missing -- reproduced directly against a hand-built OUTCAR containing only
a dielectric-function block, nothing else. This is not a hypothetical
"pymatgen might do this one day" concern: it is pymatgen's *current*
behaviour, and it means **every** new field ``Outcar.__init__`` decides to
require unconditionally breaks every reader in this package that only ever
wanted one, unrelated, already-complete block -- and, just as importantly,
breaks on a genuinely *truncated* real OUTCAR too (a job killed before
that particular line was written), not just an incomplete synthetic test
fixture.

The fix: skip ``__init__`` entirely (``Outcar.__new__(Outcar)``, not
``Outcar(path)``) and set only the two attributes the ``read_*`` methods
this package actually calls depend on -- checked directly against each
one's source:

- ``read_freq_dielectric``, ``read_avg_core_poten``, ``read_core_state_
  eigen``: re-read the file directly via their own ``zopen(self.filename,
  ...)`` call -- need only ``self.filename``.
- ``read_nmr_efg_tensor`` (built on ``self.read_table_pattern``): falls
  back to re-reading ``self.filename`` when ``self._text`` isn't set (it
  isn't, here), and stashes its result in ``self.data`` -- needs
  ``self.filename`` and ``self.data`` (a plain ``dict``).
- ``read_lepsilon`` (built on ``micro_pyawk(self.filename, search,
  self)``): needs only ``self.filename`` -- attributes it wants to record
  (``dielectric_tensor``, ...) are set dynamically via ``setattr`` on
  whatever object is passed in.

None of them touch anything else ``__init__`` would otherwise set up
(``efermi``, ``final_energy``, ``nelect``, the NPLWV fields that crash,
...), so this is a safe, surgical bypass, not a fragile guess -- but it
does rely on ``self.filename``/``self.data`` staying the attribute names
these methods read, which is an internal-implementation-detail risk
accepted deliberately here (see below for why this and not the
alternative).

Same fix, same reasoning, as ``nmr.py``'s own ``_parse_csa_block``
--------------------------------------------------------------------
This package already hit this exact failure class once before: a real
VASP 6.6.0 LCHIMAG OUTCAR made ``Outcar.__init__`` crash (via ``Outcar.
read_chemical_shielding()``, called unconditionally from ``__init__`` the
moment it saw ``LCHIMAG=T``) before ``nmr.py`` could read anything at all
-- fixed there by hand-rolling a parser for the one block actually needed
(the CSA tensor block), not by trying to keep pymatgen's ``Outcar``
satisfied. The difference here: the *actual* block-parsing logic in each
``read_*`` method above (regex/table parsing already written, tested and
maintained by pymatgen) is fine and not worth re-deriving by hand -- only
``__init__``'s eager, unrelated, unconditional pre-parse is the problem,
so only that is skipped.

The alternative considered and rejected: keep constructing ``Outcar``
normally, and instead make every synthetic test fixture "complete" (add
whatever pymatgen's ``__init__`` currently requires, via one shared
fixture-building helper) rather than touching this package's own code.
Rejected because it only ever protects the *test suite* against pymatgen's
next added requirement, one field at a time, after the fact -- it does
nothing for a real, truncated production OUTCAR (a job killed mid-run),
which hits the exact same ``IndexError`` at exactly the same place, for
real users, not just in CI.

Also here: ``read_final_density``
---------------------------------
A line scan of what a finished OUTCAR says about its last charge
density: the header's ``NELECT`` (what the run was asked for), the
``number of electron ... magnetization ...`` summary VASP writes
alongside every density (what it actually converged to), and the
magnetisation components printed there. It lives in this module rather
than in whichever analysis module happens to want it, because it is
about reading an OUTCAR and nothing else -- ``xps.py`` checks core-hole
calculations with it today, and ``xas.py``'s own multi-site sets are the
obvious next caller. It is a plain line scan rather than another
``read_pattern`` call for the same reason ``nmr_validity.py``'s block
readers are: a scan cannot backtrack, and cannot be surprised by what
else is in the file.

Reading ``NELECT`` alongside the converged count is what makes the check
work on **one** calculation. Comparing several calculations with each
other only catches a set that disagrees *internally*; a set where every
member drifted the same way looks perfectly consistent, and is just as
wrong. The reference is in the file, so use it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymatgen.io.vasp.outputs import Outcar

__all__ = ["load_outcar_for_reading", "read_optional_table", "read_final_density",
           "FinalDensity", "NELECT_HEADER_RE", "no_core_potentials_message"]

_ICORELEVEL_RE = re.compile(r"\bICORELEVEL\s*=\s*([12])\b")
_FIRST_ITERATION_RE = re.compile(r"Iteration\s+1\(\s*1\)")


def no_core_potentials_message(outcar_path: str | Path) -> str:
    """What to say of an OUTCAR with no "average (electrostatic) potential
    at core" block: what kind of run it is, and which run has the block.

    VASP leaves the block out of a core-level run (ICORELEVEL = 1 or 2, so
    every XPS and core-hole XAS run), in every version seen: both 6.6.0
    fixtures here, the 5.4.4 one, and all 261 core-level OUTCARs in the
    group's store (5.3.5 to 6.3.0, 2026-11-17) are complete and have none.
    The cell's potential then has to come from another run of the same cell.
    """
    from monty.io import zopen

    level = None
    with zopen(Path(outcar_path), "rt", errors="replace") as handle:
        for line in handle:
            match = _ICORELEVEL_RE.search(line)
            if match:
                level = int(match.group(1))
                break
            if _FIRST_ITERATION_RE.search(line):  # past the parameter listing
                break
    start = (f"No core-potential data found in {outcar_path}: it has no "
             '"average (electrostatic) potential at core" block.')
    if level is None:
        return (f"{start} VASP prints it once an ionic step's electronic loop has finished, "
                "so this run stopped before then, or the file is not the whole OUTCAR.")
    whose = ("which this run's own would equal: an initial-state run leaves the self-consistent potential alone"
             if level == 1 else "which is the cell's without the core hole this run put in")
    return (
        f"{start} This is an ICORELEVEL = {level} run, and VASP leaves that block out of those "
        "(every version seen, 5.3.5 to 6.6.0). "
        "Give the OUTCAR of another run of the same cell at the same geometry, one without ICORELEVEL: "
        f"its EFG (LEFG) or NMR run, or a plain static. That run's potential is the ground state's, {whose}."
    )


def load_outcar_for_reading(outcar_path: str | Path) -> "Outcar":
    """Return a pymatgen ``Outcar`` whose ``read_*`` methods can be called
    immediately, without running ``Outcar.__init__``'s eager, unrelated
    parse of the whole file -- see the module docstring for exactly why,
    and exactly which attributes are set instead of the full ``__init__``.
    """
    from pymatgen.io.vasp.outputs import Outcar

    outcar_path = Path(outcar_path)
    if not outcar_path.exists():
        raise FileNotFoundError(outcar_path)

    outcar = Outcar.__new__(Outcar)
    outcar.filename = str(outcar_path)
    outcar.data = {}
    return outcar


def read_optional_table(outcar: "Outcar", reader: str, data_key: str, empty) -> None:
    """``outcar.<reader>()`` for a section the OUTCAR may not contain,
    leaving ``outcar.data[data_key] = empty`` when it does not.

    Recent pymatgen returns an empty table for an absent section, but
    2025.10.7 (the oldest this package supports) indexes its empty list
    of matches and raises IndexError -- for VASP's quadrupolar table
    without QUAD_EFG, or a hyperfine table cut off by a truncated run.
    Both mean the section is not there, which the caller then handles.
    """
    try:
        getattr(outcar, reader)()
    except IndexError:
        outcar.data[data_key] = empty


# " number of electron     576.0000000 magnetization "      (ISPIN=1: the
# magnetisation field is written, but left empty -- confirmed against
# tests/data/CdTe_bulk_ICORELEVEL1_OUTCAR)
# " number of electron    1668.0000000 magnetization       2.0000000"
# " number of electron    1668.0000000 magnetization   0.0000 0.0000 2.0000"
#   (three components: LNONCOLLINEAR/LSORBIT, the runs vasp_binary.py routes
#   to vasp_ncl. Capturing only the first would silently call a moment along
#   x the total moment, and would call +2z and -2z the same magnetic state.)
#
# "electron" is deliberately not followed by an optional "s". The header's
# "NELECT =  576.0000  total number of electrons" is a *different*
# quantity -- what the run was asked for, not what its final density
# actually integrates to -- and requiring whitespace straight after
# "electron" excludes it without needing to know where the header ends.
# That header is read separately, by NELECT_HEADER_RE, because the difference
# between the two is the whole point.
_FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?"
_FLOAT_RE = re.compile(_FLOAT)
# The one definition of what VASP's NELECT header line looks like, shared
# with charge.py rather than written twice. Two independent guards, and
# either one alone rejects the trap:
#
# - NELECT must *start* a field. doped/ShakeNBreak name a charged
#   defect's POSCAR "..._KV=-dNELECT=-2", and that title sits in the
#   OUTCAR header before the real NELECT line, so a bare "NELECT" match
#   reads the charge state as the electron count (charge.py is where that
#   bug was found; tests/data/CdTe_vCd-2_dNELECT_head_OUTCAR carries it).
# - the line must carry VASP's own trailing description, which no POSCAR
#   title does.
NELECT_HEADER_RE = re.compile(
    rf"(?:^|\s)NELECT\s*=\s*({_FLOAT})\s+total number of electrons"
)
# The magnetisation tail is captured whole and split into floats afterwards,
# rather than matched as one optional number: how many components there are
# is part of the answer, not noise to be discarded.
_ELECTRON_SUMMARY_RE = re.compile(
    rf"number of electron\s+({_FLOAT})(?:\s+magnetization(.*))?"
)


def _float(raw: str) -> float:
    # Fortran can write D exponents; float() cannot read them.
    return float(raw.replace("D", "E").replace("d", "e"))


@dataclass(frozen=True)
class FinalDensity:
    """What a finished OUTCAR says its **last** charge density is.

    The last one, because VASP writes a summary per density and only the
    final density is the calculation's answer -- the same rule
    ``nmr_validity._read_local_moments`` follows for the per-site moment
    table. ``nelect`` is taken from the last header too, so a restarted
    run (VASP appends to OUTCAR) is judged against its own header rather
    than against the first run's.

    ``nelect``
        The header's ``NELECT = ... total number of electrons``: the count
        the run was *given*, already including whatever ICORELEVEL/CLZ
        added to it -- so it is the right reference even for
        ``method="xch"``, where the INCAR deliberately leaves NELECT unset
        and lets VASP add CLZ itself (see ``inputs.py``). ``None`` only if
        the header was pruned.
    ``electrons``
        What that final density actually integrates to on the FFT grid.
        ``None`` when no summary line exists anywhere in the file: a real
        run always writes one, so that means a truncated or pruned OUTCAR,
        not a property of the calculation.
    ``magnetisation``
        The components printed after ``magnetization``: one for ISPIN=2,
        three for a non-collinear/spin-orbit run, ``None`` for ISPIN=1,
        which writes the field and leaves it empty. ``None`` is *absence
        of spin polarisation*, not a zero moment, and must not be compared
        against one (see ``nmr_validity.py``'s "one-way detector" note).
        The number of components is part of the answer: one collinear
        moment and one non-collinear vector are not two readings of the
        same quantity.
    """

    nelect: float | None
    electrons: float | None
    magnetisation: tuple[float, ...] | None

    @property
    def electron_count_error(self) -> float | None:
        """``electrons - nelect``: how far the converged density drifted
        from the count the run was handed, or ``None`` when either is
        missing.

        This is the quantity NELECT was meant to fix, read back off the
        density actually converged to. A diverged SCF reports a wildly
        different number here while still writing a complete,
        normal-looking OUTCAR, down to the "General timing" footer.
        """
        if self.nelect is None or self.electrons is None:
            return None
        return self.electrons - self.nelect


def read_final_density(outcar_path: str | Path) -> FinalDensity:
    """Scan ``outcar_path`` once for its last density summary and the
    ``NELECT`` header that density should be judged against."""
    outcar_path = Path(outcar_path)
    if not outcar_path.exists():
        raise FileNotFoundError(outcar_path)

    from monty.io import zopen

    nelect: float | None = None
    electrons: float | None = None
    magnetisation: tuple[float, ...] | None = None
    with zopen(outcar_path, "rt", errors="replace") as handle:
        for line in handle:
            header = NELECT_HEADER_RE.search(line)
            if header is not None:
                nelect = _float(header.group(1))
                continue
            match = _ELECTRON_SUMMARY_RE.search(line)
            if match is None:
                continue
            electrons = _float(match.group(1))
            # Reset, not kept: if the final density's own summary line has
            # no magnetisation field, an earlier one's value is not this
            # calculation's answer.
            components = tuple(_float(raw) for raw in _FLOAT_RE.findall(match.group(2) or ""))
            magnetisation = components or None
    return FinalDensity(nelect, electrons, magnetisation)
