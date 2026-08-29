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
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymatgen.io.vasp.outputs import Outcar

__all__ = ["load_outcar_for_reading"]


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
