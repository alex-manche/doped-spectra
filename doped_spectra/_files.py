"""Shared low-level file-I/O helpers used by every technique's
``generate_*_calculation`` -- plain plumbing, not physics, kept out of
``vasp_binary.py`` (scoped there to "which binary", nothing else, see its
own module docstring) and out of ``inputs.py`` (scoped to INCAR
construction).

``poscar_sha256`` used to be an independent, byte-identical copy in each of
``ir.py``/``raman.py``/``nmr.py``/``xps.py``/``xas.py``/
``photoluminescence.py``/``photoemission.py``, each justified by a comment
pointing at one of the others ("mirrors nmr.py's copy", "see xas.py's copy
for why") -- circularly, since none of those actually gives a reason that
survives inspection: the one substantive claim (nmr.py's, that a shared
import would "pull in raman.py/ir.py's Phonopy dependency") doesn't hold up
either, since the function itself only ever needed ``hashlib`` and
``pymatgen.io.vasp.inputs.Poscar`` -- both already unconditional imports in
every one of those modules, no Phonopy involved. So unlike that duplication,
which had no real dependency reason to avoid a shared import, this one
module-level function belongs in exactly one place.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar

__all__ = ["copy_potcar_if_needed", "poscar_sha256"]


def poscar_sha256(structure: Structure) -> str:
    """SHA-256 of the structure's POSCAR text -- a best-effort integrity
    check (e.g. ``raman.parse_raman_calculation``/``nmr.parse_nmr_
    calculation`` warn, rather than raise, on a mismatch against a
    manifest's recorded hash), not a strict physical-equality guarantee:
    the *same* structure re-serialised via a different code path (e.g.
    read back from a different file format) can hash differently even
    though it's physically identical.
    """
    return hashlib.sha256(str(Poscar(structure)).encode()).hexdigest()


def copy_potcar_if_needed(src: str | Path, dst: str | Path) -> bool:
    """Copy a POTCAR from ``src`` to ``dst`` (``shutil.copy``), unless
    they already resolve to the same file, in which case nothing is
    done.

    Every ``generate_*_calculation`` in this package that takes a
    ``potcar_path`` copies it verbatim into the calculation's own
    ``output_dir`` (never re-generated from a pseudopotential library --
    see e.g. ``xas.py``'s ``write_absorber_potcar`` for the one place a
    POTCAR *is* rebuilt, from split blocks, which doesn't go through
    this function). A natural way to call any of them is to have already
    placed/prepared the POTCAR directly at ``output_dir/POTCAR`` before
    calling -- at which point ``src`` and ``dst`` are the *same file*,
    and a plain ``shutil.copy`` raises ``shutil.SameFileError`` (checked
    directly against ``shutil``'s source: unlike some of its sibling
    functions, ``copy`` does not silently no-op on this, it raises).
    That is not a mistake worth warning about -- "the file already
    exists exactly where it was asked to go" is the success condition,
    not an edge case -- so this checks first and skips silently rather
    than letting the exception surface or wrapping it in a try/except
    that would also swallow a genuine same-name-different-file
    collision on some filesystems.

    Compares ``Path(src).resolve()`` against ``Path(dst).resolve()``
    (not a plain string/``==`` comparison, and not just
    ``.samefile()``'s existence-requiring stat-based check) so a
    relative-vs-absolute path or a symlink to the same underlying file
    is still recognised as "the same file" before either path is
    required to exist.

    Returns
    -------
    ``True`` if a copy actually happened, ``False`` if ``src``/``dst``
    were already the same file (nothing to do) -- callers that don't
    care can ignore the return value.
    """
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        return False
    shutil.copy(src, dst)
    return True
