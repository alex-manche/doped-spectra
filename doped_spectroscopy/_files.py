"""Shared low-level file-I/O helpers used by every technique's
``generate_*_calculation`` -- plain plumbing, not physics, kept out of
``vasp_binary.py`` (scoped there to "which binary", nothing else, see its
own module docstring) and out of ``inputs.py`` (scoped to INCAR
construction) rather than duplicated per-module the way e.g.
``_poscar_sha256`` deliberately is (that duplication avoids pulling
Phonopy-heavy modules into ones that don't need it -- no such concern
here, this is pure ``shutil``/``pathlib``, so one shared copy is strictly
better than seven near-identical ones).
"""

from __future__ import annotations

import shutil
from pathlib import Path

__all__ = ["copy_potcar_if_needed"]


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
