"""Reading VASP's ``NMRCAR.magres`` -- the standard, versioned Magres
format VASP 6.6.0 writes alongside the OUTCAR for chemical shieldings
and EFGs.

Why via ASE rather than a parser of our own
--------------------------------------------
``ase.io.magres.read_magres`` is an existing, maintained parser of the
Magres format (``#$magres-abinitio-v1.0``), and this project has **no
real ``NMRCAR.magres`` file to pin a hand-rolled one against**. Writing
a parser from a format description alone is precisely the mistake
``nmr.py``'s module docstring records: pymatgen's
``read_chemical_shielding`` matched the documented table shape and not
the real output, and that only came out when a real OUTCAR arrived.

ASE is therefore an **optional** dependency (the ``magres`` extra), not
a core one:

- the OUTCAR shielding path is pinned against real VASP 6.6.0 output and
  needs nothing extra, so a missing ASE never blocks a calculation --
  ``nmr.parse_nmr_calculation`` falls back to it and *records which
  source it used* in the result's metadata;
- ASE is LGPL-2.1-or-later (confirmed from its own package metadata,
  ``License-Expression: LGPL-2.1-or-later``), imported at call time and
  never vendored or redistributed -- the same arrangement as Galore's
  GPL v3 in ``photoemission.py``, and weaker copyleft than that one. See
  ``docs/licence.md``.

What the format gives, and what it does not
--------------------------------------------
The ``[magres]`` block carries the shielding tensor (``ms``, per atom,
3x3, in the units its own ``units ms`` line declares) and, for an EFG
run, ``efg``. It does **not** carry VASP's span/skew summary, nor the
EXCLUDING/INCLUDING-G=0 split the OUTCAR prints side by side. On the
G=0 question the VASP wiki's ``NMRCAR.magres`` page is explicit: *"while
the Magres format does not clearly state if the macroscopic
susceptibility should be included, here it is included in the chemical
shielding"* -- i.e. the ``ms`` tensor is the **INCLUDING G=0**
convention, which is exactly ``nmr.py``'s own primary convention. So a
Magres-sourced site fills the plain-named fields and leaves the
``*_excl_g0`` ones at ``None``: the two-convention shape stays in the
model (``nmr_shifts`` still refuses to mix conventions across a
reference), it is simply half-populated, rather than the distinction
being quietly collapsed into one number.

Atom ordering is the trap
--------------------------
Magres indexes atoms **per species** (``ms Cd 1 ...``, ``ms Te 1 ...``),
not globally, so file order is not automatically POSCAR order. This
module therefore returns the species sequence it actually read and
``nmr.py`` cross-checks it against the structure, refusing rather than
guessing on a mismatch -- a silently permuted site list would put one
atom's shielding on another's site, which no downstream check would
catch.

TODO(first real NMRCAR.magres): add one under ``tests/data/`` and pin
this path against it the way ``CdTe_bulk_LCHIMAG_OUTCAR`` pins the
OUTCAR parser. Until then the adapter is tested against a file written
by ASE's own ``write_magres`` (a real round trip through the same
parser, which pins *this module's* handling of what ASE returns) and,
on any real run where both files are present, against the OUTCAR block
itself -- see ``nmr._crosscheck_shielding_sources``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["MAGRES_FILENAME", "magres_available", "read_magres_shielding"]

# VASP 6.6.0's own filename, written when LNMRCAR=T (the default) for a
# chemical-shielding or EFG run -- see the NMRCAR.magres wiki page.
MAGRES_FILENAME = "NMRCAR.magres"

# Units this module accepts for the `ms` tensor. The Magres format
# declares its own units per property, and VASP writes ppm; anything
# else is refused rather than converted by guesswork.
#
# Defence in depth, not the first line of it: ASE's own reader already
# enforces the format's declared units (`ase.io._magres` raises
# "Unrecognized units: ms <x>" for anything but ppm, and "au" for efg),
# so in practice it refuses first. Kept because the guarantee then lives
# in this package too rather than only in a dependency's internals --
# and because an EFG read added later must not assume V/A^2: a Magres
# file's `efg` is in **atomic units**, unlike the V/A^2 the OUTCAR
# prints.
_ACCEPTED_MS_UNITS = ("ppm",)


def magres_available() -> bool:
    """Whether the optional ASE dependency needed to read Magres files is
    importable. Used to decide whether to *offer* the Magres path, never
    to silently change what a result means."""
    try:
        import ase.io.magres  # noqa: F401
    except ImportError:
        return False
    return True


def _require_ase() -> None:
    try:
        import ase.io.magres  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Reading NMRCAR.magres needs ASE (ase.io.magres.read_magres), "
            "which is an optional dependency here. Install it with:\n"
            '    pip install "doped-spectra[magres]"\n'
            "Note ASE is LGPL-2.1-or-later, not MIT like doped-spectra "
            "itself (see docs/licence.md) -- it is imported at call time "
            "and never vendored. The OUTCAR shielding path needs no extra "
            "dependency and is the one pinned against real VASP 6.6.0 "
            "output, so this is only needed to read the Magres file."
        ) from exc


def read_magres_shielding(magres_path: str | Path) -> dict:
    """Per-atom shielding tensors from ``NMRCAR.magres``.

    Returns
    -------
    dict with:
        ``cs_tensor_ppm`` -- ``(natoms, 3, 3)`` shielding tensors, ppm,
        in the file's own atom order;
        ``sigma_iso_ppm`` -- ``(natoms,)``, one third of each tensor's
        trace (the only isotropic value the format carries; VASP's own
        span/skew summary is not in a Magres file);
        ``species`` -- the species label read for each atom, in the same
        order, for the ordering cross-check ``nmr.py`` performs;
        ``units`` -- the unit string the file declared for ``ms``;
        ``magres_version`` -- the format version line, for provenance.

    Raises
    ------
    ImportError
        If ASE is not installed (message names the extra).
    ValueError
        If the file has no ``ms`` data, or declares units this module
        has not been checked against -- refused rather than converted on
        an assumption.
    """
    _require_ase()
    from ase.io.magres import read_magres

    magres_path = Path(magres_path)
    with open(magres_path, encoding="utf-8") as handle:
        atoms = read_magres(handle)

    if "ms" not in atoms.arrays:
        raise ValueError(
            f"{magres_path} has no 'ms' (magnetic shielding) data in its "
            "[magres] block -- an EFG-only Magres file, or a truncated "
            "one. Nothing to read as a shielding here."
        )

    units = dict(atoms.info.get("magres_units", {})).get("ms")
    if units not in _ACCEPTED_MS_UNITS:
        raise ValueError(
            f"{magres_path} declares 'units ms {units!r}', but this reader "
            f"has only been checked for {list(_ACCEPTED_MS_UNITS)} (what "
            "VASP writes). Refusing to convert on an assumption -- see "
            "_magres.py's module docstring."
        )

    tensors = np.asarray(atoms.get_array("ms"), dtype=float)
    if tensors.ndim != 3 or tensors.shape[1:] != (3, 3):
        raise ValueError(
            f"{magres_path}: expected (natoms, 3, 3) 'ms' tensors, got "
            f"shape {tensors.shape}"
        )

    # The species *labels* as written in the file (the first field of
    # each `ms` line), not ASE's chemical symbols: for a VASP file they
    # agree, but the Magres format allows custom labels and the ordering
    # cross-check in nmr.py should compare what was actually written.
    labels = atoms.arrays.get("labels")
    species = (
        [str(label) for label in labels]
        if labels is not None
        else [str(symbol) for symbol in atoms.get_chemical_symbols()]
    )

    return {
        "cs_tensor_ppm": tensors,
        "sigma_iso_ppm": np.trace(tensors, axis1=1, axis2=2) / 3.0,
        "species": species,
        "units": units,
        "magres_version": _read_version_line(magres_path),
    }


def _read_version_line(magres_path: Path) -> str | None:
    """The ``#$magres-abinitio-v1.0`` header, recorded as provenance --
    the format is versioned, and a future revision is exactly the kind of
    change that should be visible in a result's metadata rather than
    inferred later from whether the numbers looked odd."""
    with open(magres_path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("#$magres"):
                return stripped.lstrip("#$").strip()
            if stripped and not stripped.startswith("#"):
                return None
    return None
