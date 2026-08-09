"""Generic Phonopy <-> pymatgen glue shared by every phonon-based technique.

This module deliberately holds *no* workflow logic (displacement
generation, force parsing, force constants, ...) — that lives in
``ir.py`` (and, eventually, ``raman.py``, which is expected to reuse the
same Gamma-point phonons/eigendisplacements rather than redoing the
finite-displacement step). What's here are the couple of things every
phonon technique needs and that must stay identical across them:

- ``pmg_to_phonopy`` / ``phonopy_to_pmg``: structure conversion. Thin
  wrappers around ``pymatgen.io.phonopy`` rather than a hand-rolled
  ``PhonopyAtoms(...)`` construction, so site properties/oxidation states
  etc. are handled the same way pymatgen handles them everywhere else in
  this package.
- ``THZ_TO_CM1``: frequency unit conversion.

pymatgen is a hard dependency of this package but Phonopy is only pulled
in by the ``phonons``/``raman`` extras, so (like ``ir.py``) the Phonopy
side of the conversion is imported lazily, inside the function bodies —
importing this module must not itself require Phonopy to be installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymatgen.core import Structure

if TYPE_CHECKING:
    from phonopy.structure.atoms import PhonopyAtoms

__all__ = ["pmg_to_phonopy", "phonopy_to_pmg", "THZ_TO_CM1"]

# 1 THz -> cm^-1, i.e. 1e10 / c with c in cm/s (CODATA-2018 speed of light).
# Matches phonopy.physical_units.get_physical_units().THzToCm; hardcoded
# (rather than resolved through Phonopy at import time) so this stays a
# plain numeric constant importable without the ``phonons`` extra -- see
# tests/test_phonons.py for a check that it hasn't drifted from Phonopy's
# own value.
THZ_TO_CM1 = 33.3564095198152


def pmg_to_phonopy(structure: Structure) -> "PhonopyAtoms":
    """Convert a pymatgen ``Structure`` to a Phonopy ``PhonopyAtoms``."""
    from pymatgen.io.phonopy import get_phonopy_structure

    return get_phonopy_structure(structure)


def phonopy_to_pmg(atoms: "PhonopyAtoms") -> Structure:
    """Convert a Phonopy ``PhonopyAtoms`` back to a pymatgen ``Structure``."""
    from pymatgen.io.phonopy import get_pmg_structure

    return get_pmg_structure(atoms)
