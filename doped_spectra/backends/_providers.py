"""What a model has to provide, independent of which model it is.

Two contracts, because the two halves of a machine-learned IR/Raman
calculation come from different models and fail differently:

- a **force provider** -- energy, forces and stress of an ASE ``Atoms`` --
  which is where modes come from;
- a **tensor provider** -- the electric susceptibility, and optionally the
  dipole and the Born effective charges -- which is where intensities come
  from.

Why protocols and an adapter, rather than a base class
------------------------------------------------------
Every force provider this package will have is already an ASE calculator
underneath (``calorine``'s ``CPUNEP``, MACE, MatterSim, and the exact
harmonic calculators the tests use). So the force contract is deliberately
*satisfiable by wrapping* rather than by inheriting: ``AseForceProvider``
adapts any ASE calculator, which is what lets a test inject EMT or a
Lennard-Jones potential and what lets MACE arrive later without touching
this file. Nothing here imports ASE, calorine, or any model.

The tensor contract has no such universal shape. ``CPUNEP`` returns a
polarizability only for a rank-2 TNEP model, MACE-Field calls the same idea
``polarizability`` and adds ``becs``, and a qNEP model returns Born charges
from a *potential* model. So ``TensorProvider`` declares the quantities and
leaves each engine to say which it has, through ``provides``.

One model, one role
-------------------
A NEP model file declares a single role, and calorine enforces it: a
``model_type=2`` model's ASE ``implemented_properties`` is *replaced* by
``['polarizability']``, so it cannot also give forces. A machine-learned
IR or Raman calculation is therefore always at least two models, and the
two are kept as two objects here rather than one object pretending to do
both. ``qNEP`` is the exception that proves it useful: one potential model
that also carries Born charges, which fits ``ForceProvider`` *and* the
``born_charges`` half of ``TensorProvider``.

Units and conventions
---------------------
- energy eV, forces eV/Angstrom, stress eV/Angstrom^3 (ASE's sign
  convention: tensile positive), all for the cell as given.
- ``susceptibility`` is the dimensionless chi = eps_inf - I of **this
  cell**, not an extensive multiple of it. That is a deliberate choice of
  boundary: GPUMD's own TNEP convention is extensive (``N * chi``, see
  ``nep.py``), and converting at the edge means nothing downstream -- the
  Raman maths, the manifests, the plots -- has to know that.
- ``born_charges`` is ``(natoms, 3, 3)`` in units of e, in the same atom
  order as the structure, matching ``ir.parse_born_charges``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms

__all__ = ["ForceProvider", "TensorProvider", "AseForceProvider", "TENSOR_QUANTITIES"]

#: The quantities a tensor provider may offer, and what each is for. A
#: provider names the subset it has in ``provides``; asking for one it does
#: not have is an error, never a silently wrong number.
TENSOR_QUANTITIES: dict[str, str] = {
    "susceptibility": "chi = eps_inf - I of this cell, dimensionless (3, 3) -- Raman, and eps_inf",
    "dipole": "the cell dipole / polarisation, (3,) -- the MD IR path's time series",
    "born_charges": "Z* = dP/du, (natoms, 3, 3) in e -- IR intensities, from a qNEP model",
}


@runtime_checkable
class ForceProvider(Protocol):
    """Energy, forces and stress of a configuration.

    ``runtime_checkable`` so a caller can say what is missing before a long
    calculation rather than after it, though that only checks the methods
    exist -- which is the point here, since the implementations are other
    people's calculators.
    """

    def energy(self, atoms: "Atoms") -> float:
        """Total energy of the cell, eV."""
        ...

    def forces(self, atoms: "Atoms") -> "np.ndarray":
        """``(natoms, 3)`` forces, eV/Angstrom, in the structure's atom order."""
        ...

    def stress(self, atoms: "Atoms") -> "np.ndarray":
        """``(3, 3)`` stress, eV/Angstrom^3, tensile positive (ASE's sign)."""
        ...


@runtime_checkable
class TensorProvider(Protocol):
    """The dielectric half: susceptibility, and optionally dipole and Z*.

    ``provides`` is the honest part of this contract. A rank-2 TNEP model
    has ``("susceptibility",)``; a rank-1 model ``("dipole",)``; a qNEP
    model ``("born_charges",)``; MACE-Field would have the first and the
    last. A caller checks ``provides`` and refuses up front, because the
    alternative -- a provider that returns zeros or a bulk value for a
    quantity it cannot compute -- is a wrong spectrum with no warning.
    """

    #: Which of ``TENSOR_QUANTITIES`` this provider can actually return.
    provides: tuple[str, ...]

    def susceptibility(self, atoms: "Atoms") -> "np.ndarray":
        """``(3, 3)`` dimensionless chi = eps_inf - I of this cell."""
        ...


class AseForceProvider:
    """Any ASE calculator as a ``ForceProvider``.

    The adapter that makes the force contract free: the calculator is
    attached to a *copy* of the atoms, so a caller's object never silently
    acquires a calculator, and the structure's own order is preserved.

    ``stress`` asks the calculator for ASE's Voigt-6 and expands it, since
    that is what ASE calculators return; a calculator with no stress (a
    finite cluster, or one of the harmonic test calculators) raises, and
    callers that do not need virials never ask.

    One working copy, reused
    ------------------------
    The adapter keeps a single working ``Atoms`` with the calculator
    attached and only writes new *positions* into it, rebuilding it when
    the species, cell or boundary conditions change. That is not a
    micro-optimisation: attaching a calculator to a fresh ``Atoms`` makes
    an ASE calculator throw away its internal state and build it again, and
    ``calorine``'s ``CPUNEP`` rebuilds its whole C++ ``nepy`` object. Since
    finite-difference force constants call this 6N times with nothing but
    the positions changing, doing it the naive way cost roughly two orders
    of magnitude -- enough to turn a seconds-long calculation into a
    minutes-long one and throw away the speed the backend exists for.
    """

    def __init__(self, calculator, name: str | None = None):
        self.calculator = calculator
        self.name = name or type(calculator).__name__
        self._work = None
        self._key = None

    def _working(self, atoms: "Atoms") -> "Atoms":
        """The reused working copy, with ``atoms``' positions written in."""
        import numpy as np

        key = (
            tuple(int(z) for z in atoms.numbers),
            tuple(np.asarray(atoms.cell, dtype=float).ravel()),
            tuple(bool(p) for p in atoms.pbc),
        )
        if self._key != key:
            work = atoms.copy()
            work.calc = self.calculator
            self._work, self._key = work, key
        self._work.set_positions(np.asarray(atoms.get_positions(), dtype=float))
        return self._work

    def energy(self, atoms: "Atoms") -> float:
        return float(self._working(atoms).get_potential_energy())

    def forces(self, atoms: "Atoms") -> "np.ndarray":
        import numpy as np

        return np.asarray(self._working(atoms).get_forces(), dtype=float)

    def stress(self, atoms: "Atoms") -> "np.ndarray":
        import numpy as np
        from ase.stress import voigt_6_to_full_3x3_stress

        voigt = np.asarray(self._working(atoms).get_stress(voigt=True), dtype=float)
        return np.asarray(voigt_6_to_full_3x3_stress(voigt), dtype=float)

    def __repr__(self) -> str:
        return f"AseForceProvider({self.name})"
