"""The ``nep`` engine: GPUMD's neuroevolution potentials for IR and Raman --
NEP for forces, TNEP for the dielectric tensor.

Phase 0 of this backend is a status report and nothing else. The providers,
the training-set writer and the ``--backend nep`` paths follow; what is here
now is what ``spec info`` needs to tell you whether the route is installed,
because it has two halves that install separately and fail differently.

Two halves
----------
- **calorine** (the ``nep`` extra, MPL-2.0): the Python side. It writes
  ``nep.in`` and the training sets, reads ``loss.out`` and
  ``polarizability.out``, and evaluates a *trained* model on a CPU through
  its own ``CPUNEP``. A pip install, though one that compiles a pybind11
  extension, so it needs a C++ compiler.
- **GPUMD's ``nep`` and ``gpumd`` binaries**: CUDA, not installable by pip,
  and needed only to *train* a model and to run MD. Found through
  ``CALORINE_NEP_COMMAND`` and ``CALORINE_GPUMD_COMMAND`` -- calorine's own
  environment-variable names (``calorine/env.py``), deliberately not new
  ones of ours.

So calorine without the binaries is a usable state, not a broken one: it
evaluates a model trained elsewhere, which is exactly the harmonic path.
The status below says which half is present rather than collapsing both
into one "installed" line.

Model types
-----------
A NEP model file declares its own role in its first line, and calorine
reads it (``nep/model.py``): ``potential`` (energy, forces, stress),
``potential_with_charges`` (qNEP: also per-atom charges and Born effective
charges), ``dipole`` (rank-1 TNEP, ``model_type=1``) or ``polarizability``
(rank-2 TNEP, ``model_type=2``, the susceptibility chi = eps - I for an
extended system). Only NEP4 loads; the NEP3 models published with Rosander
et al., PRB 111, 064107 (2025) do not.

References
----------
- Z. Xu et al., J. Chem. Theory Comput. 20, 3273 (2024): the TNEP
  framework, and the rank-1/rank-2 tensor construction from the partial
  forces and the virial.
- E. Rosander et al., Phys. Rev. B 111, 064107 (2025): BaZrO3's Raman
  spectrum from NEP MD plus a TNEP susceptibility model.
- T. Liang et al., NEP89: a foundation NEP across 89 elements, whose
  weights ship with GPUMD (LGPL-3-or-later by its source headers).
"""

from __future__ import annotations

import warnings

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms

__all__ = [
    "NEP_COMMAND_VARIABLES",
    "NEP_MODEL_ROLES",
    "nep_status",
    "read_nep_header",
    "load_nep_model",
    "NEPForceProvider",
    "TNEPTensorProvider",
    "measure_susceptibility_scaling",
]

#: What each ``model_type`` in a nep.txt header is good for here, as
#: calorine names them (``nep/model.py``'s ``_get_model_type``).
NEP_MODEL_ROLES: dict[str, str] = {
    "potential": "forces: NEPForceProvider",
    "potential_with_charges": "forces, and Born charges: NEPForceProvider (qNEP)",
    "dipole": "the cell dipole, rank-1 TNEP: TNEPTensorProvider",
    "polarizability": "the susceptibility, rank-2 TNEP: TNEPTensorProvider",
}

#: The environment variables calorine reads to find GPUMD's binaries, and
#: what each one is needed for. The names are calorine's
#: (``calorine.env.calorine_getenv``), not this package's.
NEP_COMMAND_VARIABLES: dict[str, tuple[str, str]] = {
    "nep": ("CALORINE_NEP_COMMAND", "training a model (outside this package: GPUMD's nep), and batch prediction"),
    "gpumd": ("CALORINE_GPUMD_COMMAND", "molecular dynamics: the finite-temperature IR and Raman path"),
}


def nep_status() -> list[str]:
    """``spec info`` lines for the two halves of the NEP route: calorine,
    and GPUMD's ``nep``/``gpumd`` binaries."""
    import importlib
    import os
    import shutil

    from .mlip import _package_version

    lines = []
    version = _package_version("calorine")
    try:
        importlib.import_module("calorine")
    except ImportError as exc:
        state = "MISSING" if version is None else "BROKEN"
        lines.append(
            f"[{state}] calorine ({version or 'not installed'}) -- {str(exc).splitlines()[0]}"
        )
    else:
        lines.append(f"[OK]      calorine {version}")

    for binary, (variable, needed_for) in NEP_COMMAND_VARIABLES.items():
        command = os.environ.get(variable, binary)
        found = shutil.which(command)
        if found:
            lines.append(f"[OK]      {binary} -> {found}")
        else:
            source = f"{variable}={command}" if variable in os.environ else f"no {variable}, tried {command!r}"
            lines.append(f"[MISSING] {binary} ({source}) -- needed for {needed_for}")
    return lines


# ---------------------------------------------------------------------------
# Loading a model, and what gets recorded about it
# ---------------------------------------------------------------------------


def read_nep_header(model_path) -> dict:
    """The header of a ``nep.txt``: version, role, species and architecture.

    Read through calorine's own parser rather than by splitting the first
    line here, so a header this package has not seen (a new ``charge_mode``,
    a role added upstream) is calorine's problem and not a silent
    misreading. Only NEP4 loads at all: calorine's ``_require_nep4``
    refuses NEP3, which is what the models published with Rosander et al.,
    PRB 111, 064107 (2025) are.
    """
    from pathlib import Path

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"no NEP model at {model_path}")
    try:
        from calorine.nep.model import _get_nep_contents
    except ImportError as exc:  # pragma: no cover -- the extra is optional
        raise ImportError(
            "reading a NEP model needs calorine: pip install \"doped-spectra[nep]\""
        ) from exc

    header, _ = _get_nep_contents(str(model_path))
    role = header.get("model_type")
    if role not in NEP_MODEL_ROLES:
        raise ValueError(
            f"{model_path} declares model_type {role!r}, which this package does not know "
            f"what to do with; it knows {', '.join(NEP_MODEL_ROLES)}"
        )
    return {
        "path": str(model_path),
        "nep_version": header.get("version"),
        "model_type": role,
        "charge_mode": header.get("charge_mode", 0),
        "species": tuple(header.get("types", ())),
        "cutoff": tuple(header.get("cutoff", ())),
        "neuron": header.get("ANN", (None,))[0],
    }


def load_nep_model(model_path, training_record: bool = True) -> tuple[object, dict]:
    """``(provider, record)`` for a ``nep.txt``: a ``NEPForceProvider`` for a
    potential model, a ``TNEPTensorProvider`` for a dipole or polarizability
    one.

    The record is what a spectrum's provenance keeps, in the shape
    ``backends.mlip.load_model`` already uses (name, how it was loaded, the
    weights' SHA-256, the licence), so one metadata reader serves both
    engines. Unlike that function this one *does* hash the file: a NEP model
    is a single text file, always, so there is no "not recorded: a factory"
    case to apologise for.

    ``training_record``: read ``<model>.training.yaml`` beside the model if
    it is there, as the MACE path does -- it carries the charge state and
    the hashes of the runs the model was trained on, which the charge-state
    refusal and the validation gate both need.
    """
    from pathlib import Path

    from .mlip import _package_version, _sha256

    model_path = Path(model_path)
    header = read_nep_header(model_path)
    record = {
        "name": model_path.name,
        "engine": "nep",
        "loaded_with": "calorine.calculators.CPUNEP",
        "version": _package_version("calorine"),
        "weights_sha256": _sha256(model_path),
        # GPUMD distributes NEP89 under its own terms; a model the user
        # trained is theirs. Neither is this module's to assert.
        "licence": "unknown: GPUMD's own for a distributed model, the trainer's for a fitted one",
        **header,
    }
    if training_record:
        sidecar = Path(f"{model_path}.training.yaml")
        if sidecar.exists():
            import yaml

            record["training"] = yaml.safe_load(sidecar.read_text())

    if header["model_type"].startswith("potential"):
        return NEPForceProvider(model_path, record), record
    return TNEPTensorProvider(model_path, record), record


def _cpunep(model_path):
    try:
        from calorine.calculators import CPUNEP
    except ImportError as exc:  # pragma: no cover -- the extra is optional
        raise ImportError(
            "the nep engine needs calorine: pip install \"doped-spectra[nep]\""
        ) from exc
    return CPUNEP(str(model_path))


def _check_species(atoms, species: tuple[str, ...], model_name: str) -> None:
    """Refuse a cell holding an element the model was never fitted for.

    This is the hard half of "refuse, or warn loudly, outside the training
    set": a species the descriptors have no channel for is not an
    extrapolation, it is undefined, so there is no override. How far *within*
    its species a cell sits is the soft half, and belongs with the
    descriptor-distance and ensemble-spread diagnostics.
    """
    unknown = sorted(set(atoms.get_chemical_symbols()) - set(species))
    if unknown:
        raise ValueError(
            f"{model_name} was fitted for {', '.join(species)} and this cell contains "
            f"{', '.join(unknown)}. A NEP model has no descriptor channel for a species it "
            "was not trained on; there is nothing to extrapolate from, so this is refused "
            "rather than warned about."
        )


class NEPForceProvider:
    """A NEP potential model as a ``ForceProvider``.

    Wraps ``AseForceProvider`` around calorine's ``CPUNEP``, which is
    CPU-only and evaluates in double precision, so there is no float32
    choice to make (unlike MACE, where the guard has to be measured in
    both). A qNEP model (``potential_with_charges``) additionally exposes
    ``born_charges``, which is why this class carries that method and the
    tensor provider's ``provides`` tuple as well.
    """

    def __init__(self, model_path, record: dict | None = None):
        from ._providers import AseForceProvider

        self.record = record or read_nep_header(model_path)
        self.species = tuple(self.record.get("species", ()))
        self.name = self.record.get("name", str(model_path))
        self._calculator = _cpunep(model_path)
        self._ase = AseForceProvider(self._calculator, name=f"CPUNEP({self.name})")
        self.provides = ("born_charges",) if self.record.get("charge_mode", 0) else ()

    def _checked(self, atoms: "Atoms") -> "Atoms":
        _check_species(atoms, self.species, self.name)
        return atoms

    def energy(self, atoms: "Atoms") -> float:
        return self._ase.energy(self._checked(atoms))

    def forces(self, atoms: "Atoms") -> "np.ndarray":
        return self._ase.forces(self._checked(atoms))

    def stress(self, atoms: "Atoms") -> "np.ndarray":
        return self._ase.stress(self._checked(atoms))

    def born_charges(self, atoms: "Atoms") -> "np.ndarray":
        """``(natoms, 3, 3)`` Z* in e, from a qNEP model only."""
        import numpy as np

        if "born_charges" not in self.provides:
            raise ValueError(
                f"{self.name} is not a charge-aware (qNEP) model, so it has no Born charges. "
                "Its header's charge_mode is 0; a qNEP model is trained with nep.in's "
                "charge_mode and bec targets in train.xyz."
            )
        attached = self._checked(atoms).copy()
        attached.calc = self._calculator
        return np.asarray(self._calculator.get_born_effective_charges(attached), dtype=float)

    def as_calculator(self):
        """The underlying ASE calculator, for the code that wants one:
        ``hessian.MLIPFiller``, ``check_conservative`` and the validation
        gate all take a calculator, and they work unchanged on this one."""
        return self._calculator

    def __repr__(self) -> str:
        return f"NEPForceProvider({self.name})"


class TNEPTensorProvider:
    """A rank-2 (or rank-1) TNEP model as a ``TensorProvider``.

    The scaling, which is the whole subtlety
    ----------------------------------------
    GPUMD treats a TNEP target as **extensive** and normalises it
    internally by the atom count, exactly as it does energies and virials.
    So the training label for an extended system is ``N * chi``, not
    ``chi`` (calorine's susceptibility tutorial: ``info['pol'] =
    chi.flatten() * len(s)``), and MD's ``polarizability.out`` is likewise
    proportional to N -- which is why ``read_polarizability(normalize=True)``
    divides by the atom count in its header. It is **not** ``V * (eps - I)``:
    a volume convention would be off by the volume per atom, would break
    ``normalize=True``, and would quietly mis-scale any model trained across
    cells of different density.

    What is *not* documented is whether calorine's single-structure
    ``get_polarizability`` (which goes through the ``nepy`` C++ evaluator,
    not through GPUMD's MD dump) returns the extensive ``N * chi`` or the
    intensive ``chi``. Rather than guess, ``extensive`` is explicit, defaults
    to the documented training convention, and
    ``measure_susceptibility_scaling`` settles it empirically against any
    real model in one call. ``susceptibility`` always returns chi.
    """

    def __init__(self, model_path, record: dict | None = None, extensive: bool = True):
        self.record = record or read_nep_header(model_path)
        self.species = tuple(self.record.get("species", ()))
        self.name = self.record.get("name", str(model_path))
        self.model_path = str(model_path)
        self.extensive = extensive
        role = self.record.get("model_type")
        self.provides = ("susceptibility",) if role == "polarizability" else ("dipole",)

    def susceptibility(self, atoms: "Atoms") -> "np.ndarray":
        """``(3, 3)`` dimensionless chi = eps_inf - I of this cell."""
        import numpy as np
        from calorine.nep import get_polarizability

        if "susceptibility" not in self.provides:
            raise ValueError(
                f"{self.name} is a rank-1 ({self.record.get('model_type')}) model: it predicts "
                "the cell dipole, not the susceptibility. Raman needs a rank-2 model "
                "(nep.in's model_type 2)."
            )
        _check_species(atoms, self.species, self.name)
        raw = np.asarray(get_polarizability(atoms, model_filename=self.model_path), dtype=float)
        return raw / len(atoms) if self.extensive else raw

    def dipole(self, atoms: "Atoms") -> "np.ndarray":
        """``(3,)`` cell dipole, from a rank-1 model only."""
        import numpy as np
        from calorine.nep import get_dipole

        if "dipole" not in self.provides:
            raise ValueError(
                f"{self.name} is a rank-2 model: it predicts the susceptibility, not the dipole."
            )
        _check_species(atoms, self.species, self.name)
        return np.asarray(get_dipole(atoms, model_filename=self.model_path), dtype=float)

    def __repr__(self) -> str:
        return f"TNEPTensorProvider({self.name}, extensive={self.extensive})"


def measure_susceptibility_scaling(model_path, atoms, repeat: tuple[int, int, int] = (2, 1, 1)) -> dict:
    """Which convention a rank-2 model's evaluation actually follows.

    chi is intensive and ``N * chi`` is not, so one model evaluated on a
    cell and on a supercell of it settles the question that the
    documentation leaves open: the ratio of the two raw predictions is the
    supercell multiple if the evaluation is extensive, and 1 if it is
    intensive. Returns both, the ratio, and the ``extensive`` flag to build
    a ``TNEPTensorProvider`` with -- a measurement, not an assumption.

    Needs a real rank-2 model, so it is a one-line check to run the first
    time one exists rather than something the tests can fake.
    """
    import numpy as np
    from calorine.nep import get_polarizability

    multiple = int(np.prod(repeat))
    if multiple < 2:
        raise ValueError(f"repeat={repeat} is not a supercell: it has to multiply the atom count")
    small = np.asarray(get_polarizability(atoms, model_filename=str(model_path)), dtype=float)
    large = np.asarray(get_polarizability(atoms.repeat(repeat), model_filename=str(model_path)),
                       dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = float(np.trace(large) / np.trace(small))
    extensive = abs(ratio - multiple) < abs(ratio - 1.0)
    return {
        "natoms": (len(atoms), len(atoms) * multiple),
        "trace": (float(np.trace(small)), float(np.trace(large))),
        "ratio": ratio,
        "supercell_multiple": multiple,
        "extensive": bool(extensive),
        "note": (
            f"trace grew by {ratio:.3f} over a {multiple}x supercell: "
            + ("extensive (N * chi), the documented training convention"
               if extensive else "intensive (chi) already, so pass extensive=False")
        ),
    }


# ---------------------------------------------------------------------------
# Whole-cell force constants (the harmonic path)
# ---------------------------------------------------------------------------


def whole_cell_force_constants(
    provider,
    structure,
    distance: float = 0.01,
    symmetrize: bool = True,
    restore_sum_rule: bool = True,
    check: bool = True,
) -> tuple["np.ndarray", dict]:
    """``(force_constants, record)`` for every atom of ``structure``, by
    central differences on a force provider.

    This is the step a potential makes affordable, and the reason the
    harmonic path exists at all: the DFT route needs 6N statics for a cell
    with no symmetry left to exploit -- 1,248 of them for a 208-atom NFPP
    defect, tens of thousands of core-hours -- while NEP89 answers a force
    call on 64 atoms in 4 ms, so the same 6N differences take seconds on a
    CPU. ``hessian.MLIPFiller`` does the partial version of this for the
    atoms outside R of a hybrid Hessian; this does the whole cell, which is
    what ``--backend nep`` means.

    Provider-generic on purpose: anything satisfying ``ForceProvider``
    works, so the tests drive it with exact harmonic calculators whose
    force constants are known in advance and no model is needed in CI.

    Conventions
    -----------
    ``force_constants[i, j, alpha, beta]`` is the derivative of the force
    on ``(j, beta)`` with respect to a displacement of ``(i, alpha)``, the
    layout ``hessian.py`` and Phonopy use. ``distance`` is in Angstrom;
    0.01 is Phonopy's own default displacement.

    Two properties are measured before they are imposed, because for a
    conservative, translation-invariant potential both should already hold
    and how nearly they do is a check on the finite differences:

    - **symmetry.** A conservative force field has a symmetric Jacobian,
      so ``Phi_ij`` should equal ``Phi_ji^T``. ``backends/mlip.py``'s guard
      (``check_conservative``) is the sharp version of this test on a few
      random pairs; here the whole matrix is available, so the largest
      asymmetry across it is recorded. ``symmetrize=False`` leaves it
      alone, for a caller that wants to see it unmodified.
    - **the acoustic sum rule.** Translating the cell rigidly costs no
      energy, so each row must sum to zero. The residual before any
      correction is recorded, then ``hessian``'s own restoration is
      applied -- the same code the hybrid Hessian uses, rather than a
      second implementation of it. ``restore_sum_rule=False`` skips it.

    Both are measured on the raw finite differences, before either
    correction, and the raw numbers are what the record keeps under
    ``raw``; the corrections applied are listed under ``corrections``.

    The same policy as the hybrid route (``hessian.MLIPFiller``)
    ---------------------------------------------------------------
    - **reciprocity.** The largest raw asymmetry |Phi_ij - Phi_ji^T| is
      held to ``mlip.CONSERVATIVE_TOLERANCE_EV_PER_ANG2``, the tolerance of
      ``check_conservative``, and refused beyond it; ``check=False`` lets
      it through and says so. What this proves is limited: a symmetric
      finite-difference Jacobian at one geometry is *necessary* for forces
      that are an energy gradient, not a proof that they are one.
    - **residual forces.** One more force call at the undisplaced geometry
      gives the model's residual force there, warned about above
      ``mlip.RESIDUAL_FORCE_WARN_EV_PER_ANG``: the force constants are
      taken away from the model's own minimum.

    ``n_force_calls`` stays the 6N finite-difference calls;
    ``n_force_calls_total`` adds the residual call.
    """
    import numpy as np
    from pymatgen.io.ase import AseAtomsAdaptor

    if distance <= 0:
        raise ValueError(f"distance must be positive, got {distance}")

    from .._model_checks import finite_or_none
    from .mlip import CONSERVATIVE_TOLERANCE_EV_PER_ANG2, RESIDUAL_FORCE_WARN_EV_PER_ANG

    atoms = AseAtomsAdaptor.get_atoms(structure)
    reference = np.array(atoms.get_positions(), dtype=float)
    n = len(structure)
    fc = np.zeros((n, n, 3, 3))
    residual = np.linalg.norm(np.asarray(provider.forces(atoms), dtype=float), axis=1)

    # One scratch cell, positions rewritten in place: the provider keeps its
    # own working copy (``AseForceProvider._working``), so nothing here has
    # to allocate or re-attach a calculator 6N times.
    try:
        for i in range(n):
            for alpha in range(3):
                forces = []
                for sign in (1.0, -1.0):
                    positions = reference.copy()
                    positions[i, alpha] += sign * distance
                    atoms.set_positions(positions)
                    forces.append(np.asarray(provider.forces(atoms), dtype=float))
                fc[i, :, alpha, :] = -(forces[0] - forces[1]) / (2.0 * distance)
    finally:
        atoms.set_positions(reference)

    # The raw diagnostics, before anything is imposed.
    antisymmetric = fc - fc.transpose(1, 0, 3, 2)
    asymmetry = float(np.abs(antisymmetric).max())
    relative = finite_or_none(np.linalg.norm(antisymmetric) / np.linalg.norm(fc)) if np.any(fc) else None
    raw_sum_rule = float(np.linalg.norm(fc.sum(axis=1), axis=(1, 2)).max())
    if not np.all(np.isfinite(fc)):
        raise ValueError("the provider returned non-finite forces: no force constants can be taken from them")
    reciprocity = {
        "test": "reciprocity of the whole finite-difference Hessian: max |Phi_ij - Phi_ji^T|",
        "proves": "necessary, not sufficient, for forces that are an energy gradient",
        "largest_asymmetry_ev_per_ang2": asymmetry,
        "tolerance_ev_per_ang2": CONSERVATIVE_TOLERANCE_EV_PER_ANG2,
        "status": "passed" if asymmetry <= CONSERVATIVE_TOLERANCE_EV_PER_ANG2 else "failed",
    }
    if reciprocity["status"] == "failed":
        if check:
            raise ValueError(
                f"The model's finite-difference force constants are not reciprocal: |Phi_ij - Phi_ji^T| reaches "
                f"{asymmetry:.4g} eV/A^2, beyond {CONSERVATIVE_TOLERANCE_EV_PER_ANG2:g}. Its forces are not "
                "the gradient of one energy (or the displacement is far outside the harmonic range), so "
                "symmetrising would hide a broken Hessian. check=False (CLI --no-conservative-check) uses it "
                "anyway and records that."
            )
        reciprocity["status"] = "failed, used anyway (check=False, CLI --no-conservative-check)"
    elif not check:
        reciprocity["status"] = "passed (check=False: it would not have been refused)"
    largest_residual = float(residual.max()) if n else 0.0
    if largest_residual > RESIDUAL_FORCE_WARN_EV_PER_ANG:
        warnings.warn(
            f"The model's forces at the supplied geometry reach {largest_residual:.3g} eV/A (atom "
            f"{int(residual.argmax())}): the geometry is not its minimum, and the force constants are taken "
            "away from it (backends/mlip.py, part 3).",
            stacklevel=3,
        )

    corrections = []
    if symmetrize:
        fc = 0.5 * (fc + fc.transpose(1, 0, 3, 2))
        corrections.append("symmetrised: Phi <- (Phi + Phi^T) / 2")
    residual_before = float(np.linalg.norm(fc.sum(axis=1), axis=(1, 2)).max())

    record = {
        "source": "whole_cell_force_constants",
        "n_atoms": n,
        "n_force_calls": 6 * n,
        "n_force_calls_total": 6 * n + 1,
        "displacement_ang": distance,
        "largest_asymmetry_ev_per_ang2": asymmetry,
        "symmetrized": symmetrize,
        # After the symmetrisation (if any), before the sum rule is restored;
        # the raw number, before either, is under "raw".
        "acoustic_sum_rule_residual_before_ev_per_ang2": residual_before,
        "raw": {
            "largest_asymmetry_ev_per_ang2": asymmetry,
            "relative_asymmetry": relative,
            "acoustic_sum_rule_residual_ev_per_ang2": raw_sum_rule,
        },
        "reciprocity_check": reciprocity,
        "residual_force_max_ev_per_ang": largest_residual,
        "residual_force_rms_ev_per_ang": float(np.sqrt(np.mean(residual**2))) if n else 0.0,
        "corrections": corrections,
    }
    if restore_sum_rule:
        from ..hessian import _restore_acoustic_sum_rule

        # Every atom is "displaced" here: there are no DFT rows to tell
        # apart from filled ones, so the record's inside/outside split
        # collapses to one population, which is correct rather than a
        # misuse -- the whole cell came from one source.
        record["acoustic_sum_rule"] = _restore_acoustic_sum_rule(fc, list(range(n)))
        corrections.append("acoustic sum rule restored on the self-terms (hessian._restore_acoustic_sum_rule)")
    return fc, record
