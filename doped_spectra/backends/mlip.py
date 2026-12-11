"""The ``mlip`` force engine: a machine-learned interatomic potential as a
source of force constants -- for the atoms outside R of a hybrid Hessian
(``hessian.MLIPFiller``, ``--fill mlip``), or for every atom of the cell
(``ir.nep_phonon``, ``--backend nep``, which takes any model this module
loads). Forces only: never intensities.

0. What it is for, and what it is not
-------------------------------------
Forces only. A potential gives the far-field force constants of the
"hybrid phonons" of Sharma et al., arXiv:2505.01403 (Sec. II F, Eq. 6):
DFT rows near the defect, the potential elsewhere -- or the whole cell. It
gives no dielectric response: Born charges still come from one DFT
LEPSILON run (``born_charges/``, ``born_from``), and the Raman response
from DFT (``atomic_raman.py``: the displacement runs near the defect, the
bulk's tensors, or the projection) or from a separate rank-2 tensor model
(``backends/nep.py``, ``--tensor-model``). The checks both routes share
(charge, reciprocity, validation status) are ``doped_spectra/_model_checks.py``. Training happens outside this package, on a
GPU; ``mlip_training_data`` writes what it needs from DFT runs the
workflow already has (part 5).

1. Which model
--------------
Any ASE calculator: a name from ``KNOWN_MODELS``, a path to a model file,
or ``module:function`` returning a calculator. Loaded lazily, in float64.
MACE models (the named ones and ``.model`` files) run on TurboMACE, a
standalone engine for the same weights, unless ``MACE_BACKEND=torch``
asks for mace-torch (``backends/turbomace.py``); the record says which
engine ran (``engine``) and which ``.tmace`` export it read.

- Loew et al., arXiv:2412.16551: MatterSim-v1 is "the most accurate uMLIP
  for the calculation of phonons" of those they tested. ORB and eqV2-M,
  which "predict forces as a separate output rather than deriving them as
  energy gradients", "yield very low quality phonons, often imaginary".
- Sharma et al., arXiv:2505.01403, Table I: on 791 defects MatterSim-v1-5M
  and MACE-MPA-0 gave the lowest Huang-Rhys errors, MAE 0.8 and 1.0.
- Licences of the weights, checked 2026-10-15: MACE-MP-0 and MACE-MPA-0
  MIT (MACE documentation, foundation models); MACE-OMAT-0, which Turiansky
  et al. fine-tuned, and MACE-MATPES-0 under the Academic Software License;
  MatterSim-v1 MIT (its model card), "intended for research and
  experimental purposes". Every model's name, package version, weights hash
  and licence are recorded; a licence this module does not know is
  recorded as unknown, not guessed. MACE-MH-0/1 (the multi-head models)
  and MACE-MATPES-0 are under the Academic Software License (their release
  notes, checked 2026-10-23).

Multi-head models (MACE-MH-0, MACE-MH-1) are one set of weights with
several output heads, each fitted to another dataset; ``head`` (CLI
``--model-head``) picks one, and a multi-head model is refused without
it: its release notes name no default. A validation record is matched to
the head as well as to the weights.

1b. Which level of theory: the model's and the DFT's
----------------------------------------------------
The hybrid Hessian joins the potential's force constants to the DFT rows
at R, so the two should describe one energy surface. Each named model
records the level its weights were fitted to, and ``run_level`` reads the
DFT runs' (functional; Hubbard U per element). ``compare_levels`` lists
what differs, and the filler refuses a difference unless it is accepted
(``allow_level_mismatch``, CLI ``--allow-level-mismatch``), which records
it. A model of unknown level (a file without a training record, a
factory, MatterSim) is recorded as not checked, not refused.

The levels, from the datasets' own methods sections:

- MPtrj (MACE-MP-0; MACE-MPA-0, with sAlex): the Materials Project's
  PBE(+U), U from pymatgen's MPRelaxSet, applied in oxides and fluorides
  of Co, Cr, Fe, Mn, Mo, Ni, V and W. sAlex is not checked here.
- OMat24 (MACE-OMAT-0; MH's ``omat_pbe`` head): PBE(+U), "generated using
  the MPRelaxSet class defined in the pymatgen" library, U on oxides and
  fluorides of the same eight elements (Barroso-Luque et al.,
  arXiv:2410.12771, Sec. 4.2).
- MatPES (MACE-MATPES-PBE-0 and -R2SCAN-0; MH's ``matpes_r2scan`` head):
  PBE, or r2SCAN (METAGGA = R2SCAN), with LDAU = False for both (Kaplan et
  al., arXiv:2503.04070, Table S6).

So a PBE+U calculation with another U than the Materials Project's (NFPP's
U(Fe) = 4.0 eV against MPRelaxSet's) differs from every one of them, and
an r2SCAN head differs in the functional as well. The validation gate
(part 6) is what measures whether the difference matters.

2. Guard: force constants must be reciprocal
--------------------------------------------
Force constants are differences of forces, and a conservative force field
has a symmetric Jacobian: the force constant between (i, alpha) and
(j, beta) is the same whichever of the two is displaced. Before use,
``check_conservative`` measures both ways round, for random pairs on a
rattled cell (each atom's own block, across its directions, and its
neighbours'), and refuses beyond ``CONSERVATIVE_TOLERANCE_EV_PER_ANG2``.
That is the property phonons need, measured on forces alone. It is a
necessary condition for forces that are an energy gradient at these
geometries, tested on a few pairs; it is not a proof that the model is
conservative everywhere.

Loew et al. (arXiv:2412.16551) found that models which "predict forces as
a separate output rather than deriving them as energy gradients" (ORB,
eqV2-M) give poor, often imaginary phonons; their Jacobians are not
symmetric. The test does not compare forces with -dE/dx: energies carry
rounding that force differences do not. MACE-MPA-0 in float32 differs from
its own -dE/dx by 0.0021 eV/A on 64-atom CdTe and 0.016 eV/A on 216
atoms, while its float32 force constants give the float64 Gamma modes to
0.015 cm^-1 (scripts/mlip_foundation_cdte). The tolerance, 0.01 eV/A^2,
moves a 140 cm^-1 mode of a 1 eV/A^2 bond by at most 0.7 cm^-1, a third
of the validation gate's mean (part 6); MACE-MPA-0 sits two orders of
magnitude inside it.

3. Geometry
-----------
The force constants are taken at the DFT geometry, so they are consistent
with the DFT rows. That geometry is not the potential's minimum: its
residual forces there are recorded, and warned about above
``RESIDUAL_FORCE_WARN_EV_PER_ANG``. Sharma et al. found that relaxing with
the potential, from the DFT structure, mattered for pure-MLIP phonons;
``relax_diagnostic`` does that relaxation and reports how far the
structure moves, without using it.

4. One model per charge state
-----------------------------
The potentials loaded here are not conditioned on the cell's total charge
(no adapter passes one); a model fitted to one charge state describes that
electronic state. ``mlip_training_data`` records the
charge state of its runs (from NELECT and the POTCARs' valences) and
refuses to mix charge states; a model trained on one charge state, given
that record, is refused on a cell of another.

5. Fine-tuning data, not fine-tuning
------------------------------------
``mlip_training_data`` (``spec ir mlip-data``) writes an extxyz training
set and a manifest from:

- relaxation trajectories (doped/ShakeNBreak vasprun.xml): every ionic
  step, dropping frames with any force above 2 eV/A, as Turiansky et al.
  (arXiv:2508.09113) did;
- the ``--displace-within`` displacement statics;
- rattled statics, which ``spec ir setup --rattled N`` writes: every atom
  moved uniformly within 0.04 A, Zhou et al.'s recipe (arXiv:2509.00498,
  40 per defect).

It refuses to mix runs whose functional, U, ENCUT, ISPIN/MAGMOM, NELECT
(charge state) or POTCARs differ (the tags ``from_doped`` propagates, and
its hybrid tags), and ISPIN = 1 runs of VASP 6.6.0, whose total energies
are wrong on one build (docs/pitfalls.md: a 64-atom CdTe static there
reports +409 eV). A static whose SCF stopped at NELM short of EDIFF is
refused (``_convergence.py``). A relaxation's ionic steps that did are
dropped and counted instead: their forces are noise, but the steps after
them, which started from their wavefunctions, are often converged and good
labels. ``allow_unconverged`` keeps both, and records them. Energies are
the free energies VASP's forces are derivatives of (e_fr_energy). The MACE command to fine-tune on it is in
the manifest and in docs/techniques.md.

6. The validation gate
----------------------
``validate_model`` compares, on DFT data the model has not seen: force RMSE
on held-out frames, and the model's partial Hessian over the *same*
displaced atoms against the DFT one (frequencies, and the overlap of each
DFT mode with the model's modes within the frequency tolerance). Only a
model inside every threshold of ``VALIDATION_THRESHOLDS`` (overridable)
gives a spectrum marked ``validated: true``; every number is recorded
either way.
"""

from __future__ import annotations

import hashlib
import importlib
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from . import turbomace

__all__ = [
    "KNOWN_MODELS",
    "CONSERVATIVE_TOLERANCE_EV_PER_ANG2",
    "RESIDUAL_FORCE_WARN_EV_PER_ANG",
    "MAX_TRAINING_FORCE_EV_PER_ANG",
    "VALIDATION_THRESHOLDS",
    "load_model",
    "run_level",
    "compare_levels",
    "check_conservative",
    "relax_diagnostic",
    "run_charge",
    "rattled_structures",
    "mlip_training_data",
    "validate_model",
    "mlip_status",
]

#: Models known by name: how to load them, and the licence of their weights
#: (part 1). Anything else is allowed, by path or ``module:function``.
_MP_PBE_U = {"functional": "PBE", "hubbard_u": "materials_project"}
_PBE = {"functional": "PBE", "hubbard_u": {}}
_R2SCAN = {"functional": "r2SCAN", "hubbard_u": {}}
_ASL = "Academic Software License"
_FOUNDATIONS = "https://github.com/ACEsuit/mace-foundations/releases/download"

#: Models known by name: how to load them, the licence of their weights,
#: and the level their weights were fitted to (parts 1 and 1b). A
#: multi-head model lists its heads' levels instead, ``None`` for a head
#: whose level this module does not know. Model files are given by URL
#: where older mace-torch releases do not know the name. Anything else is
#: allowed, by path or ``module:function``.
KNOWN_MODELS: dict[str, dict] = {
    "mace-mp-0-small": {"loader": "mace_mp", "model": "small", "licence": "MIT", "level": _MP_PBE_U, "file": "2023-12-10-mace-128-L0_energy_epoch-249.model"},
    "mace-mp-0-medium": {"loader": "mace_mp", "model": "medium", "licence": "MIT", "level": _MP_PBE_U, "file": "2023-12-03-mace-128-L1_epoch-199.model"},
    "mace-mp-0-large": {"loader": "mace_mp", "model": "large", "licence": "MIT", "level": _MP_PBE_U, "file": "MACE_MPtrj_2022.9.model"},
    "mace-mpa-0": {"loader": "mace_mp", "model": "medium-mpa-0", "licence": "MIT", "level": _MP_PBE_U, "file": "mace-mpa-0-medium.model"},
    "mace-omat-0": {"loader": "mace_mp", "model": "medium-omat-0", "licence": _ASL, "level": _MP_PBE_U, "file": "mace-omat-0-medium.model"},
    "mace-matpes-pbe-0": {"loader": "mace_mp", "licence": _ASL, "level": _PBE,
                          "model": f"{_FOUNDATIONS}/mace_matpes_0/MACE-matpes-pbe-omat-ft.model"},
    "mace-matpes-r2scan-0": {"loader": "mace_mp", "licence": _ASL, "level": _R2SCAN,
                             "model": f"{_FOUNDATIONS}/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model"},
    "mace-mh-0": {"loader": "mace_mp", "licence": _ASL, "model": f"{_FOUNDATIONS}/mace_mh_1/mace-mh-0.model",
                  "heads": {"omat_pbe": _MP_PBE_U, "matpes_r2scan": _R2SCAN, "omol": None}},
    "mace-mh-1": {"loader": "mace_mp", "licence": _ASL, "model": f"{_FOUNDATIONS}/mace_mh_1/mace-mh-1.model",
                  "heads": {"omat_pbe": _MP_PBE_U, "matpes_r2scan": _R2SCAN, "omol": None}},
    "mattersim-v1-1m": {"loader": "mattersim", "model": "MatterSim-v1.0.0-1M.pth", "licence": "MIT", "level": None},
    "mattersim-v1-5m": {"loader": "mattersim", "model": "MatterSim-v1.0.0-5M.pth", "licence": "MIT", "level": None},
}

#: How far a model's force constant may differ between its two ways round
#: before it is refused (part 2), eV/A^2.
CONSERVATIVE_TOLERANCE_EV_PER_ANG2 = 0.01

#: The residual force at the DFT geometry above which the parse warns (part
#: 3): five times VASP's common EDIFFG = -0.01 eV/A. On a 3 eV/A^2 bond it
#: puts the potential's own minimum about 0.02 A away.
RESIDUAL_FORCE_WARN_EV_PER_ANG = 0.05

#: Relaxation frames with any force above this are dropped from training
#: data, as Turiansky et al. did (part 5).
MAX_TRAINING_FORCE_EV_PER_ANG = 2.0

#: The validation gate's defaults (part 6), each overridable:
#:
#: - force RMSE on held-out frames: 20 meV/A, three times the 4-7 meV/A
#:   Zhou et al. report on held-out frames for a defect-specific model;
#: - partial-Hessian frequencies, model against DFT over the same displaced
#:   atoms: mean absolute difference 2 cm^-1, largest 5 cm^-1, about the
#:   width of a room-temperature Raman line and the smallest gap across
#:   which lines are told apart;
#: - each DFT mode's overlap with the span of the model's modes within that
#:   5 cm^-1: median 0.95 (90% of the motion the same), lowest 0.8.
VALIDATION_THRESHOLDS = {
    "force_rmse_ev_per_ang": 0.02,
    "frequency_mae_cm1": 2.0,
    "frequency_max_cm1": 5.0,
    "overlap_median": 0.95,
    "overlap_min": 0.8,
    "frequency_window_cm1": 5.0,
}

# eV / (A^2 amu) -> cm^-1, as ir.partial_hessian_modes converts.
def _to_cm1(eigenvalues: np.ndarray) -> np.ndarray:
    from scipy.constants import atomic_mass, c, e, pi

    omega = np.sqrt(np.abs(eigenvalues) * e / (1e-20 * atomic_mass))
    return np.sign(eigenvalues) * omega / (2.0 * pi * c * 100.0)


# ---------------------------------------------------------------------------
# Loading a model (part 1)
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(spec: str, device: str = "cpu", dtype: str = "float64", head: str | None = None) -> tuple[Any, dict]:
    """``(ASE calculator, record)`` for ``spec``: a name in ``KNOWN_MODELS``,
    a path to a MACE ``.model`` file, or ``module:function``, which is
    imported and called with ``device`` and ``dtype`` keywords. ``head``
    picks a multi-head model's head (part 1), and is refused for a model
    with one. The record holds what the spectrum's metadata keeps: name,
    head, how it was loaded, the package version, the weights' SHA-256
    where a file is known, the licence (``"unknown"`` when this module does
    not know it) and the level the weights were fitted to (part 1b)."""
    # ``device`` is what was asked for. What a loader actually runs on is
    # recorded as ``device_effective`` where this module knows it (CPUNEP:
    # always the CPU); otherwise it is what the loader was given.
    record: dict = {"name": spec, "device": device, "device_requested": device,
                    "device_effective": f"{device} (as passed to the loader; not checked)", "dtype": dtype,
                    "head": head}
    if spec in KNOWN_MODELS:
        known = KNOWN_MODELS[spec]
        record["licence"] = known["licence"]
        heads = known.get("heads")
        if heads is not None and head not in heads:
            raise ValueError(
                f"{spec} is a multi-head model: pick a head with head= (CLI --model-head), one of "
                f"{', '.join(heads)}. Its release notes name no default, and the heads were fitted "
                "to different levels of theory (backends/mlip.py, part 1b)."
            )
        if heads is None and head is not None:
            raise ValueError(f"{spec} has one head: head={head!r} does not apply")
        record["training_level"] = heads[head] if heads is not None else known.get("level")
        if known["loader"] == "mace_mp":
            mace = _import("mace.calculators", "mace-torch", spec)
            if turbomace.engine() == "turbomace":  # the weights mace_mp would load, run by TurboMACE
                path = _mace_checkpoint(known["model"])
                if path is None:
                    raise RuntimeError(f"{spec}: mace-torch did not give the checkpoint of {known['model']!r} "
                                       "to export for TurboMACE (MACE_BACKEND=torch runs it on mace-torch)")
                calculator, loaded = turbomace.calculator(path, device, dtype, head)
                record.update(loaded, exported_with=f"mace-torch {_package_version('mace-torch')}")
            else:
                extra = {"head": head} if head is not None else {}
                calculator = mace.mace_mp(model=known["model"], device=device, default_dtype=dtype, **extra)
                record.update(engine="mace-torch", loaded_with=f"mace.calculators.mace_mp(model={known['model']!r}"
                                                               + (f", head={head!r})" if head is not None else ")"),
                              version=_package_version("mace-torch"))
                path = _mace_checkpoint(known["model"])
        else:
            mattersim = _import("mattersim.forcefield", "mattersim", spec)
            calculator = mattersim.MatterSimCalculator(load_path=known["model"], device=device)  # one head
            record.update(loaded_with=f"MatterSimCalculator(load_path={known['model']!r})",
                          version=_package_version("mattersim"))
            path = None
            if dtype != "float32":
                record["dtype"] = "as MatterSim loads it"
        record["weights_sha256"] = _sha256(path) if path else "not recorded: the file was not located"
        return calculator, record

    # A NEP model is a path that exists too, so it has to be recognised
    # *before* the MACE branch below: otherwise a nep.txt is handed to
    # MACECalculator, which fails on it for reasons that say nothing about
    # what went wrong. Recognised by the header's own first token, which is
    # what calorine reads, rather than by the filename -- a trained model
    # is routinely not called "nep.txt".
    if Path(spec).exists() and _is_nep_model(Path(spec)):
        from .nep import load_nep_model

        provider, record = load_nep_model(spec)
        if not hasattr(provider, "as_calculator"):
            raise ValueError(
                f"{spec} is a {record.get('model_type')} TNEP model: it predicts a dielectric response, "
                "not forces, so it cannot give modes. A force model and a susceptibility model are two "
                "files: this one goes to 'spec raman parse --backend nep --tensor-model'."
            )
        record.update(device="cpu", device_requested=device, device_effective="cpu (calorine CPUNEP)",
                      dtype="float64: CPUNEP evaluates in double")
        return provider.as_calculator(), record

    if Path(spec).exists():
        known_as = _known_by_file_name(Path(spec))
        heads = KNOWN_MODELS[known_as].get("heads") if known_as else None
        if heads is not None and head not in heads:
            raise ValueError(
                f"{spec} is {known_as}'s file, a multi-head model: pick a head with head= (CLI "
                f"--model-head), one of {', '.join(heads)} (backends/mlip.py, part 1b)."
            )
        mace = _import("mace.calculators", "mace-torch", spec)
        if turbomace.engine() == "turbomace":
            calculator, loaded = turbomace.calculator(Path(spec).resolve(), device, dtype, head)
            record.update(loaded, exported_with=f"mace-torch {_package_version('mace-torch')}")
        else:
            extra = {"head": head} if head is not None else {}
            calculator = mace.MACECalculator(model_paths=str(spec), device=device, default_dtype=dtype, **extra)
            record.update(engine="mace-torch", loaded_with="mace.calculators.MACECalculator(model_paths=...)"
                                                           + (f", head={head!r}" if head is not None else ""),
                          version=_package_version("mace-torch"))
        record.update(weights_sha256=_sha256(Path(spec)),
                      licence="unknown: a fine-tuned model inherits its foundation model's")
        sidecar = Path(f"{spec}.training.yaml")
        record["training_level"] = None
        if known_as:
            known = KNOWN_MODELS[known_as]
            record.update(recognised_as=f"{known_as}, by its file name", licence=known["licence"],
                          training_level=heads[head] if heads is not None else known.get("level"))
        if sidecar.exists():
            import yaml

            record["training"] = yaml.safe_load(sidecar.read_text())
            record["training_level"] = _level_from_settings((record["training"] or {}).get("settings"))
        return calculator, record

    if head is not None:
        raise ValueError(f"head={head!r} applies to a named multi-head model or a MACE model file, not {spec!r}")
    if ":" in spec:
        module_name, function_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
        calculator = factory(device=device, dtype=dtype)
        record.update(loaded_with=f"{spec}(device, dtype)", version=None,
                      weights_sha256="not recorded: a factory", licence="unknown", training_level=None)
        return calculator, record
    raise ValueError(
        f"model={spec!r} is not a known name ({', '.join(KNOWN_MODELS)}), a model file, or "
        "'module:function' returning an ASE calculator"
    )


def _known_by_file_name(path: Path) -> str | None:
    """The KNOWN_MODELS name whose published file this is, by file name: a
    model downloaded by hand (on a cluster whose home directory has no room
    for MACE's cache) keeps its heads and level. A fine-tuned model has its
    own name, and its training record instead."""
    for name, known in KNOWN_MODELS.items():
        published = known.get("file") or (Path(known["model"]).name if str(known.get("model", "")).startswith("http")
                                          else None)
        if published == path.name:
            return name
    return None


# ---------------------------------------------------------------------------
# Levels of theory: the model's and the DFT's (part 1b)
# ---------------------------------------------------------------------------

_METAGGA = {"R2SCAN": "r2SCAN", "SCAN": "SCAN", "RSCAN": "rSCAN"}
_GGA = {"PE": "PBE", "PS": "PBEsol", "91": "PW91", "RP": "RPBE", "AM": "AM05"}


def _true(value) -> bool:
    return str(value).strip().strip(".").upper() in ("T", "TRUE", "1")


def _functional(incar: dict) -> str:
    metagga = str(incar.get("METAGGA") or "").strip().upper()
    if metagga and metagga not in ("NONE", "--"):
        return _METAGGA.get(metagga, metagga)
    if _true(incar.get("LHFCALC", False)):
        return "hybrid (LHFCALC)"
    gga = str(incar.get("GGA") or "PE").strip().upper()
    return _GGA.get(gga, gga)


def _hubbard_u(incar: dict, species: list[str]) -> dict[str, float]:
    if not _true(incar.get("LDAU", False)):
        return {}
    values = incar.get("LDAUU") or []
    if isinstance(values, str):
        values = [float(v) for v in values.split()]
    if len(values) != len(species):
        raise ValueError(f"LDAUU has {len(values)} values for {len(species)} species {species}")
    return {el: float(u) for el, u in zip(species, values) if abs(float(u)) > 1e-9}


def _level_from_settings(settings: dict | None) -> dict | None:
    """The level of a training record's settings (``_settings``), or None."""
    if not settings or not settings.get("POTCAR"):
        return None
    species = [str(p).split()[1].split("_")[0] if " " in str(p) else str(p).split("_")[0] for p in settings["POTCAR"]]
    try:
        return {"functional": _functional(settings), "hubbard_u": _hubbard_u(settings, species)}
    except ValueError:
        return None


def run_level(run: str | Path) -> dict:
    """The level of theory of a VASP run (a directory, or its vasprun.xml):
    ``{"functional", "hubbard_u": {element: U}}``, from the directory's
    INCAR and POSCAR where they are there, else from vasprun.xml's echo of
    them (part 1b)."""
    run = Path(run)
    directory = run if run.is_dir() else run.parent
    if (directory / "INCAR").exists() and (directory / "POSCAR").exists():
        from pymatgen.io.vasp.inputs import Incar, Poscar

        incar = dict(Incar.from_file(directory / "INCAR"))
        species = list(Poscar.from_file(directory / "POSCAR", check_for_potcar=False).site_symbols)
    else:
        incar, species = _vasprun_incar_and_species(run if run.is_file() else directory / "vasprun.xml")
    return {"functional": _functional(incar), "hubbard_u": _hubbard_u(incar, species)}


def _vasprun_incar_and_species(path: Path) -> tuple[dict, list[str]]:
    """The <incar> echo and the species of a vasprun.xml (gzipped or not),
    read as far as needed: a trimmed fixture keeps both."""
    import xml.etree.ElementTree as ET

    from monty.io import zopen

    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    incar: dict = {}
    species: list[str] = []
    with zopen(str(path), "rb") as handle:
        for _, element in ET.iterparse(handle, events=("end",)):
            if element.tag == "incar":
                for item in element:
                    text = (item.text or "").strip()
                    incar[item.get("name")] = text.split() if item.tag == "v" else text
            elif element.tag == "array" and element.get("name") == "atomtypes":
                species = [row.find("c").text.strip().split("_")[0] for row in element.iter("rc")]
            if incar and species:
                break
    if not incar:
        raise ValueError(f"{path}: no <incar> echo to read the level of theory from")
    if isinstance(incar.get("LDAUU"), list):
        incar["LDAUU"] = [float(v) for v in incar["LDAUU"]]
    return incar, species


def _materials_project_u(elements: list[str]) -> dict[str, float]:
    """The U the Materials Project's PBE+U gives these elements: pymatgen's
    MPRelaxSet, keyed by the most electronegative element (O, F), as
    MPRelaxSet applies it."""
    from pymatgen.core import Element
    from pymatgen.io.vasp.sets import MPRelaxSet

    table = MPRelaxSet.CONFIG["INCAR"]["LDAUU"]
    anion = max(elements, key=lambda el: Element(el).X)
    values = table.get(anion, {})
    return {el: float(values[el]) for el in elements if el in values and abs(float(values[el])) > 1e-9}


def compare_levels(model: dict | None, dft: dict | None, elements: list[str]) -> dict:
    """What differs between the level a model was fitted to and the DFT's
    (part 1b), for a cell of ``elements``: ``{"status", "model", "dft",
    "differ"}``. ``status`` is ``"same"``, ``"differ"``, or ``"not
    checked: ..."`` where either level is unknown."""
    level = (model or {}).get("training_level")
    if level is None:
        return {"status": "not checked: the model's training level is not known", "dft": dft, "differ": {}}
    if dft is None:
        return {"status": "not checked: the DFT runs' INCAR could not be read", "model": level, "differ": {}}
    u = level["hubbard_u"]
    model_u = _materials_project_u(elements) if u == "materials_project" else dict(u)
    resolved = {"functional": level["functional"], "hubbard_u": model_u,
                "hubbard_u_from": "Materials Project (pymatgen MPRelaxSet)" if u == "materials_project" else "dataset"}
    differ: dict = {}
    if resolved["functional"] != dft["functional"]:
        differ["functional"] = {"model": resolved["functional"], "dft": dft["functional"]}
    for el in sorted(set(model_u) | set(dft["hubbard_u"])):
        a, b = model_u.get(el, 0.0), dft["hubbard_u"].get(el, 0.0)
        if abs(a - b) > 1e-3:
            differ[f"U({el})"] = {"model": a, "dft": b}
    return {"status": "differ" if differ else "same", "model": resolved, "dft": dft, "differ": differ}


#: What a level difference does on each route that checks it.
_SEAM = "The hybrid Hessian joins the two at R, so its seam would be between two energy surfaces."
WHOLE_CELL_LEVELS = (
    "The cell and the Born charges are these runs' and every force constant the potential's, so the modes "
    "would be of another energy surface than the one the cell was relaxed on."
)


def level_refusal(comparison: dict, consequence: str = _SEAM) -> str | None:
    """The message a level difference is refused with, or None.
    ``consequence`` says what the difference does on the route asking: the
    hybrid Hessian's seam by default, ``WHOLE_CELL_LEVELS`` for a model
    that gives every force constant."""
    if comparison.get("status") != "differ":
        return None
    shown = "; ".join(f"{k}: {v['model']} in the model, {v['dft']} in the DFT" for k, v in comparison["differ"].items())
    return (
        f"The potential was fitted to another level of theory than these DFT runs ({shown}). {consequence} "
        "Measure it with 'spec ir mlip-validate' and accept it with allow_level_mismatch=True (CLI "
        "--allow-level-mismatch), which records the difference (backends/mlip.py, part 1b)."
    )


def _is_nep_model(path: Path) -> bool:
    """Whether ``path`` is a GPUMD NEP model file, by its first token.

    GPUMD's own marker: the first line of a nep.txt begins ``nep`` followed
    by the version and the role (``nep4``, ``nep4_zbl``, ``nep4_dipole``,
    ``nep4_zbl_charge2``, ...). Cheap and content-based, so it does not
    depend on calorine being installed or on what the file is called -- and
    a binary MACE checkpoint fails it on the first read rather than by
    exception.
    """
    try:
        with path.open("rb") as handle:
            return handle.read(3) == b"nep"
    except OSError:  # pragma: no cover -- a path that exists but cannot be read
        return False


def _import(module: str, package: str, spec: str):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"model {spec!r} needs {package}, which is not installed here: "
            f'pip install "doped-spectra[mlip]" (MACE) or pip install mattersim'
        ) from exc


def _mace_checkpoint(model: str) -> Path | None:
    """The local file mace_mp loaded, where MACE says where it keeps it."""
    try:
        from mace.calculators.foundations_models import download_mace_mp_checkpoint
    except ImportError:
        return None
    try:
        return Path(download_mace_mp_checkpoint(model))
    except Exception:  # noqa: BLE001 -- the hash is provenance, not a precondition
        return None


# ---------------------------------------------------------------------------
# The guard and the geometry (parts 2 and 3)
# ---------------------------------------------------------------------------


def _atoms(structure, calculator):
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    return atoms


def check_conservative(
    calculator,
    structure,
    n_pairs: int = 6,
    rattle: float = 0.05,
    step: float = 0.01,
    reach: float = 3.5,
    tolerance: float = CONSERVATIVE_TOLERANCE_EV_PER_ANG2,
    seed: int = 0,
) -> dict:
    """Refuse a model whose forces have a curl (part 2): on ``structure``
    rattled by up to ``rattle`` A, ``n_pairs`` force constants, each from
    displacing either member of a pair by +/- ``step``. Half the pairs are
    one atom's own block across two directions (xy, yz, zx in turn), half
    an atom and a neighbour within ``reach`` A. Returns the record; raises
    beyond ``tolerance`` eV/A^2."""
    rng = np.random.default_rng(seed)
    atoms = _atoms(structure, calculator)
    n = len(atoms)
    base = atoms.get_positions() + rng.uniform(-rattle, rattle, size=(n, 3))
    columns: dict[tuple[int, int], np.ndarray] = {}

    def column(atom: int, axis: int) -> np.ndarray:
        """-dF/du of (atom, axis): one row of the force constants."""
        if (atom, axis) not in columns:
            forces = []
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[atom, axis] += sign * step
                atoms.set_positions(moved)
                forces.append(np.array(atoms.get_forces(), dtype=float))
            columns[(atom, axis)] = -(forces[0] - forces[1]) / (2.0 * step)
        return columns[(atom, axis)]

    pairs = []
    for k in range(n_pairs):
        i = int(rng.integers(n))
        if k % 2 == 0 or n == 1:
            alpha, beta = ((0, 1), (1, 2), (2, 0))[(k // 2) % 3]
            j = i
        else:
            near = [int(nb.index) for nb in structure.get_neighbors(structure[i], reach) if int(nb.index) != i]
            j = int(rng.choice(near)) if near else i
            alpha, beta = int(rng.integers(3)), int(rng.integers(3))
            if j == i and alpha == beta:
                beta = (alpha + 1) % 3
        forward, backward = column(i, alpha)[j, beta], column(j, beta)[i, alpha]
        pairs.append({"atoms": (i, j), "directions": ("xyz"[alpha], "xyz"[beta]),
                      "force_constants_ev_per_ang2": (float(forward), float(backward)),
                      "difference_ev_per_ang2": float(abs(forward - backward))})
    atoms.set_positions(base)
    largest = max(pair["difference_ev_per_ang2"] for pair in pairs)
    record = {
        "test": "force-constant symmetry: each pair displaced both ways round",
        "largest_asymmetry_ev_per_ang2": largest,
        "tolerance_ev_per_ang2": tolerance,
        "pairs": pairs,
        "evaluations": 2 * len(columns),
        "rattle_ang": rattle,
        "step_ang": step,
    }
    if largest > tolerance:
        worst = max(pairs, key=lambda pair: pair["difference_ev_per_ang2"])
        raise ValueError(
            f"The model's forces have a curl: the force constant between atom {worst['atoms'][0]} "
            f"({worst['directions'][0]}) and atom {worst['atoms'][1]} ({worst['directions'][1]}) is "
            f"{worst['force_constants_ev_per_ang2'][0]:.4g} or {worst['force_constants_ev_per_ang2'][1]:.4g} "
            f"eV/A^2 depending on which is displaced (tolerance {tolerance:g}). Its forces are not the "
            "gradient of any energy, and a model that predicts forces directly gives poor, often "
            "imaginary phonons (Loew et al., arXiv:2412.16551). Use a conservative model."
        )
    return record


def relax_diagnostic(calculator, structure, fmax: float = 0.01, steps: int = 500) -> dict:
    """Relax ``structure`` with the potential (ASE BFGS, cell fixed) and say
    how far it moved: a diagnostic of how far the DFT geometry is from the
    potential's minimum (part 3). The force constants are not taken there."""
    from ase.optimize import BFGS

    atoms = _atoms(structure, calculator)
    start = atoms.get_positions().copy()
    optimiser = BFGS(atoms, logfile=None)
    converged = bool(optimiser.run(fmax=fmax, steps=steps))
    delta = atoms.get_positions() - start
    frac = delta @ np.linalg.inv(np.asarray(atoms.get_cell()))
    delta = (frac - np.rint(frac)) @ np.asarray(atoms.get_cell())
    moved = np.linalg.norm(delta, axis=1)
    return {
        "converged": converged,
        "fmax_ev_per_ang": fmax,
        "steps": int(optimiser.nsteps),
        "largest_move_ang": float(moved.max()),
        "rms_move_ang": float(np.sqrt(np.mean(moved**2))),
        "atom_moved_most": int(moved.argmax()),
    }


def mlip_status() -> list[str]:
    """``spec info`` lines: ASE and the model packages, and whether each
    imports."""
    lines = []
    for display, package, module in (("ASE", "ase", "ase"), ("MACE", "mace-torch", "mace"),
                                     ("MatterSim", "mattersim", "mattersim")):
        version = _package_version(package)
        try:
            importlib.import_module(module)
        except ImportError as exc:
            state = "MISSING" if version is None else "BROKEN"
            lines.append(f"[{state}] {display} ({version or 'not installed'}) -- {str(exc).splitlines()[0]}")
        else:
            lines.append(f"[OK]      {display} {version}")
    lines.append("Models by name (--model; --model-head for a multi-head one), and the level each was fitted to:")
    for name, known in KNOWN_MODELS.items():
        if "heads" in known:
            level = ", ".join(f"{head} ({describe_level(lv)})" for head, lv in known["heads"].items())
            lines.append(f"  {name}: heads {level}; {known['licence']}")
        else:
            lines.append(f"  {name}: {describe_level(known.get('level'))}; {known['licence']}")
    return lines


def describe_level(level: dict | None) -> str:
    """A training level in words."""
    if level is None:
        return "level not known here"
    u = level["hubbard_u"]
    if u == "materials_project":
        return f"{level['functional']}+U, Materials Project U"
    if u:
        return f"{level['functional']}+U, " + ", ".join(f"U({el}) = {v:g}" for el, v in u.items())
    return f"{level['functional']}, no U"


# ---------------------------------------------------------------------------
# Training data (parts 4 and 5)
# ---------------------------------------------------------------------------

# What a training set must not mix (part 5): the physics from_doped carries
# from a source calculation, its hybrid tags, the functional, and the
# electron count.
def _physics_tags() -> tuple[str, ...]:
    from ..from_doped import _HYBRID_TAGS, PROPAGATED_INCAR_TAGS

    # The functional is among the propagated tags too: each tag once.
    return tuple(dict.fromkeys(
        ("GGA", "METAGGA", "ENMAX", *PROPAGATED_INCAR_TAGS, *_HYBRID_TAGS, "NELECT")
    ))


def _vasprun(path: Path):
    from pymatgen.io.vasp.outputs import Vasprun

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Vasprun(str(path), parse_dos=False, parse_eigen=False, parse_projected_eigen=False,
                       parse_potcar_file=False)


def _valences(path: Path) -> dict[str, float]:
    """``{element: ZVAL}`` from vasprun.xml's atominfo (gzipped or not)."""
    import xml.etree.ElementTree as ET

    from monty.io import zopen

    with zopen(str(path), "rb") as handle:
        for _, element in ET.iterparse(handle):
            if element.tag == "array" and element.attrib.get("name") == "atomtypes":
                out = {}
                for row in element.iter("rc"):
                    cells = [c.text.strip() for c in row.findall("c")]
                    out[cells[1]] = float(cells[3])
                return out
    raise ValueError(f"{path} has no atominfo block")


def run_charge(path: str | Path) -> int:
    """The charge state of the cell a vasprun.xml describes: the neutral
    electron count from its POTCARs' valences, minus NELECT."""
    path = Path(path)
    return _charge(_vasprun(path), path)


def _charge(run, path: Path) -> int:
    valence = _valences(path)
    neutral = sum(valence[site.specie.symbol] for site in run.final_structure)
    return int(round(neutral - float(run.parameters["NELECT"])))


def _settings(run) -> dict:
    parameters = run.parameters
    settings = {tag: parameters.get(tag) for tag in _physics_tags()}
    if settings.get("ENMAX") is None:
        settings["ENMAX"] = run.incar.get("ENCUT")
    settings["POTCAR"] = list(run.potcar_symbols)
    settings["VASP"] = run.vasp_version
    return settings


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        try:
            return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        except (TypeError, ValueError):
            return list(a or []) == list(b or [])
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) < 1e-6
    return a == b


def rattled_structures(structure, count: int, amplitude: float = 0.04, seed: int = 0) -> list:
    """``count`` copies of ``structure`` with every atom moved uniformly
    within ``amplitude`` A: radius and direction uniform, as Zhou et al.
    describe."""
    from pymatgen.core import Structure

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        direction = rng.normal(size=(len(structure), 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        radius = rng.uniform(0.0, amplitude, size=(len(structure), 1))
        out.append(Structure(structure.lattice, structure.species,
                             np.asarray(structure.cart_coords) + direction * radius,
                             coords_are_cartesian=True, to_unit_cell=True))
    return out


def _frames(run, path: Path, every_step: bool, max_force: float, skip=frozenset()) -> tuple[list, int]:
    """ASE Atoms for a parsed vasprun.xml's ionic steps (all, or the last),
    with REF_energy, REF_forces and REF_stress; frames with any force above
    ``max_force`` are dropped and counted. Ionic steps in ``skip`` are left
    out (and not counted here)."""
    from pymatgen.io.ase import AseAtomsAdaptor

    steps = run.ionic_steps if every_step else run.ionic_steps[-1:]
    frames, dropped = [], 0
    for k, step in enumerate(steps):
        if k in skip:
            continue
        forces = np.asarray(step["forces"], dtype=float)
        if np.linalg.norm(forces, axis=1).max() > max_force:
            dropped += 1
            continue
        atoms = AseAtomsAdaptor.get_atoms(step["structure"])
        atoms.info["REF_energy"] = float(step["e_fr_energy"])
        if step.get("stress") is not None:
            # VASP prints kBar, compressive positive; ASE's convention is eV/A^3, tensile positive.
            atoms.info["REF_stress"] = (-0.1 / 160.21766208 * np.asarray(step["stress"], dtype=float)).reshape(-1)
        atoms.arrays["REF_forces"] = forces
        atoms.info["source"] = str(path)
        atoms.info["ionic_step"] = k
        frames.append(atoms)
    return frames, dropped


def _ir_vaspruns(ir_dir: Path) -> list[Path]:
    from ..ir import _force_output

    disp = sorted((ir_dir / "phonon_displacements").glob("disp-*"))
    rattled = sorted((ir_dir / "rattled_statics").glob("rattle-*"))
    return [_force_output(d, "vasprun.xml") for d in disp + rattled]


def _unconverged_steps(run, path: Path) -> set[int]:
    """The ionic steps of a relaxation whose SCF stopped at NELM short of
    EDIFF. When the SCF record does not line up with the ionic steps, the
    run is judged whole, and refused (``_convergence.py``)."""
    from .._convergence import require_scf_converged, scf_convergence

    checks = scf_convergence(path)
    if not checks or checks[-1].converged:
        return set()
    check = checks[-1]
    if len(check.loops) != len(run.ionic_steps):
        require_scf_converged([path], "relaxations")
        return set()
    return set(check.unconverged_loops)


def mlip_training_data(
    output_dir: str | Path,
    relaxations=(),
    ir_dirs=(),
    rattled=(),
    hold_out: float = 0.0,
    max_force: float = MAX_TRAINING_FORCE_EV_PER_ANG,
    seed: int = 0,
    allow_unconverged: bool = False,
) -> dict:
    """Write ``train.xyz`` (and ``test.xyz`` with ``hold_out`` > 0) and
    ``mlip_data_manifest.yaml`` from DFT runs the workflow already has
    (module docstring, part 5): relaxation vasprun.xml files (every ionic
    step), IR calculation roots (their displacement and rattled statics),
    and further rattled-static vasprun.xml files. Refuses runs that differ
    in physics or charge state, and ISPIN = 1 runs of VASP 6.6.0. The
    held-out frames are drawn from the statics, never the relaxations,
    whose neighbouring steps are near copies of each other.

    A static whose SCF stopped at NELM short of EDIFF is refused, and a
    relaxation's ionic steps that did are dropped and counted
    (``frames["dropped_unconverged_scf"]``); ``allow_unconverged=True``
    keeps both, with a warning, and lists them under ``scf_convergence``
    (module docstring, part 5)."""
    import yaml
    from ase.io import write

    from .._convergence import require_scf_converged, scf_gate

    output_dir = Path(output_dir)
    sources = (
        [(Path(p), "relaxation", True) for p in relaxations]
        + [(p, "displacement", False) for d in ir_dirs for p in _ir_vaspruns(Path(d))]
        + [(Path(p), "rattled", False) for p in rattled]
    )
    if not sources:
        raise ValueError("no runs given: pass relaxations=, ir_dirs= or rattled=")
    missing = [str(p) for p, *_ in sources if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing vasprun.xml: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    gate = scf_gate(allow_unconverged)
    with gate:
        require_scf_converged([p for p, kind, _ in sources if kind != "relaxation"], "static runs")

    reference, reference_path, charge = None, None, None
    frames, statics, dropped, unconverged, records = [], [], 0, 0, []
    for path, kind, every_step in sources:
        run = _vasprun(path)
        settings = _settings(run)
        if str(settings["VASP"]).startswith("6.6.0") and run.parameters.get("ISPIN", 1) == 1:
            raise ValueError(
                f"{path} is an ISPIN = 1 run of VASP 6.6.0, whose total energies are wrong on one "
                "build (docs/pitfalls.md, 'Known issues'; the CdTe fixture's static reports +409 eV "
                "for 64 atoms). A potential trained on those energies learns the error. Rerun at "
                "ISPIN = 2 (--force-ispin2), or leave these runs out."
            )
        if reference is None:
            reference, reference_path, charge = settings, path, _charge(run, path)
        else:
            differ = [tag for tag in settings if tag != "VASP" and not _same(settings[tag], reference[tag])]
            if differ:
                shown = "; ".join(f"{tag}: {reference[tag]} in {reference_path}, {settings[tag]} here" for tag in differ[:4])
                raise ValueError(
                    f"{path} does not describe the same physics as the other runs ({shown}). A "
                    "potential trained on a mixture learns neither: functional, U, ENCUT, "
                    "ISPIN/MAGMOM, NELECT (the charge state) and POTCARs must all match."
                )
        skip: set[int] = set()
        if kind == "relaxation":
            with gate:
                skip = _unconverged_steps(run, path)
                if skip and gate.allow:
                    require_scf_converged([path], "relaxations")  # warns, and goes into the provenance
                    skip = set()
        new, lost = _frames(run, path, every_step, max_force, skip)
        dropped += lost
        unconverged += len(skip)
        for atoms in new:
            atoms.info["config_type"] = kind
        (frames if kind == "relaxation" else statics).extend(new)
        records.append({"path": str(path), "kind": kind, "frames": len(new), "dropped": lost,
                        **({"dropped_unconverged_scf": sorted(skip)} if skip else {}),
                        "sha256": _sha256(path)})

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(statics))
    n_test = int(round(hold_out * len(statics)))
    test = [statics[i] for i in order[:n_test]]
    train = frames + [statics[i] for i in order[n_test:]]
    output_dir.mkdir(parents=True, exist_ok=True)
    if train:
        write(output_dir / "train.xyz", train, format="extxyz")
    if test:
        write(output_dir / "test.xyz", test, format="extxyz")

    manifest = {
        "schema_version": 1,
        "generated_by": "doped_spectra.backends.mlip.mlip_training_data",
        "charge_state": charge,
        "settings": {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in reference.items()},
        "energy": "e_fr_energy (the free energy VASP's forces are derivatives of), as REF_energy",
        "keys": {"energy": "REF_energy", "forces": "REF_forces", "stress": "REF_stress"},
        "max_force_ev_per_ang": max_force,
        "frames": {"train": len(train), "test": len(test), "dropped_above_max_force": dropped,
                   "dropped_unconverged_scf": unconverged},
        "hold_out": hold_out,
        "seed": seed,
        "sources": records,
        "train_with": MACE_FINETUNE_COMMAND,
        **gate.provenance(),
    }
    (output_dir / "mlip_data_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return manifest


#: The MACE fine-tuning command for a training set from mlip_training_data,
#: with the flags of the MACE documentation's naive fine-tuning example
#: (mace-docs, "Fine-tuning", checked 2026-10-15) and the keys this module
#: writes. Turiansky et al. used lr 0.001, batch size 1, float64, forces
#: weighted 10x the energy and up to 500 epochs; the documentation's
#: example uses 6 epochs and batch size 2. The stress weight is zero: the
#: relaxations were at fixed cell, and Turiansky et al. set stress to zero
#: too. The foundation model is a choice with a licence attached (part
#: 1). Copy mlip_data_manifest.yaml next to the fine-tuned model as
#: <model>.training.yaml, and load_model reads its charge state and runs.
MACE_FINETUNE_COMMAND = (
    "mace_run_train --name=<defect>_<charge> --foundation_model=<medium-mpa-0 or a path> "
    "--multiheads_finetuning=False --train_file=train.xyz --valid_fraction=0.1 "
    "--test_file=test.xyz --energy_key=REF_energy --forces_key=REF_forces "
    "--stress_key=REF_stress --energy_weight=1.0 --forces_weight=10.0 --stress_weight=0.0 --E0s=estimated "
    "--lr=0.001 --weight_decay=0.0 --scaling=rms_forces_scaling --batch_size=1 "
    "--max_num_epochs=<100-500> --ema --ema_decay=0.999 --amsgrad --clip_grad=1.0 "
    "--default_dtype=float64 --device=cuda --seed=3"
)


# ---------------------------------------------------------------------------
# The validation gate (part 6)
# ---------------------------------------------------------------------------


def _model_rows(calculator, structure, atoms_displaced, distance: float) -> np.ndarray:
    """The model's force-constant rows of the displaced atoms, over those
    atoms only: the block a clamped partial Hessian uses."""
    atoms = _atoms(structure, calculator)
    reference = np.array(atoms.get_positions(), dtype=float)
    n = len(atoms_displaced)
    block = np.zeros((n, n, 3, 3))
    try:
        for k, atom in enumerate(atoms_displaced):
            for alpha in range(3):
                forces = []
                for sign in (1.0, -1.0):
                    moved = reference.copy()
                    moved[atom, alpha] += sign * distance
                    atoms.set_positions(moved)
                    forces.append(np.array(atoms.get_forces(), dtype=float)[atoms_displaced])
                block[k, :, alpha, :] = -(forces[0] - forces[1]) / (2.0 * distance)
    finally:
        atoms.set_positions(reference)
    return block


def _block_modes(block: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies (cm^-1) and mass-weighted eigenvectors of a symmetrised
    force-constant block, as ir.partial_hessian_modes diagonalises it."""
    n = block.shape[0]
    matrix = block.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    matrix = 0.5 * (matrix + matrix.T)
    weights = np.repeat(np.sqrt(masses), 3)
    eigenvalues, vectors = np.linalg.eigh(matrix / np.outer(weights, weights))
    return _to_cm1(eigenvalues), vectors


def _training_overlap(model: dict | None, ir_dir: Path) -> dict | None:
    """How many of ``ir_dir``'s displacement runs went into the model's
    training set, by SHA-256 against its training record (the manifest
    ``load_model`` reads from ``<model>.training.yaml``); ``None`` when the
    model carries no record."""
    from ..ir import _force_output

    sources = ((model or {}).get("training") or {}).get("sources")
    if not sources:
        return None
    trained = {source.get("sha256") for source in sources}
    runs = [_force_output(d, "vasprun.xml") for d in sorted((ir_dir / "phonon_displacements").glob("disp-*"))]
    seen = [str(run) for run in runs if run.exists() and _sha256(run) in trained]
    return {"runs": len(runs), "in_training": len(seen), "first": seen[:3]}


def _settings_against_training(model: dict | None, ir_dir: Path, ignore=()) -> dict | None:
    """The physics settings of ``ir_dir``'s displacement runs that differ
    from the model's training data (``{tag: {training, here}}``), or
    ``None`` when the model carries no training record. Tags in ``ignore``
    are not compared, and are recorded."""
    from ..ir import _force_output

    trained = ((model or {}).get("training") or {}).get("settings")
    if not trained:
        return None
    runs = [_force_output(d, "vasprun.xml") for d in sorted((ir_dir / "phonon_displacements").glob("disp-*"))]
    try:
        here = _settings(_vasprun(runs[0]))
    except Exception as exc:  # noqa: BLE001 -- a trimmed vasprun.xml has no parameters to compare
        return {"status": f"not checked: {type(exc).__name__} reading the INCAR parameters of {runs[0] if runs else ir_dir}",
                "differ": {}, "ignored": list(ignore)}
    differ = {tag: {"training": trained.get(tag), "here": here[tag]} for tag in here
              if tag != "VASP" and tag not in ignore and not _same(here[tag], trained.get(tag))}
    return {"status": "checked", "differ": differ, "ignored": list(ignore)}


def validate_model(
    calculator,
    ir_dir: str | Path,
    held_out=None,
    thresholds: dict | None = None,
    model: dict | None = None,
    ignore_settings=(),
    allow_unconverged: bool = False,
) -> dict:
    """The validation gate (module docstring, part 6) for ``calculator`` on
    ``ir_dir``, a finished ``--displace-within`` calculation it was not
    trained on: the model's partial Hessian over the same displaced atoms
    against the DFT one, and, with ``held_out`` (an extxyz written by
    ``mlip_training_data``, or ASE Atoms with REF_forces), the force RMSE.
    Returns every number and ``validated``: true only inside every
    threshold, and, for a model that carries its training record, only if
    none of ``ir_dir``'s runs were in its training set and they share its
    physics settings. ``ignore_settings`` names tags whose difference is
    known to be harmless (ISPIN = 1 against ISPIN = 2 with zero moments,
    for a non-magnetic cell); they are recorded. A DFT displacement run
    whose SCF stopped at NELM short of EDIFF is refused, unless
    ``allow_unconverged=True`` (recorded; ``_convergence.py``)."""
    from .._convergence import scf_gate
    from ..ir import _partial_hessian_rows
    from ..phonons import pmg_to_phonopy

    limits = {**VALIDATION_THRESHOLDS, **(thresholds or {})}
    with scf_gate(allow_unconverged) as gate:
        rows = _partial_hessian_rows(Path(ir_dir))
    displaced = list(rows.displaced)
    masses = np.asarray(pmg_to_phonopy(rows.structure).masses)[displaced]
    dft_freqs, dft_vectors = _block_modes(rows.rows[:, displaced], masses)
    ml_freqs, ml_vectors = _block_modes(_model_rows(calculator, rows.structure, displaced, rows.distance), masses)

    differences = np.abs(np.sort(ml_freqs) - np.sort(dft_freqs))
    window = limits["frequency_window_cm1"]
    overlaps = []
    for i, f in enumerate(dft_freqs):
        near = np.abs(ml_freqs - f) <= window
        overlaps.append(float(np.linalg.norm(ml_vectors[:, near].T @ dft_vectors[:, i])) if near.any() else 0.0)
    overlaps = np.asarray(overlaps)
    record: dict = {
        "ir_dir": str(Path(ir_dir).resolve()),
        "displaced_atoms": displaced,
        "frequency_mae_cm1": float(differences.mean()),
        "frequency_max_cm1": float(differences.max()),
        "overlap_median": float(np.median(overlaps)),
        "overlap_min": float(overlaps.min()),
        "dft_frequencies_cm1": np.round(dft_freqs, 3).tolist(),
        "model_frequencies_cm1": np.round(ml_freqs, 3).tolist(),
        "thresholds": limits,
        "model": model,
        **gate.provenance(),
        # Recorded, not a check: the frequencies above measure what a level
        # difference does, which is what the gate is for (part 1b).
        "training_level": compare_levels(model, rows.level, sorted({s.specie.symbol for s in rows.structure})),
        # What a pass covers, so a later use can be checked against it
        # (_model_checks.validation_status): this cell's charge state and
        # species, and the two quantities compared -- not every task.
        "scope": {
            "charge": rows.charge_info,
            "species": sorted({site.specie.symbol for site in rows.structure}),
            "task": ("the partial Hessian of the displaced atoms of ir_dir (frequencies and mode overlaps), "
                     "and held-out forces"),
        },
    }
    checks = {
        "frequency_mae_cm1": record["frequency_mae_cm1"] <= limits["frequency_mae_cm1"],
        "frequency_max_cm1": record["frequency_max_cm1"] <= limits["frequency_max_cm1"],
        "overlap_median": record["overlap_median"] >= limits["overlap_median"],
        "overlap_min": record["overlap_min"] >= limits["overlap_min"],
    }
    if held_out is not None:
        frames = held_out
        if isinstance(held_out, (str, Path)):
            from ase.io import read

            frames = read(str(held_out), index=":")
        errors = []
        for frame in frames:
            reference = np.asarray(frame.arrays["REF_forces"], dtype=float)
            atoms = frame.copy()
            atoms.calc = calculator
            errors.append(np.asarray(atoms.get_forces(), dtype=float) - reference)
        record["force_rmse_ev_per_ang"] = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))
        record["held_out_frames"] = len(errors)
        checks["force_rmse_ev_per_ang"] = record["force_rmse_ev_per_ang"] <= limits["force_rmse_ev_per_ang"]
    else:
        record["force_rmse_ev_per_ang"] = None
        checks["force_rmse_ev_per_ang"] = False
        record["note"] = "no held-out frames given: the force RMSE is not checked, and the model is not validated"
    overlap = _training_overlap(model, Path(ir_dir))
    if overlap is None:
        record["training_overlap"] = (
            "not checked: the model carries no training record (<model>.training.yaml). Validate "
            "on runs it was not trained on."
        )
    else:
        record["training_overlap"] = overlap
        checks["runs_not_in_training"] = overlap["in_training"] == 0
    settings = _settings_against_training(model, Path(ir_dir), tuple(ignore_settings))
    if settings is not None:
        record["settings_against_training"] = settings
        if settings["status"] == "checked":
            checks["same_settings_as_training"] = not settings["differ"]
    record["checks"] = checks
    record["validated"] = bool(all(checks.values()))
    return record
