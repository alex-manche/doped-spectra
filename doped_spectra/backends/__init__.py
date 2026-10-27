"""Capabilities implemented by doped-spectra, independent of installed engines.

XAS and optical adapters are loaded on demand. Other techniques use their existing
VASP workflows; listing them here does not imply they have GPAW equivalents.

Vocabulary, kept separate on purpose
------------------------------------
- **engine**: the electronic-structure code (VASP, FEFF, GPAW) whose runs are set
  up and parsed. ``_CAPABILITIES`` lists engines; ``mlip`` is listed there too, as
  the *force provider* for IR and Raman modes.
- **force provider**: where force constants come from -- the DFT displacement
  runs, or an interatomic potential (MACE, MatterSim, a GPUMD NEP model, any ASE
  calculator). Forces alone give modes, never IR or Raman intensities.
- **mode construction**: ``full`` (every atom from one source), ``partial`` (the
  displaced atoms against a clamped crystal), ``hybrid`` (DFT rows near the
  defect, a filler outside: ``--fill bulk|mlip``), ``whole-cell model``
  (``--backend nep``: every atom from ``--model``).
- **Born-charge source**: the cell's own LEPSILON, or a neutral donor
  (``--born-from``, defects-file ``born_from``).
- **Raman/dielectric response**: DFT eps at +/-Q (per mode), atomic d(eps)/du
  from ``--with-epsilon`` runs, the bulk's tensors (outside R, or projection), or a
  rank-2 tensor model (``--tensor-model``).
- **implemented** (setup and parse exist), **dependency available** (``spec
  info`` checks the import) and **validated** (a scientific comparison exists)
  are three different statements. ``ROUTES`` records the first and the third;
  ``spec info`` adds the second.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ._base import OpticalBackend, XASBackend

__all__ = ["BackendCapabilities", "Route", "ROUTES", "available_backends", "get_capabilities", "get_xas_backend",
           "get_optical_backend"]


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    techniques: tuple[str, ...]
    runtime_requirements: tuple[str, ...]
    limitations: tuple[str, ...] = ()
    xas_edges: tuple[str, ...] | None = None

    def supports(self, technique: str) -> bool:
        """Whether both setup and parsing are implemented for this technique."""
        return technique.lower() in self.techniques

    def require(self, technique: str, *, edge: str | None = None) -> None:
        if not self.supports(technique):
            raise ValueError(
                f"backend={self.name!r} does not support {technique!r} in doped-spectra; "
                f"supported techniques: {', '.join(self.techniques)}"
            )
        if edge is not None and self.xas_edges is not None and edge not in self.xas_edges:
            raise ValueError(
                f"backend={self.name!r} supports {', '.join(f'edge={e!r}' for e in self.xas_edges)} only; "
                f"got edge={edge!r}"
            )


_CAPABILITIES = {
    "vasp": BackendCapabilities(
        "vasp", ("ir", "raman", "nmr", "xas", "xanes", "xps", "optical", "eels", "photoemission", "pl", "tas"),
        ("VASP",),
        ("XAS energies require alignment between calculations.",
         "Technique-specific physical validity checks still apply (including NMR)."),
    ),
    "feff": BackendCapabilities(
        "feff", ("xas", "xanes", "exafs"), ("FEFF",),
        ("Finite clusters; no periodic electronic-structure workflows.",),
    ),
    "mlip": BackendCapabilities(
        "mlip", ("ir", "raman"),
        ("ASE", "an interatomic potential: MACE, MatterSim, a GPUMD NEP model (calorine), or any ASE calculator"),
        ("Forces only, so modes only: the atoms outside R of a hybrid Hessian (--fill mlip), or every atom of "
         "the cell (--backend nep, which takes any of these models despite its name).",
         "No dielectric response from a force model: Born charges come from DFT (or a neutral donor); Raman "
         "response from DFT eps, atomic tensors, the bulk's tensors, or a rank-2 tensor model (--tensor-model).",
         "Charge: a model trained on one charge state is refused on another when both are known; an unknown "
         "training or cell charge is recorded as unchecked. No adapter passes a total charge to a model.",
         "Refused if its finite-difference force constants are not reciprocal (necessary for an energy "
         "gradient, not a proof); --no-conservative-check bypasses it, recorded.",
         "validated: true only for a passing 'spec ir mlip-validate' record of the same weights (by hash), "
         "within its charge state and species."),
    ),
    "gpaw": BackendCapabilities(
        "gpaw", ("xas", "xanes", "optical", "eels"), ("GPAW", "ASE", "PAW datasets"),
        ("Neutral, nonmagnetic structures only.",
         "XAS: closed shell, K edge, finite differences, PBE/LDA, half/full 1s hole.",
         "XAS: site-specific DKS energies are required for aligned site averages.",
         "Optical/EELS: 3D periodic, plane waves, PBE/LDA, RPA at q=0; Cartesian diagonal response."),
        xas_edges=("K",),
    ),
}


@dataclass(frozen=True)
class Route:
    """One IR/Raman route: where the modes and the response come from, the
    command, what it needs to run, and its evidence level."""

    technique: str
    modes: str
    response: str
    command: str
    requires: tuple[str, ...]
    validation: str


#: The IR and Raman routes that are implemented (setup and parse). The
#: ``validation`` column is the evidence, not a promise: "unit/analytical"
#: means checked against exact models in the test suite only.
ROUTES = (
    Route("ir", "full DFT finite displacements or DFPT", "DFT Born charges (own, or a neutral donor)",
          "spec ir setup / spec ir parse [--born-from DIR]", ("phonopy",),
          "integration tests on stored CdTe outputs"),
    Route("ir", "partial Hessian (--displace-within, clamped)", "DFT Born charges", "spec ir parse",
          ("phonopy",), "unit/analytical; a local-mode approximation"),
    Route("ir", "hybrid: DFT rows + bulk force constants (--fill bulk)", "DFT Born charges", "spec ir parse --fill bulk",
          ("phonopy",), "unit/analytical; radius/cutoff convergence not benchmarked"),
    Route("ir", "hybrid: DFT rows + interatomic potential (--fill mlip)", "DFT Born charges",
          "spec ir parse --fill mlip --model M", ("phonopy", "ase", "the model's package"),
          "per model: 'spec ir mlip-validate'; none shipped validated"),
    Route("ir", "whole-cell model (--backend nep --model M)", "DFT Born charges", "spec ir parse --backend nep",
          ("phonopy", "ase", "the model's package"), "per model: 'spec ir mlip-validate'; none shipped validated"),
    Route("raman", "any IR mode source above", "DFT eps at +/-Q per mode", "spec raman setup / parse --dir",
          ("phonopy",), "integration tests on stored outputs"),
    Route("raman", "any IR mode source above", "atomic d(eps)/du from --with-epsilon runs (+ bulk tensors outside R)",
          "spec raman parse --ir-dir [--bulk-tensors]", ("phonopy",), "unit/analytical (bond-polarisability model)"),
    Route("raman", "projection onto the bulk's Gamma modes", "bulk Raman tensors", "spec raman parse --projection",
          ("phonopy",), "unit/analytical; poorly projected modes listed and left out"),
    Route("raman", "DFT, whole-cell model or hybrid modes", "rank-2 TNEP susceptibility (--tensor-model)",
          "spec raman parse --backend nep --tensor-model T", ("phonopy", "calorine"),
          "wiring tested with a stubbed model; TNEP normalisation and response unvalidated"),
)


def available_backends(technique: str | None = None) -> tuple[str, ...]:
    """Return supported engine names, optionally filtered by technique."""
    return tuple(name for name, cap in _CAPABILITIES.items()
                 if technique is None or cap.supports(technique))


def get_capabilities(backend: str) -> BackendCapabilities:
    try:
        return _CAPABILITIES[backend]
    except KeyError:
        raise ValueError(
            f"backend must be one of {available_backends()}, got {backend!r}"
        ) from None


def get_xas_backend(backend: str) -> XASBackend:
    """Load an XAS adapter, without requiring the external engine runtime."""
    get_capabilities(backend).require("xas")
    return cast("XASBackend", import_module(f"{__name__}.{backend}"))


def get_optical_backend(backend: str) -> OpticalBackend:
    """Load a dielectric-response adapter; EELS uses the same optical workflow."""
    get_capabilities(backend).require("optical")
    return cast("OpticalBackend", import_module(f"{__name__}.{backend}"))
