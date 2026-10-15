"""Capabilities implemented by doped-spectra, independent of installed engines.

XAS and optical adapters are loaded on demand. Other techniques use their existing
VASP workflows; listing them here does not imply they have GPAW equivalents. The
``mlip`` engine supplies forces only, for IR and Raman modes (``backends/mlip.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ._base import OpticalBackend, XASBackend

__all__ = ["BackendCapabilities", "available_backends", "get_capabilities", "get_xas_backend",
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
        "mlip", ("ir", "raman"), ("ASE", "an interatomic potential: MACE, MatterSim, or any ASE calculator"),
        ("Forces only: the force constants of the atoms outside R of a hybrid Hessian (--fill mlip).",
         "No dielectric response: Born charges and Raman tensors still come from DFT.",
         "One potential per charge state: it has no notion of charge.",
         "Refused if its forces are not its energy's gradient (backends/mlip.py, part 2)."),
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
