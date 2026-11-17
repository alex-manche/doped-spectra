"""Engine I/O contracts. These objects contain arrays, never ``Spectrum`` objects.

The shared workflow owns site selection, manifests, caching, weighting and
Spectrum construction. Backends own physical settings and energy references.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, Sequence

import numpy as np

if TYPE_CHECKING:
    from pymatgen.core import Structure


@dataclass(frozen=True)
class XASOptions:
    """Compatibility boundary for the existing XAS setup keyword arguments."""

    potcar_path: str | Path | None = None
    cl_z: float = 1.0
    method: str = "xch"
    nbands: int | None = None
    incar_settings: dict | None = None
    kpoints: object = None
    cluster_radius: float | None = None
    corehole: str = "FSR"
    exchange: Sequence[float] | None = None
    scf_radius: float | None = None
    feff_spectrum: str = "XANES"
    feff_tags: dict | None = None
    feff_site_scf: dict | None = None
    gpaw_settings: dict | None = None
    gpaw_core_hole: float = 0.5
    gpaw_fwhm: float = 0.5
    gpaw_dks_energies: dict[int, float] | None = None
    #: ``(state, reason)`` as ``from_doped.magnetic_state`` returns it: what
    #: the calculation the structure came from did about spin. FEFF records
    #: it; VASP inherits ISPIN and MAGMOM through its INCAR instead.
    source_magnetism: tuple[str, str] | None = None

    def reject_unused(self, backend: str, accepted: set[str]) -> None:
        """Reject non-default settings that the selected engine cannot use."""
        given = []
        for option in fields(self):
            if option.name in accepted:
                continue
            value = getattr(self, option.name)
            changed = value is not None if option.default is None else value != option.default
            if changed:
                given.append(option.name)
        if given:
            raise ValueError(
                f"backend={backend!r} does not use {', '.join(sorted(given))}; "
                "drop settings for other backends rather than silently ignoring them"
            )


@dataclass
class XASSetup:
    """Prepared writer and engine provenance for a set of calculated sites.

    ``write_site(index, directory)`` returns per-site manifest fields.
    ``shared_site_fields`` selects fields inherited by an uncalculated site
    that reuses a far-site representative's output.
    """

    write_site: Callable[[int, Path], dict]
    provenance: dict
    result_metadata: dict = field(default_factory=dict)
    shared_site_fields: tuple[str, ...] = ()


@dataclass
class XASCurve:
    """A dense scalar curve read from one engine calculation."""

    positions: np.ndarray
    intensities: np.ndarray
    metadata: dict = field(default_factory=dict)


@dataclass
class XASParser:
    """Engine-specific readers plus a declaration of the resulting quantity.

    The shared workflow calls ``read_site(entry)`` once per unique directory.
    ``total_metadata`` receives manifest entries and the directory-to-curve
    cache, so it can aggregate provenance without depending on Spectrum.
    Grid/extrapolation policies preserve each engine's energy convention.
    """

    read_site: Callable[[dict], XASCurve]
    total_metadata: Callable[[list[dict], dict[str, XASCurve]], dict]
    metadata: dict = field(default_factory=dict)
    kind: str = "xas"
    units: str = "eV"
    grid: Literal["first", "union"] = "first"
    extrapolation: Literal["constant", "zero"] = "constant"


class XASBackend(Protocol):
    """Implemented by each engine module, with no dependency on shared analysis."""

    REQUIRE_PAIRED_REGION: bool

    def prepare_xas(self, structure: Structure, edge: str, options: XASOptions,
                    calculated_sites: set[int]) -> XASSetup: ...

    def xas_parser(self, root: Path, manifest: dict, outcar_name: str) -> XASParser: ...


@dataclass(frozen=True)
class OpticalOptions:
    """Settings accepted at the public optical setup boundary."""

    kpoints: object = None
    nbands: int | None = None
    potcar_path: str | Path | None = None
    nedos: int = 3000
    cshift: float = 0.1
    incar_settings: dict | None = None
    gpaw_settings: dict | None = None
    gpaw_response_settings: dict | None = None


@dataclass
class OpticalSetup:
    write_inputs: Callable[[Path], None]
    provenance: dict
    result_metadata: dict = field(default_factory=dict)


@dataclass
class OpticalData:
    """Raw dielectric response; averaging and derived spectra remain shared.

    ``eps`` has shape (nE, 3, 3). Uncomputed off-diagonal components may
    be NaN; available components must then be declared in metadata.
    """

    energies_eV: np.ndarray
    eps: np.ndarray
    structure: Structure | None = None
    metadata: dict = field(default_factory=dict)


class OpticalBackend(Protocol):
    def prepare_optical(self, structure: Structure, options: OpticalOptions) -> OpticalSetup: ...

    def read_optical(self, root: Path, manifest: dict | None, outcar_name: str,
                     local_field_effects: bool | None) -> OpticalData: ...
