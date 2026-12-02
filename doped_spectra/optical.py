"""Optical properties (UV-Vis absorption, normal-incidence reflectivity,
EELS energy-loss function) from the frequency-dependent dielectric
function (VASP ``LOPTICS`` or GPAW RPA response), on the same setup/parse contract as
``ir.py``/``nmr.py``/``xas.py``/``xps.py``.

Target system: CdTe bulk + v_Cd -- sub-gap absorption from the defect's
in-gap states is the scientific payoff (part 4 below), directly relevant
to CdTe's role as a photovoltaic absorber. **Written and tested against
VASP 6.6.0** -- see part 0. GPAW supports neutral, nonmagnetic, 3D periodic
plane-wave PBE/LDA calculations at q=0; see ``docs/gpaw-optical.md``.
The derivations below are shared; the VASP-specific discussion describes
the default backend.

0. What's confirmed vs not (VASP wiki, checked 2026 against 6.6.0)
--------------------------------------------------------------------
Confirmed directly against the wiki (``LOPTICS``, ``CSHIFT`` pages, checked
while writing this, not assumed):

- ``LOPTICS=.TRUE.`` "calculates the frequency dependent dielectric matrix
  after the electronic ground state has been determined" -- one
  self-contained calculation (no separate response-property run needed,
  unlike e.g. LEPSILON's DFPT).
- **NBANDS**: "The method ... requires an appreciable number of empty
  conduction band states. Reasonable results are usually only obtained[,]
  if the parameter NBANDS is roughly doubled or tripled ... with respect
  to the VASP default" -- treated as physics, not a cosmetic default, see
  part 2 and ``inputs.optical_incar``.
- **NEDOS**: "Values around NEDOS=2000 are strongly recommended" --
  default here 3000.
- **CSHIFT**: default 0.1 eV, "perfectly acceptable for most
  calculations"; the Lorentzian broadening (via the complex shift eta) of
  the Kramers-Kronig transform relating Re(eps) to Im(eps).
- **Output**: the same OUTCAR ``"frequency dependent {IMAGINARY,REAL}
  DIELECTRIC FUNCTION (independent particle, no local field effects)"``
  block ``xas.py`` already parses for its ICORELEVEL=2 SCH spectra --
  confirmed by the wiki's own SCH tutorial writing that exact block, and
  now factored into ``dielectric.py`` (part 1) rather than parsed twice.
- ``ALGO=BSE``/``ALGO=TDHF``: confirmed to exist and what they do (see
  part 6) -- **not implemented**, and their output (``vasprun.xml``, not
  OUTCAR) is a different code path this module does not touch.

**Not confirmed / TODO(first real 6.6.0 output)**: whether real VASP 6.6.0
output matches the exact OUTCAR table formatting assumed by
``dielectric.py``'s synthetic-OUTCAR-checked parser (see
``tests/test_optical.py``); see the module TODO at the end of this
docstring.

1. Shared dielectric-function parsing -- not duplicated from xas.py
---------------------------------------------------------------------
``xas.py`` already parses this exact OUTCAR block for its SCH intensities.
Rather than a second implementation here, the actual OUTCAR parsing lives
in ``dielectric.py`` (``read_frequency_dependent_dielectric_function``),
imported by both ``xas.py`` and this module -- see
``tests/test_optical.py``'s non-duplication check, which monkeypatches
``dielectric.py``'s function and asserts both callers actually go through
it rather than each having their own ``Outcar.read_freq_dielectric()``
call.

2. Setup: NBANDS and k-mesh are physics, not cosmetic defaults
--------------------------------------------------------------------
``generate_optical_calculation`` treats both as first-class parameters
rather than silently reusing this package's usual (Gamma-only, occupied-
bands-only) defaults, which are wrong here:

- **NBANDS**: if not given explicitly, computed from the *neutral*
  valence electron count (``vasp_electrons.neutral_nelect``, reused rather than
  reimplemented -- needs ``potcar_path``) as
  ``ceil(3 * NELECT / 2)`` -- three times the occupied-band count
  (``NELECT / 2``, spin-unpolarised), at the top of the wiki's "doubled or
  tripled" range, since under-converging NBANDS silently truncates the
  high-energy part of the spectrum rather than failing loudly. If the
  caller *does* give ``nbands`` explicitly and ``potcar_path`` is also
  available, it's checked against the doubled-occupied floor and a
  warning fires if it looks too low -- not raised, since a deliberately
  narrow-range/cheap calculation is a legitimate (if unusual) choice, but
  never silent.
- **k-mesh**: ``kpoints`` is a *required* argument here, unlike every
  other ``generate_*_calculation`` in this package, which default to
  Gamma-only -- optical absorption converges far more slowly with k-point
  density than a total-energy calculation does, so silently reusing the
  Gamma-only default elsewhere in this package would be wrong, not just
  imprecise, for this technique specifically.

3. Parsing and derived spectra, with their formulas' source
-----------------------------------------------------------------
``parse_optical_calculation`` -> ``DielectricFunction`` (energies, the
full complex tensor, and its isotropic powder average eps1/eps2).
Three standard textbook quantities are derived from it (each returns a
``core.Spectrum``, ``kind="optical"``, positions in eV; see each
function's docstring for the exact formula and citation -- standard
solid-state optics, e.g. M. Fox, *Optical Properties of Solids*, and M.
Gajdos et al., Phys. Rev. B 73, 045112 (2006) (the paper VASP's own
LOPTICS dielectric-function machinery follows) for the alpha/R
conventions used here specifically):

- ``absorption_coefficient``: alpha(E), cm^-1.
- ``energy_loss_function``: EELS single-scattering loss function,
  Im(-1/eps).
- ``reflectivity``: normal-incidence R(E), dimensionless (0-1).

All three accept a ``component`` argument (``"isotropic"`` default, or
``"xx"``/``"yy"``/``"zz"`` for one Cartesian diagonal component) rather
than only ever collapsing to the powder average.

Unlike ``xas.py``/``xps.py``, comparing spectra from different supercells
here does **not** need the electrostatic-potential alignment those modules
require: a LOPTICS energy grid is built from *interband transition
energies* (E_final - E_initial, differences already internal to one
calculation), not single-particle absolute levels tied to an arbitrary
per-calculation electrostatic reference the way a core eigenvalue is --
there is no analogous "zero of energy" ambiguity to correct for between a
bulk and a defect supercell's optical spectrum. (The systematic PBE
band-gap underestimate, part 5, is a different, functional-level issue
that affects both spectra the same way and does not need a per-calculation
alignment either.)

4. Defect analysis: sub-gap absorption -- the scientific payoff
---------------------------------------------------------------------
``subgap_absorption(defect_spectrum, bulk_spectrum, gap_energy)`` isolates
the energy window below the bulk gap and quantifies how much *extra*
absorption the defect supercell shows there relative to bulk (which should
be ~featureless/zero below its own gap) -- ``plotting.
plot_subgap_absorption`` is the companion plot (bulk vs. defect, with that
window highlighted). This is what actually connects this module to
photovoltaic-absorber defect physics: a defect state inside the gap
produces parasitic sub-gap absorption (and is very often the same state
responsible for non-radiative Shockley-Read-Hall recombination) -- seeing
and quantifying it is the point of computing optical properties for a
*defect* supercell at all, as opposed to just checking the bulk spectrum
against a textbook absorption edge.

4b. Per-defect cross-sections: what does not depend on the supercell
---------------------------------------------------------------------
``subgap_absorption``'s excess belongs to the supercell. It is taken at
the supercell's own defect concentration: ~4.6e20 cm^-3 for one defect
in 64 CdTe atoms, orders of magnitude above any real sample. So it
changes whenever the cell does.

The quantity that does not change with the cell is the absorption cross
section per defect, ``absorption_cross_section(defect_diel, bulk_diel)``:
sigma(E), in cm^2. It is the slope of the absorption coefficient with
defect concentration N, in the dilute limit::

    sigma(E) = d alpha / d N at N -> 0
             = V (4 pi E / hc) Im[(eps_defect - eps_bulk) / (2 sqrt(eps_bulk))]

Here V is the supercell volume per defect. The only assumption is the
one every supercell calculation already makes: the dielectric function
is linear in the defect concentration, because the defects do not
interact.

In particular, sigma is *not* V (alpha_defect - alpha_bulk). That is the
slope of a chord from zero up to the supercell's own concentration, not
the slope at zero, and sqrt(eps) is not linear. The two agree when the
supercell is dilute enough to be in the linear regime. How far they
differ is recorded in ``metadata["supercell_nonlinearity"]``, and
warned about above 20%, as a sign the supercell is not converged.

Two more functions build on it:

- ``defect_absorption(cross_section, concentration)`` is the defect's
  contribution to alpha at a real concentration, N sigma(E), in cm^-1.
  It is the differential absorption spectrum (DAS) a measurement would
  see between a defective sample and a pristine one.
- ``differential_absorption(spectrum, reference)`` is the other DAS,
  PyTASER's: alpha(system) - alpha(reference) for any two calculations,
  two polymorphs say, with no concentration in it.

For a defect in charge state q, sigma is sigma_q. It needs one
ground-state LOPTICS calculation per charge state, with the same bulk
supercell for all of them. Those are the ingredients of the defect-TAS
superposition in docs/roadmap.md, sum_q Delta N_q sigma_q. No energy
alignment between the calculations is needed (part 3), and no WAVEDER.

The defect and bulk supercells must share their size, k-mesh and NBANDS
rule. Above a few eV the two NBANDS truncations differ slightly, so do
not read sigma far above the gap.

5. Limits -- read before trusting an energy axis or an absolute alpha
-----------------------------------------------------------------------
- **Independent-particle approximation.** ``LOPTICS`` computes the RPA,
  independent-particle dielectric function ("independent particle, no
  local field effects", literally VASP's own OUTCAR label) -- no
  excitonic electron-hole binding, no local-field effects. For a
  quantitative match to a measured absorption edge (as opposed to its
  qualitative shape/onset), this is a real limitation, not a numerical
  detail; see part 6 for what would fix it and at what cost.
- **The PBE gap is badly underestimated for CdTe** (as for most
  semiconductors) -- typically by ~1 eV or more relative to the
  experimental ~1.5 eV gap. Every energy this module reports inherits that
  error: absolute onset/peak positions are **not** directly comparable to
  experiment without correction. A common, cheap (if approximate)
  practice is a **rigid "scissor" shift** -- adding a constant to every
  conduction-band-derived transition energy to match a better (e.g.
  hybrid-functional or GW) reference gap -- easy to apply post hoc to any
  ``Spectrum`` here (``Spectrum.shifted``), but it is a uniform correction
  applied *after* the fact, not a first-principles fix: it does not
  correct band-structure curvature/effective-mass errors or
  transition-matrix-element errors, only the overall energy scale.
- **Selection rules**: only vertical (direct, q=0) transitions are
  included, as for any optical (photon-driven) process at these energies
  -- phonon-assisted indirect transitions are not part of this formalism.

6. What this module deliberately does NOT do: BSE
------------------------------------------------------
``ALGO=BSE`` (full Bethe-Salpeter equation) and ``ALGO=TDHF`` (Casida
equation/TDHF) are real, documented VASP 6.6.x capabilities (VASP wiki,
checked while writing this) that go beyond the independent-particle
approximation above: "the electron-hole interaction ... [is] explicitly
included in the dielectric function, [with] the screening of the
electron-hole interaction ... described in the random phase
approximation" for BSE, with TDHF using the same underlying Casida-
equation machinery but approximating the electron-hole ladder diagrams via
an exchange-correlation kernel instead. This is what would actually
recover bound excitons and give quantitatively reliable absolute peak
positions/intensities -- and it is genuinely expensive: it needs a prior
GW (quasiparticle-corrected) band structure as its starting point, an
explicit sum over conduction *and* valence bands (not just LOPTICS'
independent-particle sum), and writes its output to ``vasprun.xml`` (not
the OUTCAR block this module and ``xas.py`` share) via an entirely
different set of INCAR tags. None of that is implemented here -- this
module stays at the independent-particle/RPA level (part 5); BSE is future
work, not a missing feature of this module's current scope.

TODO(first real OUTCARs): pin the OUTCAR table-formatting assumptions in
``dielectric.py`` against a real VASP 6.6.0 LOPTICS OUTCAR (add it under
``tests/data/``, mirroring the vasprun.xml/OUTCAR TODOs in
``ir.py``/``raman.py``/``nmr.py``/``xas.py``/``xps.py``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints

from ._convergence import scf_gate
from ._files import poscar_sha256
from ._manifest import read_manifest
from .backends import get_optical_backend
from .backends._base import OpticalOptions
from .core import Spectrum
from .dielectric import isotropic_average
# Compatibility import; all actual VASP I/O is delegated to the backend.
from .backends.vasp import read_frequency_dependent_dielectric_function

__all__ = [
    "DielectricFunction",
    "generate_optical_calculation",
    "parse_optical_calculation",
    "absorption_coefficient",
    "energy_loss_function",
    "reflectivity",
    "subgap_absorption",
    "absorption_cross_section",
    "defect_absorption",
    "differential_absorption",
]

_MANIFEST_SCHEMA_VERSION = 1

# NBANDS multiplier/warn-floor constants ("roughly doubled or tripled",
# VASP wiki LOPTICS) live in vasp_electrons.py (NBANDS_MULTIPLIER/
# NBANDS_WARN_MULTIPLIER, generic across every technique whose spectrum
# comes from transitions into empty conduction-band states, not XAS-
# specific) and are applied here via vasp_electrons.resolve_nbands -- not
# duplicated, since ICORELEVEL=2 XAS needs exactly the same generous
# empty-conduction-band NBANDS this module's LOPTICS does (see
# vasp_electrons.py's NBANDS_MULTIPLIER comment for why).

# hc in eV*cm: h (CODATA-2018, eV*s) * c (exact, SI-2019, m/s) * 1e2 cm/m.
# h = 6.62607015e-34 J*s / 1.602176634e-19 J/eV = 4.135667696e-15 eV*s.
# hc = 4.135667696e-15 * 2.99792458e8 = 1.239841984e-6 eV*m = 1.239841984e-4 eV*cm.
_HC_EV_CM = 1.239841984e-4


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class DielectricFunction:
    """An engine-independent dielectric response: the complex
    dielectric tensor on an energy grid, plus its isotropic powder
    average -- the common starting point for every derived quantity below.
    """

    energies_eV: np.ndarray
    eps: np.ndarray  # complex, shape (nE, 3, 3); uncomputed off-diagonals may be NaN
    eps1_iso: np.ndarray  # isotropic real part, shape (nE,)
    eps2_iso: np.ndarray  # isotropic imaginary part, shape (nE,)
    structure: Structure | None = None
    metadata: dict = field(default_factory=dict)


def _eps1_eps2(diel: DielectricFunction, component: str) -> tuple[np.ndarray, np.ndarray]:
    if component == "isotropic":
        return diel.eps1_iso, diel.eps2_iso
    axes = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2)}
    if component not in axes:
        raise ValueError(
            f"Unknown component {component!r}; choose from "
            f"'isotropic', {sorted(axes)}"
        )
    i, j = axes[component]
    return diel.eps[:, i, j].real, diel.eps[:, i, j].imag


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def generate_optical_calculation(
    structure: Structure,
    output_dir: str | Path,
    kpoints: Kpoints | None = None,
    nbands: int | None = None,
    potcar_path: str | Path | None = None,
    nedos: int = 3000,
    cshift: float = 0.1,
    incar_settings: dict | None = None,
    *,
    backend: str = "vasp",
    gpaw_settings: dict | None = None,
    gpaw_response_settings: dict | None = None,
) -> dict:
    """Write VASP LOPTICS inputs or a GPAW RPA dielectric-response script, plus
    ``optical_manifest.yaml``.

    Parameters
    ----------
    structure
        The relaxed (bulk or defect) supercell.
    kpoints
        **Required for VASP, no Gamma-only default** -- see the module docstring's
        part 2 for why this technique specifically needs a real k-mesh.
    nbands
        Number of bands. If omitted, computed from ``potcar_path`` (then
        required) via ``vasp_electrons.resolve_nbands`` (shared with ``xas.
        generate_xas_calculation``, not duplicated here -- see part 2) as
        ``ceil(3 * NELECT / 2)``. If given explicitly and ``potcar_path``
        is also available, checked against the doubled-occupied floor and
        a warning fires (not raised) if it looks too low.
    potcar_path
        A normal POTCAR for ``structure`` -- used only to estimate the
        occupied-band count (``vasp_electrons.neutral_nelect``, via
        ``vasp_electrons.resolve_nbands``) for the ``nbands`` default/sanity-check above;
        also copied verbatim into ``output_dir`` if given (no
        absorber-splitting is needed here, unlike ``xas.py``/``xps.py``'s
        final-state route).
    nedos, cshift
        Forwarded to ``inputs.optical_incar`` -- see there for the wiki
        citations behind the defaults.
    incar_settings
        Forwarded to ``inputs.optical_incar``.

    backend
        "vasp" (default) or "gpaw". GPAW uses explicit ``kpts`` in
        ``gpaw_settings`` instead of a VASP Kpoints object.
    gpaw_settings
        JSON-compatible plane-wave calculator settings. Neutral, nonmagnetic,
        ordered 3D periodic hosts with PBE/LDA are supported.
    gpaw_response_settings
        RPA response settings (frequencies in eV, ecut, eta, etc.). This route
        computes q=0 Cartesian diagonal responses, with and without local-field
        effects. See docs/gpaw-optical.md for settings and convergence.

    Returns
    -------
    dict with keys ``output_dir``, ``manifest_path``, ``incar``, ``nbands``
    (the value actually used, whether given or computed) for VASP. Both
    backends return ``output_dir``, ``manifest_path`` and ``backend``.
    """
    engine = get_optical_backend(backend)
    prepared = engine.prepare_optical(structure, OpticalOptions(
        kpoints=kpoints, nbands=nbands, potcar_path=potcar_path, nedos=nedos,
        cshift=cshift, incar_settings=incar_settings, gpaw_settings=gpaw_settings,
        gpaw_response_settings=gpaw_response_settings,
    ))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared.write_inputs(output_dir)
    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.optical.generate_optical_calculation",
            "backend": backend, "poscar_sha256": poscar_sha256(structure),
            **prepared.provenance,
        },
    }
    manifest_path = output_dir / "optical_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return {"output_dir": output_dir, "manifest_path": manifest_path, "backend": backend,
            **prepared.result_metadata}


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def parse_optical_calculation(
    root: str | Path,
    structure: Structure | None = None,
    outcar_name: str = "OUTCAR",
    metadata: dict | None = None,
    *,
    local_field_effects: bool | None = None,
    allow_unconverged: bool = False,
) -> DielectricFunction:
    """Parse a completed ``generate_optical_calculation`` directory into a
    ``DielectricFunction``.

    Reloads ``optical_manifest.yaml`` if present, for a best-effort
    POSCAR-hash integrity check (as ``nmr.py``/``xas.py``/``xps.py``);
    falls back to parsing the OUTCAR directly if there's no manifest (a
    directory set up by hand rather than through ``generate_optical_
    calculation``). The actual OUTCAR parsing is ``dielectric.
    read_frequency_dependent_dielectric_function`` -- shared with
    ``xas.py``, not reimplemented here (see the module docstring's part 1).

    GPAW directories are selected by the manifest's backend field and read
    from ``dielectric.npz`` without requiring GPAW. ``local_field_effects=None``
    selects each backend's default (GPAW: with LFE; VASP: without LFE).
    ``False`` selects the exported GPAW response without LFE. ``True`` is
    rejected for the VASP independent-particle OUTCAR data. Uncomputed GPAW
    off-diagonal components are NaN; diagonal and isotropic analysis is shared.

    A VASP run whose SCF stopped at NELM short of EDIFF is refused;
    ``allow_unconverged=True`` reads it anyway, recorded in
    ``metadata["scf_convergence"]`` (``_convergence.py``). The ALGO = Exact,
    NELM = 1 stage of a two-stage run is not refused, and its ``*.stage1``
    ground state is checked.
    """
    root = Path(root)
    manifest_path = root / "optical_manifest.yaml"
    manifest = read_manifest(manifest_path, _MANIFEST_SCHEMA_VERSION, required=False)
    backend = manifest["provenance"].get("backend", "vasp") if manifest else "vasp"
    if local_field_effects is not None and type(local_field_effects) is not bool:
        raise ValueError("local_field_effects must be a boolean or None")
    with scf_gate(allow_unconverged) as gate:
        data = get_optical_backend(backend).read_optical(root, manifest, outcar_name, local_field_effects)
    if structure is None:
        structure = data.structure
    if structure is not None and manifest is not None:
        expected_hash = manifest["provenance"].get("poscar_sha256")
        if expected_hash is not None:
            actual_hash = poscar_sha256(structure)
            if actual_hash != expected_hash:
                warnings.warn(
                    f"POSCAR hash of the supplied structure "
                    f"({actual_hash[:12]}...) does not match the one "
                    f"recorded in {manifest_path} ({expected_hash[:12]}"
                    "...) -- make sure this is the same structure "
                    "generate_optical_calculation was given (best-effort "
                    "text-hash check, not a guarantee).",
                    stacklevel=2,
                )
    eps_iso = isotropic_average(data.eps)
    return DielectricFunction(
        energies_eV=data.energies_eV, eps=data.eps,
        eps1_iso=eps_iso.real, eps2_iso=eps_iso.imag, structure=structure,
        metadata={
            "technique": "optical", "backend": backend,
            "optical_manifest_path": str(manifest_path) if manifest is not None else None,
            **data.metadata, **gate.provenance(), **(metadata or {}),
        },
    )


# ---------------------------------------------------------------------------
# Derived spectra -- see the module docstring's part 3 for formula sources
# ---------------------------------------------------------------------------


def absorption_coefficient(
    diel: DielectricFunction, component: str = "isotropic", metadata: dict | None = None
) -> Spectrum:
    """UV-Vis absorption coefficient alpha(E), in cm^-1.

    alpha(E) = 4*pi*k(E)*E / hc, with the extinction coefficient
    k = sqrt[(sqrt(eps1^2 + eps2^2) - eps1) / 2] -- standard solid-state
    optics (e.g. M. Fox, *Optical Properties of Solids*; the eps1/eps2 ->
    n/k relations and this alpha convention specifically follow M. Gajdos
    et al., Phys. Rev. B 73, 045112 (2006), the paper describing VASP's
    own LOPTICS dielectric-function implementation). Equivalent, and used
    here as a self-consistency check while developing this function, to
    the more familiar alpha = 4*pi*k/lambda via E = hc/lambda.

    ``intensities`` are alpha in cm^-1 (not a unitless/normalised
    quantity like most other ``Spectrum``s in this package --
    ``metadata["intensity_units"] = "cm^-1"`` records this explicitly).
    """
    eps1, eps2 = _eps1_eps2(diel, component)
    eps_mag = np.sqrt(eps1**2 + eps2**2)
    k = np.sqrt(np.clip((eps_mag - eps1) / 2.0, 0.0, None))
    alpha = 4.0 * np.pi * k * diel.energies_eV / _HC_EV_CM
    md = {
        **diel.metadata,
        "technique": "optical",
        "quantity": "absorption_coefficient",
        "component": component,
        "intensity_units": "cm^-1",
        **(metadata or {}),
    }
    return Spectrum(
        positions=diel.energies_eV, intensities=alpha, kind="optical", units="eV",
        is_stick=False,  # dense LOPTICS dielectric-function-derived curve
        metadata=md,
    )


def loss_function(eps: np.ndarray) -> np.ndarray:
    """Im(-1/eps) = eps2 / (eps1^2 + eps2^2) of a complex eps array, and 0
    where |eps| = 0: the rule ``energy_loss_function`` and the sample
    route (``sample.TRANSFORMS["energy_loss"]``) share. No broadening of
    its own: the run's (VASP CSHIFT, GPAW eta) is the only one."""
    eps = np.asarray(eps, dtype=complex)
    denom = eps.real**2 + eps.imag**2
    return np.divide(eps.imag, denom, out=np.zeros_like(denom), where=denom > 0)


def energy_loss_function(
    diel: DielectricFunction, component: str = "isotropic", metadata: dict | None = None
) -> Spectrum:
    """EELS single-scattering energy-loss function L(E) = Im(-1/eps) =
    eps2 / (eps1^2 + eps2^2), dimensionless -- standard quantity (e.g. M.
    Dressel & G. Gruener, *Electrodynamics of Solids*); peaks mark plasmon
    energies.
    """
    eps1, eps2 = _eps1_eps2(diel, component)
    loss = loss_function(eps1 + 1j * eps2)
    md = {
        **diel.metadata,
        "technique": "optical",
        "quantity": "energy_loss_function",
        "component": component,
        "intensity_units": "dimensionless",
        **(metadata or {}),
    }
    return Spectrum(
        positions=diel.energies_eV, intensities=loss, kind="optical", units="eV",
        is_stick=False,  # dense LOPTICS dielectric-function-derived curve
        metadata=md,
    )


def reflectivity(
    diel: DielectricFunction, component: str = "isotropic", metadata: dict | None = None
) -> Spectrum:
    """Normal-incidence reflectivity R(E) = [(n-1)^2 + k^2] / [(n+1)^2 + k^2]
    (equivalently |(sqrt(eps) - 1) / (sqrt(eps) + 1)|^2), dimensionless
    (0-1) -- standard Fresnel normal-incidence formula (e.g. M. Fox,
    *Optical Properties of Solids*), with n/k from eps1/eps2 as in
    ``absorption_coefficient``.
    """
    eps1, eps2 = _eps1_eps2(diel, component)
    eps_mag = np.sqrt(eps1**2 + eps2**2)
    n = np.sqrt(np.clip((eps_mag + eps1) / 2.0, 0.0, None))
    k = np.sqrt(np.clip((eps_mag - eps1) / 2.0, 0.0, None))
    r = ((n - 1.0) ** 2 + k**2) / ((n + 1.0) ** 2 + k**2)
    md = {
        **diel.metadata,
        "technique": "optical",
        "quantity": "reflectivity",
        "component": component,
        "intensity_units": "dimensionless",
        **(metadata or {}),
    }
    return Spectrum(
        positions=diel.energies_eV, intensities=r, kind="optical", units="eV",
        is_stick=False,  # dense LOPTICS dielectric-function-derived curve
        metadata=md,
    )


# ---------------------------------------------------------------------------
# Defect analysis -- see the module docstring's part 4
# ---------------------------------------------------------------------------


def subgap_absorption(
    defect_spectrum: Spectrum,
    bulk_spectrum: Spectrum,
    gap_energy: float,
) -> dict:
    """Isolate and quantify below-bulk-gap absorption in
    ``defect_spectrum`` relative to ``bulk_spectrum`` -- the module's
    scientific deliverable, see the module docstring's part 4.

    The excess is the supercell's, at its own defect concentration, so it
    changes with the cell. ``absorption_cross_section`` gives the same
    physics per defect, independent of the cell (part 4b).

    Parameters
    ----------
    defect_spectrum, bulk_spectrum
        ``absorption_coefficient(...)``-style ``Spectrum``s (positions =
        energy in eV, intensities = alpha in cm^-1) for the defect and
        bulk supercells respectively -- no separate energy alignment is
        needed between them (see the module docstring's part 3 for why
        LOPTICS transition energies don't have the same per-calculation
        energy-zero ambiguity core levels do), but both should come from
        calculations with matching functional/ENCUT/k-mesh convergence
        settings for the comparison to mean anything.
    gap_energy
        The bulk gap (eV) to define "sub-gap" against -- typically the
        bulk supercell's own PBE gap (from a separate band-structure
        calculation, not derived from ``bulk_spectrum`` here), consistent
        with the module docstring's part 5 caveat that this is a PBE-gap
        value, not the experimental one, unless a scissor correction has
        already been applied to both spectra beforehand.

    Returns
    -------
    dict with keys ``energies_eV``, ``alpha_defect_cm-1``,
    ``alpha_bulk_cm-1`` (``bulk_spectrum`` interpolated onto
    ``defect_spectrum``'s sub-gap energy grid), ``excess_alpha_cm-1``
    (``alpha_defect - alpha_bulk``, **not** clipped, so a negative value
    -- defect absorbing *less* than bulk at that energy -- is visible
    rather than hidden), and ``integrated_excess_absorption_cm-1_eV`` (the
    trapezoidal integral of the excess over the sub-gap window, negative
    contributions clipped to zero first so a single defect state doesn't
    get partially cancelled by unrelated below-bulk noise elsewhere in the
    window -- a single scalar summary of "how much extra sub-gap
    absorption", not a substitute for looking at the full array/plot).
    """
    mask = defect_spectrum.positions < gap_energy
    if not np.any(mask):
        raise ValueError(
            f"No energies below gap_energy={gap_energy} in defect_spectrum "
            f"(range: {defect_spectrum.positions.min()}-"
            f"{defect_spectrum.positions.max()} eV)"
        )

    order = np.argsort(defect_spectrum.positions[mask])
    e_sub = defect_spectrum.positions[mask][order]
    alpha_defect_sub = defect_spectrum.intensities[mask][order]
    alpha_bulk_sub = np.interp(e_sub, bulk_spectrum.positions, bulk_spectrum.intensities)
    excess = alpha_defect_sub - alpha_bulk_sub

    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    integrated = float(trapezoid(np.clip(excess, 0.0, None), e_sub))

    return {
        "energies_eV": e_sub,
        "alpha_defect_cm-1": alpha_defect_sub,
        "alpha_bulk_cm-1": alpha_bulk_sub,
        "excess_alpha_cm-1": excess,
        "integrated_excess_absorption_cm-1_eV": integrated,
        "gap_energy_eV": float(gap_energy),
    }


# ---------------------------------------------------------------------------
# Per-defect cross-sections and differential absorption -- see part 4b
# ---------------------------------------------------------------------------

# Above this, the chord and the dilute-limit slope differ enough that the
# cross-section depends on the supercell it came from (part 4b).
_NONLINEARITY_WARNING = 0.2


def _signed_alpha(eps: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """alpha = 4 pi k E / hc (cm^-1) with k = Im sqrt(eps).

    ``absorption_coefficient``'s formula, but signed. That function clips k
    at zero, which is right for a ground state and wrong for a
    population-inverted one, where eps2 < 0 means gain. The two are
    identical wherever eps2 >= 0. ``tas.py`` uses this one, so the package
    has a single alpha.
    """
    return 4.0 * np.pi * np.sqrt(eps).imag * energies / _HC_EV_CM


def _complex_eps(diel: DielectricFunction, component: str, energies: np.ndarray | None = None) -> np.ndarray:
    """``component`` of ``diel`` as eps1 + i eps2, on its own grid or on
    ``energies``.

    A cubic spline, not linear interpolation. The cross-section is a small
    difference between two large dielectric functions, and VASP gives each
    calculation its own energy grid, set from its largest transition
    energy. Near a sharp host peak, linear interpolation onto a grid a few
    hundredths of an eV off makes an error as large as the defect's whole
    signal: 55% of the cross-section's peak, measured on a host peak 0.3
    eV wide with a bulk grid of 0.02 eV (tests/test_optical_das.py). A
    spline's error falls as (step / width)^4 rather than (step / width)^2,
    and in the same case is 0.3%.
    """
    eps1, eps2 = _eps1_eps2(diel, component)
    eps = eps1 + 1j * eps2
    if energies is None or (energies.shape == diel.energies_eV.shape and np.array_equal(energies, diel.energies_eV)):
        return eps
    from scipy.interpolate import CubicSpline

    return CubicSpline(diel.energies_eV, eps)(energies)


def _warn_if_not_the_same_supercell(defect: DielectricFunction, bulk: DielectricFunction) -> None:
    """Best effort: a cross-section needs the bulk supercell the defect was
    made from (same size, so band folding cancels). Nothing to compare
    when either structure is unknown."""
    if defect.structure is None or bulk.structure is None:
        return
    v_defect, v_bulk = defect.structure.volume, bulk.structure.volume
    if abs(v_defect / v_bulk - 1.0) > 0.05:
        warnings.warn(
            f"absorption_cross_section: the defect supercell ({v_defect:.1f} A^3) and "
            f"the bulk one ({v_bulk:.1f} A^3) differ in volume by more than 5%, so they "
            "are not the same supercell. The cross-section needs the bulk supercell the "
            "defect was made from, at the same k-mesh and NBANDS rule, so that band "
            "folding cancels in the difference.",
            stacklevel=3,
        )
    n_defect, n_bulk = len(defect.structure), len(bulk.structure)
    if abs(n_defect - n_bulk) > 2:
        warnings.warn(
            f"absorption_cross_section: the defect supercell has {n_defect} atoms and the "
            f"bulk one {n_bulk}. A point defect changes the count by one or two, so this "
            "looks like two different cells.",
            stacklevel=3,
        )


def absorption_cross_section(
    defect: DielectricFunction,
    bulk: DielectricFunction,
    *,
    defects_per_cell: int = 1,
    component: str = "isotropic",
    volume_A3: float | None = None,
    metadata: dict | None = None,
) -> Spectrum:
    """Absorption cross-section per defect, sigma(E) in cm^2, in the dilute
    limit: d alpha / d N as the defect concentration N goes to 0 (module
    docstring, part 4b).

    Parameters
    ----------
    defect, bulk
        ``parse_optical_calculation`` results for the defect supercell (one
        charge state) and the bulk supercell it was made from. They should
        use the same k-mesh and NBANDS rule. Energies are taken from
        ``defect``'s grid, over the range both cover, with ``bulk``
        interpolated onto it.
    defects_per_cell
        Defects in the supercell (default 1). The volume per defect is the
        cell volume divided by this.
    component
        ``"isotropic"`` (default), or ``"xx"``/``"yy"``/``"zz"``, as for
        ``absorption_coefficient``.
    volume_A3
        The supercell volume. Default: ``defect.structure``'s, which
        ``parse_optical_calculation`` reads from the calculation's POSCAR.

    Returns
    -------
    ``Spectrum(kind="optical")`` of sigma in cm^2, signed. Positive means
    the defect adds absorption; negative means it removes the host's, as a
    vacancy does above the gap. ``metadata`` records the supercell volume
    and its own defect concentration, and ``supercell_nonlinearity``: how
    far the chord V (alpha_defect - alpha_bulk) is from sigma, as a
    fraction of sigma's largest magnitude. A warning fires above 20%.
    """
    if int(defects_per_cell) != defects_per_cell or defects_per_cell < 1:
        raise ValueError(f"defects_per_cell must be a positive integer, got {defects_per_cell}")
    if volume_A3 is None:
        if defect.structure is None:
            raise ValueError(
                "absorption_cross_section needs the defect supercell's volume: parse the "
                "calculation with its POSCAR present (parse_optical_calculation reads it), "
                "or pass volume_A3"
            )
        volume_A3 = float(defect.structure.volume)
    if volume_A3 <= 0:
        raise ValueError(f"volume_A3 must be positive, got {volume_A3}")
    _warn_if_not_the_same_supercell(defect, bulk)

    lo = max(defect.energies_eV.min(), bulk.energies_eV.min())
    hi = min(defect.energies_eV.max(), bulk.energies_eV.max())
    keep = (defect.energies_eV >= lo) & (defect.energies_eV <= hi)
    if keep.sum() < 2:
        raise ValueError(
            f"The defect ({defect.energies_eV.min():g}-{defect.energies_eV.max():g} eV) and "
            f"bulk ({bulk.energies_eV.min():g}-{bulk.energies_eV.max():g} eV) energy grids "
            "barely overlap"
        )
    energies = defect.energies_eV[keep]
    eps_defect = _complex_eps(defect, component)[keep]
    eps_bulk = _complex_eps(bulk, component, energies)

    volume_per_defect_cm3 = volume_A3 * 1e-24 / defects_per_cell
    sigma = volume_per_defect_cm3 * (4.0 * np.pi * energies / _HC_EV_CM) * (
        (eps_defect - eps_bulk) / (2.0 * np.sqrt(eps_bulk))
    ).imag
    chord = volume_per_defect_cm3 * (_signed_alpha(eps_defect, energies) - _signed_alpha(eps_bulk, energies))
    scale = float(np.max(np.abs(sigma))) or 1.0
    worst = int(np.argmax(np.abs(chord - sigma)))
    nonlinearity = float(np.abs(chord - sigma)[worst] / scale)
    if nonlinearity > _NONLINEARITY_WARNING:
        warnings.warn(
            f"absorption_cross_section: at {energies[worst]:.2f} eV the supercell's own "
            f"difference V (alpha_defect - alpha_bulk) is {nonlinearity:.0%} of the "
            "cross-section's peak away from its dilute-limit slope. The supercell is not "
            "in the linear regime there, so the cross-section still depends on the cell "
            "size: converge it against a larger supercell (module docstring, part 4b).",
            stacklevel=2,
        )

    md = {
        **defect.metadata,
        "technique": "optical",
        "quantity": "absorption_cross_section",
        "component": component,
        "intensity_units": "cm^2",
        "sign_convention": "positive: the defect adds absorption; negative: it removes the host's",
        "defects_per_cell": int(defects_per_cell),
        "supercell_volume_A3": float(volume_A3),
        "supercell_defect_concentration_cm-3": 1.0 / volume_per_defect_cm3,
        "supercell_nonlinearity": nonlinearity,
        "supercell_nonlinearity_at_eV": float(energies[worst]),
        "bulk_optical_manifest_path": bulk.metadata.get("optical_manifest_path"),
        **(metadata or {}),
    }
    return Spectrum(positions=energies, intensities=sigma, kind="optical", units="eV",
                    is_stick=False, metadata=md)


def defect_absorption(cross_section: Spectrum, concentration: float, *, metadata: dict | None = None) -> Spectrum:
    """The defect's contribution to the absorption coefficient at a real
    ``concentration`` (cm^-3): N sigma(E), in cm^-1. This is the
    differential absorption spectrum of a defective sample against a
    pristine one (module docstring, part 4b).

    Linear in N: that is the dilute limit ``cross_section`` describes. It
    warns above the supercell's own defect concentration, which is an
    extrapolation past anything the calculation contains. There the
    defects would be closer together than in the supercell, which cannot
    represent their interaction.
    """
    md = cross_section.metadata or {}
    if md.get("quantity") != "absorption_cross_section":
        raise ValueError(
            "defect_absorption needs absorption_cross_section's Spectrum, got quantity="
            f"{md.get('quantity')!r}"
        )
    if concentration <= 0:
        raise ValueError(f"concentration must be positive (cm^-3), got {concentration}")
    supercell = md.get("supercell_defect_concentration_cm-3")
    if supercell and concentration > supercell:
        warnings.warn(
            f"defect_absorption: {concentration:.3g} cm^-3 is above the supercell's own "
            f"defect concentration ({supercell:.3g} cm^-3). The cross-section is the "
            "dilute limit, so this extrapolates past what the calculation contains.",
            stacklevel=2,
        )
    return Spectrum(
        positions=cross_section.positions.copy(),
        intensities=concentration * cross_section.intensities,
        kind="optical", units="eV", is_stick=False,
        metadata={**md, "quantity": "defect_absorption", "intensity_units": "cm^-1",
                  "defect_concentration_cm-3": float(concentration), **(metadata or {})},
    )


def differential_absorption(spectrum: Spectrum, reference: Spectrum, *, metadata: dict | None = None) -> Spectrum:
    """PyTASER's DAS: alpha(spectrum) - alpha(reference), in cm^-1, on
    ``spectrum``'s grid over the range both cover. It works for any two
    calculations, two polymorphs say.

    Both must be ``absorption_coefficient`` spectra. For a defect against
    its bulk supercell, prefer ``absorption_cross_section``: this
    difference is taken at the supercell's own defect concentration, so it
    changes with the cell (module docstring, part 4b).
    """
    for name, s in (("spectrum", spectrum), ("reference", reference)):
        quantity = (s.metadata or {}).get("quantity")
        if quantity != "absorption_coefficient":
            raise ValueError(
                f"differential_absorption needs two absorption_coefficient spectra; {name} "
                f"has quantity={quantity!r}"
            )
    lo = max(spectrum.positions.min(), reference.positions.min())
    hi = min(spectrum.positions.max(), reference.positions.max())
    keep = (spectrum.positions >= lo) & (spectrum.positions <= hi)
    energies = spectrum.positions[keep]
    difference = spectrum.intensities[keep] - np.interp(energies, reference.positions, reference.intensities)
    md = {
        **spectrum.metadata,
        "quantity": "differential_absorption",
        "intensity_units": "cm^-1",
        "sign_convention": "alpha(spectrum) - alpha(reference)",
        "reference_optical_manifest_path": (reference.metadata or {}).get("optical_manifest_path"),
        **(metadata or {}),
    }
    return Spectrum(positions=energies, intensities=difference, kind="optical", units="eV",
                    is_stick=False, metadata=md)
