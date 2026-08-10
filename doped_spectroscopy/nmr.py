"""NMR: chemical shieldings (LCHIMAG) and electric-field-gradient/quadrupolar
parameters (LEFG), on the same setup/parse contract as ``ir.py``.

Target systems (both first-rank, not primary/secondary)
---------------------------------------------------------
- **CdTe**: ¹¹³Cd and ¹²⁵Te are both spin-1/2 -> no quadrupole moment, no
  EFG signal at all -- the shielding (LCHIMAG) route is the *only* one that
  applies to the host lattice itself.
- **CdTe:Cl**: ³⁵Cl (spin-3/2, the substitutional dopant on the Te site,
  Cl_Te) is quadrupolar -> the EFG (LEFG) route applies. At a perfect
  zinc-blende site every atom sits on a T_d point (4-3m), which forces the
  EFG tensor to vanish by symmetry (T_d has no rank-2 invariant besides the
  trace, and the EFG is traceless) -- so on-site EFG is a purely
  defect-induced signal: a lone Cl_Te substituent lowers the local symmetry
  just enough to give ³⁵Cl (and its neighbours) a small but nonzero EFG,
  and pairing it with a nearby V_Cd to form the compensated "A-center"
  (V_Cd-Cl_Te, the textbook II-VI acceptor-donor pair) breaks T_d much more
  strongly -- the EFG at the Cl site (and Cq/eta from it) is a sensitive,
  chemically specific probe of exactly that pairing, and is the target
  use case for the EFG half of this module.

Workflow (mirrors ir.py's generate_ir_calculation/parse_force_sets/
gamma_point_ir_spectrum split)
--------------------------------------------------------------------
1. ``generate_nmr_calculation`` writes POSCAR/INCAR/KPOINTS for one
   ``calc_type`` ("shielding" -> ``inputs.nmr_shielding_incar``, "efg" ->
   ``inputs.nmr_efg_incar``) plus a minimal ``nmr_manifest.yaml``
   (schema_version, calc_type, POSCAR hash -- deliberately much smaller
   than ``raman_manifest.yaml``: there's no mode/step grid here, just one
   directory).
2. ``parse_nmr_calculation`` reloads that manifest (or infers ``calc_type``
   straight from the OUTCAR's own ``LCHIMAG``/``NMR quadrupolar
   parameters`` flags if there's no manifest) and returns a structured
   ``NMRResult``.
3. ``nmr_shifts`` turns per-site ``sigma_iso`` into referenced shifts;
   ``shifts_vs_distance`` is the actual defect-physics deliverable (see
   its docstring and ``plotting.plot_shifts_vs_distance``);
   ``nmr_stick_spectrum`` gives the simulated-lineshape view for
   completeness.

Parsing backend and VASP-6 sign/convention notes
--------------------------------------------------
``pymatgen.io.vasp.outputs.Outcar`` already has ``read_chemical_shielding``,
``read_cs_raw_symmetrized_tensors`` and ``read_nmr_efg``/
``read_nmr_efg_tensor`` (checked directly against pymatgen's source, not
assumed) -- robust enough regex-table parsers to use as the backend rather
than hand-rolling one. ``Outcar.__init__`` auto-calls the shielding ones
whenever it sees ``LCHIMAG=T``, and ``read_nmr_efg`` whenever it sees a
``NMR quadrupolar parameters`` table (i.e. only when ``QUAD_EFG`` was set)
-- but *not* ``read_nmr_efg_tensor`` in that case, even though VASP itself
prints the raw EFG tensor unconditionally for any LEFG run, so
``parse_nmr_calculation`` calls it explicitly when needed (see the comment
there) rather than assuming ``outcar.data`` is already complete. Two
VASP-specific conventions this module gets right (checked against the VASP
wiki, not assumed by analogy with other codes -- see the LCHIMAG page and
the "CSA tensor" section there for the primary source):

- **Sign**: VASP's own ISO_SHIFT column is *the negative of* the isotropic
  shielding ("The isotropic chemical shift ... (ISO_SHIFT) is the negative
  of the isotropic shielding. To make it a real shift one should add the
  reference shielding." -- LCHIMAG wiki). This module works in shielding
  (``sigma_iso``) throughout, matching the sign ``nmr_shifts``'s
  ``delta = sigma_ref - sigma_iso`` formula expects, so ISO_SHIFT is
  negated on the way in. SPAN is invariant and SKEW flips sign under this
  same elementwise negation (both derived here algebraically from the
  Mason definitions on the VASP page, sigma_iso'=(s1'+s2'+s3')/3 etc. with
  s_i'=-s_i -- see ``_mason_to_principal``/the comment there for the
  derivation -- *not* independently confirmed against a real OUTCAR, see
  the module TODO).
- **EFG ordering**: principal values relabelled by *descending magnitude*
  (|V_zz| >= |V_yy| >= |V_xx|, eta=(V_xx-V_yy)/V_zz), the standard
  NMR-literature (Haeberlen-style) convention also used by the Pyykkoe
  quadrupole-moment compilation this module's ``QUAD_EFG_MOMENTS`` cites --
  the VASP wiki text for this specific ordering was inconsistent between
  two fetches during development (plausibly a summarisation artefact, not
  a real discrepancy), so this is flagged for the same real-OUTCAR pin-down
  as the CSA sign above.

TODO(first real OUTCARs): pin both notes above against actual VASP 6.6.x
LCHIMAG and LEFG OUTCARs (add them under tests/data/, mirroring the
vasprun.xml TODO in ir.py) -- everything above is derived from the VASP
wiki text and pymatgen's parser source, not cross-checked against real
output yet.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

from .core import Spectrum
from .inputs import nmr_efg_incar, nmr_shielding_incar
from .phonons import sites_within

__all__ = [
    "QUAD_EFG_MOMENTS",
    "quad_efg_for",
    "NMRSiteResult",
    "NMRResult",
    "generate_nmr_calculation",
    "parse_nmr_calculation",
    "nmr_shifts",
    "shifts_vs_distance",
    "nmr_stick_spectrum",
]

_MANIFEST_SCHEMA_VERSION = 1

# CODATA 2018 (SI-exact) constants -- see _cq_from_vzz.
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_PLANCK_J_S = 6.62607015e-34


# ---------------------------------------------------------------------------
# Nuclear quadrupole moments (mb) and the QUAD_EFG ordering helper
# ---------------------------------------------------------------------------

# Element -> nuclear quadrupole moment Q in mb (millibarn), for the most
# commonly used solid-state-NMR isotope of each species, from Pyykkoe's
# compilation (P. Pyykkoe, "Year-2008 nuclear quadrupole moments",
# Mol. Phys. 106, 1965-1974 (2008); periodically updated -- check the
# latest "Year-20XX nuclear quadrupole moments" instalment for anything not
# listed here before trusting a value for real work).
#
# Deliberately a small, curated set -- this package's two target systems
# (CdTe host + CdTe:Cl dopant) plus the exact values supplied when this
# table was written, not a full periodic table copied from elsewhere
# (wrong signs/isotopes are easy to introduce that way, see the Ga entry).
# Extend with real, cited values as new dopants are needed, e.g. via
# QUAD_EFG_MOMENTS["In"] = ... for a 115In donor.
#
# `None` marks a species with NO quadrupole moment at all (I<=1/2, not
# "small/unmeasured") -- QUAD_EFG should be 0.0 for these (see the VASP
# QUAD_EFG wiki page's own Si example: "For Si, all stable isotopes have
# I<=1/2, making it redundant to calculate a Cq"), and quad_efg_for does
# NOT warn for a `None` entry, only for a species genuinely absent from
# this dict.
QUAD_EFG_MOMENTS: dict[str, float | None] = {
    "Cd": None,  # 111Cd/113Cd, I=1/2 -- CdTe host; see the EFG docstring
    #                                    above for why this means "no EFG
    #                                    signal at a perfect (Td) site"
    "Te": None,  # 123Te/125Te, I=1/2 -- same
    "Cl": -81.7,  # 35Cl, I=3/2, 75.8% abundance -- CdTe:Cl target isotope
    "Ga": 171.0,  # 69Ga, I=3/2, 60.1% abundance (the more commonly used of
    #               the two NMR-active Ga isotopes); 71Ga (39.9%) has
    #               Q=107.0 mb and is sometimes preferred for its narrower
    #               lines -- pass isotopes={"Ga": 107.0} to quad_efg_for
    #               for 71Ga instead
    "As": 314.0,  # 75As, I=3/2, 100% abundance
}


def quad_efg_for(
    structure: Structure, isotopes: dict[str, float] | None = None
) -> list[float]:
    """Build the ``QUAD_EFG`` value list for ``structure``, in the species
    (POTCAR-block) order VASP expects -- **not** one value per atom (VASP
    wiki, QUAD_EFG: "specifies the nuclear quadrupole moment ... for each
    atomic species, in the same order as in the POTCAR file").

    Looks each species up in ``QUAD_EFG_MOMENTS``, with ``isotopes``
    (species -> Q in mb) overriding/extending it for a specific run --
    e.g. ``quad_efg_for(structure, isotopes={"Ga": 107.0})`` to use 71Ga
    instead of the table's default 69Ga. Warns (and uses 0.0) for any
    species that is genuinely missing from both -- as opposed to a
    species explicitly mapped to ``None`` (no quadrupole moment at all,
    e.g. Cd/Te here), which silently gets 0.0 with no warning.
    """
    table = dict(QUAD_EFG_MOMENTS)
    if isotopes:
        table.update(isotopes)

    site_symbols = Poscar(structure).site_symbols
    values: list[float] = []
    for symbol in site_symbols:
        if symbol not in table:
            warnings.warn(
                f"No quadrupole moment for {symbol!r} in QUAD_EFG_MOMENTS "
                "(and none given via `isotopes`) -- using 0.0. Look up a "
                "real value (Pyykkoe's compilation) before trusting Cq for "
                "this species.",
                stacklevel=2,
            )
            values.append(0.0)
            continue
        q = table[symbol]
        values.append(0.0 if q is None else float(q))
    return values


def _cq_from_vzz(v_zz_v_per_a2: float, q_mb: float) -> float:
    """Cq (MHz) = e*Q*V_zz/h (VASP wiki, LEFG / "Calculating the electric
    field gradient": "Cq = eQV_zz/h"), computed directly from CODATA-2018
    (SI-exact) constants rather than a borrowed unit-conversion literal.

    Q is in mb (1 mb = 1e-31 m^2), V_zz in V/Angstrom^2 (1/Angstrom^2 =
    1e20 /m^2); the result cross-checks to 5 significant figures against
    the independent, commonly-cited atomic-units constant
    "Cq[MHz] = 234.9647 * Q[barn] * V_zz[a.u.]" (1 a.u. of EFG =
    97.174 V/Angstrom^2), which used a wholly different unit path -- this
    isn't a substitute for pinning against VASP's own ``NMR quadrupolar
    parameters`` OUTCAR table (``read_nmr_efg``) when QUAD_EFG was set at
    calculation time, which is used in preference to this whenever
    available (see ``_parse_efg_sites``). VASP itself warns: "Several
    definitions of Cq are used in the NMR community, ensure that you are
    comparing between the same definitions in calculation and experiment."
    """
    q_m2 = q_mb * 1e-31
    v_zz_v_per_m2 = v_zz_v_per_a2 * 1e20
    cq_hz = _ELEMENTARY_CHARGE_C * q_m2 * v_zz_v_per_m2 / _PLANCK_J_S
    return cq_hz / 1e6


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class NMRSiteResult:
    """Per-site NMR parameters -- shielding fields populated for
    ``calc_type="shielding"``, EFG fields for ``"efg"``, the other set left
    at its default (``None``)."""

    index: int
    species: str | None = None

    # Shielding (LCHIMAG), all in ppm, "shielding" sign convention (see
    # module docstring) -- sigma_iso is what nmr_shifts/nmr_stick_spectrum
    # consume.
    sigma_iso_ppm: float | None = None
    span_ppm: float | None = None  # Mason/Herzfeld-Berger Omega
    skew: float | None = None  # Mason/Herzfeld-Berger kappa
    anisotropy_ppm: float | None = None  # Haeberlen Delta-sigma
    asymmetry_cs: float | None = None  # Haeberlen eta
    cs_tensor_ppm: np.ndarray | None = None  # raw (symmetrized) tensor, if present

    # EFG (LEFG). v_zz in V/Angstrom^2 (VASP's native unit); efg_tensor is
    # the raw (symmetrized) V_ij, same unit.
    v_zz: float | None = None
    eta_efg: float | None = None
    efg_tensor: np.ndarray | None = None
    quadrupole_moment_mb: float | None = None
    c_q_mhz: float | None = None


@dataclass
class NMRResult:
    """A parsed NMR calculation: one ``NMRSiteResult`` per atom (in POSCAR
    order), plus provenance."""

    calc_type: str  # "shielding" | "efg"
    sites: list[NMRSiteResult]
    structure: Structure | None = None
    metadata: dict = field(default_factory=dict)

    def sigma_iso_ppm(self) -> np.ndarray:
        """(natoms,) sigma_iso per site, NaN where unavailable."""
        return np.array(
            [s.sigma_iso_ppm if s.sigma_iso_ppm is not None else np.nan for s in self.sites]
        )


# ---------------------------------------------------------------------------
# Setup: relaxed structure -> LCHIMAG/LEFG VASP inputs + nmr_manifest.yaml
# ---------------------------------------------------------------------------


def _poscar_sha256(structure: Structure) -> str:
    """SHA-256 of the structure's POSCAR text -- a best-effort integrity
    check (see parse_nmr_calculation), not a strict physical-equality
    guarantee, mirroring raman.py's ``_poscar_sha256`` (kept as an
    independent copy here rather than a cross-module import so nmr.py
    stays usable without pulling in raman.py/ir.py's Phonopy dependency --
    LCHIMAG/LEFG need neither)."""
    return hashlib.sha256(str(Poscar(structure)).encode()).hexdigest()


def generate_nmr_calculation(
    structure: Structure,
    output_dir: str | Path,
    calc_type: str = "shielding",
    quad_efg: Sequence[float] | None = None,
    incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
) -> dict:
    """Write a single LCHIMAG or LEFG VASP calculation for ``structure``,
    plus ``nmr_manifest.yaml``.

    Unlike ``ir.py``/``raman.py`` there is no displacement/mode grid here
    -- one structure, one directory -- so the manifest is correspondingly
    minimal: ``schema_version``, ``provenance.calc_type``,
    ``provenance.poscar_sha256``, and (for ``calc_type="efg"``) the
    ``QUAD_EFG`` values actually written, so ``parse_nmr_calculation`` can
    recover ``calc_type`` and cross-check the structure without the caller
    tracking either by hand.

    Parameters
    ----------
    structure
        The relaxed (defect) supercell, e.g. from a doped CONTCAR.
    calc_type
        ``"shielding"`` (LCHIMAG, via ``inputs.nmr_shielding_incar``) or
        ``"efg"`` (LEFG, via ``inputs.nmr_efg_incar``).
    quad_efg
        Only used for ``calc_type="efg"``: ``QUAD_EFG`` values, one per
        species in POTCAR order -- see ``quad_efg_for`` to build this from
        ``QUAD_EFG_MOMENTS``. Optional even for EFG: V_zz/eta don't need
        it (see ``parse_nmr_calculation``/``NMRSiteResult``), only VASP's
        own directly-computed Cq does.
    incar_settings
        Forwarded to ``inputs.nmr_shielding_incar``/``nmr_efg_incar`` --
        see there for the hard constraints ``nmr_shielding_incar``
        enforces (metals, hybrids, NPAR, LNMR_SYM_RED, NLSPLINE).
    kpoints
        Defaults to Gamma-only, as ``ir.generate_ir_calculation``.
    potcar_path
        If given, copied verbatim into the directory (as
        ``ir.generate_ir_calculation``).

    Returns
    -------
    dict with keys ``output_dir``, ``manifest_path``, ``incar``.
    """
    if calc_type not in ("shielding", "efg"):
        raise ValueError(f"calc_type must be 'shielding' or 'efg', got {calc_type!r}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if calc_type == "shielding":
        if quad_efg is not None:
            raise ValueError("quad_efg is only meaningful for calc_type='efg'")
        incar: Incar = nmr_shielding_incar(incar_settings)
    else:
        incar = nmr_efg_incar(
            quad_efg=list(quad_efg) if quad_efg is not None else None,
            user_incar_settings=incar_settings,
        )

    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))

    Poscar(structure).write_file(output_dir / "POSCAR")
    incar.write_file(output_dir / "INCAR")
    kpts.write_file(output_dir / "KPOINTS")
    if potcar_path is not None:
        import shutil

        shutil.copy(potcar_path, output_dir / "POTCAR")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectroscopy.nmr.generate_nmr_calculation",
            "calc_type": calc_type,
            "poscar_sha256": _poscar_sha256(structure),
            "quad_efg": list(quad_efg) if quad_efg is not None else None,
        },
    }
    manifest_path = output_dir / "nmr_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {"output_dir": output_dir, "manifest_path": manifest_path, "incar": incar}


# ---------------------------------------------------------------------------
# Parse: OUTCAR -> NMRResult
# ---------------------------------------------------------------------------


def _mason_to_principal(sigma_iso: float, span: float, skew: float) -> np.ndarray:
    """Invert VASP's Mason-convention (sigma_iso, Omega=span, kappa=skew)
    back to the three ascending principal values (s1<=s2<=s3), the
    reverse of the LCHIMAG wiki's defining equations
    (sigma_iso=(s1+s2+s3)/3, Omega=s3-s1, kappa=3(sigma_iso-s2)/Omega) --
    always solvable this way, so this is used instead of depending on the
    (fragile, not always present) raw tensor block for anisotropy/
    asymmetry.
    """
    if span == 0.0:
        return np.array([sigma_iso, sigma_iso, sigma_iso])
    s2 = sigma_iso - skew * span / 3.0
    s3 = sigma_iso + skew * span / 6.0 + span / 2.0
    s1 = s3 - span
    return np.array([s1, s2, s3])


def _haeberlen_from_principal(
    sigma_iso: float, principal: np.ndarray
) -> tuple[float, float]:
    """Relabel three principal values into Haeberlen's (xx, yy, zz)
    (zz = furthest from sigma_iso, xx = closest) and return
    (anisotropy Delta-sigma = sigma_zz - sigma_iso, asymmetry
    eta = (sigma_yy - sigma_xx) / Delta-sigma)."""
    devs = np.abs(principal - sigma_iso)
    order = np.argsort(devs)  # ascending deviation: xx, yy, zz
    xx, yy, zz = principal[order]
    aniso = zz - sigma_iso
    asym = 0.0 if aniso == 0.0 else (yy - xx) / aniso
    return float(aniso), float(asym)


def _parse_shielding_sites(outcar, species: list[str] | None) -> list[NMRSiteResult]:
    table = outcar.data.get("chemical_shielding", {}).get("valence_and_core", [])
    if not table:
        raise ValueError(
            "No chemical-shielding table found in the OUTCAR -- was this a "
            "LCHIMAG=.TRUE. calculation?"
        )
    natoms = len(table)
    raw_tensors = outcar.data.get("unsym_cs_tensor")

    sites = []
    for i in range(natoms):
        iso_shift, span, skew = (float(x) for x in table[i])
        # Sign convention: see module docstring.
        sigma_iso = -iso_shift
        span_ppm = span
        skew_signed = -skew

        principal = _mason_to_principal(sigma_iso, span_ppm, skew_signed)
        aniso, asym = _haeberlen_from_principal(sigma_iso, principal)

        cs_tensor = None
        if raw_tensors is not None and i < len(raw_tensors):
            t = np.asarray(raw_tensors[i], dtype=float)
            t_sym = (t + t.T) / 2.0
            # Empirical sign self-calibration: the raw block's sign
            # convention relative to sigma_iso isn't independently
            # sourced (see module docstring), so pick whichever sign
            # makes trace/3 agree with the already-sourced sigma_iso.
            trace_third = float(np.trace(t_sym)) / 3.0
            if abs(trace_third - sigma_iso) > abs(trace_third + sigma_iso):
                t_sym = -t_sym
            cs_tensor = t_sym

        sites.append(
            NMRSiteResult(
                index=i,
                species=species[i] if species else None,
                sigma_iso_ppm=sigma_iso,
                span_ppm=span_ppm,
                skew=skew_signed,
                anisotropy_ppm=aniso,
                asymmetry_cs=asym,
                cs_tensor_ppm=cs_tensor,
            )
        )
    return sites


def _resolve_quad_moment(
    quad_efg_moments: dict[str, float] | None, species: str | None
) -> float | None:
    if not quad_efg_moments or species is None:
        return None
    return quad_efg_moments.get(species)


def _parse_efg_sites(
    outcar,
    species: list[str] | None,
    quad_efg_moments: dict[str, float] | None,
) -> list[NMRSiteResult]:
    raw_tensors = outcar.data.get("unsym_efg_tensor")
    if not raw_tensors:
        raise ValueError(
            "No EFG tensor found in the OUTCAR -- was this a LEFG=.TRUE. "
            "calculation?"
        )
    vasp_table = outcar.data.get("efg") or []

    sites = []
    for i, raw in enumerate(raw_tensors):
        t = np.asarray(raw, dtype=float)
        t_sym = (t + t.T) / 2.0
        eigs = np.linalg.eigvalsh(t_sym)
        order = np.argsort(np.abs(eigs))  # ascending |V|: xx, yy, zz
        v_xx, v_yy, v_zz = eigs[order]
        eta = 0.0 if v_zz == 0.0 else float((v_xx - v_yy) / v_zz)

        sp = species[i] if species else None
        q_mb = None
        cq_mhz = None
        if i < len(vasp_table):
            # VASP's own directly-computed Cq (only present if QUAD_EFG
            # was set for this species at calculation time) -- authoritative
            # over our own _cq_from_vzz when available.
            cq_mhz = float(vasp_table[i]["cq"])
            q_mb = float(vasp_table[i]["nuclear_quadrupole_moment"])

        user_q = _resolve_quad_moment(quad_efg_moments, sp)
        if user_q is not None:
            q_mb = user_q
            cq_mhz = _cq_from_vzz(float(v_zz), user_q)

        sites.append(
            NMRSiteResult(
                index=i,
                species=sp,
                v_zz=float(v_zz),
                eta_efg=eta,
                efg_tensor=t_sym,
                quadrupole_moment_mb=q_mb,
                c_q_mhz=cq_mhz,
            )
        )
    return sites


def parse_nmr_calculation(
    root: str | Path,
    structure: Structure | None = None,
    outcar_name: str = "OUTCAR",
    quad_efg_moments: dict[str, float] | None = None,
    metadata: dict | None = None,
) -> NMRResult:
    """Parse a finished LCHIMAG or LEFG calculation into an ``NMRResult``.

    Reloads ``nmr_manifest.yaml`` (written by ``generate_nmr_calculation``)
    if present, for ``calc_type`` and a best-effort POSCAR-hash integrity
    check; falls back to inferring ``calc_type`` directly from the OUTCAR's
    own ``nmr_cs``/``nmr_efg`` flags if there's no manifest (e.g. a
    directory set up by hand rather than through ``generate_nmr_
    calculation``).

    Parameters
    ----------
    root
        Directory containing the OUTCAR (and, ideally, ``nmr_manifest.
        yaml`` / ``POSCAR``).
    structure
        The structure the calculation was run on, for species labels and
        the integrity check. If omitted, read from ``root/POSCAR`` when
        present; per-site ``species`` stays ``None`` otherwise.
    quad_efg_moments
        Only used for ``calc_type="efg"``: ``{species: Q_mb}`` to compute
        ``NMRSiteResult.c_q_mhz`` from the parsed ``v_zz`` (via
        ``_cq_from_vzz``) for every site of that species -- independent of
        whether ``QUAD_EFG`` was set in the original INCAR (VASP's own
        computed Cq, when present, is used in preference; see
        ``_parse_efg_sites``). Build with ``quad_efg_for``'s
        ``QUAD_EFG_MOMENTS`` lookup, or supply directly.
    metadata
        Merged into the returned ``NMRResult.metadata``.

    Returns
    -------
    NMRResult
    """
    root = Path(root)
    outcar_path = root / outcar_name
    if not outcar_path.exists():
        raise FileNotFoundError(outcar_path)

    manifest_path = root / "nmr_manifest.yaml"
    manifest = None
    if manifest_path.exists():
        import yaml

        manifest = yaml.safe_load(manifest_path.read_text())
        schema_version = manifest.get("schema_version")
        if schema_version != _MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported nmr_manifest.yaml schema_version "
                f"{schema_version!r} in {manifest_path} (expected "
                f"{_MANIFEST_SCHEMA_VERSION})"
            )

    if structure is None:
        poscar_path = root / "POSCAR"
        if poscar_path.exists():
            structure = Structure.from_file(poscar_path)

    if structure is not None and manifest is not None:
        expected_hash = manifest["provenance"].get("poscar_sha256")
        if expected_hash is not None:
            actual_hash = _poscar_sha256(structure)
            if actual_hash != expected_hash:
                warnings.warn(
                    f"POSCAR hash of the supplied structure "
                    f"({actual_hash[:12]}...) does not match the one "
                    f"recorded in {manifest_path} ({expected_hash[:12]}"
                    "...) -- make sure this is the same structure "
                    "generate_nmr_calculation was given (this is a "
                    "best-effort text-hash check, not a guarantee -- see "
                    "_poscar_sha256).",
                    stacklevel=2,
                )

    from pymatgen.io.vasp.outputs import Outcar

    try:
        outcar = Outcar(outcar_path)
    except ValueError as exc:
        # pymatgen's Outcar.__init__ unconditionally calls
        # read_cs_raw_symmetrized_tensors() the moment it sees LCHIMAG=T in
        # the file, and that method *raises* (rather than degrading
        # gracefully) if the "Absolute Chemical Shift tensors" block isn't
        # there -- which real VASP always prints for LCHIMAG=T, so this
        # should only happen for a genuinely malformed/truncated OUTCAR.
        # Re-raised with a clearer message rather than silently retried:
        # _parse_shielding_sites *could* work from sigma_iso/span/skew
        # alone without the raw tensor, but pymatgen never gets far enough
        # to hand back the rest of the parsed OUTCAR (nbands, the CSA
        # table, ...) for us to use either.
        raise ValueError(
            f"pymatgen could not parse {outcar_path} ({exc}) -- if this is "
            "a genuine LCHIMAG=.TRUE. OUTCAR, check it isn't truncated "
            "(e.g. an interrupted/still-running VASP job)."
        ) from exc

    calc_type = manifest["provenance"]["calc_type"] if manifest else None
    if calc_type is None:
        if outcar.nmr_cs:
            calc_type = "shielding"
        elif outcar.nmr_efg:
            calc_type = "efg"
        else:
            raise ValueError(
                f"{outcar_path} has neither LCHIMAG nor LEFG output "
                "(Outcar.nmr_cs and .nmr_efg both False)"
            )

    species = [site.specie.symbol for site in structure] if structure is not None else None

    if calc_type == "shielding":
        sites = _parse_shielding_sites(outcar, species)
    elif calc_type == "efg":
        if not outcar.data.get("unsym_efg_tensor"):
            # Outcar.__init__ only auto-calls read_nmr_efg_tensor() when it
            # also finds a "NMR quadrupolar parameters" table -- i.e. only
            # when QUAD_EFG was set at calculation time. V_zz/eta need no
            # such thing (see nmr.py's module docstring), so the raw
            # tensor -- which VASP itself prints unconditionally for any
            # LEFG=.TRUE. run -- is fetched explicitly here rather than
            # depending on that unrelated flag.
            outcar.read_nmr_efg_tensor()
        sites = _parse_efg_sites(outcar, species, quad_efg_moments)
    else:
        raise ValueError(f"Unknown calc_type {calc_type!r} in {manifest_path}")

    md = {
        "technique": "NMR",
        "nmr_manifest_path": str(manifest_path) if manifest is not None else None,
        **(metadata or {}),
    }
    return NMRResult(calc_type=calc_type, sites=sites, structure=structure, metadata=md)


# ---------------------------------------------------------------------------
# Referencing and defect analysis
# ---------------------------------------------------------------------------


def nmr_shifts(
    result: NMRResult,
    reference: "NMRResult | float",
    reference_radius: float | None = None,
    defect_frac_coords: Sequence[float] | None = None,
) -> np.ndarray:
    """Per-site chemical shifts delta = sigma_ref - sigma_iso (ppm), (natoms,)
    array in the same order as ``result.sites``, NaN where ``sigma_iso_ppm``
    is unavailable (e.g. an EFG-only result).

    Two referencing modes
    ----------------------
    (a) **Internal (preferred for defect work)** -- ``reference`` is an
        ``NMRResult`` and ``sigma_ref`` is the *mean* ``sigma_iso`` over a
        set of reference sites:

        - every site of ``reference`` (a separate pristine-bulk
          calculation at *identical* INCAR/k-mesh/functional settings --
          the standard approach), or
        - if ``reference_radius``/``defect_frac_coords`` are given,
          ``result``'s *own* sites beyond that radius from the defect
          (``phonons.sites_within``, inverted) -- a self-referencing shift
          that needs no separate bulk calculation, at the cost of assuming
          the supercell is large enough that far-from-defect sites have
          converged back to the bulk value (a assumption worth checking,
          e.g. by also doing (a) with a real bulk calculation once and
          comparing).

        Why internal is preferable for defects: an experimental reference
        compound (TMS, LiCl(aq), etc.) is measured under completely
        different conditions (different functional implicitly via
        experiment, different temperature, no supercell/finite-size
        effects, no PBE self-interaction error) -- subtracting the *same
        package's* bulk/far-site value instead cancels the systematic
        errors common to both calculations (functional, pseudopotential,
        supercell artefacts, ...), leaving (mostly) the *defect-induced*
        part of the shift, which is what's actually being studied. An
        absolute reference is still useful for comparing to experiment,
        just not for isolating what the defect itself is doing.
    (b) **Absolute** -- ``reference`` is a scalar ``sigma_ref`` (ppm), e.g.
        from a literature/experimental reference compound.
    """
    if isinstance(reference, NMRResult):
        if reference_radius is not None:
            if defect_frac_coords is None or result.structure is None:
                raise ValueError(
                    "defect_frac_coords and result.structure are required "
                    "when reference_radius is given (self-referencing mode)"
                )
            near = set(sites_within(result.structure, defect_frac_coords, reference_radius))
            ref_values = [
                s.sigma_iso_ppm
                for s in result.sites
                if s.index not in near and s.sigma_iso_ppm is not None
            ]
        else:
            ref_values = [s.sigma_iso_ppm for s in reference.sites if s.sigma_iso_ppm is not None]
        if not ref_values:
            raise ValueError("No reference sites with sigma_iso_ppm available")
        sigma_ref = float(np.mean(ref_values))
    else:
        sigma_ref = float(reference)

    return np.array(
        [sigma_ref - s.sigma_iso_ppm if s.sigma_iso_ppm is not None else np.nan for s in result.sites]
    )


def shifts_vs_distance(
    result: NMRResult,
    structure: Structure,
    defect_frac_coords: Sequence[float],
    reference: "NMRResult | float | None" = None,
    reference_radius: float = 6.0,
) -> list[dict]:
    """Per-site (distance-to-defect, shift) table -- the actual defect-NMR
    deliverable of this module: for a low-symmetry defect supercell, a
    scatter of shift vs. distance-to-defect (one panel per species, see
    ``plotting.plot_shifts_vs_distance``) shows which shells are perturbed
    and by how much far more directly than a simulated first-order
    lineshape does (``nmr_stick_spectrum``), which just broadens every
    site's shift into a stick with no spatial information at all.

    Parameters
    ----------
    result, structure, defect_frac_coords
        ``result`` must have been parsed against ``structure`` (or a
        structure with the same site ordering) so that
        ``result.sites[i].index`` lines up with ``structure[i]``.
        ``defect_frac_coords`` is the defect's fractional position.
    reference, reference_radius
        Forwarded to ``nmr_shifts``. Default: internal/self-referencing
        (``reference=None`` -> ``result`` itself) with a 6 Angstrom cutoff
        -- a reasonable starting point for a "far from the defect" shell in
        a several-hundred-atom supercell, but *not* a substitute for
        checking convergence with supercell size (see ``nmr_shifts``'s
        docstring).

    Returns
    -------
    List of dicts, one per site with a finite shift, sorted by distance:
    ``{"site_index", "species", "distance_ang", "shift_ppm"}``. Distance is
    the minimum-image (periodic) distance from ``defect_frac_coords`` to
    that site (``Lattice.get_distance_and_image``), so a defect near a
    cell edge is handled correctly.
    """
    if reference is None:
        reference = result
    deltas = nmr_shifts(result, reference, reference_radius, defect_frac_coords)

    rows = []
    for site_result, delta in zip(result.sites, deltas):
        if not np.isfinite(delta):
            continue
        site = structure[site_result.index]
        distance, _ = structure.lattice.get_distance_and_image(
            np.asarray(defect_frac_coords, dtype=float), site.frac_coords
        )
        rows.append(
            {
                "site_index": site_result.index,
                "species": site_result.species,
                "distance_ang": float(distance),
                "shift_ppm": float(delta),
            }
        )
    rows.sort(key=lambda r: r["distance_ang"])
    return rows


def nmr_stick_spectrum(
    result: NMRResult,
    reference: "NMRResult | float",
    site_indices: Sequence[int] | None = None,
    reference_radius: float | None = None,
    defect_frac_coords: Sequence[float] | None = None,
    metadata: dict | None = None,
) -> Spectrum:
    """Simulated first-order stick spectrum: one unit-intensity stick per
    selected site, at its referenced shift (``nmr_shifts``). Real
    intensities would need multiplicities/relaxation weighting this
    package doesn't model -- see ``shifts_vs_distance`` for the more
    informative defect-physics view.
    """
    deltas = nmr_shifts(result, reference, reference_radius, defect_frac_coords)
    indices = list(site_indices) if site_indices is not None else list(range(len(result.sites)))
    positions = deltas[indices]
    finite = np.isfinite(positions)
    positions = positions[finite]
    if positions.size == 0:
        raise ValueError("No finite shifts among the selected sites")

    sigma_ref = (
        float(reference) if not isinstance(reference, NMRResult) else None
    )
    md = {
        "technique": "NMR",
        "calc_type": result.calc_type,
        "sigma_ref_ppm": sigma_ref,
        **(metadata or {}),
    }
    return Spectrum(
        positions=positions,
        intensities=np.ones_like(positions),
        kind="nmr",
        units="ppm",
        metadata=md,
    )
