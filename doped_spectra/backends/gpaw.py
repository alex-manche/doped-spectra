"""GPAW K-edge transition-potential XAS input/output.

Only the generated scripts import GPAW/ASE. Setup and parsing work on a
laptop without either package; calculations run on the user's GPAW host.
The numerical XAS implementation belongs to GPAW, never to this module.
See docs/gpaw.md for the supported scope and energy-reference convention.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from . import get_capabilities
from ._base import XASCurve, XASOptions, XASParser, XASSetup
from ._gpaw_optical import prepare_optical, read_optical

REQUIRE_PAIRED_REGION = False


def prepare_xas(structure: Structure, edge: str, options: XASOptions,
                calculated_sites: set[int]) -> XASSetup:
    options.reject_unused("gpaw", {
        "gpaw_settings", "gpaw_core_hole", "gpaw_fwhm", "gpaw_dks_energies",
    })
    settings = prepare_gpaw_settings(
        structure, edge, options.gpaw_settings, options.gpaw_core_hole, options.gpaw_fwhm,
    )
    dks_energies = {}
    if options.gpaw_dks_energies is not None:
        if set(options.gpaw_dks_energies) != calculated_sites:
            raise ValueError(
                "gpaw_dks_energies must map every calculated site index (including the "
                f"far-site representative) to its DKS transition energy; expected {sorted(calculated_sites)}"
            )
        dks_energies = {i: float(e) for i, e in options.gpaw_dks_energies.items()}
        if any(not np.isfinite(e) or e <= 0 for e in dks_energies.values()):
            raise ValueError("GPAW DKS transition energies must be finite and positive (eV)")

    def write_site(idx: int, directory: Path) -> dict:
        return write_gpaw_input(
            structure, idx, directory, settings=settings,
            core_hole=options.gpaw_core_hole, fwhm=options.gpaw_fwhm,
            dks_energy=dks_energies.get(idx),
        )

    return XASSetup(
        write_site=write_site,
        provenance={"gpaw_settings": settings, "gpaw_core_hole": options.gpaw_core_hole,
                    "gpaw_fwhm_eV": options.gpaw_fwhm},
        shared_site_fields=("gpaw_input_sha256", "dks_energy_eV"),
    )


def xas_parser(root: Path, manifest: dict, outcar_name: str) -> XASParser:
    entries = manifest["entries"]
    provenance = manifest["provenance"]
    aligned = all(entry.get("dks_energy_eV") is not None for entry in entries)
    metadata = {
        "aligned": aligned,
        "alignment_method": "gpaw_dks" if aligned else "gpaw_relative_threshold",
        "alignment_note": (
            "Site-specific DKS energies supplied to GPAW before averaging"
            if aligned else "Each site's first transition is at 0 eV, and GPAW weights "
            "every transition by that relative energy, so the near-edge intensities are "
            "suppressed and the first transition is exactly zero: this is not a usable "
            "line shape. Supply site-specific gpaw_dks_energies for physical intensities, "
            "chemical shifts and aligned site averages"
        ),
    }
    if not aligned:
        # gpaw.xas weights each transition by its *shifted* energy
        # (f ~ eps_n + dks - min(eps_n)), so dks=0 does not merely move the
        # axis: it rescales the spectrum by the relative energy, which is
        # near zero at the edge. This applies to a single site too, so it is
        # warned about independently of the multi-site chemical shifts below.
        multi_site = len({e["dir"] for e in entries}) > 1
        note = (
            "GPAW spectra taken at dks=0 carry a relative energy zero, and GPAW weights "
            "each transition by that relative energy, so near-edge intensities are "
            "suppressed and the first transition is exactly zero"
        )
        if multi_site:
            note += (
                "; the sites also have independent relative thresholds, so the total "
                "does not include chemical shifts"
            )
        warnings.warn(
            f"{note}. Supply gpaw_dks_energies for a physical line shape"
            + (" and an aligned site average." if multi_site else "."),
            stacklevel=3,
        )
    physical_metadata = {key: provenance[key] for key in ("gpaw_core_hole", "gpaw_fwhm_eV")}

    def read_site(entry: dict) -> XASCurve:
        energy, intensity, version = read_gpaw_spectrum(root / entry["dir"], entry["gpaw_input_sha256"])
        return XASCurve(energy, intensity, {
            **physical_metadata, "gpaw_version": version, "dks_energy_eV": entry.get("dks_energy_eV"),
        })

    def total_metadata(entries: list[dict], curves: dict[str, XASCurve]) -> dict:
        return {
            **physical_metadata,
            "gpaw_versions": sorted({curve.metadata["gpaw_version"] for curve in curves.values()}),
            "dks_energies_eV": {str(e["site_index"]): e.get("dks_energy_eV") for e in entries},
        }

    return XASParser(
        read_site=read_site, total_metadata=total_metadata, metadata=metadata,
        grid="union", extrapolation="zero",
    )


def prepare_gpaw_settings(
    structure: Structure, edge: str, settings: dict | None, core_hole: float, fwhm: float,
) -> dict:
    """Validate the supported calculator configuration before writing files."""
    get_capabilities("gpaw").require("xas", edge=edge)
    if core_hole not in (0.5, 1.0):
        raise ValueError("gpaw_core_hole must be 0.5 (half hole) or 1.0 (full hole)")
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("gpaw_fwhm must be finite and positive (eV)")
    if not structure.is_ordered:
        raise ValueError("GPAW requires an ordered structure")
    if any(np.any(np.asarray(m, dtype=float)) for m in structure.site_properties.get("magmom", [])):
        raise ValueError("GPAW XAS currently requires a non-magnetic structure")
    if structure.charge:
        raise ValueError("GPAW XAS currently requires a neutral structure")
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("gpaw_settings must be a JSON-compatible dictionary")
    # Serialise now: no Python expressions or calculator objects are embedded
    # in scripts, and the manifest records exactly what the runtime reads.
    try:
        user = json.loads(json.dumps(settings or {}, allow_nan=False))
    except (ValueError, TypeError) as exc:
        raise ValueError("gpaw_settings must contain finite JSON-compatible values") from exc
    managed = {"setups", "txt", "atoms", "restart", "communicator"} & user.keys()
    if managed:
        raise ValueError(f"gpaw_settings cannot override managed keys: {sorted(managed)}")
    resolved = {
        "mode": "fd", "h": 0.2, "xc": "PBE", "nbands": -40,
        "kpts": [1, 1, 1], "symmetry": "off", "spinpol": False,
        "charge": 0, "legacy_gpaw": True,
        "convergence": {"bands": "all"},
        "parallel": {"band": 1, "kpt": 1},
    }
    resolved.update(user)
    # gpaw.xas uses legacy wavefunction internals and assumes a closed-shell
    # band cutoff. Charged/magnetic cases need an occupation-aware extension.
    for key, expected in {"mode": "fd", "spinpol": False, "charge": 0,
                          "legacy_gpaw": True, "symmetry": "off"}.items():
        if resolved[key] != expected:
            raise ValueError(f"GPAW XAS currently requires {key}={expected!r}")
    if resolved["xc"] not in ("PBE", "LDA"):
        raise ValueError("GPAW core-hole setup generation currently supports xc='PBE' or 'LDA'")
    if resolved.get("hund") or resolved.get("background_charge") is not None:
        raise ValueError("GPAW XAS does not support hund or background_charge overrides")
    if not isinstance(resolved["convergence"], dict):
        raise ValueError("GPAW convergence must be a dictionary")
    if resolved["convergence"].get("bands", "all") != "all":
        raise ValueError("GPAW XAS requires convergence bands='all', including empty bands")
    resolved["convergence"] = {**resolved["convergence"], "bands": "all"}
    parallel = resolved["parallel"]
    if not isinstance(parallel, dict) or any(parallel.get(k, 1) != 1 for k in ("band", "kpt")):
        raise ValueError("GPAW XAS requires band=1 and kpt=1 parallelisation; use domain parallelisation")
    resolved["parallel"] = {**parallel, "band": 1, "kpt": 1}
    if isinstance(resolved["nbands"], bool) or not isinstance(resolved["nbands"], int) or resolved["nbands"] == 0:
        raise ValueError("GPAW nbands must be a nonzero integer (negative means extra empty bands)")
    return resolved


_GENERATE_SETUP = '''"""Run once, serially, before run_gpaw.py; writes the absorber PAW dataset."""
import json
import os
from pathlib import Path

from gpaw.atom.configurations import parameters
from gpaw.atom.generator import Generator

os.chdir(Path(__file__).resolve().parent)
config = json.loads(Path("gpaw_input.json").read_text())
symbol = config["absorber_species"]
generator = Generator(symbol, scalarrel=True, xcname=config["calculator"]["xc"],
                      corehole=(1, 0, config["core_hole"]), nofiles=True)
generator.run(name=config["setup_name"], **parameters[symbol])
'''


_RUN_GPAW = '''"""Run after generate_setup.py, using Python or GPAW's MPI launcher."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
import gpaw
from gpaw import GPAW, setup_paths
from gpaw.mpi import world
from gpaw.xas import XAS

os.chdir(Path(__file__).resolve().parent)
input_bytes = Path("gpaw_input.json").read_bytes()
config = json.loads(input_bytes)
setup_paths.insert(0, str(Path.cwd()))
atoms = Atoms(**config["atoms"])
settings = config["calculator"]
settings["setups"] = {config["site_index"]: config["setup_name"]}
calc = GPAW(**settings, txt="gpaw.txt")
atoms.calc = calc
atoms.get_potential_energy()
calc.write("xas.gpw", mode="all")
# Match XAS's legacy band cutoff: gpaw.xas.XAS uses setups.nvalence // 2,
# which is the closed-shell cutoff only when nvalence is even.
# get_number_of_electrons() subtracts the core-hole charge through
# density.charge and is not this valence count.
nocc = calc.wfs.setups.nvalence / 2
if not float(nocc).is_integer():
    raise ValueError("GPAW XAS currently requires a closed-shell, even-electron system")
nocc = int(nocc)
if nocc >= calc.get_number_of_bands():
    raise ValueError("No unoccupied bands for XAS; increase nbands")
# The transition potential takes core_hole electrons out of the absorber's
# core and puts none back: GPAW sets density.charge = charge + core_charge,
# so the valence holds nvalence - core_hole electrons and the highest
# occupied band carries exactly that deficit. Demanding 2.0 in every band
# below the cutoff would therefore reject every core-hole calculation, and a
# degenerate VBM splits the deficit across bands in any case. What the cutoff
# does require is that nothing above it is occupied.
core_hole = config["core_hole"]
expected_electrons = 2 * nocc - core_hole
electrons = calc.get_number_of_electrons()
if not np.isclose(electrons, expected_electrons, atol=1e-3):
    raise ValueError(
        f"Expected {expected_electrons} valence electrons for a {core_hole} core "
        f"hole on a neutral cell, found {electrons}: the core-hole setup or the "
        "charge is not the one these inputs describe")
for k, weight in enumerate(calc.get_k_point_weights()):
    # GPAW includes the k-point weight in this public getter's default.
    occupations = calc.get_occupation_numbers(kpt=k) / weight
    if not np.allclose(occupations[nocc:], 0.0, atol=1e-3):
        raise ValueError(
            f"k-point {k} has occupied states above XAS's band cutoff: metallic or "
            "open-shell occupations, for which the legacy XAS cutoff is not valid")
xas = XAS(calc, mode="xas", center=config["site_index"])
# dks=0 defines a relative threshold. A supplied site-specific DKS value is
# passed to GPAW itself (it can affect oscillator strengths as well as energies).
dks = config["dks_energy_eV"]
energy, xyz = xas.get_spectra(fwhm=config["fwhm_eV"], dks=0.0 if dks is None else dks)
if world.rank == 0:
    np.savez_compressed("xas.npz", energy_eV=energy, intensity_xyz=xyz,
                        input_sha256=hashlib.sha256(input_bytes).hexdigest(),
                        gpaw_version=gpaw.__version__)
world.barrier()
'''


def write_gpaw_input(
    structure: Structure, site_index: int, directory: str | Path, *, settings: dict,
    core_hole: float, fwhm: float, dks_energy: float | None,
) -> dict:
    """Write a portable pair of scripts and their explicit JSON configuration."""
    config = {
        "schema_version": 1, "site_index": int(site_index),
        "absorber_species": structure[site_index].specie.symbol,
        "atoms": {"symbols": [s.specie.symbol for s in structure],
                  "positions": structure.cart_coords.tolist(),
                  "cell": structure.lattice.matrix.tolist(), "pbc": list(structure.lattice.pbc)},
        "calculator": settings, "core_hole": float(core_hole),
        "setup_name": "hch1s" if core_hole == 0.5 else "fch1s",
        "fwhm_eV": float(fwhm), "dks_energy_eV": dks_energy,
    }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(config, indent=2, allow_nan=False) + "\n").encode()
    (directory / "gpaw_input.json").write_bytes(payload)
    (directory / "generate_setup.py").write_text(_GENERATE_SETUP)
    (directory / "run_gpaw.py").write_text(_RUN_GPAW)
    return {"gpaw_input_sha256": hashlib.sha256(payload).hexdigest(),
            "dks_energy_eV": dks_energy}


def read_gpaw_spectrum(
    directory: str | Path, expected_sha256: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Read the generated, pickle-free NPZ export; reject stale or malformed data."""
    directory = Path(directory)
    path = directory / "xas.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run generate_setup.py then run_gpaw.py in this site directory")
    if hashlib.sha256((directory / "gpaw_input.json").read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"{directory}: GPAW input differs from the manifest; regenerate the inputs")
    try:
        with np.load(path, allow_pickle=False) as data:
            energy = np.asarray(data["energy_eV"], dtype=float)
            xyz = np.asarray(data["intensity_xyz"], dtype=float)
            fingerprint = str(data["input_sha256"].item())
            version = str(data["gpaw_version"].item())
    except (KeyError, ValueError, OSError) as exc:
        raise ValueError(f"{path}: invalid GPAW spectrum export: {exc}") from exc
    if fingerprint != expected_sha256:
        raise ValueError(f"{path}: stale GPAW spectrum; rerun run_gpaw.py for the current inputs")
    if (energy.ndim != 1 or len(energy) < 2 or xyz.shape != (3, len(energy))
            or not np.all(np.isfinite(energy)) or not np.all(np.isfinite(xyz))
            or not np.all(np.diff(energy) > 0)):
        raise ValueError(f"{path}: expected increasing finite energies and three finite polarisation curves")
    return energy, xyz.mean(axis=0), version
