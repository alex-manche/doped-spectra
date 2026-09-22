"""GPAW plane-wave RPA dielectric response in the optical (q→0) limit.

Only the generated compute script requires GPAW. Both local-field choices
are exported; shared optical analysis derives absorption, EELS and reflectivity.
See docs/gpaw-optical.md for physical scope and convergence requirements.
"""

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from ._base import OpticalData, OpticalOptions, OpticalSetup


def _json_settings(value: dict | None, name: str) -> dict:
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON-compatible dictionary")
    try:
        return json.loads(json.dumps(value or {}, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite JSON-compatible values") from exc


def _positive(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def prepare_optical(structure: Structure, options: OpticalOptions) -> OpticalSetup:
    """Validate the supported physical model before creating any input files."""
    unused = [name for name in ("kpoints", "nbands", "potcar_path", "incar_settings")
              if getattr(options, name) is not None]
    unused += [name for name, default in (("nedos", 3000), ("cshift", .1))
               if getattr(options, name) != default]
    if unused:
        raise ValueError(f"backend='gpaw' does not use {', '.join(unused)}; "
                         "use gpaw_settings and gpaw_response_settings")
    if not structure.is_ordered or not all(structure.lattice.pbc):
        raise ValueError("GPAW optical response requires an ordered 3D periodic structure")
    if structure.charge:
        raise ValueError("GPAW optical response currently requires a neutral structure")
    if any(np.any(np.asarray(m, dtype=float)) for m in structure.site_properties.get("magmom", [])):
        raise ValueError("GPAW optical response currently requires a non-magnetic structure")

    settings = _json_settings(options.gpaw_settings, "gpaw_settings")
    allowed = {"mode", "kpts", "nbands", "xc", "occupations", "convergence", "maxiter",
               "parallel", "symmetry", "spinpol", "charge", "legacy_gpaw"}
    if unknown := set(settings) - allowed:
        raise ValueError(f"Unsupported GPAW optical calculator settings: {sorted(unknown)}")
    if "kpts" not in settings:
        raise ValueError("GPAW optical response requires explicit kpts in gpaw_settings")
    kpts = settings["kpts"]
    if (not isinstance(kpts, list) or len(kpts) != 3
            or any(type(n) is not int or n <= 0 for n in kpts)):
        raise ValueError("gpaw_settings kpts must be three positive mesh integers")
    if kpts == [1, 1, 1]:
        warnings.warn("GPAW optical response uses a single Gamma point; converge the k-point mesh "
                      "before interpreting absorption or EELS.", stacklevel=3)
    mode = settings.get("mode", {"name": "pw", "ecut": 400.0})
    if mode == "pw":
        mode = {"name": "pw", "ecut": 400.0}
    if not isinstance(mode, dict) or mode.get("name") != "pw" or set(mode) != {"name", "ecut"}:
        raise ValueError("GPAW optical response requires mode={'name': 'pw', 'ecut': ...}")
    _positive(mode["ecut"], "plane-wave ecut")
    if settings.get("xc", "PBE") not in ("PBE", "LDA"):
        raise ValueError("GPAW optical response currently supports PBE or LDA ground states")
    for key, required in {"spinpol": False, "charge": 0, "legacy_gpaw": True}.items():
        if key in settings and settings[key] != required:
            raise ValueError(f"GPAW optical response requires {key}={required!r}")
    nbands = settings.get("nbands", -40)
    if type(nbands) is not int or nbands == 0:
        raise ValueError("GPAW nbands must be a nonzero integer (negative means extra empty bands)")
    if not isinstance(settings.get("parallel", {}), dict):
        raise ValueError("GPAW parallel settings must be a dictionary")
    parallel = {"band": 1, "domain": 1, **settings.get("parallel", {})}
    if parallel["band"] != 1 or parallel["domain"] != 1:
        raise ValueError("GPAW optical full diagonalization requires parallel band=1 and domain=1")
    settings = {
        "xc": "PBE", "occupations": {"name": "fermi-dirac", "width": .01},
        **settings, "mode": mode, "nbands": nbands, "parallel": parallel,
        "spinpol": False, "charge": 0, "legacy_gpaw": True,
    }

    response = _json_settings(options.gpaw_response_settings, "gpaw_response_settings")
    allowed = {"frequencies", "ecut", "eta", "hilbert", "nbands", "intraband", "rate", "nblocks"}
    if unknown := set(response) - allowed:
        raise ValueError(f"Unsupported GPAW response settings: {sorted(unknown)}; "
                         "only untruncated RPA at q=0 is implemented")
    response = {
        "frequencies": np.round(np.arange(.1, 30.01, .1), 8).tolist(),
        "ecut": 50.0, "eta": .1, "hilbert": False, "intraband": True, "rate": .1,
        "nblocks": 1, **response,
    }
    for name in ("ecut", "eta"):
        _positive(response[name], f"response {name}")
    rate = response["rate"]
    if type(rate) not in (int, float) or not np.isfinite(rate) or rate < 0:
        raise ValueError("response rate must be finite and non-negative")
    for name in ("hilbert", "intraband"):
        if type(response[name]) is not bool:
            raise ValueError(f"response {name} must be a boolean")
    if type(response["nblocks"]) is not int or response["nblocks"] < 1:
        raise ValueError("response nblocks must be a positive integer")
    if "nbands" in response:
        if type(response["nbands"]) is not int or response["nbands"] < 1:
            raise ValueError("response nbands must be a positive integer")
        if nbands > 0 and response["nbands"] > nbands:
            raise ValueError("response nbands exceeds the ground-state nbands")
    frequencies = response["frequencies"]
    if isinstance(frequencies, dict):
        if (frequencies.get("type") != "nonlinear"
                or set(frequencies) - {"type", "domega0", "omega2", "omegamax"}):
            raise ValueError("frequencies must be a non-linear grid or an increasing list of energies in eV")
        for key in set(frequencies) - {"type"}:
            _positive(frequencies[key], f"frequencies {key}")
    else:
        values = np.asarray(frequencies, dtype=float)
        if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
                or values[0] < 0 or np.any(np.diff(values) <= 0)):
            raise ValueError("frequencies must contain at least two increasing non-negative energies in eV")
        if response["hilbert"]:
            raise ValueError("hilbert=True requires a non-linear frequency grid; use hilbert=False for lists")

    config = {
        "schema_version": 1, "backend": "gpaw", "technique": "optical",
        "atoms": {"symbols": [s.specie.symbol for s in structure],
                  "positions": structure.cart_coords.tolist(), "cell": structure.lattice.matrix.tolist(),
                  "pbc": list(structure.lattice.pbc)},
        "calculator": settings, "response": response, "q_c": [0, 0, 0], "kernel": "RPA",
    }
    payload = (json.dumps(config, indent=2, allow_nan=False) + "\n").encode()
    fingerprint = hashlib.sha256(payload).hexdigest()

    def write_inputs(directory: Path) -> None:
        (directory / "gpaw_optical_input.json").write_bytes(payload)
        (directory / "run_gpaw_optical.py").write_text(_RUN_OPTICAL)

    return OpticalSetup(write_inputs, {
        "gpaw_input_sha256": fingerprint, "gpaw_settings": settings,
        "gpaw_response_settings": response, "response_approximation": "RPA", "q_c": [0, 0, 0],
    })


_RUN_OPTICAL = '''"""Run with GPAW on the compute host; writes both local-field response choices."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
import gpaw
from gpaw import GPAW
from gpaw.mpi import world
from gpaw.response.df import DielectricFunction

os.chdir(Path(__file__).resolve().parent)
payload = Path("gpaw_optical_input.json").read_bytes()
config = json.loads(payload)
atoms = Atoms(**config["atoms"])
calc = GPAW(**config["calculator"], txt="gpaw_optical.txt")
atoms.calc = calc
atoms.get_potential_energy()
if calc.get_number_of_spins() != 1:
    raise ValueError("Only non-magnetic optical response is supported")
nbands = calc.get_number_of_bands()
occupied = int(np.ceil(calc.get_number_of_electrons() / 2))
if nbands <= occupied:
    raise ValueError("Optical response requires empty bands; increase calculator nbands")
response = config["response"]
response_nbands = response.get("nbands", nbands)
if not occupied < response_nbands <= nbands:
    raise ValueError("response nbands must include empty bands and cannot exceed calculator nbands")
# Converging occupied SCF states is insufficient for optical response.
# Full PW diagonalization provides all the requested excited states.
calc.diagonalize_full_hamiltonian(nbands=nbands)
calc.write("optical.gpw", mode="all")
world.barrier()
df = DielectricFunction(calc="optical.gpw", **response, txt="gpaw_response.txt")
without_lfe, with_lfe = [], []
for direction in "xyz":
    eps0, eps = df.get_dielectric_function(
        direction=direction, q_c=config["q_c"], xc=config["kernel"], filename=None)
    without_lfe.append(eps0)
    with_lfe.append(eps)
if world.rank == 0:
    np.savez("dielectric.npz", schema_version=1, energy_eV=df.get_frequencies(),
             eps_no_lfe_xyz=np.asarray(without_lfe), eps_lfe_xyz=np.asarray(with_lfe),
             input_sha256=hashlib.sha256(payload).hexdigest(), gpaw_version=gpaw.__version__)
world.barrier()
'''


def read_optical(root: Path, manifest: dict | None, outcar_name: str,
                 local_field_effects: bool | None) -> OpticalData:
    """Read the portable NumPy export without importing GPAW or ASE."""
    if manifest is None:
        raise ValueError("GPAW optical parsing requires optical_manifest.yaml")
    payload = (root / "gpaw_optical_input.json").read_bytes()
    fingerprint = hashlib.sha256(payload).hexdigest()
    if fingerprint != manifest["provenance"].get("gpaw_input_sha256"):
        raise ValueError("GPAW optical inputs differ from the manifest; regenerate setup and rerun")
    config = json.loads(payload)
    path = root / "dielectric.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run run_gpaw_optical.py on the GPAW compute host first")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["schema_version"].item()) != 1:
                raise ValueError("unsupported dielectric export schema_version")
            if archive["input_sha256"].item() != fingerprint:
                raise ValueError("stale GPAW dielectric export; rerun run_gpaw_optical.py")
            energy = np.asarray(archive["energy_eV"], dtype=float)
            no_lfe = np.asarray(archive["eps_no_lfe_xyz"], dtype=complex)
            lfe = np.asarray(archive["eps_lfe_xyz"], dtype=complex)
            version = str(archive["gpaw_version"].item())
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid GPAW dielectric export {path}: {exc}") from exc
    if (energy.ndim != 1 or len(energy) < 2 or not np.isfinite(energy).all()
            or energy[0] < 0 or np.any(np.diff(energy) <= 0)):
        raise ValueError(f"{path}: energy_eV must be finite, non-negative and strictly increasing")
    for data in (no_lfe, lfe):
        if data.shape != (3, len(energy)) or not np.isfinite(data).all():
            raise ValueError(f"{path}: dielectric arrays must be finite and shaped (3, nE); "
                             "for metals avoid the divergent zero-frequency limit")
    selected_lfe = True if local_field_effects is None else local_field_effects
    diagonal = lfe if selected_lfe else no_lfe
    # Only longitudinal x/y/z projections were computed. Do not invent zeros
    # for the unknown off-diagonal tensor elements of an anisotropic material.
    eps = np.full((len(energy), 3, 3), complex(np.nan, np.nan))
    for axis in range(3):
        eps[:, axis, axis] = diagonal[axis]
    atoms = config["atoms"]
    structure = Structure(atoms["cell"], atoms["symbols"], atoms["positions"], coords_are_cartesian=True)
    return OpticalData(energy, eps, structure, {
        "gpaw_version": version, "gpaw_input_sha256": fingerprint,
        "gpaw_settings": config["calculator"], "gpaw_response_settings": config["response"],
        "local_field_effects": selected_lfe, "response_approximation": "RPA", "q_c": config["q_c"],
        "available_components": ["xx", "yy", "zz"], "off_diagonal_computed": False,
        "isotropic_approximation": "trace_average_dielectric_before_derived_quantity",
    })
