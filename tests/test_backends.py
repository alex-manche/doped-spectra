"""Backend boundaries: declared support and shared workflow behavior."""

import subprocess
import sys
from dataclasses import FrozenInstanceError
from types import ModuleType

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from doped_spectra import Spectrum
from doped_spectra import backends
from doped_spectra.backends._base import XASCurve, XASParser, XASSetup
from doped_spectra.cli import main
from doped_spectra.xas import generate_xas_calculation, parse_xas_calculation


def test_capabilities_describe_implemented_support():
    assert backends.available_backends("xas") == ("vasp", "feff", "gpaw")
    assert backends.available_backends("exafs") == ("feff",)
    for technique in ("optical", "eels"):
        assert backends.available_backends(technique) == ("vasp", "gpaw")
    for technique in ("nmr", "xps", "photoemission", "pl", "tas"):
        assert backends.available_backends(technique) == ("vasp",)
    for technique in ("ir", "raman"):
        assert backends.available_backends(technique) == ("vasp", "mlip")
    mlip = backends.get_capabilities("mlip")
    assert mlip.techniques == ("ir", "raman")
    assert any("Forces only" in limitation for limitation in mlip.limitations)
    gpaw = backends.get_capabilities("gpaw")
    assert gpaw.supports("XANES")
    gpaw.require("xas", edge="K")
    gpaw.require("optical")
    with pytest.raises(ValueError, match="does not support 'nmr'"):
        gpaw.require("nmr")
    with pytest.raises(ValueError, match="edge='K' only"):
        gpaw.require("xas", edge="L3")
    with pytest.raises(FrozenInstanceError):
        gpaw.name = "other"
    with pytest.raises(ValueError, match="backend must be"):
        backends.get_capabilities("missing")


def test_info_reports_capabilities_and_limits(capsys):
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert "gpaw: xas, xanes" in output
    assert "feff: xas, xanes, exafs" in output
    assert "Neutral, nonmagnetic structures" in output
    assert "Optical/EELS: 3D periodic" in output


def test_backend_adapters_do_not_require_gpaw_runtime():
    # Simulate GPAW being absent even on a compute host where it is installed.
    # ASE may probe its optional file-format plugins while pymatgen loads.
    result = subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules['gpaw'] = None; "
        "from doped_spectra.backends import available_backends, get_xas_backend, get_optical_backend; "
        "[get_xas_backend(name) for name in available_backends('xas')]; "
        "[get_optical_backend(name) for name in available_backends('optical')]; "
        "assert sys.modules['gpaw'] is None",
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("truncate", [False, True])
def test_new_adapter_reuses_shared_workflow(tmp_path, monkeypatch, truncate):
    """A fourth engine needs no branches in site selection, parsing or weighting."""
    name = "example"
    module = ModuleType(f"doped_spectra.backends.{name}")
    module.REQUIRE_PAIRED_REGION = False
    written, read = [], []

    def prepare_xas(structure, edge, options, calculated_sites):
        assert calculated_sites == ({1} if truncate else {1, 2})

        def write_site(index, directory):
            written.append(index)
            np.savetxt(directory / "curve.txt", [[index, index], [index + 1, index]])
            return {"example_reference": index * 100}

        return XASSetup(write_site, {"example_setting": 42}, shared_site_fields=("example_reference",))

    def xas_parser(root, manifest, outcar_name):
        assert manifest["provenance"]["example_setting"] == 42

        def read_site(entry):
            read.append(entry["dir"])
            data = np.loadtxt(root / entry["dir"] / "curve.txt")
            return XASCurve(data[:, 0], data[:, 1], {"reference": entry["example_reference"]})

        return XASParser(
            read_site, lambda entries, curves: {"n_calculations": len(curves)},
            metadata={"aligned": True, "alignment_method": "example_absolute"},
            grid="union", extrapolation="zero",
        )

    module.prepare_xas = prepare_xas
    module.xas_parser = xas_parser
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(backends._CAPABILITIES, name,
                        backends.BackendCapabilities(name, ("xas",), ("example",)))
    structure = Structure(Lattice.cubic(8), ["Si", "C", "C"],
                          [[0, 0, 0], [.25, .25, .25], [.61, .65, .67]])
    region = {"defect_frac_coords": [0, 0, 0], "max_radius": .1} if truncate else {}
    setup = generate_xas_calculation(structure, None, "C", tmp_path, backend=name, **region)
    parsed = parse_xas_calculation(tmp_path, metadata={"sample": "test"})
    assert len(written) == len(read) == (1 if truncate else 2)
    assert isinstance(parsed["total"], Spectrum)
    assert set(parsed["sites"]) == {1, 2}
    assert parsed["total"].metadata["sample"] == "test"
    assert parsed["total"].metadata["total_multiplicity"] == 2
    assert parsed["total"].metadata["n_calculations"] == len(read)
    assert parsed["total"].metadata["alignment_method"] == "example_absolute"
    if truncate:
        assert setup["entries"][1]["example_reference"] == 100
        assert parsed["sites"][2].metadata["shares_dir_with"] == 1
        # Cached outputs must not alias the arrays of another returned Spectrum.
        parsed["sites"][1].intensities[:] = 0
        np.testing.assert_allclose(parsed["sites"][2].intensities, [1, 1])
        np.testing.assert_allclose(parsed["total"].intensities, [1, 1])
    else:
        np.testing.assert_allclose(parsed["total"].positions, [1, 2, 3])
        np.testing.assert_allclose(parsed["total"].intensities, [.5, 1.5, 1])


def test_legacy_helper_imports_are_the_backend_implementations():
    from doped_spectra import _feff, _gpaw, xas
    from doped_spectra.backends import feff, gpaw, vasp

    assert _feff.read_xmu_spectrum is feff.read_xmu_spectrum
    assert _gpaw.read_gpaw_spectrum is gpaw.read_gpaw_spectrum
    assert xas.write_absorber_poscar is vasp.write_absorber_poscar
    assert xas.core_level_shift_from_outcar is vasp.core_level_shift_from_outcar
