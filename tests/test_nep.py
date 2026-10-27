"""The ``nep`` engine (backends/nep.py) and the provider contracts
(backends/_providers.py).

No GPU, no GPUMD binaries and no trained model: the force contract is
checked against injected ASE calculators (the tests' own exact harmonic one,
and ASE's Lennard-Jones), and the NEP-specific halves against a hand-written
nep.txt header, which is all ``read_nep_header``/``load_model`` routing
actually reads. A real NEP model is a 15 MB file and is never committed --
``studies/2026-10-20_nep89_cdte/`` is where one is measured.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.lj import LennardJones  # noqa: E402

from doped_spectra.backends import nep as nep_module  # noqa: E402
from doped_spectra.backends._providers import (  # noqa: E402
    TENSOR_QUANTITIES,
    AseForceProvider,
    ForceProvider,
    TensorProvider,
)


def _cell() -> Atoms:
    return Atoms("Ar2", positions=[[0, 0, 0], [1.6, 0, 0]], cell=[8, 8, 8], pbc=True)


# A nep.txt's first line is all that routing and the header reader need: the
# role token, the species count, then the species. The rest of a real file is
# a few hundred thousand floats, and nothing here reads them.
def _nep_txt(tmp_path: Path, first_token: str = "nep4", species=("Cd", "Te"), name="nep.txt") -> Path:
    path = tmp_path / name
    lines = [f"{first_token} {len(species)} {' '.join(species)}"]
    if "zbl" in first_token:
        lines.append("zbl 1 2")
    lines += ["cutoff 6 5", "n_max 4 4", "basis_size 8 8", "l_max 4 2 1", "ANN 80 0"]
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# The provider contracts
# ---------------------------------------------------------------------------


def test_any_ase_calculator_satisfies_the_force_contract():
    """The point of the adapter: a calculator nobody wrote for this package
    becomes a ForceProvider by wrapping, and the caller's own Atoms never
    acquires a calculator behind its back."""
    atoms = _cell()
    provider = AseForceProvider(LennardJones(rc=5.0))
    assert isinstance(provider, ForceProvider)

    forces = provider.forces(atoms)
    assert forces.shape == (2, 3) and np.isfinite(provider.energy(atoms))
    # Newton's third law on a two-atom cell, and the force along the bond.
    assert forces.sum(axis=0) == pytest.approx([0, 0, 0], abs=1e-9)
    assert abs(forces[0, 0]) > 0 and forces[0, 1:] == pytest.approx([0, 0], abs=1e-12)
    assert provider.stress(atoms).shape == (3, 3)
    assert atoms.calc is None
    assert "LennardJones" in repr(provider)


def test_the_exact_harmonic_calculator_satisfies_it_too():
    """The calculator the mlip tests already use, so the two engines'
    force paths are checked against the same known answer."""
    pytest.importorskip("phonopy")
    from _harmonic import HarmonicCalculator
    from pymatgen.io.ase import AseAtomsAdaptor
    from test_hessian import _cubic, _springs

    structure = _cubic(2)
    fc = _springs(structure)
    provider = AseForceProvider(HarmonicCalculator(structure, fc))
    atoms = AseAtomsAdaptor.get_atoms(structure)
    # At the reference geometry a harmonic model has no force at all.
    assert provider.forces(atoms) == pytest.approx(np.zeros((len(structure), 3)), abs=1e-9)

    moved = atoms.copy()
    moved.positions[0, 0] += 0.01
    assert np.linalg.norm(provider.forces(moved)) > 1e-3


def test_the_tensor_contract_names_what_it_can_do():
    """``provides`` is the contract's honest part: a provider that cannot
    compute a quantity says so, instead of returning zeros."""

    class OnlyChi:
        provides = ("susceptibility",)

        def susceptibility(self, atoms):
            return np.eye(3) * 2.0

    provider = OnlyChi()
    assert isinstance(provider, TensorProvider)
    assert set(provider.provides) <= set(TENSOR_QUANTITIES)
    assert provider.susceptibility(_cell()).shape == (3, 3)
    assert "dipole" not in provider.provides


# ---------------------------------------------------------------------------
# Reading a model's header, and refusing one this package cannot use
# ---------------------------------------------------------------------------


def test_the_header_reader_returns_the_role_and_the_species(tmp_path):
    pytest.importorskip("calorine")
    header = nep_module.read_nep_header(_nep_txt(tmp_path))
    assert header["nep_version"] == 4 and header["model_type"] == "potential"
    assert header["species"] == ("Cd", "Te") and header["charge_mode"] == 0
    assert header["neuron"] == 80

    zbl = nep_module.read_nep_header(_nep_txt(tmp_path, "nep4_zbl", name="zbl.txt"))
    assert zbl["model_type"] == "potential" and zbl["nep_version"] == 4

    for token, role in (("nep4_dipole", "dipole"), ("nep4_polarizability", "polarizability"),
                        ("nep4_charge2", "potential_with_charges")):
        read = nep_module.read_nep_header(_nep_txt(tmp_path, token, name=f"{role}.txt"))
        assert read["model_type"] == role, token
    assert nep_module.read_nep_header(_nep_txt(tmp_path, "nep4_charge2", name="q.txt"))["charge_mode"] == 2

    with pytest.raises(FileNotFoundError, match="no NEP model at"):
        nep_module.read_nep_header(tmp_path / "absent.txt")


def test_nep3_is_refused_because_calorine_cannot_load_it(tmp_path):
    """The models published with Rosander et al. are NEP3; current calorine
    and GPUMD load NEP4 only, so this fails at the header rather than
    somewhere inside an evaluation."""
    pytest.importorskip("calorine")
    with pytest.raises(ValueError, match="NEP version 3"):
        nep_module.read_nep_header(_nep_txt(tmp_path, "nep3", name="old.txt"))


def test_load_nep_model_picks_the_provider_from_the_role_and_hashes_the_file(tmp_path):
    """A NEP model is always one text file, so its hash is provenance that is
    always available -- unlike the ``module:function`` route, which records
    'not recorded: a factory'."""
    pytest.importorskip("calorine")
    import hashlib

    path = _nep_txt(tmp_path, "nep4_polarizability", name="chi.txt")
    provider, record = nep_module.load_nep_model(path)
    assert isinstance(provider, nep_module.TNEPTensorProvider)
    assert provider.provides == ("susceptibility",) and provider.extensive is True
    assert record["weights_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["engine"] == "nep" and record["model_type"] == "polarizability"

    # The sidecar the MACE path also uses: the charge state and the training
    # runs the gate and the charge-state refusal both need.
    import yaml

    (tmp_path / "chi.txt.training.yaml").write_text(yaml.safe_dump({"charge_state": -2}))
    _, with_record = nep_module.load_nep_model(path)
    assert with_record["training"]["charge_state"] == -2
    assert "training" not in nep_module.load_nep_model(path, training_record=False)[1]


def test_a_rank1_model_refuses_to_be_asked_for_a_susceptibility(tmp_path):
    pytest.importorskip("calorine")
    provider, _ = nep_module.load_nep_model(_nep_txt(tmp_path, "nep4_dipole", name="p.txt"))
    assert provider.provides == ("dipole",)
    with pytest.raises(ValueError, match="rank-1.*predicts"):
        provider.susceptibility(_cell())


def test_a_species_outside_the_model_is_refused_with_no_override(tmp_path):
    """The hard half of the out-of-training rule: a species the descriptors
    have no channel for is undefined, not an extrapolation."""
    pytest.importorskip("calorine")
    with pytest.raises(ValueError, match="was fitted for Cd, Te and this cell contains Ar"):
        nep_module._check_species(_cell(), ("Cd", "Te"), "model.txt")
    # Within its species, nothing is refused here: how far out a cell sits is
    # a diagnostic, not a hard error.
    nep_module._check_species(_cell(), ("Ar", "Cd"), "model.txt")


# ---------------------------------------------------------------------------
# The scaling convention
# ---------------------------------------------------------------------------


def test_the_scaling_measurement_tells_the_two_conventions_apart(monkeypatch):
    """chi is intensive and N*chi is not, so one evaluation of a cell and of
    its supercell settles which convention an evaluation follows -- the thing
    calorine's documentation does not state for the single-structure path."""
    pytest.importorskip("calorine")
    atoms = _cell()
    chi = np.diag([3.0, 3.0, 3.0])

    for extensive in (True, False):
        def fake(structure, model_filename=None, **_):
            return chi * (len(structure) if extensive else 1)

        monkeypatch.setattr("calorine.nep.get_polarizability", fake)
        measured = nep_module.measure_susceptibility_scaling("m.txt", atoms, repeat=(2, 1, 1))
        assert measured["extensive"] is extensive
        assert measured["ratio"] == pytest.approx(2.0 if extensive else 1.0)
        assert measured["natoms"] == (2, 4) and measured["supercell_multiple"] == 2

    with pytest.raises(ValueError, match="not a supercell"):
        nep_module.measure_susceptibility_scaling("m.txt", atoms, repeat=(1, 1, 1))


def test_the_provider_divides_out_the_atom_count_it_was_trained_with(monkeypatch, tmp_path):
    """Whatever GPUMD's internal convention, ``susceptibility`` returns chi:
    the conversion happens at this boundary so nothing downstream -- the
    Raman maths, the manifests -- has to know about it."""
    pytest.importorskip("calorine")
    atoms = _cell()
    chi = np.diag([4.0, 4.0, 4.0])
    monkeypatch.setattr("calorine.nep.get_polarizability",
                        lambda structure, model_filename=None, **_: chi * len(structure))

    path = _nep_txt(tmp_path, "nep4_polarizability", species=("Ar",), name="chi.txt")
    extensive, _ = nep_module.load_nep_model(path)
    assert extensive.susceptibility(atoms) == pytest.approx(chi)

    intensive = nep_module.TNEPTensorProvider(path, extensive=False)
    assert intensive.susceptibility(atoms) == pytest.approx(chi * len(atoms))
    assert "extensive=False" in repr(intensive)


# ---------------------------------------------------------------------------
# spec info, and the two halves of the route
# ---------------------------------------------------------------------------


def test_the_status_reports_calorine_and_the_binaries_separately(monkeypatch):
    """calorine without the binaries is a working state -- it evaluates a
    trained model on a CPU, which is the whole harmonic path -- so the two
    are never collapsed into one 'installed' line."""
    monkeypatch.delenv("CALORINE_NEP_COMMAND", raising=False)
    monkeypatch.delenv("CALORINE_GPUMD_COMMAND", raising=False)
    monkeypatch.setattr("shutil.which", lambda command: None)
    lines = nep_module.nep_status()
    assert len(lines) == 3
    assert "[MISSING] nep" in lines[1] and "no CALORINE_NEP_COMMAND" in lines[1]
    assert "[MISSING] gpumd" in lines[2] and "molecular dynamics" in lines[2]

    monkeypatch.setenv("CALORINE_NEP_COMMAND", "/opt/GPUMD/src/nep")
    monkeypatch.setattr("shutil.which", lambda command: command if "nep" in command else None)
    found = nep_module.nep_status()
    assert "[OK]      nep -> /opt/GPUMD/src/nep" in found[1]
    assert "[MISSING] gpumd" in found[2]
    # The variable names are calorine's own, not this package's.
    assert {v for v, _ in nep_module.NEP_COMMAND_VARIABLES.values()} == {
        "CALORINE_NEP_COMMAND", "CALORINE_GPUMD_COMMAND"
    }


# ---------------------------------------------------------------------------
# Routing in load_model
# ---------------------------------------------------------------------------


def test_load_model_routes_a_nep_file_to_calorine_and_not_to_mace(tmp_path):
    """The bug this fixes: ``load_model``'s "a path that exists" branch sent
    every existing path to MACECalculator, so a nep.txt failed with an error
    about MACE. Recognised by the header's own first token, not the
    filename, since a trained model is routinely not called nep.txt."""
    pytest.importorskip("calorine")
    from doped_spectra.backends.mlip import _is_nep_model, load_model

    path = _nep_txt(tmp_path, "nep4_zbl", name="CdTe_vacancy_0.txt")
    assert _is_nep_model(path)
    # A MACE checkpoint is binary and fails the same check on its first bytes.
    mace_like = tmp_path / "fine-tuned.model"
    mace_like.write_bytes(b"PK\x03\x04 not a nep model")
    assert not _is_nep_model(mace_like)

    calculator, record = load_model(str(path))
    assert type(calculator).__name__ == "CPUNEP"
    assert record["engine"] == "nep" and record["model_type"] == "potential"
    assert record["weights_sha256"] != "not recorded: a factory"
    assert "double" in record["dtype"]


# ---------------------------------------------------------------------------
# Whole-cell force constants, and the --backend nep mode source (phase 2)
# ---------------------------------------------------------------------------


def _exact(tmp_path, size=3, stiff=3.0):
    """A spring network, its exact force constants, and a provider that is
    exactly that model -- so every number below has a known answer."""
    pytest.importorskip("phonopy")
    from _harmonic import HarmonicCalculator
    from test_hessian import _cubic, _neighbour, _springs

    structure = _cubic(size)
    fc = _springs(structure, (0, _neighbour(structure, 0, [1, 0, 0])), stiff)
    return structure, fc, AseForceProvider(HarmonicCalculator(structure, fc))


def test_the_whole_cell_force_constants_are_the_exact_ones(tmp_path):
    """6N central differences on an exactly harmonic provider return that
    model's own force constants, so the routine adds no error of its own."""
    from doped_spectra.backends.nep import whole_cell_force_constants

    structure, fc, provider = _exact(tmp_path)
    computed, record = whole_cell_force_constants(provider, structure, restore_sum_rule=False)

    assert computed.shape == (len(structure), len(structure), 3, 3)
    assert np.abs(computed - fc).max() < 1e-9
    assert record["n_force_calls"] == 6 * len(structure)
    assert record["displacement_ang"] == 0.01 and record["symmetrized"] is True
    # A conservative model is already symmetric and already obeys the sum
    # rule; both are measured before anything is imposed, and both are zero.
    assert record["largest_asymmetry_ev_per_ang2"] < 1e-9
    assert record["acoustic_sum_rule_residual_before_ev_per_ang2"] < 1e-9
    assert "acoustic_sum_rule" not in record

    restored = whole_cell_force_constants(provider, structure)[1]
    assert restored["acoustic_sum_rule"]["residual_ev_per_ang2_max"] < 1e-9

    with pytest.raises(ValueError, match="distance must be positive"):
        whole_cell_force_constants(provider, structure, distance=0.0)


def test_the_adapter_reuses_one_working_cell_and_rebuilds_on_a_new_one(tmp_path):
    """The performance contract, as a correctness test: the same species and
    cell reuse one Atoms with the calculator attached (re-attaching it makes
    an ASE calculator rebuild its state, and CPUNEP its whole C++ object,
    which cost two orders of magnitude over 6N calls); a different cell does
    not reuse it."""
    structure, _, provider = _exact(tmp_path)
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    first = provider._working(atoms)
    moved = atoms.copy()
    moved.positions[0, 0] += 0.02
    second = provider._working(moved)
    assert first is second
    assert second.get_positions()[0, 0] == pytest.approx(atoms.get_positions()[0, 0] + 0.02)

    bigger = atoms.copy()
    bigger.set_cell(np.asarray(atoms.cell) * 1.05, scale_atoms=True)
    assert provider._working(bigger) is not first


def test_backend_nep_modes_are_the_dft_modes_when_the_model_is_exact(tmp_path):
    """``gamma_modes(backend="nep")`` on a directory takes that directory's
    cell and the model's force constants. With the model that produced the
    DFT rows, the two routes agree."""
    from doped_spectra import ir
    from _harmonic import write_harmonic_displacements

    structure, fc, provider = _exact(tmp_path)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)

    nep_freqs, nep_vectors, provenance = ir.gamma_modes(out, backend="nep", provider=provider)
    assert provenance["mode_source"] == "nep" and provenance["backend"] == "nep"
    assert provenance["nep"]["n_atoms"] == len(structure)
    assert str(out) in provenance["nep"]["cell_from"]

    reference = ir._phonon_with_force_constants(structure, fc)
    from doped_spectra.phonons import gamma_eigendisplacements

    exact_freqs, _ = gamma_eigendisplacements(reference)
    assert np.sort(nep_freqs) == pytest.approx(np.sort(exact_freqs), abs=1e-3)
    assert nep_vectors.shape == (3 * len(structure), len(structure), 3)


def test_backend_nep_refuses_a_filler_and_a_missing_model(tmp_path):
    """A filler and this backend are alternatives: one completes what DFT
    left out, the other replaces all of it."""
    from doped_spectra import ir
    from doped_spectra.hessian import MLIPFiller

    structure, fc, provider = _exact(tmp_path)
    with pytest.raises(ValueError, match="alternatives, not a pair"):
        ir.nep_phonon(None, provider, structure=structure, fill=MLIPFiller(provider.calculator))
    with pytest.raises(ValueError, match="needs a force provider"):
        ir.nep_phonon(None, None, structure=structure)
    with pytest.raises(ValueError, match="either a directory .* or an explicit structure"):
        ir.nep_phonon(None, provider)
    # "clamped" is the default filler and means nothing was asked for.
    ir.nep_phonon(None, provider, structure=structure, fill="clamped")


def _lepsilon_with_eps_ion(born, epsilon, eps_ion) -> str:
    """``test_ir._fake_lepsilon_vasprun`` plus the ``epsilon_ion`` a VASP
    second-derivative run also prints -- what the eps_ion rebuild needs
    something to compare against."""
    from test_ir import _fake_lepsilon_vasprun

    text = _fake_lepsilon_vasprun(born, epsilon)
    block = ['<varray name="epsilon_ion">']
    block += [f"<v> {r[0]:.8f} {r[1]:.8f} {r[2]:.8f} </v>" for r in eps_ion]
    block.append("</varray>")
    return text.replace("</calculation>", "\n".join(block) + "\n</calculation>")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_spectrum_is_the_same_object_with_born_charges_still_from_dft(tmp_path):
    """``--backend nep`` changes where the force constants come from and
    nothing else: the Born charges are still the directory's DFT ones, and
    the result is the same Spectrum every other route returns."""
    from doped_spectra import ir
    from _harmonic import write_harmonic_displacements

    structure, fc, provider = _exact(tmp_path)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)
    born = np.zeros((len(structure), 3, 3))
    born[0] = 2.0 * np.eye(3)
    born[1] = -2.0 * np.eye(3)
    (out / "born_charges").mkdir(parents=True, exist_ok=True)
    from test_ir import _fake_lepsilon_vasprun

    (out / "born_charges" / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, 7.0 * np.eye(3))
    )

    spectrum = ir.gamma_point_ir_spectrum(out, backend="nep", provider=provider)
    assert type(spectrum).__name__ == "Spectrum"
    assert spectrum.metadata["mode_source"] == "nep"
    assert spectrum.metadata["epsilon_electronic"][0][0] == pytest.approx(7.0)
    # Not a key that says the Born charges came from the model: they did not.
    assert spectrum.metadata["nep"]["model"] is None  # a bare provider carries no record
    assert "nep" in spectrum.metadata and spectrum.metadata["nep"]["n_force_calls"] == 6 * len(structure)
    # No eps_ion in this directory, so the check says so rather than vanishing.
    assert "printed no eps_ion" in spectrum.metadata["eps_ion_check"]["status"]

    with pytest.raises(ValueError, match="nac=True needs force constants"):
        ir.gamma_point_ir_spectrum(out, backend="nep", provider=provider, nac=True)


def test_the_eps_ion_rebuild_measures_the_model_rather_than_refusing_it(tmp_path):
    """On a run that printed eps_ion, the rebuild from the model's modes and
    DFT's Born charges is the sharpest single check on the modes available,
    because eps_ion is dominated by the low-frequency IR-active ones.

    It is a measurement, not a gate: the exact model agrees, and a model
    20% too stiff is recorded and warned about rather than raising, because
    there the disagreement *is* the answer being sought."""
    import warnings as warnings_module

    from _harmonic import HarmonicCalculator
    from doped_spectra import ir
    from doped_spectra.phonons import gamma_eigendisplacements

    structure, fc, provider = _exact(tmp_path)
    born = np.zeros((len(structure), 3, 3))
    born[0], born[1] = 2.0 * np.eye(3), -2.0 * np.eye(3)

    freqs, vectors = gamma_eigendisplacements(ir._phonon_with_force_constants(structure, fc))
    eps_ion = ir.ionic_dielectric_tensor(freqs, vectors, born, structure.volume)

    # A directory that printed eps_ion but is not one of the three IR
    # layouts, so the cell is given explicitly -- which is what ``structure=``
    # is for.
    run = tmp_path / "dfpt_like"
    (run / "born_charges").mkdir(parents=True)
    lepsilon = _lepsilon_with_eps_ion(born, 7.0 * np.eye(3), eps_ion)
    # eps_ion is read from the run's own vasprun.xml, the Born charges from
    # born_charges/ -- this layout is not a DFPT directory, so both are given.
    (run / "vasprun.xml").write_text(lepsilon)
    (run / "born_charges" / "vasprun.xml").write_text(lepsilon)

    with warnings_module.catch_warnings():
        warnings_module.simplefilter("ignore")
        exact = ir.gamma_point_ir_spectrum(run, backend="nep", provider=provider,
                                           structure=structure)
    check = exact.metadata["eps_ion_check"]
    assert check["status"] == "passed", check
    assert "the nep modes against this run's own DFT eps_ion" in check["measures"]

    stiffer = AseForceProvider(HarmonicCalculator(structure, fc * 1.2))
    with pytest.warns(UserWarning):
        wrong = ir.gamma_point_ir_spectrum(run, backend="nep", provider=stiffer,
                                           structure=structure)
    assert wrong.metadata["eps_ion_check"]["status"].startswith("failed: the nep modes disagree")


# ---------------------------------------------------------------------------
# Raman from a tensor provider (phase 2)
# ---------------------------------------------------------------------------


class _BondModelProvider:
    """A ``TensorProvider`` over the bond-polarisability model the Raman
    tests already use: chi = eps(structure) - I, with a known answer, so the
    provider route can be checked against the VASP route's own maths rather
    than against itself."""

    provides = ("susceptibility",)

    def __init__(self, model, scale: float = 1.0):
        self.model = model
        self.scale = scale
        self.record = {"name": "bond-polarisability", "engine": "test"}

    def susceptibility(self, atoms):
        from pymatgen.io.ase import AseAtomsAdaptor

        structure = AseAtomsAdaptor.get_structure(atoms)
        return self.scale * (self.model.epsilon(structure) - np.eye(3))


def test_raman_from_a_provider_is_the_vasp_route_with_eps_from_the_model(tmp_path):
    """The provider path and the directory path differ only in where eps
    comes from, so given the same eps they agree exactly: same modes, same
    activity tensors, same scalar average, same Spectrum."""
    pytest.importorskip("phonopy")
    from test_atomic_raman import _model, _primitive, _springs

    from doped_spectra import ir, raman
    from doped_spectra.phonons import gamma_eigendisplacements

    structure = _primitive()
    model = _model(structure)
    provider = _BondModelProvider(model)

    phonon = ir._phonon_with_force_constants(structure, _springs(structure))
    freqs, vectors = gamma_eigendisplacements(phonon)

    spectrum = raman.tensor_raman_spectrum(structure, freqs, vectors, provider)
    assert spectrum.kind == "raman" and spectrum.units == "cm-1" and spectrum.is_stick
    assert spectrum.metadata["epsilon_source"] == "tensor_provider"
    assert spectrum.metadata["tensor_provider"]["model"]["name"] == "bond-polarisability"
    response = spectrum.metadata["tensor_provider"]["response"]
    assert response["rank"] == 2 and response["units"] == "dimensionless" and response["validated"] is False
    assert response["normalisation"].startswith("provider-defined")
    assert len(spectrum.positions) == len(spectrum.metadata["mode_indices"]) > 0

    # The same numbers through raman.py's own array layer, with eps handed in
    # from the same model: the only thing the provider route changes.
    sets = raman.generate_raman_displacements(structure, freqs, vectors)
    from doped_spectra._vendored.spectroscopy import raman as vendored

    for i, j in enumerate(spectrum.metadata["mode_indices"]):
        entry = sets[j]
        eps = [np.eye(3) + (model.epsilon(s) - np.eye(3)) for s in entry["structures"]]
        tensor = vendored.calculate_raman_activity_tensor(
            eps, list(entry["q_steps"]), structure.volume, "finite_difference"
        )
        assert spectrum.intensities[i] == pytest.approx(
            vendored.scalar_average_raman_activity_tensor(tensor), rel=1e-10
        )


def _modes_of(structure):
    from test_atomic_raman import _springs

    from doped_spectra import ir
    from doped_spectra.phonons import gamma_eigendisplacements

    return gamma_eigendisplacements(ir._phonon_with_force_constants(structure, _springs(structure)))


def _strained_primitive():
    """Primitive CdTe with an orthorhombic strain of 2% and 4%: the three
    optical modes of the cubic cell (one T2 manifold) split to about 132,
    135 and 138 cm^-1 in this spring model, so a 1 cm^-1 window can hold
    exactly one of them."""
    from pymatgen.core import Lattice, Structure
    from test_atomic_raman import _primitive

    cubic = _primitive()
    return Structure(Lattice(cubic.lattice.matrix @ np.diag([1.0, 1.02, 1.04])), cubic.species, cubic.frac_coords)


def test_raman_scales_with_the_models_susceptibility_and_keeps_the_filters(tmp_path):
    """Intensity goes as (d chi / dQ)^2, so a model 10% stronger is 21%
    brighter; and a frequency filter still selects modes, since a cheap
    model is a reason to afford more of them, not to stop recording which.
    On a nondegenerate cell, so that the window can actually remove modes."""
    pytest.importorskip("phonopy")
    from test_atomic_raman import _model

    from doped_spectra import raman

    structure = _strained_primitive()
    model = _model(structure)
    freqs, vectors = _modes_of(structure)
    optical = np.sort(freqs[freqs > 1.0])
    assert len(optical) == 3 and np.min(np.diff(optical)) > 2.0  # nondegenerate, by construction

    base = raman.tensor_raman_spectrum(structure, freqs, vectors, _BondModelProvider(model))
    stronger = raman.tensor_raman_spectrum(
        structure, freqs, vectors, _BondModelProvider(model, scale=1.1)
    )
    assert stronger.intensities == pytest.approx(base.intensities * 1.1**2, rel=1e-8)

    highest = float(np.max(freqs))
    filtered = raman.tensor_raman_spectrum(
        structure, freqs, vectors, _BondModelProvider(model),
        mode_filter=lambda j, f: f > highest - 1.0,
        mode_filter_description="within 1 cm^-1 of the highest mode",
    )
    # The default filter is f > 0, which also keeps an acoustic mode whose
    # numerical zero came out positive; the three optical modes are what
    # the window acts on.
    assert int(np.sum(base.positions > 1.0)) == 3
    assert len(filtered.metadata["mode_indices"]) == 1
    assert filtered.positions[0] == pytest.approx(highest)
    assert filtered.metadata["mode_filter_description"] == "within 1 cm^-1 of the highest mode"
    # The kept mode's intensity is the same number either way: filtering
    # selects, it does not rescale.
    kept = base.metadata["mode_indices"].index(filtered.metadata["mode_indices"][0])
    assert filtered.intensities[0] == pytest.approx(base.intensities[kept], rel=1e-10)


def test_a_window_on_a_degenerate_manifold_keeps_all_of_it(tmp_path):
    """The cubic cell's three optical modes are one T2 manifold, degenerate
    to numerical precision. A window around that frequency keeps all three:
    a degenerate set is one line, and dropping some of its members by index
    would make the line's intensity depend on an arbitrary basis choice.
    The summed intensity is basis-independent, so it is the same whichever
    eigenvectors the solver returned."""
    pytest.importorskip("phonopy")
    from test_atomic_raman import _model, _primitive

    from doped_spectra import raman

    structure = _primitive()
    model = _model(structure)
    freqs, vectors = _modes_of(structure)
    optical = freqs[freqs > 1.0]
    assert len(optical) == 3 and np.ptp(optical) < 1e-6

    highest = float(np.max(freqs))
    windowed = raman.tensor_raman_spectrum(
        structure, freqs, vectors, _BondModelProvider(model), mode_filter=lambda j, f: f > highest - 1.0,
    )
    every = raman.tensor_raman_spectrum(structure, freqs, vectors, _BondModelProvider(model))
    assert len(windowed.metadata["mode_indices"]) == 3
    optical_part = every.intensities[every.positions > 1.0]
    assert windowed.intensities.sum() == pytest.approx(optical_part.sum(), rel=1e-10)


def test_a_rank1_model_is_refused_for_raman():
    """A dipole model predicts the cell dipole, not the susceptibility, so
    it is refused rather than quietly misused."""
    from doped_spectra import raman

    class Rank1:
        provides = ("dipole",)

    with pytest.raises(ValueError, match="Raman needs 'susceptibility'"):
        raman.tensor_raman_spectrum(None, np.zeros(3), np.zeros((3, 1, 3)), Rank1())


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spec_ir_parse_backend_nep(tmp_path, capsys):
    """``spec ir parse --backend nep --model ...`` on a real IR directory:
    the modes come from the model, the Born charges from the directory, and
    the flags that make no sense together are refused."""
    pytest.importorskip("phonopy")
    import json

    import _harmonic
    from _harmonic import write_harmonic_displacements
    from test_ir import _fake_lepsilon_vasprun

    from doped_spectra import cli

    structure, fc, _ = _exact(tmp_path)
    out = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, out, 3.1, structure[0].frac_coords)
    born = np.zeros((len(structure), 3, 3))
    born[0], born[1] = 2.0 * np.eye(3), -2.0 * np.eye(3)
    (out / "born_charges").mkdir(parents=True, exist_ok=True)
    (out / "born_charges" / "vasprun.xml").write_text(
        _fake_lepsilon_vasprun(born, 7.0 * np.eye(3))
    )
    _harmonic.FACTORY_MODEL.update(structure=structure, force_constants=fc)

    spectrum = tmp_path / "nep_ir.json"
    model = ["--model", "_harmonic:harmonic_factory"]
    assert cli.main(["ir", "parse", "--dir", str(out), "--backend", "nep", *model,
                     "--output", str(spectrum)]) == 0
    capsys.readouterr()
    metadata = json.loads(spectrum.read_text())["metadata"]
    assert metadata["mode_source"] == "nep" and metadata["backend"] == "nep"
    assert metadata["nep"]["n_force_calls"] == 6 * len(structure)
    assert metadata["nep"]["model"]["name"] == "_harmonic:harmonic_factory"
    # Born charges came from the directory, not the model.
    assert metadata["epsilon_electronic"][0][0] == pytest.approx(7.0)

    assert cli.main(["ir", "parse", "--dir", str(out), "--backend", "nep"]) == 2
    assert "--backend nep needs --model" in capsys.readouterr().err
    assert cli.main(["ir", "parse", "--dir", str(out), *model]) == 2
    assert "--model belongs to --fill mlip or --backend nep" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spec_raman_parse_backend_nep(tmp_path, capsys, monkeypatch):
    """``spec raman parse --backend nep --ir-dir ... --tensor-model ...``:
    the modes from the IR calculation, eps from the rank-2 model, and no
    LEPSILON run anywhere. The evaluator is stubbed because a real rank-2
    model is a trained file this repo does not and should not carry; what is
    under test is the wiring, the refusals and the filter."""
    pytest.importorskip("phonopy")
    pytest.importorskip("calorine")
    import json

    from _harmonic import write_harmonic_displacements
    from pymatgen.io.ase import AseAtomsAdaptor

    from doped_spectra import cli

    structure, fc, _ = _exact(tmp_path)
    ir_dir = tmp_path / "ir"
    write_harmonic_displacements(structure, fc, ir_dir, 3.1, structure[0].frac_coords)
    species = tuple(sorted({site.specie.symbol for site in structure}))
    chi_model = _nep_txt(tmp_path, "nep4_polarizability", species=species, name="chi.txt")

    # A susceptibility that actually depends on where the atoms are, so the
    # central difference is not trivially zero: isotropic, plus a term linear
    # in every atom's distance from the cell origin.
    def fake_polarizability(atoms, model_filename=None, **_):
        spread = float(np.linalg.norm(atoms.get_positions(), axis=1).sum())
        return len(atoms) * (np.eye(3) * (2.0 + 0.001 * spread))

    monkeypatch.setattr("calorine.nep.get_polarizability", fake_polarizability)

    out = tmp_path / "raman.json"
    assert cli.main(["raman", "parse", "--backend", "nep", "--ir-dir", str(ir_dir),
                     "--tensor-model", str(chi_model), "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "eps from chi.txt (polarizability" in printed
    assert "modes from partial_hessian" in printed

    metadata = json.loads(out.read_text())["metadata"]
    assert metadata["technique"] == "Raman" and metadata["backend"] == "nep"
    assert metadata["epsilon_source"] == "tensor_provider"
    assert metadata["tensor_provider"]["model"]["model_type"] == "polarizability"
    assert metadata["mode_source"] == "partial_hessian"  # modes still DFT's
    n_all = len(metadata["mode_indices"])
    assert n_all > 0

    # The frequency filter is the same one 'spec raman setup' builds.
    filtered = tmp_path / "raman_filtered.json"
    assert cli.main(["raman", "parse", "--backend", "nep", "--ir-dir", str(ir_dir),
                     "--tensor-model", str(chi_model), "--freq-min", "1e6",
                     "--output", str(filtered)]) == 0
    capsys.readouterr()
    assert len(json.loads(filtered.read_text())["metadata"]["mode_indices"]) == 0

    # Refusals: what this route replaces, and what it still needs.
    for argv, message in (
        (["raman", "parse", "--backend", "nep", "--ir-dir", str(ir_dir)],
         "needs --tensor-model"),
        (["raman", "parse", "--backend", "nep", "--tensor-model", str(chi_model)],
         "needs --ir-dir"),
        (["raman", "parse", "--backend", "nep", "--ir-dir", str(ir_dir),
          "--tensor-model", str(chi_model), "--projection"],
         "--projection and --bulk-tensors describe the atoms a DFT eps run did not cover"),
        (["raman", "parse", "--ir-dir", str(ir_dir), "--tensor-model", str(chi_model)],
         "--tensor-model belongs to --backend nep"),
    ):
        assert cli.main(argv) == 2, argv
        assert message in capsys.readouterr().err, argv
