"""Delta-SCF on VASP (``dscf.py``): the FERWE/FERDO writer and its
refusals, the staged setup, and a parse that must refuse a run which left
the constrained state.

No VASP here. The OUTCAR reader is tested on the real fixtures of
``tests/data``; the Delta-SCF runs themselves are written by ``_Fake``
below in the format of those fixtures, with energies from two quadratic
surfaces so that the model's numbers are known. Nothing in this file has
seen a constrained-occupation run of VASP 6.6.0: that is the pilot of the
brief's P3a.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

yaml = pytest.importorskip("yaml")

from doped_spectra import dscf  # noqa: E402
from doped_spectra._convergence import UnconvergedScfWarning  # noqa: E402

DATA = Path(__file__).parent / "data"

NBANDS = 12
# Up: bands 1-6 full. Down: bands 1-5 full. NELECT = 11, moment 1.
GROUND = dscf.Occupations([1] * 6 + [0] * 6, [1] * 5 + [0] * 7)
EIGENVALUES = np.array([np.linspace(-5, 6, NBANDS), np.linspace(-5, 6, NBANDS) + 0.3])


def _structure() -> Structure:
    structure = Structure.from_spacegroup("Fd-3m", Lattice.cubic(3.57), ["C"], [[0, 0, 0]])
    structure.remove_sites([0])
    return structure


def _outcar_text(structure, steps, *, nbands=NBANDS, ispin=2, nelect=11.0, nelm=60, scf_steps=8, converged=True):
    """An OUTCAR with what ``read_outcar_run`` and ``_convergence`` read.
    ``steps``: dicts with energy, eigenvalues (nspin, nbands), occupations
    (nspin, nbands), positions and forces."""
    lines = [
        " INCAR:", f"   NBANDS = {nbands + 100}",  # the echo of the INCAR is not what VASP used
        f"   k-points           NKPTS =      1   k-points in BZ     NKDIM =      1   number of bands    NBANDS= {nbands:6d}",
        f"   number of dos      NEDOS =    301   number of ions     NIONS = {len(structure):6d}",
        f"   ISPIN  =      {ispin}    spin polarized calculation?",
        f"   NELM   =    {nelm};   NELMIN=  2; NELMDL= -5     # of ELM steps",
        "   EDIFF  = 0.1E-05   stopping-criterion for ELM",
        f"   NELECT =      {nelect:.4f}    total number of electrons",
    ]
    for index, step in enumerate(steps, start=1):
        for scf in range(1, scf_steps + 1):
            lines += [f"--------------------------------------- Iteration {index:6d}({scf:4d})  ---------------------------------------",
                      " total energy-change (2. order) :-0.1000000E-07  (-0.1000000E-07)"]
        lines.append("------------------------ aborting loop because EDIFF is reached ----------------------------------------"
                     if converged else
                     "------------------------ aborting loop EDIFF was not reached (unconverged)  ----------------------------")
        lines.append(" E-fermi :   0.0000     XC(G=0):  -8.5906     alpha+bet : -7.4390")
        for spin in range(ispin):
            lines += ["", f" spin component {spin + 1}", ""] if ispin == 2 else [""]
            lines += [" k-point     1 :       0.0000    0.0000    0.0000", "  band No.  band energies     occupation "]
            lines += [f"  {band + 1:5d}  {energy:11.4f}  {occ:11.5f}"
                      for band, (energy, occ) in enumerate(zip(step["eigenvalues"][spin], step["occupations"][spin]))]
            lines.append("")
        lines += [" POSITION                                       TOTAL-FORCE (eV/Angst)",
                  " -----------------------------------------------------------------------------------"]
        lines += [" ".join(f"{x:12.5f}" for x in (*position, *force))
                  for position, force in zip(step["positions"], step["forces"])]
        lines += [" -----------------------------------------------------------------------------------",
                  "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
                  "  ---------------------------------------------------",
                  f"  free  energy   TOTEN  =  {step['energy']:16.8f} eV", "",
                  f"  energy  without entropy= {step['energy']:16.8f}  energy(sigma->0) = {step['energy']:16.8f}", ""]
    return "\n".join(lines) + "\n"


def _procar_text(weights):
    """A PROCAR (LORBIT = 11) with ``weights`` (nspin, nbands, nions) in
    the s column."""
    nspin, nbands, nions = weights.shape
    orbitals = "s py pz px dxy dyz dz2 dxz x2-y2".split()
    lines = ["PROCAR lm decomposed"]
    for spin in range(nspin):
        lines += [f"# of k-points:    1         # of bands:  {nbands:4d}         # of ions:  {nions:4d}", "",
                  " k-point     1 :    0.00000000 0.00000000 0.00000000     weight = 1.00000000", ""]
        for band in range(nbands):
            lines += [f"band {band + 1:5d} # energy   -1.00000000 # occ.  1.00000000", "",
                      "ion " + " ".join(f"{name:>6}" for name in orbitals) + "    tot"]
            for ion in range(nions):
                row = [weights[spin, band, ion]] + [0.0] * (len(orbitals) - 1)
                lines.append(f"{ion + 1:5d} " + " ".join(f"{x:6.3f}" for x in row) + f" {sum(row):6.3f}")
            total = weights[spin, band].sum()
            lines += ["tot   " + " ".join(f"{x:6.3f}" for x in [total] + [0.0] * (len(orbitals) - 1)) + f" {total:6.3f}", ""]
    return "\n".join(lines) + "\n"


class _Fake:
    """A ground-state run and, stage by stage, the outputs VASP would
    leave, on two quadratic surfaces: E_g = k_g x^2 / 2 and
    E_e = e0 + k_e (x - 1)^2 / 2 along the line between the geometries."""

    k_g, k_e, e0 = 0.4, 0.6, 2.0

    def __init__(self, tmp_path: Path):
        self.root = tmp_path / "dscf"
        self.ground_dir = tmp_path / "ground"
        self.ground_dir.mkdir()
        self.ground_structure = _structure()
        rng = np.random.default_rng(0)
        self.step = rng.normal(scale=0.03, size=(len(self.ground_structure), 3))
        self.excited_structure = self.ground_structure.copy()
        for i, vector in enumerate(self.step):
            self.excited_structure.translate_sites([i], vector, frac_coords=False, to_unit_cell=False)
        self.excited = GROUND.excite("down", 5, 6)
        Incar({"ENCUT": 400, "ISPIN": 2, "ISMEAR": 0, "SIGMA": 0.05, "NUPDOWN": 1, "EDIFF": 1e-6, "EDIFFG": -0.01,
               "NELECT": 11, "IBRION": 2, "NSW": 100, "ISYM": 0, "LDAUU": [4, 0]}).write_file(self.ground_dir / "INCAR")
        Kpoints.gamma_automatic((1, 1, 1)).write_file(self.ground_dir / "KPOINTS")
        Poscar(self.ground_structure).write_file(self.ground_dir / "CONTCAR")
        (self.ground_dir / "WAVECAR").write_bytes(b"ground orbitals")
        self.write(self.ground_dir, [self.point(0.0, GROUND)])

    def energy(self, x: float, occupations) -> float:
        if occupations is GROUND:
            return 0.5 * self.k_g * x**2
        return self.e0 + 0.5 * self.k_e * (x - 1) ** 2

    def point(self, x, occupations, eigenvalues=EIGENVALUES, energy=None) -> dict:
        structure = self.ground_structure if x == 0 else self.excited_structure
        occ = np.array([occupations.up[0], occupations.down[0]])
        return {"energy": self.energy(x, occupations) if energy is None else energy, "eigenvalues": eigenvalues,
                "occupations": occ, "positions": structure.cart_coords,
                "forces": np.full((len(structure), 3), 0.001)}

    def write(self, directory: Path, steps, **kwargs) -> None:
        (directory / "OUTCAR").write_text(_outcar_text(self.ground_structure, steps, **kwargs))

    def setup_excited(self, **kwargs) -> dict:
        return dscf.generate_dscf_excited(self.ground_dir, self.root, ("down", 5, 6), **kwargs)

    def run_excited(self, last_occupations=None, **kwargs) -> None:
        relax = self.root / "excited_relax"
        steps = [self.point(0.0, self.excited), self.point(1.0, self.excited)]
        if last_occupations is not None:
            steps[-1]["occupations"] = np.array([last_occupations.up[0], last_occupations.down[0]])
        self.write(relax, steps, **kwargs)
        Poscar(self.excited_structure).write_file(relax / "CONTCAR")
        (relax / "WAVECAR").write_bytes(b"excited orbitals")

    def run_statics(self, weights_ground=None, weights_excited=None, energies=None) -> None:
        energies = energies or {}
        for name, x, occupations in (("Ag", 0.0, GROUND), ("Ag_star", 0.0, self.excited),
                                     ("Ae_star", 1.0, self.excited), ("Ae", 1.0, GROUND)):
            self.write(self.root / name, [self.point(x, occupations, energy=energies.get(name))])
        nions = len(self.ground_structure)
        default = np.zeros((2, NBANDS, nions))
        default[..., 0] = 0.6
        default[..., 1] = 0.2
        for name, weights in (("Ag_star", weights_ground), ("Ae_star", weights_excited)):
            (self.root / name / "PROCAR").write_text(_procar_text(default if weights is None else weights))

    def through_statics(self, **kwargs) -> None:
        self.setup_excited()
        self.run_excited()
        dscf.generate_dscf_statics(self.root)
        self.run_statics(**kwargs)


@pytest.fixture
def fake(tmp_path) -> _Fake:
    return _Fake(tmp_path)


# ---------------------------------------------------------------------------
# Occupations and the FERWE / FERDO writer
# ---------------------------------------------------------------------------


def test_incar_tags_round_trip():
    excited = GROUND.excite("down", 5, 6)
    tags = excited.incar_tags()
    assert tags == {"FERWE": "6*1 6*0", "FERDO": "4*1 1*0 1*1 6*0"}
    back = dscf.Occupations.from_incar_tags(tags["FERWE"], tags["FERDO"], NBANDS)
    assert not back.differs_from(excited)
    assert back.electrons == 11 and back.moment == 1


def test_the_wiki_example_reads_back():
    """FERWE and FERDO of the VASP wiki's NV- example: 192 bands, one
    electron moved from spin-down band 126 to 127."""
    occupations = dscf.Occupations.from_incar_tags("128*1 64*0", "125*1 1*0 1*1 65*0", 192)
    ground = dscf.Occupations([1] * 128 + [0] * 64, [1] * 126 + [0] * 66)
    assert occupations.differs_from(ground) == [("down", 1, 126), ("down", 1, 127)]
    assert not ground.excite("down", 126, 127).differs_from(occupations)


def test_tags_cover_every_kpoint_band_index_fastest():
    occupations = dscf.Occupations([[1, 1, 0], [1, 0, 1]], [[1, 0, 0], [1, 0, 0]])
    assert occupations.incar_tags()["FERWE"] == "2*1 1*0 1*1 1*0 1*1"
    back = dscf.Occupations.from_incar_tags("2*1 1*0 1*1 1*0 1*1", "1 0 0 1 0 0", 3)
    assert back.nkpts == 2 and not back.differs_from(occupations)
    with pytest.raises(ValueError, match="not a multiple of NBANDS"):
        dscf.Occupations.from_incar_tags("5*1", "5*1", 3)


def test_occupations_from_a_file(tmp_path):
    path = tmp_path / "occupations"
    path.write_text("ISMEAR = -2\nFERWE = 6*1 6*0  # up\nFERDO = 4*1 1*0 1*1 6*0\n")
    assert not dscf.Occupations.from_file(path, NBANDS).differs_from(GROUND.excite("down", 5, 6))
    path.write_text("FERWE = 6*1 6*0\n")
    with pytest.raises(ValueError, match="no FERDO"):
        dscf.Occupations.from_file(path, NBANDS)


def test_excite_refusals():
    with pytest.raises(ValueError, match="not full"):
        GROUND.excite("down", 6, 7)
    with pytest.raises(ValueError, match="not empty"):
        GROUND.excite("up", 5, 6)
    with pytest.raises(ValueError, match="outside"):
        GROUND.excite("up", 6, 13)
    with pytest.raises(ValueError, match="between 0 and 1"):
        dscf.Occupations([2, 0], [1, 0])


def test_electron_count_and_spin_checks():
    excited = GROUND.excite("down", 5, 6)
    common = dict(nelect=11.0, ground_moment=1.0, nbands=NBANDS, nkpts=1)
    dscf.check_occupations(excited, **common)
    with pytest.raises(ValueError, match="hold 11 electrons .* NELECT = 12"):
        dscf.check_occupations(excited, **{**common, "nelect": 12.0})
    with pytest.raises(ValueError, match="1 k-point.* x 12 bands; the run has 1 x 16"):
        dscf.check_occupations(excited, **{**common, "nbands": 16})
    flipped = dscf.Occupations([1] * 5 + [0] * 7, [1] * 6 + [0] * 6)
    with pytest.raises(ValueError, match="spin flip"):
        dscf.check_occupations(flipped, **common)
    dscf.check_occupations(flipped, **common, allow_spin_flip=True)
    uneven = dscf.Occupations([[1, 1, 0], [1, 0, 0]], [[1, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="differs between k-points"):
        uneven.electrons


# ---------------------------------------------------------------------------
# Reading runs
# ---------------------------------------------------------------------------


def test_read_outcar_run_on_real_fixtures():
    run = dscf.read_outcar_run(DATA / "CdTe_sign_a0.99_ISPIN2_OUTCAR")
    assert (run.nbands, run.nkpts, run.nions, run.ispin, run.nelect) == (24, 29, 2, 2, 18.0)
    step = run.steps[0]
    assert step.energy == pytest.approx(-4.77315053)
    assert step.eigenvalues.shape == (2, 29, 24)
    assert step.eigenvalues[0, 0, 0] == pytest.approx(-8.8214)
    np.testing.assert_allclose(step.occupations.sum(axis=(0, 2)), 18.0)
    assert step.forces.shape == (2, 3)

    relaxation = dscf.read_outcar_run(DATA / "CdTe_elastic_IBRION6_ISPIN2_OUTCAR.gz")
    assert len(relaxation.steps) == 17
    assert all(step.occupations.shape == (2, relaxation.nkpts, 24) for step in relaxation.steps)

    with pytest.raises(ValueError, match="no completed ionic step"):
        dscf.read_outcar_run(DATA / "CdTe_vCd-2_dNELECT_head_OUTCAR")


def test_nbands_is_the_one_vasp_used_not_the_incar_echo(fake):
    run = dscf.read_outcar_run(fake.ground_dir / "OUTCAR")
    assert run.nbands == NBANDS


def test_ground_state_refuses_ispin1_and_fractional_occupations(fake, tmp_path):
    with pytest.raises(ValueError, match="ISPIN = 1"):
        dscf.read_ground_state(DATA / "CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR")
    with pytest.raises(ValueError, match="ISPIN = 1"):
        dscf.read_ground_state(DATA / "CdTe_bulk_IR" / "phonon_displacements" / "disp-001" / "vasprun.xml")
    smeared = fake.point(0.0, GROUND)
    smeared["occupations"] = smeared["occupations"].copy()
    smeared["occupations"][0, 5:7] = 0.5
    fake.write(fake.ground_dir, [smeared])
    with pytest.raises(ValueError, match="2 partially occupied"):
        dscf.read_ground_state(fake.ground_dir)
    with pytest.raises(FileNotFoundError):
        dscf.read_ground_state(tmp_path)


def test_ground_state_from_eigenval(tmp_path):
    lines = ["    7    7    1    2", "  0.1 0.1 0.1 0.1 0.5E-15", "  1.0E-04", "  CAR ", " unknown system",
             f"     11      1     {NBANDS}", "", "  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.1000000E+01"]
    lines += [f"  {band + 1:3d}  {EIGENVALUES[0, band]:12.6f}  {EIGENVALUES[1, band]:12.6f}  "
              f"{GROUND.up[0, band]:9.6f}  {GROUND.down[0, band]:9.6f}" for band in range(NBANDS)]
    (tmp_path / "EIGENVAL").write_text("\n".join(lines) + "\n")
    ground = dscf.read_ground_state(tmp_path)
    assert ground.nelect == 11
    assert not ground.occupations.differs_from(GROUND)
    np.testing.assert_allclose(ground.eigenvalues[:, 0], EIGENVALUES, atol=1e-6)


def test_resolve_excitation(fake):
    ground = dscf.read_ground_state(fake.ground_dir)
    assert dscf.resolve_excitation(ground, "homo-lumo:down") == ("down", 5, 6)
    assert dscf.resolve_excitation(ground, "HOMO-LUMO:up") == ("up", 6, 7)
    assert dscf.resolve_excitation(ground, ("Down", 4, 7)) == ("down", 4, 7)
    for bad in ("lumo", ("sideways", 1, 2), (1, 2)):
        with pytest.raises(ValueError):
            dscf.resolve_excitation(ground, bad)


def test_homo_lumo_is_refused_on_a_degenerate_level(fake):
    """The e levels of NV-: which of the two is meant is the user's call."""
    degenerate = EIGENVALUES.copy()
    degenerate[1, 6] = degenerate[1, 5]
    fake.write(fake.ground_dir, [fake.point(0.0, GROUND, eigenvalues=degenerate)])
    ground = dscf.read_ground_state(fake.ground_dir)
    with pytest.raises(ValueError, match=r"lowest empty level of spin down is degenerate: bands \[6, 7\]"):
        dscf.resolve_excitation(ground, "homo-lumo:down")
    assert dscf.resolve_excitation(ground, ("down", 5, 7)) == ("down", 5, 7)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def test_excited_stage_layout_and_incar(fake):
    out = fake.setup_excited(user_incar_settings={"NELM": 300})
    relax = fake.root / "excited_relax"
    text = (relax / "INCAR").read_text()
    incar = Incar.from_file(relax / "INCAR")
    assert "FERWE = 6*1 6*0\n" in text and "FERDO = 4*1 1*0 1*1 6*0\n" in text
    assert incar["ISMEAR"] == -2 and incar["NBANDS"] == NBANDS and incar["LDIAG"] is False
    assert incar["ALGO"] == "All" and incar["ISTART"] == 1 and incar["LWAVE"] is True
    assert incar["IBRION"] == 2 and incar["ISIF"] == 2 and incar["NELECT"] == 11
    assert "NUPDOWN" not in incar and "SIGMA" not in incar
    # Inherited from the ground state's INCAR, and the user's own tag.
    assert incar["ENCUT"] == 400 and incar["LDAUU"] == [4, 0] and incar["EDIFFG"] == -0.01 and incar["NELM"] == 300
    assert Structure.from_file(relax / "POSCAR").matches(fake.ground_structure)
    assert (relax / "WAVECAR").read_bytes() == b"ground orbitals"

    manifest = yaml.safe_load(out["manifest_path"].read_text())
    provenance = manifest["provenance"]
    assert provenance["excitation"]["changed"] == [["down", 1, 5], ["down", 1, 6]]
    assert provenance["excited_occupations"] == {"FERWE": "6*1 6*0", "FERDO": "4*1 1*0 1*1 6*0"}
    assert provenance["nbands"] == NBANDS and provenance["ground_moment"] == 1.0
    assert provenance["vasp_binary"] == "vasp_std" and provenance["spin_flip_allowed"] is False
    assert "copied from" in manifest["stages"]["excited"]["wavecar"]
    assert not (relax / "WAVECAR").is_symlink()  # the run overwrites it; the ground state's must survive


def test_a_missing_wavecar_is_said_in_the_manifest(fake):
    (fake.ground_dir / "WAVECAR").unlink()
    out = fake.setup_excited()
    manifest = yaml.safe_load(out["manifest_path"].read_text())
    assert manifest["stages"]["excited"]["wavecar"].startswith("NOT PRESENT")
    assert not (fake.root / "excited_relax" / "WAVECAR").exists()


def test_excited_stage_refusals(fake):
    with pytest.raises(ValueError, match="either excitation or occupations"):
        dscf.generate_dscf_excited(fake.ground_dir, fake.root)
    with pytest.raises(ValueError, match="algo must be one of"):
        fake.setup_excited(algo="Normal")
    for tag in ("NUPDOWN", "ISMEAR", "FERDO", "nbands"):
        with pytest.raises(ValueError, match="cannot be overridden"):
            fake.setup_excited(user_incar_settings={tag: 1})
    with pytest.raises(ValueError, match="ground state's: there is no excitation"):
        dscf.generate_dscf_excited(fake.ground_dir, fake.root, occupations=GROUND)
    flipped = dscf.Occupations([1] * 5 + [0] * 7, [1] * 6 + [0] * 6)
    with pytest.raises(ValueError, match="spin flip"):
        dscf.generate_dscf_excited(fake.ground_dir, fake.root, occupations=flipped)
    out = dscf.generate_dscf_excited(fake.ground_dir, fake.root, occupations=flipped, allow_spin_flip=True)
    assert yaml.safe_load(out["manifest_path"].read_text())["provenance"]["spin_flip_allowed"] is True


def test_a_kmesh_is_refused_for_an_excitation_named_by_bands(fake):
    Kpoints.gamma_automatic((2, 2, 2)).write_file(fake.ground_dir / "KPOINTS")
    with pytest.raises(ValueError, match="supported at Gamma only"):
        fake.setup_excited()


def test_an_unconverged_ground_state_is_refused(fake):
    fake.write(fake.ground_dir, [fake.point(0.0, GROUND)], scf_steps=60, converged=False)
    with pytest.raises(ValueError, match="NELM"):
        fake.setup_excited()


def test_incar_and_output_must_be_the_same_run(fake):
    fake.write(fake.ground_dir, [fake.point(0.0, GROUND)], nelect=12.0)
    with pytest.raises(ValueError):
        fake.setup_excited()


def test_statics_refuse_a_relaxation_that_lost_the_constraint(fake):
    """The 6.2.1 failure: the occupations fall back to the ground state's
    during the ionic relaxation, and the run finishes."""
    fake.setup_excited()
    with pytest.raises(FileNotFoundError, match="run the excited-state relaxation first"):
        dscf.generate_dscf_statics(fake.root)
    fake.run_excited(last_occupations=GROUND)
    with pytest.raises(dscf.DscfStateError, match=r"ionic step 2 of 2, band 5 \(spin down"):
        dscf.generate_dscf_statics(fake.root)


def test_statics_refuse_a_changed_nbands(fake):
    fake.setup_excited()
    fake.run_excited(nbands=16)
    with pytest.raises(ValueError, match="16"):
        dscf.generate_dscf_statics(fake.root)


def test_statics_layout(fake):
    fake.setup_excited()
    fake.run_excited()
    out = dscf.generate_dscf_statics(fake.root)
    assert [d.name for d in out["stage_dirs"]] == ["Ag", "Ag_star", "Ae_star", "Ae"]
    for name in ("Ag", "Ae"):
        incar = Incar.from_file(fake.root / name / "INCAR")
        assert incar["ISMEAR"] == 0 and incar["NUPDOWN"] == 1 and "FERWE" not in incar
        assert incar["NSW"] == 0 and incar["LORBIT"] == 11 and incar["NBANDS"] == NBANDS
    for name in ("Ag_star", "Ae_star"):
        incar = Incar.from_file(fake.root / name / "INCAR")
        assert incar["ISMEAR"] == -2 and incar["LDIAG"] is False and "NUPDOWN" not in incar
        assert incar["NSW"] == 0 and incar["LORBIT"] == 11
        assert "FERDO = 4*1 1*0 1*1 6*0" in (fake.root / name / "INCAR").read_text()
    for name, geometry, orbitals in (("Ag", fake.ground_structure, b"ground orbitals"),
                                     ("Ag_star", fake.ground_structure, b"ground orbitals"),
                                     ("Ae_star", fake.excited_structure, b"excited orbitals"),
                                     ("Ae", fake.excited_structure, b"ground orbitals")):
        written = Structure.from_file(fake.root / name / "POSCAR")
        np.testing.assert_allclose(written.frac_coords, geometry.frac_coords, atol=1e-9)
        assert (fake.root / name / "WAVECAR").read_bytes() == orbitals


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def test_parse_gives_the_four_points_and_the_model(fake):
    fake.through_statics()
    result = dscf.parse_dscf_calculation(fake.root, defect_frac_coords=[0, 0, 0], radius=2.0)
    model = result["model"]
    assert model["E_ZPL_eV"] == pytest.approx(fake.e0)
    assert model["E_FC_g_eV"] == pytest.approx(0.5 * fake.k_g)
    assert model["E_FC_e_eV"] == pytest.approx(0.5 * fake.k_e)
    assert model["E_abs_eV"] == pytest.approx(fake.e0 + 0.5 * fake.k_e)
    assert model["E_em_eV"] == pytest.approx(fake.e0 - 0.5 * fake.k_g)
    np.testing.assert_allclose(model["delta_R_vectors"], fake.step, atol=1e-6)
    assert result["four_points"].forces_Ae.shape == (len(fake.ground_structure), 3)

    checks = result["checks"]
    assert checks["excited_relax"]["occupations_kept_at_every_step"] is True
    assert checks["excited_relax"]["ionic_steps"] == 2
    assert checks["Ag_star"]["energy_minus_relaxation_eV"] == pytest.approx(0.0)
    assert checks["character"]["done"] is True
    assert all(o["similarity"] == pytest.approx(1.0) for o in checks["character"]["orbitals"])
    assert {(o["spin"], o["band"]) for o in checks["character"]["orbitals"]} == {("down", 5), ("down", 6)}
    # The excitation's own pair is expected; nothing else is out of place.
    ordering = checks["Ae_star"]["level_ordering"]
    assert ordering["expected_inversions"] == [
        {"spin": "down", "occupied_band": 6, "empty_band": 5, "eV": pytest.approx(1.0)}]
    assert ordering["flagged"] is False and checks["Ag"]["level_ordering"]["expected_inversions"] == []

    metadata = result["metadata"]
    assert metadata["excited_occupations"]["FERDO"] == "4*1 1*0 1*1 6*0"
    assert set(metadata["energies_eV"]) == {"Ag", "Ag_star", "Ae_star", "Ae"}
    assert metadata["ground_poscar_sha256"] != metadata["excited_poscar_sha256"]
    assert metadata["state_checks_overridden"] == [] and "scf_convergence" not in metadata


def test_parse_refuses_a_static_that_lost_the_occupation(fake):
    fake.through_statics()
    fake.write(fake.root / "Ae_star", [fake.point(1.0, GROUND)])
    with pytest.raises(dscf.DscfStateError, match="Ae_star: at ionic step 1 of 1, band 5"):
        dscf.parse_dscf_calculation(fake.root)


def test_parse_refuses_a_ground_point_with_another_moment(fake):
    fake.through_statics()
    high_spin = dscf.Occupations([1] * 7 + [0] * 5, [1] * 4 + [0] * 8)
    fake.write(fake.root / "Ae", [fake.point(1.0, high_spin, energy=0.2)])
    with pytest.raises(dscf.DscfStateError, match="Ae: 7 spin-up electrons"):
        dscf.parse_dscf_calculation(fake.root)


def test_parse_refuses_a_change_of_character_unless_told(fake):
    nions = len(_structure())
    localised = np.zeros((2, NBANDS, nions))
    localised[..., 0] = 0.8
    elsewhere = localised.copy()
    elsewhere[1, 5] = 0.0
    elsewhere[1, 5, 3] = 0.8  # the promoted electron's orbital moved to another atom
    fake.through_statics(weights_ground=localised, weights_excited=elsewhere)
    with pytest.raises(dscf.DscfStateError, match=r"Band 6 \(spin down\) changed character"):
        dscf.parse_dscf_calculation(fake.root)
    result = dscf.parse_dscf_calculation(fake.root, allow_state_mismatch=True)
    assert len(result["metadata"]["state_checks_overridden"]) == 1
    assert "changed character" in result["metadata"]["state_checks_overridden"][0]
    by_band = {o["band"]: o["similarity"] for o in result["checks"]["character"]["orbitals"]}
    assert by_band[5] == pytest.approx(1.0) and by_band[6] == pytest.approx(0.0)


def test_parse_refuses_a_missing_procar_unless_told(fake):
    fake.through_statics()
    (fake.root / "Ae_star" / "PROCAR").unlink()
    with pytest.raises(dscf.DscfStateError, match="No PROCAR in Ae_star"):
        dscf.parse_dscf_calculation(fake.root)
    result = dscf.parse_dscf_calculation(fake.root, allow_state_mismatch=True)
    assert result["checks"]["character"]["done"] is False


def test_parse_refuses_a_static_that_disagrees_with_the_relaxation(fake):
    fake.through_statics(energies={"Ag_star": fake.e0 + 0.5 * fake.k_e + 0.05})
    with pytest.raises(dscf.DscfStateError, match=r"Ag_star: the static is \+0.0500 eV from the relaxation's first"):
        dscf.parse_dscf_calculation(fake.root)


def test_parse_refuses_unconverged_scf_unless_told(fake):
    fake.through_statics()
    fake.write(fake.root / "Ag_star", [fake.point(0.0, fake.excited)], scf_steps=60, converged=False)
    with pytest.raises(ValueError, match="NELM"):
        dscf.parse_dscf_calculation(fake.root)
    with pytest.warns(UnconvergedScfWarning):
        result = dscf.parse_dscf_calculation(fake.root, allow_unconverged=True)
    assert result["metadata"]["scf_convergence"]["allow_unconverged"] is True


def test_parse_refuses_a_moved_geometry_and_half_given_region(fake):
    fake.through_statics()
    with pytest.raises(ValueError, match="together"):
        dscf.parse_dscf_calculation(fake.root, radius=3.0)
    Poscar(fake.ground_structure).write_file(fake.root / "Ae" / "POSCAR")
    with pytest.raises(ValueError, match="not the geometry the setup wrote"):
        dscf.parse_dscf_calculation(fake.root)


def test_an_unfinished_relaxation_is_refused(fake):
    fake.setup_excited(nsw=2)
    relax = fake.root / "excited_relax"
    steps = [fake.point(0.0, fake.excited), fake.point(1.0, fake.excited)]
    steps[-1]["forces"] = np.full((len(fake.ground_structure), 3), 0.2)
    fake.write(relax, steps)
    Poscar(fake.excited_structure).write_file(relax / "CONTCAR")
    with pytest.raises(ValueError, match="used all NSW = 2 steps"):
        dscf.generate_dscf_statics(fake.root)


def test_level_ordering_flags_crossings_and_stray_inversions(fake):
    crossed = EIGENVALUES.copy()
    crossed[1, 3], crossed[1, 4] = EIGENVALUES[1, 4], EIGENVALUES[1, 3]  # bands 4 and 5 crossed
    step = dscf.IonicStep(0.0, crossed[:, None, :], np.array([fake.excited.up, fake.excited.down]), None, None)
    ordering = dscf.level_ordering(step, {"up": [], "down": [5, 6]})
    assert ordering["out_of_order"]["down"] == [[4, 5]] and ordering["flagged"] is True
    # Band 4 now lies above the hole in band 5: an inversion the excitation did not ask for by name,
    # but the hole is a changed band, so it is listed as expected; a hole elsewhere is not.
    stray = np.array([fake.excited.up, fake.excited.down]).copy()
    stray[0, 0, 2], stray[0, 0, 6] = 0.0, 1.0
    step = dscf.IonicStep(0.0, EIGENVALUES[:, None, :], stray, None, None)
    ordering = dscf.level_ordering(step, {"up": [], "down": [5, 6]})
    assert {(i["occupied_band"], i["empty_band"]) for i in ordering["other_inversions"]} == {
        (4, 3), (5, 3), (6, 3), (7, 3)}
    assert ordering["flagged"] is True


def test_orbital_weights_reads_a_procar(tmp_path):
    weights = np.random.default_rng(3).uniform(0, 0.9, size=(2, 4, 3)).round(3)
    path = tmp_path / "PROCAR"
    path.write_text(_procar_text(weights))
    read = dscf.orbital_weights(path, {"up": [2], "down": [1, 4]})
    np.testing.assert_allclose(read[("up", 2)], weights[0, 1], atol=1e-9)
    np.testing.assert_allclose(read[("down", 4)], weights[1, 3], atol=1e-9)
    assert dscf.character_similarity([1, 0, 0], [0, 1, 0]) == 0.0
    assert dscf.character_similarity([1, 0, 5], [1, 0, 0], atoms=[0, 1]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# The reordering check
# ---------------------------------------------------------------------------


def _fake_wavecar(path: Path, nspin=2, nkpts=1, nbands=NBANDS, recl=None):
    """A file with the record layout ``reorder_wavecar`` assumes. Band
    ``b`` of spin ``s`` has eigenvalue ``10 s + b`` and a coefficient
    record filled with that number."""
    recl = recl or (4 + 3 * nbands) * 8
    records = [np.zeros(recl // 8), np.zeros(recl // 8)]
    records[0][:3] = recl, nspin, 45200
    records[1][:2] = nkpts, nbands
    for s in range(nspin):
        for _ in range(nkpts):
            header = np.zeros(recl // 8)
            header[0] = 7
            for b in range(nbands):
                header[4 + 3 * b: 7 + 3 * b] = 10 * s + b, 0.0, float(b < 5)
            records.append(header)
            records += [np.full(recl // 8, 10 * s + b) for b in range(nbands)]
    path.write_bytes(np.concatenate(records).astype("<f8").tobytes())
    return recl


def test_reorder_wavecar(tmp_path):
    recl = _fake_wavecar(tmp_path / "WAVECAR")
    order = np.tile(np.arange(NBANDS), (2, 1, 1))
    order[1, 0, [4, 5]] = 5, 4
    info = dscf.reorder_wavecar(tmp_path / "WAVECAR", tmp_path / "out", order)
    assert info["nbands"] == NBANDS and info["format_tag"] == 45200
    data = np.frombuffer((tmp_path / "out").read_bytes(), dtype="<f8").reshape(-1, recl // 8)
    source = np.frombuffer((tmp_path / "WAVECAR").read_bytes(), dtype="<f8").reshape(-1, recl // 8)
    np.testing.assert_array_equal(data[: 3 + NBANDS], source[: 3 + NBANDS])  # spin up untouched
    down = 2 + NBANDS + 1
    assert data[down, 4 + 3 * 4] == 15 and data[down, 4 + 3 * 5] == 14  # eigenvalues follow
    assert data[down, 6 + 3 * 4] == 0 and data[down, 6 + 3 * 5] == 1  # and occupations
    assert (data[down + 1 + 4] == 15).all() and (data[down + 1 + 5] == 14).all()  # and coefficients

    with pytest.raises(ValueError, match="permutation"):
        dscf.reorder_wavecar(tmp_path / "WAVECAR", tmp_path / "out", np.zeros((2, 1, NBANDS), dtype=int))
    (tmp_path / "short").write_bytes((tmp_path / "WAVECAR").read_bytes()[:-recl])
    with pytest.raises(ValueError, match="nothing is written"):
        dscf.reorder_wavecar(tmp_path / "short", tmp_path / "out", order)
    (tmp_path / "junk").write_bytes(b"\0" * 480)
    with pytest.raises(ValueError, match="does not look like a WAVECAR"):
        dscf.reorder_wavecar(tmp_path / "junk", tmp_path / "out", order)


def test_reordering_check_stage(fake):
    fake.through_statics()
    # In the relaxed excited state the promoted level (band 6) has dropped below the hole (band 5).
    crossed = EIGENVALUES.copy()
    crossed[1, 4], crossed[1, 5] = EIGENVALUES[1, 5], EIGENVALUES[1, 4]
    fake.write(fake.root / "Ae_star", [fake.point(1.0, fake.excited, eigenvalues=crossed)])
    _fake_wavecar(fake.root / "Ae_star" / "WAVECAR")
    out = dscf.generate_dscf_check(fake.root)
    np.testing.assert_array_equal(out["band_order"][1, 0, 3:7], [4, 6, 5, 7])
    incar = Incar.from_file(fake.root / "check" / "INCAR")
    assert incar["LDIAG"] is True and incar["ISMEAR"] == -2 and incar["NSW"] == 5
    # Sorted by eigenvalue, the excited state fills the lowest five down levels.
    assert "FERDO = 5*1 7*0" in (fake.root / "check" / "INCAR").read_text()
    manifest = yaml.safe_load((fake.root / "dscf_manifest.yaml").read_text())
    assert manifest["stages"]["check"]["wavecar"].startswith("reordered from")

    sorted_occ = dscf.Occupations([1] * 6 + [0] * 6, [1] * 5 + [0] * 7)
    reference = fake.energy(1.0, fake.excited)
    fake.write(fake.root / "check", [fake.point(1.0, sorted_occ, energy=reference)], scf_steps=3)
    result = dscf.parse_dscf_check(fake.root)
    assert result["passed"] is True and result["scf_steps_first_ionic_step"] == 3

    fake.write(fake.root / "check", [fake.point(1.0, sorted_occ, energy=reference - 0.3),
                                     fake.point(1.0, sorted_occ, energy=reference - 0.4)])
    result = dscf.parse_dscf_check(fake.root)
    assert result["passed"] is False and result["ionic_steps"] == 2
    assert result["energy_minus_Ae_star_eV"] == pytest.approx(-0.3)


# ---------------------------------------------------------------------------
# Hosts and functionals the workflow is not validated on
# ---------------------------------------------------------------------------


def _magnetization(moments_d) -> str:
    lines = ["", " magnetization (x)", "", "# of ion       s       p       d       tot",
             "------------------------------------------"]
    lines += [f"{i + 1:5d}       0.010   0.020  {d:6.3f}  {d + 0.03:6.3f}" for i, d in enumerate(moments_d)]
    lines += ["--------------------------------------------------", f"tot        0.0 0.0 {sum(moments_d):.3f} 0.0", ""]
    return "\n".join(lines)


def test_a_magnetic_host_is_refused_unless_allowed(fake):
    """High-spin Fe(II) in NFPP carries 3.7 mu_B in d; the carbons around
    NV- carry none there."""
    n = len(fake.ground_structure)
    outcar = fake.ground_dir / "OUTCAR"
    plain = outcar.read_text()
    outcar.write_text(plain + _magnetization([0.0] * n) + _magnetization([3.7, -3.7] + [0.02] * (n - 2)))
    moments = dscf.d_f_moments(fake.ground_dir, fake.ground_structure, {})
    assert moments["largest"] == pytest.approx(3.7) and moments["n_magnetic"] == 2 and "magnetization (x)" in moments["source"]
    with pytest.raises(ValueError, match=r"2 atoms carry a d or f moment of 0.5 mu_B or more \(largest 3.70.*many open"):
        fake.setup_excited()
    out = fake.setup_excited(allow_magnetic=True)
    record = yaml.safe_load(out["manifest_path"].read_text())["provenance"]["magnetic_host"]
    assert record["allowed"] is True and record["largest"] == pytest.approx(3.7)

    # A paramagnetic defect in a closed-shell host: small d moments, not refused, and nothing to allow.
    outcar.write_text(plain + _magnetization([0.3] * n))
    out = fake.setup_excited()
    assert yaml.safe_load(out["manifest_path"].read_text())["provenance"]["magnetic_host"]["allowed"] is False


def test_moments_fall_back_to_magmom_on_d_and_f_elements():
    structure = Structure(Lattice.cubic(4.0), ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    moments = dscf.d_f_moments(DATA / "nowhere", structure, {"MAGMOM": [4.0, 2.0]})
    assert moments["largest"] == 4.0 and moments["n_magnetic"] == 1 and "MAGMOM" in moments["source"]  # O is not counted
    assert dscf.d_f_moments(DATA / "nowhere", structure, {})["largest"] == 0.0


def test_a_hybrid_ground_state_is_kept_warned_about_and_recorded(fake):
    incar = Incar.from_file(fake.ground_dir / "INCAR")
    incar.update({"LHFCALC": True, "HFSCREEN": 0.2, "AEXX": 0.25})
    incar.write_file(fake.ground_dir / "INCAR")
    with pytest.warns(UserWarning, match="known to converge to wrong states"):
        out = fake.setup_excited()
    assert yaml.safe_load(out["manifest_path"].read_text())["provenance"]["hybrid_functional"] == [
        "LHFCALC", "HFSCREEN", "AEXX"]
    written = Incar.from_file(fake.root / "excited_relax" / "INCAR")
    assert written["LHFCALC"] is True and written["AEXX"] == 0.25
    # Never added: a semilocal ground state stays semilocal, and nothing is recorded.
    incar.pop("LHFCALC"), incar.pop("HFSCREEN"), incar.pop("AEXX")
    incar.write_file(fake.ground_dir / "INCAR")
    out = fake.setup_excited()
    assert yaml.safe_load(out["manifest_path"].read_text())["provenance"]["hybrid_functional"] is None
    assert "LHFCALC" not in Incar.from_file(fake.root / "excited_relax" / "INCAR")


def test_one_localised_moment_is_refused_with_its_own_reason(fake):
    """T-Nb2O5's small polaron: one Nb with 0.85 mu_B (BlueBEAR, 2026-11-18)."""
    n = len(fake.ground_structure)
    outcar = fake.ground_dir / "OUTCAR"
    outcar.write_text(outcar.read_text() + _magnetization([0.85] + [0.01] * (n - 1)))
    with pytest.raises(ValueError, match=r"1 atom carries .*a localised d or f electron"):
        fake.setup_excited()
