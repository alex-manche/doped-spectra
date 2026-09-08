"""The <S_z> normalisation criterion, as a test.

``scripts/nmr_sz_convention/`` prepares two hydrogen calculations that
settle how VASP normalises A_iso -- the question blocking
``paramagnetic.py``. The criterion those results are judged by lives
here rather than only in a print statement, so that:

- the analysis logic is verified **without** VASP, against synthetic
  outputs built to satisfy (and to violate) the criterion by
  construction;
- the real run, when it happens, is judged by exactly the code this
  suite already exercises -- point ``DOPED_SPEC_SZ_CONVENTION_DIR`` at
  the finished directory and the last test stops skipping.

The criterion itself: ``A`` halves between the one- and two-atom cells
while ``A * <S_z>`` stays put, both within tolerance. See
``scripts/nmr_sz_convention/README.md``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

# The canonical VASP-layout LHYPERFINE OUTCAR builder, reused from the
# hyperfine tests rather than copied a third time: it is the thing that
# encodes VASP's documented table format, and three copies would be
# three things to keep in step. (pytest puts tests/ on sys.path -- there
# is no tests/__init__.py -- so this is a plain sibling import.)
from test_nmr_hyperfine import _hyperfine_outcar

_SCRIPT_DIR = Path(__file__).parent.parent / "scripts" / "nmr_sz_convention"


def _load(name: str):
    """Import a module from ``scripts/`` by path -- it is a diagnostic
    tool, deliberately not part of the installed package, so there is
    nothing to import normally."""
    path = _SCRIPT_DIR / f"{name}.py"
    module_name = f"_sz_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution, not after: @dataclass resolves its
    # own annotations via sys.modules[cls.__module__].__dict__, so a
    # module that defines dataclasses cannot be exec'd unregistered
    # (AttributeError on None). Found by running it.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


analyse = _load("analyse")
generate_inputs = _load("generate_inputs")


# ---------------------------------------------------------------------------
# Synthetic finished calculations
# ---------------------------------------------------------------------------


def _write_case(
    directory: Path,
    *,
    n_atoms: int,
    a_tot: float,
    total_magnetisation: float,
    a_1c: float = 0.0,
) -> Path:
    """A finished hyperfine calculation with the given coupling and
    converged magnetisation. Every site gets the same values -- the real
    cells' atoms are equivalent by construction."""
    directory.mkdir(parents=True, exist_ok=True)
    contact = [(0.0, 0.0, a_tot - a_1c, a_1c, a_tot)] * n_atoms
    (directory / "OUTCAR").write_text(
        _hyperfine_outcar(
            ngyromag="42.577",
            ions_per_type=f"{n_atoms}",
            moments=[1.0] * n_atoms,
            total_magnetisation=total_magnetisation,
            contact_rows=contact,
            dipolar_rows=[(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)] * n_atoms,
            total_rows=[(a_tot, a_tot, a_tot, 0.0)] * n_atoms,
        )
    )
    return directory


def _pair(tmp_path: Path, a_one: float, a_two: float, **kwargs) -> tuple:
    one = _write_case(
        tmp_path / "one_h", n_atoms=1, a_tot=a_one, total_magnetisation=1.0, **kwargs
    )
    two = _write_case(
        tmp_path / "two_h", n_atoms=2, a_tot=a_two, total_magnetisation=2.0, **kwargs
    )
    return analyse.read_case(one), analyse.read_case(two)


# ---------------------------------------------------------------------------
# Reading a case
# ---------------------------------------------------------------------------


def test_s_z_comes_from_the_converged_magnetisation(tmp_path):
    """M = g_e * <S_z> * muB with g_e ~ 2, so <S_z> = M/2 -- and it is
    read from what the calculation *converged to*, not from the NUPDOWN
    that was asked for."""
    one, two = _pair(tmp_path, 1420.0, 710.0)

    assert one.s_z == pytest.approx(0.5)
    assert two.s_z == pytest.approx(1.0)
    assert one.n_atoms == 1 and two.n_atoms == 2


def test_a_zero_magnetisation_cell_is_refused_not_divided_by(tmp_path):
    """The antiferromagnetic trap: two H 10 A apart converge just as
    happily to M = 0, which would make <S_z> zero. Refuse, and name
    NUPDOWN."""
    _write_case(tmp_path / "afm", n_atoms=2, a_tot=0.0, total_magnetisation=0.0)

    with pytest.raises(ValueError, match="NUPDOWN"):
        analyse.read_case(tmp_path / "afm")


def test_a_non_hyperfine_directory_is_refused(tmp_path):
    """Pointing this at a shielding run should say so, not compare
    unrelated numbers."""
    real_shielding_outcar = Path(__file__).parent / "data" / "CdTe_bulk_LCHIMAG_OUTCAR"
    directory = tmp_path / "shielding"
    directory.mkdir()
    (directory / "OUTCAR").write_text(real_shielding_outcar.read_text())

    with pytest.raises(ValueError, match="not a\\s+hyperfine one"):
        analyse.read_case(directory)


# ---------------------------------------------------------------------------
# The criterion
# ---------------------------------------------------------------------------


def test_the_criterion_passes_when_the_coupling_halves(tmp_path):
    """The hypothesis, satisfied exactly: A halves, A*<S_z> is constant."""
    one, two = _pair(tmp_path, 1420.0, 710.0)
    verdict = analyse.supercell_invariance(one, two)

    assert verdict.passed
    assert verdict.coupling_ratio == pytest.approx(0.5)
    assert verdict.product_deviation == pytest.approx(0.0)
    assert one.a_times_s_z == pytest.approx(two.a_times_s_z)
    assert "PASS" in analyse.report(verdict)


def test_the_criterion_tolerates_convergence_noise(tmp_path):
    """Two differently-sized cells at the same ENCUT do not converge
    identically; 1% must not fail."""
    one, two = _pair(tmp_path, 1420.0, 710.0 * 1.01)
    assert analyse.supercell_invariance(one, two).passed


def test_the_criterion_fails_when_the_coupling_does_not_change(tmp_path):
    """The most likely alternative: A is *not* normalised per cell, so it
    is the same in both. Must fail, and the report must say which factor
    that is."""
    one, two = _pair(tmp_path, 1420.0, 1420.0)
    verdict = analyse.supercell_invariance(one, two)

    assert not verdict.passed
    assert verdict.coupling_ratio == pytest.approx(1.0)
    assert verdict.product_deviation == pytest.approx(1.0)

    # Asserted on phrases that survive the report's own line wrapping,
    # not on a contiguous sentence: the guidance is what matters, and a
    # test that breaks when a line is rewrapped tests formatting.
    report = " ".join(analyse.report(verdict).split())
    assert "FAIL" in report
    assert "NOT supported" in report
    assert "do not tune a prefactor to close the gap" in report
    assert "diagnose the factor" in report
    assert "ratio ~ 2 ->" in report and "ratio ~ 2S ->" in report


def test_the_criterion_fails_on_a_factor_of_two(tmp_path):
    """The units error the report is meant to help name."""
    one, two = _pair(tmp_path, 1420.0, 710.0 / 2)
    verdict = analyse.supercell_invariance(one, two)

    assert not verdict.passed
    assert verdict.coupling_ratio == pytest.approx(0.25)


def test_both_halves_of_the_criterion_are_required(tmp_path):
    """A coupling that changed by some *other* factor must not slip
    through on the product alone -- which is why the halving is asserted
    separately rather than left implicit."""
    # Contrived: A*<S_z> is preserved to within tolerance, but only
    # because <S_z> happens to compensate a wrong ratio.
    one = _write_case(
        tmp_path / "one_h", n_atoms=1, a_tot=1000.0, total_magnetisation=1.0
    )
    two = _write_case(
        tmp_path / "two_h", n_atoms=2, a_tot=250.0, total_magnetisation=4.0
    )
    verdict = analyse.supercell_invariance(analyse.read_case(one), analyse.read_case(two))

    assert verdict.product_deviation == pytest.approx(0.0)  # product looks fine
    assert verdict.halving_deviation == pytest.approx(0.25)  # ratio is 0.25, not 0.5
    assert not verdict.passed


def test_a_zero_coupling_is_refused_rather_than_ratioed(tmp_path):
    one, two = _pair(tmp_path, 0.0, 0.0)
    with pytest.raises(ValueError, match="exactly zero"):
        analyse.supercell_invariance(one, two)


# ---------------------------------------------------------------------------
# The diagnostics the report also carries
# ---------------------------------------------------------------------------


def test_report_carries_the_absolute_and_core_diagnostics(tmp_path):
    """Both are diagnostics, not criteria: the absolute factor is itself
    convention-dependent, and A_1c ~ 0 is a check on *this package's*
    column mapping rather than on VASP."""
    one, two = _pair(tmp_path, analyse.FREE_HYDROGEN_SPLITTING_MHZ, analyse.FREE_HYDROGEN_SPLITTING_MHZ / 2)
    report = analyse.report(analyse.supercell_invariance(one, two))

    assert "1.0000" in report  # A_tot(1 H) / 1420.4
    assert "no core shell" in report
    assert "A_1c(1 H) = 0.0000 MHz" in report


def test_a_non_zero_core_term_for_hydrogen_is_visible(tmp_path):
    """Hydrogen has no core shell, so a non-zero A_1c means the five
    contact columns are being read in the wrong order. It must reach the
    report rather than be averaged away."""
    one, two = _pair(tmp_path, 1420.0, 710.0, a_1c=-95.0)
    verdict = analyse.supercell_invariance(one, two)

    assert verdict.one.a_1c_mhz == pytest.approx(-95.0)
    assert "A_1c(1 H) = -95.0000 MHz" in analyse.report(verdict)
    # ... and it does not affect the criterion, which is about A_tot.
    assert verdict.passed


# ---------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------


def test_the_two_cells_are_what_the_experiment_needs():
    cells = generate_inputs.build_cells(10.0)

    one, two = cells["one_h"], cells["two_h"]
    assert len(one) == 1 and len(two) == 2
    assert one.composition.reduced_formula == "H2"  # pymatgen names H "H2"
    # The doubled axis, and only that axis: the other two periodic
    # distances stay identical between the cells.
    assert two.lattice.abc == pytest.approx((20.0, 10.0, 10.0))
    assert one.lattice.abc == pytest.approx((10.0, 10.0, 10.0))
    # Far enough apart that 1s overlap is irrelevant.
    assert two.get_distance(0, 1) == pytest.approx(10.0)


def test_generated_inputs_fix_the_moment_and_declare_ferromagnetic(tmp_path):
    """NUPDOWN is the whole reason this experiment measures anything: two
    H 10 A apart converge just as readily to M = 0."""
    import yaml

    rc = generate_inputs.main(["--output-dir", str(tmp_path / "out")])
    assert rc == 0

    for name, expected_nupdown in (("one_h", 1), ("two_h", 2)):
        directory = tmp_path / "out" / name
        incar = (directory / "INCAR").read_text()
        assert f"NUPDOWN = {expected_nupdown}" in incar
        assert "LHYPERFINE = True" in incar
        assert "ISPIN = 2" in incar
        assert "NGYROMAG = 42.5774" in incar  # CODATA default

        provenance = yaml.safe_load((directory / "nmr_manifest.yaml").read_text())["provenance"]
        assert provenance["calc_type"] == "hyperfine"
        assert provenance["magnetic_order"] == "FM"


def test_gamma_h_defaults_to_codata(tmp_path, capsys):
    """1H is a bare proton, so its ratio is a fundamental constant --
    requiring it on the command line put a hand-entered number into the
    one experiment whose purpose is to remove hand-entered numbers.

    The value is printed with its provenance, and remains overridable."""
    from doped_spectra.nmr import proton_gyromagnetic_ratio_mhz_per_t

    assert generate_inputs.main(["--output-dir", str(tmp_path / "default")]) == 0
    out = capsys.readouterr().out
    assert f"gamma(1H)/2pi = {proton_gyromagnetic_ratio_mhz_per_t()}" in out
    assert "CODATA, via scipy.constants" in out

    incar = (tmp_path / "default" / "one_h" / "INCAR").read_text()
    assert f"NGYROMAG = {proton_gyromagnetic_ratio_mhz_per_t()}" in incar

    assert generate_inputs.main(
        ["--gamma-h", "42.5", "--output-dir", str(tmp_path / "override")]
    ) == 0
    assert "supplied on the command line" in capsys.readouterr().out
    assert "NGYROMAG = 42.5" in (tmp_path / "override" / "one_h" / "INCAR").read_text()


# ---------------------------------------------------------------------------
# The real run, when it exists
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("DOPED_SPEC_SZ_CONVENTION_DIR"),
    reason=(
        "needs the finished hydrogen calculations: run "
        "scripts/nmr_sz_convention/generate_inputs.py, run VASP in both "
        "directories, then set DOPED_SPEC_SZ_CONVENTION_DIR to the output "
        "directory"
    ),
)
def test_the_real_hydrogen_calculations_satisfy_the_criterion():
    """The one that actually settles it. Judged by the same code the
    synthetic tests above exercise, so a pass here means the criterion
    was applied, not re-implemented.

    Until this runs, paramagnetic.contact_shift must not be written --
    see scripts/nmr_sz_convention/README.md.
    """
    root = Path(os.environ["DOPED_SPEC_SZ_CONVENTION_DIR"])
    verdict = analyse.supercell_invariance(
        analyse.read_case(root / "one_h"), analyse.read_case(root / "two_h")
    )
    assert verdict.passed, "\n" + analyse.report(verdict)
