"""Tests for the EXAFS path: chi(k) parsing, the k -> R Fourier transform
and its conventions, the two plot views, and the CLI.

The transform tests are the important ones, and they are **convention**
tests rather than regression tests: a Fourier transform has several
mutually incompatible conventions in the EXAFS literature (see
``exafs.fourier_transform``), and picking the wrong one produces a
perfectly smooth, plausible-looking |chi(R)| whose peaks are at the wrong
distances. So the check is against an analytically known answer: a pure
``sin(2*k*R0)`` must transform to a single peak at ``R0``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from doped_spectra.core import Spectrum  # noqa: E402
from doped_spectra.exafs import WINDOWS, fourier_transform, k_window  # noqa: E402
from doped_spectra.geometry import neighbour_shells  # noqa: E402


def chi_k(
    shells=((2.83, 1.0),), k_max: float = 18.0, kstep: float = 0.05, damping: float = 0.0
) -> Spectrum:
    """A synthetic chi(k): one damped sine per shell, at ``2*k*R``.

    ``damping=0`` gives the undamped sinusoid the convention test needs
    (its transform's peak position is analytically known); a non-zero
    value gives something closer to a real spectrum for the plotting
    tests.
    """
    k = np.arange(0.0, k_max, kstep)
    chi = np.zeros_like(k)
    for r, amplitude in shells:
        chi += amplitude * np.sin(2 * k * r) * np.exp(-2 * damping * k**2)
    return Spectrum(positions=k, intensities=chi, kind="exafs", units="A^-1", is_stick=False)


# ---------------------------------------------------------------------------
# The transform convention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("r0", [1.5, 2.83, 4.2])
def test_pure_sinusoid_transforms_to_a_peak_at_r0(r0):
    """The convention check. chi(k) = sin(2*k*R0) must peak at R0.

    This is what distinguishes the e^(2ikR) kernel EXAFS actually uses
    (the photoelectron goes out *and back*) from a plain e^(ikR), which
    would put the peak at 2*R0 -- i.e. report every bond length doubled,
    smoothly and without any error.
    """
    ft = fourier_transform(chi_k(shells=((r0, 1.0),)), k_weight=0, k_range=(3, 15), window="rect")

    peak = ft.positions[np.argmax(ft.intensities)]
    assert abs(peak - r0) <= ft.positions[1]  # within one R-grid step
    assert peak != pytest.approx(2 * r0, abs=0.2)  # and definitely not doubled


def test_r_grid_matches_the_ifeffit_convention():
    """dR = pi/(nfft*kstep) -- 0.0307 A for the defaults, the same R grid
    Athena produces, so peak positions are directly comparable with it."""
    ft = fourier_transform(chi_k())
    assert ft.positions[0] == 0.0
    assert ft.positions[1] == pytest.approx(np.pi / (2048 * 0.05))
    assert ft.positions[1] == pytest.approx(0.0307, abs=1e-4)


def test_two_shells_give_two_resolved_peaks():
    """Two shells must land at their own distances, separately.

    Peaks are identified as the two *largest* local maxima rather than
    everything above a threshold: a finite, windowed k range leaves
    side lobes either side of each shell (that is what windowing reduces
    and cannot remove), and counting those as shells would make this test
    assert something false about the transform.
    """
    ft = fourier_transform(
        chi_k(shells=((2.0, 1.0), (4.0, 1.0)), damping=0.003),
        k_weight=0, k_range=(3, 15), window="hanning",
    )
    in_window = ft.positions < 6.0
    r, y = ft.positions[in_window], ft.intensities[in_window]

    from scipy.signal import find_peaks

    peaks, _ = find_peaks(y)
    two_largest = sorted(peaks, key=lambda i: y[i], reverse=True)[:2]
    found = sorted(r[i] for i in two_largest)
    assert found[0] == pytest.approx(2.0, abs=0.05)
    assert found[1] == pytest.approx(4.0, abs=0.05)


def test_k_weight_changes_relative_amplitudes_not_peak_positions():
    """k-weighting is presentation: it re-balances high- against low-k,
    so peak *heights* change and positions must not."""
    spectrum = chi_k(shells=((2.5, 1.0),), damping=0.003)
    positions = []
    for weight in (0, 1, 2, 3):
        ft = fourier_transform(spectrum, k_weight=weight)
        positions.append(ft.positions[np.argmax(ft.intensities)])
    assert len(set(positions)) == 1


def test_metadata_records_every_transform_parameter():
    """Which window, weight and range produced an |chi(R)| is not
    recoverable from the curve, so it has to travel with it."""
    ft = fourier_transform(chi_k(), k_weight=3, k_range=(2.5, 12.0), window="kaiser", dk=2.0)
    assert ft.metadata["k_weight"] == 3
    assert ft.metadata["k_range"] == [2.5, 12.0]
    assert ft.metadata["window"] == "kaiser"
    assert ft.metadata["dk"] == 2.0
    assert ft.metadata["convention"] == "ifeffit"
    assert ft.metadata["space"] == "R"
    # The one thing a reader must not assume about the peaks.
    assert ft.metadata["phase_corrected"] is False


def test_transform_output_is_a_valid_r_space_spectrum():
    ft = fourier_transform(chi_k())
    assert ft.kind == "exafs"
    assert ft.units == "A"
    assert ft.is_stick is False
    assert np.all(ft.intensities >= 0)  # a magnitude


def test_transforming_a_xanes_spectrum_is_refused():
    """mu(E)'s positions are energies. Transforming them would produce a
    smooth, entirely meaningless R axis rather than an error."""
    xanes = Spectrum(
        positions=np.linspace(31800.0, 31900.0, 50), intensities=np.ones(50),
        kind="xas", units="eV", is_stick=False,
    )
    with pytest.raises(ValueError, match="kind='exafs'"):
        fourier_transform(xanes)


def test_transforming_an_already_transformed_spectrum_is_refused():
    ft = fourier_transform(chi_k())
    with pytest.raises(ValueError, match="units='A'"):
        fourier_transform(ft)


def test_transform_rejects_a_too_small_nfft():
    with pytest.raises(ValueError, match="nfft"):
        fourier_transform(chi_k(k_max=18.0), nfft=64)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window", WINDOWS)
def test_window_is_bounded_and_zero_outside_its_range(window):
    k = np.arange(0.0, 20.0, 0.05)
    w = k_window(k, (3.0, 15.0), window, dk=1.0)
    assert w.min() >= 0.0
    assert w.max() <= 1.0 + 1e-12
    assert w[k < 2.0].max() == 0.0
    assert w[k > 16.0].max() == 0.0
    assert w[(k > 5.0) & (k < 13.0)].max() > 0.9  # passes the middle through


@pytest.mark.parametrize("window", ["hanning", "rect"])
def test_sill_windows_are_flat_across_the_middle(window):
    """hanning and rect are sill windows -- flat between the taper ends.
    Kaiser deliberately is not (it is a bell over the whole range, as in
    larch), which is why it is excluded here rather than asserted about
    with a looser bound."""
    k = np.arange(0.0, 20.0, 0.05)
    w = k_window(k, (3.0, 15.0), window, dk=1.0)
    assert w[(k > 5.0) & (k < 13.0)].min() > 0.99


def test_hanning_window_matches_the_ifeffit_sill_definition():
    """Half-height exactly at kmin/kmax, flat between kmin+dk/2 and
    kmax-dk/2 -- the definition Athena uses."""
    k = np.arange(0.0, 20.0, 0.05)
    w = k_window(k, (3.0, 15.0), "hanning", dk=1.0)
    assert w[np.argmin(abs(k - 3.0))] == pytest.approx(0.5, abs=1e-9)
    assert w[np.argmin(abs(k - 15.0))] == pytest.approx(0.5, abs=1e-9)
    assert w[np.argmin(abs(k - 3.5))] == pytest.approx(1.0)
    assert w[np.argmin(abs(k - 14.5))] == pytest.approx(1.0)


def test_rect_window_is_a_hard_cutoff():
    k = np.arange(0.0, 20.0, 0.05)
    w = k_window(k, (3.0, 15.0), "rect")
    assert set(np.unique(w)) <= {0.0, 1.0}


def test_window_rejects_bad_arguments():
    k = np.arange(0.0, 20.0, 0.05)
    with pytest.raises(ValueError, match="window must be one of"):
        k_window(k, (3, 15), "blackman")
    with pytest.raises(ValueError, match="increasing"):
        k_window(k, (15, 3), "hanning")


def test_windowing_suppresses_the_side_lobes_a_hard_cutoff_creates():
    """Why a window exists at all: the sinc side lobes of a boxcar look
    like extra coordination shells."""
    spectrum = chi_k(shells=((2.5, 1.0),))
    rect = fourier_transform(spectrum, k_weight=0, k_range=(3, 15), window="rect")
    hann = fourier_transform(spectrum, k_weight=0, k_range=(3, 15), window="hanning", dk=1.0)

    # Away from the main peak, the tapered transform is quieter.
    away = (rect.positions > 3.5) & (rect.positions < 6.0)
    assert hann.intensities[away].max() < rect.intensities[away].max()


# ---------------------------------------------------------------------------
# Shell attribution (geometry helper feeding the R-space plot)
# ---------------------------------------------------------------------------


@pytest.fixture
def vcd_supercell():
    from pymatgen.core import Lattice, Structure

    structure = Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    structure.make_supercell([2, 2, 2])
    structure.remove_sites([0])
    return structure


def test_neighbour_shells_groups_by_distance_and_species(vcd_supercell):
    shells = neighbour_shells(vcd_supercell, 35, r_max=5.0)
    assert shells, "expected at least one shell"
    assert [s["distance"] for s in shells] == sorted(s["distance"] for s in shells)
    # Zinc-blende Te: 4 Cd nearest neighbours, one removed by the vacancy.
    first = shells[0]
    assert first["species"] == "Cd"
    assert first["distance"] == pytest.approx(2.806, abs=0.01)
    assert first["count"] == 3


def test_neighbour_shells_rejects_a_bad_site(vcd_supercell):
    with pytest.raises(IndexError):
        neighbour_shells(vcd_supercell, len(vcd_supercell))


# ---------------------------------------------------------------------------
# Parsing: chi.dat preferred, xmu.dat fallback
# ---------------------------------------------------------------------------


def _write_chi_dat(site_dir: Path, r0: float = 2.8) -> None:
    k = np.arange(0.0, 18.0, 0.05)
    chi = np.sin(2 * k * r0) * np.exp(-0.01 * k**2)
    np.savetxt(
        site_dir / "chi.dat",
        np.column_stack([k, chi, np.abs(chi), np.zeros_like(k)]),
        header="k chi mag phase",
        fmt="%.6f",
    )


def _write_exafs_xmu_dat(site_dir: Path, r0: float = 2.8) -> None:
    energy = np.linspace(31800.0, 32400.0, 200)
    k = np.sqrt(np.clip((energy - 31810.0) * 0.2625, 0, None))
    chi = np.sin(2 * k * r0) * np.exp(-0.01 * k**2)
    np.savetxt(
        site_dir / "xmu.dat",
        np.column_stack([energy, energy - 31810.0, k, 1 + chi, np.ones_like(energy), chi]),
        header="omega e k mu mu0 chi",
        fmt="%.6f",
    )


@pytest.fixture
def exafs_run(vcd_supercell, tmp_path):
    """A FEFF EXAFS directory with synthetic chi.dat output per site."""
    from doped_spectra.xas import generate_xas_calculation

    out = tmp_path / "exafs"
    generate_xas_calculation(
        vcd_supercell, None, "Te", out, backend="feff", cluster_radius=5.0, feff_spectrum="EXAFS"
    )
    for site_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        _write_chi_dat(site_dir)
    return out


def test_exafs_round_trip_gives_a_chi_k_spectrum(exafs_run):
    from doped_spectra.xas import parse_xas_calculation

    result = parse_xas_calculation(exafs_run)
    total = result["total"]

    assert total.kind == "exafs"
    assert total.units == "A^-1"
    assert total.is_stick is False
    assert total.metadata["technique"] == "EXAFS"
    assert total.metadata["chi_source"] == "chi.dat"
    assert total.positions.max() > 10.0  # a k axis, not an energy axis


def test_parse_falls_back_to_xmu_when_chi_dat_is_absent(exafs_run):
    from doped_spectra.xas import parse_xas_calculation

    for site_dir in sorted(p for p in exafs_run.iterdir() if p.is_dir()):
        (site_dir / "chi.dat").unlink()
        _write_exafs_xmu_dat(site_dir)

    total = parse_xas_calculation(exafs_run)["total"]
    assert total.kind == "exafs"
    assert total.metadata["chi_source"] == "xmu.dat"


def test_exafs_spectra_are_not_energy_aligned(exafs_run):
    """k is measured from each calculation's own edge, so the alignment
    question the VASP backend has does not arise."""
    from doped_spectra.xas import parse_xas_calculation

    total = parse_xas_calculation(exafs_run)["total"]
    assert total.metadata["aligned"] is True
    assert total.metadata["alignment_method"] == "not_applicable_k_space"


def test_the_generated_exafs_input_uses_path_expansion_not_fms(exafs_run):
    """The physics difference between the two spectrum types: EXAFS is a
    path expansion (RPATH), XANES is full multiple scattering (FMS)."""
    params = next(
        (p / "PARAMETERS").read_text() for p in sorted(exafs_run.iterdir()) if p.is_dir()
    )
    assert "RPATH" in params
    assert "EXAFS" in params
    assert "FMS" not in params


# ---------------------------------------------------------------------------
# The XANES path must be untouched
# ---------------------------------------------------------------------------


def test_xanes_path_is_unchanged(vcd_supercell, tmp_path):
    from doped_spectra.xas import generate_xas_calculation, parse_xas_calculation

    out = tmp_path / "xanes"
    generate_xas_calculation(vcd_supercell, None, "Te", out, backend="feff", cluster_radius=5.0)

    for site_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        energy = np.linspace(31800.0, 31900.0, 40)
        np.savetxt(
            site_dir / "xmu.dat",
            np.column_stack([
                energy, energy - 31810.0, np.sqrt(np.abs(energy - 31810.0)),
                0.5 + 0.4 * np.sin(energy / 8), np.full(40, 0.5), np.zeros(40),
            ]),
            header="omega e k mu mu0 chi", fmt="%.6f",
        )

    total = parse_xas_calculation(out)["total"]
    assert total.kind == "xas"  # not "exafs"
    assert total.units == "eV"
    assert total.metadata["technique"] == "XAS"
    assert total.metadata["alignment_method"] == "feff_absolute"
    assert "chi_source" not in total.metadata
    # And it still reads mu(E): energies, not wavenumbers.
    assert total.positions.min() > 1000.0


def test_generated_xanes_input_still_uses_fms(vcd_supercell, tmp_path):
    from doped_spectra.xas import generate_xas_calculation

    out = tmp_path / "xanes"
    generate_xas_calculation(vcd_supercell, None, "Te", out, backend="feff", cluster_radius=5.0)
    params = next((p / "PARAMETERS").read_text() for p in sorted(out.iterdir()) if p.is_dir())
    assert "FMS" in params
    assert "RPATH" not in params


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def test_plot_exafs_k_weights_the_data_it_plots():
    from doped_spectra.plotting import plot_exafs_k

    spectrum = chi_k(shells=((2.8, 1.0),), damping=0.003)
    ax = plot_exafs_k({"defect": spectrum}, k_weight=2)
    line = next(line for line in ax.get_lines() if line.get_label() == "defect")
    _, y = line.get_data()
    np.testing.assert_allclose(y, spectrum.intensities * spectrum.positions**2)
    assert "k^{2}" in ax.get_ylabel() or "k^2" in ax.get_ylabel()
    plt.close(ax.figure)


def test_plot_exafs_r_transforms_k_space_input():
    from doped_spectra.plotting import plot_exafs_r

    ax = plot_exafs_r({"defect": chi_k(shells=((2.5, 1.0),), damping=0.003)})
    line = next(line for line in ax.get_lines() if line.get_label() == "defect")
    r, y = line.get_data()
    assert r.max() < 100.0  # an R axis in Angstrom, not the k axis
    assert abs(r[np.argmax(y)] - 2.5) < 0.6  # near the shell, phase-shifted low
    plt.close(ax.figure)


def test_plot_exafs_r_accepts_already_transformed_input():
    from doped_spectra.plotting import plot_exafs_r

    ft = fourier_transform(chi_k(shells=((2.5, 1.0),), damping=0.003))
    ax = plot_exafs_r({"defect": ft})
    line = next(line for line in ax.get_lines() if line.get_label() == "defect")
    np.testing.assert_allclose(line.get_data()[1], ft.intensities)
    plt.close(ax.figure)


def test_plot_exafs_r_refuses_to_mix_k_and_r_space():
    from doped_spectra.plotting import plot_exafs_r

    spectrum = chi_k()
    with pytest.raises(ValueError, match="same space"):
        plot_exafs_r({"k": spectrum, "r": fourier_transform(spectrum)})


def test_plot_exafs_r_marks_shells_and_says_they_are_not_peak_positions(vcd_supercell):
    from doped_spectra.plotting import plot_exafs_r

    shells = neighbour_shells(vcd_supercell, 35, r_max=5.0)
    ax = plot_exafs_r({"defect": chi_k(damping=0.003)}, shells=shells)

    marked = [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == "--"]
    for shell in shells:
        assert any(abs(m - shell["distance"]) < 1e-6 for m in marked)
    # The caveat has to be on the figure, not just in the docstring.
    assert any("phase shift not corrected" in text.get_text() for text in ax.texts)
    plt.close(ax.figure)


def test_exafs_plots_reject_a_xanes_spectrum():
    from doped_spectra.plotting import plot_exafs_k, plot_exafs_r

    xanes = Spectrum(
        positions=np.linspace(31800.0, 31900.0, 40), intensities=np.ones(40),
        kind="xas", units="eV", is_stick=False,
    )
    for plot in (plot_exafs_k, plot_exafs_r):
        with pytest.raises(ValueError, match="kind='xas'"):
            plot({"defect": xanes})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_exafs_k_and_r_modes(exafs_run, vcd_supercell, tmp_path):
    from doped_spectra import cli

    chi_json = tmp_path / "chi.json"
    assert cli.main(["xas", "parse", "--dir", str(exafs_run), "--output", str(chi_json)]) == 0

    k_png = tmp_path / "k.png"
    assert cli.main([
        "xas", "plot", "--mode", "exafs-k", "--input", str(chi_json),
        "--output", str(k_png), "--k-weight", "3", "--show-window",
    ]) == 0
    assert k_png.exists()

    contcar = tmp_path / "CONTCAR"
    vcd_supercell.to(filename=str(contcar), fmt="poscar")
    r_png = tmp_path / "r.png"
    assert cli.main([
        "xas", "plot", "--mode", "exafs-r", "--input", str(chi_json), "--output", str(r_png),
        "--k-range", "3", "14", "--window", "kaiser",
        "--shells-structure", str(contcar), "--shells-site", "35",
    ]) == 0
    assert r_png.exists()


def test_cli_exafs_mode_rejects_a_xanes_json(tmp_path):
    """The mistake worth catching: plotting mu(E) as if it were chi(k)."""
    from doped_spectra import cli

    xanes_json = tmp_path / "xanes.json"
    xanes_json.write_text(
        '{"positions": [31800.0, 31810.0], "intensities": [1.0, 2.0], '
        '"kind": "xas", "units": "eV", "is_stick": false, "labels": null, "metadata": {}}'
    )
    rc = cli.main([
        "xas", "plot", "--mode", "exafs-r", "--input", str(xanes_json),
        "--output", str(tmp_path / "x.png"),
    ])
    assert rc == 2  # CLIError, with a message naming the setup command


def test_cli_shells_structure_needs_a_site(exafs_run, vcd_supercell, tmp_path):
    from doped_spectra import cli

    chi_json = tmp_path / "chi.json"
    cli.main(["xas", "parse", "--dir", str(exafs_run), "--output", str(chi_json)])
    contcar = tmp_path / "CONTCAR"
    vcd_supercell.to(filename=str(contcar), fmt="poscar")

    rc = cli.main([
        "xas", "plot", "--mode", "exafs-r", "--input", str(chi_json),
        "--output", str(tmp_path / "r.png"), "--shells-structure", str(contcar),
    ])
    assert rc == 2


def test_cli_xanes_plot_mode_is_still_the_default():
    from doped_spectra import cli

    args = cli.build_parser().parse_args(
        ["xas", "plot", "--input", "a.json", "--output", "b.png"]
    )
    assert args.mode == "xas"
