"""spec sample's routes (sample.ROUTES): the registry and the CLI agree on
every technique's flags, a route is all a technique needs, the site sum
takes another line shape, and the absorber sum keeps chi(k) a chi(k)."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from doped_spectra import cli, sample
from doped_spectra.core import Spectrum, lorentzian
from doped_spectra.defects_file import read_defects_file

# ---------------------------------------------------------------------------
# The registry and the CLI agree
# ---------------------------------------------------------------------------


def _sample_parser() -> argparse.ArgumentParser:
    parser = cli.build_parser()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return subparsers.choices["sample"]


def _actions() -> dict[str, argparse.Action]:
    return {action.dest: action for action in _sample_parser()._actions}


def _value(action: argparse.Action) -> list[str]:
    """The flag with a value its parser takes, other than its default."""
    flag = cli._SAMPLE_FLAG_NAMES[action.dest]
    if action.nargs == 0:
        return [flag]
    if action.choices:
        return [flag, next(c for c in action.choices if c != action.default)]
    return [flag, "2.5" if action.type is float else "Te"]


def _options(technique: str, *flags: str) -> dict:
    args = _sample_parser().parse_args(["--technique", technique, "--bulk", "b", "--defects", "d", *flags])
    return cli._sample_options(args)


def _required(technique: str, leave_out: str | None = None) -> list[str]:
    actions = _actions()
    return [part for flag in sample.ROUTES[technique].required if flag != leave_out
            for part in _value(actions[flag])]


def test_every_route_flag_is_a_spec_sample_flag():
    """Each flag a route declares is one the parser has, under the name the
    CLI's messages use; no flag the CLI lists is one no route takes; and
    the techniques offered are the routes, in their order."""
    actions = _actions()
    declared = set()
    for technique, route in sample.ROUTES.items():
        assert set(route.required) <= set(route.flags), technique
        assert set(route.defaults) <= set(route.flags), technique
        for flag in route.flags:
            assert flag in cli._SAMPLE_FLAG_NAMES, (technique, flag)
            assert cli._SAMPLE_FLAG_NAMES[flag] in actions[flag].option_strings, (technique, flag)
        declared |= set(route.flags)
    assert declared == set(cli._SAMPLE_FLAG_NAMES)
    assert sample.TECHNIQUES == tuple(sample.ROUTES)
    assert set(actions["technique"].choices) == {*sample.ROUTES, *sample.NOT_A_SAMPLE_SUM}
    assert "{" + ",".join(sample.ROUTES) + "}" in _sample_parser().format_help()


@pytest.mark.parametrize("technique", list(sample.ROUTES))
def test_each_routes_required_flags_are_enforced_and_reach_its_builder(technique):
    """With its required flags, a technique's options are its route's: each
    flag under the builder option it maps to, with the value given. Without
    any one of them, the CLI refuses and names it."""
    route = sample.ROUTES[technique]
    actions = _actions()
    options = _options(technique, *_required(technique))
    assert set(options) == {option for option in route.flags.values() if option is not None}
    for flag in route.required:
        given = _value(actions[flag])[1]
        assert options[route.flags[flag]] == (float(given) if actions[flag].type is float else given)
    for flag in route.required:
        with pytest.raises(cli.CLIError, match=f"--technique {technique} needs {cli._SAMPLE_FLAG_NAMES[flag]}"):
            _options(technique, *_required(technique, leave_out=flag))


@pytest.mark.parametrize("technique", list(sample.ROUTES))
def test_each_route_takes_its_own_flags_and_refuses_the_others(technique):
    """Every flag of every route, given to this one: refused as not applying
    if it is not this route's, otherwise accepted; an accepted flag that is
    a builder option reaches it with its value (a filler's flags are
    checked together by the filler, which may refuse them on its own
    terms)."""
    route = sample.ROUTES[technique]
    actions = _actions()
    for flag in cli._SAMPLE_FLAG_NAMES:
        given = _value(actions[flag])
        if flag not in route.flags:
            with pytest.raises(cli.CLIError, match=f"{given[0]} do not apply to --technique {technique}"):
                _options(technique, *_required(technique), *given)
            continue
        try:
            options = _options(technique, *_required(technique), *given)
        except cli.CLIError as exc:
            assert "do not apply" not in str(exc) and route.flags.get("fill") == "fill", (flag, str(exc))
            continue
        option = route.flags[flag]
        if option is not None and flag != "fill":
            expected = True if actions[flag].nargs == 0 else (
                float(given[1]) if actions[flag].type is float else given[1])
            assert options[option] == expected, (technique, flag)


def test_a_site_routes_radius_defaults_to_six_angstrom_and_its_perturbed_radius_is_refused():
    """--radius not given (or 0) is 6 A, as before; --perturbed-radius is
    refused with the reason, since a site route's R is its perturbed
    radius."""
    for technique, route in sample.ROUTES.items():
        if "radius" not in route.flags:
            continue
        assert _options(technique, *_required(technique))["radius"] == 6.0
        assert _options(technique, *_required(technique), "--radius", "0")["radius"] == 6.0
        assert _options(technique, *_required(technique), "--radius", "4.5")["radius"] == 4.5
        with pytest.raises(cli.CLIError, match="their radius R is the perturbed radius: give --radius"):
            _options(technique, *_required(technique), "--perturbed-radius", "4")


# ---------------------------------------------------------------------------
# A route is all a technique needs
# ---------------------------------------------------------------------------


def _write_defects(tmp_path):
    for name in ("x0", "xm1", "bulk"):
        (tmp_path / name).mkdir()
    path = tmp_path / "defects.yaml"
    path.write_text(json.dumps({"dark_fermi_level": 0.5, "defects": {"X": {
        "concentration": 1e17, "transition_levels": {0: 0.5}, "dirs": {0: "x0", -1: "xm1"},
        "alignment": {-1: 0.25}, "defect_frac_coords": [0.1, 0.2, 0.3]}}}))
    return read_defects_file(path, defect_keys=sample.SAMPLE_DEFECT_KEYS, top_level_keys=sample.SAMPLE_TOP_LEVEL_KEYS)


@pytest.mark.parametrize("sticks", [True, False])
def test_a_new_route_is_one_entry(tmp_path, monkeypatch, sticks):
    """A technique registered in ROUTES and nowhere else: build_excesses
    calls its builder once per charge state, with that state's own copy of
    the options and what the defects file says of it, and sums on the grid
    its kind of spectrum needs. Lines (sticks) are summed on the union of
    their ranges, zero where a spectrum has none; continuous spectra on the
    range all of them cover."""
    calls = []

    def build(defect_dir, bulk_dir, options, *, charge, alignment, defect_frac_coords, born_from):
        calls.append((defect_dir.name, charge, alignment, defect_frac_coords, born_from, dict(options)))
        options.pop("width")  # its own copy: the next state still has it
        x = np.linspace(0.0, 10.0, 101) + (2.0 if charge == -1 else 0.0)
        excess = Spectrum(positions=x, intensities=np.ones_like(x), kind="nmr", units="ppm", is_stick=False,
                          metadata={"supercell_volume_A3": 1000.0, "perturbed_radius_ang": 5.0})
        bulk = Spectrum(positions=x, intensities=np.full_like(x, 2.0), kind="nmr", units="ppm", is_stick=False)
        return excess, bulk

    monkeypatch.setitem(sample.ROUTES, "toy", sample.Route(build, sticks=sticks, flags={"linewidth": "width"}))
    file = _write_defects(tmp_path)
    bulk, excess = sample.build_excesses("toy", tmp_path / "bulk", file, options={"width": 3.0})
    assert calls == [("x0", 0, None, [0.1, 0.2, 0.3], None, {"width": 3.0}),
                     ("xm1", -1, 0.25, [0.1, 0.2, 0.3], None, {"width": 3.0})]
    x = bulk.positions
    if sticks:
        assert (x[0], x[-1]) == (0.0, 12.0)
        assert excess["X"][0].intensities[x > 10.0 + 1e-9] == pytest.approx(0.0)
        assert excess["X"][-1].intensities[x < 2.0 - 1e-9] == pytest.approx(0.0)
    else:
        assert (x[0], x[-1]) == (2.0, 10.0)
        assert excess["X"][0].intensities == pytest.approx(1.0) and excess["X"][-1].intensities == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# The site sum with another line shape
# ---------------------------------------------------------------------------


def _doublet(splitting: float):
    """Two lines ``splitting`` apart about the position, half the area each."""

    def line(x, x0, fwhm):
        return 0.5 * (lorentzian(x, x0 - splitting / 2, fwhm) + lorentzian(x, x0 + splitting / 2, fwhm))

    line.description = f"doublet {splitting:g} apart, half the area on each"
    return line


#: A host with two Fe sites, 4 atoms at 0 and 5 at 10 (in the line's units).
#: In the defect cell atom 0 (2.0 A from the defect) moves to 4, atoms 1-3
#: (2.5 A) stay at their own site, 4-7 lie beyond R, and bulk atom 8 is gone.
_BULK_SHIFTS = {**{i: 0.0 for i in range(4)}, **{i: 10.0 for i in range(4, 9)}}
_ROWS = ([{"site_index": 0, "species": "Fe", "distance_ang": 2.0, "shift": 4.0}]
         + [{"site_index": i, "species": "Fe", "distance_ang": 2.5, "shift": 0.0} for i in range(1, 4)]
         + [{"site_index": i, "species": "Fe", "distance_ang": 8.0, "shift": 10.0} for i in range(4, 8)])
_FWHM, _SPLIT, _DENSITY = 0.002, 2.0, 1.0e22
_GRID = np.linspace(-3.0, 13.0, 80001)


def _two_site_sum(**kwargs):
    return sample.site_excess_from_rows(
        _ROWS, value_key="shift", species="Fe", grid=_GRID, linewidth=_FWHM, radius=3.0,
        species_density_cm3=_DENSITY, kind="nmr", units="mm/s", volume_a3=1000.0, bulk_shifts=_BULK_SHIFTS,
        partners={i: i for i in range(8)}, removed=[8], **kwargs)


def _area(y, centre, half=0.5):
    inside = (_GRID >= centre - half) & (_GRID <= centre + half)
    return float(np.trapezoid(y[inside], _GRID[inside]))


def test_a_doublet_line_puts_half_the_area_on_each_component():
    """Every line of the site sum is drawn with line=: the atom that moves
    from 0 to 4 adds half an atom at 3 and at 5 and takes half from -1 and
    1; the removed atom takes half from 9 and from 11; the atoms that stay
    move nothing. Nothing is left at the unsplit positions 0, 4 and 10.
    The bulk is its sites' doublets, 4/9 and 5/9 of the area. The excess's
    area is one atom in, two out: -1 atom per defect."""
    excess, bulk = _two_site_sum(line=_doublet(_SPLIT))
    y = excess.intensities * _DENSITY
    expected = sum(w * lorentzian(_GRID, x, _FWHM) for w, x in
                   ((0.5, 3.0), (0.5, 5.0), (-0.5, -1.0), (-0.5, 1.0), (-0.5, 9.0), (-0.5, 11.0)))
    assert np.abs(y - expected).max() < 1e-12 * np.abs(expected).max()
    # A Lorentzian of FWHM 2 gamma holds (2/pi) atan(h/gamma) of its area within +-h.
    held = 2 / np.pi * np.arctan(0.5 / (_FWHM / 2))
    for centre, half in ((3.0, 0.5), (5.0, 0.5), (-1.0, -0.5), (1.0, -0.5), (9.0, -0.5), (11.0, -0.5)):
        assert _area(y, centre) == pytest.approx(half * held, rel=1e-3), centre
    for centre in (0.0, 4.0, 10.0):
        assert abs(_area(y, centre)) < 1e-3, centre
    assert np.trapezoid(y, _GRID) == pytest.approx(-1.0, abs=2e-3)
    line = bulk.intensities
    for centre, share in ((-1.0, 4 / 9), (1.0, 4 / 9), (9.0, 5 / 9), (11.0, 5 / 9)):
        assert _area(line, centre) == pytest.approx(share / 2 * held, rel=1e-3), centre
    assert np.trapezoid(line, _GRID) == pytest.approx(1.0, abs=2e-3)
    assert excess.metadata["line_shape"] == "doublet 2 apart, half the area on each"
    assert excess.metadata["affected_per_defect_cm3"] == pytest.approx(4 / _DENSITY)


def test_the_default_line_is_the_lorentzian_and_its_output_unchanged():
    """No line= is line=lorentzian, bit for bit, and records nothing new:
    the output is the one before line= existed. Each atom's line is a
    Lorentzian of area one: the moved atom's goes from 0 to 4, the removed
    atom's from 10."""
    default, default_bulk = _two_site_sum()
    explicit, explicit_bulk = _two_site_sum(line=lorentzian)
    assert np.array_equal(default.intensities, explicit.intensities)
    assert np.array_equal(default_bulk.intensities, explicit_bulk.intensities)
    assert "line_shape" not in default.metadata and default.metadata == explicit.metadata
    expected = (lorentzian(_GRID, 4.0, _FWHM) - lorentzian(_GRID, 0.0, _FWHM)
                - lorentzian(_GRID, 10.0, _FWHM)) / _DENSITY
    assert np.abs(default.intensities - expected).max() < 1e-12 * np.abs(expected).max()
    split, _ = _two_site_sum(line=_doublet(_SPLIT))
    assert np.abs(split.intensities - default.intensities).max() > 0.1 * np.abs(expected).max()


# ---------------------------------------------------------------------------
# The absorber sum keeps chi(k) a chi(k)
# ---------------------------------------------------------------------------

_K = np.linspace(0.0, 16.0, 321)  # A^-1


def _chi(shell_ang, distance=None, multiplicity=1):
    """One shell: chi(k) = sin(2 k R) exp(-2 sigma^2 k^2), sigma^2 =
    0.005 A^2, with no phase shift, so |chi(R)| peaks at R itself. As FEFF's
    parse stamps chi(k): aligned, with no alignment applicable in k."""
    return Spectrum(positions=_K, intensities=np.sin(2 * _K * shell_ang) * np.exp(-2 * 0.005 * _K**2),
                    kind="exafs", units="A^-1", is_stick=False,
                    metadata={"distance_to_defect": distance, "multiplicity": multiplicity, "species": "Te",
                              "aligned": True, "alignment_method": "not_applicable_k_space"})


def test_a_chi_k_sum_stays_chi_k_and_transforms():
    """Four absorbers 3 A from the defect whose shell contracts from 2.8 to
    2.7 A: the excess is 4 (chi_2.7 - chi_2.8) per host absorber, on k, and
    both it and the bulk are still chi(k) (kind exafs, A^-1), so the bulk
    transforms to R with its peak at its shell, 2.8 A, within one R step.
    Labelled mu(E) in eV, as before, the transform refuses it."""
    from doped_spectra.exafs import fourier_transform

    bulk = {0: _chi(2.8, multiplicity=4)}
    sites = {3: _chi(2.7, distance=3.0, multiplicity=4), 9: _chi(2.8, distance=8.0, multiplicity=4)}
    excess, per_absorber = sample.xas_excess_from_sites(sites, bulk, radius=6.0, absorber_density_cm3=_DENSITY,
                                                        defect_volume_a3=2000.0)
    for spectrum in (excess, per_absorber):
        assert (spectrum.kind, spectrum.units) == ("exafs", "A^-1")
    assert excess.metadata["technique"] == "EXAFS"
    assert per_absorber.metadata["quantity"] == "bulk_exafs_per_absorber"
    assert np.array_equal(per_absorber.positions, _K)
    expected = 4 * (_chi(2.7).intensities - _chi(2.8).intensities)
    assert excess.intensities * _DENSITY == pytest.approx(expected, abs=1e-12)
    assert excess.metadata["absorbers_within_radius"] == 4

    transformed = fourier_transform(per_absorber, k_weight=2, k_range=(2.0, 14.0))
    step = transformed.positions[1] - transformed.positions[0]
    assert abs(transformed.positions[np.argmax(transformed.intensities)] - 2.8) <= step
    relabelled = Spectrum(positions=per_absorber.positions, intensities=per_absorber.intensities, kind="xas",
                          units="eV", is_stick=False)
    with pytest.raises(ValueError, match="expects an EXAFS chi"):
        fourier_transform(relabelled)


def test_chi_k_is_not_summed_with_mu_e_nor_shifted_by_an_energy():
    """A mu(E) site against a chi(k) bulk is two quantities: refused. An
    energy alignment does not move chi(k) rigidly, so a nonzero one is
    refused; zero is no shift, and the sum is the unaligned one."""
    bulk = {0: _chi(2.8, multiplicity=4)}
    mu = Spectrum(positions=np.linspace(-10.0, 30.0, 401), intensities=np.ones(401), kind="xas", units="eV",
                  is_stick=False, metadata={"distance_to_defect": 3.0, "aligned": True})
    with pytest.raises(ValueError, match="not one quantity: exafs in A\\^-1, xas in eV"):
        sample.xas_excess_from_sites({3: mu}, bulk, radius=6.0, absorber_density_cm3=_DENSITY,
                                     defect_volume_a3=2000.0)
    sites = {3: _chi(2.7, distance=3.0, multiplicity=4)}
    with pytest.raises(ValueError, match="does not move chi\\(k\\) rigidly"):
        sample.xas_excess_from_sites(sites, bulk, radius=6.0, absorber_density_cm3=_DENSITY,
                                     defect_volume_a3=2000.0, alignment_eV=0.3)
    zero, _ = sample.xas_excess_from_sites(sites, bulk, radius=6.0, absorber_density_cm3=_DENSITY,
                                           defect_volume_a3=2000.0, alignment_eV=0.0)
    none, _ = sample.xas_excess_from_sites(sites, bulk, radius=6.0, absorber_density_cm3=_DENSITY,
                                           defect_volume_a3=2000.0)
    assert np.array_equal(zero.intensities, none.intensities) and np.array_equal(zero.positions, none.positions)
