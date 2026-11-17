"""The eFNV alignment of a highly charged S interstitial in Y2Ti2O5S2 that
has no plateau, pinned with two that do (tests/data/Y2Ti2O5S2_efnv).

doped 3.2.1 and the 2023 analysis of these HSE runs differ by up to 2.6 eV in
the charge correction of the S interstitials at q = +4..+6, and agree for
|q| <= 2 and every vacancy. The difference is the alignment term's sampling
region: doped averages the 11 sites beyond its 11.42 A defect region, and the
2023 numbers come back (13 of 18 within 0.1 eV) when the region shrinks to
5 A. For inter_16_S_6 the correction moves from +0.67 eV (5 A) to -2.13 eV
(11.42 A) with no plateau in between, so neither number is a measurement.

The standard error cannot see it: 0.058 eV on an alignment of 0.52 eV, over
11 sites. The plateau check does: with the region 1.5 A smaller the q = +6
correction moves 1.07 eV, and the two controls 0.01 eV. The sites that brings
in need their point-charge potential, which pydefect does not store; it comes
from pydefect's own Ewald sum on the runs' CONTCARs, which must first give
back the far-field values pydefect did store."""

from __future__ import annotations

import functools
import json
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pydefect")

from monty.json import MontyDecoder  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

from doped_spectra import charge  # noqa: E402

_DIR = Path(__file__).parent / "data" / "Y2Ti2O5S2_efnv"
_RECORDS = json.loads((_DIR / "efnv_records.json").read_text())
# provenance.yaml: the tensor F4 parsed with, from the 2023 analysis.
_DIELECTRIC = [36.664667, 36.664667, 23.630189]


def _efnv(name: str):
    return MontyDecoder().process_decoded(_RECORDS[name]["pydefect_ExtendedFnvCorrection"])


def _entry(name: str, structures: bool = True, contcar: str | None = None, dielectric=_DIELECTRIC) -> SimpleNamespace:
    """A doped DefectEntry as far as charge reads one: the record, and with
    ``structures`` the supercells and dielectric doped computed it from."""
    fnv = _efnv(name)
    entry = SimpleNamespace(name=name, charge_state=fnv.charge, corrections_metadata={
        "kumagai_charge_correction": {"pydefect_ExtendedFnvCorrection": fnv},
        "kumagai_charge_correction_error": _RECORDS[name]["kumagai_charge_correction_error"],
    })
    if structures:
        entry.defect_supercell = Structure.from_file(str(_DIR / (contcar or name) / "CONTCAR"))
        entry.bulk_supercell = Structure.from_file(str(_DIR / "host" / "CONTCAR"))
        entry.calculation_metadata = {"dielectric": dielectric}
    return entry


def _alignment_warnings(entry) -> tuple[charge.Alignment, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alignment = charge.potential_alignment_from_entry(entry)
    return alignment, [str(w.message) for w in caught if "Potential alignment" in str(w.message)]


@functools.lru_cache(maxsize=None)
def _read(name: str) -> tuple[charge.Alignment, list[str]]:
    """Each full record read once: the check takes about 3 s on 199 atoms."""
    return _alignment_warnings(_entry(name))


@pytest.mark.parametrize("name, delta_v, sem, sd, plateau", [
    ("inter_16_S_6", -0.5183, 0.0577, 0.1914, 0.1783),
    ("inter_16_S_2", 0.0457, 0.0094, 0.0312, 0.0053),
    ("vac_3_S_2", -0.0700, 0.0028, 0.0107, -0.0065),
])
def test_what_the_package_reads_from_each_record(name, delta_v, sem, sd, plateau):
    alignment, _ = _read(name)
    assert alignment.method == "kumagai_efnv"
    assert alignment.delta_v_eV == pytest.approx(delta_v, abs=1e-4)
    assert alignment.spread_sem_eV == pytest.approx(sem, abs=1e-4)
    assert alignment.spread_sd_eV == pytest.approx(sd, abs=1e-4)
    assert alignment.plateau_shift_eV == pytest.approx(plateau, abs=1e-4)
    assert alignment.as_metadata()["alignment_plateau_shift_eV"] == alignment.plateau_shift_eV


def test_the_q6_interstitial_warns_that_it_has_no_plateau():
    """1.07 eV of correction against a floor of 0.1, and 3.09 standard
    errors against 3: the second margin is thin, because doped's standard
    error grows with the scatter that signals the missing plateau."""
    alignment, caught = _read("inter_16_S_6")
    assert len(caught) == 1
    message = caught[0]
    assert "has no plateau" in message
    assert "from 11.42 to 9.92 Angstrom adds 32 sites" in message
    assert "moves C by +0.178 eV, the charge correction by +1.07 eV -- 3.1 times" in message
    assert "alignment_plateau_shift_eV" in message and "manual_alignment" in message
    # Applied anyway, like every other warning here.
    assert alignment.delta_v_eV == pytest.approx(-0.5183, abs=1e-4)


@pytest.mark.parametrize("name", ["inter_16_S_2", "vac_3_S_2"])
def test_the_controls_do_not_warn(name):
    _, caught = _read(name)
    assert caught == []


def test_the_q6_interstitial_has_no_plateau_and_the_controls_do():
    """doped's corrections at radii 5-10 A and its default, from job 62029364."""
    def swing(name):
        corrections = [row["correction_eV"] for row in _RECORDS[name]["by_radius"]]
        return max(corrections) - min(corrections)

    assert swing("inter_16_S_6") == pytest.approx(2.792, abs=1e-3)
    assert swing("inter_16_S_2") < 0.1
    assert swing("vac_3_S_2") < 0.1
    far = [s for s in _efnv("inter_16_S_6").sites if s.pc_potential is not None]
    assert len(far) == 11


@pytest.mark.parametrize("name", ["inter_16_S_6", "inter_16_S_2", "vac_3_S_2"])
def test_the_ewald_sum_gives_dopeds_own_recompute_at_10_angstrom(name, monkeypatch):
    """The check's point-charge potentials against doped's: shrunk to 10 A,
    it must land on the correction doped's get_kumagai_correction computed
    there on BlueBEAR, from the full entry, with no code in common."""
    fnv = _efnv(name)
    monkeypatch.setattr(charge, "_PLATEAU_SHRINK_ANG", fnv.defect_region_radius - 10.0)
    shift, n_added, radius = charge._efnv_plateau_shift(_entry(name), fnv)
    rows = {row["radius_A"]: row for row in _RECORDS[name]["by_radius"]}
    default = next(row for row in rows.values() if row["default_radius"])
    assert radius == pytest.approx(10.0)
    assert n_added == rows[10.0]["sampled_sites"] - default["sampled_sites"]
    # q * C is the alignment term; by_radius is rounded to 1e-6 eV.
    assert fnv.charge * shift == pytest.approx(rows[10.0]["alignment_eV"] - default["alignment_eV"], abs=1e-5)


def test_without_the_structures_the_check_does_not_run():
    """A record without the cells it came from: nothing to put the inner
    sites anywhere, so no shift and no warning -- what the package did on
    this record before the check existed."""
    alignment, caught = _alignment_warnings(_entry("inter_16_S_6", structures=False))
    assert alignment.plateau_shift_eV is None
    assert caught == []


def test_the_check_leaves_the_warning_filters_as_it_found_them():
    """The Ewald sum's import pulls in vise, whose defaults silence every
    UserWarning in the process on first import -- which would mute this
    warning the first time it fires, and every warning the package gives
    after it. A fresh interpreter, because in this one vise may already be
    imported."""
    script = textwrap.dedent(f"""
        import sys, warnings
        sys.path[:0] = [{str(Path(__file__).parent)!r}, {str(Path(__file__).parents[1])!r}]
        import test_efnv_plateau as t
        from doped_spectra import charge
        assert "vise.defaults" not in sys.modules
        before = list(warnings.filters)
        assert charge._efnv_plateau_shift(t._entry("vac_3_S_2"), t._efnv("vac_3_S_2")) is not None
        assert "vise.defaults" in sys.modules
        # scipy and numpy add filters for messages of their own on import;
        # what must not appear is one that ignores every UserWarning.
        muted = [f for f in warnings.filters if f not in before and f[0] == "ignore"
                 and f[1] is None and issubclass(UserWarning, f[2])]
        assert not muted, muted
    """)
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True)


@pytest.mark.parametrize("entry_kwargs, why", [
    ({"dielectric": 10.0}, "a dielectric doped did not use: the far-field values do not come back"),
    ({"contcar": "inter_16_S_2"}, "the q = +2 cell under the q = +6 record: the site distances do not match"),
])
def test_an_ewald_sum_that_is_not_dopeds_is_not_used(entry_kwargs, why):
    alignment, caught = _alignment_warnings(_entry("inter_16_S_6", **entry_kwargs))
    assert alignment.plateau_shift_eV is None, why
    assert caught == [], why
