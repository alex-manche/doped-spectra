"""The eFNV alignment of a highly charged S interstitial in Y2Ti2O5S2 that
has no plateau, pinned with two that do (tests/data/Y2Ti2O5S2_efnv).

doped 3.2.1 and the 2023 analysis of these HSE runs differ by up to 2.6 eV in
the charge correction of the S interstitials at q = +4..+6, and agree for
|q| <= 2 and every vacancy. The difference is the alignment term's sampling
region: doped averages the 11 sites beyond its 11.42 A defect region, and the
2023 numbers come back (13 of 18 within 0.1 eV) when the region shrinks to
5 A. For inter_16_S_6 the correction moves from +0.67 eV (5 A) to -2.13 eV
(11.42 A) with no plateau in between, so neither number is a measurement.

What the package reads from such a record is pinned here. It does not warn:
the standard error (0.058 eV) is small next to the alignment (0.52 eV), and
11 sites clear its floor of 8. A check on the plateau needs the point-charge
potential at sites inside the region, which pydefect does not store."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pydefect")

from monty.json import MontyDecoder  # noqa: E402

from doped_spectra import charge  # noqa: E402

_RECORDS = json.loads((Path(__file__).parent / "data" / "Y2Ti2O5S2_efnv" / "efnv_records.json").read_text())


def _entry(name: str) -> SimpleNamespace:
    record = _RECORDS[name]
    fnv = MontyDecoder().process_decoded(record["pydefect_ExtendedFnvCorrection"])
    return SimpleNamespace(name=name, charge_state=fnv.charge, corrections_metadata={
        "kumagai_charge_correction": {"pydefect_ExtendedFnvCorrection": fnv},
        "kumagai_charge_correction_error": record["kumagai_charge_correction_error"],
    })


@pytest.mark.parametrize("name, delta_v, sem, sd", [
    ("inter_16_S_6", -0.5183, 0.0577, 0.1914),
    ("inter_16_S_2", 0.0457, 0.0094, 0.0312),
    ("vac_3_S_2", -0.0700, 0.0028, 0.0107),
])
def test_what_the_package_reads_from_each_record(name, delta_v, sem, sd):
    alignment = charge.potential_alignment_from_entry(_entry(name))
    assert alignment.method == "kumagai_efnv"
    assert alignment.delta_v_eV == pytest.approx(delta_v, abs=1e-4)
    assert alignment.spread_sem_eV == pytest.approx(sem, abs=1e-4)
    assert alignment.spread_sd_eV == pytest.approx(sd, abs=1e-4)


def test_the_q6_interstitial_has_no_plateau_and_the_controls_do():
    """doped's corrections at radii 5-10 A and its default, from job 62029364."""
    def swing(name):
        corrections = [row["correction_eV"] for row in _RECORDS[name]["by_radius"]]
        return max(corrections) - min(corrections)

    assert swing("inter_16_S_6") == pytest.approx(2.792, abs=1e-3)
    assert swing("inter_16_S_2") < 0.1
    assert swing("vac_3_S_2") < 0.1
    far = [s for s in _entry("inter_16_S_6").corrections_metadata["kumagai_charge_correction"][
        "pydefect_ExtendedFnvCorrection"].sites if s.pc_potential is not None]
    assert len(far) == 11
