"""Every technique set up from one real doped entry: the group's Li2NiO3
v_Li_C2_O1.99_0 (HSE06, ISPIN 2, NUPDOWN 1, NELECT 677; 119 atoms), cut to
what doped_spectra reads by scripts/li2nio3_fixtures/extract_entry_fixture.py,
which checked that the cut entry sets up exactly as the whole one does.

Each technique is run bare and then with what each refusal asks for, as a
user would: the refusals are pinned by their reason, the setups that write by
what they write. The POTCAR is fake (titles and valences only), with the
entry's own titles, so the POTCAR check passes."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

pytest.importorskip("doped")

from doped_spectra.cli import main  # noqa: E402

_ENTRY = Path(__file__).parent / "data" / "Li2NiO3_v_Li_entry" / "v_Li_C2_O1.99_0.json.gz"
_NAME = "v_Li_C2_O1.99_0"
_POTCAR = (
    "  PAW_PBE Li_sv 10Sep2004\n   POMASS =    7.010; ZVAL   =    3.000    mass and valenz\n End of Dataset\n"
    "  PAW_PBE Ni 06Sep2000\n   POMASS =   58.690; ZVAL   =   10.000    mass and valenz\n End of Dataset\n"
    "  PAW_PBE O 08Apr2002\n   POMASS =   16.000; ZVAL   =    6.000    mass and valenz\n End of Dataset\n"
)


def _setup(flags: str, tmp_path: Path, capsys) -> tuple[int, str, Path]:
    potcar = tmp_path / "POTCAR"
    potcar.write_text(_POTCAR)
    technique, *rest = shlex.split(flags.replace("POTCAR", str(potcar)))
    out = tmp_path / "out"
    try:
        code = main([technique, "setup", "--from-json", str(_ENTRY), "--defect-entry", _NAME,
                     "--output-dir", str(out), *rest])
    except SystemExit as exc:  # argparse
        code = exc.code
    # The refusal is printed in a box: its text, without the frame, on one line.
    text = " ".join(line.strip(" │─┌┐└┘") for line in capsys.readouterr().err.splitlines())
    return code, " ".join(text.split()), out


@pytest.mark.parametrize("flags, code, reason", [
    ("ir", 2, "relaxed with a hybrid functional"),
    ("nmr --calc-type hyperfine", 2, "--calc-type hyperfine needs --magnetic-order"),
    ("nmr --calc-type hyperfine --magnetic-order FM", 2, "No nuclear gyromagnetic ratio (MHz/T) available for ['Li', 'Ni']"),
    ("nmr --calc-type shielding", 2, "nmr cannot be set up here for 2 independent reasons"),
    ("nmr --calc-type shielding --allow-mixed-theory", 2, "NUPDOWN=1, so LCHIMAG is the wrong quantity here"),
    ("nmr --calc-type shielding --allow-mixed-theory --allow-magnetic", 1,
     "LCHIMAG computes only the *orbital* contribution"),
    ("nmr --calc-type shielding --allow-mixed-theory --allow-magnetic --incar ISPIN=1", 2,
     "NELECT=677 is odd and ISPIN=1"),
    ("xas --backend feff --absorber-species Ni", 2, "but there is no --max-radius"),
    ("xas --backend vasp --absorber-species Ni", 2, "xas setup requires --potcar"),
    ("xas --backend vasp --absorber-species Ni --potcar POTCAR --max-radius 5", 1,
     "the valence count is 678 (ground 677 + CLZ), and NUPDOWN=1"),
    ("optical", 2, "--backend vasp requires explicit --kpoints"),
    ("optical --kpoints '2 2 2'", 1, "nbands must be given explicitly when potcar_path isn't"),
    ("photoemission --kpoints '2 2 2'", 1, "nbands must be given explicitly when potcar_path isn't"),
    ("tas --kpoints '2 2 2'", 2, "spec tas setup is for the bulk host"),
])
def test_each_refusal_names_its_reason(flags, code, reason, tmp_path, capsys):
    got, text, out = _setup(flags, tmp_path, capsys)
    assert got == code, text
    assert reason in text
    assert not any(out.rglob("INCAR")), "a refused setup wrote an INCAR"


@pytest.mark.parametrize("flags, written, count", [
    ("ir --allow-mixed-theory --displace-within 4", "INCAR", 181),  # 180 statics + born_charges
    ("nmr --calc-type efg", "INCAR", 1),
    ("nmr --calc-type hyperfine --magnetic-order FM --ngyromag 16.5471 -3.8113 -5.7743", "INCAR", 1),
    ("xps --potcar POTCAR", "INCAR", 1),
    ("xas --backend feff --absorber-species Ni --max-radius 5", "feff.inp", 17),
    ("xas --backend vasp --absorber-species Ni --potcar POTCAR --max-radius 5 --incar NUPDOWN=2", "INCAR", 17),
    ("optical --kpoints '2 2 2' --potcar POTCAR", "INCAR", 1),
    ("photoemission --kpoints '2 2 2' --potcar POTCAR", "INCAR", 1),
])
def test_each_setup_the_refusals_lead_to_is_written(flags, written, count, tmp_path, capsys):
    got, text, out = _setup(flags, tmp_path, capsys)
    assert got == 0, text
    assert len(list(out.rglob(written))) == count
    assert (out / "doped_provenance.yaml").exists()
