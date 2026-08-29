"""Tests for doped_spectroscopy._files -- copy_potcar_if_needed (the shared
same-file guard used by every ``generate_*_calculation`` that copies a
POTCAR) and poscar_sha256 (the shared best-effort integrity-check hash used
by every ``generate_*_calculation`` that records a POSCAR hash in its own
manifest -- see that module's docstring for why both live here rather than
duplicated per-module, which is what ``poscar_sha256`` itself used to be)."""

from __future__ import annotations

from pathlib import Path

from pymatgen.core import Lattice, Structure

from doped_spectroscopy._files import copy_potcar_if_needed, poscar_sha256


def test_copies_when_different_files(tmp_path):
    src = tmp_path / "POTCAR"
    src.write_text("fake potcar content")
    dst = tmp_path / "sub" / "POTCAR"
    dst.parent.mkdir()

    copied = copy_potcar_if_needed(src, dst)

    assert copied is True
    assert dst.read_text() == "fake potcar content"


def test_skips_silently_when_src_and_dst_are_the_same_file(tmp_path):
    """The reported bug: a natural way to call any generate_*_calculation
    is to have already placed the POTCAR directly at the destination
    before calling -- src and dst are then literally the same file, and
    a plain shutil.copy raises shutil.SameFileError on that."""
    path = tmp_path / "POTCAR"
    path.write_text("fake potcar content")

    copied = copy_potcar_if_needed(path, path)

    assert copied is False
    assert path.read_text() == "fake potcar content"  # untouched, not truncated


def test_skips_when_same_file_via_relative_and_absolute_path(tmp_path, monkeypatch):
    path = tmp_path / "POTCAR"
    path.write_text("fake potcar content")
    monkeypatch.chdir(tmp_path)

    copied = copy_potcar_if_needed(Path("POTCAR"), path)  # relative vs. absolute

    assert copied is False
    assert path.read_text() == "fake potcar content"


def test_skips_when_same_file_via_symlink(tmp_path):
    real = tmp_path / "POTCAR_real"
    real.write_text("fake potcar content")
    link = tmp_path / "POTCAR_link"
    link.symlink_to(real)

    copied = copy_potcar_if_needed(link, real)

    assert copied is False
    assert real.read_text() == "fake potcar content"


def test_raises_normally_for_missing_source(tmp_path):
    import pytest

    missing = tmp_path / "does_not_exist"
    dst = tmp_path / "POTCAR"
    with pytest.raises(FileNotFoundError):
        copy_potcar_if_needed(missing, dst)


# ---------------------------------------------------------------------------
# poscar_sha256 -- previously an independent, byte-identical copy in each of
# ir.py/raman.py/nmr.py/xps.py/xas.py/photoluminescence.py/photoemission.py
# (see this file's own module docstring); every one of those modules'
# manifest round-trip tests already exercises it indirectly (asserting a
# 64-char hex string ends up in provenance), but the function itself had no
# direct test of its own until now.
# ---------------------------------------------------------------------------


def _cdte() -> Structure:
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def test_poscar_sha256_is_a_64_char_hex_digest():
    digest = poscar_sha256(_cdte())
    assert isinstance(digest, str)
    assert len(digest) == 64
    int(digest, 16)  # raises ValueError if not valid hex


def test_poscar_sha256_deterministic_for_the_same_structure():
    structure = _cdte()
    assert poscar_sha256(structure) == poscar_sha256(structure.copy())


def test_poscar_sha256_differs_for_different_structures():
    cdte = _cdte()
    displaced = cdte.copy()
    displaced.translate_sites([0], [0.01, 0.0, 0.0], frac_coords=True)
    assert poscar_sha256(cdte) != poscar_sha256(displaced)
