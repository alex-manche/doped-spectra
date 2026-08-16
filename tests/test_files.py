"""Tests for doped_spectroscopy._files.copy_potcar_if_needed -- the shared
same-file guard used by every ``generate_*_calculation`` that copies a
POTCAR (see that module's docstring for why this is shared rather than
duplicated per-module, unlike e.g. ``_poscar_sha256``)."""

from __future__ import annotations

from pathlib import Path

from doped_spectroscopy._files import copy_potcar_if_needed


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
