"""Which code is running (doped_spectra/_code_identity.py): the commit of a
checkout or of a ``git archive`` export, and whether the installed
distribution's version describes the imported tree. The case that found
it: on BlueBEAR, an archive of 2fbf518 on PYTHONPATH was recorded as
``package_version 0.0.1``, an editable install of another clone."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

import pytest

import doped_spectra
from doped_spectra import _code_identity as ci

PACKAGE = Path(doped_spectra.__file__).resolve().parent
ROOT = PACKAGE.parent
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                          cwd=cwd, check=True, capture_output=True)


@needs_git
@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="the package is not imported from a git checkout")
def test_a_checkout_reports_its_own_commit():
    record = ci.code_identity()
    assert record["import_path"] == str(PACKAGE)
    assert record["commit"] == _git(ROOT, "rev-parse", "HEAD").stdout.decode().strip()
    assert record["commit_source"] == "git checkout" and isinstance(record["modified"], bool)


@needs_git
@pytest.mark.skipif(not (ROOT / ".gitattributes").exists(), reason="not a source checkout")
def test_git_archive_writes_the_commit_into_the_export(tmp_path):
    # The repository's own .gitattributes and placeholder, committed in a
    # scratch repository and exported, as 'git archive <sha>' does on BlueBEAR.
    repo = tmp_path / "repo"
    (repo / "doped_spectra").mkdir(parents=True)
    shutil.copy(ROOT / ".gitattributes", repo / ".gitattributes")
    shutil.copy(PACKAGE / "_git_archive.txt", repo / "doped_spectra" / "_git_archive.txt")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "export")
    head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    export = tmp_path / "export"
    with tarfile.open(fileobj=io.BytesIO(_git(repo, "archive", "--format=tar", "HEAD").stdout)) as tar:
        tar.extractall(export, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))

    record = ci.code_identity(export / "doped_spectra")
    assert record["import_path"] == str((export / "doped_spectra").resolve())
    assert record["commit"] == head and record["commit_source"].startswith("git archive")
    # In the scratch checkout itself the placeholder is still there, and the
    # commit comes from git instead.
    assert ci.code_identity(repo / "doped_spectra")["commit"] == head


def test_the_unfilled_placeholder_is_not_a_commit(tmp_path):
    package = tmp_path / "copy" / "doped_spectra"
    package.mkdir(parents=True)
    shutil.copy(PACKAGE / "_git_archive.txt", package)
    record = ci.code_identity(package)
    assert record["commit"] is None and record["commit_source"].startswith("none")
    assert "commit unknown" in ci.describe(record)


class _Distribution:
    """The parts of an importlib.metadata.Distribution that are read."""

    def __init__(self, files=(), base: Path | None = None, direct_url: dict | None = None):
        self.version = "9.9.9"
        self.files = [PurePosixPath(f) for f in files]
        self._base, self._direct_url = base, direct_url

    def locate_file(self, path):
        return self._base / path

    def read_text(self, name):
        return json.dumps(self._direct_url) if name == "direct_url.json" and self._direct_url else None


def test_the_installed_version_is_the_version_only_of_the_tree_it_installed(monkeypatch, tmp_path):
    def installed(**kwargs):
        monkeypatch.setattr(ci.metadata, "distribution", lambda name: _Distribution(**kwargs))

    # An editable install of another clone, with this tree imported ahead of
    # it: the BlueBEAR case.
    other = tmp_path / "other-clone"
    (other / "doped_spectra").mkdir(parents=True)
    installed(direct_url={"url": other.as_uri(), "dir_info": {"editable": True}})
    record = ci.installed_distribution()
    assert record["describes_import"] is False and record["provides"] == str((other / "doped_spectra").resolve())
    assert ci.package_version() == ci.UNKNOWN_VERSION
    assert "the installed doped-spectra 9.9.9 is" in ci.describe(ci.code_identity())

    # An editable install of this tree, and a regular install whose RECORD
    # lists this package: their version is this code's.
    installed(direct_url={"url": ROOT.as_uri(), "dir_info": {"editable": True}})
    assert ci.installed_distribution()["describes_import"] is True and ci.package_version() == "9.9.9"
    installed(files=["doped_spectra/__init__.py"], base=ROOT)
    assert ci.installed_distribution()["describes_import"] is True and ci.package_version() == "9.9.9"

    # Metadata that names no tree: the installed version, as before.
    installed()
    assert ci.installed_distribution()["describes_import"] is None and ci.package_version() == "9.9.9"


def test_with_nothing_installed_the_version_is_the_fallback(monkeypatch):
    def missing(name):
        raise ci.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(ci.metadata, "distribution", missing)
    assert ci.installed_distribution() is None and ci.package_version() == ci.UNKNOWN_VERSION
