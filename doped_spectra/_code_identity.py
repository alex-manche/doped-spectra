"""Which doped-spectra code is running, for provenance.

``importlib.metadata.version("doped-spectra")`` answers another question:
the version of the *installed* distribution. That is the running code
only when the import resolves to that installation. With another tree
ahead of it on ``sys.path`` (``PYTHONPATH`` set to a ``git archive`` of a
commit, or to a second checkout), Python imports that tree while the
metadata still describes the installed one. On BlueBEAR an archive of
2fbf518 was recorded as ``package_version 0.0.1``: the version an
editable install of another clone had when it was installed. An editable
install's version is frozen at install time anyway, so even a matching
one does not say which commit its tree is at now.

``code_identity`` records what can be read from the code itself:

- ``import_path``: the directory ``doped_spectra`` was imported from;
- ``commit``: from ``git`` when that directory sits at the top of a git
  checkout, with ``modified`` (whether files under ``doped_spectra/``
  differ from that commit); or from ``_git_archive.txt``, which ``git
  archive`` fills in (``export-subst`` in ``.gitattributes``). ``None``
  when neither exists, with the reason in ``commit_source``;
- ``installed``: the installed distribution's version, the
  ``doped_spectra`` directory it provides, and whether that is the one
  imported (``describes_import``; ``None`` when it cannot be read).

``package_version`` (the package's ``__version__``) is the installed
version only when that distribution is the imported tree, or when which
tree it provides cannot be read (as before). Otherwise it is
setuptools-scm's fallback, ``0.0.0+unknown``, as for a source tree that
was never installed.

Standard library only: ``doped_spectra/__init__.py`` imports this first.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

__all__ = ["UNKNOWN_VERSION", "code_identity", "describe", "installed_distribution", "package_version"]

#: setuptools-scm's ``fallback_version`` (pyproject.toml).
UNKNOWN_VERSION = "0.0.0+unknown"

_DISTRIBUTION = "doped-spectra"
_PACKAGE_DIR = Path(__file__).resolve().parent
_COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")  # SHA-1, or SHA-256 object names


def _provided_dir(dist) -> tuple[Path | None, str]:
    """The ``doped_spectra`` directory a distribution provides, and how
    that was read: its installed files (RECORD), or, for an editable
    install, the source tree ``direct_url.json`` names (PEP 610)."""
    for entry in dist.files or []:
        if str(entry).replace("\\", "/") == "doped_spectra/__init__.py":
            return Path(dist.locate_file(entry)).resolve().parent, "installed files (RECORD)"
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
    except ValueError:
        direct = None
    url = str((direct or {}).get("url", ""))
    if ((direct or {}).get("dir_info") or {}).get("editable") and url.startswith("file:"):
        return Path(url2pathname(urlparse(url).path)).resolve() / "doped_spectra", "editable install (direct_url.json)"
    return None, "not readable from the distribution's metadata"


def installed_distribution(package_dir=None) -> dict | None:
    """The installed doped-spectra distribution: its version, the
    ``doped_spectra`` directory it provides, and whether that is
    ``package_dir`` (the imported one by default). ``None`` when no
    distribution is installed."""
    package_dir = Path(package_dir or _PACKAGE_DIR).resolve()
    try:
        dist = metadata.distribution(_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return None
    provides, how = _provided_dir(dist)
    return {"version": dist.version, "provides": None if provides is None else str(provides), "read_from": how,
            "describes_import": None if provides is None else provides == package_dir}


def package_version(package_dir=None) -> str:
    """The installed version where it describes the imported tree (module
    docstring), else ``UNKNOWN_VERSION``."""
    installed = installed_distribution(package_dir)
    if installed is None or installed["describes_import"] is False:
        return UNKNOWN_VERSION
    return installed["version"]


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    # GIT_OPTIONAL_LOCKS=0: 'git status' must not refresh and rewrite the
    # index of the checkout it is asked about.
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10, check=False,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def _checkout_commit(root: Path) -> dict | None:
    if not (root / ".git").exists():  # a directory, or a worktree's .git file
        return None
    try:
        head = _git(root, "rev-parse", "HEAD")
        commit = head.stdout.strip()
        if head.returncode != 0 or not _COMMIT.fullmatch(commit):
            return {"commit_source": f"git checkout at {root}, but 'git rev-parse HEAD' failed: "
                                     f"{head.stderr.strip()[:200]}"}
        status = _git(root, "status", "--porcelain", "--", "doped_spectra")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"commit_source": f"git checkout at {root}, but git could not be run: {exc}"}
    return {"commit": commit, "commit_source": "git checkout",
            "modified": None if status.returncode != 0 else bool(status.stdout.strip())}


def _archive_commit(package_dir: Path) -> dict | None:
    try:
        text = (package_dir / "_git_archive.txt").read_text()
    except OSError:
        return None
    match = re.search(r"^commit:\s*(\S+)", text, re.M)
    if match is None or not _COMMIT.fullmatch(match.group(1)):
        return None  # still the placeholder: this tree is not a git archive
    return {"commit": match.group(1), "commit_source": "git archive: _git_archive.txt, filled in by export-subst"}


def code_identity(package_dir=None) -> dict:
    """Where the running doped_spectra came from (module docstring)."""
    package_dir = Path(package_dir or _PACKAGE_DIR).resolve()
    record = {"import_path": str(package_dir), "commit": None, "commit_source": None, "modified": None}
    record.update(_checkout_commit(package_dir.parent) or _archive_commit(package_dir) or {
        "commit_source": "none: no git checkout around the package and no filled-in _git_archive.txt (an installed "
                         "wheel, or a copy made without git archive)"})
    record["installed"] = installed_distribution(package_dir)
    return record


def describe(record: dict | None) -> str:
    """One line for a ``code_identity`` record (``spec info``, agent reports)."""
    if not record:
        return "not recorded (a result written before the code was recorded)"
    if record.get("commit"):
        changes = ", with uncommitted changes under doped_spectra/" if record.get("modified") else ""
        commit = f"commit {record['commit']} ({record['commit_source']}{changes})"
    else:
        commit = f"commit unknown ({record['commit_source']})"
    text = f"imported from {record['import_path']}; {commit}"
    installed = record.get("installed")
    if installed and installed.get("describes_import") is False:
        text += f"; the installed doped-spectra {installed['version']} is {installed['provides']}, not this tree"
    return text
