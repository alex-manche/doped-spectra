"""``examples/feff_bluebear_submit.sh`` run against a stand-in
``apptainer`` on PATH (no container or FEFF needed): the stand-in writes
``xmu.dat`` or not, and exits 0 or not, as each site's ``feff.inp`` says.

What it pins down: every site is tried, and the script exits 1 naming the
sites left without ``xmu.dat``, including the ones FEFF exited 0 on (its
SCF can stop on "Bad counts found repeatedly" and still exit 0), so a
batch task with a hole in it is not reported COMPLETED."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "feff_bluebear_submit.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

# Runs in the site directory (the script cd's there first): "ok" writes a
# spectrum, "silent" writes none and exits 0, "crash" exits 3.
FAKE_APPTAINER = """#!/usr/bin/env bash
case "$(cat feff.inp)" in
    ok) echo "1 2 3 4 5 6" > xmu.dat ;;
    silent) echo "Bad counts found repeatedly - pot will exit now." ;;
    crash) exit 3 ;;
esac
"""


def _run(tmp_path: Path, sites: dict[str, str | None]) -> subprocess.CompletedProcess:
    """``sites``: ``{name: feff.inp text}``; ``None`` for a site whose
    xmu.dat is already there."""
    xas_dir = tmp_path / "xas"
    xas_dir.mkdir()
    (xas_dir / "xas_manifest.yaml").write_text("provenance:\n  backend: feff\n")
    for name, text in sites.items():
        site = xas_dir / name
        site.mkdir()
        (site / "feff.inp").write_text("ok" if text is None else text)
        if text is None:
            (site / "xmu.dat").write_text("done before\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "apptainer"
    fake.write_text(FAKE_APPTAINER)
    fake.chmod(0o755)
    sif = tmp_path / "feff10.sif"
    sif.write_text("")
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FEFF_SIF": str(sif)}
    return subprocess.run(["bash", str(SCRIPT), str(xas_dir)], env=env, capture_output=True, text=True, timeout=60)


def test_every_site_with_a_spectrum_exits_0(tmp_path):
    result = _run(tmp_path, {"site-000": "ok", "site-001": None})
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "xas" / "site-000" / "xmu.dat").exists()
    assert (tmp_path / "xas" / "site-001" / "xmu.dat").read_text() == "done before\n"  # not re-run
    assert "Done. Parse the results with" in result.stdout


def test_a_site_left_without_a_spectrum_fails_the_run_after_every_site_is_tried(tmp_path):
    result = _run(tmp_path, {"site-000": "ok", "site-010": "silent", "site-014": "crash", "site-021": "ok"})
    assert result.returncode == 1
    # Sites after the failures still ran.
    assert (tmp_path / "xas" / "site-021" / "xmu.dat").exists()
    assert "error: 2 of 4 site(s) have no xmu.dat" in result.stderr
    named = [line.strip() for line in result.stderr.splitlines() if line.startswith("  ") and "site-" in line]
    assert any(line.endswith("site-010") for line in named) and any(line.endswith("site-014") for line in named)
    assert "FEFF exited 0 but wrote no xmu.dat" in result.stderr
    assert "Done. Parse the results with" not in result.stdout


def test_the_header_asks_for_the_memory_a_208_atom_site_needed():
    """A Na K EXAFS site of a 208-atom NFPP cell was killed for memory at
    the start of its SCF with 1 GB to itself (job 61551518) and ran with
    4 GB (61808923). Slurm's default a core is whatever the cluster says."""
    directives = [line.split()[1] for line in SCRIPT.read_text().splitlines() if line.startswith("#SBATCH ")]
    assert "--mem-per-cpu=4G" in directives
