"""Every ``spec`` command in docs/cookbook.md parses against the real CLI
parser: a renamed flag, a removed choice or a typo fails here, not on a
user's machine. Parsing only -- the routes themselves are exercised by the
handler-level tests (test_cli_mode_sources.py, test_sample_donors.py, ...),
and no external engine is ever run."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from doped_spectra.cli import build_parser

COOKBOOK = Path(__file__).resolve().parents[1] / "docs" / "cookbook.md"


def _commands() -> list[str]:
    text = COOKBOOK.read_text()
    blocks = re.findall(r"```bash\n(.*?)```", text, flags=re.S)
    lines = [line.split("  #")[0].strip() for block in blocks for line in block.splitlines()]
    return [line for line in lines if line.startswith("spec ")]


def test_the_cookbook_has_commands_for_every_family():
    seen = {shlex.split(c)[1] for c in _commands()}
    assert {"ir", "raman", "nmr", "xps", "xas", "xanes", "exafs", "optical", "photoemission", "pl", "tas", "xrd",
            "sample", "report"} <= seen


@pytest.mark.parametrize("command", _commands())
def test_every_cookbook_command_parses(command):
    from doped_spectra import cli

    args = build_parser().parse_args(shlex.split(command)[1:])
    # Beyond argparse: the values the handlers parse themselves.
    if isinstance(getattr(args, "kpoints", None), str):
        cli._parse_kpoints(args.kpoints)
    for item in getattr(args, "incar", None) or []:
        cli._parse_incar_overrides([item])
    cli._parse_site_scf(getattr(args, "feff_site_scf", None))
