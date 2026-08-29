"""Shared ``*_manifest.yaml`` load/schema-check logic -- the same
read-validate block (does the file exist? does its ``schema_version``
match what this code understands?) used to be re-typed, byte-for-byte
identical apart from the manifest's own filename, in each of
``raman.py``/``nmr.py``/``xps.py``/``xas.py``/``optical.py``/
``photoluminescence.py``'s own ``parse_*_calculation``. No physics, no
per-technique knowledge -- pure YAML I/O and one version check -- so it
belongs in exactly one place, like ``_files.py``'s ``copy_potcar_if_needed``
/``poscar_sha256``.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["read_manifest"]


def read_manifest(
    manifest_path: str | Path,
    expected_schema_version: int,
    *,
    required: bool = True,
    not_found_hint: str | None = None,
) -> dict | None:
    """Load ``manifest_path`` (YAML) and check its ``schema_version``.

    Parameters
    ----------
    manifest_path
        Path to the ``*_manifest.yaml`` file.
    expected_schema_version
        The caller's own ``_MANIFEST_SCHEMA_VERSION`` -- checked against
        the manifest's recorded ``schema_version``.
    required
        ``True`` (default, matching ``raman.py``/``xas.py``/``xps.py``/
        ``photoluminescence.py``'s ``parse_*_calculation``, all of which
        need the manifest to know where their per-mode/per-site outputs
        live): raise ``FileNotFoundError`` if ``manifest_path`` doesn't
        exist. ``False`` (matching ``nmr.py``/``optical.py``, which can
        fall back to parsing the raw VASP output directly for a directory
        set up by hand rather than through this package's own
        ``generate_*_calculation``): return ``None`` instead.
    not_found_hint
        Extra text appended to the ``FileNotFoundError`` message (e.g.
        ``"run generate_xas_calculation first"``) -- only used when
        ``required=True`` and the file is missing.

    Returns
    -------
    The loaded manifest ``dict``, or ``None`` if ``required=False`` and
    ``manifest_path`` doesn't exist.

    Raises
    ------
    FileNotFoundError
        ``required=True`` and ``manifest_path`` doesn't exist.
    ValueError
        The manifest's ``schema_version`` doesn't match
        ``expected_schema_version`` -- this package's own reader is older
        or newer than whatever wrote the manifest.
    """
    import yaml

    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        if required:
            message = f"{manifest_path} not found"
            if not_found_hint:
                message += f" -- {not_found_hint}"
            raise FileNotFoundError(message)
        return None

    manifest = yaml.safe_load(manifest_path.read_text())
    schema_version = manifest.get("schema_version")
    if schema_version != expected_schema_version:
        raise ValueError(
            f"Unsupported {manifest_path.name} schema_version {schema_version!r} "
            f"in {manifest_path} (expected {expected_schema_version})"
        )
    return manifest
