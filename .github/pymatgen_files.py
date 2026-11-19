"""Fail unless every file that pymatgen and pymatgen-core both install is
pymatgen's own copy.

pymatgen 2025.10.7 still ships pymatgen/core and pymatgen/io itself, and
pydefect 0.10.1 requires pymatgen-core, which ships the same files at its own
2026 versions. Whichever of the two pip installs last owns them, so without
this check the floors job could be testing pymatgen-core's code under
pymatgen 2025.10.7's name.
"""

import base64
import hashlib
import importlib.metadata as metadata
import sys


def recorded_hashes(dist):
    return {str(f): f for f in metadata.distribution(dist).files if f.hash is not None}


def on_disk(record):
    digest = hashlib.sha256(record.locate().read_bytes()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


try:
    core = recorded_hashes("pymatgen-core")
except metadata.PackageNotFoundError:
    print(f"pymatgen {metadata.version('pymatgen')}, no pymatgen-core: nothing shared")
    sys.exit(0)
own = recorded_hashes("pymatgen")
shared = sorted(set(own) & set(core))
not_ours = [path for path in shared if on_disk(own[path]) != own[path].hash.value]
print(
    f"pymatgen {metadata.version('pymatgen')}, pymatgen-core {metadata.version('pymatgen-core')}: "
    f"{len(shared)} files in both, {len(not_ours)} not pymatgen's copy"
)
if not_ours:
    sys.exit("not pymatgen's copy: " + ", ".join(not_ours[:10]))
