"""NEP89 as an ASE calculator for ``--fill mlip`` / ``load_model``.

``backends.mlip.load_model`` has no NEP branch yet (and its "a path that
exists" branch routes to MACE, so a bare ``nep.txt`` path would be
misrouted). ``module:function`` is the documented escape hatch, so this
shim is all Phase 0 needs: no change to the package.

``NEP89_MODEL`` points at the model downloaded from the GPUMD repository,
``potentials/nep/nep89_20250409/`` -- kept outside the clone, since it is
15 MB and must never be committed.

NEP89: T. Liang et al., "NEP89: universal neuroevolution potential for
inorganic and organic materials across 89 elements". The weights ship with
GPUMD, which is LGPL-3-or-later by its source headers.
"""

from __future__ import annotations

import os
from pathlib import Path

NEP89_MODEL = Path(
    os.environ.get("NEP89_MODEL", Path.home() / "nep-models/nep89_20250409/nep89_20250409.txt")
)


def nep89(device: str = "cpu", dtype: str = "float64", **_):
    """A ``CPUNEP`` calculator for NEP89.

    ``device``/``dtype`` are accepted because ``load_model`` passes them,
    and ignored because CPUNEP is CPU-only and double precision: NEP
    training is single precision, but the C++ evaluation calorine builds
    is double, so there is no float32/float64 choice to make here (unlike
    MACE, where the guard has to be measured in both).
    """
    from calorine.calculators import CPUNEP

    if not NEP89_MODEL.exists():
        raise FileNotFoundError(
            f"no NEP89 model at {NEP89_MODEL}; set NEP89_MODEL, or download "
            "potentials/nep/nep89_20250409/nep89_20250409.txt from "
            "https://github.com/brucefan1983/GPUMD"
        )
    return CPUNEP(str(NEP89_MODEL))
