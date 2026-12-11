"""MACE models evaluated by TurboMACE instead of mace-torch (backends/mlip.py, part 1).

TurboMACE (https://github.com/SMTG-Bham/TurboMACE) is a standalone C++ engine for trained mace-torch models: the
same energies and forces (fp64: to ~1e-9 eV/atom), many times faster on a CPU. It runs a ``.tmace`` file, which is
exported from the ``.model`` file once with mace-torch and cached under ``$TURBOMACE_CACHE`` (default
``~/.cache/turbomace``), keyed by the SHA-256 of the weights and of the exporter's source, so a changed model or a
changed exporter gives a new file.

``MACE_BACKEND`` picks the engine for MACE models: ``turbomace`` (the default) or ``torch`` (mace-torch, e.g. to
reproduce a spectrum from before the switch). There is no fallback: a missing TurboMACE, or a model its exporter
refuses, is an error that names ``MACE_BACKEND=torch``. TurboMACE is not on PyPI; install it with
``pip install git+https://github.com/SMTG-Bham/TurboMACE.git`` (builds the C++ engine).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

ENGINES = ("turbomace", "torch")
_PRECISION = {"float64": "fp64", "float32": "fp32"}


def engine() -> str:
    """The engine for MACE models, from ``MACE_BACKEND`` (default ``turbomace``)."""
    name = os.environ.get("MACE_BACKEND", "turbomace").strip().lower() or "turbomace"
    if name not in ENGINES:
        raise ValueError(f"MACE_BACKEND={name!r}: use 'turbomace' (the default) or 'torch' (mace-torch)")
    return name


def _sha256(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _require():
    try:
        import turbomace
    except ImportError as exc:
        raise ImportError(
            "MACE models run on TurboMACE, which is not installed here: "
            "pip install git+https://github.com/SMTG-Bham/TurboMACE.git, "
            "or set MACE_BACKEND=torch to run them on mace-torch"
        ) from exc
    return turbomace


def tmace_file(model: Path, cache_dir: str | os.PathLike | None = None) -> Path:
    """The cached ``.tmace`` export of the mace-torch ``model`` file, exported on first use."""
    _require()
    import turbomace.export as export

    cache = Path(cache_dir or os.environ.get("TURBOMACE_CACHE") or Path.home() / ".cache" / "turbomace")
    cache.mkdir(parents=True, exist_ok=True)
    key = f"{_sha256([model])[:16]}-x{_sha256(sorted(Path(export.__file__).parent.glob('*.py')))[:8]}"
    same = sorted(cache.glob(f"*-{key}.tmace"))  # the same weights under another file name
    out = same[0] if same else cache / f"{model.name.removesuffix('.model')}-{key}.tmace"
    if not out.exists():
        program = export.export_model_file(str(model))
        handle, part = tempfile.mkstemp(dir=cache, prefix=out.stem, suffix=".part")
        os.close(handle)
        try:
            program.save(part)
            os.replace(part, out)  # atomic: two runs exporting the same model do not clash
        finally:
            if os.path.exists(part):
                os.unlink(part)
    return out


def _head(tmace: Path, head: str | None) -> str | None:
    """The head to load, chosen as mace-torch's MACECalculator chooses it; an unknown head raises."""
    from turbomace.embedding import available_heads

    heads = available_heads(str(tmace))
    if head is not None:
        if head not in heads:
            raise ValueError(f"head {head!r} is not one of the model's heads: {', '.join(heads)}")
        return head
    if len(heads) == 1:
        return None
    default = [h for h in heads if h.lower() == "default"]
    if not default:
        raise ValueError(f"no head given and none of the model's heads ({', '.join(heads)}) is 'default'")
    return default[0]


def calculator(model: Path, device: str, dtype: str, head: str | None) -> tuple[Any, dict]:
    """``(TurboMACE ASE calculator, record entries)`` for a mace-torch ``.model`` file."""
    if dtype not in _PRECISION:
        raise ValueError(f"TurboMACE runs float64 or float32, not dtype={dtype!r}")
    turbomace = _require()
    from turbomace.ase import TurboMACECalculator

    tmace = tmace_file(model)
    chosen = _head(tmace, head)
    dev = "metal" if device == "mps" else device
    loaded = turbomace.load(str(tmace), device=dev, precision=_PRECISION[dtype], head=chosen)
    record = {"engine": "turbomace", "version": getattr(turbomace, "__version__", None),
              "loaded_with": f"turbomace.ase.TurboMACECalculator(turbomace.load({tmace.name!r}, "
                             f"precision={_PRECISION[dtype]!r}" + (f", head={chosen!r}" if chosen else "") + "))",
              "tmace_file": str(tmace), "device_effective": dev}
    return TurboMACECalculator(loaded), record
