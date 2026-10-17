"""Which VASP binary a KPOINTS/INCAR combination needs -- ``vasp_gam``,
``vasp_std``, or ``vasp_ncl`` -- and nothing else: no install paths, no
environment/module-system assumptions, just the binary *name* a submission
script should invoke. VASP install layouts differ wildly across HPC sites
(module load, an absolute path, a wrapper script), so this module only ever
returns a name string, never a path.

Why it matters: VASP ships three separately-compiled binaries, not one
binary with a runtime flag --

- ``vasp_gam``: hard-restricted to a single Gamma k-point, but ~2x faster
  and uses about half the memory of ``vasp_std`` run at that same single
  k-point, because it can use purely real-valued wavefunctions instead of
  complex ones (the VASP manual's own stated reason for shipping it as a
  separate binary) -- a real, non-trivial saving for exactly the kind of
  large, Gamma-only defect-supercell calculations this package defaults to
  almost everywhere (``ir.py``/``nmr.py``/``xas.py``/``xps.py`` all default
  ``kpoints`` to ``Kpoints.gamma_automatic((1, 1, 1))`` when not given).
- ``vasp_std``: general k-point sampling (anything that isn't a single
  Gamma point), collinear (spin-polarised or not).
- ``vasp_ncl``: non-collinear magnetism / spin-orbit coupling
  (``LNONCOLLINEAR`` or ``LSORBIT``) -- required regardless of the k-mesh.

Every technique's ``generate_*_calculation`` in this package records the
result under ``manifest["provenance"]["vasp_binary"]`` (see each module),
so a submission script can read the binary name straight out of the
manifest instead of re-deriving it (or, worse, always submitting to
``vasp_std`` and silently paying the ``vasp_gam`` speed/memory penalty on
every Gamma-only calculation, which is most of them here).
"""

from __future__ import annotations

from pymatgen.io.vasp.inputs import Incar, Kpoints

__all__ = ["is_single_gamma_kpoint", "vasp_binary_for", "vasp_binary_with_reason"]


def is_single_gamma_kpoint(kpoints: Kpoints) -> bool:
    """True if ``kpoints`` is a single, Gamma-centered k-point -- i.e.
    ``Kpoints.gamma_automatic((1, 1, 1))`` or equivalent, the shape every
    ``generate_*_calculation`` in this package defaults to.

    Only that standard "Gamma-style automatic mesh, (1, 1, 1)" shape is
    recognised -- an explicit single-point list-mode KPOINTS that happens
    to sit at Gamma is a more unusual, deliberate construction this
    function doesn't try to detect, since it's not what anything in this
    package actually writes.
    """
    if kpoints.style != Kpoints.supported_modes.Gamma:
        return False
    kpts = kpoints.kpts
    if not kpts:
        return False
    mesh = kpts[0]
    return tuple(int(x) for x in mesh) == (1, 1, 1)


def vasp_binary_with_reason(
    kpoints: Kpoints, incar: Incar | dict | None = None
) -> tuple[str, str]:
    """``(binary, reason)`` -- ``vasp_binary_for``'s answer plus the
    one-line justification, for recording in a manifest.

    The reason exists because the *binary* alone is a surprise waiting at
    submission time: a tag can change it (``LZORA`` moves a Gamma-only
    calculation off ``vasp_gam``, which is otherwise the obvious choice
    for the large supercells this package targets), and "why is this
    job asking for vasp_std?" is not a question anyone should have to
    answer by re-deriving this function on a Friday afternoon. Writing
    the reason into the manifest puts it next to the decision.

    ``vasp_binary_for`` is a thin wrapper over this, so the two can never
    disagree about which branch was taken.
    """
    if incar is not None:
        for tag in ("LNONCOLLINEAR", "LSORBIT"):
            if bool(incar.get(tag)):
                return "vasp_ncl", f"{tag} is set (non-collinear/spin-orbit)"
        if bool(incar.get("LSOSHIFT")):
            return (
                "vasp_ncl",
                "LSOSHIFT is set, which 'requires the vasp_ncl executable' "
                "(VASP wiki)",
            )
    if is_single_gamma_kpoint(kpoints):
        if incar is not None and bool(incar.get("LZORA")):
            return (
                "vasp_std",
                "LZORA is set, which 'requires use of vasp_std' (VASP wiki), "
                "so a single Gamma point does not qualify for vasp_gam here",
            )
        if incar is not None and bool(incar.get("LEPSILON")):
            return (
                "vasp_std",
                "LEPSILON is set, and VASP 6.6.0's vasp_gam refuses it: 'some linear "
                "response routines require a complex shift' (its error message)",
            )
        return "vasp_gam", "single Gamma-centred k-point, collinear"
    return "vasp_std", "k-point sampling beyond a single Gamma point"


def vasp_binary_for(kpoints: Kpoints, incar: Incar | dict | None = None) -> str:
    """Return the VASP binary NAME (not a path) for ``kpoints``/``incar``:

    - ``"vasp_ncl"`` if ``incar`` requests non-collinear magnetism or
      spin-orbit coupling (``LNONCOLLINEAR`` or ``LSORBIT`` truthy in
      ``incar``) -- checked first, since this overrides the k-point-based
      choice below regardless of the k-mesh (a non-collinear/SOC
      calculation needs ``vasp_ncl`` even at a single Gamma point).
    - ``"vasp_std"`` if ``incar`` sets ``LZORA`` -- overriding the
      Gamma-only case below, since that tag "requires use of vasp_std"
      (its wiki page) whatever the k-mesh -- or ``LEPSILON``, which
      vasp_gam refuses (VASP 6.6.0's error message: linear response needs
      a complex shift; BlueBEAR job 57850579, 2026-10-17).
    - ``"vasp_gam"`` if ``kpoints`` is a single Gamma-centered k-point
      (``is_single_gamma_kpoint``) -- see the module docstring for the
      speed/memory case for actually using it rather than just defaulting
      to ``vasp_std`` everywhere.
    - ``"vasp_std"`` otherwise (any real k-point sampling, collinear).

    ``incar`` may be a ``pymatgen.io.vasp.inputs.Incar`` or a plain
    ``dict`` (anything with ``.get``); pass ``None`` (default) if it's not
    available/relevant -- non-collinear/SOC is then simply not checked for
    (defaults to the k-point-based choice), so pass the real INCAR
    whenever ``LSORBIT``/``LNONCOLLINEAR`` might be set.
    """
    return vasp_binary_with_reason(kpoints, incar)[0]
