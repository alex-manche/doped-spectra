"""Valence-band photoemission (UPS/XPS/HAXPES) via Galore
(https://github.com/SMTG-UCL/galore, Scanlon Materials Theory Group --
same research lineage as ``doped``, formerly SMTG-UCL, now SMTG-Bham).

0. This is NOT xps.py -- read this before choosing a module
--------------------------------------------------------------
``xps.py`` and this module both produce "an XPS spectrum" in casual
speech, but they are two different physics, computed from two different
VASP calculations, answering two different questions:

- **``xps.py``**: CORE levels (``ICORELEVEL=1``/``2``). What is the
  binding energy of e.g. a Cd 3d electron, and how does it *shift* near a
  defect (chemical shift)? One eigenvalue (or a handful) per atom per
  shell, not a spectrum with a lineshape of its own -- no photoionisation
  cross-section weighting, no broadening physics, because there's no
  continuum of states to weight/broaden in the first place.
- **This module**: VALENCE band. What does the *whole occupied valence
  band* look like under a given photon source, weighted by how likely
  each orbital is to actually photoionise at that energy (the
  photoionisation cross-section) and broadened the way a real spectrometer
  would see it? This is a PDOS (``LORBIT=11``) calculation, not a
  core-level one, processed through Galore rather than pymatgen/VASP
  output parsing alone.

If the question is "did this defect shift the Cd 3d core level", use
``xps.py``. If the question is "what does the defect's valence-band
photoemission spectrum look like, and are there defect states in the
gap", use this module. Both can legitimately be run on the same supercell
for complementary information; neither is a superset of the other.

1. Licence: Galore is GPL v3, not MIT -- read before installing
--------------------------------------------------------------------
Everything in this module is a thin, optional wrapper around Galore's own
public API (``galore.process_pdos``, ``galore.get_cross_sections``,
``galore.apply_orbital_weights``, ``galore.broaden``, ``galore.xy_to_1d``
-- see part 2 below for exactly which functions do what). Galore is
**GNU GPL v3** (confirmed directly against its PyPI/dist-info metadata
classifier while writing this module, "License :: OSI Approved :: GNU
General Public License v3 (GPLv3)") -- despite being from the same
research group as ``doped`` (Scanlon Materials Theory Group), it is
**not** MIT the way ``doped``, this package, and the vendored
Phonopy-Spectroscopy maths behind ``raman.py`` are (see
``_vendored/README.md`` and ``pyproject.toml``'s licence notes for that
comparison). Consequently Galore is:

- **never vendored** -- no Galore source lives in this repository;
- an **optional** runtime dependency (the ``"photoemission"`` extra,
  ``pip install "doped-spectra[photoemission]"``, i.e.
  ``galore[vasp]``), imported lazily (``photoemission_available()``/
  ``_require_galore()``, mirroring ``ir.py``'s ``phonopy_available()``/
  ``_require_phonopy()`` for the same reason -- an optional GPL runtime
  dependency of an MIT package, not bundled with it, is a standard and
  licence-compatible arrangement; the reverse (vendoring GPL code inside
  an MIT package) would not be);
- called for its actual maths (broadening, photoionisation-cross-section
  weighting, vasprun.xml/pymatgen I/O), never reimplemented here -- see
  part 4 for the one place this module goes beyond a single Galore call,
  and why that still doesn't reimplement any of Galore's own physics.

**Known environment issues** (not bugs in this module -- confirmed by
direct reproduction against Galore 0.9.2, not assumed). Both of the
following are already fixed on Galore's own ``master`` branch (commit
``1e66eb9``, 2024-10-08, "Package modernisation: Python >= 3.9,
pyproject.toml, tox", #57 -- checked directly against that commit's diff,
not assumed); 0.9.2 itself was tagged 2024-10-07, the day *before* that
fix landed. **Galore 0.10.0 ships both fixes** -- checked in its installed
source (``cross_sections.py`` imports ``importlib.resources.files`` and
reads the Scofield coefficients with ``numpy.frombuffer``), and the full
test suite, arbitrary-keV case included, passes against it. What follows
applies to Galore <= 0.9.2:

- Galore's ``cross_sections.py`` does ``from pkg_resources import
  resource_filename``, which fails if ``pkg_resources`` (shipped by
  ``setuptools``, not guaranteed present in every environment -- observed
  directly: absent in one HPC environment with a newer setuptools,
  present in a laptop dev environment with setuptools 68.1.2) isn't
  importable, with ``ModuleNotFoundError: No module named
  'pkg_resources'``. ``_require_galore``/``photoemission_available``
  below detect this exact failure and give an actionable message (a
  ``setuptools<81`` pin -- setuptools's own deprecation warning
  recommends exactly this, though pkg_resources itself was directly
  checked to still import fine on every setuptools release up to and
  including 84.0.0, the latest at the time of that check -- or installing
  Galore directly from its ``master`` branch) rather than this raw
  ``ModuleNotFoundError`` bubbling up from inside Galore's own code with
  no indication of the real cause. Fixed upstream by switching to
  ``importlib.resources``.
- **The arbitrary-keV (Scofield 1973) weighting path is broken under
  NumPy>=2.0**: ``get_cross_sections_scofield`` (what a ``float``
  ``weighting`` -- part 3 below -- dispatches to) calls
  ``numpy.fromstring`` in **binary mode**, which NumPy 2.0 removed
  outright (``ValueError: The binary mode of fromstring is removed, use
  frombuffer instead``); reproduced directly (``galore.
  get_cross_sections(6.0, elements=[...])`` raises this under NumPy
  2.4.6). This affects **only** float/arbitrary-HAXPES-energy weighting
  -- the tabulated string presets (``"he2"``/``"alka"``/``"yeh_haxpes"``,
  i.e. UPS/XPS/the one tabulated HAXPES preset) read from a different,
  unaffected data path and are unaffected. There is no fix available
  from this package's side (it is entirely inside Galore's own
  ``get_cross_sections_scofield``); downgrading to ``numpy<2`` in the
  same environment is the only workaround short of Galore 0.10.0
  (which replaces this exact ``fromstring`` call with ``frombuffer``).
  ``tests/test_photoemission.py``'s float-weighting case is a strict
  ``xfail`` exactly where the installed Galore has this defect (probed by
  calling ``get_cross_sections_scofield``, since a Galore built from master
  still reports 0.9.2 and has the fix), and must pass everywhere else.

2. What Galore actually does (called directly, not reimplemented)
------------------------------------------------------------------------
All of the following was confirmed by direct inspection of Galore 0.9.2's
source/signatures while writing this module, not assumed from its docs:

- ``galore.formats.read_vasprun_pdos``/``read_vasprun``: read a
  ``vasprun.xml`` (compressed ``.xml.gz`` too, via ``galore.formats.
  is_xml``) through ``pymatgen.io.vasp.outputs.Vasprun`` -- **or** accept
  an already-loaded ``pymatgen.electronic_structure.dos.CompleteDos``
  object directly (checked via ``galore.formats.is_complete_dos``, a
  plain ``hasattr(x, "get_densities")`` duck-type check). This module
  always takes the second route (parses the ``Vasprun`` itself once, to
  also get ``efermi``/the ``Structure`` without a second, redundant
  parse of a potentially large file, then hands the resulting
  ``CompleteDos`` straight to ``galore.process_pdos``).
- ``galore.process_pdos(input, gaussian=, lorentzian=, weighting=,
  sampling=, xmin=, xmax=, flipx=)``: resamples each element's per-orbital
  PDOS onto a common energy grid, broadens (Lorentzian then Gaussian, in
  that order), and -- if ``weighting`` is given -- multiplies by
  photoionisation cross-sections (``galore.get_cross_sections`` +
  ``galore.apply_orbital_weights``). Returns
  ``{"El1": {"energy": ..., "s": ..., "p": ...}, "El2": {...}, ...}``,
  grouped **per element** (see part 4 for what this means for atom-subset
  projection). This is what ``photoemission_spectrum`` below delegates to
  for the whole-cell case.
- ``galore.get_cross_sections(weighting, elements=...)``: if
  ``float(weighting)`` succeeds, treated as a beam energy in **keV**
  (strictly ``1 <= energy_keV <= 1500``, checked directly against the
  source -- raises ``ValueError`` outside that range) and uses the
  **Scofield (1973)** fit (J. H. Scofield, Lawrence Livermore National
  Laboratory Report No. UCRL-51326); else, if a string in
  ``("alka", "he2", "yeh_haxpes")`` (case-insensitive), uses the
  **tabulated Yeh & Lindau (1985)** data (Yeh, J.J. and Lindau, I.
  (1985), *Atomic Data and Nuclear Data Tables* 32, pp 1-155); anything
  else is treated as a path to a user-supplied cross-sections JSON file.
  **The older key names ``"xps"``/``"ups"``/``"haxpes"`` are explicitly
  rejected** by Galore (``ValueError``, telling you to use ``"alka"``/
  ``"he2"``/``"yeh_haxpes"`` instead) -- see ``WEIGHTING_INFO``/
  ``REGIMES`` below for the names this module actually accepts.
- ``galore.plot.plot_pdos``: Galore's own PDOS plot (accepts an existing
  ``ax=``). Not used by ``plotting.py`` below -- this package's plots
  follow ``plotting.py``'s own ``styled_plot``/``doped``-style contract
  (see that module's docstring) uniformly across every technique, rather
  than mixing in a second library's plot styling for this one technique;
  ``galore.plot.plot_pdos`` remains available directly (on the raw
  ``metadata["pdos_by_element_orbital"]`` dict any ``Spectrum`` here
  carries) for a finer per-orbital breakdown than this module's own
  plots provide.

**Empirical finding -- do not pass ``flipx=True`` to
``galore.process_pdos``**: tested directly (synthetic PDOS, single
Gaussian peak at -5 eV, ``xmin``/``xmax`` left at auto): with
``flipx=False`` the peak resamples correctly at -5 eV as expected; with
``flipx=True`` the returned peak sits at -2.6 eV (not +5 eV) and the
integrated intensity drops by ~100x (0.021 vs. 2.51) -- i.e. most of the
resampled curve silently comes back zero. Reading ``process_pdos``'s
source explains why: with auto (non-symmetric) limits, ``flipx`` negates
the *resampling grid* but not the *data being resampled onto it*, so
``galore.xy_to_1d``'s ``interp1d(..., bounds_error=False, fill_value=0)``
ends up querying most of the flipped grid outside the original data's
domain. ``galore.plot.plot_pdos``'s *own*, separate ``flipx`` (a simple
``x_data = -energy`` at plot time, not touching resampling) does **not**
have this problem. Consequently, this module never sets
``process_pdos(..., flipx=...)`` (always left at its default ``False``);
the binding-energy sign convention (``flipx`` parameter on
``photoemission_spectrum``/``atom_subset_photoemission_spectrum`` below)
is applied by this module itself, as a plain negation, *after* Galore's
own broadening/weighting has already run on the un-flipped data.

3. The three regimes
-----------------------
``REGIMES`` maps common names to the ``weighting`` string Galore expects:

======  ===========  ============================================
Name    ``weighting``  What it represents
======  ===========  ============================================
UPS     ``"he2"``      He(II) source, 40.8 eV (below Galore's 1 keV
                        Scofield floor -- **must** use this tabulated
                        Yeh & Lindau preset, a float ``0.0408`` would
                        raise ``ValueError``).
XPS     ``"alka"``     Al K-alpha source, 1486.6 eV.
HAXPES  ``"yeh_haxpes"``  8047.8 eV (tabulated Yeh & Lindau preset).
======  ===========  ============================================

For a HAXPES beam energy other than the one tabulated preset above (real
HAXPES beamlines run anywhere from a few keV to tens of keV), pass an
arbitrary ``float`` **in keV** as ``weighting`` instead of a ``REGIMES``
string -- Galore then uses the Scofield (1973) fit rather than the
tabulated data (valid ``1 <= energy_keV <= 1500`` only; see part 2).
**This path is currently broken under NumPy>=2.0** (a confirmed Galore/
NumPy incompatibility, unrelated to this module -- see the "Known
environment issues" box below); the tabulated string presets above are
unaffected. Pass ``weighting=None`` for an unweighted (raw summed PDOS)
spectrum. See ``WEIGHTING_INFO`` for one-line descriptions keyed the
same way.

4. Atom-subset projection: what Galore does and doesn't do natively
------------------------------------------------------------------------
Galore's own file-reading route (``galore.formats.read_vasprun_pdos``,
what ``galore.process_pdos`` calls for a ``vasprun.xml``/``CompleteDos``
input) hardcodes per-**element** grouping -- confirmed directly by reading
its source: ``for element in dos.structure.symbol_set: pdos =
dos.get_element_spd_dos(element)``. There is no argument anywhere in
Galore's public API to restrict this to an arbitrary atom subset (e.g.
"just these two dimer atoms, not every Te in the cell") -- checked, not
assumed, per the instruction that led to this module: verify Galore
supports something natively before working around it, and document the
limit rather than hack around it if it doesn't.

It doesn't -- but the atom-subset projection is still reachable, without
reimplementing any of Galore's actual physics, by composing two already-
public APIs from two different libraries:

- ``pymatgen.electronic_structure.dos.CompleteDos.get_site_spd_dos(site)``
  -- gives the orbital-projected DOS of a single **site** (not just a
  whole element) directly; ``pymatgen.electronic_structure.dos.Dos``
  supports ``__add__``, so several sites' ``Dos`` can be summed.
- Galore's own lower-level, public broadening/weighting primitives --
  ``galore.xy_to_1d`` (resample onto a common grid), ``galore.broaden``
  (Lorentzian/Gaussian), ``galore.get_cross_sections`` +
  ``galore.apply_orbital_weights`` (photoionisation weighting) -- the
  *exact same functions* ``galore.process_pdos`` itself calls internally
  (confirmed by reading its source, reproduced in part 2's "empirical
  finding" box above), just orchestrated here over a pymatgen-built,
  atom-subset dict shaped exactly like Galore's own per-element
  ``{"label": {"energy": ..., "s": ..., ...}}`` format instead of over
  ``read_vasprun_pdos``'s whole-element one.

``_site_projected_pdos``/``_broaden_and_weight`` (private) implement
this composition; ``atom_subset_photoemission_spectrum`` is the public
entry point. The physics (what broadening/weighting actually computes)
is unchanged Galore code throughout; only the "which atoms to sum before
handing data to Galore" grouping -- which Galore's own shortcut doesn't
expose -- is this module's own, clearly-scoped addition. Subset sites are
grouped by their own element symbol internally (not merged into one
undifferentiated blob), so ``galore.get_cross_sections``'s per-element
weighting still applies correctly even for a mixed-species subset; for
the motivating CdTe Te-Te dimer case (both subset atoms the same
element) this simply collapses to one weighted "Te" entry summed over
only those two sites instead of every Te in the cell.

5. Setup/parse workflow (mirrors ir.py/xas.py/optical.py)
------------------------------------------------------------
1. ``generate_pdos_calculation`` writes one ``LORBIT=11`` PDOS
   calculation (``inputs.pdos_incar``) -- **k-mesh required, no
   Gamma-only default**, exactly like ``optical.
   generate_optical_calculation``'s ``LOPTICS``, and for the same reason:
   a DOS/PDOS converges far more slowly with k-point density than a
   total-energy calculation, so this package's usual Gamma-only default
   (``ir.py``/``nmr.py``/``xas.py``) is not appropriate here. ``ISMEAR``
   defaults to ``-5`` (tetrahedron method, the standard accurate choice
   for insulator/semiconductor DOS) but falls back to ``0`` (Gaussian)
   with a warning if the given k-mesh is a single Gamma point (tetrahedra
   need a real mesh to build from -- see ``vasp_binary.
   is_single_gamma_kpoint``).
2. ``photoemission_spectrum``/``atom_subset_photoemission_spectrum`` parse
   a finished calculation's ``vasprun.xml`` into a ``core.Spectrum``
   (positions in eV, intensities = weighted PDOS), with the per-element/
   orbital breakdown preserved in ``metadata["pdos_by_element_orbital"]``.
3. ``compare_bulk_defect_pdos`` -- the module's deliverable -- puts a bulk
   and a defect spectrum on the same (Fermi-referenced) energy axis and,
   if a ``gap_window`` is given, quantifies excess (defect-vs-bulk)
   spectral weight inside it, mirroring ``optical.subgap_absorption``'s
   excess-vs-bulk pattern for the same "is there extra signal where bulk
   has none" question in a different technique.

Fermi-level referencing -- read before comparing any two spectra
------------------------------------------------------------------------
Neither pymatgen nor Galore shift a ``vasprun.xml``'s DOS energy axis to
the calculation's own Fermi level automatically (confirmed directly
against ``pymatgen.io.vasp.outputs.Vasprun._parse_dos``: the raw
``<dos><total>`` energies are used as-is; ``efermi`` is stored and
returned separately, never subtracted at parse time). Comparing two raw,
unaligned energy axes from different calculations (bulk vs. defect, or
even two supercells of different size) is not meaningful the same way
comparing unaligned ``xas.py`` core-level spectra isn't (see that
module's docstring) -- each calculation's own Fermi level is a different
absolute reference. ``align_to_efermi=True`` (default, on every
public spectrum function here) subtracts that calculation's own
``Vasprun.efermi`` before returning; the raw value is preserved in
``metadata["efermi_eV"]``.

That also settles the charged-supercell question this module is
otherwise exposed to. The energy grid and ``efermi`` come from the *same*
vasprun and carry the *same* arbitrary electrostatic zero, so ``E - E_F``
is invariant under a rigid potential shift: the offset ``charge.py``
exists to remove has already cancelled, and there is deliberately no
``--alignment`` flag here -- adding one would double-count. Under
``align_to_efermi=False`` (``--no-align``) nothing cancels and the
caveat applies in full. A *separate* issue, which no alignment fixes: in
a charged supercell VASP's ``E_F`` sits in the partly occupied defect
level, so a Fermi-referenced spectrum there is on a well-defined scale
that is not the bulk's -- see ``docs/pitfalls.md``.

Occupied-only truncation -- read before trusting any spectrum from this module
------------------------------------------------------------------------------
UPS/XPS/HAXPES only ever probe **occupied** electrons -- a photon knocks
one out; there is no process by which they show an *empty* state. A raw
``vasprun.xml`` PDOS makes no such distinction: it includes the
unoccupied side (conduction band, empty minority-spin states, ...) right
alongside the occupied one, and neither pymatgen nor Galore filters it
out. Left unfiltered, this is not a cosmetic issue -- it is a real,
confirmed bug: on Na4Fe3(PO4)2(P2O7) (PBE+U gap 3.0 eV, wide enough for
this to be obviously wrong at a glance), a "valence-band" spectrum's
*dominant peak* sat at -3.29 eV, inside the gap **above** E_F -- empty,
minority-spin Fe 3d states, not anything a real measurement could ever
show. This went unnoticed while this module was originally developed
against CdTe purely because CdTe's ~0.7 eV PBE gap is too narrow for the
spurious above-E_F weight to visibly separate from the real valence-band
edge -- the bug was present the whole time, just invisible there.

``occupied_only=True`` (**default**, on every public spectrum function
here) fixes this by zeroing density above E_F in the raw ``CompleteDos``
*before* weighting/broadening -- see ``_truncate_occupied_dos`` for the
full mechanism and, importantly, why the order matters: truncating
*after* broadening is too late (a large unoccupied peak's Gaussian tail
has already spread weight down into the occupied side by then, and
cropping the output range afterwards can't undo that), whereas a hard
cutoff at E_F *before* broadening produces exactly the physically
expected soft, resolution-broadened zero-temperature Fermi edge. This is
a **behaviour change** from earlier versions of this module (which
included the unoccupied side unconditionally) -- ``occupied_only=False``
remains available for anyone who deliberately wants the full,
unfiltered DOS (e.g. cross-checking against the calculation's own DOS
plot), but should never be used for anything claiming to be a
photoemission spectrum.

A **second, independent** pitfall was found on the same system: with
semi-core POTCARs (``_pv``/``_sv``, e.g. treating Fe 3p as valence), the
resulting semi-core states are occupied (so ``occupied_only`` does
*not* remove them) but sit tens of eV below E_F and carry enormous
photoionisation cross-sections at typical XPS/UPS/HAXPES energies --
observed directly: the whole-cell spectrum's dominant peak was Fe 3p at
~50 eV binding energy, intensity 5.677, against 0.35 for the *entire*
genuine valence band. ``_warn_if_semicore_suspected`` gives a best-effort
heuristic warning (a heuristic energy-range check on the PDOS itself --
this module never has the POTCAR, only what ``vasprun.xml`` says the
result looks like, so it cannot *know* semi-core states are present,
only that something is suspiciously deep) when no explicit ``xmin`` was
given; the only real fix is an explicit ``xmin``/``xmax`` window that
isolates the true valence band for that specific material's POTCAR
choice, which this module cannot pick automatically.

Spin: summed, and recorded
--------------------------
Galore's reader adds the two channels of a spin-polarised PDOS, and so
does ``_site_projected_pdos``. That is what a measurement without spin
resolution sees, so it stays the default, but it used to happen without
a trace: a ferrimagnetic host (Na4Fe3(PO4)2(P2O7)) and a non-magnetic one
gave the same kind of ``Spectrum``. Every spectrum now carries
``metadata["spin_channels"]`` (1 or 2) and ``metadata["spin_treatment"]``
("not spin-polarised", "summed"). ``spin_resolved=True``
(``--spin-resolved``) also puts each channel's own broadened, weighted
spectrum in ``metadata["intensities_by_spin"]`` (``"up"``/``"down"``, on
``positions``); the total is unchanged and is their sum. Up and down are
VASP's labels for the cell as a whole: in an antiferromagnet each channel
mixes majority states of one sublattice with minority states of the
other, so use ``atom_subset_photoemission_spectrum`` for one sublattice.

Every ``Spectrum`` returned here has strictly **ascending** ``positions``,
regardless of ``flipx``/``align_to_efermi``. Galore's own energy grid is
built ascending; negating it for the binding-energy convention
(``flipx=True``, the default) leaves it descending, which is not just a
cosmetic detail -- ``numpy.interp`` (used by ``compare_bulk_defect_pdos``'s
``gap_excess`` and by any caller doing its own interpolation) *silently*
returns wrong values on a descending x-array rather than raising, and
trapezoidal integration would return the negated integral. ``_finalise_
spectrum`` re-sorts ``positions``/``intensities``/every per-element/
orbital array in lockstep after any sign flip, so this is not something
callers need to guard against themselves.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar

from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .core import Spectrum
from .inputs import pdos_incar
from .vasp_binary import is_single_gamma_kpoint, vasp_binary_for
from .vasp_electrons import resolve_nbands

__all__ = [
    "photoemission_available",
    "REGIMES",
    "WEIGHTING_INFO",
    "generate_pdos_calculation",
    "read_pdos_manifest",
    "photoemission_spectrum",
    "atom_subset_photoemission_spectrum",
    "compare_bulk_defect_pdos",
    "three_regime_spectra",
]

_MANIFEST_SCHEMA_VERSION = 1

# Common photoemission regimes -> the ``weighting`` string Galore expects
# (its *current* key names -- the older "xps"/"ups"/"haxpes" spellings are
# rejected by Galore itself, see the module docstring part 3).
REGIMES: dict[str, str] = {
    "UPS": "he2",
    "XPS": "alka",
    "HAXPES": "yeh_haxpes",
}

WEIGHTING_INFO: dict[str | None, str] = {
    "he2": (
        "UPS -- He(II) source, 40.8 eV. Tabulated photoionisation "
        "cross-sections (Yeh, J.J. and Lindau, I. (1985), Atomic Data "
        "and Nuclear Data Tables 32, pp 1-155)."
    ),
    "alka": (
        "XPS -- Al K-alpha source, 1486.6 eV. Tabulated cross-sections, "
        "Yeh & Lindau (1985), as above."
    ),
    "yeh_haxpes": (
        "HAXPES -- 8047.8 eV. Tabulated cross-sections, Yeh & Lindau "
        "(1985), as above."
    ),
    None: "Unweighted -- raw summed PDOS, no photoionisation cross-section applied.",
}
# Arbitrary float weightings (interpreted as a beam energy in keV, valid
# 1-1500 keV) aren't in this dict (there being infinitely many) -- they
# use the Scofield (1973) fit instead of the table above; see the module
# docstring part 3 and ``galore.get_cross_sections``.


def photoemission_available() -> bool:
    """True if Galore is *actually importable right now* -- not merely
    present on disk (see the module docstring part 1 for why Galore is
    optional at all: GPL v3, this package is MIT). Deliberately a real
    ``import galore``, not ``importlib.util.find_spec("galore") is not
    None``: a real, observed gap between the two -- Galore's own
    ``cross_sections.py`` still does ``from pkg_resources import
    resource_filename`` as of its latest PyPI release (0.9.2), which
    raises ``ModuleNotFoundError: No module named 'pkg_resources'`` the
    moment ``import galore`` actually runs if ``pkg_resources`` (shipped by
    ``setuptools``, not guaranteed present in every environment) isn't
    importable -- while ``find_spec("galore")`` still happily returns
    non-``None`` (the ``galore`` package *is* on disk; ``find_spec`` never
    executes it, so it can't see this). See ``_require_galore`` for the
    actionable message this specific failure gets, and its own comment for
    why this is a Galore bug, not a doped-spectra one."""
    try:
        import galore  # noqa: F401
    except ImportError:
        return False
    return True


def _require_galore() -> None:
    try:
        import galore  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == "pkg_resources":
            # A bug in Galore, not here: cross_sections.py's `from
            # pkg_resources import resource_filename` (still present as of
            # Galore's latest PyPI release, 0.9.2) assumes pkg_resources
            # (shipped by setuptools) is always importable, which it isn't
            # guaranteed to be. Already fixed on Galore's own master branch
            # -- commit 1e66eb9 (2024-10-08, "Package modernisation: Python
            # >= 3.9, pyproject.toml, tox", #57), which switched to
            # importlib.resources -- but 0.9.2 itself was tagged the day
            # *before* that fix landed (2024-10-07), and no release since
            # has picked it up (checked directly against the repo's tags,
            # not assumed).
            raise ImportError(
                "Galore is installed but failed to import because "
                "'pkg_resources' (part of setuptools) is not available in "
                "this environment -- Galore's own cross_sections.py still "
                "does `from pkg_resources import resource_filename` as of "
                "its latest PyPI release (0.9.2). This is a bug in Galore, "
                "not doped-spectra: already fixed on Galore's master "
                "branch (switched to importlib.resources) but not yet "
                "released to PyPI. Two workarounds:\n"
                '  1. pip install "setuptools<81" in this environment '
                "(setuptools's own deprecation warning recommends exactly "
                "this pin -- pkg_resources is slated for removal).\n"
                "  2. Install Galore directly from its master branch "
                "instead of PyPI:\n"
                '     pip install "galore[vasp] @ git+https://github.com/'
                'SMTG-Bham/galore.git"\n'
            ) from exc
        raise ImportError(
            "Galore is required for valence-band photoemission simulation "
            "but was not found. Install it with:\n"
            '  pip install "doped-spectra[photoemission]"\n'
            "Note: Galore is GPL v3 (not MIT, unlike doped-spectra "
            "itself) -- see photoemission.py's module docstring, part 1, "
            "before installing if that matters for your project."
        ) from exc


# ---------------------------------------------------------------------------
# Setup: relaxed (bulk/defect) supercell -> LORBIT=11 PDOS calculation
# ---------------------------------------------------------------------------


def generate_pdos_calculation(
    structure: Structure,
    output_dir: str | Path,
    kpoints: Kpoints,
    nbands: int | None = None,
    potcar_path: str | Path | None = None,
    nedos: int = 3000,
    incar_settings: dict | None = None,
) -> dict:
    """Write a single ``LORBIT=11`` VASP PDOS calculation for ``structure``,
    plus ``pdos_manifest.yaml`` -- mirrors ``optical.
    generate_optical_calculation``'s layout/return shape exactly (same
    "one calculation, required k-mesh, resolve_nbands" pattern; see the
    module docstring part 5 for why a required k-mesh matters here too).

    Parameters
    ----------
    structure
        The relaxed (bulk or defect) supercell.
    kpoints
        **Required, no Gamma-only default** -- DOS/PDOS convergence is
        slow with k-point density, same reasoning as ``optical.
        generate_optical_calculation``'s ``LOPTICS`` (see the module
        docstring part 5). If this resolves to a single Gamma point
        anyway (``vasp_binary.is_single_gamma_kpoint``), a warning fires
        and ``ISMEAR`` falls back from ``-5`` (tetrahedron) to ``0``
        (Gaussian) -- tetrahedra cannot be built from a single k-point.
    nbands
        Number of bands. If omitted, computed from ``potcar_path`` (then
        required) via ``vasp_electrons.resolve_nbands`` (shared with
        ``xas.py``/``optical.py``, not duplicated here) as
        ``ceil(3 * NELECT / 2)``. A converged PDOS needs enough
        unoccupied bands to resolve conduction-band-edge/defect states
        above E$_F$ the same way LOPTICS/ICORELEVEL=2 need them for their
        own transitions -- see ``vasp_electrons.NBANDS_MULTIPLIER``'s
        comment. If given explicitly and ``potcar_path`` is also
        available, checked against the doubled-occupied floor and a
        warning (not an error) fires if it looks too low.
    potcar_path
        A normal POTCAR for ``structure`` -- used only to estimate the
        occupied-band count (``vasp_electrons.neutral_nelect``, via
        ``vasp_electrons.resolve_nbands``) for the ``nbands`` default/
        sanity-check above; also copied verbatim into ``output_dir`` if
        given.
    nedos
        Forwarded to ``inputs.pdos_incar`` -- see there for why a
        generous energy grid matters (Galore resamples/broadens onto its
        own grid downstream, but a coarse ``NEDOS`` still throws away
        real structure before Galore ever sees it).
    incar_settings
        Forwarded to ``inputs.pdos_incar``.

    Returns
    -------
    dict with keys ``output_dir``, ``manifest_path``, ``incar``, ``nbands``
    (the value actually used, whether given or computed) -- reload
    ``manifest_path``'s provenance later via ``read_pdos_manifest``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nbands, recommended_nbands = resolve_nbands(
        structure, potcar_path, nbands, technique="a PDOS (LORBIT=11) calculation"
    )

    ismear = -5
    if is_single_gamma_kpoint(kpoints):
        warnings.warn(
            "generate_pdos_calculation: kpoints is a single Gamma point "
            f"({kpoints.kpts[0]}) -- the tetrahedron method (ISMEAR=-5) "
            "needs a real k-point mesh to build tetrahedra from, so "
            "ISMEAR=0 (Gaussian) is used instead. DOS/PDOS converges "
            "slowly with k-point density (the same class of problem as "
            "optical.py's LOPTICS, see this module's docstring part 5) -- "
            "converge against a denser k-mesh before trusting this PDOS, "
            "the same way NBANDS needs converging.",
            stacklevel=2,
        )
        ismear = 0

    incar = pdos_incar(nbands=nbands, ismear=ismear, nedos=nedos, user_incar_settings=incar_settings)

    Poscar(structure).write_file(output_dir / "POSCAR")
    incar.write_file(output_dir / "INCAR")
    kpoints.write_file(output_dir / "KPOINTS")
    if potcar_path is not None:
        copy_potcar_if_needed(potcar_path, output_dir / "POTCAR")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.photoemission.generate_pdos_calculation",
            "poscar_sha256": poscar_sha256(structure),
            "nbands": nbands,
            "nbands_recommended": recommended_nbands,
            "nedos": nedos,
            "ismear": ismear,
            "vasp_binary": vasp_binary_for(kpoints, incar),
        },
    }
    manifest_path = output_dir / "pdos_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {
        "output_dir": output_dir,
        "manifest_path": manifest_path,
        "incar": incar,
        "nbands": nbands,
    }


def read_pdos_manifest(output_dir: str | Path) -> dict:
    """Reload ``pdos_manifest.yaml``'s ``provenance`` (``nbands``/
    ``nbands_recommended``/``nedos``/``ismear``/``vasp_binary``/
    ``poscar_sha256``) -- written by ``generate_pdos_calculation`` but,
    unlike every other technique's manifest, not otherwise reloaded
    anywhere in this package: ``photoemission_spectrum`` takes a
    ``vasprun_path`` directly rather than reloading the manifest that led
    to it, so the manifest's own provenance had no reader of its own. This
    is that reader, for the same "check which VASP binary/NBANDS a
    submission script or later analysis should use without re-deriving
    them" use every other technique's manifest supports (see
    ``vasp_binary.py``'s module docstring).
    """
    output_dir = Path(output_dir)
    manifest = read_manifest(
        output_dir / "pdos_manifest.yaml", _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_pdos_calculation first",
    )
    return manifest["provenance"]


# ---------------------------------------------------------------------------
# Parse: vasprun.xml -> Galore-weighted Spectrum
# ---------------------------------------------------------------------------


def _load_vasprun_dos(vasprun_path: str | Path):
    """Parse ``vasprun_path`` exactly once (``parse_eigen=False``: not
    needed here, skipped for speed on large files) and return
    ``(complete_dos, efermi, structure)`` -- shared by every public
    function below so a whole-cell *and* an atom-subset spectrum from the
    same file never re-parse it twice, and so ``galore.process_pdos`` is
    always handed an already-loaded ``CompleteDos`` (see the module
    docstring part 2) rather than a path it would parse a second time
    itself.
    """
    from pymatgen.io.vasp.outputs import Vasprun

    vasprun = Vasprun(
        str(vasprun_path), parse_dos=True, parse_eigen=False, parse_potcar_file=False
    )
    return vasprun.complete_dos, vasprun.efermi, vasprun.final_structure


def _truncate_occupied_dos(complete_dos, efermi: float):
    """Return a **new** ``CompleteDos`` (the original is not mutated) with
    every density -- total and per-site/per-orbital -- zeroed for
    energies above ``efermi``, i.e. the unoccupied side.

    Why this exists (a real bug, not a hypothetical): UPS/XPS/HAXPES are
    photoemission techniques -- a photon knocks an *occupied* electron
    out of the material; there is no physical process by which they
    probe an empty state. But a plain ``vasprun.xml`` PDOS/``CompleteDos``
    includes the unoccupied side (conduction band, empty minority-spin
    d states, ...) with no distinction from the occupied side -- neither
    pymatgen nor Galore filters this out (confirmed directly: ``galore.
    process_pdos``/``read_vasprun_pdos`` pass every energy point straight
    through). Left unfiltered, a large unoccupied peak survives
    broadening/weighting and can dominate the "spectrum" entirely with
    something that could never actually be measured. Caught directly on
    Na4Fe3(PO4)2(P2O7) (PBE+U gap 3.0 eV -- wide enough for this to be
    obviously wrong at a glance): the dominant peak of a supposedly
    valence-band spectrum sat at -3.29 eV, i.e. *inside the gap above
    E_F* -- empty, minority-spin Fe 3d states, not anything a real UPS/
    XPS/HAXPES measurement could show. This went unnoticed on CdTe (this
    module's original development system) purely because CdTe's PBE gap
    (~0.7 eV) is too narrow for spurious above-E_F weight to visibly
    separate from the real valence-band edge -- the bug was there the
    whole time, just not visible. See ``occupied_only`` on
    ``photoemission_spectrum`` et al.

    **Order of operations matters**: this must run *before* Galore's own
    resampling/broadening (``galore.process_pdos``/``_broaden_and_
    weight``), never after. Truncating the already-broadened curve
    instead would be too late -- a large unoccupied-side peak's Gaussian
    tail has already spread weight *down* into the occupied side (the
    physically valid region) by the time you'd crop it, and cropping the
    output range afterwards cannot undo that contamination. Zeroing the
    *raw* density first means there is nothing there for the broadening
    kernel to spread from in the first place; a hard cutoff at E_F
    followed by broadening instead produces a smooth, resolution-
    broadened step *down* to zero right at E_F -- exactly the physically
    expected zero-temperature Fermi edge convolved with instrumental
    resolution, not an artefact.
    """
    from pymatgen.electronic_structure.dos import CompleteDos, Dos

    energies = complete_dos.energies
    mask = energies > efermi
    if not mask.any():
        return complete_dos  # nothing above E_F to remove; avoid a needless copy

    def _zeroed(densities_by_spin):
        return {
            spin: np.where(mask, 0.0, np.asarray(density, dtype=float))
            for spin, density in densities_by_spin.items()
        }

    total_dos = Dos(efermi, energies, _zeroed(complete_dos.densities))
    truncated_pdos = {
        site: {orbital: _zeroed(spins) for orbital, spins in orbitals.items()}
        for site, orbitals in complete_dos.pdos.items()
    }
    return CompleteDos(complete_dos.structure, total_dos, truncated_pdos)


# Heuristic-only energy threshold (eV, relative to E_F) below which
# non-zero density is flagged as "possibly semi-core" -- see
# _warn_if_semicore_suspected. Deliberately conservative: chosen to sit
# well below typical valence-band bottoms (usually within ~10-15 eV of
# E_F, even generously, e.g. O 2s in some oxides) but well above where
# semi-core levels from a _pv/_sv POTCAR tend to sit (tens of eV -- the
# motivating case, Fe 3p, was observed at ~50 eV binding energy) -- this
# errs toward missing genuinely deep valence structure (a false
# negative, silently allowed through) rather than warning on legitimate
# spectra (a false positive), since this is a heads-up, not a hard block.
_SEMICORE_SUSPICION_THRESHOLD_EV = -20.0


def _warn_if_semicore_suspected(complete_dos, efermi: float, xmin: float | None, caller: str) -> None:
    """Warn if ``complete_dos`` has non-zero density more than
    ``_SEMICORE_SUSPICION_THRESHOLD_EV`` below E_F *and* the caller
    didn't already restrict the window with an explicit ``xmin`` --
    the second pitfall found on Na4Fe3(PO4)2(P2O7): with semi-core
    POTCARs (``_pv``/``_sv``, e.g. treating Fe 3p as valence), those
    deep, narrow, atomic-like orbitals have enormous photoionisation
    cross-sections at typical XPS/UPS/HAXPES energies and can swamp the
    real valence-band signal entirely -- observed directly: the whole-
    cell spectrum's dominant peak was Fe 3p at ~50 eV binding energy,
    intensity 5.677, against 0.35 for the *entire* genuine valence band
    combined. ``occupied_only`` (``_truncate_occupied_dos``) does **not**
    fix this -- semi-core states are occupied, just implausibly deep, so
    they survive that truncation unchanged.

    This is a heuristic energy-range check on the ``CompleteDos`` this
    function already has, **not** POTCAR introspection (neither this
    function nor ``atom_subset_photoemission_spectrum`` has the POTCAR
    itself, only whatever ``vasprun.xml`` says the resulting PDOS looks
    like) -- it cannot know *why* deep structure is present, only that
    it is, so the message says "if this used a semi-core POTCAR",
    doesn't assert it. Silenced by passing an explicit ``xmin`` (the
    caller has then made a deliberate choice about the window, whatever
    it is) -- there is no way to auto-pick a safe ``xmin`` generically,
    since the real valence bandwidth varies by material.
    """
    if xmin is not None:
        return
    energies_rel_ef = complete_dos.energies - efermi
    deep = energies_rel_ef < _SEMICORE_SUSPICION_THRESHOLD_EV
    if not deep.any():
        return
    if not np.any(np.asarray(complete_dos.get_densities())[deep] > 0):
        return
    warnings.warn(
        f"{caller}: this PDOS has non-zero density more than "
        f"{-_SEMICORE_SUSPICION_THRESHOLD_EV:g} eV below E_F -- if the "
        "POTCAR used semi-core valence electrons (e.g. an _pv/_sv "
        "variant treating a shallow core shell as valence), those "
        "states have enormous photoionisation cross-sections at typical "
        "XPS/UPS/HAXPES energies and can dominate the weighted spectrum "
        "entirely, drowning out the real valence band (observed "
        "directly on Na4Fe3(PO4)2(P2O7) with a semi-core POTCAR: the "
        "whole-spectrum's dominant peak was Fe 3p at ~50 eV binding "
        "energy, intensity 5.677, vs. 0.35 for the entire genuine "
        "valence band -- occupied_only does not catch this, since "
        "semi-core states are occupied, just implausibly deep). This is "
        "a heuristic energy-range check on the PDOS itself, not POTCAR "
        "introspection -- pass an explicit xmin (in the same raw, non-"
        f"Fermi-aligned convention as this function's own xmin parameter "
        f"-- e.g. xmin=efermi-15={efermi - 15.0:g} -- to isolate the true "
        "valence band) to silence this warning.",
        stacklevel=3,
    )


def _finalise_spectrum(
    pdos_data: dict,
    efermi: float | None,
    align_to_efermi: bool,
    flipx: bool,
    extra_metadata: dict,
    by_spin: dict | None = None,
) -> Spectrum:
    """Shared energy-axis handling (Fermi alignment, binding-energy sign
    flip, ascending re-sort) + ``Spectrum`` assembly for both
    ``photoemission_spectrum`` and ``atom_subset_photoemission_spectrum``
    -- both start from a Galore-shaped ``{"El": {"energy": ..., "s":
    ..., ...}}`` dict, just built differently upstream (whole-cell via
    ``galore.process_pdos``, atom-subset via ``_broaden_and_weight``);
    everything from here on is identical, so it isn't duplicated between
    the two. ``by_spin`` (``_spin_channels``) is each spin channel's own
    dict of that shape, on the same grid; their totals go into
    ``metadata["intensities_by_spin"]``.
    """
    energies = next(iter(pdos_data.values()))["energy"].copy()
    if align_to_efermi:
        if efermi is None:
            raise ValueError("align_to_efermi=True but no efermi is available")
        energies = energies - efermi
    if flipx:
        # Binding-energy convention (occupied valence states -> positive
        # binding energy), applied *after* Galore's own broadening/
        # weighting -- never via galore.process_pdos's own flipx, see the
        # module docstring's empirical-finding box. Galore's own energy
        # grid is built ascending, so this negation alone leaves
        # `energies` strictly *descending* -- fixed below (the sort),
        # not here, since the reordering has to touch every array
        # (`total`/`per_element_orbital`) in lockstep, not just this one.
        energies = -energies

    total = np.zeros_like(energies)
    per_element_orbital: dict[str, dict[str, np.ndarray]] = {}
    for element, orbitals in pdos_data.items():
        per_element_orbital[element] = {}
        for orbital, values in orbitals.items():
            if orbital == "energy":
                continue
            per_element_orbital[element][orbital] = np.asarray(values)
            total += values
    intensities_by_spin = {
        label: sum(np.asarray(values) for orbitals in channel.values()
                   for orbital, values in orbitals.items() if orbital != "energy")
        for label, channel in (by_spin or {}).items()
    }

    if flipx:
        # Undo the descending order flipx just introduced: a Spectrum
        # with decreasing positions silently breaks anything that
        # assumes an ascending grid -- np.interp (used by e.g.
        # compare_bulk_defect_pdos's gap_excess and by any caller doing
        # its own interpolation) gives *wrong, not erroring* results on
        # a descending x, and np.trapz/trapezoid integration would
        # return the negated integral. flipx=True is this module's own
        # default, so this must be handled here, not left as a footgun
        # documented-and-hoped-nobody-hits-it -- every Spectrum this
        # module returns is ascending regardless of flipx/align_to_efermi.
        order = np.argsort(energies, kind="stable")
        energies = energies[order]
        total = total[order]
        for element in per_element_orbital:
            for orbital, values in per_element_orbital[element].items():
                per_element_orbital[element][orbital] = values[order]
        intensities_by_spin = {label: values[order] for label, values in intensities_by_spin.items()}

    md = {
        "technique": "photoemission",
        "efermi_eV": efermi,
        "aligned_to_efermi": align_to_efermi,
        "flipx": flipx,
        "pdos_by_element_orbital": per_element_orbital,
        **({"intensities_by_spin": intensities_by_spin} if by_spin else {}),
        **extra_metadata,
    }
    return Spectrum(
        positions=energies, intensities=total, kind="photoemission", units="eV",
        is_stick=False,  # Galore-broadened, dense PDOS curve
        metadata=md,
    )


def photoemission_spectrum(
    vasprun_path: str | Path,
    weighting: str | float | None = "alka",
    gaussian: float | None = 0.3,
    lorentzian: float | None = None,
    sampling: float = 0.01,
    xmin: float | None = None,
    xmax: float | None = None,
    align_to_efermi: bool = True,
    flipx: bool = True,
    occupied_only: bool = True,
    metadata: dict | None = None,
    spin_resolved: bool = False,
) -> Spectrum:
    """Whole-cell valence-band photoemission spectrum from a finished
    PDOS calculation's ``vasprun.xml``, via ``galore.process_pdos`` --
    see the module docstring parts 2-3 for exactly what that call does
    and what ``weighting`` means.

    Parameters
    ----------
    vasprun_path
        Path to a ``vasprun.xml`` (or ``.xml.gz``) from a ``LORBIT=11``
        calculation -- e.g. ``generate_pdos_calculation``'s output.
    weighting
        ``None`` (unweighted), one of ``REGIMES``'s values (``"he2"``/
        ``"alka"``/``"yeh_haxpes"`` -- UPS/XPS/HAXPES respectively), or
        an arbitrary ``float`` beam energy in keV (``1 <= x <= 1500``,
        Scofield (1973) fit) for a HAXPES energy other than the tabulated
        preset. See ``WEIGHTING_INFO``/the module docstring part 3.
    gaussian, lorentzian
        FWHM (eV) of the corresponding broadening kernel, forwarded to
        ``galore.process_pdos`` (Lorentzian applied first, then
        Gaussian, matching Galore's own order -- typically Gaussian for
        instrumental resolution, Lorentzian for core-hole/lifetime
        broadening if modelling that too; ``None`` disables a kernel).
    sampling
        Energy-grid spacing (eV) Galore resamples onto, forwarded as
        ``galore.process_pdos``'s ``sampling``.
    xmin, xmax
        Energy window (eV, in the *original*, non-Fermi-aligned,
        non-flipped convention -- i.e. before ``align_to_efermi``/
        ``flipx`` are applied), forwarded to ``galore.process_pdos``. If
        ``None`` (default), Galore auto-ranges with a 5% pad. Also used
        by ``occupied_only``'s semi-core heuristic warning -- see there.
    align_to_efermi
        Subtract this calculation's own ``Vasprun.efermi`` before
        returning -- **default True**, see the module docstring's
        Fermi-referencing section for why raw vasprun.xml DOS energies
        are not comparable across calculations without this.
    flipx
        Negate the (already Fermi-aligned, if requested) energy axis so
        occupied valence states come out as positive binding energies
        (the conventional photoemission plotting convention, matching
        ``xps.py``'s own sign convention for consistency within this
        package) -- **default True**. Implemented as a plain negation by
        this module itself, never via ``galore.process_pdos``'s own
        ``flipx`` (see the module docstring's empirical-finding box for
        why that one is unsafe with auto-ranged limits).
    occupied_only
        Zero out density above E_F *before* weighting/broadening --
        **default True**, and it should almost never be ``False``: UPS/
        XPS/HAXPES only ever probe *occupied* electrons, but a raw
        ``vasprun.xml`` PDOS includes the unoccupied side too (conduction
        band, empty minority-spin states, ...) with nothing to
        distinguish it. Left in, unoccupied structure can dominate the
        weighted spectrum with something no real measurement could ever
        show -- caught directly on Na4Fe3(PO4)2(P2O7) (PBE+U gap 3.0 eV):
        the "valence-band" spectrum's dominant peak sat at -3.29 eV,
        *inside the gap above E_F* -- empty, minority-spin Fe 3d states.
        This is a **behaviour change** from earlier versions of this
        module (which included the unoccupied side unconditionally); it
        went unnoticed on CdTe purely because CdTe's ~0.7 eV PBE gap is
        too narrow for the spurious weight to visibly separate from the
        real valence-band edge -- see ``_truncate_occupied_dos``'s
        docstring for the full story and why truncation must happen
        *before* broadening (not after: a hard E_F cutoff followed by
        broadening produces the physically expected soft
        zero-temperature Fermi edge; broadening first and cropping after
        does not undo the contamination already smeared into the
        occupied side by then). Set ``False`` only to deliberately
        inspect the full, unfiltered DOS (e.g. sanity-checking against
        the calculation's own DOS plot) -- not for anything claiming to
        be a photoemission spectrum.
    metadata
        Merged into the returned ``Spectrum.metadata``.
    spin_resolved
        Also return each spin channel's own spectrum, in
        ``metadata["intensities_by_spin"]`` (``"up"``/``"down"``, on
        ``positions``). The total stays the sum of the two, which is what
        the default gives without saying which channel a feature is in
        (module docstring, "Spin"). Raises for a calculation with one
        spin channel.

    Returns
    -------
    ``Spectrum`` (``kind="photoemission"``, ``units="eV"``) with the
    total (summed over element/orbital, and over spin:
    ``metadata["spin_treatment"]``) weighted intensity as
    ``intensities``, and the per-element/orbital breakdown in
    ``metadata["pdos_by_element_orbital"]`` (e.g. for a finer plot via
    ``galore.plot.plot_pdos`` directly, or ``plotting.plot_photoemission_
    comparison`` here).
    """
    _require_galore()
    import galore

    complete_dos, efermi, _structure = _load_vasprun_dos(vasprun_path)

    _warn_if_semicore_suspected(complete_dos, efermi, xmin, "photoemission_spectrum")
    if occupied_only:
        complete_dos = _truncate_occupied_dos(complete_dos, efermi)

    pdos_data = galore.process_pdos(
        input=complete_dos,
        gaussian=gaussian,
        lorentzian=lorentzian,
        weighting=weighting,
        sampling=sampling,
        xmin=xmin,
        xmax=xmax,
        flipx=False,  # see the module docstring's empirical-finding box
    )
    spin_record, by_spin = _spin_channels(
        complete_dos, spin_resolved, lambda spin: _element_pdos(complete_dos, spin),
        gaussian, lorentzian, weighting, sampling, xmin, xmax,
    )

    return _finalise_spectrum(
        pdos_data,
        efermi,
        align_to_efermi,
        flipx,
        {
            "weighting": weighting,
            "gaussian_fwhm_eV": gaussian,
            "lorentzian_fwhm_eV": lorentzian,
            "vasprun_path": str(vasprun_path),
            "occupied_only": occupied_only,
            **spin_record,
            **(metadata or {}),
        },
        by_spin,
    )


# ---------------------------------------------------------------------------
# Atom-subset projection -- our own composition on top of pymatgen +
# Galore's public primitives, NOT a native Galore feature; see the module
# docstring part 4.
# ---------------------------------------------------------------------------


def _spin_density(dos, spin=None) -> np.ndarray:
    """One orbital's density: the two channels added, as Galore's reader
    does (``spin=None``), or one of them."""
    from pymatgen.electronic_structure.core import Spin

    if spin is not None:
        return np.asarray(dos.densities[spin], dtype=float)
    densities = dos.densities[Spin.up]
    if len(dos.densities) > 1:
        densities = densities + dos.densities[Spin.down]
    return densities


def _element_pdos(complete_dos, spin) -> dict:
    """``galore.formats.read_vasprun_pdos`` for one spin channel: the
    whole cell's ``{element: {"energy": ..., orbital: ...}}``."""
    pdos_data: dict = {}
    for element in complete_dos.structure.symbol_set:
        pdos_data[element] = {"energy": complete_dos.energies}
        spd = complete_dos.get_element_spd_dos(element)
        for orbital_type in sorted(spd, key=lambda orbital: orbital.value):
            pdos_data[element][orbital_type.name] = _spin_density(spd[orbital_type], spin)
    return pdos_data


def _spin_channels(complete_dos, spin_resolved: bool, pdos_of, gaussian, lorentzian, weighting, sampling,
                   xmin, xmax) -> tuple[dict, dict | None]:
    """``(record, by_spin)``: what was done about spin, for the metadata;
    and, for ``spin_resolved``, each channel's broadened and weighted PDOS
    (``pdos_of(spin)`` builds its input), on the grid of the total."""
    from pymatgen.electronic_structure.core import Spin

    if len(complete_dos.densities) < 2:
        if spin_resolved:
            raise ValueError(
                "spin_resolved=True, but this DOS has one spin channel (an ISPIN = 1 calculation): "
                "there is nothing to resolve."
            )
        return {"spin_channels": 1, "spin_treatment": "not spin-polarised"}, None
    if not spin_resolved:
        return {"spin_channels": 2, "spin_treatment": "summed"}, None
    by_spin = {
        label: _broaden_and_weight(pdos_of(spin), gaussian, lorentzian, weighting, sampling, xmin, xmax)
        for label, spin in (("up", Spin.up), ("down", Spin.down))
    }
    return {"spin_channels": 2, "spin_treatment": "summed, with each channel in intensities_by_spin"}, by_spin


def _site_projected_pdos(complete_dos, site_indices, structure=None, spin=None) -> dict:
    """{element_symbol: {"energy": ..., orbital: ...}} summed only over
    ``site_indices`` -- grouped by each site's own element (not merged
    into one blob) so downstream cross-section weighting still applies
    per-element correctly even for a mixed-species subset. See the module
    docstring part 4. ``spin``: one channel instead of their sum.
    """
    structure = structure if structure is not None else complete_dos.structure
    if not site_indices:
        raise ValueError("site_indices is empty")

    by_element: dict[str, dict] = {}
    for idx in site_indices:
        if not 0 <= idx < len(structure):
            raise IndexError(f"site index {idx} out of range for a {len(structure)}-site structure")
        site = structure[idx]
        symbol = site.specie.symbol
        spd = complete_dos.get_site_spd_dos(site)
        bucket = by_element.setdefault(symbol, {})
        for orbital_type, dos in spd.items():
            bucket[orbital_type] = dos if orbital_type not in bucket else bucket[orbital_type] + dos

    pdos_data: dict = {}
    for symbol, spd in by_element.items():
        pdos_data[symbol] = {"energy": complete_dos.energies}
        for orbital_type, dos in spd.items():
            pdos_data[symbol][orbital_type.name] = _spin_density(dos, spin)
    return pdos_data


def _broaden_and_weight(
    pdos_data: dict,
    gaussian: float | None,
    lorentzian: float | None,
    weighting,
    sampling: float,
    xmin: float | None,
    xmax: float | None,
) -> dict:
    """Resample -> broaden -> (optionally) weight, for a pdos_data dict
    built ourselves (``_site_projected_pdos``) rather than read by
    Galore's own file-reading shortcut -- the *exact same* per-orbital
    pipeline ``galore.process_pdos`` runs internally (compared line-by-
    line against its source while writing this), built from Galore's own
    public primitives (``galore.auto_limits``, ``galore.xy_to_1d``,
    ``galore.broaden``, ``galore.get_cross_sections``, ``galore.
    apply_orbital_weights``) since ``process_pdos`` itself has no
    "already-built dict" input mode. See the module docstring part 4.
    """
    import galore

    d = sampling
    limits = [galore.auto_limits(data["energy"], padding=0.05) for data in pdos_data.values()]
    xmins, xmaxes = zip(*limits)
    resolved_xmax = xmax if xmax is not None else max(xmaxes)
    resolved_xmin = xmin if xmin is not None else min(xmins)
    x_values = np.arange(resolved_xmin, resolved_xmax, d)

    out: dict = {}
    for label, el_data in pdos_data.items():
        out[label] = {"energy": x_values}
        for orbital, orb_data in el_data.items():
            if orbital == "energy" or orb_data is None:
                continue
            xy_data = np.column_stack([el_data["energy"], orb_data])
            broadened = galore.xy_to_1d(xy_data, x_values)
            if lorentzian:
                broadened = galore.broaden(broadened, d=d, dist="lorentzian", width=lorentzian)
            if gaussian:
                broadened = galore.broaden(broadened, d=d, dist="gaussian", width=gaussian)
            out[label][orbital] = broadened

    if weighting:
        cross_sections = galore.get_cross_sections(weighting, elements=list(pdos_data.keys()))
        out = galore.apply_orbital_weights(out, cross_sections)
    return out


def atom_subset_photoemission_spectrum(
    vasprun_path: str | Path,
    site_indices,
    weighting: str | float | None = "alka",
    gaussian: float | None = 0.3,
    lorentzian: float | None = None,
    sampling: float = 0.01,
    xmin: float | None = None,
    xmax: float | None = None,
    align_to_efermi: bool = True,
    flipx: bool = True,
    occupied_only: bool = True,
    metadata: dict | None = None,
    spin_resolved: bool = False,
) -> Spectrum:
    """Valence-band photoemission spectrum projected onto a chosen
    **subset** of atoms (e.g. the two Te-Te dimer sites next to a
    defect) -- the electronic-structure counterpart of
    ``phonons``/mode-character's vibrational weight-on-a-motif idea.

    Galore has no native support for this (only whole-element grouping,
    see the module docstring part 4) -- this composes pymatgen's
    per-site DOS with Galore's own public broadening/weighting
    primitives instead of reimplementing them; see
    ``_site_projected_pdos``/``_broaden_and_weight``.

    Parameters
    ----------
    vasprun_path
        Path to a ``vasprun.xml``/``.xml.gz`` from a ``LORBIT=11``
        calculation.
    site_indices
        0-based atom indices (pymatgen ``Structure`` ordering, i.e. the
        same indices as ``vasprun.final_structure``/the POSCAR the
        calculation ran with) to sum the PDOS over -- e.g. the two Te
        dimer sites, ``site_indices=[37, 55]``.
    weighting, gaussian, lorentzian, sampling, xmin, xmax, align_to_efermi,
    flipx, occupied_only, metadata, spin_resolved
        Same meaning as ``photoemission_spectrum``. ``occupied_only``
        (default ``True``) truncates ``complete_dos`` to the occupied
        side *before* ``_site_projected_pdos``/``_broaden_and_weight``
        run, for the same reason and in the same order as
        ``photoemission_spectrum`` -- see ``_truncate_occupied_dos``.

    Returns
    -------
    ``Spectrum`` (``kind="photoemission"``), with
    ``metadata["projection"] = "atom_subset"`` and
    ``metadata["site_indices"]`` recording which atoms were summed, and
    the per-element (not per-atom -- pymatgen's ``get_site_spd_dos`` is
    per-site, but this module still groups the *output* by element, see
    ``_site_projected_pdos``) breakdown in
    ``metadata["pdos_by_element_orbital"]``.
    """
    _require_galore()

    site_indices = list(site_indices)
    complete_dos, efermi, structure = _load_vasprun_dos(vasprun_path)

    _warn_if_semicore_suspected(complete_dos, efermi, xmin, "atom_subset_photoemission_spectrum")
    if occupied_only:
        complete_dos = _truncate_occupied_dos(complete_dos, efermi)

    pdos_data = _site_projected_pdos(complete_dos, site_indices, structure)
    weighted = _broaden_and_weight(pdos_data, gaussian, lorentzian, weighting, sampling, xmin, xmax)
    spin_record, by_spin = _spin_channels(
        complete_dos, spin_resolved, lambda spin: _site_projected_pdos(complete_dos, site_indices, structure, spin),
        gaussian, lorentzian, weighting, sampling, xmin, xmax,
    )

    return _finalise_spectrum(
        weighted,
        efermi,
        align_to_efermi,
        flipx,
        {
            "projection": "atom_subset",
            "site_indices": site_indices,
            "weighting": weighting,
            "gaussian_fwhm_eV": gaussian,
            "lorentzian_fwhm_eV": lorentzian,
            "vasprun_path": str(vasprun_path),
            "occupied_only": occupied_only,
            **spin_record,
            **(metadata or {}),
        },
        by_spin,
    )


# ---------------------------------------------------------------------------
# Defect analysis -- the module's deliverable
# ---------------------------------------------------------------------------


def compare_bulk_defect_pdos(
    bulk_vasprun: str | Path,
    defect_vasprun: str | Path,
    gap_window: tuple[float, float] | None = None,
    weighting: str | float | None = "alka",
    gaussian: float | None = 0.3,
    lorentzian: float | None = None,
    align_to_efermi: bool = True,
    flipx: bool = True,
    occupied_only: bool = True,
    metadata: dict | None = None,
) -> dict:
    """Bulk vs. defect valence-band photoemission spectra on a common,
    Fermi-referenced energy axis -- defect states introduced inside the
    gap show up directly as spectral weight the bulk spectrum has none
    of at that energy.

    Both ``vasprun.xml`` are processed identically (same ``weighting``/
    broadening/``align_to_efermi``/``flipx``) via ``photoemission_
    spectrum``, so any difference between them is physical, not a
    processing artefact. As with ``xas.py``'s core-level comparisons (see
    that module's docstring), Fermi-alignment only gives a *relative*,
    self-consistent energy zero for **this pair** of calculations -- not
    an absolute binding-energy scale directly comparable to experiment
    (no vacuum level in a periodic-cell calculation).

    For the atom-subset ("just the defect motif's own atoms") version of
    this same comparison -- e.g. the Te-Te dimer's specific contribution
    -- call ``atom_subset_photoemission_spectrum`` on ``bulk_vasprun``/
    ``defect_vasprun`` yourself with the corresponding ``site_indices``
    in each cell, instead of ``photoemission_spectrum``; there is no
    separate ``compare_*`` wrapper for that case since choosing
    corresponding atom indices in the bulk vs. defect supercells is
    inherently case-specific (e.g. the bulk cell has no dimer at all) and
    not something this function can decide generically.

    Parameters
    ----------
    bulk_vasprun, defect_vasprun
        Paths to each calculation's ``vasprun.xml``/``.xml.gz``.
    gap_window
        ``(e_min, e_max)`` (eV, in the same aligned/flipped convention as
        the returned spectra) to quantify excess defect-vs-bulk spectral
        weight over -- typically the bulk supercell's own gap, from a
        separate band-structure/DOS calculation, not derived from these
        spectra. If given, mirrors ``optical.subgap_absorption``'s
        excess-vs-bulk pattern: ``bulk`` is interpolated onto ``defect``'s
        grid inside the window, ``excess = defect - bulk`` (not clipped,
        so a *negative* excess -- defect showing *less* weight than bulk
        -- stays visible), and the trapezoidal integral of the excess
        (negative contributions clipped to zero first, so a real
        in-gap peak isn't partially cancelled by unrelated noise
        elsewhere in the window) is a single scalar summary. If omitted
        (default), no excess is computed -- only the two spectra.
    weighting, gaussian, lorentzian, align_to_efermi, flipx, occupied_only
        Forwarded to ``photoemission_spectrum`` for both calculations --
        including ``occupied_only`` (default ``True``): the "defect
        states in the gap" this function's whole purpose is to surface
        must be occupied ones a real UPS/XPS/HAXPES measurement could
        show, not unoccupied states that happen to sit in the gap too
        (see ``photoemission_spectrum``'s ``occupied_only`` docstring for
        exactly the failure mode -- an unoccupied Fe 3d peak sitting
        *inside the gap*, which without this would look identical to a
        genuine in-gap defect state to ``gap_excess`` below).
    metadata
        Merged into both returned spectra's ``metadata`` (before the
        ``"role"`` tag below).

    Returns
    -------
    dict with keys ``"bulk"``, ``"defect"`` (``Spectrum``, each stamped
    ``metadata["role"]``) and, if ``gap_window`` was given, ``"gap_excess"``
    -- a dict with ``energies_eV``, ``intensity_defect``,
    ``intensity_bulk`` (bulk interpolated onto the defect grid),
    ``excess_intensity``, ``integrated_excess`` (eV, trapezoidal, negative
    clipped as above).
    """
    base_metadata = metadata or {}
    bulk = photoemission_spectrum(
        bulk_vasprun, weighting=weighting, gaussian=gaussian, lorentzian=lorentzian,
        align_to_efermi=align_to_efermi, flipx=flipx, occupied_only=occupied_only,
        metadata={"role": "bulk", **base_metadata},
    )
    defect = photoemission_spectrum(
        defect_vasprun, weighting=weighting, gaussian=gaussian, lorentzian=lorentzian,
        align_to_efermi=align_to_efermi, flipx=flipx, occupied_only=occupied_only,
        metadata={"role": "defect", **base_metadata},
    )

    result = {"bulk": bulk, "defect": defect}

    if gap_window is not None:
        e_min, e_max = gap_window
        if e_min >= e_max:
            raise ValueError(f"gap_window must be (e_min, e_max) with e_min < e_max, got {gap_window}")
        mask = (defect.positions >= e_min) & (defect.positions <= e_max)
        if not mask.any():
            raise ValueError(f"gap_window {gap_window} does not overlap the defect spectrum's energy range")

        energies = defect.positions[mask]
        intensity_defect = defect.intensities[mask]
        intensity_bulk = np.interp(energies, bulk.positions, bulk.intensities)
        excess = intensity_defect - intensity_bulk
        trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy>=2.0 renamed trapz
        integrated = float(trapezoid(np.clip(excess, 0.0, None), energies))

        result["gap_excess"] = {
            "energies_eV": energies,
            "intensity_defect": intensity_defect,
            "intensity_bulk": intensity_bulk,
            "excess_intensity": excess,
            "integrated_excess": integrated,
        }

    return result


def three_regime_spectra(
    vasprun_path: str | Path,
    regimes: dict[str, str | float] = REGIMES,
    gaussian: float | None = 0.3,
    lorentzian: float | None = None,
    align_to_efermi: bool = True,
    flipx: bool = True,
    occupied_only: bool = True,
    metadata: dict | None = None,
) -> dict[str, Spectrum]:
    """UPS/XPS/HAXPES spectra (or any other ``{label: weighting}``
    mapping, default ``REGIMES``) from the **same** PDOS calculation --
    "free" once that one calculation exists, since no new VASP run is
    needed, only three different photoionisation-cross-section
    weightings of the same underlying PDOS (three ``galore.
    process_pdos`` calls on the same ``vasprun.xml``). See
    ``plotting.plot_photoemission_regimes`` for the overlay this feeds.

    Parameters
    ----------
    vasprun_path
        Path to a ``vasprun.xml``/``.xml.gz`` from a ``LORBIT=11``
        calculation.
    regimes
        ``{label: weighting}`` -- default ``REGIMES`` (``"UPS"``:
        ``"he2"``, ``"XPS"``: ``"alka"``, ``"HAXPES"``: ``"yeh_haxpes"``).
        Pass a custom mapping to compare, e.g., a specific HAXPES beam
        energy instead of the tabulated preset (``{"HAXPES @ 6 keV": 6.0}``).
    gaussian, lorentzian, align_to_efermi, flipx, occupied_only, metadata
        Forwarded to ``photoemission_spectrum`` for every regime --
        including ``occupied_only`` (default ``True``, see that
        function's docstring): all three regimes are still UPS/XPS/
        HAXPES, none of which can show unoccupied states.

    Returns
    -------
    ``{label: Spectrum}``, each stamped ``metadata["regime"] = label``.
    """
    return {
        name: photoemission_spectrum(
            vasprun_path,
            weighting=weighting,
            gaussian=gaussian,
            lorentzian=lorentzian,
            align_to_efermi=align_to_efermi,
            flipx=flipx,
            occupied_only=occupied_only,
            metadata={"regime": name, **(metadata or {})},
        )
        for name, weighting in regimes.items()
    }
