"""NMR: chemical shieldings (LCHIMAG) and electric-field-gradient/quadrupolar
parameters (LEFG), on the same setup/parse contract as ``ir.py``.

Target systems (both first-rank, not primary/secondary)
---------------------------------------------------------
- **CdTe**: ¹¹³Cd and ¹²⁵Te are both spin-1/2 -> no quadrupole moment, no
  EFG signal at all -- the shielding (LCHIMAG) route is the *only* one that
  applies to the host lattice itself.
- **CdTe:Cl**: ³⁵Cl (spin-3/2, the substitutional dopant on the Te site,
  Cl_Te) is quadrupolar -> the EFG (LEFG) route applies. At a perfect
  zinc-blende site every atom sits on a T_d point (4-3m), which forces the
  EFG tensor to vanish by symmetry (T_d has no rank-2 invariant besides the
  trace, and the EFG is traceless) -- so on-site EFG is a purely
  defect-induced signal: a lone Cl_Te substituent lowers the local symmetry
  just enough to give ³⁵Cl (and its neighbours) a small but nonzero EFG,
  and pairing it with a nearby V_Cd to form the compensated "A-center"
  (V_Cd-Cl_Te, the textbook II-VI acceptor-donor pair) breaks T_d much more
  strongly -- the EFG at the Cl site (and Cq/eta from it) is a sensitive,
  chemically specific probe of exactly that pairing, and is the target
  use case for the EFG half of this module.

Workflow (mirrors ir.py's generate_ir_calculation/parse_force_sets/
gamma_point_ir_spectrum split)
--------------------------------------------------------------------
1. ``generate_nmr_calculation`` writes POSCAR/INCAR/KPOINTS for one
   ``calc_type`` ("shielding" -> ``inputs.nmr_shielding_incar``, "efg" ->
   ``inputs.nmr_efg_incar``) plus a minimal ``nmr_manifest.yaml``
   (schema_version, calc_type, POSCAR hash -- deliberately much smaller
   than ``raman_manifest.yaml``: there's no mode/step grid here, just one
   directory).
2. ``parse_nmr_calculation`` reloads that manifest (or infers ``calc_type``
   straight from the OUTCAR's own ``LCHIMAG``/``NMR quadrupolar
   parameters`` flags if there's no manifest) and returns a structured
   ``NMRResult``.
3. ``nmr_shifts`` turns per-site ``sigma_iso`` into referenced shifts;
   ``shifts_vs_distance`` is the actual defect-physics deliverable (see
   its docstring and ``plotting.plot_shifts_vs_distance``);
   ``nmr_stick_spectrum`` gives the simulated-lineshape view for
   completeness.

Parsing backend and VASP-6 sign/convention notes
--------------------------------------------------
**Shielding (LCHIMAG) -- hand-rolled parser, not pymatgen.** A real VASP
6.6.0 LCHIMAG OUTCAR (``tests/data/CdTe_bulk_LCHIMAG_OUTCAR``, CdTe bulk, 64
atoms) made it clear that ``pymatgen.io.vasp.outputs.Outcar.
read_chemical_shielding()`` does not match real output: it looks for a
"valence only" sub-table structure that this OUTCAR doesn't have, and
raises ``IndexError: list index out of range`` -- worse, ``Outcar.
__init__`` calls it *unconditionally* the moment it sees ``LCHIMAG=T``, so
merely constructing ``Outcar(outcar_path)`` on a real shielding OUTCAR
crashes before any other field can be recovered either. Rather than
adjusting the INCAR to dodge whatever table shape pymatgen expects, this
module now parses VASP's own

  ``CSA tensor (J. Mason, Solid State Nucl. Magn. Reson. 2, 285 (1993))``

block directly as text (``_parse_csa_block``), which every LCHIMAG=T OUTCAR
prints unconditionally. Its real layout (confirmed against the file above,
not assumed from the wiki):

- A header, then two side-by-side column groups, ``EXCLUDING G=0
  CONTRIBUTION`` and ``INCLUDING G=0 CONTRIBUTION`` (see "G=0 handling"
  below).
- Per ion: three rows (``BDIR`` = 1, 2, 3 -- the applied-field direction)
  each giving the induced-field tensor's X/Y/Z row for *both* columns side
  by side, followed by one parenthesised summary line ``( iso_shield  span
  skew )`` per column, e.g. (ion 1, Cd, ``CdTe_vCd0_LCHIMAG_ISPIN1_OUTCAR``,
  real file)::

      1     1    2604.9476  179.7286  -0.3744    3077.0125  240.6988  -0.5337
            2     179.5163  2604.9698 -0.2987     240.4805  3077.0480 -0.2150
            3       0.4464    0.3889  2599.3428     0.5311    0.4524  3013.2139
            (   2603.0867  359.2449   0.0313 ) (   3055.7581  481.1793  0.2652 )

  **The parenthesised line is the summary; the BDIR rows are the tensor.**
  That is worth stating because VASP's header stacks two sub-headers --
  ``ion BDIR X Y Z`` for the rows and ``( iso_shield span skew )`` for the
  summary -- and the second sits closest to the *first BDIR row*. Reading
  ``(iso, span, skew)`` off that row gives ``(2604.9476, 179.7286,
  -0.3744)``: an isotropic-looking shielding within 2 ppm of the right
  one, a positive span-sized number, a skew inside ``[-1, 1]``. All three
  are plausible and all three are wrong -- they are sigma_xx, sigma_xy and
  sigma_xz. The arithmetic settles it: the rows' trace/3 is 2603.0867,
  the parenthesised value, not 2604.9476. This parser reads the
  parenthesised line, and ``tests/test_nmr.py::
  test_summary_line_is_not_the_bdir_row`` pins that it does.

  The example above is deliberately the *anisotropic* fixture. Bulk CdTe
  is cubic and prints ``( 2691.8453  0.0000  0.0000 )`` -- span and skew
  both exactly zero, which is why it could settle neither the column
  order nor the Haeberlen labelling (see ``nmr_tensors.py``).

  The label is **``iso_shield``**, not ``ISO_SHIFT`` -- i.e. this column is
  directly the isotropic *shielding*, matching the sign
  ``nmr_shifts``'s ``delta = sigma_ref - sigma_iso`` formula expects with
  **no negation needed**. (This corrects an earlier, wiki-derived,
  never-independently-confirmed assumption in this module that VASP prints
  ``ISO_SHIFT = -sigma_iso`` requiring a sign flip on the way in --
  possibly true of some other pymatgen-parsed table/VASP version, but not
  of the CSA block this module now reads.)
- Per its own header, the CSA block is computed "including the isotropic
  core contribution" -- i.e. it already sums the valence (orbital,
  diamagnetic+paramagnetic) and core shielding, so it is the single
  authoritative per-site source and the *only* shielding block this module
  parses. Two other blocks were inspected and deliberately **not** parsed:
  the "Absolute Chemical Shielding Tensors / VALENCE ONLY" block (valence
  only, no core, no G=0 split -- strictly redundant once the CSA block is
  available) and "ORBITAL MAGNETIC SUSCEPTIBILITY" (a whole-cell magnetic
  susceptibility tensor, not a per-site NMR quantity at all -- out of
  scope). Two more *are* parsed, but only as auxiliary/diagnostic data, not
  per-site results: "Core NMR properties" / ``typ El Core shielding (ppm)``
  (a per-*species*, not per-ion, isotropic core-shielding constant --
  captured into ``NMRResult.metadata["core_shielding_ppm"]`` for
  cross-checking, since it's already baked into every site's CSA value) and
  "G=0 CONTRIBUTION TO CHEMICAL SHIELDING" (see next section).

**G=0 handling.** VASP reports a single, whole-cell (not per-ion) 3x3
tensor -- "G=0 CONTRIBUTION TO CHEMICAL SHIELDING (field along BDIR),
using pGv susceptibility" -- that is added to every site's shielding to
produce the "INCLUDING G=0" column from the "EXCLUDING G=0" one. Physically
this G=0 term is the macroscopic (long-wavelength-limit) demagnetising
field response, which depends on the **shape of the macroscopic sample**
(a modelling choice/convention, not a property of any individual atom) --
that's why it's one global additive tensor, not per-ion. Consequence for
defect work: within one calculation (defect vs its own far sites,
``nmr_shifts``' internal referencing) this constant **cancels exactly**,
*provided both sides used the same convention* -- mixing "including" on
one side with "excluding" on the other silently reintroduces a spurious,
shape-dependent offset into every reported shift. Between two
calculations (defect cell vs a separate bulk) it cancels only as far as
their G=0 terms agree, and they need not: each is the cell's own
susceptibility. The CdTe pair in ``tests/data`` differs by 369.2 ppm
(821.8 in the bulk, 452.7 in the v_Cd(0) cell), which then sits in every
cross-cell shift (``nmr_shifts`` warns with it, and
``sample.site_shift_excess`` records it).
So both conventions are captured explicitly, never silently collapsed into
one:

- ``NMRSiteResult.sigma_iso_ppm``/``span_ppm``/``skew``/``cs_tensor_ppm``
  (the plain-named fields) are the **primary/default convention, INCLUDING
  G=0** -- this is what ``nmr_shifts``/``shifts_vs_distance``/
  ``nmr_stick_spectrum`` consume, and it's the more physically complete
  quantity (nothing dropped).
- ``NMRSiteResult.sigma_iso_ppm_excl_g0``/``span_ppm_excl_g0``/
  ``skew_excl_g0``/``cs_tensor_ppm_excl_g0`` are the parallel EXCLUDING-G=0
  values, always populated alongside the primary ones for a real LCHIMAG
  OUTCAR (VASP prints both columns unconditionally).
- ``NMRResult.g0_convention`` records which convention the *primary*
  fields use (``"including"`` for anything parsed by this module's
  shielding backend; ``None`` for EFG results or hand-built/synthetic
  ``NMRResult``s where it doesn't apply). ``nmr_shifts`` checks this on
  both sides whenever the reference is itself an ``NMRResult`` and
  **raises** if they disagree -- see its docstring.
- ``NMRResult.g0_tensor_ppm`` is VASP's own global G=0 tensor, parsed
  verbatim (``_parse_g0_contribution_tensor``) for reference/diagnostics --
  not consumed by any other function here. **Confirmed against the real
  file to be a *partial* diagnostic, not an exact match**: for every ion,
  ``sigma_iso_ppm - sigma_iso_ppm_excl_g0`` is indeed a single global
  constant (821.831 ppm in ``tests/data/CdTe_bulk_LCHIMAG_OUTCAR``,
  identical for all 32 Cd and 32 Te sites -- the "additive constant"
  physics claim above holds exactly), but that constant is *not* equal to
  ``g0_tensor_ppm``'s diagonal (817.143237 ppm there): VASP labels that
  block "using pGv susceptibility, EXCLUDING core contribution", and the
  ~4.69 ppm gap between the two indicates a further small core-related
  G=0 correction folded into the CSA table's INCLUDING column that VASP
  does not print as its own separate block. Use ``g0_tensor_ppm`` as a
  rough/partial cross-check only, not as the exact incl-excl difference.

**EFG (LEFG) -- pymatgen backend kept, now verified against real
output.** ``read_nmr_efg``/``read_nmr_efg_tensor`` are used as-is (see
``_parse_efg_sites``), and unlike ``read_chemical_shielding`` they do
**not** suffer from the real-vs-assumed-table-layout bug that forced the
shielding rewrite: checked against ``tests/data/NFPP_bulk_LEFG_OUTCAR``
(Na32Fe24P32O120, 208 atoms, PBE+U on Fe, ISPIN=2), where the parsed
tensors reproduce VASP's raw "Electric field gradients (V/A^2)" block
exactly on all 208 sites.

That file sets ``QUAD_EFG``, so it also settles the two things a real
file was wanted for:

- **The principal values.** Diagonalising the raw tensor here reproduces
  VASP's own "after diagonalization" block, and our eta its printed
  asymmetry, on all 208 sites to its 3-decimal printing precision.
- **``_cq_from_vzz``.** Recomputing C_Q from our V_zz and the moment
  VASP was given reproduces VASP's own printed C_Q to 1 part in 1e3 --
  an independent check of the ``e Q V_zz / h`` unit chain, since
  ``_parse_efg_sites`` reports VASP's value verbatim when one exists
  rather than computing it.

**The axis-label trap, and why this module ignores VASP's labels.**
VASP's diagonalised block states its own convention in its header,
``(convention: |V_zz| > |V_xx| > |V_yy|)`` -- so *its* V_xx is the
middle eigenvalue and its V_yy the smallest, and it prints the asymmetry
as ``(V_yy - V_xx)/V_zz`` to suit. The NMR literature (and
``nmr_tensors.py``) orders the other way, ``|V_zz| >= |V_yy| >= |V_xx|``
with ``eta = (V_xx - V_yy)/V_zz``. The two are the same computation --
both are (smallest - middle)/largest by magnitude -- but applying either
formula to the *other's* labels flips eta's sign. On the NFPP file that
is not a marginal risk: the naive reading goes negative on **all 208
sites**. This module never reads those labels (``efg_parameters``
re-sorts by ``|lambda|``), so the trap cannot fire here; both directions
are pinned in ``tests/test_nmr.py``.

**Still unverified:** an OUTCAR with the EFG blocks but *no* "NMR
quadrupolar parameters" block (i.e. ``LEFG`` without ``QUAD_EFG``),
which is the case ``_parse_efg_sites`` handles by calling
``read_nmr_efg`` unconditionally and expecting an empty table. No such
real file exists here; the test suite covers it with a fixture derived
from the real one by stripping that block, which exercises the code path
but cannot confirm that VASP's output in that case looks the way this
assumes.

A *different*, narrower risk in the same neighbourhood -- ``Outcar.
__init__`` itself crashing (``IndexError``, unrelated to EFG content at
all -- see ``_outcar.py``'s module docstring) before ``read_nmr_efg_
tensor`` is ever reached -- **is** now fixed (``_outcar.load_outcar_for_
reading`` bypasses that eager parse entirely). This says nothing about
whether the EFG table-layout assumptions themselves match real output --
that part of the note above still stands.

The EFG principal-value ordering convention documented here (descending
magnitude, |V_zz| >= |V_yy| >= |V_xx|, eta=(V_xx-V_yy)/V_zz -- the standard
NMR-literature Haeberlen-style convention also used by the Pyykkoe
quadrupole-moment compilation ``QUAD_EFG_MOMENTS`` cites) is confirmed
against real output as described above: it disagrees with VASP's printed
labelling and agrees with VASP's printed numbers, which is exactly the
situation the magnitude re-sort exists for.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._magres import MAGRES_FILENAME, magres_available, read_magres_shielding
from ._manifest import read_manifest
from .core import Spectrum
from .geometry import distance_table, sites_within
from .inputs import nmr_efg_incar, nmr_hyperfine_incar, nmr_shielding_incar
from .nmr_tensors import (
    HerzfeldBerger,
    cq_from_vzz as _cq_from_vzz,
    efg_parameters,
    haeberlen,
)
from .nmr_validity import (
    DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B,
    VALIDITY_UNVERIFIED,
    NMRObservable,
    check_observable,
    classify_calculation,
    worst_validity,
)
from .vasp_binary import vasp_binary_with_reason

__all__ = [
    "QUAD_EFG_MOMENTS",
    "MOSSBAUER_57FE_Q_MB",
    "mossbauer_quadrupole_splitting_mm_s",
    "NUCLEAR_MOMENTS",
    "GYROMAGNETIC_RATIOS_MHZ_PER_T",
    "proton_gyromagnetic_ratio_mhz_per_t",
    "gyromagnetic_ratio_from_moment",
    "ngyromag_for",
    "quad_efg_for",
    "NMRSiteResult",
    "NMRResult",
    "generate_nmr_calculation",
    "parse_nmr_calculation",
    "g0_constant",
    "nmr_shifts",
    "shifts_vs_distance",
    "nmr_stick_spectrum",
]

_MANIFEST_SCHEMA_VERSION = 1

# The VASP release whose chemical-shielding OUTCAR layout _parse_csa_block
# is pinned against (tests/data/CdTe_bulk_LCHIMAG_OUTCAR). 6.6.0's own
# changelog entry -- "Updated chemical shieldings output in OUTCAR (cf.
# LNMRLEG = .TRUE.)" -- is why the version matters at all: the block this
# module reads is the *new* format, and an older OUTCAR is a layout this
# parser has never been checked against.
_SHIELDING_PINNED_VASP_VERSION = (6, 6, 0)

# How far two sources for the same site's sigma_iso may differ before the
# parse is refused. They are the same number from the same run, so a real
# disagreement means one of them is being read wrongly (an atom-order
# permutation, a G=0 convention mismatch, a unit slip).
#
# Scale-aware, not a flat absolute: `max(floor, relative * |sigma_iso|)`.
# The floor alone would be wrong for a heavy nucleus. Three sources of
# difference, only one of which is bounded absolutely:
#
# - the OUTCAR prints sigma_iso to 4 decimals, i.e. +-5e-5 ppm whatever
#   the magnitude -- absolute, and tiny;
# - ASE's Magres writer uses `str(float)`, i.e. lossless (checked
#   directly by round-tripping -35384.8817123456 through it);
# - **VASP's own NMRCAR.magres writer precision is unknown here** -- no
#   real one exists in this project yet. If it writes significant
#   figures rather than fixed decimals (a Fortran "E"/"G" format), its
#   rounding error is proportional to the value, and on a 125Te
#   shielding of ~-35000 ppm a flat 0.05 ppm would then be *below the
#   printing noise* and refuse a perfectly consistent pair.
#
# A false refusal there is the worst kind: it teaches the reflex of
# passing shielding_source="outcar" to make the error go away, which
# switches the cross-check off permanently. 1e-5 relative is still far
# tighter than every failure mode this guard exists for (an atom
# permutation on the CdTe fixture is ~39000 ppm, a G=0 convention
# mismatch ~822 ppm, a unit slip a factor of 1e6).
_MAGRES_CROSSCHECK_FLOOR_PPM = 0.05
_MAGRES_CROSSCHECK_RELATIVE = 1e-5


def _crosscheck_tolerance_ppm(sigma_iso_ppm: float) -> float:
    """Tolerance for comparing two sources' ``sigma_iso`` at this
    magnitude -- see ``_MAGRES_CROSSCHECK_FLOOR_PPM``."""
    return max(
        _MAGRES_CROSSCHECK_FLOOR_PPM,
        _MAGRES_CROSSCHECK_RELATIVE * abs(float(sigma_iso_ppm)),
    )

# LNMRLEG=.TRUE. restores VASP's pre-6.6.0 NMR output format, in which
# (per its wiki page) "the chemical shift (the negative of the chemical
# shielding) is always printed" -- i.e. the sign convention this module's
# parser deliberately does *not* apply (see the module docstring's
# iso_shield note). No legacy-format OUTCAR exists here to pin that
# against, so it is refused rather than guessed at.
# Two quadrupole moments (mb) closer than this count as the same
# isotope: the OUTCAR echoes QUAD_EFG at limited precision, so an exact
# comparison would warn about a value the user copied out of it.
_QUAD_MOMENT_TOL_MB = 1e-6

# Magnetic orders a hyperfine calculation can be set up in, recorded in
# the manifest. "other" exists so a genuinely different arrangement (a
# ferrimagnet, a canted or partially disordered cell) can be stated
# rather than mislabelled as one of the two it is not -- the conversion
# step then has something true to refuse.
_MAGNETIC_ORDERS = ("FM", "AFM", "other")

_LNMRLEG_RE = re.compile(r"LNMRLEG\s*=\s*\.?([TF])", re.IGNORECASE)

# CODATA 2018 (SI-exact) constants -- see _cq_from_vzz.
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_PLANCK_J_S = 6.62607015e-34


# ---------------------------------------------------------------------------
# Nuclear quadrupole moments (mb) and the QUAD_EFG ordering helper
# ---------------------------------------------------------------------------

# Element -> nuclear quadrupole moment Q in mb (millibarn), for the most
# commonly used solid-state-NMR isotope of each species, from Pyykkoe's
# compilation (P. Pyykkoe, "Year-2008 nuclear quadrupole moments",
# Mol. Phys. 106, 1965-1974 (2008); periodically updated -- check the
# latest "Year-20XX nuclear quadrupole moments" instalment for anything not
# listed here before trusting a value for real work).
#
# Deliberately a small, curated set -- this package's two target systems
# (CdTe host + CdTe:Cl dopant) plus the exact values supplied when this
# table was written, not a full periodic table copied from elsewhere
# (wrong signs/isotopes are easy to introduce that way, see the Ga entry).
# Extend with real, cited values as new dopants are needed, e.g. via
# QUAD_EFG_MOMENTS["In"] = ... for a 115In donor.
#
# `None` marks a species with NO quadrupole moment at all (I<=1/2, not
# "small/unmeasured") -- QUAD_EFG should be 0.0 for these (see the VASP
# QUAD_EFG wiki page's own Si example: "For Si, all stable isotopes have
# I<=1/2, making it redundant to calculate a Cq"), and quad_efg_for does
# NOT warn for a `None` entry, only for a species genuinely absent from
# this dict.
QUAD_EFG_MOMENTS: dict[str, float | None] = {
    "Cd": None,  # 111Cd/113Cd, I=1/2 -- CdTe host; see the EFG docstring
    #                                    above for why this means "no EFG
    #                                    signal at a perfect (Td) site"
    "Te": None,  # 123Te/125Te, I=1/2 -- same
    "Cl": -81.7,  # 35Cl, I=3/2, 75.8% abundance -- CdTe:Cl target isotope
    "Ga": 171.0,  # 69Ga, I=3/2, 60.1% abundance (the more commonly used of
    #               the two NMR-active Ga isotopes); 71Ga (39.9%) has
    #               Q=107.0 mb and is sometimes preferred for its narrower
    #               lines -- pass isotopes={"Ga": 107.0} to quad_efg_for
    #               for 71Ga instead
    "As": 314.0,  # 75As, I=3/2, 100% abundance
    # -- NFPP (Na4Fe3(PO4)2(P2O7)) ------------------------------------
    # These four were first read from the EasySpin isotope database (see
    # NUCLEAR_MOMENTS's provenance note below), which carries only three
    # significant figures in barn, and are now given to the precision of
    # the primary compilation itself: P. Pyykkoe, "Year-2017 nuclear
    # quadrupole moments", Mol. Phys. 116, 1328 (2018), Table 2, in mb.
    # (Checked against that table directly, not recalled: it also gives
    # Ga-69 171(2) and Ga-71 107(1), reproducing the two Ga entries
    # above.)
    "Na": 104.0,  # 23Na, I=3/2, 100% abundance. Pyykkoe 2018 Table 2
    #               prints "104(1)" -- 104 mb, uncertainty 1 mb, NOT
    #               104.1 -- and the underlying determination (Pyykkoe &
    #               Sadlej, Chem. Phys. Lett. 227, 221 (1994), from the
    #               EFG in NaF/NaCl) states 104 mb to about 1%. There is
    #               no sourced 104.1: that figure is "104(1)" with the
    #               parenthesised uncertainty read as a decimal point,
    #               which is worth knowing because a QUAD_EFG of 104.1
    #               in someone's INCAR looks like a more precise value
    #               than this one rather than a typo for it.
    "P": None,  # 31P, I=1/2, 100% -- no quadrupole moment at all, and
    #             absent from Pyykkoe's table for that reason
    "Fe": None,  # Iron has NO quadrupolar NMR isotope: 57Fe (2.1%) is
    #             I=1/2 in its GROUND state and every other stable
    #             isotope is I=0 (54/56/58Fe).
    #
    #             The trap, and why this entry is None rather than a
    #             number: quadrupole-moment tables DO list 57Fe, at
    #             160 mb, and that value is real -- it is the moment of
    #             the *excited* state. Pyykkoe 2018 says so in as many
    #             words (section "Iron"): "The '2001' value of the 57Fe
    #             14.41 keV I = 3/2 Moessbauer state Q is 160 mb", and
    #             Table 2 marks Moessbauer states by underlining them.
    #             So a C_Q computed with it is a Moessbauer quadrupole
    #             splitting, not an NMR C_Q. That splitting is reported
    #             on its own, in mm/s, as quadrupole_splitting_mm_s
    #             (mossbauer_quadrupole_splitting_mm_s); copying 160
    #             into this NMR table from a working INCAR is still the
    #             easy mistake, and this is not an omission to be
    #             helpfully filled in.
    "O": -25.58,  # 17O, I=5/2. Pyykkoe 2018 Table 2: -25.58(22), from
    #               atomic data. NOTE the abundance: 0.038%
    #             (16O and 18O are both I=0), so a real 17O measurement
    #             needs an isotopically enriched sample -- the moment is
    #             here because the calculation is meaningful, not because
    #             the experiment is easy
    # -- common light elements whose NMR nucleus is spin-1/2 -------------
    # None for the same reason as P above. Listed so that an EFG parse
    # of a cell containing them reports "no C_Q" quietly instead of
    # warning that no moment is known (see _parse_efg_sites).
    "H": None,  # 1H, I=1/2, 99.99%. 2H (I=1) *is* quadrupolar: for a
    #             deuterated sample supply its moment explicitly
    #             (quad_efg_moments / isotopes) rather than reading this
    #             entry as "hydrogen has none"
    "C": None,  # 13C, I=1/2; 12C is I=0, so carbon has no quadrupolar
    #             stable isotope at all
    "F": None,  # 19F, I=1/2, 100%
}


# 57Fe Moessbauer: the 14.4 keV I=3/2 state's quadrupole moment (Pyykkoe
# 2018, section "Iron": "The '2001' value of the 57Fe 14.41 keV I = 3/2
# Moessbauer state Q is 160 mb") and the transition energy (NNDC NuDat,
# 57Fe first excited level, 14.4129 keV). The I=1/2 ground state does not
# split, so the doublet is the excited state's splitting alone.
MOSSBAUER_57FE_Q_MB = 160.0
MOSSBAUER_57FE_E_GAMMA_EV = 14412.9
_SPEED_OF_LIGHT_MM_S = 2.99792458e11


def mossbauer_quadrupole_splitting_mm_s(v_zz: float, eta: float) -> float:
    """The 57Fe quadrupole splitting, in mm/s, from the EFG at the site.

    ``Delta E_Q = (e Q V_zz / 2) sqrt(1 + eta^2 / 3)`` for the I=3/2
    state, converted to the Doppler velocity Moessbauer spectra are
    plotted in: ``v = Delta E_Q / E_gamma * c``. ``v_zz`` in V/A^2 (VASP's
    unit). Signed like V_zz, since Q > 0; a zero-field powder spectrum
    measures only |Delta E_Q|. A Moessbauer observable, deliberately kept
    apart from the NMR C_Q (see QUAD_EFG_MOMENTS["Fe"]).
    """
    q_m2 = MOSSBAUER_57FE_Q_MB * 1e-31
    splitting_ev = 0.5 * q_m2 * float(v_zz) * 1e20 * np.sqrt(1.0 + float(eta) ** 2 / 3.0)
    return float(splitting_ev / MOSSBAUER_57FE_E_GAMMA_EV * _SPEED_OF_LIGHT_MM_S)


# scipy's key for the *free* proton gyromagnetic ratio, in MHz/T. Tried
# in order because the name has changed more than once (CODATA renamed
# "gyromagn." -> "gyromag.", and "over 2 pi" -> "in MHz/T"), and this
# package supports a range of scipy versions.
#
# The **shielded** proton value (`shielded proton gyromag. ratio ...`,
# 42.576385 MHz/T) is deliberately absent from this list and must never
# be substituted: it is a proton in a spherical sample of water at
# 25 C, i.e. a shielded nucleus in a specific chemical environment, not
# the bare 1H nucleus NGYROMAG wants. The two differ in the fifth
# significant figure -- small enough to pass unnoticed, wrong for the
# same reason a shielding is not a shift.
_PROTON_GAMMA_SCIPY_KEYS = (
    "proton gyromag. ratio in MHz/T",
    "proton gyromag. ratio over 2 pi",
    "proton gyromagn. ratio over 2 pi",
)


def proton_gyromagnetic_ratio_mhz_per_t() -> float:
    """``gamma/2pi`` for **1H** in MHz/T, from CODATA via
    ``scipy.constants``.

    1H is the one nucleus this package can source without a nuclear-data
    compilation: CODATA itself carries the proton gyromagnetic ratio, and
    1H *is* a bare proton (99.98% abundant, no isotope ambiguity). That
    is why ``GYROMAGNETIC_RATIOS_MHZ_PER_T`` has exactly one entry and
    why that entry is computed here rather than written as a literal --
    the value tracks whichever CODATA release the installed scipy
    carries, and its provenance is a function call rather than a comment.

    It is emphatically **not** a precedent for the rest of the table:
    CODATA has nothing to say about 23Na, 31P, 113Cd or 125Te, which
    still need a nuclear-moment compilation (see
    ``GYROMAGNETIC_RATIOS_MHZ_PER_T``'s TODO).

    Raises
    ------
    NotImplementedError
        If none of the known scipy key spellings is present -- named
        rather than silently falling back to a literal or to the
        shielded-proton value.
    """
    from scipy.constants import physical_constants

    for key in _PROTON_GAMMA_SCIPY_KEYS:
        if key in physical_constants:
            return float(physical_constants[key][0])
    raise NotImplementedError(
        "None of the known scipy.constants keys for the free proton "
        f"gyromagnetic ratio is present ({list(_PROTON_GAMMA_SCIPY_KEYS)}) "
        "-- scipy has renamed this constant before. Find the current key "
        "with `[k for k in scipy.constants.physical_constants if 'gyromag' "
        "in k]` and add it to nmr._PROTON_GAMMA_SCIPY_KEYS. Do NOT use a "
        "'shielded proton' key: that is a proton in water, not a bare 1H "
        "nucleus."
    )


# Nuclear gyromagnetic ratios gamma/2pi in MHz/T, per species, for
# NGYROMAG -- **derived, never transcribed**.
#
# Every entry is computed at import from NUCLEAR_MOMENTS' (mu, I) via
# gyromagnetic_ratio_from_moment, except 1H which comes from CODATA
# directly (see _initial_gyromagnetic_ratios). So there is no
# second-hand table of gamma values to maintain or to disagree with
# itself, and adding a nucleus means adding a sourced mu and I.
#
# Every value in this package's other physical table
# (QUAD_EFG_MOMENTS) carries a citation to Pyykkoe's compilation. No
# equivalent source for gyromagnetic ratios has been checked while
# writing this, and a plausible-but-wrong ratio here is worse than a
# missing one by a wide margin: it does not fail, it rescales every
# reported hyperfine coupling -- and therefore every contact shift
# derived from it -- by a constant factor, which then looks like a
# physics result. VASP's own hyperfine tutorial page gives an example
# "NGYROMAG = 10.7084 3.077" without saying which isotopes those are,
# so it cannot be harvested either.
#
# The *identity* of VASP's own example is now known, which is worth
# recording since it was an open question: the hyperfine tutorial page's
# "NGYROMAG = 10.7084 3.077" is **13C and 14N**. Checked rather than
# taken on trust -- the eNMR compilation's gamma(13C) = 6.728284e7
# rad T^-1 s^-1 gives gamma/2pi = 6.728284e7/(2*pi)/1e6 = 10.7084 MHz/T,
# matching VASP's first value to six significant figures.
#
# So: no guesses here either way. Either supply the values
# (``ngyromag_for(structure, ratios={"Na": ...})``), or -- preferably --
# derive them from a sourced table of nuclear magnetic moments with
# ``gyromagnetic_ratio_from_moment``, which does the unit work from
# CODATA constants so that only mu and I need a citation. Deriving is
# preferable for a concrete reason: secondary gamma compilations
# disagree at the ~0.1% level and sometimes worse. 31P is the example
# already in hand -- gamma = 10.8394e7 rad T^-1 s^-1 gives 17.2514
# MHz/T, against 17.235 MHz/T by the resonance-frequency route. (0.1% on
# A_iso is invisible next to the functional error, so this matters for
# provenance rather than accuracy -- but a single sourced route to the
# number is still better than picking between two tables.)
#
# TODO(sourced moment table): add NUCLEAR_MOMENTS = {isotope: (mu_in
# nuclear_magnetons, I)} from N. J. Stone, "Table of nuclear magnetic
# dipole and electric quadrupole moments", IAEA INDC(NDS)-0658 -- the
# natural companion to the Pyykkoe quadrupole table already used here,
# and exactly what gyromagnetic_ratio_from_moment consumes. It could not
# be fetched while writing this (the IAEA PDF returned HTTP 402), so
# nothing is recorded from it. Needed at minimum for **23Na, 31P**
# (NFPP) and **113Cd, 125Te** (CdTe).
#
# **Signs matter more than digits here.** 113Cd and 125Te both have
# negative gamma, VASP accepts signed NGYROMAG values, and a lost sign
# flips every hyperfine coupling for that species -- silently, and
# without changing a single magnitude. The sign is therefore asserted
# along the whole chain (table -> ngyromag_for -> INCAR -> parse ->
# per-site ratio -> A_iso) in tests/test_nmr_hyperfine.py, not just at
# the point of entry.
def gyromagnetic_ratio_from_moment(magnetic_moment_mu_n: float, spin: float) -> float:
    """``gamma/2pi`` in MHz/T from a nuclear magnetic moment and spin.

    ``gamma/2pi = mu * (mu_N/h) / I``, with ``mu`` the nuclear magnetic
    dipole moment in nuclear magnetons and ``I`` the nuclear spin. The
    only constant involved, ``mu_N/h``, comes from ``scipy.constants``
    (CODATA, ``"nuclear magneton in MHz/T"``) rather than a literal, so
    the unit path here is sourced even though the table above is not: a
    caller supplying ``mu`` and ``I`` from a citable compilation gets a
    correctly-converted ratio without doing the arithmetic by hand.

    Sign is preserved: many nuclei (``113Cd``, ``125Te``, ``57Fe``...)
    have a negative moment, and NGYROMAG carries that sign.
    """
    from scipy.constants import physical_constants

    if spin <= 0:
        raise ValueError(
            f"spin must be positive, got {spin} -- a spin-0 nucleus is NMR "
            "silent and has no gyromagnetic ratio"
        )
    mu_n_over_h_mhz_per_t = physical_constants["nuclear magneton in MHz/T"][0]
    return float(magnetic_moment_mu_n) * mu_n_over_h_mhz_per_t / float(spin)


# Nuclear magnetic dipole moments (mu, in nuclear magnetons) and spins
# (I), from which every gyromagnetic ratio below is *derived* rather than
# transcribed -- see gyromagnetic_ratio_from_moment, which does the
# CODATA unit conversion. One sourced route instead of a second-hand
# table of gamma values: secondary gamma compilations disagree at the
# ~0.1% level (31P is 17.235 by one route and 17.2514 by another), and
# there is no reason to inherit that when mu and I are the primary data.
#
# PROVENANCE, precisely. These values were read from the **EasySpin
# nuclear isotope database** (`easyspin/private/isotopedata.txt`,
# github.com/StollLab/EasySpin), an open-source compilation whose own
# header declares its sources:
#
#   mu: N. J. Stone, "Table of Recommended Nuclear Magnetic Dipole
#       Moments: Part I, Long-Lived States", IAEA INDC(NDS)-0915
#       (December 2025), doi:10.61092/iaea.qs1q-27sa
#   Q:  N. Stone, "Table of Nuclear Quadrupole Moments", IAEA
#       INDC(NDS)-650 (December 2013); cross-referenced against
#       P. Pyykkoe, "Year-2008 Nuclear Quadrupole Moments", Mol. Phys.
#       106, 1965 (2008), doi:10.1080/00268970802018367
#
# Stone's IAEA tables themselves could not be fetched here (the
# INDC(NDS)-0658 PDF returns HTTP 402 and -0794 resolves to a landing
# page), so the immediate source is EasySpin's file and the upstream
# source is what that file declares. Said plainly rather than cited as
# if read first-hand.
#
# Three independent cross-checks were run before trusting it:
#  1. 1H derived from mu = +2.792847351 gives gamma/2pi = 42.577478558
#     MHz/T against CODATA's directly-measured proton value of
#     42.577478461 -- a relative difference of 2.3e-9, i.e. the whole
#     mu -> gamma route validated against a fundamental constant
#     (asserted in tests/test_nmr_inputs.py);
#  2. its quadrupole moments reproduce this file's existing
#     Pyykkoe-sourced Cl/Ga/As entries exactly (see QUAD_EFG_MOMENTS);
#  3. its Cd and Te isotopes are all I<=1/2, independently confirming
#     the `None` entries that were already there.
#
# Element-keyed like QUAD_EFG_MOMENTS, so each entry is the isotope a
# solid-state NMR experiment on that element would actually use; the
# comment names it. Pass an explicit override to ngyromag_for for a
# different isotope.
NUCLEAR_MOMENTS: dict[str, tuple[float, float]] = {
    # element: (mu / nuclear magnetons, I)
    "H": (+2.792847351, 0.5),  # 1H,    99.99%
    "Na": (+2.21750, 1.5),  # 23Na,  100%
    "P": (+1.130925, 0.5),  # 31P,   100%
    "Cd": (-0.62226, 0.5),  # 113Cd, 12.2% -- NEGATIVE, see below
    "Te": (-0.8870, 0.5),  # 125Te,  7.1% -- NEGATIVE
    "Fe": (+0.09020, 0.5),  # 57Fe,   2.1%
    "O": (-1.893543, 2.5),  # 17O,    0.038% (enrichment needed)
}


def _initial_gyromagnetic_ratios() -> dict[str, float]:
    """Derive the table from ``NUCLEAR_MOMENTS``, with 1H taken from
    CODATA instead.

    1H is the exception because for a bare proton CODATA measures
    gamma/2pi *directly*, so deriving it from mu would substitute a
    less direct route for a more direct one -- and the agreement between
    the two (2.3e-9 relative) is exactly what validates the derivation
    used for everything else.

    Guarded so that an unexpected scipy release cannot break importing
    this module: a missing 1H is then reported by ``ngyromag_for``'s
    NotImplementedError like any other missing species.
    """
    ratios = {
        element: gyromagnetic_ratio_from_moment(moment, spin)
        for element, (moment, spin) in NUCLEAR_MOMENTS.items()
    }
    try:
        ratios["H"] = proton_gyromagnetic_ratio_mhz_per_t()
    except NotImplementedError:  # pragma: no cover -- needs an exotic scipy
        pass
    return ratios


GYROMAGNETIC_RATIOS_MHZ_PER_T: dict[str, float] = _initial_gyromagnetic_ratios()


def ngyromag_for(
    structure: Structure, ratios: dict[str, float] | None = None
) -> list[float]:
    """``NGYROMAG`` values for ``structure``, one per species in POSCAR
    order -- the ordering helper for ``inputs.nmr_hyperfine_incar``,
    mirroring ``quad_efg_for`` for ``QUAD_EFG``.

    ``ratios`` is merged over ``GYROMAGNETIC_RATIOS_MHZ_PER_T``, which
    is derived from ``NUCLEAR_MOMENTS`` (plus CODATA for 1H) and so
    covers only the species listed there. A species with no value
    **raises**: NGYROMAG is positional and defaults to 1.0 per species,
    so a silently-filled placeholder would scale that species' couplings
    by a wrong constant and report it as MHz.
    """
    table = {**GYROMAGNETIC_RATIOS_MHZ_PER_T, **(ratios or {})}
    symbols = Poscar(structure).site_symbols  # POTCAR/POSCAR block order
    missing = [symbol for symbol in symbols if symbol not in table]
    if missing:
        raise NotImplementedError(
            "No nuclear gyromagnetic ratio (MHz/T) available for "
            f"{missing}: nmr.GYROMAGNETIC_RATIOS_MHZ_PER_T covers only "
            f"{sorted(GYROMAGNETIC_RATIOS_MHZ_PER_T)}, each derived from a "
            "sourced moment and spin in nmr.NUCLEAR_MOMENTS, and it is not "
            "filled in by guesswork because an unsourced ratio would "
            "rescale every hyperfine coupling and every contact shift "
            "derived from it by a wrong constant factor without failing. "
            'Supply them explicitly (ngyromag_for(structure, ratios={"Na": '
            "11.2688, ...}) with values from a citable compilation), or "
            "build them from a sourced nuclear magnetic moment and spin "
            "with nmr.gyromagnetic_ratio_from_moment(mu_in_nuclear_magnetons, "
            "spin), which does the CODATA unit conversion for you."
        )
    return [float(table[symbol]) for symbol in symbols]


def quad_efg_for(
    structure: Structure, isotopes: dict[str, float] | None = None
) -> list[float]:
    """Build the ``QUAD_EFG`` value list for ``structure``, in the species
    (POTCAR-block) order VASP expects -- **not** one value per atom (VASP
    wiki, QUAD_EFG: "specifies the nuclear quadrupole moment ... for each
    atomic species, in the same order as in the POTCAR file").

    Looks each species up in ``QUAD_EFG_MOMENTS``, with ``isotopes``
    (species -> Q in mb) overriding/extending it for a specific run --
    e.g. ``quad_efg_for(structure, isotopes={"Ga": 107.0})`` to use 71Ga
    instead of the table's default 69Ga. Warns (and uses 0.0) for any
    species that is genuinely missing from both -- as opposed to a
    species explicitly mapped to ``None`` (no quadrupole moment at all,
    e.g. Cd/Te here), which silently gets 0.0 with no warning.
    """
    table = dict(QUAD_EFG_MOMENTS)
    if isotopes:
        table.update(isotopes)

    site_symbols = Poscar(structure).site_symbols
    values: list[float] = []
    for symbol in site_symbols:
        if symbol not in table:
            warnings.warn(
                f"No quadrupole moment for {symbol!r} in QUAD_EFG_MOMENTS "
                "(and none given via `isotopes`) -- using 0.0. Look up a "
                "real value (Pyykkoe's compilation) before trusting Cq for "
                "this species.",
                stacklevel=2,
            )
            values.append(0.0)
            continue
        q = table[symbol]
        values.append(0.0 if q is None else float(q))
    return values


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class NMRSiteResult:
    """Per-site NMR parameters -- shielding fields populated for
    ``calc_type="shielding"``, EFG fields for ``"efg"``, the other set left
    at its default (``None``)."""

    index: int
    species: str | None = None

    # Shielding (LCHIMAG), all in ppm. Primary/default convention:
    # INCLUDING G=0 (see module docstring, "G=0 handling") -- this is what
    # nmr_shifts/nmr_stick_spectrum consume.
    sigma_iso_ppm: float | None = None
    span_ppm: float | None = None  # Mason/Herzfeld-Berger Omega
    skew: float | None = None  # Mason/Herzfeld-Berger kappa
    anisotropy_ppm: float | None = None  # Haeberlen Delta-sigma
    asymmetry_cs: float | None = None  # Haeberlen eta
    cs_tensor_ppm: np.ndarray | None = None  # raw CSA tensor (including G=0)

    # The parallel EXCLUDING-G=0 values -- always populated alongside the
    # above for a real LCHIMAG OUTCAR (VASP prints both columns
    # unconditionally). Never silently dropped; see module docstring.
    sigma_iso_ppm_excl_g0: float | None = None
    span_ppm_excl_g0: float | None = None
    skew_excl_g0: float | None = None
    cs_tensor_ppm_excl_g0: np.ndarray | None = None

    # EFG (LEFG). v_zz in V/Angstrom^2 (VASP's native unit); efg_tensor is
    # the raw (symmetrized) V_ij, same unit.
    v_zz: float | None = None
    eta_efg: float | None = None
    efg_tensor: np.ndarray | None = None
    quadrupole_moment_mb: float | None = None
    c_q_mhz: float | None = None
    # 57Fe Moessbauer quadrupole splitting, mm/s, on Fe sites only: see
    # mossbauer_quadrupole_splitting_mm_s.
    quadrupole_splitting_mm_s: float | None = None

    # Hyperfine (LHYPERFINE), all in MHz -- i.e. A/h, since VASP scales
    # by the nuclear gyromagnetic ratio NGYROMAG gives it (MHz/T).
    #
    # THE CORE TERM IS SEPARATE, AND THAT IS THE POINT. VASP's own wiki
    # is explicit: "We have chosen NOT to include the core contributions
    # A1c in Atot" -- so its A_tot column is the *valence* Fermi contact
    # coupling, and the core-polarisation term A_1c has to be added by
    # hand. It is not a correction: for a transition-metal ion it can be
    # a large fraction of the contact coupling, and with the opposite
    # sign. Both are therefore reported, always, as separately named
    # fields, and this parser makes **no** choice between them --
    # `include_core_polarisation` is an argument of the conversion step
    # (paramagnetic.contact_shift), one decision point instead of one per
    # call site. A parser that picked for you is how a factor-of-two
    # -sized error gets baked in three modules downstream.
    a_tot_mhz: float | None = None  # VASP's A_tot: valence only, NO core
    a_1c_mhz: float | None = None  # the core-polarisation term alone
    a_tot_plus_1c_mhz: float | None = None  # A_tot + A_1c, i.e. with core
    # The decomposition A_tot is built from, kept for provenance: plane
    # -wave, PAW pseudo and all-electron on-site terms.
    a_pw_mhz: float | None = None
    a_1ps_mhz: float | None = None
    a_1ae_mhz: float | None = None
    # Dipolar hyperfine tensor (3x3, symmetric, MHz), assembled from
    # VASP's A_xx/A_yy/A_zz/A_xy/A_xz/A_yz row.
    a_dipolar_tensor_mhz: np.ndarray | None = None
    # VASP's own diagonalised *total* hyperfine parameters, verbatim, in
    # ITS OWN labelling convention (|A_zz| > |A_xx| > |A_yy|, asymmetry
    # (A_yy - A_xx)/A_zz -- the same axis-labelling style as its EFG
    # table). Stored as printed rather than re-sorted here: re-deriving
    # principal components under a *named* convention is its own piece of
    # work with its own tests, and mixing two conventions in one
    # dataclass is precisely what this package refuses to do.
    a_total_principal_mhz: np.ndarray | None = None
    a_total_asymmetry: float | None = None
    # The NGYROMAG value (MHz/T) this site's species was scaled by, read
    # back from the INCAR echo -- without it the A values above have no
    # meaning at all (see _require_ngyromag).
    gyromagnetic_ratio_mhz_per_t: float | None = None


@dataclass
class NMRResult:
    """A parsed NMR calculation: one ``NMRSiteResult`` per atom (in POSCAR
    order), plus provenance."""

    calc_type: str  # "shielding" | "efg" | "hyperfine"
    sites: list[NMRSiteResult]
    structure: Structure | None = None
    metadata: dict = field(default_factory=dict)

    # Which G=0 convention the sites' primary (plain-named) shielding
    # fields use -- "including" for anything parsed by this module's
    # shielding backend, None where it doesn't apply (EFG results,
    # hand-built/synthetic NMRResults). See module docstring, "G=0
    # handling". nmr_shifts refuses to mix two non-None, differing values.
    g0_convention: str | None = None
    # VASP's own whole-cell "G=0 CONTRIBUTION TO CHEMICAL SHIELDING" tensor
    # (ppm), i.e. INCLUDING - EXCLUDING for every site -- diagnostic only,
    # not consumed elsewhere in this module. None if not parsed/available.
    g0_tensor_ppm: np.ndarray | None = None

    # Whether this observable is physically meaningful for the system the
    # calculation actually converged to -- see nmr_validity.py, whose
    # ``check_observable`` produces this token, and the full detection
    # detail in ``metadata["nmr_validity"]``. One of
    # nmr_validity.VALIDITY_VALIDATED / _UNVERIFIED / _FORCED.
    #
    # The default is UNVERIFIED, not VALIDATED: a hand-built or synthetic
    # NMRResult (tests, a caller assembling sites itself) has been through
    # no check at all, and "unverified" is exactly what that means.
    # ``parse_nmr_calculation`` always sets it explicitly.
    validity: str = VALIDITY_UNVERIFIED

    def sigma_iso_ppm(self) -> np.ndarray:
        """(natoms,) sigma_iso per site, NaN where unavailable."""
        return np.array(
            [s.sigma_iso_ppm if s.sigma_iso_ppm is not None else np.nan for s in self.sites]
        )


# ---------------------------------------------------------------------------
# Setup: relaxed structure -> LCHIMAG/LEFG VASP inputs + nmr_manifest.yaml
# ---------------------------------------------------------------------------


def generate_nmr_calculation(
    structure: Structure,
    output_dir: str | Path,
    calc_type: str = "shielding",
    quad_efg: Sequence[float] | None = None,
    incar_settings: dict | None = None,
    kpoints: Kpoints | None = None,
    potcar_path: str | Path | None = None,
    *,
    ngyromag: Sequence[float] | None = None,
    magnetic_order: str | None = None,
    post_scf: bool = False,
) -> dict:
    """Write a single LCHIMAG or LEFG VASP calculation for ``structure``,
    plus ``nmr_manifest.yaml``.

    Unlike ``ir.py``/``raman.py`` there is no displacement/mode grid here
    -- one structure, one directory -- so the manifest is correspondingly
    minimal: ``schema_version``, ``provenance.calc_type``,
    ``provenance.poscar_sha256``, and (for ``calc_type="efg"``) the
    ``QUAD_EFG`` values actually written, so ``parse_nmr_calculation`` can
    recover ``calc_type`` and cross-check the structure without the caller
    tracking either by hand.

    Parameters
    ----------
    structure
        The relaxed (defect) supercell, e.g. from a doped CONTCAR.
    calc_type
        ``"shielding"`` (LCHIMAG, via ``inputs.nmr_shielding_incar``) or
        ``"efg"`` (LEFG, via ``inputs.nmr_efg_incar``).
    quad_efg
        Only used for ``calc_type="efg"``: ``QUAD_EFG`` values, one per
        species in POTCAR order -- see ``quad_efg_for`` to build this from
        ``QUAD_EFG_MOMENTS``. Optional even for EFG: V_zz/eta don't need
        it (see ``parse_nmr_calculation``/``NMRSiteResult``), only VASP's
        own directly-computed Cq does.
    incar_settings
        Forwarded to ``inputs.nmr_shielding_incar``/``nmr_efg_incar`` --
        see there for the hard constraints ``nmr_shielding_incar``
        enforces (metals, hybrids, NPAR, LNMR_SYM_RED, NLSPLINE).
    kpoints
        Defaults to Gamma-only, as ``ir.generate_ir_calculation``.
    potcar_path
        If given, copied verbatim into the directory (as
        ``ir.generate_ir_calculation``).
    ngyromag
        ``calc_type="hyperfine"`` only, and **required** there: nuclear
        gyromagnetic ratios in MHz/T, one per species in POSCAR order.
        Build with ``ngyromag_for``. See ``inputs.nmr_hyperfine_incar``
        for why this has no default.
    magnetic_order
        ``calc_type="hyperfine"`` only, and **required** there: which
        magnetic order this cell was set up in -- ``"FM"``, ``"AFM"`` or
        ``"other"``. Recorded in the manifest, and read back by
        ``parse_nmr_calculation``.

        It is required rather than defaulted because the standard route
        to a paramagnetic shift takes A_iso from a *ferromagnetically*
        ordered cell and rescales it into the paramagnetic regime, and
        that rescaling is only meaningful for the order it was derived
        from: in an antiferromagnetic cell ``<S_z>`` does not mean the
        same thing, so the same arithmetic silently produces a different
        (wrong) number. Making the caller state it at setup time puts the
        fact in the manifest, where the conversion step can check it
        instead of assuming.
    post_scf
        ``calc_type="hyperfine"`` only: write ``ISTART=1, NELM=1`` to
        evaluate the tensors from an already-converged ``WAVECAR``
        (``inputs.nmr_hyperfine_incar``).

    Returns
    -------
    dict with keys ``output_dir``, ``manifest_path``, ``incar``.
    """
    if calc_type not in ("shielding", "efg", "hyperfine"):
        raise ValueError(
            f"calc_type must be 'shielding', 'efg' or 'hyperfine', got {calc_type!r}"
        )
    if calc_type != "hyperfine":
        for name, value in (("ngyromag", ngyromag), ("magnetic_order", magnetic_order)):
            if value is not None:
                raise ValueError(f"{name} is only meaningful for calc_type='hyperfine'")
        if post_scf:
            raise ValueError("post_scf is only meaningful for calc_type='hyperfine'")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if calc_type == "shielding":
        if quad_efg is not None:
            raise ValueError("quad_efg is only meaningful for calc_type='efg'")
        # structure is forwarded so the relativistic default can be
        # decided from the elements actually present (LZORA for heavy
        # nuclei -- see inputs.nmr_shielding_incar).
        incar: Incar = nmr_shielding_incar(incar_settings, structure=structure)
    elif calc_type == "hyperfine":
        if quad_efg is not None:
            raise ValueError("quad_efg is only meaningful for calc_type='efg'")
        if ngyromag is None:
            raise ValueError(
                "calc_type='hyperfine' requires ngyromag (one gyromagnetic "
                "ratio in MHz/T per species, POSCAR order) -- build it with "
                "nmr.ngyromag_for(structure, ratios={...}). VASP's own "
                "default of 1.0 per species makes every reported coupling "
                "meaningless, so there is nothing safe to default to."
            )
        if magnetic_order not in _MAGNETIC_ORDERS:
            raise ValueError(
                "calc_type='hyperfine' requires magnetic_order="
                f"{list(_MAGNETIC_ORDERS)} (got {magnetic_order!r}): the "
                "contact-shift conversion is only valid for the order A_iso "
                "was computed in, and 'FM' is the one the standard route "
                "assumes -- see this function's docstring."
            )
        incar = nmr_hyperfine_incar(
            ngyromag, user_incar_settings=incar_settings, post_scf=post_scf
        )
    else:
        incar = nmr_efg_incar(
            quad_efg=list(quad_efg) if quad_efg is not None else None,
            user_incar_settings=incar_settings,
        )

    kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    binary, binary_reason = vasp_binary_with_reason(kpts, incar)

    Poscar(structure).write_file(output_dir / "POSCAR")
    incar.write_file(output_dir / "INCAR")
    kpts.write_file(output_dir / "KPOINTS")
    if potcar_path is not None:
        copy_potcar_if_needed(potcar_path, output_dir / "POTCAR")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.nmr.generate_nmr_calculation",
            "calc_type": calc_type,
            "poscar_sha256": poscar_sha256(structure),
            "quad_efg": list(quad_efg) if quad_efg is not None else None,
            "ngyromag": [float(value) for value in ngyromag] if ngyromag is not None else None,
            "magnetic_order": magnetic_order,
            # Both, not just the binary: a tag can move this off the
            # obvious choice (LZORA takes a Gamma-only shielding run to
            # vasp_std), and that is a submission-time surprise unless
            # the manifest says why. See vasp_binary_with_reason.
            "vasp_binary": binary,
            "vasp_binary_reason": binary_reason,
        },
    }
    manifest_path = output_dir / "nmr_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    return {"output_dir": output_dir, "manifest_path": manifest_path, "incar": incar}


# ---------------------------------------------------------------------------
# Parse: OUTCAR -> NMRResult
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Hand-rolled "CSA tensor (J. Mason...)" block parser (see module docstring,
# "Shielding (LCHIMAG) -- hand-rolled parser, not pymatgen").
# ---------------------------------------------------------------------------

_FLOAT_RE = r"[-+]?\d+\.\d+"
_CSA_HEADER_RE = re.compile(
    r"CSA tensor \(J\. Mason, Solid State Nucl\. Magn\. Reson\. 2, 285 \(1993\)\)"
)
_CSA_ROW1_RE = re.compile(
    rf"^\s*(\d+)\s+1\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})"
    rf"\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*$"
)
_CSA_ROW23_RE = re.compile(
    rf"^\s*[23]\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})"
    rf"\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*$"
)
_CSA_SUMMARY_RE = re.compile(
    rf"^\s*\(\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*\)"
    rf"\s*\(\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*\)\s*$"
)


def _parse_csa_block(outcar_text: str) -> list[dict]:
    """Parse VASP's "CSA tensor (J. Mason...)" OUTCAR block into one dict
    per ion (0-based ``index``, both G=0 conventions' 3x3 tensor and
    (iso_shield, span, skew) summary) -- see module docstring for the
    confirmed real-file layout this is written against.
    """
    lines = outcar_text.splitlines()
    header_idx = next((i for i, line in enumerate(lines) if _CSA_HEADER_RE.search(line)), None)
    if header_idx is None:
        raise ValueError(
            "No 'CSA tensor (J. Mason...)' block found in the OUTCAR -- was "
            "this a LCHIMAG=.TRUE. calculation? (VASP prints this block "
            "unconditionally for LCHIMAG=T.)"
        )

    sites: list[dict] = []
    i = header_idx
    n = len(lines)
    while i < n:
        line = lines[i]
        if "IF SPAN.EQ.0" in line:
            break
        m1 = _CSA_ROW1_RE.match(line)
        if m1 is None:
            i += 1
            continue
        ion = int(m1.group(1))
        if i + 3 >= n:
            raise ValueError(
                f"Truncated CSA tensor block for ion {ion} (around line "
                f"{i + 1}) -- OUTCAR may be from an interrupted VASP job."
            )
        m2 = _CSA_ROW23_RE.match(lines[i + 1])
        m3 = _CSA_ROW23_RE.match(lines[i + 2])
        msum = _CSA_SUMMARY_RE.match(lines[i + 3])
        if m2 is None or m3 is None or msum is None:
            raise ValueError(
                f"Malformed CSA tensor block for ion {ion} in the OUTCAR "
                f"(around line {i + 1}) -- expected 3 BDIR rows + a "
                "parenthesised (iso_shield span skew) summary line for "
                "each of the EXCLUDING/INCLUDING G=0 columns."
            )
        row1_excl = [float(m1.group(k)) for k in (2, 3, 4)]
        row1_incl = [float(m1.group(k)) for k in (5, 6, 7)]
        row2_excl = [float(m2.group(k)) for k in (1, 2, 3)]
        row2_incl = [float(m2.group(k)) for k in (4, 5, 6)]
        row3_excl = [float(m3.group(k)) for k in (1, 2, 3)]
        row3_incl = [float(m3.group(k)) for k in (4, 5, 6)]

        sites.append(
            {
                "index": ion - 1,
                "tensor_excl_g0": np.array([row1_excl, row2_excl, row3_excl]),
                "tensor_incl_g0": np.array([row1_incl, row2_incl, row3_incl]),
                "sigma_iso_excl_g0": float(msum.group(1)),
                "span_excl_g0": float(msum.group(2)),
                "skew_excl_g0": float(msum.group(3)),
                "sigma_iso_incl_g0": float(msum.group(4)),
                "span_incl_g0": float(msum.group(5)),
                "skew_incl_g0": float(msum.group(6)),
            }
        )
        i += 4

    if not sites:
        raise ValueError(
            "Found the 'CSA tensor' header but no per-ion rows after it -- "
            "OUTCAR may be truncated (e.g. an interrupted VASP job)."
        )
    return sites


_G0_HEADER_RE = re.compile(r"G=0 CONTRIBUTION TO CHEMICAL SHIELDING")
_G0_ROW_RE = re.compile(rf"^\s*[123]\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s+({_FLOAT_RE})\s*$")


def _parse_g0_contribution_tensor(outcar_text: str) -> np.ndarray | None:
    """VASP's single, whole-cell "G=0 CONTRIBUTION TO CHEMICAL SHIELDING
    (field along BDIR)" tensor -- diagnostic only, see module docstring.
    Returns None if the block isn't present (rather than raising: this is
    auxiliary data, not required for NMRSiteResult)."""
    lines = outcar_text.splitlines()
    header_idx = next((i for i, line in enumerate(lines) if _G0_HEADER_RE.search(line)), None)
    if header_idx is None:
        return None
    rows = []
    for line in lines[header_idx : header_idx + 15]:
        m = _G0_ROW_RE.match(line)
        if m:
            rows.append([float(m.group(k)) for k in (1, 2, 3)])
        if len(rows) == 3:
            break
    if len(rows) != 3:
        return None
    return np.array(rows)


_CORE_SHIELDING_HEADER_RE = re.compile(r"Core NMR properties")
_CORE_SHIELDING_ROW_RE = re.compile(rf"^\s*\d+\s+(\S+)\s+({_FLOAT_RE})\s*$")


def _parse_core_shielding_table(outcar_text: str) -> dict[str, float] | None:
    """Per-*species* (not per-ion) isotropic core-shielding constant from
    "Core NMR properties" / "typ El Core shielding (ppm)" -- diagnostic
    only (see module docstring): already baked into every site's CSA
    value, captured here purely so it can be cross-checked."""
    lines = outcar_text.splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines) if _CORE_SHIELDING_HEADER_RE.search(line)), None
    )
    if header_idx is None:
        return None
    table: dict[str, float] = {}
    for line in lines[header_idx : header_idx + 20]:
        m = _CORE_SHIELDING_ROW_RE.match(line)
        if m:
            table[m.group(1)] = float(m.group(2))
    return table or None


def _parse_shielding_sites(outcar_text: str, species: list[str] | None) -> list[NMRSiteResult]:
    """Hand-rolled parser for the "CSA tensor" OUTCAR block -- see module
    docstring for why this replaced pymatgen's ``Outcar.
    read_chemical_shielding()``."""
    raw_sites = _parse_csa_block(outcar_text)

    sites = []
    for raw in raw_sites:
        i = raw["index"]
        sigma_iso = raw["sigma_iso_incl_g0"]
        span_ppm = raw["span_incl_g0"]
        skew = raw["skew_incl_g0"]

        # Via nmr_tensors rather than inline arithmetic: VASP prints its
        # own (Herzfeld-Berger/Mason) convention, and the Haeberlen
        # anisotropy/asymmetry are a *relabelling* of it whose xx/yy
        # order is easy to get backwards -- which this package did, for
        # every anisotropic tensor, until the 0 <= eta <= 1 invariant was
        # asserted (see nmr_tensors.py's module docstring).
        described = haeberlen(HerzfeldBerger(isotropic=sigma_iso, span=span_ppm, skew=skew))
        aniso, asym = described.anisotropy, described.asymmetry

        sites.append(
            NMRSiteResult(
                index=i,
                species=species[i] if species else None,
                sigma_iso_ppm=sigma_iso,
                span_ppm=span_ppm,
                skew=skew,
                anisotropy_ppm=aniso,
                asymmetry_cs=asym,
                cs_tensor_ppm=raw["tensor_incl_g0"],
                sigma_iso_ppm_excl_g0=raw["sigma_iso_excl_g0"],
                span_ppm_excl_g0=raw["span_excl_g0"],
                skew_excl_g0=raw["skew_excl_g0"],
                cs_tensor_ppm_excl_g0=raw["tensor_excl_g0"],
            )
        )
    return sites


def _resolve_quad_moment(
    quad_efg_moments: dict[str, float] | None, species: str | None
) -> float | None:
    if not quad_efg_moments or species is None:
        return None
    return quad_efg_moments.get(species)


def _parse_efg_sites(
    outcar,
    species: list[str] | None = None,
    quad_efg_moments: dict[str, float | None] | None = None,
) -> list[NMRSiteResult]:
    """Per-site EFG results from an LEFG OUTCAR.

    ``outcar`` is a path (str or ``Path``) or a pymatgen ``Outcar``. A
    path is loaded through ``_outcar.load_outcar_for_reading``, for the
    reason ``parse_nmr_calculation`` gives, and the two EFG tables are
    read here whenever the ``Outcar`` does not already hold them -- so
    an object from ``Outcar(path)`` works too, whether or not its own
    ``__init__`` happened to read them.

    ``species`` (one symbol per atom, POSCAR order) defaults to what the
    OUTCAR records about itself (``_species_from_outcar``), so a bare
    OUTCAR with no structure beside it still gets labelled sites.

    Where C_Q comes from, first match wins:

    1. ``quad_efg_moments`` -- recomputed from V_zz, warning if it
       contradicts a moment VASP was given (see below);
    2. VASP's own "NMR quadrupolar parameters" table, present when
       ``QUAD_EFG`` was set;
    3. ``QUAD_EFG_MOMENTS``.

    A species whose moment is ``None`` (I <= 1/2: 1H, 13C, 19F, 31P,
    ground-state 57Fe, ...) gets no C_Q and no warning -- there is
    nothing to compute. A species absent from every source gets no C_Q
    either, but that *is* missing data, so it is named in one warning.
    """
    if isinstance(outcar, (str, Path)):
        from ._outcar import load_outcar_for_reading

        outcar = load_outcar_for_reading(outcar)
    if "unsym_efg_tensor" not in outcar.data:
        outcar.read_nmr_efg_tensor()
    if "efg" not in outcar.data:
        from ._outcar import read_optional_table

        read_optional_table(outcar, "read_nmr_efg", "efg", [])

    raw_tensors = outcar.data.get("unsym_efg_tensor")
    if not raw_tensors:
        raise ValueError(
            "No EFG tensor found in the OUTCAR -- was this a LEFG=.TRUE. "
            "calculation?"
        )
    vasp_table = outcar.data.get("efg") or []

    if species is None:
        species = _species_from_outcar(_read_outcar_text(outcar.filename))
        if species is not None and len(species) != len(raw_tensors):
            species = None
        if species is None:
            warnings.warn(
                f"{outcar.filename}: could not tell which species each EFG "
                "site is from the OUTCAR header ('ions per type' plus one "
                "TITEL/VRHFIN line per POTCAR), so species -- and any C_Q "
                "VASP did not print itself -- stay None. Pass the "
                "structure (or put its POSCAR beside the OUTCAR) to label "
                "the sites.",
                stacklevel=3,
            )

    known_moments = {**QUAD_EFG_MOMENTS, **(quad_efg_moments or {})}
    unknown_species: list[str] = []

    sites = []
    for i, raw in enumerate(raw_tensors):
        t = np.asarray(raw, dtype=float)
        t_sym = (t + t.T) / 2.0
        # Magnitude-sorted, never label-trusted -- see nmr_tensors.py.
        efg = efg_parameters(t_sym)
        v_zz, eta = efg.v_zz, efg.eta_q

        sp = species[i] if species else None
        q_mb = None
        cq_mhz = None
        if i < len(vasp_table):
            # VASP's own directly-computed Cq (only present if QUAD_EFG
            # was set for this species at calculation time) -- authoritative
            # over our own cq_from_vzz when available.
            cq_mhz = float(vasp_table[i]["cq"])
            q_mb = float(vasp_table[i]["nuclear_quadrupole_moment"])

        user_q = _resolve_quad_moment(quad_efg_moments, sp)
        if user_q is not None:
            # The double-counting trap QUAD_EFG creates: VASP has already
            # applied *its* Q to produce the Cq in the OUTCAR, so a
            # different Q supplied here silently replaces that number
            # with one the OUTCAR does not contain. The V_zz tensor is
            # unaffected (VASP prints it in V/Angstrom^2 either way, not
            # pre-multiplied), so this is a Q-vs-Q conflict, not a unit
            # one -- but a reader comparing this result against the
            # OUTCAR's own table would find two different Cq values for
            # the same site with nothing to explain it. Say so.
            if q_mb is not None and abs(q_mb - user_q) > _QUAD_MOMENT_TOL_MB:
                warnings.warn(
                    f"site {i} ({sp}): QUAD_EFG was set at calculation time "
                    f"with Q = {q_mb} mb, but quad_efg_moments supplies "
                    f"Q = {user_q} mb -- recomputing Cq from V_zz with "
                    "yours, so the returned c_q_mhz will not match the "
                    "OUTCAR's own 'NMR quadrupolar parameters' table. Drop "
                    "quad_efg_moments to keep VASP's value, or check which "
                    "isotope you mean (see nmr.QUAD_EFG_MOMENTS).",
                    stacklevel=3,
                )
            q_mb = user_q
            cq_mhz = _cq_from_vzz(float(v_zz), user_q)
        elif cq_mhz is None and sp is not None:
            # No QUAD_EFG at calculation time and nothing supplied: fall
            # back to this module's own sourced moments.
            if sp not in known_moments:
                if sp not in unknown_species:
                    unknown_species.append(sp)
            elif known_moments[sp] is not None:
                q_mb = float(known_moments[sp])
                cq_mhz = _cq_from_vzz(float(v_zz), q_mb)

        sites.append(
            NMRSiteResult(
                index=i,
                species=sp,
                v_zz=float(v_zz),
                eta_efg=eta,
                efg_tensor=t_sym,
                quadrupole_moment_mb=q_mb,
                c_q_mhz=cq_mhz,
                quadrupole_splitting_mm_s=(
                    mossbauer_quadrupole_splitting_mm_s(float(v_zz), eta) if sp == "Fe" else None
                ),
            )
        )

    if unknown_species:
        warnings.warn(
            f"No nuclear quadrupole moment known for {', '.join(unknown_species)}, "
            "so c_q_mhz is None on those sites (V_zz and eta are unaffected). "
            "QUAD_EFG was not set for this run and nmr.QUAD_EFG_MOMENTS has "
            "no entry: pass quad_efg_moments={species: Q_mb} with a sourced "
            "value (Pyykkoe's compilation), or set QUAD_EFG and rerun.",
            stacklevel=3,
        )
    return sites


_NGYROMAG_RE = re.compile(r"^\s*NGYROMAG\s*=\s*(.+)$", re.MULTILINE)
_IONS_PER_TYPE_RE = re.compile(r"ions per type\s*=\s*(.+)$", re.MULTILINE)
# One of each per POTCAR block: "TITEL  = PAW_PBE Na_pv 19Sep2006" and
# "VRHFIN =Cd : s2 d10" (the space before the colon is real -- see
# tests/data/CdTe_bulk_XAS_TeK_OUTCAR). The "POTCAR:" summary lines at the
# top of the file are deliberately not used: VASP repeats them a variable
# number of times.
_TITEL_RE = re.compile(r"^\s*TITEL\s*=\s*\S+\s+(\S+)", re.MULTILINE)
_VRHFIN_RE = re.compile(r"^\s*VRHFIN\s*=\s*([A-Za-z]+)\s*:", re.MULTILINE)


def _read_outcar_text(outcar_path) -> str:
    from monty.io import zopen

    with zopen(str(outcar_path), "rt", errors="replace") as handle:
        return handle.read()


def _element_of(potcar_symbol: str) -> str | None:
    """``"Na_pv"`` / ``"H.75"`` / ``"Cd"`` -> the element, or ``None``
    if the symbol does not start with one."""
    from pymatgen.core.periodic_table import Element

    match = re.match(r"[A-Z][a-z]?", potcar_symbol)
    if match is None or not Element.is_valid_symbol(match.group(0)):
        return None
    return match.group(0)


def _species_from_outcar(outcar_text: str) -> list[str] | None:
    """One element symbol per atom, in POSCAR order, from the OUTCAR
    alone: each POTCAR block's element (its TITEL line, cross-checked
    against VRHFIN) repeated by the matching "ions per type" count.

    ``None`` whenever the header does not settle it -- no "ions per
    type" line, a different number of POTCAR blocks than counts, or
    TITEL and VRHFIN naming different elements -- rather than a guess:
    a list one block out of step would put every species on the wrong
    atoms.
    """
    match = _IONS_PER_TYPE_RE.search(outcar_text)
    if match is None:
        return None
    try:
        counts = [int(token) for token in match.group(1).split()]
    except ValueError:
        return None

    def _usable(elements: list[str | None]) -> list[str] | None:
        if len(elements) != len(counts) or None in elements:
            return None
        return elements

    from_titel = _usable([_element_of(s) for s in _TITEL_RE.findall(outcar_text)])
    from_vrhfin = _usable([_element_of(s) for s in _VRHFIN_RE.findall(outcar_text)])
    if from_titel and from_vrhfin and from_titel != from_vrhfin:
        return None
    elements = from_titel or from_vrhfin
    if elements is None:
        return None
    return [element for element, count in zip(elements, counts) for _ in range(count)]

# VASP's default is NGYROMAG = NTYP*1.0 ("If one does not set NGYROMAG in
# the INCAR file, VASP assumes a factor of 1 for each species" -- its wiki
# page), so a species left at exactly 1.0 has been scaled by a
# placeholder, not by a gyromagnetic ratio. Compared with a tolerance
# rather than by equality because the INCAR echo is text: "1.0", "1",
# "1.00" all mean the default.
_DEFAULT_NGYROMAG = 1.0
_NGYROMAG_DEFAULT_TOL = 1e-9


def _parse_ngyromag(outcar_text: str) -> list[float] | None:
    """The ``NGYROMAG`` values from the OUTCAR's verbatim ``INCAR:`` echo,
    or ``None`` if the tag was never set.

    Read from the echo rather than from VASP's effective-parameter dump
    because the dump does not repeat it -- the echo is the only place the
    values that actually scaled the output survive into the output file.
    """
    match = _NGYROMAG_RE.search(outcar_text)
    if match is None:
        return None
    values: list[float] = []
    for token in match.group(1).replace(",", " ").split():
        # VASP accepts "3*5.0" repeat syntax in an INCAR, and the echo
        # reproduces whatever was written.
        if "*" in token:
            count, _, value = token.partition("*")
            try:
                values.extend([float(value)] * int(count))
            except ValueError:
                return None
        else:
            try:
                values.append(float(token))
            except ValueError:
                # A trailing comment ("! Na, P") ends the numeric part.
                break
    return values or None


def _species_count(outcar_text: str, species: list[str] | None) -> int | None:
    """How many atomic species this calculation had, for checking
    ``NGYROMAG``'s length: from the structure if one was supplied (its
    species *order* is what NGYROMAG must match), else from VASP's own
    "ions per type" line."""
    if species is not None:
        # Distinct species in first-appearance order, i.e. POTCAR block
        # order for any structure written by this package.
        seen: list[str] = []
        for symbol in species:
            if symbol not in seen:
                seen.append(symbol)
        return len(seen)
    match = _IONS_PER_TYPE_RE.search(outcar_text)
    if match is None:
        return None
    return len(match.group(1).split())


def _require_ngyromag(
    outcar_text: str, outcar_path: Path, species: list[str] | None
) -> list[float]:
    """Return the per-species gyromagnetic ratios, or refuse.

    This is the first of ``LHYPERFINE``'s two silent-failure modes, and
    the one that makes every number in the output meaningless rather than
    merely incomplete. ``NGYROMAG`` defaults to ``NTYP*1.0``: if it is
    absent, VASP scales the hyperfine coupling of every species by 1
    MHz/T instead of that nucleus's actual gyromagnetic ratio, and prints
    a perfectly normal-looking table of MHz values that mean nothing.
    There is no way to recover from that after the fact (the ratio is
    baked into the printed numbers, and this parser cannot know which
    isotope was intended), so an OUTCAR without a usable NGYROMAG is
    refused rather than scaled by a guess.

    Three ways it is unusable, all refused:

    - the tag is absent (every species at the 1.0 default);
    - it has the wrong number of values for the number of species -- in
      which case VASP has silently matched them to the *wrong* species,
      since the tag is positional in POTCAR order;
    - every value is exactly the 1.0 default, which is
      indistinguishable from not having set it.
    """
    values = _parse_ngyromag(outcar_text)
    advice = (
        "Set NGYROMAG in the INCAR to one gyromagnetic ratio (MHz/T) per "
        "atomic species, in POTCAR order, and re-run -- the ratio is "
        "baked into the printed MHz values, so it cannot be corrected "
        "afterwards. inputs.nmr_hyperfine_incar fills it from a sourced "
        "isotope table."
    )
    if values is None:
        raise ValueError(
            f"{outcar_path} is a hyperfine (LHYPERFINE) calculation with no "
            "NGYROMAG in its INCAR. VASP's default is NTYP*1.0 ('If one "
            "does not set NGYROMAG in the INCAR file, VASP assumes a factor "
            "of 1 for each species' -- its wiki), so every A value in this "
            f"OUTCAR was scaled by 1 MHz/T rather than by a real nuclear "
            f"gyromagnetic ratio and is physically meaningless. {advice}"
        )

    expected = _species_count(outcar_text, species)
    if expected is not None and len(values) != expected:
        raise ValueError(
            f"{outcar_path}: NGYROMAG has {len(values)} value(s) but this "
            f"calculation has {expected} atomic species. The tag is "
            "positional (one value per species, in POTCAR order), so a "
            "mismatched list means the ratios were applied to the wrong "
            f"species -- silently. {advice}"
        )

    if all(abs(value - _DEFAULT_NGYROMAG) < _NGYROMAG_DEFAULT_TOL for value in values):
        raise ValueError(
            f"{outcar_path}: every NGYROMAG value is 1.0, which is VASP's "
            "own default -- indistinguishable from not setting the tag at "
            "all, and equally meaningless as a gyromagnetic ratio (no "
            f"stable nucleus has gamma/2pi = 1 MHz/T). {advice}"
        )
    return values


# VASP's three LHYPERFINE tables, with the header patterns of pymatgen's
# Outcar.read_fermi_contact_shift, but read one at a time. pymatgen reads
# the three as one: a row it cannot match empties all three, and 2025.10.7
# then raises IndexError, so a finished run read as one with no contact
# table. One such row is real: VASP prints the diagonalised table's
# asymmetry, (A_yy - A_xx)/A_zz, as NaN where A_zz = 0, as on every site of
# a species at NGYROMAG = 0 (a dopant with no sourced ratio, as
# generate_nmr_calculation writes it; NFPP's Ti, Nb and Mo). NaN is
# accepted in that column only.
_HYPERFINE_NUMBER = r"([-]?\d+\.\d+)"
_HYPERFINE_TABLES = {
    "fch": (
        "Fermi contact (isotropic) hyperfine coupling parameter (MHz)",
        r"\s*Fermi contact \(isotropic\) hyperfine coupling parameter \(MHz\)\s+"
        r"\s*\-+"
        r"\s*ion\s+A_pw\s+A_1PS\s+A_1AE\s+A_1c\s+A_tot\s+"
        r"\s*\-+",
        r"(?:\d+)\s+" + r"\s+".join([_HYPERFINE_NUMBER] * 5),
    ),
    "dh": (
        "Dipolar hyperfine coupling parameters (MHz)",
        r"\s*Dipolar hyperfine coupling parameters \(MHz\)\s+"
        r"\s*\-+"
        r"\s*ion\s+A_xx\s+A_yy\s+A_zz\s+A_xy\s+A_xz\s+A_yz\s+"
        r"\s*\-+",
        r"(?:\d+)\s+" + r"\s+".join([_HYPERFINE_NUMBER] * 6),
    ),
    "th": (
        "Total hyperfine coupling parameters after diagonalization (MHz)",
        r"\s*Total hyperfine coupling parameters after diagonalization \(MHz\)\s+"
        r"\s*\(convention: \|A_zz\| > \|A_xx\| > \|A_yy\|\)\s+"
        r"\s*\-+"
        r"\s*ion\s+A_xx\s+A_yy\s+A_zz\s+asymmetry \(A_yy - A_xx\)/ A_zz\s+"
        r"\s*\-+",
        r"(?:\d+)\s+" + r"\s+".join([_HYPERFINE_NUMBER] * 3) + r"\s+([-]?\d+\.\d+|NaN)",
    ),
}


def _read_hyperfine_tables(outcar, outcar_text: str, outcar_path: Path) -> dict[str, list[list[float]]]:
    """``{"fch", "dh", "th": rows}``, each table on its own; an absent
    table is empty. A table that is there but gives fewer rows than the
    contact table has a row this cannot read, and is refused rather than
    leaving those sites without it."""
    tables: dict[str, list[list[float]]] = {}
    for key, (_title, header, row) in _HYPERFINE_TABLES.items():
        try:
            tables[key] = outcar.read_table_pattern(header, row, r"\-+", postprocess=float, last_one_only=True)
        except IndexError:  # pymatgen 2025.10.7, on a table it does not find
            tables[key] = []
    for key in ("dh", "th"):
        title = _HYPERFINE_TABLES[key][0]
        if tables["fch"] and title in outcar_text and len(tables[key]) != len(tables["fch"]):
            raise ValueError(
                f"{outcar_path}: its '{title}' table gives {len(tables[key])} readable rows against "
                f"the contact table's {len(tables['fch'])}, so a row in it is not in VASP's layout. "
                "Refusing rather than leaving those sites without it."
            )
    return tables


def _parse_hyperfine_sites(
    outcar_path: Path,
    outcar_text: str,
    species: list[str] | None,
) -> tuple[list[NMRSiteResult], dict]:
    """``(sites, provenance)`` for an ``LHYPERFINE`` calculation.

    The three tables VASP prints (Fermi contact decomposition, dipolar
    parameters, diagonalised total) are read with the header and column
    patterns of pymatgen's ``Outcar.read_fermi_contact_shift``, which
    match the wiki's documented layout (``ion A_pw A_1PS A_1AE A_1c
    A_tot``), through pymatgen's ``read_table_pattern``; but each table
    on its own, and with VASP's NaN asymmetry (``_HYPERFINE_TABLES``).
    The file is reached through ``_outcar.load_outcar_for_reading`` for
    the same reason the EFG path is: ``Outcar.__init__`` cannot be run on
    these files.

    The layout was checked against real VASP 6.6.0 output on 2026-10-27
    (17 NFPP cells of 207 and 208 atoms, with and without a species at
    NGYROMAG = 0); the fixtures in ``tests/test_nmr_hyperfine.py`` are
    still hand-built in it.
    """
    from ._outcar import load_outcar_for_reading

    ratios = _require_ngyromag(outcar_text, outcar_path, species)

    outcar = load_outcar_for_reading(outcar_path)
    # Absent or cut off: refused just below, with the reason.
    tables = _read_hyperfine_tables(outcar, outcar_text, outcar_path)
    contact = tables["fch"]
    dipolar = tables["dh"]
    total = tables["th"]

    if not contact:
        raise ValueError(
            f"{outcar_path} has no 'Fermi contact (isotropic) hyperfine "
            "coupling parameter (MHz)' table -- not a finished LHYPERFINE "
            "calculation, or a truncated OUTCAR."
        )

    # Species order -> the NGYROMAG index for each site, so the ratio
    # actually applied can be reported per site.
    ratio_by_site: list[float | None] = []
    if species is not None:
        order: list[str] = []
        for symbol in species:
            if symbol not in order:
                order.append(symbol)
        ratio_by_site = [
            ratios[order.index(symbol)] if order.index(symbol) < len(ratios) else None
            for symbol in species
        ]

    sites: list[NMRSiteResult] = []
    for index, row in enumerate(contact):
        a_pw, a_1ps, a_1ae, a_1c, a_tot = (float(value) for value in row[:5])
        site = NMRSiteResult(
            index=index,
            species=species[index] if species is not None and index < len(species) else None,
            a_pw_mhz=a_pw,
            a_1ps_mhz=a_1ps,
            a_1ae_mhz=a_1ae,
            a_1c_mhz=a_1c,
            a_tot_mhz=a_tot,
            # The one derived quantity, and it is a sum, not a choice:
            # both terms are reported, and which to use stays the
            # caller's explicit decision downstream.
            a_tot_plus_1c_mhz=a_tot + a_1c,
            gyromagnetic_ratio_mhz_per_t=(
                ratio_by_site[index] if index < len(ratio_by_site) else None
            ),
        )
        if index < len(dipolar):
            a_xx, a_yy, a_zz, a_xy, a_xz, a_yz = (float(value) for value in dipolar[index][:6])
            site.a_dipolar_tensor_mhz = np.array(
                [[a_xx, a_xy, a_xz], [a_xy, a_yy, a_yz], [a_xz, a_yz, a_zz]], dtype=float
            )
        if index < len(total):
            t_xx, t_yy, t_zz, asymmetry = (float(value) for value in total[index][:4])
            site.a_total_principal_mhz = np.array([t_xx, t_yy, t_zz], dtype=float)
            site.a_total_asymmetry = asymmetry
        sites.append(site)

    provenance = {
        "ngyromag_mhz_per_t": [float(value) for value in ratios],
        "hyperfine_core_term": (
            "A_1c reported separately from A_tot; VASP excludes it from A_tot "
            "('We have chosen NOT to include the core contributions A1c in "
            "Atot'), so a_tot_plus_1c_mhz is the with-core sum. No default "
            "choice is made here -- see paramagnetic.contact_shift's "
            "include_core_polarisation."
        ),
        "n_dipolar_rows": len(dipolar),
        "n_total_rows": len(total),
    }
    return sites, provenance


def _refuse_legacy_shielding_output(outcar_text: str, outcar_path: Path) -> None:
    """Refuse an OUTCAR written with ``LNMRLEG=.TRUE.``.

    That tag (new in 6.6.0, default ``.FALSE.``) restores the pre-6.6.0
    NMR output format, whose wiki description states that "the chemical
    shift (the negative of the chemical shielding) is always printed".
    This module's parser reads the 6.6.0 block's ``iso_shield`` column
    and applies **no** sign flip -- deliberately, and confirmed against
    the real fixture (see the module docstring). Reading a legacy block
    with it would therefore return every shielding with the wrong sign:
    a silent, physically plausible, entirely wrong result, and the exact
    failure mode this package refuses to leave to chance.

    Refused rather than handled because there is no legacy-format OUTCAR
    here to pin a second parser against -- the same standard the EFG
    path is held to. Re-run without ``LNMRLEG``, or read the
    ``NMRCAR.magres`` file instead (``shielding_source="magres"``),
    which the legacy switch does not affect.
    """
    match = _LNMRLEG_RE.search(outcar_text)
    if match is None or not match.group(1).upper().startswith("T"):
        return
    raise ValueError(
        f"{outcar_path} was written with LNMRLEG=.TRUE., i.e. VASP's "
        "pre-6.6.0 NMR output format, in which the printed quantity is "
        "the chemical *shift* (the negative of the shielding) rather "
        "than the iso_shield column this parser reads -- so every value "
        "would come back sign-flipped. Refusing rather than guessing at "
        "a format no fixture here pins. Re-run without LNMRLEG, or pass "
        f'shielding_source="magres" to read {MAGRES_FILENAME} instead '
        "(unaffected by that tag)."
    )


def _warn_if_unpinned_vasp_version(vasp_version: str | None, outcar_path: Path) -> None:
    """Warn when a shielding OUTCAR predates the release this parser is
    pinned against (see ``_SHIELDING_PINNED_VASP_VERSION``).

    A warning, not a refusal: the "CSA tensor (J. Mason...)" block has
    existed for many releases, ``_parse_csa_block`` validates the header
    and column layout it actually finds (and raises if they don't
    match), and refusing outright would make every pre-6.6.0 OUTCAR
    unreadable to guard against a difference that may not exist in this
    particular block. What is *not* acceptable is being silent about it.
    """
    if vasp_version is None:
        return
    try:
        parsed = tuple(int(part) for part in vasp_version.split(".")[:3])
    except ValueError:
        return
    if parsed >= _SHIELDING_PINNED_VASP_VERSION:
        return
    pinned = ".".join(str(part) for part in _SHIELDING_PINNED_VASP_VERSION)
    warnings.warn(
        f"{outcar_path} was written by VASP {vasp_version}, but this "
        f"module's chemical-shielding parser is pinned against {pinned} "
        f"output (whose changelog records 'Updated chemical shieldings "
        "output in OUTCAR'). The block's own header and column layout "
        "are still checked before anything is read, so a genuinely "
        "different layout raises rather than misparses -- but the values "
        "have not been verified against this version. Cross-check "
        f"against {MAGRES_FILENAME} if you have one.",
        stacklevel=3,
    )


def _sites_from_magres(magres_data: dict, species: list[str] | None) -> list[NMRSiteResult]:
    """Magres tensors -> ``NMRSiteResult``s, INCLUDING-G=0 convention.

    Only the plain-named fields are filled; ``*_excl_g0`` stay ``None``.
    That is the point rather than an omission: the Magres file carries
    one convention (the wiki: "here it [the macroscopic susceptibility]
    is included in the chemical shielding"), and the two-convention
    shape has to survive in the model or ``nmr_shifts``'s refusal to mix
    conventions across a reference quietly becomes dead code. Half-
    populated and honest beats collapsed into one number.

    ``span``/``skew``/``anisotropy``/``asymmetry`` are also left
    ``None``: they are VASP's own summary of the tensor, absent from a
    Magres file, and deriving them here would mean picking a tensor
    convention -- which is its own piece of work, with its own tests,
    and is not smuggled into a parsing change.
    """
    tensors = magres_data["cs_tensor_ppm"]
    isos = magres_data["sigma_iso_ppm"]
    magres_species = magres_data["species"]

    if species is not None:
        if len(species) != len(magres_species):
            raise ValueError(
                f"{MAGRES_FILENAME} has {len(magres_species)} atoms but the "
                f"structure has {len(species)} -- refusing to guess which "
                "sites correspond."
            )
        mismatched = [
            (index, expected, found)
            for index, (expected, found) in enumerate(zip(species, magres_species))
            if expected != found
        ]
        if mismatched:
            index, expected, found = mismatched[0]
            raise ValueError(
                f"{MAGRES_FILENAME}'s atom order does not match the "
                f"structure's: site {index} is {expected!r} in the "
                f"structure and {found!r} in the Magres file "
                f"({len(mismatched)} site(s) differ). Magres indexes atoms "
                "per species rather than globally, so a permuted list is a "
                "real possibility -- refusing rather than silently putting "
                "one atom's shielding on another's site, which nothing "
                "downstream would catch."
            )

    return [
        NMRSiteResult(
            index=index,
            species=(species[index] if species is not None else magres_species[index]),
            sigma_iso_ppm=float(isos[index]),
            cs_tensor_ppm=np.asarray(tensors[index], dtype=float),
        )
        for index in range(len(magres_species))
    ]


def _crosscheck_shielding_sources(
    outcar_sites: list[NMRSiteResult], magres_data: dict, outcar_path: Path
) -> None:
    """Raise if the OUTCAR block and the Magres file disagree.

    This is what makes the (otherwise unpinned) Magres path trustworthy
    on any real run that has both files: they are the same quantity from
    the same calculation, so a disagreement is not a tolerance question,
    it is one of them being read wrongly -- a permuted atom order, a G=0
    convention mismatch, a unit slip. Rather than pick a winner, refuse
    and say which site is worst.
    """
    magres_isos = magres_data["sigma_iso_ppm"]
    if len(magres_isos) != len(outcar_sites):
        raise ValueError(
            f"{MAGRES_FILENAME} has {len(magres_isos)} atoms but "
            f"{outcar_path}'s CSA block has {len(outcar_sites)} -- these are "
            "not two views of the same calculation."
        )
    deltas = np.array(
        [
            abs((site.sigma_iso_ppm or 0.0) - float(magres_iso))
            for site, magres_iso in zip(outcar_sites, magres_isos)
        ]
    )
    tolerances = np.array(
        [_crosscheck_tolerance_ppm(site.sigma_iso_ppm or 0.0) for site in outcar_sites]
    )
    # Ranked by how far each site exceeds *its own* tolerance, so the
    # site named is the worst offender rather than merely the largest
    # shielding.
    excess = deltas - tolerances
    worst = int(np.argmax(excess))
    if excess[worst] > 0.0:
        raise ValueError(
            f"{outcar_path}'s CSA block and {MAGRES_FILENAME} disagree on "
            f"sigma_iso: site {worst} is "
            f"{outcar_sites[worst].sigma_iso_ppm:.4f} ppm in the OUTCAR and "
            f"{float(magres_isos[worst]):.4f} ppm in the Magres file "
            f"(difference {deltas[worst]:.4g} ppm, tolerance "
            f"{tolerances[worst]:.4g} ppm at this magnitude -- see "
            "nmr._crosscheck_tolerance_ppm). Both claim to be the same "
            "run's INCLUDING-G=0 shielding, so one is being read wrongly "
            "-- most likely an atom-order permutation or a convention "
            "mismatch. Refusing to pick one."
        )


def _read_shielding(
    root: Path,
    outcar_text: str,
    outcar_path: Path,
    species: list[str] | None,
    vasp_version: str | None,
    preference: str,
) -> tuple[list[NMRSiteResult], str, dict]:
    """``(sites, source, provenance)`` for a shielding calculation.

    ``preference`` (``parse_nmr_calculation``'s ``shielding_source``):

    - ``"auto"`` (default): read the **OUTCAR** when its CSA block is
      there, and use ``NMRCAR.magres`` to *verify* it when both are
      present. This is deliberately not "prefer Magres" -- see the
      docstring note below -- and falls back to Magres when the OUTCAR
      block is unusable.
    - ``"outcar"`` / ``"magres"``: force one, and fail if it is not
      available.

    **Why the OUTCAR wins a tie**, against the obvious argument that a
    standard versioned format beats grepping an OUTCAR: the OUTCAR
    parser here is pinned against real VASP 6.6.0 output, the Magres
    reader is not pinned against anything (no real ``NMRCAR.magres``
    exists in this project yet -- see ``_magres.py``), and the Magres
    file carries strictly *less*: one G=0 convention instead of two, and
    no span/skew. Preferring it by default would mean trading a verified
    parser and a richer result for an unverified one. Using it as a
    cross-check instead keeps every advantage of the standard format --
    it catches exactly the errors a second source can catch -- while the
    first real Magres file that disagrees with an OUTCAR raises instead
    of quietly winning. ``shielding_source="magres"`` is one argument
    away for anyone who wants the other policy.

    **Reopening condition**, stated so this does not calcify: the moment
    a real ``NMRCAR.magres`` is pinned under ``tests/data/`` (see
    ``_magres.py``'s TODO), the argument above loses its main premise --
    both sources would then be pinned, and preferring the standard,
    versioned, single-convention format becomes the better default. What
    would still have to be settled first is span/skew, which a Magres
    file does not carry.
    """
    if preference not in ("auto", "outcar", "magres"):
        raise ValueError(
            f'shielding_source must be "auto", "outcar" or "magres", got '
            f"{preference!r}"
        )

    magres_path = root / MAGRES_FILENAME
    have_magres = magres_path.exists()
    have_csa = _CSA_HEADER_RE.search(outcar_text) is not None

    if preference == "magres":
        if not have_magres:
            raise FileNotFoundError(
                f'shielding_source="magres" but {magres_path} does not exist '
                "(VASP writes it for a shielding run as of 6.6.0, with "
                "LNMRCAR=T, its default)."
            )
        magres_data = read_magres_shielding(magres_path)
        return (
            _sites_from_magres(magres_data, species),
            "magres",
            {"magres_version": magres_data["magres_version"], "magres_units": magres_data["units"]},
        )

    if preference == "outcar" or have_csa:
        _refuse_legacy_shielding_output(outcar_text, outcar_path)
        _warn_if_unpinned_vasp_version(vasp_version, outcar_path)
        sites = _parse_shielding_sites(outcar_text, species)
        if preference == "outcar" or not have_magres:
            return sites, "outcar", {}
        if not magres_available():
            warnings.warn(
                f"{magres_path} is present but ASE is not installed, so it "
                "could not be used to cross-check the OUTCAR's shielding "
                'block. Install it with: pip install "doped-spectra[magres]" '
                "-- the OUTCAR values are returned either way, and "
                "metadata['shielding_source'] records that no cross-check "
                "ran.",
                stacklevel=3,
            )
            return sites, "outcar", {"magres_crosscheck": "skipped (ASE not installed)"}
        magres_data = read_magres_shielding(magres_path)
        _crosscheck_shielding_sources(sites, magres_data, outcar_path)
        return (
            sites,
            "outcar+magres",
            {
                "magres_version": magres_data["magres_version"],
                "magres_units": magres_data["units"],
                "magres_crosscheck": (
                    f"agreed on {len(sites)} site(s), within "
                    f"max({_MAGRES_CROSSCHECK_FLOOR_PPM} ppm, "
                    f"{_MAGRES_CROSSCHECK_RELATIVE:g}*|sigma_iso|) each"
                ),
            },
        )

    # No usable CSA block. Magres is the fallback, not a silent one: the
    # source ends up in the returned metadata either way.
    if have_magres and magres_available():
        _refuse_legacy_shielding_output(outcar_text, outcar_path)
        magres_data = read_magres_shielding(magres_path)
        warnings.warn(
            f"{outcar_path} has no readable CSA tensor block; reading the "
            f"shielding from {magres_path} instead. span/skew and the "
            "EXCLUDING-G=0 convention are not in a Magres file, so those "
            "fields stay None (see _magres.py).",
            stacklevel=3,
        )
        return (
            _sites_from_magres(magres_data, species),
            "magres",
            {"magres_version": magres_data["magres_version"], "magres_units": magres_data["units"]},
        )

    # Nothing readable: let the OUTCAR parser raise its own, more
    # specific error about the missing/malformed block.
    _refuse_legacy_shielding_output(outcar_text, outcar_path)
    return _parse_shielding_sites(outcar_text, species), "outcar", {}


def parse_nmr_calculation(
    root: str | Path,
    structure: Structure | None = None,
    outcar_name: str = "OUTCAR",
    quad_efg_moments: dict[str, float] | None = None,
    metadata: dict | None = None,
    *,
    force: bool = False,
    local_moment_threshold_mu_b: float = DEFAULT_LOCAL_MOMENT_THRESHOLD_MU_B,
    vasprun_name: str | None = None,
    backend: str = "vasp",
    shielding_source: str = "auto",
    allow_unconverged: bool = False,
) -> NMRResult:
    """Parse a finished LCHIMAG or LEFG calculation into an ``NMRResult``.

    Reloads ``nmr_manifest.yaml`` (written by ``generate_nmr_calculation``)
    if present, for ``calc_type`` and a best-effort POSCAR-hash integrity
    check; falls back to inferring ``calc_type`` directly from the raw
    OUTCAR text (presence of the "CSA tensor" block vs. an EFG table) if
    there's no manifest (e.g. a directory set up by hand rather than
    through ``generate_nmr_calculation``).

    Parameters
    ----------
    root
        Directory containing the OUTCAR (and, ideally, ``nmr_manifest.
        yaml`` / ``POSCAR``).
    structure
        The structure the calculation was run on, for species labels and
        the integrity check. If omitted, read from ``root/POSCAR`` when
        present; otherwise an EFG result takes its species from the
        OUTCAR header (``_parse_efg_sites``), and per-site ``species``
        stays ``None`` for the other calculation types.
    force
        Bypass the physical-validity check (``nmr_validity.
        check_observable``) that refuses e.g. a chemical shielding read
        off a spin-polarised calculation. Warns loudly and marks the
        result ``validity="forced"``, which propagates into
        ``metadata["nmr_validity"]``, into any ``Spectrum`` built from it,
        and is refused outright by ``report.analyse_defect``. Never
        silent.
    local_moment_threshold_mu_b
        Per-site |moment| (Bohr magnetons) above which a site counts as
        magnetic, forwarded to ``nmr_validity.classify_calculation``.
        Lower it deliberately for a weakly spin-polarised defect state.
    vasprun_name
        Optional filename (e.g. ``"vasprun.xml"``) under ``root``, used
        *only* to settle metallicity from the band gap rather than from
        the OUTCAR's occupations. Opt-in rather than auto-detected: it is
        a much larger file to parse, and the OUTCAR-only answer is
        already sufficient in the common case (it only ever downgrades
        validity, never blocks -- see nmr_validity.py).
    shielding_source
        Where a ``calc_type="shielding"`` result is read from:
        ``"auto"`` (default) reads the OUTCAR's CSA block and uses
        ``NMRCAR.magres`` to cross-check it when both are present,
        falling back to the Magres file if the OUTCAR block is unusable;
        ``"outcar"`` or ``"magres"`` force one. Which was actually used
        ends up in ``metadata["shielding_source"]``. See ``_read_
        shielding``'s docstring for why the OUTCAR wins a tie despite
        Magres being the standard format, and ``_magres.py`` for the
        optional ASE dependency the Magres path needs.
    backend
        Which code produced this output. Only ``"vasp"`` exists today;
        the compatibility table is keyed by it because neither VASP nor
        QE-GIPAW refuses an orbital shielding on a magnetic system, so a
        second backend must add its own rows rather than inherit a
        guarantee that does not exist (nmr_validity.py's docstring).
    quad_efg_moments
        Only used for ``calc_type="efg"``: ``{species: Q_mb}`` to compute
        ``NMRSiteResult.c_q_mhz`` from the parsed ``v_zz`` (via
        ``_cq_from_vzz``) for every site of that species -- independent of
        whether ``QUAD_EFG`` was set in the original INCAR. For a species
        it does not cover, VASP's own computed Cq is used when present,
        and ``QUAD_EFG_MOMENTS`` otherwise; see ``_parse_efg_sites`` for
        the order and for which species warn.
    metadata
        Merged into the returned ``NMRResult.metadata``.
    allow_unconverged
        Read a run whose SCF stopped at NELM short of EDIFF anyway, with a
        warning, recorded in ``metadata["scf_convergence"]``. By default it
        is refused: VASP exits normally then, and the shieldings, EFGs or
        hyperfine couplings it prints are those of an unfinished density
        (``_convergence.py``). A ``post_scf`` hyperfine run (NELM = 1) is
        one step by design and is not refused.

    Returns
    -------
    NMRResult
    """
    if shielding_source not in ("auto", "outcar", "magres"):
        # Checked before anything is read: an argument this function
        # cannot honour should not depend on which files happen to exist.
        raise ValueError(
            'shielding_source must be "auto", "outcar" or "magres", got '
            f"{shielding_source!r}"
        )

    root = Path(root)
    outcar_path = root / outcar_name
    if not outcar_path.exists():
        raise FileNotFoundError(outcar_path)
    with scf_gate(allow_unconverged) as gate:
        require_scf_converged([outcar_path], "NMR runs")

    manifest_path = root / "nmr_manifest.yaml"
    manifest = read_manifest(manifest_path, _MANIFEST_SCHEMA_VERSION, required=False)

    if structure is None:
        poscar_path = root / "POSCAR"
        if poscar_path.exists():
            structure = Structure.from_file(poscar_path)

    if structure is not None and manifest is not None:
        expected_hash = manifest["provenance"].get("poscar_sha256")
        if expected_hash is not None:
            actual_hash = poscar_sha256(structure)
            if actual_hash != expected_hash:
                warnings.warn(
                    f"POSCAR hash of the supplied structure "
                    f"({actual_hash[:12]}...) does not match the one "
                    f"recorded in {manifest_path} ({expected_hash[:12]}"
                    "...) -- make sure this is the same structure "
                    "generate_nmr_calculation was given (this is a "
                    "best-effort text-hash check, not a guarantee -- see "
                    "_files.poscar_sha256).",
                    stacklevel=2,
                )

    # Read the raw text once and use it both for calc_type inference and
    # (for shielding) the hand-rolled parser -- deliberately *not*
    # constructing pymatgen's Outcar() before calc_type is known: its
    # __init__ auto-calls read_chemical_shielding() the instant it sees
    # LCHIMAG=T, which crashes (IndexError) against a real OUTCAR (see
    # module docstring) before calc_type could even be determined.
    outcar_text = outcar_path.read_text()

    calc_type = manifest["provenance"]["calc_type"] if manifest else None
    if calc_type is None:
        if _CSA_HEADER_RE.search(outcar_text):
            calc_type = "shielding"
        elif "Fermi contact (isotropic) hyperfine coupling parameter" in outcar_text:
            calc_type = "hyperfine"
        elif "NMR quadrupolar parameters" in outcar_text or "Electric field gradients" in outcar_text:
            calc_type = "efg"
        elif (root / MAGRES_FILENAME).exists():
            # No readable OUTCAR block, but VASP 6.6.0 wrote its Magres
            # file: that is a shielding (or EFG) run whose OUTCAR block
            # this parser cannot use, not an unrecognised directory. Let
            # _read_shielding decide what it can do with it -- it reads
            # the Magres file and says so, rather than this raising as if
            # nothing NMR-related had been found.
            calc_type = "shielding"
        else:
            raise ValueError(
                f"{outcar_path} has neither LCHIMAG nor LEFG output (no "
                "'CSA tensor' block and no EFG table found)"
            )

    # The validity check goes here: after calc_type is known (it decides
    # *which* observable is being claimed) and strictly before any site
    # is parsed, so that no code path can return a sigma_iso for a system
    # whose unpaired electrons make it the wrong quantity. Failing here
    # also means the expensive parse never runs on a calculation whose
    # result would have to be thrown away.
    observable = {
        "shielding": NMRObservable.SHIELDING,
        "efg": NMRObservable.EFG,
        "hyperfine": NMRObservable.HYPERFINE,
    }.get(calc_type)
    if observable is None:
        raise ValueError(
            f"Unknown calc_type {calc_type!r} (expected 'shielding', 'efg' "
            f"or 'hyperfine') in {manifest_path}"
        )
    classification = classify_calculation(
        outcar_path,
        structure,
        local_moment_threshold_mu_b=local_moment_threshold_mu_b,
        vasprun_path=(root / vasprun_name) if vasprun_name else None,
    )
    validity = check_observable(
        observable,
        classification,
        backend=backend,
        force=force,
        caller=f"parse_nmr_calculation({root})",
    )

    species = [site.specie.symbol for site in structure] if structure is not None else None

    if calc_type == "shielding":
        # Hand-rolled parser for the OUTCAR block (see module docstring)
        # -- pymatgen is not used at all on this path; the Magres path
        # goes through ASE's own reader (see _magres.py).
        sites, source, magres_provenance = _read_shielding(
            root,
            outcar_text,
            outcar_path,
            species,
            classification.vasp_version,
            shielding_source,
        )
        # "including" whichever source was used: the OUTCAR's primary
        # column and the Magres file's ms tensor are the same convention
        # (see _sites_from_magres), so nmr_shifts's cross-reference check
        # stays meaningful either way.
        g0_convention = "including"
        g0_tensor = _parse_g0_contribution_tensor(outcar_text)
        core_shielding = _parse_core_shielding_table(outcar_text)
        extra_md = {"shielding_source": source, **magres_provenance}
        if core_shielding:
            extra_md["core_shielding_ppm"] = core_shielding
    elif calc_type == "hyperfine":
        sites, hyperfine_provenance = _parse_hyperfine_sites(outcar_path, outcar_text, species)
        # No G=0 question here: the hyperfine coupling is a local
        # quantity at the nucleus, not a response to a macroscopic field,
        # so there is no shape-dependent term to include or exclude and
        # g0_convention stays None (the same as for EFG).
        g0_convention = None
        g0_tensor = None
        extra_md = hyperfine_provenance
    elif calc_type == "efg":
        # EFG still goes through pymatgen's Outcar.read_nmr_efg_tensor --
        # kept as-is, and checked against a real LEFG OUTCAR (module
        # docstring, "EFG (LEFG) -- pymatgen backend kept, now verified
        # against real output") -- but not through a bare
        # ``Outcar(outcar_path)``: pymatgen's eager, unrelated __init__
        # parse (e.g. its own "total plane-waves NPLWV=" requirement) can
        # crash before this function ever gets to read_nmr_efg_tensor at
        # all, on a real (truncated) or synthetic OUTCAR alike. Uses
        # ``_outcar.load_outcar_for_reading`` instead (see that module's
        # docstring) -- the actual EFG-table parsing below is untouched.
        from ._outcar import load_outcar_for_reading

        outcar = load_outcar_for_reading(outcar_path)

        # Outcar.__init__ used to call both of these for us, but only when
        # it also found a "NMR quadrupolar parameters" table (i.e. only
        # when QUAD_EFG was set at calculation time) -- see pymatgen's own
        # source. Since __init__ is skipped entirely here (see
        # _outcar.load_outcar_for_reading's docstring), both are called
        # explicitly instead:
        # - read_nmr_efg_tensor: the raw EFG tensor (V_zz/eta, see nmr.py's
        #   module docstring) -- VASP prints this unconditionally for any
        #   LEFG=.TRUE. run, so this one never depended on QUAD_EFG anyway.
        # - read_nmr_efg: VASP's own directly-computed Cq/eta/Q table --
        #   only present with QUAD_EFG set. Recent pymatgen returns an
        #   empty table without it; 2025.10.7 raises IndexError, so it goes
        #   through _outcar.read_optional_table.
        from ._outcar import read_optional_table

        outcar.read_nmr_efg_tensor()
        read_optional_table(outcar, "read_nmr_efg", "efg", [])
        sites = _parse_efg_sites(outcar, species, quad_efg_moments)
        g0_convention = None
        g0_tensor = None
        extra_md = {}
    else:  # pragma: no cover -- unreachable: the observable map above
        # already refuses any calc_type this function cannot parse.
        raise ValueError(f"Unknown calc_type {calc_type!r} in {manifest_path}")

    md = {
        "technique": "NMR",
        "nmr_manifest_path": str(manifest_path) if manifest is not None else None,
        # Provenance of the *parse*, not of the validity check: which
        # binary wrote this output decides which output layout was read
        # (see _warn_if_unpinned_vasp_version and LNMRLEG), so it belongs
        # at the top level rather than only inside nmr_validity's
        # evidence.
        "vasp_version": classification.vasp_version,
        # Read back from the manifest rather than re-derived: only the
        # person who set the calculation up knows which magnetic order it
        # was meant to be, and paramagnetic.contact_shift refuses to
        # rescale an A_iso whose order is not "FM" (see
        # generate_nmr_calculation's docstring). Additive manifest field,
        # so an older manifest simply reports None -- the same
        # backwards-compatible choice xas.py made for its `backend`.
        "magnetic_order": (
            manifest["provenance"].get("magnetic_order") if manifest is not None else None
        ),
        "nmr_validity": {
            "validity": validity,
            "observable": observable.value,
            "backend": backend,
            **classification.as_metadata(),
        },
        **extra_md,
        **gate.provenance(),
        **(metadata or {}),
    }
    return NMRResult(
        calc_type=calc_type,
        sites=sites,
        structure=structure,
        metadata=md,
        g0_convention=g0_convention,
        g0_tensor_ppm=g0_tensor,
        validity=validity,
    )


# ---------------------------------------------------------------------------
# Referencing and defect analysis
# ---------------------------------------------------------------------------

# Two cells' G=0 constants further apart than this are warned of when one
# is referenced to the other. An OUTCAR prints shieldings to 1e-4 ppm, so
# a cell's own sites agree on its constant to that.
_G0_OFFSET_WARN_PPM = 1e-3


def g0_constant(result: NMRResult) -> float:
    """``sigma_iso`` including G=0 less excluding it, averaged over the
    sites: the one constant a cell's G=0 term adds to every shielding
    (module docstring, "G=0 handling"). NaN where the result carries no
    G=0 split: an EFG result, one read from a Magres file, one built by
    hand."""
    gaps = [
        site.sigma_iso_ppm - site.sigma_iso_ppm_excl_g0
        for site in result.sites
        if site.sigma_iso_ppm is not None and site.sigma_iso_ppm_excl_g0 is not None
    ]
    return float(np.mean(gaps)) if gaps else float("nan")


def nmr_shifts(
    result: NMRResult,
    reference: "NMRResult | float",
    reference_radius: float | None = None,
    defect_frac_coords: Sequence[float] | None = None,
) -> np.ndarray:
    """Per-site chemical shifts delta = sigma_ref - sigma_iso (ppm), (natoms,)
    array in the same order as ``result.sites``, NaN where ``sigma_iso_ppm``
    is unavailable (e.g. an EFG-only result).

    Two referencing modes
    ----------------------
    (a) **Internal (preferred for defect work)** -- ``reference`` is an
        ``NMRResult`` and ``sigma_ref`` is the *mean* ``sigma_iso`` over a
        set of reference sites:

        - every site of ``reference`` (a separate pristine-bulk
          calculation at *identical* INCAR/k-mesh/functional settings --
          the standard approach), or
        - if ``reference_radius``/``defect_frac_coords`` are given,
          ``result``'s *own* sites beyond that radius from the defect
          (``geometry.sites_within``, inverted) -- a self-referencing shift
          that needs no separate bulk calculation, at the cost of assuming
          the supercell is large enough that far-from-defect sites have
          converged back to the bulk value (a assumption worth checking,
          e.g. by also doing (a) with a real bulk calculation once and
          comparing).

        Why internal is preferable for defects: an experimental reference
        compound (TMS, LiCl(aq), etc.) is measured under completely
        different conditions (different functional implicitly via
        experiment, different temperature, no supercell/finite-size
        effects, no PBE self-interaction error) -- subtracting the *same
        package's* bulk/far-site value instead cancels the systematic
        errors common to both calculations (functional, pseudopotential,
        supercell artefacts, ...), leaving (mostly) the *defect-induced*
        part of the shift, which is what's actually being studied. An
        absolute reference is still useful for comparing to experiment,
        just not for isolating what the defect itself is doing.
    (b) **Absolute** -- ``reference`` is a scalar ``sigma_ref`` (ppm), e.g.
        from a literature/experimental reference compound.

    G=0 convention guard
    ---------------------
    When ``reference`` is an ``NMRResult``, ``result.g0_convention`` and
    ``reference.g0_convention`` must agree (both ``None`` -- not checked --
    or both equal). The G=0 term is a sample-shape-dependent additive
    constant (see module docstring, "G=0 handling") that cancels in this
    subtraction only when the *same* convention was used on both sides;
    mixing them would silently reintroduce it as a spurious offset. To
    reference against the EXCLUDING-G=0 convention instead of the default
    (INCLUDING), build a variant ``NMRResult`` with ``sigma_iso_ppm``/
    ``span_ppm``/``skew`` copied from each site's ``*_excl_g0`` fields and
    ``g0_convention="excluding"``.

    G=0 offset between two cells
    -----------------------------
    The same convention on both sides is not the same constant. Each
    cell's G=0 term is its own (``g0_constant``), and against a separate
    calculation the difference of the two is in every shift returned:
    369.2 ppm for the CdTe pair in ``tests/data``. Where both results
    carry the G=0 split and their constants differ by more than the
    OUTCAR's rounding, this **warns** with the two constants and the
    offset. The shifts returned are unchanged.

    **Referenced per species.** A chemical shift only means anything
    between atoms of the *same* nucleus -- Cd and Te isotropic shieldings
    sit at completely different absolute ppm scales for reasons that have
    nothing to do with any defect, so a Cd site must never be referenced
    against a mean that also includes Te sites (or vice versa). Every
    reference mean below is therefore computed **within each species
    separately** (``NMRSiteResult.species``), and a site is only ever
    compared to reference sites of its own species.
    """
    if isinstance(reference, NMRResult):
        if (
            result.g0_convention is not None
            and reference.g0_convention is not None
            and result.g0_convention != reference.g0_convention
        ):
            raise ValueError(
                "Cannot reference NMRResults that used different G=0 "
                f"conventions (result: {result.g0_convention!r}, "
                f"reference: {reference.g0_convention!r}) -- the G=0 term "
                "is a sample-shape-dependent additive constant that only "
                "cancels in defect-vs-bulk referencing when both sides use "
                "the same convention. See nmr_shifts'/the module's "
                "docstring, 'G=0 handling'."
            )
        if reference is result:
            if reference_radius is None:
                raise ValueError(
                    "self-referencing (reference is result) requires "
                    "reference_radius"
                )
            if defect_frac_coords is None or result.structure is None:
                raise ValueError(
                    "defect_frac_coords and result.structure are required "
                    "when reference_radius is given (self-referencing mode)"
                )
            near = set(sites_within(result.structure, defect_frac_coords, reference_radius))
            ref_candidates = [
                (s.species, s.sigma_iso_ppm)
                for s in result.sites
                if s.index not in near and s.sigma_iso_ppm is not None
            ]
        else:
            ref_candidates = [
                (s.species, s.sigma_iso_ppm) for s in reference.sites if s.sigma_iso_ppm is not None
            ]
            g0_reference, g0_result = g0_constant(reference), g0_constant(result)
            # False where either side has no G=0 split (nan).
            if abs(g0_reference - g0_result) > _G0_OFFSET_WARN_PPM:
                warnings.warn(
                    "These shifts are referenced to another calculation, and "
                    "each cell's shieldings hold that cell's own G=0 constant: "
                    f"{g0_reference:.1f} ppm in the reference, {g0_result:.1f} ppm "
                    f"here. The difference, {g0_reference - g0_result:+.1f} ppm, is "
                    "in every shift returned, the same on every site. To keep "
                    "it out, reference the cell to its own sites far from the "
                    "defect (reference=result, with reference_radius and "
                    "defect_frac_coords), or take the shifts from both cells' "
                    "EXCLUDING-G=0 shieldings (each site's sigma_iso_ppm_excl_g0; "
                    "see nmr_shifts' docstring).",
                    UserWarning,
                    stacklevel=2,
                )
        if not ref_candidates:
            raise ValueError("No reference sites with sigma_iso_ppm available")

        sigma_ref_by_species: dict[str | None, float] = {}
        for sp in {sp for sp, _ in ref_candidates}:
            sigma_ref_by_species[sp] = float(np.mean([v for s, v in ref_candidates if s == sp]))

        missing = {
            s.species
            for s in result.sites
            if s.sigma_iso_ppm is not None and s.species not in sigma_ref_by_species
        }
        if missing:
            raise ValueError(
                f"No reference sites for species {sorted((str(m) for m in missing))}"
            )
        return np.array(
            [
                sigma_ref_by_species[s.species] - s.sigma_iso_ppm
                if s.sigma_iso_ppm is not None
                else np.nan
                for s in result.sites
            ]
        )

    sigma_ref = float(reference)
    return np.array(
        [sigma_ref - s.sigma_iso_ppm if s.sigma_iso_ppm is not None else np.nan for s in result.sites]
    )


def shifts_vs_distance(
    result: NMRResult,
    structure: Structure,
    defect_frac_coords: Sequence[float],
    reference: "NMRResult | float | None" = None,
    reference_radius: float = 6.0,
) -> list[dict]:
    """Per-site (distance-to-defect, shift) table -- the actual defect-NMR
    deliverable of this module: for a low-symmetry defect supercell, a
    scatter of shift vs. distance-to-defect (one panel per species, see
    ``plotting.plot_shifts_vs_distance``) shows which shells are perturbed
    and by how much far more directly than a simulated first-order
    lineshape does (``nmr_stick_spectrum``), which just broadens every
    site's shift into a stick with no spatial information at all.

    Parameters
    ----------
    result, structure, defect_frac_coords
        ``result`` must have been parsed against ``structure`` (or a
        structure with the same site ordering) so that
        ``result.sites[i].index`` lines up with ``structure[i]``.
        ``defect_frac_coords`` is the defect's fractional position.
    reference, reference_radius
        Forwarded to ``nmr_shifts``. Default: internal/self-referencing
        (``reference=None`` -> ``result`` itself) with a 6 Angstrom cutoff
        -- a reasonable starting point for a "far from the defect" shell in
        a several-hundred-atom supercell, but *not* a substitute for
        checking convergence with supercell size (see ``nmr_shifts``'s
        docstring). Each species is referenced against its own mean.
        Passing an explicit external ``reference`` (e.g. a separate bulk
        ``NMRResult``) uses that calculation's per-species means instead
        and makes ``reference_radius`` a no-op for this call -- see
        ``nmr_shifts``'s docstring.

    Returns
    -------
    List of dicts, one per site with a finite shift, sorted by distance:
    ``{"site_index", "species", "distance_ang", "shift_ppm"}``. Distance is
    the minimum-image (periodic) distance from ``defect_frac_coords`` to
    that site (``Lattice.get_distance_and_image``), so a defect near a
    cell edge is handled correctly.
    """
    if reference is None:
        reference = result
    deltas = nmr_shifts(result, reference, reference_radius, defect_frac_coords)

    indices = [s.index for s in result.sites]
    species = [s.species for s in result.sites]
    return distance_table(
        structure, defect_frac_coords, indices, species, deltas, value_key="shift_ppm"
    )


def nmr_stick_spectrum(
    result: NMRResult,
    reference: "NMRResult | float",
    site_indices: Sequence[int] | None = None,
    reference_radius: float | None = None,
    defect_frac_coords: Sequence[float] | None = None,
    metadata: dict | None = None,
) -> Spectrum:
    """Simulated first-order stick spectrum: one unit-intensity stick per
    selected site, at its referenced shift (``nmr_shifts``). Real
    intensities would need multiplicities/relaxation weighting this
    package doesn't model -- see ``shifts_vs_distance`` for the more
    informative defect-physics view.
    """
    deltas = nmr_shifts(result, reference, reference_radius, defect_frac_coords)
    indices = list(site_indices) if site_indices is not None else list(range(len(result.sites)))
    positions = deltas[indices]
    finite = np.isfinite(positions)
    positions = positions[finite]
    if positions.size == 0:
        raise ValueError("No finite shifts among the selected sites")

    sigma_ref = (
        float(reference) if not isinstance(reference, NMRResult) else None
    )
    # The spectrum inherits the *worst* validity of everything that went
    # into it, not the caller's own: a shift is referenced against a
    # second calculation, and a forced reference taints the difference
    # just as thoroughly as a forced defect result would (see
    # nmr_validity.worst_validity). Written into the Spectrum's metadata
    # so it survives into the spectrum file, where a later reader would
    # otherwise have no way to tell a paramagnetic-forced curve from an
    # orbital-shielding one.
    validity = result.validity
    if isinstance(reference, NMRResult):
        validity = worst_validity(validity, reference.validity)
    md = {
        "technique": "NMR",
        "calc_type": result.calc_type,
        "sigma_ref_ppm": sigma_ref,
        "validity": validity,
        "system_class": (result.metadata or {}).get("nmr_validity", {}).get("system_class"),
        **(metadata or {}),
    }
    return Spectrum(
        positions=positions,
        intensities=np.ones_like(positions),
        kind="nmr",
        units="ppm",
        is_stick=True,  # one unit-intensity stick per site, not a curve
        metadata=md,
    )


# ---------------------------------------------------------------------------
# Paramagnetic: hyperfine couplings -> contact shifts -> a spectrum
#
# paramagnetic.py owns the physics (the <S_z> normalisation, the Curie
# laws); this is the pipeline half -- an NMRResult in, per-site ppm and a
# Spectrum out, on the same contract as nmr_shifts/nmr_stick_spectrum so
# that a paramagnetic spectrum file is readable by everything that already
# reads a diamagnetic one.
#
# Nothing here invents a default that paramagnetic.contact_shift refuses
# to invent. The one thing it *does* resolve for the caller is <S_z>,
# because that is not a modelling choice: it is what the calculation
# converged to, it is in the OUTCAR, and asking a user to retype it is
# asking them to get it wrong.
# ---------------------------------------------------------------------------


def _resolve_s_z_cell(result: NMRResult, s_z_cell: float | None) -> float:
    """``<S_z>`` of the cell: given, or half the converged total
    magnetisation that ``nmr_validity`` already read off the OUTCAR."""
    if s_z_cell is not None:
        return float(s_z_cell)
    evidence = ((result.metadata or {}).get("nmr_validity") or {}).get("evidence") or {}
    total = evidence.get("total_magnetisation_mu_b")
    if total is None:
        components = evidence.get("total_magnetisation_components_mu_b")
        if components:
            raise ValueError(
                "this calculation converged to a non-collinear magnetisation "
                f"{tuple(components)} muB, which offers no single <S_z> to "
                "undo VASP's normalisation with: the contact-shift "
                "conversion assumes a collinear quantisation axis and there "
                "is none here. Pass s_z_cell= explicitly only if you have "
                "established what it should be for this system."
            )
        raise ValueError(
            "s_z_cell was not given and this result carries no converged "
            "total magnetisation to derive it from. VASP leaves that field "
            "empty for ISPIN=1 -- a non-spin-polarised calculation has no "
            "<S_z> to undo VASP's normalisation with, and no contact shift "
            "either. If this really is a spin-polarised result parsed by an "
            "older version of this package, pass s_z_cell= explicitly (half "
            "the cell's total magnetisation in Bohr magnetons)."
        )
    return float(total) / 2.0


# A site counts as a magnetic centre, for the mixed-centre warning only,
# above this local moment. nmr_validity's 0.1 muB also catches the moment
# a ligand picks up from its neighbours (O in an Fe oxide carries 0.1-0.3
# muB); a d1 dopant carries ~0.9.
MAGNETIC_CENTRE_THRESHOLD_MU_B = 0.5


def _magnetic_centres(result: NMRResult) -> list[dict]:
    """The calculation's magnetic centres, grouped by species and sign of
    the local moment: ``[{species, sign, n_sites, min/max |moment|}]``.
    Empty when the OUTCAR's local moments were not read."""
    sites = ((result.metadata or {}).get("nmr_validity") or {}).get("magnetic_sites") or []
    groups: dict[tuple[str, int], list[float]] = {}
    for site in sites:
        moment = float(site.get("moment_mu_b") or 0.0)
        if abs(moment) < MAGNETIC_CENTRE_THRESHOLD_MU_B:
            continue
        key = (str(site.get("species")), 1 if moment > 0 else -1)
        groups.setdefault(key, []).append(abs(moment))
    return [
        {"species": species, "sign": "+" if sign > 0 else "-", "n_sites": len(moments),
         "min_moment_mu_b": round(min(moments), 3), "max_moment_mu_b": round(max(moments), 3)}
        for (species, sign), moments in sorted(groups.items(), key=lambda item: -len(item[1]))
    ]


def _mixed_centres(centres: list[dict]) -> str:
    """A description of how the centres differ, or ``""`` if they do not:
    more than one species or sign, or moments more than 0.5 muB apart."""
    if not centres:
        return ""
    spread = max(c["max_moment_mu_b"] for c in centres) - min(c["min_moment_mu_b"] for c in centres)
    if len(centres) == 1 and spread <= 0.5:
        return ""
    return "; ".join(
        f"{c['species']}: {c['n_sites']} site{'s' if c['n_sites'] != 1 else ''} at "
        f"{c['sign']}{c['min_moment_mu_b']:g}"
        + (f" to {c['sign']}{c['max_moment_mu_b']:g}" if c["max_moment_mu_b"] != c["min_moment_mu_b"] else "")
        + " muB"
        for c in centres
    )


def _paramagnetic_site_shifts(
    result: NMRResult,
    *,
    spin: float,
    g_electron: float,
    temperature_k: float,
    n_magnetic_centres: int,
    include_core_polarisation: bool,
    orbital_shift_ppm: float,
    orbital_shift_source: str,
    law: str = "curie",
    s_z_cell: float | None = None,
    theta_k: float | None = None,
    chi_molar_m3_per_mol: float | None = None,
    mu_eff_bohr: float | None = None,
) -> tuple[np.ndarray, list[dict | None], dict]:
    """``(shifts_ppm, per-site records, the inputs used)``."""
    from .paramagnetic import contact_shift, total_shift

    if result.calc_type != "hyperfine":
        raise ValueError(
            f"paramagnetic shifts need a calc_type='hyperfine' result, got "
            f"{result.calc_type!r}. The contact term is what a paramagnetic "
            "shift is made of, and LCHIMAG does not compute it (it is not a "
            "small part of the answer there -- it is the whole of it; see "
            "docs/nmr_validity.md). Run generate_nmr_calculation with "
            "calc_type='hyperfine'."
        )
    magnetic_order = (result.metadata or {}).get("magnetic_order")
    if magnetic_order is None:
        raise ValueError(
            "this result records no magnetic_order, so there is nothing to "
            "check the <S_z> rescaling against. Only a ferromagnetically "
            "ordered cell can be rescaled into the paramagnetic regime "
            "(paramagnetic.contact_shift), and a manifest written before "
            "that field existed cannot say whether this one was. Re-run "
            "generate_nmr_calculation with magnetic_order=, or build the "
            "conversion by hand."
        )
    resolved_s_z = _resolve_s_z_cell(result, s_z_cell)
    centres = _magnetic_centres(result)
    mixed = _mixed_centres(centres)
    if mixed and spin > 0 and abs(resolved_s_z / spin - n_magnetic_centres) > 1e-6:
        # The same check paramagnetic.contact_shift makes, refused here with
        # the reason: one S cannot describe these centres.
        raise ValueError(
            f"<S_z>/S = {resolved_s_z / spin:.6g} but n_magnetic_centres = {n_magnetic_centres}, and the "
            f"magnetic centres are not all alike: {mixed} (local moments above "
            f"{MAGNETIC_CENTRE_THRESHOLD_MU_B} muB). One S = {spin:g} for every centre, all aligned, cannot "
            "describe this cell. Give each group of centres its own S and a spin-flip calculation of the "
            "same cell with that group reversed (one per group but one): spec nmr parse --group-spin "
            "GROUP=S --flip GROUP=DIR [--group-sites GROUP=SITES], or group_spins and flip_dirs in the "
            "spec sample defects file (paramagnetic_flip.py, docs/paramagnetic.md)."
        )

    shifts = np.full(len(result.sites), np.nan)
    records: list[dict | None] = [None] * len(result.sites)
    for position, site in enumerate(result.sites):
        gamma = site.gyromagnetic_ratio_mhz_per_t
        # No coupling parsed for this site, or a nucleus with no magnetic
        # moment to shift: NaN, the same "unavailable" nmr_shifts uses for
        # a site with no sigma_iso. Not an error -- a cell routinely
        # contains species that are not being observed.
        if site.a_tot_mhz is None or gamma is None or gamma == 0:
            continue
        contact = contact_shift(
            a_tot_mhz=site.a_tot_mhz,
            include_core_polarisation=include_core_polarisation,
            a_1c_mhz=site.a_1c_mhz,
            gyromagnetic_ratio_mhz_per_t=gamma,
            spin=spin,
            g_electron=g_electron,
            temperature_k=temperature_k,
            s_z_cell=resolved_s_z,
            n_magnetic_centres=n_magnetic_centres,
            magnetic_order=magnetic_order,
            law=law,
            theta_k=theta_k,
            chi_molar_m3_per_mol=chi_molar_m3_per_mol,
            mu_eff_bohr=mu_eff_bohr,
        )
        total = total_shift(
            contact,
            orbital_shift_ppm=orbital_shift_ppm,
            orbital_shift_source=orbital_shift_source,
        )
        shifts[position] = total["shift_ppm"]
        records[position] = {
            "index": site.index, "species": site.species,
            "a_vasp_mhz": contact.a_vasp_mhz, "a_ion_mhz": contact.a_ion_mhz,
            "hyperfine_field_t": contact.hyperfine_field_t,
            "contact_ppm": total["contact_ppm"], "orbital_ppm": total["orbital_ppm"],
            "shift_ppm": total["shift_ppm"],
        }

    if mixed:
        warnings.warn(
            f"The magnetic centres are not all alike: {mixed} (local moments "
            f"above {MAGNETIC_CENTRE_THRESHOLD_MU_B} muB in the OUTCAR). The "
            f"contact-shift conversion treats every centre as spin S = {spin:g}, "
            "aligned with the rest. A centre with another spin S' then "
            "contributes with its weight off by (S'+1)/(S+1), and one "
            "antiparallel to the rest in the calculation contributes with the "
            "wrong sign as well, since in the paramagnetic regime every "
            "centre's spin follows the field. Shifts at nuclei coupled mainly "
            "to the majority centres are the least affected. Spin-flip pairs "
            "give each group of centres its own S (--group-spin GROUP=S --flip "
            "GROUP=DIR; docs/paramagnetic.md).",
            stacklevel=3,
        )

    inputs = {
        "law": law, "spin": spin, "g_electron": g_electron,
        # The model this conversion is: one S for every centre, all
        # aligned. Recorded with the result, since nothing else says it.
        "single_spin_model": (
            f"every magnetic centre treated as S = {spin:g}, aligned; a centre with "
            "another spin S' is weighted off by (S'+1)/(S+1), and one antiparallel "
            "in the calculation enters with the wrong sign"
        ),
        "magnetic_centres": centres,
        "mixed_magnetic_centres": mixed or None,
        "temperature_k": temperature_k, "s_z_cell": resolved_s_z,
        "s_z_cell_source": "given" if s_z_cell is not None else "converged total magnetisation / 2",
        "n_magnetic_centres": n_magnetic_centres,
        "magnetic_order": magnetic_order,
        "include_core_polarisation": include_core_polarisation,
        "theta_k": theta_k, "chi_molar_m3_per_mol": chi_molar_m3_per_mol,
        "mu_eff_bohr": mu_eff_bohr,
        "orbital_shift_ppm": orbital_shift_ppm,
        "orbital_shift_source": orbital_shift_source,
        "complete": orbital_shift_source != "omitted",
    }
    return shifts, records, inputs


def _paramagnetic_shifts_by_model(result: NMRResult, flips=None, group_spins=None, group_sites=None,
                                  flip_labels=None, **kwargs):
    """The single-S conversion, or, given ``group_spins`` (and ``flips``),
    the per-group one from spin-flip pairs (``paramagnetic_flip``)."""
    if group_spins is None and not flips and not group_sites:
        return _paramagnetic_site_shifts(result, **kwargs)
    from .paramagnetic_flip import group_site_shifts

    if group_spins is None:
        raise ValueError("flip calculations and group sites need group_spins, the S of each group of centres")
    single = sorted(k for k in ("spin", "n_magnetic_centres", "s_z_cell", "chi_molar_m3_per_mol", "mu_eff_bohr")
                    if kwargs.get(k) is not None)
    if single:
        raise ValueError(
            f"{single} belong to the single-S conversion; with group_spins each group has its own S, the "
            "centres are counted from the OUTCAR and <S_z> is each calculation's own")
    kwargs = {k: v for k, v in kwargs.items() if k not in ("spin", "n_magnetic_centres", "s_z_cell",
                                                          "chi_molar_m3_per_mol", "mu_eff_bohr")}
    return group_site_shifts(result, flips, group_spins=group_spins, group_sites=group_sites,
                             labels=flip_labels, **kwargs)


def paramagnetic_shifts(result: NMRResult, **kwargs) -> np.ndarray:
    """Per-site **total** paramagnetic shift (ppm), ``(natoms,)`` in
    ``result.sites`` order, NaN where the site has no hyperfine coupling
    or no magnetic moment to shift.

    The paramagnetic counterpart of ``nmr_shifts`` -- and unlike it,
    **not referenced against anything**. A contact shift is already an
    absolute displacement from the diamagnetic position; there is no
    sigma_ref to subtract, which is why this takes no ``reference``.

    Keyword-only, and almost nothing has a default, because
    ``paramagnetic.contact_shift`` has none either and a plausible
    default here would produce a number that looks like a result:

    ``spin``, ``g_electron``, ``temperature_k``, ``n_magnetic_centres``,
    ``include_core_polarisation``, ``orbital_shift_ppm`` and
    ``orbital_shift_source`` are **required**; ``law`` (default
    ``"curie"``), ``theta_k``, ``chi_molar_m3_per_mol``, ``mu_eff_bohr``
    select and feed the Curie form; ``s_z_cell`` overrides the value
    taken from the calculation's own converged magnetisation.

    See ``paramagnetic.py``'s module docstring for what each of them
    means and why none of them can be guessed from the calculation.

    **Mixed centres**: ``group_spins={group: S}``, ``flips={group: parsed
    flip calculation}`` and optionally ``group_sites={group: species or
    site indices}`` replace ``spin``, ``n_magnetic_centres`` and
    ``s_z_cell`` with one S per group of centres, separated by spin-flip
    pairs (``paramagnetic_flip.py``).
    """
    return _paramagnetic_shifts_by_model(result, **kwargs)[0]


def paramagnetic_stick_spectrum(
    result: NMRResult,
    *,
    site_indices: Sequence[int] | None = None,
    metadata: dict | None = None,
    **kwargs,
) -> Spectrum:
    """First-order stick spectrum of the paramagnetic shifts, one
    unit-intensity stick per selected site.

    Same shape and the same caveat as ``nmr_stick_spectrum``: real
    intensities would need multiplicities and relaxation weighting this
    package does not model. Every input to the conversion is written into
    the Spectrum's metadata, including ``orbital_shift_source`` and
    ``complete`` -- so a curve that omits the orbital term can never
    later be read as a total shift that included one.
    """
    shifts, records, inputs = _paramagnetic_shifts_by_model(result, **kwargs)
    indices = list(site_indices) if site_indices is not None else list(range(len(result.sites)))
    positions = shifts[indices]
    finite = np.isfinite(positions)
    positions = positions[finite]
    if positions.size == 0:
        raise ValueError(
            "No finite paramagnetic shifts among the selected sites -- none "
            "of them has both a parsed hyperfine coupling and a non-zero "
            "gyromagnetic ratio. Check NGYROMAG covered the species you are "
            "observing (nmr.ngyromag_for)."
        )
    md = {
        "technique": "NMR",
        "calc_type": result.calc_type,
        "shift_kind": "paramagnetic_contact",
        "validity": result.validity,
        "system_class": (result.metadata or {}).get("nmr_validity", {}).get("system_class"),
        "paramagnetic": inputs,
        "paramagnetic_sites": [record for record in records if record is not None],
        **(metadata or {}),
    }
    return Spectrum(
        positions=positions,
        intensities=np.ones_like(positions),
        kind="nmr",
        units="ppm",
        is_stick=True,
        metadata=md,
    )
