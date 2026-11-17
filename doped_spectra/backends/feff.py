"""FEFF-specific input writing and ``xmu.dat`` parsing -- the mechanics
behind ``xas.py``'s ``backend="feff"``, kept out of ``xas.py`` itself the
same way ``_outcar.py``/``_manifest.py``/``_files.py`` keep their own
cross-cutting mechanics out of the technique modules.

Everything *technique*-level (which sites are inequivalent, distance
truncation, the manifest, multiplicity weighting, the returned
``Spectrum``) stays in ``xas.py`` and is shared by all backends -- only
"write this one absorber's input files" and "read this one directory's
spectrum back" differ per backend, and that is all this module does.

Why FEFF is not just "VASP with different tags"
-----------------------------------------------
**FEFF computes a finite real-space cluster, not a periodic supercell.**
``pymatgen.io.feff.inputs.Atoms``/``Potential`` take whatever ``Structure``
they are given and cut a sphere of ``cluster_radius`` around the chosen
absorber (``Structure.get_neighbors``), writing every neighbour inside it
as an explicit atom of a non-periodic cluster with the absorber at the
origin. Three consequences worth stating explicitly, because they are
exactly the things that make this backend worth having alongside the VASP
one:

1. **There is no core-hole periodic-image problem at all.** VASP's
   ``ICORELEVEL=2`` route puts one core hole in a periodic cell, so every
   image of that cell also has a core hole, and the supercell has to be
   grown until those images stop interacting (see ``xas.py``'s module
   docstring). A finite cluster has no images to interact with: the
   convergence parameter becomes ``cluster_radius`` (how much real
   scattering environment is included), which is both cheaper to sweep
   and conceptually separate from the size of the periodic cell the
   structure came from.
2. **The relaxed defect supercell is still the right input.** The cluster
   is cut from *that* geometry, so the distorted bond lengths around the
   defect (a Te-Te dimer, say) are what FEFF actually sees. Feeding a
   pristine primitive cell instead would silently throw away the whole
   defect signal. The one thing to watch is the opposite of VASP's
   problem: a ``cluster_radius`` larger than the supercell's own
   periodicity starts pulling in the *defect's* own periodic images, so
   the same "grow it until the spectrum stops changing" convergence check
   applies, just to a radius rather than a k-mesh.
3. **No POTCAR, no NBANDS, no k-mesh.** FEFF builds its own muffin-tin
   potentials from atomic numbers, and its energy grid comes from the
   ``XANES``/``EXAFS`` card, not from how many empty bands a plane-wave
   calculation converged. The "spectrum came out empty because NBANDS/
   CH_NEDOS were wrong for a deep edge" failure mode documented in
   ``docs/xas-diagnosis.md`` has no analogue here.

XANES vs EXAFS: different physics, different FEFF machinery
------------------------------------------------------------
``spectrum="XANES"`` and ``spectrum="EXAFS"`` are not two settings of one
calculation. They select different ``pymatgen.io.feff`` input sets, which
turn on **different FEFF modules** -- checked by diffing
``MPXANESSet.yaml`` against ``MPEXAFSSet.yaml`` directly:

===================  ===========================  =========================
Card                 XANES set                    EXAFS set
===================  ===========================  =========================
``XANES`` / ``EXAFS``  ``XANES 3.7 .04 .1``       ``EXAFS 20`` (k_max, A^-1)
Scattering           ``FMS 7.5 0``                *absent*
Path expansion       *absent*                     ``RPATH 10`` (A)
``LDOS``             *left out* (see below)       *absent*
===================  ===========================  =========================

pymatgen's XANES set also asks for ``LDOS -30. 15. .1``, the l-projected
density of states: one FMS pass per potential type, whose output nothing
here reads. This backend leaves it out (``DROPPED_CARDS``). In a 208-atom
NFPP cell it was 33.5 of a Na K-edge site's 53 minutes, and ``xmu.dat``
came out identical without it. ``--feff-tag LDOS='-30. 15. .1'``
(``feff_tags={"LDOS": "-30. 15. .1"}``) puts it back, and the manifest
records what was left out as ``dropped_cards``.

``FMS`` (full multiple scattering) solves the scattering problem exactly
within its radius by inverting the full scattering matrix; ``RPATH``
instead sums a *path expansion* out to the given path length. This is a
physics choice before it is a performance one:

- Near the edge (XANES) the photoelectron has low kinetic energy, its
  mean free path is long and multiple scattering is strong, so the path
  series converges slowly or not at all -- FMS is the right tool and the
  matrix inversion (cost ~ (number of atoms in the FMS sphere)^3) is what
  you pay for it.
- Far above the edge (EXAFS) the photoelectron is fast, the mean free
  path is short, and single scattering plus a handful of low-order
  multiple-scattering paths dominates -- the path expansion converges
  quickly, is far cheaper than FMS over the same cluster, and (unlike
  FMS) yields the per-path decomposition that EXAFS *fitting* needs.

Practical consequence for this backend: an EXAFS run wants a **larger
cluster** than a XANES run (the path expansion reaches out to ``RPATH``,
and shells beyond the FMS radius still contribute) but costs less per
atom, so ``cluster_radius`` should generally be raised, not lowered, when
switching to EXAFS.

Tag values verified against FEFF's own source, not guessed
----------------------------------------------------------
``COREHOLE`` and ``SCF`` are the two physical choices this module exposes
that FEFF validates itself, so both were checked directly against
``src/RDINP/rdinp.f90`` in the FEFF10 distribution
(``github.com/times-software/feff10``) rather than inferred from
tutorials:

- ``COREHOLE`` accepts **``NONE``/``RPA``/``FSR``** and nothing else
  (``rdinp.f90``: ``call wlog('Invalid COREHOLE option - choose NONE,
  RPA, or FSR.')`` followed by ``stop``). ``FSR`` is the default
  (final-state rule, full unscreened core hole -- the closest analogue
  to VASP's XCH); ``RPA`` screens the core hole in the random-phase
  approximation (nearer in spirit to VASP's FCH, and reported to behave
  better where FSR overestimates the core-hole strength); ``NONE``
  removes the core hole entirely (an initial-state-like calculation).
  **``"NOHOLE"`` is accepted by this module as an alias for ``NONE``**
  and translated before it reaches ``feff.inp`` -- writing ``COREHOLE
  NOHOLE`` verbatim would make FEFF ``stop`` on startup, which is a
  miserable way to discover a typo after queueing a cluster job.
- ``SCF``'s first value is the self-consistency cluster radius
  (``rdinp.f90``: ``SCF rfms [lfms nscmt ca1 nmix ecv icoul]``), which is
  what ``scf_radius`` overrides; the remaining fields keep the Materials
  Project defaults (``0 30 .2 1`` -- 30 iterations, 0.2 mixing), except
  for a transition-metal absorber, which gets ``0 100 0.05 3`` (100
  iterations, 0.05 mixing): the defaults failed for Ti and Mo K edges in
  an Fe-rich phosphate with "bad counts" and "corval: reduce ca1".

Spin: not treated, and recorded as such
---------------------------------------
FEFF's spin-dependent mode is switched on by a ``SPIN`` card and takes a
spin amplitude for each potential from the ``spinph`` column of
``POTENTIALS``. Neither is written here: there is no ``SPIN`` card in
either input set, and pymatgen's ``POTENTIALS`` card has ``spinph = 0`` on
every row. So a cluster cut from a high-spin Fe phosphate is run as a
spin-averaged one, with nothing in ``xmu.dat`` to say so.

The manifest says so instead: ``spin_treatment: none`` on every FEFF
setup, with ``source_magnetism`` (``magnetic``, ``non_magnetic`` or
``unknown``) and why. The source's state is what the caller passes as
``source_magnetism`` (``from_doped.magnetic_state``, read off the source
INCAR), else non-zero ``magmom`` site properties on the structure, else
unknown; it is never guessed from the composition. A magnetic source is
warned about at setup. A ``SPIN`` card given through ``feff_tags`` is
written and recorded, with the fact that the amplitudes are still zero.

Absolute energies (and why alignment differs from the VASP backend)
-------------------------------------------------------------------
``xmu.dat``'s first column is an **absolute** photon energy in eV, on
FEFF's own internally-calibrated scale (its second column is the same
grid relative to the calculated Fermi level). Two FEFF runs of the same
edge -- a bulk cluster and a defect cluster, say -- therefore already
share an energy scale, which is exactly what VASP's ``ICORELEVEL=2``
output does *not* give (see ``xas.py``'s "Energy alignment" section:
those are referenced to each calculation's own core level and need an
explicit mean-electrostatic-potential alignment before any comparison).
``xas.parse_xas_calculation`` records this by stamping FEFF spectra
``metadata["aligned"] = True`` with ``alignment_method="feff_absolute"``,
so ``require_aligned`` (unchanged) stops warning about a comparison that
is genuinely already meaningful.

The honest caveat, which that stamp does *not* claim to fix: FEFF's
absolute edge position carries its own systematic error against
experiment (typically a few eV, from the muffin-tin/self-energy
approximations), so comparing a FEFF spectrum to a *measured* one may
still want a rigid shift. What the stamp asserts is only the thing that
matters for this package's actual deliverable -- FEFF-vs-FEFF, bulk vs
defect, same edge, same settings -- not agreement with a beamline.

Did the SCF converge? FEFF says so only in its log
-------------------------------------------------
FEFF's potentials module ends its SCF loop in one of three ways, each
with a line of its own in the log (FEFF10 ``src/POT/potsub.f90``):

- ``Convergence reached in N iterations.``
- ``:WARNING Convergence not reached; ran out of iterations.`` FEFF then
  carries on with the potentials of the last iteration and writes
  ``xmu.dat`` (and ``chi.dat``) as usual, exiting 0. Nothing in the
  spectrum shows it. One site of the 1,114 in the NFPP campaign
  (``Ti_Fe_C1_O2.04_+1/P/site-071``, 30 of 30 iterations) ended this way
  and was parsed and summed before this check existed.
- ``Bad counts found repeatedly - pot will exit now.`` FEFF gave up: no
  ``pot.bin``, so no spectrum, and still exit 0 (22 sites of that
  campaign).

So the parser reads each site's log (``feff_scf_check``): ``feff.log``,
the output ``examples/feff_bluebear_submit.sh`` captures, then
``log1.dat``, which FEFF's potentials module writes itself, for a folder
run some other way. The last of those lines in the log decides, since
FEFF can run its SCF more than once. Before any spectrum is read, a site
whose SCF ran out of iterations is **refused**, as a VASP run stopped at
NELM is (``_convergence.py``): ``allow_unconverged=True`` (CLI
``--allow-unconverged``) reads it anyway, with a warning, and lists it
under ``scf_convergence`` in the spectra's metadata. A site that gave up
on "bad counts" normally has no spectrum, and the reader's error quotes
FEFF's line rather than suggesting FEFF was never run; if it does have
one (left from an earlier run), that spectrum is not from this log's run
and is refused like an unconverged one.

A site with neither log, or with no SCF line in it (no ``SCF`` card at
all), cannot be checked. It is read as before, as a VASP directory with
no OSZICAR/OUTCAR/vasprun.xml is, since hand-made folders and test
fixtures look like that; each spectrum records ``feff_scf =
"not_checked"`` (``"converged"`` when the log says so), and the total
lists the sites by outcome when they differ.

One site's own SCF card
-----------------------
The card is convergence machinery, and the sites that need another are
few: 22 of the 1,114 NFPP sites stopped on "bad counts" with the card
above and all 22 converged with 20 iterations of linear mixing before
Broyden (``SCF 4.5 0 100 0.1 20``, ``LINEAR_MIXING_SCF``), which cost
about 9 minutes a site more. On sites that had converged already it moved
the XANES by at most 0.0002 in mu, and one EXAFS control (Na K) by 3.4%
in chi(k) below k = 2 A^-1, so it is not the default and not a
folder-wide setting: ``feff_site_scf={site_index: card}`` (CLI
``--feff-site-scf SITE=CARD``) sets it for the sites named, where the
card is a whole SCF card or ``"linear"`` for the folder's card with those
mixing fields. A site's card wins over ``feff_tags["SCF"]``, which is the
folder's.

Each manifest entry records the card its ``feff.inp`` carries as ``scf``
(``scf_why`` beside it when the site was given its own; a far site
records its representative's), and the provenance keeps the folder's.
The parse reads each ``feff.inp`` back: every spectrum records the card
that ran as ``scf_card``, the total lists the sites by card when they
differ, and a ``feff.inp`` whose card is not the one its manifest entry
records (an input edited after setup, as the NFPP rerun's were before
this field existed) is warned about, once for the folder.

Running FEFF
------------
This module only writes inputs and reads outputs; it never runs FEFF
(same contract as every VASP technique here). FEFF is a separate,
independently licensed binary -- see ``docs/backends.md`` for the licence
situation and ``examples/feff_bluebear_submit.sh`` for a worked
Apptainer/SLURM invocation of the form::

    apptainer exec --bind "$PWD:/work" feff10.sif \\
        bash -c 'cd /work && /opt/feff10/bin/feff'

run once per ``site-*`` directory (FEFF reads ``feff.inp`` from the
current directory and writes ``xmu.dat`` beside it).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ._base import XASCurve, XASOptions, XASParser, XASSetup

REQUIRE_PAIRED_REGION = True

__all__ = [
    "COREHOLE_CHOICES",
    "SPECTRUM_CHOICES",
    "SCF_LOGS",
    "FeffScfCheck",
    "normalise_corehole",
    "write_feff_input",
    "read_xmu_spectrum",
    "read_chi_spectrum",
    "chi_source",
    "feff_scf_check",
    "require_feff_scf_converged",
]

# What FEFF itself accepts, plus this module's own "NOHOLE" alias for
# NONE -- see the module docstring's verified-against-rdinp.f90 note.
COREHOLE_CHOICES = ("FSR", "RPA", "NONE", "NOHOLE")

# Which pymatgen input set (and therefore which FEFF card) drives the
# energy grid: XANES for near-edge structure (the defect-fingerprinting
# case this package cares about), EXAFS for the extended oscillations
# used to fit local bond lengths.
SPECTRUM_CHOICES = ("XANES", "EXAFS")


def prepare_xas(structure, edge: str, options: XASOptions,
                calculated_sites: set[int]) -> XASSetup:
    if options.potcar_path is not None:
        raise ValueError(
            "backend='feff' does not take a potcar_path: FEFF builds its "
            "own muffin-tin potentials from atomic numbers and never "
            "reads a POTCAR -- pass None explicitly"
        )
    options.reject_unused("feff", {
        "cluster_radius", "corehole", "exchange", "scf_radius", "feff_spectrum", "feff_tags", "feff_site_scf",
        "source_magnetism",
    })
    radius = 10.0 if options.cluster_radius is None else float(options.cluster_radius)
    corehole = normalise_corehole(options.corehole)
    structure, dropped_charge = _without_net_charge(structure)

    # Every calculated site is the same absorber species, so one card,
    # unless a site was given its own (module docstring, "One site's own
    # SCF card").
    scf_card, scf_why = scf_settings(
        structure, min(calculated_sites), options.scf_radius, options.feff_spectrum,
    )
    if options.feff_tags and "SCF" in options.feff_tags:
        scf_card, scf_why = str(options.feff_tags["SCF"]), "set with feff_tags (--feff-tag SCF=...)"
    own_cards = site_scf_cards(options.feff_site_scf, calculated_sites, scf_card)

    def write_site(idx: int, directory: Path) -> dict:
        tags = options.feff_tags
        if idx in own_cards:
            tags = {**(tags or {}), "SCF": own_cards[idx][0]}
        info = write_feff_input(
            structure, idx, directory, edge=edge, cluster_radius=radius,
            corehole=corehole, exchange=options.exchange, scf_radius=options.scf_radius,
            spectrum=options.feff_spectrum, user_tags=tags,
        )
        record = {"n_cluster_atoms": int(info["n_cluster_atoms"]), "scf": scf_card}
        if idx in own_cards:
            record["scf"], record["scf_why"] = own_cards[idx]
        return record

    provenance = {
        "cluster_radius": radius, "corehole": corehole,
        "scf_radius": float(options.scf_radius) if options.scf_radius is not None else None,
        "scf": scf_card, "scf_why": scf_why,
        "exchange": list(options.exchange) if options.exchange is not None else None,
        "feff_spectrum": str(options.feff_spectrum).strip().upper(),
        "feff_tags": dict(options.feff_tags) if options.feff_tags else None,
        "dropped_cards": dropped_cards(options.feff_spectrum, options.feff_tags),
    }
    if dropped_charge:
        provenance["net_charge_dropped"] = dropped_charge
    provenance.update(_spin_record(structure, options))
    if own_cards:  # as asked for; each entry's scf is what was written
        provenance["feff_site_scf"] = {int(key): str(card).strip() for key, card in options.feff_site_scf.items()}
    # A far site reads its representative's folder, and so that folder's card.
    return XASSetup(write_site=write_site, provenance=provenance, shared_site_fields=("scf",))


#: Below this (Bohr magnetons) a ``magmom`` site property is taken as zero:
#: an ISPIN = 2 run of a non-magnetic cell leaves moments of a few 0.001.
_MOMENT_FLOOR = 0.05


def spin_treatment(feff_tags: dict | None) -> str:
    """What the inputs written here do about spin: ``"none"``, or the
    user's own SPIN card and what it still lacks.

    FEFF's spin-dependent mode needs two things: a ``SPIN`` card, and a
    spin amplitude for each potential (the ``spinph`` column of
    ``POTENTIALS``). This package writes no ``SPIN`` card, and pymatgen's
    ``POTENTIALS`` card has ``spinph = 0`` on every row, so a ``SPIN``
    card passed through ``feff_tags`` turns the mode on over a density
    with no spin in it.
    """
    spin = next((value for key, value in (feff_tags or {}).items() if str(key).upper() == "SPIN"), None)
    if spin is None:
        return "none"
    return f"SPIN {spin} (feff_tags), with spinph = 0 on every potential of POTENTIALS"


def _source_magnetism(structure, options: XASOptions) -> tuple[str, str]:
    """``(state, reason)`` for the calculation the structure came from:
    what the caller said (``from_doped.magnetic_state``, off the source
    INCAR), else moments carried on the structure, else ``"unknown"``.
    Never guessed from the composition."""
    if options.source_magnetism is not None:
        state, reason = options.source_magnetism
        return str(state), str(reason)
    moments = structure.site_properties.get("magmom")
    if moments is None:
        return "unknown", "no source calculation was given, and the structure carries no magmom site property"
    sizes = [float(np.linalg.norm(np.atleast_1d(np.array(m, dtype=float)))) for m in moments if m is not None]
    largest = max(sizes, default=0.0)
    if largest > _MOMENT_FLOOR:
        return "magnetic", f"the structure's magmom site property reaches {largest:.2f} Bohr magnetons"
    return "non_magnetic", "the structure's magmom site property is zero on every site"


def _spin_record(structure, options: XASOptions) -> dict:
    """The manifest's record of spin, and a warning when it matters: a
    source known to be magnetic, run here without spin."""
    treatment = spin_treatment(options.feff_tags)
    state, reason = _source_magnetism(structure, options)
    if state == "magnetic":
        card = "no SPIN card" if treatment == "none" else "a SPIN card of your own"
        warnings.warn(
            f"The source calculation is magnetic ({reason}), and these FEFF inputs are written without spin: "
            f"{card}, and a spin amplitude of zero on every potential (the spinph column of POTENTIALS). FEFF "
            "then treats the two spin channels alike, so whatever in the spectrum depends on the exchange "
            "splitting of the valence states is that of a spin-averaged calculation. The manifest records this "
            f"as spin_treatment: {treatment}.",
            stacklevel=4,
        )
    return {"spin_treatment": treatment, "source_magnetism": state, "source_magnetism_why": reason}


def _without_net_charge(structure) -> tuple:
    """``(structure, 0.0)``, or a neutral copy and the charge it dropped.

    pymatgen's FEFF writer refuses a Structure with a net charge, and a
    doped entry for a charged defect carries one. A FEFF cluster has no
    counterpart for it: the cluster is cut from the supercell's geometry
    and built from neutral-atom potentials, while the supercell's charge
    lived in a periodic calculation with a compensating background.
    """
    with warnings.catch_warnings():
        # pymatgen remarks, on every read, that the charge differs from the
        # sum of oxidation states -- which is the situation, not news.
        warnings.simplefilter("ignore", UserWarning)
        charge = float(structure.charge)
    if not charge:
        return structure, 0.0
    neutral = structure.copy()
    neutral.remove_oxidation_states()
    neutral.unset_charge()
    warnings.warn(
        f"The structure has a net charge of {charge:+g} (a charged defect "
        "supercell), which a FEFF cluster does not represent: FEFF cuts a "
        "cluster of neutral-atom potentials from the supercell's geometry, and "
        "the periodic cell's charge, compensated by a uniform background there, "
        "has no counterpart in it. The FEFF inputs are written for the same "
        "geometry with the charge removed; the charge state enters only through "
        "that relaxed geometry.",
        stacklevel=4,
    )
    return neutral, charge


def xas_parser(root: Path, manifest: dict, outcar_name: str) -> XASParser:
    is_exafs = str(manifest["provenance"].get("feff_spectrum", "XANES")).upper() == "EXAFS"
    # A manifest from before the record existed was written the same way.
    spin = manifest["provenance"].get("spin_treatment") or spin_treatment(manifest["provenance"].get("feff_tags"))
    if is_exafs:
        metadata = {
            "aligned": True, "alignment_method": "not_applicable_k_space",
            "alignment_note": (
                "chi(k) is a function of photoelectron wavenumber measured from "
                "the absorption edge, so no cross-calculation energy alignment applies"
            ),
        }
    else:
        metadata = {
            "aligned": True, "alignment_method": "feff_absolute",
            "alignment_note": (
                "FEFF xmu.dat energies are already absolute (no shift applied); "
                "FEFF-vs-FEFF comparisons need no alignment, FEFF-vs-experiment "
                "may still want a rigid shift"
            ),
        }

    # Every site's log, before any spectrum is read (module docstring, "Did
    # the SCF converge?"). parse_xas_calculation calls this under its
    # scf_gate, which records the sites allow_unconverged lets through. A
    # site with no spectrum is left to its reader, whose error quotes the
    # log: there is nothing to allow.
    scf = {name: feff_scf_check(root / name) for name in dict.fromkeys(e["dir"] for e in manifest["entries"])}
    output = ("chi.dat", "xmu.dat") if is_exafs else ("xmu.dat",)
    require_feff_scf_converged(
        [check for name, check in scf.items() if any((root / name / f).exists() for f in output)],
        len(scf),
    )
    cards = _scf_cards_run(root, manifest)

    def read_site(entry: dict) -> XASCurve:
        directory = root / entry["dir"]
        outcome = {"feff_scf": scf[entry["dir"]].outcome}
        if cards[entry["dir"]] is not None:
            outcome["scf_card"] = cards[entry["dir"]]
        if is_exafs:
            return XASCurve(*read_chi_spectrum(directory),
                            metadata={"chi_source": chi_source(directory), **outcome})
        return XASCurve(*read_xmu_spectrum(directory), metadata=outcome)

    def total_metadata(entries: list[dict], curves: dict[str, XASCurve]) -> dict:
        by_outcome: dict[str, list[str]] = {}
        for name in curves:
            by_outcome.setdefault(scf[name].outcome, []).append(name)
        record = {"feff_scf": next(iter(by_outcome)) if len(by_outcome) == 1 else by_outcome}
        by_card: dict[str, list[str]] = {}
        for name in curves:
            if cards[name] is not None:
                by_card.setdefault(cards[name], []).append(name)
        if by_card:
            record["scf_card"] = next(iter(by_card)) if len(by_card) == 1 else by_card
        if not is_exafs:
            return record
        sources = sorted({curve.metadata["chi_source"] for curve in curves.values()})
        return {"chi_source": sources[0] if len(sources) == 1 else sources, **record}

    return XASParser(
        read_site=read_site, total_metadata=total_metadata, metadata={**metadata, "spin_treatment": spin},
        kind="exafs" if is_exafs else "xas", units="A^-1" if is_exafs else "eV",
    )


def normalise_corehole(corehole: str) -> str:
    """Validate a ``corehole`` choice and return the string FEFF actually
    accepts (``"NOHOLE"`` -> ``"NONE"``, see the module docstring).

    Raises eagerly, in Python, rather than letting FEFF ``stop`` on an
    invalid card after the job has already been queued.
    """
    value = str(corehole).strip().upper()
    if value not in COREHOLE_CHOICES:
        raise ValueError(
            f"corehole must be one of {list(COREHOLE_CHOICES)} (FEFF itself "
            f"accepts NONE/RPA/FSR; NOHOLE is accepted here as an alias for "
            f"NONE), got {corehole!r}"
        )
    return "NONE" if value == "NOHOLE" else value


# SCF fields 3-5 (nscmt, ca1, nmix) for a transition-metal absorber: 100
# iterations, mixing 0.05, 3 iterations of linear mixing before Broyden.
# The input set's "30 .2 1" failed for Ti and Mo K edges in an Fe-rich
# phosphate (NFPP) with "bad counts" and "corval: reduce ca1"; these
# values converged. A gentler mixing only costs iterations when the
# default would have converged anyway.
TRANSITION_METAL_SCF_MIXING = ("100", "0.05", "3")

# SCF fields 3-5 for a site whose SCF stops on "Bad counts found
# repeatedly": 100 iterations, mixing 0.1, 20 iterations of linear mixing
# before Broyden. In NFPP the dopant's 4p level sat near the Fermi level
# and Broyden's first steps overshot it; the 22 sites that gave up with
# the card above all converged with this one (BlueBEAR jobs 61388083 and
# 61551513), about 9 minutes a site slower. Not a default: module
# docstring, "One site's own SCF card".
LINEAR_MIXING_SCF = ("100", "0.1", "20")

#: Cards of pymatgen's input sets this backend leaves out, per region:
#: nothing here reads their output (module docstring, "XANES vs EXAFS").
DROPPED_CARDS = {"XANES": ("LDOS",), "EXAFS": ()}


def dropped_cards(spectrum: str, user_tags: dict | None) -> list[str]:
    """The cards ``DROPPED_CARDS`` leaves out of ``spectrum``'s input, less
    any that ``user_tags`` sets."""
    return [card for card in DROPPED_CARDS[str(spectrum).strip().upper()] if card not in (user_tags or {})]


def _input_set_scf(spectrum_key: str) -> str:
    """The input set's own SCF card, as a whitespace-separated string.

    It arrives as a *string* ("4.5 0 30 .2 1"), not a list: pymatgen
    loads MPXANESSet.yaml with plain yaml.safe_load and its ``Tags`` dict
    is populated via dict.update, which (for a dict subclass) bypasses
    the ``__setitem__`` that would have run ``Tags.proc_val`` and
    tokenised it. Splitting on whitespace is therefore mandatory --
    ``list("4.5 0 30 .2 1")`` silently yields one entry per *character*,
    which reached feff.inp as the unparseable "SCF 4.0 . 5   0   3 0   .
    2   1" (found exactly that way, in a round-trip check, not in review).
    """
    from pymatgen.io.feff.sets import MPEXAFSSet, MPXANESSet

    set_class = MPXANESSet if spectrum_key == "XANES" else MPEXAFSSet
    default = set_class.CONFIG.get("SCF", "4.5 0 30 .2 1")
    fields = default.split() if isinstance(default, str) else [str(v) for v in default]
    return " ".join(fields)


def scf_settings(structure, absorbing_site_index: int, scf_radius: float | None,
                 spectrum: str = "XANES") -> tuple[str, str]:
    """``(SCF card, why)`` for one absorber.

    The input set's card, with the radius replaced when ``scf_radius`` is
    given and, for a transition-metal absorber, the mixing fields
    replaced by ``TRANSITION_METAL_SCF_MIXING``. Every other field keeps
    the input set's value: convergence machinery, not a physical choice.
    """
    fields = _input_set_scf(str(spectrum).strip().upper()).split()
    fields += ["0"] * (5 - len(fields))
    specie = structure[absorbing_site_index].specie
    transition_metal = bool(getattr(specie, "is_transition_metal", False))
    if transition_metal:
        fields[2:5] = TRANSITION_METAL_SCF_MIXING
        why = (
            f"{specie} is a transition metal: gentler mixing than the input "
            "set's, which failed to converge for TM absorbers among TM hosts"
        )
    else:
        why = "the input set's default"
    if scf_radius is not None:
        fields[0] = f"{float(scf_radius):g}"
    return " ".join(fields), why


def site_scf_cards(requested: dict | None, calculated_sites: set[int],
                   folder_card: str) -> dict[int, tuple[str, str]]:
    """``{site_index: (SCF card, why)}`` for ``feff_site_scf``'s sites.

    A request is a whole card, 1 to 5 numbers as FEFF reads them
    (``rfms1 [lfms1 nscmt ca nmix]``), or ``"linear"``: ``folder_card``'s
    radius and ``lfms1`` with ``LINEAR_MIXING_SCF``. Raises ``ValueError``
    for a card that is not numbers, and for a site that is not in
    ``calculated_sites``: another species, or a far site, whose spectrum
    is its representative's.
    """
    cards: dict[int, tuple[str, str]] = {}
    for key, request in (requested or {}).items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"feff_site_scf is keyed by site index (an integer), got {key!r}") from None
        if idx not in calculated_sites:
            raise ValueError(
                f"feff_site_scf names site {idx}, which has no FEFF calculation of its own in this "
                f"setup. The sites that do are {sorted(calculated_sites)}; a site farther than "
                "max_radius from the defect reads its representative's folder, so the card to set "
                "is that site's (shares_dir_with in the manifest)."
            )
        text = str(request).strip()
        if text.lower() == "linear":
            fields = folder_card.split()[:2]
            fields += ["0"] * (2 - len(fields))
            cards[idx] = (" ".join([*fields, *LINEAR_MIXING_SCF]), (
                "feff_site_scf='linear' (--feff-site-scf): linear mixing for "
                f"{LINEAR_MIXING_SCF[2]} iterations before Broyden, which converged the sites whose "
                "SCF stopped on bad counts"
            ))
            continue
        fields = text.split()
        problem = ""
        if not fields:
            problem = "is empty"
        elif len(fields) > 5:
            problem = f"has {len(fields)} fields, and FEFF's SCF card takes at most 5"
        else:
            try:
                finite = all(np.isfinite(float(value)) for value in fields)
            except ValueError:
                finite = False
            if not finite:
                problem = "is not numbers separated by spaces"
        if problem:
            raise ValueError(
                f"feff_site_scf: the SCF card for site {idx}, {text!r}, {problem}. Give FEFF's "
                "'rfms1 [lfms1 nscmt ca nmix]' as one string, e.g. '4.5 0 100 0.1 20', or 'linear'."
            )
        cards[idx] = (" ".join(fields), "set for this site with feff_site_scf (--feff-site-scf)")
    return cards


def _scf_card_in(feff_inp: Path) -> str | None:
    """The SCF card of a ``feff.inp``, its fields joined by single spaces,
    or ``None`` when it has none."""
    for line in feff_inp.read_text().splitlines():
        fields = line.split()
        if fields and fields[0].upper() == "SCF":
            return " ".join(fields[1:])
    return None


def _same_card(one: str, other: str) -> bool:
    """Whether two SCF cards are the same numbers (".2" is "0.20")."""
    try:
        return [float(v) for v in one.split()] == [float(v) for v in other.split()]
    except ValueError:
        return one.split() == other.split()


def _scf_cards_run(root: Path, manifest: dict) -> dict[str, str | None]:
    """``{site folder: SCF card}`` as each ``feff.inp`` carries it, which
    is what FEFF ran with; the manifest's where a folder has no
    ``feff.inp``, and ``None`` where neither says.

    Warns, once, about the folders whose ``feff.inp`` does not carry the
    card the manifest records for them (module docstring, "One site's own
    SCF card").
    """
    recorded: dict[str, str | None] = {}
    for entry in manifest["entries"]:
        # Manifests written before the per-entry field hold the folder's card only.
        recorded.setdefault(entry["dir"], entry.get("scf", manifest["provenance"].get("scf")))
    cards: dict[str, str | None] = {}
    differing = []
    for name, card in recorded.items():
        card = None if card is None else str(card)
        feff_inp = root / name / "feff.inp"
        if not feff_inp.is_file():
            cards[name] = card
            continue
        in_input = _scf_card_in(feff_inp)
        if card is None or (in_input is not None and _same_card(in_input, card)):
            cards[name] = in_input if card is None else card
            continue
        cards[name] = in_input
        differing.append(
            f"{name}/feff.inp carries " + ("no SCF card" if in_input is None else f"SCF {in_input}")
            + f" where the manifest records {card}"
        )
    if differing:
        warnings.warn(
            f"{len(differing)} of {len(recorded)} FEFF site(s) did not run with the SCF card their "
            "manifest records: " + "; ".join(differing) + ". The input was changed after setup. Each "
            "spectrum records the card in its feff.inp (scf_card), since that is what FEFF read; the "
            "manifest still names the other. Setting the card at setup keeps the two together: "
            "feff_site_scf={site_index: card} (CLI: --feff-site-scf SITE=CARD).",
            stacklevel=4,
        )
    return cards


def write_feff_input(
    structure,
    absorbing_site_index: int,
    output_dir: str | Path,
    *,
    edge: str = "K",
    cluster_radius: float = 10.0,
    corehole: str = "FSR",
    exchange: Sequence[float] | None = None,
    scf_radius: float | None = None,
    spectrum: str = "XANES",
    user_tags: dict | None = None,
) -> dict:
    """Write ``feff.inp`` (plus pymatgen's separate ``HEADER``/
    ``PARAMETERS``/``POTENTIALS``/``ATOMS`` files) for one absorbing site
    into ``output_dir``.

    Delegates entirely to ``pymatgen.io.feff.sets.MPXANESSet``/
    ``MPEXAFSSet`` -- deliberately *not* a hand-rolled ``feff.inp``
    writer: those classes already handle the cluster cut
    (``inputs.Atoms``), the unique-potential (``ipot``) table
    (``inputs.Potential``), and the Materials Project's own tuned defaults
    for everything this function doesn't expose (``CONTROL``/``PRINT``/
    ``S02``/``FMS``, and the ``XANES``/``EXAFS`` card's own grid
    parameters), less the cards ``DROPPED_CARDS`` leaves out (``LDOS``
    for XANES) unless ``user_tags`` sets them.

    Parameters
    ----------
    structure
        The relaxed (defect) supercell -- the cluster is cut from this, so
        it must be the geometry whose local environment matters, not a
        pristine reference cell (module docstring, point 2).
    absorbing_site_index
        Site index into ``structure`` of the absorber. A plain index, not
        the species-block gymnastics VASP's ``CLNT`` needs -- pymatgen
        isolates the absorber internally when it builds the cluster, so
        ``xas.write_absorber_poscar``/``write_absorber_potcar`` have no
        FEFF equivalent and none is needed.
    edge
        X-ray edge in FEFF's own notation (``"K"``, ``"L1"``, ``"L2"``,
        ``"L3"``, ``"M1"``, ...). Note this is **not** identical to the
        ``edge`` strings ``inputs.xas_sch_incar`` takes for VASP: VASP
        cannot split spin-orbit sublevels for ``CLL``, so that function
        takes combined labels (``"L23"``, ``"M45"``), while FEFF does
        distinguish ``L2``/``L3``. Passed through as given rather than
        translated, so a FEFF-specific edge like ``"L3"`` stays available
        -- ``xas.generate_xas_calculation`` documents the overlap.
    cluster_radius
        Radius (Angstrom) of the cluster cut around the absorber -- the
        backend's main convergence parameter (module docstring, point 1).
        Default 10.0, matching ``MPXANESSet``/``MPEXAFSSet``'s own.
    corehole
        ``"FSR"`` (default) / ``"RPA"`` / ``"NONE"`` (or ``"NOHOLE"``, an
        alias) -- a physical choice, see the module docstring.
    exchange
        Replacement values for FEFF's ``EXCHANGE`` card as a sequence,
        e.g. ``(0, 0.0, 0.0, 2)`` (the Materials Project default:
        ``ixc=0``, Hedin-Lundqvist self-energy, no real/imaginary shift).
        ``None`` (default) keeps that default. Exposed because it has no
        VASP-backend analogue at all -- the SCH route gets whatever the
        ground-state XC functional gives, with no separate knob for the
        excited-state self-energy.
    scf_radius
        Overrides the first field of the ``SCF`` card (the
        self-consistency cluster radius, Angstrom; MP default 4.5),
        leaving its remaining fields alone. ``None`` keeps the default.
        For a transition-metal absorber the mixing fields are gentler
        than the input set's either way: see ``scf_settings``.
    spectrum
        ``"XANES"`` (default) or ``"EXAFS"``. Selects the input set, and
        with it which FEFF modules run: XANES uses full multiple
        scattering (``FMS``) on an energy grid near the edge; EXAFS uses
        the path expansion (``RPATH``) out to k_max in A^-1. See the
        module docstring's "XANES vs EXAFS" table for the full difference
        and what it means for ``cluster_radius``.
    user_tags
        Free-form ``{TAG: value}`` overrides merged last, the escape hatch
        for any FEFF card this function doesn't expose (same role
        ``incar_settings`` plays for the VASP backend). **Not validated**
        here beyond pymatgen's own non-exhaustive tag list, so a typo
        reaches ``feff.inp`` -- deliberate, since FEFF has far more cards
        than are worth enumerating, but it does mean this is the one
        parameter that can produce an input FEFF rejects.

    Returns
    -------
    dict with ``cluster_radius``, ``n_cluster_atoms`` (how many atoms the
    radius actually pulled in, including the absorber -- the number worth
    watching when sweeping the radius, since cost scales with it),
    ``corehole`` (as written to ``feff.inp``, i.e. post-alias), ``edge``,
    ``spectrum``, ``tags`` (the fully-merged card dict actually
    written, for the manifest's provenance), and ``dropped_cards`` (the
    input set's cards left out, ``DROPPED_CARDS``).
    """
    from pymatgen.io.feff.sets import MPEXAFSSet, MPXANESSet

    spectrum_key = str(spectrum).strip().upper()
    if spectrum_key not in SPECTRUM_CHOICES:
        raise ValueError(f"spectrum must be one of {list(SPECTRUM_CHOICES)}, got {spectrum!r}")
    if not 0 <= absorbing_site_index < len(structure):
        raise IndexError(
            f"absorbing_site_index {absorbing_site_index} out of range for a "
            f"{len(structure)}-site structure"
        )
    if cluster_radius <= 0:
        raise ValueError(f"cluster_radius must be positive, got {cluster_radius}")

    set_class = MPXANESSet if spectrum_key == "XANES" else MPEXAFSSet

    overrides: dict = {"COREHOLE": normalise_corehole(corehole)}
    if exchange is not None:
        overrides["EXCHANGE"] = list(exchange)
    scf_card, _ = scf_settings(structure, absorbing_site_index, scf_radius, spectrum_key)
    if scf_card != _input_set_scf(spectrum_key):
        overrides["SCF"] = scf_card
    overrides.update(user_tags or {})
    dropped = dropped_cards(spectrum_key, user_tags)
    if dropped:  # pymatgen's own way to take a card out of its input set
        overrides["_del"] = sorted(set(overrides.get("_del", ())) | set(dropped))

    input_set = set_class(
        absorbing_site_index,
        structure,
        edge=edge,
        radius=float(cluster_radius),
        user_tag_settings=overrides,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_set.write_input(str(output_dir))

    return {
        "cluster_radius": float(cluster_radius),
        "n_cluster_atoms": len(input_set.atoms.cluster),
        "corehole": overrides["COREHOLE"],
        "edge": edge,
        "spectrum": spectrum_key,
        "tags": {k: v for k, v in input_set.tags.items()},
        "dropped_cards": dropped,
    }


def read_xmu_spectrum(
    site_dir: str | Path,
    xmu_name: str = "xmu.dat",
    feff_inp_name: str = "feff.inp",
) -> tuple[np.ndarray, np.ndarray]:
    """``(energies_eV, mu)`` from a finished FEFF run's ``xmu.dat``, via
    ``pymatgen.io.feff.outputs.Xmu``.

    Which of ``xmu.dat``'s six columns, and why
    -------------------------------------------
    ``Xmu`` exposes all of them: ``energies`` (column 1, absolute photon
    energy in eV), ``relative_energies`` (column 2, the same grid minus
    FEFF's calculated Fermi level), ``wavenumber`` (column 3, k in
    Angstrom^-1), ``mu`` (column 4), ``mu0`` (column 5) and ``chi``
    (column 6). This returns **``energies`` and ``mu``**:

    - ``mu`` is the total absorption coefficient -- the actual physical
      observable a measured XAS spectrum is, and the one whose *shape*
      carries the near-edge (XANES) structure this package compares
      between bulk and defect. It plays the same role for this backend
      that the isotropically-averaged imaginary dielectric function plays
      for the VASP one, so the returned ``Spectrum`` means the same thing
      either way.
    - ``mu0`` is the smooth embedded-atom background: by construction it
      carries no structural information (it is what ``chi`` is measured
      *against*), so it is not a spectrum to compare.
    - ``chi`` is the normalised fine structure, ``(mu - mu0)/mu0``-like,
      i.e. background-*subtracted*. It is the right quantity for EXAFS
      shell fitting, but it is not "the spectrum": subtracting the
      background discards the edge shape itself, and a ``Spectrum`` of
      ``chi`` would be silently incomparable to a VASP-backend one.
      Callers who want it should read ``Xmu`` directly (this module
      deliberately does not stuff extra arrays into ``Spectrum.metadata``,
      which the CLI round-trips through JSON).
    - ``energies``, not ``relative_energies``: the absolute scale is the
      whole reason FEFF spectra need no cross-calculation alignment
      (module docstring), and Fermi-relative energies would throw exactly
      that away.

    ``Xmu.from_file`` needs ``feff.inp`` alongside ``xmu.dat`` (it reads
    the edge/absorber/structure back out of the input file's pymatgen
    -written header). Both are present in a directory written by
    ``write_feff_input``, and requiring both is a free consistency check
    that this really is one of *our* FEFF directories rather than a
    stray data file.
    """
    from pymatgen.io.feff.outputs import Xmu

    site_dir = Path(site_dir)
    xmu_path = site_dir / xmu_name
    feff_inp_path = site_dir / feff_inp_name
    if not xmu_path.exists():
        raise FileNotFoundError(
            _gave_up(site_dir, f"{xmu_path} not found")
            or f"{xmu_path} not found -- run FEFF in this directory first "
            "(see examples/feff_bluebear_submit.sh)"
        )
    if not feff_inp_path.exists():
        raise FileNotFoundError(
            f"{feff_inp_path} not found -- pymatgen's Xmu parser reads the "
            "edge/absorber back out of feff.inp, so it must sit alongside "
            f"{xmu_name}"
        )

    xmu = Xmu.from_file(str(xmu_path), str(feff_inp_path))
    return np.asarray(xmu.energies, dtype=float), np.asarray(xmu.mu, dtype=float)


def read_chi_spectrum(
    site_dir: str | Path,
    chi_name: str = "chi.dat",
    xmu_name: str = "xmu.dat",
    feff_inp_name: str = "feff.inp",
) -> tuple[np.ndarray, np.ndarray]:
    """``(k, chi)`` -- the EXAFS fine structure in A^-1 -- from a finished
    FEFF EXAFS run.

    Which file, and why
    -------------------
    FEFF writes chi in **both** of its output files, and they are not
    quite the same quantity (verified against FEFF10's own
    ``src/FF2X/ff2chi.f90``, not inferred from the manual):

    - ``chi.dat``: four columns, ``k (A^-1), chi(k), |chi(k)|, phase``,
      written directly by the path-expansion module as the sum over
      scattering paths -- i.e. the EXAFS calculation's actual output,
      already a function of k.
    - ``xmu.dat``: the six columns ``read_xmu_spectrum`` uses, whose
      final column is chi obtained from the *ratio* of the computed
      absorption to the embedded-atom background, ``mu``/``mu0``, on the
      energy grid.

    **``chi.dat`` is preferred**, falling back to ``xmu.dat``'s ``k`` and
    ``chi`` columns when it is absent. Two reasons: it is the quantity
    the EXAFS path expansion actually computed, with no dependence on how
    ``mu`` and ``mu0`` were separated; and it needs no assumption about
    the energy-to-k mapping, since it is tabulated against k already. The
    fallback matters in practice because ``chi.dat`` only exists if the
    EXAFS modules ran -- a directory set up for XANES has an ``xmu.dat``
    and no ``chi.dat``.

    Whichever file is used is recorded by the caller in the returned
    ``Spectrum``'s metadata (``xas.parse_xas_calculation``), because the
    two are close but not identical and a comparison between spectra read
    from different files should be visible rather than silent.
    """
    site_dir = Path(site_dir)
    chi_path = site_dir / chi_name

    if chi_path.exists():
        data = np.loadtxt(chi_path)
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(
                f"{chi_path} does not look like a FEFF chi.dat "
                f"(expected at least 2 columns 'k chi', got shape {data.shape})"
            )
        return np.asarray(data[:, 0], dtype=float), np.asarray(data[:, 1], dtype=float)

    # Fallback: xmu.dat's own k (column 3) and chi (column 6). Xmu exposes
    # both directly, so this reuses the same parser the XANES path uses.
    from pymatgen.io.feff.outputs import Xmu

    xmu_path = site_dir / xmu_name
    feff_inp_path = site_dir / feff_inp_name
    if not xmu_path.exists():
        raise FileNotFoundError(
            _gave_up(site_dir, f"Neither {chi_path} nor {xmu_path} found")
            or f"Neither {chi_path} nor {xmu_path} found -- run FEFF in this "
            "directory first (see examples/feff_bluebear_submit.sh)"
        )
    if not feff_inp_path.exists():
        raise FileNotFoundError(
            f"{feff_inp_path} not found -- pymatgen's Xmu parser reads the "
            f"edge/absorber back out of feff.inp, so it must sit alongside {xmu_name}"
        )
    xmu = Xmu.from_file(str(xmu_path), str(feff_inp_path))
    return np.asarray(xmu.wavenumber, dtype=float), np.asarray(xmu.chi, dtype=float)


def chi_source(site_dir: str | Path, chi_name: str = "chi.dat") -> str:
    """Which file ``read_chi_spectrum`` will read for this directory --
    ``"chi.dat"`` or ``"xmu.dat"`` -- so the caller can record it in the
    spectrum's metadata without duplicating the preference logic."""
    return chi_name if (Path(site_dir) / chi_name).exists() else "xmu.dat"


# ---------------------------------------------------------------------------
# SCF convergence, from FEFF's log (module docstring, "Did the SCF converge?")
# ---------------------------------------------------------------------------

#: The logs a site's SCF outcome is read from, in order: what
#: examples/feff_bluebear_submit.sh captures of FEFF's output, then the log
#: FEFF's potentials module writes itself.
SCF_LOGS = ("feff.log", "log1.dat")

# How FEFF10's potentials module ends an SCF loop, in its own words
# (src/POT/potsub.f90).
_SCF_ENDINGS = (
    ("Convergence reached in", "converged"),
    ("Convergence not reached", "ran_out_of_iterations"),
    ("Bad counts found repeatedly", "bad_counts"),
)
# "New Fermi level:    mu=  -6.984 eV  Charge distance=  0.0008 (partial c.d.=  0.0002)"
_CHARGE_DISTANCE_RE = re.compile(r"Charge distance=\s*(\S+)")


@dataclass(frozen=True)
class FeffScfCheck:
    """What one FEFF site's log says about its SCF.

    ``outcome`` is ``"converged"``, ``"ran_out_of_iterations"`` (FEFF went
    on to the spectrum with its last iteration's potentials),
    ``"bad_counts"`` (FEFF gave up, writing no potentials) or
    ``"not_checked"`` (no log, or no SCF line in it). ``log`` names the
    log in ``run`` that says so, ``line`` is FEFF's line, and
    ``charge_distance`` the last iteration's before it."""

    run: Path
    outcome: str
    log: str | None = None
    line: str | None = None
    charge_distance: float | None = None

    @property
    def source(self) -> Path:
        """The log, for ``_convergence.ScfGate``'s record of the runs it let through."""
        return self.run / self.log if self.log else self.run

    @property
    def unconverged(self) -> bool:
        return self.outcome in ("ran_out_of_iterations", "bad_counts")

    def describe(self) -> str:
        """``<site>: FEFF's SCF ran out of iterations, last charge distance
        0.0008 (feff.log: ":WARNING Convergence not reached; ...")``."""
        what = {
            "ran_out_of_iterations": "FEFF's SCF ran out of iterations",
            "bad_counts": "FEFF's SCF gave up, so the spectrum here is not from this log's run",
        }.get(self.outcome, f"FEFF's SCF: {self.outcome}")
        distance = "" if self.charge_distance is None else f", last charge distance {self.charge_distance:g}"
        said = f' ({self.log}: "{self.line}")' if self.line else ""
        return f"{self.run}: {what}{distance}{said}"

    def record(self) -> dict:
        """JSON-ready, for the provenance of what is built from this site."""
        return {
            "run": str(self.run), "source": self.log, "code": "FEFF", "outcome": self.outcome,
            "line": self.line, "last_charge_distance": self.charge_distance,
        }


def feff_scf_check(site_dir: str | Path) -> FeffScfCheck:
    """How ``site_dir``'s FEFF SCF ended: the last SCF ending in the first
    of ``SCF_LOGS`` that has one (FEFF can run its SCF more than once, and
    only the last one made the potentials), or ``"not_checked"``."""
    site_dir = Path(site_dir)
    for name in SCF_LOGS:
        path = site_dir / name
        if not path.is_file():
            continue
        ending = None
        distance = None
        with open(path, errors="replace") as handle:
            for line in handle:
                if (match := _CHARGE_DISTANCE_RE.search(line)) is not None:
                    try:
                        distance = float(match.group(1))
                    except ValueError:  # Fortran's "********" for an overflowing field
                        distance = None
                    continue
                for phrase, outcome in _SCF_ENDINGS:
                    if phrase in line:
                        ending = (outcome, line.strip(), distance)
                        break
        if ending is not None:
            return FeffScfCheck(site_dir, ending[0], name, ending[1], ending[2])
    return FeffScfCheck(site_dir, "not_checked")


def require_feff_scf_converged(checks: Sequence[FeffScfCheck], sites: int) -> list[FeffScfCheck]:
    """Refuse (``ValueError``) when any of ``checks`` (out of ``sites``)
    says FEFF's SCF ran out of iterations or gave up, or, inside a
    ``scf_gate(allow_unconverged=True)`` block, warn and record them there:
    ``_convergence.refuse_or_let_through``, as for VASP runs."""
    from .._convergence import refuse_or_let_through

    return refuse_or_let_through(
        [check for check in checks if check.unconverged],
        lambda runs: (
            f"FEFF's SCF did not converge in {runs} of {sites} FEFF sites, and a spectrum is there "
            "to read: FEFF writes one anyway when its SCF runs out of iterations, from the "
            "potentials of the last iteration, which are not self-consistent."
        ),
        "FEFF exits 0 either way, and only its log says so. Rerun these with more iterations or "
        "gentler mixing, for these sites alone (--feff-site-scf SITE=CARD at setup) or for the folder "
        "(--feff-tag SCF=...); docs/backends.md. Or read them anyway with allow_unconverged=True "
        "(CLI: --allow-unconverged), which is recorded.",
    )


def _gave_up(site_dir: Path, missing: str) -> str:
    """The error for a site with no spectrum whose log says FEFF's SCF gave
    up on "bad counts" -- FEFF did run, and says why it wrote nothing --
    or ``""`` when it does not say so."""
    check = feff_scf_check(site_dir)
    if check.outcome != "bad_counts":
        return ""
    return (
        f'{missing}: FEFF ran here, but its SCF gave up ({check.log}: "{check.line}"), so it '
        "wrote no potentials and no spectrum. Running it again with the same SCF card fails the "
        "same way; give this site another (--feff-site-scf SITE=linear at setup, or a card of your "
        "own; --feff-tag SCF=... sets the folder's; docs/backends.md)."
    )
