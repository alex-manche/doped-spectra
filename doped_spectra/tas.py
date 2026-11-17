"""Transient absorption spectroscopy (TAS) of bulk semiconductors: how the
optical absorption changes when a pump pulse fills the band edges with
electrons and holes, computed from the ``WAVEDER`` matrix elements of one
ground-state VASP ``LOPTICS`` calculation.

The method is PyTASER's: S. Aggarwal, S. R. Kavanagh, Y. W. Woo, L. G.
Verga, A. M. Ganose and A. Walsh, "PyTASER: Simulating transient
absorption spectroscopy (TAS) for crystals from first principles", J.
Open Source Softw. 9, 5999 (2024), doi:10.21105/joss.05999. It is
reimplemented here on this package's setup -> parse -> plot contract
rather than wrapped; part 2 says why, and where the two differ. PyTASER
(MIT) is not vendored. It is a test-only dependency: ``tests/test_tas.py``
reproduces its numbers wherever the two are meant to agree, and pins
the differences where they are not.

**A bulk host, with defects added in part 6.** The occupation model
below assumes a clean gap between the valence and conduction bands: the
host, undoped, or doped only through a dark Fermi level (part 1). A
defect enters through
``defect_transient_absorption`` (part 6), which adds its charge states'
absorption cross-sections to the host's TAS in the dilute limit. A
defect supercell is never run through this occupation model.

0. What's confirmed vs not
--------------------------
Checked directly against PyTASER's own CdTe fixtures (VASP 6.3.0,
primitive cell, Γ-centred 4x4x4 mesh), which ship here under
``tests/data/CdTe_prim_LOPTICS/`` (provenance in ``tests/data/README.md``):

- **The WAVEDER is read correctly, for every calculation, not once.**
  The ground-state eps2 rebuilt from its matrix elements, with the
  calculation's own occupations, SIGMA and CSHIFT, reproduces VASP's
  own LOPTICS eps2 in the same ``vasprun.xml`` to 5e-4 of its maximum.
  ``parse_tas_calculation`` repeats that comparison on every calculation
  it reads, and refuses one that disagrees by more than 1%. A WAVEDER
  format change in a newer VASP would therefore fail loudly rather than
  rescale every spectrum. That matters because these fixtures are VASP
  6.3.0: no WAVEDER from VASP 6.6.0, the version the rest of this package
  was written and tested against, has been checked.
- **ISYM=0 is not needed** for the isotropic (powder) response computed
  here. The trace |d_x|^2 + |d_y|^2 + |d_z|^2 is invariant under the
  point-group rotations that map a k-point onto its star, so
  irreducible k-points and their weights give the same sum. The
  symmetry-on fixture (8 irreducible k-points instead of 36) reproduces
  the ISYM=0 eps2 to 4e-4. Polarisation-resolved components would need
  ISYM=0, and are not implemented.
- **LVEL=.TRUE. is not needed for the ground state, and only sometimes
  for TAS.** Without it, VASP 6.3.0 writes an NBANDS x NELECT block of
  derivatives instead of NBANDS x NBANDS. The full matrix is Hermitian:
  cder_ij = conj(cder_ji), exactly, in the LVEL fixture. So the block
  holds every pair that touches its first NELECT bands. That covers the
  ground state, and any TAS whose occupations change only inside those
  bands. Parsing checks this for each calculation, and asks for LVEL
  when a pump-induced change reaches beyond the block.
  ``inputs.tas_incar`` still sets LVEL, which removes the limit.
- Not checked: VASP 6.6.x's WAVEDER (TODO(first real 6.6.0 output)).
- A spin-polarised calculation (ISPIN = 2) is refused: no spin-polarised
  WAVEDER has been compared with VASP's own eps2 here, so the order of
  its spin blocks is pymatgen's assumption, not something measured.
  ``allow_spin_polarised=True`` reads one anyway, with a warning and a
  record in the metadata; the self-check of part 0 still runs on it, and
  is then the only evidence there is. The model itself carries the spin
  index throughout (spin factor 1, one quasi-Fermi level pair shared by
  both channels).
- LNONCOLLINEAR/LSORBIT are refused outright: a spinor band holds one
  electron, not two, and the model assumes the collinear spin factor.

1. The model
------------
With band energies e_nk, isotropic matrix elements |d_if(k)|^2 (the
WAVEDER derivative, summed over directions and divided by 3), normalised
k-point weights w_k, spin factor s (2 for ISPIN=1, 1 for ISPIN=2) and
cell volume V::

    eps2(E) = (EDEPS pi / V) sum_k w_k s sum_{i<f} |d_if|^2 [f_i - f_f] delta(E - (e_f - e_i))

This is pymatgen.io.vasp.optics.epsilon_imag's sum, which is itself
VASP's. The delta is VASP's ``SLOT``: the smeared step function
differenced across each grid bin. eps1 follows by VASP's own
Kramers-Kronig transform, with CSHIFT. Then alpha = 4 pi k E / hc, with
k = Im sqrt(eps). That is ``optical.absorption_coefficient``'s formula,
kept signed here, because a population-inverted state has eps2 < 0 and
gain rather than absorption.

- Pump off ("dark"): every valence state is full, every conduction
  state empty. Or, with ``dark_fermi_level``, every state follows
  Fermi-Dirac statistics at that level: a doped host, whose bands hold
  background densities n_0 and p_0 (``dark_carrier_densities``).
- Pump on ("light"): electrons fill the conduction band up to
  quasi-Fermi level mu_e, and holes empty the valence band down to
  mu_h, both at temperature T. Each carrier density exceeds the dark one
  by the given ``carrier_density``: one electron-hole pair per absorbed
  photon.
- TAS: Delta alpha(E) = alpha_light(E) - alpha_dark(E). Negative means
  bleach (fewer valence-to-conduction transitions left) plus stimulated
  emission. Positive means photoinduced absorption by the new carriers:
  valence-to-valence transitions into holes, and conduction-to-conduction
  transitions out of electrons.

2. Where this departs from PyTASER, and why
-------------------------------------------
(a) **Quasi-Fermi levels are solved on the k-point eigenvalues**, the
    same states the transitions use. PyTASER solves them on the smeared
    DOS in vasprun.xml (pymatgen's FermiDos). On its CdTe fixture
    (ISMEAR=0, SIGMA=0.05) that places mu_e 0.158 eV *below* the CBM, in
    the Gaussian tail of the Gamma-point state. The occupations it then
    applies to the actual eigenvalues hold 1.0e18 electrons and 5.0e17
    holes per cm^3 for a requested 1e19 at 300 K, and 4.8e14 / 1.4e13 at
    77 K. Here both densities equal the requested one by construction.
    ``quasi_fermi_levels="dos"`` reproduces PyTASER's route, and warns
    when its realised density is off by more than 10%.
(b) **No 0.01 occupation-difference cut-off.** PyTASER skips every
    transition with |f_i - f_f| <= 0.01, and the pump-induced
    valence-to-valence and conduction-to-conduction transitions are
    exactly the ones whose factor is a state's small carrier share. On
    the CdTe fixture at 1e19 cm^-3, with PyTASER's own occupations, the
    cut removes up to 19 cm^-1 of photoinduced absorption. That is 2% of
    the peak bleach, and it lies under the bleach, so the net spectrum
    stays negative either way. The cut is per state, not per carrier
    density, so it removes more on a denser mesh, where each state holds
    a smaller share of the same carriers. With the cut lowered to 1e-10,
    PyTASER and this module agree to 1e-7 (``tests/test_tas.py``).
(c) **Net, not separate, absorption and emission.** PyTASER converts
    absorption and stimulated emission to alpha separately, each with
    its own Kramers-Kronig eps1, then subtracts them. Here the pump-on
    eps comes from the net occupation factor and is converted once,
    which is exact. On the fixture the difference is 0.2% at 1e19 cm^-3
    and 1.8% at 1e20.
(d) **All bands by default.** PyTASER keeps only bands within
    +/-max(6 eV, energy_max) of E_F, which shifts eps1 through the
    Kramers-Kronig transform. ``band_window_eV`` reproduces that.
(e) **One smearing convention.** ``sigma`` is VASP's SIGMA: the delta is
    exp(-(x/sigma)^2) / (sigma sqrt(pi)), FWHM 1.665 sigma. That is
    pymatgen's get_delta and PyTASER's oscillator-strength route.
    PyTASER's JDOS-only route instead uses a Gaussian of standard
    deviation sigma, sqrt(2) wider for the same number.
(f) **No process-wide warnings filter.** Importing ``pytaser.generator``
    runs ``warnings.filterwarnings("ignore", category=RuntimeWarning)``
    for the whole interpreter. This module never touches the filters.
(g) Not carried over: the Materials Project route (no WAVEDER, and no
    defect cells) and the JDOS-only route.

3. Decomposition
----------------
Delta eps2 splits exactly into four channels, by which bands a
transition joins:

- ``bleach``: valence -> conduction, Delta[f_i (1 - f_f)] <= 0.
- ``stimulated_emission``: valence -> conduction, -Delta[(1 - f_i) f_f]
  <= 0.
- ``hole_absorption``: valence -> valence, into photogenerated holes,
  >= 0.
- ``electron_absorption``: conduction -> conduction, out of
  photogenerated electrons, >= 0.

It also splits by band pair (PyTASER's band-to-band decomposition).
Labels are relative to the VBM band, so "VB->CB" is VBM -> CBM and
"VB-1->VB" is a hole transition from the next band down. For degenerate
bands only the sum over the degenerate set is meaningful. How it splits
among them depends on the basis VASP happened to choose inside the
degenerate subspace; the three top valence bands at Gamma are the usual
case. ``plotting.plot_tas`` therefore draws coinciding pairs as one
summed line. Because
sqrt(a) - sqrt(b) = (a - b) / (sqrt(a) + sqrt(b)) exactly, each part
becomes alpha over one shared denominator::

    Delta alpha_x = (4 pi E / hc) Im[Delta eps_x / (sqrt(eps_light) + sqrt(eps_dark))]

The parts therefore sum to Delta alpha *exactly*, at any carrier
density. A first-order expansion about the pump-off state would not:
on the CdTe fixture its residual grows linearly with density, reaching
2% at 1e19 cm^-3 and 18% at 1e20. The signs quoted above hold for
Delta eps2. In alpha, the eps1 change that each part brings through the
Kramers-Kronig transform can add a small tail of the opposite sign, for
example a slightly negative hole absorption below a strong positive
feature at higher energy.

4. The scissor: ``band_gap=``
-----------------------------
Every conduction-band energy is shifted rigidly *before* transitions and
occupations are computed. That moves the bleach and the stimulated
emission, and leaves hole and electron absorption where they are, since
those stay inside one band manifold. This is why it is an argument here,
not ``Spectrum.shifted`` afterwards, which would move everything. The
matrix elements are not rescaled (PyTASER's convention too; there is no
Levine-Allan renormalisation), so absolute alpha above the gap carries
that approximation.

5. Limits: read before trusting a TAS spectrum
----------------------------------------------
- **Independent particles**, as in ``optical.py`` part 5: no excitons,
  no band-gap renormalisation, no carrier-induced screening.
- **Vertical, interband transitions only.** There is no phonon-assisted
  absorption, and no intraband (Drude) free-carrier absorption. Pairs of
  near-degenerate bands carry matrix elements that grow as 1/Delta E and
  land near E = 0, so don't read the spectrum below about 2 sigma.
- **Delta alpha is not Delta eps2.** Through k = Im sqrt(eps), the
  Kramers-Kronig change in eps1 reshapes the spectrum. Above a strong
  absorption edge it can move the deepest Delta alpha well away from the
  bleached transitions. On the CdTe fixture, scissored to 1.5 eV, the
  bleached transitions are the three Gamma-point ones at exactly 1.50 eV,
  and Delta eps2 bottoms out there, but Delta alpha does so at 2.0 eV.
  Read ``band_pairs`` and ``components_cm-1`` with that in mind. CSHIFT's
  Lorentzian also gives the bleach a tail below the gap; a smaller
  ``cshift`` sharpens it.
- **k-mesh convergence is harsher than for ground-state absorption.**
  The carriers sit within a few kT of the band edges, so a coarse mesh
  puts them all on one or two k-points (the Gamma point of a 4x4x4 mesh,
  for the CdTe fixture). Converge the TAS against the mesh, not only the
  ground state.
- **One static snapshot.** The pump-probe delay enters only through the
  carrier density, as in PyTASER. There is no carrier cooling or
  recombination kinetics.
- **Isotropic (powder) response only.**

6. Defects: the dilute-limit superposition
------------------------------------------
``defect_transient_absorption`` adds a defect at concentration N_X to the
host::

    Delta alpha(E) = Delta alpha_host(E; n_free, p_free) + N_X sum_q Delta f_q sigma_q(E)

``defects_transient_absorption`` does the same for several species,
which share the carriers: the host term is taken at the free densities
they leave between them, and each species adds its own sum
(srh.py's module docstring, part 4).

- **The host term** is ``transient_absorption`` on the bulk (primitive)
  cell at the *free* carrier densities: the pump's pairs and any
  background carriers, minus what the defects captured.
- **sigma_q** is the per-defect absorption cross-section of charge state
  q, from ``optical.absorption_cross_section`` (optical.py part 4b). It
  needs one ground-state LOPTICS run per charge state, against the bulk
  supercell.
- **Delta f_q** is the change in the fraction of defects in state q.
  With the pump off, all of them sit in ``dark_charge``, or, with a dark
  Fermi level, they are spread over their charge states in equilibrium
  (``srh.equilibrium_populations``). With it on, they follow
  ``light_populations``. So the dark state's own absorption is bleached
  as the new states' absorption appears.
- **Charge balance** fixes the free densities. Across each link of the
  chain, the net population that moved below it captured that many
  electrons, and the net that moved above it that many holes (srh.py's
  module docstring, part 3). From a single dark state, a defect that
  ends k charge states below it has captured k electrons, and one that
  ends k above, k holes. Neutrality then holds by construction:
  n_free - p_free = n_0 - p_0 + N_X sum_q q Delta f_q.
- **A dark Fermi level** gives the host background carriers n_0 and p_0,
  and the defects may take some of those too. The host term's excess
  over the background can then be negative.
- **From doped.** ``from_doped.dark_defect_state`` reads the dark state
  from a ``DefectThermodynamics``: the Fermi level, solved by doped or
  given; the charge-state fractions, with degeneracy factors; and the
  concentration.

Why not rescale a supercell TAS instead? One defect in 64 CdTe atoms is
~4-5e20 cm^-3, above any TAS carrier density. Inside the supercell, the
quasi-Fermi model would put every carrier on the defect level before any
rescaling happened (docs/roadmap.md, item 13). Here the carrier
statistics stay in the host, at real densities and on a converged mesh,
and the defect term is linear in N_X, which is what "dilute" means.

The assumptions:

- **The populations are an input:** either given directly, or taken from
  ``srh.steady_state_trapping``. The latter is the Shockley-Read-Hall
  steady state for given capture coefficients, solved together with the
  charge balance above. Without a dark Fermi level it is capture-only,
  the deep-level limit. With one it includes thermal emission, at rates
  set by detailed balance with the dark state. Its own assumptions are in
  srh.py's module docstring: traps in quasi-steady state with the free
  carriers, and a non-degenerate host.
- **A captured carrier sits in the relaxed ground state of its new
  charge state,** which is what that state's LOPTICS run describes.
- **No recombination through the defect within the snapshot.** Each
  change of state is counted as the fewest captures that make it. A
  defect that captured an electron and then a hole is back in its dark
  state, and invisible here, as it would be to a probe.
- **No scissor (``band_gap``).** A rigid shift of the conduction band has
  no single correct form for transitions into and out of a defect level,
  so it is refused rather than applied half-right. Put the host and the
  defect calculations on the same functional's energy scale instead.
- **Each part keeps its own broadening:** the host its ``sigma`` and
  CSHIFT, each defect run its own SIGMA and CSHIFT.

7. Across pump-probe delays
---------------------------
``transient_absorption_kinetics`` turns ``kinetics.pump_probe_kinetics``
into a ``TASMap``: Delta alpha against energy and delay. Each delay's
spectrum is the single-delay one above, at that delay's state:
``defect_transient_absorption`` on the kinetics' snapshot with a defect,
``transient_absorption`` at its free densities without. The delay enters
only through the carriers and the populations, as before; kinetics.py's
module docstring says what the time evolution assumes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar

from ._convergence import require_scf_converged, scf_gate
from ._files import copy_potcar_if_needed, poscar_sha256
from ._manifest import read_manifest
from .core import Spectrum
from .inputs import tas_incar
from .optical import _HC_EV_CM, _signed_alpha
from .srh import captured_carriers
from .vasp_binary import is_single_gamma_kpoint, vasp_binary_for
from .vasp_electrons import resolve_nbands

__all__ = [
    "CHANNELS",
    "OpticalTransitions",
    "BandOccupations",
    "generate_tas_calculation",
    "parse_tas_calculation",
    "band_occupations",
    "transient_absorption",
    "defect_transient_absorption",
    "defects_transient_absorption",
    "thermal_emission_densities",
    "dark_carrier_densities",
    "TASMap",
    "transient_absorption_kinetics",
]

_MANIFEST_SCHEMA_VERSION = 1

CHANNELS = ("bleach", "stimulated_emission", "hole_absorption", "electron_absorption")

# parse_tas_calculation's self-check: the rebuilt ground-state eps2 against
# VASP's own, as a fraction of the latter's maximum. The fixtures agree to
# 5e-4. 1% leaves room for a coarse energy grid, and still stops a misread
# WAVEDER: a units or layout error is a factor, not a percent.
_SELF_CHECK_TOLERANCE = 0.01

# A band counts as pumped if its occupation changes by more than this at any
# k-point. That is far below anything that shows in a spectrum, and far above
# the ~1e-300 tails left on states tens of kT from a quasi-Fermi level.
_OCCUPATION_CHANGE_TOLERANCE = 1e-10

# Pairs per chunk when building transitions: bounds the (pairs, kpoints)
# temporaries, not the result.
_PAIR_CHUNK = 20000

# dark_carrier_densities warns where a dark density falls this far below its
# Boltzmann value: a degenerate band, outside what SRH's constant capture
# coefficients describe (srh.py's module docstring, part 3).
_DEGENERACY_WARNING = 0.1


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class OpticalTransitions:
    """One LOPTICS calculation's band energies and interband matrix
    elements: everything the occupation-dependent response needs. It is
    read once by ``parse_tas_calculation``, so ``transient_absorption``
    can be re-evaluated at any temperature and carrier density without
    re-reading the WAVEDER.
    """

    eigenvalues_eV: np.ndarray  # (nbands, nkpoints, nspin)
    occupations: np.ndarray  # (nbands, nkpoints, nspin), the calculation's own, 0..1
    kweights: np.ndarray  # (nkpoints,), normalised to sum to 1
    # Isotropic |cder|^2 (sum over x, y, z, divided by 3), (nbands, nbands,
    # nkpoints, nspin). NaN where the WAVEDER holds no derivative (a
    # calculation without LVEL; see the module docstring, part 0).
    matrix_elements: np.ndarray
    efermi_eV: float
    volume_A3: float
    energy_step_eV: float  # the LOPTICS energy grid spacing
    nedos: int
    cshift_eV: float
    structure: Structure | None = None
    dos: object | None = None  # pymatgen CompleteDos, for quasi_fermi_levels="dos"
    metadata: dict = field(default_factory=dict)

    @property
    def nspin(self) -> int:
        return self.eigenvalues_eV.shape[2]

    @property
    def spin_factor(self) -> int:
        """Electrons per band: 2 for ISPIN=1, 1 for ISPIN=2 (pymatgen's
        ``rspin``)."""
        return 3 - self.nspin

    @property
    def band_gap_eV(self) -> float:
        """The calculation's own gap, CBM minus VBM over its k-points."""
        _, vbm, cbm = _band_edges(self)
        return cbm - vbm


@dataclass
class BandOccupations:
    """Pump-off and pump-on occupations of every state, (nbands,
    nkpoints, nspin), plus the quasi-Fermi levels behind them and the
    carrier densities the pump-on occupations actually hold."""

    dark: np.ndarray
    light: np.ndarray
    valence: np.ndarray  # (nbands, nspin): True for valence bands
    vbm_eV: float
    cbm_eV: float  # after any scissor
    electron_quasi_fermi_eV: float | None  # None: no electrons in the conduction band
    hole_quasi_fermi_eV: float | None  # None: no holes in the valence band
    temperature_K: float
    carrier_density_cm3: float  # electrons requested
    realised_electron_density_cm3: float
    realised_hole_density_cm3: float
    method: str
    scissor_eV: float = 0.0
    hole_density_cm3: float | None = None  # holes requested; None means as many as electrons
    # With a dark Fermi level: the dark state's own carriers, which the
    # requested densities are an excess above. The realised densities are
    # totals.
    dark_fermi_level_eV: float | None = None
    dark_electron_density_cm3: float = 0.0
    dark_hole_density_cm3: float = 0.0


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def generate_tas_calculation(
    structure: Structure,
    output_dir: str | Path,
    kpoints: Kpoints,
    nbands: int | None = None,
    potcar_path: str | Path | None = None,
    nedos: int = 3000,
    cshift: float = 0.1,
    incar_settings: dict | None = None,
) -> dict:
    """Write the VASP inputs for a TAS ground-state calculation (``LOPTICS``
    + ``LVEL``, see ``inputs.tas_incar``) plus ``tas_manifest.yaml``. This
    has the same layout and return shape as ``optical.
    generate_optical_calculation``.

    Parameters
    ----------
    structure
        The relaxed **bulk** cell. A primitive cell is the usual choice:
        what matters here is a dense k-mesh, not a large cell.
    kpoints
        **Required, no Gamma-only default.** The photoexcited carriers sit
        within a few kT of the band edges, so the mesh has to resolve the
        band edges, and a TAS spectrum converges more slowly with it than
        the ground-state absorption does (module docstring, part 5).
    nbands, potcar_path
        As ``optical.generate_optical_calculation``. The same generous
        ``vasp_electrons.resolve_nbands`` default applies: eps1 comes from
        a Kramers-Kronig transform over every transition, so the empty
        bands matter here too.
    nedos, cshift, incar_settings
        Forwarded to ``inputs.tas_incar``.

    Returns
    -------
    dict with keys ``output_dir``, ``manifest_path``, ``incar`` and
    ``nbands`` (the value actually used).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nbands, recommended_nbands = resolve_nbands(
        structure, potcar_path, nbands, technique="a LOPTICS (TAS) calculation"
    )

    if is_single_gamma_kpoint(kpoints):
        warnings.warn(
            "generate_tas_calculation: kpoints is a single Gamma point "
            f"({kpoints.kpts[0]}). The photoexcited carriers live within a few "
            "kT of the band edges, so a TAS spectrum needs a k-mesh that "
            "resolves them; one k-point cannot. Converge against a denser "
            "mesh before trusting it (tas.py's module docstring, part 5).",
            stacklevel=2,
        )

    incar = tas_incar(nbands=nbands, nedos=nedos, cshift=cshift, user_incar_settings=incar_settings)
    Poscar(structure).write_file(output_dir / "POSCAR")
    incar.write_file(output_dir / "INCAR")
    kpoints.write_file(output_dir / "KPOINTS")
    if potcar_path is not None:
        copy_potcar_if_needed(potcar_path, output_dir / "POTCAR")

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.tas.generate_tas_calculation",
            "poscar_sha256": poscar_sha256(structure),
            "nbands": nbands,
            "nbands_recommended": recommended_nbands,
            "nedos": nedos,
            "cshift": cshift,
            "vasp_binary": vasp_binary_for(kpoints, incar),
        },
    }
    manifest_path = output_dir / "tas_manifest.yaml"
    import yaml

    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return {"output_dir": output_dir, "manifest_path": manifest_path, "incar": incar, "nbands": nbands}


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def parse_tas_calculation(
    root: str | Path,
    structure: Structure | None = None,
    *,
    vasprun_name: str | None = None,
    waveder_name: str = "WAVEDER",
    check_against_vasp: bool = True,
    metadata: dict | None = None,
    allow_unconverged: bool = False,
    allow_spin_polarised: bool = False,
) -> OpticalTransitions:
    """Read a completed LOPTICS calculation (``vasprun.xml`` +
    ``WAVEDER``) into ``OpticalTransitions``.

    Parameters
    ----------
    root
        The calculation directory: ``generate_tas_calculation``'s output,
        or any LOPTICS run. The manifest is optional, as for
        ``optical.parse_optical_calculation``.
    structure
        Checked against the manifest's POSCAR hash when both are there
        (best effort, a warning). The cell volume always comes from
        ``vasprun.xml`` itself.
    vasprun_name
        Default: ``vasprun.xml``, else ``vasprun.xml.gz``.
    check_against_vasp
        Rebuild the ground-state eps2 from the WAVEDER and compare it
        with VASP's own LOPTICS eps2 in ``vasprun.xml`` (module
        docstring, part 0). Raises if they differ by more than 1% of
        its maximum. The result is kept in
        ``metadata["dielectric_self_check"]``. Skipped, with a note, for
        tetrahedron smearing (ISMEAR <= -2), whose eps2 is not a smeared
        sum this can rebuild.
    allow_unconverged
        Read a run whose SCF stopped at NELM short of EDIFF anyway, with a
        warning, recorded in ``metadata["scf_convergence"]``. By default it
        is refused (``_convergence.py``): its matrix elements and
        occupations are those of an unfinished density. A two-stage run's
        ALGO = Exact, NELM = 1 stage passes, and its ``*.stage1`` ground
        state is checked.
    allow_spin_polarised
        Read an ISPIN = 2 run anyway, with a warning, recorded in
        ``metadata["spin_polarised"]``. By default it is refused: no
        spin-polarised WAVEDER has been checked against VASP here (module
        docstring, part 0). Keep ``check_against_vasp`` on with it.

    Raises
    ------
    FileNotFoundError
        No ``vasprun.xml``/``WAVEDER`` in ``root``.
    ValueError
        No LOPTICS dielectric function; a non-collinear calculation; a
        spin-polarised one without ``allow_spin_polarised``; a WAVEDER
        whose shape does not match the calculation; or a failed
        self-check.
    """
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.vasp.outputs import Vasprun

    root = Path(root)
    manifest_path = root / "tas_manifest.yaml"
    manifest = read_manifest(manifest_path, _MANIFEST_SCHEMA_VERSION, required=False)
    vasprun_path = _find_vasprun(root, vasprun_name)
    waveder_path = root / waveder_name
    if not waveder_path.exists():
        raise FileNotFoundError(
            f"{waveder_path} not found. LOPTICS=.TRUE. writes it next to "
            "vasprun.xml; TAS needs its matrix elements, which vasprun.xml "
            "does not contain."
        )

    with scf_gate(allow_unconverged) as gate:
        require_scf_converged([vasprun_path], "LOPTICS runs")
    vasprun = Vasprun(str(vasprun_path), parse_potcar_file=False, parse_projected_eigen=False)
    parameters = vasprun.parameters
    for tag in ("LNONCOLLINEAR", "LSORBIT"):
        if parameters.get(tag):
            raise ValueError(
                f"{vasprun_path}: {tag} is set. Non-collinear calculations are not "
                "supported: a spinor band holds one electron, not two, and the "
                "occupation model here assumes the collinear spin factor."
            )
    ispin = int(parameters.get("ISPIN", 1))
    spin_record = {}
    if ispin == 2:
        unvalidated = (
            "no spin-polarised WAVEDER has been compared with VASP's own eps2 by this "
            "package, so the order in which its two spin blocks are read is an assumption"
        )
        if not allow_spin_polarised:
            raise ValueError(
                f"{vasprun_path}: ISPIN = 2. A spin-polarised calculation is not read by default: "
                f"{unvalidated}. If the two channels are the same (a non-magnetic cell run with "
                "ISPIN = 2), rerun the LOPTICS step with ISPIN = 1. To read this one anyway, pass "
                "allow_spin_polarised=True (--allow-spin-polarised) and keep the self-check on: "
                "it is then the only evidence that the file was read correctly."
            )
        warnings.warn(
            f"{vasprun_path}: reading a spin-polarised (ISPIN = 2) LOPTICS run, which is not "
            f"validated: {unvalidated}."
            + ("" if check_against_vasp else " The self-check against VASP's eps2 is off as well, "
                                             "so nothing here checks the read."),
            stacklevel=2,
        )
        spin_record = {"spin_polarised": f"not validated: {unvalidated}; accepted with "
                                         "allow_spin_polarised=True"}
    if not vasprun.dielectric_data:
        raise ValueError(
            f"{vasprun_path} has no frequency-dependent dielectric function; "
            "this does not look like a LOPTICS=.TRUE. calculation."
        )

    spins = [Spin.up, Spin.down][:ispin]
    bands = np.stack([vasprun.eigenvalues[spin] for spin in spins], axis=-1)  # (nk, nb, 2, ns)
    eigenvalues = np.ascontiguousarray(np.moveaxis(bands[:, :, 0, :], 0, 1))  # (nb, nk, ns)
    occupations = np.ascontiguousarray(np.moveaxis(bands[:, :, 1, :], 0, 1))
    nbands, nkpoints = eigenvalues.shape[:2]
    kweights = np.asarray(vasprun.actual_kpoints_weights, dtype=float)
    kweights = kweights / kweights.sum()

    gamma_only = "gamma" in str(vasprun.generator.get("subversion", "")).lower()
    cder = _read_waveder(waveder_path, gamma_only)
    expected = (nbands, nkpoints, ispin)
    if (cder.shape[0], cder.shape[2], cder.shape[3]) != expected or cder.shape[1] > nbands:
        raise ValueError(
            f"{waveder_path} has shape {cder.shape[:4]} (bands, bands, k-points, spins), "
            f"which does not match {vasprun_path} ({nbands} bands, {nkpoints} k-points, "
            f"ISPIN={ispin}). Are the two files from the same calculation?"
        )
    matrix_elements = _isotropic_matrix_elements(cder, nbands)
    stored_bands = int(cder.shape[1])
    del cder

    energies = np.asarray(vasprun.dielectric[0], dtype=float)
    # pymatgen's DielectricFunctionCalculator takes the step from the grid's
    # second point; the same here, so the two grids are identical.
    energy_step = float(energies[1] - energies[0])
    nedos = len(energies)
    final_structure = vasprun.final_structure

    if structure is not None and manifest is not None:
        expected_hash = manifest["provenance"].get("poscar_sha256")
        if expected_hash is not None and poscar_sha256(structure) != expected_hash:
            warnings.warn(
                f"POSCAR hash of the supplied structure does not match the one "
                f"recorded in {manifest_path} -- make sure this is the same "
                "structure generate_tas_calculation was given (best-effort "
                "text-hash check, not a guarantee).",
                stacklevel=2,
            )

    transitions = OpticalTransitions(
        eigenvalues_eV=eigenvalues,
        occupations=occupations,
        kweights=kweights,
        matrix_elements=matrix_elements,
        efermi_eV=float(vasprun.efermi),
        volume_A3=float(final_structure.volume),
        energy_step_eV=energy_step,
        nedos=nedos,
        cshift_eV=float(parameters.get("CSHIFT", 0.1)),
        structure=final_structure,
        dos=vasprun.complete_dos,
        metadata={
            "technique": "tas",
            "vasp_version": vasprun.vasp_version,
            "vasprun_path": str(vasprun_path),
            "waveder_path": str(waveder_path),
            "tas_manifest_path": str(manifest_path) if manifest is not None else None,
            "nbands": nbands,
            "nkpoints": nkpoints,
            "ispin": ispin,
            "isym": parameters.get("ISYM"),
            "waveder_stored_bands": stored_bands,
            "calculation_ismear": parameters.get("ISMEAR"),
            "calculation_sigma_eV": parameters.get("SIGMA"),
            **spin_record,
            **gate.provenance(),
            **(metadata or {}),
        },
    )

    if check_against_vasp:
        check = _dielectric_self_check(transitions, vasprun, int(parameters.get("ISMEAR", 1)),
                                       float(parameters.get("SIGMA", 0.2)))
        transitions.metadata["dielectric_self_check"] = check
        if check["compared"] and check["max_relative_deviation_eps2"] > _SELF_CHECK_TOLERANCE:
            raise ValueError(
                f"{waveder_path}: the ground-state eps2 rebuilt from these matrix "
                f"elements differs from VASP's own LOPTICS eps2 in {vasprun_path} "
                f"by {check['max_relative_deviation_eps2']:.1%} of its maximum "
                f"(tolerance {_SELF_CHECK_TOLERANCE:.0%}). The WAVEDER is being "
                "misread (a format this reader does not know), or does not belong "
                "to this vasprun.xml. Every TAS spectrum built on it would be "
                "wrong by the same factor. Pass check_against_vasp=False only if "
                "you know why they differ."
            )
    return transitions


def _find_vasprun(root: Path, name: str | None) -> Path:
    candidates = [name] if name else ["vasprun.xml", "vasprun.xml.gz"]
    for candidate in candidates:
        path = root / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"No {' or '.join(candidates)} in {root}")


def _read_waveder(path: Path, gamma_only: bool) -> np.ndarray:
    """The WAVEDER's complex derivatives, (nbands, nstored, nkpoints, nspin, 3).

    Tries the data types in the order pymatgen's own ``DielectricFunction
    Calculator.from_directory`` does: the wider one first, because
    reading a narrow file as wide fails in the reshape, not silently.
    Built from ``cder_real``/``cder_imag`` rather than ``Waveder.cder``,
    which warns on a non-square (no-LVEL) file. That case is handled
    below, so the warning would only be noise.
    """
    from pymatgen.io.vasp.outputs import Waveder

    dtypes = ("float64", "float32") if gamma_only else ("complex128", "complex64")
    for dtype in dtypes:
        try:
            waveder = Waveder.from_binary(str(path), data_type=dtype)
        except ValueError as exc:
            if "reshape" in str(exc):
                continue
            raise
        return waveder.cder_real + 1j * waveder.cder_imag
    raise ValueError(f"{path} could not be read as any of {dtypes}")


def _isotropic_matrix_elements(cder: np.ndarray, nbands: int) -> np.ndarray:
    """|cder|^2 summed over x, y, z and divided by 3, on the full nbands x
    nbands block.

    A WAVEDER written without LVEL stores only the first ``nstored``
    bands on its second axis. The derivative matrix is Hermitian (module
    docstring, part 0), so the transposed block fills in every pair
    touching those bands. Pairs outside both blocks stay NaN, so that
    using one raises instead of silently reading as zero.
    """
    block = np.sum(np.abs(cder.astype(np.complex128, copy=False)) ** 2, axis=-1) / 3.0
    stored = cder.shape[1]
    if stored == nbands:
        return block
    full = np.full((nbands, nbands) + block.shape[2:], np.nan)
    full[:, :stored] = block
    full[:stored, :] = np.swapaxes(block, 0, 1)
    return full


def _dielectric_self_check(transitions: OpticalTransitions, vasprun, ismear: int, sigma: float) -> dict:
    """The ground-state eps2 rebuilt from the WAVEDER, against VASP's own
    (module docstring, part 0). This uses the calculation's own
    occupations, ISMEAR, SIGMA and CSHIFT: that is what VASP's LOPTICS
    used."""
    if ismear < -1:
        return {
            "compared": False,
            "reason": f"ISMEAR={ismear}: VASP's tetrahedron-method eps2 is not a smeared sum "
                      "that can be rebuilt from the WAVEDER",
        }
    t = transitions
    x0, weights = _ground_state_transitions(t, t.eigenvalues_eV, t.occupations)
    grid = np.arange(t.nedos) * t.energy_step_eV
    eps2 = _smeared_deltas(x0, weights, np.zeros(x0.size, dtype=np.int64), 1, t.nedos,
                           t.energy_step_eV, sigma, ismear)[0] * _eps2_prefactor(t.volume_A3)
    eps = _kramers_kronig(eps2, t.energy_step_eV, t.cshift_eV)[0]
    energies, real, imag = (np.asarray(a, dtype=float) for a in vasprun.dielectric)
    reference_eps2 = np.interp(grid, energies, imag[:, :3].mean(axis=1))
    reference_eps1 = np.interp(grid, energies, real[:, :3].mean(axis=1))
    scale2 = float(np.max(np.abs(reference_eps2))) or 1.0
    scale1 = float(np.max(np.abs(reference_eps1 - 1.0))) or 1.0
    return {
        "compared": True,
        "max_relative_deviation_eps2": float(np.max(np.abs(eps.imag - reference_eps2)) / scale2),
        "max_relative_deviation_eps1": float(np.max(np.abs(1.0 + eps.real - reference_eps1)) / scale1),
        "tolerance": _SELF_CHECK_TOLERANCE,
        "sigma_eV": sigma,
        "ismear": ismear,
    }


# ---------------------------------------------------------------------------
# Occupations
# ---------------------------------------------------------------------------


def band_occupations(
    transitions: OpticalTransitions,
    temperature: float,
    carrier_density: float,
    *,
    hole_density: float | None = None,
    dark_fermi_level: float | None = None,
    quasi_fermi_levels: str = "eigenvalues",
    band_gap: float | None = None,
) -> BandOccupations:
    """Pump-off and pump-on occupations at ``temperature`` (K), with
    ``carrier_density`` (cm^-3) electrons in the conduction band and, unless
    ``hole_density`` says otherwise, as many holes in the valence band.

    ``dark_fermi_level`` (eV above the VBM, inside the gap) gives the dark
    state background carriers. The pump-off occupations are then
    Fermi-Dirac at that level, not a full valence band and an empty
    conduction band, and the two densities are the pump's *excess* above
    the dark n_0 and p_0. An excess may be negative, down to -n_0 or -p_0,
    which is a defect taking background carriers (srh.py's module
    docstring, part 3). It needs ``quasi_fermi_levels="eigenvalues"``.

    ``hole_density`` is for when the two differ: after defects have taken
    some of one kind (``defect_transient_absorption``, module docstring part
    6). Either density may be zero, which leaves that band manifold as it is
    in the dark: there is no quasi-Fermi level to solve for, and its
    metadata entry is ``None``.

    ``quasi_fermi_levels``: ``"eigenvalues"`` (default) solves both levels
    so that the occupations of the calculation's own k-point states hold
    exactly the requested densities. ``"dos"`` is PyTASER's route: pymatgen's
    ``FermiDos`` on the smeared DOS in vasprun.xml. It warns when the
    resulting occupations hold a density more than 10% away from the one
    requested; see the module docstring, part 2(a).
    """
    electrons = float(carrier_density)
    holes = electrons if hole_density is None else float(hole_density)
    if temperature <= 0:
        raise ValueError(f"temperature must be positive (K), got {temperature}")
    if dark_fermi_level is None and (electrons < 0 or holes < 0):
        raise ValueError(
            f"carrier densities must be non-negative (cm^-3), got electrons={electrons}, holes={holes}"
        )
    if quasi_fermi_levels not in ("eigenvalues", "dos"):
        raise ValueError(f"quasi_fermi_levels must be 'eigenvalues' or 'dos', got {quasi_fermi_levels!r}")
    if dark_fermi_level is not None and quasi_fermi_levels != "eigenvalues":
        raise ValueError(
            "dark_fermi_level needs quasi_fermi_levels='eigenvalues': the dark densities are "
            "counted on the k-point states, and the pump-on levels have to be solved on the "
            "same states for the excess over them to mean anything"
        )

    valence, vbm, _ = _band_edges(transitions)
    eigenvalues, scissor = _scissored(transitions, valence, band_gap)
    conduction = ~valence
    states_c = conduction[:, None, :] & np.ones(eigenvalues.shape, dtype=bool)
    states_v = ~states_c
    weights = np.broadcast_to(transitions.kweights[None, :, None], eigenvalues.shape)
    prefactor = transitions.spin_factor / (transitions.volume_A3 * 1e-24)
    kT = _boltzmann_eV_per_K() * temperature

    if dark_fermi_level is None:
        dark = np.where(states_v, 1.0, 0.0)
        n0 = p0 = 0.0
    else:
        gap = float(eigenvalues[states_c].min() - eigenvalues[states_v].max())
        if not 0.0 < dark_fermi_level < gap:
            raise ValueError(
                f"dark_fermi_level {dark_fermi_level:g} eV is not inside the gap (0 to "
                f"{gap:.3f} eV above the VBM{', after the scissor' if scissor else ''}, on "
                "this calculation's energy scale)"
            )
        dark = _fermi(eigenvalues, vbm + dark_fermi_level, kT)
        n0, p0 = _carrier_densities(eigenvalues, states_c, weights, prefactor, kT,
                                    vbm + dark_fermi_level, vbm + dark_fermi_level)
    if n0 + electrons < 0 or p0 + holes < 0:
        raise ValueError(
            f"The pump's excess (electrons {electrons:.3g}, holes {holes:.3g} cm^-3) takes more "
            f"carriers than the dark state holds (n_0 = {n0:.3g}, p_0 = {p0:.3g})"
        )
    electrons_requested, holes_requested = electrons, holes
    electrons, holes = n0 + electrons, p0 + holes  # the totals the light state holds

    mu_e = mu_h = None
    if quasi_fermi_levels == "eigenvalues":
        if electrons > 0:
            mu_e = _quasi_fermi_level(eigenvalues[states_c], weights[states_c], electrons,
                                      prefactor, kT, carrier="electron")
        if holes > 0:
            mu_h = _quasi_fermi_level(eigenvalues[states_v], weights[states_v], holes,
                                      prefactor, kT, carrier="hole")
    else:
        if transitions.dos is None:
            raise ValueError("quasi_fermi_levels='dos' needs the DOS parsed from vasprun.xml")
        from pymatgen.electronic_structure.dos import FermiDos

        fermi_dos = FermiDos(transitions.dos)
        # The DOS is not scissored; the electron level moves with the
        # conduction band it sits under.
        if electrons > 0:
            mu_e = float(fermi_dos.get_fermi(-electrons, temperature)) + scissor
        if holes > 0:
            mu_h = float(fermi_dos.get_fermi(holes, temperature))

    light_valence = 1.0 if mu_h is None else _fermi(eigenvalues, mu_h, kT)
    light_conduction = 0.0 if mu_e is None else _fermi(eigenvalues, mu_e, kT)
    light = np.where(states_v, light_valence, light_conduction)
    n_real, p_real = _carrier_densities(eigenvalues, states_c, weights, prefactor, kT, mu_e, mu_h)

    if quasi_fermi_levels == "dos":
        for carrier, requested, realised in (("electron", electrons, n_real), ("hole", holes, p_real)):
            if requested > 0 and abs(realised / requested - 1.0) > 0.1:
                warnings.warn(
                    f"quasi_fermi_levels='dos': the pump-on occupations of the "
                    f"calculation's k-point states hold a {carrier} density of "
                    f"{realised:.3g} cm^-3, not the {requested:.3g} requested "
                    f"({realised / requested:.2g}x). The quasi-Fermi level "
                    "was solved on the smeared DOS, not on the states it is "
                    "applied to (tas.py's module docstring, part 2a); "
                    "quasi_fermi_levels='eigenvalues' holds the requested density "
                    "exactly.",
                    stacklevel=2,
                )

    return BandOccupations(
        dark=dark,
        light=light,
        valence=valence,
        vbm_eV=vbm,
        cbm_eV=float(eigenvalues[states_c].min()),
        electron_quasi_fermi_eV=mu_e,
        hole_quasi_fermi_eV=mu_h,
        temperature_K=float(temperature),
        carrier_density_cm3=electrons_requested,
        realised_electron_density_cm3=n_real,
        realised_hole_density_cm3=p_real,
        method=quasi_fermi_levels,
        scissor_eV=scissor,
        hole_density_cm3=holes_requested,
        dark_fermi_level_eV=dark_fermi_level,
        dark_electron_density_cm3=n0,
        dark_hole_density_cm3=p0,
    )


def _carrier_densities(eigenvalues: np.ndarray, states_c: np.ndarray, weights: np.ndarray, prefactor: float,
                       kT: float, mu_e: float | None, mu_h: float | None) -> tuple[float, float]:
    """``(n, p)``, cm^-3: the electrons in the conduction states filled to
    ``mu_e``, and the holes in the valence states emptied to ``mu_h`` (None:
    none of that kind). A hole's occupancy 1 - f is evaluated as itself,
    not as a difference from 1, which would round a minority density of
    1e-17 per state to nothing."""
    from scipy.special import expit

    n = 0.0 if mu_e is None else prefactor * float(
        np.sum(weights[states_c] * expit((mu_e - eigenvalues[states_c]) / kT)))
    p = 0.0 if mu_h is None else prefactor * float(
        np.sum(weights[~states_c] * expit((eigenvalues[~states_c] - mu_h) / kT)))
    return n, p


def _band_edges(transitions: OpticalTransitions) -> tuple[np.ndarray, float, float]:
    """``(valence, vbm, cbm)``: which bands are valence bands, (nbands,
    nspin), and the ground state's band edges. Raises unless the
    calculation's own occupations leave a clean gap."""
    eigenvalues, occupations = transitions.eigenvalues_eV, transitions.occupations
    occupied = occupations > 0.5
    if occupied.all() or not occupied.any():
        raise ValueError(
            "Every state in the calculation is occupied, or none is -- there "
            "is no gap to pump across."
        )
    vbm = float(eigenvalues[occupied].max())
    cbm = float(eigenvalues[~occupied].min())
    if cbm <= vbm:
        raise ValueError(
            f"No band gap: the highest occupied state ({vbm:.4f} eV) is not below "
            f"the lowest empty one ({cbm:.4f} eV). TAS here needs a gapped ground "
            "state (a semiconductor or insulator). Metals and partially occupied "
            "bands, including open-shell defect levels, are not supported."
        )
    midgap = 0.5 * (vbm + cbm)
    valence = np.all(eigenvalues < midgap, axis=1)
    conduction = np.all(eigenvalues > midgap, axis=1)
    if not np.all(valence | conduction):
        band, spin = np.argwhere(~(valence | conduction))[0]
        raise ValueError(
            f"Band {band + 1} (spin channel {spin + 1}) crosses mid-gap "
            f"({midgap:.4f} eV) somewhere in the Brillouin zone, so it is "
            "neither a valence nor a conduction band."
        )
    for spin in range(valence.shape[1]):
        n_valence = int(valence[:, spin].sum())
        if not valence[:n_valence, spin].all():
            raise ValueError(f"The valence bands of spin channel {spin + 1} are not the lowest bands")
    fractional = float(np.max(np.minimum(occupations, 1.0 - occupations)))
    if fractional > 0.01:
        warnings.warn(
            f"The ground-state calculation has fractional occupations (up to "
            f"{fractional:.2g}), from smearing across a small gap. The pump-off "
            "state here is the idealised full-valence/empty-conduction one.",
            stacklevel=3,
        )
    return valence, vbm, cbm


def _scissored(
    transitions: OpticalTransitions, valence: np.ndarray, band_gap: float | None
) -> tuple[np.ndarray, float]:
    """Band energies with every conduction band shifted so the gap is
    ``band_gap`` (module docstring, part 4), and the shift applied."""
    eigenvalues = transitions.eigenvalues_eV
    if band_gap is None:
        return eigenvalues, 0.0
    if band_gap <= 0:
        raise ValueError(f"band_gap must be positive (eV), got {band_gap}")
    conduction = np.broadcast_to(~valence[:, None, :], eigenvalues.shape)
    gap = float(eigenvalues[conduction].min() - eigenvalues[~conduction].max())
    scissor = float(band_gap) - gap
    return np.where(conduction, eigenvalues + scissor, eigenvalues), scissor


def _boltzmann_eV_per_K() -> float:
    from scipy.constants import physical_constants

    # The constant pymatgen's f0 (and so PyTASER) uses.
    return physical_constants["Boltzmann constant in eV/K"][0]


def _fermi(energies: np.ndarray, mu: float, kT: float) -> np.ndarray:
    """Fermi-Dirac occupation, pymatgen's ``f0`` without its overflow for
    states far from ``mu``."""
    from scipy.special import expit

    return expit((mu - energies) / kT)


def _quasi_fermi_level(
    energies: np.ndarray,
    weights: np.ndarray,
    density: float,
    prefactor: float,
    kT: float,
    *,
    carrier: str,
) -> float:
    """The level at which ``prefactor * sum(weights * occupancy)`` equals
    ``density``. The occupancy is f for electrons and 1 - f for holes.

    Solved in log space, where the density is smooth and monotonic
    across the whole bracket. In linear space it spans hundreds of orders
    of magnitude, and a root-finder stalls in the flat part.
    """
    from scipy.optimize import brentq
    from scipy.special import logsumexp

    sign = 1.0 if carrier == "electron" else -1.0
    target = np.log(density / prefactor)

    def excess(mu: float) -> float:
        x = sign * (mu - energies) / kT
        return float(logsumexp(-np.logaddexp(0.0, -x), b=weights)) - target

    # A density d sits about kT ln(capacity / d) beyond its band edge, so
    # the bracket reaches that far out for the tiny minority densities of a
    # dark Fermi level, not only for pump densities.
    capacity = prefactor * float(np.sum(weights))
    pad = kT * (200.0 + max(0.0, float(np.log(capacity) - np.log(density)))) + 1.0
    lo, hi = float(energies.min()) - pad, float(energies.max()) + pad
    if not excess(lo) * excess(hi) < 0:
        band = "conduction" if carrier == "electron" else "valence"
        raise ValueError(
            f"A {carrier} density of {density:.3g} cm^-3 does not fit in the "
            f"calculation's {band} bands ({capacity:.3g} cm^-3 of states in "
            "total)."
        )
    return float(brentq(excess, lo, hi, xtol=1e-12, maxiter=500))


# ---------------------------------------------------------------------------
# The spectrum
# ---------------------------------------------------------------------------


def transient_absorption(
    transitions: OpticalTransitions,
    temperature: float,
    carrier_density: float,
    *,
    hole_density: float | None = None,
    dark_fermi_level: float | None = None,
    sigma: float = 0.1,
    cshift: float | None = None,
    band_gap: float | None = None,
    energy_range: tuple[float, float] = (0.0, 5.0),
    quasi_fermi_levels: str = "eigenvalues",
    band_window_eV: float | None = None,
    band_pair_cutoff: float = 0.01,
    metadata: dict | None = None,
) -> Spectrum:
    """The TAS spectrum Delta alpha(E) = alpha(pump on) - alpha(pump off),
    in cm^-1 (module docstring, parts 1-3).

    Parameters
    ----------
    transitions
        From ``parse_tas_calculation``.
    temperature, carrier_density, hole_density, dark_fermi_level
        The pump-on state: K, then electrons per cm^3 and, unless
        ``hole_density`` differs, as many holes. With ``dark_fermi_level``
        the dark state has background carriers, and the densities are the
        pump's excess over them (see ``band_occupations``). The
        pump-probe delay enters only through the carrier density.
    sigma
        Gaussian width (eV) of every transition, in VASP's SIGMA
        convention (FWHM = 1.665 sigma). Default 0.1, PyTASER's default.
        It is independent of the calculation's own SIGMA.
    cshift
        Kramers-Kronig complex shift (eV). Default: the calculation's
        CSHIFT.
    band_gap
        Scissor every conduction band so the gap is this (eV), before
        anything is computed (module docstring, part 4).
    energy_range
        Photon energies (eV) kept in the returned Spectrum. The
        calculation itself always runs on VASP's full LOPTICS grid,
        because the Kramers-Kronig transform needs all of it.
    quasi_fermi_levels
        ``"eigenvalues"`` (default) or ``"dos"`` (PyTASER's route); see
        ``band_occupations``.
    band_window_eV
        Keep only bands within this of E_F (for any k-point), as
        PyTASER's +/-max(6 eV, energy_max) does. Default: every band.
    band_pair_cutoff
        Band pairs whose largest |Delta alpha| in ``energy_range`` falls
        below this fraction of the total's are summed into
        ``metadata["other_band_pairs_cm-1"]``, not listed one by one.

    Returns
    -------
    ``Spectrum(kind="tas", units="eV", is_stick=False)`` of Delta alpha in
    cm^-1. Negative means bleach or stimulated emission; positive means
    photoinduced absorption. ``metadata`` holds ``alpha_dark_cm-1`` and
    ``alpha_light_cm-1`` on the same energies, ``components_cm-1`` (the
    four channels), ``band_pairs``, the quasi-Fermi levels, and the
    carrier densities actually realised: totals, over the dark n_0 and p_0
    it also records.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive (eV), got {sigma}")
    emin, emax = (float(e) for e in energy_range)
    if not emin < emax:
        raise ValueError(f"energy_range must be (min, max) with min < max, got {energy_range}")
    if not 0.0 <= band_pair_cutoff < 1.0:
        raise ValueError(f"band_pair_cutoff must be in [0, 1), got {band_pair_cutoff}")

    t = transitions
    occ = band_occupations(t, temperature, carrier_density, hole_density=hole_density,
                           dark_fermi_level=dark_fermi_level,
                           quasi_fermi_levels=quasi_fermi_levels, band_gap=band_gap)
    eigenvalues, _ = _scissored(t, occ.valence, band_gap)
    in_window = _band_window(eigenvalues, t.efermi_eV, band_window_eV)
    cshift = t.cshift_eV if cshift is None else float(cshift)
    step, nedos = t.energy_step_eV, t.nedos
    grid = np.arange(nedos) * step
    prefactor = _eps2_prefactor(t.volume_A3)

    x0, weights = _ground_state_transitions(t, eigenvalues, occ.dark, in_window)
    eps2_dark = _smeared_deltas(x0, weights, np.zeros(x0.size, dtype=np.int64), 1,
                                nedos, step, sigma)[0] * prefactor
    x0, weights, group_ids, groups = _pump_induced_transitions(t, eigenvalues, occ, in_window)
    d_eps2 = _smeared_deltas(x0, weights, group_ids, len(groups), nedos, step, sigma) * prefactor

    eps_dark = 1.0 + _kramers_kronig(eps2_dark, step, cshift)[0]
    d_eps = _kramers_kronig(d_eps2, step, cshift) if groups else np.zeros((0, nedos), complex)
    eps_light = eps_dark + d_eps.sum(axis=0)
    alpha_dark = _signed_alpha(eps_dark, grid)
    alpha_light = _signed_alpha(eps_light, grid)
    delta = alpha_light - alpha_dark
    # Exact, not first order (module docstring, part 3): one shared denominator.
    shares = (4.0 * np.pi * grid / _HC_EV_CM) * (d_eps / (np.sqrt(eps_light) + np.sqrt(eps_dark))).imag

    keep = (grid >= emin) & (grid <= emax)
    if not keep.any():
        raise ValueError(
            f"energy_range {energy_range} holds no point of the LOPTICS grid "
            f"(0 to {grid[-1]:.2f} eV, step {step:.4g} eV)"
        )
    components = {channel: np.zeros(int(keep.sum())) for channel in CHANNELS}
    pairs: dict[tuple[int, int, int], np.ndarray] = {}
    for (spin, initial, final, channel), contribution in zip(groups, shares):
        components[channel] += contribution[keep]
        key = (spin, initial, final)
        pairs[key] = pairs.get(key, 0.0) + contribution[keep]

    scale = float(np.max(np.abs(delta[keep]))) or 1.0
    band_pairs, other = _select_band_pairs(pairs, occ.valence, band_pair_cutoff * scale)

    md = {
        **t.metadata,
        "technique": "tas",
        "quantity": "transient_absorption",
        "intensity_units": "cm^-1",
        "sign_convention": "alpha(pump on) - alpha(pump off): negative = bleach or "
                           "stimulated emission, positive = photoinduced absorption",
        "temperature_K": occ.temperature_K,
        "carrier_density_cm-3": occ.carrier_density_cm3,
        "hole_density_cm-3": occ.hole_density_cm3,
        "dark_fermi_level_eV": occ.dark_fermi_level_eV,
        "dark_electron_density_cm-3": occ.dark_electron_density_cm3,
        "dark_hole_density_cm-3": occ.dark_hole_density_cm3,
        "realised_electron_density_cm-3": occ.realised_electron_density_cm3,
        "realised_hole_density_cm-3": occ.realised_hole_density_cm3,
        "quasi_fermi_levels": occ.method,
        "electron_quasi_fermi_eV": occ.electron_quasi_fermi_eV,
        "hole_quasi_fermi_eV": occ.hole_quasi_fermi_eV,
        # None where there are no carriers of that kind to have a level.
        "electron_quasi_fermi_minus_cbm_eV": (
            None if occ.electron_quasi_fermi_eV is None else occ.electron_quasi_fermi_eV - occ.cbm_eV
        ),
        "vbm_minus_hole_quasi_fermi_eV": (
            None if occ.hole_quasi_fermi_eV is None else occ.vbm_eV - occ.hole_quasi_fermi_eV
        ),
        "band_gap_eV": occ.cbm_eV - occ.vbm_eV,
        "scissor_eV": occ.scissor_eV,
        "sigma_eV": float(sigma),
        "cshift_eV": cshift,
        "band_window_eV": band_window_eV,
        "alpha_dark_cm-1": alpha_dark[keep],
        "alpha_light_cm-1": alpha_light[keep],
        "components_cm-1": components,
        "band_pairs": band_pairs,
        "other_band_pairs_cm-1": other,
        **(metadata or {}),
    }
    return Spectrum(positions=grid[keep], intensities=delta[keep], kind="tas", units="eV",
                    is_stick=False, metadata=md)


def _band_window(eigenvalues: np.ndarray, efermi: float, window: float | None) -> np.ndarray:
    """Bands kept: all, or (as PyTASER) the contiguous range from the lowest
    band with any state above E_F - window to the highest with any below
    E_F + window."""
    nbands = eigenvalues.shape[0]
    if window is None:
        return np.ones(nbands, dtype=bool)
    shifted = eigenvalues - efermi
    lowest = int(np.min(np.nonzero(shifted > -window)[0]))
    highest = int(np.max(np.nonzero(shifted < window)[0]))
    keep = np.zeros(nbands, dtype=bool)
    keep[lowest:highest + 1] = True
    return keep


def _eps2_prefactor(volume_A3: float) -> float:
    from pymatgen.io.vasp.optics import edeps

    # VASP's EDEPS * pi / volume: pymatgen's get_epsilon scaling.
    return edeps * np.pi / volume_A3


def _ground_state_transitions(
    t: OpticalTransitions,
    eigenvalues: np.ndarray,
    occupations: np.ndarray,
    bands: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(energies, weights)`` of every upward transition, weighted by
    ``occupations`` (f_i - f_f): the idealised pump-off state, or the
    calculation's own occupations (the self-check)."""
    nbands = eigenvalues.shape[0]
    bands = np.ones(nbands, dtype=bool) if bands is None else bands
    energies, weights = [], []
    for spin in range(eigenvalues.shape[2]):
        for i, f in _pair_chunks(nbands):
            use = bands[i] & bands[f]
            i, f = i[use], f[use]
            factor = occupations[i, :, spin] - occupations[f, :, spin]
            delta_e = eigenvalues[f, :, spin] - eigenvalues[i, :, spin]
            select = (delta_e > 0) & (factor > 1e-8)
            if not select.any():
                continue
            m2 = t.matrix_elements[i, f, :, spin]
            _require_stored(m2, select, i, f, t)
            energies.append(delta_e[select])
            weights.append((m2 * factor * t.spin_factor * t.kweights[None, :])[select])
    if not energies:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(energies), np.concatenate(weights)


def _pump_induced_transitions(
    t: OpticalTransitions,
    eigenvalues: np.ndarray,
    occ: BandOccupations,
    bands: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, int, str]]]:
    """Every transition whose occupation factor the pump changes, split into
    the channels of the module docstring, part 3. Each (spin, initial,
    final, channel) is its own group, so the band-pair and channel sums
    are both exact sums of groups."""
    changed = np.max(np.abs(occ.light - occ.dark), axis=1) > _OCCUPATION_CHANGE_TOLERANCE
    energies, weights, group_ids = [], [], []
    groups: list[tuple[int, int, int, str]] = []
    for spin in range(eigenvalues.shape[2]):
        valence = occ.valence[:, spin]
        for i, f in _pair_chunks(eigenvalues.shape[0]):
            use = bands[i] & bands[f] & (changed[i, spin] | changed[f, spin])
            i, f = i[use], f[use]
            if i.size == 0:
                continue
            fi_l, ff_l = occ.light[i, :, spin], occ.light[f, :, spin]
            fi_d, ff_d = occ.dark[i, :, spin], occ.dark[f, :, spin]
            delta_e = eigenvalues[f, :, spin] - eigenvalues[i, :, spin]
            m2 = t.matrix_elements[i, f, :, spin]
            base = m2 * t.spin_factor * t.kweights[None, :]
            interband = valence[i] & ~valence[f]
            net = (fi_l - ff_l) - (fi_d - ff_d)
            parts = (
                ("bleach", fi_l * (1.0 - ff_l) - fi_d * (1.0 - ff_d), interband),
                ("stimulated_emission", -((1.0 - fi_l) * ff_l - (1.0 - fi_d) * ff_d), interband),
                ("hole_absorption", net, valence[i] & valence[f]),
                ("electron_absorption", net, ~valence[i] & ~valence[f]),
            )
            for channel, factor, pair_mask in parts:
                select = pair_mask[:, None] & (delta_e > 0) & (factor != 0.0)
                rows = np.nonzero(select.any(axis=1))[0]
                if rows.size == 0:
                    continue
                _require_stored(m2, select, i, f, t)
                first = len(groups)
                groups.extend((spin, int(i[r]), int(f[r]), channel) for r in rows)
                ids = np.full(i.size, -1, dtype=np.int64)
                ids[rows] = np.arange(first, first + rows.size)
                energies.append(delta_e[select])
                weights.append((base * factor)[select])
                group_ids.append(np.broadcast_to(ids[:, None], select.shape)[select])
    if not energies:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), groups
    return np.concatenate(energies), np.concatenate(weights), np.concatenate(group_ids), groups


def _pair_chunks(nbands: int):
    """All (i, f) band pairs with i < f, in chunks."""
    i_all, f_all = np.triu_indices(nbands, 1)
    for start in range(0, i_all.size, _PAIR_CHUNK):
        yield i_all[start:start + _PAIR_CHUNK], f_all[start:start + _PAIR_CHUNK]


def _require_stored(m2: np.ndarray, select: np.ndarray, i: np.ndarray, f: np.ndarray,
                    t: OpticalTransitions) -> None:
    missing = select & np.isnan(m2)
    if missing.any():
        row = int(np.nonzero(missing.any(axis=1))[0][0])
        stored = t.metadata.get("waveder_stored_bands")
        raise ValueError(
            f"The transition between bands {i[row] + 1} and {f[row] + 1} is needed, "
            f"but the WAVEDER holds derivatives for pairs touching bands 1-{stored} "
            "only (a calculation without LVEL=.TRUE.). The pump changes "
            "occupations beyond that block, so rerun with LVEL=.TRUE. "
            "(inputs.tas_incar sets it)."
        )


def _smeared_deltas(
    x0: np.ndarray,
    weights: np.ndarray,
    group_ids: np.ndarray,
    n_groups: int,
    nedos: int,
    step: float,
    sigma: float,
    ismear: int = 0,
) -> np.ndarray:
    """``out[g]`` = the sum, over transitions m in group g, of ``weights[m] *
    pymatgen.io.vasp.optics.get_delta(x0[m], sigma, nedos, step, ismear)``.

    That is VASP's ``SLOT``: the step function evaluated at bin edges and
    differenced, so every transition inside the grid deposits exactly its
    weight however narrow ``sigma`` is. The numbers are the same as
    get_delta's, but get_delta evaluates the step function on the whole
    grid for every transition. Further than ``reach`` widths from a
    transition that step is exactly 0 or 1 in float64, so its differences
    are exactly zero. Only a fixed window of bins around each transition
    is evaluated, which is what makes 1e6 transitions (a dense bulk mesh)
    cheap.
    """
    from pymatgen.io.vasp.optics import step_func

    out = np.zeros(n_groups * nedos)
    if x0.size == 0 or n_groups == 0:
        return out.reshape(n_groups, nedos)
    reach = 40.0 if ismear == -1 else 6.0  # Fermi smearing has long tails
    edges = np.arange(nedos) * step + step / 2.0  # where get_delta evaluates the step
    width = int(np.floor(2.0 * reach * sigma / step)) + 2
    offsets = np.arange(-1, width)
    chunk = max(1, 2_000_000 // (width + 1))
    for start in range(0, x0.size, chunk):
        xc = x0[start:start + chunk]
        wc = weights[start:start + chunk]
        gc = group_ids[start:start + chunk]
        lowest = np.searchsorted(edges, xc - reach * sigma, side="left")
        columns = lowest[:, None] + offsets[None, :]
        u = (edges[np.clip(columns, 0, nedos - 1)] - xc[:, None]) / sigma
        # Flattened: pymatgen's Methfessel-Paxton step only takes a 1-D array.
        values = step_func(u.ravel(), ismear).reshape(u.shape)
        values[columns < 0] = 0.0
        deltas = (values[:, 1:] - values[:, :-1]) / step
        bins = columns[:, 1:]
        valid = (bins >= 1) & (bins < nedos)  # get_delta leaves bin 0 at zero
        flat = (gc[:, None] * nedos + bins)[valid]
        out += np.bincount(flat, weights=(deltas * wc[:, None])[valid], minlength=n_groups * nedos)
    return out.reshape(n_groups, nedos)


def _kramers_kronig(eps2: np.ndarray, step: float, cshift: float) -> np.ndarray:
    """``pymatgen.io.vasp.optics.kramers_kronig`` (VASP's transform, with
    its CSHIFT and its grid) applied to each row of a real ``eps2``. It is
    written as one kernel so that a whole stack of rows, one per band
    pair, costs one matrix product. The output is complex: the real part
    is eps1 - 1, and the imaginary part is eps2 broadened by CSHIFT.

    The grid is pymatgen's ``linspace(0, step * nedos, nedos)``. That
    includes the endpoint, unlike the eps2 grid's ``j * step``: pymatgen's
    (and, by its docstring, VASP's) own convention, reproduced rather than
    corrected.
    """
    eps2 = np.atleast_2d(eps2)
    nedos = eps2.shape[-1]
    grid = np.linspace(0.0, step * nedos, nedos)
    out = np.empty(eps2.shape, dtype=complex)
    for start in range(0, nedos, 256):
        rows = grid[start:start + 256, None]
        kernel = -(step / np.pi) * (
            1.0 / (rows - grid[None, :] + 1j * cshift) - 1.0 / (rows + grid[None, :] + 1j * cshift)
        )
        out[:, start:start + 256] = eps2 @ kernel.T
    return out


def _band_label(relative: int) -> str:
    """Band index relative to the VBM band: 0 is "VB", -1 is "VB-1", 1 is
    "CB", 2 is "CB+1"."""
    if relative <= 0:
        return "VB" if relative == 0 else f"VB{relative}"
    return "CB" if relative == 1 else f"CB+{relative - 1}"


def _select_band_pairs(
    pairs: dict[tuple[int, int, int], np.ndarray], valence: np.ndarray, threshold: float
) -> tuple[list[dict], np.ndarray | None]:
    """Band pairs at or above ``threshold`` (cm^-1, largest |Delta alpha| in the
    window), largest first. The rest are summed into one array."""
    listed, other = [], None
    nspin = valence.shape[1]
    for (spin, initial, final), values in sorted(pairs.items(), key=lambda kv: -np.max(np.abs(kv[1]))):
        peak = float(np.max(np.abs(values)))
        if peak < threshold:
            other = values if other is None else other + values
            continue
        top = int(valence[:, spin].sum()) - 1
        label = f"{_band_label(initial - top)}->{_band_label(final - top)}"
        if nspin == 2:
            label += " (up)" if spin == 0 else " (down)"
        listed.append({
            "label": label,
            "bands": [initial - top, final - top],  # PyTASER's (i - vbm, f - vbm) key
            "spin": None if nspin == 1 else ("up" if spin == 0 else "down"),
            "max_abs_delta_alpha_cm-1": peak,
            "delta_alpha_cm-1": values,
        })
    return listed, other


# ---------------------------------------------------------------------------
# Defects: the dilute-limit superposition (module docstring, part 6)
# ---------------------------------------------------------------------------


def _charge_label(charge: int) -> str:
    """"0", "+1", "-2": a charge state as the metadata and legends spell it."""
    return "0" if charge == 0 else f"{charge:+d}"


def _pump_populations(dark_charge: int | None, light_populations: dict) -> dict[int, float]:
    """``light_populations`` as fractions summing to 1, with a single dark
    state given the remainder when it is not named. Against a dark
    distribution (``dark_charge`` None) there is no one state to give it
    to, so every state has to be named."""
    populations = {int(q): float(f) for q, f in light_populations.items()}
    if any(f < 0 for f in populations.values()):
        raise ValueError(f"light_populations are fractions of the defects, so non-negative; got {light_populations}")
    if dark_charge is not None and dark_charge not in populations:
        rest = 1.0 - sum(populations.values())
        if rest < -1e-9:
            raise ValueError(f"light_populations sum to {1.0 - rest:g}, more than all the defects")
        populations[dark_charge] = max(rest, 0.0)
    total = sum(populations.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            f"light_populations must sum to 1 (fractions of the defects), got {total:g}"
            + ("; against a dark distribution no state takes the remainder, so name them all"
               if dark_charge is None else "")
        )
    return populations


def _dark_state(dark_charge, dark_fermi_level: float | None) -> tuple[int | None, dict[int, float]]:
    """``(single, fractions)``: the dark charge state (None for a
    distribution), and the dark fractions either way."""
    if not isinstance(dark_charge, dict):
        return int(dark_charge), {int(dark_charge): 1.0}
    if dark_fermi_level is None:
        raise ValueError(
            "A dark state spread over several charge states needs dark_fermi_level: it is the "
            "dark Fermi level that spreads it, and that level comes with background carriers "
            "the defects exchange with (srh.py's module docstring, part 3)"
        )
    fractions = {int(q): float(f) for q, f in dark_charge.items()}
    if any(f < 0 for f in fractions.values()) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"The dark populations must be fractions summing to 1, got {dark_charge}")
    return None, fractions


def _describe_dark(fractions: dict[int, float]) -> str:
    held = [q for q, f in fractions.items() if f > 0]
    if len(held) == 1 and fractions[held[0]] == 1.0:
        return f"dark charge {_charge_label(held[0])}"
    return "dark populations {" + ", ".join(f"{_charge_label(q)}: {f:.3g}" for q, f in sorted(fractions.items())) + "}"


def _check_solved_for(trapping, defect_concentration: float, dark: dict[int, float], carrier_density: float,
                      dark_fermi_level: float | None, background: tuple[float, float]) -> None:
    """Refuse an ``srh`` steady state solved for another defect state, pump
    or dark state than this call's."""
    theirs = trapping.dark_distribution()
    same_dark = all(abs(theirs.get(q, 0.0) - dark.get(q, 0.0)) <= 1e-9 for q in set(theirs) | set(dark))
    if (not np.isclose(trapping.defect_concentration_cm3, defect_concentration, rtol=1e-9) or not same_dark
            or not np.isclose(trapping.carrier_density_cm3, carrier_density, rtol=1e-9)):
        raise ValueError(
            f"The steady state was solved for N_X={trapping.defect_concentration_cm3:.3g}, "
            f"{_describe_dark(theirs)}, P={trapping.carrier_density_cm3:.3g}; this call has "
            f"N_X={defect_concentration:.3g}, {_describe_dark(dark)}, P={carrier_density:.3g}"
        )
    if trapping.emission and dark_fermi_level is None:
        raise ValueError(
            "The steady state was solved with thermal emission, at a dark Fermi level: pass "
            "the same dark_fermi_level here, so the host holds the same background carriers"
        )
    if not trapping.emission and dark_fermi_level is not None:
        raise ValueError(
            "The steady state was solved capture-only, with no background carriers, but this "
            "call has a dark Fermi level. Solve it with background= and the dark distribution "
            "(srh.py's module docstring, part 3), or drop dark_fermi_level."
        )
    if trapping.emission:
        solved = (trapping.dark_electron_density_cm3, trapping.dark_hole_density_cm3)
        if not np.allclose(solved, background, rtol=1e-6, atol=0.0):
            raise ValueError(
                f"The steady state's background (n_0 = {solved[0]:.4g}, p_0 = {solved[1]:.4g} cm^-3) "
                f"is not the host's at dark_fermi_level {dark_fermi_level:g} eV (n_0 = "
                f"{background[0]:.4g}, p_0 = {background[1]:.4g}). Take it from "
                "tas.dark_carrier_densities, on this host at this temperature."
            )


def defect_transient_absorption(
    host: OpticalTransitions,
    cross_sections: dict[int, Spectrum],
    defect_concentration: float,
    dark_charge: int | dict[int, float],
    light_populations: dict[int, float],
    temperature: float,
    carrier_density: float,
    *,
    dark_fermi_level: float | None = None,
    sigma: float = 0.1,
    cshift: float | None = None,
    energy_range: tuple[float, float] = (0.0, 5.0),
    quasi_fermi_levels: str = "eigenvalues",
    band_window_eV: float | None = None,
    band_pair_cutoff: float = 0.01,
    metadata: dict | None = None,
) -> Spectrum:
    """TAS of a host containing a defect, in the dilute limit: the host's
    TAS at the free carrier densities, plus the change in the defect's own
    absorption as the pump moves it between charge states (module docstring,
    part 6).

    Parameters
    ----------
    host
        The bulk host: ``parse_tas_calculation`` on a primitive cell with a
        dense mesh.
    cross_sections
        ``{charge: optical.absorption_cross_section(...)}`` in cm^2. It needs
        one entry for ``dark_charge`` (unless no defect leaves it) and one
        for every state the pump populates.
    defect_concentration
        N_X, all charge states together, in cm^-3.
    dark_charge
        The defect's charge state with the pump off. Or, with
        ``dark_fermi_level``, ``{charge: fraction}``: a dark state spread
        over several charge states, such as ``srh.equilibrium_populations``
        at that level.
    light_populations
        ``{charge: fraction}`` of the defects with the pump on. If a single
        ``dark_charge`` is not named, it gets the remainder, so ``{+1:
        0.3}`` means 30% of the defects have captured a hole. Against a
        dark distribution every state has to be named, and ``{}`` leaves
        every defect as it is in the dark. Or an
        ``srh.steady_state_trapping`` result for this defect, N_X, dark
        state and pair density: the populations its capture coefficients
        give. Its record goes into ``metadata["srh"]``.
    temperature, carrier_density
        K, and the electron-hole pairs the pump made (cm^-3) before any
        were captured.
    dark_fermi_level
        eV above the host's VBM, on its energy scale. The dark host then
        holds background carriers n_0 and p_0 (``dark_carrier_densities``),
        and the defects may take some of those too: the free densities are
        n_0 + P less the electrons captured, and p_0 + P less the holes. An
        ``srh`` steady state solved with thermal emission needs the same
        level, and one solved without it is refused.
    sigma, cshift, energy_range, quasi_fermi_levels, band_window_eV, band_pair_cutoff
        As ``transient_absorption``, for the host term. There is no
        ``band_gap``; module docstring part 6 says why.

    Returns
    -------
    ``Spectrum(kind="tas")`` of Delta alpha in cm^-1, on the host's grid.
    ``metadata`` keeps the host's own entries (``components_cm-1``, the
    quasi-Fermi levels, ...), which describe the host term at the free
    densities. It adds ``host_delta_alpha_cm-1``, ``defect_delta_alpha_cm-1``
    and ``defect_components_cm-1`` (one array per charge state that
    changed, signed); these sum exactly to the total. It also records the
    captured and free carrier densities and the populations.

    Raises
    ------
    ValueError
        Populations that are not fractions summing to 1; a charge state that
        changes but has no cross-section; a cross-section that is not one,
        or that does not cover ``energy_range``; populations that capture
        more carriers than the bands hold; a dark distribution without a
        dark Fermi level; or an ``srh`` steady state solved for something
        else.
    """
    if carrier_density < 0:
        raise ValueError(f"carrier_density must be non-negative (cm^-3), got {carrier_density}")
    background = _background(host, temperature, dark_fermi_level)
    part = _defect_part(cross_sections, defect_concentration, dark_charge, light_populations, carrier_density,
                        dark_fermi_level, background)
    host_spectrum, free = _host_term(host, [part], temperature, carrier_density, background, dark_fermi_level,
                                     dict(sigma=sigma, cshift=cshift, energy_range=energy_range,
                                          quasi_fermi_levels=quasi_fermi_levels, band_window_eV=band_window_eV,
                                          band_pair_cutoff=band_pair_cutoff))
    components = _part_components(part, host_spectrum.positions, "defect_transient_absorption")
    defect_total = (np.sum(list(components.values()), axis=0) if components
                    else np.zeros_like(host_spectrum.positions))
    md = {
        **host_spectrum.metadata,
        "quantity": "defect_transient_absorption",
        "host_delta_alpha_cm-1": host_spectrum.intensities,
        "defect_delta_alpha_cm-1": defect_total,
        "defect_components_cm-1": components,
        **_part_record(part),
        "photogenerated_pairs_cm-3": float(carrier_density),
        **free,
        "srh": part.srh_record,
        **(metadata or {}),
    }
    return Spectrum(positions=host_spectrum.positions, intensities=host_spectrum.intensities + defect_total,
                    kind="tas", units="eV", is_stick=False, metadata=md)


def defects_transient_absorption(
    host: OpticalTransitions,
    species,
    cross_sections: dict[str, dict[int, Spectrum]],
    light_populations,
    temperature: float,
    carrier_density: float,
    *,
    dark_fermi_level: float | None = None,
    sigma: float = 0.1,
    cshift: float | None = None,
    energy_range: tuple[float, float] = (0.0, 5.0),
    quasi_fermi_levels: str = "eigenvalues",
    band_window_eV: float | None = None,
    band_pair_cutoff: float = 0.01,
    metadata: dict | None = None,
) -> Spectrum:
    """TAS of a host containing several defect species, which share the
    carriers (module docstring, part 6): the host's TAS at the free
    densities they leave between them, plus each species' change in its
    own absorption.

    Parameters
    ----------
    species
        ``srh.DefectSpecies``: each one's name, concentration and dark
        state. Their capture coefficients are not used here.
    cross_sections
        ``{name: {charge: Spectrum}}``, as ``defect_transient_absorption``
        takes for one.
    light_populations
        ``{name: {charge: fraction}}``, each as ``defect_transient_absorption``
        takes for one; or an ``srh.shared_steady_state_trapping`` result
        (or a kinetics snapshot) for these species, N_X and pair density.
    temperature, carrier_density, dark_fermi_level, sigma, cshift, energy_range, quasi_fermi_levels, band_window_eV, band_pair_cutoff
        As ``defect_transient_absorption``.

    Returns
    -------
    ``Spectrum(kind="tas")`` as ``defect_transient_absorption``'s, with
    ``defect_components_cm-1`` keyed "name, q = ..." and each species'
    record under ``metadata["defects"][name]``.
    """
    if carrier_density < 0:
        raise ValueError(f"carrier_density must be non-negative (cm^-3), got {carrier_density}")
    species = list(species)
    names = [sp.name for sp in species]
    if not species or len(set(names)) != len(names):
        raise ValueError(f"defects_transient_absorption needs defect species with distinct names, got {names}")
    absent = [name for name in names if name not in cross_sections]
    if absent:
        raise ValueError(f"No cross_sections for {', '.join(absent)}")
    background = _background(host, temperature, dark_fermi_level)
    shared = None
    if hasattr(light_populations, "species"):  # an srh.SharedTrappingState, or a kinetics snapshot
        shared = light_populations
        if set(shared.species) != set(names):
            raise ValueError(
                f"The steady state was solved for {sorted(shared.species)}; this call has {sorted(names)}"
            )
        per_species = shared.species
    else:
        per_species = {name: (light_populations or {}).get(name, {}) for name in names}
    parts = [_defect_part(cross_sections[sp.name], sp.concentration_cm3, sp.dark, per_species[sp.name],
                          carrier_density, dark_fermi_level, background, name=sp.name)
             for sp in species]
    host_spectrum, free = _host_term(host, parts, temperature, carrier_density, background, dark_fermi_level,
                                     dict(sigma=sigma, cshift=cshift, energy_range=energy_range,
                                          quasi_fermi_levels=quasi_fermi_levels, band_window_eV=band_window_eV,
                                          band_pair_cutoff=band_pair_cutoff))
    components: dict[str, np.ndarray] = {}
    for part in parts:
        components.update(_part_components(part, host_spectrum.positions, "defects_transient_absorption"))
    defect_total = (np.sum(list(components.values()), axis=0) if components
                    else np.zeros_like(host_spectrum.positions))
    md = {
        **host_spectrum.metadata,
        "quantity": "defect_transient_absorption",
        "host_delta_alpha_cm-1": host_spectrum.intensities,
        "defect_delta_alpha_cm-1": defect_total,
        "defect_components_cm-1": components,
        "defects": {part.name: {**_part_record(part), "srh": part.srh_record} for part in parts},
        "photogenerated_pairs_cm-3": float(carrier_density),
        **free,
        "srh": None if shared is None else {key: value for key, value in shared.summary().items() if key != "defects"},
        **(metadata or {}),
    }
    return Spectrum(positions=host_spectrum.positions, intensities=host_spectrum.intensities + defect_total,
                    kind="tas", units="eV", is_stick=False, metadata=md)


@dataclass
class _DefectPart:
    """One species' share of a defect TAS, before the host term is known."""

    name: str | None  # None: the single-defect function's one defect
    n_x: float
    single: int | None
    dark: dict[int, float]
    populations: dict[int, float]
    changes: dict[int, float]
    cross: dict[int, Spectrum]
    electrons: float  # captured, per cm^3
    holes: float
    srh_record: dict | None


def _background(host: OpticalTransitions, temperature: float, dark_fermi_level: float | None) -> tuple[float, float]:
    if dark_fermi_level is None:
        return 0.0, 0.0
    return _densities_at(host, temperature, {"dark": float(dark_fermi_level)}, lambda _: "dark_fermi_level")["dark"]


def _defect_part(cross_sections: dict, defect_concentration: float, dark_charge, light_populations,
                 carrier_density: float, dark_fermi_level: float | None, background: tuple[float, float],
                 name: str | None = None) -> _DefectPart:
    """Checks and bookkeeping for one species (module docstring, part 6):
    its populations, which states change, and the carriers it took."""
    whose = "" if name is None else f"{name}'s "
    if defect_concentration <= 0:
        raise ValueError(f"{whose}defect_concentration must be positive (cm^-3), got {defect_concentration}")
    single, dark = _dark_state(dark_charge, dark_fermi_level)
    srh_record = None
    if hasattr(light_populations, "summary"):  # an srh.TrappingSteadyState
        trapping = light_populations
        shared_with = (trapping.metadata or {}).get("shared_with")
        if shared_with and name is None:
            raise ValueError(
                "This steady state was solved together with " + ", ".join(shared_with) + ", which "
                "took carriers too: pass all of them to tas.defects_transient_absorption"
            )
        _check_solved_for(trapping, defect_concentration, dark, carrier_density, dark_fermi_level, background)
        srh_record = trapping.summary()
        light_populations = trapping.populations
    cross = {}
    for charge, spectrum in cross_sections.items():
        quantity = (spectrum.metadata or {}).get("quantity")
        if quantity != "absorption_cross_section":
            raise ValueError(
                f"{whose}cross_sections[{charge!r}] has quantity={quantity!r}; this needs "
                "optical.absorption_cross_section's per-defect cross-section (cm^2)"
            )
        cross[int(charge)] = spectrum

    if single is None and not light_populations:
        light_populations = dark  # none named: every defect stays as it is in the dark
    populations = _pump_populations(single, light_populations)
    changes = {q: populations.get(q, 0.0) - dark.get(q, 0.0) for q in sorted(set(populations) | set(dark))}
    missing = sorted(q for q, change in changes.items() if change != 0.0 and q not in cross)
    if missing:
        raise ValueError(
            f"No cross-section for {whose}charge state(s) "
            + ", ".join(_charge_label(q) for q in missing)
            + ". The pump moves defects into or out of them, so their absorption "
            "enters the difference (optical.absorption_cross_section, one LOPTICS "
            "run per charge state)."
        )
    # Counted along the chain (srh.py's module docstring, part 3). With one
    # dark state: k states below it captured k electrons, k above k holes.
    electrons, holes = captured_carriers(dark, populations)
    return _DefectPart(name, float(defect_concentration), single, dark, populations, changes, cross,
                       defect_concentration * electrons, defect_concentration * holes, srh_record)


def _host_term(host, parts: list[_DefectPart], temperature: float, carrier_density: float,
               background: tuple[float, float], dark_fermi_level: float | None, options: dict):
    """The host's TAS at the free densities every species leaves, and the
    record of them (charge balance, module docstring part 6)."""
    n0, p0 = background
    electrons_captured = sum(part.electrons for part in parts)
    holes_captured = sum(part.holes for part in parts)
    excess_electrons = carrier_density - electrons_captured  # over the dark n_0
    excess_holes = carrier_density - holes_captured
    free_electrons, free_holes = n0 + excess_electrons, p0 + excess_holes
    scale = n0 + p0 + carrier_density + sum(part.n_x for part in parts)
    if -1e-9 * scale < min(free_electrons, free_holes) < 0:
        # Rounding, as when a kinetics snapshot's carriers are all captured:
        # none of that kind left, not fewer than none.
        excess_electrons, excess_holes = max(excess_electrons, -n0), max(excess_holes, -p0)
        free_electrons, free_holes = n0 + excess_electrons, p0 + excess_holes
    if free_electrons < 0 or free_holes < 0:
        background_text = (f", on top of the {n0:.3g} electrons and {p0:.3g} holes the dark host holds"
                           if dark_fermi_level is not None else "")
        raise ValueError(
            f"These populations take {electrons_captured:.3g} electrons and {holes_captured:.3g} "
            f"holes per cm^3 out of the bands, but the pump made {carrier_density:.3g} pairs"
            f"{background_text}. A defect can only capture carriers that exist: lower the captured "
            "fractions or the defect concentration, or raise carrier_density."
        )
    host_spectrum = transient_absorption(host, temperature, excess_electrons, hole_density=excess_holes,
                                         dark_fermi_level=dark_fermi_level, **options)
    return host_spectrum, {
        "electrons_captured_cm-3": float(electrons_captured),
        "holes_captured_cm-3": float(holes_captured),
        "free_electron_density_cm-3": float(free_electrons),
        "free_hole_density_cm-3": float(free_holes),
    }


def _part_components(part: _DefectPart, energies: np.ndarray, caller: str) -> dict[str, np.ndarray]:
    """N_X Delta f_q sigma_q for each of the species' states that changes."""
    prefix = "" if part.name is None else f"{part.name}, "
    components = {}
    for charge in sorted(part.changes):
        change = part.changes[charge]
        if change == 0.0:
            continue
        spectrum = part.cross[charge]
        if energies.min() < spectrum.positions.min() - 1e-6 or energies.max() > spectrum.positions.max() + 1e-6:
            raise ValueError(
                f"The {prefix}q = {_charge_label(charge)} cross-section covers "
                f"{spectrum.positions.min():g}-{spectrum.positions.max():g} eV, which does not "
                f"reach across energy_range ({energies.min():g}-{energies.max():g} eV)"
            )
        supercell = (spectrum.metadata or {}).get("supercell_defect_concentration_cm-3")
        if supercell and part.n_x > supercell:
            warnings.warn(
                f"{caller}: {part.n_x:.3g} cm^-3 is above the {prefix}q = {_charge_label(charge)} "
                f"supercell's own defect concentration ({supercell:.3g} cm^-3); its cross-section is "
                "the dilute limit, so this extrapolates past what the calculation contains.",
                stacklevel=3,
            )
        components[f"{prefix}q = {_charge_label(charge)}"] = part.n_x * change * np.interp(
            energies, spectrum.positions, spectrum.intensities
        )
    return components


def _part_record(part: _DefectPart) -> dict:
    used = sorted(q for q, change in part.changes.items() if change != 0.0)
    return {
        "defect_concentration_cm-3": part.n_x,
        "dark_charge": part.single,  # None: a distribution, in dark_populations
        "dark_populations": {_charge_label(q): f for q, f in sorted(part.dark.items())},
        "light_populations": {_charge_label(q): f for q, f in sorted(part.populations.items())},
        "cross_sections": {
            _charge_label(q): {key: (part.cross[q].metadata or {}).get(key) for key in
                               ("defect_dir", "optical_manifest_path",
                                "supercell_defect_concentration_cm-3", "supercell_nonlinearity")}
            for q in used
        },
    }


def _densities_at(host: OpticalTransitions, temperature: float, levels: dict, what, *,
                  boltzmann: bool = False) -> dict:
    """``{key: (n, p)}``: the free densities the host holds with its Fermi
    level at each ``levels[key]`` eV above its VBM, on its own k-point
    states. ``what(key)`` names the level in the error for one outside the
    gap. With ``boltzmann``, ``(n, p, n_B, p_B)``: the same sums without
    the Pauli factor as well, which a non-degenerate band matches."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive (K), got {temperature}")
    valence, vbm, cbm = _band_edges(host)
    gap = cbm - vbm
    eigenvalues = host.eigenvalues_eV
    states_c = (~valence)[:, None, :] & np.ones(eigenvalues.shape, dtype=bool)
    weights = np.broadcast_to(host.kweights[None, :, None], eigenvalues.shape)
    prefactor = host.spin_factor / (host.volume_A3 * 1e-24)
    kT = _boltzmann_eV_per_K() * temperature
    densities = {}
    for key, level in levels.items():
        if not 0.0 < level < gap:
            raise ValueError(
                f"{what(key)} {level:g} eV is not inside the host's gap (0 to {gap:.3f} eV "
                "above its VBM). It has to be on this calculation's energy scale."
            )
        mu = vbm + level
        densities[key] = _carrier_densities(eigenvalues, states_c, weights, prefactor, kT, mu, mu)
        if boltzmann:  # both exponents are negative for a level inside the gap
            densities[key] += (
                prefactor * float(np.sum(weights[states_c] * np.exp((mu - eigenvalues[states_c]) / kT))),
                prefactor * float(np.sum(weights[~states_c] * np.exp((eigenvalues[~states_c] - mu) / kT))),
            )
    return densities


def thermal_emission_densities(
    host: OpticalTransitions,
    temperature: float,
    transition_levels: dict[int, float],
) -> dict[int, tuple[float, float]]:
    """``{q: (n_1, p_1)}`` in cm^-3, for each (q/q-1) transition level: the
    free electron and hole densities the host would hold with its Fermi
    level at that level. These are the densities thermal emission competes
    with in SRH.

    ``transition_levels[q]`` is the (q/q-1) level in eV above the host's
    VBM. It must lie inside the host's own gap, which is the calculation's
    (PBE, say), not the experimental one. Levels from a hybrid-functional
    ``doped`` run belong on that functional's energy scale, and need
    placing on this host's before they mean anything here.

    Computed on the host's own k-point states, the same states the TAS uses,
    with no effective-mass approximation. ``srh.steady_state_trapping`` uses
    them as emission rates when it has a dark Fermi level, and otherwise only
    to check where its capture-only steady state holds (srh.py's module
    docstring, parts 2-3).
    """
    levels = {int(q): float(e) for q, e in transition_levels.items()}
    return _densities_at(host, temperature, levels,
                         lambda q: f"The ({_charge_label(q)}/{_charge_label(q - 1)}) level")


def dark_carrier_densities(host: OpticalTransitions, temperature: float, fermi_level: float) -> tuple[float, float]:
    """``(n_0, p_0)`` in cm^-3: the host's free densities at a dark Fermi
    level ``fermi_level`` eV above its VBM, on its own states. This is the
    background ``srh.steady_state_trapping`` needs for thermal emission
    (srh.py's module docstring, part 3). The level has to be on this
    calculation's energy scale, inside its gap.

    Warns where the dark host is degenerate: where either density falls
    more than 10% below its Boltzmann value, so that the band's own filling
    blocks capture and emission. SRH with one rate constant per carrier
    assumes it does not.
    """
    n0, p0, n_b, p_b = _densities_at(host, temperature, {"dark": float(fermi_level)},
                                     lambda _: "The dark Fermi level", boltzmann=True)["dark"]
    for carrier, band, density, classical in (("electron", "conduction", n0, n_b), ("hole", "valence", p0, p_b)):
        if classical > 0 and density < (1.0 - _DEGENERACY_WARNING) * classical:
            warnings.warn(
                f"tas.dark_carrier_densities: with the dark Fermi level {fermi_level:g} eV above "
                f"the VBM, the {band} band is degenerate: its {carrier} density is "
                f"{density / classical:.2g}x the Boltzmann value. SRH's capture coefficients, "
                "and the emission rates it takes from detailed balance with this dark state, "
                "assume a non-degenerate host (srh.py's module docstring, part 3).",
                stacklevel=2,
            )
    return n0, p0


# ---------------------------------------------------------------------------
# Across pump-probe delays
# ---------------------------------------------------------------------------


@dataclass
class TASMap:
    """Delta alpha against photon energy and pump-probe delay: one TAS
    spectrum per delay of a ``kinetics.PumpProbeKinetics`` (module
    docstring, part 7)."""

    energies_eV: np.ndarray
    delays_s: np.ndarray
    delta_alpha_cm1: np.ndarray  # (delays, energies)
    host_delta_alpha_cm1: np.ndarray  # the host term alone, (delays, energies)
    spectra: list[Spectrum]  # each delay's, with its full metadata
    metadata: dict = field(default_factory=dict)

    def trace(self, energy_eV: float) -> np.ndarray:
        """Delta alpha against delay at the grid energy nearest ``energy_eV``."""
        return self.delta_alpha_cm1[:, int(np.argmin(np.abs(self.energies_eV - energy_eV)))]

    def to_dict(self) -> dict:
        """JSON-ready, without the per-delay spectra."""
        return {
            "quantity": "transient_absorption_map",
            "energies_eV": self.energies_eV,
            "delays_s": self.delays_s,
            "delta_alpha_cm-1": self.delta_alpha_cm1,
            "host_delta_alpha_cm-1": self.host_delta_alpha_cm1,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TASMap:
        if data.get("quantity") != "transient_absorption_map":
            raise ValueError("Not a TAS map: its quantity is not 'transient_absorption_map'")
        return cls(
            energies_eV=np.asarray(data["energies_eV"], dtype=float),
            delays_s=np.asarray(data["delays_s"], dtype=float),
            delta_alpha_cm1=np.asarray(data["delta_alpha_cm-1"], dtype=float),
            host_delta_alpha_cm1=np.asarray(data["host_delta_alpha_cm-1"], dtype=float),
            spectra=[],
            metadata=dict(data.get("metadata") or {}),
        )


def transient_absorption_kinetics(
    host: OpticalTransitions,
    kinetics,
    temperature: float,
    cross_sections: dict[int, Spectrum] | None = None,
    *,
    dark_fermi_level: float | None = None,
    sigma: float = 0.1,
    cshift: float | None = None,
    energy_range: tuple[float, float] = (0.0, 5.0),
    quasi_fermi_levels: str = "eigenvalues",
    band_window_eV: float | None = None,
) -> TASMap:
    """The TAS at every delay of ``kinetics`` (a ``kinetics.
    PumpProbeKinetics``), as a ``TASMap`` (module docstring, part 7).

    With a defect, each delay is ``defect_transient_absorption`` on that
    delay's snapshot, and ``cross_sections`` are needed for its charge
    states. Without one, each is ``transient_absorption`` at that delay's
    free densities. ``dark_fermi_level`` must be the one the kinetics'
    background came from: the host's own densities there are checked
    against it.
    """
    from .kinetics import PumpProbeKinetics

    if not isinstance(kinetics, PumpProbeKinetics):
        raise TypeError(f"kinetics must be a kinetics.PumpProbeKinetics, got {type(kinetics).__name__}")
    n0, p0 = kinetics.dark_electron_density_cm3, kinetics.dark_hole_density_cm3
    if dark_fermi_level is None:
        if n0 or p0:
            raise ValueError(
                "The kinetics have background carriers, so the host needs the dark Fermi level "
                "they came from: give dark_fermi_level"
            )
    else:
        host_n0, host_p0 = _densities_at(host, temperature, {"dark": float(dark_fermi_level)},
                                         lambda _: "dark_fermi_level")["dark"]
        if not np.allclose((n0, p0), (host_n0, host_p0), rtol=1e-6, atol=0.0):
            raise ValueError(
                f"The kinetics' background (n_0 = {n0:.4g}, p_0 = {p0:.4g} cm^-3) is not the host's "
                f"at dark_fermi_level {dark_fermi_level:g} eV (n_0 = {host_n0:.4g}, p_0 = "
                f"{host_p0:.4g}). Take it from tas.dark_carrier_densities, on this host at this "
                "temperature."
            )
    if kinetics.has_defect and not cross_sections:
        raise ValueError("The kinetics have a defect: its charge states' cross_sections are needed")
    several = len(kinetics.species) > 1
    if len(kinetics.species) == 1 and cross_sections and set(cross_sections) == set(kinetics.species):
        cross_sections = next(iter(cross_sections.values()))  # {name: {charge: ...}} for the one species
    if several:
        absent = [name for name in kinetics.species if name not in cross_sections]
        if absent:
            raise ValueError("With several defect species, cross_sections is {name: {charge: Spectrum}}; "
                             f"there is none for {', '.join(absent)}")

    options = dict(dark_fermi_level=dark_fermi_level, sigma=sigma, cshift=cshift, energy_range=energy_range,
                   quasi_fermi_levels=quasi_fermi_levels, band_window_eV=band_window_eV)
    spectra = []
    for i, delay in enumerate(kinetics.delays_s):
        if several:
            snapshot = kinetics.snapshot(i)
            spectrum = defects_transient_absorption(
                host, kinetics.defect_species(), cross_sections, snapshot, temperature,
                snapshot.carrier_density_cm3, metadata={"delay_s": float(delay)}, **options)
        elif kinetics.has_defect:
            snapshot = kinetics.snapshot(i)
            dark = dict(kinetics.dark_populations) if kinetics.emission else snapshot.dark_charge
            spectrum = defect_transient_absorption(
                host, cross_sections, kinetics.defect_concentration_cm3, dark, snapshot, temperature,
                snapshot.carrier_density_cm3, metadata={"delay_s": float(delay)}, **options)
        else:
            excess_electrons = float(kinetics.electron_density_cm3[i]) - n0
            excess_holes = float(kinetics.hole_density_cm3[i]) - p0
            spectrum = transient_absorption(host, temperature, excess_electrons, hole_density=excess_holes,
                                            metadata={"delay_s": float(delay)}, **options)
        spectra.append(spectrum)

    energies = spectra[0].positions
    totals = np.array([s.intensities for s in spectra])
    hosts = np.array([s.metadata.get("host_delta_alpha_cm-1", s.intensities) for s in spectra])
    md = {
        "technique": "tas",
        "quantity": "transient_absorption_map",
        "intensity_units": "cm^-1",
        "temperature_K": float(temperature),
        "dark_fermi_level_eV": dark_fermi_level,
        "band_gap_eV": spectra[0].metadata.get("band_gap_eV"),
        "sigma_eV": float(sigma),
        "kinetics": {
            "carrier_density_cm-3": kinetics.carrier_density_cm3,
            "pairs_cm-3": kinetics.pairs_cm3,
            "free_electron_density_cm-3": kinetics.electron_density_cm3,
            "free_hole_density_cm-3": kinetics.hole_density_cm3,
            "rates_cm-3_s-1": kinetics.rates_cm3_s,
            "thermal_emission": kinetics.emission,
            **({"defects": {
                name: {"defect_concentration_cm-3": sp.concentration_cm3,
                       "populations": {_charge_label(q): f for q, f in sorted(sp.populations.items())},
                       "dark_populations": {_charge_label(q): f for q, f in sorted(sp.dark_populations.items())},
                       "rates_cm-3_s-1": sp.rates_cm3_s}
                for name, sp in kinetics.species.items()}} if several else {
                "defect_concentration_cm-3": kinetics.defect_concentration_cm3,
                "populations": {_charge_label(q): f for q, f in sorted(kinetics.populations.items())},
                "dark_populations": {_charge_label(q): f for q, f in sorted(kinetics.dark_populations.items())},
            }),
            **kinetics.metadata,
        },
    }
    return TASMap(energies_eV=energies, delays_s=np.asarray(kinetics.delays_s, dtype=float),
                  delta_alpha_cm1=totals, host_delta_alpha_cm1=hosts, spectra=spectra, metadata=md)
