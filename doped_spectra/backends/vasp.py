"""VASP XAS inputs and output parsing; shared analysis lives in xas.py."""

import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints, Poscar

from ..dielectric import isotropic_average, read_frequency_dependent_dielectric_function
from .._files import copy_potcar_if_needed
from ..inputs import optical_incar, plain_incar_value, xas_sch_incar
from ..vasp_binary import is_single_gamma_kpoint, vasp_binary_for
from ..vasp_electrons import neutral_nelect, resolve_nbands, split_potcar_blocks
from ._base import OpticalData, OpticalOptions, OpticalSetup, XASCurve, XASOptions, XASParser, XASSetup

REQUIRE_PAIRED_REGION = True

# Tags defined per species block or per atom in the original POSCAR order.
_PER_SPECIES_INCAR_TAGS = ("LDAUL", "LDAUU", "LDAUJ", "ROPT")
_PER_ATOM_INCAR_TAGS = ("MAGMOM", "M_CONSTR")


def prepare_xas(structure: Structure, edge: str, options: XASOptions,
                calculated_sites: set[int]) -> XASSetup:
    options.reject_unused("vasp", {
        "potcar_path", "cl_z", "method", "nbands", "incar_settings", "kpoints",
    })
    if options.potcar_path is None:
        raise ValueError(
            "backend='vasp' requires potcar_path (needed to split the "
            "absorber into its own POTCAR block and to estimate NBANDS)"
        )
    user_settings = {str(key).upper(): value for key, value in (options.incar_settings or {}).items()}
    neutral = float(neutral_nelect(structure, options.potcar_path))
    # A NELECT handed in here (a charged cell's, from the doped route or
    # --incar) is the cell's GROUND-state count, like everywhere else in
    # this package. The core-hole count is derived from it in
    # inputs.xas_sch_incar -- written verbatim it would replace that count,
    # because an explicit NELECT switches off VASP's automatic +CLZ.
    explicit = user_settings.pop("NELECT", None)
    ground_nelect = float(explicit) if explicit is not None else neutral
    # FCH always needs NELECT written; XCH only when the count is not the
    # neutral one VASP's default (+CLZ) starts from.
    nelect = ground_nelect if (options.method == "fch" or explicit is not None) else None
    final_state_nelect = _core_hole_valence_count(ground_nelect, options.cl_z, options.method)
    _check_core_hole_spin_constraint(user_settings, ground_nelect, options.cl_z, options.method)
    nbands, recommended = resolve_nbands(
        structure, options.potcar_path, options.nbands,
        technique="an ICORELEVEL=2 XAS/XPS-final-state calculation",
    )
    kpts = options.kpoints if options.kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
    if is_single_gamma_kpoint(kpts):
        warnings.warn(
            "generate_xas_calculation: kpoints is a single Gamma point "
            f"({kpts.kpts[0]}) -- as with NBANDS (see the nbands parameter), "
            "the Brillouin-zone sampling directly limits how many "
            "transitions are available to build the spectrum from. This is "
            "the (backwards-compatible) default, not a requirement -- "
            "converge against a denser k-mesh, especially if the spectrum "
            "looks suspiciously sparse/near-zero the way NBANDS-starved "
            "spectra do (see the nbands parameter's docstring).",
            stacklevel=3,
        )
    binary = vasp_binary_for(kpts)

    def write_site(idx: int, directory: Path) -> dict:
        reordered, absorber_idx = make_absorber_structure(structure, idx)
        info = write_absorber_poscar(reordered, absorber_idx, directory / "POSCAR")
        write_absorber_potcar(options.potcar_path, info["blocks"], directory / "POTCAR")
        incar = xas_sch_incar(
            clnt=info["clnt"], edge=edge, cl_z=options.cl_z,
            method=options.method, nelect=nelect, nbands=nbands,
            user_incar_settings=remap_incar_for_absorber_split(
                user_settings or None, structure, idx, info["blocks"], info["site_order"],
            ),
        )
        incar.write_file(directory / "INCAR")
        kpts.write_file(directory / "KPOINTS")
        return {}

    return XASSetup(
        write_site=write_site,
        # The three counts, so the manifest says which state was set up:
        # neutral (POTCAR), ground (this cell's charge state) and the
        # valence count VASP runs the core-hole calculation with.
        provenance={"cl_z": options.cl_z, "method": options.method, "nelect_neutral": neutral,
                    "nelect_ground": ground_nelect, "nelect_final_state": final_state_nelect,
                    "nbands": nbands, "nbands_recommended": recommended, "vasp_binary": binary},
        result_metadata={"nbands": nbands, "vasp_binary": binary},
    )


def _core_hole_valence_count(ground_nelect: float, cl_z, method: str) -> float:
    """The valence count an ICORELEVEL=2 run has: the ground count plus the
    CLZ excited electrons for XCH (they sit in the conduction band), the
    ground count for FCH (they left the cell). Sources: inputs.xas_sch_incar."""
    return float(ground_nelect) + float(cl_z) if method == "xch" else float(ground_nelect)


def _check_core_hole_spin_constraint(settings: dict, ground_nelect: float,
                                     cl_z: float, method: str) -> None:
    """Refuse a fixed NUPDOWN that the core-hole count makes unsatisfiable.

    XCH puts the CLZ excited electrons into the conduction band, so with
    an integer CLZ the valence count changes parity: a NUPDOWN chosen for
    the ground state -- e.g. the one a magnetic defect was converged with
    -- then leaves half an electron in each spin channel. Which channel
    the excited electron goes into is a physical choice this package
    cannot make, so it is asked for rather than guessed. FCH keeps the
    ground count, so there NUPDOWN only has to match the ground state.
    """
    nupdown = settings.get("NUPDOWN")
    if nupdown is None:
        return
    cl_z = float(cl_z)
    if abs(cl_z - round(cl_z)) > 1e-6:
        return  # fractional CLZ (e.g. Slater's 0.5): fractional occupations are the intent
    valence = _core_hole_valence_count(ground_nelect, cl_z, method)
    m = float(nupdown)
    if abs(valence - round(valence)) > 1e-6 or abs(m - round(m)) > 1e-6:
        return
    if (round(valence) - round(m)) % 2 == 0:
        return
    if method == "xch":
        raise ValueError(
            f"ICORELEVEL=2 with XCH puts {cl_z:g} excited electron(s) into the conduction "
            f"band: the valence count is {valence:g} (ground {ground_nelect:g} + CLZ), and "
            f"NUPDOWN={m:g} (set for the ground state, e.g. inherited from the source "
            "calculation) can no longer be met with whole electrons in each spin channel. "
            "Say which spin channel the excited electron goes into: pass --incar "
            f"NUPDOWN={m + 1:g} or NUPDOWN={m - 1:g} explicitly (for a spin-polarised "
            "core-level spectrum, both are physically distinct final states)."
        )
    raise ValueError(
        f"FCH keeps the ground-state valence count, {valence:g}, and NUPDOWN={m:g} has the "
        "other parity, which leaves half an electron in each spin channel. Set NUPDOWN for "
        "this count explicitly with --incar NUPDOWN=..."
    )


def xas_parser(root: Path, manifest: dict, outcar_name: str) -> XASParser:
    metadata = {"aligned": False}
    charge = _best_effort_cell_charge(root, manifest, outcar_name)
    if charge is not None:
        metadata["cell_charge"] = charge

    def read_site(entry: dict) -> XASCurve:
        path = root / entry["dir"] / outcar_name
        if not path.exists():
            raise FileNotFoundError(path)
        return XASCurve(*_isotropic_imaginary_spectrum(path))

    return XASParser(read_site=read_site, total_metadata=lambda entries, curves: {}, metadata=metadata)


def make_absorber_structure(
    structure: Structure, site_index: int
) -> tuple[Structure, int]:
    """Reorder ``structure`` so the absorbing atom at ``site_index`` becomes
    the *last* site -- the ordering ``write_absorber_poscar``/
    ``write_absorber_potcar`` need to isolate it into its own species block.

    Returns the reordered structure and the new index of the absorber
    (always ``len(structure) - 1``).

    NOTE: this alone does *not* produce a usable POSCAR -- pymatgen's own
    ``Poscar`` writer re-merges same-element sites into one block
    regardless of their order. Use ``write_absorber_poscar`` (which calls
    this internally) to actually write the split-block file.
    """
    if not 0 <= site_index < len(structure):
        raise IndexError(f"site_index {site_index} out of range")

    sites = [s for i, s in enumerate(structure) if i != site_index]
    sites.append(structure[site_index])
    reordered = Structure.from_sites(sites)
    return reordered, len(reordered) - 1


def _species_blocks(
    structure: Structure, absorber_index: int
) -> list[tuple[str, list[int]]]:
    """Group site indices into contiguous per-species blocks (first-
    appearance order), with the absorber's own species split into two
    blocks: its regular sites first, then the lone absorber site last --
    i.e. for CdTe with the Te at ``absorber_index``: ``[("Cd", [...4
    indices]), ("Te", [...3 regular indices]), ("Te", [absorber_index])]``.

    Order within "regular sites then absorber" (rather than the VASP
    tutorial's own example, which happens to put the absorber block
    first) is an arbitrary but harmless choice -- VASP only requires the
    POTCAR block order to match the POSCAR species-line order, not any
    particular position for the absorber's block; ``write_absorber_poscar``
    reports back exactly where it put it (``clnt``) so nothing downstream
    has to assume.
    """
    order: list[str] = []
    groups: dict[str, list[int]] = {}
    for i, site in enumerate(structure):
        sym = site.specie.symbol
        if sym not in groups:
            groups[sym] = []
            order.append(sym)
        groups[sym].append(i)

    absorber_symbol = structure[absorber_index].specie.symbol
    blocks: list[tuple[str, list[int]]] = []
    for sym in order:
        indices = groups[sym]
        if sym == absorber_symbol:
            regular = [i for i in indices if i != absorber_index]
            if regular:
                blocks.append((sym, regular))
            blocks.append((sym, [absorber_index]))
        else:
            blocks.append((sym, indices))
    return blocks


def write_absorber_poscar(
    structure: Structure,
    absorber_index: int,
    path: str | Path,
    comment: str | None = None,
) -> dict:
    """Write a POSCAR where the atom at ``absorber_index`` is split out as
    its own trailing species block (e.g. ``Cd4 Te3 Te1``, not pymatgen's
    usual merged ``Cd4 Te4``) -- **the** point this whole workflow hinges
    on, since a plain ``pymatgen.io.vasp.inputs.Poscar`` write always
    re-merges same-element sites regardless of their order in the
    ``Structure`` (see ``make_absorber_structure``'s docstring).

    Written directly as text (fixed Direct/fractional format, matching
    ``Poscar``'s own default) rather than coaxed out of ``Poscar`` via a
    species-relabelling trick, so this doesn't depend on the exact
    (undocumented, version-liable-to-change) internals of how ``Poscar``
    decides what counts as "the same species" for grouping.

    Returns
    -------
    dict with keys ``blocks`` (the ``[(symbol, natoms), ...]`` list, in
    file order -- what ``write_absorber_potcar`` needs) and ``clnt`` (the
    1-based index of the absorber's own block in that list -- what
    ``inputs.xas_sch_incar``'s ``clnt`` needs).
    """
    if not 0 <= absorber_index < len(structure):
        raise IndexError(f"absorber_index {absorber_index} out of range")

    blocks = _species_blocks(structure, absorber_index)
    order: list[int] = [i for _, indices in blocks for i in indices]

    lattice = structure.lattice.matrix
    symbols_line = " ".join(sym for sym, _ in blocks)
    counts_line = " ".join(str(len(indices)) for _, indices in blocks)

    lines = [
        comment if comment is not None else f"{structure.composition.reduced_formula} (absorber split)",
        "1.0",
    ]
    for row in lattice:
        lines.append("  " + "  ".join(f"{c:.16f}" for c in row))
    lines.append(symbols_line)
    lines.append(counts_line)
    lines.append("Direct")
    for i in order:
        frac = structure[i].frac_coords
        lines.append("  " + "  ".join(f"{c:.16f}" for c in frac) + f"  {structure[i].specie.symbol}")

    Path(path).write_text("\n".join(lines) + "\n")

    absorber_block_pos = next(
        n for n, (_, indices) in enumerate(blocks, start=1) if indices == [absorber_index]
    )
    return {
        "blocks": [(sym, len(indices)) for sym, indices in blocks],
        "clnt": absorber_block_pos,
        "site_order": order,
    }


def absorber_split_permutation(
    n_sites: int, absorber_index: int, site_order: Sequence[int]
) -> list[int]:
    """File position -> index in the *original* structure.

    Composes the two reorderings the split performs:
    ``make_absorber_structure`` moves the absorber to the end, and
    ``write_absorber_poscar`` then groups by species block
    (``site_order``, in that reordered structure's index space). Anything
    written per atom for the original cell has to travel through both.
    """
    original_of_reordered = [i for i in range(n_sites) if i != absorber_index]
    original_of_reordered.append(absorber_index)
    return [original_of_reordered[r] for r in site_order]


def remap_incar_for_absorber_split(
    settings: dict,
    structure: Structure,
    absorber_index: int,
    blocks: list[tuple[str, int]],
    site_order: Sequence[int],
) -> dict:
    """Rewrite per-species and per-atom INCAR settings for the split cell.

    The absorber becomes its own species block, so the written POSCAR has
    ``NTYP + 1`` species and its atoms in a different order than the cell
    the caller's settings were written for. Left alone, ``LDAUU`` is one
    value short -- the absorber's own block silently gets no Hubbard U,
    which is the very atom the calculation is about -- and ``MAGMOM``
    points at the wrong atoms in every directory.

    Per-species tags have the absorbed species' entry duplicated (both
    blocks are the same element, so they take the same value); per-atom
    tags are permuted. Anything list-valued that is neither, or whose
    kind cannot be told from its length, **raises naming the tag**: this
    package would rather stop than write an INCAR whose numbers refer to
    a cell that no longer exists. A tuple or an array is list-valued too.
    """
    from pymatgen.io.vasp.inputs import Incar, Poscar

    if not settings:
        return dict(settings or {})

    original_symbols = Poscar(structure).site_symbols
    new_symbols = [symbol for symbol, _ in blocks]
    n_sites = len(structure)
    permutation = absorber_split_permutation(n_sites, absorber_index, site_order)

    by_symbol: dict[str, int] = {}
    for position, symbol in enumerate(original_symbols):
        if symbol in by_symbol:
            raise ValueError(
                f"The input structure lists {symbol} as more than one "
                "species block, so a per-species INCAR setting cannot be "
                "matched to it unambiguously. Merge the blocks, or pass "
                "the affected tags already expanded for the split cell."
            )
        by_symbol[symbol] = position

    def _per_species(tag: str, values: list) -> list:
        if len(values) != len(original_symbols):
            raise ValueError(
                f"{tag} has {len(values)} values but the input structure "
                f"has {len(original_symbols)} species "
                f"({', '.join(original_symbols)}). Splitting the absorber "
                "into its own block needs a per-species tag to have "
                "exactly one value per input species, so this one cannot "
                "be rewritten for the split cell."
            )
        return [values[by_symbol[symbol]] for symbol in new_symbols]

    def _per_atom(tag: str, values: list) -> list:
        if len(values) == n_sites:
            return [values[i] for i in permutation]
        if len(values) == 3 * n_sites:
            triples = [values[3 * i : 3 * i + 3] for i in range(n_sites)]
            return [v for i in permutation for v in triples[i]]
        raise ValueError(
            f"{tag} has {len(values)} values, which is neither one per "
            f"atom ({n_sites}) nor three per atom ({3 * n_sites}) for this "
            "structure, so it cannot be reordered for the split cell."
        )

    remapped: dict = {}
    for tag, value in settings.items():
        expanded = Incar.proc_val(tag, value) if isinstance(value, str) else plain_incar_value(value)
        if not isinstance(expanded, list):
            remapped[tag] = value  # scalar: the split does not touch it
            continue

        if tag in _PER_SPECIES_INCAR_TAGS:
            remapped[tag] = _per_species(tag, expanded)
        elif tag in _PER_ATOM_INCAR_TAGS:
            remapped[tag] = _per_atom(tag, expanded)
        elif len(expanded) == len(original_symbols) and len(expanded) == n_sites:
            raise ValueError(
                f"{tag} has {len(expanded)} values, and this structure has "
                f"{n_sites} atoms in {len(original_symbols)} species -- the "
                "same number, so there is no way to tell whether it is a "
                "per-species or a per-atom setting. Splitting the absorber "
                "changes both, in different ways. Set it as a scalar, or "
                "pass it already expanded for the split cell."
            )
        elif len(expanded) == len(original_symbols):
            remapped[tag] = _per_species(tag, expanded)
        elif len(expanded) in (n_sites, 3 * n_sites):
            remapped[tag] = _per_atom(tag, expanded)
        else:
            raise ValueError(
                f"{tag} is a list of {len(expanded)} values, which matches "
                f"neither this structure's {len(original_symbols)} species "
                f"nor its {n_sites} atoms. Splitting the absorber into its "
                "own species block changes both counts, and this package "
                "will not write a tag it cannot rewrite correctly -- it "
                "would refer to a cell that no longer exists. Set it as a "
                "scalar, or pass it already expanded for the split cell."
            )
    return remapped


def write_absorber_potcar(
    potcar_path: str | Path,
    blocks: list[tuple[str, int]],
    out_path: str | Path,
) -> None:
    """Write the POTCAR matching a ``write_absorber_poscar``-written
    POSCAR: for each ``(symbol, natoms)`` in ``blocks`` (its ``blocks``
    return value, in file order), emit that element's block from
    ``potcar_path`` -- concatenated *twice* in a row for the element that
    got split (absorber + regular), exactly reproducing what the VASP
    tutorial's own ``cat POTCAR_Mg POTCAR_Mg POTCAR_O`` (Mg listed twice)
    does by hand.

    ``potcar_path`` is a normal, single POTCAR with one block per element
    of the *original* (unsplit) structure -- never regenerated from a
    pseudopotential library, only re-sliced; see
    ``vasp_electrons.split_potcar_blocks``.
    """
    source_blocks = split_potcar_blocks(Path(potcar_path).read_text())
    text_by_element: dict[str, str] = {}
    for element, text in source_blocks:
        text_by_element.setdefault(element, text)

    missing = sorted({sym for sym, _ in blocks} - set(text_by_element))
    if missing:
        raise ValueError(f"{potcar_path} has no POTCAR block for: {missing}")

    out_text = "".join(text_by_element[sym] for sym, _ in blocks)
    Path(out_path).write_text(out_text)


def _isotropic_imaginary_spectrum(outcar_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(energies_eV, intensity) from an ICORELEVEL=2 OUTCAR's "frequency
    dependent IMAGINARY DIELECTRIC FUNCTION" block -- already a dense,
    pre-broadened (by CH_SIGMA) curve, *not* discrete transitions (see the
    module docstring's "what's confirmed" section), so this is not run
    through ``Spectrum.broadened`` downstream. Intensity is the isotropic
    average of the diagonal, ``(xx+yy+zz)/3`` -- see the module docstring
    for the one thing about this convention that isn't independently
    confirmed.

    The actual OUTCAR parsing (``Outcar.read_freq_dielectric``) lives in
    ``dielectric.py``, shared with ``optical.py`` -- not duplicated here,
    see ``tests/test_optical.py``'s non-duplication check.
    """
    data = read_frequency_dependent_dielectric_function(outcar_path)
    intensity = isotropic_average(data.eps).imag
    return data.energies_eV, intensity


def _best_effort_cell_charge(root: Path, manifest: dict, outcar_name: str) -> int | None:
    """The net charge of the first entry's calculation, or ``None`` if it
    cannot be had. Never raises: this only feeds ``require_aligned``'s
    charged refusal, and a directory whose charge cannot be determined
    must keep parsing exactly as it did before."""
    from ..charge import charge_from_outcar

    try:
        for entry in manifest["entries"]:
            outcar = root / entry["dir"] / outcar_name
            if outcar.exists():
                return charge_from_outcar(outcar)
    except Exception:  # noqa: BLE001 -- advisory metadata, see docstring
        return None
    return None


def core_level_shift_from_outcar(
    outcar_path: str | Path, reference_site_index: int, allow_unconverged: bool = False,
) -> float:
    """Average electrostatic potential (eV) at ``reference_site_index`` in
    ``outcar_path``, at the last ionic step -- the per-calculation
    reference value ``align_spectra``'s default method subtracts between
    a defect/absorber calculation and a bulk one (Van de Walle &
    Neugebauer's defect-formation-energy alignment trick, reused here
    verbatim; this OUTCAR block ("average (electrostatic) potential at
    core") is a standard VASP output, not XAS-specific -- but VASP 6.6.0
    leaves it out of an ICORELEVEL run, the core-hole run included, so
    there it is read from another run of the same cell (the refusal says
    which). Read via ``pymatgen.io.vasp.outputs.Outcar.
    read_avg_core_poten`` rather than a hand-rolled parser -- via
    ``_outcar.load_outcar_for_reading``, not a bare ``Outcar(outcar_path)``,
    see that module's docstring for why).

    ``reference_site_index`` should be an atom of the *same species and as
    far from the defect/core hole as the supercell allows* in both the
    calculation being aligned and whatever it's being aligned against --
    picking a site close to either perturbation defeats the point.

    A run whose SCF stopped at NELM short of EDIFF is refused unless
    ``allow_unconverged=True`` (``_convergence.py``).
    """
    from .._convergence import require_scf_converged, scf_gate
    from .._outcar import load_outcar_for_reading, no_core_potentials_message

    with scf_gate(allow_unconverged):
        require_scf_converged([outcar_path], "core-potential runs")
    outcar = load_outcar_for_reading(outcar_path)
    core_potentials = outcar.read_avg_core_poten()
    if not core_potentials:
        raise ValueError(no_core_potentials_message(outcar_path))
    last_step = core_potentials[-1]
    if not 0 <= reference_site_index < len(last_step):
        raise IndexError(
            f"reference_site_index {reference_site_index} out of range for "
            f"{len(last_step)} atoms in {outcar_path}"
        )
    return float(last_step[reference_site_index])


def prepare_optical(structure: Structure, options: OpticalOptions) -> OpticalSetup:
    if options.gpaw_settings is not None or options.gpaw_response_settings is not None:
        raise ValueError("backend='vasp' does not use gpaw_settings or gpaw_response_settings")
    if options.kpoints is None:
        raise TypeError("backend='vasp' requires kpoints; choose a converged k-point mesh explicitly")
    kpoints, nbands, potcar_path = options.kpoints, options.nbands, options.potcar_path
    nedos, cshift, incar_settings = options.nedos, options.cshift, options.incar_settings
    nbands, recommended_nbands = resolve_nbands(
        structure, potcar_path, nbands, technique="a LOPTICS calculation"
    )

    # `kpoints` being required (see the module docstring's part 2) stops a
    # Gamma-only mesh being *inherited*, but not chosen -- and a deliberate
    # choice still deserves the same caution photoemission.
    # generate_pdos_calculation gives for the identical problem, which this
    # was previously the only one of the two not to give at all.
    if is_single_gamma_kpoint(kpoints):
        warnings.warn(
            "generate_optical_calculation: kpoints is a single Gamma point "
            f"({kpoints.kpts[0]}) -- optical absorption converges far more "
            "slowly with k-point density than a total energy does (see this "
            "module's docstring part 2, and the same class of problem in "
            "photoemission.py's PDOS), so a Gamma-only LOPTICS dielectric "
            "function is very unlikely to be meaningful. Converge against a "
            "denser k-mesh before trusting this spectrum, the same way "
            "NBANDS needs converging.",
            stacklevel=2,
        )

    incar = optical_incar(nbands=nbands, nedos=nedos, cshift=cshift, user_incar_settings=incar_settings)

    def write_inputs(output_dir: Path) -> None:
        Poscar(structure).write_file(output_dir / "POSCAR")
        incar.write_file(output_dir / "INCAR")
        kpoints.write_file(output_dir / "KPOINTS")
        if potcar_path is not None:
            copy_potcar_if_needed(potcar_path, output_dir / "POTCAR")

    return OpticalSetup(
        write_inputs=write_inputs,
        provenance={"nbands": nbands, "nbands_recommended": recommended_nbands,
                    "nedos": nedos, "cshift": cshift, "vasp_binary": vasp_binary_for(kpoints, incar)},
        result_metadata={"incar": incar, "nbands": nbands},
    )


def read_optical(root: Path, manifest: dict | None, outcar_name: str,
                 local_field_effects: bool | None) -> OpticalData:
    if local_field_effects:
        raise ValueError("VASP LOPTICS parsing provides no local-field effects; use local_field_effects=False")
    structure = Structure.from_file(root / "POSCAR") if (root / "POSCAR").exists() else None
    path = root / outcar_name
    if not path.exists():
        raise FileNotFoundError(path)
    data = read_frequency_dependent_dielectric_function(path)
    metadata = {"local_field_effects": False, "response_approximation": "independent_particle"}
    # VASP 6.6.0 prints a LOPTICS table to OUTCAR at every 10th of its NEDOS
    # energies (300 rows for NEDOS = 3000); vasprun.xml holds them all and
    # is not read here. Checked here and not in the shared reader: a
    # core-hole run's table is on CH_NEDOS points, more than its NEDOS.
    nedos, points = _outcar_nedos(path), len(data.energies_eV)
    if nedos is not None and 1 < points < nedos:
        step = float(np.median(np.diff(data.energies_eV)))
        cshift = ((manifest or {}).get("provenance") or {}).get("cshift")
        against = "" if cshift is None else f", against the run's broadening of CSHIFT = {float(cshift):g} eV"
        warnings.warn(
            f"{path} holds the dielectric function at {points} of the run's NEDOS = {nedos} energies, "
            f"{step:.3g} eV apart{against}. VASP prints a thinned table to OUTCAR and every point only to "
            "vasprun.xml, which this package does not read for optics, so the spectrum is on the coarse "
            "grid: a feature narrower than that step is sampled at a point or two, and a peak position "
            "is known no better than the step.",
            UserWarning, stacklevel=2,
        )
        metadata["outcar_energy_grid"] = {"points_read": points, "nedos": nedos, "step_eV": step}
    return OpticalData(data.energies_eV, data.eps, structure, metadata)


_OUTCAR_NEDOS_RE = re.compile(r"number of dos\s+NEDOS\s*=\s*(\d+)")


def _outcar_nedos(path: Path) -> int | None:
    """NEDOS as the OUTCAR's parameter listing prints it; None for a file
    without that line."""
    from monty.io import zopen

    with zopen(path, "rt", errors="replace") as handle:
        for line in handle:
            match = _OUTCAR_NEDOS_RE.search(line)
            if match:
                return int(match.group(1))
            if "DIELECTRIC FUNCTION" in line:  # the listing comes before any table
                break
    return None
