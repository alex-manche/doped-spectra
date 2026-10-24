"""Transferable hyperfine constants, one magnetic bond pathway at a time.

The problem with one ferromagnetic cell
----------------------------------------
``paramagnetic.contact_shift`` turns *one* calculated A_iso into a shift.
That works when the cell you calculated is the cell you care about. It
stops working the moment the material is disordered: every cation
arrangement is a different cell, there are more of them than anyone will
ever run, and the shift of a given nucleus depends on which arrangement
its neighbours happen to be in.

The standard answer in the solid-state paramagnetic-NMR literature is to
stop treating A_iso as one number and decompose it into **per-pathway
contributions**. The Fermi-contact coupling at a nucleus X is, to a good
approximation, additive over the magnetic centres around it::

    A_X  =  sum_i  s_i * a_p(X,i)

``s_i`` is the direction (+1/-1) of centre ``i``'s spin in the
calculation that was run, and ``a_p`` is the contribution of one
M-X interaction of *pathway type* ``p`` -- a 90-degree M-O-X
superexchange-like pathway and a 180-degree one transfer very different
amounts of spin, which is exactly why they have to be separated.

Run several spin configurations of the same cell (ferromagnetic, then
individual centres flipped), read A_X out of each, and the relation above
becomes a linear system in the ``a_p``. Solve it once and you have
constants that can be recombined for any arrangement, including ones
never calculated.

Why the rank check happens at setup
------------------------------------
The design matrix depends only on **which configurations you plan to run**
and **how the pathways are classified** -- not on any of the numbers VASP
will produce. So whether a set of configurations can separate the
pathways at all is knowable before a single SCF starts, and
``design_matrix`` is checked there rather than after the cluster time is
spent. A rank-deficient set does not fail; it silently returns a
least-squares answer in which two pathways have been averaged into one,
which is the failure mode this module exists to make impossible.

Pathway classification is a choice, so it is an argument
---------------------------------------------------------
``"bridging_angle"`` follows the literature: for each (nucleus, centre)
pair, find the anions bonded to both and bin the M-anion-X angle. That is
the physical classifier -- the 90/180 distinction is an angle.
``"distance"`` bins by M-X separation instead, which is cruder but needs
no anion sublattice and is honest about what it is. Neither is a default:
they group different pairs together, and which grouping is right is a
statement about the material.

What this does not do
----------------------
Only the **isotropic contact** term is decomposed. The dipolar tensor is
parsed (``NMRSiteResult.a_dipolar_tensor_mhz``) but is a through-space
quantity that does not decompose along bond pathways in the same way, and
the pseudo-contact shift it feeds needs a g-tensor VASP does not compute
(see ``docs/nmr_validity.md``). Additivity itself is an approximation:
the residuals this module reports are the measurement of how good one,
and they are reported rather than hidden for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = [
    "PATHWAY_CLASSIFIERS",
    "Pathways",
    "PathwaySolution",
    "classify_pathways",
    "spin_configurations",
    "design_matrix",
    "check_separable",
    "solve_pathways",
    "predict_coupling",
]

PATHWAY_CLASSIFIERS = ("bridging_angle", "distance")


@dataclass(frozen=True)
class Pathways:
    """Which pathway each (nucleus, centre) pair belongs to.

    ``labels[(nucleus_index, centre_index)] = label``. ``names`` is the
    sorted set of labels, and fixes the **column order** of every design
    matrix and solution built from this object, so a pathway constant can
    never be read against the wrong column.
    """

    labels: dict[tuple[int, int], str]
    names: tuple[str, ...]
    classifier: str
    details: dict = field(default_factory=dict)

    def centres_of(self, nucleus: int, name: str) -> tuple[int, ...]:
        """The centres that reach ``nucleus`` by pathway ``name``."""
        return tuple(
            centre for (nuc, centre), label in sorted(self.labels.items())
            if nuc == nucleus and label == name
        )


def _bridging_angles(structure, nucleus: int, centre: int, anion_cutoff_a: float) -> list[float]:
    """Every M-anion-X angle (degrees) through an anion bonded to both.

    "Bonded" is a plain distance cutoff, stated by the caller: this
    module does not own a bond-valence model, and a cutoff that is wrong
    for the material would otherwise be wrong invisibly.
    """
    from pymatgen.core import Element

    angles = []
    for index, site in enumerate(structure):
        if index in (nucleus, centre):
            continue
        element = site.specie
        # Anions only: a cation bridging two cations is not a
        # superexchange pathway, and including it would invent one.
        electronegativity = getattr(Element(element.symbol), "X", None)
        if electronegativity is None or electronegativity < 2.0:
            continue
        to_nucleus = structure.get_distance(index, nucleus)
        to_centre = structure.get_distance(index, centre)
        if to_nucleus > anion_cutoff_a or to_centre > anion_cutoff_a:
            continue
        angles.append(float(structure.get_angle(centre, index, nucleus)))
    return sorted(angles)


def classify_pathways(
    structure,
    nucleus_indices: Sequence[int],
    centre_indices: Sequence[int],
    *,
    classifier: str,
    max_distance_a: float,
    anion_cutoff_a: float | None = None,
    angle_bins_deg: Sequence[float] | None = None,
    distance_tolerance_a: float = 0.1,
) -> Pathways:
    """Group every (nucleus, centre) pair within ``max_distance_a`` into
    pathway types.

    Parameters
    ----------
    classifier
        ``"bridging_angle"`` or ``"distance"``. No default -- see the
        module docstring.
    max_distance_a
        Centres further than this from a nucleus contribute no pathway.
        Required: it is the point at which you are asserting the contact
        transfer has died off, which is a property of the material.
    anion_cutoff_a
        ``"bridging_angle"`` only: M-anion and anion-X distances up to
        this count as bonded.
    angle_bins_deg
        ``"bridging_angle"`` only: bin edges in degrees, default
        ``(0, 120, 180)`` -- i.e. the conventional 90-degree and
        180-degree families split at 120.
    distance_tolerance_a
        ``"distance"`` only: pairs whose separation differs by less than
        this share a shell.
    """
    if classifier not in PATHWAY_CLASSIFIERS:
        raise ValueError(
            f"classifier must be one of {list(PATHWAY_CLASSIFIERS)}, got "
            f"{classifier!r}. There is no default: the two group different "
            "pairs together, and which grouping is right is a statement "
            "about the material, not a convenience."
        )
    if classifier == "bridging_angle" and anion_cutoff_a is None:
        raise ValueError(
            'classifier="bridging_angle" needs anion_cutoff_a: which anions '
            "count as bridging is a bond-length question this module will "
            "not answer for you."
        )

    edges = tuple(angle_bins_deg) if angle_bins_deg is not None else (0.0, 120.0, 180.0)
    labels: dict[tuple[int, int], str] = {}
    details: dict[str, dict] = {}
    for nucleus in nucleus_indices:
        for centre in centre_indices:
            if nucleus == centre:
                continue
            distance = float(structure.get_distance(nucleus, centre))
            if distance > max_distance_a:
                continue
            species = structure[centre].specie.symbol
            if classifier == "distance":
                shell = round(distance / distance_tolerance_a) * distance_tolerance_a
                label = f"{species}@{shell:.2f}A"
                detail = {"distance_a": distance}
            else:
                angles = _bridging_angles(structure, nucleus, centre, anion_cutoff_a)
                if not angles:
                    # No shared anion: not a superexchange pathway at all.
                    # Skipped rather than binned, and recorded so the
                    # omission is visible.
                    details.setdefault("unbridged_pairs", []).append(
                        {"nucleus": int(nucleus), "centre": int(centre),
                         "distance_a": distance}
                    )
                    continue
                widest = max(angles)
                index = int(np.digitize([widest], edges[1:-1])[0]) if len(edges) > 2 else 0
                low = edges[index]
                high = edges[index + 1] if index + 1 < len(edges) else edges[-1]
                label = f"{species}-{low:.0f}-{high:.0f}deg"
                detail = {"distance_a": distance, "angles_deg": angles, "widest_deg": widest}
            labels[(int(nucleus), int(centre))] = label
            details.setdefault("pairs", {})[f"{nucleus}-{centre}"] = {**detail, "label": label}

    if not labels:
        raise ValueError(
            "no (nucleus, centre) pair was classified: every pair is beyond "
            f"max_distance_a={max_distance_a} A"
            + (", or has no bridging anion within anion_cutoff_a"
               if classifier == "bridging_angle" else "")
            + ". Nothing can be decomposed from that."
        )
    return Pathways(labels, tuple(sorted(set(labels.values()))), classifier, details)


def spin_configurations(n_centres: int, mode: str = "single_flip") -> np.ndarray:
    """``(n_configurations, n_centres)`` array of +1/-1 spin directions.

    ``"single_flip"`` is the ferromagnetic reference plus one
    configuration per centre with that centre reversed -- ``n + 1``
    calculations, and the smallest set that can separate ``n`` centres
    whose pathways all differ. ``"ferromagnetic"`` is the reference
    alone, which separates nothing and is offered only so that the
    degenerate case has a name instead of being spelled by hand.
    """
    if n_centres < 1:
        raise ValueError(f"n_centres must be positive, got {n_centres}")
    reference = np.ones((1, n_centres), dtype=int)
    if mode == "ferromagnetic":
        return reference
    if mode != "single_flip":
        raise ValueError(f"mode must be 'single_flip' or 'ferromagnetic', got {mode!r}")
    flips = np.ones((n_centres, n_centres), dtype=int)
    np.fill_diagonal(flips, -1)
    return np.vstack([reference, flips])


def design_matrix(
    pathways: Pathways,
    nucleus_indices: Sequence[int],
    centre_indices: Sequence[int],
    configurations: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """``(D, rows)`` with ``D @ a`` the predicted couplings.

    One row per (nucleus, configuration); one column per pathway name, in
    ``pathways.names`` order. ``D[r, p]`` is the **signed count** of
    centres reaching that row's nucleus by pathway ``p``, summed with the
    spin directions of that row's configuration -- which is the whole of
    the additive model, written down once.
    """
    configurations = np.asarray(configurations, dtype=int)
    if configurations.ndim != 2 or configurations.shape[1] != len(centre_indices):
        raise ValueError(
            f"configurations must be (n_configurations, {len(centre_indices)}), "
            f"got {configurations.shape}"
        )
    if not np.isin(configurations, (-1, 1)).all():
        raise ValueError("spin configurations must contain only +1 and -1")

    centre_position = {int(c): i for i, c in enumerate(centre_indices)}
    rows: list[tuple[int, int]] = []
    matrix = []
    for nucleus in nucleus_indices:
        for config_index, spins in enumerate(configurations):
            row = np.zeros(len(pathways.names))
            for (nuc, centre), label in pathways.labels.items():
                if nuc != nucleus:
                    continue
                row[pathways.names.index(label)] += spins[centre_position[centre]]
            rows.append((int(nucleus), config_index))
            matrix.append(row)
    return np.asarray(matrix), rows


def check_separable(
    pathways: Pathways,
    nucleus_indices: Sequence[int],
    centre_indices: Sequence[int],
    configurations: np.ndarray,
) -> dict:
    """Raise unless ``configurations`` can separate every pathway.

    Called at **setup**, before any calculation runs: the design matrix
    depends on the configurations and the classification alone, so a set
    that cannot separate the pathways is knowable for free and is worth
    knowing before the cluster time is spent rather than after.
    """
    matrix, rows = design_matrix(pathways, nucleus_indices, centre_indices, configurations)
    rank = int(np.linalg.matrix_rank(matrix))
    n_pathways = len(pathways.names)
    conditioning = (
        float(np.linalg.cond(matrix)) if rank == n_pathways and matrix.shape[0] >= n_pathways
        else float("inf")
    )
    if rank < n_pathways:
        raise ValueError(
            f"these {len(configurations)} spin configuration(s) cannot "
            f"separate the {n_pathways} pathway(s) "
            f"{list(pathways.names)}: the design matrix has rank {rank}. "
            "Least squares would still return an answer -- one in which the "
            "pathways it cannot tell apart have been averaged into each "
            "other, with nothing in the output saying so. Add "
            "configurations that flip the indistinguishable centres "
            "independently (spin_configurations(..., 'single_flip') does "
            "this for every centre), or merge the pathways that this cell "
            "genuinely cannot distinguish."
        )
    return {
        "rank": rank, "n_pathways": n_pathways, "n_rows": matrix.shape[0],
        "condition_number": conditioning, "pathway_names": list(pathways.names),
    }


@dataclass(frozen=True)
class PathwaySolution:
    """Per-pathway hyperfine constants, and how well they fit."""

    constants_mhz: dict[str, float]
    residuals_mhz: np.ndarray  # observed - predicted, per row
    rows: list[tuple[int, int]]  # (nucleus_index, configuration_index) per row
    rank: int
    condition_number: float
    max_abs_residual_mhz: float
    rms_residual_mhz: float

    def as_metadata(self) -> dict:
        return {
            "constants_mhz": dict(self.constants_mhz),
            "rank": self.rank,
            "condition_number": self.condition_number,
            "max_abs_residual_mhz": self.max_abs_residual_mhz,
            "rms_residual_mhz": self.rms_residual_mhz,
            "n_rows": len(self.rows),
        }


def solve_pathways(
    pathways: Pathways,
    nucleus_indices: Sequence[int],
    centre_indices: Sequence[int],
    configurations: np.ndarray,
    couplings_mhz: dict[tuple[int, int], float],
    *,
    max_residual_mhz: float | None = None,
) -> PathwaySolution:
    """Least-squares solve for the per-pathway constants.

    ``couplings_mhz[(nucleus_index, configuration_index)]`` is the A_iso
    read out of that configuration's calculation for that nucleus.

    ``max_residual_mhz`` refuses the fit when the largest residual
    exceeds it. That is the additivity assumption being tested rather
    than assumed: the model says one nucleus's coupling is a signed sum
    over its neighbours, and a residual far above the numerical noise of
    the calculations says it is not, for this material, at this level of
    theory. Left as ``None`` the fit is returned with its residuals for
    the caller to judge.
    """
    check_separable(pathways, nucleus_indices, centre_indices, configurations)
    matrix, rows = design_matrix(pathways, nucleus_indices, centre_indices, configurations)

    missing = [row for row in rows if row not in couplings_mhz]
    if missing:
        raise ValueError(
            f"no coupling given for {len(missing)} (nucleus, configuration) "
            f"pair(s), e.g. {missing[:5]}. Every row of the design matrix "
            "needs its measured left-hand side; a fit over a subset is a "
            "different fit and should be asked for by passing a smaller "
            "nucleus_indices/configurations."
        )
    observed = np.array([couplings_mhz[row] for row in rows], dtype=float)
    if not np.isfinite(observed).all():
        raise ValueError("couplings_mhz contains non-finite values")

    solution, _, rank, singular = np.linalg.lstsq(matrix, observed, rcond=None)
    residuals = observed - matrix @ solution
    max_abs = float(np.max(np.abs(residuals))) if residuals.size else 0.0
    rms = float(np.sqrt(np.mean(residuals**2))) if residuals.size else 0.0
    conditioning = float(singular[0] / singular[-1]) if singular.size and singular[-1] else float("inf")

    if max_residual_mhz is not None and max_abs > max_residual_mhz:
        worst = rows[int(np.argmax(np.abs(residuals)))]
        raise ValueError(
            f"the additive pathway model does not fit: largest residual "
            f"{max_abs:.4g} MHz (nucleus {worst[0]}, configuration "
            f"{worst[1]}), against the {max_residual_mhz:g} allowed. The "
            "model says a nucleus's contact coupling is a signed sum over "
            "its neighbouring centres; a residual this size says it is not, "
            "for this material at this level of theory. Either the pathway "
            "classification merges pairs that are not equivalent, or "
            "max_distance_a cuts off centres that still transfer spin, or "
            "additivity itself has broken down here."
        )
    return PathwaySolution(
        constants_mhz={name: float(value) for name, value in zip(pathways.names, solution)},
        residuals_mhz=residuals,
        rows=rows,
        rank=int(rank),
        condition_number=conditioning,
        max_abs_residual_mhz=max_abs,
        rms_residual_mhz=rms,
    )


def predict_coupling(
    solution: PathwaySolution,
    pathways: Pathways,
    nucleus: int,
    centre_indices: Sequence[int],
    spins: Sequence[int],
) -> float:
    """A_iso (MHz) for ``nucleus`` in an arbitrary spin arrangement.

    The point of the decomposition: this arrangement need never have been
    calculated. ``spins`` is +1/-1 per entry of ``centre_indices``.
    """
    spins = np.asarray(spins, dtype=int)
    if spins.shape != (len(centre_indices),):
        raise ValueError(f"spins must have one entry per centre ({len(centre_indices)})")
    if not np.isin(spins, (-1, 1)).all():
        raise ValueError("spins must contain only +1 and -1")
    centre_position = {int(c): i for i, c in enumerate(centre_indices)}
    total = 0.0
    for (nuc, centre), label in pathways.labels.items():
        if nuc != nucleus:
            continue
        total += spins[centre_position[centre]] * solution.constants_mhz[label]
    return float(total)


# ---------------------------------------------------------------------------
# Setup and parse: one hyperfine calculation per spin configuration
# ---------------------------------------------------------------------------

_MANIFEST_SCHEMA_VERSION = 1


def generate_pathway_calculation(
    structure,
    output_dir: str | Path,
    *,
    pathways: Pathways,
    nucleus_indices: Sequence[int],
    centre_indices: Sequence[int],
    configurations: np.ndarray,
    ngyromag: Sequence[float],
    magmom_centre_mu_b: float,
    magmom_other_mu_b: float = 0.0,
    incar_settings: dict | None = None,
    kpoints=None,
    potcar_path=None,
) -> dict:
    """One ``LHYPERFINE`` calculation per spin configuration, plus
    ``hyperfine_pathways_manifest.yaml``.

    **The separability check runs before anything is written.** Whether
    these configurations can separate these pathways depends on the
    design matrix alone, so a set that cannot is refused here rather than
    after the calculations have run (module docstring).

    ``magmom_centre_mu_b`` is the initial moment placed on a magnetic
    centre; each configuration writes it signed by that configuration's
    spin vector, and ``magmom_other_mu_b`` on every other atom.
    ``NUPDOWN`` is deliberately **not** set: constraining the total
    moment would fight the flip this method depends on. What converged is
    checked instead, at parse time.
    """
    from pymatgen.io.vasp.inputs import Kpoints, Poscar

    from ._files import copy_potcar_if_needed, poscar_sha256
    from .inputs import nmr_hyperfine_incar

    configurations = np.asarray(configurations, dtype=int)
    separability = check_separable(pathways, nucleus_indices, centre_indices, configurations)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    centre_position = {int(c): i for i, c in enumerate(centre_indices)}
    width = max(3, len(str(len(configurations) - 1)))
    entries = []
    for config_index, spins in enumerate(configurations):
        magmom = [
            float(magmom_centre_mu_b) * int(spins[centre_position[index]])
            if index in centre_position else float(magmom_other_mu_b)
            for index in range(len(structure))
        ]
        name = f"config-{config_index:0{width}d}"
        directory = output_dir / name
        directory.mkdir(exist_ok=True)
        incar = nmr_hyperfine_incar(
            ngyromag, {"ISPIN": 2, "MAGMOM": magmom, **(incar_settings or {})}
        )
        kpts = kpoints if kpoints is not None else Kpoints.gamma_automatic((1, 1, 1))
        Poscar(structure).write_file(directory / "POSCAR")
        incar.write_file(directory / "INCAR")
        kpts.write_file(directory / "KPOINTS")
        if potcar_path is not None:
            copy_potcar_if_needed(potcar_path, directory / "POTCAR")
        entries.append({
            "configuration_index": config_index,
            "dir": name,
            "spins": [int(s) for s in spins],
            "magmom": magmom,
        })

    manifest = {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "provenance": {
            "generated_by": "doped_spectra.hyperfine_pathways.generate_pathway_calculation",
            "poscar_sha256": poscar_sha256(structure),
            "nucleus_indices": [int(i) for i in nucleus_indices],
            "centre_indices": [int(i) for i in centre_indices],
            "pathway_classifier": pathways.classifier,
            "pathway_names": list(pathways.names),
            "pathway_labels": {f"{n}-{c}": label for (n, c), label in sorted(pathways.labels.items())},
            "ngyromag": [float(v) for v in ngyromag],
            "magmom_centre_mu_b": float(magmom_centre_mu_b),
            "magmom_other_mu_b": float(magmom_other_mu_b),
            "separability": separability,
        },
        "entries": entries,
    }
    import yaml

    manifest_path = output_dir / "hyperfine_pathways_manifest.yaml"
    with open(manifest_path, "w") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    return {"output_dir": output_dir, "manifest_path": manifest_path,
            "entries": entries, "separability": separability}


def _refuse_collapsed_configurations(root: Path, manifest: dict, results: dict) -> None:
    """Refuse a set where an SCF did not converge to the spin arrangement
    it was set up for.

    A flipped centre that fell back into the ferromagnetic solution
    produces a perfectly normal OUTCAR and a coupling that belongs to a
    configuration nobody asked for. Nothing else notices: the fit simply
    absorbs it into the pathway constants.
    """
    centres = manifest["provenance"]["centre_indices"]
    wrong = []
    for entry in manifest["entries"]:
        result = results[entry["configuration_index"]]
        moments = {
            site["index"]: site["moment_mu_b"]
            for site in ((result.metadata or {}).get("nmr_validity") or {}).get("magnetic_sites", [])
        }
        for centre, intended in zip(centres, entry["spins"]):
            moment = moments.get(centre)
            if moment is None:
                wrong.append((entry["dir"], centre, intended, None))
            elif np.sign(moment) != np.sign(intended):
                wrong.append((entry["dir"], centre, intended, moment))
    if wrong:
        rows = "\n".join(
            f"    {directory}: centre {centre} was set up {'up' if intended > 0 else 'down'}"
            + (", converged moment not reported" if moment is None
               else f", converged to {moment:+.3f} muB")
            for directory, centre, intended, moment in wrong
        )
        raise ValueError(
            f"{root}: {len(wrong)} magnetic centre(s) did not converge to the "
            "spin direction their configuration was set up for:\n" + rows + "\n\n"
            "The pathway decomposition reads the spin arrangement off the "
            "manifest and the coupling off the OUTCAR; when the two describe "
            "different states, the fit absorbs the difference into the "
            "pathway constants and reports nothing. A flipped centre falling "
            "back into the ferromagnetic solution is the usual cause -- raise "
            "the initial moment, or converge more conservatively (ALGO, AMIX, "
            "NELM). A missing moment usually means LORBIT was unset."
        )


def parse_pathway_calculation(
    root: str | Path,
    structure=None,
    outcar_name: str = "OUTCAR",
    *,
    max_residual_mhz: float | None = None,
    include_core_polarisation: bool,
    allow_unconverged: bool = False,
) -> dict:
    """Read every configuration, check each converged to the arrangement
    it was set up for, and solve for the pathway constants.

    ``include_core_polarisation`` has no default for the same reason
    ``paramagnetic.contact_shift`` gives it none: VASP excludes A_1c from
    A_tot, it can be a large fraction of the coupling with the opposite
    sign, and which convention to fit is a decision about what the
    constants will be compared against.

    A configuration whose SCF stopped at NELM short of EDIFF is refused, as
    ``parse_nmr_calculation`` refuses it; ``allow_unconverged=True`` reads
    it anyway, recorded in that configuration's result metadata.
    """
    from ._manifest import read_manifest
    from .nmr import parse_nmr_calculation

    root = Path(root)
    manifest_path = root / "hyperfine_pathways_manifest.yaml"
    manifest = read_manifest(
        manifest_path, _MANIFEST_SCHEMA_VERSION,
        not_found_hint="run generate_pathway_calculation first",
    )
    provenance = manifest["provenance"]
    nucleus_indices = provenance["nucleus_indices"]
    centre_indices = provenance["centre_indices"]
    pathways = Pathways(
        labels={
            (int(key.split("-")[0]), int(key.split("-")[1])): label
            for key, label in provenance["pathway_labels"].items()
        },
        names=tuple(provenance["pathway_names"]),
        classifier=provenance["pathway_classifier"],
    )

    results = {}
    couplings: dict[tuple[int, int], float] = {}
    for entry in manifest["entries"]:
        result = parse_nmr_calculation(
            root / entry["dir"], structure=structure, outcar_name=outcar_name,
            allow_unconverged=allow_unconverged,
        )
        if result.calc_type != "hyperfine":
            raise ValueError(
                f"{root / entry['dir']} is a {result.calc_type!r} calculation, "
                "not a hyperfine one -- a pathway decomposition has nothing to "
                "decompose without A_iso."
            )
        results[entry["configuration_index"]] = result
        for nucleus in nucleus_indices:
            site = result.sites[nucleus]
            if site.a_tot_mhz is None:
                raise ValueError(
                    f"{root / entry['dir']}: no contact coupling parsed for "
                    f"nucleus {nucleus}, so this configuration cannot "
                    "contribute its row to the fit."
                )
            coupling = float(site.a_tot_mhz)
            if include_core_polarisation:
                if site.a_1c_mhz is None:
                    raise ValueError(
                        f"{root / entry['dir']}: include_core_polarisation=True "
                        f"but nucleus {nucleus} has no A_1c column."
                    )
                coupling += float(site.a_1c_mhz)
            couplings[(int(nucleus), int(entry["configuration_index"]))] = coupling

    _refuse_collapsed_configurations(root, manifest, results)

    configurations = np.array([entry["spins"] for entry in manifest["entries"]], dtype=int)
    solution = solve_pathways(
        pathways, nucleus_indices, centre_indices, configurations, couplings,
        max_residual_mhz=max_residual_mhz,
    )
    return {
        "solution": solution, "pathways": pathways, "couplings_mhz": couplings,
        "configurations": configurations, "nucleus_indices": nucleus_indices,
        "centre_indices": centre_indices, "manifest_path": manifest_path,
        "include_core_polarisation": include_core_polarisation,
    }
