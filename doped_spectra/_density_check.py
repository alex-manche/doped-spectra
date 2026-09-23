"""Did these calculations converge to the state they were set up for?

Shared by ``xps.parse_xps_calculation`` and ``xas.parse_xas_calculation``,
because both build the same thing: a set of core-hole calculations on one
cell with the absorber moved, whose whole value is that everything except
the absorber cancels between them. It lives here rather than in either
module because neither owns it, and rather than in ``_outcar.py`` because
that module reads OUTCARs and does nothing else -- this one judges a set
of calculations, using ``_outcar.read_final_density`` to do it.

Two independent questions, because they fail independently:

* **Per calculation** -- does the final density integrate to the NELECT
  this run was handed? The reference is in the file's own header, so this
  needs no second calculation: it covers a one-site set and a single
  ``initial_state`` directory, and it is the only one of the two that can
  see a set where *every* member drifted the same way, which agrees with
  itself perfectly and is just as wrong.
* **Across a set** -- did they all land on the same electronic solution?
  A difference in converged electron count is a diverged SCF; a
  difference in magnetisation is a different magnetic solution.

Neither failure announces itself anywhere else. VASP writes the complete
"General timing" footer for a diverged run exactly as it does for a
converged one, and the discrepancy does not show up in the total energies,
so "the job finished" is not evidence and nothing downstream will notice.

Refusing rather than warning, with the tolerances exposed as an escape
hatch on both the Python and CLI boundaries: a quantity taken between two
different electronic solutions is not a noisy number, it is a meaningless
one, and the caller who has established that a spread is physical is the
only one in a position to say so.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

__all__ = ["ELECTRON_COUNT_TOL_E", "MAGNETISATION_TOL_MU_B", "refuse_unconverged_densities"]


# The two numbers are deliberately different, because the two quantities
# are:
#
# - the final electron count is *constrained*. It is NELECT, integrated on
#   the FFT grid. Its only legitimate variation is that integration's own
#   noise, measured across every real OUTCAR in tests/data: 2.2e-6
#   electrons out of 576 (CdTe_bulk_ICORELEVEL1_OUTCAR, which reports
#   576.0000022 against a header NELECT of 576), 8e-7 out of 564, 1.1e-5
#   out of 1296, and exactly 0 on the one- and two-electron hydrogen
#   cells. 1e-2 is three orders of magnitude looser than the worst of
#   those, so tripping it is not a close call -- it means the density
#   converged to is not the one that was asked for. The same tolerance
#   serves both the per-calculation check against that file's own NELECT
#   header and the spread across a set, because it is the same noise.
# - the total magnetisation is a *result*, not a constraint, and the core
#   hole sits on a different site in every calculation of the set, so a
#   few hundredths of a muB of genuine site-to-site variation is evidence
#   of nothing. The tolerance is set above that, and still far below the
#   >= 1.7 muB gaps that separate genuinely different magnetic solutions
#   of the same cell (0.000 / +2.000 / -1.726 / -1.904 muB on the nine-site
#   set that prompted this check).
ELECTRON_COUNT_TOL_E = 1e-2
MAGNETISATION_TOL_MU_B = 5e-2


def _magnetisation_text(magnetisation: tuple[float, ...] | None) -> str:
    """One component reads as a number; three read as the vector they are."""
    if magnetisation is None:
        return "not reported"
    if len(magnetisation) == 1:
        return f"{magnetisation[0]:+.4f}"
    return "(" + ", ".join(f"{component:+.4f}" for component in magnetisation) + ")"


def _row_label(indices: tuple[int, ...]) -> str:
    """``site 4``, or ``sites 4, 7, 9`` when several manifest entries read
    the same directory -- truncated-out sites share their representative's
    calculation (see ``xas.generate_xas_calculation``), and naming only
    whichever of them the manifest happened to list first would point the
    reader at a site that was never calculated."""
    if len(indices) == 1:
        return f"site {indices[0]}"
    return "sites " + ", ".join(str(index) for index in indices)


def refuse_unconverged_densities(
    root: Path,
    manifest_path: Path,
    entries: list[dict],
    outcar_name: str,
    electron_count_tol_e: float,
    magnetisation_tol_mu_b: float,
    *,
    consequence: str,
    rationale: str,
    caller: str,
    command: str,
) -> None:
    """Raise unless every calculation under ``root`` converged to the
    state its own inputs describe, and (for a multi-site set) to the same
    one as its neighbours.

    ``consequence`` completes "..., so <consequence>:" in the headline;
    ``rationale`` is the paragraph explaining why that follows; ``caller``
    and ``command`` name the Python function and CLI command whose
    tolerances the reader can raise. They differ between techniques
    because what the set is *for* differs -- the checks do not.

    One row per *directory*, not per manifest entry: re-reading one file
    several times would only pad the table with duplicates.
    """
    from ._outcar import read_final_density

    grouped: dict[str, list[int]] = {}
    for entry in entries:
        # The representative first: it is the site that was calculated,
        # and the others only borrow its output.
        index = int(entry["site_index"])
        bucket = grouped.setdefault(entry["dir"], [])
        if entry.get("is_representative", True):
            bucket.insert(0, index)
        else:
            bucket.append(index)

    rows = []
    for dir_name, indices in grouped.items():
        outcar_path = root / dir_name / outcar_name
        if not outcar_path.exists():
            raise FileNotFoundError(outcar_path)
        rows.append((tuple(indices), dir_name, read_final_density(outcar_path)))

    counts = [density.electrons for _, _, density in rows]
    magnetisations = [density.magnetisation for _, _, density in rows]
    reported = [value for value in magnetisations if value is not None]
    comparable = (
        len(reported) == len(magnetisations) and bool(reported)
        and len({len(value) for value in reported}) == 1
    )

    reasons: list[str] = []
    # Row positions to flag in the table. An outlier needs a majority to be
    # an outlier *from*: with two rows there is none, and marking both
    # would only repeat what a two-line table already says.
    odd_counts: set[int] = set()
    odd_magnetisation: set[int] = set()

    # --- Per calculation, against its own NELECT header -------------------
    drifted = [
        (indices, density) for indices, _, density in rows
        if density.electron_count_error is not None
        and abs(density.electron_count_error) > electron_count_tol_e
    ]
    if drifted:
        reasons.append(
            "the final density does not integrate to the electron count the "
            "run was given, at "
            + "; ".join(
                f"{_row_label(indices)} ({density.electrons:.4f} against a header "
                f"NELECT of {density.nelect:.4f}, off by "
                f"{density.electron_count_error:+.4g})"
                for indices, density in drifted
            )
            + f" -- more than the {electron_count_tol_e:g} allowed. NELECT is "
            "what the run was asked for and this is what it actually "
            "converged to; a gap between them is a diverged SCF, visible in "
            "that one calculation on its own"
        )

    if all(value is None for value in counts) and len(rows) > 1:
        # Not a refusal: this is what every OUTCAR in the set being
        # truncated or pruned looks like, and it is also what a synthetic
        # fixture looks like. Say the check did not run rather than
        # pretending it passed.
        warnings.warn(
            f"{manifest_path}: none of the {len(rows)} OUTCARs in this set "
            "carries a 'number of electron ... magnetization' line, so "
            "whether every site converged to the same electronic state "
            "could not be checked. A real VASP run writes that line for "
            "every charge density, so its absence in all of them usually "
            "means these files were truncated or pruned for archiving. "
            "What is derived from this result is unverified in that one "
            "respect.",
            stacklevel=3,
        )

    # --- Across the set ---------------------------------------------------
    # One calculation is not a set: there is no second solution for it to
    # disagree with. Its own NELECT check above still applied.
    if len(rows) > 1:
        if any(value is None for value in counts) and not all(value is None for value in counts):
            reasons.append(
                "some of these OUTCARs report a final electron count and "
                "others report none at all, so they are not the same kind of "
                "output -- the ones with no count were truncated, pruned, or "
                "never got as far as writing a charge density"
            )
        elif all(value is not None for value in counts):
            spread = max(counts) - min(counts)
            if spread > electron_count_tol_e:
                if len(rows) > 2:
                    median = float(np.median(counts))
                    odd_counts = {
                        position for position, value in enumerate(counts)
                        if abs(value - median) > electron_count_tol_e
                    }
                reasons.append(
                    f"the final electron count spans {spread:.4g} electrons "
                    f"across the set ({min(counts):.4f} to {max(counts):.4f}), "
                    f"more than the {electron_count_tol_e:g} allowed. Every "
                    "site here is the same cell with the core hole moved, so "
                    "every one was given the same NELECT; a density that "
                    "integrates to a different number than its neighbours has "
                    "diverged"
                    + _odd_clause(odd_counts, rows)
                )

        # ISPIN=1 prints the magnetisation field empty, so None is "not spin
        # polarised", not "zero" -- comparing the two as numbers would invent
        # a disagreement. All-None (the ordinary non-magnetic set) is fine; a
        # mixture is not, because it means some of these runs were polarised
        # and others were not.
        if reported and len(reported) != len(magnetisations):
            reasons.append(
                "some of these calculations report a total magnetisation and "
                "others report none, i.e. some ran spin-polarised (ISPIN=2) "
                "and some did not -- they are not the same calculation of the "
                "same system"
            )
        elif len({len(value) for value in reported}) > 1:
            # One number and three numbers are not two readings of one
            # quantity: a collinear moment has no direction to compare.
            reasons.append(
                "some of these calculations report one magnetisation "
                "component and others report three, i.e. some ran collinear "
                "and some non-collinear (LNONCOLLINEAR/LSORBIT) -- they are "
                "not the same calculation of the same system"
            )
        elif comparable:
            # The furthest-apart pair, by Euclidean distance, so a
            # non-collinear moment that merely rotates is caught as well as
            # one that changes size. For a single collinear component this
            # is exactly max - min, and the pair is the two extremes.
            furthest = max(
                ((first, second) for first in reported for second in reported),
                key=_distance,
            )
            spread = _distance(furthest)
            if spread > magnetisation_tol_mu_b:
                if len(rows) > 2:
                    median = np.median(np.asarray(reported, dtype=float), axis=0)
                    odd_magnetisation = {
                        position for position, value in enumerate(magnetisations)
                        if _distance((value, median)) > magnetisation_tol_mu_b
                    }
                extremes = " to ".join(_magnetisation_text(value) for value in furthest)
                reasons.append(
                    f"the total magnetisation spans {spread:.4g} muB across "
                    f"the set ({extremes}), more than the "
                    f"{magnetisation_tol_mu_b:g} allowed. These are different "
                    "magnetic solutions of the same system, not one system "
                    "seen from different sites"
                    + _odd_clause(odd_magnetisation, rows)
                )

    if not reasons:
        return

    odd = odd_counts | odd_magnetisation
    table = "\n".join(
        "    {}: {} electrons (NELECT {}), total magnetisation {} muB ({}){}".format(
            _row_label(indices),
            f"{density.electrons:.4f}" if density.electrons is not None else "not reported",
            f"{density.nelect:.4f}" if density.nelect is not None else "not reported",
            _magnetisation_text(density.magnetisation),
            f"{dir_name}/{outcar_name}",
            "   <-- differs from the rest of the set" if position in odd else "",
        )
        for position, (indices, dir_name, density) in enumerate(rows)
    )

    raise ValueError(
        f"{manifest_path}: the {len(rows)} core-hole calculation(s) here did "
        "not all converge to the electronic state they were set up for, so "
        f"{consequence}:\n"
        + "\n".join(f"  - {reason}" for reason in reasons)
        + "\n\n"
        + table
        + "\n\n"
        + rationale
        + " Neither failure above announces itself anywhere else in this "
        "directory: VASP writes the complete 'General timing' footer for a "
        "diverged run exactly as it does for a converged one, so 'the job "
        "finished' is not evidence, and the discrepancy does not show up in "
        "the total energies either. Re-run the calculations that disagree "
        "(same NELECT, same MAGMOM/NUPDOWN, a more conservative ALGO/AMIX, "
        "enough NELM to actually reach EDIFF) and parse again. If the spread "
        f"really is physical, raise electron_count_tol_e/"
        f"magnetisation_tol_mu_b on {caller} (or --electron-count-tol/"
        f"--magnetisation-tol on '{command}') deliberately -- the defaults "
        "refuse rather than warn because a quantity taken between two "
        "different electronic solutions is not a noisy number, it is a "
        "meaningless one."
    )


def _distance(pair) -> float:
    """Euclidean distance between two magnetisation readings."""
    return float(np.linalg.norm(np.asarray(pair[0], dtype=float) - np.asarray(pair[1], dtype=float)))


def _odd_clause(odd: set[int], rows: list) -> str:
    """Name the rows that sit away from the median, so "re-run the ones
    that disagree" points somewhere. Empty when no majority exists to
    judge against (fewer than three rows), or when every row is off."""
    if not odd or len(odd) == len(rows):
        return ""
    labels = [_row_label(rows[position][0]) for position in sorted(odd)]
    return f". The odd one(s) out, against the rest of the set: {', '.join(labels)}"
