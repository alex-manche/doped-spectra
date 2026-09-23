#!/usr/bin/env python3
"""Apply the pass criterion to the two finished hydrogen calculations --
does VASP normalise A_iso by the cell's ``<S_z>``?

The criterion, stated once and applied by ``supercell_invariance``:

    |A_1 * <S_z>_1 - A_2 * <S_z>_2| / |A_1 * <S_z>_1| <= tolerance
    and   |A_2 / A_1 - 1/2| <= tolerance

i.e. the coupling *halves* between the one-atom and two-atom cells while
the product with ``<S_z>`` stays put. Both halves are asserted, because
either alone can pass for the wrong reason: a coupling that happened not
to change at all would satisfy neither, but a coupling that changed by
some other factor would still leave the product "constant to within a
loose tolerance" if the tolerance were doing the work.

**If it fails, stop.** The normalisation hypothesis is wrong, and
nothing in ``paramagnetic.py`` should be built on it. Do not adjust a
prefactor to close the gap -- diagnose which factor it is:

    ratio ~ 2      -> a units problem (<S_z> in hbar vs magnetisation in
                      muB, a factor g_e = 2)
    ratio ~ 2S     -> a convention problem ("per unpaired electron" vs
                      "per ion of spin S"). For hydrogen 2S = 1, which
                      is exactly why hydrogen cannot confuse the two --
                      and why it is the right test system.

``<S_z>`` comes from each OUTCAR's own total magnetisation, read through
``nmr_validity.classify_calculation`` (M = g_e * <S_z> * muB, so
``<S_z> = M/2``) rather than from the NUPDOWN that was requested -- what
the calculation converged to is what the coupling was normalised by, and
a run that fell out of its constraint should show up here rather than be
assumed away.

Secondary, and only a diagnostic: the free-hydrogen hyperfine splitting
is ~1420 MHz (the 21 cm line), so ``A`` for the one-atom cell should
land within a small factor of it. That check pins the order of magnitude
and, with the ratio interpretation above, says *which* convention VASP
used. It is not part of the pass criterion, because the exact factor
relating a computed A_iso to the measured splitting is itself
convention-dependent -- which is the thing being determined, so it
cannot also be an input.

Third diagnostic, on this package's parsing rather than on VASP:
**A_1c should be ~0 for hydrogen**, which has no core shell at all. A
non-zero core term here means the five columns (A_pw, A_1PS, A_1AE,
A_1c, A_tot) are being mapped in the wrong order -- a real risk, since
no real LHYPERFINE OUTCAR has ever been parsed by this package.

Usage
-----
    python analyse.py sz_convention_out
    python analyse.py sz_convention_out --tolerance 0.02
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

# The pass criterion's default tolerance. Two differently-sized cells at
# the same ENCUT do not converge identically, so this cannot be
# arbitrarily tight -- but a factor-2 or factor-2S error is 100% or
# more, so 2% leaves three orders of magnitude of headroom between "not
# converged" and "wrong convention".
DEFAULT_TOLERANCE = 0.02

# Free-hydrogen hyperfine splitting, MHz -- the 21 cm line. Used only as
# an order-of-magnitude diagnostic (see the module docstring), so the
# textbook value to four figures is all this needs; the precise CODATA
# figure would imply a precision this check does not claim.
FREE_HYDROGEN_SPLITTING_MHZ = 1420.4


@dataclass(frozen=True)
class Case:
    """One finished cell: its couplings and what it was normalised by."""

    directory: Path
    n_atoms: int
    s_z: float
    a_tot_mhz: float  # mean over sites; they are equivalent by construction
    a_tot_plus_1c_mhz: float
    a_1c_mhz: float

    @property
    def a_times_s_z(self) -> float:
        return self.a_tot_mhz * self.s_z


@dataclass(frozen=True)
class Verdict:
    one: Case
    two: Case
    tolerance: float

    @property
    def coupling_ratio(self) -> float:
        return self.two.a_tot_mhz / self.one.a_tot_mhz

    @property
    def product_deviation(self) -> float:
        """Relative change in ``A * <S_z>`` between the two cells."""
        return abs(self.two.a_times_s_z - self.one.a_times_s_z) / abs(self.one.a_times_s_z)

    @property
    def halving_deviation(self) -> float:
        return abs(self.coupling_ratio - 0.5)

    @property
    def passed(self) -> bool:
        return (
            self.product_deviation <= self.tolerance
            and self.halving_deviation <= self.tolerance
        )


def read_case(directory: str | Path) -> Case:
    """Parse one finished hyperfine calculation into a ``Case``."""
    from doped_spectra.nmr import parse_nmr_calculation
    from doped_spectra.nmr_validity import classify_calculation

    directory = Path(directory)
    result = parse_nmr_calculation(directory)
    if result.calc_type != "hyperfine":
        raise ValueError(
            f"{directory} is a {result.calc_type!r} calculation, not a "
            "hyperfine one"
        )

    classification = classify_calculation(directory / "OUTCAR")
    total_magnetisation = classification.evidence.get("total_magnetisation_mu_b")
    if total_magnetisation is None:
        # The collinear scalar is None for a non-collinear run too, and
        # that is a different failure with a different answer: <S_z> = M/2
        # assumes a quantisation axis, and three components mean there is
        # not one.
        components = classification.evidence.get("total_magnetisation_components_mu_b")
        if components:
            raise ValueError(
                f"{directory}/OUTCAR converged to a non-collinear "
                f"magnetisation {tuple(components)} muB: <S_z> = M/2 assumes "
                "a collinear quantisation axis, and there is none here."
            )
        raise ValueError(
            f"{directory}/OUTCAR reports no total magnetisation, so <S_z> "
            "cannot be established -- was this ISPIN=2?"
        )
    if abs(total_magnetisation) < 1e-6:
        raise ValueError(
            f"{directory}/OUTCAR converged to zero total magnetisation "
            "(M = 0): the moments cancelled, so <S_z> = 0 and there is "
            "nothing to normalise by. This is the antiferromagnetic "
            "solution NUPDOWN exists to prevent -- check it was applied."
        )

    def _mean(attribute: str) -> float:
        values = [getattr(site, attribute) for site in result.sites]
        if any(value is None for value in values):
            raise ValueError(f"{directory}: {attribute} missing on some site")
        return sum(values) / len(values)

    return Case(
        directory=directory,
        n_atoms=len(result.sites),
        # M = g_e * <S_z> * muB with g_e ~ 2, so <S_z> = M/2.
        s_z=total_magnetisation / 2.0,
        a_tot_mhz=_mean("a_tot_mhz"),
        a_tot_plus_1c_mhz=_mean("a_tot_plus_1c_mhz"),
        a_1c_mhz=_mean("a_1c_mhz"),
    )


def supercell_invariance(
    one: Case, two: Case, tolerance: float = DEFAULT_TOLERANCE
) -> Verdict:
    """The pass criterion (module docstring), as a value rather than a
    print: ``A`` halves, ``A * <S_z>`` does not move."""
    if one.a_tot_mhz == 0.0:
        raise ValueError(
            f"{one.directory}: A_tot is exactly zero, so no ratio can be "
            "formed -- the calculation produced no contact coupling at all"
        )
    return Verdict(one=one, two=two, tolerance=tolerance)


def report(verdict: Verdict) -> str:
    lines = [
        "<S_z> normalisation check (see this script's docstring)",
        "",
        f"  {'cell':<10} {'atoms':>5} {'<S_z>':>7} {'A_tot':>12} {'A*<S_z>':>12} {'A_1c':>10}",
    ]
    for case in (verdict.one, verdict.two):
        lines.append(
            f"  {case.directory.name:<10} {case.n_atoms:>5} {case.s_z:>7.3f} "
            f"{case.a_tot_mhz:>12.4f} {case.a_times_s_z:>12.4f} {case.a_1c_mhz:>10.4f}"
        )
    lines += [
        "",
        f"  A_2/A_1              = {verdict.coupling_ratio:.6f}   (expected 0.5)",
        f"  |Delta(A*<S_z>)|/A_1 = {verdict.product_deviation:.2e}  (expected 0, "
        f"tolerance {verdict.tolerance:g})",
        "",
        f"  VERDICT: {'PASS' if verdict.passed else 'FAIL'}",
    ]
    if not verdict.passed:
        lines += [
            "",
            "  The normalisation hypothesis is NOT supported. Do not write a",
            "  contact-shift conversion on top of it, and do not tune a",
            "  prefactor to close the gap -- diagnose the factor:",
            f"    ratio ~ 2  -> units (<S_z> in hbar vs M in muB, g_e = 2)",
            "    ratio ~ 2S -> convention (per unpaired electron vs per ion",
            "                  of spin S); for H, 2S = 1, so this system",
            "                  cannot confuse the two.",
        ]

    # Diagnostics, not criteria.
    absolute_ratio = abs(verdict.one.a_tot_mhz) / FREE_HYDROGEN_SPLITTING_MHZ
    lines += [
        "",
        "  Diagnostics (not part of the criterion):",
        f"    A_tot(1 H) / {FREE_HYDROGEN_SPLITTING_MHZ} MHz = {absolute_ratio:.4f}",
        "      ~1   : A is the splitting as measured",
        "      ~0.5 or ~2 : a factor g_e/2 or 2 somewhere -- see above",
        f"    A_1c(1 H) = {verdict.one.a_1c_mhz:.4f} MHz",
        "      should be ~0: hydrogen has no core shell, so a non-zero core",
        "      term means this package is reading the five contact columns",
        "      (A_pw, A_1PS, A_1AE, A_1c, A_tot) in the wrong order.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", help="the directory generate_inputs.py wrote")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--one-name", default="one_h")
    parser.add_argument("--two-name", default="two_h")
    args = parser.parse_args(argv)

    root = Path(args.output_dir)
    verdict = supercell_invariance(
        read_case(root / args.one_name),
        read_case(root / args.two_name),
        tolerance=args.tolerance,
    )
    print(report(verdict))
    # Non-zero on failure, so this can gate anything downstream.
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
