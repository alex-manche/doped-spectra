# Licence

Moved here from the README so the README itself stays a one-page overview.

This package is MIT throughout, to stay compatible with a possible upstream
contribution to doped; the licence text itself is [`../LICENSE`](../LICENSE),
held by Alex Manche and the Scanlon Materials Theory Group, and it ships in
built distributions as `dist-info/licenses/LICENSE`. Phonopy-Spectroscopy
(Skelton group) is also MIT, so its Raman finite-difference maths
(displacement generation, activity-tensor derivative, scalar averaging) is
**vendored**, not installed as a separate dependency: see
[`../doped_spectra/_vendored/spectroscopy/`
](../doped_spectra/_vendored/spectroscopy/), with the original licence
text in [`../doped_spectra/_vendored/LICENSE`
](../doped_spectra/_vendored/LICENSE) and full provenance (origin repo,
commit hash, exactly what was and wasn't vendored and why, modifications
made) in [`../doped_spectra/_vendored/README.md`
](../doped_spectra/_vendored/README.md). Every vendored file also
carries its own attribution header. Vendoring MIT code this way doesn't
change doped-spectra's own licence — it stays MIT.

[Galore](https://github.com/SMTG-UCL/galore) (also Scanlon Materials
Theory Group, used by `photoemission.py`) is **GPL v3, not MIT** —
despite the shared research lineage with Phonopy-Spectroscopy above, it
is *not* vendored: it's an optional runtime dependency only (the
`"photoemission"` extra, `pip install "doped-spectra[photoemission]"`),
imported lazily and never bundled with this package, which is the normal,
licence-compatible way to combine an MIT package with an optional GPL
tool — see `photoemission.py`'s module docstring part 1 for the full
reasoning. Citation: A. J. Jackson et al., *Galore*,
https://github.com/SMTG-UCL/galore; photoionisation cross-sections from
Yeh, J.J. and Lindau, I. (1985), *Atomic Data and Nuclear Data Tables*
32, 1-155, and J. H. Scofield (1973), Lawrence Livermore National
Laboratory Report No. UCRL-51326.

[PyTASER](https://github.com/WMD-group/PyTASER) (WMD group, **MIT**) is the
method `tas.py` implements, but it is **neither vendored nor a runtime
dependency**. `tas.py` is its own implementation on pymatgen's
`pymatgen.io.vasp.optics` primitives. PyTASER itself is a test-only
reference in the `tests` extra, the role `nonrad` plays for
`photoluminescence.py`: `tests/test_tas.py` reproduces its numbers where the
two agree. Two of its CdTe calculations are copied, under its MIT licence,
into `tests/data/CdTe_prim_LOPTICS/`. That directory carries PyTASER's
licence text, and `tests/data/README.md` has the provenance. Citation: S.
Aggarwal, S. R. Kavanagh, Y. W. Woo, L. G. Verga, A. M. Ganose and A. Walsh,
"PyTASER: Simulating transient absorption spectroscopy (TAS) for crystals
from first principles", *J. Open Source Softw.* 9, 5999 (2024),
doi:10.21105/joss.05999.

doped's own CdTe example thermodynamics (`examples/CdTe/
CdTe_LZ_thermo_wout_meta.json.gz`, **MIT**) is copied into
`tests/data/CdTe_doped_thermo/` for `from_doped.dark_defect_state`'s
tests, with doped's licence text alongside. Citation: S. R. Kavanagh et
al., "doped: Python toolkit for robust and repeatable charged defect
supercell calculations", *J. Open Source Softw.* 9, 6433 (2024),
doi:10.21105/joss.06433.
