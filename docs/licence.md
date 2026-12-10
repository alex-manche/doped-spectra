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

[AbiPy](https://github.com/abinit/abipy) is **GPL-2.0**, and holds Lumabi
(`abipy/lumi/`, `abipy/embedding/`), the method `photoluminescence.py`'s
four-point model and `dscf.py` bring to VASP. The port is clean-room:
every equation is written from the papers and from the theory pages of the
AbiPy Book, and no AbiPy source, docstring or test was copied or
translated. AbiPy is **imported at test time only**, in parity tests that
skip without it (the `parity` extra, which is not part of `all`). It is
not a runtime dependency and is in no runtime extra. Those tests call
AbiPy's public classes on the reference files AbiPy ships and compare
numbers; the files themselves are read from the installed package, not
copied here. Citation: J. Bouquiaux, M. Giantomassi, S. Poncé, Y. Jia,
M. Mikami and X. Gonze, "Lumabi: a Python package to streamline the
computation of phonon-resolved luminescence spectra of defects and dopants
in solids", *J. Open Source Softw.* 11(121), 9145 (2026),
doi:10.21105/joss.09145.

## Interatomic potentials (`--fill mlip`)

No potential and no weights ship with this package. The `mlip` extra
installs MACE (`mace-torch`, MIT). MatterSim and TurboMACE, which evaluates MACE
models by default (MIT, with LGPL-3.0-or-later and Apache-2.0 parts), are
installed separately.
Both download their weights on first use, under the weights' own
licence, which is not always the code's. `backends/mlip.py` records the
licence of every model it knows by name, and `unknown` for anything
else. Checked 2026-10-15:

| `--model` | weights | licence of the weights | source |
|---|---|---|---|
| `mace-mp-0-small`, `-medium`, `-large` | MACE-MP-0 | MIT | MACE documentation, foundation models |
| `mace-mpa-0` | MACE-MPA-0 | MIT | MACE documentation, foundation models |
| `mace-omat-0` | MACE-OMAT-0 | Academic Software License | MACE documentation, foundation models |
| (by file) | multihead MACE (`mace-mh-0`, `mace-mh-1`) | Academic Software License | ACEsuit/mace-foundations, release `mace_mh_1` |
| `mattersim-v1-1m`, `mattersim-v1-5m` | MatterSim-v1 | MIT, "intended for research and experimental purposes" | MatterSim model card |

A fine-tuned model inherits the licence of the model it started from:
from MACE-MPA-0 it stays MIT; from MACE-OMAT-0, as Turiansky et al.
(arXiv:2508.09113) did, it is under the Academic Software License, which
restricts commercial use. A model file is therefore recorded as
`unknown: a fine-tuned model inherits its foundation model's`.
Citations: I. Batatia et al., "A foundation model for atomistic
materials chemistry", arXiv:2401.00096; H. Yang et al., "MatterSim: A
deep learning atomistic model across elements, temperatures and
pressures", arXiv:2405.04967.
