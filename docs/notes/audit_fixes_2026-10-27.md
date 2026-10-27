# Audit fixes, 2026-10-27: issue checklist

Base: `ef48434` (the audited commit), branch `fix/audit-harmonisation`,
uncommitted. Each row: the confirmed problem, the routes, what was done, the
regression test, and what remains.

| # | Confirmed problem | Routes | Change | Regression | Remaining |
|---|---|---|---|---|---|
| 1 | `raman setup` accepted `--backend nep --model` and used DFT modes; atom count was the only cell check | `spec raman setup` | `_mode_source_from_args` forwards fill/backend/provider; `ir.require_same_cell` checks order, lattice, positions first | `test_cli_mode_sources.py::test_raman_setup_*` | -- |
| 2 | Tensor-model Raman ignored `--fill`, `--bulk-fc`, `--cutoff`, `--mlip-validation` | `spec raman parse --backend nep` | Mode source (DFT / whole cell / hybrid) separate from response; ambiguous combos refused; force or rank-1 model refused as tensor model | `test_tensor_raman_*` | TNEP normalisation unvalidated (P2) |
| 3 | `spec sample` accepted `--backend nep`, model flags for NMR/XPS/XAS, `--perturbed-radius` for NMR/XPS/XAS, and a `--fill` applying to nothing | `spec sample` | All forwarded or refused before loading | `test_sample_refuses_*` | -- |
| 4 | `pl`/`tas` listed as sample techniques | `spec sample --help` | Hidden from metavar, explained in help; refusal kept | `test_sample_help_*` | -- |
| 5 | Charge read from the first displacement run only, any exception swallowed | partial/hybrid/whole-cell | `_model_checks.run(s)_charge_info`: neutral/charged/unknown/unreadable/conflicting; all runs, header only | `test_model_checks.py` | -- |
| 6 | Whole-cell route had no charge, residual, reciprocity or validation checks; ASR residual measured after symmetrisation | `--backend nep` | Same policy as hybrid via `_model_checks`; raw diagnostics kept; corrections listed | `test_both_model_routes_*`, `test_the_whole_cell_route_*` | real-model reciprocity tolerance untested |
| 7 | Name-only model match counted as validated; no validation scope | both routes | `validation_status`; `validate_model` records scope | `test_validation_status_*`, `test_mlip.py` | compatibility change documented |
| 8 | Born donor's own charge not checked; donors unreachable from sample files | `ir parse --born-from`, `spec sample`, `spec report` | Charged donor refused, unknown recorded; per-charge `born_from` schema | `test_sample_donors.py` | neutral-donor response is an approximation |
| 9 | File concentration replaced a doped-solved total silently | defects files | Warning; `population` metadata with neutrality status | `test_an_override_*` | constrained re-solve not offered |
| 10 | `pydefect` floor undeclared; 0.9.9 can't read the 0.10.1 fixture | eFNV | `pydefect>=0.10.1`; load-time version diagnosis; pytest header | toolbox run | -- |
| 11 | Galore strict XPASS: version condition wrong for master builds | photoemission test | Behavioural probe of the upstream defect | both envs | upstream Galore release |
| 12 | Raman filter test used a degenerate manifold | test only | Strained (nondegenerate) case + explicit degenerate case | `test_nep.py` | default `f > 0` filter keeps a +0 acoustic mode |
| 13 | Stale docs (`--fill nep`, `spec mlip`, stress sign, MLIP scope, Raman-from-DFT-only, reciprocity wording, "install everything") | README, techniques, tutorial, dev, docstrings | Corrected; cookbook + protocols added | `test_cookbook.py` | -- |
