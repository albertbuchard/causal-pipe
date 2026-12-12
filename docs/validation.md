# Validation and migration

A recovered adjacency, a conditional association and a causal effect are different quantities. The checks below use known data generators, negative controls and explicit error handling. They are regression checks, not a guarantee that a new study is identified.

## Reproduce the checks

From the project root, after [installation](installation.md):

```bash
python -m pip install pytest
MPLBACKEND=Agg python -m pytest -q -rs
python tests/validate_examples.py --pysr
PYTHONPATH=. python tests/panel_recovery.py
```

The example runner starts a fresh process per example, uses one worker, checks the saved manifests and numerical results, and verifies PNG content. It prints its temporary directory; use `--output` for a permanent, empty directory. Without `--pysr` it explicitly skips Julia. Use `pytest -m 'not lavaan'` for the fast suite. The marked tests exercise installed R packages, not mocks, and report unavailable packages as skips.

## Known-data examples

Results for the checked-in generators and seeds:

| Example | Reference | Observed |
| --- | --- | --- |
| Static super basic, easy, ordinal, nonlinear | 1, 6, 7, 3 generating adjacencies | All recovered |
| Static hard | 13 including the latent common cause adjacency | 10 recovered; missed Var1/Var7, Var2/Var3 and Var8/Var9 |
| Panel easy, medium, hard | 3, 8, 30 generating adjacencies | 3, 8, 29 recovered; 0, 3, 4 additional adjacencies |
| Static full mediation | Indirect 0.720, direct 0 | 0.666, -0.026 |
| Static partial mediation | Indirect 0.455, direct 0.450 | 0.502, 0.429 |
| Panel mediation | Indirect 0.4875, direct 0 | 0.483, -0.090 |
| Residual covariance | Known pair Var0/Ord3 | Already present in baseline. Separate missing-pair test improves BIC and rejects the forbidden pair. |
| Symbolic regression | Nonlinear interaction, 300 training and 150 held-out rows | Held-out R-squared 0.990 with known parents |

Graph counts ignore direction. Lag-1 self-edges are required in the panel demos and **are not independent discoveries**. The reference is the observed part of the generator, not the entire implied PAG. In the hard panel the weaker exposure lag-2 self-effect was missed. The example uses 24 waves after a sensitivity check: at 12 waves the same centered setup also missed both cross-variable lag-2 links. The longer series is illustrative, not a held-out performance evaluation.

Mediation examples use 100 bootstrap draws to keep teaching runs short. They compare raw estimates to known targets. Increase the draws for inference. A full label is compatible with an undetected small direct effect. In the numerical regression suite the seven ordered products for three serial mediators sum to the reduced-regression coefficient (about 7.37933); in the scale test the raw direct effect is 4.18758 while its standardized counterpart is 0.40049.

## Panel stress test

The continuous single-mediator benchmark uses 100 datasets per cell and 199 whole-subject draws per dataset. Each subject contributes ten waves. The 40-subject setting uses exposure AR coefficient 0.20 with complete data; the 80-subject setting uses 0.65 with 5% random missing outcomes. Settings change together, so the comparison cannot isolate the impact of one factor. The two-stage indirect target is 0.7 times 0.75 = 0.525 when present, zero otherwise. Direct effects are 0.45 when present. Data seeds start at 5000, resampling seeds at 8000, reused across cells.

This checks the lag builder, cluster sampling and classification against a fast Gaussian least-squares reference, **not** 199,000 lavaan fits. It does not include discovery or model selection uncertainty. Integration tests separately refit row, block and subject draws through lavaan. The fixed regression bounds are absolute bias below 0.05 and coverage at least 0.85 for correctly specified cells; they only detect large regressions.

Coverage is the fraction of nominal 95% percentile intervals containing the indirect target. MCSE is the plug-in Monte Carlo standard error for that fraction; a zero plug-in value at the boundary does not establish certainty. False positive is the fraction of zero-target intervals excluding zero, not the classification rate. Label counts are **full / partial / direct only / unclear**.

| Subjects | Generator | Bias | Coverage | MCSE | False positive | Labels |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 40 | full | -0.007 | 0.89 | 0.031 | n/a | 96 / 2 / 0 / 2 |
| 40 | partial | -0.007 | 0.89 | 0.031 | n/a | 0 / 100 / 0 / 0 |
| 40 | direct only | -0.006 | 0.88 | 0.032 | 0.12 | 0 / 8 / 88 / 4 |
| 40 | null | -0.006 | 0.88 | 0.032 | 0.12 | 10 / 2 / 2 / 86 |
| 40 | omitted history | 0.318 | 0.11 | 0.031 | n/a | 64 / 34 / 0 / 2 |
| 80 | full | 0.002 | 0.93 | 0.026 | n/a | 93 / 2 / 0 / 5 |
| 80 | partial | 0.002 | 0.93 | 0.026 | n/a | 0 / 100 / 0 / 0 |
| 80 | direct only | -0.004 | 0.87 | 0.034 | 0.13 | 0 / 8 / 87 / 5 |
| 80 | null | -0.004 | 0.87 | 0.034 | 0.13 | 11 / 1 / 5 / 83 |
| 80 | omitted history | 0.656 | 0.00 | 0.000 | n/a | 67 / 32 / 0 / 1 |

**The intervals undercovered in these runs.** False positives were 12% and 13%, above the nominal 5%. Treat small-panel findings as exploratory. More draws improve tail precision but cannot correct a misspecified regression. In the omitted-history control, mediator and outcome also depended on their own previous values (0.55 and 0.45); the fitted equations omitted both. Bias rose to 0.318 and 0.656. Cluster sampling does not repair omitted lagged confounding. Evaluate appropriate lagged controls or a specialized longitudinal model before interpreting effects. Neither centering nor block resampling turns tabular independence tests into time-series tests.

## Migrating previous studies

1. Preserve old artifacts and record their revision, variable order, preprocessing, graph constraints, seeds and estimator settings. Do not silently replace a published result.
2. Refit from raw data. Check `pipe.errors`, `run_manifest.json` and the current `pipe.output_path`. Repeated runs get separate directories. Compare by **variable name**, not array position. Read matrix values and labels from the new JSON object.
3. Recheck thresholded graphs, partially oriented edges, LiNGAM directions, pairwise estimates and simulated rankings. Check that a failed simulation was excluded. For SEM, compare coefficients on the same scale and verify the requested interval level, all serial paths, the selected model and the actual bootstrap unit.
4. For panels compare final subjects and rows, centering, lag schedule, missingness and imposed edges. Row intervals from earlier runs are not cluster intervals. Report changes to any previously shared conclusions, alongside the original analysis.
