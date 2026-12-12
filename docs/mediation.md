# Mediation Analysis

Mediation analysis tests a user-defined causal path, such as `x -> m -> y`.
It does not replace causal discovery. Discovery can support the path and provide
graph-conditioned effect evidence, but the mediation hypothesis is supplied by
the user.

## Static Mediation

```python
from causal_pipe import CausalPipe
from causal_pipe.pipe_config import (
    CausalPipeConfig, DataPreprocessingParams, FASSkeletonMethod,
    MediationAnalysisConfig,
    MediationSpec,
    VariableTypes,
)

config = CausalPipeConfig(
    variable_types=VariableTypes(continuous=["x", "m", "y"]),
    preprocessing_params=DataPreprocessingParams(standardize=False),
    skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
    strict=True,
    mediation_config=MediationAnalysisConfig(
        specs=[
            MediationSpec(
                treatment="x",
                mediators=["m"],
                outcome="y",
            )
        ],
        bootstrap_samples=1000, apply_background_knowledge=False,
    ),
    show_plots=False,
)

pipe = CausalPipe(config)
pipe.run_pipeline(df)
results = pipe.run_mediation_analysis()
```

CausalPipe fits and compares three SEM models:

- `direct_only`: `x -> y`, while retaining the mediator model.
- `full_mediation`: `x -> m -> y`, without the direct `x -> y` path.
- `partial_mediation`: `x -> m -> y` plus direct `x -> y`.

The result contains:

- `classification`: `direct_only`, `full_mediation`, `partial_mediation`, or
  `no_clear_mediation`.
- `effects`: direct effect, indirect effects, total indirect effect, total
  effect, and proportion mediated when available.
- `model_comparison`: AIC, BIC, CFI, RMSEA, SRMR, R2, and selected best model.
- `graph_evidence`: whether requested path edges were present in the discovered
  graph, plus optional effect-method values.
- `warnings`: missing graph paths, temporal fallback notes, or failed model fits.

Outputs are written under:

```text
<output_path>/<study_name>/mediation/<spec_name>/
```

including `mediation_results.json`, `model_comparison.csv`,
`path_coefficients.csv`, and `mediation_summary.txt`.

## Multiple Mediators

Serial models include every ordered subsequence through up to 10 mediators. Three mediators imply seven indirect products. Parallel models include one product per mediator, with all mediators in the outcome equation. They allow shared residual covariance between parallel mediators in every candidate. They do not infer a chain between mediators.

Parallel example:

```python
MediationSpec(
    treatment="x",
    mediators=["m1", "m2"],
    outcome="y",
    mode="parallel",
)
```

Serial mediation tests an ordered chain:

```python
MediationSpec(
    treatment="x",
    mediators=["m1", "m2"],
    outcome="y",
    mode="serial",
)
```

## Temporal Mediation

When `TemporalConfig` is enabled, mediation specs use original semantic names by
default. CausalPipe resolves those names to lag-expanded columns.

```python
from causal_pipe.pipe_config import TemporalConfig

config = CausalPipeConfig(
    variable_types=VariableTypes(continuous=["x", "m", "y"]),
    preprocessing_params=DataPreprocessingParams(standardize=False),
    skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
    strict=True,
    temporal_config=TemporalConfig(
        id_col="id",
        time_col="time",
        lags=[1, 2],
        within_person_center=False,  # choose the estimand before centering
    ),
    mediation_config=MediationAnalysisConfig(
        specs=[MediationSpec(treatment="x", mediators=["m"], outcome="y")]
    ),
)
```

Use `results = CausalPipe(config).run_mediation_analysis(data=panel)` to run discovery with the requested path. For a separate discovery check use `apply_background_knowledge=False`. Read the [validation study](validation.md) before interpreting longitudinal intervals.

Temporal defaults:

- When lags 1 and 2 exist, the path resolves to `x__lag2 -> m__lag1 -> y__t`.
- If only lag 1 exists, the path resolves to `x__lag1 -> m__t -> y__t` and the
  result warns that mediator and outcome are same-wave.

Override temporal mapping explicitly:

```python
from causal_pipe.pipe_config import MediationTemporalLags

MediationSpec(
    treatment="x",
    mediators=["m"],
    outcome="y",
    temporal_lags=MediationTemporalLags(
        treatment=2,
        mediators=[1],
        outcome=0,
    ),
)
```

If you already want to reference lag-expanded columns directly, set
`variables_are_lagged=True`.

For sparse schedules the two shortest available positive lags are used, with the older one assigned to treatment. With only one lag, the outcome and mediators share a wave. Explicit times are checked even for expanded names. Covariates default to treatment time. Set `MediationTemporalLags(..., covariates=[2])` for a single covariate measured two waves ago. Each covariate enters every regression. A future predictor or prohibited current-wave relation is rejected. Lag expansion alone does not adjust for omitted outcome history.

## Discovery and constraints

Pass raw data to `pipe.run_mediation_analysis(data=df, mediation_config=...)` or `analyze_mediation(df, config, hypothesis)` to start fresh. With `apply_background_knowledge=True`, these calls request forward edges before discovery. A previously fitted graph is reused only when data is omitted. Constraints cannot be retroactively applied. Inspect `graph_evidence` for the applied flag, any conflicting rules, and edge directions. A strict `require_discovered_path=True` spec requires independently oriented forward edges and disables forcing for the shared discovery. Resolve conflicting hypotheses in separate runs.

## Classification Rules

The partial fit supplies all paths in the decomposition. Raw estimates, SEs and intervals are on the SEM input scale (after preprocessing). Set `standardize=False` for original units. Standardized effects are separate. The mediated proportion is omitted for near-zero totals and inconsistent signs.

- Direct and indirect intervals excluding zero suggest partial mediation.
- Indirect support without a detectable direct effect suggests the full model. This does not establish a zero direct effect.
- Direct-only support requires an interval excluding zero for the reduced regression and an indirect interval covering zero.
- Missing fits or intervals, a failed strict path check or disagreement beyond `comparison_tolerance` (default 2 BIC units, AIC fallback) yield `no_clear_mediation`. With `compare_models=False` selection is disabled. Confidence labels are heuristics, not calibrated probabilities.

The `inference` object records the actual unit, seed, interval level (1 minus alpha), requested and usable draws. Zero draws requests analytic inference. Static bootstrap uses lavaan. For temporal data, subjects or contiguous windows are sampled jointly across candidates and each candidate is refit with lavaan. Intervals condition on the chosen variables, imputed data, graph and path. They do not include uncertainty from selection or imputation. Bootstrap percentile intervals drive the decision. Reported z and p values are normal approximations. Use many more than the examples' 100 teaching draws for stable tails. Always inspect warnings, including rejected draws and same-wave relationships.

A causal interpretation requires a defensible ordering, adequate adjustment for confounding and correctly specified equations. The panel example deliberately generates no additional mediator or outcome dynamics. In an autoregressive panel a direct coefficient can reflect omitted history even after centering. Examine alternatives and sensitivity before interpreting it.
