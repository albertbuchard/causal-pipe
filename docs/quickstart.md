# Quick start

Start with complete continuous data. The example below uses the public API, writes results without opening windows, and raises if any pipeline stage fails. Install the package and Graphviz as described in [installation](installation.md). Only the SEM examples require lavaan.

## 1. Cross-sectional analysis

One row represents one independent observation. This example generates a driver, a mediator and an outcome. The graph is estimated without telling discovery their order.

```python
import numpy as np
import pandas as pd
from causal_pipe import CausalPipe
from causal_pipe.pipe_config import (
    CausalPipeConfig, DataPreprocessingParams, FASSkeletonMethod,
    PearsonCausalEffectMethod, VariableTypes,
)

rng = np.random.default_rng(42)
x = rng.normal(size=500)
m = 0.8*x + rng.normal(size=500)
data = pd.DataFrame({"x": x, "m": m, "y": 0.9*m + rng.normal(size=500)})
config = CausalPipeConfig(
    variable_types=VariableTypes(continuous=["x", "m", "y"]),
    preprocessing_params=DataPreprocessingParams(handling_missing="drop", standardize=False),
    skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz", n_jobs=1),
    causal_effect_methods=[PearsonCausalEffectMethod()],
    study_name="first_analysis", output_path="./output",
    show_plots=False, save_plots=False, strict=True,
)
pipe = CausalPipe(config)
pipe.run_pipeline(data)
print(pipe.directed_graph)
print(pd.DataFrame(pipe.causal_effects["pearson"], index=data.columns, columns=data.columns))
print(pipe.output_path)
```

A circle marks an unresolved endpoint. A retained pair's correlation is a conditional association, not a causal coefficient. For a pair, each endpoint is residualized on its own other parents and unresolved neighbors. In this example FCI leaves both links unresolved: for x and m the code correlates x with the residual of m regressed on y. The result is about 0.360, **not** the generating coefficient 0.8. Nonadjacent cells are masked to zero. Do not infer direction from the symmetric matrix. Set `save_plots=True` for PNGs. Use `filter_method="mutual_info"` for feature screening and `MICausalEffectMethod()` for graph-conditioned mutual information.

## 2. Test the mediation hypothesis

Install R packages `lavaan` and `dplyr` before fitting. Reuse discovery from step 1 to keep the graph independent of the proposed path.

```python
from causal_pipe.pipe_config import MediationAnalysisConfig, MediationSpec

hypothesis = MediationAnalysisConfig(
    specs=[MediationSpec(treatment="x", mediators=["m"], outcome="y")],
    bootstrap_samples=1000, apply_background_knowledge=False,
)
report = pipe.run_mediation_analysis(mediation_config=hypothesis)
analysis = report["analyses"]["1_x_m_y"]
print(analysis["effects"]["total_indirect_effect"])
print(analysis["classification"], analysis["warnings"])
```

The generating indirect effect is 0.8 times 0.9 = 0.72 in raw units. Check the interval and candidate fits. A nonsignificant direct estimate is not proof of an exactly zero direct effect. See [mediation](mediation.md).

## 3. Repeated measurements or a single series

For a long-format dataframe `panel` containing `person, week, x, m, y`, use unique subject/time keys. For a single equally spaced series omit `id_col`.

```python
from causal_pipe.pipe_config import TemporalConfig

config.temporal_config = TemporalConfig(time_col="week", id_col="person", lags=[1, 2])
config.study_name = "panel_analysis"
panel_pipe = CausalPipe(config)
panel_pipe.run_pipeline(panel)
print(panel_pipe.temporal_metadata)
panel_report = panel_pipe.run_mediation_analysis(mediation_config=hypothesis)
print(panel_report["analyses"]["1_x_m_y"]["inference"])
```

This tests `x__lag2 -> m__lag1 -> y__t`. Inspect the [time-series guide](temporal.md) for autocorrelation, centering, gaps and resampling choices.

## 4. Optional nonlinear estimation

Install PySR and Julia separately. Start with the bounded, deterministic [PySR example](https://github.com/albertbuchard/causal-pipe/blob/master/examples/pysr_example.py). For optional orientation use `PYSRCausalEffectMethodHillClimbing(hc_max_iter=2, pysr_params={"parallelism": "serial"})` in a fresh config. Check held-out predictions and convergence before interpreting an equation.

For method details see the [API reference](api_reference.md).
