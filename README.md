# CausalPipe

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python Version](https://img.shields.io/badge/Python-3.9.6%2B-blue.svg)
![PyPI Version](https://img.shields.io/pypi/v/causal-pipe.svg)

**CausalPipe** is a Python wrapper built on [Causal-Learn](https://github.com/cmu-phil/causal-learn) and [Lavaan](https://lavaan.ugent.be/) that offers a predefined and well-formalized process for causal analysis tailored for everyday users. It provides intuitive tools for data preparation, constructing and orienting causal graphs, and visualizing results, supporting both ordinal and continuous variables.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. Configuration](#1-configuration)
  - [2. Initializing CausalPipe](#2-initializing-causalpipe)
  - [3. Running the Causal Discovery Pipeline](#3-running-the-causal-discovery-pipeline)
  - [Usage Examples](#usage-examples)
    - [Example: Running the Full Pipeline](#example-running-the-full-pipeline)
    - [Example: Custom Configuration](#example-custom-configuration)
    - [Example: Symbolic Regression with PySR](#example-symbolic-regression-with-pysr)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [License](#license)
  - [Contact](#contact)

## Features

- **Data Preprocessing:** Handle missing values using multiple imputation (`MICE`), encode categorical variables, standardize features, and perform feature selection based on correlation.
- **Temporal Data:** Build lag-expanded graphs for single time series and repeated-measures panel data with temporal background knowledge.
- **Mediation Analysis:** Test user-defined direct, full-mediation, and partial-mediation paths with SEM-backed model comparison and indirect-effect estimates.
- **Skeleton Identification:** Identify the global skeleton of the causal graph using methods like Fast Adjacency Search (`FAS`) or Bootstrap-based Causal Structure Learning (`BCSL`).
- **Edge Orientation:** Orient edges in the skeleton using algorithms such as Fast Causal Inference (`FCI`) or Hill Climbing.
- **Causal Effect Estimation:** Estimate causal effects using methods such as Partial Pearson/Spearman correlations, Conditional Mutual Information (`MI`), Kernel Conditional Independence (`KCI`), Structural Equation Modeling (`SEM`), hill-climbing SEM, and PySR-based symbolic regression that learns nonlinear structural equations and can score cyclic models via pseudo-likelihood or MMD².
- **Visualization:** Generate and save visualizations for correlation graphs, skeletons, oriented graphs, and SEM results.
- **Modular Configuration:** Easily configure different aspects of the pipeline through models, allowing for flexible and customizable causal discovery workflows.
- **Integration with R:** Utilize R's `lavaan` package for advanced Structural Equation Modeling directly within Python using `rpy2`.

## Installation

You can install `causal-pipe` via [PyPI](https://pypi.org/project/causal-pipe/) using `pip`:

```bash
pip install causal-pipe
```

### Dependencies

For the code in this checkout, use Python 3.10 and `python -m pip install -e .`. Install R before rpy2, Graphviz for PNG files, and the R packages `lavaan` and `dplyr` for SEM or mediation. See [installation](docs/installation.md) for MICE, model comparison, Julia/PySR and headless setup.

**Interpreting previous results:** see [validation and migration](docs/validation.md) for changes to graph labels, raw path coefficients, serial indirect effects, panel intervals and simulation scores.

## Quick Start

### 1. Configuration

[Run the complete quickstart](docs/quickstart.md) for a reproducible static fit, then see [temporal analysis](docs/temporal.md) and [mediation](docs/mediation.md). Graph-conditioned association matrices do not establish intervention effects. Runs are headless by default. Use `strict=True` in scripts and inspect `pipe.output_path` for the current run manifest.

Begin by defining the configuration for your causal discovery pipeline using the `CausalPipeConfig` model. This includes specifying variable types, preprocessing parameters, skeleton identification methods, edge orientation methods, and causal effect estimation methods.

```python
from causal_pipe.pipe_config import (
    DataPreprocessingParams,
    CausalPipeConfig,
    VariableTypes,
    FASSkeletonMethod,
    FCIOrientationMethod,
    PearsonCausalEffectMethod,
    SEMCausalEffectMethod,
    BCSLSkeletonMethod,
    HillClimbingOrientationMethod,
)

# Define preprocessing parameters
preprocessor_params = DataPreprocessingParams(
    cat_to_codes=True,
    standardize=True,
    # keep_only_correlated_with=None,
    # filter_method="mutual_info",
    # filter_threshold=0.1,
    handling_missing="drop",
    imputation_method="mice",
    use_r_mice=False,
    full_obs_cols=None,
)

# Define variable types
variable_types = VariableTypes(
    continuous=["age", "income"],
    ordinal=["education_level"],
    nominal=["gender", "diagnosis_1", "diagnosis_2"],
)

# Initialize the configuration
config = CausalPipeConfig(
    variable_types=variable_types,
    preprocessing_params=preprocessor_params,
    skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
    orientation_method=FCIOrientationMethod(),
    causal_effect_methods=[PearsonCausalEffectMethod()],
    study_name="causal_analysis",
    output_path="./output",
    show_plots=False,
    strict=True,
    verbose=False,
)

```
CausalPipe exposes several configuration modeles that can be combined
as needed:

- **Variables & preprocessing**: `VariableTypes`, `DataPreprocessingParams` 
- **Skeleton methods**: `FASSkeletonMethod`, `BCSLSkeletonMethod`
- **Orientation methods**: `FCIOrientationMethod`,
  `HillClimbingOrientationMethod`
- **Causal effect methods**: `PearsonCausalEffectMethod`,
  `SpearmanCausalEffectMethod`, `MICausalEffectMethod`,
  `KCICausalEffectMethod`, `SEMCausalEffectMethod`,
  `SEMClimbingCausalEffectMethod`, `PYSRCausalEffectMethod`,
  `PYSRCausalEffectMethodHillClimbing`
 
For a complete list and detailed field descriptions, see the
[API Reference](https://albertbuchard.github.io/causal-pipe/api_reference/).
 
### 2. Initializing CausalPipe

Create an instance of the `CausalPipe` class by passing the configuration object.

```python
from causal_pipe import CausalPipe

# Initialize the toolkit
causal_pipe = CausalPipe(config)
```

### 3. Running the Causal Discovery Pipeline

Use the `run_pipeline` method to execute the full causal discovery process, including data preprocessing, skeleton identification, edge orientation, and causal effect estimation.

```python
import pandas as pd

# Load your data
data = pd.read_csv("your_data.csv")

# Run the causal discovery pipeline
causal_pipe.run_pipeline(data)
```

## Usage Examples

### Example: Running the Full Pipeline

Below is an example demonstrating how to configure and run the full causal discovery pipeline using `CausalPipe`.

```python
import numpy as np
import pandas as pd 

# A positive control plus unrelated variables. Integer codes for nominal
# categories are for illustrating setup, not an ordered causal scale.
np.random.seed(42)
age = np.random.randint(20, 70, size=300)
df = pd.DataFrame(
    {
        "age": age,
        "income": 30000 + 600 * age + np.random.normal(0, 6000, size=len(age)),
        "education_level": np.random.randint(1, 5, size=len(age)),
        "gender": np.random.choice(["Male", "Female"], size=len(age)),
        "diagnosis_1": np.random.randint(0, 2, size=len(age)),
        "diagnosis_2": np.random.randint(0, 2, size=len(age)),
    }
)

# Run the causal discovery pipeline
causal_pipe.run_pipeline(df)

# Access causal effects
print("Graph-conditioned associations:", causal_pipe.causal_effects)
```

### Example: Custom Configuration

Customize the skeleton identification and orientation methods to suit your specific analysis needs.

```python
# Define preprocessing parameters
preprocessor_params = DataPreprocessingParams(
    cat_to_codes=True,
    standardize=False,
    keep_only_correlated_with=None,
    filter_method="pearson",
    filter_threshold=0.2,
    handling_missing="drop",
    imputation_method="mice",
    use_r_mice=True,
    full_obs_cols=["age"],
)
 
# Initialize the configuration with BCSL skeleton method and Hill Climbing orientation
config = CausalPipeConfig(
    variable_types=variable_types,
    preprocessing_params=preprocessor_params,
    skeleton_method=BCSLSkeletonMethod(
        bootstrap_resamples=200,
        multiple_comparison_correction="fdr",
        bootstrap_all_edges=True,
        use_aee_alpha=0.05,
        max_k=3,
    ),
    orientation_method=HillClimbingOrientationMethod(
        max_k=3,
        multiple_comparison_correction="fdr",
    ),
    causal_effect_methods=[
        SEMCausalEffectMethod(),
        PearsonCausalEffectMethod(),
    ],
    study_name="custom_causal_analysis",
    output_path="./output/custom_analysis",
    show_plots=False,
    verbose=True,
)

# Initialize the toolkit
causal_pipe = CausalPipe(config)

# Load your data
data = pd.read_csv("your_custom_data.csv")

# Run the causal discovery pipeline
causal_pipe.run_pipeline(data)

# Access causal effects
print("Causal Effects:", causal_pipe.causal_effects)
```

### Example: Symbolic Regression with PySR

Learn nonlinear structural equations and optionally orient undirected
edges using PySR's symbolic regression engine:

```python
from causal_pipe.pipe_config import PYSRCausalEffectMethodHillClimbing

config.causal_effect_methods = [
    PYSRCausalEffectMethodHillClimbing(pysr_params={"parallelism": "serial"})
]

causal_pipe = CausalPipe(config)
causal_pipe.run_pipeline(data)
print(causal_pipe.causal_effects["pysr"]["structural_equations"])
```

See [`examples/pysr_example.py`](examples/pysr_example.py) for a complete
walkthrough.

### Example: Time-Varying Data

For one time series or repeated-measures panel data, add `TemporalConfig`.
CausalPipe will create lagged nodes such as `stress__lag1` and `mood__t`,
apply temporal background knowledge, and run the usual FAS/FCI pipeline.

```python
from causal_pipe.pipe_config import TemporalConfig

config = CausalPipeConfig(
    variable_types=VariableTypes(
        continuous=["stress", "sleep", "mood"],
    ),
    skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
    orientation_method=FCIOrientationMethod(),
    causal_effect_methods=[PearsonCausalEffectMethod()],
    temporal_config=TemporalConfig(
        id_col="person_id",  # omit for a single time series
        time_col="week",
        lags=[1, 2],
        within_person_center=True,  # set False for a single series
    ),
    show_plots=False,
)

causal_pipe = CausalPipe(config)
causal_pipe.run_pipeline(data)
print(causal_pipe.temporal_metadata)
```

See the temporal data guide in the documentation for cross-sectional,
single-series, and repeated-measures setup details.

### Example: Mediation Analysis

Use mediation analysis to test a specific path such as `x -> m -> y`.
CausalPipe fits direct-only, full-mediation, and partial-mediation SEMs and
returns a classification plus direct and indirect effect estimates.

```python
from causal_pipe.pipe_config import MediationAnalysisConfig, MediationSpec

# "data" must contain x, m and y. Start a fresh static analysis.
config = CausalPipeConfig(variable_types=VariableTypes(continuous=["x", "m", "y"]),
                          preprocessing_params=DataPreprocessingParams(standardize=False),
                          skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
                          show_plots=False, strict=True)
config.mediation_config = MediationAnalysisConfig(
    specs=[MediationSpec(treatment="x", mediators=["m"], outcome="y")],
    bootstrap_samples=1000, apply_background_knowledge=False,
)

causal_pipe = CausalPipe(config)
causal_pipe.run_pipeline(data)
mediation = causal_pipe.run_mediation_analysis()
print(mediation["analyses"]["1_x_m_y"]["classification"])
```

For temporal data, combine `MediationAnalysisConfig` with `TemporalConfig`.
The mediation wrapper resolves original names to lag-expanded paths such as
`x__lag2 -> m__lag1 -> y__t`.

## Documentation

Comprehensive documentation is available to help you get started with CausalPipe and explore its full range of functionalities. Visit the [CausalPipe Documentation](https://albertbuchard.github.io/causal-pipe/) for tutorials and guides, and consult the [API Reference](https://albertbuchard.github.io/causal-pipe/api_reference/) for detailed class descriptions.

## Contributing

Contributions are welcome! If you'd like to contribute to CausalPipe, please follow these steps:

1. **Fork the Repository:** Click the "Fork" button at the top-right corner of the repository page.
2. **Clone Your Fork:**
   ```bash
   git clone https://github.com/your-username/causal-pipe.git
   ```
3. **Create a Branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Commit Your Changes:**
   ```bash
   git commit -m "Add your detailed description here"
   ```
5. **Push to Your Fork:**
   ```bash
   git push origin feature/your-feature-name
   ```
6. **Open a Pull Request:** Navigate to the original repository and click "Compare & pull request."

Please ensure that your code adheres to the project's coding standards and includes appropriate tests.

## License

This project is licensed under the [MIT License](LICENSE).

## Contact

For any questions or suggestions, feel free to reach out:

- **Author:** Albert Buchard
- **Email:** [albert.buchard@gmail.com](mailto:albert.buchard@gmail.com)
- **GitHub:** [https://github.com/albertbuchard/causal-pipe](https://github.com/albertbuchard/causal-pipe)

---

### Additional Notes

- **Visualization Outputs:** Ensure that the output directory specified in the configuration exists or is created by CausalPipe. The toolkit will save visualizations like correlation graphs, skeletons, oriented graphs, and SEM results in the specified `output_path`.

- **R Package Dependencies:** Since CausalPipe integrates with R's `lavaan` and `mice` packages, make sure that R is installed on your system and that these packages are accessible. Install lavaan and dplyr for SEM, nonnest2 for per-row likelihood comparisons, and mice for R imputation before running the relevant workflow.

- **Error Handling:** The toolkit includes error handling to catch and report issues during data preprocessing, model fitting, and causal effect estimation. Pay attention to console outputs for any warnings or error messages that may require your attention.

- **Extensibility:** CausalPipe is designed to be modular. You can extend its functionalities by adding new methods for skeleton identification, edge orientation, or causal effect estimation by creating new modeles and integrating them into the pipeline.

- **Performance Considerations:** Some methods, especially those involving multiple imputation or complex SEM models, can be computationally intensive. Ensure that your system has sufficient resources, and consider optimizing parameters like `bootstrap_resamples` or `max_iter` based on your dataset's size and complexity.

By following this guide and leveraging the provided examples, you can effectively utilize **CausalPipe** to perform sophisticated causal discovery and analysis on your datasets.
