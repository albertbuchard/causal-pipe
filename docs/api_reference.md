# API Reference

Welcome to the **CausalPipe** API Reference. This section provides detailed information about the classes, methods, and functions available in the **CausalPipe** package. Whether you're integrating **CausalPipe** into your workflow or extending its functionality, this guide will help you navigate its components effectively.

- [Pipeline](#causalpipe) and [configuration](#causalpipeconfig)
- [Temporal setup](#temporalconfig) and [mediation](#mediationanalysisconfig)
- [Discovery](#skeletonmethod) and [effect methods](#causaleffectmethod)
- [SEM](#fit_sem_lavaan), [covariance search](#search_best_graph_climber) and [PySR](#pysr-integration)

## Classes

### CausalPipe

**`CausalPipe`** is the core class of the **CausalPipe** package. It orchestrates the entire causal discovery pipeline, handling data preprocessing, skeleton identification, edge orientation, and causal effect estimation.

#### Initialization

```python
CausalPipe(config: CausalPipeConfig)
```

- **Parameters:**
    - `config` (`CausalPipeConfig`): A comprehensive configuration object that defines variable types, preprocessing parameters, skeleton identification methods, edge orientation methods, and causal effect estimation methods.

#### Methods

#### **`preprocess_data(df: pd.DataFrame) -> Optional[pd.DataFrame]`**

Preprocesses the input DataFrame based on the specified parameters in the configuration. This includes handling missing values, encoding categorical variables, standardizing features, and performing feature selection.

- **Parameters:**
    - `df` (`pd.DataFrame`): Raw input data.

- **Returns:**
    - `Optional[pd.DataFrame]`: Preprocessed data ready for causal discovery, or `None` if an error occurred.

#### **`identify_skeleton(df: Optional[pd.DataFrame] = None, show_plots: Optional[bool] = None) -> Optional[Tuple[GeneralGraph, Dict[Tuple[int, int], Set[int]]]]`**

Identifies the global skeleton of the causal graph using the specified method (e.g., FAS or BCSL).

- **Parameters:**
    - `df` (`Optional[pd.DataFrame]`): Raw input data. If `None`, uses preprocessed data.
    - `show_plots` (`Optional[bool]`): Whether to display plots. Overrides the default setting.

- **Returns:**
    - `Optional[Tuple[GeneralGraph, Dict[Tuple[int, int], Set[int]]]]`: The undirected graph and sepsets, or `None` if an error occurred.

#### **`orient_edges(df: Optional[pd.DataFrame] = None, show_plot: bool = False) -> Optional[GeneralGraph]`**

Orients the edges of the skeleton using the specified orientation method (e.g., FCI or Hill Climbing).

- **Parameters:**
    - `df` (`Optional[pd.DataFrame]`): Raw input data. If `None`, uses preprocessed data.
    - `show_plot` (`bool`): Whether to display the resulting graph.

- **Returns:**
    - `Optional[GeneralGraph]`: The directed graph, or `None` if an error occurred.

#### **`estimate_causal_effects(df: Optional[pd.DataFrame] = None, show_plot: bool = False) -> Optional[Dict[str, Any]]`**

Estimates causal effects using the specified methods (e.g., Partial Correlation, SEM).

- **Parameters:**
    - `df` (`Optional[pd.DataFrame]`): Raw input data. If `None`, uses preprocessed data.
    - `show_plot` (`bool`): Whether to display plots.

- **Returns:**
    - `Optional[Dict[str, Any]]`: The estimated causal effects, or `None` if an error occurred.

#### **`run_pipeline(df: pd.DataFrame)`**

Executes the full causal discovery pipeline: preprocessing, skeleton identification, edge orientation, and causal effect estimation.

- **Parameters:**
  - `df` (`pd.DataFrame`): Raw input data.

#### Mediation entry points

`pipe.run_mediation_analysis(data=None, mediation_config=None)` uses the current run if `data` is omitted. Supplying a frame starts a new run, as does `analyze_mediation(data, pipe_config, mediation_config)` from `causal_pipe`. A config supplied to the method takes precedence over `pipe.config.mediation_config`. The ordinary pipeline does not run mediation automatically.

The return value contains `analyses` keyed by spec name, `config`, and `output_path`. Each analysis records resolved names, candidate syntax, coefficients, interval settings, model scores, graph evidence, classification and warnings. See [worked static and repeated-measures examples](mediation.md).

#### **`show_errors()`**

Displays all logged errors in a user-friendly format.

#### **`has_errors() -> bool`**

Checks if any errors have been logged.

- **Returns:**
  - `bool`: `True` if there are errors, `False` otherwise.

#### **`get_ordered_variable_names() -> List[str]`**

Retrieves the names of ordinal and nominal variables.

- **Returns:**
  - `List[str]`: List of ordered variable names.

---

### CausalPipeConfig

**`CausalPipeConfig`** is a Pydantic model that encapsulates all configuration parameters required to set up the **CausalPipe** pipeline. It leverages enums for various configurable options and includes validations to ensure the integrity of the configuration.

#### Attributes

- `variable_types` (`VariableTypes`): Defines the types of variables (`continuous`, `ordinal`, `nominal`) in the dataset.
- `preprocessing_params` (`DataPreprocessingParams`): Parameters for data preprocessing.
- `skeleton_method` (`SkeletonMethod`): Configuration for skeleton identification methods.
  - `BCSLSkeletonMethod`
  - `FASSkeletonMethod`
- `orientation_method` (`OrientationMethod`): Configuration for edge orientation methods.
  - `FCIOrientationMethod`
  - `HillClimbingOrientationMethod`
- `causal_effect_methods` (`Optional[List[CausalEffectMethod]]`): List of methods for estimating causal effects. Available classes include `PearsonCausalEffectMethod`, `SpearmanCausalEffectMethod`, `MICausalEffectMethod`, `KCICausalEffectMethod`, `SEMCausalEffectMethod`, `SEMClimbingCausalEffectMethod`, `PYSRCausalEffectMethod`, and `PYSRCausalEffectMethodHillClimbing`.
- `temporal_config` (`Optional[TemporalConfig]`, default `None`): Optional temporal setup for lag-expanded single-series or panel data.
- `mediation_config` (`Optional[MediationAnalysisConfig]`, default `None`): Optional configuration for testing user-defined mediation paths.
- `study_name` (`str`): Unique identifier for the study.
- `output_path` (`str`): Directory where results will be saved.
- `show_plots` (default `False`): Open interactive plots only on request.
- `save_plots` (default `True`): Write PNGs. Set both flags to `False` to skip rendering.
- `strict` (default `False`): Re-raise pipeline errors after logging. Otherwise inspect `pipe.errors` before interpreting any output.
- `seed`: Python and R initialization seed. Set `bootstrap_random_state` for FAS, `bootstrap_seed` for mediation, and backend-specific PySR seeds separately.
- `verbose` (`bool`): Enable verbose logging.

---

#### VariableTypes

**`VariableTypes`** defines the categorization of variables in your dataset.

- **Attributes:**
    - `continuous` (`List[str]`): List of continuous variable names.
    - `ordinal` (`List[str]`, default `[]`): List of ordinal variable names.
    - `nominal` (`List[str]`, default `[]`): List of nominal variable names.

---

#### DataPreprocessingParams

**`DataPreprocessingParams`** configures how data preprocessing is handled in the pipeline.

- **Attributes:**
    - `no_preprocessing` (`bool`, default `False`): Whether to skip preprocessing.
    - `handling_missing` (`HandlingMissingEnum`, default `HandlingMissingEnum.IMPUTE`): Method to handle missing values.
      - **Options:**
        - `"impute"`
        - `"drop"`
        - `"error"`
    - `cat_to_codes` (`bool`, default `True`): Whether to convert categorical variables to numeric codes.
    - `standardize` (`bool`, default `True`): Whether to standardize continuous variables.
    - `imputation_method` (`ImputationMethodEnum`, default `ImputationMethodEnum.MICE`): Method for imputation.
      - **Options:**
        - `"mice"`
        - `"simple"`
    - `use_r_mice` (`bool`, default `True`): Whether to use R's `mice` for imputation.
    - `full_obs_cols` (`Optional[List[str]]`, default `None`): Columns to keep as fully observed.
    - `keep_only_correlated_with` (`Optional[List[str]]`, default `None`): List of target variables. Only features correlated with these targets are kept.
    - `filter_method` (`FilterMethodEnum`, default `FilterMethodEnum.MUTUAL_INFO`): Method to filter out features without correlation with the target.
      - **Options:**
        - `"mutual_info"`
        - `"pearson"`
        - `"lasso"`
    - `filter_threshold` (`float`, default `0.1`): Threshold for the filter method. Must be between `0.0` and `1.0`.
    - `kwargs` (`Optional[Dict[str, Any]]`, default `{}`): Additional keyword arguments.

- **Validations:**
    - `filter_threshold` must be between `0.0` and `1.0`.

---

#### TemporalConfig

**`TemporalConfig`** enables time-varying causal discovery by converting long-format temporal data into lag-expanded variables before the ordinary CausalPipe workflow runs.

- **Attributes:**
    - `time_col` (`str`): Column used to sort observations within the series or individual.
    - `id_col` (`Optional[str]`, default `None`): Optional individual, subject, device, or panel-unit identifier.
    - `lags` (`List[int]`, default `[1]`): Positive integer lag distances to generate.
    - `variables` (`Optional[List[str]]`, default `None`): Optional subset of declared variables to expand. If omitted, all variables in `VariableTypes` are used.
    - `allow_contemporaneous_edges` (`bool`, default `True`): Whether current-time nodes such as `x__t` and `y__t` may be connected.
    - `force_autoregressive_edges` (`bool`, default `False`): Whether edges like `x__lag1 -> x__t` should be required.
    - `drop_rows_with_incomplete_lags` (`bool`, default `True`): Exclude rows without sufficient preceding waves. The preprocessing missing-data policy handles missing measurements.
    - `within_person_center` (`bool`, default `False`): Whether panel variables are person-mean centered before lag expansion. Requires `id_col` and continuous variables.
    - `include_between_person_means` (`bool`, default `False`): Whether subject mean columns like `x__between` are added. Requires `id_col`.
    - `bootstrap_unit` (`Optional[Literal["row", "block", "cluster"]]`, default `None`): Bootstrap strategy override. Defaults to `cluster` for panel data and `block` for single time series.

    - `block_length` (optional integer, at least 2): Number of consecutive expanded rows to draw at once. Defaults to `max(lags)+1`. Must be smaller than the retained series when drawing blocks.

- **Generated Runtime Metadata:**
    - `CausalPipe.temporal_metadata`: Summary written to `temporal_metadata.json`.
    - `CausalPipe.temporal_background_knowledge`: The merged temporal background knowledge used by FAS/FCI.
    - `CausalPipe.lagged_column_map`: Mapping from original variables to generated columns.

Temporal mode currently supports FAS skeleton discovery with FCI orientation. BCSL temporal skeleton discovery raises `NotImplementedError`.

---

#### MediationAnalysisConfig

**`MediationAnalysisConfig`** configures SEM-backed mediation tests for one or more user-defined paths.

- **Attributes:**
    - `specs` (`List[MediationSpec]`): Mediation paths to test.
    - `estimator` (`str`, default `"ML"`): lavaan estimator used for mediation SEMs.
    - `bootstrap_samples` (`int`, default `1000`): Number of bootstrap samples for indirect-effect confidence intervals.
    - `alpha` (`float`, default `0.05`): Interval level is `1-alpha`.
    - `bootstrap_seed` (default `42`): Resampling seed. Zero samples selects analytic intervals.
    - `comparison_tolerance` (default `2.0`): Maximum allowed excess over the best comparable BIC (AIC fallback) for the interval-supported label.
    - `compare_models` (`bool`, default `True`): Whether model-comparison metrics should be reported.
    - `apply_background_knowledge` (`bool`, default `True`): Require the path when running fresh discovery. Does not reorient an existing graph. Strict discovery checks disable this for the entire batch.
    - `include_effect_method_evidence` (`bool`, default `True`): Whether existing causal-effect matrices are summarized for requested path edges.

#### MediationSpec

**`MediationSpec`** defines one mediation hypothesis.

- **Attributes:**
    - `treatment` (`str`): Treatment/exposure variable.
    - `mediators` (`List[str]`): One or more mediators.
    - `outcome` (`str`): Outcome variable.
    - `covariates` (`List[str]`, default `[]`): Covariates included in mediator and outcome regressions.
    - `mode` (`"parallel"` or `"serial"`, default `"parallel"`): Multiple mediator structure.
    - `temporal_lags` (`Optional[MediationTemporalLags]`, default `None`): Explicit temporal lag mapping.
    - `variables_are_lagged` (`bool`, default `False`): Set True when passing already-expanded temporal names.
    - `require_discovered_path` (`bool`, default `False`): If True, classification requires every requested edge to be independently oriented forward. A forced path does not qualify.
    - `name` (`Optional[str]`, default `None`): Optional output folder/result key.

#### MediationTemporalLags

**`MediationTemporalLags`** maps a temporal mediation path onto lag-expanded nodes. Lag `0` means current time (`__t`); positive lags map to `__lagN`.

- **Attributes:**
    - `treatment` (`int`): Treatment lag.
    - `mediators` (`List[int]`): Mediator lags in the same order as `MediationSpec.mediators`.
    - `outcome` (`int`, default `0`): Outcome lag.
    - `covariates` (optional list): One lag per adjustment variable. Defaults to treatment time. Future adjustment is rejected.

---

#### SkeletonMethod

**`SkeletonMethod`** is a base Pydantic model for configuring skeleton identification methods.

- **Attributes:**
    - `name` (`SkeletonMethodNameEnum`): Name of the skeleton method.
      - **Options:**
        - `"BCSL"`
        - `"FAS"`
    - `conditional_independence_method` (`ConditionalIndependenceMethodEnum`, default `ConditionalIndependenceMethodEnum.FISHERZ`): Method for conditional independence testing.
      - **Options:**
        - `"fisherz"`
        - `"kci"`
        - `"d_separation"`
        - `"gsq"`
        - `"chisq"`
        - `"mc_fisherz"`
        - `"mv_fisherz"`
    - `alpha` (`float`, default `0.05`): Significance level for tests. Must be between `0.0` and `1.0`.
    - `params` (`Optional[Dict[str, Any]]`, default `{}`): Additional parameters.
    - `bootstrap_resamples` (`int`, default `0`): Number of bootstrap resamples for skeleton stability estimation. Must be non-negative.
    - `bootstrap_random_state` (`Optional[int]`, default `None`): Seed for the skeleton bootstrap resampling procedure.
    - `bootstrap_edge_threshold` (`Optional[float]`, default `None`): If set, edges in the FAS graph with bootstrap probability below this threshold are removed. Must be between `0.0` and `1.0`.

- **Validations:**
    - `alpha` must be between `0.0` and `1.0`.
    - `bootstrap_resamples` must be non-negative.
    - `bootstrap_edge_threshold` must be between `0.0` and `1.0`.

---

##### BCSLSkeletonMethod

**`BCSLSkeletonMethod`** configures the Bootstrap-based Causal Structure Learning (BCSL) method for skeleton identification.

- **Inherits From:** `SkeletonMethod`

- **Attributes:**
    - `name` (`SkeletonMethodNameEnum`, default `SkeletonMethodNameEnum.BCSL`): Name of the skeleton method.
    - `bootstrap_resamples` (`int`, default `100`): Positive number of bootstrap samples. BCSL defaults to `fisherz`. The old `num_bootstrap_samples` name is deprecated.
    - `multiple_comparison_correction` (`Optional[MultipleComparisonCorrectionEnum]`, default `None`): Method for multiple comparison correction.
      - **Options:**
        - `"fdr"`
        - `"bonferroni"`
    - `bootstrap_all_edges` (`bool`, default `True`): Whether to bootstrap all edges.
    - `use_aee_alpha` (`float`, default `0.05`): Alpha level for AEE. Must be between `0.0` and `1.0`.
    - `max_k` (`int`, default `3`): Maximum conditioning set size. Must be non-negative.

- **Validations:**
    - `bootstrap_resamples` must be positive.
    - `use_aee_alpha` must be between `0.0` and `1.0`.
    - `alpha` (inherited) must be between `0.0` and `1.0`.
    - `max_k` must be non-negative.

---

##### FASSkeletonMethod

**`FASSkeletonMethod`** configures the Fast Adjacency Search (FAS) method for skeleton identification.

- **Inherits From:** `SkeletonMethod`

- **Attributes:**
    - `name` (`SkeletonMethodNameEnum`, default `SkeletonMethodNameEnum.FAS`): Name of the skeleton method.
    - `depth` (`int`, default `3`): Depth parameter for FAS. Must be non-negative.
    - `knowledge` (`Optional[BackgroundKnowledge]`, default `None`): Background knowledge for FAS.
    - `bootstrap_resamples` (default `0`): Number of skeleton stability draws. Separate from mediation intervals.
    - `bootstrap_random_state`: Optional resampling seed.
    - `bootstrap_edge_threshold`: Optional minimum retained frequency between 0 and 1.
    - `n_jobs` (default `1`): Bootstrap workers.

- **Validations:**
    - `depth` must be non-negative.

- **Configuration:**
    - `arbitrary_types_allowed = True` (Allows non-Pydantic types like `BackgroundKnowledge`)

---

#### OrientationMethod

**`OrientationMethod`** is a base Pydantic model for configuring edge orientation methods.

- **Attributes:**
    - `name` (`OrientationMethodNameEnum`): Name of the orientation method.
      - **Options:**
        - `"FCI"`
        - `"Hill Climbing"`
    - `conditional_independence_method` (`ConditionalIndependenceMethodEnum`, default `ConditionalIndependenceMethodEnum.FISHERZ`): Method for conditional independence testing.
      - **Options:**
        - `"fisherz"`
        - `"kci"`
        - `"d_separation"`
        - `"gsq"`
        - `"chisq"`
        - `"mc_fisherz"`
        - `"mv_fisherz"`
    - `bootstrap_resamples` (`int`, default `0`): Number of bootstrap resamples to estimate edge orientation stability. Must be non-negative.
    - `bootstrap_random_state` (`Optional[int]`, default `None`): Seed for the orientation bootstrap resampling procedure.

---

##### FCIOrientationMethod

**`FCIOrientationMethod`** configures the Fast Causal Inference (FCI) method for edge orientation.

- **Inherits From:** `OrientationMethod`

- **Attributes:**
    - `name` (`OrientationMethodNameEnum`, default `OrientationMethodNameEnum.FCI`): Name of the orientation method.
    - `background_knowledge` (`Optional[BackgroundKnowledge]`, default `None`): Background knowledge for FCI.
    - `alpha` (`float`, default `0.05`): Significance level for tests. Must be between `0.0` and `1.0`.
    - `max_path_length` (`int`, default `3`): Maximum path length for FCI. Must be non-negative.

- **Validations:**
    - `alpha` must be between `0.0` and `1.0`.
    - `max_path_length` must be non-negative.

- **Configuration:**
    - `arbitrary_types_allowed = True` (Allows non-Pydantic types like `BackgroundKnowledge`)

---

##### HillClimbingOrientationMethod

**`HillClimbingOrientationMethod`** configures the Hill Climbing method for edge orientation.

- **Inherits From:** `OrientationMethod`

- **Attributes:**
    - `name` (`OrientationMethodNameEnum`, default `OrientationMethodNameEnum.HILL_CLIMBING`): Name of the orientation method.
    - `max_k` (`int`, default `3`): Maximum conditioning set size. Must be non-negative.
    - `multiple_comparison_correction` (`Optional[MultipleComparisonCorrectionEnum]`, default `None`): Method for multiple comparison correction.
      - **Options:**
        - `"fdr"`
        - `"bonferroni"`

- **Validations:**
    - `max_k` must be non-negative.

---

#### CausalEffectMethod

**`CausalEffectMethod`** is the base configuration for estimating causal
effects. Users may instantiate this class directly with a name and an optional
dictionary of parameters. When used this way, **CausalPipe** automatically
converts the instance into one of the specialised subclasses below.

- **Attributes:**
    - `name` (`CausalEffectMethodNameEnum`, default `CausalEffectMethodNameEnum.PEARSON`): Name of the causal effect method.
    - `directed` (`bool`, default `True`): Whether to use the directed graph.
    - `params` (`Optional[Dict[str, Any]]`, default `{}`): Legacy parameter dictionary.

#### PearsonCausalEffectMethod

Partial Pearson correlation. No additional parameters besides `directed`.

#### SpearmanCausalEffectMethod

Partial Spearman correlation. No additional parameters besides `directed`.

#### MICausalEffectMethod

Conditional Mutual Information. No additional parameters besides `directed`.

#### KCICausalEffectMethod

Kernel Conditional Independence. No additional parameters besides `directed`.

#### SEMCausalEffectMethod

Structural Equation Modeling.

- **Parameters:**
    - `estimator` (`Optional[str]`, default `None`): Estimator passed to the SEM fitting routine. If `None`, an appropriate default is selected.

#### SEMClimbingCausalEffectMethod

Structural Equation Modeling with Hill Climbing search.

- **Parameters:**
    - `estimator` (`Optional[str]`, default `None`)
    - `respect_pag` (`bool`, default `True`)
    - `finalize_with_resid_covariances` (`bool`, default `False`)
    - `max_iter` (`int`, default `100`)
    - `mi_cutoff` (`float`, default `10.0`)
    - `sepc_cutoff` (`float`, default `0.10`)
    - `max_add` (`int`, default `5`)
    - `delta_stop` (`float`, default `0.003`)
    - `whitelist_pairs` (`Optional[List[Tuple[str, str]]]`, default `None`)
    - `forbid_pairs` (`Optional[List[Tuple[str, str]]]`, default `None`)
    - `same_occasion_regex` (`Optional[str]`, default `None`)

#### PYSRCausalEffectMethod

Symbolic regression using PySR.

- **Parameters:**
    - `noise_kind` (`str`, default `"gaussian"`)
    - `alpha` (`float`, default `0.3`)
    - `tol` (`float`, default `1e-6`)
    - `max_iter` (`int`, default `500`)
    - `restarts` (`int`, default `2`)
    - `standardized_init` (`bool`, default `False`)
    - `hc_orient_undirected_edges` (`bool`, default `False`)
    - `pysr_params` (`Dict[str, Any]`, default `{}`)

---

#### PYSRCausalEffectMethodHillClimbing

Symbolic regression using PySR with additional hill-climbing search to
orient undirected edges.

- **Parameters:**
    - `hc_orient_undirected_edges` (`bool`, default `True`)
    - `hc_max_iter` (`int`, default `100`)
    - `estimator` (`PySREstimatorEnum`, default `PySREstimatorEnum.MMDSQUARED`)
    - `respect_pag` (`bool`, default `True`)
    - `pysr_params` (`Dict[str, Any]`, default `{}`)


### SEMScore

**`SEMScore`** is a class used to score graph structures based on Structural Equation Modeling (SEM) fits. It integrates with **CausalPipe** to evaluate the quality of causal graphs.

#### Initialization

```python
SEMScore(
    data: pd.DataFrame,
    var_names: Optional[Dict[str, str]] = None,
    estimator: str = "MLR",
    return_metrics: bool = False,
    ordered: Optional[List[str]] = None,
)
```

- **Parameters:**
  - `data` (`pd.DataFrame`): The dataset used for SEM fitting.
  - `var_names` (`Optional[Dict[str, str]]`, default `None`): A dictionary mapping current factor names to meaningful names. Example: `{'Academic': 'Academic_Ability', 'Arts': 'Artistic_Skills'}`.
  - `estimator` (`str`, default `"MLR"`): The estimator to use for fitting the SEM model. Options include `"MLM"`, `"MLR"`, `"ULS"`, `"WLSMV"`, etc. `"bayesian"` is not yet implemented.
  - `return_metrics` (`bool`, default `False`): Whether to return additional fit metrics in the output.
  - `ordered` (`Optional[List[str]]`, default `None`): A list of variable names that are ordered (ordinal variables).
    - `se="bootstrap", bootstrap=1000, level=0.95`: Request lavaan row-bootstrap intervals for independent observations with a compatible estimator such as ML. Parameters defined with `:=` appear in `defined_parameters`. For dependent rows use the mediation wrapper with temporal configuration. Currently not implemented and will be ignored with a warning.

#### Methods

#### **`__call__(general_graph: GeneralGraph, compared_to_graph: Optional[GeneralGraph] = None) -> Dict[str, Any]`**

Calculates the score of the given graph based on BIC from SEM fitting.

- **Parameters:**
  - `general_graph` (`GeneralGraph`): The graph to score.
  - `compared_to_graph` (`Optional[GeneralGraph]`, default `None`): The graph to compare the given graph against.

- **Returns:**
  - `Dict[str, Any]`: A dictionary containing the score and additional SEM fitting results.

#### **`exhaustive_results(general_graph: GeneralGraph, compared_to_graph: Optional[GeneralGraph] = None) -> Dict[str, Any]`**

Fits an SEM model for the given graph and returns the results.

- **Parameters:**
  - `general_graph` (`GeneralGraph`): The graph structure to fit.
  - `compared_to_graph` (`Optional[GeneralGraph]`, default `None`): The graph structure to compare the given graph against.

- **Returns:**
  - `Dict[str, Any]`: A dictionary containing the SEM fitting results.

---

## Functions

### fit_sem_lavaan

**`fit_sem_lavaan`** fits a Structural Equation Model (SEM) using the specified model string and returns comprehensive results. It leverages R's `lavaan` package via `rpy2` for SEM fitting.

```python
fit_sem_lavaan(
    data: pd.DataFrame,
    model_1_string: str,
    var_names: Optional[Dict[str, str]] = None,
    estimator: str = "MLM",
    model_2_string: Optional[str] = None,
    ordered: Optional[List[str]] = None,
    exogenous_vars_model_1=None, exogenous_vars_model_2=None,
    exogenous_residual_covariances=False,
    se=None, bootstrap=None, level=0.95,
) -> Dict[str, Any]
```

- **Parameters:**
    - `data` (`pd.DataFrame`): The dataset including all variables needed for the SEM.
    - `model_1_string` (`str`): The model specification string for SEM in lavaan syntax.
    - `var_names` (`Optional[Dict[str, str]]`, default `None`): A dictionary mapping current factor names to meaningful names. Example: `{'Academic': 'Academic_Ability', 'Arts': 'Artistic_Skills'}`.
    - `estimator` (`str`, default `"MLM"`): The estimator to use for fitting the SEM model. Options include `"MLM"`, `"MLR"`, `"ULS"`, `"WLSMV"`.
    - `model_2_string` (`Optional[str]`, default `None`): The model specification string for the second SEM model to compare.
    - `ordered` (`Optional[List[str]]`, default `None`): A list of variable names that are ordered (ordinal variables).

- **Returns:**
    - `Dict[str, Any]`: A dictionary containing:
        - `'model_string'`: The SEM model specification string.
        - `'fit_summary'`: The SEM fit summary as a string.
        - `'fit_measures'`: Selected fit indices as a dictionary.
        - `'measurement_model'`: Parameter estimates for the measurement model.
        - `'structural_model'`: Parameter estimates for the structural model.
        - `'residual_covariances'`: Residual covariances.
        - `'factor_scores'`: Factor scores for each participant.
        - `'r2'`: R² values for endogenous variables.
        - `'log_likelihood'`: The total log-likelihood of the model (if available).
        - `'log_likelihoods'`: Per-sample log-likelihoods (if available).
        - `'npar'`: Number of parameters estimated in the model.
        - `'n_samples'`: Number of observations in the data.
        - `'comparison_results'`: Model comparison results (if `model_2_string` is provided).
        - `'is_better_model'`: Indicator of which model is better.
        - `'model_2_string'`: The second model specification string (if provided).

- **Usage Example:**

  ```python
  import pandas as pd
  
  data = pd.read_csv("your_data.csv")
  model_1 = """
  Academic =~ Math + Science + Literature
  Sports =~ Football + Basketball + Tennis
  Academic ~ Sports
  """
  
  results = fit_sem_lavaan(
      data=data,
      model_1_string=model_1,
      estimator="MLM",
      ordered=["Math", "Science", "Literature", "Football", "Basketball", "Tennis"]
  )
  
  print(results["fit_summary"])
  ```

---

### search_best_graph_climber

```python
from causal_pipe.sem.sem import search_best_graph_climber

best_graph, result = search_best_graph_climber(
    data, initial_graph=graph, node_names=list(data.columns),
    max_iter=100, estimator="ML", respect_pag=True,
    finalize_with_resid_covariances=True,
    augmentation_options={"mi_cutoff": 10.0, "sepc_cutoff": 0.10, "max_add": 1},
)
```

The default search uses `max_iter=1000`, `estimator="MLM"`, no augmentation and `ordered=None`. The higher-level `SEMClimbingCausalEffectMethod` accepts the augmentation options directly, including allowed and forbidden variable pairs. When enabled, inspect `resid_cov_aug` for the initial and final syntax, fit history and added covariances. An already modeled covariance is not a new discovery. Selecting a model and testing it on the same rows is exploratory.

### Results and reproducibility

Read `pipe.output_path` after the run. The first analysis uses `output_path/study_name`; subsequent analyses use a fresh `runs/<id>` below it. Repeated mediation calls on one graph use separate report directories. The run manifest contains the input fingerprint, available version information, effective configuration, named graph, counts, errors and mediation model details. Restore the configuration with `CausalPipeConfig.model_validate(manifest["config"])`.

Matrix JSON files specify `method`, `variables`, `shape` and numeric `values` in label order. Missing nonfinite values serialize as JSON null. A nonadjacent zero is a mask, not proof of independence. See [validation and migration](validation.md).

## PySR Integration

The package integrates with [PySR](https://github.com/MilesCranmer/PySR)
to learn nonlinear structural equations and to score graphs by simulating
cyclic structural causal models (SCMs).

### `symbolic_regression_causal_effect`

```python
symbolic_regression_causal_effect(
    df: pd.DataFrame,
    graph: GeneralGraph,
    pysr_params: Optional[Dict] = None,
) -> PySRFitterOutput
```

Fits a symbolic regression model for each node using `PySRRegressor` and
returns the learned equations together with the graph that was used for
fitting.

### `PySRScore` and `search_best_graph_climber_pysr`

`PySRScore` is a scoring function compatible with the hill-climbing
utilities. It fits PySR equations for a candidate graph and evaluates
them using either the Gaussian pseudo-likelihood or an unbiased
maximum mean discrepancy (MMD<sup>2</sup>) estimator. The helper
`search_best_graph_climber_pysr` performs hill climbing over graph
structures with this score.

### `CyclicSCMSimulator`

After fitting symbolic equations, `CyclicSCMSimulator` can simulate data
from the nonlinear cyclic SCM and compute diagnostics such as
pseudo-likelihood and MMD<sup>2</sup>. These diagnostics are used by the
PySR hill climber and can also be saved for further analysis.
