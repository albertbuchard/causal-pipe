import uuid
import warnings
from enum import Enum
from typing import List, Optional, Dict, Any, Tuple, Literal, Annotated

from pydantic import (
    BaseModel,
    Field,
    BeforeValidator, ConfigDict, PlainSerializer, SerializeAsAny,
    field_validator, model_validator,
)

from causal_pipe.background_knowledge import BackgroundKnowledge, decode_knowledge, encode_knowledge
from causal_pipe.pysr.pysr_hill_climber import PySREstimatorEnum

Knowledge = Annotated[BackgroundKnowledge, BeforeValidator(decode_knowledge),
                      PlainSerializer(encode_knowledge, return_type=dict)]


# Define Enums for various configurable options


class HandlingMissingEnum(str, Enum):
    IMPUTE = "impute"
    DROP = "drop"
    ERROR = "error"


class ImputationMethodEnum(str, Enum):
    MICE = "mice"
    SIMPLE = "simple"


class FilterMethodEnum(str, Enum):
    MUTUAL_INFO = "mutual_info"
    PEARSON = "pearson"
    SPEARMAN = "spearman"
    LASSO = "lasso"


class SkeletonMethodNameEnum(str, Enum):
    BCSL = "BCSL"
    FAS = "FAS"


class ConditionalIndependenceMethodEnum(str, Enum):
    # From causal-learn
    FISHERZ = "fisherz"
    KCI = "kci"
    D_SEPARATION = "d_separation"
    GSQ = "gsq"
    CHISQ = "chisq"
    MC_FISHERZ = "mc_fisherz"
    MV_FISHERZ = "mv_fisherz"


class MultipleComparisonCorrectionEnum(str, Enum):
    FDR = "fdr"
    BONFERRONI = "bonferroni"


class OrientationMethodNameEnum(str, Enum):
    FCI = "FCI"
    HILL_CLIMBING = "Hill Climbing"


class CausalEffectMethodNameEnum(str, Enum):
    PEARSON = "pearson"
    SPEARMAN = "spearman"
    MI = "mi"
    KCI = "kci"
    SEM = "sem"
    SEM_CLIMBING = "sem-climbing"
    PYSR = "pysr"


# Pydantic Models with Validations


class VariableTypes(BaseModel):
    """
    Define variable types for the dataset.
    """

    continuous: List[str]
    ordinal: List[str] = Field(default_factory=list)
    nominal: List[str] = Field(default_factory=list)


class DataPreprocessingParams(BaseModel):
    """
    Parameters for data preprocessing.

    Attributes:
        no_preprocessing (bool): True if no preprocessing is required.
        handling_missing (HandlingMissingEnum): Method to handle missing values.
        cat_to_codes (bool): True if categorical variables should be converted to codes.
        standardize (bool): True if the data should be standardized.
        imputation_method (ImputationMethodEnum): Method to impute missing values.
        use_r_mice (bool): True if R MICE should be used for imputation.
        full_obs_cols (Optional[List[str]]): Columns with full observations - row is dropped if any missing values.
        keep_only_correlated_with (Optional[List[str]]): List of targets. Only features correlated with these targets are kept.
        filter_method (FilterMethodEnum): Method to filter out features without correlation with the target.
        filter_threshold (float): Threshold for the filter method.
        kwargs (Optional[Dict[str, Any]]): Additional parameters for the preprocessing.
    """

    no_preprocessing: bool = False
    handling_missing: HandlingMissingEnum = HandlingMissingEnum.IMPUTE
    cat_to_codes: bool = True
    standardize: bool = True

    # Imputation parameters
    imputation_method: ImputationMethodEnum = ImputationMethodEnum.MICE
    use_r_mice: bool = True
    full_obs_cols: Optional[List[str]] = None

    # Filter out features without correlation with the target
    keep_only_correlated_with: Optional[List[str]] = None
    filter_method: FilterMethodEnum = FilterMethodEnum.MUTUAL_INFO
    filter_threshold: float = 0.1

    kwargs: Optional[Dict[str, Any]] = Field(default_factory=dict)

    # Optional: Additional validation if needed
    @field_validator("filter_threshold")
    @classmethod
    def check_filter_threshold(cls, v):
        if not (0.0 <= v <= 1.0):
            raise ValueError("filter_threshold must be between 0.0 and 1.0")
        return v

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class TemporalConfig(BaseModel):
    """
    Configuration for time-varying causal discovery.

    Temporal mode converts a single time series or panel/repeated-measures
    dataset into a lag-expanded table before the ordinary CausalPipe workflow
    runs. Columns are generated with names like ``x__t`` and ``x__lag1`` so
    existing skeleton, orientation, and causal-effect methods can operate on
    temporal nodes without changing their public APIs.

    Attributes:
        time_col: Column containing observation time or ordering.
        id_col: Optional individual/unit identifier for panel data.
        lags: Positive integer lag distances to include.
        variables: Optional subset of variables to expand. Defaults to all
            variables declared in ``VariableTypes``.
        allow_contemporaneous_edges: Whether edges among current-time nodes are
            allowed.
        force_autoregressive_edges: Whether ``x__lag1 -> x__t`` should be
            required for each variable when lag 1 is present.
        drop_rows_with_incomplete_lags: Whether rows without all requested lag
            values are dropped before causal discovery.
        within_person_center: If True, panel variables are person-mean centered
            before lag expansion.
        include_between_person_means: If True, add subject mean columns such as
            ``x__between``.
        bootstrap_unit: Optional temporal bootstrap mode. Defaults to
            ``cluster`` for panel data and ``block`` for single time series.
        block_length: Width of contiguous blocks. Defaults to max(lags) + 1.
    """

    time_col: str
    id_col: Optional[str] = None
    lags: List[int] = Field(default_factory=lambda: [1])
    variables: Optional[List[str]] = None
    allow_contemporaneous_edges: bool = True
    force_autoregressive_edges: bool = False
    drop_rows_with_incomplete_lags: bool = True
    within_person_center: bool = False
    include_between_person_means: bool = False
    bootstrap_unit: Optional[Literal["row", "block", "cluster"]] = None
    block_length: Optional[int] = Field(default=None, ge=2)

    @field_validator("lags")
    @classmethod
    def check_lags(cls, v):
        if not v:
            raise ValueError("lags must contain at least one positive integer")
        if any((not isinstance(lag, int)) or lag <= 0 for lag in v):
            raise ValueError("lags must contain only positive integers")
        return sorted(set(v))

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class MediationTemporalLags(BaseModel):
    """
    Explicit temporal node mapping for mediation analysis.

    Lag ``0`` means the current-time node, for example ``y__t``. Positive
    values mean lagged nodes, for example ``x__lag2``.
    """

    treatment: int
    mediators: List[int]
    outcome: int = 0
    covariates: Optional[List[int]] = None

    @field_validator("treatment", "outcome")
    @classmethod
    def check_single_lag(cls, v):
        if v < 0:
            raise ValueError("temporal lags must be non-negative")
        return v

    @field_validator("mediators")
    @classmethod
    def check_mediator_lags(cls, v):
        if not v:
            raise ValueError("mediators must contain at least one lag")
        if any(lag < 0 for lag in v):
            raise ValueError("mediator lags must be non-negative")
        return v

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class MediationSpec(BaseModel):
    """
    User-defined mediation path to test.

    Static analyses use ordinary column names. Temporal analyses may use
    original semantic names, which are resolved through ``TemporalConfig`` and
    ``lagged_column_map`` unless ``variables_are_lagged`` is True.
    """

    treatment: str
    mediators: List[str]
    outcome: str
    covariates: List[str] = Field(default_factory=list)
    mode: Literal["parallel", "serial"] = "parallel"
    temporal_lags: Optional[MediationTemporalLags] = None
    variables_are_lagged: bool = False
    require_discovered_path: bool = False
    name: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")

    @field_validator("mediators")
    @classmethod
    def check_mediators(cls, v):
        if not v:
            raise ValueError("mediators must contain at least one variable")
        if len(set(v)) != len(v):
            raise ValueError("mediators must be unique")
        return v

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class MediationAnalysisConfig(BaseModel):
    """
    Configuration for one or more mediation analyses.
    """

    specs: List[MediationSpec]
    estimator: str = "ML"
    bootstrap_samples: int = 1000
    alpha: float = 0.05
    compare_models: bool = True
    apply_background_knowledge: bool = True
    include_effect_method_evidence: bool = True
    bootstrap_seed: int = 42
    comparison_tolerance: float = Field(default=2.0, ge=0)

    @field_validator("specs")
    @classmethod
    def check_specs(cls, v):
        if not v:
            raise ValueError("specs must contain at least one MediationSpec")
        names = [s.name.casefold() for s in v if s.name]
        if len(names) != len(set(names)):
            raise ValueError("Mediation spec names must be unique")
        return v

    @field_validator("bootstrap_samples")
    @classmethod
    def check_bootstrap_samples(cls, v):
        if v < 0:
            raise ValueError("bootstrap_samples must be non-negative")
        return v

    @field_validator("alpha")
    @classmethod
    def check_mediation_alpha(cls, v):
        if not (0.0 < v < 1.0):
            raise ValueError("alpha must be between 0.0 and 1.0")
        return v

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class SkeletonMethod(BaseModel):
    """
    Configuration for skeleton identification.
    """

    name: SkeletonMethodNameEnum
    conditional_independence_method: ConditionalIndependenceMethodEnum = (
        ConditionalIndependenceMethodEnum.KCI
    )
    alpha: float = 0.05
    params: Optional[Dict[str, Any]] = Field(default_factory=dict)
    bootstrap_resamples: int = 0
    bootstrap_random_state: Optional[int] = None
    bootstrap_edge_threshold: Optional[float] = None
    n_jobs: Optional[int] = 1

    @model_validator(mode="before")
    @classmethod
    def legacy_bootstrap(cls, values):
        if isinstance(values, dict) and "num_bootstrap_samples" in values:
            warnings.warn("Use bootstrap_resamples instead of num_bootstrap_samples",
                          DeprecationWarning, stacklevel=2)
            values = dict(values)
            if "bootstrap_resamples" in values:
                raise ValueError("Supply only bootstrap_resamples")
            values["bootstrap_resamples"] = values.pop("num_bootstrap_samples")
        return values

    @field_validator("alpha")
    @classmethod
    def check_alpha(cls, v):
        if not (0.0 < v < 1.0):
            raise ValueError("alpha must be between 0.0 and 1.0")
        return v

    @field_validator("bootstrap_resamples")
    @classmethod
    def check_bootstrap_resamples(cls, v):
        if v < 0:
            raise ValueError("bootstrap_resamples must be non-negative")
        return v

    @field_validator("bootstrap_edge_threshold")
    @classmethod
    def check_bootstrap_edge_threshold(cls, v):
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("bootstrap_edge_threshold must be between 0.0 and 1.0")
        return v

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class BCSLSkeletonMethod(SkeletonMethod):
    """
    Configuration for BCSL skeleton identification.
    """

    name: SkeletonMethodNameEnum = SkeletonMethodNameEnum.BCSL
    # BCSL requires positive resamples and does not implement KCI.
    bootstrap_resamples: int = Field(default=100, ge=1)
    conditional_independence_method: ConditionalIndependenceMethodEnum = (
        ConditionalIndependenceMethodEnum.FISHERZ
    )
    multiple_comparison_correction: Optional[MultipleComparisonCorrectionEnum] = None
    bootstrap_all_edges: bool = True
    use_aee_alpha: float = 0.05
    max_k: int = 3

    @field_validator("conditional_independence_method")
    @classmethod
    def check_bcsl_test(cls, v):
        if v.value not in {"fisherz", "gsq", "mi", "g2"}:
            raise ValueError("Unsupported BCSL independence test")
        return v

    @field_validator("use_aee_alpha", "alpha", mode="before")
    @classmethod
    def check_alpha_values(cls, v):
        if not (0.0 < v < 1.0):
            raise ValueError("alpha values must be between 0.0 and 1.0")
        return v

    @field_validator("max_k")
    @classmethod
    def check_max_k(cls, v):
        if v < 0:
            raise ValueError("max_k must be non-negative")
        return v


class FASSkeletonMethod(SkeletonMethod):
    """
    Configuration for FAS skeleton identification.
    """

    name: SkeletonMethodNameEnum = SkeletonMethodNameEnum.FAS
    depth: int = 3
    knowledge: Optional[Knowledge] = None

    @field_validator("depth")
    @classmethod
    def check_depth(cls, v):
        if v < 0:
            raise ValueError("depth must be non-negative")
        return v

    model_config = ConfigDict(arbitrary_types_allowed=True)


class OrientationMethod(BaseModel):
    """
    Configuration for edge orientation.
    """

    name: OrientationMethodNameEnum
    conditional_independence_method: ConditionalIndependenceMethodEnum = (
        ConditionalIndependenceMethodEnum.FISHERZ
    )

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class FCIOrientationMethod(OrientationMethod):
    """
    Configuration for FCI orientation method.
    """

    name: OrientationMethodNameEnum = OrientationMethodNameEnum.FCI
    background_knowledge: Optional[Knowledge] = None
    alpha: float = 0.05
    max_path_length: int = 3

    @field_validator("alpha")
    @classmethod
    def check_alpha(cls, v):
        if not (0.0 < v < 1.0):
            raise ValueError("alpha must be between 0.0 and 1.0")
        return v

    @field_validator("max_path_length")
    @classmethod
    def check_max_path_length(cls, v):
        if v < 0:
            raise ValueError("max_path_length must be non-negative")
        return v

    model_config = ConfigDict(arbitrary_types_allowed=True)


class HillClimbingOrientationMethod(OrientationMethod):
    """
    Configuration for Hill Climbing orientation method.
    """

    name: OrientationMethodNameEnum = OrientationMethodNameEnum.HILL_CLIMBING
    max_k: int = 3
    multiple_comparison_correction: Optional[MultipleComparisonCorrectionEnum] = None

    @field_validator("max_k")
    @classmethod
    def check_max_k(cls, v):
        if v < 0:
            raise ValueError("max_k must be non-negative")
        return v

class CausalEffectMethod(BaseModel):
    """
    Configuration for causal effect estimation methods.

    Attributes:
        name (CausalEffectMethodNameEnum): Name of the method.
        directed (bool): True if the method starts from the directed graph,
                        False if it will use the undirected graph (Markov Blanket / General Skeleton).
        respect_pag (bool): True if the method should respect PAG during hill climbing.
        chain_orientation (bool): True if the method should save the best graph as the next oriented graph after hill climbing
         for the next Causal Effect method. False if the method should always start from the orientation method's graph.
         This is only relevant if the method uses hill climbing. Default is False.
        params (Optional[Dict[str, Any]]): Additional parameters for the method.
    """

    model_config = ConfigDict(extra="forbid")
    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.PEARSON
    directed: bool = True
    respect_pag: bool = True
    chain_orientation: bool = False
    params: Optional[Dict[str, Any]] = Field(default_factory=dict)


class PearsonCausalEffectMethod(CausalEffectMethod):
    """Partial Pearson correlation."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.PEARSON


class SpearmanCausalEffectMethod(CausalEffectMethod):
    """Partial Spearman correlation."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.SPEARMAN


class MICausalEffectMethod(CausalEffectMethod):
    """Conditional Mutual Information."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.MI


class KCICausalEffectMethod(CausalEffectMethod):
    """Kernel Conditional Independence."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.KCI


class SEMCausalEffectMethod(CausalEffectMethod):
    """Structural Equation Modeling."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.SEM
    estimator: Optional[str] = None


class SEMEstimatorEnum(str, Enum):
    ML = "ML"
    MLR = "MLR"
    WLSMV = "WLSMV"
    ULSMV = "ULSMV"
    MLM = "MLM"
    # BAYESIAN = "BAYESIAN"

class SEMClimbingCausalEffectMethod(CausalEffectMethod):
    """Structural Equation Modeling with Hill Climbing search."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.SEM_CLIMBING
    estimator: Optional[str] = None
    finalize_with_resid_covariances: bool = False
    max_iter: int = 100
    mi_cutoff: float = 10.0
    sepc_cutoff: float = 0.10
    max_add: int = 5
    delta_stop: float = 0.003
    whitelist_pairs: Optional[List[Tuple[str, str]]] = None
    forbid_pairs: Optional[List[Tuple[str, str]]] = None
    same_occasion_regex: Optional[str] = None


class PYSRCausalEffectMethod(CausalEffectMethod):
    """Symbolic regression using PySR."""

    name: CausalEffectMethodNameEnum = CausalEffectMethodNameEnum.PYSR
    noise_kind: str = "gaussian"
    alpha: float = 0.3
    tol: float = 1e-6
    max_iter: int = 500
    restarts: int = 2
    standardized_init: bool = False
    hc_orient_undirected_edges: bool = False
    hc_max_iter: int = Field(default=100, ge=1)
    estimator: PySREstimatorEnum = PySREstimatorEnum.MMDSQUARED
    pysr_params: Dict[str, Any] = Field(default_factory=dict)

class PYSRCausalEffectMethodHillClimbing(PYSRCausalEffectMethod):
    """Symbolic regression using PySR with Hill Climbing orientation."""

    hc_orient_undirected_edges: bool = True
    respect_pag: bool = True


class CausalPipeConfig(BaseModel):
    """
    Comprehensive configuration for CausalPipe.

    Attributes:
        variable_types (VariableTypes): Definitions of variable types.
        preprocessing_params (DataPreprocessingParams): Data preprocessing parameters.
        skeleton_method (SkeletonMethod): Configuration for skeleton identification.
        orientation_method (OrientationMethod): Configuration for edge orientation.
        causal_effect_methods (List[CausalEffectMethod]): List of causal effect estimation methods.
        study_name (UUID4): Unique identifier for the study.
        output_path (str): Path to save the results.
        show_plots (bool): Whether to display plots.
        verbose (bool): Whether to enable verbose logging.
    """

    variable_types: VariableTypes = Field(
        default_factory=lambda: VariableTypes(continuous=[], ordinal=[], nominal=[])
    )
    preprocessing_params: DataPreprocessingParams = Field(
        default_factory=DataPreprocessingParams
    )
    skeleton_method: SerializeAsAny[SkeletonMethod] = Field(default_factory=FASSkeletonMethod)
    orientation_method: SerializeAsAny[OrientationMethod] = Field(default_factory=FCIOrientationMethod)
    causal_effect_methods: Optional[List[SerializeAsAny[CausalEffectMethod]]] = Field(
        default_factory=lambda: [CausalEffectMethod()]
    )
    @field_validator("skeleton_method", "orientation_method", mode="before")
    @classmethod
    def parse_discovery_method(cls, value, info):
        if not isinstance(value, dict):
            return value
        choices = (FASSkeletonMethod, BCSLSkeletonMethod) if info.field_name == "skeleton_method" else (
            FCIOrientationMethod, HillClimbingOrientationMethod
        )
        by_name = {m.model_fields["name"].default: m for m in choices}
        method = by_name.get(value.get("name", choices[0].model_fields["name"].default))
        if method is None:
            raise ValueError(f"Unsupported {info.field_name}: {value.get('name')}")
        return method.model_validate(value)

    @field_validator("causal_effect_methods", mode="before")
    @classmethod
    def parse_effect_methods(cls, values):
        if values is None:
            return None
        by_name = {m.model_fields["name"].default: m for m in (
            PearsonCausalEffectMethod, SpearmanCausalEffectMethod, MICausalEffectMethod,
            KCICausalEffectMethod, SEMCausalEffectMethod, SEMClimbingCausalEffectMethod,
            PYSRCausalEffectMethod,
        )}
        result = []
        for value in values:
            if not isinstance(value, dict):
                result.append(value)
                continue
            method = by_name.get(value.get("name", "pearson"), CausalEffectMethod)
            if value.get("params") and set(value) <= set(CausalEffectMethod.model_fields):
                method = CausalEffectMethod
            if method is PYSRCausalEffectMethod and value.get("hc_orient_undirected_edges"):
                method = PYSRCausalEffectMethodHillClimbing
            result.append(method.model_validate(value))
        return result

    schema_version: Literal[1] = 1
    temporal_config: Optional[TemporalConfig] = None
    mediation_config: Optional[MediationAnalysisConfig] = None
    study_name: str = Field(default_factory=lambda: f"study_{uuid.uuid4()}")
    output_path: str = "./output/causal_toolkit_results"
    show_plots: bool = False
    save_plots: bool = True
    strict: bool = False
    verbose: bool = False
    seed: int = 42

    model_config = ConfigDict(validate_assignment=True, extra="forbid")
