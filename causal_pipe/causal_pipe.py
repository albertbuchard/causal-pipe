import hashlib
import logging
import subprocess
import uuid
from importlib import metadata
import os
import traceback
import warnings
from typing import Optional, Dict, Any, Tuple, List, Set

import pandas as pd
from bcsl.bcsl import BCSL
from bcsl.fci import fci_orient_edges_from_graph_node_sepsets
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.utils.FAS import fas
from causallearn.utils.cit import CIT

from causal_pipe.background_knowledge import BackgroundKnowledge
from causal_pipe.causal_discovery.static_causal_discovery import (
    prepare_data_for_causal_discovery,
    perform_data_validity_checks,
    visualize_graph,
)
from causal_pipe.imputation.imputation import perform_multiple_imputation
from causal_pipe.partial_correlations.partial_correlations import (
    compute_partial_correlations,
)
from causal_pipe.preprocess.utilities import ensure_data_types
from causal_pipe.sem.sem import (
    fit_sem_lavaan,
    search_best_graph_climber,
)
from causal_pipe.causal_discovery.fas_bootstrap import bootstrap_fas_edge_stability
from causal_pipe.causal_discovery.bootstrap_utils import make_graph
from causal_pipe.temporal import (
    clone_background_knowledge,
    expand_temporal_data,
    temporal_sampling_frame,
    merge_temporal_background_knowledge,
)
from causal_pipe.utilities.graph_utilities import (
    copy_graph,
    unify_edge_types_directed_undirected,
    general_graph_to_sem_model,
    get_nodes_from_node_names,
    add_edge_coefficients_from_sem_fit,
    add_edge_probabilities_to_graph, add_psyr_structural_equation_to_edge_coefficients,
)
from causal_pipe.utilities.plot_utilities import plot_correlation_graph
from causal_pipe.pysr.pysr_regression import symbolic_regression_causal_effect
from causal_pipe.pysr.cyclic_scm import CyclicSCMSimulator
from causal_pipe.pysr.pysr_helpers import SimulatorConfig
from causal_pipe.mediation import run_mediation_analysis_for_pipe
from .pipe_config import (
    CausalPipeConfig,
    FASSkeletonMethod,
    BCSLSkeletonMethod,
    FCIOrientationMethod,
    HillClimbingOrientationMethod,
    VariableTypes,
    CausalEffectMethodNameEnum,
    CausalEffectMethod,
    PearsonCausalEffectMethod,
    SpearmanCausalEffectMethod,
    MICausalEffectMethod,
    KCICausalEffectMethod,
    SEMCausalEffectMethod,
    SEMClimbingCausalEffectMethod,
    PYSRCausalEffectMethod, HandlingMissingEnum,
)
from .pysr.pysr_hill_climber import search_best_graph_climber_pysr
from .utilities.utilities import dump_json_to, set_seed_python_and_r


class CausalPipe:
    """
    CausalPipe is a comprehensive pipeline for performing structural causal discovery and causal effect estimation.
    It handles data preprocessing, skeleton identification, edge orientation, and causal effect estimation.

    Features:
    - Data preprocessing: Handling missing values, encoding categorical variables, and feature selection.
    - Skeleton identification: Choose between FAS or BCSL methods.
    - Edge orientation: Use FCI or Hill Climbing algorithms.
    - Causal effect estimation: Utilize methods like Partial Linear Correlation and Partial Nonlinear Correlation.
    - Visualization: Generate plots for correlation graphs, skeletons, and final DAGs.
    """

    def __init__(self, config: CausalPipeConfig):
        """
        Initialize the CausalPipe.

        Parameters:
        - config (CausalPipeConfig): Comprehensive configuration for the toolkit.
        """
        # Initialize error logging
        self.errors: List[str] = []
        self.config = config

        # Variable types
        if isinstance(config.variable_types, dict):
            config.variable_types = VariableTypes(**config.variable_types)
        self.variable_types = config.variable_types
        self.base_variable_types = self.variable_types.model_copy(deep=True)
        self.filtered_variables = []

        # Method configurations
        self.preprocessing_params = config.preprocessing_params
        self.skeleton_method = config.skeleton_method
        self.orientation_method = config.orientation_method
        self.temporal_config = config.temporal_config
        if self.temporal_config and not (isinstance(self.skeleton_method, FASSkeletonMethod)
                                         and isinstance(self.orientation_method, FCIOrientationMethod)):
            raise NotImplementedError("Temporal discovery requires FAS and FCI")
        self.causal_effect_methods = [
            self._convert_causal_effect_method(m)
            for m in (config.causal_effect_methods or [])
        ]

        # General settings
        self.show_plots = config.show_plots
        self.study_name = config.study_name
        self.root_output_folder = config.output_path
        if not self.study_name or self.study_name in (".", "..") or os.path.basename(self.study_name) != self.study_name:
            raise ValueError("study_name must be a single directory name")
        self._study_path = os.path.join(self.root_output_folder, self.study_name)
        self.output_path = self._study_path
        self.verbose = config.verbose
        self.seed = config.seed

        # Create output directory
        os.makedirs(self.output_path, exist_ok=True)

        # Set up logging
        self._setup_logging()

        self._reset_run()

    def _start_run(self, frame):
        self._reset_run()
        self.manifest = {}
        self.run_id = uuid.uuid4().hex
        self.output_path = self._study_path
        # Keep the first run's historical layout. Never mix files from retries.
        try:
            if os.listdir(self._study_path):
                raise FileExistsError
            with open(os.path.join(self._study_path, "run_manifest.json"), "x") as handle:
                handle.write("{}")
        except FileExistsError:
            self.output_path = os.path.join(self._study_path, "runs", self.run_id)
            os.makedirs(self.output_path, exist_ok=False)
        self._setup_logging()
        set_seed_python_and_r(self.seed)
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        import platform
        versions = {"python": platform.python_version()}
        for package in ("causal-pipe", "numpy", "scipy", "pandas", "causal-learn",
                        "bcsl-python", "rpy2", "pysr", "pydantic"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
        try:
            from rpy2 import robjects as ro
            versions["R"] = str(ro.r("R.version.string")[0])
            for package in ("lavaan", "mice", "dplyr", "nonnest2"):
                version = ro.r(f"tryCatch(as.character(packageVersion('{package}')), error=function(e) '')")[0]
                if version:
                    versions[package] = str(version)
        except (ImportError, OSError, RuntimeError):
            pass
        digest = hashlib.sha256(str(list(frame.columns)).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
        self.manifest = {
            "schema_version": 1, "run_id": self.run_id, "revision": revision,
            "versions": versions, "config": self.config.model_dump(), "warnings": [],
            "data_sha256": digest.hexdigest(), "n_input": len(frame),
        }
        self._record_stage("preprocessing")

    def _record_stage(self, stage):
        if not hasattr(self, "manifest"):
            return
        self.manifest.update(stage=stage, errors=[e.splitlines()[0] for e in self.errors],
                             imposed_edges=sorted(self._imposed_edges))
        if self.preprocessed_data is not None:
            self.manifest.update(n_analysis=len(self.preprocessed_data),
                                 variables=list(self.preprocessed_data.columns))
        if self.directed_graph is not None:
            self.manifest["graph"] = self.directed_graph
        dump_json_to(self.manifest, os.path.join(self.output_path, "run_manifest.json"))

    def _render(self, renderer, *args, **kwargs):
        if not self.config.save_plots:
            kwargs["output_path"] = None
        if kwargs.get("show") or kwargs.get("output_path"):
            renderer(*args, **kwargs)

    def _reset_run(self):
        """Invalidate every result when a new dataset is supplied."""
        self.errors = []
        self.variable_types = self.base_variable_types.model_copy(deep=True)
        self.filtered_variables = []
        self.fas_edge_probabilities = {}
        self.best_graph_with_fas_bootstrap = None
        self.temporal_resampling = None
        self._mediation_background_knowledge_application = None
        self._required_edges = set()
        self._imposed_edges = set()
        self.preprocessed_data: Optional[pd.DataFrame] = None
        self.undirected_graph: Optional[GeneralGraph] = None
        self.sepsets: Dict[Tuple[int, int], Set[int]] = {}
        self.directed_graph: Optional[GeneralGraph] = None
        self.causal_effects: Dict[str, Any] = {}
        self.mediation_results: Dict[str, Any] = {}
        self.temporal_metadata: Dict[str, Any] = {}
        self.temporal_background_knowledge: Optional[BackgroundKnowledge] = None
        self.temporal_background_knowledge_constraints: Dict[str, Any] = {}
        self.lagged_column_map: Dict[str, Dict[str, str]] = {}
        self.temporal_bootstrap_unit: Optional[str] = None
        self.temporal_bootstrap_cluster_labels: Optional[List[Any]] = None
        self.temporal_bootstrap_block_length: Optional[int] = None

    def _convert_causal_effect_method(self, method: CausalEffectMethod) -> CausalEffectMethod:
        """Convert a generic ``CausalEffectMethod`` into a specific subclass."""

        if method.__class__ is CausalEffectMethod:
            params = dict(method.params or {})
            common_args = {
                "directed": method.directed,
                "respect_pag": params.pop("respect_pag", method.respect_pag),
                "chain_orientation": params.pop("chain_orientation", method.chain_orientation),
            }
            if method.name == CausalEffectMethodNameEnum.PEARSON:
                return PearsonCausalEffectMethod(**common_args)
            if method.name == CausalEffectMethodNameEnum.SPEARMAN:
                return SpearmanCausalEffectMethod(**common_args)
            if method.name == CausalEffectMethodNameEnum.MI:
                return MICausalEffectMethod(**common_args)
            if method.name == CausalEffectMethodNameEnum.KCI:
                return KCICausalEffectMethod(**common_args)
            if method.name == CausalEffectMethodNameEnum.SEM:
                return SEMCausalEffectMethod(**common_args, **params)
            if method.name == CausalEffectMethodNameEnum.SEM_CLIMBING:
                return SEMClimbingCausalEffectMethod(**common_args, **params)
            if method.name == CausalEffectMethodNameEnum.PYSR:
                known = {
                    k: params.pop(k)
                    for k in [
                        "noise_kind",
                        "alpha",
                        "tol",
                        "max_iter",
                        "restarts",
                        "standardized_init",
                        "hc_orient_undirected_edges",
                        "hc_max_iter",
                        "estimator",
                    ]
                    if k in params
                }
                engine_options = params.pop("pysr_params", {})
                return PYSRCausalEffectMethod(
                    **common_args, pysr_params={**params, **engine_options}, **known
                )
        return method

    def _setup_logging(self):
        """
        Set up the logging configuration.
        """
        if hasattr(self, "logger"):
            for handler in self.logger.handlers:
                handler.close()
        self.logger = logging.Logger(self.study_name)
        self.logger.setLevel(logging.ERROR)

        # Create handlers
        log_file = os.path.join(self.output_path, "error.log")
        file_handler = logging.FileHandler(log_file, delay=True)
        file_handler.setLevel(logging.ERROR)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.ERROR)

        # Create formatter and add it to handlers
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Add handlers to the logger
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

    def _log_error(self, method_name: str, exception: Exception):
        """
        Log an error message with traceback.

        Parameters:
        - method_name (str): Name of the method where the error occurred.
        - exception (Exception): The exception that was raised.
        """
        error_trace = traceback.format_exc()
        error_msg = (
            f"Error in {method_name}: {str(exception)}\nTraceback:\n{error_trace}"
        )
        self.errors.append(error_msg)
        self.logger.error(error_msg)
        self._record_stage("failed")
        if self.config.strict:
            raise exception
        if self.verbose:
            print(error_msg)

    def show_errors(self):
        """
        Display all logged errors in a user-friendly format.
        """
        if not self.errors:
            print("No errors encountered.")
            return

        print("\n=== Pipeline Errors ===")
        for idx, error in enumerate(self.errors, 1):
            print(f"\nError {idx}:\n{error}")
        print("=======================\n")

    def has_errors(self) -> bool:
        """
        Check if any errors have been logged.

        Returns:
        - bool: True if there are errors, False otherwise.
        """
        return len(self.errors) > 0

    def preprocess_data(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        Preprocess the input DataFrame based on the specified parameters.

        Steps:
        - Handle missing values and impute using 'MICE'.
        - Prepare the data for mixed model, including categorical and float columns.
        - Prepare the data for causal discovery.

        Parameters:
        - df (pd.DataFrame): Raw input data.

        Returns:
        - Optional[pd.DataFrame]: Preprocessed data ready for causal discovery, or None if an error occurred.
        """
        method_name = "preprocess_data"
        try:
            self._start_run(df)
            print("Starting data preprocessing...")

            # Define variable types
            active_variable_types = self.base_variable_types

            df_prepared = df.copy()
            if self.temporal_config is not None:
                print("Preparing temporal lag-expanded data...")
                temporal_result = expand_temporal_data(
                    df_prepared,
                    temporal_config=self.temporal_config,
                    variable_types=self.base_variable_types,
                )
                df_prepared = temporal_result.data
                active_variable_types = VariableTypes(**temporal_result.variable_types)
                self.variable_types = active_variable_types
                self.temporal_metadata = temporal_result.metadata
                self.temporal_background_knowledge_constraints = (
                    temporal_result.knowledge_constraints
                )
                self.lagged_column_map = temporal_result.lagged_column_map
                self.temporal_bootstrap_unit = temporal_result.bootstrap_unit
                self.temporal_bootstrap_cluster_labels = (
                    temporal_result.bootstrap_cluster_labels
                )
                self.temporal_bootstrap_block_length = (
                    temporal_result.bootstrap_block_length
                )
                dump_json_to(
                    self.temporal_metadata,
                    os.path.join(self.output_path, "temporal_metadata.json"),
                )
            else:
                self.variable_types = self.base_variable_types
                self.temporal_metadata = {}
                self.temporal_background_knowledge_constraints = {}
                self.lagged_column_map = {}
                self.temporal_bootstrap_unit = None
                self.temporal_bootstrap_cluster_labels = None
                self.temporal_bootstrap_block_length = None

            continuous_vars = active_variable_types.continuous
            ordinal_vars = active_variable_types.ordinal
            nominal_vars = active_variable_types.nominal
            all_vars = continuous_vars + ordinal_vars + nominal_vars

            if not all_vars:
                raise ValueError(
                    "No variables specified in variable_types. Please define at least one variable."
                )

            if not df_prepared.columns.is_unique or len(set(all_vars)) != len(all_vars):
                raise ValueError("Input and declared variables must be unique")
            if self.temporal_config is None:
                missing = set(all_vars).difference(df_prepared)
                if missing:
                    raise ValueError(f"Missing declared columns: {sorted(missing)}")
                df_prepared = df_prepared[[c for c in df_prepared if c in all_vars]]
            if not self.preprocessing_params.no_preprocessing:
                # Prepare data for mixed model
                print("Preparing data for mixed model...")
                df_prepared = ensure_data_types(
                    df_prepared,
                    categorical_cols=nominal_vars + ordinal_vars,
                    float_cols=continuous_vars,
                    cat_to_codes=self.preprocessing_params.cat_to_codes,
                    standardize=False,
                )
                df_prepared = df_prepared.reset_index(drop=True)

                # Handle missing values and imputation using 'MICE'
                n_missing = df_prepared.isnull().sum().sum()
                if n_missing > 0:
                    print(f"Found {n_missing} missing values in the dataset.")
                    if self.preprocessing_params.handling_missing == HandlingMissingEnum.DROP:
                        print("Dropping rows with missing values...")
                        df_prepared = df_prepared.dropna()
                    elif self.preprocessing_params.handling_missing == HandlingMissingEnum.IMPUTE:
                        print(
                            f"Performing data imputation using {self.preprocessing_params.imputation_method}..."
                        )
                        if self.preprocessing_params.imputation_method == "mice":
                            warnings.warn(
                                "MICE imputation not implemented fully, no pooling across multiple imputations yet.",
                                UserWarning,
                            )
                        mice_dfs = perform_multiple_imputation(
                            df_prepared,
                            impute_cols=continuous_vars + nominal_vars + ordinal_vars,
                            full_obs_cols=self.preprocessing_params.full_obs_cols,
                            categorical_cols=nominal_vars + ordinal_vars,
                            method=self.preprocessing_params.imputation_method,
                            r_mice=self.preprocessing_params.use_r_mice,
                        )
                        # Use the first imputed dataset
                        # TODO: pooling results across multiple imputations
                        df_prepared = mice_dfs[0]
                    else:
                        raise ValueError(
                            f"Unsupported missing value handling method: {self.preprocessing_params.handling_missing}"
                        )

                # Check for empty features
                empty_features = df_prepared.columns[df_prepared.isnull().all()]
                if len(empty_features) > 0:
                    raise ValueError(
                        f"Empty features found after imputation: {empty_features}"
                    )

                # Prepare data for causal discovery
                print("Preparing data for causal discovery...")
                initial_columns = set(list(df_prepared.columns))
                df_prepared = prepare_data_for_causal_discovery(
                    df_prepared,
                    handle_missing="error",
                    encode_categorical=self.preprocessing_params.cat_to_codes,
                    scale_data=self.preprocessing_params.standardize,
                    keep_only_correlated_with=self.preprocessing_params.keep_only_correlated_with,
                    filter_method=self.preprocessing_params.filter_method,
                    filter_threshold=self.preprocessing_params.filter_threshold,
                )
                self.filtered_variables = list(
                    initial_columns - set(list(df_prepared.columns))
                )
                if self.filtered_variables:
                    print(
                        f"Filtered out variables: {self.filtered_variables} due to low "
                        f"correlation with {self.preprocessing_params.keep_only_correlated_with} "
                        f"- using {self.preprocessing_params.filter_method} filter."
                    )

            if self.temporal_config:
                self.temporal_resampling = temporal_sampling_frame(
                    temporal_result, df_prepared,
                    self.preprocessing_params.standardize and not self.preprocessing_params.no_preprocessing,
                )
                self.temporal_bootstrap_cluster_labels = self.temporal_resampling["labels"]
                dump_json_to(self.temporal_metadata, os.path.join(self.output_path, "temporal_metadata.json"))
            df_prepared = df_prepared.reset_index(drop=True)
            # Perform data validity checks
            with warnings.catch_warnings(record=True) as diagnostics:
                test_results = perform_data_validity_checks(df_prepared)
            for diagnostic in diagnostics:
                self.manifest["warnings"].append(str(diagnostic.message))
                warnings.warn(diagnostic.message, diagnostic.category)
            if self.output_path:
                with open(
                    os.path.join(self.output_path, "data_validity_checks.txt"), "w"
                ) as f:
                    f.write(f"{test_results}")

            self.preprocessed_data = df_prepared
            self._record_stage("preprocessed")
            print("Data preprocessing completed.")
            return self.preprocessed_data

        except Exception as e:
            self._log_error(method_name, e)
            return None

    def identify_skeleton(
        self, df: Optional[pd.DataFrame] = None, show_plots: Optional[bool] = None
    ) -> Optional[Tuple[GeneralGraph, Dict[Tuple[int, int], Set[int]]]]:
        """
        Identify the global skeleton of the causal graph using the specified method.

        Parameters:
        - df (Optional[pd.DataFrame]): Raw input data. If None, uses preprocessed data.
        - show_plots (Optional[bool]): Whether to display plots. Overrides the default setting.

        Returns:
        - Optional[Tuple[GeneralGraph, Dict[Tuple[int, int], Set[int]]]]: The undirected graph and sepsets, or None if an error occurred.
        """
        method_name = "identify_skeleton"
        try:
            if df is not None:
                print("Preprocessing data...")
                if self.preprocess_data(df) is None:
                    return None
            else:
                if self.preprocessed_data is None:
                    raise ValueError(
                        "Data must be preprocessed before identifying skeleton."
                    )

            if show_plots is None:
                show_plots = self.show_plots

            print(
                f"Identifying global skeleton using {self.skeleton_method.name} method..."
            )
            df = self.preprocessed_data

            if isinstance(self.skeleton_method, BCSLSkeletonMethod):
                if self.temporal_config is not None:
                    raise NotImplementedError(
                        "Temporal mode currently supports FAS skeleton discovery only."
                    )
                bcsl = BCSL(
                    data=df,
                    num_bootstrap_samples=self.skeleton_method.bootstrap_resamples,
                    conditional_independence_method=self.skeleton_method.conditional_independence_method,
                    multiple_comparison_correction=self.skeleton_method.multiple_comparison_correction,
                    bootstrap_all_edges=self.skeleton_method.bootstrap_all_edges,
                    use_aee_alpha=self.skeleton_method.use_aee_alpha,
                    max_k=self.skeleton_method.max_k,
                    verbose=self.verbose,
                )
                self.undirected_graph = bcsl.combine_local_to_global_skeleton(
                    bootstrap_all_edges=self.skeleton_method.bootstrap_all_edges
                )
                self.sepsets = bcsl.sepsets

                print("Global skeleton (resolved):", bcsl.global_skeleton)
                self._render(visualize_graph,
                    self.undirected_graph,
                    title="BCSL Global Skeleton",
                    show=show_plots,
                    output_path=os.path.join(
                        self.output_path, "BCSL_Global_Skeleton.png"
                    ),
                )
            elif isinstance(self.skeleton_method, FASSkeletonMethod):
                if self.skeleton_method.conditional_independence_method == "gsq":
                    raise NotImplementedError(
                        "GSQ method is not yet supported for skeleton identification."
                    )
                # FAS (“Fast Adjacency Search”) is the adjacency search of the PC algorithm, used as a first step for the FCI algorithm.
                nodes = get_nodes_from_node_names(node_names=list(df.columns))
                fas_knowledge = self.skeleton_method.knowledge
                if self.temporal_config is not None:
                    fas_knowledge = self._temporal_background_knowledge(
                        clone_background_knowledge(fas_knowledge), nodes=nodes
                    )
                self._collect_required(nodes, fas_knowledge)
                cit_method = CIT(
                    data=df.values,
                    method=self.skeleton_method.conditional_independence_method,
                )
                graph, sepsets, test_results = fas(
                    data=df.values,
                    nodes=nodes,
                    independence_test_method=cit_method,
                    alpha=self.skeleton_method.alpha,
                    knowledge=fas_knowledge,
                    depth=self.skeleton_method.depth,
                    show_progress=self.verbose,
                )
                self.undirected_graph = graph
                self.sepsets = sepsets
                self._enforce_required(graph, directed=False)

                print("Global skeleton (FAS):", graph)
                self._render(visualize_graph,
                    self.undirected_graph,
                    title="FAS Global Skeleton",
                    # labels=dict(zip(range(len(df.columns)), df.columns)),
                    show=show_plots,
                    output_path=os.path.join(
                        self.output_path, "FAS_Global_Skeleton.png"
                    ),
                )
                if self.skeleton_method.bootstrap_resamples > 0:
                    self.manifest["fas_bootstrap_seed"] = (
                        self.seed if self.skeleton_method.bootstrap_random_state is None
                        else self.skeleton_method.bootstrap_random_state
                    )
                    fas_kwargs = dict(
                        alpha=self.skeleton_method.alpha,
                        depth=self.skeleton_method.depth,
                        knowledge=fas_knowledge,
                        conditional_independence_method=self.skeleton_method.conditional_independence_method,
                    )
                    (
                        self.fas_edge_probabilities,
                        self.best_graph_with_fas_bootstrap,
                    ) = bootstrap_fas_edge_stability(
                        df,
                        resamples=self.skeleton_method.bootstrap_resamples,
                        random_state=self.manifest["fas_bootstrap_seed"],
                        fas_kwargs=fas_kwargs,
                        output_dir=os.path.join(self.output_path, "fas_bootstrap") if self.config.save_plots else None,
                        n_jobs=self.skeleton_method.n_jobs,
                        bootstrap_unit=(
                            self.temporal_bootstrap_unit
                            if self.temporal_config is not None
                            else "row"
                        ),
                        cluster_labels=self.temporal_bootstrap_cluster_labels,
                        block_length=self.temporal_bootstrap_block_length,
                    )
                    oriented_probs = {
                        k: {"TAIL-TAIL": v} for k, v in self.fas_edge_probabilities.items()
                    }
                    prob_graph, edges_with_probabilities = add_edge_probabilities_to_graph(
                        self.undirected_graph, oriented_probs
                    )
                    self._render(visualize_graph,
                        prob_graph,
                        edges=edges_with_probabilities,
                        title="FAS Graph with Bootstrap Probabilities",
                        show=show_plots,
                        output_path=os.path.join(
                            self.output_path,
                            "fas_bootstrap",
                            "full_graph.png",
                        ),
                    )
                    if self.skeleton_method.bootstrap_edge_threshold is not None:
                        threshold = self.skeleton_method.bootstrap_edge_threshold
                        node_names = list(df.columns)
                        filtered_edges = []
                        for edge in self.undirected_graph.get_graph_edges():
                            a = edge.get_node1().get_name()
                            b = edge.get_node2().get_name()
                            if (
                                self.fas_edge_probabilities.get((a, b), 0.0)
                                >= threshold
                            ):
                                filtered_edges.append((a, b, "TAIL", "TAIL"))
                        self.undirected_graph = make_graph(node_names, filtered_edges)
                        self._enforce_required(self.undirected_graph, directed=False)
                        prob_graph, edges_with_probabilities = add_edge_probabilities_to_graph(
                            self.undirected_graph, oriented_probs
                        )
                        self._render(visualize_graph,
                            prob_graph,
                            edges=edges_with_probabilities,
                            title=f"FAS Graph with Bootstrap Probabilities (threshold={threshold})",
                            show=show_plots,
                            output_path=os.path.join(
                                self.output_path,
                                "fas_bootstrap",
                                "full_graph_thresholded.png",
                            ),
                        )
            else:
                raise ValueError(
                    f"Unsupported skeleton method: {self.skeleton_method.name}"
                )

            print("Skeleton identification completed.")
            return self.undirected_graph, self.sepsets

        except Exception as e:
            self._log_error(method_name, e)
            return None

    def orient_edges(
        self, df: Optional[pd.DataFrame] = None, show_plot: bool = False
    ) -> Optional[GeneralGraph]:
        """
        Orient the edges of the skeleton using the specified orientation method.

        Parameters:
        - df (Optional[pd.DataFrame]): Raw input data. If None, uses preprocessed data.
        - show_plot (bool): Whether to display the resulting graph.

        Returns:
        - Optional[GeneralGraph]: The directed graph, or None if an error occurred.
        """
        method_name = "orient_edges"
        try:
            if df is not None:
                if self.identify_skeleton(df) is None:
                    return None
            else:
                if self.undirected_graph is None:
                    if self.preprocessed_data is None:
                        raise ValueError(
                            "Data must be preprocessed before orienting edges."
                        )
                    if self.identify_skeleton() is None:
                        return None

            print(f"Orienting edges using {self.orientation_method.name} method...")
            df = self.preprocessed_data

            if isinstance(self.orientation_method, FCIOrientationMethod):
                background_knowledge = self.orientation_method.background_knowledge
                if self.temporal_config is not None:
                    background_knowledge = self._temporal_background_knowledge(
                        clone_background_knowledge(background_knowledge),
                        nodes=self.undirected_graph.nodes,
                    )
                if list(df.columns) != self.undirected_graph.get_node_names():
                    raise ValueError("FCI graph order does not match discovery columns")
                # Stability-only removals have no measured separating set.
                # FCI treats None as unknown and an empty set as independence.
                sepsets = dict(self.sepsets)
                for i, node in enumerate(self.undirected_graph.nodes):
                    for j, other in enumerate(self.undirected_graph.nodes):
                        if i != j and not self.undirected_graph.is_adjacent_to(node, other):
                            sepsets.setdefault((i, j), sepsets.get((j, i)))
                graph_fci, edges_fci = fci_orient_edges_from_graph_node_sepsets(
                    data=df.values,
                    graph=copy_graph(self.undirected_graph),
                    nodes=self.undirected_graph.nodes,
                    sepsets=sepsets,
                    background_knowledge=background_knowledge,
                    independence_test_method=self.orientation_method.conditional_independence_method,
                    alpha=self.orientation_method.alpha,
                    max_path_length=self.orientation_method.max_path_length,
                    verbose=self.verbose,
                )
                self._enforce_required(graph_fci, directed=True)
                self._render(visualize_graph,
                    graph_fci,
                    title="Causal Learn FCI Result",
                    show=show_plot,
                    output_path=os.path.join(self.output_path, "FCI_Result.png"),
                )
                self.directed_graph = graph_fci
            elif isinstance(self.orientation_method, HillClimbingOrientationMethod):
                bcsl = BCSL(
                    data=df,
                    max_k=self.orientation_method.max_k,
                    multiple_comparison_correction=self.orientation_method.multiple_comparison_correction,
                    verbose=self.verbose,
                )
                self.directed_graph = bcsl.orient_edges_hill_climbing(
                    undirected_graph=copy_graph(self.undirected_graph)
                )
                self._render(visualize_graph,
                    self.directed_graph,
                    title="Hill Climbing Oriented Graph",
                    show=show_plot,
                    output_path=os.path.join(
                        self.output_path, "Hill_Climbing_Result.png"
                    ),
                )
            else:
                raise ValueError(
                    f"Unsupported orientation method: {self.orientation_method.name}"
                )

            self._record_stage("oriented")
            print("Edge orientation completed.")
            return self.directed_graph

        except Exception as e:
            self._log_error(method_name, e)
            return None

    def _collect_required(self, nodes, knowledge):
        """FAS can prune required edges. Preserve these as assumptions, not discoveries."""
        rules = [k for k in (knowledge, getattr(self.orientation_method, "background_knowledge", None))
                 if k is not None]
        self._required_edges = set(self.temporal_background_knowledge_constraints.get("required", []))
        for a in nodes:
            for b in nodes:
                if a != b and any(k.is_required(a, b) for k in rules):
                    self._required_edges.add((a.get_name(), b.get_name()))
                    if any(k.is_forbidden(a, b) or k.is_required(b, a) for k in rules):
                        raise ValueError(f"Conflicting background knowledge for {a} -> {b}")

    def _enforce_required(self, graph, *, directed):
        nodes = {n.get_name(): n for n in graph.nodes}
        for a, b in sorted(self._required_edges):
            if a not in nodes or b not in nodes:
                raise ValueError(f"Required edge references a removed variable: {a} -> {b}")
            source, target = nodes[a], nodes[b]
            edge = graph.get_edge(source, target)
            if edge is not None and (not directed or graph.is_directed_from_to(source, target)):
                continue
            if edge is not None:
                graph.remove_edge(edge)
            graph.add_edge(Edge(source, target, Endpoint.TAIL,
                                Endpoint.ARROW if directed else Endpoint.TAIL))
            self._imposed_edges.add((a, b))
            i, j = graph.node_map[source], graph.node_map[target]
            self.sepsets.pop((i, j), None)
            self.sepsets.pop((j, i), None)
            if not graph.is_adjacent_to(source, target) or (
                directed and not graph.is_directed_from_to(source, target)
            ):
                raise ValueError(f"Unsatisfied required edge: {a} -> {b}")

        if self.temporal_metadata:
            forbidden = set(self.temporal_background_knowledge_constraints["forbidden"])
            for a, b in forbidden:
                if a not in nodes or b not in nodes:
                    continue
                if ((b, a) in forbidden and graph.is_adjacent_to(nodes[a], nodes[b])):
                    graph.remove_edge(graph.get_edge(nodes[a], nodes[b]))
                elif directed and graph.is_directed_from_to(nodes[a], nodes[b]):
                    raise ValueError(f"Forbidden temporal edge: {a} -> {b}")
            bk = self.temporal_metadata["background_knowledge"]
            bk.update(requested=sorted(self._required_edges), imposed=sorted(self._imposed_edges))
            if directed:
                bk.update(satisfied=sorted(self._required_edges), unmet=[])
            dump_json_to(self.temporal_metadata, os.path.join(self.output_path, "temporal_metadata.json"))

    def _temporal_background_knowledge(
        self,
        base_knowledge: Optional[BackgroundKnowledge],
        *,
        nodes: Optional[List[Any]] = None,
    ) -> BackgroundKnowledge:
        """Build or merge temporal background knowledge for FAS/FCI."""

        knowledge, conflicts = merge_temporal_background_knowledge(
            base_knowledge,
            self.temporal_background_knowledge_constraints,
            background_knowledge_cls=BackgroundKnowledge,
            nodes=nodes,
        )
        self.temporal_background_knowledge = knowledge
        if self.temporal_metadata:
            bk = self.temporal_metadata.setdefault("background_knowledge", {})
            existing_conflicts = bk.get("conflicts", [])
            bk["conflicts"] = existing_conflicts + conflicts
            dump_json_to(
                self.temporal_metadata,
                os.path.join(self.output_path, "temporal_metadata.json"),
            )
        if conflicts:
            raise ValueError(f"Conflicting temporal constraints: {conflicts}")
        return knowledge

    def estimate_causal_effects(
        self, df: Optional[pd.DataFrame] = None, show_plot: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Estimate causal effects using the specified methods.

        Parameters:
        - df (Optional[pd.DataFrame]): Raw input data. If None, uses preprocessed data.
        - show_plot (bool): Whether to display plots.

        Returns:
        - Optional[Dict[str, Any]]: The estimated causal effects, or None if an error occurred.
        """
        method_name = "estimate_causal_effects"
        try:
            if self.causal_effect_methods is None:
                print("No causal effect estimation methods specified.")
                self.causal_effects = None
                return None

            if df is not None and self.orient_edges(df) is None:
                return None
            if self.directed_graph is None or self.preprocessed_data is None:
                raise ValueError("Edges must be oriented before estimating causal effects.")

            print("Estimating causal effects...")
            df = self.preprocessed_data

            for method in self.causal_effect_methods:
                if method.name in ["pearson", "spearman", "mi", "kci"]:
                    # Partial Correlation / MI / KCI
                    graph = (
                        self.directed_graph
                        if method.directed
                        else self.undirected_graph
                    )
                    self.causal_effects[method.name] = compute_partial_correlations(
                        df, method=method.name, known_graph=graph
                    )
                    out_dir = os.path.join(
                        self.output_path, "causal_effect", method.name
                    )
                    os.makedirs(out_dir, exist_ok=True)
                    self._render(plot_correlation_graph,
                        self.causal_effects[method.name],
                        labels=df.columns,
                        threshold=0.001,
                        layout="hierarchical",
                        auto_order=True,
                        node_size=2500,
                        node_color="lightblue",
                        font_size=12,
                        edge_cmap="bwr",
                        edge_vmin=-1,
                        edge_vmax=1,
                        min_edge_width=1,
                        max_edge_width=5,
                        title=f"{method.name.capitalize()} Partial Correlation Graph",
                        output_path=os.path.join(out_dir, f"{method.name}_result.png"),
                        show=show_plot,
                    )
                    dump_json_to(
                        data={"schema_version": 1, "method": method.name.value,
                              "variables": list(df.columns), "shape": list(self.causal_effects[method.name].shape),
                              "values": self.causal_effects[method.name]},
                        path=os.path.join(out_dir, f"{method.name}_results.json"),
                    )
                elif isinstance(method, SEMCausalEffectMethod):
                    # Structural Equation Modeling
                    directed_graph = unify_edge_types_directed_undirected(
                        self.directed_graph
                    )
                    model_str, exogenous_vars = general_graph_to_sem_model(
                        directed_graph
                    )

                    if hasattr(self, "manifest"):
                        self.manifest["sem_model"] = model_str
                    ordered = self.get_ordered_variable_names()
                    default_estimator = "ML"
                    if ordered:
                        default_estimator = "WLSMV"

                    estimator = method.estimator or default_estimator
                    self.causal_effects[method.name] = fit_sem_lavaan(
                        df,
                        model_str,
                        var_names=None,
                        estimator=estimator,
                        ordered=ordered,
                        exogenous_vars_model_1=exogenous_vars,
                    )
                    if not self.causal_effects[method.name].get("converged"):
                        raise RuntimeError("SEM model failed to converge")
                    coef_graph, edges_with_coefficients = (
                        add_edge_coefficients_from_sem_fit(
                            directed_graph,
                            model_output=self.causal_effects[method.name],
                        )
                    )
                    out_sem_dir = os.path.join(self.output_path, "causal_effect", "sem")
                    os.makedirs(out_sem_dir, exist_ok=True)
                    self._render(visualize_graph,
                        coef_graph,
                        edges=edges_with_coefficients,
                        title="SEM Result",
                        show=show_plot,
                        output_path=os.path.join(
                            out_sem_dir, "sem_result_with_coefficients.png"
                        ),
                    )
                    self._render(visualize_graph,
                        directed_graph,
                        title="SEM Result",
                        show=show_plot,
                        output_path=os.path.join(
                            out_sem_dir, "sem_result_without_coefficients.png"
                        ),
                    )
                    dump_json_to(
                        data=self.causal_effects[method.name],
                        path=os.path.join(out_sem_dir, "sem_results.json"),
                    )
                elif isinstance(method, SEMClimbingCausalEffectMethod):
                    # Structural Equation Modeling with Hill Climbing
                    ordered = self.get_ordered_variable_names()
                    default_estimator = "ML"
                    if ordered:
                        # default_estimator = "WLSMV"
                        default_estimator = "MLR"
                        warnings.warn(
                            "Ordered variables detected but not supported by SEM Climber. Using MLR estimator instead."
                        )
                    est = method.estimator or default_estimator
                    respect_pag = method.respect_pag
                    finalize_with_resid_covariances = (
                        method.finalize_with_resid_covariances
                    )
                    best_graph, sem_results = search_best_graph_climber(
                        df,
                        initial_graph=self.directed_graph,
                        node_names=list(df.columns),
                        max_iter=method.max_iter,
                        estimator=est,
                        ordered=ordered,
                        finalize_with_resid_covariances=finalize_with_resid_covariances,
                        augmentation_options=method.model_dump(include={
                            "mi_cutoff", "sepc_cutoff", "max_add", "delta_stop",
                            "whitelist_pairs", "forbid_pairs", "same_occasion_regex",
                        }),
                        respect_pag=respect_pag,
                    )
                    self.causal_effects[method.name] = {
                        "best_graph": best_graph,
                        "summary": sem_results,
                        "resid_cov_aug": sem_results.get("resid_cov_aug"),
                    }
                    if method.chain_orientation:
                        print("[Causal Pipe] Chain Orientation - Saving best graph from SEM Climber as directed graph "
                              "for future CE estimation.")
                        self.directed_graph = best_graph

                    print("Saving results to output directory.")
                    out_sem_dir = os.path.join(
                        self.output_path, "causal_effect", "sem_climber"
                    )
                    os.makedirs(out_sem_dir, exist_ok=True)
                    self._render(visualize_graph,
                        best_graph,
                        title="Best Graph Climber Result",
                        show=show_plot,
                        output_path=os.path.join(out_sem_dir, "best_graph.png"),
                    )
                    coef_graph, edges_with_coefficients = (
                        add_edge_coefficients_from_sem_fit(
                            best_graph,
                            model_output=self.causal_effects[method.name]["summary"],
                        )
                    )
                    self._render(visualize_graph,
                        coef_graph,
                        edges=edges_with_coefficients,
                        title="Best Graph Climber Result With Coefficients",
                        show=show_plot,
                        output_path=os.path.join(
                            out_sem_dir, "best_graph_with_coefficients.png"
                        ),
                    ) 
                    if sem_results is None:
                        sem_results = {"fit_summary": "Failure"}
                    # Keys to export
                    keys_to_extract = [
                        "resid_cov_aug", "converged",
                        "estimator",
                        "model_1_string",
                        "fit_summary",
                        "fit_measures",
                        "unstandardized_parameter_estimates",
                        "standardized_parameter_estimates",
                        "measurement_model",
                        "structural_model",
                        "residual_covariances",
                        "factor_scores",
                        "r2",
                        "log_likelihood",
                        "log_likelihoods",
                        "npar",
                        "n_samples",
                        "comparison_results",
                        "is_better_model",
                        "model_2_string",
                    ]
                    sem_results_to_dump = {
                        k: v for k, v in sem_results.items() if k in keys_to_extract
                    }
                    dump_json_to(
                        data=sem_results_to_dump,
                        path=os.path.join(out_sem_dir, "sem_climber_results.json"),
                    )
                    with open(os.path.join(out_sem_dir, "fit_summary.txt"), "w") as f:
                        f.write(f"{sem_results.get('fit_summary')}")
                elif isinstance(method, PYSRCausalEffectMethod):
                    # Output directory for PySR results
                    out_dir = os.path.join(
                        self.output_path, "causal_effect", method.name
                    )
                    os.makedirs(out_dir, exist_ok=True)
                    # Symbolic regression using PySR
                    graph = (
                        self.directed_graph
                        if method.directed
                        else self.undirected_graph
                    )
                    pysr_params = dict(method.pysr_params)
                    pysr_params["output_directory"] = os.path.join(out_dir, "pysr_output")
                    if method.hc_orient_undirected_edges:
                        # Run Hill Climbing
                        best_graph, best_score = search_best_graph_climber_pysr(
                            df,
                            initial_graph=graph,
                            pysr_params=pysr_params,
                            estimator=method.estimator,
                            max_iter=method.hc_max_iter,
                            respect_pag=method.respect_pag,
                            out_dir=out_dir,
                            simulator_config=SimulatorConfig(
                                noise_kind=method.noise_kind, alpha=method.alpha, tol=method.tol,
                                max_iter=method.max_iter, restarts=method.restarts,
                                standardized_init=method.standardized_init, seed=self.seed, out_dir=out_dir,
                            ),
                        )
                        self.causal_effects[method.name] = {
                            "final_graph": best_graph,
                            "best_score": best_score,
                            "structural_equations": best_score.get("structural_equations"),
                            "fit_measures": best_score.get("fit_measures"),
                        }
                        if method.chain_orientation:
                            print("[Causal Pipe] Chain Orientation - Saving best graph from Hill Climbing as directed "
                                  "graph for future CE estimation.")
                            self.directed_graph = best_graph
                    else:
                        pysr_fitter_output = symbolic_regression_causal_effect(
                            df,
                            graph,
                            pysr_params=pysr_params,
                        )
                        self.causal_effects[method.name] = {
                            "final_graph": pysr_fitter_output.final_graph,
                            "structural_equations": pysr_fitter_output.structural_equations,
                        }
                        simulator = CyclicSCMSimulator(
                            structural_equations=pysr_fitter_output.structural_equations,
                            undirected_graph=self.undirected_graph,
                            df_columns=list(df.columns),
                            seed=self.seed,
                            out_dir=out_dir
                        )
                        residuals, Omega, resid_rows = simulator.estimate_noise(
                            df
                        )
                        sim_data, solver_stats = simulator.simulate(
                            df,
                            Omega=Omega,
                            resid_rows=resid_rows,
                            out_dir=out_dir,
                            noise_kind=method.noise_kind,
                            alpha=method.alpha,
                            tol=method.tol,
                            max_iter=method.max_iter,
                            restarts=method.restarts,
                            standardized_init=method.standardized_init,
                        )
                        if solver_stats["nonconvergence_rate"]:
                            raise RuntimeError("Nonconverged PySR simulations. Check solver diagnostics.")
                        self.causal_effects[method.name][
                            "fit_measures"
                        ] = simulator.compute_fit_measures(
                            df, sim_data, residuals, solver_stats
                        )
                    dump_json_to(
                        data=self.causal_effects[method.name],
                        path=os.path.join(out_dir, f"{method.name}_results.json"),
                    )
                    coef_graph, edges, structural_equations = (
                        add_psyr_structural_equation_to_edge_coefficients(
                            final_graph=self.causal_effects[method.name]["final_graph"],
                            structural_equations=self.causal_effects[method.name]["structural_equations"],
                        )
                    )
                    graph_name = "pysr_result_with_equations.png"
                    if method.hc_orient_undirected_edges:
                        graph_name = "pysr_result_hc_best_graph_with_equations.png"

                    self._render(visualize_graph,
                        coef_graph,
                        edges=edges,
                        structural_equations=structural_equations,
                        title="PySR SCM Result",
                        show=show_plot,
                        output_path=os.path.join(
                            out_dir, graph_name
                        ),
                    )
                    dump_json_to(
                        self.causal_effects[method.name]["fit_measures"], os.path.join(out_dir, "fit_measures.json")
                    )
                else:
                    raise ValueError(
                        f"Unsupported causal effect estimation method: {method.name}"
                    )

            self._record_stage("effects")
            print("Causal effect estimation completed.")
            return self.causal_effects

        except Exception as e:
            self._log_error(method_name, e)
            return None

    def get_ordered_variable_names(self) -> List[str]:
        """
        Get the ordinal and nominal variable names.

        Returns:
        - List[str]: Variable names.
        """
        ordinal_vars = self.variable_types.ordinal
        nominal_vars = self.variable_types.nominal
        initial_vars = ordinal_vars + nominal_vars
        if self.filtered_variables and any(
            var in self.filtered_variables for var in initial_vars
        ):
            print(
                "-- Some ordinal/nominal variables were filtered out: ",
                self.filtered_variables,
            )
            return [var for var in initial_vars if var not in self.filtered_variables]
        return initial_vars

    def run_mediation_analysis(
        self,
        data: Optional[pd.DataFrame] = None,
        mediation_config: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Run SEM-backed mediation analysis for user-defined mediation paths.

        Existing preprocessed data, directed graph, temporal metadata, and
        causal-effect estimates are reused only when data is omitted. Supplying
        raw data always starts a new run. Preprocessing, skeleton identification and
        orientation are run first.
        """
        method_name = "run_mediation_analysis"
        try:
            result = run_mediation_analysis_for_pipe(
                self,
                data=data,
                mediation_config=mediation_config,
            )
            if hasattr(self, "manifest"):
                self.manifest["mediation_config"] = result["config"]
                self.manifest.setdefault("mediation_runs", []).append({
                    "output": os.path.relpath(result["output_path"], self.output_path),
                    "config": result["config"],
                    "models": {name: item["models"] for name, item in result["analyses"].items()},
                })
                self.manifest["warnings"].extend(
                    msg for item in result["analyses"].values() for msg in item["warnings"]
                )
            self._record_stage("mediation")
            return result
        except Exception as e:
            self._log_error(method_name, e)
            return None

    def run_pipeline(self, df: pd.DataFrame):
        """
        Execute the full causal discovery pipeline: preprocessing, skeleton identification, edge orientation, and causal effect estimation.

        Parameters:
        - df (pd.DataFrame): Raw input data.
        """
        method_name = "run_pipeline"
        try:
            print("Starting the full causal discovery pipeline...")
            self.preprocess_data(df)
            if self.has_errors():
                raise RuntimeError("Preprocessing failed. Aborting pipeline.")

            self.identify_skeleton()
            if self.has_errors():
                raise RuntimeError("Skeleton identification failed. Aborting pipeline.")

            self.orient_edges()
            if self.has_errors():
                raise RuntimeError("Edge orientation failed. Aborting pipeline.")

            self.estimate_causal_effects()
            if self.has_errors():
                raise RuntimeError(
                    "Causal effect estimation failed. Aborting pipeline."
                )

            self._record_stage("completed")
            print("Causal discovery pipeline completed successfully.")

        except Exception as e:
            if not self.errors:
                self._log_error(method_name, e)
            elif self.config.strict:
                raise
            print(
                "Causal discovery pipeline terminated due to errors. Use 'show_errors()' to view them."
            )
