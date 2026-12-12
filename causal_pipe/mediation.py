"""SEM-backed mediation analysis helpers."""

from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path
from uuid import uuid4
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.GeneralGraph import GeneralGraph

from causal_pipe.background_knowledge import BackgroundKnowledge
from causal_pipe.pipe_config import (
    CausalPipeConfig,
    MediationAnalysisConfig,
    MediationSpec,
    MediationTemporalLags,
)
from causal_pipe.sem.sem import fit_sem_lavaan, refit_mediation_draws
from scipy.stats import norm
from causal_pipe.temporal import (
    _parse_time_index,
    sample_indices,
    clone_background_knowledge,
    current_name,
    lagged_name,
    merge_temporal_background_knowledge,
)
from causal_pipe.utilities.utilities import dump_json_to


SemFitFunc = Callable[..., Dict[str, Any]]


@dataclass
class ResolvedMediationSpec:
    name: str
    original: MediationSpec
    treatment: str
    mediators: List[str]
    outcome: str
    covariates: List[str]
    temporal: bool
    temporal_note: Optional[str] = None


def analyze_mediation(
    data: pd.DataFrame,
    pipe_config: CausalPipeConfig,
    mediation_config: MediationAnalysisConfig,
) -> Dict[str, Any]:
    """Run a full CausalPipe workflow and then mediation analysis."""

    from causal_pipe.causal_pipe import CausalPipe

    pipe = CausalPipe(pipe_config)
    return pipe.run_mediation_analysis(data=data, mediation_config=mediation_config)


def run_mediation_analysis_for_pipe(
    pipe: Any,
    data: Optional[pd.DataFrame] = None,
    mediation_config: Optional[MediationAnalysisConfig] = None,
    sem_fit_func: SemFitFunc = fit_sem_lavaan,
) -> Dict[str, Any]:
    """Run configured mediation analyses against a prepared ``CausalPipe``."""

    config = mediation_config or getattr(pipe.config, "mediation_config", None)
    if config is None:
        raise ValueError("mediation_config must be provided")

    if isinstance(config, dict):
        config = MediationAnalysisConfig(**config)

    if data is not None:
        pipe.preprocess_data(data)
    if pipe.preprocessed_data is None or pipe.has_errors():
        raise ValueError(
            "Mediation analysis requires preprocessed data. Run the pipeline first "
            "or pass raw data to run_mediation_analysis(data=...)."
        )

    out_root = os.path.join(pipe.output_path, "mediation")
    resolved_specs = [
        resolve_mediation_spec(spec, columns=list(pipe.preprocessed_data.columns),
                               temporal_metadata=pipe.temporal_metadata,
                               lagged_column_map=pipe.lagged_column_map, index=index)
        for index, spec in enumerate(config.specs, start=1)
    ]
    names = [spec.name.casefold() for spec in resolved_specs]
    if len(names) != len(set(names)):
        raise ValueError("Resolved mediation names must be unique")
    for resolved in resolved_specs:
        _output_dir(out_root, resolved.name)

    if data is not None:
        application = None
        if config.apply_background_knowledge:
            application = _install_mediation_background_knowledge(pipe, config)
        try:
            if pipe.identify_skeleton() is None or pipe.orient_edges() is None:
                raise RuntimeError("Discovery failed: " + str(pipe.errors))
            if application:
                application["imposed"] = sorted(pipe._imposed_edges)
            if config.include_effect_method_evidence:
                pipe.estimate_causal_effects()
                if pipe.has_errors():
                    raise RuntimeError("Effect estimation failed: " + str(pipe.errors))
        finally:
            if application is not None:
                _restore_mediation_background_knowledge(pipe, application)
        pipe._mediation_background_knowledge_application = application

    # A second request on the same graph must not replace the first report.
    if os.path.exists(out_root):
        out_root = os.path.join(pipe.output_path, "mediation_runs", uuid4().hex)
    os.makedirs(out_root, exist_ok=False)
    results: Dict[str, Any] = {
        "analyses": {}, "config": config.model_dump(), "output_path": out_root,
    }
    for resolved in resolved_specs:
        result = run_single_mediation(
            pipe.preprocessed_data,
            resolved,
            config,
            directed_graph=pipe.directed_graph,
            causal_effects=pipe.causal_effects,
            output_root=out_root,
            sem_fit_func=sem_fit_func,
            resampling=getattr(pipe, "temporal_resampling", None),
            required_edges=getattr(pipe, "_required_edges", ()),
            background_knowledge_application=getattr(
                pipe, "_mediation_background_knowledge_application", None
            ),
        )
        results["analyses"][resolved.name] = result

    pipe.mediation_results = results
    dump_json_to(results, os.path.join(out_root, "mediation_results.json"))
    return results


def resolve_mediation_spec(
    spec: MediationSpec,
    *,
    columns: Sequence[str],
    temporal_metadata: Optional[Dict[str, Any]],
    lagged_column_map: Optional[Dict[str, Dict[str, str]]],
    index: int,
) -> ResolvedMediationSpec:
    """Resolve original or temporal variable names to concrete data columns."""

    name = spec.name or _slugify(
        f"{index}_{spec.treatment}_{'_'.join(spec.mediators)}_{spec.outcome}"
    )
    is_temporal = bool(temporal_metadata and temporal_metadata.get("enabled"))
    warnings: List[str] = []

    if spec.variables_are_lagged or not is_temporal:
        treatment = spec.treatment
        mediators = list(spec.mediators)
        outcome = spec.outcome
        covariates = list(spec.covariates)
        temporal_note = None
    else:
        lags = list(temporal_metadata.get("lags") or [])
        mapping = lagged_column_map or {}
        temporal_lags = spec.temporal_lags or _default_temporal_lags(
            lags, len(spec.mediators), warnings
        )
        if len(temporal_lags.mediators) != len(spec.mediators):
            raise ValueError(
                "temporal_lags.mediators must have the same length as mediators"
            )
        treatment = _resolve_temporal_column(
            spec.treatment, temporal_lags.treatment, mapping
        )
        mediators = [
            _resolve_temporal_column(variable, lag, mapping)
            for variable, lag in zip(spec.mediators, temporal_lags.mediators)
        ]
        outcome = _resolve_temporal_column(spec.outcome, temporal_lags.outcome, mapping)
        timings = temporal_lags.covariates
        if timings is None:
            timings = [temporal_lags.treatment] * len(spec.covariates)
        if len(timings) != len(spec.covariates) or any(t < 0 for t in timings):
            raise ValueError("Specify one non-negative lag per covariate")
        covariates = [
            _resolve_temporal_column(covariate, lag, mapping)
            for covariate, lag in zip(spec.covariates, timings)
        ]
        temporal_note = "; ".join(warnings) if warnings else None

    resolved_columns = [treatment, *mediators, outcome, *covariates]
    missing = [column for column in resolved_columns if column not in columns]
    if missing:
        raise ValueError(f"Mediation variables not found in analysis data: {missing}")

    if len(set(resolved_columns)) != len(resolved_columns):
        raise ValueError("Resolved mediation variables must be distinct")
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", c) for c in resolved_columns):
        raise ValueError("Use lavaan-compatible variable names (letters, digits, dots, underscores)")
    if is_temporal:
        pairs = [(treatment, outcome)]
        for i, mediator in enumerate(mediators):
            pairs.extend([(treatment, mediator), (mediator, outcome)])
            if spec.mode == "serial":
                pairs.extend((previous, mediator) for previous in mediators[:i])
        pairs.extend((c, node) for c in covariates for node in [*mediators, outcome])
        for a, b in pairs:
            before, after = _parse_time_index(a), _parse_time_index(b)
            if before is None or after is None:
                raise ValueError("Temporal SEM requires time-indexed nodes")
            if before < after:
                raise ValueError(f"Future-to-past regression is invalid: {a} -> {b}")
            if before == after:
                if after == 0 and not temporal_metadata.get("allow_contemporaneous_edges", True):
                    raise ValueError("Contemporaneous current-wave paths are disabled")
                warnings.append(f"Same-wave regression: {a} -> {b}")
        temporal_note = "; ".join(warnings) or None
    return ResolvedMediationSpec(
        name=name,
        original=spec,
        treatment=treatment,
        mediators=mediators,
        outcome=outcome,
        covariates=covariates,
        temporal=is_temporal,
        temporal_note=temporal_note,
    )


def _output_dir(root, name):
    path = Path(root) / name
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name) or path.resolve().parent != Path(root).resolve():
        raise ValueError("Unsafe mediation output name")
    return str(path)


def _temporal_intervals(data, model_strings, effects, resampling, config):
    """Resample complete histories or windows of already expanded observations.

    Lagged rows are never rebuilt at block joins. Subject-level centering and
    means are invariant to duplicating whole subjects. Scaling is fit per draw.
    """
    rng = np.random.default_rng(config.bootstrap_seed)
    unit = resampling["unit"]
    length = resampling["block_length"]
    n = config.bootstrap_samples
    draws = (sample_indices(len(data), rng, unit=unit, labels=resampling["labels"],
                            block_length=length) for _ in range(n))
    keys = list(model_strings)
    fits = refit_mediation_draws(data, list(model_strings.values()), draws,
                                config.estimator, resampling["standardize"])
    samples = pd.DataFrame([fit for fit in fits if fit is not None])
    if len(samples) < max(2, .9 * n):
        raise ValueError(f"Only {len(samples)}/{n} complete matched fits")

    def update(effect, column):
        values = samples[column]
        lower, upper = values.quantile([config.alpha / 2, 1 - config.alpha / 2])
        se = float(values.std())
        z = effect["estimate"] / se if se > 0 else None
        effect.update(ci_lower=float(lower), ci_upper=float(upper), se=se,
                      z=z, p_value=float(2 * norm.sf(abs(z))) if z is not None else None)

    for i, model in enumerate(keys, 1):
        for row in effects["path_coefficients"][model]:
            key = f"{i}:{row['LV']}~{row['Predictor']}"
            update(row, key)
            if row.get("label") == "c_prime":
                update(effects["direct_effect"], key)
            elif row.get("label") == "c":
                update(effects["direct_only_effect"], key)
    prefix = f"{keys.index('partial_mediation')+1}:"
    update(effects["total_effect"], prefix + "total")
    update(effects["total_indirect_effect"], prefix + "total_indirect")
    for name, effect in effects["indirect_effects"].items():
        update(effect, prefix + name)
    return {"successful": {model: len(samples) for model in keys},
            "block_length": length, "matched_draws": True}


def run_single_mediation(
    data: pd.DataFrame,
    spec: ResolvedMediationSpec,
    config: MediationAnalysisConfig,
    *,
    directed_graph: Optional[GeneralGraph],
    causal_effects: Optional[Dict[str, Any]],
    output_root: str,
    sem_fit_func: SemFitFunc,
    resampling: Optional[Dict[str, Any]] = None,
    required_edges: Iterable[Tuple[str, str]] = (),
    background_knowledge_application: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fit and summarize one mediation specification."""

    out_dir = _output_dir(output_root, spec.name)
    os.makedirs(out_dir, exist_ok=True)

    model_strings = build_mediation_model_strings(spec)
    sem_outputs: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    if spec.temporal_note:
        warnings.append(spec.temporal_note)

    n_boot = config.bootstrap_samples
    unit = (resampling or {}).get("unit", "row")
    grouped = spec.temporal and unit in {"cluster", "block"} and n_boot > 0
    inference = {"unit": unit if n_boot else None, "level": 1 - config.alpha,
                 "method": "percentile" if n_boot else "analytic",
                 "requested": n_boot, "successful": {}, "seed": config.bootstrap_seed}
    if n_boot and sem_fit_func is fit_sem_lavaan:
        from rpy2 import robjects as ro
        ro.r["set.seed"](config.bootstrap_seed)
    if len(data) < 50:
        warnings.append("Small analysis sample (fewer than 50 rows).")
    if n_boot and n_boot * config.alpha / 2 < 10:
        warnings.append("Few bootstrap draws in each interval tail. Increase bootstrap_samples for inference.")
    if spec.temporal and not grouped:
        warnings.append("Intervals do not account for dependence across waves.")
    for model_name, model_string in model_strings.items():
        try:
            fit = sem_fit_func(
                data, model_string, estimator=config.estimator,
                se="bootstrap" if n_boot and not grouped else None,
                bootstrap=n_boot if n_boot and not grouped else None,
                level=1 - config.alpha, exogenous_residual_covariances=True,
            )
            if not fit or not fit.get("converged", True) or not fit.get("admissible", True):
                raise ValueError("no converged admissible fit")
            sem_outputs[model_name] = fit
            if n_boot and not grouped:
                inference["successful"][model_name] = fit.get("bootstrap_successful")
        except Exception as exc:
            sem_outputs[model_name] = {}
            warnings.append(f"{model_name} SEM fit failed: {exc}")

    effects = summarize_mediation_effects(sem_outputs, spec)
    if grouped:
        # Analytic row-based uncertainty is not a fallback for failed resampling.
        endpoints = [effects[k] for k in ("total_effect", "total_indirect_effect",
                                          "direct_effect", "direct_only_effect")]
        endpoints.extend(effects["indirect_effects"].values())
        for rows in effects["path_coefficients"].values():
            endpoints.extend(rows)
        for effect in endpoints:
            if effect:
                effect.update(ci_lower=None, ci_upper=None, se=None, z=None, p_value=None)
    if grouped and all(sem_outputs.values()):
        try:
            inference.update(_temporal_intervals(
                data, model_strings, effects, resampling, config
            ))
        except Exception as exc:
            warnings.append(f"Temporal bootstrap failed: {exc}")
            inference["failed"] = True
    elif grouped:
        inference["failed"] = True
    if inference.get("failed"):
        inference["method"] = "unavailable"
    if any(n is not None and n < n_boot for n in inference["successful"].values()):
        warnings.append("Some bootstrap fits failed or were inadmissible.")
    if effects["proportion_mediated"] is None:
        warnings.append("Proportion omitted: missing, near-zero or inconsistent total and indirect effects.")
    model_comparison = compare_mediation_models(
        sem_outputs,
        compare_models=config.compare_models,
    )
    graph_evidence = summarize_graph_evidence(
        spec,
        directed_graph=directed_graph,
        causal_effects=causal_effects if config.include_effect_method_evidence else None,
        columns=list(data.columns),
        apply_background_knowledge=config.apply_background_knowledge,
        required_edges=required_edges,
        background_knowledge_application=background_knowledge_application,
    )

    if graph_evidence["background_knowledge_application"].get("conflicts"):
        warnings.append("Conflicting background knowledge prevented requested constraints.")
    if config.apply_background_knowledge and not graph_evidence["background_knowledge_applied"]:
        warnings.append("No new mediation constraints applied to the existing graph.")
    if directed_graph is not None and not graph_evidence["all_path_edges_oriented"]:
        warnings.append("Discovery did not orient all requested path edges forward.")
    if spec.original.require_discovered_path and not graph_evidence["all_path_edges_oriented"]:
        warnings.append("Required discovered mediation path is not fully present.")

    classification = classify_mediation(
        effects,
        model_comparison,
        graph_evidence,
        alpha=config.alpha,
        require_discovered_path=spec.original.require_discovered_path,
        tolerance=config.comparison_tolerance,
        invalid_fit=not all(sem_outputs.values()) or inference.get("failed", False)
        or any(n is not None and n < 0.9 * n_boot for n in inference["successful"].values()),
        reliable_intervals=bool(len(data) >= 50 and n_boot and n_boot * config.alpha / 2 >= 10
                                and (not spec.temporal or grouped)
                                and all(n == n_boot for n in inference["successful"].values())),
    )
    if classification["reason"]:
        warnings.append(classification["reason"])

    result = {
        "spec": {
            "original": spec.original.model_dump(),
            "resolved": {
                "treatment": spec.treatment,
                "mediators": spec.mediators,
                "outcome": spec.outcome,
                "covariates": spec.covariates,
                "temporal": spec.temporal,
            },
        },
        "classification": classification,
        "inference": inference,
        "effects": effects,
        "model_comparison": model_comparison,
        "graph_evidence": graph_evidence,
        "models": model_strings,
        "warnings": warnings,
    }

    _write_mediation_outputs(result, out_dir)
    return result


def build_mediation_model_strings(spec: ResolvedMediationSpec) -> Dict[str, str]:
    """Build lavaan model strings for direct, full, and partial mediation."""

    return {
        "direct_only": _build_model(spec, include_direct=True, include_mediated=False),
        "full_mediation": _build_model(spec, include_direct=False, include_mediated=True),
        "partial_mediation": _build_model(spec, include_direct=True, include_mediated=True),
    }


def build_mediation_background_constraints(
    spec: ResolvedMediationSpec,
) -> Dict[str, List[Tuple[str, str]]]:
    """Return required forward and forbidden reverse mediation path constraints."""

    required = _mediation_path_edges(spec)
    forbidden = [(target, source) for source, target in required]
    return {"required": required, "forbidden": forbidden}


def summarize_mediation_effects(
    sem_outputs: Dict[str, Dict[str, Any]],
    spec: ResolvedMediationSpec,
) -> Dict[str, Any]:
    """Extract path and defined-parameter effects from fitted SEM outputs."""

    partial = sem_outputs.get("partial_mediation") or {}
    direct = sem_outputs.get("direct_only") or {}

    defined = _defined_by_name(partial)
    total_indirect = _row_to_effect(defined.get("total_indirect") or defined.get("indirect"))
    total = _row_to_effect(defined.get("total"))
    direct_effect = _structural_effect(
        partial, lhs=spec.outcome, rhs=spec.treatment, fallback_name="c_prime"
    )
    direct_only = _structural_effect(
        direct, lhs=spec.outcome, rhs=spec.treatment, fallback_name="c"
    )

    indirect_effects: Dict[str, Any] = {}
    for name, row in defined.items():
        if name.startswith("indirect"):
            indirect_effects[name] = _row_to_effect(row)

    total_value = _effect_value(total)
    indirect_value = _effect_value(total_indirect)
    proportion_mediated = None
    if (total_value is not None and indirect_value is not None
            and not np.isclose(total_value, 0) and 0 <= indirect_value / total_value <= 1):
        proportion_mediated = indirect_value / total_value

    paths = {}
    for name, output in sem_outputs.items():
        rows = output.get("standardized_parameter_estimates") or []
        paths[name] = [
            {"LV": row["lhs"], "Predictor": row["rhs"], "label": row.get("label"),
             **_row_to_effect(row)} for row in rows if row.get("op") == "~"
        ] or output.get("structural_model") or []
    return {
        "total_effect": total,
        "direct_effect": direct_effect,
        "direct_only_effect": direct_only,
        "indirect_effects": indirect_effects,
        "total_indirect_effect": total_indirect,
        "proportion_mediated": proportion_mediated,
        "path_coefficients": paths,
    }


def _metric(measures, name):
    scaled = _as_float(measures.get(name + ".scaled"))
    return scaled if scaled is not None else _as_float(measures.get(name))


def compare_mediation_models(
    sem_outputs: Dict[str, Dict[str, Any]],
    *,
    compare_models: bool = True,
) -> Dict[str, Any]:
    """Compare direct, full, and partial SEM models using available fit metrics."""

    rows = []
    for model_name, output in sem_outputs.items():
        measures = output.get("fit_measures") or {}
        rows.append(
            {
                "model": model_name,
                "converged": bool(output and output.get("converged", True)),
                "n_samples": output.get("n_samples"),
                "aic": _as_float(measures.get("aic")),
                "bic": _as_float(measures.get("bic")),
                "cfi": _metric(measures, "cfi"),
                "rmsea": _metric(measures, "rmsea"),
                "srmr": _as_float(measures.get("srmr")),
                "npar": _as_float(measures.get("npar") or output.get("npar")),
                "r2": output.get("r2") or [],
            }
        )

    score_key = "bic" if all(row["bic"] is not None for row in rows) else "aic"
    counts = {row["n_samples"] for row in rows}
    eligible = bool(rows) and len(counts) == 1 and all(
        row["converged"] and row[score_key] is not None for row in rows
    )
    lookup = {row["model"]: row for row in rows}
    if not compare_models:
        return {
            "models": rows,
            "selected_best_model": None,
            "score_key": score_key,
            "partial_vs_full": {"metric": score_key, "delta": None},
            "partial_vs_direct": {"metric": score_key, "delta": None},
            "comparison_disabled": True,
            "eligible": False,
        }

    selected = min(rows, key=lambda row: row[score_key])["model"] if eligible else None

    return {
        "models": rows,
        "selected_best_model": selected,
        "eligible": eligible,
        "score_key": score_key,
        "partial_vs_full": _delta(lookup if eligible else {}, "partial_mediation", "full_mediation", score_key),
        "partial_vs_direct": _delta(lookup if eligible else {}, "partial_mediation", "direct_only", score_key),
    }


def classify_mediation(
    effects: Dict[str, Any],
    model_comparison: Dict[str, Any],
    graph_evidence: Dict[str, Any],
    *,
    alpha: float,
    require_discovered_path: bool,
    tolerance: float = 2.0,
    invalid_fit: bool = False,
    reliable_intervals: bool = False,
) -> Dict[str, Any]:
    """Classify the mediation pattern from effects, model fit, and graph support."""

    indirect = effects.get("total_indirect_effect")
    direct = effects.get("direct_effect")
    direct_only = effects.get("direct_only_effect")

    indirect_present = _effect_significant(indirect, alpha)
    direct_present = _effect_significant(direct, alpha)
    direct_only_present = _effect_significant(direct_only, alpha)
    best = model_comparison.get("selected_best_model")
    reason = ""
    label = "no_clear_mediation"
    independent = (graph_evidence.get("all_path_edges_oriented")
                   and not graph_evidence.get("background_knowledge_applied")
                   and not graph_evidence.get("path_has_required_edges"))
    estimates = (direct, indirect, direct_only)
    if invalid_fit or not all(
        effect and all(_as_float(effect.get(k)) is not None
                       for k in ("estimate", "ci_lower", "ci_upper"))
        and effect["ci_lower"] <= effect["ci_upper"]
        for effect in estimates
    ):
        reason = "A candidate model, coefficient or confidence interval is unavailable."
    elif require_discovered_path and not independent:
        reason = "An independently discovered forward path is required."
    elif graph_evidence.get("background_knowledge_application", {}).get("conflicts"):
        reason = "Conflicting mediation constraints."
    elif indirect_present:
        label = "partial_mediation" if direct_present else "full_mediation"
    elif direct_only_present:
        label = "direct_only"
    else:
        reason = "Neither an indirect nor a direct-only effect is supported."

    if label != "no_clear_mediation" and not model_comparison.get("comparison_disabled"):
        metric = model_comparison["score_key"]
        scores = {row["model"]: row[metric] for row in model_comparison["models"]}
        if best is None or scores[label] is None:
            reason = "Comparable model scores unavailable."
            label = "no_clear_mediation"
        elif scores[label] - scores[best] > tolerance:
            reason = f"Interval evidence for {label} disagrees with {metric.upper()} selection."
            label = "no_clear_mediation"

    confidence = "weak" if label == "no_clear_mediation" else "mixed"
    if independent and reliable_intervals and best == label:
        confidence = "strong"
    return {
        "label": label,
        "reason": reason,
        "confidence": confidence,
        "indirect_effect_significant": bool(indirect_present),
        "direct_effect_significant": bool(direct_present),
        "direct_only_effect_significant": bool(direct_only_present),
        "alpha": alpha,
    }


def summarize_graph_evidence(
    spec: ResolvedMediationSpec,
    *,
    directed_graph: Optional[GeneralGraph],
    causal_effects: Optional[Dict[str, Any]],
    columns: Sequence[str],
    apply_background_knowledge: bool,
    required_edges: Iterable[Tuple[str, str]] = (),
    background_knowledge_application: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize discovered-graph and effect-matrix support for the path."""

    requested_edges = _mediation_path_edges(spec)
    constraints = build_mediation_background_constraints(spec)
    required_edges = set(required_edges)
    edge_rows = []
    for source, target in requested_edges:
        edge_rows.append(
            {
                "source": source,
                "target": target,
                "required_by_knowledge": (source, target) in required_edges,
                **_graph_edge_status(directed_graph, source, target),
                "effect_method_evidence": _effect_method_values(
                    causal_effects, columns, source, target
                ),
            }
        )

    return {
        "requested_path_edges": edge_rows,
        "path_has_required_edges": any(row["required_by_knowledge"] for row in edge_rows),
        "all_path_edges_present": all(row["present"] for row in edge_rows),
        "all_path_edges_oriented": all(row["oriented_forward"] for row in edge_rows),
        "background_knowledge_requested": apply_background_knowledge,
        "background_knowledge_applied": bool(
            background_knowledge_application
            and background_knowledge_application.get("applied_to_discovery")
        ),
        "background_knowledge_constraints": constraints if apply_background_knowledge else {},
        "background_knowledge_application": _public_background_application(
            background_knowledge_application
        ),
    }


def _install_mediation_background_knowledge(
    pipe: Any,
    config: MediationAnalysisConfig,
) -> Dict[str, Any]:
    """Temporarily merge mediation constraints into discovery background knowledge."""

    resolved_specs = [
        resolve_mediation_spec(
            spec,
            columns=list(pipe.preprocessed_data.columns),
            temporal_metadata=pipe.temporal_metadata,
            lagged_column_map=pipe.lagged_column_map,
            index=index,
        )
        for index, spec in enumerate(config.specs, start=1)
    ]
    constraints = _combine_constraints(
        build_mediation_background_constraints(resolved)
        for resolved in resolved_specs
    )

    application: Dict[str, Any] = {
        "applied_to_discovery": False,
        "constraints": constraints,
        "conflicts": [],
    }
    # A strict discovery check must never manufacture its own evidence.
    if any(spec.require_discovered_path for spec in config.specs):
        return application
    nodes = [GraphNode(c) for c in pipe.preprocessed_data.columns]
    temporal = getattr(pipe, "temporal_background_knowledge_constraints", {})
    constraints = _combine_constraints([temporal, constraints])

    if hasattr(pipe.skeleton_method, "knowledge"):
        original = pipe.skeleton_method.knowledge
        knowledge, conflicts = merge_temporal_background_knowledge(
            clone_background_knowledge(original),
            constraints,
            background_knowledge_cls=BackgroundKnowledge, nodes=nodes,
        )
        pipe.skeleton_method.knowledge = knowledge
        application["skeleton_original"] = original
        application["conflicts"].extend(
            [{"stage": "skeleton", **conflict} for conflict in conflicts]
        )
        application["applied_to_discovery"] = True

    if hasattr(pipe.orientation_method, "background_knowledge"):
        original = pipe.orientation_method.background_knowledge
        knowledge, conflicts = merge_temporal_background_knowledge(
            clone_background_knowledge(original),
            constraints,
            background_knowledge_cls=BackgroundKnowledge, nodes=nodes,
        )
        pipe.orientation_method.background_knowledge = knowledge
        application["orientation_original"] = original
        application["conflicts"].extend(
            [{"stage": "orientation", **conflict} for conflict in conflicts]
        )
        application["applied_to_discovery"] = True

    if application["conflicts"]:
        application["constraints_rejected"] = True
        _restore_mediation_background_knowledge(pipe, application)
        application["applied_to_discovery"] = False
    return application


def _restore_mediation_background_knowledge(
    pipe: Any,
    application: Dict[str, Any],
) -> None:
    """Restore user-provided background-knowledge objects after discovery."""

    if "skeleton_original" in application and hasattr(pipe.skeleton_method, "knowledge"):
        pipe.skeleton_method.knowledge = application["skeleton_original"]
    if "orientation_original" in application and hasattr(
        pipe.orientation_method, "background_knowledge"
    ):
        pipe.orientation_method.background_knowledge = application["orientation_original"]


def _combine_constraints(
    constraints: Iterable[Dict[str, List[Tuple[str, str]]]],
) -> Dict[str, List[Tuple[str, str]]]:
    combined = {"required": [], "forbidden": []}
    for item in constraints:
        for key in combined:
            for edge in item.get(key, []):
                if edge not in combined[key]:
                    combined[key].append(edge)
    return combined


def _public_background_application(
    application: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return JSON-safe background-knowledge application metadata."""

    if not application:
        return {}
    return {
        "applied_to_discovery": bool(application.get("applied_to_discovery")),
        "constraints": application.get("constraints", {}),
        "conflicts": application.get("conflicts", []),
        "imposed": application.get("imposed", []),
    }


def _build_model(
    spec: ResolvedMediationSpec,
    *,
    include_direct: bool,
    include_mediated: bool,
) -> str:
    lines: List[str] = ["# mediator regressions"]
    covariates = list(spec.covariates)

    if spec.original.mode == "parallel":
        for idx, mediator in enumerate(spec.mediators, start=1):
            rhs = [f"a{idx}*{spec.treatment}", *covariates]
            lines.append(f"{mediator} ~ {' + '.join(rhs)}")
        # Co-occurring mediators can share causes without a directed chain.
        # Use the same residual structure in every candidate.
        for left, right in combinations(spec.mediators, 2):
            lines.append(f"{left} ~~ {right}")
    else:
        for idx, mediator in enumerate(spec.mediators, start=1):
            previous = spec.mediators[: idx - 1]
            rhs = [f"a{idx}*{spec.treatment}"]
            rhs.extend(
                [
                    f"d{prev_idx}_{idx}*{previous_mediator}"
                    for prev_idx, previous_mediator in enumerate(previous, start=1)
                ]
            )
            rhs.extend(covariates)
            lines.append(f"{mediator} ~ {' + '.join(rhs)}")

    lines.append("")
    lines.append("# outcome regression")
    outcome_rhs: List[str] = []
    if include_direct:
        direct_label = "c" if not include_mediated else "c_prime"
        outcome_rhs.append(f"{direct_label}*{spec.treatment}")
    if include_mediated:
        for idx, mediator in enumerate(spec.mediators, start=1):
            outcome_rhs.append(f"b{idx}*{mediator}")
    outcome_rhs.extend(covariates)
    if not outcome_rhs:
        outcome_rhs.append(f"c*{spec.treatment}")
    lines.append(f"{spec.outcome} ~ {' + '.join(outcome_rhs)}")

    if include_mediated:
        lines.append("")
        lines.append("# indirect effects")
        indirect_names = []
        count = len(spec.mediators)
        serial = spec.original.mode == "serial" and count > 1
        if serial and count > 10:
            raise ValueError("Path-specific serial mediation supports at most 10 mediators")
        # Every ordered subsequence corresponds to one path in the fitted DAG.
        for length in range(1, (count if serial else 1) + 1):
            for path in combinations(range(1, count + 1), length):
                name = "indirect_" + "_".join(f"m{i}" for i in path)
                if count == 1:
                    name = "indirect"
                elif length == count:
                    name = "indirect_serial"
                terms = [f"a{path[0]}"]
                terms.extend(f"d{i}_{j}" for i, j in zip(path, path[1:]))
                terms.append(f"b{path[-1]}")
                lines.append(f"{name} := {'*'.join(terms)}")
                indirect_names.append(name)
        total_indirect_expr = " + ".join(indirect_names)
        lines.append(f"total_indirect := {total_indirect_expr}")
        if include_direct:
            lines.append("total := c_prime + total_indirect")
        else:
            lines.append("total := total_indirect")

    return "\n".join(lines)


def _default_temporal_lags(
    lags: Sequence[int],
    mediator_count: int,
    warnings: List[str],
) -> MediationTemporalLags:
    available = sorted(set(lags))
    if len(available) >= 2:
        return MediationTemporalLags(
            treatment=available[1],
            mediators=[available[0]] * mediator_count,
            outcome=0,
        )
    warnings.append(
        f"Only lag {available[0]} is available; temporal mediation uses treatment at lag {available[0]} "
        "with mediator and outcome at the current wave."
    )
    return MediationTemporalLags(
        treatment=available[0],
        mediators=[0] * mediator_count,
        outcome=0,
    )


def _resolve_temporal_column(
    variable: str,
    lag: int,
    mapping: Dict[str, Dict[str, str]],
) -> str:
    if variable not in mapping:
        return current_name(variable) if lag == 0 else lagged_name(variable, lag)
    key = "current" if lag == 0 else f"lag{lag}"
    if key not in mapping[variable]:
        raise ValueError(f"Temporal lag '{key}' not available for variable '{variable}'")
    return mapping[variable][key]


def _mediation_path_edges(spec: ResolvedMediationSpec) -> List[Tuple[str, str]]:
    if spec.original.mode == "parallel":
        return [
            *[(spec.treatment, mediator) for mediator in spec.mediators],
            *[(mediator, spec.outcome) for mediator in spec.mediators],
        ]
    edges = [(spec.treatment, spec.mediators[0])]
    edges.extend(zip(spec.mediators[:-1], spec.mediators[1:]))
    edges.append((spec.mediators[-1], spec.outcome))
    return edges


def _defined_by_name(output: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rows = output.get("defined_parameters") or []
    result = {}
    for row in rows:
        name = row.get("lhs") or row.get("label") or row.get("Parameter")
        if name:
            result[str(name)] = row
    return result


def _row_to_effect(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not row:
        return None
    estimate = _first_present(row, ["est", "Estimate", "Coefficient", "est.std"])
    return {
        "estimate": _as_float(estimate),
        "standardized_estimate": _as_float(
            _first_present(row, ["est.std", "Coefficient", "std.all"])
        ),
        "se": _as_float(_first_present(row, ["se", "SE"])),
        "z": _as_float(_first_present(row, ["z", "Z"])),
        "p_value": _as_float(_first_present(row, ["pvalue", "p-value", "p_value"])),
        "ci_lower": _as_float(_first_present(row, ["ci.lower", "ci_lower"])),
        "ci_upper": _as_float(_first_present(row, ["ci.upper", "ci_upper"])),
    }


def _structural_effect(
    output: Dict[str, Any],
    *,
    lhs: str,
    rhs: str,
    fallback_name: str,
) -> Optional[Dict[str, Any]]:
    # parameterEstimates(standardized=TRUE) contains raw est and std.all.
    for key in ("standardized_parameter_estimates", "unstandardized_parameter_estimates"):
        for row in output.get(key) or []:
            if row.get("lhs") == lhs and row.get("rhs") == rhs and row.get("op") == "~":
                effect = _row_to_effect(row)
                effect["name"] = fallback_name
                return effect
    if "unstandardized_parameter_estimates" in output or "standardized_parameter_estimates" in output:
        return None
    # External adapters may supply only a structural table.
    for row in output.get("structural_model") or []:
        if row.get("LV") == lhs and row.get("Predictor") == rhs:
            effect = _row_to_effect(row)
            effect["name"] = fallback_name
            return effect
    return None


def _effect_significant(effect: Optional[Dict[str, Any]], alpha: float) -> bool:
    if not effect:
        return False
    lower = effect.get("ci_lower")
    upper = effect.get("ci_upper")
    if lower is not None and upper is not None:
        return (lower > 0 and upper > 0) or (lower < 0 and upper < 0)
    p_value = effect.get("p_value")
    return bool(p_value is not None and p_value < alpha)


def _effect_value(effect: Optional[Dict[str, Any]]) -> Optional[float]:
    if not effect:
        return None
    value = effect.get("estimate")
    return _as_float(value)


def _graph_edge_status(
    graph: Optional[GeneralGraph],
    source: str,
    target: str,
) -> Dict[str, Any]:
    if graph is None:
        return {"present": False, "oriented_forward": False, "status": "graph_unavailable"}
    nodes = {node.get_name(): node for node in graph.get_nodes()}
    if source not in nodes or target not in nodes:
        return {"present": False, "oriented_forward": False, "status": "node_missing"}
    source_node = nodes[source]
    target_node = nodes[target]
    present = graph.is_adjacent_to(source_node, target_node)
    return {
        "present": bool(present),
        "oriented_forward": bool(
            present and graph.is_directed_from_to(source_node, target_node)
        ),
        "status": ("missing" if not present else
                   "forward" if graph.is_directed_from_to(source_node, target_node) else
                   "reverse" if graph.is_directed_from_to(target_node, source_node) else "ambiguous"),
    }


def _effect_method_values(
    causal_effects: Optional[Dict[str, Any]],
    columns: Sequence[str],
    source: str,
    target: str,
) -> Dict[str, Optional[float]]:
    if not causal_effects or source not in columns or target not in columns:
        return {}
    i = columns.index(source)
    j = columns.index(target)
    values = {}
    for method_name, matrix in causal_effects.items():
        try:
            label = getattr(method_name, "value", str(method_name))
            values[label] = float(np.asarray(matrix)[i, j])
        except Exception:
            continue
    return values


def _write_mediation_outputs(result: Dict[str, Any], out_dir: str) -> None:
    dump_json_to(result, os.path.join(out_dir, "mediation_results.json"))

    model_rows = result.get("model_comparison", {}).get("models", [])
    if model_rows:
        pd.DataFrame(model_rows).to_csv(
            os.path.join(out_dir, "model_comparison.csv"), index=False
        )

    coefficient_rows = []
    for model_name, rows in result.get("effects", {}).get("path_coefficients", {}).items():
        for row in rows:
            coefficient_rows.append({"model": model_name, **row})
    if coefficient_rows:
        pd.DataFrame(coefficient_rows).to_csv(
            os.path.join(out_dir, "path_coefficients.csv"), index=False
        )

    with open(os.path.join(out_dir, "mediation_summary.txt"), "w") as f:
        classification = result.get("classification", {})
        f.write(f"Classification: {classification.get('label')}\n")
        f.write(f"Confidence: {classification.get('confidence')}\n")
        f.write(f"Inference: {result['inference']}\n")
        for message in result["warnings"]:
            f.write(f"Warning: {message}\n")
        f.write("\nResolved path:\n")
        spec = result.get("spec", {}).get("resolved", {})
        f.write(
            f"{spec.get('treatment')} -> {spec.get('mediators')} -> {spec.get('outcome')}\n"
        )


def _delta(
    lookup: Dict[str, Dict[str, Any]],
    model_a: str,
    model_b: str,
    key: str,
) -> Dict[str, Any]:
    a = lookup.get(model_a, {}).get(key)
    b = lookup.get(model_b, {}).get(key)
    if a is None or b is None:
        return {"metric": key, "delta": None}
    return {"metric": key, "delta": a - b, "preferred": model_a if a < b else model_b}


def _first_present(row: Dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_").lower()
