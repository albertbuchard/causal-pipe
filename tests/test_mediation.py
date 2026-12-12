import os
from types import SimpleNamespace

import pandas as pd
import pytest
import numpy as np

from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode

from causal_pipe.mediation import (
    ResolvedMediationSpec,
    run_mediation_analysis_for_pipe,
    _install_mediation_background_knowledge,
    _restore_mediation_background_knowledge,
    build_mediation_background_constraints,
    build_mediation_model_strings,
    compare_mediation_models,
    resolve_mediation_spec,
    run_single_mediation,
)
from causal_pipe.pipe_config import (
    MediationAnalysisConfig,
    MediationSpec,
    MediationTemporalLags,
)


def _resolved(mode="parallel", mediators=None):
    mediators = mediators or ["m"]
    return ResolvedMediationSpec(
        name="x_m_y",
        original=MediationSpec(
            treatment="x",
            mediators=mediators,
            outcome="y",
            mode=mode,
        ),
        treatment="x",
        mediators=mediators,
        outcome="y",
        covariates=[],
        temporal=False,
    )


def _mock_sem(label):
    def fit(_data, model_string, **_kwargs):
        if "c_prime*x" in model_string:
            model = "partial"
        elif "b1*m" in model_string and "c*x" not in model_string:
            model = "full"
        else:
            model = "direct"

        indirect = {
            "full": 0.42,
            "partial": 0.38,
            "direct": 0.0,
        }[model]
        direct = {
            "full": None,
            "partial": 0.31 if label == "partial" else 0.02,
            "direct": 0.55,
        }[model]
        indirect_ci = {
            "full": (0.20, 0.64),
            "partial": (0.18, 0.58) if label != "direct" else (-0.05, 0.08),
            "direct": (-0.02, 0.02),
        }[model]
        direct_ci = (0.12, 0.48) if label == "partial" else (-0.07, 0.10)

        structural = [
            {"LV": "m", "Predictor": "x", "Coefficient": 0.7, "p-value": 0.001},
        ]
        if model == "partial":
            structural.append(
                {
                    "LV": "y",
                    "Predictor": "x",
                    "Coefficient": direct,
                    "ci.lower": direct_ci[0],
                    "ci.upper": direct_ci[1],
                    "p-value": 0.01 if label == "partial" else 0.6,
                }
            )
        if model == "direct":
            structural.append(
                {
                    "LV": "y",
                    "Predictor": "x",
                    "Coefficient": direct,
                    "ci.lower": 0.30,
                    "ci.upper": 0.80,
                    "p-value": 0.001,
                }
            )

        defined = []
        if model != "direct":
            defined = [
                {
                    "lhs": "indirect",
                    "est": indirect,
                    "ci.lower": indirect_ci[0],
                    "ci.upper": indirect_ci[1],
                    "pvalue": 0.001 if label != "direct" else 0.4,
                },
                {
                    "lhs": "total_indirect",
                    "est": indirect,
                    "ci.lower": indirect_ci[0],
                    "ci.upper": indirect_ci[1],
                    "pvalue": 0.001 if label != "direct" else 0.4,
                },
                {"lhs": "total", "est": indirect + (direct or 0.0)},
            ]

        bic = {"direct": 130.0, "full": 100.0, "partial": 104.0}[model]
        if label == "partial":
            bic = {"direct": 140.0, "full": 112.0, "partial": 100.0}[model]
        if label == "direct":
            bic = {"direct": 90.0, "full": 120.0, "partial": 118.0}[model]

        return {
            "fit_measures": {
                "aic": bic - 5,
                "bic": bic,
                "cfi.scaled": 0.98,
                "rmsea.scaled": 0.03,
                "srmr": 0.02,
                "npar": 5,
            },
            "structural_model": structural,
            "defined_parameters": defined,
            "r2": [{"Item": "y", "R2": 0.4}],
        }

    return fit


def _graph():
    nodes = {name: GraphNode(name) for name in ["x", "m", "y"]}
    graph = GeneralGraph(list(nodes.values()))
    graph.add_edge(Edge(nodes["x"], nodes["m"], Endpoint.TAIL, Endpoint.ARROW))
    graph.add_edge(Edge(nodes["m"], nodes["y"], Endpoint.TAIL, Endpoint.ARROW))
    return graph


def test_static_full_mediation_classification_and_outputs(tmp_path):
    data = pd.DataFrame({"x": [1, 2, 3], "m": [2, 3, 4], "y": [3, 4, 5]})
    result = run_single_mediation(
        data,
        _resolved(),
        MediationAnalysisConfig(specs=[_resolved().original], bootstrap_samples=10),
        directed_graph=_graph(),
        causal_effects=None,
        output_root=str(tmp_path),
        sem_fit_func=_mock_sem("full"),
    )

    assert result["classification"]["label"] == "full_mediation"
    assert result["effects"]["total_indirect_effect"]["estimate"] == 0.38
    assert result["graph_evidence"]["all_path_edges_present"] is True
    assert os.path.exists(tmp_path / "x_m_y" / "mediation_results.json")
    assert os.path.exists(tmp_path / "x_m_y" / "model_comparison.csv")


def test_static_partial_and_direct_only_classifications(tmp_path):
    data = pd.DataFrame({"x": [1, 2, 3], "m": [2, 3, 4], "y": [3, 4, 5]})

    partial = run_single_mediation(
        data,
        _resolved(),
        MediationAnalysisConfig(specs=[_resolved().original], bootstrap_samples=10),
        directed_graph=_graph(),
        causal_effects=None,
        output_root=str(tmp_path / "partial"),
        sem_fit_func=_mock_sem("partial"),
    )
    direct = run_single_mediation(
        data,
        _resolved(),
        MediationAnalysisConfig(specs=[_resolved().original], bootstrap_samples=10),
        directed_graph=_graph(),
        causal_effects=None,
        output_root=str(tmp_path / "direct"),
        sem_fit_func=_mock_sem("direct"),
    )

    assert partial["classification"]["label"] == "partial_mediation"
    assert direct["classification"]["label"] == "direct_only"


def test_parallel_and_serial_model_strings():
    parallel = build_mediation_model_strings(_resolved(mediators=["m1", "m2"]))
    serial = build_mediation_model_strings(_resolved(mode="serial", mediators=["m1", "m2"]))

    assert "m1 ~ a1*x" in parallel["partial_mediation"]
    assert "m2 ~ a2*x" in parallel["partial_mediation"]
    assert "y ~ c_prime*x + b1*m1 + b2*m2" in parallel["partial_mediation"]
    assert "m2 ~ a2*x + d1_2*m1" in serial["partial_mediation"]
    assert "indirect_serial := a1*d1_2*b2" in serial["partial_mediation"]


def test_temporal_mapping_lag2_and_lag1_warning():
    columns = ["x__lag2", "x__lag1", "m__lag1", "m__t", "y__t"]
    mapping = {
        "x": {"lag2": "x__lag2", "lag1": "x__lag1", "current": "x__t"},
        "m": {"lag1": "m__lag1", "current": "m__t"},
        "y": {"current": "y__t"},
    }
    spec = MediationSpec(treatment="x", mediators=["m"], outcome="y")
    lag2 = resolve_mediation_spec(
        spec,
        columns=columns,
        temporal_metadata={"enabled": True, "lags": [1, 2]},
        lagged_column_map=mapping,
        index=1,
    )
    lag1 = resolve_mediation_spec(
        spec,
        columns=columns,
        temporal_metadata={"enabled": True, "lags": [1]},
        lagged_column_map=mapping,
        index=1,
    )

    assert lag2.treatment == "x__lag2"
    assert lag2.mediators == ["m__lag1"]
    assert lag2.outcome == "y__t"
    assert lag1.treatment == "x__lag1"
    assert lag1.mediators == ["m__t"]
    assert "Only lag 1 is available" in lag1.temporal_note


def test_temporal_lag_override_and_background_constraints():
    spec = MediationSpec(
        treatment="x",
        mediators=["m"],
        outcome="y",
        temporal_lags=MediationTemporalLags(treatment=1, mediators=[1], outcome=0),
    )
    resolved = resolve_mediation_spec(
        spec,
        columns=["x__lag1", "m__lag1", "y__t"],
        temporal_metadata={"enabled": True, "lags": [1]},
        lagged_column_map={
            "x": {"lag1": "x__lag1"},
            "m": {"lag1": "m__lag1"},
            "y": {"current": "y__t"},
        },
        index=1,
    )
    constraints = build_mediation_background_constraints(resolved)

    assert resolved.mediators == ["m__lag1"]
    assert ("x__lag1", "m__lag1") in constraints["required"]
    assert ("m__lag1", "x__lag1") in constraints["forbidden"]


def test_mediation_background_knowledge_is_temporarily_installed():
    pipe = SimpleNamespace(
        preprocessed_data=pd.DataFrame({"x": [1, 2], "m": [2, 3], "y": [3, 4]}),
        temporal_metadata={},
        lagged_column_map={},
        skeleton_method=SimpleNamespace(knowledge=None),
        orientation_method=SimpleNamespace(background_knowledge=None),
    )
    config = MediationAnalysisConfig(
        specs=[MediationSpec(treatment="x", mediators=["m"], outcome="y")]
    )

    application = _install_mediation_background_knowledge(pipe, config)

    assert application["applied_to_discovery"] is True
    assert ("x", "m") in application["constraints"]["required"]
    assert ("m", "x") in application["constraints"]["forbidden"]
    assert pipe.skeleton_method.knowledge is not None
    assert pipe.orientation_method.background_knowledge is not None

    _restore_mediation_background_knowledge(pipe, application)

    assert pipe.skeleton_method.knowledge is None
    assert pipe.orientation_method.background_knowledge is None


def test_compare_models_flag_keeps_fit_rows_without_selecting_best():
    sem_outputs = {
        "direct_only": {"fit_measures": {"bic": 20.0}},
        "full_mediation": {"fit_measures": {"bic": 10.0}},
        "partial_mediation": {"fit_measures": {"bic": 12.0}},
    }

    comparison = compare_mediation_models(sem_outputs, compare_models=False)

    assert comparison["comparison_disabled"] is True
    assert comparison["selected_best_model"] is None
    assert len(comparison["models"]) == 3


@pytest.mark.parametrize("count", range(1, 5))
def test_serial_path_enumeration(count):
    spec = _resolved("serial", [f"m{i}" for i in range(1, count+1)])
    model = build_mediation_model_strings(spec)["partial_mediation"]
    paths = [line for line in model.splitlines() if line.startswith("indirect")]
    assert len(paths) == 2**count - 1
    if count >= 3:
        assert "a1*d1_2*b2" in model
        assert "a1*d1_3*b3" in model
        assert "a2*d2_3*b3" in model


@pytest.mark.parametrize("case", ["reverse", "missing", "failed", "disagree", "no_interval"])
def test_unsupported_evidence_never_strong(tmp_path, case):
    original = _mock_sem("full")
    def fit(data, model, **kwargs):
        out = original(data, model, **kwargs)
        if "c_prime" in model:
            if case == "failed":
                return {}
            if case == "missing":
                out["structural_model"] = []
            if case == "no_interval":
                out["structural_model"][-1].pop("ci.lower")
            if case == "disagree":
                out["fit_measures"]["bic"] = 50
        return out

    graph = _graph()
    spec = _resolved()
    if case == "reverse":
        for edge in graph.get_graph_edges():
            graph.remove_edge(edge)
            graph.add_directed_edge(edge.node2, edge.node1)
        spec.original.require_discovered_path = True
    result = run_single_mediation(
        pd.DataFrame({"x":[1,2,3],"m":[1,3,2],"y":[3,4,5]}), spec,
        MediationAnalysisConfig(specs=[spec.original]), directed_graph=graph,
        causal_effects=None, output_root=str(tmp_path), sem_fit_func=fit,
    )
    assert result["classification"]["label"] == "no_clear_mediation"
    assert result["classification"]["confidence"] == "weak"
    assert result["classification"]["reason"]


def test_sparse_lags_covariates_and_backward_paths():
    spec = MediationSpec(treatment="x", mediators=["m"], outcome="y", covariates=["z"])
    kwargs = dict(columns=["x__lag3","m__lag1","y__t","z__lag3","x__t","y__lag3"],
                  temporal_metadata={"enabled":True,"lags":[1,3]}, lagged_column_map={}, index=1)
    resolved = resolve_mediation_spec(spec, **kwargs)
    assert resolved.treatment == "x__lag3" and resolved.covariates == ["z__lag3"]
    spec.temporal_lags = MediationTemporalLags(treatment=0, mediators=[1], outcome=3, covariates=[3])
    with pytest.raises(ValueError, match="Future-to-past"):
        resolve_mediation_spec(spec, **kwargs)
    expanded = MediationSpec(treatment="x__t", mediators=["m__lag1"], outcome="y__lag3",
                             variables_are_lagged=True)
    with pytest.raises(ValueError, match="Future-to-past"):
        resolve_mediation_spec(expanded, **kwargs)


def test_exact_knowledge_conflicts_and_restoration(tmp_path):
    from causal_pipe import CausalPipe
    from causal_pipe.background_knowledge import BackgroundKnowledge
    from causal_pipe.pipe_config import CausalPipeConfig, FASSkeletonMethod, VariableTypes
    cols = ["x", "m", "y", "x2", "m2"]
    pipe = CausalPipe(CausalPipeConfig(
        variable_types=VariableTypes(continuous=cols), output_path=str(tmp_path),
        skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
        strict=True, save_plots=False,
    ))
    df = pd.DataFrame(np.random.default_rng(12).normal(size=(150,5)),columns=cols)
    cfg = MediationAnalysisConfig(specs=[_resolved().original])
    result = run_mediation_analysis_for_pipe(pipe, df, cfg, _mock_sem("full"))
    graph = pipe.directed_graph
    assert graph.is_directed_from_to(graph.get_node("x"),graph.get_node("m"))
    assert pipe.skeleton_method.knowledge is None
    evidence = result["analyses"]["1_x_m_y"]["graph_evidence"]
    assert evidence["background_knowledge_applied"]
    assert not graph.is_adjacent_to(graph.get_node("x2"),graph.get_node("m2"))
    prior = BackgroundKnowledge().add_forbidden_by_node(GraphNode("x"),GraphNode("m"))
    pipe.skeleton_method.knowledge = prior
    report = run_mediation_analysis_for_pipe(pipe, df[:100], cfg, _mock_sem("full"))
    assert len(pipe.preprocessed_data) == 100
    finding = report["analyses"]["1_x_m_y"]
    assert finding["graph_evidence"]["background_knowledge_application"]["conflicts"]
    assert finding["classification"]["label"] == "no_clear_mediation"
    assert pipe.skeleton_method.knowledge is prior


def test_safe_unique_output_names():
    with pytest.raises(ValueError):
        MediationSpec(treatment="x", mediators=["m"], outcome="y", name="../bad")
    spec = MediationSpec(treatment="x", mediators=["m"], outcome="y", name="analysis")
    with pytest.raises(ValueError, match="unique"):
        MediationAnalysisConfig(specs=[spec, spec])


def test_imposed_edge_is_not_independent_evidence(tmp_path):
    spec = _resolved()
    spec.original.require_discovered_path = True
    result = run_single_mediation(
        pd.DataFrame(dict(x=[1,2,3], m=[2,3,1], y=[3,2,1])), spec,
        MediationAnalysisConfig(specs=[spec.original]), directed_graph=_graph(),
        required_edges={("x", "m")}, causal_effects=None, output_root=str(tmp_path),
        sem_fit_func=_mock_sem("full"),
    )
    assert result["graph_evidence"]["all_path_edges_oriented"]
    assert result["graph_evidence"]["path_has_required_edges"]
    assert result["classification"]["label"] == "no_clear_mediation"


def test_failed_temporal_bootstrap_never_reports_row_ci(tmp_path, monkeypatch):
    def failed(*args):
        raise ValueError("invalid cluster draw")
    monkeypatch.setattr("causal_pipe.mediation.refit_mediation_draws", failed)
    spec = _resolved()
    spec.temporal = True
    result = run_single_mediation(
        pd.DataFrame(dict(x=[1,2,3], m=[2,3,1], y=[3,2,1])), spec,
        MediationAnalysisConfig(specs=[spec.original]), directed_graph=_graph(),
        causal_effects=None, output_root=str(tmp_path), sem_fit_func=_mock_sem("full"),
        resampling=dict(unit="cluster", labels=[1,2,3], block_length=None, standardize=False),
    )
    assert result["inference"]["method"] == "unavailable"
    assert result["effects"]["total_indirect_effect"]["ci_lower"] is None
    assert result["classification"]["label"] == "no_clear_mediation"


def test_new_request_same_graph_keeps_previous_report(tmp_path):
    spec = _resolved().original
    cfg = MediationAnalysisConfig(specs=[spec])
    pipe = SimpleNamespace(output_path=str(tmp_path), preprocessed_data=pd.DataFrame(
        dict(x=[1,2,3], m=[2,3,1], y=[3,2,1])), has_errors=lambda: False,
        directed_graph=_graph(), causal_effects=None, temporal_metadata=None,
        lagged_column_map=None)
    first = run_mediation_analysis_for_pipe(pipe, mediation_config=cfg, sem_fit_func=_mock_sem("full"))
    second = run_mediation_analysis_for_pipe(pipe, mediation_config=cfg, sem_fit_func=_mock_sem("partial"))
    assert first["output_path"] != second["output_path"]
    assert "full_mediation" in (tmp_path / "mediation" / "mediation_results.json").read_text()


def test_incomparable_sample_counts_skip_selection():
    comparison = compare_mediation_models({
        "direct_only": {"fit_measures": {"bic": 5}, "n_samples": 95},
        "full_mediation": {"fit_measures": {"bic": 25}, "n_samples": 100},
        "partial_mediation": {"fit_measures": {"bic": 20}, "n_samples": 100},
    })
    assert not comparison["eligible"]
    assert comparison["selected_best_model"] is None
    assert comparison["partial_vs_direct"]["delta"] is None
