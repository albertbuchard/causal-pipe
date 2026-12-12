import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from causallearn.graph.GraphNode import GraphNode

from causal_pipe import CausalPipe
from causal_pipe.background_knowledge import BackgroundKnowledge
from causal_pipe.imputation.imputation import perform_multiple_imputation
from causal_pipe.pipe_config import (
    BCSLSkeletonMethod, CausalPipeConfig, DataPreprocessingParams, FASSkeletonMethod,
    FCIOrientationMethod, HillClimbingOrientationMethod, PYSRCausalEffectMethodHillClimbing,
    SEMClimbingCausalEffectMethod, TemporalConfig, VariableTypes,
)
from causal_pipe.temporal import sample_indices
from causal_pipe.utilities.utilities import dump_json_to


def config(tmp_path, **options):
    defaults = dict(variable_types=VariableTypes(continuous=["x", "y"]),
                    skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
                    output_path=str(tmp_path), save_plots=False)
    return CausalPipeConfig(**{**defaults, **options})


def test_fresh_import_and_quickstart(tmp_path):
    root = Path(__file__).parents[1]
    quickstart = (root / "docs/quickstart.md").read_text()
    snippet = quickstart.split("```python")[1].split("```")[0]
    script = f"import sys; sys.path.insert(0, {str(root)!r})\n" + snippet
    # Both FCI adjacencies are unresolved. Only the mediator has a second
    # neighbor when estimating x-m, so residualize it on y and an intercept.
    script += """
design = np.column_stack((np.ones(len(data)), data.y))
residual = m - design @ np.linalg.lstsq(design, m, rcond=None)[0]
matrix = pipe.causal_effects["pearson"]
np.testing.assert_allclose(matrix[0, 1], np.corrcoef(x, residual)[0, 1], rtol=1e-6)
assert matrix[0, 2] == 0
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


def test_roundtrip_routes_real_methods(tmp_path):
    x, y = GraphNode("x"), GraphNode("y")
    knowledge = BackgroundKnowledge().add_required_by_node(x, y)
    knowledge.add_node_to_tier(y, 1)
    cfg = config(tmp_path, skeleton_method=FASSkeletonMethod(depth=1, knowledge=knowledge),
                 orientation_method=FCIOrientationMethod(alpha=.01),
                 causal_effect_methods=[SEMClimbingCausalEffectMethod(estimator="MLR"),
                                        PYSRCausalEffectMethodHillClimbing(hc_max_iter=4)])
    for value in (cfg.model_dump(), json.loads(cfg.model_dump_json())):
        restored = CausalPipeConfig.model_validate(value)
        assert restored.skeleton_method.depth == 1
        assert restored.orientation_method.alpha == .01
        assert restored.skeleton_method.knowledge.is_required(x,y)
        assert restored.skeleton_method.knowledge.tier_value_map[y] == 1
        assert restored.causal_effect_methods[0].estimator == "MLR"
        assert restored.causal_effect_methods[1].hc_max_iter == 4
        assert restored.model_dump() == cfg.model_dump()
    with pytest.warns(DeprecationWarning):
        assert BCSLSkeletonMethod(num_bootstrap_samples=20).bootstrap_resamples == 20
    with pytest.raises(ValueError):
        FASSkeletonMethod(bootstap_resamples=3)


def test_retry_and_report_isolation(tmp_path):
    rng = np.random.default_rng(1502)
    data = pd.DataFrame(dict(x=rng.normal(size=100), y=rng.normal(size=100), id=range(100)))
    pipe = CausalPipe(config(tmp_path))
    pipe.run_pipeline(data)
    assert not pipe.errors
    graph = pipe.directed_graph
    old_path = Path(pipe.output_path)
    assert graph.get_node_names() == ["x","y"]
    pipe.run_pipeline(data.drop(columns="y"))
    assert pipe.errors and pipe.directed_graph is None and not pipe.causal_effects
    assert "Error in preprocess_data" in (Path(pipe.output_path)/"error.log").read_text()
    assert not (old_path/"error.log").exists()
    pipe.run_pipeline(data.iloc[:50])
    assert not pipe.errors and pipe.directed_graph is not graph
    assert len(pipe.preprocessed_data) == 50 and old_path != Path(pipe.output_path)
    assert json.loads((old_path/"run_manifest.json").read_text())["n_analysis"] == 100
    assert json.loads((Path(pipe.output_path)/"run_manifest.json").read_text())["n_analysis"] == 50


def test_temporal_requires_supported_methods(tmp_path):
    with pytest.raises(NotImplementedError):
        CausalPipe(config(tmp_path, temporal_config=TemporalConfig(time_col="t"),
                          orientation_method=HillClimbingOrientationMethod()))


def test_panel_missing_wave_and_required_edges(tmp_path):
    rng = np.random.default_rng(1502)
    frame = pd.DataFrame(dict(id=np.repeat(np.arange(20),6), t=np.tile(np.arange(6),20),
                              x=rng.normal(size=120), y=rng.normal(size=120)))
    frame.loc[5,"x"] = np.nan
    frame.index = frame.index * 10
    pipe = CausalPipe(config(tmp_path, strict=True,
        temporal_config=TemporalConfig(time_col="t", id_col="id", force_autoregressive_edges=True),
        preprocessing_params=DataPreprocessingParams(handling_missing="drop"),
        skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz",
                                          bootstrap_resamples=2, bootstrap_edge_threshold=1.0)))
    pipe.run_pipeline(frame)
    assert len(pipe.temporal_bootstrap_cluster_labels) == len(pipe.preprocessed_data) == 99
    assert pipe.temporal_bootstrap_cluster_labels.count(0) == 4
    meta = json.loads((Path(pipe.output_path)/"temporal_metadata.json").read_text())
    assert meta["dropped_rows"] == 21
    assert len(meta["background_knowledge"]["satisfied"]) == 2
    for v in "xy":
        g = pipe.directed_graph
        assert g.is_directed_from_to(g.get_node(v+"__lag1"), g.get_node(v+"__t"))


def test_unequal_clusters_and_blocks():
    rng = np.random.default_rng(24)
    for _ in range(10):
        indices = sample_indices(5, rng, unit="cluster", labels=["a"]*2+["b"]*3)
        assert list(indices) in ([0,1,0,1], [0,1,2,3,4], [2,3,4,0,1], [2,3,4,2,3,4])
        window = sample_indices(12, rng, unit="block", block_length=3)
        assert (np.diff(window.reshape(-1,3),axis=1) == 1).all()


@pytest.mark.parametrize("method", ["mice", "simple"])
def test_numeric_only_imputation_without_r(method):
    data = pd.DataFrame(dict(x=[1.,np.nan,3.,4.], y=[2.,4.,6.,8.]))
    result, = perform_multiple_imputation(data, impute_cols=list(data),
                                           categorical_cols=[], method=method, r_mice=False)
    assert not result.isna().any().any()
    if method == "simple":
        assert result.x.iloc[1] == pytest.approx(8/3)


def test_structured_large_export(tmp_path):
    data = np.eye(100)
    data[0,1] = np.nan
    dump_json_to(data, tmp_path/"matrix.json")
    matrix = json.loads((tmp_path/"matrix.json").read_text())
    assert matrix[0][1] is None and matrix[-1][-1] == 1
    assert np.shape(matrix) == data.shape


def test_renderers_release_figures(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from causal_pipe.utilities.plot_utilities import plot_correlation_graph
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Unexpected interactive display"))
    before = plt.get_fignums()
    for _ in range(3):
        plot_correlation_graph(np.array([[0.,.7],[.7,0.]]), labels=["a","b"],
                               output_path=str(tmp_path/"graph.png"), show=False, figsize=(3,3))
    assert (tmp_path/"graph.png").read_bytes().startswith(b"\x89PNG")
    assert plt.get_fignums() == before


def test_bcsl_default_and_hill_climbing_route(tmp_path):
    method = BCSLSkeletonMethod()
    assert method.bootstrap_resamples == 100
    method.bootstrap_resamples = 4
    rng = np.random.default_rng(67)
    x = rng.normal(size=250)
    data = pd.DataFrame(dict(x=x, y=x + rng.normal(size=250), z=rng.normal(size=250)))
    pipe = CausalPipe(config(tmp_path, variable_types=VariableTypes(continuous=list(data)),
                             skeleton_method=method, strict=True,
                             orientation_method=HillClimbingOrientationMethod()))
    pipe.run_pipeline(data)
    graph = pipe.directed_graph
    assert graph.is_adjacent_to(graph.get_node("x"), graph.get_node("y"))
    with pytest.raises(ValueError):
        BCSLSkeletonMethod(conditional_independence_method="kci")


def test_readme_configurations_and_positive_control(tmp_path):
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text()
    blocks = [part.split("```")[0] for part in readme.split("```python")[1:]]
    setup, initialize, _, example, custom, pysr, temporal, mediation = blocks
    script = "\n".join([
        f"import sys; sys.path.insert(0, {str(root)!r})", setup, initialize, example,
        "assert not causal_pipe.errors and causal_pipe.causal_effects['pearson'][0, 1] > .5",
        custom.split("# Load your data")[0],
        pysr.split("causal_pipe.run_pipeline")[0],
        temporal.split("causal_pipe.run_pipeline")[0],
        mediation.split("causal_pipe.run_pipeline")[0],
    ])
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


def test_direct_effect_entry_point_and_retry(tmp_path):
    rng = np.random.default_rng(478)
    x, noise = rng.normal(size=(2, 100))
    df = pd.DataFrame(dict(x=x, y=2*x + noise))
    pipe = CausalPipe(config(tmp_path))
    assert pipe.estimate_causal_effects(df)["pearson"][0,1] > .7
    assert pipe.estimate_causal_effects(df.drop(columns="x")) is None
    assert len(pipe.errors) == 1 and pipe.directed_graph is None and pipe.causal_effects == {}
    assert pipe.estimate_causal_effects(df.assign(y=-df.y))["pearson"][0,1] < -.7
