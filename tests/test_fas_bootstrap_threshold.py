import json

import numpy as np
import pandas as pd
import pytest

from causal_pipe import CausalPipe
from causal_pipe.pipe_config import CausalPipeConfig, VariableTypes, FASSkeletonMethod
from causal_pipe.causal_discovery.bootstrap_utils import make_graph
from causal_pipe.causal_discovery.fas_bootstrap import bootstrap_fas_edge_stability


def test_fas_bootstrap_returns_probabilities_without_filtering(monkeypatch):
    data = pd.DataFrame(np.random.default_rng(15).normal(size=(30, 3)), columns=list("ABC"))
    edges = [("A", "B", "TAIL", "TAIL"), ("B", "C", "TAIL", "TAIL")]
    graphs = iter([make_graph(list(data), edges[:n]) for n in (2, 2, 1)])
    monkeypatch.setattr(
        "causal_pipe.causal_discovery.fas_bootstrap.fas",
        lambda **kwargs: (next(graphs), {}, None),
    )
    probs, best = bootstrap_fas_edge_stability(data, resamples=3, random_state=0)
    assert probs[("A", "B")] == 1
    assert probs[("B", "C")] == pytest.approx(2/3)
    assert best[1].get_node_names() == list(data)
    assert best[1].get_num_edges() == 2


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_fas_keeps_named_effects_and_isolates(tmp_path, threshold, no_plots):
    rng = np.random.default_rng(1502)
    x, z, w = rng.normal(size=(3, 500))
    df = pd.DataFrame(dict(x=x, y=3*x+rng.normal(size=500), z=z, w=w))
    pipe = CausalPipe(CausalPipeConfig(
        variable_types=VariableTypes(continuous=list(df)),
        skeleton_method=FASSkeletonMethod(
            conditional_independence_method="fisherz", bootstrap_resamples=4, bootstrap_random_state=2, n_jobs=1,
            bootstrap_edge_threshold=threshold,
        ),
        output_path=str(tmp_path), study_name="named", show_plots=False, verbose=False,
    ))
    pipe.run_pipeline(df)
    assert not pipe.errors
    assert pipe.directed_graph.get_node_names() == list(df)
    result = pipe.causal_effects["pearson"]
    assert result[0, 1] == pytest.approx(df.corr().loc["x", "y"])
    assert result[2, 3] == 0
    saved = json.loads((tmp_path / "named/causal_effect/pearson/pearson_results.json").read_text())
    assert saved["variables"] == list(df)
    np.testing.assert_allclose(result, saved["values"])
