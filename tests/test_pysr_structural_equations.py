"""Use real graph and estimator dispatch. Only Julia fitting is replaced."""
import numpy as np
import pandas as pd
import pytest
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint

from causal_pipe.pysr import pysr_regression


@pytest.mark.parametrize("reverse, directed", [(False, True), (True, True), (False, False)])
def test_pysr_uses_named_parents(monkeypatch, reverse, directed):
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    df = pd.DataFrame({"A": x, "B": 2*x + rng.normal(scale=0.1, size=len(x))})
    a, b = GraphNode("A"), GraphNode("B")
    g = GeneralGraph([a, b])
    g.add_edge(Edge(a, b, Endpoint.TAIL, Endpoint.ARROW if directed else Endpoint.TAIL))
    calls = []

    def fit(X, y, params, variable_names=None):
        names = variable_names or []
        np.testing.assert_equal(X, df[names].to_numpy())
        calls.append(names)
        return {"sympy_format": "0"}, 0.0

    monkeypatch.setattr(pysr_regression, "_fit_pysr", fit)
    frame = df[["B", "A"]] if reverse else df
    result = pysr_regression.symbolic_regression_causal_effect(frame, g)
    assert calls == [[] if directed else ["B"], ["A"]]
    assert result.structural_equations["B"]["parents"] == ["A"]
    assert result.structural_equations["A"]["parents"] == calls[0]
