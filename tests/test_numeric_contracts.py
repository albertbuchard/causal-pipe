from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode

from causal_pipe.causal_discovery.static_causal_discovery import (
    get_graph_from_result, run_causal_discovery,
)
from causal_pipe.partial_correlations.partial_correlations import compute_partial_correlations
from causal_pipe.utilities.graph_utilities import (
    get_neighbors_general_graph, unify_edge_types_directed_undirected,
)


@pytest.mark.parametrize("order", permutations("xyz"))
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_partial_correlations_follow_names(order, method):
    x, v, w = np.random.default_rng(1502).normal(size=(3, 500))
    df = pd.DataFrame(dict(x=x, y=x+.35*v, z=x+.35*v+.25*w))
    nodes = {n: GraphNode(n) for n in order}
    graph = GeneralGraph(list(nodes.values()))
    graph.add_directed_edge(nodes["x"], nodes["y"])
    graph.add_directed_edge(nodes["y"], nodes["z"])
    for frame in (df, df[list(order)]):
        values = compute_partial_correlations(frame, method=method, known_graph=graph)
        result = pd.DataFrame(values, index=frame.columns, columns=frame.columns)
        assert result.loc["x", "y"] == pytest.approx(df.corr(method).loc["x", "y"])
        assert result.loc["x", "z"] == 0


def test_ordinary_partial_and_empty_kci():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 50))
    df = pd.DataFrame(dict(x=x+10, y=2*x+z, z=z+5))
    pair = df[["x", "y"]]
    assert compute_partial_correlations(pair, method="pearson")[0,1] == pytest.approx(pair.corr().iloc[0,1])
    assert compute_partial_correlations(df, method="pearson")[0,1] == pytest.approx(1)
    assert np.isfinite(compute_partial_correlations(pair, method="kci")).all()
    assert np.isfinite(compute_partial_correlations(df, method="kci")).all()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("marks", [(Endpoint.CIRCLE, Endpoint.ARROW), (Endpoint.TAIL, Endpoint.CIRCLE)])
def test_pag_completion_respects_node_identity(reverse, marks):
    x, y = GraphNode("x"), GraphNode("y")
    g = GeneralGraph([y, x] if reverse else [x, y])
    g.add_edge(Edge(x, y, *marks))
    neighbors, _ = get_neighbors_general_graph(g, respect_pag=True)
    assert len(neighbors) == 1
    for graph in neighbors + [unify_edge_types_directed_undirected(g)]:
        assert graph.is_directed_from_to(x, y)


def test_lingam_adapters_preserve_target_and_lag():
    rng = np.random.default_rng(1502)
    x = rng.laplace(size=1000)
    data = pd.DataFrame(dict(x=x, y=3*x + rng.laplace(size=1000)))
    fit = run_causal_discovery(data, "directlingam")
    assert fit["adjacency_matrix"][1, 0] == pytest.approx(3, abs=.1)
    g = fit["G"]
    assert g.is_directed_from_to(*g.nodes)
    g = get_graph_from_result({"adjacency_matrices": [np.zeros((2,2)), np.eye(2)]}, labels=list(data))
    assert g.is_directed_from_to(g.get_node("x__lag1"), g.get_node("x__t"))
    g = get_graph_from_result({"adjacency_matrix": np.array([[0,np.nan],[np.nan,0]])})
    assert g.get_edge(*g.nodes).endpoint1 == Endpoint.ARROW
