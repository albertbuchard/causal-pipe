from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _standalone import default_example_config, ensure_repo_root_on_path, example_plot_path
else:
    from examples._standalone import (
        default_example_config,
        ensure_repo_root_on_path,
        example_plot_path,
    )

ensure_repo_root_on_path()

import numpy as np
import pandas as pd
from bcsl.graph_utils import visualize_graph
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode

from causal_pipe.causal_pipe import CausalPipeConfig
from causal_pipe.pipe_config import VariableTypes
from examples.utilities import compare_pipelines


def compare_easy_dataset(config: CausalPipeConfig):
    # Generate synthetic data for testing
    np.random.seed(config.seed)
    config.study_name = "pipe_easy_dataset"

    # Define True Causal Graph
    true_graph = create_true_causal_graph_easy()
    visualize_graph(
        true_graph,
        title="True Causal Graph (EASY)",
        output_path=example_plot_path("easy_true_graph.png"),
        show=False,
    )

    n_samples = 500

    # Independent variables
    Var0 = np.random.normal(0, 1, n_samples)
    Var1 = np.random.normal(0, 1, n_samples) + Var0 * 3
    Var2 = np.random.normal(0, 1, n_samples) + Var0

    # Dependent variables
    Var3 = 2 * Var1 + np.random.normal(0, 1, n_samples)  # Var3 depends on Var1
    Var4 = 0.5 * Var2 + np.random.normal(0, 1, n_samples)  # Var4 depends on Var2
    Var5 = (
        Var3 - 4*Var4 + np.random.normal(0, 1, n_samples)
    )  # Var5 depends on Var3 and Var4
    data = pd.DataFrame(
        {
            "Var0": Var0,
            "Var1": Var1,
            "Var2": Var2,
            "Var3": Var3,
            "Var4": Var4,
            "Var5": Var5,
        }
    )

    config.variable_types = VariableTypes(
        continuous=["Var0", "Var1", "Var2", "Var3", "Var4", "Var5"]
    )

    return compare_pipelines(data, config=config, truth=true_graph)


def create_true_causal_graph_easy() -> GeneralGraph:
    """
    Creates the true causal graph for the easy dataset using causal-learn's GeneralGraph.

    Returns:
    - GeneralGraph: The true causal graph.
    """
    # Define node names
    node_names = ["Var0", "Var1", "Var2", "Var3", "Var4", "Var5"]

    # Create GraphNode instances
    nodes = {name: GraphNode(name) for name in node_names}

    # Initialize GeneralGraph
    graph = GeneralGraph(list(nodes.values()))

    # Define true directed edges
    true_edges = [
        ("Var0", "Var1"),
        ("Var0", "Var2"),
        ("Var1", "Var3"),
        ("Var2", "Var4"),
        ("Var3", "Var5"),
        ("Var4", "Var5"),
    ]

    # Add directed edges to the graph
    for source, target in true_edges:
        edge = Edge(
            nodes[source],
            nodes[target],
            Endpoint.TAIL,  # Tail end for the source node
            Endpoint.ARROW,  # Arrow end for the target node
        )
        graph.add_edge(edge)

    return graph


if __name__ == "__main__":
    compare_easy_dataset(default_example_config())
