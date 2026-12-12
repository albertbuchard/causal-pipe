import numpy as np
from causal_pipe.causal_pipe import CausalPipeConfig, CausalPipe


def compare_pipelines(data, config: CausalPipeConfig, truth=None):
    """Report adjacency recovery separately from direction and association."""
    config.show_plots = False
    toolkit = CausalPipe(config)
    toolkit.run_pipeline(data)
    if toolkit.errors:
        raise RuntimeError(toolkit.errors)
    if truth is not None:
        def pairs(graph):
            return {tuple(sorted((edge.node1.get_name(), edge.node2.get_name())))
                    for edge in graph.get_graph_edges()}

        expected, learned = pairs(truth), pairs(toolkit.directed_graph)
        print(f"Recovered {len(learned & expected)}/{len(expected)} generating adjacencies.")
        print("Missing:", sorted(expected - learned), "Additional:", sorted(learned - expected))
        print("Adjacency does not identify direction. Circles denote unresolved marks.")
    names = list(toolkit.preprocessed_data)
    for method, matrix in toolkit.causal_effects.items():
        if isinstance(matrix, np.ndarray):
            if not np.isfinite(matrix).all():
                raise ValueError(f"Nonfinite {method} associations")
            i, j = np.unravel_index(np.abs(matrix).argmax(), matrix.shape)
            if matrix[i,j]:
                print(f"Strongest graph-conditioned {method.value} association: "
                      f"{names[i]} / {names[j]} = {matrix[i,j]:.3f}")
    return toolkit
