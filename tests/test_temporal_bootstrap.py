import pandas as pd
from causallearn.graph.GeneralGraph import GeneralGraph
from causal_pipe.causal_discovery import fas_bootstrap


def test_cluster_bootstrap_resamples_whole_clusters(monkeypatch):
    data = pd.DataFrame({"x": [1, 2, 10, 20], "y": [2, 3, 11, 21]})
    labels = ["a", "a", "b", "b"]
    seen_samples = []

    def fas_mock(data, nodes, independence_test_method, **kwargs):
        seen_samples.append(pd.DataFrame(data, columns=["x", "y"]))
        return GeneralGraph([]), {}, None

    monkeypatch.setattr(fas_bootstrap, "fas", fas_mock)

    fas_bootstrap.bootstrap_fas_edge_stability(
        data,
        resamples=2,
        random_state=1,
        bootstrap_unit="cluster",
        cluster_labels=labels,
    )

    assert seen_samples
    for sample in seen_samples:
        assert len(sample) == 4
        sampled_pairs = [
            tuple(map(tuple, sample.iloc[i : i + 2].to_numpy()))
            for i in range(0, len(sample), 2)
        ]
        assert all(
            pair
            in [
                ((1.0, 2.0), (2.0, 3.0)),
                ((10.0, 11.0), (20.0, 21.0)),
            ]
            for pair in sampled_pairs
        )


def test_block_bootstrap_preserves_contiguous_windows(monkeypatch):
    data = pd.DataFrame({"x": [1, 2, 3, 4], "y": [10, 20, 30, 40]})
    seen_samples = []

    def fas_mock(data, nodes, independence_test_method, **kwargs):
        seen_samples.append(pd.DataFrame(data, columns=["x", "y"]))
        return GeneralGraph([]), {}, None

    monkeypatch.setattr(fas_bootstrap, "fas", fas_mock)

    fas_bootstrap.bootstrap_fas_edge_stability(
        data,
        resamples=1,
        random_state=2,
        bootstrap_unit="block",
        block_length=2,
    )

    sample = seen_samples[0]
    assert len(sample) == 4
    for i in range(0, len(sample), 2):
        block = sample.iloc[i : i + 2]["x"].tolist()
        assert block[1] - block[0] == 1
