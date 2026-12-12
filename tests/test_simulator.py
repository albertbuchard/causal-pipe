import numpy as np
import pandas as pd
import pytest

from causal_pipe.causal_discovery.bootstrap_utils import make_graph
from causal_pipe.pysr.cyclic_scm import CyclicSCMSimulator


@pytest.mark.parametrize("noise", [0., 3., 100.])
def test_noise_is_applied_once_to_fixed_point(noise):
    sol, ok, it = CyclicSCMSimulator.solve_component(
        ["x"], {"x": lambda _: 10}, {"x": []}, {"x": noise}, {"x": 0}, .3, 1e-6, 500
    )
    assert ok and it > 1
    assert sol["x"] == pytest.approx(10 + noise, abs=1e-6)


def test_feedback_and_nonconvergence():
    def solve(slope):
        return CyclicSCMSimulator.solve_component(
            ["x", "y"], {"x": lambda d: slope*d["y"], "y": lambda d: d["x"]},
            {"x": ["y"], "y": ["x"]}, {"x": 1., "y": 2.}, {"x": 0., "y": 0.},
            .5, 1e-7, 500
        )
    values, ok, _ = solve(.5)
    assert ok and values == pytest.approx({"x": 4, "y": 6})
    for slope in (2., np.nan):
        assert not solve(slope)[1]


@pytest.mark.parametrize("kind", ["bootstrap", "gaussian"])
def test_draws_have_variance_and_reproducible_moments(tmp_path, kind):
    rng = np.random.default_rng(123)
    x = rng.normal(size=500)
    df = pd.DataFrame(dict(x=x, y=2*x + rng.normal(size=len(x))))
    graph = make_graph(list(df), [("x", "y", "TAIL", "ARROW")])
    solver = CyclicSCMSimulator(
        {"x": {"equation": "0"}, "y": {"equation": "2*x", "parents": ["x"]}},
        graph, list(df), seed=71, out_dir=str(tmp_path)
    )
    _, omega, rows = solver.estimate_noise(df)
    def draw():
        return solver.simulate(df, omega, rows, str(tmp_path), noise_kind=kind, alpha=1.)
    data, status = draw()
    assert status["nonconvergence_rate"] == 0
    np.testing.assert_equal(data, draw()[0])
    np.testing.assert_allclose(data.std(axis=0), df.std(), rtol=.15)
    assert np.corrcoef(data.T)[0,1] > .8


@pytest.mark.parametrize("metric", ["mmdsquared", "pseudolikelihood"])
def test_rank_known_signal_and_reject_divergent_candidate(tmp_path, metric):
    from causal_pipe.pysr.pysr_helpers import SimulatorConfig
    from causal_pipe.pysr.pysr_hill_climber import PySRScore
    from causal_pipe.pysr.pysr_utilities import PySRFitterOutput
    from causal_pipe.utilities.model_comparison_utilities import BETTER_MODEL_1, BETTER_MODEL_2

    rng = np.random.default_rng(62)
    x = rng.normal(size=300)
    df = pd.DataFrame(dict(x=x, y=2*x + rng.normal(scale=.25, size=len(x))))
    signal = make_graph(list(df), [("x", "y", "TAIL", "ARROW")])
    independent = make_graph(list(df), [])
    divergent = make_graph(list(df), [("x", "y", "CIRCLE", "CIRCLE")])

    def fit(data, graph, params):
        a, b = ("0", "2*x") if graph is signal else ("0", "0")
        if graph is divergent:
            a, b = "2*y", "2*x"
        return PySRFitterOutput({"x": {"equation": a}, "y": {"equation": b}}, graph)

    score = PySRScore(df, estimator=metric, fitter=fit,
                      simulator_config=SimulatorConfig(alpha=1, max_iter=10, restarts=0,
                                                       out_dir=str(tmp_path)))
    assert score(signal, independent)["is_better_model"] == BETTER_MODEL_1
    assert score(independent, signal)["is_better_model"] == BETTER_MODEL_2
    with pytest.warns(UserWarning, match="Rejected candidate"):
        rejected = score(divergent, signal)
        assert rejected["score"] == -np.inf and "nonconverged" in rejected["rejected"]
    with pytest.warns(UserWarning, match="Rejected comparison graph"):
        assert score(signal, divergent)["is_better_model"] == BETTER_MODEL_1
