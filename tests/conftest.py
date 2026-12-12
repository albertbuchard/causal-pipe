"""Keep numeric integration tests independent of the display server."""
import os

import pytest

os.environ["MPLBACKEND"] = "Agg"


@pytest.fixture
def no_plots(monkeypatch):
    from causal_pipe import causal_pipe
    from causal_pipe.causal_discovery import fas_bootstrap

    def skip(*args, **kwargs):
        pass

    monkeypatch.setattr(causal_pipe, "plot_correlation_graph", skip)
    monkeypatch.setattr(causal_pipe, "visualize_graph", skip)
    monkeypatch.setattr(fas_bootstrap, "visualize_graph", skip)
