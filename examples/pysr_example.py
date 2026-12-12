"""Demonstration of using PySR for causal effect estimation."""

import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd

from causal_pipe.background_knowledge import BackgroundKnowledge
from causal_pipe.causal_pipe import CausalPipe, CausalPipeConfig
from causal_pipe.pipe_config import (
    VariableTypes,
    DataPreprocessingParams,
    FASSkeletonMethod,
    FCIOrientationMethod,
    PYSRCausalEffectMethod,
)
from causallearn.graph.GraphNode import GraphNode


def run_pysr_example():
    """Generate a small nonlinear dataset and fit PySR equations."""
    try:
        import pysr  # noqa: F401
    except ImportError:
        print("PySR example skipped: install pysr and Julia to run symbolic regression.")
        return

    rng = np.random.default_rng(0)
    n = 450
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 1.5 * x - 0.8 * z + x * z + rng.normal(0, 0.15, size=n)

    df = pd.DataFrame({"x": x, "z": z, "y": y})

    knowledge = BackgroundKnowledge()
    x_node, z_node, y_node = GraphNode("x"), GraphNode("z"), GraphNode("y")
    knowledge.add_required_by_node(x_node, y_node)
    knowledge.add_required_by_node(z_node, y_node)
    knowledge.add_forbidden_by_node(y_node, x_node)
    knowledge.add_forbidden_by_node(y_node, z_node)

    config = CausalPipeConfig(
        variable_types=VariableTypes(continuous=["x", "z", "y"]),
        preprocessing_params=DataPreprocessingParams(standardize=False),
        skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
        orientation_method=FCIOrientationMethod(background_knowledge=knowledge),
        causal_effect_methods=[
            PYSRCausalEffectMethod(
                pysr_params={
                    "parallelism": "serial",
                    "random_state": 42,
                    "deterministic": True,
                    "niterations": 40,
                    "population_size": 30,
                    "binary_operators": ["+", "-", "*"],
                    "unary_operators": [],
                    "maxsize": 10,
                    "maxdepth": 6,
                    "verbosity": 0,
                    "progress": False,
                }
            )
        ],
        study_name="pysr_example",
        strict=True,
        show_plots=False,
    )

    pipe = CausalPipe(config)
    pipe.run_pipeline(df.iloc[:300])
    results = pipe.causal_effects

    if "pysr" not in results:
        raise RuntimeError(f"PySR did not produce results: {pipe.errors}")

    print("PySR structural equations:")
    for var, info in results["pysr"]["structural_equations"].items():
        if var != "y":
            continue
        eq = info.get("equation")
        r2 = info.get("r2")
        print(f"{var} = {eq} (training R^2={r2:.3f})")
    from causal_pipe.pysr.cyclic_scm import CyclicSCMSimulator
    from sklearn.metrics import r2_score

    functions, _ = CyclicSCMSimulator._parse_structural_equations(
        results["pysr"]["structural_equations"], list(df)
    )
    holdout = df.iloc[300:]
    predicted = [functions["y"](row) for row in holdout[["x", "z"]].to_dict("records")]
    score = r2_score(holdout["y"], predicted)
    print("Target: y = 1.5*x - 0.8*z + x*z + noise")
    print(f"Held-out R^2 on 150 new rows: {score:.3f}")
    if not np.isfinite(score) or score < 0.9:
        raise RuntimeError("The fitted equation did not recover the signal reliably.")
    return pipe


if __name__ == "__main__":
    run_pysr_example()
