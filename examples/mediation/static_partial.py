"""Static partial-mediation example: x affects y directly and through m."""

import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd

from causal_pipe import CausalPipe
from causal_pipe.pipe_config import (
    CausalPipeConfig,
    DataPreprocessingParams,
    FASSkeletonMethod,
    FCIOrientationMethod,
    HandlingMissingEnum,
    MediationAnalysisConfig,
    MediationSpec,
    PearsonCausalEffectMethod,
    SpearmanCausalEffectMethod,
    VariableTypes,
)


def generate_static_partial_mediation(seed: int = 42, n: int = 450) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    m = 0.70 * x + rng.normal(scale=0.65, size=n)
    y = 0.45 * x + 0.65 * m + rng.normal(scale=0.65, size=n)
    return pd.DataFrame({"x": x, "m": m, "y": y})


def build_config() -> CausalPipeConfig:
    return CausalPipeConfig(
        variable_types=VariableTypes(continuous=["x", "m", "y"]),
        preprocessing_params=DataPreprocessingParams(
            handling_missing=HandlingMissingEnum.DROP,
            cat_to_codes=False,
            standardize=False,
        ),
        skeleton_method=FASSkeletonMethod(depth=2, conditional_independence_method="fisherz"),
        orientation_method=FCIOrientationMethod(max_path_length=2),
        causal_effect_methods=[
            PearsonCausalEffectMethod(),
            SpearmanCausalEffectMethod(),
        ],
        mediation_config=MediationAnalysisConfig(
            specs=[MediationSpec(treatment="x", mediators=["m"], outcome="y")],
            apply_background_knowledge=False,  # Discovery remains independent evidence.
            bootstrap_samples=100,  # Teaching run. Increase for interval precision.
        ),
        study_name="mediation_static_partial",
        output_path="./output/mediation",
        show_plots=False,
        strict=True,
    )


def main() -> None:
    pipe = CausalPipe(build_config())
    pipe.run_pipeline(generate_static_partial_mediation())
    results = pipe.run_mediation_analysis()
    analysis = results["analyses"]["1_x_m_y"]
    print("Generating effects in raw units: direct = 0.45, indirect = 0.70 * 0.65 = 0.455")
    print("Interval settings:", analysis["inference"])
    print("Best model by information criterion:", analysis["model_comparison"]["selected_best_model"])
    print("Warnings:", analysis["warnings"])
    print("Classification:", analysis["classification"])
    print("Direct effect:", analysis["effects"]["direct_effect"])
    print("Total indirect effect:", analysis["effects"]["total_indirect_effect"])


if __name__ == "__main__":
    main()
