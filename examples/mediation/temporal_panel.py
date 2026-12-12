"""Temporal panel mediation example: x lag-2 affects y through m lag-1."""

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
    TemporalConfig,
    VariableTypes,
)


def generate_temporal_panel_mediation(
    seed: int = 42,
    n_subjects: int = 40,
    n_timepoints: int = 8,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(n_subjects):
        # Subject heterogeneity in exposure induces dependence across waves.
        # No independent trait path to m or y, and no omitted m/y dynamics.
        trait = rng.normal(scale=0.4)
        x_hist = [rng.normal(), rng.normal()]
        m_hist = [rng.normal(), rng.normal()]
        for time in range(n_timepoints):
            x = 0.45 * x_hist[-1] + trait + rng.normal(scale=0.7)
            m = 0.65 * x_hist[-1] + rng.normal(scale=0.7)
            y = 0.75 * m_hist[-1] + rng.normal(scale=0.8)
            rows.append({"id": subject, "time": time, "x": x, "m": m, "y": y})
            x_hist.append(x)
            m_hist.append(m)
    return pd.DataFrame(rows)


def build_config() -> CausalPipeConfig:
    return CausalPipeConfig(
        variable_types=VariableTypes(continuous=["x", "m", "y"]),
        preprocessing_params=DataPreprocessingParams(
            handling_missing=HandlingMissingEnum.DROP,
            cat_to_codes=False,
            standardize=False,
        ),
        skeleton_method=FASSkeletonMethod(
            depth=3, conditional_independence_method="fisherz",
            bootstrap_resamples=0,
            bootstrap_random_state=42,
        ),
        orientation_method=FCIOrientationMethod(max_path_length=3),
        causal_effect_methods=[PearsonCausalEffectMethod()],
        temporal_config=TemporalConfig(
            id_col="id",
            time_col="time",
            lags=[1, 2],
            within_person_center=False,
        ),
        mediation_config=MediationAnalysisConfig(
            specs=[MediationSpec(treatment="x", mediators=["m"], outcome="y")],
            apply_background_knowledge=False,  # Discovery remains independent evidence.
            bootstrap_samples=100,  # Teaching run. Increase for interval precision.
        ),
        study_name="mediation_temporal_panel",
        output_path="./output/mediation",
        show_plots=False,
        strict=True,
    )


def main() -> None:
    pipe = CausalPipe(build_config())
    pipe.run_pipeline(generate_temporal_panel_mediation())
    results = pipe.run_mediation_analysis()
    analysis = results["analyses"]["1_x_m_y"]
    print("Resolved temporal path:", analysis["spec"]["resolved"])
    print("Generating effects in raw units: direct = 0, indirect = 0.65 * 0.75 = 0.4875")
    print("Interval settings:", analysis["inference"])
    print("Best model by information criterion:", analysis["model_comparison"]["selected_best_model"])
    print("Warnings:", analysis["warnings"])
    print("Classification:", analysis["classification"])
    print("Direct effect:", analysis["effects"]["direct_effect"])
    print("Total indirect effect:", analysis["effects"]["total_indirect_effect"])


if __name__ == "__main__":
    main()
