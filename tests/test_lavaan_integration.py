"""Numerical controls for actual R fits. No backend installation during tests."""
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from causal_pipe import CausalPipe, analyze_mediation
from causal_pipe.pipe_config import (
    CausalPipeConfig, DataPreprocessingParams, FASSkeletonMethod,
    MediationAnalysisConfig, MediationSpec, TemporalConfig, VariableTypes,
)
from causal_pipe.mediation import resolve_mediation_spec, run_single_mediation
from causal_pipe.sem.sem import fit_sem_lavaan
from causal_pipe.sem.resid_covariance_augmentation import augment_residual_covariances_stepwise

pytestmark = pytest.mark.lavaan


@pytest.fixture(scope="module", autouse=True)
def require_lavaan():
    pytest.importorskip("rpy2.robjects")
    if not shutil.which("Rscript"):
        pytest.skip("Missing Rscript")
    probe = subprocess.run(["Rscript","-e",
        'quit(status=as.integer(!all(sapply(c("lavaan","dplyr"), requireNamespace, quietly=TRUE))))'])
    if probe.returncode:
        pytest.skip("Install R packages lavaan and dplyr")


def fit(frame, tmp_path, mediators, **options):
    spec = MediationSpec(treatment="x", mediators=mediators, outcome="y", mode="serial")
    resolved = resolve_mediation_spec(spec, columns=frame.columns, temporal_metadata=None,
                                      lagged_column_map=None, index=1)
    return run_single_mediation(
        frame, resolved, MediationAnalysisConfig(specs=[spec], **options),
        directed_graph=None, causal_effects=None, output_root=str(tmp_path),
        sem_fit_func=fit_sem_lavaan,
    )


def test_serial_total_matches_reduced_regression(tmp_path):
    rng = np.random.default_rng(1502)
    x = rng.normal(size=1200)
    m1 = x + rng.normal(size=len(x))
    m2 = x+m1+rng.normal(size=len(x))
    m3 = x+m1+m2+rng.normal(size=len(x))
    y = m1+m2+m3+rng.normal(size=len(x))
    df = pd.DataFrame(dict(x=x,m1=m1,m2=m2,m3=m3,y=y))
    result = fit(df, tmp_path, ["m1","m2","m3"], bootstrap_samples=0)
    effects = result["effects"]
    assert effects["total_effect"]["estimate"] == pytest.approx(np.polyfit(x,y,1)[0])
    assert len(effects["indirect_effects"]) == 7
    assert sum(path["estimate"] for path in effects["indirect_effects"].values()) == pytest.approx(
        effects["total_indirect_effect"]["estimate"])


def test_scale_level_and_fit_measures(tmp_path):
    rng = np.random.default_rng(83)
    x = rng.normal(size=600)
    m = 2*x+rng.normal(size=len(x))
    y = 4*x+3*m+rng.normal(size=len(x))
    for scale in [1, 10]:
        result = fit(pd.DataFrame(dict(x=x,m=m,y=scale*y)),tmp_path,["m"],
                     bootstrap_samples=0,alpha=.01)
        effects = result["effects"]
        direct = effects["direct_effect"]
        assert direct["estimate"] == pytest.approx(scale * 4.18758071)
        assert direct["standardized_estimate"] == pytest.approx(.40048674)
        assert (direct["ci_upper"] - direct["estimate"]) / direct["se"] == pytest.approx(2.575829)
        assert effects["total_effect"]["estimate"] == pytest.approx(
            direct["estimate"] + effects["total_indirect_effect"]["estimate"])
        assert all(row["cfi"] is not None and row["rmsea"] is not None
                   for row in result["model_comparison"]["models"])


@pytest.mark.parametrize("unit", ["row", "cluster", "block"])
def test_raw_api_recovers_strong_mediation_and_resamples(tmp_path, unit):
    rng = np.random.default_rng(143)
    x = rng.normal(size=600)
    m = .7 * x + rng.normal(scale=.5, size=len(x))
    y = .8 * m + rng.normal(scale=.4, size=len(x))
    data = pd.DataFrame(dict(x=x,m=m,y=y))
    temporal = None
    if unit != "row":
        data["m"] = np.roll(m, 1)
        data["y"] = np.roll(y, 2)
        data["t"] = np.arange(len(data))
        if unit == "cluster":
            data["id"] = data.t // 12
        temporal = TemporalConfig(time_col="t", id_col="id" if unit == "cluster" else None,
                                  lags=[1,2])
    config = CausalPipeConfig(
        variable_types=VariableTypes(continuous=["x","m","y"]), temporal_config=temporal,
        skeleton_method=FASSkeletonMethod(conditional_independence_method="fisherz"),
        preprocessing_params=DataPreprocessingParams(standardize=False),
        output_path=str(tmp_path), save_plots=False, strict=True,
    )
    spec = MediationSpec(treatment="x",mediators=["m"],outcome="y")
    cfg = MediationAnalysisConfig(specs=[spec],bootstrap_samples=30)
    report = analyze_mediation(data, config, cfg)["analyses"]["1_x_m_y"]
    assert report["graph_evidence"]["background_knowledge_applied"]
    assert report["inference"]["unit"] == unit
    assert report["inference"]["successful"]["partial_mediation"] == 30
    indirect = report["effects"]["total_indirect_effect"]
    assert indirect["estimate"] == pytest.approx(.56, abs=.08)
    assert indirect["ci_lower"] > 0
    assert report["model_comparison"]["selected_best_model"] == "full_mediation"
    # With only 30 resamples a tail can move across zero. Require the
    # reported classification to agree with both the actual CI and BIC.
    direct = report["effects"]["direct_effect"]
    if direct["ci_lower"] <= 0 <= direct["ci_upper"]:
        assert report["classification"]["label"] == "full_mediation"
    else:
        assert report["classification"]["label"] == "no_clear_mediation"
        assert "disagrees" in report["classification"]["reason"]


def test_stepwise_covariance_respects_pairs():
    rng = np.random.default_rng(41)
    x,v,w,u = rng.normal(size=(4, 700))
    df = pd.DataFrame(dict(x=x,m=x+v,y=x+.8*v+.5*w,z=x+u))
    pair = pd.DataFrame({"lhs":["m"],"rhs":["y"]})
    for blocked in (False, True):
        result = augment_residual_covariances_stepwise(
            df, "m ~ x\ny ~ x\nz ~ x", estimator="ML", max_add=1, whitelist_pairs=pair,
            forbid_pairs=pair if blocked else None, verbose=False)
        assert len(result["added_covariances"]) == (0 if blocked else 1)
        if not blocked:
            assert result["fit_measures"]["bic"] < result["initial_fit_measures"]["bic"]


@pytest.mark.parametrize("categorical", [False, True])
def test_mice_preserves_rows_categories_and_r_converter(categorical):
    from rpy2.robjects import conversion, packages
    from causal_pipe.imputation.imputation import perform_multiple_imputation
    if not packages.isinstalled("mice"):
        pytest.skip("Install R package mice")
    rng = np.random.default_rng(42)
    data = pd.DataFrame(dict(x=rng.normal(size=100), y=rng.normal(size=100)),
                        index=np.arange(100) + 4)
    data.loc[8, "y"] = np.nan
    if categorical:
        data["g"] = rng.integers(0, 3, len(data)).astype(float)
        data.loc[5, "g"] = np.nan
    before = conversion.get_conversion()
    samples = perform_multiple_imputation(
        data, impute_cols=list(data), full_obs_cols=["x"], r_mice=True,
        categorical_cols=["g"] if categorical else None,
    )
    assert conversion.get_conversion() is before
    for sample in samples:
        assert sample.index.equals(data.index) and not sample.isna().any().any()
        assert sample.x.equals(data.x)
        if categorical:
            assert set(sample.g.cat.categories) == {0, 1, 2}
            np.testing.assert_equal(sample.g[data.g.notna()].to_numpy(), data.g.dropna().to_numpy())


@pytest.mark.parametrize("direct,through,label", [
    (.65, 0., "direct_only"), (0., 0., "no_clear_mediation"),
    (-.5, .5, "partial_mediation"),
])
def test_negative_and_cancelling_controls(tmp_path, direct, through, label):
    rng = np.random.default_rng(321)
    noise = rng.normal(size=(500, 3))
    x, u, v = np.linalg.qr(noise - noise.mean(axis=0))[0].T * np.sqrt(len(noise))
    m = x + u
    data = pd.DataFrame(dict(x=x, m=m, y=direct*x + through*m + v))
    result = fit(data, tmp_path, ["m"], bootstrap_samples=0)
    assert result["classification"]["label"] == label
    assert result["effects"]["direct_effect"]["estimate"] == pytest.approx(direct, abs=1e-6)
    assert result["effects"]["total_indirect_effect"]["estimate"] == pytest.approx(through, abs=1e-6)
    if direct + through == 0:
        assert result["effects"]["proportion_mediated"] is None


def test_parallel_mediator_correlation_and_path_identity(tmp_path):
    x, u, v, w = np.random.default_rng(62).normal(size=(4, 800))
    m, n = .6*x+u, .4*x+.7*u+v
    y = .5*m+.35*n+.25*x+w
    data = pd.DataFrame(dict(x=x, m=m, n=n, y=y))
    spec = MediationSpec(treatment="x", mediators=["m","n"], outcome="y")
    result = run_single_mediation(
        data, resolve_mediation_spec(spec, columns=data.columns, temporal_metadata=None,
                                    lagged_column_map=None, index=1),
        MediationAnalysisConfig(specs=[spec], bootstrap_samples=0), directed_graph=None,
        causal_effects=None, output_root=str(tmp_path), sem_fit_func=fit_sem_lavaan,
    )
    assert all("m ~~ n" in model for model in result["models"].values())
    effects = result["effects"]
    paths = effects["indirect_effects"]
    assert len(paths) == 2
    assert effects["total_effect"]["estimate"] == pytest.approx(np.polyfit(x,y,1)[0])
    assert sum(p["estimate"] for p in paths.values()) == pytest.approx(
        effects["total_indirect_effect"]["estimate"])


def test_cfa_preserves_index_and_converter():
    from rpy2.robjects import conversion
    from causal_pipe.preprocess.factor_analysis import get_factor_scores_from_cfa
    rng = np.random.default_rng(5)
    latent = rng.normal(size=250)
    data = pd.DataFrame({name: latent + rng.normal(scale=.4, size=len(latent)) for name in "abcd"},
                        index=np.arange(len(latent)) + 10)
    before = conversion.get_conversion()
    scores = get_factor_scores_from_cfa(data, "F =~ a + b + c + d")
    assert conversion.get_conversion() is before
    assert scores.index.equals(data.index)
    assert np.corrcoef(scores.F, latent)[0, 1] > .9
