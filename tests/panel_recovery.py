"""Headless Monte Carlo check for the continuous, one-mediator panel model.

Run with PYTHONPATH=. python tests/panel_recovery.py. This uses the OLS
identity for recursive Gaussian path models, not a new inference backend.
The integration tests separately check the actual lavaan path fits.
"""
from collections import Counter
import json

import numpy as np
import pandas as pd

from causal_pipe.mediation import classify_mediation, compare_mediation_models
from causal_pipe.pipe_config import TemporalConfig, VariableTypes
from causal_pipe.temporal import expand_temporal_data, sample_indices


def generate(seed, subjects, ar, missing, direct, mediated, history=False):
    rng = np.random.default_rng(seed)
    x, m, y = rng.normal(size=(3, subjects, 10))
    x += rng.normal(size=(subjects, 1)) * .25
    for t in range(1, 10):
        x[:, t] += ar * x[:, t-1]
        m[:, t] += .7*x[:, t-1] + (.55*m[:, t-1] if history else 0)
        if t >= 2:
            y[:, t] += direct*x[:, t-2] + mediated*m[:, t-1] + (.45*y[:, t-1] if history else 0)
    y[rng.uniform(size=y.shape) < missing] = np.nan
    df = pd.DataFrame(dict(id=np.repeat(np.arange(subjects),10), t=np.tile(np.arange(10), subjects),
                           x=x.ravel(), m=m.ravel(), y=y.ravel()))
    expanded = expand_temporal_data(df, TemporalConfig(time_col="t", id_col="id", lags=[1,2]),
                                    VariableTypes(continuous=["x","m","y"]))
    clean = expanded.data.dropna()
    labels = np.asarray(expanded.bootstrap_cluster_labels)[clean.index]
    return clean[["x__lag2","m__lag1","y__t"]].to_numpy(), labels


def evaluate(data, labels, seed, draws):
    # Sufficient statistics by subject allow the identical cluster draw to
    # be used for all three candidates, without refitting thousands of SEMs.
    rng = np.random.default_rng(seed)
    groups, indices = np.unique(labels, return_inverse=True)
    if len(groups) < 2:
        raise ValueError("Need repeated subjects")
    counts = np.ones((draws+1, len(groups)))
    for i in range(1, draws+1):
        chosen = sample_indices(len(groups), rng, unit="cluster", labels=groups)
        counts[i] = np.bincount(chosen, minlength=len(groups))
    design = np.column_stack([np.ones(len(data)), data])
    stats = np.zeros((len(groups), 4, 4))
    np.add.at(stats, indices, design[:, :, None] * design[:, None, :])
    matrices = (counts @ stats.reshape(len(groups), -1)).reshape(-1, 4, 4)
    cross = matrices[:,1:,1:] - matrices[:,1:,0:1]*matrices[:,0:1,1:] / matrices[:,0:1,0:1]
    direct, b = np.linalg.solve(cross[:,:2,:2], cross[:,:2,2:3])[:,:,0].T
    a = cross[:,0,1] / cross[:,0,0]
    reduced = cross[:,0,2] / cross[:,0,0]

    def effect(series):
        low, high = np.quantile(series[1:], [.025,.975])
        return dict(estimate=series[0], ci_lower=low, ci_upper=high)

    indirect = effect(a*b)
    # Terms shared by all model BICs cancel, including the mediator equation.
    n = len(data)
    def bic(beta, params):
        rss = cross[0,2,2] - np.dot(beta, cross[0,:2,2])
        return {"fit_measures": {"bic": n*np.log(rss/n) + params*np.log(n)}}
    comparison = compare_mediation_models({
        "direct_only": bic([reduced[0],0.],1),
        "full_mediation": bic([0.,cross[0,1,2]/cross[0,1,1]],1),
        "partial_mediation": bic([direct[0],b[0]],2),
    })
    decision = classify_mediation(dict(direct_effect=effect(direct),direct_only_effect=effect(reduced),
        total_indirect_effect=indirect), comparison, {}, alpha=.05, require_discovered_path=False)
    return indirect, decision["label"]


def run(repetitions=100, draws=199):
    results = []
    for subjects, ar, missing in [(40,.2,0.), (80,.65,.05)]:
        for direct, mediated, history in [(0.,.75,False), (.45,.75,False), (.45,0.,False),
                                           (0.,0.,False), (0.,.75,True)]:
            target = .7*mediated
            errors, covered, labels = [], [], Counter()
            for i in range(repetitions):
                data, ids = generate(5000+i,subjects,ar,missing,direct,mediated,history)
                effect, label = evaluate(data,ids,8000+i,draws)
                labels[label] += 1
                errors.append(effect["estimate"] - target)
                covered.append(effect["ci_lower"] <= target <= effect["ci_upper"])
            p = np.mean(covered)
            results.append(dict(subjects=subjects,ar=ar,missing=missing,direct=direct,
                indirect=target,omitted_history=history,repetitions=repetitions,draws=draws,
                bias=np.mean(errors),coverage=p,coverage_mcse=np.sqrt(p*(1-p)/repetitions),
                false_positive_rate=1-p if not target else None,labels=dict(labels)))
    return results


if __name__ == "__main__":
    results = run()
    print(json.dumps(results, indent=2))
    # Coarse regression bounds for these fixed fixtures only, not a
    # certificate of calibration. The deliberately misspecified case is a control.
    for row in results:
        if not row["omitted_history"]:
            assert abs(row["bias"]) < .05 and row["coverage"] >= .85
