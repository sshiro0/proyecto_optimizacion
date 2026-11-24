from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from config import Config
from data import make_dataset
from modeling import (
    check_feasibility,
    estimate_big_m,
    prepare_data,
    solve_lad,
)
from reference import exhaustive_search
from report import evaluate
from solver_scipy import solve as solve_milp


def base_config(**overrides):
    values = dict(
        n=26,
        p=6,
        k=2,
        k_true=2,
        seed=3,
        snr=15.0,
        time_limit=30.0,
    )
    values.update(overrides)
    return Config(**values)


def test_dataset_is_reproducible():
    cfg = base_config(seed=7)
    first = make_dataset(cfg)
    second = make_dataset(cfg)
    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.y, second.y)
    assert set(first.support_true.tolist()) == set(np.flatnonzero(first.beta_true).tolist())
    assert first.X.shape == (cfg.n, cfg.p)


def test_mae_linearization_is_exact():
    data = make_dataset(base_config())
    n, p = data.X.shape
    upper = np.hstack((data.X, -np.eye(n)))
    lower = np.hstack((-data.X, -np.eye(n)))
    answer = linprog(
        np.concatenate((np.zeros(p), np.ones(n))),
        A_ub=np.vstack((upper, lower)),
        b_ub=np.concatenate((data.y, -data.y)),
        bounds=[(None, None)] * p + [(0, None)] * n,
        method="highs",
    )
    assert answer.success
    beta = answer.x[:p]
    errors = answer.x[p:]
    assert np.allclose(errors, np.abs(data.y - data.X @ beta), atol=1e-6)


def test_scaling_and_m_bounds():
    cfg = base_config()
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, True)
    assert np.allclose(prep.means + prep.X * prep.scales, data.X)
    assert np.allclose(prep.y_mean + prep.y, data.y)
    bounds = estimate_big_m(prep, cfg)
    assert np.all(bounds > 0)
    assert np.all(np.abs(solve_lad(prep.X, prep.y)) <= bounds + cfg.tolerance)


def test_exhaustive_search_recovers_true_support():
    cfg = base_config(snr=25.0, seed=11)
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    result = evaluate(exhaustive_search(cfg, prep.X, prep.y), cfg, prep, data)
    assert result.support_ok is True
    assert result.beta_error is not None and result.beta_error < 0.2


@pytest.mark.parametrize("coupling", ["indicator", "bigm"])
def test_milp_matches_exhaustive(coupling):
    cfg = base_config(coupling=coupling)
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    bounds = estimate_big_m(prep, cfg)
    reference = evaluate(exhaustive_search(cfg, prep.X, prep.y), cfg, prep, data)
    solution = solve_milp(cfg, prep, bounds)
    assert solution.error is None
    result = evaluate(solution, cfg, prep, data)
    assert result.mae is not None and reference.mae is not None
    assert result.mae == pytest.approx(reference.mae, abs=1e-5)
    assert result.support == reference.support
    errors = np.abs(prep.y - prep.X @ result.beta)
    assert check_feasibility(result.beta, result.z, errors, prep, cfg, bounds) == []


def test_milp_with_cardinality_equality():
    cfg = base_config(cardinality="==")
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    bounds = estimate_big_m(prep, cfg)
    result = evaluate(solve_milp(cfg, prep, bounds), cfg, prep, data)
    assert len(result.z_support) == cfg.k
    assert len(result.support) <= cfg.k
