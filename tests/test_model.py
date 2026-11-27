from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import linprog

import modeling
import reference
from config import Config
from data import make_dataset
from modeling import (
    check_feasibility,
    estimate_big_m,
    lad_objective,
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


def test_indicator_coupling_checks_the_global_bound():
    """Con indicadoras, la formulación solo acota beta con la caja global."""
    cfg = base_config(coupling="indicator")
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    bounds = estimate_big_m(prep, cfg)
    global_m = float(np.max(bounds))
    beta = np.zeros(cfg.p)
    beta[0] = global_m + 1.0
    z = np.zeros(cfg.p)
    z[0] = 1.0
    errors = np.abs(prep.y - prep.X @ beta)

    violations = check_feasibility(beta, z, errors, prep, cfg, bounds)

    assert violations == ["se viola la cota global de las indicadoras"]


def test_global_bound_check_leaves_the_other_branches_untouched():
    cfg = base_config(coupling="bigm")
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    bounds = estimate_big_m(prep, cfg)
    global_m = float(np.max(bounds))
    beta = np.zeros(cfg.p)
    beta[0] = global_m + 1.0
    z = np.zeros(cfg.p)
    z[0] = 1.0
    errors = np.abs(prep.y - prep.X @ beta)

    assert check_feasibility(beta, z, errors, prep, cfg, bounds) == [
        "se viola el acoplamiento Big-M"
    ]

    cfg = base_config(coupling="indicator")
    beta = np.zeros(cfg.p)
    beta[1] = 0.5
    z = np.zeros(cfg.p)
    z[0] = 1.0
    errors = np.abs(prep.y - prep.X @ beta)

    assert check_feasibility(beta, z, errors, prep, cfg, bounds) == [
        "se viola el acoplamiento por indicadoras"
    ]


class ScriptedClock:
    """Un sustituto de perf_counter que recorre una lista fija de lecturas."""

    def __init__(self, readings: list[float]) -> None:
        self.readings = list(readings)

    def __call__(self) -> float:
        if len(self.readings) > 1:
            return self.readings.pop(0)
        return self.readings[0]


def test_exhaustive_search_truncated_reports_an_upper_bound(monkeypatch):
    cfg = base_config(coupling="indicator", time_limit=10.0)
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    complete = exhaustive_search(cfg, prep.X, prep.y)
    clock = ScriptedClock([0.0, 1.0, 2.0, 11.0, 12.0])
    monkeypatch.setattr(reference, "perf_counter", clock, raising=False)

    truncated = exhaustive_search(cfg, prep.X, prep.y)

    assert truncated.status == "upper_bound"
    assert truncated.gap is None
    assert truncated.mae is not None
    assert truncated.mae >= complete.mae
    assert any("cota superior" in warning for warning in truncated.warnings)


def test_exhaustive_search_truncated_before_any_subset_has_no_mae(monkeypatch):
    cfg = base_config(time_limit=10.0)
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    clock = ScriptedClock([0.0, 11.0, 12.0])
    monkeypatch.setattr(reference, "perf_counter", clock, raising=False)

    truncated = exhaustive_search(cfg, prep.X, prep.y)

    assert truncated.status == "upper_bound"
    assert truncated.gap is None
    assert truncated.mae is None
    assert truncated.beta is None
    assert truncated.z is None


def test_exhaustive_search_that_completes_stays_optimal():
    cfg = base_config()
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)

    result = exhaustive_search(cfg, prep.X, prep.y)

    assert result.status == "optimal"
    assert result.gap == 0.0
    assert result.mae is not None
    assert result.beta is not None
    assert result.warnings == []


def test_lad_objective_matches_the_primal_value():
    cfg = base_config()
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    A = prep.X[:, :3]
    beta = solve_lad(A, prep.y)

    primal = float(np.sum(np.abs(prep.y - A @ beta)))

    assert lad_objective(A, prep.y) == pytest.approx(primal, rel=1e-9, abs=1e-9)


def test_lad_objective_matches_the_weighted_median():
    """Con una sola columna, el óptimo LAD es la mediana ponderada de y/x."""
    x = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    y = np.array([1.0, 2.2, 0.8, 3.5, 2.9, 4.1])
    A = x.reshape(-1, 1)
    ratios = y / x
    weights = np.abs(x)
    order = np.argsort(ratios)
    cumulative = np.cumsum(weights[order])
    beta = ratios[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)]

    expected = float(np.sum(np.abs(y - beta * A[:, 0])))

    assert lad_objective(A, y) == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_lad_objective_single_column_does_not_solve_an_lp(monkeypatch):
    """Una columna tiene forma cerrada, así que no debe pagar una resolución LP."""
    calls = []
    original = modeling.linprog

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(modeling, "linprog", counting)
    A = np.array([[1.0], [2.0], [3.0]])
    b = np.array([1.0, 2.0, 5.0])

    value = lad_objective(A, b)

    assert calls == []
    assert value == pytest.approx(
        float(np.sum(np.abs(b - A @ solve_lad(A, b)))), abs=1e-9
    )


def test_lad_objective_single_column_handles_zero_entries():
    """Las filas en las que la columna es cero aportan una constante, no un cociente."""
    A = np.array([[0.0], [1.0], [2.0], [0.0]])
    b = np.array([3.0, 1.0, 2.0, -4.0])

    expected = float(np.sum(np.abs(b - A @ solve_lad(A, b))))

    assert lad_objective(A, b) == pytest.approx(expected, abs=1e-9)


def test_solve_lad_matches_a_dense_reference():
    """El programa disperso debe devolver los mismos coeficientes que el denso."""
    cfg = base_config()
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    A = prep.X[:, :3]
    b = prep.y
    n, p = A.shape
    answer = linprog(
        np.concatenate((np.zeros(p), np.ones(n))),
        A_ub=np.vstack((np.hstack((A, -np.eye(n))), np.hstack((-A, -np.eye(n))))),
        b_ub=np.concatenate((b, -b)),
        bounds=[(None, None)] * p + [(0.0, None)] * n,
        method="highs",
    )
    assert answer.success

    assert solve_lad(A, b) == pytest.approx(answer.x[:p], abs=1e-9)


def test_exhaustive_search_matches_a_brute_force_primal_sweep():
    """El cribado dual debe elegir el mismo soporte que un barrido primal exhaustivo."""
    cfg = base_config(snr=25.0, seed=11)
    data = make_dataset(cfg)
    prep = prepare_data(data.X, data.y, cfg.center)
    best_mae = float("inf")
    best_columns = None
    for size in range(1, cfg.k + 1):
        for columns in combinations(range(cfg.p), size):
            subset = prep.X[:, columns]
            beta = solve_lad(subset, prep.y)
            mae = float(np.mean(np.abs(prep.y - subset @ beta)))
            if mae < best_mae:
                best_mae = mae
                best_columns = columns

    raw = exhaustive_search(cfg, prep.X, prep.y)
    result = evaluate(raw, cfg, prep, data)

    assert raw.mae == pytest.approx(best_mae, abs=1e-9)
    assert result.z_support == best_columns
