from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from config import Config


@dataclass
class PreparedData:
    X: np.ndarray
    y: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    y_mean: float
    centered: bool


def prepare_data(X: np.ndarray, y: np.ndarray, center: bool) -> PreparedData:
    if center:
        means = X.mean(axis=0)
        scales = X.std(axis=0)
        scales = np.where(scales > 0, scales, 1.0)
        y_mean = float(y.mean())
        Xs = (X - means) / scales
        ys = y - y_mean
    else:
        means = np.zeros(X.shape[1])
        scales = np.ones(X.shape[1])
        y_mean = 0.0
        Xs = X.copy()
        ys = y.copy()
    return PreparedData(Xs, ys, means, scales, y_mean, center)


def recover_coefficients(
    beta_scaled: np.ndarray, prep: PreparedData, X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, float]:
    beta = beta_scaled / prep.scales
    intercept = float(np.median(y - X @ beta))
    return beta, intercept


def predict(beta_scaled: np.ndarray, prep: PreparedData, X: np.ndarray) -> np.ndarray:
    Xs = (X - prep.means) / prep.scales if prep.centered else X
    return prep.y_mean + Xs @ beta_scaled


def solve_lad(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, p = A.shape
    upper = np.hstack((A, -np.eye(n)))
    lower = np.hstack((-A, -np.eye(n)))
    constraints = np.vstack((upper, lower))
    rhs = np.concatenate((b, -b))
    objective = np.concatenate((np.zeros(p), np.ones(n)))
    bounds = [(None, None)] * p + [(0.0, None)] * n
    result = linprog(
        objective,
        A_ub=constraints,
        b_ub=rhs,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"LAD failed: {result.message}")
    return result.x[:p]


def estimate_big_m(prep: PreparedData, cfg: Config) -> np.ndarray:
    beta_lad = solve_lad(prep.X, prep.y)
    bounds = np.maximum(cfg.m_factor * np.abs(beta_lad), 1.0)
    if np.any(np.abs(beta_lad) > bounds + cfg.tolerance):
        raise RuntimeError("derived Big-M bounds are too small for the LAD solution")
    return bounds


def support_from_beta(beta: np.ndarray, tolerance: float) -> np.ndarray:
    return np.flatnonzero(np.abs(beta) > tolerance)


def check_feasibility(
    beta: np.ndarray,
    z: np.ndarray,
    errors: np.ndarray,
    prep: PreparedData,
    cfg: Config,
    m_bounds: np.ndarray,
) -> list[str]:
    violations: list[str] = []
    residuals = prep.y - prep.X @ beta
    if np.any(errors + cfg.tolerance < np.abs(residuals)):
        violations.append("MAE linearization is violated")
    cardinality = float(np.sum(z))
    limit = float(cfg.k)
    if cfg.cardinality == "==" and abs(cardinality - limit) > cfg.tolerance:
        violations.append("cardinality equality is violated")
    if cfg.cardinality == "<=" and cardinality > limit + cfg.tolerance:
        violations.append("cardinality inequality is violated")
    if cfg.coupling == "bigm" and np.any(np.abs(beta) > m_bounds * z + cfg.tolerance):
        violations.append("Big-M coupling is violated")
    if cfg.coupling == "indicator" and np.any(np.abs(beta[z < 0.5]) > cfg.tolerance):
        violations.append("indicator coupling is violated")
    return violations
