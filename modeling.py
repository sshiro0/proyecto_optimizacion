from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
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
    """Ajuste por desviaciones absolutas mínimas de ``b`` sobre ``A``.

    El programa es la forma epígrafe de la pérdida L1,

        minimizar  sum(t)  sujeto a  b - A beta <= t,  A beta - b <= t,  t >= 0,

    y se construye sobre matrices dispersas. La forma densa de su matriz de
    restricciones es ``2n x (p+n)`` y está formada casi enteramente por el
    bloque identidad, así que con ``n=5875`` reserva gigabytes para guardar
    ceros.
    """
    n, p = A.shape
    identity = sparse.identity(n, format="csr")
    upper = sparse.hstack([sparse.csr_matrix(A), -identity], format="csr")
    lower = sparse.hstack([-sparse.csr_matrix(A), -identity], format="csr")
    constraints = sparse.vstack([upper, lower], format="csr")
    objective = np.concatenate((np.zeros(p), np.ones(n)))
    bounds = [(None, None)] * p + [(0.0, None)] * n
    result = linprog(
        objective,
        A_ub=constraints,
        b_ub=np.concatenate((b, -b)),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"LAD falló: {result.message}")
    return result.x[:p]


def lad_objective_single_column(A: np.ndarray, b: np.ndarray) -> float:
    """El óptimo LAD de una sola columna, en forma cerrada.

    Para las filas en las que la columna no es cero, ``sum |y_i - x_i beta|`` es
    un problema de mediana ponderada en ``y_i / x_i`` con pesos ``|x_i|``. Las
    filas en las que la columna es cero aportan la constante ``|y_i|``, sea cual
    sea el coeficiente.
    """
    x = A[:, 0]
    nonzero = x != 0.0
    constant = float(np.sum(np.abs(b[~nonzero])))
    if not np.any(nonzero):
        return constant
    ratios = b[nonzero] / x[nonzero]
    weights = np.abs(x[nonzero])
    order = np.argsort(ratios)
    cumulative = np.cumsum(weights[order])
    beta = ratios[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)]
    return constant + float(np.sum(weights * np.abs(ratios - beta)))


def lad_objective(A: np.ndarray, b: np.ndarray) -> float:
    """El óptimo LAD sobre ``A``: la menor suma de desviaciones absolutas posible.

    Se calcula mediante el dual del programa epígrafe,

        min ||b - A beta||_1  =  max { b' u : A' u = 0, -1 <= u <= 1 },

    que lleva ``p`` filas en lugar de las ``2n`` del primal y una variable por
    observación en lugar de ``p+n``, y por tanto es mucho más barato de
    resolver. Una sola columna tiene forma cerrada y nunca llega al solver.
    El valor es el óptimo primal, es decir ``n`` veces el MAE; los coeficientes
    siguen viniendo de ``solve_lad``.
    """
    n, p = A.shape
    if p == 1:
        return lad_objective_single_column(A, b)
    result = linprog(
        -b,
        A_eq=sparse.csr_matrix(A.T),
        b_eq=np.zeros(p),
        bounds=[(-1.0, 1.0)] * n,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"el dual LAD falló: {result.message}")
    return float(-result.fun)


def estimate_big_m(prep: PreparedData, cfg: Config) -> np.ndarray:
    beta_lad = solve_lad(prep.X, prep.y)
    bounds = np.maximum(cfg.m_factor * np.abs(beta_lad), 1.0)
    if np.any(np.abs(beta_lad) > bounds + cfg.tolerance):
        raise RuntimeError(
            "las cotas Big-M derivadas son demasiado pequeñas para la solución LAD"
        )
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
    """Informa de cada restricción que la solución incumple.

    Cada acoplamiento se comprueba contra las filas que impone su propia
    formulación. ``bigm`` acota cada coeficiente por ``m_bounds[j] * z[j]``;
    ``indicator`` elimina esas filas por variable y conserva solo la caja
    global ``|beta[j]| <= max(m_bounds)`` que todos los solvers imponen a las
    variables, de modo que ahí es esa caja lo que hay que verificar.
    """
    violations: list[str] = []
    residuals = prep.y - prep.X @ beta
    if np.any(errors + cfg.tolerance < np.abs(residuals)):
        violations.append("se viola la linearización del MAE")
    cardinality = float(np.sum(z))
    limit = float(cfg.k)
    if cfg.cardinality == "==" and abs(cardinality - limit) > cfg.tolerance:
        violations.append("se viola la igualdad de cardinalidad")
    if cfg.cardinality == "<=" and cardinality > limit + cfg.tolerance:
        violations.append("se viola la desigualdad de cardinalidad")
    if cfg.coupling == "bigm" and np.any(np.abs(beta) > m_bounds * z + cfg.tolerance):
        violations.append("se viola el acoplamiento Big-M")
    if cfg.coupling == "indicator" and np.any(
        np.abs(beta) > np.max(m_bounds) + cfg.tolerance
    ):
        violations.append("se viola la cota global de las indicadoras")
    if cfg.coupling == "indicator" and np.any(np.abs(beta[z < 0.5]) > cfg.tolerance):
        violations.append("se viola el acoplamiento por indicadoras")
    return violations
