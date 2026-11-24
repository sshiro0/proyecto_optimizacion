from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from config import Config
from modeling import PreparedData
from report import Result


def solve(cfg: Config, prep: PreparedData, m_bounds: np.ndarray) -> Result:
    started = time.perf_counter()
    X = prep.X
    y = prep.y
    n, p = X.shape
    total = 2 * p + n
    objective = np.zeros(total)
    objective[2 * p :] = 1.0 / n
    integrality = np.zeros(total)
    integrality[p : 2 * p] = 1

    lower = np.full(total, -np.inf)
    upper = np.full(total, np.inf)
    global_m = float(np.max(m_bounds))
    lower[:p] = -global_m
    upper[:p] = global_m
    lower[p : 2 * p] = 0.0
    upper[p : 2 * p] = 1.0
    lower[2 * p :] = 0.0

    matrix = lil_matrix((2 * n + p + 1 + 2 * p, total))
    row_lower = np.full(matrix.shape[0], -np.inf)
    row_upper = np.full(matrix.shape[0], np.inf)
    row = 0
    for i in range(n):
        matrix[row, :p] = X[i]
        matrix[row, 2 * p + i] = -1.0
        row_upper[row] = y[i]
        row += 1
        matrix[row, :p] = -X[i]
        matrix[row, 2 * p + i] = -1.0
        row_upper[row] = -y[i]
        row += 1

    matrix[row, p : 2 * p] = 1.0
    row_upper[row] = float(cfg.k)
    if cfg.cardinality == "==":
        row_lower[row] = float(cfg.k)
    row += 1

    for j in range(p):
        matrix[row, j] = 1.0
        matrix[row, p + j] = -m_bounds[j]
        row_upper[row] = 0.0
        row += 1
        matrix[row, j] = -1.0
        matrix[row, p + j] = -m_bounds[j]
        row_upper[row] = 0.0
        row += 1

    answer = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix[:row].tocsr(), row_lower[:row], row_upper[:row]),
        options={"time_limit": cfg.time_limit, "mip_rel_gap": cfg.mip_gap},
    )
    elapsed = time.perf_counter() - started
    if answer.x is None:
        return Result(
            solver="scipy/HiGHS milp",
            status="failed",
            runtime=elapsed,
            error=answer.message,
        )
    return Result(
        solver="scipy/HiGHS milp",
        status="optimal" if answer.success else "limit",
        runtime=elapsed,
        mae=float(answer.fun) if answer.fun is not None else None,
        reported_mae=float(answer.fun) if answer.fun is not None else None,
        gap=getattr(answer, "mip_gap", None),
        nodes=getattr(answer, "mip_node_count", None),
        beta=answer.x[:p].copy(),
        z=answer.x[p : 2 * p].copy(),
        warnings=(
            [] if answer.success else [answer.message]
        ) + (["Big-M usado como sustituto de indicadoras"] if cfg.coupling == "indicator" else []),
    )
