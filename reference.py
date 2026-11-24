from __future__ import annotations

import time
from itertools import combinations

import numpy as np

from config import Config
from modeling import solve_lad
from report import Result


def exhaustive_search(cfg: Config, X, y) -> Result:
    started = time.perf_counter()
    n, p = X.shape
    sizes = [cfg.k] if cfg.cardinality == "==" else list(range(1, cfg.k + 1))
    best_mae = float("inf")
    best_beta = None
    best_columns = None
    for size in sizes:
        for columns in combinations(range(p), size):
            subset = X[:, columns]
            beta_subset = solve_lad(subset, y)
            mae = float(np.mean(np.abs(y - subset @ beta_subset)))
            if mae < best_mae:
                best_mae = mae
                best_beta = beta_subset
                best_columns = columns
    beta = np.zeros(p)
    z = np.zeros(p)
    if best_beta is not None and best_columns is not None:
        beta[list(best_columns)] = best_beta
        z[list(best_columns)] = 1.0
    return Result(
        solver="scipy/HiGHS exhaustive",
        status="optimal",
        runtime=time.perf_counter() - started,
        mae=best_mae,
        gap=0.0,
        nodes=None,
        beta=beta,
        z=z,
    )
