from __future__ import annotations

from itertools import combinations
from time import perf_counter

import numpy as np

from config import Config
from modeling import lad_objective, solve_lad
from report import Result

SCREENING_TOLERANCE = 1e-9


def exhaustive_search(cfg: Config, X, y) -> Result:
    """Enumera todos los subconjuntos admisibles y conserva el mejor ajuste.

    Los candidatos se ordenan por su óptimo LAD, calculado mediante el programa
    dual (véase ``modeling.lad_objective``), y los que todavía podrían ser los
    mejores se resuelven exactamente con el programa primal.

    El barrido está acotado por ``cfg.time_limit`` segundos de reloj. Cuando
    termina, el ajuste devuelto es el óptimo exacto del problema enumerado.
    Cuando se agota antes el presupuesto, el mejor ajuste encontrado hasta
    entonces se devuelve como **cota superior**: es un valor factible, pero
    nada lo certifica como óptimo, así que el resultado lleva un estado
    explícito de cota superior y una brecha desconocida en lugar de una
    afirmación de optimalidad.
    """
    started = perf_counter()
    deadline = started + cfg.time_limit
    n, p = X.shape
    sizes = [cfg.k] if cfg.cardinality == "==" else list(range(1, cfg.k + 1))

    def screen() -> tuple[dict[tuple[int, ...], float], bool]:
        """Ordena todos los subconjuntos admisibles por su óptimo LAD."""
        values: dict[tuple[int, ...], float] = {}
        for size in sizes:
            for columns in combinations(range(p), size):
                if perf_counter() >= deadline:
                    return values, False
                values[columns] = lad_objective(X[:, columns], y)
        return values, True

    values, completed = screen()

    best_value = min(values.values()) if values else float("inf")
    tolerance = max(SCREENING_TOLERANCE * abs(best_value), 1e-12)
    band = [columns for columns, value in values.items() if value <= best_value + tolerance]
    champion = min(values, key=lambda c: (values[c], len(c), c)) if values else None
    if champion is not None:
        band.remove(champion)
        band.insert(0, champion)

    best_key = None
    best_mae = float("inf")
    best_beta = None
    best_columns = None
    for position, columns in enumerate(band):
        if position > 0 and perf_counter() >= deadline:
            completed = False
            break
        subset = X[:, columns]
        beta_subset = solve_lad(subset, y)
        mae = float(np.mean(np.abs(y - subset @ beta_subset)))
        key = (mae, len(columns), columns)
        if best_key is None or key < best_key:
            best_key = key
            best_mae = mae
            best_beta = beta_subset
            best_columns = columns

    beta = None
    z = None
    mae = None
    if best_beta is not None and best_columns is not None:
        beta = np.zeros(p)
        z = np.zeros(p)
        beta[list(best_columns)] = best_beta
        z[list(best_columns)] = 1.0
        mae = float(best_mae)

    warnings: list[str] = []
    error = None
    if completed:
        status = "optimal" if mae is not None else "failed"
        gap = 0.0 if mae is not None else None
        if mae is None:
            error = "no hay ningún subconjunto admisible que evaluar"
    else:
        status = "upper_bound"
        gap = None
        warnings.append(
            "búsqueda exhaustiva truncada por el límite de tiempo: el MAE "
            "reportado es una cota superior, no un óptimo demostrado"
        )
    if mae is not None and values:
        disagreement = mae * n - best_value
        if disagreement > tolerance:
            warnings.append(
                f"el cribado dual y el ajuste primal discrepan en {disagreement:.3e}, "
                f"por encima de la tolerancia de cribado {tolerance:.3e}"
            )

    return Result(
        solver="scipy/HiGHS exhaustive",
        status=status,
        runtime=perf_counter() - started,
        mae=mae,
        gap=gap,
        nodes=None,
        beta=beta,
        z=z,
        error=error,
        warnings=warnings,
    )
