from __future__ import annotations

import numpy as np

from config import Config
from modeling import PreparedData
from report import Result

try:
    from docplex.mp.model import Model
except ImportError:
    Model = None


def availability() -> str | None:
    if Model is None:
        return "docplex no instalado"
    return None


def solve(cfg: Config, prep: PreparedData, m_bounds: np.ndarray) -> Result:
    reason = availability()
    if reason is not None:
        return Result(solver="CPLEX", status="unavailable", error=reason)
    X = prep.X
    y = prep.y
    n, p = X.shape
    global_m = float(np.max(m_bounds))
    model = Model(name="l0_mae")
    try:
        model.parameters.mip.tolerances.mipgap = cfg.mip_gap
        model.set_time_limit(cfg.time_limit)

        beta = [
            model.continuous_var(lb=-global_m, ub=global_m, name=f"beta_{j}")
            for j in range(p)
        ]
        z = [model.binary_var(name=f"z_{j}") for j in range(p)]
        errors = [model.continuous_var(lb=0.0, name=f"e_{i}") for i in range(n)]

        if cfg.cardinality == "==":
            model.add_constraint(model.sum(z) == cfg.k)
        else:
            model.add_constraint(model.sum(z) <= cfg.k)

        for i in range(n):
            prediction = model.sum(X[i, j] * beta[j] for j in range(p))
            model.add_constraint(errors[i] >= y[i] - prediction)
            model.add_constraint(errors[i] >= prediction - y[i])

        for j in range(p):
            if cfg.coupling == "indicator":
                model.add_indicator(z[j], beta[j] == 0, active_value=0)
            else:
                model.add_constraint(beta[j] <= m_bounds[j] * z[j])
                model.add_constraint(-beta[j] <= m_bounds[j] * z[j])

        model.minimize(model.sum(errors) / n)
        solution = model.solve(log_output=cfg.verbose)
        details = model.solve_details
        status = str(details.status) if details is not None else "unknown"
        if solution is None:
            return Result(solver="CPLEX", status=status, runtime=getattr(details, "time", None))
        return Result(
            solver="CPLEX",
            status=status,
            runtime=getattr(details, "time", None),
            mae=solution.objective_value,
            reported_mae=solution.objective_value,
            gap=getattr(details, "mip_relative_gap", None),
            nodes=getattr(details, "nb_nodes_processed", None),
            beta=np.array([solution.get_value(variable) for variable in beta]),
            z=np.array([solution.get_value(variable) for variable in z]),
        )
    except Exception as exc:
        return Result(solver="CPLEX", status="error", error=str(exc))
    finally:
        model.end()
