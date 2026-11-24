from __future__ import annotations

import numpy as np

from config import Config
from modeling import PreparedData
from report import Result

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None
    GRB = None


def availability() -> str | None:
    if gp is None:
        return "gurobipy no instalado"
    return None


def _status_name(status: int) -> str:
    if status == GRB.OPTIMAL:
        return "optimal"
    if status == GRB.TIME_LIMIT:
        return "time_limit"
    if status == GRB.INFEASIBLE:
        return "infeasible"
    if status == GRB.UNBOUNDED:
        return "unbounded"
    return f"status_{status}"


def solve(cfg: Config, prep: PreparedData, m_bounds: np.ndarray) -> Result:
    reason = availability()
    if reason is not None:
        return Result(solver="Gurobi", status="unavailable", error=reason)
    X = prep.X
    y = prep.y
    n, p = X.shape
    global_m = float(np.max(m_bounds))
    try:
        model = gp.Model("l0_mae")
        model.setParam("OutputFlag", 1 if cfg.verbose else 0)
        model.setParam("TimeLimit", cfg.time_limit)
        model.setParam("MIPGap", cfg.mip_gap)

        beta = [
            model.addVar(lb=-global_m, ub=global_m, name=f"beta_{j}")
            for j in range(p)
        ]
        z = [model.addVar(vtype=GRB.BINARY, name=f"z_{j}") for j in range(p)]
        errors = [model.addVar(lb=0.0, name=f"e_{i}") for i in range(n)]

        if cfg.cardinality == "==":
            model.addConstr(gp.quicksum(z) == cfg.k)
        else:
            model.addConstr(gp.quicksum(z) <= cfg.k)

        for i in range(n):
            prediction = gp.quicksum(X[i, j] * beta[j] for j in range(p))
            model.addConstr(errors[i] >= y[i] - prediction)
            model.addConstr(errors[i] >= prediction - y[i])

        for j in range(p):
            if cfg.coupling == "indicator":
                model.addGenConstrIndicator(z[j], False, beta[j], GRB.EQUAL, 0.0)
            else:
                model.addConstr(beta[j] <= m_bounds[j] * z[j])
                model.addConstr(-beta[j] <= m_bounds[j] * z[j])

        model.setObjective(gp.quicksum(errors) / n, GRB.MINIMIZE)
        model.optimize()

        status = _status_name(model.Status)
        if model.SolCount == 0:
            return Result(solver="Gurobi", status=status, runtime=model.Runtime)
        result = Result(
            solver="Gurobi",
            status=status,
            runtime=model.Runtime,
            mae=model.ObjVal,
            reported_mae=model.ObjVal,
            gap=model.MIPGap,
            nodes=float(model.NodeCount),
            beta=np.array([variable.X for variable in beta]),
            z=np.array([variable.X for variable in z]),
        )
        model.dispose()
        return result
    except gp.GurobiError as exc:
        return Result(solver="Gurobi", status="error", error=str(exc))
