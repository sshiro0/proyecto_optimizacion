from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import solver_cplex
import solver_gurobi
import solver_scipy
from config import Config
from data import make_dataset
from modeling import check_feasibility, estimate_big_m, prepare_data
from reference import exhaustive_search
from report import Result, append_summary, evaluate, render_table, unavailable_result

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="L0 + MAE best subset selection")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--p", type=int, default=12)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--k-true", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--snr", type=float, default=5.0)
    parser.add_argument("--noise", choices=["gaussian", "laplacian"], default="gaussian")
    parser.add_argument("--correlation", type=float, default=0.0)
    parser.add_argument("--intercept", type=float, default=1.5)
    parser.add_argument("--test-size", type=int, default=0)
    parser.add_argument("--no-center", action="store_true")
    parser.add_argument("--cardinality", choices=["<=", "=="], default="<=")
    parser.add_argument("--coupling", choices=["indicator", "bigm"], default="indicator")
    parser.add_argument("--factor-m", type=float, default=10.0)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--mip-gap", type=float, default=0.0)
    parser.add_argument(
        "--solver",
        choices=["all", "gurobi", "cplex", "scipy", "reference"],
        default="all",
    )
    parser.add_argument("--docs", type=str, default="extra/docs.txt")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def run(cfg: Config, selection: str = "all", write: bool = True, docs_path: Path | None = None):
    dataset = make_dataset(cfg)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)
    m_bounds = estimate_big_m(prep, cfg)
    results: list[Result] = []
    reference: Result | None = None

    if selection in ("all", "reference"):
        reference = evaluate(exhaustive_search(cfg, prep.X, prep.y), cfg, prep, dataset)
        results.append(reference)

    if selection in ("all", "scipy"):
        results.append(evaluate(solver_scipy.solve(cfg, prep, m_bounds), cfg, prep, dataset))

    if selection in ("all", "gurobi"):
        reason = solver_gurobi.availability()
        candidate = (
            unavailable_result("Gurobi", reason)
            if reason
            else solver_gurobi.solve(cfg, prep, m_bounds)
        )
        results.append(evaluate(candidate, cfg, prep, dataset))

    if selection in ("all", "cplex"):
        reason = solver_cplex.availability()
        candidate = (
            unavailable_result("CPLEX", reason)
            if reason
            else solver_cplex.solve(cfg, prep, m_bounds)
        )
        results.append(evaluate(candidate, cfg, prep, dataset))

    for result in results:
        if result.beta is None or result.z is None:
            continue
        errors = np.abs(prep.y - prep.X @ result.beta)
        violations = check_feasibility(result.beta, result.z, errors, prep, cfg, m_bounds)
        result.warnings.extend(violations)

    if write:
        target = docs_path or (ROOT / cfg.docs_path)
        append_summary(cfg, dataset, results, target, reference)
    return results, dataset, prep


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = Config(
        n=args.n,
        p=args.p,
        k=args.k,
        k_true=args.k_true,
        seed=args.seed,
        snr=args.snr,
        noise=args.noise,
        correlation=args.correlation,
        intercept=args.intercept,
        test_size=args.test_size,
        center=not args.no_center,
        cardinality=args.cardinality,
        coupling=args.coupling,
        m_factor=args.factor_m,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        docs_path=args.docs,
        verbose=args.verbose,
    )
    docs_path = Path(args.docs)
    if not docs_path.is_absolute():
        docs_path = ROOT / docs_path
    results, _, _ = run(cfg, args.solver, not args.no_write, docs_path)
    print(render_table(results))


if __name__ == "__main__":
    main()
