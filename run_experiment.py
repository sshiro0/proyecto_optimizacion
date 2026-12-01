from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import datasets
import solver_cplex
import solver_gurobi
import solver_scipy
from config import Config
from modeling import check_feasibility, estimate_big_m, prepare_data
from reference import exhaustive_search
from report import Result, append_summary, evaluate, render_table, unavailable_result

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Selección del mejor subconjunto con L0 + MAE"
    )
    parser.add_argument(
        "--dataset",
        choices=datasets.list_datasets(),
        default="synthetic",
        help="origen de las instancias para el benchmark",
    )
    parser.add_argument(
        "--dataset-args",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "opción extra para el dataset seleccionado, repetible "
            "(p. ej. interactions=true para diabetes)"
        ),
    )
    parser.add_argument(
        "--n", type=int, default=40, help="observaciones (solo sintético)"
    )
    parser.add_argument("--p", type=int, default=12, help="variables (solo sintético)")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument(
        "--k-true",
        type=int,
        default=3,
        help="tamaño real del soporte (solo sintético)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--snr",
        type=float,
        default=5.0,
        help="relación señal-ruido (solo sintético)",
    )
    parser.add_argument(
        "--noise",
        choices=["gaussian", "laplacian"],
        default="gaussian",
        help="distribución del ruido (solo sintético)",
    )
    parser.add_argument(
        "--correlation",
        type=float,
        default=0.0,
        help="correlación entre variables (solo sintético)",
    )
    parser.add_argument(
        "--intercept",
        type=float,
        default=1.5,
        help="intercepto de la respuesta (solo sintético)",
    )
    parser.add_argument("--test-size", type=int, default=0)
    parser.add_argument("--no-center", action="store_true")
    parser.add_argument("--cardinality", choices=["<=", "=="], default="<=")
    parser.add_argument("--coupling", choices=["indicator", "bigm"], default="indicator")
    parser.add_argument("--factor-m", type=float, default=10.0)
    parser.add_argument("--time-limit", type=float, default=600.0)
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


def _synthetic_options(cfg: Config) -> dict[str, object]:
    """Opciones del generador que el provider sintético toma de la configuración."""
    return {
        "n": cfg.n,
        "p": cfg.p,
        "k_true": cfg.k_true,
        "snr": cfg.snr,
        "noise": cfg.noise,
        "correlation": cfg.correlation,
        "intercept": cfg.intercept,
    }


def _check_dataset_size(cfg: Config, dataset: datasets.Dataset) -> None:
    """Valida los límites del solver contra la instancia cargada."""
    features = dataset.X.shape[1]
    if cfg.k > features:
        raise ValueError(
            f"k={cfg.k} supera las {features} variables del dataset {cfg.dataset!r}"
        )
    if not 0 <= cfg.test_size < len(dataset.X) - 1:
        raise ValueError(
            f"test_size debe estar en [0, {len(dataset.X) - 2}], "
            f"se obtuvo {cfg.test_size}"
        )


def parse_dataset_args(pairs: list[str]) -> dict[str, object]:
    """Parsea las opciones de dataset ``key=value`` repetibles."""
    parsed: dict[str, object] = {}
    for pair in pairs:
        key, separator, raw = pair.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"--dataset-args espera key=value, se obtuvo {pair!r}")
        parsed[key.strip()] = _coerce(raw.strip())
    return parsed


def _coerce(raw: str) -> object:
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            continue
    return raw


def run(
    cfg: Config,
    selection: str = "all",
    write: bool = True,
    docs_path: Path | None = None,
    dataset_args: dict[str, object] | None = None,
):
    options = dict(dataset_args or {})
    if cfg.dataset == "synthetic":
        options = {**_synthetic_options(cfg), **options}
    dataset = datasets.load(
        cfg.dataset, seed=cfg.seed, test_size=cfg.test_size, **options
    )
    _check_dataset_size(cfg, dataset)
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
        dataset=args.dataset,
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
    dataset_args = parse_dataset_args(args.dataset_args)
    results, _, _ = run(
        cfg, args.solver, not args.no_write, docs_path, dataset_args
    )
    print(render_table(results))


if __name__ == "__main__":
    main()
