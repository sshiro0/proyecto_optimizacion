from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from modeling import predict, recover_coefficients, support_from_beta

if TYPE_CHECKING:
    from config import Config
    from datasets.base import Dataset
    from modeling import PreparedData


@dataclass
class Result:
    solver: str
    status: str
    runtime: float | None = None
    mae: float | None = None
    gap: float | None = None
    nodes: int | None = None
    beta: np.ndarray | None = None
    z: np.ndarray | None = None
    reported_mae: float | None = None
    error: str | None = None
    mae_test: float | None = None
    intercept: float | None = None
    beta_original: np.ndarray | None = None
    support: tuple[int, ...] = ()
    support_names: tuple[str, ...] = ()
    z_support: tuple[int, ...] = ()
    support_ok: bool | None = None
    beta_error: float | None = None
    warnings: list[str] = field(default_factory=list)


def unavailable_result(solver: str, reason: str) -> Result:
    return Result(solver=solver, status="unavailable", error=reason)


def evaluate(
    result: Result, cfg: Config, prep: PreparedData, dataset: Dataset
) -> Result:
    if result.beta is None:
        return result
    beta, intercept = recover_coefficients(result.beta, prep, dataset.X, dataset.y)
    result.beta_original = beta
    result.intercept = intercept
    result.mae = float(
        np.mean(np.abs(dataset.y - predict(result.beta, prep, dataset.X)))
    )
    if dataset.X_test is not None and dataset.y_test is not None:
        predictions = predict(result.beta, prep, dataset.X_test)
        result.mae_test = float(np.mean(np.abs(dataset.y_test - predictions)))
    result.support = tuple(int(i) for i in support_from_beta(beta, cfg.tolerance))
    result.support_names = tuple(dataset.feature_names[i] for i in result.support)
    if result.z is not None:
        result.z_support = tuple(int(i) for i in np.flatnonzero(result.z > 0.5))
    if dataset.support_true is not None:
        result.support_ok = set(result.support) == {
            int(i) for i in dataset.support_true
        }
    if dataset.beta_true is not None:
        result.beta_error = float(np.linalg.norm(beta - dataset.beta_true))
    if result.reported_mae is not None:
        if abs(result.reported_mae - result.mae) > cfg.tolerance:
            result.warnings.append("reported objective differs from recomputed MAE")
    if cfg.cardinality == "==" and len(result.support) > cfg.k:
        result.warnings.append("more nonzero coefficients than k")
    return result


def _fmt(value, digits: int = 5) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_table(results: list[Result]) -> str:
    header = (
        f"{'solver':<28} {'status':<14} {'t(s)':>8} {'MAE':>9} {'MAE_test':>9} "
        f"{'gap':>9} {'nodes':>7} {'support':<18} {'ok':>5} {'err_beta':>9}"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        if result.error is not None:
            lines.append(f"{result.solver:<28} {result.error[:70]}")
            continue
        support = str(result.support) if result.support else "{}"
        if result.support_ok is True:
            ok = "yes"
        elif result.support_ok is False:
            ok = "no"
        else:
            ok = "-"
        lines.append(
            f"{result.solver[:28]:<28} {result.status[:14]:<14} "
            f"{_fmt(result.runtime, 3):>8} {_fmt(result.mae):>9} "
            f"{_fmt(result.mae_test):>9} {_fmt(result.gap):>9} "
            f"{_fmt(result.nodes):>7} {support:<18} {ok:>5} "
            f"{_fmt(result.beta_error):>9}"
        )
        for warning in result.warnings:
            lines.append(f"{'':28} warning: {warning}")
    return "\n".join(lines)


def append_summary(
    cfg: Config,
    dataset: Dataset,
    results: list[Result],
    docs_path: Path,
    reference: Result | None,
) -> None:
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = dataset.provenance
    source_bits = [f"fuente={provenance.source}"]
    if provenance.url:
        source_bits.append(f"url={provenance.url}")
    if provenance.license:
        source_bits.append(f"licencia={provenance.license}")
    if provenance.sha256:
        source_bits.append(f"sha256={provenance.sha256}")

    lines = [
        "",
        "---",
        f"## Ejecución {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        f"- Dataset: {dataset.name} (n={len(dataset.X)}, p={dataset.X.shape[1]}, "
        f"target={dataset.target_name})",
        f"- Config: k={cfg.k}, cardinalidad={cfg.cardinality}, coupling={cfg.coupling}, "
        f"factor_M={cfg.m_factor}, gap={cfg.mip_gap}, tiempo_límite={cfg.time_limit}s",
        "- Procedencia: " + ", ".join(source_bits),
    ]
    if provenance.citation:
        lines.append(f"- Cita: {provenance.citation}")
    if dataset.notes:
        lines.append(f"- Notas: {dataset.notes}")
    if dataset.support_true is not None and dataset.beta_true is not None:
        lines.append(
            f"- Soporte real: {tuple(int(i) for i in dataset.support_true)}; "
            f"beta real: "
            + str(
                {
                    int(i): round(float(dataset.beta_true[i]), 4)
                    for i in dataset.support_true
                }
            )
        )
        lines.append(
            f"- Parámetros sintéticos: k_true={cfg.k_true}, seed={cfg.seed}, "
            f"snr={cfg.snr}, ruido={cfg.noise}, correlación={cfg.correlation}"
        )
    if dataset.intercept_true is not None and dataset.noise_scale is not None:
        lines.append(
            f"- Intercepto real: {dataset.intercept_true}; "
            f"sigma_ruido={dataset.noise_scale:.4f}"
        )
    lines.extend(
        [
            "",
            "### Resultados",
            "",
            "```text",
            render_table(results),
            "```",
            "",
            "### Variables",
            "",
        ]
    )
    for index, name in enumerate(dataset.feature_names):
        lines.append(f"- {index}: {name}")
    lines.extend(["", "### Coeficientes recuperados", ""])
    for result in results:
        if result.beta_original is None:
            continue
        values = {
            int(i): round(float(result.beta_original[i]), 5)
            for i in result.support
        }
        named = ", ".join(
            f"{result.support_names[position]}={values[index]}"
            for position, index in enumerate(result.support)
        )
        lines.append(
            f"- {result.solver}: intercepto={_fmt(result.intercept)}, beta={{{named}}}"
        )
    lines.extend(["", "### Comparación", ""])
    solved = [r for r in results if r.error is None and r.mae is not None]
    if reference is not None and reference.mae is not None:
        for result in solved:
            delta = result.mae - reference.mae
            agreement = (
                "sí" if result.support == reference.support else "no"
            )
            lines.append(
                f"- {result.solver}: ΔMAE vs exhaustivo={delta:+.2e}, "
                f"soporte coincide={agreement}"
            )
    for result in solved:
        for warning in result.warnings:
            lines.append(f"- {result.solver}: {warning}")
    lines.append("")
    with docs_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
