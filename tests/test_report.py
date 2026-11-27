from __future__ import annotations

import numpy as np

from config import Config
from datasets.base import Dataset, Provenance
from modeling import prepare_data
from report import Result, append_summary, evaluate, render_table

PROVENANCE = Provenance(
    source="demo",
    url="https://example.invalid/demo.csv",
    license="CC0-1.0",
    sha256="a" * 64,
    citation="Demo citation",
)


def build_dataset(with_ground_truth: bool) -> Dataset:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = X @ np.array([1.0, 0.0, -2.0, 0.0]) + 0.1
    kwargs = {}
    if with_ground_truth:
        kwargs["beta_true"] = np.array([1.0, 0.0, -2.0, 0.0])
        kwargs["support_true"] = np.array([0, 2])
        kwargs["intercept_true"] = 0.1
        kwargs["noise_scale"] = 0.5
    return Dataset(
        X=X,
        y=y,
        name="demo",
        feature_names=("edad", "sexo", "bmi", "bp"),
        target_name="y",
        provenance=PROVENANCE,
        notes="instancia de prueba",
        **kwargs,
    )


def build_result() -> Result:
    beta = np.zeros(4)
    beta[0] = 1.0
    beta[2] = -2.0
    return Result(
        solver="demo/mip",
        status="optimal",
        runtime=0.1,
        mae=0.05,
        beta=beta,
        z=np.array([1.0, 0.0, 1.0, 0.0]),
    )


def base_config() -> Config:
    return Config(n=30, p=4, k=2, k_true=2, seed=0, snr=10.0)


def test_evaluate_marks_support_unknown_without_ground_truth() -> None:
    cfg = base_config()
    dataset = build_dataset(with_ground_truth=False)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)

    result = evaluate(build_result(), cfg, prep, dataset)

    assert result.support == (0, 2)
    assert result.support_names == ("edad", "bmi")
    assert result.support_ok is None
    assert result.beta_error is None


def test_evaluate_compares_support_with_ground_truth() -> None:
    cfg = base_config()
    dataset = build_dataset(with_ground_truth=True)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)

    result = evaluate(build_result(), cfg, prep, dataset)

    assert result.support_ok is True
    assert result.beta_error is not None
    assert result.support_names == ("edad", "bmi")


def test_render_table_shows_the_variable_names_of_the_support() -> None:
    cfg = base_config()
    dataset = build_dataset(with_ground_truth=False)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)
    result = evaluate(build_result(), cfg, prep, dataset)

    table = render_table([result])
    row = table.splitlines()[2]

    assert "edad, bmi" in row
    assert "(0, 2)" not in row


def test_render_table_truncates_a_long_support_keeping_the_alignment() -> None:
    result = Result(
        solver="demo/mip",
        status="optimal",
        mae=1.0,
        support=(0, 1, 2),
        support_names=(
            "variable_with_a_very_long_name",
            "another_long_name",
            "a_third_long_name",
        ),
    )

    lines = render_table([result]).splitlines()

    assert len(lines[2]) == len(lines[0])
    assert "…" in lines[2]


def test_render_table_marks_unknown_support_with_dash() -> None:
    cfg = base_config()
    dataset = build_dataset(with_ground_truth=False)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)
    result = evaluate(build_result(), cfg, prep, dataset)

    table = render_table([result])
    lines = table.splitlines()
    header = lines[0]
    row = lines[2]

    assert "demo/mip" in row
    ok_column = header.index("ok")
    assert row[ok_column : ok_column + 2].strip() == "-"
    error_column = header.index("err_beta")
    assert row[error_column:].strip() == "-"


def test_append_summary_omits_ground_truth_without_ground_truth(tmp_path) -> None:
    cfg = base_config()
    dataset = build_dataset(with_ground_truth=False)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)
    result = evaluate(build_result(), cfg, prep, dataset)
    target = tmp_path / "docs.txt"

    append_summary(cfg, dataset, [result], target, None)
    text = target.read_text(encoding="utf-8")

    assert "Soporte real" not in text
    assert "Intercepto real" not in text
    assert "Procedencia" in text
    assert "sha256=" + "a" * 64 in text
    assert "Demo citation" in text
    assert "- 0: edad" in text
    assert "edad=" in text


def test_append_summary_reports_ground_truth_when_available(tmp_path) -> None:
    cfg = base_config()
    dataset = build_dataset(with_ground_truth=True)
    prep = prepare_data(dataset.X, dataset.y, cfg.center)
    result = evaluate(build_result(), cfg, prep, dataset)
    target = tmp_path / "docs.txt"

    append_summary(cfg, dataset, [result], target, None)
    text = target.read_text(encoding="utf-8")

    assert "Soporte real" in text
    assert "Intercepto real" in text
    assert "Parámetros sintéticos" in text
