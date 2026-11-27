"""Pruebas del provider de diabetes, ejecutadas contra los archivos reales."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from datasets.base import DatasetError
from datasets.diabetes import (
    FEATURE_NAMES,
    TARGET_NAME,
    DiabetesProvider,
    interaction_feature_names,
    make_diabetes,
)
from datasets.sources import (
    DATA_DIR,
    MANIFEST_NAME,
    SourceError,
    VendoredFile,
    expected_sha256,
)

RAW_FILENAME = "diabetes_data_raw.csv.gz"
TARGET_FILENAME = "diabetes_target.csv.gz"

EXPECTED_FEATURES = (
    "age",
    "sex",
    "bmi",
    "bp",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
)


@pytest.fixture
def provider() -> DiabetesProvider:
    return DiabetesProvider()


def test_provider_metadata(provider: DiabetesProvider) -> None:
    assert provider.name == "diabetes"
    assert provider.description
    assert "\n" not in provider.description


def test_load_produces_the_documented_shapes(provider: DiabetesProvider) -> None:
    dataset = provider.load()

    assert dataset.X.shape == (442, 10)
    assert dataset.y.shape == (442,)
    assert dataset.name == "diabetes"
    assert dataset.target_name == TARGET_NAME


def test_load_with_interactions_produces_55_columns(
    provider: DiabetesProvider,
) -> None:
    dataset = provider.load(interactions=True)

    assert dataset.X.shape == (442, 55)
    assert dataset.y.shape == (442,)
    assert len(dataset.feature_names) == 55


def test_features_and_target_are_finite(provider: DiabetesProvider) -> None:
    dataset = provider.load()

    assert np.all(np.isfinite(dataset.X))
    assert np.all(np.isfinite(dataset.y))


def test_two_consecutive_loads_are_identical(provider: DiabetesProvider) -> None:
    first = provider.load()
    second = provider.load()

    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.y, second.y)


def test_feature_names_align_with_the_columns(provider: DiabetesProvider) -> None:
    dataset = provider.load()

    assert len(dataset.feature_names) == dataset.X.shape[1]
    assert dataset.feature_names == EXPECTED_FEATURES
    assert dataset.feature_names == FEATURE_NAMES


def test_interaction_names_follow_the_documented_order(
    provider: DiabetesProvider,
) -> None:
    dataset = provider.load(interactions=True)
    names = dataset.feature_names

    assert len(names) == dataset.X.shape[1]
    assert names[: len(EXPECTED_FEATURES)] == EXPECTED_FEATURES
    assert names[len(EXPECTED_FEATURES) :] == interaction_feature_names(
        EXPECTED_FEATURES
    )
    assert names[len(EXPECTED_FEATURES)] == "age_x_sex"
    assert names[-1] == "s5_x_s6"


def test_interaction_columns_are_pairwise_products(provider: DiabetesProvider) -> None:
    plain = provider.load()
    dataset = provider.load(interactions=True)

    p = len(EXPECTED_FEATURES)
    for offset, (i, j) in enumerate(
        (i, j) for i in range(p) for j in range(i + 1, p)
    ):
        column = p + offset
        assert np.allclose(dataset.X[:, column], plain.X[:, i] * plain.X[:, j])


def test_target_is_not_constant(provider: DiabetesProvider) -> None:
    dataset = provider.load()

    assert float(np.std(dataset.y)) > 0.0
    assert len(set(dataset.y.tolist())) > 1


def test_target_matches_the_vendored_target_file(provider: DiabetesProvider) -> None:
    dataset = provider.load()
    rows = VendoredFile(TARGET_FILENAME).read_rows(delimiter=None)
    expected = np.array([float(row[0]) for row in rows], dtype=float)

    assert np.array_equal(dataset.y, expected)
    assert float(dataset.y.min()) >= 25.0
    assert float(dataset.y.max()) <= 346.0


def test_dataset_has_no_ground_truth(provider: DiabetesProvider) -> None:
    dataset = provider.load()

    assert dataset.has_ground_truth is False
    assert dataset.beta_true is None
    assert dataset.support_true is None
    assert dataset.intercept_true is None
    assert dataset.noise_scale is None


def test_provenance_digest_matches_the_manifest(provider: DiabetesProvider) -> None:
    dataset = provider.load()

    assert dataset.provenance.sha256 == expected_sha256(RAW_FILENAME)
    assert dataset.provenance.source == "scikit-learn"
    assert "diabetes_data_raw.csv.gz" in dataset.provenance.url


def test_split_is_deterministic_and_shaped(provider: DiabetesProvider) -> None:
    first = provider.load(seed=3, test_size=50)
    second = provider.load(seed=3, test_size=50)

    assert first.X.shape == (392, 10)
    assert first.y.shape == (392,)
    assert first.X_test is not None and first.X_test.shape == (50, 10)
    assert first.y_test is not None and first.y_test.shape == (50,)
    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.X_test, second.X_test)


def test_unknown_option_is_rejected(provider: DiabetesProvider) -> None:
    with pytest.raises(DatasetError):
        provider.load(nonsense=True)


def test_make_diabetes_matches_the_provider(provider: DiabetesProvider) -> None:
    from_provider = provider.load(interactions=True)
    from_function = make_diabetes(interactions=True)

    assert np.array_equal(from_provider.X, from_function.X)
    assert np.array_equal(from_provider.y, from_function.y)
    assert from_provider.feature_names == from_function.feature_names


def test_corrupt_vendored_file_is_rejected(tmp_path) -> None:
    shutil.copy2(DATA_DIR / RAW_FILENAME, tmp_path / RAW_FILENAME)
    (tmp_path / MANIFEST_NAME).write_text(
        f"{'0' * 64}  {RAW_FILENAME}\n", encoding="utf-8"
    )

    with pytest.raises(SourceError):
        VendoredFile(RAW_FILENAME, directory=tmp_path).read_rows(delimiter=None)
