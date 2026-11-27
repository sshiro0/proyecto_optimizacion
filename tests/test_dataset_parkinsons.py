from __future__ import annotations

import numpy as np
import pytest

from datasets.base import Dataset, DatasetError
from datasets.parkinsons import FEATURE_NAMES, ParkinsonsProvider
from datasets.sources import (
    MANIFEST_NAME,
    SourceError,
    VendoredFile,
    expected_sha256,
)

FILENAME = "parkinsons_telemonitoring.csv"

EXPECTED_FEATURE_NAMES = (
    "age",
    "sex",
    "test_time",
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
)


@pytest.fixture(scope="module")
def provider() -> ParkinsonsProvider:
    return ParkinsonsProvider()


@pytest.fixture(scope="module")
def dataset(provider: ParkinsonsProvider) -> Dataset:
    return provider.load()


def test_provider_metadata(provider: ParkinsonsProvider) -> None:
    assert provider.name == "parkinsons"
    assert provider.description
    assert "\n" not in provider.description


def test_load_shapes(dataset: Dataset) -> None:
    assert dataset.X.shape == (5875, 19)
    assert dataset.y.shape == (5875,)
    assert dataset.name == "parkinsons"
    assert dataset.target_name == "motor_UPDRS"


def test_feature_names_are_exactly_the_documented_ones(dataset: Dataset) -> None:
    assert dataset.feature_names == EXPECTED_FEATURE_NAMES
    assert dataset.feature_names == FEATURE_NAMES
    assert len(dataset.feature_names) == dataset.X.shape[1]


def test_subject_and_other_response_are_not_features(dataset: Dataset) -> None:
    assert "subject#" not in dataset.feature_names
    assert "total_UPDRS" not in dataset.feature_names
    assert "motor_UPDRS" not in dataset.feature_names


def test_alternative_target(provider: ParkinsonsProvider) -> None:
    motor = provider.load(target="motor_UPDRS")
    total = provider.load(target="total_UPDRS")

    assert total.target_name == "total_UPDRS"
    assert total.feature_names == motor.feature_names
    assert total.X.shape == motor.X.shape
    assert total.y.shape == motor.y.shape
    assert not np.array_equal(total.y, motor.y)


def test_alternative_target_keeps_the_other_response_out(
    provider: ParkinsonsProvider,
) -> None:
    total = provider.load(target="total_UPDRS")

    assert "motor_UPDRS" not in total.feature_names
    assert "total_UPDRS" not in total.feature_names


@pytest.mark.parametrize(
    "target", ["", "motor_updrs", "total", "subject#", "Jitter(%)"]
)
def test_invalid_target_raises(provider: ParkinsonsProvider, target: str) -> None:
    with pytest.raises(DatasetError):
        provider.load(target=target)


def test_unknown_option_raises(provider: ParkinsonsProvider) -> None:
    with pytest.raises(DatasetError):
        provider.load(interactions=True)


def test_no_missing_or_infinite_values(dataset: Dataset) -> None:
    assert np.all(np.isfinite(dataset.X))
    assert np.all(np.isfinite(dataset.y))


def test_two_loads_produce_identical_arrays(provider: ParkinsonsProvider) -> None:
    first = provider.load()
    second = provider.load()

    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.y, second.y)


def test_target_is_not_constant(dataset: Dataset) -> None:
    assert np.unique(dataset.y).size > 1
    assert float(dataset.y.min()) < float(dataset.y.max())


def test_dataset_has_no_ground_truth(dataset: Dataset) -> None:
    assert dataset.has_ground_truth is False
    assert dataset.beta_true is None
    assert dataset.support_true is None
    assert dataset.intercept_true is None
    assert dataset.noise_scale is None


def test_provenance_records_the_vendored_digest(dataset: Dataset) -> None:
    provenance = dataset.provenance

    assert provenance.sha256 == expected_sha256(FILENAME)
    assert provenance.source == "UCI ML Repository"
    assert provenance.url.endswith("parkinsons+telemonitoring.zip")
    assert provenance.license == "CC BY 4.0"
    assert provenance.citation


def test_train_test_split(provider: ParkinsonsProvider) -> None:
    dataset = provider.load(test_size=100, seed=3)

    assert dataset.X.shape == (5775, 19)
    assert dataset.y.shape == (5775,)
    assert dataset.X_test is not None and dataset.X_test.shape == (100, 19)
    assert dataset.y_test is not None and dataset.y_test.shape == (100,)


def test_without_test_size_everything_stays_in_the_train_set(
    provider: ParkinsonsProvider,
) -> None:
    dataset = provider.load()

    assert dataset.X_test is None
    assert dataset.y_test is None


def test_corrupt_vendored_file_raises_source_error(tmp_path) -> None:
    payload = VendoredFile(FILENAME).read_bytes()
    (tmp_path / FILENAME).write_bytes(payload)
    (tmp_path / MANIFEST_NAME).write_text(f"{'0' * 64}  {FILENAME}\n", encoding="utf-8")

    with pytest.raises(SourceError):
        VendoredFile(FILENAME, directory=tmp_path).read_csv()
