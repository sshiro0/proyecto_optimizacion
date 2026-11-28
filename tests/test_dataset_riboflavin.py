"""Tests del provider de riboflavin, contra el archivo almacenado real."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from datasets.base import DatasetError
from datasets.riboflavin import (
    EXPECTED_FEATURES,
    EXPECTED_OBSERVATIONS,
    TARGET,
    RiboflavinProvider,
)
from datasets.sources import (
    DATA_DIR,
    MANIFEST_NAME,
    SourceError,
    VendoredFile,
    expected_sha256,
)

FILE_NAME = "riboflavin.csv.gz"


@pytest.fixture
def dataset():
    return RiboflavinProvider().load()


def test_provider_metadata() -> None:
    provider = RiboflavinProvider()
    assert provider.name == "riboflavin"
    assert isinstance(provider.description, str)
    assert provider.description.strip()
    assert "\n" not in provider.description


def test_dataset_shapes(dataset) -> None:
    assert dataset.X.shape == (EXPECTED_OBSERVATIONS, EXPECTED_FEATURES)
    assert dataset.y.shape == (EXPECTED_OBSERVATIONS,)
    assert dataset.name == "riboflavin"
    assert dataset.target_name == TARGET
    assert dataset.X.dtype == float
    assert dataset.y.dtype == float


def test_feature_names_are_the_gene_columns(dataset) -> None:
    header, _ = VendoredFile(FILE_NAME).read_csv()
    assert dataset.feature_names == tuple(header[1:])
    assert len(dataset.feature_names) == dataset.X.shape[1]
    assert TARGET == "y"
    assert len(set(dataset.feature_names)) == len(dataset.feature_names)


def test_values_are_finite(dataset) -> None:
    assert np.all(np.isfinite(dataset.X))
    assert np.all(np.isfinite(dataset.y))
    assert not np.isnan(dataset.X).any()
    assert not np.isinf(dataset.X).any()


def test_two_consecutive_loads_are_identical() -> None:
    first = RiboflavinProvider().load()
    second = RiboflavinProvider().load()
    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.y, second.y)


def test_target_is_not_constant(dataset) -> None:
    assert float(np.ptp(dataset.y)) > 0.0
    assert len(set(dataset.y.tolist())) > 1


def test_dataset_has_no_ground_truth(dataset) -> None:
    assert dataset.has_ground_truth is False
    assert dataset.beta_true is None
    assert dataset.support_true is None
    assert dataset.intercept_true is None
    assert dataset.noise_scale is None


def test_provenance_records_the_manifest_digest(dataset) -> None:
    assert dataset.provenance.sha256 == expected_sha256(FILE_NAME)
    assert dataset.provenance.source == "hdi (R package)"
    assert "hdi" in dataset.provenance.citation.lower()
    assert dataset.provenance.license


def test_notes_mention_observations_and_features(dataset) -> None:
    assert "71" in dataset.notes
    assert "4.088" in dataset.notes


def test_columns_are_aligned_with_the_vendored_file(dataset) -> None:
    header, rows = VendoredFile(FILE_NAME).read_csv()
    values = np.array(rows, dtype=float)
    assert np.allclose(dataset.X, values[:, 1:])
    assert np.allclose(dataset.y, values[:, 0])
    assert header[0] == TARGET


def test_train_split_is_produced_when_requested() -> None:
    split = RiboflavinProvider().load(seed=3, test_size=20)
    assert split.X.shape == (EXPECTED_OBSERVATIONS - 20, EXPECTED_FEATURES)
    assert split.y.shape == (EXPECTED_OBSERVATIONS - 20,)
    assert split.X_test is not None
    assert split.X_test.shape == (20, EXPECTED_FEATURES)
    assert split.y_test is not None and split.y_test.shape == (20,)
    assert split.X_test.shape[1] == len(split.feature_names)


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(DatasetError):
        RiboflavinProvider().load(interactions=True)


def test_corrupted_vendored_file_is_rejected(tmp_path) -> None:
    shutil.copyfile(DATA_DIR / FILE_NAME, tmp_path / FILE_NAME)
    (tmp_path / MANIFEST_NAME).write_text(f"{'0' * 64}  {FILE_NAME}\n", encoding="utf-8")

    with pytest.raises(SourceError):
        VendoredFile(FILE_NAME, directory=tmp_path).read_csv()
