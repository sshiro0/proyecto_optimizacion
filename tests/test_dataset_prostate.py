from __future__ import annotations

import shutil

import numpy as np
import pytest

from datasets.base import DatasetError
from datasets.prostate import FEATURE_NAMES, TARGET, ProstateProvider
from datasets.sources import DATA_DIR, MANIFEST_NAME, SourceError, VendoredFile, expected_sha256

FILE_NAME = "prostate.csv"


@pytest.fixture
def dataset():
    return ProstateProvider().load()


def test_provider_metadata() -> None:
    provider = ProstateProvider()
    assert provider.name == "prostate"
    assert isinstance(provider.description, str)
    assert provider.description.strip()
    assert "\n" not in provider.description


def test_dataset_shapes(dataset) -> None:
    assert dataset.X.shape == (97, 8)
    assert dataset.y.shape == (97,)
    assert dataset.name == "prostate"
    assert dataset.target_name == "lpsa"
    assert dataset.X.dtype == float
    assert dataset.y.dtype == float


def test_feature_names_are_the_expected_columns(dataset) -> None:
    assert dataset.feature_names == (
        "lcavol",
        "lweight",
        "age",
        "lbph",
        "svi",
        "lcp",
        "gleason",
        "pgg45",
    )
    assert dataset.feature_names == FEATURE_NAMES
    assert len(dataset.feature_names) == dataset.X.shape[1]
    assert TARGET == "lpsa"


def test_train_marker_column_is_not_a_feature(dataset) -> None:
    assert "train" not in dataset.feature_names
    assert "train" not in FEATURE_NAMES


def test_values_are_finite(dataset) -> None:
    assert np.all(np.isfinite(dataset.X))
    assert np.all(np.isfinite(dataset.y))
    assert not np.isnan(dataset.X).any()
    assert not np.isinf(dataset.X).any()


def test_two_consecutive_loads_are_identical() -> None:
    first = ProstateProvider().load()
    second = ProstateProvider().load()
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
    assert dataset.provenance.source == "ElemStatLearn (R package)"
    assert "ElemStatLearn" in dataset.provenance.citation
    assert dataset.provenance.license


def test_notes_mention_observations_and_dropped_train_column(dataset) -> None:
    assert "97" in dataset.notes
    assert "train" in dataset.notes


def test_columns_are_aligned_with_the_vendored_file(dataset) -> None:
    header, rows = VendoredFile(FILE_NAME).read_csv()
    index = {name: position for position, name in enumerate(header)}
    expected_X = np.array(
        [[float(row[index[name]]) for name in FEATURE_NAMES] for row in rows],
        dtype=float,
    )
    expected_y = np.array(
        [float(row[index[TARGET]]) for row in rows], dtype=float
    )
    assert np.allclose(dataset.X, expected_X)
    assert np.allclose(dataset.y, expected_y)


def test_train_split_is_produced_when_requested() -> None:
    split = ProstateProvider().load(seed=3, test_size=20)
    assert split.X.shape == (77, 8)
    assert split.y.shape == (77,)
    assert split.X_test is not None and split.X_test.shape == (20, 8)
    assert split.y_test is not None and split.y_test.shape == (20,)
    assert split.X_test.shape[1] == len(split.feature_names)


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(DatasetError):
        ProstateProvider().load(interactions=True)


def test_corrupted_vendored_file_is_rejected(tmp_path) -> None:
    shutil.copyfile(DATA_DIR / FILE_NAME, tmp_path / FILE_NAME)
    (tmp_path / MANIFEST_NAME).write_text(f"{'0' * 64}  {FILE_NAME}\n", encoding="utf-8")

    with pytest.raises(SourceError):
        VendoredFile(FILE_NAME, directory=tmp_path).read_csv()
