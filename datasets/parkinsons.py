from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

FILENAME = "parkinsons_telemonitoring.csv"

SUBJECT_COLUMN = "subject#"
RESPONSES = ("motor_UPDRS", "total_UPDRS")
DEFAULT_TARGET = "motor_UPDRS"

#: Predictors kept for the regression: everything but the patient identifier
#: and the two clinician scores.
FEATURE_NAMES = (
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

#: Column layout of the vendored CSV, used to check the file we read.
EXPECTED_HEADER = (
    "subject#",
    "age",
    "sex",
    "test_time",
    "motor_UPDRS",
    "total_UPDRS",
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


def _read_source() -> list[list[str]]:
    """Rows of the vendored CSV, verified against the manifest.

    The digest check happens inside :meth:`VendoredFile.read_csv`; a file that
    is not the vendored one raises :class:`SourceError`.
    """
    header, rows = VendoredFile(FILENAME).read_csv()
    if tuple(header) != EXPECTED_HEADER:
        raise DatasetError(
            f"parkinsons: unexpected columns in {FILENAME}: {list(header)}"
        )
    return rows


def make_dataset(
    *,
    target: str = DEFAULT_TARGET,
    seed: int = 0,
    test_size: int = 0,
) -> Dataset:
    """Build the Parkinsons Telemonitoring regression instance.

    ``target`` selects the clinician score to predict, either ``motor_UPDRS``
    or ``total_UPDRS``. The score that is not selected is dropped from the
    features: it is a clinical assessment, not a voice measurement, and using
    it as a predictor would leak the answer.
    """
    if target not in RESPONSES:
        raise DatasetError(
            f"parkinsons: unknown target {target!r}; expected one of {list(RESPONSES)}"
        )

    rows = _read_source()
    columns = {name: position for position, name in enumerate(EXPECTED_HEADER)}
    feature_positions = [columns[name] for name in FEATURE_NAMES]
    target_position = columns[target]

    try:
        table = np.array(rows, dtype=float)
    except ValueError as exc:
        raise DatasetError(
            f"parkinsons: non-numeric value in {FILENAME}: {exc}"
        ) from None

    X = table[:, feature_positions]
    y = table[:, target_position]
    X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

    return Dataset(
        X=X,
        y=y,
        name="parkinsons",
        feature_names=FEATURE_NAMES,
        target_name=target,
        provenance=Provenance(
            source="UCI ML Repository",
            url=(
                "https://archive.ics.uci.edu/static/public/189/"
                "parkinsons+telemonitoring.zip"
            ),
            license="CC BY 4.0",
            sha256=expected_sha256(FILENAME),
            citation="UCI Parkinsons Telemonitoring, dataset id 189",
        ),
        notes=(
            "5,875 voice recordings from 42 Parkinson patients; the target is a "
            "clinician UPDRS score and subject# is dropped as a patient identifier."
        ),
        X_test=X_test,
        y_test=y_test,
    )


class ParkinsonsProvider:
    """UCI Parkinsons Telemonitoring instance source."""

    name = "parkinsons"
    description = (
        "UCI Parkinsons Telemonitoring voice recordings predicting a UPDRS score"
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        target: str = DEFAULT_TARGET,
        **options: object,
    ) -> Dataset:
        if options:
            raise DatasetError(
                f"parkinsons provider does not accept options: {sorted(options)}"
            )
        return make_dataset(target=target, seed=seed, test_size=test_size)
