from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

FILE_NAME = "prostate.csv"
SOURCE_URL = (
    "https://cran.r-project.org/src/contrib/Archive/ElemStatLearn/"
    "ElemStatLearn_2015.6.26.2.tar.gz"
)
SOURCE = "ElemStatLearn (R package)"
LICENSE = "GPL-2 (ElemStatLearn package); underlying data public (Stata prostate.dta)"
CITATION = "ElemStatLearn::prostate, from the Stata prostate cancer dataset"

TARGET = "lpsa"
FEATURE_NAMES = (
    "lcavol",
    "lweight",
    "age",
    "lbph",
    "svi",
    "lcp",
    "gleason",
    "pgg45",
)


def read_prostate_table() -> tuple[np.ndarray, np.ndarray]:
    """Read the vendored CSV into ``(X, y)``.

    The file has a header row and one row per observation. Every value is
    parsed as a float; columns that are neither a feature nor the response
    (the ``train`` split marker) are dropped without being parsed.
    """
    header, rows = VendoredFile(FILE_NAME).read_csv()
    if not header:
        raise DatasetError(f"{FILE_NAME}: the vendored file has no header row")

    positions = {name: position for position, name in enumerate(header)}
    missing = [name for name in (*FEATURE_NAMES, TARGET) if name not in positions]
    if missing:
        raise DatasetError(f"{FILE_NAME}: missing columns {missing}")

    width = len(header)
    for number, row in enumerate(rows, start=1):
        if len(row) != width:
            raise DatasetError(
                f"{FILE_NAME}: row {number} has {len(row)} fields, expected {width}"
            )

    values: list[list[float]] = []
    for number, row in enumerate(rows, start=1):
        try:
            values.append([float(row[positions[name]]) for name in FEATURE_NAMES])
        except ValueError as exc:
            raise DatasetError(f"{FILE_NAME}: row {number} is not numeric") from exc

    try:
        y = np.array(
            [float(row[positions[TARGET]]) for row in rows], dtype=float
        ).reshape(-1)
    except ValueError as exc:
        raise DatasetError(f"{FILE_NAME}: the '{TARGET}' column is not numeric") from exc

    X = np.array(values, dtype=float).reshape(len(rows), len(FEATURE_NAMES))
    return X, y


class ProstateProvider:
    """Prostate cancer regression instance from the ElemStatLearn package."""

    name = "prostate"
    description = (
        "Prostate cancer regression on the 97-observation ElemStatLearn instance "
        "with response lpsa"
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        **options: object,
    ) -> Dataset:
        if options:
            raise DatasetError(
                f"prostate provider does not accept options: {sorted(options)}"
            )

        X, y = read_prostate_table()
        observations = y.shape[0]
        X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

        return Dataset(
            X=X,
            y=y,
            name="prostate",
            feature_names=FEATURE_NAMES,
            target_name=TARGET,
            provenance=Provenance(
                source=SOURCE,
                url=SOURCE_URL,
                license=LICENSE,
                sha256=expected_sha256(FILE_NAME),
                citation=CITATION,
            ),
            notes=(
                f"The source file has {observations} observations; the 'train' split "
                f"marker column was dropped, leaving {len(FEATURE_NAMES)} features."
            ),
            X_test=X_test,
            y_test=y_test,
        )
