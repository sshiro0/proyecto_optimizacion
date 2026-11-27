"""Diabetes regression instance vendored from the scikit-learn raw data files.

Two vendored files back this provider, both space-delimited and both without a
header row:

``diabetes_data_raw.csv.gz``
    442 rows x 10 columns: the baseline variables of 442 diabetic patients.
``diabetes_target.csv.gz``
    442 rows x 1 column: the response ``y``, a quantitative measure of disease
    progression one year after baseline, with values in ``[25, 346]``.

The ten feature columns, in file order, are ``age``, ``sex``, ``bmi``, ``bp``
and the six blood-serum measurements ``s1``..``s6``. The response is not part
of the raw file: it is read from the separate target file, one value per row,
in the same order as the feature rows.

With ``interactions=True`` the instance grows to 55 columns. The original ten
features keep their positions and every pairwise product of the original ten is
appended after them, in this deterministic order: for ``i`` running from ``0``
to ``p-1`` and, for each ``i``, for ``j`` running from ``i+1`` to ``p-1``, the
column ``"<name_i>_x_<name_j>"`` is appended. The first appended column is
therefore ``age_x_sex`` and the last one is ``s5_x_s6``.
"""

from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

RAW_FILENAME = "diabetes_data_raw.csv.gz"
TARGET_FILENAME = "diabetes_target.csv.gz"

FEATURE_NAMES: tuple[str, ...] = (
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
TARGET_NAME = "y"


def interaction_feature_names(
    names: tuple[str, ...] = FEATURE_NAMES,
) -> tuple[str, ...]:
    """Names of the pairwise products, in the documented append order.

    ``i`` runs from ``0`` to ``p-1`` and, for each ``i``, ``j`` runs from
    ``i+1`` to ``p-1``, so the result holds ``p * (p - 1) / 2`` entries.
    """
    return tuple(
        f"{names[i]}_x_{names[j]}"
        for i in range(len(names))
        for j in range(i + 1, len(names))
    )


def _parse_floats(rows: list[list[str]], filename: str) -> list[list[float]]:
    parsed: list[list[float]] = []
    for index, row in enumerate(rows):
        try:
            parsed.append([float(value) for value in row])
        except ValueError as exc:
            raise DatasetError(
                f"diabetes: {filename} row {index} is not numeric: {row!r}"
            ) from exc
    return parsed


def make_diabetes(
    *, seed: int = 0, test_size: int = 0, interactions: bool = False
) -> Dataset:
    """Load the vendored diabetes instance.

    ``interactions=True`` appends every pairwise product of the ten features.
    """
    raw_rows = VendoredFile(RAW_FILENAME).read_rows(delimiter=None)
    target_rows = VendoredFile(TARGET_FILENAME).read_rows(delimiter=None)
    if not raw_rows:
        raise DatasetError(f"diabetes: {RAW_FILENAME} contains no rows")

    width = len(FEATURE_NAMES)
    for index, row in enumerate(raw_rows):
        if len(row) != width:
            raise DatasetError(
                f"diabetes: {RAW_FILENAME} row {index} has {len(row)} fields, "
                f"expected {width}"
            )
    for index, row in enumerate(target_rows):
        if len(row) != 1:
            raise DatasetError(
                f"diabetes: {TARGET_FILENAME} row {index} has {len(row)} fields, "
                "expected 1"
            )

    X = np.array(_parse_floats(raw_rows, RAW_FILENAME), dtype=float)
    y = np.array(
        [row[0] for row in _parse_floats(target_rows, TARGET_FILENAME)], dtype=float
    )
    if X.shape[0] != y.shape[0]:
        raise DatasetError(
            f"diabetes: {X.shape[0]} feature rows but {y.shape[0]} target values"
        )

    feature_names = FEATURE_NAMES
    if interactions:
        pairs = tuple(
            (i, j) for i in range(width) for j in range(i + 1, width)
        )
        products = np.column_stack([X[:, i] * X[:, j] for i, j in pairs])
        X = np.hstack([X, products])
        feature_names = FEATURE_NAMES + interaction_feature_names(FEATURE_NAMES)

    X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

    provenance = Provenance(
        source="scikit-learn",
        url=(
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/"
            "sklearn/datasets/data/diabetes_data_raw.csv.gz"
        ),
        license="public domain (Efron et al., 2004)",
        sha256=expected_sha256(RAW_FILENAME),
        citation="Efron et al. (2004), diabetes dataset redistributed with scikit-learn",
    )

    return Dataset(
        X=X,
        y=y,
        name="diabetes",
        feature_names=feature_names,
        target_name=TARGET_NAME,
        provenance=provenance,
        notes=(
            "Efron et al. (2004) diabetes regression: 442 patients, 10 baseline "
            "variables (age, sex, bmi, bp and six blood-serum measurements); "
            "the response is the disease progression one year after baseline. "
            "No known ground truth, so the true support and coefficients are "
            "unknown."
        ),
        X_test=X_test,
        y_test=y_test,
    )


class DiabetesProvider:
    """Real instance source without known ground truth."""

    name = "diabetes"
    description = (
        "Efron et al. (2004) diabetes regression (442x10), with optional "
        "pairwise interaction features"
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        interactions: bool = False,
        **options: object,
    ) -> Dataset:
        if options:
            raise DatasetError(
                f"diabetes provider does not accept options: {sorted(options)}"
            )
        return make_diabetes(
            seed=seed, test_size=test_size, interactions=interactions
        )
