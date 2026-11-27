from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


class DatasetError(Exception):
    """Raised when a dataset cannot be loaded or violates the shared contract."""


class UnknownDatasetError(DatasetError):
    """Raised when a dataset name is not present in the registry."""


@dataclass(frozen=True)
class Provenance:
    """Origin of an instance: where it came from and under which terms."""

    source: str
    url: str
    license: str
    sha256: str = ""
    citation: str = ""


@dataclass
class Dataset:
    """A single regression instance shared by every solver.

    ``beta_true``, ``support_true``, ``intercept_true`` and ``noise_scale``
    are only populated by the synthetic provider. Real datasets have no known
    ground truth, and ``None`` means "unknown" rather than "empty".
    """

    X: np.ndarray
    y: np.ndarray
    name: str
    feature_names: tuple[str, ...]
    target_name: str
    provenance: Provenance
    notes: str = ""
    beta_true: np.ndarray | None = None
    support_true: np.ndarray | None = None
    intercept_true: float | None = None
    noise_scale: float | None = None
    X_test: np.ndarray | None = None
    y_test: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=float)
        self.y = np.asarray(self.y, dtype=float).reshape(-1)

        if self.X.ndim != 2:
            raise DatasetError(f"{self.name}: X must be 2-D, got shape {self.X.shape}")
        if self.y.shape[0] != self.X.shape[0]:
            raise DatasetError(
                f"{self.name}: y has {self.y.shape[0]} rows but X has {self.X.shape[0]}"
            )
        if not np.all(np.isfinite(self.X)):
            raise DatasetError(f"{self.name}: X contains NaN or infinite values")
        if not np.all(np.isfinite(self.y)):
            raise DatasetError(f"{self.name}: y contains NaN or infinite values")

        names = tuple(self.feature_names)
        if len(names) != self.X.shape[1]:
            raise DatasetError(
                f"{self.name}: {len(names)} feature names for {self.X.shape[1]} columns"
            )
        if len(set(names)) != len(names):
            raise DatasetError(f"{self.name}: duplicate feature names")
        self.feature_names = names

        if self.beta_true is not None:
            beta = np.asarray(self.beta_true, dtype=float).reshape(-1)
            if beta.shape[0] != self.X.shape[1]:
                raise DatasetError(
                    f"{self.name}: beta_true has {beta.shape[0]} entries "
                    f"for {self.X.shape[1]} columns"
                )
            self.beta_true = beta

        if self.support_true is not None:
            support = np.asarray(self.support_true, dtype=int).reshape(-1)
            if support.size and (support.min() < 0 or support.max() >= self.X.shape[1]):
                raise DatasetError(
                    f"{self.name}: support_true out of range [0, {self.X.shape[1] - 1}]"
                )
            self.support_true = support

        if self.X_test is not None:
            X_test = np.asarray(self.X_test, dtype=float)
            if X_test.ndim != 2 or X_test.shape[1] != self.X.shape[1]:
                raise DatasetError(
                    f"{self.name}: X_test shape {X_test.shape} incompatible with "
                    f"X shape {self.X.shape}"
                )
            self.X_test = X_test

        if self.y_test is not None:
            y_test = np.asarray(self.y_test, dtype=float).reshape(-1)
            if self.X_test is None:
                raise DatasetError(f"{self.name}: y_test given without X_test")
            if y_test.shape[0] != self.X_test.shape[0]:
                raise DatasetError(
                    f"{self.name}: y_test has {y_test.shape[0]} rows but X_test has "
                    f"{self.X_test.shape[0]}"
                )
            self.y_test = y_test

    @property
    def has_ground_truth(self) -> bool:
        """True only for datasets whose true support and coefficients are known."""
        return self.support_true is not None and self.beta_true is not None


def split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    test_size: int,
    seed: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Split rows into train/test without mutating the inputs.

    Returns ``(X, y, None, None)`` when ``test_size`` is not positive.

    ``rng`` lets a caller continue an existing generator instead of starting a
    fresh one, so a split that follows data generation keeps the same draw
    sequence it would have had inside the generator.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if test_size <= 0:
        return X, y, None, None
    if not 0 <= test_size < X.shape[0]:
        raise DatasetError(
            f"test_size must be in [0, {X.shape[0] - 1}], got {test_size}"
        )
    if rng is None:
        rng = np.random.default_rng(seed)
    order = rng.permutation(X.shape[0])
    test_idx = order[:test_size]
    train_idx = order[test_size:]
    return (
        X[train_idx].copy(),
        y[train_idx].copy(),
        X[test_idx].copy(),
        y[test_idx].copy(),
    )


@runtime_checkable
class DatasetProvider(Protocol):
    """Structural contract every dataset source must satisfy."""

    name: str
    description: str

    def load(
        self, *, seed: int = 0, test_size: int = 0, **options: object
    ) -> Dataset:
        ...
