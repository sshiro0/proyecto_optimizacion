"""El contrato que comparten todos los datasets.

Un :class:`Dataset` lleva la matriz de diseño, la respuesta, los nombres de las
variables, la procedencia de su fuente y, cuando se conocen, el soporte y los
coeficientes verdaderos. Solo el provider sintético rellena esos últimos
campos: para un dataset real permanecen en ``None``, lo que significa
"desconocido" y no "vacío".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


class DatasetError(Exception):
    """Se lanza cuando un dataset no se puede cargar o viola el contrato común."""


class UnknownDatasetError(DatasetError):
    """Se lanza cuando un nombre de dataset no está en el registro."""


@dataclass(frozen=True)
class Provenance:
    """Origen de una instancia: de dónde viene y bajo qué términos."""

    source: str
    url: str
    license: str
    sha256: str = ""
    citation: str = ""


@dataclass
class Dataset:
    """Una instancia de regresión que comparten todos los solvers.

    ``beta_true``, ``support_true``, ``intercept_true`` y ``noise_scale`` solo
    los rellena el provider sintético. Los datasets reales no tienen ground
    truth conocido, y ``None`` significa "desconocido" y no "vacío".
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
            raise DatasetError(
                f"{self.name}: X debe ser bidimensional, forma {self.X.shape}"
            )
        if self.y.shape[0] != self.X.shape[0]:
            raise DatasetError(
                f"{self.name}: y tiene {self.y.shape[0]} filas pero X tiene "
                f"{self.X.shape[0]}"
            )
        if not np.all(np.isfinite(self.X)):
            raise DatasetError(f"{self.name}: X contiene valores NaN o infinitos")
        if not np.all(np.isfinite(self.y)):
            raise DatasetError(f"{self.name}: y contiene valores NaN o infinitos")

        names = tuple(self.feature_names)
        if len(names) != self.X.shape[1]:
            raise DatasetError(
                f"{self.name}: {len(names)} nombres de variable para "
                f"{self.X.shape[1]} columnas"
            )
        if len(set(names)) != len(names):
            raise DatasetError(f"{self.name}: nombres de variable duplicados")
        self.feature_names = names

        if self.beta_true is not None:
            beta = np.asarray(self.beta_true, dtype=float).reshape(-1)
            if beta.shape[0] != self.X.shape[1]:
                raise DatasetError(
                    f"{self.name}: beta_true tiene {beta.shape[0]} entradas "
                    f"para {self.X.shape[1]} columnas"
                )
            self.beta_true = beta

        if self.support_true is not None:
            support = np.asarray(self.support_true, dtype=int).reshape(-1)
            if support.size and (support.min() < 0 or support.max() >= self.X.shape[1]):
                raise DatasetError(
                    f"{self.name}: support_true fuera del rango "
                    f"[0, {self.X.shape[1] - 1}]"
                )
            self.support_true = support

        if self.X_test is not None:
            X_test = np.asarray(self.X_test, dtype=float)
            if X_test.ndim != 2 or X_test.shape[1] != self.X.shape[1]:
                raise DatasetError(
                    f"{self.name}: forma de X_test {X_test.shape} incompatible con "
                    f"la forma de X {self.X.shape}"
                )
            self.X_test = X_test

        if self.y_test is not None:
            y_test = np.asarray(self.y_test, dtype=float).reshape(-1)
            if self.X_test is None:
                raise DatasetError(f"{self.name}: y_test indicado sin X_test")
            if y_test.shape[0] != self.X_test.shape[0]:
                raise DatasetError(
                    f"{self.name}: y_test tiene {y_test.shape[0]} filas pero X_test "
                    f"tiene {self.X_test.shape[0]}"
                )
            self.y_test = y_test

    @property
    def has_ground_truth(self) -> bool:
        """Verdadero solo para los datasets con ground truth conocido."""
        return self.support_true is not None and self.beta_true is not None


def split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    test_size: int,
    seed: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Divide las filas en entrenamiento/prueba sin modificar los argumentos.

    Devuelve ``(X, y, None, None)`` cuando ``test_size`` no es positivo.

    ``rng`` permite que quien llama continúe un generador existente en lugar de
    iniciar uno nuevo, de modo que una partición posterior a la generación de los
    datos conserva la misma secuencia de sorteos que habría tenido dentro del
    generador.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if test_size <= 0:
        return X, y, None, None
    if not 0 <= test_size < X.shape[0]:
        raise DatasetError(
            f"test_size debe estar en [0, {X.shape[0] - 1}], se obtuvo {test_size}"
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
    """Contrato estructural que todo origen de dataset debe cumplir."""

    name: str
    description: str

    def load(
        self, *, seed: int = 0, test_size: int = 0, **options: object
    ) -> Dataset:
        ...
