"""El provider sintético: un modelo lineal disperso con ground truth.

La instancia se genera a partir de un vector de coeficientes disperso, de modo
que se conocen el soporte y los coeficientes verdaderos, y el benchmark puede
evaluar un solver contra ellos. El generador recibe un :class:`SyntheticSpec`
en lugar de un ``Config``, lo que mantiene este paquete independiente de la
configuración de ejecución.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test

MAGNITUDES = (3.0, 2.0, 1.5, 1.25, 1.0, 0.8, 0.6, 0.5)

#: Caída geométrica con la que se prolonga la escalera cuando el soporte
#: verdadero necesita más coeficientes que los fijados.
MAGNITUDE_DECAY = 0.9


def magnitude_ladder(count: int) -> np.ndarray:
    """Magnitudes de los coeficientes verdaderos, en orden decreciente.

    Las primeras ocho son fijas, de modo que las instancias existentes no
    cambian; a partir de ahí la magnitud sigue una caída geométrica, siempre
    positiva, para que el soporte tenga exactamente los coeficientes pedidos.
    """
    fixed = np.array(MAGNITUDES)
    if count <= fixed.size:
        return fixed[:count]
    tail = fixed[-1] * np.power(MAGNITUDE_DECAY, np.arange(1, count - fixed.size + 1))
    return np.concatenate([fixed, tail])


@dataclass(frozen=True)
class SyntheticSpec:
    """Parámetros del modelo lineal disperso simulado.

    Refleja la parte sintética de ``config.Config``; valida sus propios campos
    con ``ValueError`` para que el paquete siga siendo independiente de la
    configuración de la aplicación.
    """

    n: int = 40
    p: int = 12
    k_true: int = 3
    snr: float = 5.0
    noise: Literal["gaussian", "laplacian"] = "gaussian"
    correlation: float = 0.0
    intercept: float = 1.5

    def __post_init__(self) -> None:
        if self.n <= 2 or self.p <= 1:
            raise ValueError("n debe ser > 2 y p debe ser > 1")
        if not 1 <= self.k_true <= self.p:
            raise ValueError("requiere 1 <= k_true <= p")
        if self.snr <= 0:
            raise ValueError("snr debe ser positivo")
        if not 0 <= self.correlation < 1:
            raise ValueError("correlation debe estar en [0, 1)")
        if self.noise not in ("gaussian", "laplacian"):
            raise ValueError("noise debe ser gaussian o laplacian")


def make_dataset(
    spec: SyntheticSpec, *, seed: int = 0, test_size: int = 0
) -> Dataset:
    """Simula un modelo lineal disperso con ground truth.

    La partición reutiliza el generador que produjo la muestra, de modo que la
    separación entre entrenamiento y prueba es la que esta simulación ha
    producido siempre.
    """
    rng = np.random.default_rng(seed)
    distance = np.abs(np.subtract.outer(np.arange(spec.p), np.arange(spec.p)))
    covariance = spec.correlation**distance
    X = rng.normal(size=(spec.n, spec.p)) @ np.linalg.cholesky(covariance).T

    support = rng.choice(spec.p, size=spec.k_true, replace=False)
    magnitudes = magnitude_ladder(spec.k_true)
    signs = rng.choice([-1.0, 1.0], size=spec.k_true)
    beta = np.zeros(spec.p)
    beta[support] = magnitudes * signs

    signal = X @ beta
    signal_scale = float(np.sqrt(np.mean(signal**2)))
    noise_scale = signal_scale / spec.snr if signal_scale > 0 else 1.0
    if spec.noise == "gaussian":
        noise = rng.normal(0.0, noise_scale, size=spec.n)
    else:
        noise = rng.laplace(0.0, noise_scale / np.sqrt(2.0), size=spec.n)
    y = spec.intercept + signal + noise

    X, y, X_test, y_test = split_train_test(X, y, test_size, seed, rng=rng)

    return Dataset(
        X=X,
        y=y,
        name="synthetic",
        feature_names=tuple(f"x{j}" for j in range(spec.p)),
        target_name="y",
        provenance=Provenance(
            source="synthetic",
            url="",
            license="not applicable",
            citation="simulated sparse linear model",
        ),
        notes="Modelo lineal disperso simulado con ruido gaussiano o laplaciano.",
        beta_true=beta,
        support_true=np.sort(support),
        intercept_true=spec.intercept,
        noise_scale=noise_scale,
        X_test=X_test,
        y_test=y_test,
    )


class SyntheticProvider:
    """Fuente de instancias con ground truth conocido."""

    name = "synthetic"
    description = "Modelo lineal disperso simulado con ground truth conocido"

    OPTIONS = frozenset(
        {"n", "p", "k_true", "snr", "noise", "correlation", "intercept"}
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        spec: SyntheticSpec | None = None,
        **options: object,
    ) -> Dataset:
        unknown = set(options) - self.OPTIONS
        if unknown:
            raise DatasetError(
                f"el provider synthetic no acepta las opciones: {sorted(unknown)}"
            )
        resolved = spec or SyntheticSpec()
        if options:
            resolved = replace(resolved, **options)
        return make_dataset(resolved, seed=seed, test_size=test_size)
