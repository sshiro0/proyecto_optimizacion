from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test

MAGNITUDES = (3.0, 2.0, 1.5, 1.25, 1.0, 0.8, 0.6, 0.5)


@dataclass(frozen=True)
class SyntheticSpec:
    """Parameters of the simulated sparse linear model.

    Mirrors the synthetic subset of ``config.Config``; it validates its own
    fields with ``ValueError`` so the package stays independent from the
    application configuration.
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
            raise ValueError("n must be > 2 and p must be > 1")
        if not 1 <= self.k_true <= self.p:
            raise ValueError("requires 1 <= k_true <= p")
        if self.snr <= 0:
            raise ValueError("snr must be positive")
        if not 0 <= self.correlation < 1:
            raise ValueError("correlation must be in [0, 1)")
        if self.noise not in ("gaussian", "laplacian"):
            raise ValueError("noise must be gaussian or laplacian")


def make_dataset(
    spec: SyntheticSpec, *, seed: int = 0, test_size: int = 0
) -> Dataset:
    """Simulate a sparse linear model with known ground truth.

    The split reuses the generator that produced the sample, so the train/test
    partition is the one this simulation has always produced.
    """
    rng = np.random.default_rng(seed)
    distance = np.abs(np.subtract.outer(np.arange(spec.p), np.arange(spec.p)))
    covariance = spec.correlation**distance
    X = rng.normal(size=(spec.n, spec.p)) @ np.linalg.cholesky(covariance).T

    support = rng.choice(spec.p, size=spec.k_true, replace=False)
    magnitudes = np.array(MAGNITUDES)[: spec.k_true]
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
        notes="Simulated sparse linear model with Gaussian or Laplacian noise.",
        beta_true=beta,
        support_true=np.sort(support),
        intercept_true=spec.intercept,
        noise_scale=noise_scale,
        X_test=X_test,
        y_test=y_test,
    )


class SyntheticProvider:
    """Known-ground-truth instance source."""

    name = "synthetic"
    description = "Simulated sparse linear model with known true support"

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
                f"synthetic provider does not accept options: {sorted(unknown)}"
            )
        resolved = spec or SyntheticSpec()
        if options:
            resolved = replace(resolved, **options)
        return make_dataset(resolved, seed=seed, test_size=test_size)
