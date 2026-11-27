from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import datasets


@dataclass(frozen=True)
class Config:
    dataset: str = "synthetic"
    n: int = 40
    p: int = 12
    k: int = 3
    k_true: int = 3
    seed: int = 0
    snr: float = 5.0
    noise: Literal["gaussian", "laplacian"] = "gaussian"
    correlation: float = 0.0
    intercept: float = 1.5
    test_size: int = 0
    center: bool = True
    cardinality: Literal["<=", "=="] = "<="
    coupling: Literal["indicator", "bigm"] = "indicator"
    m_factor: float = 10.0
    time_limit: float = 120.0
    mip_gap: float = 0.0
    tolerance: float = 1e-4
    verbose: bool = False
    docs_path: str = "extra/docs.txt"

    def __post_init__(self) -> None:
        available = datasets.list_datasets()
        if self.dataset not in available:
            raise ValueError(
                f"dataset desconocido {self.dataset!r}; datasets registrados: "
                f"{', '.join(available)}"
            )
        if self.dataset == "synthetic":
            if self.n <= 2 or self.p <= 1:
                raise ValueError("n debe ser > 2 y p debe ser > 1")
            if not 1 <= self.k_true <= self.k <= self.p:
                raise ValueError("requiere 1 <= k_true <= k <= p")
            if self.snr <= 0 or self.m_factor <= 0 or self.time_limit <= 0:
                raise ValueError("snr, m_factor y time_limit deben ser positivos")
            if not 0 <= self.correlation < 1:
                raise ValueError("correlation debe estar en [0, 1)")
            if not 0 <= self.test_size < self.n - 1:
                raise ValueError("test_size debe estar en [0, n-2]")
            if self.noise not in ("gaussian", "laplacian"):
                raise ValueError("noise debe ser gaussian o laplacian")
        else:
            if self.m_factor <= 0 or self.time_limit <= 0:
                raise ValueError("m_factor y time_limit deben ser positivos")
            if self.test_size < 0:
                raise ValueError("test_size debe ser no negativo")
        if self.cardinality not in ("<=", "=="):
            raise ValueError("cardinality debe ser <= o ==")
        if self.coupling not in ("indicator", "bigm"):
            raise ValueError("coupling debe ser indicator o bigm")
