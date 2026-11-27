from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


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
        if self.dataset == "synthetic":
            if self.n <= 2 or self.p <= 1:
                raise ValueError("n must be > 2 and p must be > 1")
            if not 1 <= self.k_true <= self.k <= self.p:
                raise ValueError("requires 1 <= k_true <= k <= p")
            if self.snr <= 0 or self.m_factor <= 0 or self.time_limit <= 0:
                raise ValueError("snr, m_factor and time_limit must be positive")
            if not 0 <= self.correlation < 1:
                raise ValueError("correlation must be in [0, 1)")
            if not 0 <= self.test_size < self.n - 1:
                raise ValueError("test_size must be in [0, n-2]")
            if self.noise not in ("gaussian", "laplacian"):
                raise ValueError("noise must be gaussian or laplacian")
        else:
            if self.m_factor <= 0 or self.time_limit <= 0:
                raise ValueError("m_factor and time_limit must be positive")
            if self.test_size < 0:
                raise ValueError("test_size must be non-negative")
        if self.cardinality not in ("<=", "=="):
            raise ValueError("cardinality must be <= or ==")
        if self.coupling not in ("indicator", "bigm"):
            raise ValueError("coupling must be indicator or bigm")
