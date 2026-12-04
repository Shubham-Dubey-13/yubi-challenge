"""Nelson-Siegel reference curve (continuously compounded zero rates)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class NelsonSiegel:
    beta0: float = 0.072
    beta1: float = -0.020
    beta2: float = 0.010
    tau: float = 2.5

    def __post_init__(self) -> None:
        if not self.tau > 0:
            raise ValueError("tau must be positive")

    def zero(self, t) -> np.ndarray:
        """Continuously compounded zero rate at maturity t (years)."""
        t = np.asarray(t, dtype=float)
        x = np.maximum(t, 1e-9) / self.tau
        f1 = -np.expm1(-x) / x
        return self.beta0 + self.beta1 * f1 + self.beta2 * (f1 - np.exp(-x))

    def discount(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def shifted(self, bps: float) -> "NelsonSiegel":
        return replace(self, beta0=self.beta0 + bps / 1e4)
