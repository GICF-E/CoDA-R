"""每个成员只有一个败率。每批按真实对局数更新，历史相当于 kappa 局。"""
from __future__ import annotations

import numpy as np


class LossEstimator:
    def __init__(self, kappa: float = 16):
        if not np.isfinite(kappa) or kappa <= 0:
            raise ValueError("kappa must be positive and finite")
        self.kappa = float(kappa)
        self._by_id: dict[str, float] = {}

    def add(self, member_id: str, initial_loss: float = 0.5) -> None:
        self.set_exact(member_id, initial_loss)

    def remove(self, member_id: str) -> None:
        self._by_id.pop(member_id, None)

    def losses(self, ids: list[str]) -> np.ndarray:
        return np.array([self._by_id[i] for i in ids], dtype = np.float64)

    def update(self, member_id: str, count: int, mean_loss: float) -> None:
        if count > 0:
            old = self._by_id[member_id]
            self._by_id[member_id] = (self.kappa * old + count * mean_loss) / (self.kappa + count)

    def set_exact(self, member_id: str, loss: float) -> None:
        self._by_id[member_id] = float(np.clip(loss, 0.0, 1.0))
