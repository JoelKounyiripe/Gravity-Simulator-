from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class State:
    pos: np.ndarray  # (N,2)
    vel: np.ndarray  # (N,2)
    mass: np.ndarray  # (N,)

    def copy(self) -> "State":
        return State(self.pos.copy(), self.vel.copy(), self.mass.copy())

    @property
    def n(self) -> int:
        return self.pos.shape[0]
