from __future__ import annotations
import numpy as np
from .bodies import State
from .integrators import accel_direct

def accel(state: State, eps: float = 1e-2) -> np.ndarray:
    return accel_direct(state, eps=eps)
