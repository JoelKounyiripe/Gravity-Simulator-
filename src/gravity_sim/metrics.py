from __future__ import annotations
import numpy as np
from .bodies import State

G = 1.0

def energy(state: State) -> float:
    ke = 0.5 * (state.mass[:, None] * (state.vel**2)).sum()
    pe = 0.0
    x, m = state.pos, state.mass
    for i in range(state.n):
        r = np.sqrt(((x[i+1:] - x[i])**2).sum(1) + 1e-6)
        pe -= (G * m[i] * m[i+1:] / r).sum()
    return float(ke + pe)

def momentum(state: State) -> np.ndarray:
    return (state.mass[:, None] * state.vel).sum(0)
