from __future__ import annotations
import numpy as np

Array = np.ndarray

def norm(v: Array) -> Array:
    return np.sqrt((v * v).sum(axis=-1))

def unit(v: Array, eps: float = 1e-12) -> Array:
    n = norm(v)[..., None]
    return v / np.maximum(n, eps)
