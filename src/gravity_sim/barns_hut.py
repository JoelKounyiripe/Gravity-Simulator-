from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from .bodies import State

G = 1.0

@dataclass
class Node:
    com: np.ndarray  # (2,)
    mass: float
    center: np.ndarray  # (2,)
    half: float
    idx: np.ndarray  # indices of bodies in this node
    children: list | None

def _build_quadtree(pos: np.ndarray, mass: np.ndarray, center: np.ndarray, half: float, idx: np.ndarray, max_leaf: int = 8) -> Node:
    if idx.size <= max_leaf:
        m = mass[idx].sum()
        com = (pos[idx] * mass[idx, None]).sum(0) / max(m, 1e-12)
        return Node(com, float(m), center, half, idx, None)
    offsets = np.array([[-0.5, -0.5],[0.5,-0.5],[-0.5,0.5],[0.5,0.5]]) * half
    kids = []
    for off in offsets:
        c = center + off
        in_quad = (np.abs(pos[idx] - c) <= half/2).all(axis=1)
        sub = idx[in_quad]
        if sub.size == 0:
            kids.append(None)
        else:
            kids.append(_build_quadtree(pos, mass, c, half/2, sub, max_leaf))
    total_m = 0.0
    com = np.zeros(2)
    for k in kids:
        if k is None: continue
        total_m += k.mass
        com += k.com * k.mass
    if total_m > 0: com /= total_m
    return Node(com, total_m, center, half, idx, kids)

def _force_from_node(x: np.ndarray, node: Node, theta: float, eps: float) -> np.ndarray:
    if node.mass <= 0: return np.zeros(2)
    r = node.com - x
    dist = np.sqrt((r*r).sum()) + eps
    size = node.half * 2
    if node.children is None or size / dist < theta:
        return G * node.mass * r / (dist**3)
    f = np.zeros(2)
    for k in node.children:
        if k is None: continue
        f += _force_from_node(x, k, theta, eps)
    return f

def accel_bh(state: State, theta: float = 0.6, eps: float = 1e-2, max_leaf: int = 8) -> np.ndarray:
    pos = state.pos
    mass = state.mass
    lo = pos.min(0)
    hi = pos.max(0)
    center = (lo + hi) / 2
    half = float(np.max(hi - lo) / 2 + 1e-6)
    root = _build_quadtree(pos, mass, center, half, np.arange(state.n))
    a = np.zeros_like(pos)
    for i in range(state.n):
        f = _force_from_node(pos[i], root, theta, eps)
        a[i] = f
    return a
