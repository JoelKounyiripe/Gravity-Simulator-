from __future__ import annotations
import numpy as np
from .bodies import State

G = 1.0  # scaled units

def accel_direct(state: State, eps: float = 1e-2) -> np.ndarray:
    x = state.pos
    m = state.mass
    dx = x[:, None, :] - x[None, :, :]
    r2 = (dx * dx).sum(-1) + eps**2
    inv_r3 = 1.0 / (r2 * np.sqrt(r2))
    np.fill_diagonal(inv_r3, 0.0)
    a = -G * (dx * inv_r3[..., None]) @ m
    return a

def velocity_verlet(state: State, dt: float, accel_fn) -> State:
    a0 = accel_fn(state)
    pos = state.pos + state.vel * dt + 0.5 * a0 * dt * dt
    tmp = State(pos, state.vel.copy(), state.mass)
    a1 = accel_fn(tmp)
    vel = state.vel + 0.5 * (a0 + a1) * dt
    return State(pos, vel, state.mass)

def leapfrog(state: State, dt: float, accel_fn) -> State:
    a = accel_fn(state)
    v_half = state.vel + 0.5 * a * dt
    pos = state.pos + v_half * dt
    tmp = State(pos, v_half, state.mass)
    a_new = accel_fn(tmp)
    vel = v_half + 0.5 * a_new * dt
    return State(pos, vel, state.mass)
