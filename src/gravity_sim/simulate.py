from __future__ import annotations
import os
import numpy as np
from dataclasses import dataclass
from .bodies import State
from .config import Config
from .integrators import velocity_verlet, leapfrog
from .direct import accel as accel_direct
from .barns_hut import accel_bh
from .metrics import energy
from .io import write_csv, save_frame

@dataclass
class Result:
    last: State
    energies: list[float]

def init_state(cfg: Config) -> State:
    """
    For n_bodies == 2 we return a clean circular orbit so it's visually obvious.
    Positions at x = ±R, speeds ±V in y; V chosen for ~circular motion.
    """
    if cfg.n_bodies == 2:
        G = 1.0
        m1 = m2 = 1.0
        R = 2.0                         # half-separation -> bodies at ±R
        # For equal masses: v^2 = G*m / (4R)
        V = float(np.sqrt(G * m1 / (4 * R)))
        pos = np.array([[-R, 0.0], [R, 0.0]], dtype=float)
        vel = np.array([[0.0, +V], [0.0, -V]], dtype=float)
        mass = np.array([m1, m2], dtype=float)
        return State(pos, vel, mass)

    rng = np.random.default_rng(cfg.seed)
    pos = rng.normal(0, cfg.bounds * 0.3, size=(cfg.n_bodies, 2))
    vel = rng.normal(0, 0.2, size=(cfg.n_bodies, 2))
    mass = rng.uniform(0.5, 1.5, size=(cfg.n_bodies,))
    return State(pos, vel, mass)

def pick_accel(cfg: Config):
    return (lambda s: accel_bh(s, theta=cfg.theta, eps=cfg.eps)) if cfg.solver == "barnes_hut" else (lambda s: accel_direct(s, eps=cfg.eps))

def stepper(cfg: Config):
    return velocity_verlet if cfg.integrator == "verlet" else leapfrog

def run_headless(cfg: Config, out: str | None = None, save_every: int = 10) -> Result:
    state = init_state(cfg)
    acc = pick_accel(cfg)
    integ = stepper(cfg)
    E = [energy(state)]
    for t in range(1, cfg.steps + 1):
        state = integ(state, cfg.dt, acc)
        if t % save_every == 0 and out:
            write_csv(os.path.join(out, "states.csv"), t, state.pos, state.vel, state.mass)
        if t % 20 == 0:
            E.append(energy(state))
    return Result(state, E)

# Simple frame renderer for headless snapshots (no pygame)
def render_frame_array(state: State, size: int = 800, scale: float = 20.0) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    xy = (state.pos / scale + 0.5) * size
    xy = np.clip(xy.astype(int), 0, size - 1)
    # NumPy 2.0 compatibility: use np.ptp(...)
    mspan = float(np.ptp(state.mass)) if np.ptp(state.mass) != 0 else 1.0
    m = np.clip((state.mass - float(state.mass.min())) / mspan, 0, 1)
    for i, (x, y) in enumerate(xy):
        r = max(1, int(2 + 3 * m[i]))
        img[max(y - r, 0):min(y + r, size), max(x - r, 0):min(x + r, size), :] = 255
    return img

def simulate_and_save(cfg: Config, out: str, frames: bool = True, every: int = 10) -> None:
    os.makedirs(out, exist_ok=True)
    state = init_state(cfg)
    acc = pick_accel(cfg)
    integ = stepper(cfg)
    for t in range(1, cfg.steps + 1):
        state = integ(state, cfg.dt, acc)
        if t % every == 0:
            write_csv(os.path.join(out, "states.csv"), t, state.pos, state.vel, state.mass)
            if frames:
                frame = render_frame_array(state)
                save_frame(os.path.join(out, "frames", f"{t:06d}.png"), frame)
