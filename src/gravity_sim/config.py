from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional
import yaml

IntegratorName = Literal["verlet", "leapfrog"]
SolverName = Literal["direct", "barnes_hut"]

@dataclass
class Config:
    # physics
    solver: SolverName = "barnes_hut"
    integrator: IntegratorName = "verlet"
    dt: float = 0.01
    eps: float = 1e-2
    theta: float = 0.6
    steps: int = 10000
    seed: int = 7
    bounds: float = 10.0
    n_bodies: int = 200

    # visuals / UX
    trail_length: int = 120         # 0 disables trails
    auto_fit: bool = True           # auto adjust zoom to keep scene in view
    theme: str = "aurora"           # "aurora", "solar", "mono"
    base_radius: int = 3            # minimum radius in pixels
    show_hud: bool = True           # FPS / N overlay

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r") as f:
            d = yaml.safe_load(f)
        return Config(**d)
