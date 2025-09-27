from __future__ import annotations
import pygame
import pygame.gfxdraw
import numpy as np
from collections import deque
from .bodies import State
from .config import Config
from .integrators import velocity_verlet, leapfrog
from .direct import accel as accel_direct
from .barns_hut import accel_bh

WIDTH, HEIGHT = 1200, 900

THEMES = {
    "aurora": {
        "bg": (8, 12, 22),
        "dot": [(118, 201, 255), (255, 160, 122), (193, 255, 114), (255, 218, 121)],
        "trail": (200, 220, 255),
        "hud": (200, 210, 230),
        "glow": (30, 60, 120),
    },
    "solar": {
        "bg": (8, 8, 8),
        "dot": [(255, 214, 10), (255, 105, 97), (64, 224, 208), (173, 216, 230)],
        "trail": (255, 240, 160),
        "hud": (235, 235, 235),
        "glow": (120, 90, 10),
    },
    "mono": {
        "bg": (10, 10, 20),
        "dot": [(240, 240, 255)],
        "trail": (180, 180, 200),
        "hud": (220, 220, 230),
        "glow": (60, 60, 100),
    },
}

class App:
    def __init__(self, cfg: Config):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("gravity-sim")
        self.clock = pygame.time.Clock()
        self.cfg = cfg
        self.state = self._init_state()

        # camera
        self.zoom = 35.0      # world units per screen half-width (smaller => zoom in)
        self.offset = np.array([0.0, 0.0], dtype=float)  # world-space pan
        self.auto_fit = bool(cfg.auto_fit)

        # trails
        self.trail_len = max(0, int(cfg.trail_length))
        self.trails: list[deque[tuple[float, float]]] = [deque(maxlen=self.trail_len) for _ in range(self.state.n)]

        # visuals
        self.theme_name = cfg.theme if cfg.theme in THEMES else "aurora"
        self.theme = THEMES[self.theme_name]
        self.base_radius = int(cfg.base_radius)
        self.show_hud = bool(cfg.show_hud)
        self.running = True
        self.paused = False

        # seed trails initially
        for i in range(self.state.n):
            self.trails[i].append(tuple(self.state.pos[i]))

    def _init_state(self) -> State:
        from .simulate import init_state
        return init_state(self.cfg)

    def _accel(self):
        return (lambda s: accel_bh(s, theta=self.cfg.theta, eps=self.cfg.eps)) if self.cfg.solver == "barnes_hut" else (lambda s: accel_direct(s, eps=self.cfg.eps))

    def _step(self):
        integ = velocity_verlet if self.cfg.integrator == "verlet" else leapfrog
        self.state = integ(self.state, self.cfg.dt, self._accel())
        for i in range(self.state.n):
            self.trails[i].append(tuple(self.state.pos[i]))

    # --- camera transforms ---
    def _world_to_screen(self, p: np.ndarray) -> np.ndarray:
        # world -> normalized -> screen
        # zoom means: how many world units map to half screen width.
        scale = (WIDTH * 0.5) / self.zoom
        center = np.array([WIDTH * 0.5, HEIGHT * 0.5])
        # apply pan offset in world coords
        v = (p + self.offset) * scale
        v[:, 1] *= -1.0  # y-up world to y-down screen
        return v + center

    def _auto_fit_camera(self):
        if self.state.n == 0:
            return
        # Fit based on bounding box around positions; smooth toward target zoom
        pos = self.state.pos
        center = pos.mean(axis=0)
        extent = np.max(np.linalg.norm(pos - center, axis=1))
        # convert extent to target zoom (world units per half screen)
        margin = 1.3
        target_zoom = max(5.0, extent * margin)  # keep a minimum zoom
        # smooth zoom changes for stability
        self.zoom = 0.90 * self.zoom + 0.10 * target_zoom
        # re-center
        self.offset = -center

    # --- drawing helpers ---
    def _aa_filled_circle(self, surface, x, y, r, color, glow=None):
        if glow:
            # simple glow: draw a few larger translucent circles
            for k, alpha in [(r+6, 60), (r+12, 30)]:
                pygame.gfxdraw.filled_circle(surface, x, y, k, (*glow, alpha))
        pygame.gfxdraw.filled_circle(surface, x, y, r, color)
        pygame.gfxdraw.aacircle(surface, x, y, r, color)

    def _draw_trails(self, color):
        if self.trail_len <= 1:
            return
        for dq in self.trails:
            if len(dq) < 2:
                continue
            pts = np.array(dq, dtype=float)
            pts = self._world_to_screen(pts.copy())
            for i in range(1, len(pts)):
                a = pts[i-1]; b = pts[i]
                # fade with age
                t = i / len(pts)
                c = (int(color[0]*(0.4+0.6*t)), int(color[1]*(0.4+0.6*t)), int(color[2]*(0.4+0.6*t)))
                pygame.draw.line(self.screen, c, a, b, 2)

    def _draw_hud(self, fps: float):
        if not self.show_hud:
            return
        font = pygame.font.SysFont("consolas", 18)
        txt = f"FPS {fps:5.1f}   bodies {self.state.n}   zoom {self.zoom:0.2f}   theme {self.theme_name}   trails {self.trail_len}"
        surf = font.render(txt, True, self.theme["hud"])
        self.screen.blit(surf, (12, 10))

    def _draw(self):
        self.screen.fill(self.theme["bg"])

        if self.auto_fit:
            self._auto_fit_camera()

        # pick dot colors cyclically
        palette = self.theme["dot"]
        glow = self.theme["glow"]

        # trails first
        self._draw_trails(self.theme["trail"])

        # draw bodies
        xy = self._world_to_screen(self.state.pos.copy()).astype(int)
        # scale radius by mass (NumPy 2.0 safe range)
        span = float(np.ptp(self.state.mass)) if np.ptp(self.state.mass) != 0 else 1.0
        norm_m = (self.state.mass - float(self.state.mass.min())) / span
        for i, (x, y) in enumerate(xy):
            r = max(1, int(self.base_radius + 4 * norm_m[i]))
            color = palette[i % len(palette)]
            self._aa_filled_circle(self.screen, int(x), int(y), r, color, glow=glow)

        # HUD
        self._draw_hud(self.clock.get_fps())

        pygame.display.flip()

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_r:
                        self.state = self._init_state()
                        for i in range(self.state.n):
                            self.trails[i].clear()
                            self.trails[i].append(tuple(self.state.pos[i]))
                    elif event.key == pygame.K_t:
                        # toggle trails
                        if self.trail_len > 0:
                            self.trail_len = 0
                        else:
                            self.trail_len = int(self.cfg.trail_length)
                        for dq in self.trails:
                            dq.maxlen = self.trail_len
                    elif event.key == pygame.K_f:
                        self.auto_fit = not self.auto_fit
                    elif event.key == pygame.K_c:
                        # cycle themes
                        names = list(THEMES.keys())
                        i = (names.index(self.theme_name) + 1) % len(names)
                        self.theme_name = names[i]
                        self.theme = THEMES[self.theme_name]
                elif event.type == pygame.MOUSEWHEEL:
                    # scroll to zoom smoothly
                    factor = 0.9 if event.y > 0 else 1.1
                    self.zoom = max(5.0, self.zoom * factor)
            if not self.paused:
                self._step()
            self._draw()
            self.clock.tick(60)
        pygame.quit()
