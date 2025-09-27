from __future__ import annotations
import argparse, os
from .config import Config
from .interactive import App
from .simulate import simulate_and_save
from .io import frames_to_video

def main() -> None:
    p = argparse.ArgumentParser(prog="gravity-sim")
    sub = p.add_subparsers(dest="cmd", required=True)

    prun = sub.add_parser("run")
    prun.add_argument("--config", required=True)

    psim = sub.add_parser("simulate")
    psim.add_argument("--config", required=True)
    psim.add_argument("--out", required=True)
    psim.add_argument("--no-frames", action="store_true")

    prend = sub.add_parser("render")
    prend.add_argument("--frames", required=True)
    prend.add_argument("--out", required=True)
    prend.add_argument("--fps", type=int, default=30)

    pbench = sub.add_parser("benchmark")
    pbench.add_argument("--max-n", type=int, default=3000)
    pbench.add_argument("--theta", type=float, default=0.6)
    pbench.add_argument("--json", default="media/bench.json")

    args = p.parse_args()

    if args.cmd == "run":
        cfg = Config.load(args.config)
        App(cfg).run()
    elif args.cmd == "simulate":
        cfg = Config.load(args.config)
        simulate_and_save(cfg, args.out, frames=(not args.no_frames))
    elif args.cmd == "render":
        frames_to_video(args.frames, args.out, fps=args.fps)
    elif args.cmd == "benchmark":
        import json, time
        from .simulate import init_state
        from .barns_hut import accel_bh
        from .integrators import velocity_verlet
        data = []
        for n in (500, 1000, 2000, args.max_n):
            cfg = Config(n_bodies=n, steps=200, theta=args.theta)
            st = init_state(cfg)
            acc = (lambda s: accel_bh(s, theta=cfg.theta, eps=cfg.eps))
            t0 = time.perf_counter()
            for _ in range(cfg.steps):
                st = velocity_verlet(st, cfg.dt, acc)
            dt = time.perf_counter() - t0
            data.append({"n": n, "seconds": dt})
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(data, f, indent=2)
        print("wrote", args.json)
