from __future__ import annotations
import csv, os
import numpy as np
from PIL import Image

try:
    import imageio.v2 as imageio  # optional
except Exception:  # pragma: no cover
    imageio = None

def write_csv(path: str, step: int, pos: np.ndarray, vel: np.ndarray, mass: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        for i in range(pos.shape[0]):
            w.writerow([step, i, float(mass[i]), float(pos[i,0]), float(pos[i,1]), float(vel[i,0]), float(vel[i,1])])

def save_frame(path: str, surf_array) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(surf_array).save(path)

def frames_to_video(frames_dir: str, out_path: str, fps: int = 30) -> None:
    if imageio is None:
        raise RuntimeError("imageio not installed; cannot render video")
    files = sorted([os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith(".png")])
    imgs = [imageio.imread(f) for f in files]
    imageio.mimsave(out_path, imgs, fps=fps)
