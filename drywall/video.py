"""Writing rendered frames to an animated GIF (Pillow only, so no ffmpeg is needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def save_gif(frames, path, fps: float = 10) -> Path:
    """Save a list of RGB uint8 frames as a looping GIF and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
    )
    return path
