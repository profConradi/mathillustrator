"""Video export: frames drawn by Pillow (``_raster``) piped into ffmpeg; GIF fallback."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from ._raster import draw


def ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # optional: pip install imageio-ffmpeg
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def has_ffmpeg() -> bool:
    return ffmpeg() is not None


def write_video(frames, path, fps: float) -> str:
    """``frames`` yields (layers, (w, h)). The format follows the file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".gif" or ffmpeg() is None:
        if suffix != ".gif":
            path = path.with_suffix(".gif")
        return _gif(frames, path, fps)
    exe = ffmpeg()
    proc = None
    try:
        for layers, size in frames:
            img = draw(layers, size)[..., :3]
            if proc is None:
                h, w = img.shape[:2]
                codec = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32"] if suffix == ".webm" else \
                        ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]
                proc = subprocess.Popen(
                    [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                     "-r", f"{fps:g}", "-i", "-", *codec, str(path)],
                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            proc.stdin.write(np.ascontiguousarray(img).tobytes())
    finally:
        if proc is not None:
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {err.strip()[-400:]}")
    return str(path)


def _gif(frames, path: Path, fps: float) -> str:
    from PIL import Image

    imgs = [Image.fromarray(draw(layers, size)[..., :3]) for layers, size in frames]
    if not imgs:
        raise ValueError("no frames")
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    return str(path)
