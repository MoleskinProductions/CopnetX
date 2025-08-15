from __future__ import annotations
from pathlib import Path
from typing import Iterator, Tuple, Optional
import subprocess, os
from PIL import Image

def sample_frames(video_path: str | Path, out_dir: str | Path, fps: float = 2.0, ffmpeg_cmd: str = "ffmpeg") -> Iterator[Tuple[int, str]]:
    """Sample frames using ffmpeg at `fps`. Yields (index, image_path)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "frame_%06d.png")
    cmd = [
        ffmpeg_cmd, "-y",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        pattern
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for i, p in enumerate(sorted(out_dir.glob("frame_*.png"))):
        yield i, str(p)

def image_size(path: str) -> Tuple[int, int]:
    with Image.open(path) as im:
        return im.size
