
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def iter_ffmpeg_frames(
    video_path,
    interval_seconds=5.0,
    width=480,
    height=270
):
    """Decode sequentially with FFmpeg and yield resized BGR frames."""

    path = Path(video_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")

    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg and FFprobe must be installed")

    probe = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    duration = float(
        json.loads(probe.stdout)["format"]["duration"]
    )

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(path),
        "-vf",
        f"fps=1/{interval_seconds},scale={width}:{height}",
        "-an",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1"
    ]

    frame_size = width * height * 3

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=frame_size * 2
    )

    try:
        frame_index = 0

        while True:
            raw_frame = process.stdout.read(frame_size)

            if len(raw_frame) != frame_size:
                break

            frame = np.frombuffer(
                raw_frame,
                dtype=np.uint8
            ).reshape((height, width, 3))

            timestamp = frame_index * interval_seconds
            frame_index += 1

            yield {
                "timestamp_seconds": round(timestamp, 3),
                "frame": frame
            }

        return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg frame extraction failed: {return_code}"
            )

    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

        if process.stdout:
            process.stdout.close()
