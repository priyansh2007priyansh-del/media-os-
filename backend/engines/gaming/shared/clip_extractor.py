
import shutil
import subprocess
from pathlib import Path


def extract_clip(
    video_path,
    start_seconds,
    end_seconds,
    output_path,
    video_codec="libx264",
    preset="veryfast",
    crf=20,
):
    """
    Extract a video segment using FFmpeg.

    Re-encodes the segment for accurate clip boundaries.
    """

    source = Path(video_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Input video not found: {source}")

    if start_seconds < 0:
        raise ValueError("Start time cannot be negative.")

    if end_seconds <= start_seconds:
        raise ValueError("End time must be greater than start time.")

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise RuntimeError("FFmpeg is not available in PATH.")

    duration = end_seconds - start_seconds
    destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-ss", str(start_seconds),
        "-i", str(source),
        "-t", str(duration),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", video_codec,
        "-preset", preset,
        "-crf", str(crf),
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(destination),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Clip extraction failed: {result.stderr.strip()}"
        )

    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("FFmpeg did not produce a valid output file.")

    return {
        "output_path": str(destination),
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "duration_seconds": duration,
        "file_size_bytes": destination.stat().st_size,
    }


if __name__ == "__main__":
    import argparse
    from pprint import pprint

    parser = argparse.ArgumentParser(
        description="Extract gameplay clips for Media OS."
    )
    parser.add_argument("video", help="Input video path")
    parser.add_argument("start", type=float, help="Clip start time in seconds")
    parser.add_argument("end", type=float, help="Clip end time in seconds")
    parser.add_argument("output", help="Output MP4 path")

    args = parser.parse_args()

    result = extract_clip(
        args.video,
        args.start,
        args.end,
        args.output,
    )

    pprint(result)
