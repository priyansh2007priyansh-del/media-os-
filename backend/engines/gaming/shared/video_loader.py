
import json
import shutil
import subprocess
from pathlib import Path


def _parse_fps(value):
    if not value or value == "0/0":
        return 0.0

    try:
        numerator, denominator = value.split("/")
        denominator = float(denominator)
        return float(numerator) / denominator if denominator else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(video_path):
    """Read video metadata using FFprobe without loading the video into RAM."""

    path = Path(video_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe is not available in PATH.")

    command = [
        ffprobe,
        "-v", "error",
        "-show_entries",
        "format=duration,bit_rate,size:"
        "stream=codec_type,codec_name,width,height,"
        "avg_frame_rate,r_frame_rate,nb_frames,duration,pix_fmt",
        "-of", "json",
        str(path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"FFprobe failed: {result.stderr.strip()}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("FFprobe returned invalid JSON.") from exc

    streams = data.get("streams", [])
    format_data = data.get("format", {})

    video = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )
    audio = next(
        (s for s in streams if s.get("codec_type") == "audio"), None
    )

    if video is None:
        raise ValueError(f"No video stream found: {path.name}")

    duration_value = format_data.get("duration") or video.get("duration")
    duration = float(duration_value) if duration_value else 0.0

    fps = _parse_fps(
        video.get("avg_frame_rate") or video.get("r_frame_rate")
    )

    return {
        "file_name": path.name,
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "duration_seconds": duration,
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "fps": round(fps, 3),
        "video_codec": video.get("codec_name"),
        "audio_present": audio is not None,
        "audio_codec": audio.get("codec_name") if audio else None,
        "pixel_format": video.get("pix_fmt"),
        "bitrate": format_data.get("bit_rate"),
        "frame_count": video.get("nb_frames"),
    }


if __name__ == "__main__":
    import argparse
    from pprint import pprint

    parser = argparse.ArgumentParser(
        description="Inspect video metadata for Media OS Gaming."
    )
    parser.add_argument("video", help="Path to the input video")
    args = parser.parse_args()

    pprint(probe_video(args.video))
