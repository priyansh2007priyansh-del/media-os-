
import json
import shutil
import subprocess
import tempfile
import numpy as np
from pathlib import Path


def _empty_result(sample_rate):
    return {
        "audio_present": False,
        "sample_rate": sample_rate,
        "duration_seconds": 0.0,
        "windows": [],
        "peak_timestamps": [],
    }


def analyze_audio(
    video_path,
    sample_rate=16000,
    window_seconds=0.5,
    peak_percentile=90,
):
    """
    Stream audio from FFmpeg in small chunks.

    Calculates RMS energy without loading the entire audio
    track into memory.
    """

    path = Path(video_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    if sample_rate <= 0 or window_seconds <= 0:
        raise ValueError("Sample rate and window duration must be positive.")

    if not 0 < peak_percentile <= 100:
        raise ValueError("peak_percentile must be between 0 and 100.")

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise RuntimeError("FFmpeg is not available in PATH.")

    window_size = int(sample_rate * window_seconds)

    if window_size <= 0:
        raise ValueError("Window size is too small.")

    window_bytes = window_size * 4

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]

    windows = []
    energy_values = []
    pending = bytearray()
    total_samples = 0

    def process_window(raw_bytes):
        nonlocal total_samples

        audio = np.frombuffer(raw_bytes, dtype=np.float32)

        if audio.size == 0:
            return

        rms = float(
            np.sqrt(np.mean(np.square(audio), dtype=np.float64))
        )
        peak = float(np.max(np.abs(audio)))

        timestamp = total_samples / sample_rate

        windows.append({
            "timestamp_seconds": round(timestamp, 3),
            "rms_energy": round(rms, 6),
            "peak_amplitude": round(peak, 6),
        })

        energy_values.append(rms)
        total_samples += audio.size

    with tempfile.TemporaryFile() as error_file:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=error_file,
        )

        try:
            while True:
                data = process.stdout.read(65536)

                if not data:
                    break

                pending.extend(data)

                while len(pending) >= window_bytes:
                    raw_window = bytes(pending[:window_bytes])
                    del pending[:window_bytes]

                    process_window(raw_window)

            process.stdout.close()
            return_code = process.wait()

        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

        error_file.seek(0)
        error = error_file.read().decode(
            errors="replace"
        ).strip()

    if return_code != 0:
        if (
            "matches no streams" in error.lower()
            or "does not contain any stream" in error.lower()
        ):
            return _empty_result(sample_rate)

        raise RuntimeError(
            f"FFmpeg audio extraction failed: {error}"
        )

    # Process the final incomplete window.
    if pending:
        usable_bytes = len(pending) - (len(pending) % 4)

        if usable_bytes:
            process_window(bytes(pending[:usable_bytes]))

    if not energy_values:
        return _empty_result(sample_rate)

    energy_array = np.asarray(
        energy_values,
        dtype=np.float32,
    )

    threshold = float(
        np.percentile(energy_array, peak_percentile)
    )

    peak_timestamps = [
        window["timestamp_seconds"]
        for window in windows
        if window["rms_energy"] >= threshold and threshold > 0
    ]

    return {
        "audio_present": True,
        "sample_rate": sample_rate,
        "duration_seconds": round(
            total_samples / sample_rate, 3
        ),
        "window_seconds": window_seconds,
        "energy_threshold": round(threshold, 6),
        "windows": windows,
        "peak_timestamps": peak_timestamps,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze gameplay audio energy."
    )

    parser.add_argument("video", help="Input video path")
    args = parser.parse_args()

    analysis = analyze_audio(args.video)

    print(json.dumps({
        "audio_present": analysis["audio_present"],
        "duration_seconds": analysis["duration_seconds"],
        "peak_count": len(analysis["peak_timestamps"]),
        "peak_timestamps": analysis["peak_timestamps"][:20],
    }, indent=2))
