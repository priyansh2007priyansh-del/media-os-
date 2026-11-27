
import subprocess
from pathlib import Path

import numpy as np


class AudioActivityDetector:
    """
    Media OS - Audio Activity Detector V1.0

    Extracts mono PCM audio with FFmpeg and measures
    short-window audio energy.

    This is an audio activity estimator, not a
    speech recognizer or production VAD.
    """

    def __init__(
        self,
        sample_rate=16000,
        frame_duration_ms=20,
        threshold=0.012,
    ):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.threshold = threshold

        self.samples_per_frame = int(
            sample_rate * frame_duration_ms / 1000
        )

    def extract_audio(self, video_path):
        command = [
            "ffmpeg",
            "-v", "error",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", str(self.sample_rate),
            "-f", "s16le",
            "pipe:1",
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        if result.returncode != 0:
            stderr_text = result.stderr.decode("utf-8", errors="replace").lower()
            no_audio_markers = (
                "does not contain any stream",
                "matches no streams",
            )
            if Path(video_path).is_file() and any(
                marker in stderr_text for marker in no_audio_markers
            ):
                return np.empty(0, dtype=np.float32)

            raise subprocess.CalledProcessError(
                result.returncode,
                command,
                output=result.stdout,
                stderr=result.stderr,
            )

        audio = np.frombuffer(result.stdout, dtype="<i2")
        audio = audio.astype(np.float32) / 32768.0

        return audio

    def analyze(self, audio, start_time=0.0):
        frame_size = self.samples_per_frame
        frame_count = len(audio) // frame_size

        results = []

        for index in range(frame_count):
            start = index * frame_size
            end = start + frame_size

            frame = audio[start:end]

            rms = float(np.sqrt(np.mean(frame ** 2)))

            speech_active = rms >= self.threshold

            timestamp = (
                start_time
                + index * self.frame_duration_ms / 1000.0
            )

            results.append({
                "timestamp": round(timestamp, 3),
                "rms": round(rms, 5),
                "speech_active": speech_active,
            })

        return results

    def analyze_video(self, video_path, start_time=0.0, duration=20.0):
        audio = self.extract_audio(video_path)

        if len(audio) == 0:
            return []

        start_sample = int(start_time * self.sample_rate)
        end_sample = int(
            (start_time + duration) * self.sample_rate
        )

        selected_audio = audio[start_sample:end_sample]

        if len(selected_audio) == 0:
            return []

        return self.analyze(
            selected_audio,
            start_time=start_time,
        )
