
import argparse
from pathlib import Path

import cv2


def iter_sampled_frames(
    video_path,
    interval_seconds=2.0,
    max_width=640,
    max_height=360
):
    """Seek to selected timestamps and yield one resized frame at a time."""

    path = Path(video_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than zero")

    if max_width <= 0 or max_height <= 0:
        raise ValueError("Maximum dimensions must be positive")

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

        if fps <= 0 or total_frames <= 0:
            raise RuntimeError("Could not read valid video metadata")

        duration = total_frames / fps
        timestamp = 0.0

        while timestamp < duration:
            capture.set(
                cv2.CAP_PROP_POS_MSEC,
                timestamp * 1000.0
            )

            success, frame = capture.read()

            if not success:
                timestamp += interval_seconds
                continue

            height, width = frame.shape[:2]

            scale = min(
                max_width / width,
                max_height / height,
                1.0
            )

            if scale < 1.0:
                new_width = max(1, int(width * scale))
                new_height = max(1, int(height * scale))

                frame = cv2.resize(
                    frame,
                    (new_width, new_height),
                    interpolation=cv2.INTER_AREA
                )

            yield {
                "timestamp_seconds": round(timestamp, 3),
                "frame": frame
            }

            timestamp += interval_seconds

    finally:
        capture.release()


def sample_frames(
    video_path,
    interval_seconds=2.0,
    max_width=640,
    max_height=360
):
    """Compatibility wrapper that returns all sampled frames."""

    return list(
        iter_sampled_frames(
            video_path,
            interval_seconds,
            max_width,
            max_height
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample video frames at fixed time intervals"
    )

    parser.add_argument("video")
    parser.add_argument("--interval", type=float, default=2.0)

    args = parser.parse_args()

    count = 0
    first_dimensions = None

    for item in iter_sampled_frames(
        args.video,
        interval_seconds=args.interval
    ):
        count += 1

        if first_dimensions is None:
            first_dimensions = list(item["frame"].shape)

    print(f"Frames sampled: {count}")
    print(f"First frame dimensions: {first_dimensions}")
