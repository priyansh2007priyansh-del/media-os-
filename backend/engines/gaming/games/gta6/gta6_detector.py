import argparse
import json

from backend.engines.gaming.shared.gaming_detector import (
    run_shared_gaming_detection,
)


def detect_gta6_events(video_path, frame_interval=2.0):
    """Run shared detection for GTA 6 footage."""

    return run_shared_gaming_detection(
        video_path=video_path,
        frame_interval=frame_interval,
        game_name="GTA 6",
        detector_name="GTA6 Shared Candidate Detector",
        classification_status=(
            "Shared signal-based candidate detection using optical flow "
            "and grouped audio energy peaks. Specific GTA 6 semantic "
            "event recognition is not implemented yet."
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GTA 6 gameplay event candidate detector"
    )

    parser.add_argument("video", help="Path to gameplay video")

    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Frame sampling interval in seconds",
    )

    args = parser.parse_args()

    result = detect_gta6_events(
        args.video,
        frame_interval=args.interval,
    )

    print(json.dumps(result, indent=4))