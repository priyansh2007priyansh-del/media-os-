import cv2
import numpy as np


def calculate_motion_scores(frames):
    """Calculate optical-flow motion scores frame by frame."""

    results = []
    previous_gray = None
    frames_sampled = 0
    first_frame_dimensions = None

    for item in frames:
        frame = item["frame"]
        timestamp = float(item["timestamp_seconds"])

        frames_sampled += 1

        if first_frame_dimensions is None:
            first_frame_dimensions = list(frame.shape)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if previous_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                previous_gray,
                gray,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )

            magnitude, _ = cv2.cartToPolar(
                flow[..., 0],
                flow[..., 1],
            )

            results.append({
                "timestamp_seconds": timestamp,
                "motion_score": float(np.mean(magnitude)),
            })

        previous_gray = gray

    return results, frames_sampled, first_frame_dimensions
