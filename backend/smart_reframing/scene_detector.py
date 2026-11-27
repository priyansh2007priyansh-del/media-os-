
import cv2
import numpy as np


class SceneDetector:
    """
    MEDIA OS - SCENE DETECTOR V1.0

    Detects visual shot changes using:
    - Histogram differences
    - Frame-to-frame visual changes

    Returns timestamps where a new visual shot may begin.
    """

    def __init__(self, threshold=0.42, min_scene_duration=1.0):
        self.threshold = threshold
        self.min_scene_duration = min_scene_duration

        self.previous_histogram = None
        self.last_scene_time = -min_scene_duration

    def calculate_histogram(self, frame):
        small = cv2.resize(frame, (320, 180))

        hsv = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2HSV
        )

        histogram = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [32, 32],
            [0, 180, 0, 256]
        )

        cv2.normalize(
            histogram,
            histogram,
            0,
            1,
            cv2.NORM_MINMAX
        )

        return histogram

    def update(self, frame, timestamp):
        histogram = self.calculate_histogram(frame)

        if self.previous_histogram is None:
            self.previous_histogram = histogram

            return {
                "scene_change": False,
                "timestamp": round(timestamp, 3),
                "difference": 0.0,
                "status": "INITIAL_FRAME"
            }

        difference = cv2.compareHist(
            self.previous_histogram,
            histogram,
            cv2.HISTCMP_BHATTACHARYYA
        )

        self.previous_histogram = histogram

        scene_change = (
            difference >= self.threshold
            and timestamp - self.last_scene_time
            >= self.min_scene_duration
        )

        if scene_change:
            self.last_scene_time = timestamp

        return {
            "scene_change": scene_change,
            "timestamp": round(timestamp, 3),
            "difference": round(float(difference), 4),
            "status": (
                "SCENE_CHANGE"
                if scene_change
                else "SAME_SCENE"
            )
        }

    def reset(self):
        self.previous_histogram = None
        self.last_scene_time = -self.min_scene_duration
