
import cv2
import numpy as np


class SceneDetector:
    """
    MEDIA OS - SCENE DETECTOR V1.1

    Combines:
    - HSV histogram difference
    - Grayscale pixel difference
    - Adaptive thresholding
    - Minimum scene duration

    Detects possible visual shot transitions.
    """

    def __init__(
        self,
        histogram_threshold=0.24,
        pixel_threshold=0.16,
        strong_histogram_threshold=0.38,
        min_scene_duration=0.7
    ):
        self.histogram_threshold = histogram_threshold
        self.pixel_threshold = pixel_threshold
        self.strong_histogram_threshold = strong_histogram_threshold
        self.min_scene_duration = min_scene_duration

        self.previous_histogram = None
        self.previous_gray = None

        self.last_scene_time = -min_scene_duration
        self.noise_history = []

    def prepare_frame(self, frame):
        small = cv2.resize(frame, (320, 180))

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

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

        return histogram, gray

    def update(self, frame, timestamp):
        histogram, gray = self.prepare_frame(frame)

        if self.previous_histogram is None:
            self.previous_histogram = histogram
            self.previous_gray = gray

            return {
                "scene_change": False,
                "timestamp": round(timestamp, 3),
                "histogram_difference": 0.0,
                "pixel_difference": 0.0,
                "score": 0.0,
                "status": "INITIAL_FRAME"
            }

        histogram_difference = cv2.compareHist(
            self.previous_histogram,
            histogram,
            cv2.HISTCMP_BHATTACHARYYA
        )

        pixel_difference = float(
            np.mean(
                cv2.absdiff(self.previous_gray, gray)
            ) / 255.0
        )

        self.previous_histogram = histogram
        self.previous_gray = gray

        score = (
            0.65 * histogram_difference
            + 0.35 * pixel_difference
        )

        # Learn the normal visual-change level.
        self.noise_history.append(score)

        if len(self.noise_history) > 60:
            self.noise_history.pop(0)

        adaptive_threshold = self.histogram_threshold

        if len(self.noise_history) >= 10:
            normal_change = float(np.median(self.noise_history))
            adaptive_threshold = max(
                self.histogram_threshold,
                normal_change * 2.5
            )

        # Require both signals for ordinary cuts.
        normal_cut = (
            histogram_difference >= adaptive_threshold
            and pixel_difference >= self.pixel_threshold
        )

        # Allow a very large histogram change to trigger independently.
        strong_cut = (
            histogram_difference >= self.strong_histogram_threshold
        )

        cooldown_passed = (
            timestamp - self.last_scene_time
            >= self.min_scene_duration
        )

        scene_change = (
            (normal_cut or strong_cut)
            and cooldown_passed
        )

        if scene_change:
            self.last_scene_time = timestamp

        return {
            "scene_change": scene_change,
            "timestamp": round(timestamp, 3),
            "histogram_difference": round(
                float(histogram_difference), 4
            ),
            "pixel_difference": round(
                pixel_difference, 4
            ),
            "score": round(float(score), 4),
            "adaptive_threshold": round(
                float(adaptive_threshold), 4
            ),
            "status": (
                "SCENE_CHANGE"
                if scene_change
                else "SAME_SCENE"
            )
        }

    def reset(self):
        self.previous_histogram = None
        self.previous_gray = None
        self.last_scene_time = -self.min_scene_duration
        self.noise_history.clear()
