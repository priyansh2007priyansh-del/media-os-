
import cv2
import numpy as np
from collections import deque


class ActiveSpeakerDetector:
    """
    Media OS - Active Speaker Detector V2.0

    Estimates visual speaking activity using:
    - Mouth-region temporal movement
    - Upper-face movement compensation
    - Smoothed per-face scores
    - Short tracking interruption recovery

    This is a visual estimate, not a verified
    active-speaker recognition model.
    """

    def __init__(
        self,
        history_size=5,
        max_missing_frames=8,
        mouth_motion_weight=0.65,
        motion_threshold=0.006,
        motion_scale=0.035,
    ):
        self.history_size = history_size
        self.max_missing_frames = max_missing_frames

        self.mouth_motion_weight = mouth_motion_weight
        self.motion_threshold = motion_threshold
        self.motion_scale = motion_scale

        self.face_history = {}
        self.last_scores = {}

        self.frame_index = 0

    def extract_region(self, frame, face, y1_ratio, y2_ratio):
        x = int(face["x"])
        y = int(face["y"])
        w = int(face["w"])
        h = int(face["h"])

        height, width = frame.shape[:2]

        x1 = max(0, min(x + int(w * 0.20), width))
        x2 = max(0, min(x + int(w * 0.80), width))

        y1 = max(0, min(y + int(h * y1_ratio), height))
        y2 = max(0, min(y + int(h * y2_ratio), height))

        if x2 <= x1 or y2 <= y1:
            return None

        region = frame[y1:y2, x1:x2]

        if region.size == 0:
            return None

        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        gray = cv2.resize(
            gray,
            (64, 32),
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        return gray

    @staticmethod
    def calculate_motion(previous, current):
        if previous is None or current is None:
            return 0.0

        difference = cv2.absdiff(previous, current)

        # Reduce sensitivity to uniform brightness changes.
        median_difference = float(np.median(difference))

        adjusted = np.maximum(
            difference.astype(np.float32) - median_difference,
            0
        )

        return float(np.mean(adjusted) / 255.0)

    def calculate_visual_score(
        self,
        previous_mouth,
        current_mouth,
        previous_upper,
        current_upper,
    ):
        mouth_motion = self.calculate_motion(
            previous_mouth,
            current_mouth
        )

        upper_motion = self.calculate_motion(
            previous_upper,
            current_upper
        )

        # Reduce the effect of general face/head movement.
        articulation_motion = max(
            0.0,
            mouth_motion - (
                upper_motion * self.mouth_motion_weight
            )
        )

        score = (
            articulation_motion - self.motion_threshold
        ) / self.motion_scale

        return max(0.0, min(float(score), 1.0))

    def update(self, frame, tracks):
        if frame is None:
            raise ValueError("Invalid frame supplied to speaker detector.")

        self.frame_index += 1

        scores = {}
        visible_ids = set()

        for face in tracks:
            face_id = face["id"]
            visible_ids.add(face_id)

            mouth = self.extract_region(
                frame,
                face,
                0.58,
                0.92
            )

            upper = self.extract_region(
                frame,
                face,
                0.20,
                0.50
            )

            if mouth is None or upper is None:
                continue

            state = self.face_history.get(face_id)

            # Create a fresh history for new or stale tracks.
            if (
                state is None
                or self.frame_index - state["last_seen"] >
                self.max_missing_frames
            ):
                state = {
                    "previous_mouth": None,
                    "previous_upper": None,
                    "scores": deque(maxlen=self.history_size),
                    "last_seen": self.frame_index,
                }

                self.face_history[face_id] = state

            raw_score = self.calculate_visual_score(
                state["previous_mouth"],
                mouth,
                state["previous_upper"],
                upper,
            )

            state["scores"].append(raw_score)

            state["previous_mouth"] = mouth
            state["previous_upper"] = upper
            state["last_seen"] = self.frame_index

            smoothed_score = float(
                np.mean(state["scores"])
            )

            scores[face_id] = smoothed_score

        # Remove old histories after prolonged disappearance.
        expired_ids = [
            face_id
            for face_id, state in self.face_history.items()
            if self.frame_index - state["last_seen"] >
            self.max_missing_frames
        ]

        for face_id in expired_ids:
            del self.face_history[face_id]

        self.last_scores = scores

        if not scores:
            return {
                "speaker_id": None,
                "confidence": 0.0,
                "scores": {},
                "status": "NO_FACE",
            }

        speaker_id = max(scores, key=scores.get)

        ordered_scores = sorted(
            scores.values(),
            reverse=True
        )

        if len(ordered_scores) > 1:
            difference = (
                ordered_scores[0] - ordered_scores[1]
            )
        else:
            difference = ordered_scores[0]

        confidence = max(
            0.0,
            min(difference * 2.0, 1.0)
        )

        return {
            "speaker_id": speaker_id,
            "confidence": round(confidence, 3),
            "scores": {
                face_id: round(score, 4)
                for face_id, score in scores.items()
            },
            "status": "VISUAL_MOTION_ESTIMATE",
        }

    def reset(self):
        self.face_history.clear()
        self.last_scores.clear()
        self.frame_index = 0
