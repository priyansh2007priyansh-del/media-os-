
from collections import deque
import cv2
import numpy as np


class ReactionDetector:
    """
    MEDIA OS - REACTION DETECTOR V1.0

    Estimates visible facial reactions using:
    - Mouth movement
    - Mouth opening
    - Eyebrow movement
    - Facial region changes

    Prototype only: does not reliably identify emotions.
    """

    def __init__(self, history_size=8):
        self.history_size = history_size
        self.face_history = {}

    def get_face_features(self, frame, face):
        x, y, w, h = (
            int(face["x"]),
            int(face["y"]),
            int(face["w"]),
            int(face["h"])
        )

        height, width = frame.shape[:2]

        x = max(0, x)
        y = max(0, y)
        w = min(w, width - x)
        h = min(h, height - y)

        if w <= 0 or h <= 0:
            return None

        face_image = frame[y:y+h, x:x+w]

        if face_image.size == 0:
            return None

        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)

        # Lower face: mouth movement and opening.
        mouth = gray[int(h * 0.58):int(h * 0.90), :]

        # Upper face: eyebrow and eye-region movement.
        upper = gray[int(h * 0.15):int(h * 0.48), :]

        if mouth.size == 0 or upper.size == 0:
            return None

        mouth = cv2.resize(mouth, (64, 32))
        upper = cv2.resize(upper, (64, 24))

        mouth_open = float(
            np.std(mouth.astype(np.float32)) / 64.0
        )

        return {
            "mouth": mouth,
            "upper": upper,
            "mouth_open": mouth_open
        }

    def update(self, frame, tracks):
        results = []

        for face in tracks:
            face_id = face["id"]

            features = self.get_face_features(frame, face)

            if features is None:
                continue

            if face_id not in self.face_history:
                self.face_history[face_id] = deque(
                    maxlen=self.history_size
                )

            history = self.face_history[face_id]

            mouth_motion = 0.0
            upper_motion = 0.0

            if history:
                previous = history[-1]

                mouth_motion = float(
                    np.mean(
                        cv2.absdiff(
                            features["mouth"],
                            previous["mouth"]
                        )
                    ) / 255.0
                )

                upper_motion = float(
                    np.mean(
                        cv2.absdiff(
                            features["upper"],
                            previous["upper"]
                        )
                    ) / 255.0
                )

            history.append(features)

            # Relative visual reaction score.
            reaction_score = min(
                1.0,
                mouth_motion * 2.5 +
                upper_motion * 1.5
            )

            if reaction_score > 0.22:
                reaction = "STRONG_REACTION"
            elif reaction_score > 0.10:
                reaction = "FACIAL_MOVEMENT"
            else:
                reaction = "NEUTRAL_OR_STABLE"

            results.append({
                "face_id": face_id,
                "reaction": reaction,
                "reaction_score": round(reaction_score, 3),
                "mouth_motion": round(mouth_motion, 3),
                "upper_face_motion": round(upper_motion, 3),
                "status": "VISUAL_ESTIMATE"
            })

        return results

    def reset(self):
        self.face_history.clear()
