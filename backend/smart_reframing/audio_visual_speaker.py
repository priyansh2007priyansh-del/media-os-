
from collections import deque


class AudioVisualSpeakerDetector:
    """
    Media OS - Audio Visual Speaker Detector V2.0

    Combines:
    - Visual speaking activity estimates
    - Audio activity gating
    - Temporal score smoothing
    - Minimum visual activity
    - Stable speaker switching
    - Stale history cleanup

    Audio activity is not speech recognition.
    Results are estimates, not verified diarization.
    """

    def __init__(
        self,
        history_size=8,
        switch_margin=0.10,
        min_visual_activity=0.08,
        switch_confirmation_frames=4,
        max_inactive_frames=15,
    ):
        self.history_size = history_size
        self.switch_margin = switch_margin
        self.min_visual_activity = min_visual_activity
        self.switch_confirmation_frames = (
            switch_confirmation_frames
        )
        self.max_inactive_frames = max_inactive_frames

        self.score_history = {}

        self.previous_speaker_id = None
        self.pending_speaker_id = None
        self.pending_switch_count = 0

        self.inactive_frames = 0

    def clear_speaker_state(self):
        self.previous_speaker_id = None
        self.pending_speaker_id = None
        self.pending_switch_count = 0

    def update(self, visual_result, audio_active):

        visual_scores = visual_result.get("scores", {})

        if not audio_active:
            self.inactive_frames += 1

            if self.inactive_frames >= self.max_inactive_frames:
                self.clear_speaker_state()
                self.score_history.clear()

            return {
                "speaker_id": None,
                "confidence": 0.0,
                "scores": {},
                "audio_active": False,
                "status": "NO_AUDIO_ACTIVITY",
            }

        self.inactive_frames = 0

        if not visual_scores:
            return {
                "speaker_id": None,
                "confidence": 0.0,
                "scores": {},
                "audio_active": True,
                "status": "NO_FACE",
            }

        current_scores = {}

        for face_id, visual_score in visual_scores.items():

            visual_score = max(
                0.0,
                min(float(visual_score), 1.0)
            )

            if face_id not in self.score_history:
                self.score_history[face_id] = deque(
                    maxlen=self.history_size
                )

            history = self.score_history[face_id]
            history.append(visual_score)

            current_scores[face_id] = sum(history) / len(history)

        # Remove history for faces no longer visible.
        stale_ids = [
            face_id
            for face_id in self.score_history
            if face_id not in visual_scores
        ]

        for face_id in stale_ids:
            del self.score_history[face_id]

        candidate_id = max(
            current_scores,
            key=current_scores.get
        )

        candidate_score = current_scores[candidate_id]

        # Reject weak visual evidence.
        if candidate_score < self.min_visual_activity:

            self.pending_speaker_id = None
            self.pending_switch_count = 0

            return {
                "speaker_id": None,
                "confidence": 0.0,
                "scores": {
                    face_id: round(score, 4)
                    for face_id, score in current_scores.items()
                },
                "audio_active": True,
                "status": "LOW_VISUAL_ACTIVITY",
            }

        # Initial speaker selection.
        if self.previous_speaker_id is None:
            selected_id = candidate_id
            self.previous_speaker_id = selected_id

        # Keep the current speaker unless another face
        # has sufficiently stronger visual evidence.
        elif candidate_id == self.previous_speaker_id:
            selected_id = self.previous_speaker_id

            self.pending_speaker_id = None
            self.pending_switch_count = 0

        else:
            current_score = current_scores.get(
                self.previous_speaker_id,
                0.0
            )

            if candidate_score >= current_score + self.switch_margin:

                if self.pending_speaker_id == candidate_id:
                    self.pending_switch_count += 1
                else:
                    self.pending_speaker_id = candidate_id
                    self.pending_switch_count = 1

                if (
                    self.pending_switch_count
                    >= self.switch_confirmation_frames
                ):
                    self.previous_speaker_id = candidate_id
                    self.pending_speaker_id = None
                    self.pending_switch_count = 0

            else:
                self.pending_speaker_id = None
                self.pending_switch_count = 0

            selected_id = self.previous_speaker_id

        selected_score = current_scores.get(selected_id, 0.0)

        other_scores = [
            score
            for face_id, score in current_scores.items()
            if face_id != selected_id
        ]

        strongest_other = max(other_scores) if other_scores else 0.0

        margin = max(
            0.0,
            selected_score - strongest_other
        )

        confidence = min(
            selected_score * 0.6 + margin * 1.5,
            1.0
        )

        return {
            "speaker_id": selected_id,
            "confidence": round(confidence, 3),
            "scores": {
                face_id: round(score, 4)
                for face_id, score in current_scores.items()
            },
            "audio_active": True,
            "status": "AUDIO_VISUAL_ESTIMATE",
        }

    def reset(self):
        self.score_history.clear()
        self.clear_speaker_state()
        self.inactive_frames = 0
