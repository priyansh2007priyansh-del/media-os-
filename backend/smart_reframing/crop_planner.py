
class CropPlanner:
    """
    Media OS - Smart Crop Planner V1.6

    Persistent face-switch acceleration with off-screen
    face recovery and stabilized normal tracking.
    """

    def __init__(
        self,
        output_width=1080,
        output_height=1920,
        smoothing=0.08,
        switch_smoothing=0.22,
        face_priority=0.65,
        center_x=0.5,
        center_y=0.38,
        max_speed=16,
        switch_speed=64,
        recovery_speed=96,
        recovery_smoothing=0.45,
        dead_zone=12,
        transition_tolerance=80,
        speaker_confidence_threshold=0.20,
        speaker_bonus=0.50,
        switch_margin=0.18,
    ):
        self.output_width = output_width
        self.output_height = output_height

        self.smoothing = smoothing
        self.switch_smoothing = switch_smoothing
        self.recovery_smoothing = recovery_smoothing
        self.face_priority = face_priority

        self.center_x = center_x
        self.center_y = center_y

        self.max_speed = max_speed
        self.switch_speed = switch_speed
        self.recovery_speed = recovery_speed
        self.dead_zone = dead_zone
        self.transition_tolerance = transition_tolerance

        self.speaker_confidence_threshold = (
            speaker_confidence_threshold
        )
        self.speaker_bonus = speaker_bonus
        self.switch_margin = switch_margin

        self.previous_x = None
        self.previous_y = None
        self.active_face_id = None

        self.transition_active = False
        self.transition_face_id = None

    def calculate_crop_dimensions(self, frame_width, frame_height):
        target_ratio = self.output_width / self.output_height
        source_ratio = frame_width / frame_height

        if source_ratio > target_ratio:
            crop_height = frame_height
            crop_width = int(crop_height * target_ratio)
        else:
            crop_width = frame_width
            crop_height = int(crop_width / target_ratio)

        return crop_width, crop_height

    def select_face(
        self,
        tracks,
        frame_width,
        frame_height,
        speaker_id=None,
        speaker_confidence=0.0,
    ):
        if not tracks:
            return None

        scored_faces = []

        speaker_is_confident = (
            speaker_id is not None
            and speaker_confidence >= self.speaker_confidence_threshold
        )

        for face in tracks:
            x = face["x"]
            y = face["y"]
            w = face["w"]
            h = face["h"]

            if w <= 0 or h <= 0:
                continue

            area = w * h
            confidence = face.get("confidence", 0.5)
            hits = face.get("hits", 1)

            normalized_area = area / (frame_width * frame_height)

            size_score = min(normalized_area / 0.08, 1.0)
            tracking_score = min(hits / 10.0, 1.0)

            score = (
                size_score * 0.40
                + confidence * 0.35
                + tracking_score * 0.25
            )

            if face.get("id") == self.active_face_id:
                score += 0.12

            if (
                speaker_is_confident
                and face.get("id") == speaker_id
            ):
                score += self.speaker_bonus * min(
                    speaker_confidence, 1.0
                )

            face_center_x = x + w / 2
            face_center_y = y + h / 2

            margin_x = frame_width * 0.03
            margin_y = frame_height * 0.03

            if (
                face_center_x < margin_x
                or face_center_x > frame_width - margin_x
                or face_center_y < margin_y
                or face_center_y > frame_height - margin_y
            ):
                score -= 0.10

            scored_faces.append((score, face))

        if not scored_faces:
            return None

        scored_faces.sort(
            key=lambda item: item[0],
            reverse=True
        )

        best_score, best_face = scored_faces[0]

        current_face = None
        current_score = None

        for score, face in scored_faces:
            if face.get("id") == self.active_face_id:
                current_face = face
                current_score = score
                break

        if (
            current_face is not None
            and current_score is not None
            and best_face.get("id") != self.active_face_id
            and best_score < current_score + self.switch_margin
        ):
            return current_face

        return best_face

    def calculate_target_position(
        self,
        face,
        crop_width,
        crop_height,
        frame_width,
        frame_height,
    ):
        face_center_x = face["x"] + face["w"] / 2
        face_center_y = face["y"] + face["h"] / 2

        target_x = face_center_x - crop_width * self.center_x
        target_y = face_center_y - crop_height * self.center_y

        max_x = max(0, frame_width - crop_width)
        max_y = max(0, frame_height - crop_height)

        target_x = max(0, min(target_x, max_x))
        target_y = max(0, min(target_y, max_y))

        return target_x, target_y

    def face_outside_crop(
        self,
        face,
        crop_x,
        crop_y,
        crop_width,
        crop_height,
    ):
        face_left = face["x"]
        face_right = face_left + face["w"]
        face_top = face["y"]
        face_bottom = face_top + face["h"]

        crop_right = crop_x + crop_width
        crop_bottom = crop_y + crop_height

        return (
            face_right <= crop_x
            or face_left >= crop_right
            or face_bottom <= crop_y
            or face_top >= crop_bottom
        )

    def smooth_position(
        self,
        target_x,
        target_y,
        face_switch=False,
        recovery=False,
    ):
        if self.previous_x is None:
            self.previous_x = target_x
            self.previous_y = target_y

        else:
            dx = target_x - self.previous_x
            dy = target_y - self.previous_y

            if abs(dx) < self.dead_zone:
                dx = 0

            if abs(dy) < self.dead_zone:
                dy = 0

            if recovery:
                smoothing_factor = self.recovery_smoothing
                speed_limit = self.recovery_speed

            elif face_switch:
                smoothing_factor = self.switch_smoothing
                speed_limit = self.switch_speed

            else:
                smoothing_factor = self.smoothing
                speed_limit = self.max_speed

            move_x = dx * smoothing_factor
            move_y = dy * smoothing_factor

            move_x = max(
                -speed_limit,
                min(move_x, speed_limit)
            )

            move_y = max(
                -speed_limit,
                min(move_y, speed_limit)
            )

            self.previous_x += move_x
            self.previous_y += move_y

        return int(self.previous_x), int(self.previous_y)

    def plan(
        self,
        tracks,
        frame_width,
        frame_height,
        speaker_id=None,
        speaker_confidence=0.0,
    ):
        crop_width, crop_height = self.calculate_crop_dimensions(
            frame_width, frame_height
        )

        selected_face = self.select_face(
            tracks,
            frame_width,
            frame_height,
            speaker_id,
            speaker_confidence,
        )

        if selected_face is None:

            if self.previous_x is None:
                target_x = (frame_width - crop_width) // 2
                target_y = (frame_height - crop_height) // 2
            else:
                target_x = self.previous_x
                target_y = self.previous_y

            crop_x, crop_y = self.smooth_position(
                target_x,
                target_y,
                face_switch=False,
            )

            self.transition_active = False
            self.transition_face_id = None

            return {
                "face_id": None,
                "crop_x": crop_x,
                "crop_y": crop_y,
                "crop_width": crop_width,
                "crop_height": crop_height,
                "speaker_priority": False,
                "status": "NO_FACE",
            }

        selected_face_id = selected_face.get("id")

        face_switch = (
            self.active_face_id is not None
            and selected_face_id != self.active_face_id
        )

        if face_switch:
            self.transition_active = True
            self.transition_face_id = selected_face_id

        elif (
            self.transition_active
            and selected_face_id != self.transition_face_id
        ):
            self.transition_face_id = selected_face_id

        speaker_priority_applied = (
            speaker_id is not None
            and selected_face_id == speaker_id
            and speaker_confidence >= self.speaker_confidence_threshold
        )

        target_x, target_y = self.calculate_target_position(
            selected_face,
            crop_width,
            crop_height,
            frame_width,
            frame_height,
        )

        recovery = (
            self.previous_x is not None
            and self.face_outside_crop(
                selected_face,
                self.previous_x,
                self.previous_y,
                crop_width,
                crop_height,
            )
        )

        crop_x, crop_y = self.smooth_position(
            target_x,
            target_y,
            face_switch=self.transition_active,
            recovery=recovery,
        )

        transition_distance = max(
            abs(target_x - crop_x),
            abs(target_y - crop_y),
        )

        if (
            self.transition_active
            and transition_distance <= self.transition_tolerance
        ):
            self.transition_active = False
            self.transition_face_id = None

        self.active_face_id = selected_face_id

        return {
            "face_id": self.active_face_id,
            "crop_x": crop_x,
            "crop_y": crop_y,
            "crop_width": crop_width,
            "crop_height": crop_height,
            "speaker_priority": speaker_priority_applied,
            "status": (
                "RECOVERY_TRACKED"
                if recovery
                else "TRANSITION_TRACKED"
                if self.transition_active
                else "SPEAKER_TRACKED"
                if speaker_priority_applied
                else "FACE_TRACKED"
            ),
        }

    def reset(self):
        self.previous_x = None
        self.previous_y = None
        self.active_face_id = None
        self.transition_active = False
        self.transition_face_id = None
