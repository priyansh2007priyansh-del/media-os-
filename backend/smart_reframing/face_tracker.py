
import math


class FaceTracker:
    """
    Media OS - Face Tracker V1.0

    Matches face detections across frames using:
    - Bounding-box IoU
    - Face-center distance
    - Track persistence

    Detection format:
    {
        "x": 100,
        "y": 120,
        "w": 80,
        "h": 80,
        "confidence": 0.95
    }
    """

    def __init__(
        self,
        max_missed_frames=10,
        min_match_score=0.25
    ):
        self.max_missed_frames = max_missed_frames
        self.min_match_score = min_match_score

        self.tracks = {}
        self.next_track_id = 1

    @staticmethod
    def calculate_iou(box_a, box_b):
        ax1, ay1 = box_a["x"], box_a["y"]
        ax2 = ax1 + box_a["w"]
        ay2 = ay1 + box_a["h"]

        bx1, by1 = box_b["x"], box_b["y"]
        bx2 = bx1 + box_b["w"]
        by2 = by1 + box_b["h"]

        intersection_x1 = max(ax1, bx1)
        intersection_y1 = max(ay1, by1)
        intersection_x2 = min(ax2, bx2)
        intersection_y2 = min(ay2, by2)

        intersection_w = max(0, intersection_x2 - intersection_x1)
        intersection_h = max(0, intersection_y2 - intersection_y1)

        intersection = intersection_w * intersection_h

        area_a = box_a["w"] * box_a["h"]
        area_b = box_b["w"] * box_b["h"]

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    @staticmethod
    def calculate_center_distance(box_a, box_b, frame_width, frame_height):
        center_ax = box_a["x"] + box_a["w"] / 2
        center_ay = box_a["y"] + box_a["h"] / 2

        center_bx = box_b["x"] + box_b["w"] / 2
        center_by = box_b["y"] + box_b["h"] / 2

        distance = math.sqrt(
            (center_ax - center_bx) ** 2 +
            (center_ay - center_by) ** 2
        )

        diagonal = math.sqrt(
            frame_width ** 2 + frame_height ** 2
        )

        if diagonal == 0:
            return 1.0

        return distance / diagonal

    def calculate_match_score(
        self,
        previous_box,
        current_box,
        frame_width,
        frame_height
    ):
        iou = self.calculate_iou(
            previous_box,
            current_box
        )

        distance = self.calculate_center_distance(
            previous_box,
            current_box,
            frame_width,
            frame_height
        )

        distance_score = max(0.0, 1.0 - distance / 0.25)

        return (iou * 0.65) + (distance_score * 0.35)

    def update(
        self,
        detections,
        frame_width,
        frame_height
    ):
        """
        Update tracker with detections from one frame.

        Returns a list of tracked faces with stable IDs.
        """

        for track in self.tracks.values():
            track["missed_frames"] += 1

        possible_matches = []

        for track_id, track in self.tracks.items():
            for detection_index, detection in enumerate(detections):

                score = self.calculate_match_score(
                    track["box"],
                    detection,
                    frame_width,
                    frame_height
                )

                if score >= self.min_match_score:
                    possible_matches.append(
                        (score, track_id, detection_index)
                    )

        possible_matches.sort(
            key=lambda item: item[0],
            reverse=True
        )

        matched_tracks = set()
        matched_detections = set()

        for score, track_id, detection_index in possible_matches:

            if track_id in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            detection = detections[detection_index]

            track = self.tracks[track_id]

            track["box"] = detection.copy()
            track["confidence"] = detection.get("confidence", 0.0)
            track["missed_frames"] = 0
            track["hits"] += 1

            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        # Create new tracks for unmatched detections.
        for index, detection in enumerate(detections):

            if index in matched_detections:
                continue

            track_id = self.next_track_id
            self.next_track_id += 1

            self.tracks[track_id] = {
                "id": track_id,
                "box": detection.copy(),
                "confidence": detection.get("confidence", 0.0),
                "missed_frames": 0,
                "hits": 1
            }

        # Remove tracks that have disappeared for too long.
        expired_tracks = [
            track_id
            for track_id, track in self.tracks.items()
            if track["missed_frames"] > self.max_missed_frames
        ]

        for track_id in expired_tracks:
            del self.tracks[track_id]

        # Return currently visible tracks.
        results = []

        for track in self.tracks.values():

            if track["missed_frames"] == 0:
                results.append({
                    "id": track["id"],
                    "x": track["box"]["x"],
                    "y": track["box"]["y"],
                    "w": track["box"]["w"],
                    "h": track["box"]["h"],
                    "confidence": track["confidence"],
                    "hits": track["hits"]
                })

        return results

    def reset(self):
        self.tracks.clear()
        self.next_track_id = 1
