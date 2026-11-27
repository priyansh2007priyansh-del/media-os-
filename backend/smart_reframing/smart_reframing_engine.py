
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.smart_reframing.face_detector import FaceDetector
from backend.smart_reframing.face_tracker import FaceTracker
from backend.smart_reframing.speaker_detector import ActiveSpeakerDetector
from backend.smart_reframing.audio_visual_speaker import AudioVisualSpeakerDetector
from backend.smart_reframing.reaction_detector import ReactionDetector
from backend.smart_reframing.scene_detector_v1_1 import SceneDetector
from backend.smart_reframing.crop_planner import CropPlanner


class SmartReframingEngine:
    """
    MEDIA OS - SMART REFRAMING ENGINE V1.1

    Integrated face tracking, speaker estimation,
    reaction analysis, scene detection and speaker-aware cropping.
    """

    def __init__(self, frame_width, frame_height, fps=25):

        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps

        print("Initializing Smart Reframing Engine V1.1...")

        self.face_detector = FaceDetector()
        self.face_tracker = FaceTracker()

        self.visual_speaker_detector = ActiveSpeakerDetector()
        self.audio_visual_speaker_detector = AudioVisualSpeakerDetector()

        self.reaction_detector = ReactionDetector()
        self.scene_detector = SceneDetector()

        self.crop_planner = CropPlanner()

        self.frame_count = 0

        print("Smart Reframing Engine V1.1 initialized.")

    def process_frame(self, frame, timestamp, audio_active=False):

        if frame is None:
            raise ValueError("Invalid video frame.")

        if (
            frame.shape[1] != self.frame_width
            or frame.shape[0] != self.frame_height
        ):
            raise ValueError("Frame dimensions do not match engine configuration.")

        self.frame_count += 1

        # 1. Face detection
        detections = self.face_detector.detect(frame)

        # 2. Face tracking
        tracks = self.face_tracker.update(
            detections,
            self.frame_width,
            self.frame_height
        )

        # 3. Visual speaker estimation
        visual_speaker = self.visual_speaker_detector.update(
            frame,
            tracks
        )

        # 4. Audio-visual speaker estimation
        speaker = self.audio_visual_speaker_detector.update(
            visual_speaker,
            audio_active
        )

        # 5. Facial movement analysis
        reactions = self.reaction_detector.update(
            frame,
            tracks
        )

        # 6. Scene change detection
        scene = self.scene_detector.update(
            frame,
            timestamp
        )

        # 7. Speaker-aware crop planning
        crop = self.crop_planner.plan(
            tracks,
            self.frame_width,
            self.frame_height,
            speaker_id=speaker.get("speaker_id"),
            speaker_confidence=speaker.get("confidence", 0.0)
        )

        return {
            "frame_number": self.frame_count,
            "timestamp": round(timestamp, 3),
            "tracks": tracks,
            "visual_speaker": visual_speaker,
            "speaker": speaker,
            "reactions": reactions,
            "scene": scene,
            "crop": crop
        }

    def reset(self):

        self.face_tracker.reset()
        self.visual_speaker_detector.reset()
        self.audio_visual_speaker_detector.reset()
        self.reaction_detector.reset()
        self.scene_detector.reset()
        self.crop_planner.reset()

        self.frame_count = 0
