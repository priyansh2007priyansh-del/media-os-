
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from backend.smart_reframing.smart_reframing_engine import (
    SmartReframingEngine
)
from backend.smart_reframing.audio_detector import (
    AudioActivityDetector
)


class SmartReframingProcessor:
    """
    Media OS - Smart Reframing Processor V1.0

    Processes an extracted full-frame video clip.
    Generates frame-by-frame crop positions on a
    clip-relative timeline for VerticalVideoRenderer.
    """

    def process(self, video_path, output_json):

        video_path = str(Path(video_path))
        output_json = Path(output_json)

        if not Path(video_path).is_file():
            raise FileNotFoundError(
                f"Input video not found: {video_path}"
            )

        print("MEDIA OS - SMART REFRAMING PROCESSOR V1.0")
        print("------------------------------------------")

        # --------------------------------------
        # STEP 1 - OPEN VIDEO
        # --------------------------------------

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError("Could not open input video.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Invalid video dimensions.")

        if fps <= 0:
            cap.release()
            raise RuntimeError("Invalid video FPS.")

        if total_frames <= 0:
            cap.release()
            raise RuntimeError("Could not determine video frame count.")

        duration = total_frames / fps

        print("\nVIDEO")
        print("------------------------------------------")
        print("Resolution:", width, "x", height)
        print("FPS:", round(fps, 3))
        print("Total frames:", total_frames)
        print("Duration:", round(duration, 2), "seconds")

        # --------------------------------------
        # STEP 2 - ANALYZE AUDIO
        # --------------------------------------

        print("\nAnalyzing audio activity...")

        audio_detector = AudioActivityDetector()

        audio_results = audio_detector.analyze_video(
            video_path,
            start_time=0.0,
            duration=duration
        )

        if not audio_results:
            print(
                "No usable audio detected. "
                "Falling back to visual-only Smart Reframing."
            )
            audio_results = []

        active_audio_windows = sum(
            1 for item in audio_results
            if item["speech_active"]
        )

        audio_activity_percentage = (
            (active_audio_windows / len(audio_results)) * 100
            if audio_results
            else 0.0
        )

        print("Audio windows:", len(audio_results))
        print("Active audio windows:", active_audio_windows)
        print(
            "Audio activity:",
            round(audio_activity_percentage, 2),
            "%"
        )

        # --------------------------------------
        # STEP 3 - INITIALIZE ENGINE
        # --------------------------------------

        engine = SmartReframingEngine(
            width,
            height,
            fps
        )

        frame_duration = 1.0 / fps
        frame_index = 0
        audio_index = 0

        crop_positions = []

        last_speaker_id = None
        speaker_switches = 0
        scene_changes = 0
        audio_active_frames = 0

        # --------------------------------------
        # STEP 4 - PROCESS VIDEO FRAMES
        # --------------------------------------

        print("\nProcessing video frames...")

        try:

            while frame_index < total_frames:

                success, frame = cap.read()

                if not success:
                    break

                timestamp = frame_index / fps
                frame_end = timestamp + frame_duration

                # Match audio windows to this frame.

                audio_active = False

                while audio_index < len(audio_results):

                    audio_item = audio_results[audio_index]
                    audio_timestamp = audio_item["timestamp"]

                    if audio_timestamp < timestamp - 0.001:
                        audio_index += 1
                        continue

                    if audio_timestamp >= frame_end - 0.001:
                        break

                    if audio_item["speech_active"]:
                        audio_active = True

                    audio_index += 1

                if audio_active:
                    audio_active_frames += 1

                # Run Smart Reframing Engine.

                result = engine.process_frame(
                    frame,
                    timestamp,
                    audio_active=audio_active
                )

                speaker_id = result["speaker"]["speaker_id"]

                if speaker_id is not None:

                    if (
                        last_speaker_id is not None
                        and speaker_id != last_speaker_id
                    ):
                        speaker_switches += 1

                    last_speaker_id = speaker_id

                if result["scene"]["scene_change"]:
                    scene_changes += 1

                crop = result["crop"]

                # Find the face selected by the crop planner.

                selected_face = next(
                    (
                        face for face in result["tracks"]
                        if face.get("id") == crop["face_id"]
                    ),
                    None
                )

                face_data = None

                if selected_face is not None:
                    face_data = {
                        "x": selected_face["x"],
                        "y": selected_face["y"],
                        "w": selected_face["w"],
                        "h": selected_face["h"]
                    }

                # Store renderer-compatible crop data.

                crop_positions.append({
                    "timestamp": round(timestamp, 3),
                    "audio_active": audio_active,
                    "face_id": crop["face_id"],
                    "crop_x": int(crop["crop_x"]),
                    "crop_y": int(crop["crop_y"]),
                    "crop_width": int(crop["crop_width"]),
                    "crop_height": int(crop["crop_height"]),
                    "face_bbox": face_data,
                    "speaker_priority": crop.get(
                        "speaker_priority",
                        False
                    )
                })

                frame_index += 1

                if frame_index % 100 == 0:
                    print(
                        f"Frames processed: "
                        f"{frame_index}/{total_frames}"
                    )

        finally:
            cap.release()

        # --------------------------------------
        # STEP 5 - VALIDATE RESULTS
        # --------------------------------------

        if not crop_positions:
            raise RuntimeError(
                "Smart Reframing produced no crop positions."
            )

        if len(crop_positions) != frame_index:
            raise RuntimeError(
                "Crop position count does not match processed frames."
            )

        # --------------------------------------
        # STEP 6 - SAVE JSON
        # --------------------------------------

        output_json.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        processed_duration = frame_index / fps

        output_data = {
            "version": "1.0",
            "processor": "SmartReframingProcessor",
            "video": video_path,
            "resolution": {
                "width": width,
                "height": height
            },
            "fps": fps,
            "frames_processed": frame_index,
            "duration_processed": round(
                processed_duration,
                3
            ),
            "audio_analysis": {
                "total_windows": len(audio_results),
                "active_windows": active_audio_windows,
                "activity_percentage": round(
                    audio_activity_percentage,
                    2
                )
            },
            "audio_active_frames": audio_active_frames,
            "speaker_switches": speaker_switches,
            "scene_changes": scene_changes,
            "crop_positions": crop_positions
        }

        with open(
            output_json,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                output_data,
                f,
                indent=2,
                ensure_ascii=False
            )

        # --------------------------------------
        # STEP 7 - SUMMARY
        # --------------------------------------

        print("\nSMART REFRAMING COMPLETE")
        print("------------------------------------------")
        print("Frames processed:", frame_index)
        print("Duration:", round(processed_duration, 2))
        print("Audio-active frames:", audio_active_frames)
        print("Speaker switches:", speaker_switches)
        print("Scene changes:", scene_changes)
        print("Crop positions:", len(crop_positions))
        print("Output JSON:", output_json)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Media OS Smart Reframing Processor"
    )

    parser.add_argument(
        "video",
        help="Path to extracted full-frame video clip"
    )

    parser.add_argument(
        "output",
        help="Path for generated crop-position JSON"
    )

    args = parser.parse_args()

    processor = SmartReframingProcessor()

    processor.process(
        args.video,
        args.output
    )
