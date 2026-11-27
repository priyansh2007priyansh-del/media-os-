


import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2

# ==========================================
# MEDIA OS - INTELLIGENT CLIP GENERATOR
# VERSION 2.2
# ==========================================

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920

SAMPLE_COUNT = 15
FACE_CLUSTER_DISTANCE = 0.12
DEFAULT_MAX_CLIPS = 3


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Media OS Intelligent Clip Generator V2.2"
    )

    parser.add_argument(
        "source_video",
        help="Exact source video path"
    )

    parser.add_argument(
        "moments_file",
        help="Quality Ranker JSON path"
    )

    parser.add_argument(
        "output_dir",
        help="Output folder for this run's clips"
    )

    parser.add_argument(
        "--max-clips",
        type=int,
        default=DEFAULT_MAX_CLIPS,
        help="Maximum number of clips to generate (default: 3)"
    )

    return parser.parse_args()


def validate_inputs(source_video, moments_file, max_clips):

    if not source_video.exists():
        raise FileNotFoundError(
            f"Source video not found: {source_video}"
        )

    if not source_video.is_file():
        raise ValueError("Source path is not a file.")

    if not moments_file.exists():
        raise FileNotFoundError(
            f"Moments JSON not found: {moments_file}"
        )

    if max_clips < 1:
        raise ValueError("--max-clips must be at least 1.")

    if source_video.suffix.lower() not in {
        ".mp4", ".mov", ".mkv", ".avi", ".webm"
    }:
        raise ValueError("Unsupported source video format.")


def load_moments(moments_file, max_clips):

    with open(moments_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    moments = data.get("moments", [])

    if not isinstance(moments, list):
        raise ValueError("Invalid moments JSON structure.")

    eligible = [
        moment for moment in moments
        if moment.get("eligible", False)
    ]

    eligible.sort(
        key=lambda moment: float(
            moment.get("quality_score", 0)
        ),
        reverse=True
    )

    selected = eligible[:max_clips]

    print("\nQUALITY RANKING SELECTION")

    for moment in selected:
        print(
            f"Candidate {moment.get('candidate_id', 'Unknown')} | "
            f"Score: {moment.get('quality_score', 0)} | "
            f"Duration: {moment.get('duration', 0)}s"
        )

    return selected


def get_video_metadata(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            "OpenCV could not open source video."
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError("Invalid source video dimensions.")

    duration = (
        frame_count / fps
        if fps and fps > 0
        else 0
    )

    scaled_width = round(
        width * VIDEO_HEIGHT / height
    )

    # Match FFmpeg's even-dimension scaling.
    if scaled_width % 2 != 0:
        scaled_width += 1

    return {
        "width": width,
        "height": height,
        "duration": duration,
        "scaled_width": scaled_width
    }


def detect_best_face_center(
    video_path,
    start,
    end,
    scaled_width
):

    print("Analyzing faces...")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            "OpenCV could not open source video."
        )

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_detector = cv2.CascadeClassifier(cascade_path)

    if face_detector.empty():
        cap.release()
        raise RuntimeError(
            "Could not load Haar face detector."
        )

    duration = end - start
    detections = []

    for index in range(SAMPLE_COUNT):

        timestamp = start + (
            duration * index / max(1, SAMPLE_COUNT - 1)
        )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp * 1000
        )

        success, frame = cap.read()

        if not success:
            continue

        small = cv2.resize(frame, (960, 540))

        gray = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(35, 35)
        )

        for (x, y, w, h) in faces:

            center_x = (x + w / 2) / 960

            detections.append({
                "center": center_x,
                "area": w * h
            })

    cap.release()

    if not detections:
        print("No faces detected. Using center crop.")
        return scaled_width // 2

    clusters = []

    for detection in detections:

        matched = False

        for cluster in clusters:

            if abs(
                detection["center"] - cluster["center"]
            ) <= FACE_CLUSTER_DISTANCE:

                cluster["detections"].append(detection)

                cluster["center"] = sum(
                    item["center"]
                    for item in cluster["detections"]
                ) / len(cluster["detections"])

                matched = True
                break

        if not matched:

            clusters.append({
                "center": detection["center"],
                "detections": [detection]
            })

    best_cluster = max(
        clusters,
        key=lambda cluster: (
            len(cluster["detections"])
            * sum(
                item["area"]
                for item in cluster["detections"]
            ) / len(cluster["detections"])
        )
    )

    face_center = best_cluster["center"] * scaled_width

    print(
        "Face detections:",
        len(detections),
        "| Selected observations:",
        len(best_cluster["detections"])
    )

    return int(face_center)


def calculate_crop_x(face_center, scaled_width):

    max_crop_x = scaled_width - VIDEO_WIDTH

    if max_crop_x < 0:
        raise ValueError(
            "Source video is too narrow for vertical cropping."
        )

    crop_x = int(face_center - VIDEO_WIDTH / 2)

    return max(0, min(crop_x, max_crop_x))


def create_clip(
    source_video,
    moment,
    index,
    output_dir,
    metadata
):

    try:
        start = float(moment["start"])
        end = float(moment["end"])
        duration = end - start

        if not all(math.isfinite(v) for v in (start, end)):
            print("Skipping invalid timestamps.")
            return None

        if duration < 20 or duration > 60:
            print("Skipping invalid clip duration:", duration)
            return None

        if start < 0:
            print("Skipping clip with negative start time.")
            return None

        if metadata["duration"] and end > metadata["duration"]:
            print("Skipping clip beyond source video duration.")
            return None

        candidate_id = moment.get("candidate_id", index)
        quality_score = moment.get("quality_score", 0)

        print(f"\nCreating clip {index}...")
        print("Candidate ID:", candidate_id)
        print("Quality score:", quality_score)
        print(f"Time: {start:.2f}s - {end:.2f}s")
        print(f"Duration: {duration:.2f}s")

        scaled_width = metadata["scaled_width"]

        if scaled_width < VIDEO_WIDTH:
            print("Video is too narrow for vertical cropping.")
            return None

        face_center = detect_best_face_center(
            source_video,
            start,
            end,
            scaled_width
        )

        crop_x = calculate_crop_x(
            face_center,
            scaled_width
        )

        print("Crop position:", crop_x)

        output_file = output_dir / (
            f"mediaos_clip_{index:02d}_"
            f"candidate_{candidate_id}.mp4"
        )

        if output_file.exists():
            print("Output already exists. Skipping:", output_file.name)
            return None

        video_filter = (
            f"scale=-2:{VIDEO_HEIGHT},"
            f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT}:{crop_x}:0,"
            "setsar=1"
        )

        command = [
            "ffmpeg",
            "-n",
            "-ss", str(start),
            "-i", str(source_video),
            "-t", str(duration),
            "-vf", video_filter,
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(output_file)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print("FFmpeg error:")
            print(result.stderr[-2000:])
            return None

        if not output_file.exists() or output_file.stat().st_size == 0:
            print("FFmpeg did not produce a valid output file.")
            return None

        print("Successfully saved:", output_file.name)

        return output_file

    except (KeyError, TypeError, ValueError) as error:
        print("Skipping invalid candidate:", error)
        return None


def main():

    args = parse_arguments()

    source_video = Path(args.source_video).resolve()
    moments_file = Path(args.moments_file).resolve()
    output_dir = Path(args.output_dir).resolve()

    print("\n====================================")
    print("          MEDIA OS")
    print("  INTELLIGENT CLIP GENERATOR V2.2")
    print("====================================")

    validate_inputs(
        source_video,
        moments_file,
        args.max_clips
    )

    print("\nSource:", source_video.name)
    print("Moments JSON:", moments_file)
    print("Output folder:", output_dir)

    metadata = get_video_metadata(source_video)

    print(
        f"\nVideo dimensions: "
        f"{metadata['width']}x{metadata['height']}"
    )

    if metadata["duration"]:
        print(
            f"Video duration: "
            f"{metadata['duration']:.2f} seconds"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    moments = load_moments(
        moments_file,
        args.max_clips
    )

    if not moments:
        print("No eligible moments found.")
        return

    successful = 0

    for index, moment in enumerate(moments, 1):

        output = create_clip(
            source_video,
            moment,
            index,
            output_dir,
            metadata
        )

        if output:
            successful += 1

    print("\n====================================")
    print("       GENERATION COMPLETE")
    print("====================================")

    print("Selected candidates:", len(moments))
    print("Successful clips:", successful)
    print("Output folder:", output_dir)


if __name__ == "__main__":
    main()
