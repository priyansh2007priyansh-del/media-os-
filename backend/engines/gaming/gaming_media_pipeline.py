import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.engines.gaming.gaming_pipeline import run_gaming_analysis
from backend.smart_reframing.vertical_renderer import VerticalVideoRenderer
from backend.universal_subtitle_engine import (
    load_whisper,
    load_translation_model,
    process_clip,
)
from backend.subtitle_renderer_v2 import process_subtitles


def generate_center_crop_data(video_path, json_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    if fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
        raise RuntimeError("Invalid video metadata for crop generation.")

    target_ratio = 1080 / 1920
    source_ratio = width / height

    if source_ratio > target_ratio:
        crop_height = height
        crop_width = int(crop_height * target_ratio)
    else:
        crop_width = width
        crop_height = int(crop_width / target_ratio)

    crop_x = max(0, (width - crop_width) // 2)
    crop_y = max(0, (height - crop_height) // 2)

    crop_positions = [
        {
            "timestamp": round(frame_index / fps, 6),
            "crop_x": crop_x,
            "crop_y": crop_y,
        }
        for frame_index in range(frame_count)
    ]

    json_path.parent.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "version": "1.0",
                "strategy": "center_crop_baseline",
                "source_width": width,
                "source_height": height,
                "fps": fps,
                "crop_positions": crop_positions,
            },
            file,
            indent=2,
        )

    print(f"Crop data generated: {len(crop_positions)} positions")

    return json_path


def main():
    parser = argparse.ArgumentParser(
        description="Media OS Gaming downstream media pipeline"
    )

    parser.add_argument("video", help="Source GTA gameplay video")

    parser.add_argument(
        "--game",
        choices=["gta5", "gta6"],
        default="gta5",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Gaming analysis sampling interval",
    )

    parser.add_argument(
        "--max-clips",
        type=int,
        default=5,
        help="Maximum number of highlight clips to extract",
    )

    args = parser.parse_args()

    source = Path(args.video).expanduser().resolve()

    if not source.is_file():
        print("ERROR: Source video not found:", source)
        return 1

    if args.interval <= 0:
        print("ERROR: Interval must be greater than zero.")
        return 1

    if args.max_clips < 1:
        print("ERROR: max-clips must be at least 1.")
        return 1

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_dir = (
        PROJECT_ROOT
        / "videos"
        / "gaming"
        / "output"
        / args.game
        / "runs"
        / f"{source.stem}_{run_id}"
    )

    clips_dir = run_dir / "clips"
    crop_dir = run_dir / "crop_data"
    vertical_dir = run_dir / "vertical"
    subtitles_dir = run_dir / "subtitles"
    captioned_dir = run_dir / "captioned"
    final_dir = run_dir / "final"

    for folder in (
        clips_dir,
        crop_dir,
        vertical_dir,
        subtitles_dir,
        captioned_dir,
        final_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    print("\n========================================")
    print("MEDIA OS - GAMING MEDIA PIPELINE")
    print("========================================")
    print("Game:", args.game.upper())
    print("Source:", source)
    print("Run folder:", run_dir)

    try:
        # 1. Gaming detection and clip extraction
        report = run_gaming_analysis(
            source,
            game=args.game,
            frame_interval=args.interval,
            max_clips=args.max_clips,
            output_dir=clips_dir,
        )

        extracted_clips = report.get("extracted_clips", [])

        if not extracted_clips:
            raise RuntimeError("Gaming engine did not extract any clips.")

        renderer = VerticalVideoRenderer()
        processed_clips = []

        # 2. Gaming-specific crop data and vertical rendering
        for index, clip_data in enumerate(extracted_clips, start=1):
            clip_path = Path(clip_data["output_path"]).resolve()

            if not clip_path.is_file():
                raise FileNotFoundError(
                    f"Extracted clip not found: {clip_path}"
                )

            print(
                f"\n[RENDER {index}/{len(extracted_clips)}] "
                f"{clip_path.name}"
            )

            crop_json = crop_dir / f"{clip_path.stem}_crop_data.json"

            vertical_video = (
                vertical_dir / f"{clip_path.stem}_vertical.mp4"
            )

            generate_center_crop_data(clip_path, crop_json)

            renderer.render(
                str(clip_path),
                str(crop_json),
                str(vertical_video),
            )

            if not vertical_video.is_file():
                raise RuntimeError(
                    f"Vertical video missing: {vertical_video}"
                )

            processed_clips.append({
                "source_clip": str(clip_path),
                "crop_data": str(crop_json),
                "vertical_video": str(vertical_video),
            })

        # 3. Universal Subtitle Engine
        print("\n[SUBTITLES] Starting Universal Subtitle Engine...")

        transcription_status = 0
        subtitle_results = []

        try:
            print("[SUBTITLES] Loading Whisper model...")
            whisper_model = load_whisper()

            print("[SUBTITLES] Loading Hindi-to-English model...")
            translation_tokenizer, translation_model = (
                load_translation_model()
            )

        except Exception as error:
            raise RuntimeError(
                f"Universal Subtitle Engine initialization failed: {error}"
            ) from error

        for vertical_video in sorted(vertical_dir.glob("*.mp4")):
            print("[SUBTITLES] Processing:", vertical_video.name)

            words_json = (
                subtitles_dir / f"{vertical_video.stem}_words.json"
            )

            try:
                process_clip(
                    vertical_video,
                    subtitles_dir,
                    whisper_model,
                    translation_tokenizer,
                    translation_model,
                )

                if not words_json.is_file():
                    raise RuntimeError(
                        f"Subtitle JSON missing: {words_json.name}"
                    )

                with open(words_json, "r", encoding="utf-8") as file:
                    subtitle_data = json.load(file)

                if not subtitle_data.get("words"):
                    raise RuntimeError("No word timestamps generated.")

                subtitle_results.append({
                    "clip": str(vertical_video),
                    "subtitle_json": str(words_json),
                    "status": "generated",
                    "language_detected": subtitle_data.get(
                        "language_detected"
                    ),
                    "translation_applied": subtitle_data.get(
                        "translation_applied"
                    ),
                    "timing_source": subtitle_data.get("timing_source"),
                    "total_words": len(subtitle_data["words"]),
                })

            except Exception as error:
                transcription_status = 1

                print(
                    "[SUBTITLES] Clip failed:",
                    vertical_video.name,
                    error,
                )

                subtitle_results.append({
                    "clip": str(vertical_video),
                    "status": "failed",
                    "error": str(error),
                })

        # 4. Render available subtitles
        word_files = list(subtitles_dir.glob("*_words.json"))

        if word_files:
            print("\n[CAPTIONS] Rendering available subtitles...")

            try:
                rendering_status = process_subtitles(
                    vertical_dir,
                    subtitles_dir,
                    captioned_dir,
                )

                if rendering_status != 0:
                    print(
                        "WARNING: One or more caption renders failed."
                    )

            except Exception as error:
                print("WARNING: Subtitle rendering encountered an error:")
                print(error)

        else:
            print(
                "No word-level subtitle files found. "
                "Vertical clips will be exported without captions."
            )

        # 5. Final export
        final_videos = []

        for vertical_video in sorted(vertical_dir.glob("*.mp4")):
            captioned_video = (
                captioned_dir
                / f"{vertical_video.stem}_captioned.mp4"
            )

            final_video = final_dir / f"{vertical_video.stem}.mp4"

            if captioned_video.is_file():
                shutil.copy2(captioned_video, final_video)
                caption_status = "captioned"
            else:
                shutil.copy2(vertical_video, final_video)
                caption_status = "no_dialogue_or_caption_unavailable"

            final_videos.append({
                "path": str(final_video),
                "caption_status": caption_status,
                "file_size_bytes": final_video.stat().st_size,
            })

        if len(final_videos) != len(extracted_clips):
            raise RuntimeError(
                "Final output count does not match extracted clip count."
            )

        # 6. Save complete run report
        report["media_processing"] = {
            "status": "completed",
            "subtitle_engine": "universal_subtitle_engine",
            "transcription_exit_code": transcription_status,
            "subtitle_results": subtitle_results,
            "processed_clips": processed_clips,
            "final_videos": final_videos,
        }

        report_path = run_dir / "gaming_media_report.json"

        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)

        print("\n========================================")
        print("GAMING MEDIA PIPELINE COMPLETE")
        print("========================================")
        print("Extracted clips:", len(extracted_clips))
        print("Final videos:", len(final_videos))
        print("Final folder:", final_dir)
        print("Report:", report_path)

        for video in final_videos:
            print(
                f"\nFINAL: {video['path']}"
                f"\nCaptions: {video['caption_status']}"
            )

        return 0

    except Exception as error:
        print("\n========================================")
        print("GAMING MEDIA PIPELINE FAILED")
        print("========================================")
        print("Error:", error)
        print("Intermediate files preserved at:", run_dir)
        return 1


if __name__ == "__main__":
    sys.exit(main())