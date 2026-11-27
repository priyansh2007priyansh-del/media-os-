import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


def run_stage(name, command):
    print("\n" + "=" * 60)
    print("STAGE:", name)
    print("=" * 60)

    subprocess.run(
        command,
        cwd=BASE_DIR,
        check=True
    )


def main():

    parser = argparse.ArgumentParser(
        description="Media OS Automated Clipping Pipeline"
    )

    parser.add_argument("source_video")
    parser.add_argument(
        "--max-clips",
        type=int,
        default=1
    )

    args = parser.parse_args()

    source = Path(args.source_video)

    if not source.is_absolute():
        source = BASE_DIR / source

    source = source.resolve()

    if not source.exists():
        print("ERROR: Source video not found:", source)
        return 1

    if args.max_clips < 1:
        print("ERROR: max-clips must be at least 1.")
        return 1

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        source.stem
    ).strip("_")[:60]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = (
        BASE_DIR
        / "videos"
        / "output"
        / "media_os_pipeline"
        / "runs"
        / f"{safe_name}_{timestamp}"
    )

    fullframe_dir = run_dir / "fullframe"
    vertical_dir = run_dir / "vertical"
    subtitles_dir = run_dir / "subtitles"
    captioned_dir = run_dir / "captioned"

    for folder in (
        fullframe_dir,
        vertical_dir,
        subtitles_dir,
        captioned_dir
    ):
        folder.mkdir(parents=True, exist_ok=True)

    transcript = run_dir / "transcript.txt"
    moments = run_dir / "moments.json"
    boundaries = run_dir / "boundaries.json"
    ranked = run_dir / "ranked_candidates.json"

    current_stage = "Initialization"

    try:

        current_stage = "Video Transcription"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "main.py"),
                str(source),
                str(transcript)
            ]
        )

        if not transcript.exists():
            raise RuntimeError("Transcript file was not created.")

        current_stage = "Moment Detection"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "moment_detector.py"),
                str(transcript),
                str(moments)
            ]
        )

        if not moments.exists():
            raise RuntimeError("Moments JSON was not created.")

        current_stage = "Boundary Refinement"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "boundary_engine.py"),
                str(transcript),
                str(moments),
                str(boundaries)
            ]
        )

        if not boundaries.exists():
            raise RuntimeError("Boundary JSON was not created.")

        current_stage = "Quality Ranking"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "quality_ranker.py"),
                str(boundaries),
                str(ranked)
            ]
        )

        if not ranked.exists():
            raise RuntimeError("Ranked candidates JSON was not created.")

        current_stage = "Full-Frame Extraction"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "fullframe_extractor.py"),
                str(source),
                str(ranked),
                str(fullframe_dir),
                "--max-clips",
                str(args.max_clips)
            ]
        )

        fullframe_clips = sorted(fullframe_dir.glob("*.mp4"))

        if not fullframe_clips:
            raise RuntimeError("No full-frame clips were extracted.")

        current_stage = "Smart Reframing and Vertical Rendering"

        sys.path.insert(0, str(BASE_DIR))

        from backend.smart_reframing.smart_reframing_processor import (
            SmartReframingProcessor
        )

        from backend.smart_reframing.vertical_renderer import (
            VerticalVideoRenderer
        )

        reframing_processor = SmartReframingProcessor()
        vertical_renderer = VerticalVideoRenderer()

        for clip in fullframe_clips:

            print("\nProcessing clip:", clip.name)

            crop_json = (
                fullframe_dir
                / f"{clip.stem}_crop_data.json"
            )

            vertical_video = (
                vertical_dir
                / f"{clip.stem}_vertical.mp4"
            )

            reframing_processor.process(
                str(clip),
                str(crop_json)
            )

            if not crop_json.exists():
                raise RuntimeError(
                    f"Crop data was not created for {clip.name}"
                )

            vertical_renderer.render(
                str(clip),
                str(crop_json),
                str(vertical_video)
            )

            if not vertical_video.exists():
                raise RuntimeError(
                    f"Vertical video was not created for {clip.name}"
                )

        vertical_clips = sorted(vertical_dir.glob("*.mp4"))

        if not vertical_clips:
            raise RuntimeError("No vertical clips were rendered.")

        current_stage = "Subtitle Generation"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "subtitle_generator.py"),
                str(vertical_dir),
                str(subtitles_dir)
            ]
        )

        for clip in vertical_clips:
            words_json = subtitles_dir / f"{clip.stem}_words.json"

            if not words_json.exists():
                raise RuntimeError(
                    f"Subtitle JSON missing for {clip.name}"
                )

        current_stage = "Subtitle Rendering"

        run_stage(
            current_stage,
            [
                sys.executable,
                str(BASE_DIR / "backend" / "subtitle_renderer_v2.py"),
                str(vertical_dir),
                str(subtitles_dir),
                str(captioned_dir)
            ]
        )

        final_clips = sorted(
            captioned_dir.glob("*_captioned.mp4")
        )

        if len(final_clips) != len(vertical_clips):
            raise RuntimeError(
                "One or more final captioned clips are missing."
            )

        print("\n" + "=" * 60)
        print("MEDIA OS PIPELINE COMPLETE")
        print("=" * 60)

        print("Source:", source)
        print("Clips generated:", len(final_clips))
        print("Final output folder:", captioned_dir)

        for clip in final_clips:
            print("FINAL VIDEO:", clip.name)

        return 0

    except Exception as error:

        print("\n" + "=" * 60)
        print("MEDIA OS PIPELINE FAILED")
        print("=" * 60)

        print("Failed stage:", current_stage)
        print("Error:", error)
        print("Run folder:", run_dir)

        return 1


if __name__ == "__main__":
    sys.exit(main())