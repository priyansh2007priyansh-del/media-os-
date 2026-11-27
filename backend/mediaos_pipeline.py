import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run_stage(name, command):
    print("\n" + "=" * 60)
    print("STAGE:", name)
    print("=" * 60)

    try:
        subprocess.run(command, cwd=BASE_DIR, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"{name} failed with exit code {error.returncode}"
        ) from error


def run_gaming(args, source):
    command = [
        PYTHON,
        "-m",
        "backend.engines.gaming.gaming_media_pipeline",
        str(source),
        "--game",
        args.game,
        "--interval",
        str(args.interval),
        "--max-clips",
        str(args.max_clips),
    ]

    run_stage("GAMING MEDIA PIPELINE", command)
    return 0


def run_comedy(args, source):
    safe_name = re.sub(r"[^\w.-]+", "_", source.stem).strip("_")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_dir = (
        BASE_DIR / "videos" / "output" / "media_os_pipeline"
        / "runs" / f"{safe_name}_{run_id}"
    )

    fullframe_dir = run_dir / "fullframe"
    vertical_dir = run_dir / "vertical"
    subtitles_dir = run_dir / "subtitles"
    captioned_dir = run_dir / "captioned"

    for folder in (
        fullframe_dir, vertical_dir, subtitles_dir, captioned_dir
    ):
        folder.mkdir(parents=True, exist_ok=True)

    transcript = run_dir / "transcript.txt"
    moments = run_dir / "moments.json"
    boundaries = run_dir / "boundaries.json"
    ranked = run_dir / "ranked.json"

    def stage(name, script, *arguments):
        run_stage(
            name,
            [PYTHON, str(BASE_DIR / script), *map(str, arguments)]
        )

    def require_file(path):
        if not path.is_file():
            raise RuntimeError(f"Expected file missing: {path}")

    try:
        stage("TRANSCRIPTION", "backend/main.py", source, transcript)
        require_file(transcript)

        stage(
            "MOMENT DETECTION", "backend/moment_detector.py",
            transcript, moments
        )
        require_file(moments)

        stage(
            "BOUNDARY REFINEMENT", "backend/boundary_engine.py",
            transcript, moments, boundaries
        )
        require_file(boundaries)

        stage(
            "QUALITY RANKING", "backend/quality_ranker.py",
            boundaries, ranked
        )
        require_file(ranked)

        stage(
            "FULL-FRAME EXTRACTION", "backend/fullframe_extractor.py",
            source, ranked, fullframe_dir,
            "--max-clips", args.max_clips
        )

        clips = sorted(fullframe_dir.glob("*.mp4"))
        if not clips:
            raise RuntimeError("No clips were extracted.")

        for clip in clips:
            crop_json = fullframe_dir / f"{clip.stem}_crop_data.json"
            vertical_video = vertical_dir / f"{clip.stem}_vertical.mp4"

            stage(
                f"SMART REFRAMING - {clip.name}",
                "backend/smart_reframing/smart_reframing_processor.py",
                clip, crop_json
            )
            require_file(crop_json)

            vertical_code = (
                "from backend.smart_reframing.vertical_renderer "
                "import VerticalVideoRenderer; "
                f"VerticalVideoRenderer().render("
                f"{str(clip)!r}, {str(crop_json)!r}, "
                f"{str(vertical_video)!r})"
            )

            run_stage(
                f"VERTICAL RENDERING - {clip.name}",
                [PYTHON, "-c", vertical_code]
            )
            require_file(vertical_video)

        stage(
            "SUBTITLE GENERATION", "backend/subtitle_generator.py",
            vertical_dir, subtitles_dir
        )

        for video in vertical_dir.glob("*.mp4"):
            require_file(subtitles_dir / f"{video.stem}_words.json")

        stage(
            "SUBTITLE RENDERING", "backend/subtitle_renderer_v2.py",
            vertical_dir, subtitles_dir, captioned_dir
        )

        final_videos = sorted(captioned_dir.glob("*_captioned.mp4"))
        if len(final_videos) != len(clips):
            raise RuntimeError("Final captioned clip count mismatch.")

        print("\nCOMEDY PIPELINE COMPLETE")
        for video in final_videos:
            print("FINAL:", video)

        return 0

    except Exception:
        print("Comedy run folder:", run_dir)
        raise


def main():
    parser = argparse.ArgumentParser(description="Media OS pipeline")
    parser.add_argument("source_video")
    parser.add_argument(
        "--engine", choices=["comedy", "gaming"], default="comedy"
    )
    parser.add_argument(
        "--game", choices=["gta5", "gta6"], default="gta5"
    )
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--max-clips", type=int, default=1)

    args = parser.parse_args()

    source = Path(args.source_video).expanduser()
    if not source.is_absolute():
        source = BASE_DIR / source
    source = source.resolve()

    if not source.is_file():
        print("ERROR: Source video not found:", source)
        return 1

    if args.max_clips < 1 or args.interval <= 0:
        print("ERROR: Invalid max-clips or interval.")
        return 1

    try:
        if args.engine == "gaming":
            return run_gaming(args, source)
        return run_comedy(args, source)

    except Exception as error:
        print("\nMEDIA OS PIPELINE FAILED")
        print("Reason:", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())