import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from backend.engines.gaming.shared.highlight_selector import select_highlights
from backend.engines.gaming.shared.clip_extractor import extract_clip
from backend.engines.gaming.shared.video_loader import probe_video
from backend.engines.gaming.games.gta5.gta5_detector import detect_gta5_events
from backend.engines.gaming.games.gta6.gta6_detector import detect_gta6_events


GAME_DETECTORS = {
    "gta5": detect_gta5_events,
    "gta6": detect_gta6_events,
}


def run_gaming_analysis(
    video_path,
    game="gta5",
    frame_interval=5.0,
    max_clips=5,
    output_dir=None,
):
    path = Path(video_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    if max_clips < 1:
        raise ValueError("max_clips must be at least 1.")

    game = game.lower()

    if game not in GAME_DETECTORS:
        raise ValueError(
            f"Unsupported game: {game}. "
            f"Supported games: {', '.join(GAME_DETECTORS)}"
        )

    detector = GAME_DETECTORS[game]
    game_name = game.upper()

    print("\n" + "=" * 55)
    print("MEDIA OS - GAMING ANALYSIS")
    print("=" * 55)

    print("\n[1/4] Reading video metadata...")
    metadata = probe_video(path)

    print(
        f"Video: {metadata['width']}x{metadata['height']} "
        f"at {metadata['fps']} FPS"
    )
    print(f"Duration: {metadata['duration_seconds']:.2f} seconds")

    print("\n[2/4] Starting memory-efficient frame analysis...")
    print("[3/4] Audio analysis will follow frame processing...")
    print(f"\n[4/4] Detecting potential {game_name} action moments...")

    event_result = detector(
        path,
        frame_interval=frame_interval,
    )

    selected_highlights = select_highlights(
        events=event_result["events"],
        video_duration=metadata["duration_seconds"],
        max_clips=max_clips,
    )

    print(f"\nSelected highlights: {len(selected_highlights)}")

    for highlight in selected_highlights:
        print(
            f"  Rank {highlight['clip_rank']}: "
            f"Event {highlight['event_id']} | "
            f"{highlight['start_seconds']}s - "
            f"{highlight['end_seconds']}s | "
            f"Score: {highlight['selection_score']}"
        )

    if output_dir is not None:
        output_dir = Path(output_dir).expanduser().resolve()
    else:
        output_dir = (
            PROJECT_ROOT
            / "videos"
            / "gaming"
            / "output"
            / game
            / "clips"
            / path.stem
        )

    extracted_clips = []

    if selected_highlights:
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nExtracting clips to: {output_dir}")

        for highlight in selected_highlights:
            output_path = output_dir / (
                f"highlight_{highlight['clip_rank']:02d}_"
                f"event_{highlight['event_id']}.mp4"
            )

            extraction_result = extract_clip(
                path,
                highlight["start_seconds"],
                highlight["end_seconds"],
                output_path,
            )

            extracted_clips.append({
                **highlight,
                **extraction_result,
            })

            print(f"  Extracted: {output_path.name}")

    frame_analysis = {
        "sampling_interval_seconds": event_result[
            "sampling_interval_seconds"
        ],
        "frames_sampled": event_result["frames_sampled"],
        "frame_dimensions": event_result["frame_dimensions"],
    }

    audio_summary = event_result["audio_summary"]

    event_detection = {
        "status": "completed",
        "detector": event_result["detector"],
        "signals_detected": event_result["total_signals"],
        "motion_signals": event_result["motion_signals"],
        "audio_signals": event_result["audio_signals"],
        "events_detected": event_result["events_detected"],
        "classification_status": event_result[
            "classification_status"
        ],
        "events": event_result["events"],
    }

    print(f"\nFrames sampled: {frame_analysis['frames_sampled']}")
    print(f"Motion signals: {event_result['motion_signals']}")
    print(f"Audio signals: {event_result['audio_signals']}")
    print(f"Candidate moments: {event_result['events_detected']}")

    report = {
        "pipeline": "Media OS Gaming",
        "game": game_name,
        "status": "analysis_completed",
        "video_metadata": metadata,
        "frame_analysis": frame_analysis,
        "audio_analysis": audio_summary,
        "event_detection": event_detection,
        "selected_highlights": selected_highlights,
        "extracted_clips": extracted_clips,
    }

    print("\n" + "=" * 55)
    print("GAMING ANALYSIS COMPLETED")
    print("=" * 55)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Media OS Gaming Pipeline"
    )

    parser.add_argument(
        "video",
        help="Path to gameplay video",
    )

    parser.add_argument(
        "--game",
        choices=sorted(GAME_DETECTORS),
        default="gta5",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--max-clips",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    # Import only when launching the full workflow.
    # The media pipeline imports run_gaming_analysis,
    # so importing it at module level would create
    # a circular import.
    from backend.engines.gaming.gaming_media_pipeline import (
        main as run_media_pipeline,
    )

    sys.argv = [
        "gaming_media_pipeline",
        args.video,
        "--game",
        args.game,
        "--interval",
        str(args.interval),
        "--max-clips",
        str(args.max_clips),
    ]

    return run_media_pipeline()


if __name__ == "__main__":
    sys.exit(main())