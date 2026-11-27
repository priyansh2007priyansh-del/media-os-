from pathlib import Path

from backend.engines.gaming.shared.ffmpeg_frame_sampler import (
    iter_ffmpeg_frames,
)
from backend.engines.gaming.shared.audio_analyzer import analyze_audio
from backend.engines.gaming.shared.motion_analyzer import (
    calculate_motion_scores,
)
from backend.engines.gaming.shared.event_signals import (
    detect_motion_candidates,
    detect_audio_candidates,
)
from backend.engines.gaming.shared.event_grouper import (
    group_event_signals,
)


def run_shared_gaming_detection(
    video_path,
    frame_interval=2.0,
    game_name="Gaming",
    detector_name="Shared Candidate Detector",
    classification_status="Signal-based candidate detection.",
):
    """Run shared visual and audio candidate detection."""

    video_path = Path(video_path).expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if frame_interval <= 0:
        raise ValueError("Frame interval must be positive.")

    print(f"{game_name} Detector: Streaming sampled frames...")

    frame_iterator = iter_ffmpeg_frames(
        video_path,
        interval_seconds=frame_interval,
        width=480,
        height=270,
    )

    motion_scores, frames_sampled, frame_dimensions = (
        calculate_motion_scores(frame_iterator)
    )

    print(
        f"{game_name} Detector: Processed {frames_sampled} frames."
    )

    motion_candidates, motion_threshold = (
        detect_motion_candidates(motion_scores)
    )

    del motion_scores

    print(f"{game_name} Detector: Analyzing audio...")

    audio_data = analyze_audio(video_path)
    audio_candidates = detect_audio_candidates(audio_data)

    audio_summary = {
        "audio_present": bool(audio_data.get("audio_present")),
        "duration_seconds": audio_data.get("duration_seconds", 0.0),
        "peak_count": len(audio_data.get("peak_timestamps", [])),
        "audio_burst_count": len(audio_candidates),
        "peak_timestamps": audio_data.get("peak_timestamps", []),
    }

    all_signals = motion_candidates + audio_candidates
    events = group_event_signals(all_signals)

    print(
        f"{game_name} Detector: Found {len(events)} candidate windows."
    )

    return {
        "video": video_path.name,
        "detector": detector_name,
        "sampling_interval_seconds": frame_interval,
        "frames_sampled": frames_sampled,
        "frame_dimensions": frame_dimensions,
        "motion_threshold": motion_threshold,
        "motion_signals": len(motion_candidates),
        "audio_signals": len(audio_candidates),
        "total_signals": len(all_signals),
        "events_detected": len(events),
        "audio_summary": audio_summary,
        "events": events,
        "classification_status": classification_status,
    }