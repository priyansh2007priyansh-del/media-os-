def select_highlights(
    events,
    video_duration,
    max_clips=5,
    min_duration=8.0,
    max_duration=60.0,
    overlap_threshold=0.50,
):
    """Rank GTA highlight candidates and suppress overlapping clips."""

    if video_duration <= 0:
        raise ValueError("Video duration must be positive.")

    if max_clips < 1:
        raise ValueError("max_clips must be at least 1.")

    candidates = []

    for event in events:
        signal_types = set(event.get("signals_detected", []))

        has_motion = "high_motion" in signal_types
        has_audio = "audio_burst" in signal_types

        # Ignore audio-only candidates for the initial GTA selector.
        if not has_motion:
            continue

        start = max(0.0, float(event["start_seconds"]))
        end = min(video_duration, float(event["end_seconds"]))

        if end <= start:
            continue

        duration = end - start

        if duration < min_duration:
            continue

        if duration > max_duration:
            center = (start + end) / 2.0
            start = max(0.0, center - max_duration / 2.0)
            end = min(video_duration, start + max_duration)

        if end <= start:
            continue

        motion_score = max(
            0.0,
            float(event.get("motion_score", 0.0)),
        )
        audio_score = max(
            0.0,
            min(1.0, float(event.get("audio_score", 0.0))),
        )

        motion_count = int(event.get("motion_signal_count", 0))
        audio_count = int(event.get("audio_burst_count", 0))

        # Motion and audio evidence remain separately normalized.
        motion_evidence = min(motion_count / 5.0, 1.0)
        audio_evidence = audio_score if has_audio else 0.0

        # Combined candidates receive priority over visual-only ones.
        if has_motion and has_audio:
            score = (
                0.45 * motion_evidence
                + 0.35 * audio_evidence
                + 0.20
            )
            candidate_type = "combined"
        else:
            score = 0.70 * motion_evidence
            candidate_type = "visual_only"

        candidates.append({
            "event_id": event["event_id"],
            "event_type": candidate_type,
            "start_seconds": round(start, 2),
            "end_seconds": round(end, 2),
            "duration_seconds": round(end - start, 2),
            "selection_score": round(score, 4),
            "motion_evidence": round(motion_evidence, 4),
            "audio_evidence": round(audio_evidence, 4),
            "motion_signal_count": motion_count,
            "audio_burst_count": audio_count,
        })

    candidates.sort(
        key=lambda item: item["selection_score"],
        reverse=True,
    )

    selected = []

    for candidate in candidates:
        candidate_start = candidate["start_seconds"]
        candidate_end = candidate["end_seconds"]
        candidate_duration = candidate["duration_seconds"]

        overlaps_existing = False

        for existing in selected:
            overlap = max(
                0.0,
                min(candidate_end, existing["end_seconds"])
                - max(candidate_start, existing["start_seconds"]),
            )

            shorter_duration = min(
                candidate_duration,
                existing["duration_seconds"],
            )

            overlap_ratio = (
                overlap / shorter_duration
                if shorter_duration > 0
                else 0.0
            )

            if overlap_ratio >= overlap_threshold:
                overlaps_existing = True
                break

        if overlaps_existing:
            continue

        selected.append(candidate)

        if len(selected) >= max_clips:
            break

    for index, candidate in enumerate(selected, start=1):
        candidate["clip_rank"] = index

    return selected
