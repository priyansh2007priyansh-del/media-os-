import numpy as np


def group_event_signals(
    signals,
    merge_gap=5.0,
    padding_before=8.0,
    padding_after=12.0,
    max_duration=60.0,
):
    """Group signals into bounded candidate windows."""

    if not signals:
        return []

    signals = sorted(
        signals,
        key=lambda item: item["timestamp_seconds"],
    )

    groups = []
    current_group = [signals[0]]

    for signal in signals[1:]:
        previous_time = current_group[-1]["timestamp_seconds"]
        current_time = signal["timestamp_seconds"]

        if current_time - previous_time <= merge_gap:
            current_group.append(signal)
        else:
            groups.append(current_group)
            current_group = [signal]

    groups.append(current_group)

    bounded_groups = []

    for group in groups:
        segment = []

        for signal in group:
            if segment:
                first_time = segment[0]["timestamp_seconds"]

                if signal["timestamp_seconds"] - first_time > max_duration:
                    bounded_groups.append(segment)
                    segment = []

            segment.append(signal)

        if segment:
            bounded_groups.append(segment)

    events = []

    for group in bounded_groups:
        timestamps = [
            float(item["timestamp_seconds"])
            for item in group
        ]

        signal_types = sorted({
            item["signal"] for item in group
        })

        first_time = min(timestamps)
        last_time = max(timestamps)

        start = max(0.0, first_time - padding_before)
        end = last_time + padding_after

        if end - start > max_duration:
            center = (first_time + last_time) / 2.0
            start = max(0.0, center - max_duration / 2.0)
            end = start + max_duration

        if "high_motion" in signal_types and "audio_burst" in signal_types:
            event_type = "combined_action_candidate"
        elif "high_motion" in signal_types:
            event_type = "visual_action_candidate"
        else:
            event_type = "audio_action_candidate"

        audio_groups = [
            item for item in group
            if item["signal"] == "audio_burst"
        ]

        motion_groups = [
            item for item in group
            if item["signal"] == "high_motion"
        ]

        audio_score = (
            float(np.mean([item["score"] for item in audio_groups]))
            if audio_groups else 0.0
        )

        motion_score = (
            float(np.mean([item["score"] for item in motion_groups]))
            if motion_groups else 0.0
        )

        events.append({
            "event_id": len(events) + 1,
            "event_type": event_type,
            "start_seconds": round(start, 2),
            "end_seconds": round(end, 2),
            "duration_seconds": round(end - start, 2),
            "signal_count": len(group),
            "audio_burst_count": len(audio_groups),
            "motion_signal_count": len(motion_groups),
            "audio_score": round(audio_score, 4),
            "motion_score": round(motion_score, 4),
            "signals_detected": signal_types,
            "confidence": "candidate_only",
        })

    return events
