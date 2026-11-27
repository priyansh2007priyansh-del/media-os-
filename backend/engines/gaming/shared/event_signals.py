import numpy as np


def detect_motion_candidates(motion_scores):
    """Detect unusually high visual-motion moments."""

    if not motion_scores:
        return [], 0.0

    values = np.array(
        [item["motion_score"] for item in motion_scores],
        dtype=np.float32,
    )

    threshold = max(
        float(np.percentile(values, 85)),
        1.5,
    )

    candidates = []

    for item in motion_scores:
        score = float(item["motion_score"])

        if score >= threshold:
            candidates.append({
                "timestamp_seconds": float(
                    item["timestamp_seconds"]
                ),
                "signal": "high_motion",
                "score": score,
            })

    return candidates, threshold


def detect_audio_candidates(audio_data, merge_gap=3.0):
    """Group nearby audio energy peaks into audio bursts."""

    if not audio_data or not audio_data.get("audio_present"):
        return []

    windows = audio_data.get("windows", [])
    threshold = audio_data.get("energy_threshold", 0.0)

    if not windows or threshold <= 0:
        return []

    peak_windows = [
        window
        for window in windows
        if window["rms_energy"] >= threshold
    ]

    if not peak_windows:
        return []

    groups = []
    current_group = [peak_windows[0]]

    for window in peak_windows[1:]:
        previous_time = current_group[-1]["timestamp_seconds"]

        if window["timestamp_seconds"] - previous_time <= merge_gap:
            current_group.append(window)
        else:
            groups.append(current_group)
            current_group = [window]

    groups.append(current_group)

    candidates = []

    for group in groups:
        timestamps = [
            float(item["timestamp_seconds"])
            for item in group
        ]

        energies = [
            float(item["rms_energy"])
            for item in group
        ]

        peak_count = len(group)
        maximum_energy = max(energies)
        average_energy = float(np.mean(energies))

        intensity = maximum_energy / threshold
        density_score = min(peak_count / 4.0, 1.0)

        score = (
            0.6 * min(intensity / 1.5, 1.0)
            + 0.4 * density_score
        )

        candidates.append({
            "timestamp_seconds": (
                timestamps[0] + timestamps[-1]
            ) / 2.0,
            "signal": "audio_burst",
            "score": round(float(score), 4),
            "start_seconds": timestamps[0],
            "end_seconds": timestamps[-1] + 0.5,
            "peak_count": peak_count,
            "average_rms": round(average_energy, 6),
            "maximum_rms": round(maximum_energy, 6),
        })

    return candidates
