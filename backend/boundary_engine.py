

import re
import json
import sys
from pathlib import Path

# ==========================================
# MEDIA OS - BOUNDARY INTELLIGENCE ENGINE
# VERSION 1.1
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"

# Boundary settings (unchanged)
START_PADDING = 0.35
END_PADDING = 0.45
MAX_SILENCE_GAP = 1.50
MAX_ALLOWED_GAP = 3.00
MIN_SPEECH_COVERAGE = 0.55


def find_default_transcript():
    files = list(OUTPUT_DIR.glob("*_transcript.txt"))

    if not files:
        raise FileNotFoundError(
            "No transcript found in videos/output."
        )

    return max(files, key=lambda p: p.stat().st_mtime)


def load_transcript(transcript_file):
    if not transcript_file.is_file():
        raise FileNotFoundError(
            f"Transcript not found: {transcript_file}"
        )

    pattern = re.compile(
        r"\[(\d+(?:\.\d+)?)s\s*-\s*"
        r"(\d+(?:\.\d+)?)s\]\s*(.*)"
    )

    segments = []

    for line in transcript_file.read_text(
        encoding="utf-8"
    ).splitlines():

        match = pattern.match(line.strip())

        if not match:
            continue

        start = float(match.group(1))
        end = float(match.group(2))
        text = match.group(3).strip()

        if end > start and text:
            segments.append({
                "start": start,
                "end": end,
                "text": text
            })

    return sorted(segments, key=lambda x: x["start"])


def load_moments(moments_file):
    if not moments_file.is_file():
        raise FileNotFoundError(
            f"Moments JSON not found: {moments_file}"
        )

    data = json.loads(
        moments_file.read_text(encoding="utf-8")
    )

    if not isinstance(data.get("moments"), list):
        raise ValueError(
            "Invalid moments JSON: 'moments' list missing."
        )

    return data.get("moments", [])


def analyze_moment(moment, segments):

    original_start = float(moment["start"])
    original_end = float(moment["end"])

    overlapping = [
        segment for segment in segments
        if segment["end"] > original_start
        and segment["start"] < original_end
    ]

    if not overlapping:
        return None

    # Find speech boundaries inside the candidate.
    first_speech = overlapping[0]
    last_speech = overlapping[-1]

    adjusted_start = max(
        0,
        first_speech["start"] - START_PADDING
    )

    adjusted_end = last_speech["end"] + END_PADDING

    # Measure speech coverage using merged intervals.
    speech_duration = 0
    previous_end = None
    largest_gap = 0
    gaps = []

    for segment in overlapping:

        start = max(segment["start"], original_start)
        end = min(segment["end"], original_end)

        if previous_end is not None and start > previous_end:
            gap = start - previous_end
            largest_gap = max(largest_gap, gap)
            gaps.append(round(gap, 2))

        if previous_end is None:
            speech_duration += end - start
            previous_end = end

        elif end > previous_end:
            speech_duration += end - max(start, previous_end)
            previous_end = end

    original_duration = original_end - original_start

    coverage = (
        speech_duration / original_duration
        if original_duration > 0 else 0
    )

    reasons = []

    if largest_gap > MAX_ALLOWED_GAP:
        reasons.append("Long silence detected")

    if coverage < MIN_SPEECH_COVERAGE:
        reasons.append("Low speech coverage")

    if largest_gap <= MAX_SILENCE_GAP:
        reasons.append("No major speech gaps")

    adjusted_duration = adjusted_end - adjusted_start

    return {
        "original_start": round(original_start, 2),
        "original_end": round(original_end, 2),
        "start": round(adjusted_start, 2),
        "end": round(adjusted_end, 2),
        "duration": round(adjusted_duration, 2),
        "original_score": moment.get("score", 0),
        "speech_coverage": round(coverage * 100, 2),
        "largest_silence": round(largest_gap, 2),
        "speech_gaps": gaps,
        "quality_flags": reasons,
        "transcript": " ".join(
            segment["text"] for segment in overlapping
        )
    }


def main():

    print("\n====================================")
    print("          MEDIA OS")
    print("   BOUNDARY ENGINE V1.1")
    print("====================================")

    # Arguments:
    # 1. Transcript file
    # 2. Moments JSON
    # 3. Output JSON
    #
    # If no arguments are supplied, legacy defaults are used.

    if len(sys.argv) not in (1, 4):
        print("\nUsage:")
        print(
            'python backend\\boundary_engine.py '
            '"transcript.txt" "moments.json" "boundary_output.json"'
        )
        return

    if len(sys.argv) == 4:
        transcript_file = Path(
            sys.argv[1]
        ).expanduser().resolve()

        moments_file = Path(
            sys.argv[2]
        ).expanduser().resolve()

        output_file = Path(
            sys.argv[3]
        ).expanduser().resolve()

    else:
        transcript_file = find_default_transcript()
        moments_file = OUTPUT_DIR / "viral_moments_v2.json"
        output_file = OUTPUT_DIR / "boundary_moments_v1.json"

    print("\nTranscript:", transcript_file.name)
    print("Moments:", moments_file.name)

    segments = load_transcript(transcript_file)
    moments = load_moments(moments_file)

    print("\nTranscript segments:", len(segments))
    print("Moments to analyze:", len(moments))

    if not segments:
        print("No timestamped transcript found.")
        return

    results = []

    for index, moment in enumerate(moments, 1):

        result = analyze_moment(moment, segments)

        if result is None:
            continue

        result["candidate_id"] = index

        results.append(result)

        print(f"\nCandidate {index}")
        print(
            f"Time: {result['start']}s - "
            f"{result['end']}s"
        )
        print(
            "Speech coverage:",
            result["speech_coverage"], "%"
        )
        print(
            "Largest transcript gap:",
            result["largest_silence"], "seconds"
        )

        if result["quality_flags"]:
            print(
                "Flags:",
                ", ".join(result["quality_flags"])
            )
        else:
            print("Flags: None")

    output = {
        "version": "1.1",
        "engine": "Media OS Boundary Intelligence",
        "source_transcript": transcript_file.name,
        "source_moments": moments_file.name,
        "total_candidates": len(results),
        "moments": results
    }

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n====================================")
    print("       ANALYSIS COMPLETE")
    print("====================================")

    print("Candidates analyzed:", len(results))
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
