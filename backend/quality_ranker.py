

import json
import sys
from pathlib import Path

# ==========================================
# MEDIA OS - CLIP QUALITY RANKER
# VERSION 1.2
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"

MIN_DURATION = 20
MAX_DURATION = 60
MIN_COVERAGE = 50

WEIGHTS = {
    "content": 0.30,
    "speech": 0.30,
    "silence": 0.20,
    "duration": 0.10,
    "boundary": 0.10
}


def clamp(value, minimum=0, maximum=100):
    return max(minimum, min(maximum, value))


def content_score(original_score):
    return clamp((original_score / 50) * 100)


def speech_score(coverage):
    return clamp(coverage)


def silence_score(largest_silence):
    if largest_silence <= 1:
        return 100
    if largest_silence <= 2:
        return 85
    if largest_silence <= 3:
        return 70
    if largest_silence <= 5:
        return 45
    if largest_silence <= 8:
        return 20
    return 0


def duration_score(duration):
    if MIN_DURATION <= duration <= MAX_DURATION:
        return 100
    return 0


def boundary_score(moment):
    original_start = moment["original_start"]
    original_end = moment["original_end"]

    adjusted_start = moment["start"]
    adjusted_end = moment["end"]

    total_change = (
        abs(adjusted_start - original_start)
        + abs(adjusted_end - original_end)
    )

    return clamp(100 - total_change * 50)


def select_boundaries(moment):

    original_start = moment["original_start"]
    original_end = moment["original_end"]

    adjusted_start = moment["start"]
    adjusted_end = moment["end"]

    adjusted_duration = adjusted_end - adjusted_start

    padding_reduced = False

    # Prefer adjusted boundaries when they fit.
    if MIN_DURATION <= adjusted_duration <= MAX_DURATION:
        final_start = adjusted_start
        final_end = adjusted_end

    # If padding made the clip too long, fall back
    # to the original candidate boundaries.
    elif adjusted_duration > MAX_DURATION:
        final_start = original_start
        final_end = original_end
        padding_reduced = True

    else:
        final_start = adjusted_start
        final_end = adjusted_end

    final_duration = final_end - final_start

    return {
        "start": round(final_start, 2),
        "end": round(final_end, 2),
        "duration": round(final_duration, 2),
        "padding_reduced": padding_reduced
    }


def calculate_quality(moment):

    boundaries = select_boundaries(moment)
    duration = boundaries["duration"]

    scores = {
        "content": content_score(moment["original_score"]),
        "speech": speech_score(moment["speech_coverage"]),
        "silence": silence_score(moment["largest_silence"]),
        "duration": duration_score(duration),
        "boundary": boundary_score(moment)
    }

    final_score = sum(
        scores[key] * WEIGHTS[key]
        for key in WEIGHTS
    )

    flags = list(moment.get("quality_flags", []))

    if duration < MIN_DURATION:
        flags.append("Below minimum duration")

    if duration > MAX_DURATION:
        flags.append("Exceeds 60-second limit")

    if moment["speech_coverage"] < MIN_COVERAGE:
        flags.append("Very low speech coverage")

    if moment["largest_silence"] > 5:
        flags.append("Excessive silence")

    if boundaries["padding_reduced"]:
        flags.append("Padding reduced to fit duration")

    eligible = (
        MIN_DURATION <= duration <= MAX_DURATION
        and moment["speech_coverage"] >= MIN_COVERAGE
    )

    return {
        "candidate_id": moment["candidate_id"],
        "start": boundaries["start"],
        "end": boundaries["end"],
        "duration": boundaries["duration"],
        "padding_reduced": boundaries["padding_reduced"],
        "original_score": moment["original_score"],
        "speech_coverage": moment["speech_coverage"],
        "largest_silence": moment["largest_silence"],
        "component_scores": {
            key: round(value, 2)
            for key, value in scores.items()
        },
        "quality_score": round(final_score, 2),
        "eligible": eligible,
        "quality_flags": sorted(set(flags)),
        "transcript": moment["transcript"]
    }


def main():

    print("\n====================================")
    print("          MEDIA OS")
    print("       QUALITY RANKER V1.2")
    print("====================================")

    # Arguments:
    # 1. Boundary JSON input
    # 2. Ranked JSON output
    #
    # No arguments = legacy default paths.

    if len(sys.argv) not in (1, 3):
        print("\nUsage:")
        print(
            'python backend\\quality_ranker.py '
            '"boundary_input.json" "ranked_output.json"'
        )
        return

    if len(sys.argv) == 3:
        input_file = Path(
            sys.argv[1]
        ).expanduser().resolve()

        output_file = Path(
            sys.argv[2]
        ).expanduser().resolve()

    else:
        input_file = OUTPUT_DIR / "boundary_moments_v1.json"
        output_file = OUTPUT_DIR / "quality_ranked_moments_v1.json"

    if not input_file.is_file():
        raise FileNotFoundError(
            f"Boundary engine output not found: {input_file}"
        )

    print("\nLoading:", input_file.name)

    data = json.loads(
        input_file.read_text(encoding="utf-8")
    )

    moments = data.get("moments", [])

    print("Candidates received:", len(moments))

    ranked = [
        calculate_quality(moment)
        for moment in moments
    ]

    ranked.sort(
        key=lambda item: (
            item["eligible"],
            item["quality_score"]
        ),
        reverse=True
    )

    output = {
        "version": "1.2",
        "engine": "Media OS Clip Quality Ranker",
        "source_boundary_file": input_file.name,
        "weights": WEIGHTS,
        "total_candidates": len(ranked),
        "eligible_candidates": sum(
            item["eligible"] for item in ranked
        ),
        "moments": ranked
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

    print("\nRANKING RESULTS")

    for rank, moment in enumerate(ranked, 1):

        status = "ELIGIBLE" if moment["eligible"] else "REJECTED"

        print(f"\nRank {rank} | Candidate {moment['candidate_id']}")
        print("Quality score:", moment["quality_score"])
        print("Duration:", moment["duration"])
        print("Speech coverage:", moment["speech_coverage"], "%")
        print("Status:", status)

        if moment["padding_reduced"]:
            print("Boundary correction: Padding reduced")

        if moment["quality_flags"]:
            print("Flags:", ", ".join(moment["quality_flags"]))

    print("\n====================================")
    print("       RANKING COMPLETE")
    print("====================================")

    print("Total candidates:", len(ranked))
    print("Eligible:", output["eligible_candidates"])
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
