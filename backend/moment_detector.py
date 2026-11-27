
import re
import json
import sys
from pathlib import Path

# ==========================================
# MEDIA OS - VIRAL MOMENT DETECTOR
# VERSION 2.1
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"

MIN_CLIP_DURATION = 20
MAX_CLIP_DURATION = 60
WINDOW_STEP = 5
TOP_MOMENTS = 20
MIN_SCORE = 8

# English and Hinglish indicators
HOOK_WORDS = [
    "wait", "what", "why", "how", "actually",
    "listen", "imagine", "believe", "secret",
    "truth", "never", "always", "seriously",
    "socho", "sach", "kyun", "kaise", "kya"
]

EMOTION_WORDS = [
    "love", "hate", "cry", "sad", "angry",
    "scared", "afraid", "shocked", "emotional",
    "hurt", "pain", "happy", "relationship",
    "pyaar", "dard", "rona", "khush", "gussa",
    "दिल", "प्यार", "दर्द", "खुश", "गुस्सा"
]

STORY_WORDS = [
    "story", "happened", "one day", "remember",
    "when i", "when we", "my life", "because",
    "then", "after that", "ek din", "mere saath",
    "hua tha", "uske baad", "एक दिन", "मेरे साथ",
    "उसके बाद", "कहानी"
]

HUMOUR_WORDS = [
    "haha", "hahaha", "funny", "joke", "comedy",
    "laugh", "laughing", "lol", "bro", "roast",
    "mazaak", "hasna", "हंसी", "मजाक", "हंस"
]

SURPRISE_WORDS = [
    "unbelievable", "shocking", "crazy", "unexpected",
    "seriously", "never expected", "suddenly",
    "pagal", "अजीब", "अचानक", "यकीन"
]


def find_transcript():
    files = list(OUTPUT_DIR.glob("*_transcript.txt"))

    if not files:
        raise FileNotFoundError(
            "No transcript found in videos/output."
        )

    return max(files, key=lambda p: p.stat().st_mtime)


def load_transcript(file_path):
    pattern = re.compile(
        r"\[(\d+(?:\.\d+)?)s\s*-\s*"
        r"(\d+(?:\.\d+)?)s\]\s*(.*)"
    )

    segments = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            match = pattern.match(line.strip())

            if not match:
                continue

            start = float(match.group(1))
            end = float(match.group(2))
            text = match.group(3).strip()

            if text and end > start:
                segments.append({
                    "start": start,
                    "end": end,
                    "text": text
                })

    return sorted(segments, key=lambda x: x["start"])


def count_matches(text, keywords):
    text = text.lower()

    return sum(
        1 for word in keywords
        if word.lower() in text
    )


def score_window(group):
    text = " ".join(
        segment["text"] for segment in group
    )

    duration = group[-1]["end"] - group[0]["start"]

    score = 0
    reasons = []

    hooks = count_matches(text, HOOK_WORDS)
    emotions = count_matches(text, EMOTION_WORDS)
    stories = count_matches(text, STORY_WORDS)
    humour = count_matches(text, HUMOUR_WORDS)
    surprises = count_matches(text, SURPRISE_WORDS)

    if hooks:
        score += min(hooks * 3, 15)
        reasons.append("Hook indicators")

    if emotions:
        score += min(emotions * 4, 16)
        reasons.append("Emotional indicators")

    if stories:
        score += min(stories * 3, 12)
        reasons.append("Storytelling indicators")

    if humour:
        score += min(humour * 4, 16)
        reasons.append("Humour indicators")

    if surprises:
        score += min(surprises * 4, 16)
        reasons.append("Surprise indicators")

    # Reward meaningful transcript content.
    word_count = len(text.split())

    if word_count >= 35:
        score += 5

    if word_count >= 70:
        score += 5

    # Penalize extremely sparse windows.
    if word_count < 10:
        score -= 10

    # Prefer clips around 30-50 seconds.
    if 30 <= duration <= 50:
        score += 10
    elif MIN_CLIP_DURATION <= duration <= MAX_CLIP_DURATION:
        score += 5

    return {
        "start": round(group[0]["start"], 2),
        "end": round(group[-1]["end"], 2),
        "duration": round(duration, 2),
        "score": max(0, min(score, 100)),
        "reasons": reasons,
        "transcript": text
    }


def create_windows(segments):
    candidates = []

    if not segments:
        return candidates

    video_end = segments[-1]["end"]
    window_start = max(0, segments[0]["start"])

    while window_start < video_end:
        window_end = window_start + MAX_CLIP_DURATION

        group = [
            segment for segment in segments
            if segment["end"] > window_start
            and segment["start"] < window_end
        ]

        if len(group) >= 2:
            actual_start = group[0]["start"]
            actual_end = group[-1]["end"]
            duration = actual_end - actual_start

            if MIN_CLIP_DURATION <= duration <= MAX_CLIP_DURATION:
                candidates.append(score_window(group))

        window_start += WINDOW_STEP

    return candidates


def remove_duplicate_moments(candidates):
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []

    for candidate in candidates:
        duplicate = False

        for existing in selected:
            overlap_start = max(
                candidate["start"],
                existing["start"]
            )

            overlap_end = min(
                candidate["end"],
                existing["end"]
            )

            overlap = max(0, overlap_end - overlap_start)

            shorter_duration = min(
                candidate["duration"],
                existing["duration"]
            )

            if shorter_duration > 0:
                overlap_ratio = overlap / shorter_duration

                if overlap_ratio >= 0.50:
                    duplicate = True
                    break

        if not duplicate:
            selected.append(candidate)

        if len(selected) >= TOP_MOMENTS:
            break

    return selected


def detect_moments(segments):
    print("Creating overlapping windows...")

    candidates = create_windows(segments)

    print("Windows evaluated:", len(candidates))

    candidates = [
        item for item in candidates
        if item["score"] >= MIN_SCORE
    ]

    print("Removing duplicate moments...")

    return remove_duplicate_moments(candidates)


def save_results(candidates, transcript_path, output_file):
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "version": "2.1",
        "source_transcript": transcript_path.name,
        "total_candidates": len(candidates),
        "moments": candidates
    }

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4
        )

    return output_file


def show_help():
    print("\nUsage:")
    print(
        'python backend\\moment_detector.py '
        '"transcript.txt" "output.json"'
    )
    print("\nArguments:")
    print("  transcript.txt   Input timestamped transcript")
    print("  output.json      Destination for detected moments")
    print("\nIf no arguments are provided, the script searches")
    print("videos/output for the latest *_transcript.txt file.")


def main():
    print("\n====================================")
    print("          MEDIA OS")
    print("   VIRAL MOMENT DETECTOR V2.1")
    print("====================================")

    if len(sys.argv) == 2 and sys.argv[1] in ("--help", "-h"):
        show_help()
        return

    if len(sys.argv) > 3:
        show_help()
        sys.exit(1)

    if len(sys.argv) >= 2:
        transcript_path = Path(sys.argv[1]).expanduser()

        if not transcript_path.is_absolute():
            transcript_path = BASE_DIR / transcript_path

        transcript_path = transcript_path.resolve()
    else:
        transcript_path = find_transcript()

    if not transcript_path.is_file():
        raise FileNotFoundError(
            f"Transcript not found: {transcript_path}"
        )

    if len(sys.argv) >= 3:
        output_file = Path(sys.argv[2]).expanduser()

        if not output_file.is_absolute():
            output_file = BASE_DIR / output_file

        output_file = output_file.resolve()

    elif len(sys.argv) == 2:
        output_file = (
            OUTPUT_DIR /
            f"{transcript_path.stem}_viral_moments_v2.json"
        )
    else:
        output_file = OUTPUT_DIR / "viral_moments_v2.json"

    print("\nLoading:", transcript_path.name)

    segments = load_transcript(transcript_path)

    print("Transcript segments:", len(segments))

    if not segments:
        print("No timestamped transcript found.")
        return

    print("\nAnalyzing potential moments...")

    candidates = detect_moments(segments)

    output_file = save_results(
        candidates,
        transcript_path,
        output_file
    )

    print("\n====================================")
    print("        DETECTION COMPLETE")
    print("====================================")

    print("Potential moments:", len(candidates))
    print("Saved to:", output_file)

    for index, moment in enumerate(candidates[:10], 1):
        print(
            f"\n{index}. "
            f"{moment['start']}s - {moment['end']}s"
        )

        print("Duration:", moment["duration"])
        print("Heuristic score:", moment["score"])
        print("Signals:", ", ".join(moment["reasons"]))
        print("Text:", moment["transcript"][:250])


if __name__ == "__main__":
    main()
