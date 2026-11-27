


import argparse
import json
import subprocess
import sys
from pathlib import Path

# ==========================================
# MEDIA OS - SUBTITLE RENDERER
# VERSION 2.2
# ==========================================

FONT = "Arial"
FONT_SIZE = 76
MAX_WORDS_PER_LINE = 5


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Media OS Subtitle Renderer V2.2"
    )

    parser.add_argument(
        "clips_dir",
        help="Folder containing input MP4 clips"
    )

    parser.add_argument(
        "data_dir",
        help="Folder containing word timing JSON files"
    )

    parser.add_argument(
        "output_dir",
        help="Folder for final captioned videos and ASS files"
    )

    return parser.parse_args()


def timestamp(seconds):

    total_cs = round(float(seconds) * 100)

    hours = total_cs // 360000
    minutes = (total_cs % 360000) // 6000
    seconds_part = (total_cs % 6000) // 100
    centiseconds = total_cs % 100

    return (
        f"{hours}:{minutes:02d}:"
        f"{seconds_part:02d}.{centiseconds:02d}"
    )


def ass_time(seconds):
    return timestamp(seconds)


def make_ass(words, output_path):

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Viral,{FONT},{FONT_SIZE},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,90,90,350,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []
    group = []

    def add_group(group_words):

        if not group_words:
            return

        valid_words = []

        for word in group_words:

            clean = (
                str(word.get("text", ""))
                .strip()
                .replace("{", "")
                .replace("}", "")
                .replace("\\", "")
            )

            if not clean:
                continue

            start = float(word["start"])
            end = float(word["end"])

            if end <= start:
                continue

            valid_words.append({
                "start": start,
                "end": end,
                "text": clean
            })

        if not valid_words:
            return

        start = valid_words[0]["start"]
        end = valid_words[-1]["end"]

        text_parts = []

        for word in valid_words:

            duration = max(
                1,
                round(
                    (word["end"] - word["start"]) * 100
                )
            )

            text_parts.append(
                r"{\kf" + str(duration) + "}" + word["text"]
            )

        caption = " ".join(text_parts)

        events.append(
            f"Dialogue: 0,{ass_time(start)},{ass_time(end)},"
            f"Viral,,0,0,0,,{{\\an2}}{caption}"
        )

    for word in words:

        if group:

            previous = group[-1]

            gap = (
                float(word["start"])
                - float(previous["end"])
            )

            if (
                gap > 0.45
                or len(group) >= MAX_WORDS_PER_LINE
            ):

                add_group(group)
                group = []

        group.append(word)

    add_group(group)

    output_path.write_text(
        header + "\n".join(events),
        encoding="utf-8-sig"
    )

    return len(events)


def _escape_ffmpeg_filter_value(value):
    # Escape for FFmpeg's two-pass filtergraph + option string parsing.
    escaped = str(value).replace("\\", r"\\").replace(":", r"\:")
    return escaped.replace("'", r"'\\\''")


def render_video(clip, ass_path, output_path):

    clip_path = Path(clip).resolve()
    ass_file = Path(ass_path).resolve()
    out_path = Path(output_path).resolve()

    escaped_ass_name = _escape_ffmpeg_filter_value(ass_file.name)

    subtitle_filter = (
        f"ass=filename='{escaped_ass_name}'"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i", str(clip_path),
        "-vf", subtitle_filter,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "21",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path)
    ]

    result = subprocess.run(
        command,
        cwd=str(ass_file.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:

        print("FFmpeg rendering error:")
        print(result.stderr[-3000:])

        return False

    if not out_path.exists() or out_path.stat().st_size == 0:

        print("Output video was not created correctly.")
        return False

    return True


def process_subtitles(clips_dir, data_dir, output_dir):

    if not clips_dir.is_dir():
        raise FileNotFoundError(
            f"Clips folder not found: {clips_dir}"
        )

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Subtitle JSON folder not found: {data_dir}"
        )

    json_files = sorted(
        data_dir.glob("*_words.json")
    )

    if not json_files:
        raise FileNotFoundError(
            "No word timing JSON files found."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("          MEDIA OS")
    print("     SUBTITLE RENDERER V2.2")
    print("====================================")

    print("\nClips folder:", clips_dir)
    print("Subtitle data:", data_dir)
    print("Output folder:", output_dir)
    print("JSON files found:", len(json_files))

    successful = 0
    failed = 0

    for json_path in json_files:

        print(
            f"\nRendering subtitles: {json_path.name}"
        )

        try:

            with open(
                json_path,
                "r",
                encoding="utf-8"
            ) as f:

                data = json.load(f)

            words = data.get("words", [])

            if not words:
                raise ValueError(
                    "No word timestamps found."
                )

            clip_name = data.get("clip")

            if clip_name:
                clip = clips_dir / Path(clip_name).name
            else:
                clip_stem = json_path.stem.replace(
                    "_words", ""
                )
                clip = clips_dir / f"{clip_stem}.mp4"

            if not clip.is_file():
                raise FileNotFoundError(
                    f"Matching video not found: {clip.name}"
                )

            ass_path = (
                output_dir / f"{clip.stem}.ass"
            )

            output_path = (
                output_dir
                / f"{clip.stem}_captioned.mp4"
            )

            event_count = make_ass(
                words,
                ass_path
            )

            if event_count == 0:
                raise ValueError(
                    "No valid subtitle events generated."
                )

            print("Subtitle events:", event_count)

            success = render_video(
                clip,
                ass_path,
                output_path
            )

            if not success:
                raise RuntimeError(
                    "Video rendering failed."
                )

            print("Saved:", output_path.name)

            successful += 1

        except Exception as error:

            failed += 1

            print("PROCESSING FAILED:", error)

    print("\n====================================")
    print(" RENDERING COMPLETE")
    print("====================================")

    print("Total JSON files:", len(json_files))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Output folder:", output_dir)

    return 1 if failed else 0


def main():

    args = parse_arguments()

    clips_dir = Path(args.clips_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    try:

        return process_subtitles(
            clips_dir,
            data_dir,
            output_dir
        )

    except Exception as error:

        print("\nPIPELINE ERROR:", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
