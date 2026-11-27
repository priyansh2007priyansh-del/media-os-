
import re
import subprocess
from pathlib import Path

# ==========================================
# MEDIA OS - SUBTITLE RENDERER
# VERSION 1.0
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CLIP_DIR = BASE_DIR / "videos" / "output" / "clips_v2"
SUBTITLE_DIR = BASE_DIR / "videos" / "output" / "subtitles"
OUTPUT_DIR = BASE_DIR / "videos" / "output" / "captioned"

# ASS video dimensions
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920

# Caption design
FONT_NAME = "Arial"
FONT_SIZE = 64
OUTLINE_SIZE = 5
SHADOW_SIZE = 2
BOTTOM_MARGIN = 250

# Words to highlight
HIGHLIGHT_WORDS = {
    "horrible", "funny", "crazy", "love",
    "cheated", "married", "seriously",
    "amazing", "never", "really", "wrong",
    "मज़ा", "गलती", "प्यार", "शादी",
    "धोखा", "सच", "नहीं", "कैसे"
}


def timestamp_to_ass(timestamp):
    hours, minutes, rest = timestamp.split(":")
    seconds, centiseconds = rest.split(",")

    return (
        f"{int(hours)}:"
        f"{int(minutes):02}:"
        f"{int(seconds):02}."
        f"{int(centiseconds) // 10:02}"
    )


def parse_srt(srt_path):
    content = srt_path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\n\s*\n", content.strip())

    captions = []

    for block in blocks:
        lines = block.strip().splitlines()

        if len(lines) < 3:
            continue

        if "-->" not in lines[1]:
            continue

        start, end = [
            value.strip() for value in lines[1].split("-->")
        ]

        text = " ".join(lines[2:]).strip()

        captions.append({
            "start": timestamp_to_ass(start),
            "end": timestamp_to_ass(end),
            "text": text
        })

    return captions


def style_caption(text):
    words = text.split()
    styled_words = []

    for word in words:
        clean = re.sub(r"[^\w]", "", word).lower()

        if clean in HIGHLIGHT_WORDS:
            styled_words.append(
                r"{\c&H00D7FF&}" + word + r"{\c&HFFFFFF&}"
            )
        else:
            styled_words.append(word)

    return " ".join(styled_words)


def create_ass(captions, output_path):

    header = f"""[Script Info]
Title: Media OS Captions
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: {VIDEO_WIDTH}
PlayResY: {VIDEO_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{FONT_NAME},{FONT_SIZE},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{OUTLINE_SIZE},{SHADOW_SIZE},2,70,70,{BOTTOM_MARGIN},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    with open(output_path, "w", encoding="utf-8-sig") as file:
        file.write(header)

        for caption in captions:
            text = style_caption(caption["text"])

            # Escape ASS special characters
            text = text.replace("\\", r"\\")
            text = text.replace("{", r"\{")
            text = text.replace("}", r"\}")

            file.write(
                f"Dialogue: 0,"
                f"{caption['start']},"
                f"{caption['end']},"
                f"Default,,0,0,0,,"
                f"{text}\n"
            )


def burn_subtitles(video_path, ass_path, output_path):

    # Use the subtitle filename from the working directory.
    # This avoids Windows drive-letter escaping in FFmpeg filters.
    filter_value = f"ass=filename={ass_path.name}"

    command = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vf", filter_value,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "21",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path)
    ]

    print("\nRendering video...")
    subprocess.run(
        command,
        cwd=str(ass_path.parent),
        check=True
    )


def main():

    print("====================================")
    print("          MEDIA OS")
    print("       SUBTITLE RENDERER")
    print("          VERSION 1.0")
    print("====================================")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    srt_files = sorted(
        SUBTITLE_DIR.glob("mediaos_v2_clip_*.srt")
    )

    if not srt_files:
        print("\nERROR: No subtitle files found.")
        return

    successful = 0

    for srt_path in srt_files:

        print(f"\nProcessing: {srt_path.name}")

        video_path = CLIP_DIR / f"{srt_path.stem}.mp4"

        if not video_path.exists():
            print("ERROR: Matching video not found.")
            continue

        ass_path = SUBTITLE_DIR / f"{srt_path.stem}.ass"
        output_path = OUTPUT_DIR / f"{srt_path.stem}_captioned.mp4"

        try:
            captions = parse_srt(srt_path)

            if not captions:
                print("ERROR: No captions found.")
                continue

            create_ass(captions, ass_path)

            print(f"Captions: {len(captions)}")
            print(f"ASS saved: {ass_path.name}")

            burn_subtitles(
                video_path,
                ass_path,
                output_path
            )

            print(f"SUCCESS: {output_path.name}")
            successful += 1

        except subprocess.CalledProcessError as error:
            print(f"FFmpeg error: {error}")

        except Exception as error:
            print(f"Processing error: {error}")

    print("\n====================================")
    print("       RENDERING COMPLETED")
    print("====================================")
    print(f"Successful videos: {successful}/{len(srt_files)}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
