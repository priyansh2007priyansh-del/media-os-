
import argparse
import json
import math
import subprocess
from pathlib import Path


# ==========================================
# MEDIA OS - FULL FRAME EXTRACTOR
# VERSION 1.0
# ==========================================

MIN_DURATION = 20.0
MAX_DURATION = 60.0
EOF_CLAMP_TOLERANCE = 1.0


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Media OS Full-Frame Extractor V1.0"
    )

    parser.add_argument("source_video")
    parser.add_argument("ranked_json")
    parser.add_argument("output_dir")

    parser.add_argument(
        "--max-clips",
        type=int,
        default=1
    )

    parser.add_argument(
        "--crf",
        type=int,
        default=18
    )

    return parser.parse_args()


def run_command(command):
    return subprocess.run(
        command,
        capture_output=True,
        text=True
    )


def probe_video(video_path):
    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height",
        "-of", "json",
        str(video_path)
    ]

    result = run_command(command)

    if result.returncode != 0:
        raise RuntimeError(
            "FFprobe failed:\n" + result.stderr[-2000:]
        )

    data = json.loads(result.stdout)

    duration = float(data["format"]["duration"])

    video_stream = next(
        (
            stream for stream in data.get("streams", [])
            if stream.get("codec_type") == "video"
        ),
        None
    )

    if not video_stream:
        raise RuntimeError("No video stream found.")

    return {
        "duration": duration,
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"])
    }


def load_candidates(json_path, max_clips):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    moments = data.get("moments", [])

    if not isinstance(moments, list):
        raise ValueError("Invalid ranked JSON structure.")

    eligible = [
        moment for moment in moments
        if moment.get("eligible") is True
    ]

    eligible.sort(
        key=lambda moment: float(
            moment.get("quality_score", 0)
        ),
        reverse=True
    )

    selected = eligible[:max_clips]

    print("\nRANKED CANDIDATES")

    for moment in selected:
        print(
            f"Candidate {moment.get('candidate_id')} | "
            f"Score: {moment.get('quality_score')} | "
            f"Duration: {moment.get('duration')}s"
        )

    return selected


def extract_clip(
    source_video,
    moment,
    index,
    output_dir,
    source_metadata,
    crf
):
    try:
        start = float(moment["start"])
        end = float(moment["end"])
        duration = end - start

        if not all(
            math.isfinite(value)
            for value in (start, end, duration)
        ):
            raise ValueError("Non-finite timestamps.")

        if start < 0 or end <= start:
            raise ValueError("Invalid timestamps.")

        source_duration = float(source_metadata["duration"])

        if end > source_duration:
            overshoot = end - source_duration
            if (
                overshoot <= EOF_CLAMP_TOLERANCE
                and start < source_duration
            ):
                print(
                    f"Clamping candidate end from {end:.2f}s "
                    f"to source duration {source_duration:.2f}s"
                )
                end = source_duration
                duration = end - start
            else:
                raise ValueError(
                    "Candidate exceeds source video duration."
                )

        if end <= start:
            raise ValueError("Invalid timestamps.")

        if duration < MIN_DURATION or duration > MAX_DURATION:
            raise ValueError(
                f"Duration outside limits: {duration:.2f}s"
            )

        candidate_id = moment["candidate_id"]
        score = float(moment.get("quality_score", 0))

        output_file = output_dir / (
            f"mediaos_fullframe_clip_{index:02d}_"
            f"candidate_{candidate_id}.mp4"
        )

        if output_file.exists():
            print(
                "\nSkipping existing file:",
                output_file.name
            )
            return None

        print("\nEXTRACTING")
        print("Candidate:", candidate_id)
        print("Quality score:", score)
        print(f"Start: {start:.2f}s")
        print(f"End: {end:.2f}s")
        print(f"Duration: {duration:.2f}s")

        command = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-ss", f"{start:.6f}",
            "-i", str(source_video),
            "-t", f"{duration:.6f}",
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_file)
        ]

        result = run_command(command)

        if result.returncode != 0:
            print("FFmpeg extraction failed:")
            print(result.stderr[-3000:])
            return None

        if (
            not output_file.exists()
            or output_file.stat().st_size == 0
        ):
            print("Output file is missing or empty.")
            return None

        output_metadata = probe_video(output_file)

        print("\nOUTPUT VALIDATION")
        print(
            f"Resolution: "
            f"{output_metadata['width']}x"
            f"{output_metadata['height']}"
        )
        print(
            f"Duration: "
            f"{output_metadata['duration']:.2f}s"
        )
        print(
            f"File size: "
            f"{output_file.stat().st_size / (1024 * 1024):.2f} MB"
        )

        if (
            output_metadata["width"] != source_metadata["width"]
            or output_metadata["height"] != source_metadata["height"]
        ):
            raise RuntimeError(
                "Full-frame resolution was not preserved."
            )

        if abs(output_metadata["duration"] - duration) > 1.0:
            raise RuntimeError(
                "Output duration differs significantly from target."
            )

        print("VALIDATION PASSED")
        print("Saved:", output_file.name)

        return output_file

    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        print(
            f"Candidate extraction failed: {error}"
        )
        return None


def main():
    args = parse_arguments()

    source_video = Path(args.source_video).resolve()
    ranked_json = Path(args.ranked_json).resolve()
    output_dir = Path(args.output_dir).resolve()

    print("\n====================================")
    print("          MEDIA OS")
    print("     FULL-FRAME EXTRACTOR V1.0")
    print("====================================")

    if not source_video.is_file():
        raise FileNotFoundError(source_video)

    if not ranked_json.is_file():
        raise FileNotFoundError(ranked_json)

    if args.max_clips < 1:
        raise ValueError("--max-clips must be at least 1.")

    if not 0 <= args.crf <= 51:
        raise ValueError("--crf must be between 0 and 51.")

    source_metadata = probe_video(source_video)

    print("\nSOURCE VIDEO")
    print("File:", source_video.name)
    print(
        f"Resolution: {source_metadata['width']}x"
        f"{source_metadata['height']}"
    )
    print(
        f"Duration: {source_metadata['duration']:.2f}s"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates(
        ranked_json,
        args.max_clips
    )

    if not candidates:
        print("No eligible candidates found.")
        return

    successful = 0

    for index, moment in enumerate(candidates, 1):
        output = extract_clip(
            source_video,
            moment,
            index,
            output_dir,
            source_metadata,
            args.crf
        )

        if output:
            successful += 1

    print("\n====================================")
    print("       EXTRACTION COMPLETE")
    print("====================================")
    print("Selected candidates:", len(candidates))
    print("Successful extractions:", successful)
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
