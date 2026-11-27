


import argparse
import json
import sys
from pathlib import Path

from faster_whisper import WhisperModel

# ==========================================
# MEDIA OS - SUBTITLE GENERATOR
# VERSION 2.2
# ==========================================

MODEL_NAME = "large-v3-turbo"


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Media OS Subtitle Generator V2.2"
    )

    parser.add_argument(
        "clips_dir",
        help="Folder containing input MP4 clips"
    )

    parser.add_argument(
        "output_dir",
        help="Folder for word-level subtitle JSON files"
    )

    return parser.parse_args()


def transcribe_clips(clips_dir, output_dir, task="transcribe"):

    if not clips_dir.exists():
        raise FileNotFoundError(
            f"Clips folder not found: {clips_dir}"
        )

    if not clips_dir.is_dir():
        raise NotADirectoryError(
            f"Clips path is not a directory: {clips_dir}"
        )

    clips = sorted(clips_dir.glob("*.mp4"))

    if not clips:
        raise FileNotFoundError(
            f"No MP4 clips found in: {clips_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n====================================")
    print("          MEDIA OS")
    print("      SUBTITLE GENERATOR V2.2")
    print("====================================")

    print("\nInput folder:", clips_dir)
    print("Output folder:", output_dir)
    print("Clips found:", len(clips))

    print("\nLoading Whisper model...")

    model = WhisperModel(
        MODEL_NAME,
        device="cpu",
        compute_type="int8",
        local_files_only=True
    )

    successful = 0
    failed = 0

    for clip in clips:

        print(f"\nProcessing: {clip.name}")

        try:

            segments, info = model.transcribe(
                str(clip),
                task=task,
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
                word_timestamps=True
            )

            words_data = []

            for segment in segments:

                if not segment.words:
                    continue

                for word in segment.words:

                    if not word.word.strip():
                        continue

                    words_data.append({
                        "start": round(word.start, 3),
                        "end": round(word.end, 3),
                        "text": word.word
                    })

            if not words_data:
                raise RuntimeError(
                    "No word timestamps were generated."
                )

            output_file = (
                output_dir / f"{clip.stem}_words.json"
            )

            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    {
                        "version": "2.2",
                        "clip": clip.name,
                        "language_detected": info.language,
                        "language_probability": round(
                            info.language_probability, 4
                        ),
                        "total_words": len(words_data),
                        "words": words_data
                    },
                    f,
                    ensure_ascii=False,
                    indent=2
                )

            print("Detected language:", info.language)
            print(
                "Language probability:",
                round(info.language_probability, 4)
            )
            print("Words captured:", len(words_data))
            print("Saved:", output_file.name)

            successful += 1

        except Exception as error:

            failed += 1

            print("TRANSCRIPTION FAILED")
            print("Error:", error)

    print("\n====================================")
    print(" SUBTITLE GENERATION COMPLETE")
    print("====================================")

    print("Total clips:", len(clips))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Output folder:", output_dir)

    if failed:
        return 1

    return 0


def main():

    args = parse_arguments()

    clips_dir = Path(args.clips_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    try:

        return transcribe_clips(
            clips_dir,
            output_dir
        )

    except Exception as error:

        print("\nPIPELINE ERROR:", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
