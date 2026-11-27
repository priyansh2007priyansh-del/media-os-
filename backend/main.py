

import sys
from pathlib import Path
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"

MODEL_NAME = "large-v3-turbo"


def load_model():
    print("\nMediaOS: Loading Whisper large-v3-turbo...")

    model = WhisperModel(
        MODEL_NAME,
        device="cpu",
        compute_type="int8",
        local_files_only=True
    )

    print("MediaOS: Model loaded successfully!")
    return model


def transcribe_video(model, video_path, output_file=None):
    video_path = Path(video_path)

    if not video_path.is_absolute():
        video_path = BASE_DIR / video_path

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if output_file is None:
        output_file = OUTPUT_DIR / f"{video_path.stem}_transcript.txt"
    else:
        output_file = Path(output_file)

        if not output_file.is_absolute():
            output_file = BASE_DIR / output_file

    output_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nMediaOS: Transcribing {video_path.name}")
    print("Please wait...\n")

    segments, info = model.transcribe(
        str(video_path),
        language="hi",
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False
    )

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(f"Language: {info.language}\n\n")

        for segment in segments:
            line = (
                f"[{segment.start:.2f}s - "
                f"{segment.end:.2f}s] "
                f"{segment.text.strip()}"
            )

            print(line)
            file.write(line + "\n")

    print("\nMediaOS: Transcription completed!")
    print(f"Saved transcript: {output_file}")

    return output_file


def main():
    print("===================================")
    print("          MEDIA OS")
    print("       AI TRANSCRIPTION")
    print("===================================")

    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("\nUsage:")
        print("python backend\\main.py videos\\input\\video.mp4")
        print(
            "python backend\\main.py videos\\input\\video.mp4 "
            "videos\\output\\run1\\transcript.txt"
        )
        sys.exit(1)

    model = load_model()

    output_file = sys.argv[2] if len(sys.argv) == 3 else None

    transcribe_video(model, sys.argv[1], output_file)


if __name__ == "__main__":
    main()
