import argparse
import json
import os
import re
from pathlib import Path

import torch
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRANSLATION_MODEL = ROOT / "models" / "indictrans2-hi-en"

WHISPER_CACHE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"
    / "snapshots"
)

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}

_whisper_instance = None
_translation_tokenizer = None
_translation_model = None
_loaded_whisper_path = None
_loaded_translation_path = None


def find_whisper_model():
    configured = os.environ.get("MEDIAOS_WHISPER_MODEL")

    if configured:
        path = Path(configured).expanduser().resolve()
        if not (path / "model.bin").is_file():
            raise FileNotFoundError(f"Whisper model.bin not found: {path}")
        return path

    if not WHISPER_CACHE.is_dir():
        raise FileNotFoundError(f"Whisper cache not found: {WHISPER_CACHE}")

    snapshots = sorted(
        (
            p for p in WHISPER_CACHE.iterdir()
            if p.is_dir() and (p / "model.bin").is_file()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not snapshots:
        raise FileNotFoundError("No complete Whisper snapshot found")

    return snapshots[0]


def load_whisper(model_dir=None):
    global _whisper_instance, _loaded_whisper_path

    path = Path(model_dir).resolve() if model_dir else find_whisper_model()

    if not (path / "model.bin").is_file():
        raise FileNotFoundError(f"Whisper model.bin not found: {path}")

    if _whisper_instance is None or _loaded_whisper_path != path:
        print(f"[Subtitle Engine] Loading Whisper: {path}")

        _whisper_instance = WhisperModel(
            str(path),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
        _loaded_whisper_path = path

    return _whisper_instance


def load_translation_model(model_dir=None):
    global _translation_tokenizer, _translation_model
    global _loaded_translation_path

    path = Path(model_dir or DEFAULT_TRANSLATION_MODEL).resolve()

    if not path.is_dir():
        raise FileNotFoundError(f"IndicTrans2 model not found: {path}")

    if _translation_model is None or _loaded_translation_path != path:
        print(f"[Subtitle Engine] Loading IndicTrans2: {path}")

        _translation_tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            trust_remote_code=True,
            local_files_only=True,
        )

        _translation_model = AutoModelForSeq2SeqLM.from_pretrained(
            str(path),
            trust_remote_code=True,
            local_files_only=True,
        ).to("cpu")

        _translation_model.eval()
        _loaded_translation_path = path

    return _translation_tokenizer, _translation_model


def contains_devanagari(text):
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def correct_known_terms(text):
    """
    Optional corrections for a verified relationship-video context.
    Do not enable globally for unrelated videos or real names.
    """
    replacements = [
        (r"\bred flakes?\b", "red flags"),
        (r"\bpatton\b", "pattern"),
        (r"\bpatten\b", "pattern"),
    ]

    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    return text


def translate_hindi_to_english(text, tokenizer, model):
    text = re.sub(r"\s+", " ", text).strip()

    if not text or not contains_devanagari(text):
        return text

    source = f"hin_Deva eng_Latn {text}"

    inputs = tokenizer(
        [source],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    )

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            num_beams=5,
            num_return_sequences=1,
            max_new_tokens=96,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
            early_stopping=True,
        )

    result = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0].strip()

    if not result:
        raise ValueError("IndicTrans2 returned an empty translation")

    return result


def distribute_segment_timing(text, start, end):
    words = text.split()
    start, end = float(start), float(end)

    if not words or end <= start:
        return []

    weights = [max(1, len(w.strip(".,!?;:"))) for w in words]
    total = sum(weights)
    duration = end - start
    cursor = start
    result = []

    for i, (word, weight) in enumerate(zip(words, weights)):
        word_end = (
            end if i == len(words) - 1
            else cursor + duration * weight / total
        )

        result.append({
            "start": round(cursor, 3),
            "end": round(word_end, 3),
            "text": word,
        })
        cursor = word_end

    return result


def whisper_words_from_segment(segment):
    result = []

    for word in segment.words or []:
        text = (word.word or "").strip()

        if word.start is None or word.end is None:
            continue

        if text and float(word.end) > float(word.start):
            result.append({
                "start": round(float(word.start), 3),
                "end": round(float(word.end), 3),
                "text": text,
            })

    if result:
        return result

    return distribute_segment_timing(
        segment.text or "",
        segment.start,
        segment.end,
    )


def split_translation_chunks(words, max_seconds=4.0, max_words=10):
    chunks = []
    current = []

    for word in words:
        if current:
            duration = word["end"] - current[0]["start"]
            gap = word["start"] - current[-1]["end"]

            if (
                duration > max_seconds
                or len(current) >= max_words
                or gap > 0.8
            ):
                chunks.append(current)
                current = []

        current.append(word)

        if word["text"].endswith((".", "!", "?", "।")):
            chunks.append(current)
            current = []

    if current:
        chunks.append(current)

    return chunks


def process_clip(
    clip_path,
    output_dir,
    whisper_model,
    tokenizer,
    translation_model,
    beam_size=8,
    language=None,
):
    clip_path = Path(clip_path)
    output_dir = Path(output_dir)

    print(f"[Subtitle Engine] Processing: {clip_path.name}")

    prompt = os.environ.get("MEDIAOS_TRANSCRIPTION_PROMPT", "").strip()
    correction_profile = os.environ.get(
        "MEDIAOS_CORRECTION_PROFILE", ""
    ).strip().lower()

    options = {
        "task": "transcribe",
        "language": language,
        "beam_size": beam_size,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "word_timestamps": True,
    }

    if prompt:
        options["initial_prompt"] = prompt

    print(f"[Subtitle Engine] Beam size: {beam_size}")
    print(f"[Subtitle Engine] Context prompt: {bool(prompt)}")
    print(f"[Subtitle Engine] Correction profile: {correction_profile or 'none'}")

    segments, info = whisper_model.transcribe(
        str(clip_path),
        **options,
    )

    words = []
    translated = False
    estimated = False
    whisper_timing = False

    for segment in segments:
        source_words = whisper_words_from_segment(segment)

        if not source_words:
            continue

        if not segment.words:
            estimated = True

        for chunk in split_translation_chunks(source_words):
            text = " ".join(w["text"] for w in chunk)

            if contains_devanagari(text):
                english = translate_hindi_to_english(
                    text, tokenizer, translation_model
                )

                if correction_profile == "relationship":
                    english = correct_known_terms(english)

                words.extend(
                    distribute_segment_timing(
                        english,
                        chunk[0]["start"],
                        chunk[-1]["end"],
                    )
                )

                translated = True
                estimated = True

            else:
                # Preserve original Whisper timestamps for English words.
                words.extend(chunk)
                whisper_timing = True

    if estimated and whisper_timing:
        timing_source = (
            "mixed_whisper_word_timestamps_and_"
            "estimated_segment_distribution"
        )
    elif estimated:
        timing_source = "estimated_segment_distribution"
    elif whisper_timing:
        timing_source = "whisper_word_timestamps_with_fallback"
    else:
        timing_source = "none"

    output = {
        "version": "3.0",
        "clip": clip_path.name,
        "language_detected": info.language,
        "language_probability": round(
            float(info.language_probability or 0.0), 4
        ),
        "subtitle_language": "en",
        "translation_applied": translated,
        "timing_source": timing_source,
        "total_words": len(words),
        "words": words,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{clip_path.stem}_words.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print(f"[Subtitle Engine] Saved {len(words)} words: {output_path.name}")
    return output_path


def generate_subtitles(
    clips_dir,
    output_dir,
    whisper_model_dir=None,
    translation_model_dir=None,
    beam_size=8,
    language=None,
):
    clips_dir = Path(clips_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if not clips_dir.is_dir():
        raise NotADirectoryError(f"Clips directory not found: {clips_dir}")

    clips = sorted(
        p for p in clips_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not clips:
        print(f"[Subtitle Engine] No supported clips: {clips_dir}")
        return {"processed": [], "failed": []}

    whisper = load_whisper(whisper_model_dir)
    tokenizer, translation_model = load_translation_model(
        translation_model_dir
    )

    processed, failed = [], []

    for clip in clips:
        try:
            result = process_clip(
                clip,
                output_dir,
                whisper,
                tokenizer,
                translation_model,
                beam_size=beam_size,
                language=language,
            )
            processed.append(str(result))
        except Exception as exc:
            print(f"[Subtitle Engine] FAILED: {clip.name}: {exc}")
            failed.append({"clip": clip.name, "error": str(exc)})

    print(
        f"[Subtitle Engine] Finished. "
        f"Success: {len(processed)}, Failed: {len(failed)}"
    )

    return {"processed": processed, "failed": failed}


def main():
    parser = argparse.ArgumentParser(
        description="Media OS Universal Subtitle Engine"
    )

    parser.add_argument("--clips", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--whisper-model", default=None)
    parser.add_argument("--translation-model", default=None)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--language", default=None)

    args = parser.parse_args()

    result = generate_subtitles(
        clips_dir=args.clips,
        output_dir=args.output,
        whisper_model_dir=args.whisper_model,
        translation_model_dir=args.translation_model,
        beam_size=args.beam_size,
        language=args.language,
    )

    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()