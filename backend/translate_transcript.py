from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("MediaOS: Loading translation model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

tokenizer.src_lang = "hin_Deva"

transcripts = list(OUTPUT_DIR.glob("*_transcript.txt"))

if not transcripts:
    print("No transcript found!")
    raise SystemExit

transcript_file = transcripts[0]
print(f"Reading: {transcript_file.name}")

lines = transcript_file.read_text(encoding="utf-8").splitlines()
lines = lines[:12]

translated_lines = []

for line in lines:
    if not line.strip() or line.startswith("Language:"):
        translated_lines.append(line)
        continue
    if "]" not in line:
        translated_lines.append(line)
        continue

    timestamp, speech = line.split("]", 1)
    speech = speech.strip()

    if not speech:
        translated_lines.append(line)
        continue

    inputs = tokenizer(
        speech,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    outputs = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
        max_length=256
    )

    english = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True
    )[0]

    translated_line = f"{timestamp}] {english}"

    print(translated_line)
    translated_lines.append(translated_line)

output_file = OUTPUT_DIR / f"{transcript_file.stem}_english.txt"

output_file.write_text(
    "\n".join(translated_lines),
    encoding="utf-8"
)

print("\nTranslation completed!")
print(f"Saved at: {output_file}")