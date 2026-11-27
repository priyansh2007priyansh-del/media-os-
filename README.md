# Media OS

AI clipping pipeline that turns long videos into captioned vertical Shorts/Reels.
Two engines: **comedy/talk** (transcript-based) and **gaming** (GTA5/GTA6 highlight detection).

## Pipeline

**Comedy engine**
Transcription (Whisper) -> moment detection -> boundary refinement -> quality ranking
-> full-frame clip extraction -> smart reframing (face / speaker / reaction) -> vertical render
-> subtitle generation (+ Hindi-to-English translation) -> caption render

**Gaming engine**
Frame sampling + motion/audio/event signals -> event grouping -> highlight selection
-> clip extraction -> center-crop vertical render -> subtitles

## Setup

1. Install Python 3.10+ and FFmpeg (make sure `ffmpeg` and `ffprobe` are on your PATH).
2. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```
3. Download the models (they are not included in this repo). Expected locations:
   - Whisper `large-v3-turbo` for faster-whisper (loaded from local cache)
   - `models/face_detection_yunet_2023mar.onnx` (YuNet face detector)
   - `models/indictrans2-hi-en` (Hindi-to-English translation)

   Check the paths in `backend/main.py`, `backend/smart_reframing/face_detector.py`
   and `backend/universal_subtitle_engine.py` if your setup differs.

## Usage

Put your video in `videos/input/`, then run from the project root:

```
# Comedy / talk content
python backend/mediaos_pipeline.py videos/input/video.mp4 --engine comedy --max-clips 3

# Gaming content
python backend/mediaos_pipeline.py videos/input/gameplay.mp4 --engine gaming --game gta5 --max-clips 5
```

Each run writes to its own timestamped folder under `videos/output/`.

## Notes

- Only process videos you own or have permission to use.
- Transcription is currently set to Hindi (`language="hi"` in `backend/main.py`).
  Change or remove it for other languages.
- This project is a work in progress.
