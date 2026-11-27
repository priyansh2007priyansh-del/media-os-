import argparse
import json
import os
import subprocess
import cv2


class VerticalVideoRenderer:
    """
    Media OS - Vertical Renderer V1.1

    Generates 9:16 video using precomputed crop positions
    and merges the corresponding source audio.
    """

    def __init__(self, output_width=1080, output_height=1920):
        self.output_width = output_width
        self.output_height = output_height

    def render(self, video_path, json_path, output_path):

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        crops = data.get("crop_positions", [])

        if not crops:
            raise ValueError("No crop positions found.")

        crops = sorted(crops, key=lambda x: x["timestamp"])

        cap = None
        writer = None
        silent_path = None

        try:
            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                raise RuntimeError("Could not open source video.")

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if fps <= 0:
                raise RuntimeError("Invalid FPS.")

            if frame_width <= 0 or frame_height <= 0:
                raise RuntimeError("Invalid video dimensions.")

            # Calculate crop dimensions for the target aspect ratio.
            target_ratio = self.output_width / self.output_height
            source_ratio = frame_width / frame_height

            if source_ratio > target_ratio:
                crop_height = frame_height
                crop_width = int(crop_height * target_ratio)
            else:
                crop_width = frame_width
                crop_height = int(crop_width / target_ratio)

            start_time = float(crops[0]["timestamp"])

            os.makedirs(
                os.path.dirname(os.path.abspath(output_path)),
                exist_ok=True
            )

            silent_path = os.path.splitext(output_path)[0] + "_silent.mp4"

            writer = cv2.VideoWriter(
                silent_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (self.output_width, self.output_height)
            )

            if not writer.isOpened():
                raise RuntimeError("Could not initialize video writer.")

            cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)

            processed = 0

            print("MEDIA OS - VERTICAL RENDERER V1.1")
            print("---------------------------------")
            print("Source:", frame_width, "x", frame_height)
            print("Crop:", crop_width, "x", crop_height)
            print("Output:", self.output_width, "x", self.output_height)
            print("FPS:", round(fps, 2))
            print("Start time:", start_time)
            print("Samples:", len(crops))
            print()

            for i, crop in enumerate(crops):

                ret, frame = cap.read()

                if not ret:
                    print("Frame read ended at sample:", i)
                    break

                x = int(crop["crop_x"])
                y = int(crop.get("crop_y", 0))

                # Keep the crop inside the source frame.
                x = max(0, min(x, frame_width - crop_width))
                y = max(0, min(y, frame_height - crop_height))

                cropped = frame[
                    y:y + crop_height,
                    x:x + crop_width
                ]

                if cropped.size == 0:
                    raise RuntimeError(
                        f"Invalid crop at sample {i}"
                    )

                resized = cv2.resize(
                    cropped,
                    (self.output_width, self.output_height),
                    interpolation=cv2.INTER_AREA
                )

                writer.write(resized)
                processed += 1

                if processed % 100 == 0:
                    print(
                        f"Frames rendered: {processed}/{len(crops)}"
                    )

            writer.release()
            writer = None
            cap.release()
            cap = None

            if processed == 0:
                raise RuntimeError("No frames rendered.")

            print("\nSilent render complete.")
            print("Frames:", processed)

            # Merge the source audio with the rendered video.
            command = [
                "ffmpeg",
                "-y",
                "-ss", str(start_time),
                "-i", video_path,
                "-i", silent_path,
                "-map", "1:v:0",
                "-map", "0:a:0?",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                output_path
            ]

            print("\nMerging audio...")

            subprocess.run(command, check=True)

            print("\nVERTICAL RENDERING COMPLETE")
            print("---------------------------------")
            print("Frames:", processed)
            print("Resolution:", self.output_width, "x", self.output_height)
            print("Output:", output_path)
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if silent_path and os.path.exists(silent_path):
                try:
                    os.remove(silent_path)
                except OSError:
                    pass


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        default=(
            "videos/input/Loose Emotions EP 19｜ Stand Up Comedy ｜ "
            "ft. @ashishsolanki_1 @ComicKaustubhAgarwal & Vidit Sharma "
            "[jBg1FzIiOf0].mp4"
        )
    )

    parser.add_argument(
        "--json",
        default="videos/output/engine_video_test.json"
    )

    parser.add_argument(
        "--output",
        default="videos/output/vertical_render_test.mp4"
    )

    args = parser.parse_args()

    renderer = VerticalVideoRenderer()

    renderer.render(
        args.video,
        args.json,
        args.output
    )