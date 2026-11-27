
import cv2
from pathlib import Path

from face_detector import FaceDetector


VIDEO_PATH = (
    Path("videos/input")
    / "Loose Emotions EP 19｜ Stand Up Comedy ｜ ft. "
      "@ashishsolanki_1 @ComicKaustubhAgarwal & Vidit Sharma "
      "[jBg1FzIiOf0].mp4"
)

OUTPUT_PATH = Path("videos/output/face_detection_test.jpg")
TIMESTAMP = 425


def main():
    detector = FaceDetector()

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    capture.set(cv2.CAP_PROP_POS_MSEC, TIMESTAMP * 1000)

    success, frame = capture.read()
    capture.release()

    if not success:
        raise RuntimeError("Could not extract video frame.")

    detections = detector.detect(frame)

    for index, face in enumerate(detections, start=1):
        x = face["x"]
        y = face["y"]
        w = face["w"]
        h = face["h"]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            5
        )

        cv2.putText(
            frame,
            f"Face {index}",
            (x, max(40, y - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(OUTPUT_PATH), frame)

    print("Faces detected:", len(detections))
    print("Image saved:", OUTPUT_PATH.resolve())


if __name__ == "__main__":
    main()
