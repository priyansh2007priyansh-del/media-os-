
import cv2
from pathlib import Path


class FaceDetector:
    """
    Media OS - Face Detector V2.0

    Neural-network face detection using OpenCV YuNet.
    """

    def __init__(
        self,
        model_path="models/face_detection_yunet_2023mar.onnx",
        confidence_threshold=0.75,
        nms_threshold=0.3,
        top_k=5000
    ):
        self.model_path = Path(model_path)

        if not self.model_path.is_absolute():
            self.model_path = (
                Path(__file__).resolve().parents[2]
                / self.model_path
            )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YuNet model not found: {self.model_path}"
            )

        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k

        self.detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            self.confidence_threshold,
            self.nms_threshold,
            self.top_k
        )

        print("YuNet Face Detector V2.0 loaded.")

    def detect(self, frame):
        """
        Detect faces in a BGR video frame.

        Returns face bounding boxes and YuNet confidence scores.
        """

        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]

        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)

        detections = []

        if faces is None:
            return detections

        for face in faces:
            x, y, w, h = face[:4]

            detections.append({
                "x": max(0, int(x)),
                "y": max(0, int(y)),
                "w": int(w),
                "h": int(h),
                "confidence": float(face[-1])
            })

        return detections

    def detect_video_frame(self, video_path, timestamp):
        """
        Read one video frame at a given timestamp in seconds.
        """

        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(str(video_path))

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        try:
            capture.set(
                cv2.CAP_PROP_POS_MSEC,
                max(0, timestamp) * 1000
            )

            success, frame = capture.read()

            if not success:
                return []

            return self.detect(frame)

        finally:
            capture.release()
