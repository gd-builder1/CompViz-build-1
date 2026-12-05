"""
Face Detection and Dataset Storage Utility
------------------------------------------
Captures faces from a live webcam feed (or video file), filters out blurry or
undersized detections, and stores cropped face images organized by person label
alongside a CSV metadata log.

Requirements:
    pip install opencv-python

Usage Examples:
    python face_capture.py --name "Alice"
    python face_capture.py --name "Bob" --mode auto --max-faces 50 --interval 0.5
    python face_capture.py --name "Charlie" --source path/to/video.mp4 --grayscale
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


class FaceCollector:
    """Detects, validates, and stores cropped face images from video frames."""

    def __init__(
        self,
        person_name: str,
        output_dir: str = "face_dataset",
        min_face_size: Tuple[int, int] = (80, 80),
        target_size: Tuple[int, int] = (224, 224),
        padding_ratio: float = 0.15,
        blur_threshold: float = 60.0,
        grayscale: bool = False,
    ) -> None:
        self.person_name = self._sanitize_name(person_name)
        self.base_dir = Path(output_dir)
        self.person_dir = self.base_dir / self.person_name
        self.person_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_path = self.base_dir / "metadata.csv"
        self.min_face_size = min_face_size
        self.target_size = target_size
        self.padding_ratio = padding_ratio
        self.blur_threshold = blur_threshold
        self.grayscale = grayscale

        # Load OpenCV's built-in Haar Cascade frontal face detector
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

        self._init_metadata_csv()
        self.saved_count = len(list(self.person_dir.glob("*.jpg")))

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Sanitize label for safe filesystem folder naming."""
        cleaned = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip())
        return cleaned or "unknown"

    def _init_metadata_csv(self) -> None:
        """Create metadata CSV with headers if it does not already exist."""
        if not self.metadata_path.exists():
            with open(self.metadata_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "person_name",
                    "file_path",
                    "x",
                    "y",
                    "width",
                    "height",
                    "sharpness_score",
                    "grayscale",
                ])

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in a BGR frame and return bounding boxes (x, y, w, h)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=self.min_face_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        # Sort largest face first
        return sorted([tuple(map(int, box)) for box in faces], key=lambda b: b[2] * b[3], reverse=True)

    @staticmethod
    def compute_sharpness(image: np.ndarray) -> float:
        """Estimate image sharpness using the variance of the Laplacian."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def extract_face(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Crop face with optional padding and resize to target dimensions."""
        h_img, w_img = frame.shape[:2]
        x, y, w, h = bbox

        pad_w = int(w * self.padding_ratio)
        pad_h = int(h * self.padding_ratio)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(w_img, x + w + pad_w)
        y2 = min(h_img, y + h + pad_h)

        crop = frame[y1:y2, x1:x2]
        resized = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)

        if self.grayscale:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return resized

    def save_face(
        self,
        face_img: np.ndarray,
        bbox: Tuple[int, int, int, int],
        sharpness: float,
    ) -> Path:
        """Save processed face image to disk and log metadata."""
        now = datetime.now()
        timestamp_str = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        self.saved_count += 1
        filename = f"{self.person_name}_{timestamp_str}_{self.saved_count:04d}.jpg"
        file_path = self.person_dir / filename

        cv2.imwrite(str(file_path), face_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        with open(self.metadata_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                now.isoformat(),
                self.person_name,
                str(file_path),
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
                round(sharpness, 2),
                self.grayscale,
            ])

        return file_path


def parse_source(source_arg: str):
    """Interpret numeric strings as camera indices, otherwise treat as file/stream path."""
    return int(source_arg) if source_arg.isdigit() else source_arg


def run_capture(args: argparse.Namespace) -> None:
    """Main video loop for detecting and storing faces."""
    collector = FaceCollector(
        person_name=args.name,
        output_dir=args.output,
        min_face_size=(args.min_size, args.min_size),
        target_size=(args.img_size, args.img_size),
        blur_threshold=args.blur_threshold,
        grayscale=args.grayscale,
    )

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.source}")

    auto_mode = args.mode == "auto"
    last_capture_time = 0.0
    status_message = "Ready"

    print(f"[INFO] Storing faces for '{collector.person_name}' in: {collector.person_dir}")
    print("[CONTROLS] [SPACE] Capture now | [A] Toggle Auto/Manual | [Q] Quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video stream reached.")
                break

            display_frame = frame.copy()
            faces = collector.detect_faces(frame)
            current_time = time.time()

            for idx, (x, y, w, h) in enumerate(faces):
                face_crop = collector.extract_face(frame, (x, y, w, h))
                sharpness = collector.compute_sharpness(face_crop)
                is_sharp = sharpness >= collector.blur_threshold

                # Primary face (largest) in green if sharp, amber if blurry; secondary faces in blue
                if idx == 0:
                    color = (0, 220, 0) if is_sharp else (0, 165, 255)
                else:
                    color = (255, 180, 0)

                cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                label = f"Sharpness: {sharpness:.1f}" + ("" if is_sharp else " (Blurry)")
                cv2.putText(
                    display_frame,
                    label,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            # Handle automatic capture on the largest detected face
            if (
                auto_mode
                and len(faces) > 0
                and (current_time - last_capture_time) >= args.interval
            ):
                primary_bbox = faces[0]
                face_crop = collector.extract_face(frame, primary_bbox)
                sharpness = collector.compute_sharpness(face_crop)
                if sharpness >= collector.blur_threshold:
                    saved_path = collector.save_face(face_crop, primary_bbox, sharpness)
                    last_capture_time = current_time
                    status_message = f"Saved: {saved_path.name}"
                else:
                    status_message = "Skipped blurry frame"

            # Draw HUD overlay
            mode_text = "AUTO" if auto_mode else "MANUAL"
            hud_top = (
                f"Label: {collector.person_name} | "
                f"Saved: {collector.saved_count}/{args.max_faces} | "
                f"Mode: {mode_text}"
            )
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 65), (25, 25, 25), -1)
            cv2.putText(
                display_frame,
                hud_top,
                (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display_frame,
                f"Status: {status_message} | [SPACE] Save  [A] Auto  [Q] Quit",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 220, 255),
                1,
            )

            cv2.imshow("Face Reader & Dataset Collector", display_frame)

            if collector.saved_count >= args.max_faces:
                print(f"[INFO] Reached target of {args.max_faces} stored faces.")
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("a"):
                auto_mode = not auto_mode
                status_message = f"Switched to {'AUTO' if auto_mode else 'MANUAL'} mode"
            elif key == ord(" "):
                if len(faces) > 0:
                    primary_bbox = faces[0]
                    face_crop = collector.extract_face(frame, primary_bbox)
                    sharpness = collector.compute_sharpness(face_crop)
                    saved_path = collector.save_face(face_crop, primary_bbox, sharpness)
                    last_capture_time = current_time
                    status_message = f"Saved: {saved_path.name}"
                else:
                    status_message = "No face detected to save"

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"[DONE] Total faces stored for '{collector.person_name}': {collector.saved_count}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect faces from a webcam or video and store cropped face images."
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Name or label of the person being captured (used as folder name).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g., '0') or path to a video file (default: '0').",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="face_dataset",
        help="Root directory where face folders and metadata.csv are stored.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["manual", "auto"],
        default="manual",
        help="Capture mode: 'manual' (press SPACE) or 'auto' (timed intervals).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.75,
        help="Minimum seconds between captures in auto mode (default: 0.75).",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=100,
        help="Stop automatically after storing this many faces (default: 100).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Width and height (in pixels) of saved face crops (default: 224).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=80,
        help="Minimum bounding box size in pixels for face detection (default: 80).",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=60.0,
        help="Minimum Laplacian sharpness score required for auto-capture (default: 60.0).",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Convert cropped face images to grayscale before saving.",
    )
    return parser


if __name__ == "__main__":
    arg_parser = build_arg_parser()
    parsed_args = arg_parser.parse_args()
    run_capture(parsed_args)
