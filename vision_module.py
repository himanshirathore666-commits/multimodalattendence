"""
Vision module for multimodal attendance marking and visual engagement scoring.

Uses OpenCV and MediaPipe to:
1. Read frames from a video file, network stream, or webcam.
2. Detect faces and extract 3D facial landmarks (supports both modern MediaPipe
   Tasks `FaceLandmarker` and legacy `mp.solutions.face_mesh`).
3. Match detected faces against student reference photos in `data/students`
   using aligned OpenCV appearance descriptors and MediaPipe facial geometry.
4. Estimate 3D head orientation (yaw, pitch, roll) via PnP and compute a
   per-frame and overall visual engagement score in [0, 100].
5. Save attendance results to `attendance.csv` and return the attendance
   DataFrame, overall visual engagement score, per-frame engagement scores,
   and annotated preview frames.
"""

from __future__ import annotations

import argparse
import logging
import math
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, NamedTuple, Optional, Sequence, Union

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Official MediaPipe FaceLandmarker float16 task bundle (used when mp.solutions is unavailable).
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# MediaPipe 468/478 landmark indices used for 3D head pose estimation (OpenCV camera-aligned frame).
# Order: Nose tip, Chin, Left eye outer corner, Right eye outer corner, Left mouth corner, Right mouth corner.
POSE_LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)

# Canonical 3D head model points in millimeters (X: right, Y: down, Z: into scene away from camera).
CANONICAL_3D_FACE_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),        # Nose tip
        (0.0, 65.0, 15.0),      # Chin
        (-45.0, -35.0, 30.0),   # Left eye outer corner (viewer's left)
        (45.0, -35.0, 30.0),    # Right eye outer corner (viewer's right)
        (-28.0, 28.0, 25.0),    # Left mouth corner (viewer's left)
        (28.0, 28.0, 25.0),     # Right mouth corner (viewer's right)
    ],
    dtype=np.float64,
)

# Landmark groups for eye-center alignment.
LEFT_EYE_INDICES = (33, 133, 159, 145)
RIGHT_EYE_INDICES = (362, 263, 386, 374)

# Attendance table columns preserved even when no students or faces are present.
ATTENDANCE_COLUMNS = [
    "student_id",
    "student_name",
    "status",
    "date",
    "first_seen_time",
    "first_seen_sec",
    "last_seen_sec",
    "frames_detected",
    "avg_match_confidence",
    "avg_engagement_score",
]


@dataclass(frozen=True)
class HeadPose:
    """Estimated 3D head orientation angles in degrees."""

    yaw: float
    pitch: float
    roll: float


@dataclass
class FaceObservation:
    """Per-face detection, recognition, pose, and engagement result for one frame."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    landmarks: Optional[np.ndarray]  # (N, 3) normalized landmarks if available
    head_pose: HeadPose
    engagement_score: float
    student_id: Optional[str] = None
    student_name: str = "Unknown"
    match_confidence: float = 0.0


@dataclass
class VisionConfig:
    """Configuration options for the vision attendance and engagement pipeline."""

    students_dir: Union[str, Path] = "data/students"
    attendance_csv: Union[str, Path] = "attendance.csv"
    model_path: Union[str, Path] = "data/models/face_landmarker.task"
    auto_download_model: bool = True
    max_num_faces: int = 10
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    match_threshold: float = 0.48
    min_presence_frames: int = 1
    frame_stride: int = 1
    max_frames: Optional[int] = None
    duration_seconds: Optional[float] = None
    max_preview_frames: Optional[int] = None
    preview_size: Optional[tuple[int, int]] = None  # (width, height)
    preview_color_space: Literal["BGR", "RGB"] = "BGR"
    show_window: bool = False


class VisionResult(NamedTuple):
    """Output returned by the vision pipeline (supports tuple unpacking or field access)."""

    attendance_df: pd.DataFrame
    overall_engagement_score: float
    per_frame_scores: list[float]
    preview_frames: list[np.ndarray]


def _format_student_name(raw_id: str) -> str:
    """Convert a filename/folder identifier like 'john_doe' into 'John Doe'."""
    cleaned = raw_id.replace("_", " ").replace("-", " ").strip()
    return cleaned.title() if cleaned else raw_id


def _ensure_landmarker_model(model_path: Path, auto_download: bool = True) -> Path:
    """Ensure the MediaPipe FaceLandmarker `.task` model exists locally."""
    if model_path.is_file():
        return model_path
    if not auto_download:
        raise FileNotFoundError(
            f"MediaPipe FaceLandmarker model not found at '{model_path}'. "
            f"Download it from {FACE_LANDMARKER_MODEL_URL} or enable auto_download_model."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe FaceLandmarker model to %s ...", model_path)
    try:
        urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, str(model_path))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download FaceLandmarker model from {FACE_LANDMARKER_MODEL_URL}: {exc}"
        ) from exc
    return model_path


class _FaceMeshBackend:
    """
    Unified MediaPipe facial landmark detector.

    Automatically uses `mp.solutions.face_mesh` when available in the installed
    MediaPipe package, and falls back to `mediapipe.tasks.python.vision.FaceLandmarker`
    on modern MediaPipe versions where `mp.solutions` has been removed.
    """

    def __init__(
        self,
        max_num_faces: int = 10,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
        model_path: Union[str, Path] = "data/models/face_landmarker.task",
        auto_download_model: bool = True,
    ) -> None:
        self._mode: str
        self._mesh = None
        self._landmarker = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._mode = "solutions"
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            self._mode = "tasks"
            resolved_model = _ensure_landmarker_model(Path(model_path), auto_download=auto_download_model)
            # Load via buffer to avoid Windows path encoding issues in MediaPipe's C++ loader.
            base_options = mp_python.BaseOptions(model_asset_buffer=resolved_model.read_bytes())
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=max_num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        """Detect faces and return a list of `(N, 3)` normalized landmark arrays."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        landmarks_list: list[np.ndarray] = []

        if self._mode == "solutions":
            result = self._mesh.process(frame_rgb)
            if result.multi_face_landmarks:
                for face_lm in result.multi_face_landmarks:
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in face_lm.landmark], dtype=np.float32)
                    landmarks_list.append(pts)
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = self._landmarker.detect(mp_image)
            if result.face_landmarks:
                for face_lm in result.face_landmarks:
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in face_lm], dtype=np.float32)
                    landmarks_list.append(pts)

        return landmarks_list

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._mesh is not None:
            self._mesh.close()
            self._mesh = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "_FaceMeshBackend":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def _landmarks_to_bbox(landmarks: np.ndarray, image_shape: tuple[int, int], padding: float = 0.06) -> tuple[int, int, int, int]:
    """Compute a padded pixel bounding box `(x1, y1, x2, y2)` from normalized landmarks."""
    h, w = image_shape
    xs = landmarks[:, 0] * w
    ys = landmarks[:, 1] * h

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))

    pad_x = (x_max - x_min) * padding
    pad_y = (y_max - y_min) * padding

    x1 = max(0, int(round(x_min - pad_x)))
    y1 = max(0, int(round(y_min - pad_y)))
    x2 = min(w - 1, int(round(x_max + pad_x)))
    y2 = min(h - 1, int(round(y_max + pad_y)))
    return x1, y1, x2, y2


def estimate_head_pose(landmarks: np.ndarray, image_shape: tuple[int, int]) -> HeadPose:
    """
    Estimate 3D head orientation `(yaw, pitch, roll)` in degrees using OpenCV PnP.

    A frontal face looking straight at the camera yields angles near `(0, 0, 0)`.
    """
    h, w = image_shape
    if landmarks.shape[0] <= max(POSE_LANDMARK_INDICES) or w <= 0 or h <= 0:
        return HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

    image_points = np.array(
        [[landmarks[idx, 0] * w, landmarks[idx, 1] * h] for idx in POSE_LANDMARK_INDICES],
        dtype=np.float64,
    )

    focal_length = float(max(w, h))
    camera_matrix = np.array(
        [
            [focal_length, 0.0, w / 2.0],
            [0.0, focal_length, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vec, translation_vec = cv2.solvePnP(
        CANONICAL_3D_FACE_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

    # Guard against mirror solution behind the camera.
    if float(translation_vec[2, 0]) < 0:
        rotation_vec = -rotation_vec

    rot_mat, _ = cv2.Rodrigues(rotation_vec)
    sy = math.sqrt(float(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2))
    singular = sy < 1e-6

    if not singular:
        pitch_rad = math.atan2(float(rot_mat[2, 1]), float(rot_mat[2, 2]))
        yaw_rad = math.atan2(float(-rot_mat[2, 0]), sy)
        roll_rad = math.atan2(float(rot_mat[1, 0]), float(rot_mat[0, 0]))
    else:
        pitch_rad = math.atan2(float(-rot_mat[1, 2]), float(rot_mat[1, 1]))
        yaw_rad = math.atan2(float(-rot_mat[2, 0]), sy)
        roll_rad = 0.0

    # Clamp angles to [-90, 90] to avoid noisy boundary flips.
    yaw_deg = float(np.clip(math.degrees(yaw_rad), -90.0, 90.0))
    pitch_deg = float(np.clip(math.degrees(pitch_rad), -90.0, 90.0))
    roll_deg = float(np.clip(math.degrees(roll_rad), -90.0, 90.0))
    return HeadPose(yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg)


def calculate_engagement_score(
    yaw: float,
    pitch: float,
    roll: float,
    max_yaw: float = 40.0,
    max_pitch: float = 30.0,
    max_roll: float = 45.0,
) -> float:
    """
    Calculate a visual engagement score in [0.0, 100.0] from head orientation angles.

    Looking straight toward the camera/screen yields scores near 100, while turning
    away (yaw), looking down/up (pitch), or heavy tilting (roll) smoothly lowers
    the score toward 0.
    """
    # Small deadzone (3 degrees) avoids penalizing natural micro-movements.
    adj_yaw = max(0.0, abs(yaw) - 3.0)
    adj_pitch = max(0.0, abs(pitch) - 3.0)
    adj_roll = max(0.0, abs(roll) - 5.0)

    yaw_norm = min(1.5, adj_yaw / max_yaw) ** 1.5
    pitch_norm = min(1.5, adj_pitch / max_pitch) ** 1.5
    roll_norm = min(1.5, adj_roll / max_roll) ** 1.5

    penalty = 0.50 * yaw_norm + 0.35 * pitch_norm + 0.15 * roll_norm
    score = 100.0 * max(0.0, 1.0 - penalty)
    return round(float(np.clip(score, 0.0, 100.0)), 2)


@dataclass(frozen=True)
class _FaceDescriptor:
    """Normalized appearance + geometric representation of a detected face."""

    hog_vec: np.ndarray
    patch_vec: np.ndarray
    geom_ratios: Optional[np.ndarray]


class _FaceFeatureExtractor:
    """Extracts aligned OpenCV appearance features and MediaPipe geometric ratios."""

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._hog = cv2.HOGDescriptor(
            _winSize=(64, 64),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9,
        )
        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        self._haar = cv2.CascadeClassifier(cascade_path)

    @staticmethod
    def _zero_mean_unit(vec: np.ndarray) -> np.ndarray:
        """Mean-center and L2-normalize a vector so cosine similarity equals correlation."""
        centered = vec.astype(np.float32) - float(np.mean(vec))
        norm = float(np.linalg.norm(centered))
        if norm < 1e-8:
            return np.zeros_like(centered, dtype=np.float32)
        return centered / norm

    def _align_face_from_landmarks(self, frame_bgr: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
        """Warp the face into a canonical 128x128 patch aligned by the eye centers."""
        h, w = frame_bgr.shape[:2]
        left_eye = np.mean(landmarks[list(LEFT_EYE_INDICES), :2], axis=0) * np.array([w, h])
        right_eye = np.mean(landmarks[list(RIGHT_EYE_INDICES), :2], axis=0) * np.array([w, h])

        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        eye_dist = math.hypot(dx, dy)
        if eye_dist < 8.0:
            return None

        angle = math.degrees(math.atan2(dy, dx))
        desired_dist = 0.36 * 128.0
        scale = desired_dist / eye_dist
        eyes_center = (
            float((left_eye[0] + right_eye[0]) * 0.5),
            float((left_eye[1] + right_eye[1]) * 0.5),
        )

        rot_mat = cv2.getRotationMatrix2D(eyes_center, angle, scale)
        rot_mat[0, 2] += (128.0 * 0.5) - eyes_center[0]
        rot_mat[1, 2] += (128.0 * 0.36) - eyes_center[1]

        aligned = cv2.warpAffine(
            frame_bgr,
            rot_mat,
            (128, 128),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return aligned

    @staticmethod
    def _extract_geometric_ratios(landmarks: np.ndarray) -> Optional[np.ndarray]:
        """Compute scale-invariant anatomical ratios from 3D/2D MediaPipe landmarks."""
        if landmarks.shape[0] < 400:
            return None

        pts = landmarks[:, :2]
        left_eye_c = np.mean(pts[list(LEFT_EYE_INDICES)], axis=0)
        right_eye_c = np.mean(pts[list(RIGHT_EYE_INDICES)], axis=0)
        inter_ocular = float(np.linalg.norm(right_eye_c - left_eye_c))
        if inter_ocular < 1e-5:
            return None

        def dist(a: int, b: int) -> float:
            return float(np.linalg.norm(pts[a] - pts[b])) / inter_ocular

        eye_mid = 0.5 * (left_eye_c + right_eye_c)
        face_height = float(np.linalg.norm(pts[10] - pts[152])) / inter_ocular  # Forehead to chin
        nose_to_eyes = float(np.linalg.norm(pts[1] - eye_mid)) / inter_ocular

        ratios = np.array(
            [
                dist(33, 133),     # Left eye width
                dist(362, 263),    # Right eye width
                dist(159, 145),    # Left eye height
                dist(386, 374),    # Right eye height
                dist(61, 291),     # Mouth width
                dist(13, 14),      # Lip opening / thickness proxy
                dist(98, 327),     # Nose width
                dist(1, 152),      # Nose tip to chin
                dist(234, 454),    # Cheekbone / face width
                dist(172, 397),    # Jaw width
                dist(70, 300),     # Outer brow span
                face_height,       # Forehead-to-chin ratio
                nose_to_eyes,      # Eye-bridge to nose tip ratio
            ],
            dtype=np.float32,
        )
        return ratios

    def extract_from_landmarks(self, frame_bgr: np.ndarray, landmarks: np.ndarray) -> Optional[_FaceDescriptor]:
        """Extract descriptor using MediaPipe landmarks for alignment and geometry."""
        aligned = self._align_face_from_landmarks(frame_bgr, landmarks)
        if aligned is None:
            x1, y1, x2, y2 = _landmarks_to_bbox(landmarks, frame_bgr.shape[:2])
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                return None
            aligned = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_LINEAR)

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        norm_gray = self._clahe.apply(gray)

        crop_64 = cv2.resize(norm_gray, (64, 64), interpolation=cv2.INTER_AREA)
        hog_raw = self._hog.compute(crop_64).reshape(-1)
        patch_16 = cv2.resize(norm_gray, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)

        return _FaceDescriptor(
            hog_vec=self._zero_mean_unit(hog_raw),
            patch_vec=self._zero_mean_unit(patch_16),
            geom_ratios=self._extract_geometric_ratios(landmarks),
        )

    def extract_fallback_haar(self, image_bgr: np.ndarray) -> Optional[_FaceDescriptor]:
        """Fallback OpenCV Haar-cascade descriptor if MediaPipe misses a static photo."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(faces) == 0:
            # As a last resort for tightly cropped ID photos, use the center square.
            h, w = gray.shape
            side = min(h, w)
            y0, x0 = (h - side) // 2, (w - side) // 2
            face_roi = gray[y0 : y0 + side, x0 : x0 + side]
        else:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            face_roi = gray[y : y + fh, x : x + fw]

        if face_roi.size == 0:
            return None
        norm_gray = self._clahe.apply(cv2.resize(face_roi, (128, 128), interpolation=cv2.INTER_LINEAR))
        crop_64 = cv2.resize(norm_gray, (64, 64), interpolation=cv2.INTER_AREA)
        hog_raw = self._hog.compute(crop_64).reshape(-1)
        patch_16 = cv2.resize(norm_gray, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
        return _FaceDescriptor(
            hog_vec=self._zero_mean_unit(hog_raw),
            patch_vec=self._zero_mean_unit(patch_16),
            geom_ratios=None,
        )

    @staticmethod
    def similarity(probe: _FaceDescriptor, reference: _FaceDescriptor) -> float:
        """Compute a blended similarity score in [0.0, 1.0] between two face descriptors."""
        hog_sim = max(0.0, float(np.dot(probe.hog_vec, reference.hog_vec)))
        patch_sim = max(0.0, float(np.dot(probe.patch_vec, reference.patch_vec)))

        if probe.geom_ratios is not None and reference.geom_ratios is not None:
            mse = float(np.mean((probe.geom_ratios - reference.geom_ratios) ** 2))
            geom_sim = math.exp(-mse / 0.025)
            score = 0.55 * hog_sim + 0.25 * patch_sim + 0.20 * geom_sim
        else:
            score = 0.68 * hog_sim + 0.32 * patch_sim

        return float(np.clip(score, 0.0, 1.0))


class StudentGallery:
    """
    Loads student reference photos from `data/students` and matches detected faces.

    Supports both:
    - Flat image files: `data/students/alice_smith.jpg`
    - Per-student folders: `data/students/alice_smith/photo1.jpg`, `photo2.png`
    """

    def __init__(
        self,
        students_dir: Union[str, Path] = "data/students",
        model_path: Union[str, Path] = "data/models/face_landmarker.task",
        auto_download_model: bool = True,
    ) -> None:
        self.students_dir = Path(students_dir)
        self._extractor = _FaceFeatureExtractor()
        self._gallery: dict[str, list[_FaceDescriptor]] = {}
        self._names: dict[str, str] = {}
        self._load_gallery(model_path=model_path, auto_download_model=auto_download_model)

    @property
    def student_ids(self) -> list[str]:
        """Return sorted list of enrolled student IDs."""
        return sorted(self._names.keys())

    def get_name(self, student_id: str) -> str:
        """Return display name for a given student ID."""
        return self._names.get(student_id, student_id)

    def _collect_student_images(self) -> dict[str, list[Path]]:
        """Discover all student reference photo paths grouped by student_id."""
        grouped: dict[str, list[Path]] = {}
        if not self.students_dir.exists():
            logger.warning("Students directory '%s' does not exist.", self.students_dir)
            return grouped

        for entry in sorted(self.students_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                student_id = entry.stem
                grouped.setdefault(student_id, []).append(entry)
            elif entry.is_dir():
                imgs = [
                    p
                    for p in sorted(entry.rglob("*"))
                    if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                ]
                if imgs:
                    grouped.setdefault(entry.name, []).extend(imgs)
        return grouped

    def _load_gallery(self, model_path: Union[str, Path], auto_download_model: bool) -> None:
        """Encode reference faces for every student in `data/students`."""
        grouped_paths = self._collect_student_images()
        if not grouped_paths:
            logger.warning("No student photos found in '%s'.", self.students_dir)
            return

        with _FaceMeshBackend(
            max_num_faces=1,
            min_detection_confidence=0.4,
            static_image_mode=True,
            model_path=model_path,
            auto_download_model=auto_download_model,
        ) as detector:
            for student_id, img_paths in grouped_paths.items():
                descriptors: list[_FaceDescriptor] = []
                for img_path in img_paths:
                    image = cv2.imread(str(img_path))
                    if image is None:
                        logger.warning("Could not read student image: %s", img_path)
                        continue
                    faces = detector.detect(image)
                    desc: Optional[_FaceDescriptor] = None
                    if faces:
                        desc = self._extractor.extract_from_landmarks(image, faces[0])
                    if desc is None:
                        desc = self._extractor.extract_fallback_haar(image)
                    if desc is not None:
                        descriptors.append(desc)
                    else:
                        logger.warning("No face features extracted from %s", img_path)

                if descriptors:
                    self._gallery[student_id] = descriptors
                    self._names[student_id] = _format_student_name(student_id)
                else:
                    logger.warning("Skipping student '%s': no valid face encodings.", student_id)

        logger.info("Loaded %d enrolled student(s) from '%s'.", len(self._gallery), self.students_dir)

    def match(
        self,
        frame_bgr: np.ndarray,
        landmarks: np.ndarray,
        threshold: float = 0.48,
    ) -> tuple[Optional[str], str, float]:
        """
        Match a detected face against the enrolled student gallery.

        Returns `(student_id, student_name, confidence)`. If no student meets
        `threshold`, returns `(None, "Unknown", best_confidence)`.
        """
        if not self._gallery:
            return None, "Unknown", 0.0

        probe = self._extractor.extract_from_landmarks(frame_bgr, landmarks)
        if probe is None:
            return None, "Unknown", 0.0

        best_id: Optional[str] = None
        best_score = 0.0

        for student_id, refs in self._gallery.items():
            student_score = max(self._extractor.similarity(probe, ref) for ref in refs)
            if student_score > best_score:
                best_score = student_score
                best_id = student_id

        if best_id is not None and best_score >= threshold:
            return best_id, self._names[best_id], round(best_score, 4)
        return None, "Unknown", round(best_score, 4)


class VisualAttendanceAnalyzer:
    """
    End-to-end visual attendance and engagement analyzer built on OpenCV + MediaPipe.
    """

    def __init__(self, config: Optional[VisionConfig] = None) -> None:
        self.config = config or VisionConfig()
        self.gallery = StudentGallery(
            students_dir=self.config.students_dir,
            model_path=self.config.model_path,
            auto_download_model=self.config.auto_download_model,
        )

    @staticmethod
    def _open_capture(source: Union[int, str, Path]) -> tuple[cv2.VideoCapture, bool]:
        """Open a video file, stream URL, or webcam index; return `(cap, is_live_stream)`."""
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            cam_index = int(source)
            cap = cv2.VideoCapture(cam_index)
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open webcam device at index {cam_index}.")
            return cap, True

        source_str = str(source)
        is_network_stream = source_str.startswith(("rtsp://", "http://", "https://"))
        if not is_network_stream and not Path(source_str).is_file():
            raise FileNotFoundError(f"Video file not found: '{source_str}'")

        cap = cv2.VideoCapture(source_str)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: '{source_str}'")
        return cap, is_network_stream

    @staticmethod
    def _annotate_frame(
        frame_bgr: np.ndarray,
        observations: Sequence[FaceObservation],
        frame_engagement: float,
        present_count: int,
        total_students: int,
    ) -> np.ndarray:
        """Render bounding boxes, student identity, head-pose angles, and HUD onto a copy of the frame."""
        canvas = frame_bgr.copy()

        for obs in observations:
            x1, y1, x2, y2 = obs.bbox
            if obs.student_id is None:
                color = (60, 60, 220)  # Red for Unknown
            elif obs.engagement_score >= 65.0:
                color = (60, 190, 75)  # Green for Present & Engaged
            else:
                color = (0, 175, 255)  # Amber for Present & Distracted

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            label = f"{obs.student_name} | Eng: {obs.engagement_score:.0f}"
            pose_text = f"Y:{obs.head_pose.yaw:+.0f} P:{obs.head_pose.pitch:+.0f}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, label_y - th - 8), (x1 + tw + 8, label_y), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                pose_text,
                (x1, min(canvas.shape[0] - 8, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        hud_text = (
            f"Engagement: {frame_engagement:.1f}/100 | "
            f"Faces: {len(observations)} | "
            f"Present: {present_count}/{total_students}"
        )
        (hud_w, hud_h), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (8, 8), (24 + hud_w, 22 + hud_h), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            hud_text,
            (16, 16 + hud_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        detector: Optional[_FaceMeshBackend] = None,
        present_count: int = 0,
    ) -> tuple[float, list[FaceObservation], np.ndarray]:
        """
        Process a single BGR frame for face recognition, head pose, and engagement.

        Returns `(frame_engagement_score, observations, annotated_frame_bgr)`.
        """
        if detector is None:
            with _FaceMeshBackend(
                max_num_faces=self.config.max_num_faces,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
                static_image_mode=True,
                model_path=self.config.model_path,
                auto_download_model=self.config.auto_download_model,
            ) as owned_detector:
                return self.process_frame(frame_bgr, detector=owned_detector, present_count=present_count)

        h, w = frame_bgr.shape[:2]
        detected_landmarks = detector.detect(frame_bgr)
        observations: list[FaceObservation] = []

        for lm in detected_landmarks:
            bbox = _landmarks_to_bbox(lm, (h, w))
            pose = estimate_head_pose(lm, (h, w))
            eng_score = calculate_engagement_score(pose.yaw, pose.pitch, pose.roll)
            student_id, student_name, conf = self.gallery.match(
                frame_bgr,
                lm,
                threshold=self.config.match_threshold,
            )
            observations.append(
                FaceObservation(
                    bbox=bbox,
                    landmarks=lm,
                    head_pose=pose,
                    engagement_score=eng_score,
                    student_id=student_id,
                    student_name=student_name,
                    match_confidence=conf,
                )
            )

        frame_engagement = (
            round(float(np.mean([obs.engagement_score for obs in observations])), 2)
            if observations
            else 0.0
        )

        # Include newly matched students in the HUD count.
        frame_matched_ids = {obs.student_id for obs in observations if obs.student_id is not None}
        effective_present = max(present_count, len(frame_matched_ids))
        annotated = self._annotate_frame(
            frame_bgr,
            observations,
            frame_engagement,
            effective_present,
            len(self.gallery.student_ids),
        )
        return frame_engagement, observations, annotated

    def _build_attendance_dataframe(self, stats: dict[str, dict]) -> pd.DataFrame:
        """Build a structured attendance DataFrame for all enrolled students."""
        session_date = datetime.now().strftime("%Y-%m-%d")
        rows: list[dict] = []

        for student_id in self.gallery.student_ids:
            record = stats.get(student_id)
            if record and record["frames_detected"] >= self.config.min_presence_frames:
                rows.append(
                    {
                        "student_id": student_id,
                        "student_name": self.gallery.get_name(student_id),
                        "status": "Present",
                        "date": session_date,
                        "first_seen_time": record["first_seen_time"],
                        "first_seen_sec": round(record["first_seen_sec"], 2),
                        "last_seen_sec": round(record["last_seen_sec"], 2),
                        "frames_detected": record["frames_detected"],
                        "avg_match_confidence": round(float(np.mean(record["confidences"])), 4),
                        "avg_engagement_score": round(float(np.mean(record["engagements"])), 2),
                    }
                )
            else:
                rows.append(
                    {
                        "student_id": student_id,
                        "student_name": self.gallery.get_name(student_id),
                        "status": "Absent",
                        "date": session_date,
                        "first_seen_time": "",
                        "first_seen_sec": None,
                        "last_seen_sec": None,
                        "frames_detected": record["frames_detected"] if record else 0,
                        "avg_match_confidence": (
                            round(float(np.mean(record["confidences"])), 4) if record else 0.0
                        ),
                        "avg_engagement_score": (
                            round(float(np.mean(record["engagements"])), 2) if record else 0.0
                        ),
                    }
                )

        return pd.DataFrame(rows, columns=ATTENDANCE_COLUMNS)

    def process_video(self, source: Union[int, str, Path] = 0) -> VisionResult:
        """
        Process a video file or webcam stream, save attendance to CSV, and return results.

        Args:
            source: Webcam index (e.g. `0`) or path/URL to a video file/stream.

        Returns:
            VisionResult(attendance_df, overall_engagement_score, per_frame_scores, preview_frames)
        """
        cap, is_live = self._open_capture(source)
        stride = max(1, int(self.config.frame_stride))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or math.isnan(fps):
            fps = 30.0

        per_frame_scores: list[float] = []
        preview_frames: list[np.ndarray] = []
        student_stats: dict[str, dict] = {}
        present_ids: set[str] = set()

        start_wall = datetime.now()
        raw_frame_idx = 0
        processed_count = 0

        try:
            with _FaceMeshBackend(
                max_num_faces=self.config.max_num_faces,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
                static_image_mode=(stride > 1),
                model_path=self.config.model_path,
                auto_download_model=self.config.auto_download_model,
            ) as detector:
                while True:
                    if self.config.max_frames is not None and processed_count >= self.config.max_frames:
                        break
                    if self.config.duration_seconds is not None:
                        elapsed_wall = (datetime.now() - start_wall).total_seconds()
                        if elapsed_wall >= self.config.duration_seconds:
                            break

                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                    if raw_frame_idx % stride != 0:
                        raw_frame_idx += 1
                        continue

                    timestamp_sec = (
                        (datetime.now() - start_wall).total_seconds()
                        if is_live
                        else raw_frame_idx / fps
                    )

                    frame_score, observations, annotated = self.process_frame(
                        frame,
                        detector,
                        present_count=len(present_ids),
                    )
                    per_frame_scores.append(frame_score)

                    for obs in observations:
                        if obs.student_id is None:
                            continue
                        rec = student_stats.setdefault(
                            obs.student_id,
                            {
                                "first_seen_time": datetime.now().strftime("%H:%M:%S"),
                                "first_seen_sec": timestamp_sec,
                                "last_seen_sec": timestamp_sec,
                                "frames_detected": 0,
                                "confidences": [],
                                "engagements": [],
                            },
                        )
                        rec["last_seen_sec"] = timestamp_sec
                        rec["frames_detected"] += 1
                        rec["confidences"].append(obs.match_confidence)
                        rec["engagements"].append(obs.engagement_score)
                        if rec["frames_detected"] >= self.config.min_presence_frames:
                            present_ids.add(obs.student_id)

                    if self.config.show_window:
                        cv2.imshow("Vision Attendance & Engagement", annotated)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):  # 'q' or ESC
                            break

                    if (
                        self.config.max_preview_frames is None
                        or len(preview_frames) < self.config.max_preview_frames
                    ):
                        preview = annotated
                        if self.config.preview_size is not None:
                            preview = cv2.resize(
                                preview,
                                self.config.preview_size,
                                interpolation=cv2.INTER_AREA,
                            )
                        if self.config.preview_color_space == "RGB":
                            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                        preview_frames.append(preview)

                    raw_frame_idx += 1
                    processed_count += 1
        finally:
            cap.release()
            if self.config.show_window:
                cv2.destroyAllWindows()

        overall_score = (
            round(float(np.mean(per_frame_scores)), 2) if per_frame_scores else 0.0
        )
        attendance_df = self._build_attendance_dataframe(student_stats)

        output_csv = Path(self.config.attendance_csv)
        if output_csv.parent and not output_csv.parent.exists():
            output_csv.parent.mkdir(parents=True, exist_ok=True)
        attendance_df.to_csv(output_csv, index=False)
        logger.info("Saved attendance sheet to '%s'.", output_csv)

        return VisionResult(
            attendance_df=attendance_df,
            overall_engagement_score=overall_score,
            per_frame_scores=per_frame_scores,
            preview_frames=preview_frames,
        )


def run_vision_pipeline(
    source: Union[int, str, Path] = 0,
    students_dir: Union[str, Path] = "data/students",
    attendance_csv: Union[str, Path] = "attendance.csv",
    **config_overrides,
) -> VisionResult:
    """
    Convenience entry point to run attendance marking and engagement scoring.

    Returns:
        VisionResult(attendance_df, overall_engagement_score, per_frame_scores, preview_frames)
    """
    config = VisionConfig(
        students_dir=students_dir,
        attendance_csv=attendance_csv,
        **config_overrides,
    )
    analyzer = VisualAttendanceAnalyzer(config=config)
    return analyzer.process_video(source=source)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OpenCV + MediaPipe attendance marking and engagement scoring."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or path to a video file.",
    )
    parser.add_argument(
        "--students-dir",
        default="data/students",
        help="Directory containing student reference photos.",
    )
    parser.add_argument(
        "--output-csv",
        default="attendance.csv",
        help="Path to save the attendance CSV file.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of processed frames.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional capture duration in seconds (useful for webcam).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every Nth frame.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live annotated OpenCV preview window (press 'q' or ESC to quit).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_cli_args()
    source_val: Union[int, str] = int(args.source) if args.source.isdigit() else args.source

    df, overall_eng, frame_scores, previews = run_vision_pipeline(
        source=source_val,
        students_dir=args.students_dir,
        attendance_csv=args.output_csv,
        max_frames=args.max_frames,
        duration_seconds=args.duration,
        frame_stride=args.stride,
        show_window=args.show,
    )
    print("\n--- Attendance Summary ---")
    print(df.to_string(index=False) if not df.empty else "No enrolled students found.")
    print(f"\nOverall Visual Engagement Score: {overall_eng:.2f} / 100")
    print(f"Processed Frames: {len(frame_scores)} | Preview Frames Returned: {len(previews)}")
