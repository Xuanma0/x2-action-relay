"""Single-person webcam pose frontend for unmirrored frontal input.

Python 3.12 Windows pins: mediapipe==0.10.32, opencv-contrib-python==4.11.0.86,
numpy==1.26.4. OpenCV's contrib wheel already provides cv2.
Use an integer camera index or a local video path. No camera, model download,
or third-party imports happen until explicitly requested.
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self
from urllib.request import urlopen

if TYPE_CHECKING:
    from numpy import uint8
    from numpy.typing import NDArray

    FrameImage = NDArray[uint8]
else:
    FrameImage = Any

__all__ = ["CameraFrame", "PoseCamera", "ensure_model"]

MODEL_FILENAME = "pose_landmarker_lite_v1.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
_MODEL_BYTES = 5_777_746
_INSTALL = (
    "mediapipe==0.10.32 opencv-contrib-python==4.11.0.86 numpy==1.26.4"
)

Point3 = tuple[float, float, float]
ArmPoints = dict[str, Point3]
_ARMS = {
    "left_shoulder": 11,
    "left_elbow": 13,
    "left_wrist": 15,
    "right_shoulder": 12,
    "right_elbow": 14,
    "right_wrist": 16,
}
_REQUIRED = (*_ARMS.values(), 23, 24)
_EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """A BGR frame and its host monotonic dequeue time in seconds.

    points contains all six anatomical arm points in estimated meters, or None
    if the pose fails validation. The origin is the shoulder midpoint, with
    +X human-forward, +Y anatomical left and +Z up. BGR images are uint8.
    overlay is separate from bgr and is None unless requested.
    """

    captured_s: float
    points: ArmPoints | None
    bgr: FrameImage
    overlay: FrameImage | None = None


def ensure_model(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve an explicit local .task file or fetch the SHA-256-pinned Lite v1.

    A custom path must already exist. The default is cached next to this
    module, verified on each call, and replaced atomically after verification
    if it is absent or corrupt.
    """
    default = Path(__file__).resolve().with_name(MODEL_FILENAME)
    target = default if path is None else Path(path).expanduser().resolve()
    if target != default:
        if not target.is_file():
            raise FileNotFoundError(f"MediaPipe Pose Landmarker model not found: {target}")
        if target.stat().st_size == 0:
            raise ValueError(f"MediaPipe Pose Landmarker model is empty: {target}")
        return target

    if target.is_file():
        if target.stat().st_size == _MODEL_BYTES:
            with target.open("rb") as cached:
                if hashlib.file_digest(cached, "sha256").hexdigest() == MODEL_SHA256:
                    return target
    elif target.exists():
        raise OSError(f"Default MediaPipe model path is not a file: {target}")

    partial: Path | None = None
    try:
        with urlopen(MODEL_URL, timeout=15) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".part", delete=False
            ) as output:
                partial = Path(output.name)
                digest = hashlib.sha256()
                downloaded = 0
                while chunk := response.read(256 * 1024):
                    downloaded += len(chunk)
                    if downloaded > _MODEL_BYTES:
                        raise OSError(f"Unexpected download size for {target.name}")
                    output.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise OSError(f"SHA-256 mismatch for {target.name}")
        os.replace(partial, target)
    except OSError as exc:
        raise OSError(
            f"Could not obtain verified MediaPipe model at {target}. "
            f"Download Lite v1 from {MODEL_URL} or supply a local .task file. {exc}"
        ) from exc
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return target


def _sub(a: Point3, b: Point3) -> Point3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _mid(a: Point3, b: Point3) -> Point3:
    return (a[0] * 0.5 + b[0] * 0.5,
            a[1] * 0.5 + b[1] * 0.5,
            a[2] * 0.5 + b[2] * 0.5)


def _dot(a: Point3, b: Point3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _scale(v: Point3, k: float) -> Point3:
    return v[0] * k, v[1] * k, v[2] * k


def _cross(a: Point3, b: Point3) -> Point3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _point(landmark: Any, confidence: float, *, required_scores: bool) -> Point3 | None:
    try:
        xyz = float(landmark.x), float(landmark.y), float(landmark.z)
        scores = (getattr(landmark, "visibility", None), getattr(landmark, "presence", None))
        for score in scores:
            if score is None:
                if required_scores:
                    return None
            elif not confidence <= float(score) <= 1.0:
                return None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return xyz if all(math.isfinite(v) for v in xyz) else None


def _arm_points(result: Any, confidence: float) -> ArmPoints | None:
    if len(result.pose_landmarks) != 1 or len(result.pose_world_landmarks) != 1:
        return None
    image, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
    if len(image) <= 24 or len(world) <= 24:
        return None

    img: dict[int, Point3] = {}
    xyz: dict[int, Point3] = {}
    for index in _REQUIRED:
        p2 = _point(image[index], confidence, required_scores=True)
        p3 = _point(world[index], confidence, required_scores=False)
        if p2 is None or p3 is None or not (0.0 <= p2[0] <= 1.0 and 0.0 <= p2[1] <= 1.0):
            return None
        img[index], xyz[index] = p2, p3

    # In the raw frontal image, anatomical left appears on image right.
    if img[11][0] - img[12][0] < 0.018 or img[23][0] - img[24][0] < 0.012:
        return None

    origin = _mid(xyz[11], xyz[12])
    left = _sub(xyz[11], xyz[12])
    hip_left = _sub(xyz[23], xyz[24])
    shoulder_width, hip_width = math.hypot(*left), math.hypot(*hip_left)
    if not (0.10 <= shoulder_width <= 0.75 and 0.08 <= hip_width <= 0.70):
        return None
    left = _scale(left, 1.0 / shoulder_width)
    if _dot(left, _scale(hip_left, 1.0 / hip_width)) < 0.50:
        return None

    # Keep shoulders level in torso coordinates. Hips establish anatomical up.
    raw_up = _sub(origin, _mid(xyz[23], xyz[24]))
    up = _sub(raw_up, _scale(left, _dot(raw_up, left)))
    height = math.hypot(*up)
    if not 0.12 <= height <= 0.85:
        return None
    up = _scale(up, 1.0 / height)
    forward = _cross(left, up)
    # MediaPipe camera depth is positive away from the camera.
    if forward[2] > -0.50:
        return None

    for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):
        if not 0.06 <= math.hypot(*_sub(xyz[a], xyz[b])) <= 0.75:
            return None

    points: ArmPoints = {}
    for name, index in _ARMS.items():
        delta = _sub(xyz[index], origin)
        point = _dot(delta, forward), _dot(delta, left), _dot(delta, up)
        if not all(math.isfinite(component) for component in point):
            return None
        points[name] = point
    return points


def _draw_overlay(cv2: Any, bgr: Any, result: Any, valid: bool) -> Any:
    canvas = bgr.copy()
    if not valid:
        cv2.putText(canvas, "POSE INVALID", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (30, 30, 255), 2, cv2.LINE_AA)
        return canvas
    height, width = canvas.shape[:2]
    image = result.pose_landmarks[0]
    pixels = {i: (round(image[i].x * (width - 1)), round(image[i].y * (height - 1)))
              for i in _REQUIRED}
    for a, b in _EDGES:
        cv2.line(canvas, pixels[a], pixels[b], (60, 200, 255), 2, cv2.LINE_AA)
    for i, pixel in pixels.items():
        cv2.circle(canvas, pixel, 4, (70, 230, 70) if i % 2 else (255, 145, 50),
                   -1, cv2.LINE_AA)
    return canvas


class PoseCamera:
    """Synchronous OpenCV capture and MediaPipe Tasks VIDEO inference.

    Use a single worker/thread for the context and calls. Frame reads are
    unpaced for local files, with media timestamps used only for inference.
    Capture timestamps are host dequeue times, not sensor timestamps. They
    use the same clock as time.monotonic() and may repeat within one tick.
    Tracking assumes one operator facing the camera with both hips and arms
    in view. No flips, interpolation, or robot commands are performed.
    """

    def __init__(
        self,
        device: int | str | os.PathLike[str] = 0,
        model_path: str | os.PathLike[str] | None = None,
        min_confidence: float = 0.5,
        *,
        draw_overlay: bool = False,
    ) -> None:
        if isinstance(device, bool):
            raise TypeError("device must be an integer camera index or a local file path")
        if isinstance(device, int) and device < 0:
            raise ValueError("camera index must be nonnegative")
        self._device = device
        self._file_source = not isinstance(device, int)
        self._model_path = model_path
        self._confidence = float(min_confidence)
        if not 0.0 <= self._confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self._overlay = draw_overlay
        self._capture: Any = None
        self._landmarker: Any = None

    def __enter__(self) -> Self:
        if self._capture is not None:
            raise RuntimeError("PoseCamera is already open")
        source = self._device
        if not isinstance(source, int):
            local_path = Path(source).expanduser().resolve()
            if not local_path.is_file():
                raise FileNotFoundError(f"Local video not found: {local_path}")
            source = str(local_path)

        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(f"Camera dependencies unavailable. Install with pip install {_INSTALL}") from exc

        model = ensure_model(self._model_path)
        vision = mp.tasks.vision
        # Pass bytes so native Tasks does not have to open a Windows Unicode path.
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self._confidence,
            min_pose_presence_confidence=self._confidence,
            min_tracking_confidence=self._confidence,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)
        capture = None
        try:
            capture = cv2.VideoCapture(source)
            if not self._file_source and os.name == "nt" and not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not capture.isOpened():
                kind = "local video" if self._file_source else "camera index"
                raise OSError(f"OpenCV could not open {kind} {source!r}")
            if self._file_source:
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                self._fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            else:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except BaseException:
            try:
                if capture is not None:
                    capture.release()
            finally:
                landmarker.close()
            raise

        self._cv2, self._mp = cv2, mp
        self._capture, self._landmarker = capture, landmarker
        self._first_ns: int | None = None
        self._previous_ms = -1
        self._frame_index = 0
        return self

    def next_frame(self) -> CameraFrame:
        """Read and infer one frame, raising EOFError for end of a local video.

        A failed live frame read raises OSError. A decoded frame with missing
        or invalid tracking returns its BGR image with points=None.
        """
        if self._capture is None:
            raise RuntimeError("Use PoseCamera inside a with block")
        ok, bgr = self._capture.read()
        captured_ns = time.monotonic_ns()
        if not ok or bgr is None or not bgr.size:
            if self._file_source:
                raise EOFError(f"No more decoded frames from {self._device!r}")
            raise OSError(f"OpenCV failed to read a frame from camera {self._device!r}")

        if self._file_source:
            media_ms = float(self._capture.get(self._cv2.CAP_PROP_POS_MSEC))
            if math.isfinite(media_ms) and media_ms >= 0 and round(media_ms) > self._previous_ms:
                timestamp_ms = round(media_ms)
            else:
                timestamp_ms = round(self._frame_index * 1000 / self._fps)
        else:
            if self._first_ns is None:
                self._first_ns = captured_ns
            timestamp_ms = (captured_ns - self._first_ns) // 1_000_000
        # Tasks VIDEO requires strictly increasing integer milliseconds.
        timestamp_ms = max(timestamp_ms, self._previous_ms + 1)
        self._previous_ms = timestamp_ms
        self._frame_index += 1

        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        points = _arm_points(result, self._confidence)
        overlay = _draw_overlay(self._cv2, bgr, result, points is not None) if self._overlay else None
        return CameraFrame(captured_ns / 1_000_000_000, points, bgr, overlay)

    def close(self) -> None:
        """Release the capture source and inference graph. Safe to call twice."""
        capture, landmarker = self._capture, self._landmarker
        self._capture = self._landmarker = None
        try:
            if capture is not None:
                capture.release()
        finally:
            if landmarker is not None:
                landmarker.close()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
