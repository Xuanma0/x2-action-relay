#!/usr/bin/env python3
"""OpenCV RGB webcam input for the original Fast SAM 3D Body publisher.

The camera is fixed. Without calibration, use level gravity (+Y camera down)
and let the upstream estimator infer intrinsics. The upstream publisher still
owns model inference, SMPL conversion, interpolation, and ZMQ serialization.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
from threading import Lock
import time

import cv2
import numpy as np

LOOPBACK = "tcp://127.0.0.1:5556"
MOGE_REPO = "microsoft/moge-2-vits-normal"
MOGE_SHA256 = "79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc"
CHECKPOINT_DIR = Path("checkpoints/sam-3d-body-dinov3")
PATH_FLAGS = frozenset({
    "--smpl-model-path", "--nn-model-dir", "--mhr2smpl-mapping-path",
    "--mhr-mesh-path", "--smoother-dir", "--record-dir", "--yolo-model",
})


@dataclass(frozen=True)
class Calibration:
    K: np.ndarray | None
    gravity: np.ndarray
    size: tuple[int | None, int | None]


def load_calibration(path: Path | None = None) -> Calibration:
    data = {} if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("calibration must be a JSON object")

    vals = ("fx", "fy", "cx", "cy")
    K = None
    if data.get("camera_matrix") is not None:
        matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        if matrix.shape == (1, 3, 3):
            matrix = matrix[0]
        K = matrix
    elif any(key in data for key in vals):
        if not all(key in data for key in vals):
            raise ValueError("provide camera_matrix or all four of fx, fy, cx, cy")
        fx, fy, cx, cy = (float(data[key]) for key in vals)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if K is not None:
        if (K.shape != (3, 3) or not np.isfinite(K).all() or
                K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1])):
            raise ValueError("camera_matrix must be finite 3x3 pinhole K with positive fx and fy")
        with np.errstate(over="ignore"):
            K = K.astype(np.float32)
        if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("camera_matrix is outside the representable float32 range")
        K = K[None, ...]

    gravity = np.asarray(data.get("gravity", [0, 1, 0]), dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all():
        raise ValueError("gravity must be a finite nonzero vector of 3 camera-frame values")
    norm = np.linalg.norm(gravity)
    if not math.isfinite(norm) or norm <= 1e-9:
        raise ValueError("gravity must be a finite nonzero vector of 3 camera-frame values")

    def dimension(key):
        value = data.get(key)
        if value is None:
            return None
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0 or int(value) != value:
            raise ValueError(f"calibration {key} must be a positive integer")
        return int(value)

    return Calibration(K, gravity / norm, (dimension("width"), dimension("height")))


def _frame_size(frame) -> tuple[int, int] | None:
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        return None
    return frame.shape[1], frame.shape[0]


class OpenCVCameraSource:
    """Implements the upstream VideoSource interface, returning native OpenCV BGR frames."""

    def __init__(self, index: int, width: int, height: int, fps: float, calibration: Calibration):
        self._lock = Lock()
        self._reading = False
        self._closing = False
        self._calibration = calibration
        cap = cv2.VideoCapture(index)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open OpenCV webcam index {index}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # best effort, backend-dependent
            ok, frame = cap.read()  # negotiate actual decoded size; do not queue a pre-warmup frame
            size = _frame_size(frame) if ok else None
            if size is None:
                raise RuntimeError(f"Webcam index {index} produced no uint8 BGR frame")
            if calibration.K is not None:
                for actual, expected in zip(size, calibration.size):
                    if expected is not None and expected != actual:
                        raise ValueError(
                            f"Calibration is for {calibration.size}, webcam negotiated {size}. "
                            "Match the requested camera size or omit K to use Fast SAM's FoV estimator."
                        )
            reported = cap.get(cv2.CAP_PROP_FPS)
            self._fps = reported if math.isfinite(reported) and reported > 0 else fps
            self._size, self._cap = size, cap
        except BaseException:
            cap.release()
            raise
        mode = "calibrated K" if calibration.K is not None else "upstream FoV (no K)"
        print(f"OpenCV webcam {index}: {size[0]}x{size[1]} at {self._fps:g} fps, {mode}",
              file=sys.stderr)

    @property
    def fps(self):
        return self._fps

    def get_frame_size(self):
        return self._size

    def get_camera_intrinsics(self):
        K = self._calibration.K
        return None if K is None else K.copy()

    def get_gravity_direction(self):
        return self._calibration.gravity.copy()

    def get_frame(self):
        with self._lock:
            if self._closing:
                return None, None
            if self._reading:
                raise RuntimeError("OpenCVCameraSource expects one capture reader")
            cap = self._cap
            self._reading = True
        pending_release = None
        try:
            ok, frame = cap.read()
            timestamp = time.time()
        finally:
            with self._lock:
                self._reading = False
                closing = self._closing
                if closing:
                    pending_release, self._cap = self._cap, None
            if pending_release is not None:
                pending_release.release()
        if closing or not ok:
            return None, None
        if _frame_size(frame) != self._size:
            raise RuntimeError(f"Webcam frame size or format changed from {self._size}")
        return frame, timestamp

    def release(self):
        with self._lock:
            self._closing = True
            if self._reading:
                return  # the capture reader closes after read(), not concurrently with OpenCV
            cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()


def _find_root(explicit: Path | None) -> Path:
    here = Path(__file__).resolve().parent
    candidates = [explicit] if explicit is not None else [here / "Fast-SAM-3D-Body", here, Path.cwd()]
    for candidate in candidates:
        repo = candidate.resolve()
        if (repo / "run_publisher.py").is_file() and (repo / "mocap").is_dir():
            return repo
    raise ValueError("Fast SAM 3D Body checkout not found. Pass --fastsam-root PATH.")


def _forward_paths(args: list[str]) -> tuple[list[str], dict[str, Path]]:
    forwarded, paths = [], {}
    i = 0
    while i < len(args):
        arg = args[i]
        option, equal, value = arg.partition("=")
        if option in PATH_FLAGS:
            if not equal and i + 1 < len(args) and not args[i + 1].startswith("-"):
                i += 1
                value = args[i]
            if value:
                path = Path(value).expanduser().resolve()
                paths[option] = path
                forwarded.extend((option, str(path)))
                i += 1
                continue
        forwarded.append(arg)
        i += 1
    return forwarded, paths


def _missing_checkpoints(repo: Path, paths: dict[str, Path]) -> list[Path]:
    required = [repo / CHECKPOINT_DIR / "model.ckpt",
                repo / CHECKPOINT_DIR / "assets" / "mhr_model.pt"]
    smpl = paths.get("--smpl-model-path")
    if smpl is not None:
        required.append(smpl / "SMPL_NEUTRAL.pkl" if smpl.is_dir() else smpl)
    for flag in ("--mhr2smpl-mapping-path", "--mhr-mesh-path"):
        if flag in paths:
            required.append(paths[flag])
    if "--nn-model-dir" in paths:
        required.extend(paths["--nn-model-dir"] / name for name in ("best_model.pth", "sample_idx.npy"))
    if "--smoother-dir" in paths:
        required.extend(paths["--smoother-dir"] / name for name in ("smoother_best.pth", "smoother_config.json"))
    if "--yolo-model" in paths:
        required.append(paths["--yolo-model"])
    return [p for p in required if not p.is_file() or p.stat().st_size == 0]


def main(argv: list[str] | None = None):
    cli = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog=("Other options go to the original Fast SAM publisher. Use --publisher-help for its "
                "flags. Upstream paths supplied on the command line are relative to your launch directory."),
    )
    cli.add_argument("--fastsam-root", type=Path, help="Path to the official Fast-SAM-3D-Body checkout")
    cli.add_argument("--source", choices=("camera",), default="camera", help=argparse.SUPPRESS)
    cli.add_argument("--camera-index", type=int, default=0, help="OpenCV device index (default 0)")
    cli.add_argument("--camera-width", type=int, default=848, help="Requested UVC width (default 848)")
    cli.add_argument("--camera-height", type=int, default=480, help="Requested UVC height (default 480)")
    cli.add_argument("--camera-fps", type=float, default=30.0, help="Requested capture rate (default 30)")
    cli.add_argument("--calibration", "--intrinsics", type=Path, help="Optional calibration JSON with K and/or gravity")
    cli.add_argument("--moge-weights", type=Path, help="Optional local original MoGe v2 small model.pt, SHA-256 checked")
    cli.add_argument("--addr", default=LOOPBACK, help=f"ZMQ bind address (default {LOOPBACK})")
    cli.add_argument("--publisher-help", action="store_true", help="Show original publisher options")
    args, others = cli.parse_known_args(argv)
    if (args.camera_index < 0 or min(args.camera_width, args.camera_height) <= 0 or
            not math.isfinite(args.camera_fps) or args.camera_fps <= 0):
        cli.error("camera index must be nonnegative and requested width, height and FPS must be positive")

    try:
        repo = _find_root(args.fastsam_root)
        calibration = load_calibration(args.calibration)
        moge_weights = args.moge_weights.resolve() if args.moge_weights else None
        if moge_weights is not None:
            with moge_weights.open("rb") as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != MOGE_SHA256:
                cli.error(f"{moge_weights} is not the published MoGe v2 small weight (SHA-256 mismatch)")
    except (OSError, TypeError, ValueError) as exc:
        cli.error(str(exc))
    forwarded, paths = _forward_paths(others)

    # The upstream FoV module reads env on import. Match the released publisher's defaults.
    for key, value in {"FOV_MODEL": "s", "FOV_LEVEL": "0", "FOV_SIZE": "512", "FOV_FAST": "1"}.items():
        os.environ.setdefault(key, value)

    orig_cwd, orig_path, orig_argv = Path.cwd(), sys.path[:], sys.argv
    own_dir = Path(__file__).resolve().parent
    candidates = [repo, repo.parent / "MoGe", repo.parent / "utils3d-moge"]
    if sys.platform == "win32" and sys.version_info[:2] == (3, 14):
        candidates.append(own_dir / "offline_deps")
    sys.path[:0] = [str(path) for path in candidates if path.is_dir()]
    source = None
    try:
        os.chdir(repo)  # the publisher's SAM checkpoint paths are relative to its checkout
        fov = importlib.import_module("tools.build_fov_estimator")
        upstream = importlib.import_module("run_publisher")
        if Path(upstream.__file__).resolve() != repo / "run_publisher.py":
            cli.error("an unexpected run_publisher module was already loaded")
        if args.publisher_help:
            sys.argv = [str(repo / "run_publisher.py"), "--help"]
            return upstream.main()
        if moge_weights is not None and fov.FOV_MODEL != "s":
            cli.error("--moge-weights is for the publisher's small model. Set FOV_MODEL=s.")
        original_factory = upstream.create_video_source
        original_moge = fov.MOGE_MODELS["s"]

        def create_camera(source_type, **_ignored):
            nonlocal source
            if source_type != "camera":
                raise ValueError("this adapter is for --source camera only")
            missing = _missing_checkpoints(repo, paths)
            if missing:
                cli.error("webcam was not opened. Missing publisher assets:\n  " +
                          "\n  ".join(map(str, missing)))
            source = OpenCVCameraSource(args.camera_index, args.camera_width,
                                        args.camera_height, args.camera_fps, calibration)
            return source

        upstream.create_video_source = create_camera
        fov.MOGE_MODELS["s"] = str(moge_weights) if moge_weights is not None else MOGE_REPO
        sys.argv = [str(repo / "run_publisher.py"), "--source", "camera", "--addr", args.addr, *forwarded]
        try:
            return upstream.main()
        finally:
            fov.MOGE_MODELS["s"] = original_moge
            upstream.create_video_source = original_factory
    finally:
        try:
            if source is not None:
                source.release()  # also covers upstream constructor failures before its own finally
        finally:
            sys.argv = orig_argv
            sys.path[:] = orig_path
            os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
