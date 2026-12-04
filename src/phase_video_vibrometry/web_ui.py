"""Local Web UI server for Phase-Based Video Vibrometry & Motion Magnification.

Provides a lightweight, zero-extra-dependency HTTP server built exclusively on
Python's standard library (`http.server.ThreadingHTTPServer`) paired with the
existing classical DSP core (`numpy`, `scipy`, `cv2`) — 0% AI/ML/DL.

Features:
- Video Upload & Sample Loader (`POST /api/video/upload`, `POST /api/video/sample`,
  `POST /api/video/analyze`, `GET /api/video/frame/<sid>/<kind>/<idx>`) with
  server-side OpenCV decoding (supports `.mp4`, `.avi`, `.mov`, `.mkv`), V5 CSP
  sub-Hz vibrometry, optional luminance-channel phase magnification, and
  frame-exact sliding-window STFT synchronization.
- Live Camera Mode (`POST /api/camera/push-roi`, `POST /api/camera/reset`) using
  a thread-safe timestamped ring buffer for real-time browser `getUserMedia`
  streams, plus an OpenCV / synthetic fallback (`POST /api/camera/opencv-start`,
  `GET /api/camera/opencv-poll`, `POST /api/camera/opencv-stop`).
"""

from __future__ import annotations

import base64
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import uuid
import webbrowser

import cv2
import numpy as np

from phase_video_vibrometry import __version__
from phase_video_vibrometry.dataset import (
    REAL_VIDEO_SPECS,
    REAL_VIDEO_SPECS_BY_NAME,
    roi_from_fraction,
)
from phase_video_vibrometry.magnify import run_csp_pipeline
from phase_video_vibrometry.vibrometry import (
    compute_sliding_vibrometry,
    run_csp_vibrometry,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_MAX_FRAMES = 600
DEFAULT_MAX_SPATIAL_DIM = 320
MAX_SESSIONS = 4
DEFAULT_ROI_FRAC: tuple[float, float, float, float] = (0.20, 0.25, 0.60, 0.50)


def _clamp_roi_frac(raw: Any) -> tuple[float, float, float, float]:
    """Validate and clamp a fractional ROI [x, y, w, h] into [0, 1]."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return DEFAULT_ROI_FRAC
    try:
        fx, fy, fw, fh = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    except (TypeError, ValueError):
        return DEFAULT_ROI_FRAC
    fx = float(np.clip(fx, 0.0, 0.95))
    fy = float(np.clip(fy, 0.0, 0.95))
    fw = float(np.clip(fw, 0.05, 1.0 - fx))
    fh = float(np.clip(fh, 0.05, 1.0 - fy))
    return (fx, fy, fw, fh)


def _default_band_for_fs(fs_hz: float) -> tuple[float, float]:
    """Choose a sensible default [freq_min, freq_max] passband for a given sampling rate."""
    nyq = 0.5 * max(float(fs_hz), 2.0)
    if fs_hz >= 200.0:
        return (min(50.0, 0.2 * nyq), min(130.0, 0.45 * fs_hz))
    f_min = max(0.2, min(0.5, 0.05 * nyq))
    f_max = max(f_min + 0.5, min(10.0, 0.42 * fs_hz))
    return (round(f_min, 2), round(f_max, 2))


def _clamp_band(fs_hz: float, freq_min: float, freq_max: float) -> tuple[float, float]:
    """Clamp [freq_min, freq_max] strictly inside (0, 0.49 * fs_hz)."""
    nyq = 0.5 * float(fs_hz)
    f_lo = max(0.05, float(freq_min))
    f_hi = min(0.49 * float(fs_hz), float(freq_max))
    if f_lo >= f_hi:
        f_lo = max(0.05, min(0.05 * nyq, 0.45 * nyq))
        f_hi = max(f_lo + max(0.1, 0.05 * nyq), min(0.45 * float(fs_hz), f_lo + 10.0))
        f_hi = min(f_hi, 0.49 * float(fs_hz))
    return (float(f_lo), float(f_hi))


def _parse_multipart_form_data(
    content_type: str,
    body: bytes,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Minimal stdlib multipart/form-data parser (compatible with Python 3.11-3.13+)."""
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, flags=re.IGNORECASE)
    if not match:
        raise ValueError("Missing multipart boundary in Content-Type header.")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    delimiter = b"--" + boundary

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    parts = body.split(delimiter)
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]

        header_end = part.find(b"\r\n\r\n")
        if header_end < 0:
            continue
        raw_headers = part[:header_end].decode("utf-8", errors="replace")
        payload = part[header_end + 4 :]

        disp_line = ""
        for line in raw_headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp_line = line
                break
        name_m = re.search(r'name="([^"]+)"', disp_line)
        if not name_m:
            continue
        field_name = name_m.group(1)
        file_m = re.search(r'filename="([^"]*)"', disp_line)
        if file_m is not None:
            filename = Path(file_m.group(1) or "upload.mp4").name
            files[field_name] = (filename, payload)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")

    return fields, files


def _decode_video_file(
    video_path: Path,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_spatial_dim: int = DEFAULT_MAX_SPATIAL_DIM,
) -> tuple[np.ndarray, float, int, int]:
    """Decode a video file with OpenCV into (T, H, W, 3) uint8 BGR frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file '{video_path.name}' with OpenCV.")
    try:
        container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(container_fps) or container_fps <= 0.0:
            container_fps = 30.0
        frames: list[np.ndarray] = []
        orig_h = orig_w = 0
        resize_dims: tuple[int, int] | None = None

        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if not frames:
                orig_h, orig_w = frame.shape[:2]
                if max_spatial_dim > 0 and max(orig_h, orig_w) > max_spatial_dim:
                    scale = float(max_spatial_dim) / float(max(orig_h, orig_w))
                    new_w = max(32, int(round(orig_w * scale)) // 2 * 2)
                    new_h = max(32, int(round(orig_h * scale)) // 2 * 2)
                    resize_dims = (new_w, new_h)
            if resize_dims is not None:
                frame = cv2.resize(frame, resize_dims, interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        cap.release()

    if len(frames) < 8:
        raise ValueError(
            f"Video '{video_path.name}' has only {len(frames)} decodable frames (minimum 8 required)."
        )

    arr = np.stack(frames, axis=0).astype(np.uint8)
    return arr, float(container_fps), orig_h, orig_w


def _encode_frames_jpeg(frames: np.ndarray, quality: int = 82) -> list[bytes]:
    """Encode a (T, H, W[, 3]) array into a list of JPEG byte buffers."""
    arr = np.clip(frames, 0.0, 255.0).astype(np.uint8)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    encoded: list[bytes] = []
    for i in range(arr.shape[0]):
        ok, buf = cv2.imencode(".jpg", arr[i], params)
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode frame {i}.")
        encoded.append(buf.tobytes())
    return encoded


@dataclass
class VideoSession:
    """In-memory decoded video frames, JPEG caches, and latest analysis result."""

    session_id: str
    filename: str
    frames_bgr: np.ndarray
    container_fps: float
    orig_height: int
    orig_width: int
    original_jpegs: list[bytes]
    magnified_jpegs: list[bytes] | None = None
    last_analysis: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)


class CameraRingBuffer:
    """Thread-safe timestamped ring buffer for real-time ROI phase vibrometry."""

    def __init__(
        self,
        max_samples: int = 160,
        min_frames: int = 32,
        max_roi_dim: int = 64,
    ) -> None:
        self._lock = threading.Lock()
        self._max_samples = max_samples
        self._min_frames = min_frames
        self._max_roi_dim = max_roi_dim
        self._frames: deque[np.ndarray] = deque(maxlen=max_samples)
        self._timestamps: deque[float] = deque(maxlen=max_samples)
        self._expected_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        with self._lock:
            self._frames.clear()
            self._timestamps.clear()
            self._expected_shape = None

    def _prepare_gray(self, gray: np.ndarray) -> np.ndarray:
        arr = np.asarray(gray)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D grayscale ROI, got shape {arr.shape}.")
        h, w = arr.shape
        if max(h, w) > self._max_roi_dim:
            scale = float(self._max_roi_dim) / float(max(h, w))
            new_w = max(24, int(round(w * scale)) // 2 * 2)
            new_h = max(24, int(round(h * scale)) // 2 * 2)
            arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        elif min(h, w) < 16:
            new_w = max(16, w)
            new_h = max(16, h)
            arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return arr.astype(np.float64)

    def push(self, gray_roi: np.ndarray, timestamp_s: float | None = None) -> int:
        prepared = self._prepare_gray(gray_roi)
        ts = float(timestamp_s) if timestamp_s is not None else time.perf_counter()
        with self._lock:
            if self._expected_shape != prepared.shape:
                self._frames.clear()
                self._timestamps.clear()
                self._expected_shape = prepared.shape
            self._frames.append(prepared)
            self._timestamps.append(ts)
            return len(self._frames)

    def estimate(
        self,
        freq_min: float = 0.5,
        freq_max: float = 10.0,
        fs_override: float | None = None,
        window_frames: int = 64,
    ) -> dict[str, Any]:
        with self._lock:
            count = len(self._frames)
            if count == 0:
                return {
                    "ready": False,
                    "buffered_frames": 0,
                    "min_frames": self._min_frames,
                    "fs_hz": float(fs_override) if fs_override else 30.0,
                }
            win = max(self._min_frames, min(int(window_frames), count))
            frames_list = list(self._frames)[-win:]
            ts_list = list(self._timestamps)[-win:]

        if fs_override is not None and float(fs_override) > 0.0:
            fs_hz = float(fs_override)
        elif len(ts_list) >= 2:
            dts = np.diff(np.asarray(ts_list, dtype=np.float64))
            valid_dts = dts[dts > 1e-4]
            if valid_dts.size > 0:
                fs_hz = float(np.clip(1.0 / float(np.median(valid_dts)), 5.0, 240.0))
            else:
                fs_hz = 30.0
        else:
            fs_hz = 30.0

        if count < self._min_frames:
            return {
                "ready": False,
                "buffered_frames": count,
                "min_frames": self._min_frames,
                "fs_hz": round(fs_hz, 2),
            }

        f_lo, f_hi = _clamp_band(fs_hz, freq_min, freq_max)
        stack = np.stack(frames_list, axis=0)
        res = run_csp_vibrometry(
            frames=stack,
            fs=fs_hz,
            freq_min=f_lo,
            freq_max=f_hi,
            method="v5-csp-subbin",
            num_scales=2,
            num_orientations=2,
            spatial_sigma=1.5,
            butter_order=2,
        )
        sliding = compute_sliding_vibrometry(
            temporal_signal=res.temporal_signal,
            fs=fs_hz,
            freq_min=f_lo,
            freq_max=f_hi,
            window_size=stack.shape[0],
            zero_pad_factor=4,
            use_parabolic_interpolation=True,
            frame_indices=np.array([stack.shape[0] - 1], dtype=np.int64),
        )

        margin = max(0.15, 0.20 * (f_hi - f_lo))
        f_disp_lo = max(0.0, f_lo - margin)
        f_disp_hi = min(0.5 * fs_hz, f_hi + margin)
        disp_mask = (sliding.freqs_hz >= f_disp_lo) & (sliding.freqs_hz <= f_disp_hi)
        if not np.any(disp_mask):
            disp_mask = np.ones_like(sliding.freqs_hz, dtype=bool)

        t_arr = np.asarray(ts_list, dtype=np.float64)
        t_rel = t_arr - t_arr[0]

        return {
            "ready": True,
            "buffered_frames": count,
            "min_frames": self._min_frames,
            "fs_hz": round(fs_hz, 3),
            "freq_min": round(f_lo, 4),
            "freq_max": round(f_hi, 4),
            "f_realtime_hz": round(float(sliding.f_realtime_hz[0]), 4),
            "snr_db": round(float(sliding.snr_db[0]), 2),
            "freqs_hz": np.round(sliding.freqs_hz[disp_mask], 4).tolist(),
            "spectrum": np.round(sliding.spectrum[0, disp_mask], 4).tolist(),
            "phase_signal": np.round(res.temporal_signal, 5).tolist(),
            "times_s": np.round(t_rel, 4).tolist(),
        }


class OpenCVCameraController:
    """Backend webcam capture with built-in analytical synthetic camera fallback."""

    def __init__(self, ring_buffer: CameraRingBuffer) -> None:
        self._lock = threading.Lock()
        self._ring = ring_buffer
        self._active = False
        self._synthetic = False
        self._cap: cv2.VideoCapture | None = None
        self._synth_freq_hz = 4.25
        self._synth_fs_hz = 30.0
        self._synth_amp_px = 0.22
        self._synth_idx = 0
        self._synth_base_fft: np.ndarray | None = None
        self._synth_kx: np.ndarray | None = None
        self._synth_shape = (128, 160)

    def _init_synthetic_pattern(self) -> None:
        h, w = self._synth_shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cx, cy = w * 0.5, h * 0.5
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        base = (
            128.0
            + 42.0 * np.sin(2.0 * np.pi * xx / 16.0)
            + 28.0 * np.cos(2.0 * np.pi * rr / 18.0)
            + 24.0 * np.sin(2.0 * np.pi * (xx + 0.5 * yy) / 22.0)
        )
        base = np.clip(base, 20.0, 235.0)
        self._synth_base_fft = np.fft.fft2(base)
        fx = np.fft.fftfreq(w)
        self._synth_kx = (2.0 * np.pi * fx)[None, :]

    def _next_synthetic_frame(self) -> tuple[np.ndarray, float]:
        if self._synth_base_fft is None or self._synth_kx is None:
            self._init_synthetic_pattern()
        t_s = float(self._synth_idx) / float(self._synth_fs_hz)
        dx = self._synth_amp_px * np.sin(2.0 * np.pi * self._synth_freq_hz * t_s)
        shifted = np.real(
            np.fft.ifft2(self._synth_base_fft * np.exp(-1j * self._synth_kx * dx))
        )
        gray = np.clip(shifted, 0.0, 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Subtle visual tint for clean appearance
        bgr[:, :, 0] = np.clip(bgr[:, :, 0].astype(np.int32) + 12, 0, 255).astype(np.uint8)
        self._synth_idx += 1
        return bgr, t_s

    def start(
        self,
        synthetic: bool = False,
        freq_hz: float = 4.25,
        fs_hz: float = 30.0,
        device_index: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            self._stop_unlocked()
            self._ring.reset()
            self._synthetic = bool(synthetic)
            if self._synthetic:
                self._synth_freq_hz = max(0.2, float(freq_hz))
                self._synth_fs_hz = max(10.0, float(fs_hz))
                self._synth_idx = 0
                self._init_synthetic_pattern()
                self._active = True
                return {
                    "active": True,
                    "synthetic": True,
                    "fs_hz": self._synth_fs_hz,
                    "freq_hz": self._synth_freq_hz,
                    "width": self._synth_shape[1],
                    "height": self._synth_shape[0],
                }

            cap = cv2.VideoCapture(int(device_index))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    "Unable to open physical webcam via OpenCV VideoCapture(0). "
                    "Allow browser camera access or use synthetic test mode (?synthetic=1)."
                )
            self._cap = cap
            self._active = True
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            return {
                "active": True,
                "synthetic": False,
                "fs_hz": fps if fps > 0 else 30.0,
                "width": w,
                "height": h,
            }

    def _stop_unlocked(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._active = False
        self._synthetic = False

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_unlocked()
            self._ring.reset()
        return {"active": False}

    def poll(
        self,
        roi_frac: tuple[float, float, float, float] = DEFAULT_ROI_FRAC,
        freq_min: float = 0.5,
        freq_max: float = 10.0,
        window_frames: int = 64,
        batch_frames: int = 1,
    ) -> dict[str, Any]:
        with self._lock:
            if not self._active:
                raise RuntimeError("OpenCV camera is not active. Call /api/camera/opencv-start first.")
            is_synth = self._synthetic
            fs_override = self._synth_fs_hz if is_synth else None
            n_pull = max(1, min(int(batch_frames), 120)) if is_synth else 1
            last_bgr: np.ndarray | None = None

            for _ in range(n_pull):
                if is_synth:
                    bgr, ts = self._next_synthetic_frame()
                else:
                    assert self._cap is not None
                    ok, bgr = self._cap.read()
                    if not ok or bgr is None:
                        raise RuntimeError("Failed to read frame from OpenCV webcam.")
                    ts = time.perf_counter()

                h, w = bgr.shape[:2]
                rx, ry, rw, rh = roi_from_fraction(h, w, roi_frac)
                roi_gray = cv2.cvtColor(bgr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
                self._ring.push(roi_gray, timestamp_s=ts)
                last_bgr = bgr

        assert last_bgr is not None
        ok, jpg = cv2.imencode(".jpg", last_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        frame_b64 = base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""
        est = self._ring.estimate(
            freq_min=freq_min,
            freq_max=freq_max,
            fs_override=fs_override,
            window_frames=window_frames,
        )
        return {
            "active": True,
            "synthetic": is_synth,
            "width": int(last_bgr.shape[1]),
            "height": int(last_bgr.shape[0]),
            "frame_b64": frame_b64,
            **est,
        }


class VibrometryAppState:
    """Thread-safe shared state for the local Web UI HTTP server."""

    def __init__(self, samples_dir: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, VideoSession] = OrderedDict()
        self.samples_dir = (
            Path(samples_dir) if samples_dir is not None else Path.cwd() / "data" / "real_videos"
        )
        self.camera_ring = CameraRingBuffer(max_samples=160, min_frames=32, max_roi_dim=64)
        self.opencv_camera = OpenCVCameraController(self.camera_ring)

    def list_samples(self) -> list[dict[str, Any]]:
        """Discover locally available MIT CSAIL sample videos."""
        available: list[dict[str, Any]] = []
        if not self.samples_dir.exists():
            return available
        for spec in REAL_VIDEO_SPECS:
            path = self.samples_dir / spec.filename
            if path.exists() and path.stat().st_size > 0:
                available.append(
                    {
                        "name": spec.name,
                        "filename": spec.filename,
                        "fs_hz": spec.fs_hz,
                        "freq_min": spec.freq_min,
                        "freq_max": spec.freq_max,
                        "alpha_magnify": spec.alpha_magnify,
                        "roi_frac": list(spec.roi_frac),
                        "description": spec.description,
                        "reference_freq_desc": spec.reference_freq_desc,
                    }
                )
        return available

    def create_session_from_path(self, video_path: Path, display_name: str) -> VideoSession:
        frames_bgr, container_fps, orig_h, orig_w = _decode_video_file(video_path)
        orig_jpegs = _encode_frames_jpeg(frames_bgr, quality=82)
        sid = uuid.uuid4().hex[:12]
        session = VideoSession(
            session_id=sid,
            filename=display_name,
            frames_bgr=frames_bgr,
            container_fps=container_fps,
            orig_height=orig_h,
            orig_width=orig_w,
            original_jpegs=orig_jpegs,
        )
        with self._lock:
            self._sessions[sid] = session
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        return session

    def create_session_from_bytes(self, data: bytes, filename: str) -> VideoSession:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            suffix = ".mp4"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(data)
                tmp_path = Path(tf.name)
            return self.create_session_from_path(tmp_path, display_name=Path(filename).name)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def get_session(self, session_id: str) -> VideoSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def analyze_session(
        self,
        session: VideoSession,
        fs_hz: float | None = None,
        freq_min: float | None = None,
        freq_max: float | None = None,
        alpha: float = 0.0,
        roi_frac: tuple[float, float, float, float] | None = None,
        window_frames: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        num_frames, height, width = session.frames_bgr.shape[:3]
        fs = float(fs_hz) if (fs_hz is not None and float(fs_hz) > 0.0) else session.container_fps

        if freq_min is None or freq_max is None:
            def_lo, def_hi = _default_band_for_fs(fs)
            f_lo = def_lo if freq_min is None else float(freq_min)
            f_hi = def_hi if freq_max is None else float(freq_max)
        else:
            f_lo, f_hi = float(freq_min), float(freq_max)
        f_lo, f_hi = _clamp_band(fs, f_lo, f_hi)

        alpha_val = max(0.0, min(float(alpha), 100.0))
        roi_f = _clamp_roi_frac(roi_frac) if roi_frac is not None else DEFAULT_ROI_FRAC
        roi_px = roi_from_fraction(height, width, roi_f)

        num_scales = 2 if max(height, width) >= 160 else 3
        v5_res = run_csp_pipeline(
            frames=session.frames_bgr,
            fs=fs,
            freq_min=f_lo,
            freq_max=f_hi,
            method="v5-csp-subbin",
            alpha=alpha_val,
            num_scales=num_scales,
            num_orientations=4,
            spatial_sigma=2.0,
            phase_limit=np.pi,
            butter_order=2,
            roi=roi_px,
        )

        if alpha_val > 0.0 and v5_res.magnified_frames is not None:
            session.magnified_jpegs = _encode_frames_jpeg(v5_res.magnified_frames, quality=82)
            has_magnified = True
        else:
            session.magnified_jpegs = None
            has_magnified = False

        if window_frames is None:
            win_len = int(np.clip(min(96, max(24, num_frames // 2)), 8, num_frames))
        else:
            win_len = int(np.clip(int(window_frames), 8, num_frames))

        sliding = compute_sliding_vibrometry(
            temporal_signal=v5_res.temporal_signal,
            fs=fs,
            freq_min=f_lo,
            freq_max=f_hi,
            window_size=win_len,
            zero_pad_factor=4,
            use_parabolic_interpolation=True,
        )

        margin = max(0.15, 0.20 * (f_hi - f_lo))
        f_disp_lo = max(0.0, f_lo - margin)
        f_disp_hi = min(0.5 * fs, f_hi + margin)
        disp_mask = (sliding.freqs_hz >= f_disp_lo) & (sliding.freqs_hz <= f_disp_hi)
        if not np.any(disp_mask):
            disp_mask = np.ones_like(sliding.freqs_hz, dtype=bool)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload: dict[str, Any] = {
            "session_id": session.session_id,
            "filename": session.filename,
            "num_frames": int(num_frames),
            "width": int(width),
            "height": int(height),
            "container_fps": round(float(session.container_fps), 3),
            "fs_hz": round(float(fs), 3),
            "freq_min": round(float(f_lo), 4),
            "freq_max": round(float(f_hi), 4),
            "alpha": round(float(alpha_val), 2),
            "has_magnified": has_magnified,
            "roi_frac": [round(v, 4) for v in roi_f],
            "roi_px": [int(v) for v in roi_px],
            "window_frames": int(sliding.window_size),
            "f_global_hz": round(float(v5_res.dominant_frequency_hz), 4),
            "f_median_hz": round(float(np.median(sliding.f_realtime_hz)), 4),
            "snr_global_db": round(float(v5_res.peak_snr_db), 2),
            "runtime_ms": round(float(elapsed_ms), 1),
            "f_realtime_hz": np.round(sliding.f_realtime_hz, 4).tolist(),
            "snr_db": np.round(sliding.snr_db, 2).tolist(),
            "times_s": np.round(sliding.times_s, 5).tolist(),
            "phase_signal": np.round(sliding.phase_signal, 5).tolist(),
            "freqs_hz": np.round(sliding.freqs_hz[disp_mask], 4).tolist(),
            "spectrum": np.round(sliding.spectrum[:, disp_mask], 4).tolist(),
        }
        session.last_analysis = payload
        return payload


class VibrometryHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server with fast port reuse and attached application state."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        state: VibrometryAppState | None = None,
    ) -> None:
        self.app_state = state if state is not None else VibrometryAppState()
        super().__init__(server_address, VibrometryRequestHandler)


class VibrometryRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the minimalist Web UI and DSP API endpoints."""

    server: VibrometryHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean during automated tests and normal local usage.
        return

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"error": message}, status=status)

    def _read_body(self, max_bytes: int = 128 * 1024 * 1024) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length < 0 or length > max_bytes:
            raise ValueError(f"Request body size {length} exceeds limit.")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json_body(self) -> dict[str, Any]:
        raw = self._read_body(max_bytes=16 * 1024 * 1024)
        if not raw:
            return {}
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object body.")
        return obj

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._serve_static_file("index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                self._serve_static_file(rel)
                return
            if path == "/api/health":
                self._send_json({"status": "ok", "version": __version__, "zero_ai": True})
                return
            if path == "/api/samples":
                self._send_json({"samples": self.server.app_state.list_samples()})
                return
            if path.startswith("/api/video/frame/"):
                self._handle_video_frame(path)
                return
            if path == "/api/camera/opencv-poll":
                self._handle_opencv_poll(query)
                return
            self._send_error_json(f"Not found: {path}", status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._send_error_json(f"Internal server error: {exc}", status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/api/video/upload":
                self._handle_video_upload(query)
                return
            if path == "/api/video/sample":
                self._handle_video_sample()
                return
            if path == "/api/video/analyze":
                self._handle_video_analyze()
                return
            if path == "/api/camera/push-roi":
                self._handle_camera_push_roi()
                return
            if path == "/api/camera/reset":
                self.server.app_state.camera_ring.reset()
                self._send_json({"reset": True})
                return
            if path == "/api/camera/opencv-start":
                self._handle_opencv_start(query)
                return
            if path == "/api/camera/opencv-stop":
                self._send_json(self.server.app_state.opencv_camera.stop())
                return
            self._send_error_json(f"Not found: {path}", status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as exc:  # pragma: no cover - defensive guard
            self._send_error_json(f"Internal server error: {exc}", status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _serve_static_file(self, rel_path: str) -> None:
        clean = Path(rel_path).name
        target = (STATIC_DIR / clean).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_error_json("Static asset not found.", status=HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"
        self._send_bytes(
            target.read_bytes(),
            ctype,
            extra_headers={"Cache-Control": "no-cache"},
        )

    def _handle_video_frame(self, path: str) -> None:
        # /api/video/frame/<session_id>/<kind>/<index>
        parts = [p for p in path.split("/") if p]
        if len(parts) != 6:
            raise ValueError("Expected /api/video/frame/<session_id>/<original|magnified>/<index>.")
        _, _, _, sid, kind, idx_str = parts
        session = self.server.app_state.get_session(sid)
        if session is None:
            self._send_error_json("Unknown video session.", status=HTTPStatus.NOT_FOUND)
            return
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise ValueError("Frame index must be an integer.") from exc

        if kind == "magnified" and session.magnified_jpegs is not None:
            jpegs = session.magnified_jpegs
        else:
            jpegs = session.original_jpegs

        if idx < 0 or idx >= len(jpegs):
            self._send_error_json("Frame index out of range.", status=HTTPStatus.NOT_FOUND)
            return

        self._send_bytes(
            jpegs[idx],
            "image/jpeg",
            extra_headers={"Cache-Control": "public, max-age=3600"},
        )

    def _parse_optional_float(self, val: Any) -> float | None:
        if val is None or val == "":
            return None
        return float(val)

    def _handle_video_upload(self, query: dict[str, list[str]]) -> None:
        content_type = self.headers.get("Content-Type", "")
        raw_body = self._read_body()
        if not raw_body:
            raise ValueError("Empty upload body.")

        fields: dict[str, str] = {k: v[0] for k, v in query.items() if v}
        filename = fields.get("filename") or self.headers.get("X-Filename") or "upload.mp4"

        if "multipart/form-data" in content_type.lower():
            mp_fields, mp_files = _parse_multipart_form_data(content_type, raw_body)
            fields.update(mp_fields)
            if not mp_files:
                raise ValueError("No video file field found in multipart upload.")
            file_entry = mp_files.get("file") or next(iter(mp_files.values()))
            filename, video_bytes = file_entry
        else:
            video_bytes = raw_body

        session = self.server.app_state.create_session_from_bytes(video_bytes, filename)
        fs_hz = self._parse_optional_float(fields.get("fs") or fields.get("fs_hz"))
        freq_min = self._parse_optional_float(fields.get("freq_min"))
        freq_max = self._parse_optional_float(fields.get("freq_max"))
        alpha = float(fields.get("alpha", 0.0) or 0.0)

        roi_frac: tuple[float, float, float, float] | None = None
        if "roi_frac" in fields and fields["roi_frac"]:
            try:
                roi_frac = _clamp_roi_frac(json.loads(fields["roi_frac"]))
            except json.JSONDecodeError:
                roi_frac = None

        result = self.server.app_state.analyze_session(
            session=session,
            fs_hz=fs_hz,
            freq_min=freq_min,
            freq_max=freq_max,
            alpha=alpha,
            roi_frac=roi_frac,
        )
        self._send_json(result)

    def _handle_video_sample(self) -> None:
        data = self._read_json_body()
        name = str(data.get("name", "")).strip()
        if name not in REAL_VIDEO_SPECS_BY_NAME:
            raise ValueError(f"Unknown sample video '{name}'.")
        spec = REAL_VIDEO_SPECS_BY_NAME[name]
        sample_path = self.server.app_state.samples_dir / spec.filename
        if not sample_path.exists():
            self._send_error_json(
                f"Sample video '{spec.filename}' not found in {self.server.app_state.samples_dir}.",
                status=HTTPStatus.NOT_FOUND,
            )
            return

        session = self.server.app_state.create_session_from_path(sample_path, display_name=spec.filename)
        fs_hz = self._parse_optional_float(data.get("fs_hz")) or spec.fs_hz
        freq_min = self._parse_optional_float(data.get("freq_min"))
        freq_max = self._parse_optional_float(data.get("freq_max"))
        if freq_min is None:
            freq_min = spec.freq_min
        if freq_max is None:
            freq_max = spec.freq_max
        alpha = float(data.get("alpha", spec.alpha_magnify))
        roi_frac = (
            _clamp_roi_frac(data.get("roi_frac")) if data.get("roi_frac") is not None else spec.roi_frac
        )

        result = self.server.app_state.analyze_session(
            session=session,
            fs_hz=fs_hz,
            freq_min=freq_min,
            freq_max=freq_max,
            alpha=alpha,
            roi_frac=roi_frac,
        )
        self._send_json(result)

    def _handle_video_analyze(self) -> None:
        data = self._read_json_body()
        sid = str(data.get("session_id", "")).strip()
        session = self.server.app_state.get_session(sid)
        if session is None:
            self._send_error_json("Unknown or expired video session.", status=HTTPStatus.NOT_FOUND)
            return

        result = self.server.app_state.analyze_session(
            session=session,
            fs_hz=self._parse_optional_float(data.get("fs_hz")),
            freq_min=self._parse_optional_float(data.get("freq_min")),
            freq_max=self._parse_optional_float(data.get("freq_max")),
            alpha=float(data.get("alpha", 0.0) or 0.0),
            roi_frac=_clamp_roi_frac(data.get("roi_frac")) if data.get("roi_frac") is not None else None,
            window_frames=int(data["window_frames"]) if data.get("window_frames") else None,
        )
        self._send_json(result)

    def _handle_camera_push_roi(self) -> None:
        data = self._read_json_body()
        ts = self._parse_optional_float(data.get("timestamp_s"))
        freq_min = float(data.get("freq_min", 0.5) or 0.5)
        freq_max = float(data.get("freq_max", 10.0) or 10.0)
        fs_override = self._parse_optional_float(data.get("fs_hz"))
        window_frames = int(data.get("window_frames", 64) or 64)

        if data.get("raw_gray_b64"):
            w = int(data["width"])
            h = int(data["height"])
            raw_bytes = base64.b64decode(data["raw_gray_b64"])
            gray = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((h, w))
        elif data.get("image_b64"):
            b64_str = str(data["image_b64"])
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_str)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError("Unable to decode image_b64 ROI payload.")
        else:
            raise ValueError("Provide either 'image_b64' or 'raw_gray_b64' + 'width'/'height'.")

        self.server.app_state.camera_ring.push(gray, timestamp_s=ts)
        result = self.server.app_state.camera_ring.estimate(
            freq_min=freq_min,
            freq_max=freq_max,
            fs_override=fs_override,
            window_frames=window_frames,
        )
        self._send_json(result)

    def _handle_opencv_start(self, query: dict[str, list[str]]) -> None:
        data = self._read_json_body()
        synth_q = query.get("synthetic", ["0"])[0].lower() in ("1", "true", "yes")
        synthetic = bool(data.get("synthetic", synth_q))
        freq_hz = float(data.get("freq_hz", query.get("freq", ["4.25"])[0]))
        fs_hz = float(data.get("fs_hz", query.get("fs", ["30.0"])[0]))
        device_index = int(data.get("device_index", 0))
        info = self.server.app_state.opencv_camera.start(
            synthetic=synthetic,
            freq_hz=freq_hz,
            fs_hz=fs_hz,
            device_index=device_index,
        )
        self._send_json(info)

    def _handle_opencv_poll(self, query: dict[str, list[str]]) -> None:
        synth_q = query.get("synthetic", ["0"])[0].lower() in ("1", "true", "yes")
        if synth_q and not self.server.app_state.opencv_camera._active:
            freq_hz = float(query.get("freq", ["4.25"])[0])
            fs_hz = float(query.get("fs", ["30.0"])[0])
            self.server.app_state.opencv_camera.start(synthetic=True, freq_hz=freq_hz, fs_hz=fs_hz)

        freq_min = float(query.get("freq_min", ["0.5"])[0])
        freq_max = float(query.get("freq_max", ["10.0"])[0])
        window_frames = int(query.get("window_frames", ["64"])[0])
        batch_frames = int(query.get("batch", ["1"])[0])

        roi_frac = DEFAULT_ROI_FRAC
        if "roi" in query and query["roi"]:
            parts = query["roi"][0].split(",")
            if len(parts) == 4:
                roi_frac = _clamp_roi_frac([float(p) for p in parts])

        result = self.server.app_state.opencv_camera.poll(
            roi_frac=roi_frac,
            freq_min=freq_min,
            freq_max=freq_max,
            window_frames=window_frames,
            batch_frames=batch_frames,
        )
        self._send_json(result)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    samples_dir: str | Path | None = None,
) -> VibrometryHTTPServer:
    """Create a configured VibrometryHTTPServer instance (supports port=0 for tests)."""
    state = VibrometryAppState(samples_dir=samples_dir)
    return VibrometryHTTPServer((host, int(port)), state=state)


def run_web_ui(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    samples_dir: str | Path | None = None,
) -> int:
    """Launch the local Web UI server and block until interrupted."""
    server = create_server(host=host, port=port, samples_dir=samples_dir)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}"
    print(f"Phase-Video-Vibrometry Web UI running at {url} (0% AI/ML/DL)")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nShutting down Web UI server...")
    finally:
        server.app_state.opencv_camera.stop()
        server.server_close()
    return 0
