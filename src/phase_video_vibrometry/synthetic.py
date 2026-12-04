"""Analytical sub-pixel synthetic vibration video generator with exact ground truth.

Uses exact 2D Fourier phase shifts on periodic bandlimited multi-scale textures to
produce alias-free sub-pixel displacements (down to 0.02 px) at exact frequencies,
along with exact Ground-Truth Magnified Video sequences at amplification factor alpha.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class SyntheticVibrationDataset:
    """Container for a synthetic sub-pixel vibration sequence and its exact ground truth."""

    frames: np.ndarray
    clean_frames: np.ndarray
    gt_magnified_frames: np.ndarray | None
    displacement_x: np.ndarray
    displacement_y: np.ndarray
    time: np.ndarray
    fs: float
    frequencies: tuple[float, ...]
    amplitudes: tuple[float, ...]
    alpha: float
    noise_std: float
    motion_angle_deg: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_float_tuple(value: float | Sequence[float]) -> tuple[float, ...]:
    if isinstance(value, (int, float, np.floating, np.integer)):
        return (float(value),)
    return tuple(float(v) for v in value)


def create_bandlimited_texture(
    height: int,
    width: int,
    channels: int = 1,
    seed: int = 42,
    pattern: str = "rich",
) -> np.ndarray:
    """Create a periodic, bandlimited base image with rich multi-scale spatial structure.

    Because the image is strictly bandlimited below 0.45 * Nyquist and periodic on
    [0, H) x [0, W), exact 2D Fourier phase shifting produces zero aliasing and zero
    boundary wrap artifacts.
    """
    if channels not in (1, 3):
        raise ValueError(f"channels must be 1 or 3, got {channels}")

    rng = np.random.default_rng(seed)

    # Spatial frequency grids in cycles/pixel (range [-0.5, 0.5))
    fy = np.fft.fftfreq(height)
    fx = np.fft.fftfreq(width)
    fx_grid, fy_grid = np.meshgrid(fx, fy)
    radius = np.hypot(fx_grid, fy_grid)

    if pattern == "stripes":
        # Smooth multi-harmonic periodic structure with strong horizontal & vertical gradients
        y = np.arange(height, dtype=np.float64)[:, None]
        x = np.arange(width, dtype=np.float64)[None, :]
        kx1 = 2.0 * np.pi * max(2, round(width / 16)) / width
        kx2 = 2.0 * np.pi * max(4, round(width / 8)) / width
        ky1 = 2.0 * np.pi * max(2, round(height / 16)) / height
        base = (
            0.55 * np.sin(kx1 * x)
            + 0.30 * np.cos(kx2 * x + 0.4)
            + 0.35 * np.sin(ky1 * y + 0.7)
            + 0.25 * np.sin(kx1 * x + ky1 * y)
        )
    else:
        # Rich bandlimited 2D texture + distinct oriented harmonic structures
        noise = rng.standard_normal((height, width))
        spec = np.fft.fft2(noise)
        # Smooth bandpass radial envelope in [0.05, 0.32] cycles/pixel
        # Well inside CSP passbands and well below Nyquist (0.5)
        low_cut = 0.04
        high_cut = 0.30
        radial_env = np.exp(-0.5 * ((radius - 0.14) / 0.07) ** 2)
        radial_env *= (radius >= low_cut) & (radius <= high_cut)
        filtered = np.real(np.fft.ifft2(spec * radial_env))

        # Add clean multi-orientation periodic sinusoids for crisp edge gradients
        y = np.arange(height, dtype=np.float64)[:, None]
        x = np.arange(width, dtype=np.float64)[None, :]
        kx = 2.0 * np.pi * max(2, round(width / 14)) / width
        ky = 2.0 * np.pi * max(2, round(height / 14)) / height
        structured = 0.6 * np.sin(kx * x) + 0.5 * np.cos(ky * y) + 0.4 * np.sin(kx * x + ky * y)

        filtered_norm = filtered / (np.std(filtered) + 1e-12)
        structured_norm = structured / (np.std(structured) + 1e-12)
        base = 0.65 * filtered_norm + 0.35 * structured_norm

    # Normalize strictly to [45.0, 210.0] so shifted + noisy frames have generous headroom
    b_min = float(np.min(base))
    b_max = float(np.max(base))
    if b_max - b_min < 1e-12:
        luma = np.full((height, width), 128.0, dtype=np.float64)
    else:
        luma = 45.0 + 165.0 * (base - b_min) / (b_max - b_min)

    if channels == 1:
        return luma

    # Construct natural-looking 3-channel BGR via smooth chrominance in YCrCb
    y_idx = np.arange(height, dtype=np.float64)[:, None]
    x_idx = np.arange(width, dtype=np.float64)[None, :]
    cr = 128.0 + 18.0 * np.sin(2.0 * np.pi * x_idx / width)
    cb = 128.0 + 18.0 * np.cos(2.0 * np.pi * y_idx / height)

    # Exact float YCrCb -> BGR (OpenCV ITU-R BT.601 full-range equations)
    y_c = luma
    cr_c = cr - 128.0
    cb_c = cb - 128.0
    r = np.clip(y_c + 1.403 * cr_c, 10.0, 245.0)
    g = np.clip(y_c - 0.714 * cr_c - 0.344 * cb_c, 10.0, 245.0)
    b = np.clip(y_c + 1.773 * cb_c, 10.0, 245.0)
    return np.stack([b, g, r], axis=-1)


def fourier_shift_2d(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift a 2D (H, W) or 3D (H, W, C) image by exact sub-pixel offset (dx, dy) via 2D FFT."""
    arr = np.asarray(image, dtype=np.float64)
    h, w = arr.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    phase_ramp = np.exp(-2j * np.pi * (fx * float(dx) + fy * float(dy)))

    if arr.ndim == 2:
        spec = np.fft.fft2(arr)
        return np.real(np.fft.ifft2(spec * phase_ramp))
    if arr.ndim == 3:
        spec = np.fft.fft2(arr, axes=(0, 1))
        return np.real(np.fft.ifft2(spec * phase_ramp[:, :, None], axes=(0, 1)))
    raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")


def fourier_shift_sequence(
    base_image: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> np.ndarray:
    """Vectorized exact 2D Fourier sub-pixel shift of base_image for each frame t."""
    base = np.asarray(base_image, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    dy_arr = np.asarray(dy, dtype=np.float64)
    if dx_arr.shape != dy_arr.shape or dx_arr.ndim != 1:
        raise ValueError("dx and dy must be 1D arrays of identical length.")

    h, w = base.shape[:2]
    fy = np.fft.fftfreq(h)[None, :, None]
    fx = np.fft.fftfreq(w)[None, None, :]
    phase_ramp = np.exp(-2j * np.pi * (fx * dx_arr[:, None, None] + fy * dy_arr[:, None, None]))

    if base.ndim == 2:
        spec = np.fft.fft2(base)[None, :, :]
        return np.real(np.fft.ifft2(spec * phase_ramp, axes=(1, 2)))
    if base.ndim == 3:
        spec = np.fft.fft2(base, axes=(0, 1))[None, :, :, :]
        return np.real(np.fft.ifft2(spec * phase_ramp[:, :, :, None], axes=(1, 2)))
    raise ValueError(f"Expected 2D or 3D base_image, got shape {base.shape}")


def generate_synthetic_vibration(
    num_frames: int = 128,
    height: int = 96,
    width: int = 96,
    fs: float = 100.0,
    frequencies: float | Sequence[float] = 7.37,
    amplitudes: float | Sequence[float] = 0.10,
    phases: float | Sequence[float] | None = None,
    motion_angle_deg: float = 0.0,
    alpha: float = 15.0,
    noise_std: float = 0.0,
    channels: int = 1,
    dtype: str = "float32",
    seed: int = 42,
    pattern: str = "rich",
) -> SyntheticVibrationDataset:
    """Generate a synthetic sub-pixel vibration video with exact analytical ground truth.

    The instantaneous displacement along the motion axis (angle `motion_angle_deg`) is:
        delta(t) = sum_i A_i * sin(2 * pi * f_i * t + phi_i)
    When `alpha > 0`, `gt_magnified_frames` is generated with exact displacement
        delta_mag(t) = (1 + alpha) * delta(t)
    matching both phase-based magnification S'(t) = S(t) * exp(i * alpha * dphi(t))
    and linear EVM I'(t) = I(t) + alpha * I_bp(t).
    """
    if num_frames < 8:
        raise ValueError("num_frames must be at least 8.")
    if fs <= 0.0:
        raise ValueError("fs must be positive.")

    freq_tuple = _as_float_tuple(frequencies)
    amp_tuple = _as_float_tuple(amplitudes)
    if len(amp_tuple) == 1 and len(freq_tuple) > 1:
        amp_tuple = amp_tuple * len(freq_tuple)
    if len(freq_tuple) != len(amp_tuple):
        raise ValueError("frequencies and amplitudes must have matching lengths.")

    if phases is None:
        phase_tuple = (0.0,) * len(freq_tuple)
    else:
        phase_tuple = _as_float_tuple(phases)
        if len(phase_tuple) == 1 and len(freq_tuple) > 1:
            phase_tuple = phase_tuple * len(freq_tuple)
        if len(phase_tuple) != len(freq_tuple):
            raise ValueError("phases must match frequencies length.")

    time = np.arange(num_frames, dtype=np.float64) / float(fs)
    delta = np.zeros(num_frames, dtype=np.float64)
    for freq_hz, amp_px, phi in zip(freq_tuple, amp_tuple, phase_tuple, strict=True):
        delta += amp_px * np.sin(2.0 * np.pi * freq_hz * time + phi)

    angle_rad = np.deg2rad(float(motion_angle_deg))
    dx = delta * np.cos(angle_rad)
    dy = delta * np.sin(angle_rad)

    base_img = create_bandlimited_texture(
        height=height,
        width=width,
        channels=channels,
        seed=seed,
        pattern=pattern,
    )
    clean_seq = fourier_shift_sequence(base_img, dx, dy)
    clean_seq = np.clip(clean_seq, 0.0, 255.0)

    if noise_std > 0.0:
        rng = np.random.default_rng(seed + 10007)
        noisy_seq = clean_seq + rng.normal(0.0, float(noise_std), size=clean_seq.shape)
        noisy_seq = np.clip(noisy_seq, 0.0, 255.0)
    else:
        noisy_seq = clean_seq.copy()

    gt_mag_seq: np.ndarray | None = None
    if alpha > 0.0:
        mag_scale = 1.0 + float(alpha)
        gt_mag_seq = fourier_shift_sequence(base_img, mag_scale * dx, mag_scale * dy)
        gt_mag_seq = np.clip(gt_mag_seq, 0.0, 255.0)

    if dtype == "uint8":
        frames_out = np.rint(noisy_seq).astype(np.uint8)
        clean_out = np.rint(clean_seq).astype(np.uint8)
        gt_mag_out = np.rint(gt_mag_seq).astype(np.uint8) if gt_mag_seq is not None else None
    elif dtype == "float32":
        frames_out = noisy_seq.astype(np.float32)
        clean_out = clean_seq.astype(np.float32)
        gt_mag_out = gt_mag_seq.astype(np.float32) if gt_mag_seq is not None else None
    else:
        raise ValueError(f"Unsupported dtype '{dtype}'. Use 'float32' or 'uint8'.")

    metadata = {
        "num_frames": int(num_frames),
        "height": int(height),
        "width": int(width),
        "channels": int(channels),
        "fs": float(fs),
        "frequencies_hz": list(freq_tuple),
        "amplitudes_px": list(amp_tuple),
        "phases_rad": list(phase_tuple),
        "motion_angle_deg": float(motion_angle_deg),
        "alpha": float(alpha),
        "noise_std": float(noise_std),
        "dtype": dtype,
        "seed": int(seed),
        "pattern": pattern,
    }

    return SyntheticVibrationDataset(
        frames=frames_out,
        clean_frames=clean_out,
        gt_magnified_frames=gt_mag_out,
        displacement_x=dx,
        displacement_y=dy,
        time=time,
        fs=float(fs),
        frequencies=freq_tuple,
        amplitudes=amp_tuple,
        alpha=float(alpha),
        noise_std=float(noise_std),
        motion_angle_deg=float(motion_angle_deg),
        metadata=metadata,
    )


def save_sequence_npz(path: str | Path, dataset: SyntheticVibrationDataset) -> Path:
    """Save synthetic dataset arrays and JSON metadata into a compressed .npz archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "frames": dataset.frames,
        "clean_frames": dataset.clean_frames,
        "displacement_x": dataset.displacement_x,
        "displacement_y": dataset.displacement_y,
        "time": dataset.time,
        "fs": np.asarray(dataset.fs, dtype=np.float64),
        "metadata_json": np.asarray(json.dumps(dataset.metadata)),
    }
    if dataset.gt_magnified_frames is not None:
        payload["gt_magnified_frames"] = dataset.gt_magnified_frames
    np.savez_compressed(out_path, **payload)
    return out_path


def load_sequence_npz(path: str | Path) -> dict[str, Any]:
    """Load a synthetic dataset archive saved by `save_sequence_npz`."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        result: dict[str, Any] = {
            "frames": data["frames"],
            "fs": float(data["fs"]) if "fs" in data else None,
        }
        for key in ("clean_frames", "gt_magnified_frames", "displacement_x", "displacement_y", "time"):
            if key in data:
                result[key] = data[key]
        if "metadata_json" in data:
            result["metadata"] = json.loads(str(data["metadata_json"].item()))
    return result


def save_video(path: str | Path, frames: np.ndarray, fps: float = 30.0) -> Path:
    """Write a grayscale (T, H, W) or BGR (T, H, W, 3) frame sequence to .avi or .mp4."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frames)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected (T, H, W) or (T, H, W, 3) frames, got {arr.shape}")

    u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    _, height, width = u8.shape[:3]

    ext = out_path.suffix.lower()
    fourcc_str = "mp4v" if ext == ".mp4" else "MJPG"
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height), isColor=True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    try:
        for t in range(u8.shape[0]):
            frame = u8[t]
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            writer.write(frame)
    finally:
        writer.release()

    return out_path


def load_video(path: str | Path, as_gray: bool = False) -> tuple[np.ndarray, float]:
    """Read frames from a video file (.avi/.mp4) and return (frames_uint8, container_fps)."""
    in_path = Path(path)
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {in_path}")

    container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames_list: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if as_gray and frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames_list.append(frame)
    finally:
        cap.release()

    if not frames_list:
        raise RuntimeError(f"No frames read from video file: {in_path}")
    return np.stack(frames_list, axis=0), container_fps


def load_input_sequence(path: str | Path, as_gray: bool = False) -> tuple[np.ndarray, float | None]:
    """Load a frame sequence from either .npz/.npy or a video file (.avi/.mp4)."""
    in_path = Path(path)
    suffix = in_path.suffix.lower()
    if suffix == ".npz":
        data = load_sequence_npz(in_path)
        frames = data["frames"]
        if as_gray and frames.ndim == 4:
            frames = np.stack(
                [cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) for f in frames],
                axis=0,
            ).astype(frames.dtype)
        return frames, data.get("fs")
    if suffix == ".npy":
        frames = np.load(in_path, allow_pickle=False)
        return frames, None
    frames, container_fps = load_video(in_path, as_gray=as_gray)
    return frames, (container_fps if container_fps > 0.0 else None)
