"""Phase 2 Classical Baselines for Video Vibrometry & Motion Magnification.

Implements:
- V1: Linear Intensity Eulerian Video Magnification (Laplacian Pyramid + Butterworth
      temporal bandpass on pixel intensity + 1D FFT vibrometry).
- V2: Sparse Lucas-Kanade Optical Flow Baseline (Shi-Tomasi corners + PyrLK tracking
      against reference frame + 1D FFT vibrometry).

100% Classical Computer Vision & DSP (0% AI/ML/DL).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import cv2
import numpy as np
from scipy import signal

from phase_video_vibrometry.metrics import runtime_ms_per_frame, spectral_peak_snr


@dataclass
class VibrometryResult:
    """Unified output structure for vibrometry and optional motion magnification."""

    method: str
    dominant_frequency_hz: float
    peak_snr_db: float
    freqs_hz: np.ndarray
    spectrum_mag: np.ndarray
    temporal_signal: np.ndarray
    runtime_ms_per_frame: float
    magnified_frames: np.ndarray | None = None
    details: dict[str, Any] = field(default_factory=dict)


def design_bandpass_sos(
    freq_min: float,
    freq_max: float,
    fs: float,
    order: int = 2,
) -> np.ndarray:
    """Design a numerically stable Second-Order Sections (SOS) Butterworth bandpass filter."""
    nyquist = 0.5 * float(fs)
    if freq_min <= 0.0 or freq_max <= freq_min or freq_max >= nyquist:
        raise ValueError(
            f"Invalid bandpass [{freq_min}, {freq_max}] Hz for sampling rate fs={fs} Hz "
            f"(Nyquist={nyquist} Hz)."
        )
    return signal.butter(order, [freq_min, freq_max], btype="bandpass", fs=fs, output="sos")


def extract_roi_slices(
    height: int,
    width: int,
    roi: tuple[int, int, int, int] | None,
) -> tuple[slice, slice]:
    """Convert an optional (x, y, w, h) ROI tuple into safe (row_slice, col_slice)."""
    if roi is None:
        return slice(0, height), slice(0, width)
    x, y, w, h = roi
    x0 = max(0, min(int(x), width - 1))
    y0 = max(0, min(int(y), height - 1))
    x1 = max(x0 + 1, min(x0 + int(w), width))
    y1 = max(y0 + 1, min(y0 + int(h), height))
    return slice(y0, y1), slice(x0, x1)


def _to_grayscale_float(frames: np.ndarray) -> np.ndarray:
    """Convert (T, H, W) or (T, H, W, 3) BGR frames to float64 grayscale (T, H, W)."""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4 and arr.shape[3] == 3:
        # Standard ITU-R BT.601 luma from BGR
        return 0.114 * arr[:, :, :, 0] + 0.587 * arr[:, :, :, 1] + 0.299 * arr[:, :, :, 2]
    raise ValueError(f"Expected (T, H, W) or (T, H, W, 3) frames, got {arr.shape}")


def _build_laplacian_pyramid_frame(frame: np.ndarray, num_levels: int) -> list[np.ndarray]:
    """Build a spatial Laplacian pyramid for a single float32 frame."""
    gaussian = [frame]
    curr = frame
    for _ in range(num_levels - 1):
        if min(curr.shape[:2]) < 8:
            break
        curr = cv2.pyrDown(curr)
        gaussian.append(curr)

    laplacian: list[np.ndarray] = []
    for idx in range(len(gaussian) - 1):
        up = cv2.pyrUp(gaussian[idx + 1], dstsize=(gaussian[idx].shape[1], gaussian[idx].shape[0]))
        laplacian.append(gaussian[idx] - up)
    laplacian.append(gaussian[-1])
    return laplacian


def _collapse_laplacian_pyramid_frame(pyramid: list[np.ndarray]) -> np.ndarray:
    """Collapse a spatial Laplacian pyramid back into a full-resolution frame."""
    curr = pyramid[-1]
    for idx in range(len(pyramid) - 2, -1, -1):
        up = cv2.pyrUp(curr, dstsize=(pyramid[idx].shape[1], pyramid[idx].shape[0]))
        curr = up + pyramid[idx]
    return curr


def run_v1_linear_evm(
    frames: np.ndarray,
    fs: float,
    freq_min: float,
    freq_max: float,
    alpha: float = 0.0,
    num_levels: int = 4,
    butter_order: int = 2,
    roi: tuple[int, int, int, int] | None = None,
) -> VibrometryResult:
    """Run Baseline V1: Linear Intensity Eulerian Video Magnification & FFT Vibrometry.

    Decomposes frames into a spatial Laplacian pyramid, applies zero-phase Butterworth
    bandpass filtering along time on pixel intensities, estimates dominant frequency
    from ROI intensity FFT power spectrum, and optionally amplifies intensity variations
    linearly by (1 + alpha).
    """
    t_start = time.perf_counter()
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected (T, H, W) or (T, H, W, 3) frames, got {arr.shape}")

    num_frames, height, width = arr.shape[:3]
    sos = design_bandpass_sos(freq_min=freq_min, freq_max=freq_max, fs=fs, order=butter_order)

    # Build Laplacian pyramid per frame and stack each level across time
    per_frame_pyrs = [_build_laplacian_pyramid_frame(arr[t], num_levels) for t in range(num_frames)]
    actual_levels = len(per_frame_pyrs[0])
    level_stacks = [
        np.stack([per_frame_pyrs[t][lvl] for t in range(num_frames)], axis=0)
        for lvl in range(actual_levels)
    ]

    # Temporal bandpass filter on all bandpass levels (excluding coarsest low-pass residual)
    filtered_levels: list[np.ndarray] = []
    for lvl in range(actual_levels):
        if lvl < actual_levels - 1:
            bp = signal.sosfiltfilt(sos, level_stacks[lvl].astype(np.float64), axis=0).astype(
                np.float32
            )
            filtered_levels.append(bp)
        else:
            filtered_levels.append(np.zeros_like(level_stacks[lvl], dtype=np.float32))

    # Vibrometry from bandpass-filtered luminance intensity in ROI
    gray = _to_grayscale_float(arr)
    row_sl, col_sl = extract_roi_slices(height, width, roi)
    roi_gray = gray[:, row_sl, col_sl]
    roi_bp = signal.sosfiltfilt(sos, roi_gray, axis=0)

    hann = np.hanning(num_frames)[:, None, None]
    fft_vals = np.fft.rfft(roi_bp * hann, axis=0)
    mean_power = np.mean(np.abs(fft_vals) ** 2, axis=(1, 2))
    spectrum_mag = np.sqrt(mean_power)
    freqs_hz = np.fft.rfftfreq(num_frames, d=1.0 / float(fs))

    in_band = np.flatnonzero((freqs_hz >= freq_min) & (freqs_hz <= freq_max))
    if in_band.size == 0:
        raise ValueError("No FFT frequency bins fall inside [freq_min, freq_max].")
    peak_idx = int(in_band[int(np.argmax(spectrum_mag[in_band]))])
    dominant_freq = float(freqs_hz[peak_idx])
    snr_db = spectral_peak_snr(freqs_hz, spectrum_mag, freq_min, freq_max, peak_idx=peak_idx)

    # Representative 1D temporal signal: project ROI bandpass intensity onto spatial x/y gradient
    ref_roi = roi_gray[0]
    gy, gx = np.gradient(ref_roi)
    grad_energy = gx * gx + gy * gy
    dominant_grad = gx if float(np.sum(gx * gx)) >= float(np.sum(gy * gy)) else gy
    temporal_sig = np.sum(roi_bp * dominant_grad[None, :, :], axis=(1, 2)) / (
        float(np.sum(grad_energy)) + 1e-8
    )

    magnified_frames: np.ndarray | None = None
    if alpha > 0.0:
        mag_out = np.empty_like(arr, dtype=np.float32)
        for t in range(num_frames):
            amp_pyr = [float(alpha) * filtered_levels[lvl][t] for lvl in range(actual_levels)]
            delta_frame = _collapse_laplacian_pyramid_frame(amp_pyr)
            mag_out[t] = np.clip(arr[t] + delta_frame, 0.0, 255.0)
        magnified_frames = mag_out

    elapsed = time.perf_counter() - t_start
    return VibrometryResult(
        method="v1-linear",
        dominant_frequency_hz=dominant_freq,
        peak_snr_db=snr_db,
        freqs_hz=freqs_hz,
        spectrum_mag=spectrum_mag,
        temporal_signal=temporal_sig,
        runtime_ms_per_frame=runtime_ms_per_frame(elapsed, num_frames),
        magnified_frames=magnified_frames,
        details={
            "num_levels": actual_levels,
            "alpha": float(alpha),
            "freq_min": float(freq_min),
            "freq_max": float(freq_max),
            "fs": float(fs),
        },
    )


def run_v2_sparse_lk(
    frames: np.ndarray,
    fs: float,
    freq_min: float,
    freq_max: float,
    max_corners: int = 200,
    quality_level: float = 0.01,
    min_distance: float = 5.0,
    win_size: tuple[int, int] = (15, 15),
    max_level: int = 2,
    butter_order: int = 2,
    roi: tuple[int, int, int, int] | None = None,
) -> VibrometryResult:
    """Run Baseline V2: Sparse Shi-Tomasi + Pyramidal Lucas-Kanade Optical Flow Vibrometry.

    Detects corner features in reference frame t0 = 0 and tracks displacements across
    all frames using cv2.calcOpticalFlowPyrLK, followed by Butterworth bandpass filtering
    and 1D Hann-windowed FFT frequency estimation.
    """
    t_start = time.perf_counter()
    gray_f = _to_grayscale_float(frames)
    num_frames, height, width = gray_f.shape
    gray_u8 = np.clip(np.rint(gray_f), 0, 255).astype(np.uint8)

    mask: np.ndarray | None = None
    if roi is not None:
        row_sl, col_sl = extract_roi_slices(height, width, roi)
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[row_sl, col_sl] = 255

    ref_gray = gray_u8[0]
    p0 = cv2.goodFeaturesToTrack(
        ref_gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        mask=mask,
        blockSize=5,
    )

    dx_series = np.zeros(num_frames, dtype=np.float64)
    dy_series = np.zeros(num_frames, dtype=np.float64)
    num_features = 0 if p0 is None else int(p0.shape[0])

    if p0 is not None and num_features > 0:
        lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        p0_xy = p0.reshape(-1, 2)
        for t in range(1, num_frames):
            p1, status, _ = cv2.calcOpticalFlowPyrLK(
                ref_gray,
                gray_u8[t],
                p0,
                None,
                winSize=win_size,
                maxLevel=max_level,
                criteria=lk_criteria,
            )
            if p1 is not None and status is not None:
                valid = status.reshape(-1) == 1
                if np.any(valid):
                    disp = p1.reshape(-1, 2)[valid] - p0_xy[valid]
                    dx_series[t] = float(np.median(disp[:, 0]))
                    dy_series[t] = float(np.median(disp[:, 1]))

    sos = design_bandpass_sos(freq_min=freq_min, freq_max=freq_max, fs=fs, order=butter_order)
    dx_bp = signal.sosfiltfilt(sos, dx_series)
    dy_bp = signal.sosfiltfilt(sos, dy_series)

    hann = np.hanning(num_frames)
    spec_x = np.fft.rfft((dx_bp - np.mean(dx_bp)) * hann)
    spec_y = np.fft.rfft((dy_bp - np.mean(dy_bp)) * hann)
    spectrum_mag = np.sqrt(np.abs(spec_x) ** 2 + np.abs(spec_y) ** 2)
    freqs_hz = np.fft.rfftfreq(num_frames, d=1.0 / float(fs))

    in_band = np.flatnonzero((freqs_hz >= freq_min) & (freqs_hz <= freq_max))
    if in_band.size == 0:
        raise ValueError("No FFT frequency bins fall inside [freq_min, freq_max].")
    peak_idx = int(in_band[int(np.argmax(spectrum_mag[in_band]))])
    dominant_freq = float(freqs_hz[peak_idx])
    snr_db = spectral_peak_snr(freqs_hz, spectrum_mag, freq_min, freq_max, peak_idx=peak_idx)

    temporal_sig = dx_bp if float(np.var(dx_bp)) >= float(np.var(dy_bp)) else dy_bp

    elapsed = time.perf_counter() - t_start
    return VibrometryResult(
        method="v2-lk",
        dominant_frequency_hz=dominant_freq,
        peak_snr_db=snr_db,
        freqs_hz=freqs_hz,
        spectrum_mag=spectrum_mag,
        temporal_signal=temporal_sig,
        runtime_ms_per_frame=runtime_ms_per_frame(elapsed, num_frames),
        magnified_frames=None,
        details={
            "num_features": num_features,
            "freq_min": float(freq_min),
            "freq_max": float(freq_max),
            "fs": float(fs),
        },
    )
