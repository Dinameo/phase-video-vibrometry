"""Sub-Hz Non-Contact Structural Vibrometry via Complex Steerable Pyramid Phase Analysis.

Implements ablation configurations V3, V4, and V5:
- V3 (`v3-csp-raw`): CSP relative phase + temporal unwrap + zero-phase Butterworth
  bandpass + ROI A^2-weighted signal + discrete FFT argmax.
- V4 (`v4-csp-denoised`): V3 + Amplitude-Weighted Spatial Smoothing (W = A^2).
- V5 (`v5-csp-subbin`): V4 + Parabolic Log-Magnitude Sub-bin Peak Interpolation
  for sub-Hz frequency accuracy exceeding discrete bin resolution df = fs / N.

100% Classical DSP with NumPy / SciPy (0% AI/ML/DL).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter

from phase_video_vibrometry.baseline import (
    VibrometryResult,
    _to_grayscale_float,
    design_bandpass_sos,
    extract_roi_slices,
)
from phase_video_vibrometry.metrics import runtime_ms_per_frame, spectral_peak_snr
from phase_video_vibrometry.pyramid_csp import CSPDecomposition, decompose_csp


def extract_filtered_phase(
    subband: np.ndarray,
    sos: np.ndarray,
    ref_frame: int = 0,
    use_amplitude_smoothing: bool = True,
    spatial_sigma: float = 2.0,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract unwrapped, zero-phase bandpass-filtered relative phase from a complex subband.

    Args:
        subband: Complex array of shape (T, H, W).
        sos: Second-Order Sections Butterworth bandpass filter.
        ref_frame: Reference frame index t0 (default 0).
        use_amplitude_smoothing: If True, apply Amplitude-Weighted Spatial Smoothing
            using weights W = A^2 as specified in Wadhwa et al. (SIGGRAPH 2013).
        spatial_sigma: Gaussian smoothing sigma in pixels.
        eps: Small constant preventing division by zero.

    Returns:
        Tuple of (filtered_phase (T, H, W), amplitudes (T, H, W)).
    """
    amplitudes = np.abs(subband)
    ref_conj = np.conj(subband[ref_frame])
    # Relative phase delta_phi(t) = angle(S(t) * conj(S(t0))) in (-pi, pi]
    rel_phase = np.angle(subband * ref_conj[None, :, :])
    # Temporal phase unwrapping to eliminate 2*pi discontinuities
    unwrapped = np.unwrap(rel_phase, axis=0)
    # Zero-phase Butterworth bandpass filtering along time axis
    bp_phase = signal.sosfiltfilt(sos, unwrapped, axis=0)

    if use_amplitude_smoothing and spatial_sigma > 0.0:
        weights = amplitudes * amplitudes
        num = gaussian_filter(bp_phase * weights, sigma=(0.0, spatial_sigma, spatial_sigma))
        den = gaussian_filter(weights, sigma=(0.0, spatial_sigma, spatial_sigma))
        bp_phase = num / (den + eps)

    return bp_phase, amplitudes


def parabolic_subbin_peak(
    freqs_hz: np.ndarray,
    spectrum_mag: np.ndarray,
    peak_idx: int,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Parabolic 3-point interpolation on log-magnitude spectrum around peak_idx.

    Computes:
        y_{-1} = ln(M[q*-1] + eps), y_0 = ln(M[q*] + eps), y_{+1} = ln(M[q*+1] + eps)
        delta  = 0.5 * (y_{-1} - y_{+1}) / (y_{-1} - 2*y_0 + y_{+1})
        f_hat  = (q* + delta) * df

    Returns:
        (interpolated_freq_hz, delta_bins).
    """
    n_bins = int(freqs_hz.size)
    if peak_idx <= 0 or peak_idx >= n_bins - 1:
        return float(freqs_hz[peak_idx]), 0.0

    y_m1 = float(np.log(max(float(spectrum_mag[peak_idx - 1]), 0.0) + eps))
    y_0 = float(np.log(max(float(spectrum_mag[peak_idx]), 0.0) + eps))
    y_p1 = float(np.log(max(float(spectrum_mag[peak_idx + 1]), 0.0) + eps))

    denom = y_m1 - 2.0 * y_0 + y_p1
    if abs(denom) < 1e-12 or denom >= 0.0:
        return float(freqs_hz[peak_idx]), 0.0

    delta = 0.5 * (y_m1 - y_p1) / denom
    delta = float(np.clip(delta, -0.5, 0.5))
    df = float(freqs_hz[1] - freqs_hz[0]) if n_bins > 1 else 0.0
    f_hat = float(freqs_hz[peak_idx]) + delta * df
    return f_hat, delta


def compute_1d_spectrum(
    temporal_signal: np.ndarray,
    fs: float,
    use_welch: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1D Hann-windowed FFT magnitude spectrum (or Welch PSD square-root)."""
    sig = np.asarray(temporal_signal, dtype=np.float64)
    sig = sig - float(np.mean(sig))
    n = sig.size

    if use_welch and n >= 256:
        nperseg = min(n, 256)
        freqs, psd = signal.welch(
            sig,
            fs=float(fs),
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
        )
        return freqs, np.sqrt(np.maximum(psd, 0.0))

    hann = np.hanning(n)
    spec = np.fft.rfft(sig * hann)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    return freqs, np.abs(spec)


def estimate_vibration_from_decomposition(
    decomp: CSPDecomposition,
    fs: float,
    freq_min: float,
    freq_max: float,
    method: str = "v5-csp-subbin",
    use_amplitude_smoothing: bool = True,
    use_parabolic_interpolation: bool = True,
    spatial_sigma: float = 2.0,
    butter_order: int = 2,
    ref_frame: int = 0,
    roi: tuple[int, int, int, int] | None = None,
    use_welch: bool = False,
    eps: float = 1e-8,
) -> tuple[VibrometryResult, list[list[np.ndarray]]]:
    """Run CSP phase vibrometry on an existing CSPDecomposition.

    Returns both the `VibrometryResult` and the filtered phase arrays `[k][m]`
    so that motion magnification can reuse them with zero duplicate work.
    """
    t_start = time.perf_counter()
    if not decomp.is_sequence:
        raise ValueError("CSPDecomposition must represent a 3D video sequence (T, H, W).")

    fb = decomp.filter_bank
    num_frames = decomp.subbands[0][0].shape[0]
    sos = design_bandpass_sos(freq_min=freq_min, freq_max=freq_max, fs=fs, order=butter_order)
    row_sl, col_sl = extract_roi_slices(fb.height, fb.width, roi)

    filtered_phases: list[list[np.ndarray]] = []
    candidates: list[dict[str, Any]] = []

    for k in range(fb.num_scales):
        scale_phases: list[np.ndarray] = []
        # Scale spatial smoothing sigma slightly with pyramid scale k
        sigma_k = spatial_sigma * (1.25**k) if use_amplitude_smoothing else 0.0
        for m in range(fb.num_orientations):
            sub = decomp.subbands[k][m]
            bp_phase, amps = extract_filtered_phase(
                subband=sub,
                sos=sos,
                ref_frame=ref_frame,
                use_amplitude_smoothing=use_amplitude_smoothing,
                spatial_sigma=sigma_k,
                eps=eps,
            )
            scale_phases.append(bp_phase)

            # Amplitude-squared weighted 1D phase signal inside ROI
            roi_weights = amps[ref_frame, row_sl, col_sl] ** 2
            weight_sum = float(np.sum(roi_weights))
            if weight_sum <= eps:
                continue

            roi_phase = bp_phase[:, row_sl, col_sl]
            sig_1d = np.sum(roi_phase * roi_weights[None, :, :], axis=(1, 2)) / (weight_sum + eps)

            freqs_hz, spec_mag = compute_1d_spectrum(sig_1d, fs=fs, use_welch=use_welch)
            in_band = np.flatnonzero((freqs_hz >= freq_min) & (freqs_hz <= freq_max))
            if in_band.size == 0:
                continue

            peak_idx = int(in_band[int(np.argmax(spec_mag[in_band]))])
            snr_db = spectral_peak_snr(freqs_hz, spec_mag, freq_min, freq_max, peak_idx=peak_idx)
            peak_mag = float(spec_mag[peak_idx])

            candidates.append(
                {
                    "scale": k,
                    "orientation": m,
                    "snr_db": snr_db,
                    "energy": weight_sum,
                    "peak_mag": peak_mag,
                    "peak_idx": peak_idx,
                    "freqs_hz": freqs_hz,
                    "spectrum_mag": spec_mag,
                    "temporal_signal": sig_1d,
                }
            )
        filtered_phases.append(scale_phases)

    if not candidates:
        raise ValueError("No valid CSP subbands with signal energy inside [freq_min, freq_max].")

    # Filter out subbands with negligible energy (< 5% of max subband energy) to avoid noise peaks
    max_energy = max(c["energy"] for c in candidates)
    viable = [c for c in candidates if c["energy"] >= 0.05 * max_energy] or candidates
    best = max(viable, key=lambda c: c["snr_db"])

    peak_idx = int(best["peak_idx"])
    freqs_hz = best["freqs_hz"]
    spec_mag = best["spectrum_mag"]
    discrete_freq = float(freqs_hz[peak_idx])

    if use_parabolic_interpolation:
        dominant_freq, delta_bins = parabolic_subbin_peak(freqs_hz, spec_mag, peak_idx)
    else:
        dominant_freq, delta_bins = discrete_freq, 0.0

    elapsed = time.perf_counter() - t_start
    result = VibrometryResult(
        method=method,
        dominant_frequency_hz=dominant_freq,
        peak_snr_db=float(best["snr_db"]),
        freqs_hz=freqs_hz,
        spectrum_mag=spec_mag,
        temporal_signal=best["temporal_signal"],
        runtime_ms_per_frame=runtime_ms_per_frame(elapsed, num_frames),
        magnified_frames=None,
        details={
            "best_scale": int(best["scale"]),
            "best_orientation": int(best["orientation"]),
            "discrete_frequency_hz": discrete_freq,
            "subbin_delta": float(delta_bins),
            "num_scales": fb.num_scales,
            "num_orientations": fb.num_orientations,
            "use_amplitude_smoothing": bool(use_amplitude_smoothing),
            "use_parabolic_interpolation": bool(use_parabolic_interpolation),
            "freq_min": float(freq_min),
            "freq_max": float(freq_max),
            "fs": float(fs),
        },
    )
    return result, filtered_phases


def run_csp_vibrometry(
    frames: np.ndarray,
    fs: float,
    freq_min: float,
    freq_max: float,
    method: str = "v5-csp-subbin",
    num_scales: int = 3,
    num_orientations: int = 4,
    spatial_sigma: float = 2.0,
    butter_order: int = 2,
    ref_frame: int = 0,
    roi: tuple[int, int, int, int] | None = None,
    use_welch: bool = False,
) -> VibrometryResult:
    """Measure dominant structural vibration frequency (Hz) using CSP (V3, V4, or V5)."""
    t_start = time.perf_counter()
    method_cfg = {
        "v3-csp-raw": (False, False),
        "v4-csp-denoised": (True, False),
        "v5-csp-subbin": (True, True),
    }
    if method not in method_cfg:
        raise ValueError(f"Unsupported CSP method '{method}'. Choose from {sorted(method_cfg)}.")

    use_smoothing, use_parabolic = method_cfg[method]
    luma = _to_grayscale_float(frames)
    num_frames = luma.shape[0]

    decomp = decompose_csp(luma, num_scales=num_scales, num_orientations=num_orientations)
    result, _ = estimate_vibration_from_decomposition(
        decomp=decomp,
        fs=fs,
        freq_min=freq_min,
        freq_max=freq_max,
        method=method,
        use_amplitude_smoothing=use_smoothing,
        use_parabolic_interpolation=use_parabolic,
        spatial_sigma=spatial_sigma,
        butter_order=butter_order,
        ref_frame=ref_frame,
        roi=roi,
        use_welch=use_welch,
    )
    result.runtime_ms_per_frame = runtime_ms_per_frame(time.perf_counter() - t_start, num_frames)
    return result


@dataclass
class SlidingVibrometryResult:
    """Sliding-window real-time frequency estimation trace along a 1D phase signal."""

    frame_indices: np.ndarray
    times_s: np.ndarray
    f_realtime_hz: np.ndarray
    snr_db: np.ndarray
    freqs_hz: np.ndarray
    spectrum: np.ndarray
    phase_signal: np.ndarray
    window_size: int
    n_fft: int
    fs: float
    freq_min: float
    freq_max: float


def compute_sliding_vibrometry(
    temporal_signal: np.ndarray,
    fs: float,
    freq_min: float,
    freq_max: float,
    window_size: int = 64,
    zero_pad_factor: int = 4,
    use_parabolic_interpolation: bool = True,
    frame_indices: np.ndarray | None = None,
    eps: float = 1e-12,
) -> SlidingVibrometryResult:
    """Estimate instantaneous sub-Hz vibration frequency using a sliding Hann-windowed STFT.

    Slides a Hann window of length `window_size` frames along `temporal_signal`, computes
    the zero-padded FFT magnitude spectrum at each time point, and extracts the dominant
    in-band peak using 3-point Parabolic Log-Magnitude Sub-bin Interpolation.

    Args:
        temporal_signal: 1D array of bandpass-filtered, A^2-weighted ROI phase values (T,).
        fs: True video sampling rate in Hz.
        freq_min: Lower bound of target frequency band in Hz.
        freq_max: Upper bound of target frequency band in Hz.
        window_size: Sliding window length W in frames (clamped to [8, T]).
        zero_pad_factor: Integer FFT zero-padding multiplier (>= 1) for smooth spectral grid.
        use_parabolic_interpolation: Apply 3-point log-magnitude parabolic peak refinement.
        frame_indices: Optional 1D array of integer frame indices to evaluate. Defaults to
            all frames ``0 .. T - 1``.
        eps: Small constant to avoid division by zero.

    Returns:
        SlidingVibrometryResult containing instantaneous frequency, SNR (dB),
        normalized live spectrum, and phase signal synchronized to `frame_indices`.
    """
    sig = np.asarray(temporal_signal, dtype=np.float64)
    if sig.ndim != 1 or sig.size < 8:
        raise ValueError(f"temporal_signal must be a 1D array of length >= 8, got shape {sig.shape}.")
    if fs <= 0.0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}.")
    if not (0.0 <= freq_min < freq_max <= 0.5 * fs):
        raise ValueError(
            f"Invalid frequency band [{freq_min}, {freq_max}] for Nyquist {0.5 * fs} Hz."
        )

    num_frames = int(sig.size)
    win_len = int(np.clip(int(window_size), 8, num_frames))
    pad_factor = max(1, int(zero_pad_factor))
    n_fft = int(2 ** np.ceil(np.log2(max(win_len * pad_factor, 16))))

    if frame_indices is None:
        eval_indices = np.arange(num_frames, dtype=np.int64)
    else:
        eval_indices = np.asarray(frame_indices, dtype=np.int64)
        if eval_indices.ndim != 1 or eval_indices.size == 0:
            raise ValueError("frame_indices must be a non-empty 1D integer array.")
        eval_indices = np.clip(eval_indices, 0, num_frames - 1)

    hann = np.hanning(win_len)
    freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / float(fs))
    in_band = np.flatnonzero((freqs_hz >= float(freq_min)) & (freqs_hz <= float(freq_max)))
    if in_band.size == 0:
        raise ValueError(
            f"No FFT bins fall inside [{freq_min}, {freq_max}] Hz for n_fft={n_fft}, fs={fs}."
        )

    # Scale main-lobe exclusion width with zero-padding ratio for accurate SNR estimation
    exclude_bins = max(2, int(round(2.0 * (n_fft / float(win_len)))))
    half_w = win_len // 2
    max_start = num_frames - win_len

    m = int(eval_indices.size)
    f_realtime = np.empty(m, dtype=np.float64)
    snr_trace = np.empty(m, dtype=np.float64)
    spec_norm = np.empty((m, freqs_hz.size), dtype=np.float64)
    phase_out = np.empty(m, dtype=np.float64)

    for i, idx in enumerate(eval_indices):
        t = int(idx)
        start = int(np.clip(t - half_w, 0, max_start))
        seg = sig[start : start + win_len]
        seg = seg - float(np.mean(seg))

        spec_mag = np.abs(np.fft.rfft(seg * hann, n=n_fft))
        peak_idx = int(in_band[int(np.argmax(spec_mag[in_band]))])

        if use_parabolic_interpolation:
            f_hat, _ = parabolic_subbin_peak(freqs_hz, spec_mag, peak_idx)
        else:
            f_hat = float(freqs_hz[peak_idx])

        f_realtime[i] = f_hat
        snr_trace[i] = spectral_peak_snr(
            freqs_hz,
            spec_mag,
            freq_min=float(freq_min),
            freq_max=float(freq_max),
            peak_idx=peak_idx,
            exclude_bins=exclude_bins,
        )
        peak_val = float(np.max(spec_mag[in_band]))
        spec_norm[i] = np.clip(spec_mag / (peak_val + eps), 0.0, 1.0)
        phase_out[i] = float(sig[t])

    times_s = eval_indices.astype(np.float64) / float(fs)
    return SlidingVibrometryResult(
        frame_indices=eval_indices,
        times_s=times_s,
        f_realtime_hz=f_realtime,
        snr_db=snr_trace,
        freqs_hz=freqs_hz,
        spectrum=spec_norm,
        phase_signal=phase_out,
        window_size=win_len,
        n_fft=n_fft,
        fs=float(fs),
        freq_min=float(freq_min),
        freq_max=float(freq_max),
    )
