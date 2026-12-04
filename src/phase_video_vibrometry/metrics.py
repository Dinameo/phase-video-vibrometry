"""Quantitative evaluation metrics for phase-based video vibrometry and motion magnification.

All metrics are pure mathematical / classical DSP computations (0% AI/ML/DL).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def frequency_absolute_error(f_hat: float, f_gt: float) -> float:
    """Return absolute frequency estimation error |f_hat - f_gt| in Hz."""
    return float(abs(float(f_hat) - float(f_gt)))


def relative_frequency_error(f_hat: float, f_gt: float, eps: float = 1e-12) -> float:
    """Return relative frequency estimation error |f_hat - f_gt| / |f_gt| * 100 (%)."""
    denom = max(abs(float(f_gt)), eps)
    return float(abs(float(f_hat) - float(f_gt)) / denom * 100.0)


def spectral_peak_snr(
    freqs: np.ndarray,
    spectrum_mag: np.ndarray,
    freq_min: float,
    freq_max: float,
    peak_idx: int | None = None,
    exclude_bins: int = 2,
    eps: float = 1e-12,
) -> float:
    """Compute Spectral Peak SNR in dB within [freq_min, freq_max].

    Follows the specification formula:
        SNR_dB = 10 * log10( P[q*] / (median_{q in B_noise} P[q] + eps) )
    where P[q] = |X[q]|^2 and B_noise excludes +/- exclude_bins around q*
    and its 2nd and 3rd harmonics (2*q*, 3*q*).
    """
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    mag_arr = np.asarray(spectrum_mag, dtype=np.float64)
    if freqs_arr.shape != mag_arr.shape or freqs_arr.ndim != 1 or freqs_arr.size == 0:
        raise ValueError("freqs and spectrum_mag must be non-empty 1D arrays of identical shape.")

    in_band = (freqs_arr >= float(freq_min)) & (freqs_arr <= float(freq_max))
    band_indices = np.flatnonzero(in_band)
    if band_indices.size == 0:
        return 0.0

    power = mag_arr * mag_arr
    if peak_idx is None:
        local_best = int(np.argmax(mag_arr[band_indices]))
        q_star = int(band_indices[local_best])
    else:
        q_star = int(peak_idx)

    noise_mask = in_band.copy()
    n_bins = freqs_arr.size
    for harmonic in (1, 2, 3):
        center = harmonic * q_star
        if 0 <= center < n_bins:
            lo = max(0, center - exclude_bins)
            hi = min(n_bins, center + exclude_bins + 1)
            noise_mask[lo:hi] = False

    noise_power = power[noise_mask]
    if noise_power.size == 0:
        # Fallback: exclude only the peak bin itself inside the band
        fallback_mask = in_band.copy()
        fallback_mask[q_star] = False
        noise_power = power[fallback_mask]

    if noise_power.size == 0:
        return 0.0

    noise_floor = float(np.median(noise_power))
    peak_power = float(power[q_star])
    return float(10.0 * np.log10((peak_power + eps) / (noise_floor + eps)))


def compute_psnr(
    reference: np.ndarray,
    target: np.ndarray,
    data_range: float = 255.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two images or video sequences."""
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if ref.shape != tgt.shape:
        raise ValueError(f"Shape mismatch for PSNR: {ref.shape} vs {tgt.shape}")

    mse = float(np.mean((ref - tgt) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((float(data_range) ** 2) / mse))


def _ssim_2d(
    img1: np.ndarray,
    img2: np.ndarray,
    data_range: float = 255.0,
    sigma: float = 1.5,
) -> float:
    """Compute classical Gaussian-windowed SSIM for a single 2D grayscale image pair."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = gaussian_filter(img1, sigma=sigma)
    mu2 = gaussian_filter(img2, sigma=sigma)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(gaussian_filter(img1 * img1, sigma=sigma) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(gaussian_filter(img2 * img2, sigma=sigma) - mu2_sq, 0.0)
    sigma12 = gaussian_filter(img1 * img2, sigma=sigma) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / den))


def compute_ssim(
    reference: np.ndarray,
    target: np.ndarray,
    data_range: float = 255.0,
    sigma: float = 1.5,
) -> float:
    """Compute mean SSIM over 2D images (H, W), 3D stacks (T, H, W)/(H, W, C), or 4D videos (T, H, W, C)."""
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if ref.shape != tgt.shape:
        raise ValueError(f"Shape mismatch for SSIM: {ref.shape} vs {tgt.shape}")

    if ref.ndim == 2:
        return _ssim_2d(ref, tgt, data_range=data_range, sigma=sigma)
    if ref.ndim == 3:
        # Handle both (T, H, W) and (H, W, C) by iterating along the non-spatial axis
        if ref.shape[2] in (1, 3, 4) and ref.shape[0] > 4 and ref.shape[1] > 4:
            scores = [
                _ssim_2d(ref[:, :, c], tgt[:, :, c], data_range=data_range, sigma=sigma)
                for c in range(ref.shape[2])
            ]
        else:
            scores = [
                _ssim_2d(ref[t], tgt[t], data_range=data_range, sigma=sigma)
                for t in range(ref.shape[0])
            ]
        return float(np.mean(scores))
    if ref.ndim == 4:
        scores = [
            _ssim_2d(ref[t, :, :, c], tgt[t, :, :, c], data_range=data_range, sigma=sigma)
            for t in range(ref.shape[0])
            for c in range(ref.shape[3])
        ]
        return float(np.mean(scores))

    raise ValueError(f"Unsupported array dimensionality for SSIM: {ref.ndim}")


def runtime_ms_per_frame(elapsed_seconds: float, num_frames: int) -> float:
    """Return average processing runtime in milliseconds per frame."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")
    return float(elapsed_seconds * 1000.0 / num_frames)
