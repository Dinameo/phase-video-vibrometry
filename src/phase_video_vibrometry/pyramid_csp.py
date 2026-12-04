"""Vectorized 2D Frequency-Domain Complex Steerable Pyramid (CSP).

Implements the exact Raised-Cosine radial filters (H0, L0, B_k, L_K) and analytic
half-plane oriented steerable filters G_m(theta) with exact power-conservation
normalization alpha_p = 2^p * p! / sqrt(M * (2p)!), achieving machine-precision
Perfect Reconstruction (< 1e-10 RMSE / Max Abs Error) when alpha = 0.

100% Classical DSP with NumPy / SciPy (0% AI/ML/DL).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import fft as sp_fft


@dataclass
class CSPFilterBank:
    """Precomputed 2D frequency-domain filter masks (unshifted FFT layout) for CSP."""

    height: int
    width: int
    num_scales: int
    num_orientations: int
    highpass: np.ndarray  # (H, W) float64
    lowpass: np.ndarray  # (H, W) float64
    band_filters: np.ndarray  # (K, M, H, W) float64 = B_k(r) * G_m(theta)
    radial_bands: np.ndarray  # (K, H, W) float64 = B_k(r)
    angular_filters: np.ndarray  # (M, H, W) float64 = G_m(theta)


@dataclass
class CSPDecomposition:
    """Result of decomposing a single image (H, W) or video sequence (T, H, W) via CSP."""

    highpass: np.ndarray  # (..., H, W) complex128 or float64
    lowpass: np.ndarray  # (..., H, W) complex128 or float64
    subbands: list[list[np.ndarray]]  # [k][m] -> (..., H, W) complex128
    filter_bank: CSPFilterBank
    is_sequence: bool


def _raised_cosine_highpass(r: np.ndarray) -> np.ndarray:
    """Raised-Cosine highpass radial transfer function H0(r) on transition r in (0.5, 1.0)."""
    out = np.zeros_like(r, dtype=np.float64)
    out[r >= 1.0] = 1.0
    mid = (r > 0.5) & (r < 1.0)
    out[mid] = np.cos(0.5 * np.pi * np.log2(1.0 / r[mid]))
    return out


def _raised_cosine_lowpass(r: np.ndarray) -> np.ndarray:
    """Raised-Cosine lowpass radial transfer function L0(r) satisfying H0(r)^2 + L0(r)^2 == 1."""
    out = np.zeros_like(r, dtype=np.float64)
    out[r <= 0.5] = 1.0
    mid = (r > 0.5) & (r < 1.0)
    out[mid] = np.cos(0.5 * np.pi * np.log2(2.0 * r[mid]))
    return out


def orientation_normalization_constant(num_orientations: int) -> float:
    """Return exact normalization constant alpha_p = 2^p * p! / sqrt(M * (2p)!) with p = M - 1."""
    if num_orientations < 2:
        raise ValueError(f"num_orientations must be >= 2, got {num_orientations}")
    p = num_orientations - 1
    return float((2**p) * math.factorial(p) / math.sqrt(num_orientations * math.factorial(2 * p)))


def build_csp_filter_bank(
    height: int,
    width: int,
    num_scales: int = 3,
    num_orientations: int = 4,
) -> CSPFilterBank:
    """Build 2D Complex Steerable Pyramid filter masks in unshifted FFT layout.

    Radial telescoping identity (exact to machine precision):
        H0(r)^2 + sum_{k=0}^{K-1} B_k(r)^2 + L_K(r)^2 == 1
    where B_k(r) = L0(2^k * r) * H0(2^{k+1} * r) and L_K(r) = L0(2^K * r).

    Angular identity (exact to machine precision):
        sum_{m=0}^{M-1} (G_m(theta)^2 + G_m(theta + pi)^2) == 1.
    """
    if height < 4 or width < 4:
        raise ValueError(f"Image dimensions must be >= 4, got ({height}, {width}).")
    if num_scales < 1:
        raise ValueError(f"num_scales must be >= 1, got {num_scales}.")
    if num_orientations < 2:
        raise ValueError(f"num_orientations must be >= 2, got {num_orientations}.")

    # Normalized frequency coordinates in [-1, 1) (Nyquist = 1.0), fftshifted first
    u_1d = np.fft.fftshift(np.fft.fftfreq(width)) * 2.0
    v_1d = np.fft.fftshift(np.fft.fftfreq(height)) * 2.0
    u_grid, v_grid = np.meshgrid(u_1d, v_1d)

    r_shifted = np.hypot(u_grid, v_grid)
    theta_shifted = np.arctan2(v_grid, u_grid)

    h0_shifted = _raised_cosine_highpass(r_shifted)
    lk_shifted = _raised_cosine_lowpass((2.0**num_scales) * r_shifted)

    radial_bands_shifted = np.empty((num_scales, height, width), dtype=np.float64)
    for k in range(num_scales):
        scale_lo = 2.0**k
        scale_hi = 2.0 ** (k + 1)
        radial_bands_shifted[k] = _raised_cosine_lowpass(scale_lo * r_shifted) * (
            _raised_cosine_highpass(scale_hi * r_shifted)
        )

    alpha_p = orientation_normalization_constant(num_orientations)
    order_p = num_orientations - 1
    angular_shifted = np.empty((num_orientations, height, width), dtype=np.float64)
    for m in range(num_orientations):
        theta_m = np.pi * m / num_orientations
        delta_theta = (theta_shifted - theta_m + np.pi) % (2.0 * np.pi) - np.pi
        half_plane = np.abs(delta_theta) < (0.5 * np.pi)
        ang = np.zeros((height, width), dtype=np.float64)
        ang[half_plane] = alpha_p * (np.cos(delta_theta[half_plane]) ** order_p)
        angular_shifted[m] = ang

    # Convert masks once to unshifted FFT layout for fast vectorized FFT multiplication
    highpass = np.fft.ifftshift(h0_shifted)
    lowpass = np.fft.ifftshift(lk_shifted)
    radial_bands = np.fft.ifftshift(radial_bands_shifted, axes=(1, 2))
    angular_filters = np.fft.ifftshift(angular_shifted, axes=(1, 2))
    band_filters = radial_bands[:, None, :, :] * angular_filters[None, :, :, :]

    return CSPFilterBank(
        height=height,
        width=width,
        num_scales=num_scales,
        num_orientations=num_orientations,
        highpass=highpass,
        lowpass=lowpass,
        band_filters=band_filters,
        radial_bands=radial_bands,
        angular_filters=angular_filters,
    )


def decompose_csp(
    data: np.ndarray,
    num_scales: int = 3,
    num_orientations: int = 4,
    filter_bank: CSPFilterBank | None = None,
    workers: int = -1,
) -> CSPDecomposition:
    """Decompose a 2D image (H, W) or 3D sequence (T, H, W) into a Complex Steerable Pyramid.

    Vectorizes FFT/IFFT across the entire time batch axis T when given (T, H, W).
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 2:
        is_sequence = False
        batch = arr[None, :, :]
    elif arr.ndim == 3:
        is_sequence = True
        batch = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (T, H, W) input, got shape {arr.shape}")

    _, height, width = batch.shape
    fb = filter_bank
    if fb is None:
        fb = build_csp_filter_bank(
            height=height,
            width=width,
            num_scales=num_scales,
            num_orientations=num_orientations,
        )
    elif fb.height != height or fb.width != width:
        raise ValueError(
            f"FilterBank shape ({fb.height}, {fb.width}) does not match input ({height}, {width})."
        )

    spectrum = sp_fft.fft2(batch, axes=(1, 2), workers=workers)

    hp_spatial = np.real(
        sp_fft.ifft2(spectrum * fb.highpass[None, :, :], axes=(1, 2), workers=workers)
    )
    lp_spatial = np.real(
        sp_fft.ifft2(spectrum * fb.lowpass[None, :, :], axes=(1, 2), workers=workers)
    )

    subbands: list[list[np.ndarray]] = []
    for k in range(fb.num_scales):
        orient_list: list[np.ndarray] = []
        for m in range(fb.num_orientations):
            mask = fb.band_filters[k, m][None, :, :]
            # Analytic half-plane complex subband multiplied by factor 2
            sub_k_m = sp_fft.ifft2(2.0 * mask * spectrum, axes=(1, 2), workers=workers)
            orient_list.append(sub_k_m if is_sequence else sub_k_m[0])
        subbands.append(orient_list)

    return CSPDecomposition(
        highpass=hp_spatial if is_sequence else hp_spatial[0],
        lowpass=lp_spatial if is_sequence else lp_spatial[0],
        subbands=subbands,
        filter_bank=fb,
        is_sequence=is_sequence,
    )


def reconstruct_csp(
    decomp: CSPDecomposition,
    workers: int = -1,
) -> np.ndarray:
    """Reconstruct a real 2D image (H, W) or 3D sequence (T, H, W) from a CSPDecomposition.

    When subbands are unmodified (alpha = 0), achieves Perfect Reconstruction with
    RMSE and max absolute error < 1e-10 in float64.
    """
    fb = decomp.filter_bank
    if decomp.is_sequence:
        hp = decomp.highpass
        lp = decomp.lowpass
    else:
        hp = decomp.highpass[None, :, :]
        lp = decomp.lowpass[None, :, :]

    rec_spec = (
        sp_fft.fft2(hp, axes=(1, 2), workers=workers) * fb.highpass[None, :, :]
        + sp_fft.fft2(lp, axes=(1, 2), workers=workers) * fb.lowpass[None, :, :]
    )

    for k in range(fb.num_scales):
        for m in range(fb.num_orientations):
            sub = decomp.subbands[k][m]
            if not decomp.is_sequence:
                sub = sub[None, :, :]
            sub_spec = sp_fft.fft2(sub, axes=(1, 2), workers=workers)
            rec_spec += sub_spec * fb.band_filters[k, m][None, :, :]

    reconstructed = np.real(sp_fft.ifft2(rec_spec, axes=(1, 2), workers=workers))
    return reconstructed if decomp.is_sequence else reconstructed[0]
