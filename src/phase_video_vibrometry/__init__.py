"""Pure Classical Phase-Based Video Vibrometry & Motion Magnification.

This package implements 0% AI/ML/DL non-contact structural vibration frequency
measurement (Hz) and micro-motion magnification using Complex Steerable
Pyramids, Butterworth/IIR temporal phase bandpass filtering, and 1D FFT /
Welch PSD spectral analysis.
"""

from phase_video_vibrometry.baseline import VibrometryResult, run_v1_linear_evm, run_v2_sparse_lk
from phase_video_vibrometry.metrics import (
    compute_psnr,
    compute_ssim,
    frequency_absolute_error,
    relative_frequency_error,
    runtime_ms_per_frame,
    spectral_peak_snr,
)
from phase_video_vibrometry.synthetic import (
    SyntheticVibrationDataset,
    fourier_shift_2d,
    generate_synthetic_vibration,
)

__all__ = [
    "__version__",
    "SyntheticVibrationDataset",
    "VibrometryResult",
    "compute_psnr",
    "compute_ssim",
    "fourier_shift_2d",
    "frequency_absolute_error",
    "generate_synthetic_vibration",
    "relative_frequency_error",
    "run_v1_linear_evm",
    "run_v2_sparse_lk",
    "runtime_ms_per_frame",
    "spectral_peak_snr",
]

__version__ = "0.1.0"
