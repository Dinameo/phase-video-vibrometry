"""Pure Classical Phase-Based Video Vibrometry & Motion Magnification.

This package implements 0% AI/ML/DL non-contact structural vibration frequency
measurement (Hz) and micro-motion magnification using Complex Steerable
Pyramids, Butterworth/IIR temporal phase bandpass filtering, and 1D FFT /
Welch PSD spectral analysis.
"""

from phase_video_vibrometry.baseline import VibrometryResult, run_v1_linear_evm, run_v2_sparse_lk
from phase_video_vibrometry.magnify import (
    bgr_to_ycrcb_float,
    magnify_from_decomposition,
    magnify_video_phase,
    run_csp_pipeline,
    ycrcb_to_bgr_float,
)
from phase_video_vibrometry.metrics import (
    compute_psnr,
    compute_ssim,
    frequency_absolute_error,
    relative_frequency_error,
    runtime_ms_per_frame,
    spectral_peak_snr,
)
from phase_video_vibrometry.pyramid_csp import (
    CSPDecomposition,
    CSPFilterBank,
    build_csp_filter_bank,
    decompose_csp,
    orientation_normalization_constant,
    reconstruct_csp,
)
from phase_video_vibrometry.synthetic import (
    SyntheticVibrationDataset,
    fourier_shift_2d,
    generate_synthetic_vibration,
)
from phase_video_vibrometry.vibrometry import (
    SlidingVibrometryResult,
    compute_1d_spectrum,
    compute_sliding_vibrometry,
    estimate_vibration_from_decomposition,
    extract_filtered_phase,
    parabolic_subbin_peak,
    run_csp_vibrometry,
)

__all__ = [
    "__version__",
    "CSPDecomposition",
    "CSPFilterBank",
    "SlidingVibrometryResult",
    "SyntheticVibrationDataset",
    "VibrometryResult",
    "bgr_to_ycrcb_float",
    "build_csp_filter_bank",
    "compute_1d_spectrum",
    "compute_psnr",
    "compute_sliding_vibrometry",
    "compute_ssim",
    "decompose_csp",
    "estimate_vibration_from_decomposition",
    "extract_filtered_phase",
    "fourier_shift_2d",
    "frequency_absolute_error",
    "generate_synthetic_vibration",
    "magnify_from_decomposition",
    "magnify_video_phase",
    "orientation_normalization_constant",
    "parabolic_subbin_peak",
    "reconstruct_csp",
    "relative_frequency_error",
    "run_csp_pipeline",
    "run_csp_vibrometry",
    "run_v1_linear_evm",
    "run_v2_sparse_lk",
    "runtime_ms_per_frame",
    "spectral_peak_snr",
    "ycrcb_to_bgr_float",
]

__version__ = "0.1.0"
