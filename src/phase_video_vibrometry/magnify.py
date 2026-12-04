"""Phase-Based Video Motion Magnification & Luminance-Channel Color Resynthesis.

Implements Wadhwa et al. (SIGGRAPH 2013):
- Converts BGR color frames to floating-point YCrCb and amplifies motion exclusively
  on the luminance channel Y (preserving natural chroma and giving 3x speedup).
- Applies phase clamping |Delta_phi_amp| <= phase_limit to prevent artifacts at high alpha.
- Multiplies complex subbands by exp(i * Delta_phi_amp) and reconstructs via Inverse CSP.
- Guarantees Perfect Reconstruction when alpha == 0.

100% Classical DSP with NumPy / SciPy (0% AI/ML/DL).
"""

from __future__ import annotations

import time

import numpy as np

from phase_video_vibrometry.baseline import VibrometryResult
from phase_video_vibrometry.metrics import runtime_ms_per_frame
from phase_video_vibrometry.pyramid_csp import (
    CSPDecomposition,
    decompose_csp,
    reconstruct_csp,
)
from phase_video_vibrometry.vibrometry import estimate_vibration_from_decomposition


def bgr_to_ycrcb_float(frames_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact invertible floating-point ITU-R BT.601 BGR -> (Y, Cr, Cb) conversion."""
    bgr = np.asarray(frames_bgr, dtype=np.float64)
    b = bgr[..., 0]
    g = bgr[..., 1]
    r = bgr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.7132667617689016 + 128.0
    cb = (b - y) * 0.564334085778781 + 128.0
    return y, cr, cb


def ycrcb_to_bgr_float(y: np.ndarray, cr: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """Exact inverse floating-point ITU-R BT.601 (Y, Cr, Cb) -> BGR conversion."""
    cr_c = cr - 128.0
    cb_c = cb - 128.0
    r = y + 1.402 * cr_c
    g = y - 0.714136286201022 * cr_c - 0.344136286201022 * cb_c
    b = y + 1.772 * cb_c
    return np.stack([b, g, r], axis=-1)


def magnify_from_decomposition(
    decomp: CSPDecomposition,
    filtered_phases: list[list[np.ndarray]],
    alpha: float,
    phase_limit: float = np.pi,
) -> np.ndarray:
    """Apply phase-based motion magnification to a CSPDecomposition and reconstruct luma."""
    fb = decomp.filter_bank
    alpha_f = float(alpha)

    if alpha_f == 0.0:
        return reconstruct_csp(decomp)

    amp_subbands: list[list[np.ndarray]] = []
    for k in range(fb.num_scales):
        orient_list: list[np.ndarray] = []
        for m in range(fb.num_orientations):
            dphi_amp = alpha_f * filtered_phases[k][m]
            if phase_limit is not None and phase_limit > 0.0:
                dphi_amp = np.clip(dphi_amp, -float(phase_limit), float(phase_limit))
            # S'_{k,m}(t) = S_{k,m}(t) * exp(i * dphi_amp(t))
            orient_list.append(decomp.subbands[k][m] * np.exp(1j * dphi_amp))
        amp_subbands.append(orient_list)

    mod_decomp = CSPDecomposition(
        highpass=decomp.highpass,
        lowpass=decomp.lowpass,
        subbands=amp_subbands,
        filter_bank=fb,
        is_sequence=decomp.is_sequence,
    )
    return reconstruct_csp(mod_decomp)


def run_csp_pipeline(
    frames: np.ndarray,
    fs: float,
    freq_min: float,
    freq_max: float,
    method: str = "v5-csp-subbin",
    alpha: float = 0.0,
    num_scales: int = 3,
    num_orientations: int = 4,
    spatial_sigma: float = 2.0,
    phase_limit: float = np.pi,
    butter_order: int = 2,
    ref_frame: int = 0,
    roi: tuple[int, int, int, int] | None = None,
    use_welch: bool = False,
) -> VibrometryResult:
    """Unified Phase 3 pipeline: CSP Vibrometry (V3/V4/V5) + optional Phase Magnification.

    For color BGR videos (T, H, W, 3), converts to YCrCb, runs CSP solely on luminance Y,
    and recombines with original Cr/Cb chroma channels.
    """
    t_start = time.perf_counter()
    method_cfg = {
        "v3-csp-raw": (False, False),
        "v4-csp-denoised": (True, False),
        "v5-csp-subbin": (True, True),
    }
    if method not in method_cfg:
        raise ValueError(f"Unsupported CSP method '{method}'. Choose from {sorted(method_cfg)}.")
    use_smoothing, use_parabolic = method_cfg[method]

    arr = np.asarray(frames)
    if arr.ndim == 3:
        is_color = False
        y_chan = arr.astype(np.float64)
        cr_chan = cb_chan = None
    elif arr.ndim == 4 and arr.shape[3] == 3:
        is_color = True
        y_chan, cr_chan, cb_chan = bgr_to_ycrcb_float(arr)
    else:
        raise ValueError(f"Expected (T, H, W) or (T, H, W, 3) frames, got {arr.shape}")

    num_frames = y_chan.shape[0]
    t_decomp0 = time.perf_counter()
    decomp = decompose_csp(y_chan, num_scales=num_scales, num_orientations=num_orientations)
    decomp_ms = runtime_ms_per_frame(time.perf_counter() - t_decomp0, num_frames)

    t_filt0 = time.perf_counter()
    result, filtered_phases = estimate_vibration_from_decomposition(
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
    filt_ms = runtime_ms_per_frame(time.perf_counter() - t_filt0, num_frames)

    recon_ms = 0.0
    if alpha > 0.0:
        t_rec0 = time.perf_counter()
        y_mag = magnify_from_decomposition(
            decomp=decomp,
            filtered_phases=filtered_phases,
            alpha=alpha,
            phase_limit=phase_limit,
        )
        if is_color and cr_chan is not None and cb_chan is not None:
            bgr_mag = ycrcb_to_bgr_float(y_mag, cr_chan, cb_chan)
            result.magnified_frames = np.clip(bgr_mag, 0.0, 255.0).astype(np.float32)
        else:
            result.magnified_frames = np.clip(y_mag, 0.0, 255.0).astype(np.float32)
        recon_ms = runtime_ms_per_frame(time.perf_counter() - t_rec0, num_frames)

    total_ms = runtime_ms_per_frame(time.perf_counter() - t_start, num_frames)
    result.runtime_ms_per_frame = total_ms
    result.details.update(
        {
            "alpha": float(alpha),
            "phase_limit_rad": float(phase_limit),
            "is_color": is_color,
            "decomp_ms_per_frame": decomp_ms,
            "filter_vibrometry_ms_per_frame": filt_ms,
            "reconstruct_ms_per_frame": recon_ms,
        }
    )
    return result


def magnify_video_phase(
    frames: np.ndarray,
    fs: float,
    freq_min: float,
    freq_max: float,
    alpha: float = 15.0,
    num_scales: int = 3,
    num_orientations: int = 4,
    spatial_sigma: float = 2.0,
    phase_limit: float = np.pi,
    butter_order: int = 2,
    use_amplitude_smoothing: bool = True,
) -> np.ndarray:
    """Convenience function returning only the phase-magnified video frames."""
    arr = np.asarray(frames)
    if float(alpha) == 0.0:
        if arr.ndim == 3:
            decomp = decompose_csp(arr, num_scales=num_scales, num_orientations=num_orientations)
            return reconstruct_csp(decomp).astype(np.float32)
        if arr.ndim == 4 and arr.shape[3] == 3:
            y_c, cr_c, cb_c = bgr_to_ycrcb_float(arr)
            decomp = decompose_csp(y_c, num_scales=num_scales, num_orientations=num_orientations)
            y_rec = reconstruct_csp(decomp)
            return ycrcb_to_bgr_float(y_rec, cr_c, cb_c).astype(np.float32)
        raise ValueError(f"Expected (T, H, W) or (T, H, W, 3) frames, got {arr.shape}")

    method = "v5-csp-subbin" if use_amplitude_smoothing else "v3-csp-raw"
    res = run_csp_pipeline(
        frames=arr,
        fs=fs,
        freq_min=freq_min,
        freq_max=freq_max,
        method=method,
        alpha=alpha,
        num_scales=num_scales,
        num_orientations=num_orientations,
        spatial_sigma=spatial_sigma,
        phase_limit=phase_limit,
        butter_order=butter_order,
    )
    assert res.magnified_frames is not None
    return res.magnified_frames
