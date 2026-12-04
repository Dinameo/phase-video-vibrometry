"""Phase 3 tests: 2D Complex Steerable Pyramid PR, Sub-Hz Vibrometry (V3/V4/V5), and Phase Magnification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from phase_video_vibrometry.baseline import run_v1_linear_evm, run_v2_sparse_lk
from phase_video_vibrometry.cli import main
from phase_video_vibrometry.magnify import magnify_video_phase, run_csp_pipeline
from phase_video_vibrometry.metrics import compute_psnr, frequency_absolute_error
from phase_video_vibrometry.pyramid_csp import (
    build_csp_filter_bank,
    decompose_csp,
    orientation_normalization_constant,
    reconstruct_csp,
)
from phase_video_vibrometry.synthetic import generate_synthetic_vibration, save_sequence_npz
from phase_video_vibrometry.vibrometry import run_csp_vibrometry


@pytest.mark.parametrize("num_orientations", [2, 4])
@pytest.mark.parametrize("shape", [(64, 64), (72, 96), (65, 81)])
def test_csp_perfect_reconstruction_under_1e10(
    num_orientations: int,
    shape: tuple[int, int],
) -> None:
    """Verify exact power conservation and Perfect Reconstruction (< 1e-10 error) when alpha = 0."""
    height, width = shape
    fb = build_csp_filter_bank(
        height=height,
        width=width,
        num_scales=3,
        num_orientations=num_orientations,
    )

    # Verify radial telescoping identity: H0^2 + sum B_k^2 + L_K^2 == 1
    radial_energy = fb.highpass**2 + np.sum(fb.radial_bands**2, axis=0) + fb.lowpass**2
    np.testing.assert_allclose(radial_energy, 1.0, atol=1e-14)

    # Verify exact single-image Perfect Reconstruction
    rng = np.random.default_rng(42)
    img = rng.uniform(10.0, 245.0, size=(height, width))
    decomp = decompose_csp(img, filter_bank=fb)
    rec = reconstruct_csp(decomp)

    max_err = float(np.max(np.abs(rec - img)))
    rmse = float(np.sqrt(np.mean((rec - img) ** 2)))
    assert max_err < 1e-10, f"Max abs PR error {max_err:.3e} >= 1e-10"
    assert rmse < 1e-10, f"PR RMSE {rmse:.3e} >= 1e-10"
    assert compute_psnr(img, rec) > 200.0

    # Verify vectorized 3D sequence (T, H, W) Perfect Reconstruction
    seq = rng.uniform(10.0, 245.0, size=(12, height, width))
    seq_decomp = decompose_csp(seq, filter_bank=fb)
    seq_rec = reconstruct_csp(seq_decomp)
    seq_max_err = float(np.max(np.abs(seq_rec - seq)))
    assert seq_max_err < 1e-10, f"Sequence PR max error {seq_max_err:.3e} >= 1e-10"


def test_orientation_normalization_constants() -> None:
    """Verify exact normalization constants alpha_p against Researcher specification."""
    assert orientation_normalization_constant(2) == pytest.approx(1.0, abs=1e-15)
    assert orientation_normalization_constant(4) == pytest.approx(np.sqrt(4.0 / 5.0), abs=1e-15)
    assert orientation_normalization_constant(8) == pytest.approx(np.sqrt(256.0 / 429.0), abs=1e-15)


def test_subpixel_subbin_vibrometry_v5_beats_v3_v1_v2() -> None:
    """Verify V5 achieves < 0.05 Hz error on off-bin 7.37 Hz, 0.05 px noisy vibration."""
    f_gt = 7.37  # Intentionally between FFT bins 7.03125 Hz and 7.8125 Hz (df = 0.78125 Hz)
    fs = 100.0
    ds = generate_synthetic_vibration(
        num_frames=128,
        height=64,
        width=64,
        fs=fs,
        frequencies=f_gt,
        amplitudes=0.05,
        alpha=0.0,
        noise_std=1.5,
        seed=2026,
    )

    res_v1 = run_v1_linear_evm(ds.frames, fs=fs, freq_min=2.0, freq_max=20.0, alpha=0.0)
    res_v2 = run_v2_sparse_lk(ds.frames, fs=fs, freq_min=2.0, freq_max=20.0)
    res_v3 = run_csp_vibrometry(ds.frames, fs=fs, freq_min=2.0, freq_max=20.0, method="v3-csp-raw")
    res_v4 = run_csp_vibrometry(
        ds.frames, fs=fs, freq_min=2.0, freq_max=20.0, method="v4-csp-denoised"
    )
    res_v5 = run_csp_vibrometry(
        ds.frames, fs=fs, freq_min=2.0, freq_max=20.0, method="v5-csp-subbin"
    )

    err_v1 = frequency_absolute_error(res_v1.dominant_frequency_hz, f_gt)
    err_v2 = frequency_absolute_error(res_v2.dominant_frequency_hz, f_gt)
    err_v3 = frequency_absolute_error(res_v3.dominant_frequency_hz, f_gt)
    err_v4 = frequency_absolute_error(res_v4.dominant_frequency_hz, f_gt)
    err_v5 = frequency_absolute_error(res_v5.dominant_frequency_hz, f_gt)

    assert err_v5 < 0.05, f"Expected V5 error < 0.05 Hz, got {err_v5:.4f} Hz"
    assert err_v5 < err_v3, f"Expected V5 ({err_v5:.4f}) to beat V3 ({err_v3:.4f})"
    assert err_v5 < err_v4, f"Expected V5 ({err_v5:.4f}) to beat discrete V4 ({err_v4:.4f})"
    assert err_v5 < err_v1, f"Expected V5 ({err_v5:.4f}) to beat V1 ({err_v1:.4f})"
    assert err_v5 < err_v2, f"Expected V5 ({err_v5:.4f}) to beat V2 ({err_v2:.4f})"
    assert res_v5.peak_snr_db > 15.0


def test_phase_magnification_psnr_beats_v1_linear_evm() -> None:
    """Verify V4/V5 phase magnification achieves significantly higher PSNR than V1 under sensor noise."""
    f_gt = 7.37
    fs = 100.0
    alpha = 15.0
    ds = generate_synthetic_vibration(
        num_frames=96,
        height=64,
        width=64,
        fs=fs,
        frequencies=f_gt,
        amplitudes=0.06,
        alpha=alpha,
        noise_std=3.0,
        seed=99,
    )
    assert ds.gt_magnified_frames is not None

    res_v1 = run_v1_linear_evm(ds.frames, fs=fs, freq_min=3.0, freq_max=15.0, alpha=alpha)
    res_v4 = run_csp_pipeline(
        ds.frames, fs=fs, freq_min=3.0, freq_max=15.0, method="v4-csp-denoised", alpha=alpha
    )
    res_v5 = run_csp_pipeline(
        ds.frames, fs=fs, freq_min=3.0, freq_max=15.0, method="v5-csp-subbin", alpha=alpha
    )

    assert res_v1.magnified_frames is not None
    assert res_v4.magnified_frames is not None
    assert res_v5.magnified_frames is not None

    # Exclude edge transient frames of sosfiltfilt when evaluating steady-state PSNR
    sl = slice(12, -12)
    psnr_v1 = compute_psnr(ds.gt_magnified_frames[sl], res_v1.magnified_frames[sl])
    psnr_v4 = compute_psnr(ds.gt_magnified_frames[sl], res_v4.magnified_frames[sl])
    psnr_v5 = compute_psnr(ds.gt_magnified_frames[sl], res_v5.magnified_frames[sl])

    assert psnr_v4 > psnr_v1 + 3.0, f"Expected V4 PSNR ({psnr_v4:.2f}) > V1 ({psnr_v1:.2f}) + 3 dB"
    assert psnr_v5 > psnr_v1 + 3.0, f"Expected V5 PSNR ({psnr_v5:.2f}) > V1 ({psnr_v1:.2f}) + 3 dB"


def test_color_ycrcb_phase_magnification_and_zero_alpha_roundtrip() -> None:
    """Verify YCrCb color phase magnification preserves chroma and alpha=0 roundtrips cleanly."""
    ds = generate_synthetic_vibration(
        num_frames=48,
        height=48,
        width=48,
        fs=100.0,
        frequencies=8.0,
        amplitudes=0.08,
        alpha=10.0,
        noise_std=0.0,
        channels=3,
        seed=5,
    )
    rec_zero = magnify_video_phase(ds.frames, fs=100.0, freq_min=3.0, freq_max=15.0, alpha=0.0)
    assert rec_zero.shape == ds.frames.shape
    assert compute_psnr(ds.frames, rec_zero) > 110.0

    mag_color = magnify_video_phase(ds.frames, fs=100.0, freq_min=3.0, freq_max=15.0, alpha=10.0)
    assert mag_color.shape == ds.frames.shape
    assert float(np.min(mag_color)) >= 0.0
    assert float(np.max(mag_color)) <= 255.0


def test_cli_analyze_v5_csp_subbin_end_to_end(tmp_path: Path) -> None:
    """Verify CLI analyze with v5-csp-subbin, custom CSP args, JSON report, and video output."""
    f_gt = 7.37
    ds = generate_synthetic_vibration(
        num_frames=128,
        height=64,
        width=64,
        fs=100.0,
        frequencies=f_gt,
        amplitudes=0.06,
        alpha=10.0,
        noise_std=1.0,
        channels=3,
        seed=314,
    )
    npz_path = save_sequence_npz(tmp_path / "input.npz", ds)
    out_dir = tmp_path / "v5_out"

    rc = main(
        [
            "analyze",
            "--input",
            str(npz_path),
            "--fs",
            "100.0",
            "--method",
            "v5-csp-subbin",
            "--freq-min",
            "2.0",
            "--freq-max",
            "20.0",
            "--alpha",
            "10.0",
            "--num-scales",
            "3",
            "--num-orientations",
            "4",
            "--output-dir",
            str(out_dir),
            "--save-video",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["method"] == "v5-csp-subbin"
    assert frequency_absolute_error(report["dominant_frequency_hz"], f_gt) < 0.05
    assert (out_dir / "magnified.avi").exists()
