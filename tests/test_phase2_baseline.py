"""Phase 2 tests: analytical sub-pixel synthetic generator, metrics, baselines V1 & V2, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from phase_video_vibrometry.baseline import run_v1_linear_evm, run_v2_sparse_lk
from phase_video_vibrometry.cli import main
from phase_video_vibrometry.metrics import (
    compute_psnr,
    compute_ssim,
    frequency_absolute_error,
    relative_frequency_error,
    runtime_ms_per_frame,
    spectral_peak_snr,
)
from phase_video_vibrometry.synthetic import (
    fourier_shift_2d,
    generate_synthetic_vibration,
    load_sequence_npz,
    load_video,
    save_sequence_npz,
    save_video,
)


def test_synthetic_generator_exact_subpixel_and_gt_magnified() -> None:
    """Verify exact Fourier shift accuracy, multi-frequency support, and GT magnified sequence."""
    ds = generate_synthetic_vibration(
        num_frames=64,
        height=64,
        width=64,
        fs=100.0,
        frequencies=(6.25, 18.75),
        amplitudes=(0.08, 0.04),
        alpha=10.0,
        noise_std=0.0,
        channels=1,
        dtype="float32",
        seed=123,
    )
    assert ds.frames.shape == (64, 64, 64)
    assert ds.frames.dtype == np.float32
    assert ds.gt_magnified_frames is not None
    assert ds.gt_magnified_frames.shape == (64, 64, 64)

    # Frame 0 has delta(0) = 0 so frames[0] and gt_magnified_frames[0] must be identical
    np.testing.assert_allclose(ds.frames[0], ds.gt_magnified_frames[0], atol=1e-5)

    # Shifting frames[0] by exact (1 + alpha) * dx[t] must match gt_magnified_frames[t]
    t_idx = 11
    expected = fourier_shift_2d(
        ds.frames[0],
        dx=(1.0 + ds.alpha) * ds.displacement_x[t_idx],
        dy=(1.0 + ds.alpha) * ds.displacement_y[t_idx],
    )
    np.testing.assert_allclose(ds.gt_magnified_frames[t_idx], expected, atol=1e-4)


def test_synthetic_io_npz_and_video_roundtrip(tmp_path: Path) -> None:
    """Verify .npz and .avi save/load roundtrips for both grayscale and color sequences."""
    ds = generate_synthetic_vibration(
        num_frames=32,
        height=48,
        width=64,
        fs=600.0,
        frequencies=82.4,
        amplitudes=0.12,
        alpha=8.0,
        channels=3,
        dtype="uint8",
        seed=7,
    )
    assert ds.frames.shape == (32, 48, 64, 3)
    assert ds.frames.dtype == np.uint8

    npz_path = save_sequence_npz(tmp_path / "seq.npz", ds)
    loaded = load_sequence_npz(npz_path)
    assert loaded["frames"].shape == ds.frames.shape
    assert loaded["fs"] == pytest.approx(600.0)
    assert loaded["metadata"]["frequencies_hz"] == [82.4]

    avi_path = save_video(tmp_path / "seq.avi", ds.frames, fps=29.97)
    vid_frames, container_fps = load_video(avi_path)
    assert vid_frames.shape == (32, 48, 64, 3)
    assert container_fps == pytest.approx(29.97, abs=0.1)


def test_metrics_functions() -> None:
    """Verify frequency error, spectral SNR, PSNR, SSIM, and runtime metrics."""
    assert frequency_absolute_error(7.42, 7.37) == pytest.approx(0.05)
    assert relative_frequency_error(10.5, 10.0) == pytest.approx(5.0)
    assert runtime_ms_per_frame(0.5, 100) == pytest.approx(5.0)

    freqs = np.linspace(0.0, 50.0, 65)
    mag = np.full_like(freqs, 0.1)
    mag[10] = 10.0  # Strong peak at bin 10
    snr = spectral_peak_snr(freqs, mag, freq_min=1.0, freq_max=40.0)
    assert snr > 35.0

    img = np.linspace(20.0, 220.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    assert compute_psnr(img, img) == float("inf")
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-6)
    noisy = np.clip(img + 5.0, 0.0, 255.0)
    assert 30.0 < compute_psnr(img, noisy) < 40.0
    assert 0.9 < compute_ssim(img, noisy) < 1.0


def test_v1_linear_evm_baseline_vibrometry_and_magnification() -> None:
    """Verify V1 detects vibration frequency and produces magnified frames."""
    # Exact FFT bin frequency: 10 * 100 / 128 = 7.8125 Hz
    f_gt = 10.0 * 100.0 / 128.0
    ds = generate_synthetic_vibration(
        num_frames=128,
        height=64,
        width=64,
        fs=100.0,
        frequencies=f_gt,
        amplitudes=0.15,
        alpha=10.0,
        noise_std=0.0,
        seed=11,
    )
    res = run_v1_linear_evm(
        frames=ds.frames,
        fs=ds.fs,
        freq_min=2.0,
        freq_max=20.0,
        alpha=10.0,
    )
    assert res.method == "v1-linear"
    assert frequency_absolute_error(res.dominant_frequency_hz, f_gt) < 0.8
    assert res.peak_snr_db > 15.0
    assert res.magnified_frames is not None
    assert res.magnified_frames.shape == ds.frames.shape
    assert res.runtime_ms_per_frame > 0.0


def test_v2_sparse_lk_baseline_vibrometry() -> None:
    """Verify V2 Sparse LK optical flow estimates frequency on sub-pixel motion."""
    f_gt = 10.0 * 100.0 / 128.0  # 7.8125 Hz
    ds = generate_synthetic_vibration(
        num_frames=128,
        height=64,
        width=64,
        fs=100.0,
        frequencies=f_gt,
        amplitudes=0.25,
        alpha=0.0,
        noise_std=0.0,
        seed=19,
    )
    res = run_v2_sparse_lk(
        frames=ds.frames,
        fs=ds.fs,
        freq_min=2.0,
        freq_max=20.0,
    )
    assert res.method == "v2-lk"
    assert res.details["num_features"] > 0
    assert frequency_absolute_error(res.dominant_frequency_hz, f_gt) < 0.8
    assert res.peak_snr_db > 10.0
    assert res.magnified_frames is None


def test_cli_generate_synthetic_and_analyze_with_fs_override(tmp_path: Path) -> None:
    """Verify CLI generate-synthetic and analyze --fs override (critical for high-speed videos)."""
    synth_dir = tmp_path / "synth"
    rc_gen = main(
        [
            "generate-synthetic",
            "--output-dir",
            str(synth_dir),
            "--num-frames",
            "64",
            "--height",
            "48",
            "--width",
            "48",
            "--fs",
            "600.0",
            "--freq",
            "75.0",
            "--amplitude",
            "0.15",
            "--alpha",
            "8.0",
            "--save-video",
        ]
    )
    assert rc_gen == 0
    assert (synth_dir / "synthetic_sequence.npz").exists()
    assert (synth_dir / "synthetic_input.avi").exists()

    # Analyze the .avi file (whose container FPS was capped at 60 fps) using --fs 600.0 override
    out_dir = tmp_path / "analyze_out"
    rc_an = main(
        [
            "analyze",
            "--input",
            str(synth_dir / "synthetic_input.avi"),
            "--fs",
            "600.0",
            "--method",
            "v1-linear",
            "--freq-min",
            "20.0",
            "--freq-max",
            "150.0",
            "--alpha",
            "5.0",
            "--output-dir",
            str(out_dir),
            "--save-video",
        ]
    )
    assert rc_an == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["fs_hz"] == pytest.approx(600.0)
    assert frequency_absolute_error(report["dominant_frequency_hz"], 75.0) < 10.0
    assert (out_dir / "magnified.avi").exists()
