"""Tests for sliding-window real-time CSP vibrometry and the README demo GIF."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from phase_video_vibrometry.synthetic import generate_synthetic_vibration, save_video
from phase_video_vibrometry.vibrometry import SlidingVibrometryResult, compute_sliding_vibrometry

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
DEMO_GIF_PATH = REPO_ROOT / "docs" / "assets" / "realtime_vibrometry_demo.gif"


def test_sliding_vibrometry_constant_subhz_accuracy() -> None:
    """Sliding-window STFT + parabolic peak must track a steady off-bin tone within 0.08 Hz."""
    fs = 100.0
    num_frames = 256
    f_gt = 14.37  # Deliberately off-bin for W=64 (df = 1.5625 Hz)
    t = np.arange(num_frames, dtype=np.float64) / fs
    rng = np.random.default_rng(42)
    sig = np.sin(2.0 * np.pi * f_gt * t) + 0.03 * rng.standard_normal(num_frames)

    res = compute_sliding_vibrometry(
        temporal_signal=sig,
        fs=fs,
        freq_min=4.0,
        freq_max=30.0,
        window_size=64,
        zero_pad_factor=4,
        use_parabolic_interpolation=True,
    )

    assert isinstance(res, SlidingVibrometryResult)
    assert res.frame_indices.shape == (num_frames,)
    assert res.times_s.shape == (num_frames,)
    assert res.f_realtime_hz.shape == (num_frames,)
    assert res.snr_db.shape == (num_frames,)
    assert res.phase_signal.shape == (num_frames,)
    assert res.spectrum.shape == (num_frames, res.freqs_hz.size)
    assert np.all(res.spectrum >= 0.0) and np.all(res.spectrum <= 1.0 + 1e-9)

    max_err = float(np.max(np.abs(res.f_realtime_hz - f_gt)))
    assert max_err < 0.08, f"Expected max sub-Hz error < 0.08 Hz, got {max_err:.4f} Hz"
    assert float(np.median(res.snr_db)) > 15.0


def test_sliding_vibrometry_tracks_frequency_step_change() -> None:
    """Sliding-window vibrometry must accurately track a step change from f1 to f2."""
    fs = 100.0
    n_half = 160
    f1_gt = 7.37
    f2_gt = 16.83
    t1 = np.arange(n_half, dtype=np.float64) / fs
    t2 = np.arange(n_half, dtype=np.float64) / fs

    # Continuous-phase concatenation at the midpoint
    phase_end = 2.0 * np.pi * f1_gt * (n_half / fs)
    sig = np.concatenate(
        [
            np.sin(2.0 * np.pi * f1_gt * t1),
            np.sin(phase_end + 2.0 * np.pi * f2_gt * t2),
        ]
    )

    res = compute_sliding_vibrometry(
        temporal_signal=sig,
        fs=fs,
        freq_min=3.0,
        freq_max=25.0,
        window_size=64,
        zero_pad_factor=4,
        use_parabolic_interpolation=True,
    )

    # Interior steady regions (away from the step boundary by >= half window)
    err_first = float(np.max(np.abs(res.f_realtime_hz[20:115] - f1_gt)))
    err_second = float(np.max(np.abs(res.f_realtime_hz[205:300] - f2_gt)))
    assert err_first < 0.08, f"First-half tracking error too high: {err_first:.4f} Hz"
    assert err_second < 0.08, f"Second-half tracking error too high: {err_second:.4f} Hz"


def test_sliding_vibrometry_subset_and_validation() -> None:
    """Verify frame_indices subsampling and input validation errors."""
    fs = 100.0
    t = np.arange(128, dtype=np.float64) / fs
    sig = np.cos(2.0 * np.pi * 11.25 * t)
    subset = np.array([0, 32, 64, 96, 127], dtype=np.int64)

    res = compute_sliding_vibrometry(
        temporal_signal=sig,
        fs=fs,
        freq_min=5.0,
        freq_max=25.0,
        window_size=48,
        frame_indices=subset,
    )
    assert np.array_equal(res.frame_indices, subset)
    assert res.f_realtime_hz.shape == (5,)
    assert float(np.max(np.abs(res.f_realtime_hz - 11.25))) < 0.08

    with pytest.raises(ValueError):
        compute_sliding_vibrometry(sig[:4], fs=fs, freq_min=5.0, freq_max=25.0)
    with pytest.raises(ValueError):
        compute_sliding_vibrometry(sig, fs=fs, freq_min=25.0, freq_max=5.0)


def test_generate_realtime_demo_gif_on_synthetic_video(tmp_path: Path) -> None:
    """Verify the GIF generator script produces a valid multi-frame animated GIF end-to-end."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from generate_realtime_demo_gif import generate_realtime_demo_gif

    ds = generate_synthetic_vibration(
        num_frames=48,
        height=48,
        width=64,
        fs=100.0,
        frequencies=11.35,
        amplitudes=0.10,
        alpha=0.0,
        noise_std=0.0,
        seed=7,
    )
    # Save grayscale frames as 3-channel BGR AVI
    frames_bgr = np.repeat(ds.frames[..., None], 3, axis=-1)
    video_path = tmp_path / "synth_test.avi"
    save_video(video_path, frames_bgr, fps=25.0)

    gif_path = tmp_path / "demo_test.gif"
    info = generate_realtime_demo_gif(
        input_video=video_path,
        output_gif=gif_path,
        fs=100.0,
        freq_min=5.0,
        freq_max=25.0,
        alpha=10.0,
        window_size=32,
        num_gif_frames=10,
        gif_fps=10,
        video_label="Synthetic Test",
    )

    assert gif_path.exists()
    assert info["num_frames"] == 10
    assert info["file_size_bytes"] > 10_000
    assert abs(info["realtime_freq_median_hz"] - 11.35) < 0.25

    with Image.open(gif_path) as img:
        assert img.format == "GIF"
        assert getattr(img, "is_animated", False)
        assert getattr(img, "n_frames", 1) == 10
        assert img.size == (info["width_px"], info["height_px"])


def test_committed_realtime_demo_gif_asset_is_valid() -> None:
    """Verify docs/assets/realtime_vibrometry_demo.gif is valid, animated, and web-sized."""
    assert DEMO_GIF_PATH.exists(), f"Missing committed demo GIF: {DEMO_GIF_PATH}"
    size_bytes = DEMO_GIF_PATH.stat().st_size
    assert 500_000 <= size_bytes <= 5_000_000, (
        f"Expected demo GIF size in [0.5 MB, 5.0 MB], got {size_bytes / (1024 * 1024):.2f} MB"
    )

    with Image.open(DEMO_GIF_PATH) as img:
        assert img.format == "GIF"
        assert getattr(img, "is_animated", False)
        n_frames = int(getattr(img, "n_frames", 1))
        width_px, height_px = img.size
        assert 60 <= n_frames <= 90, f"Expected 60-90 frames, got {n_frames}"
        assert 960 <= width_px <= 1120, f"Expected width 960-1120 px, got {width_px}"
        assert height_px >= 400
