"""Generate the side-by-side real-time video vibrometry demo GIF for README.md.

Produces `docs/assets/realtime_vibrometry_demo.gif`:
- Left panel: Real MIT CSAIL `guitar.mp4` (fs = 600.0 Hz) Original vs. V5 CSP
  Phase-Magnified (alpha = 25x) with ROI overlay and live frame/time indicator.
- Right panel: Synchronized real-time frequency readout (Hz & SNR dB), live
  sliding-window Hann STFT spectrum with parabolic sub-bin peak marker, and
  bandpass-filtered ROI phase waveform with moving window & playhead.

100% Classical CV / DSP with NumPy, SciPy, OpenCV, Matplotlib, Pillow (0% AI/ML/DL).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phase_video_vibrometry.dataset import (
    REAL_VIDEO_SPECS_BY_NAME,
    compute_sha256,
    roi_from_fraction,
)
from phase_video_vibrometry.magnify import run_csp_pipeline
from phase_video_vibrometry.synthetic import load_video
from phase_video_vibrometry.vibrometry import compute_sliding_vibrometry

DEFAULT_VIDEO = REPO_ROOT / "data" / "real_videos" / "guitar.mp4"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "assets" / "realtime_vibrometry_demo.gif"


def _bgr_to_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR float/uint8 frame to RGB uint8."""
    arr = np.clip(frame, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _figure_to_rgb_array(fig: plt.Figure) -> np.ndarray:
    """Render a Matplotlib Agg figure directly into an (H, W, 3) uint8 RGB array."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return rgba[:, :, :3].copy()


def generate_realtime_demo_gif(
    input_video: str | Path = DEFAULT_VIDEO,
    output_gif: str | Path = DEFAULT_OUTPUT,
    fs: float = 600.0,
    freq_min: float = 70.0,
    freq_max: float = 125.0,
    alpha: float = 25.0,
    roi_frac: tuple[float, float, float, float] = (0.20, 0.25, 0.60, 0.50),
    max_spatial_dim: int = 320,
    num_scales: int = 2,
    num_orientations: int = 4,
    window_size: int = 96,
    zero_pad_factor: int = 4,
    num_gif_frames: int = 75,
    gif_fps: int = 15,
    palette_colors: int = 96,
    video_label: str = "MIT CSAIL guitar.mp4",
) -> dict[str, Any]:
    """Run V5 CSP vibrometry + phase magnification and render a side-by-side real-time GIF."""
    in_path = Path(input_video)
    out_path = Path(output_gif)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames_bgr, container_fps = load_video(in_path)
    total_frames, orig_h, orig_w = frames_bgr.shape[:3]
    if max_spatial_dim > 0 and max(orig_h, orig_w) > max_spatial_dim:
        scale = float(max_spatial_dim) / float(max(orig_h, orig_w))
        new_w = max(32, int(round(orig_w * scale)) // 2 * 2)
        new_h = max(32, int(round(orig_h * scale)) // 2 * 2)
        frames_bgr = np.stack(
            [cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA) for f in frames_bgr],
            axis=0,
        )

    height, width = frames_bgr.shape[1:3]
    roi = roi_from_fraction(height, width, roi_frac)
    rx, ry, rw, rh = roi

    # 1. Run V5 CSP sub-bin vibrometry + luminance-channel phase magnification
    v5_res = run_csp_pipeline(
        frames=frames_bgr,
        fs=fs,
        freq_min=freq_min,
        freq_max=freq_max,
        method="v5-csp-subbin",
        alpha=alpha,
        num_scales=num_scales,
        num_orientations=num_orientations,
        spatial_sigma=2.0,
        phase_limit=np.pi,
        butter_order=2,
        roi=roi,
    )
    mag_frames = v5_res.magnified_frames if v5_res.magnified_frames is not None else frames_bgr

    # 2. Sample GIF frame indices evenly across the video sequence
    n_out = max(8, min(int(num_gif_frames), total_frames))
    sample_indices = np.linspace(0, total_frames - 1, n_out, dtype=np.int64)

    # 3. Compute sliding-window real-time frequency trace on the V5 ROI phase signal
    sliding = compute_sliding_vibrometry(
        temporal_signal=v5_res.temporal_signal,
        fs=fs,
        freq_min=freq_min,
        freq_max=freq_max,
        window_size=window_size,
        zero_pad_factor=zero_pad_factor,
        use_parabolic_interpolation=True,
        frame_indices=sample_indices,
    )

    # Prepare full time-axis arrays for the waveform subplot
    all_times_ms = np.arange(total_frames, dtype=np.float64) / float(fs) * 1000.0
    phase_sig = v5_res.temporal_signal.astype(np.float64)
    phase_scale = max(float(np.max(np.abs(phase_sig))), 1e-6)
    phase_ylim = phase_scale * 1.25

    # Frequency display limits (with slight margin around passband)
    f_disp_lo = max(0.0, freq_min - 8.0)
    f_disp_hi = min(0.5 * fs, freq_max + 8.0)
    disp_mask = (sliding.freqs_hz >= f_disp_lo) & (sliding.freqs_hz <= f_disp_hi)
    disp_freqs = sliding.freqs_hz[disp_mask]

    # Visual theme (clean dark dashboard that pops on both GitHub light & dark modes)
    bg_fig = "#0d1117"
    bg_panel = "#161b22"
    border_col = "#30363d"
    text_main = "#f0f6fc"
    text_muted = "#8b949e"
    accent_cyan = "#38bdf8"
    accent_amber = "#f59e0b"
    accent_red = "#f43f5e"
    accent_green = "#34d399"

    fig = plt.figure(figsize=(10.4, 5.5), dpi=100, facecolor=bg_fig)
    outer_gs = GridSpec(
        nrows=1,
        ncols=2,
        figure=fig,
        width_ratios=[1.0, 1.18],
        left=0.025,
        right=0.975,
        top=0.90,
        bottom=0.085,
        wspace=0.17,
    )
    left_gs = outer_gs[0, 0].subgridspec(2, 1, hspace=0.22)
    right_gs = outer_gs[0, 1].subgridspec(3, 1, height_ratios=[0.72, 2.05, 1.48], hspace=0.52)

    fig.suptitle(
        f"Phase-Based Video Vibrometry (V5 CSP)  |  {video_label}  (fs = {fs:.0f} Hz, 0% AI)",
        color=text_main,
        fontsize=12.0,
        fontweight="bold",
        y=0.962,
    )

    # Left column: Top = Original video, Bottom = Phase-Magnified video
    ax_orig = fig.add_subplot(left_gs[0, 0])
    ax_mag = fig.add_subplot(left_gs[1, 0])

    # Right column: Top = Digital Readout Banner, Middle = Live Spectrum, Bottom = Phase Trace
    ax_banner = fig.add_subplot(right_gs[0, 0])
    ax_spec = fig.add_subplot(right_gs[1, 0])
    ax_wave = fig.add_subplot(right_gs[2, 0])

    # Initialize video axes
    init_orig = _bgr_to_rgb_uint8(frames_bgr[0])
    init_mag = _bgr_to_rgb_uint8(mag_frames[0])

    im_orig = ax_orig.imshow(init_orig)
    ax_orig.set_title(
        f"Original Video (container {container_fps:.2f} fps -> true fs = {fs:.0f} Hz)",
        color=text_main,
        fontsize=9.2,
        fontweight="bold",
        pad=4,
    )
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])
    for spine in ax_orig.spines.values():
        spine.set_edgecolor(border_col)
        spine.set_linewidth(1.0)
    ax_orig.add_patch(
        patches.Rectangle(
            (rx, ry),
            rw,
            rh,
            linewidth=1.5,
            edgecolor=accent_cyan,
            linestyle="--",
            facecolor="none",
        )
    )
    ax_orig.text(
        rx + 4,
        max(ry - 6, 10),
        "ROI",
        color=accent_cyan,
        fontsize=7.8,
        fontweight="bold",
        bbox={"facecolor": bg_fig, "alpha": 0.72, "edgecolor": "none", "pad": 1.2},
    )
    txt_frame = ax_orig.text(
        0.02,
        0.05,
        "",
        transform=ax_orig.transAxes,
        color=text_main,
        fontsize=8.2,
        fontfamily="monospace",
        bbox={"facecolor": bg_fig, "alpha": 0.78, "edgecolor": border_col, "pad": 2.2},
    )

    im_mag = ax_mag.imshow(init_mag)
    ax_mag.set_title(
        f"V5 CSP Phase-Magnified (alpha = {alpha:.0f}x, passband {freq_min:.0f}-{freq_max:.0f} Hz)",
        color=accent_green,
        fontsize=9.2,
        fontweight="bold",
        pad=4,
    )
    ax_mag.set_xticks([])
    ax_mag.set_yticks([])
    for spine in ax_mag.spines.values():
        spine.set_edgecolor(accent_green)
        spine.set_linewidth(1.0)
    ax_mag.add_patch(
        patches.Rectangle(
            (rx, ry),
            rw,
            rh,
            linewidth=1.5,
            edgecolor=accent_green,
            linestyle="--",
            facecolor="none",
        )
    )

    # Initialize Digital Readout Banner
    ax_banner.set_facecolor(bg_panel)
    ax_banner.set_xticks([])
    ax_banner.set_yticks([])
    for spine in ax_banner.spines.values():
        spine.set_edgecolor(accent_cyan)
        spine.set_linewidth(1.4)
    ax_banner.text(
        0.03,
        0.72,
        "REAL-TIME FREQUENCY (V5 PARABOLIC)",
        transform=ax_banner.transAxes,
        color=text_muted,
        fontsize=7.5,
        fontweight="bold",
    )
    txt_freq_val = ax_banner.text(
        0.03,
        0.16,
        "",
        transform=ax_banner.transAxes,
        color=accent_cyan,
        fontsize=17.5,
        fontweight="bold",
        fontfamily="monospace",
    )
    ax_banner.text(
        0.64,
        0.72,
        "INSTANT SNR",
        transform=ax_banner.transAxes,
        color=text_muted,
        fontsize=7.5,
        fontweight="bold",
    )
    txt_snr_val = ax_banner.text(
        0.64,
        0.16,
        "",
        transform=ax_banner.transAxes,
        color=accent_amber,
        fontsize=16.5,
        fontweight="bold",
        fontfamily="monospace",
    )

    # Initialize Live Sliding-Window Spectrum subplot
    ax_spec.set_facecolor(bg_panel)
    ax_spec.axvspan(freq_min, freq_max, color=accent_cyan, alpha=0.07, label="Passband")
    (spec_line,) = ax_spec.plot(
        disp_freqs, np.zeros_like(disp_freqs), color=accent_cyan, linewidth=1.8
    )
    spec_fill = ax_spec.fill_between(
        disp_freqs, 0.0, np.zeros_like(disp_freqs), color=accent_cyan, alpha=0.18
    )
    peak_vline = ax_spec.axvline(freq_min, color=accent_red, linestyle="--", linewidth=1.3)
    (peak_dot,) = ax_spec.plot([freq_min], [1.0], "o", color=accent_red, markersize=6.5, zorder=5)
    txt_peak = ax_spec.text(
        freq_min,
        0.86,
        "",
        color=text_main,
        fontsize=8.5,
        fontweight="bold",
        fontfamily="monospace",
        bbox={"facecolor": "#2a121b", "edgecolor": accent_red, "alpha": 0.9, "pad": 2.0},
    )

    # Optional subtle physical reference notes for guitar E2/A2 when in range
    if freq_min <= 82.4 <= freq_max:
        ax_spec.axvline(82.4, color=text_muted, linestyle=":", linewidth=0.9, alpha=0.6)
        ax_spec.text(82.8, 0.06, "E2 82.4", color=text_muted, fontsize=7.0)
    if freq_min <= 110.0 <= freq_max:
        ax_spec.axvline(110.0, color=text_muted, linestyle=":", linewidth=0.9, alpha=0.6)
        ax_spec.text(110.5, 0.06, "A2 110", color=text_muted, fontsize=7.0)

    ax_spec.set_xlim(f_disp_lo, f_disp_hi)
    ax_spec.set_ylim(0.0, 1.15)
    ax_spec.set_title(
        f"Live Sliding-Window Spectrum (W = {sliding.window_size} frames = "
        f"{sliding.window_size / fs * 1000.0:.0f} ms, Hann + Parabolic)",
        color=text_main,
        fontsize=8.8,
        fontweight="bold",
        pad=4,
    )
    ax_spec.set_xlabel("Frequency (Hz)", color=text_muted, fontsize=8.0, labelpad=2)
    ax_spec.set_ylabel("Norm. |FFT|", color=text_muted, fontsize=8.0)
    ax_spec.tick_params(colors=text_muted, labelsize=7.8)
    ax_spec.grid(True, color=border_col, linestyle="-", linewidth=0.5, alpha=0.6)
    for spine in ax_spec.spines.values():
        spine.set_edgecolor(border_col)

    # Initialize Live Phase Waveform subplot
    ax_wave.set_facecolor(bg_panel)
    ax_wave.plot(all_times_ms, phase_sig, color=accent_green, linewidth=1.2, alpha=0.9)
    half_w = sliding.window_size // 2
    max_start = total_frames - sliding.window_size
    win_patch = patches.Rectangle(
        (0.0, -phase_ylim),
        sliding.window_size / float(fs) * 1000.0,
        2.0 * phase_ylim,
        facecolor=accent_cyan,
        alpha=0.14,
        edgecolor=accent_cyan,
        linewidth=0.7,
        linestyle=":",
    )
    ax_wave.add_patch(win_patch)
    wave_vline = ax_wave.axvline(0.0, color=accent_red, linewidth=1.5, zorder=4)
    (wave_dot,) = ax_wave.plot([0.0], [phase_sig[0]], "o", color=accent_red, markersize=5.5, zorder=5)
    ax_wave.set_xlim(float(all_times_ms[0]), float(all_times_ms[-1]))
    ax_wave.set_ylim(-phase_ylim, phase_ylim)
    ax_wave.set_title(
        "Bandpass-Filtered ROI Phase Signal (A^2-Weighted) & Active STFT Window",
        color=text_main,
        fontsize=8.8,
        fontweight="bold",
        pad=4,
    )
    ax_wave.set_xlabel("Real Time t (ms)", color=text_muted, fontsize=8.0, labelpad=2)
    ax_wave.set_ylabel("Phase (rad)", color=text_muted, fontsize=8.0)
    ax_wave.tick_params(colors=text_muted, labelsize=7.8)
    ax_wave.grid(True, color=border_col, linestyle="-", linewidth=0.5, alpha=0.6)
    for spine in ax_wave.spines.values():
        spine.set_edgecolor(border_col)

    # Render each synchronized frame and quantize against a shared global adaptive palette
    # (enables Pillow LZW inter-frame delta compression for compact, web-ready GIF size)
    pil_frames: list[Image.Image] = []
    palette_ref: Image.Image | None = None
    for i, frame_idx in enumerate(sample_indices):
        t_idx = int(frame_idx)
        t_ms = float(sliding.times_s[i]) * 1000.0
        f_now = float(sliding.f_realtime_hz[i])
        snr_now = float(sliding.snr_db[i])
        spec_now = sliding.spectrum[i, disp_mask]

        im_orig.set_data(_bgr_to_rgb_uint8(frames_bgr[t_idx]))
        im_mag.set_data(_bgr_to_rgb_uint8(mag_frames[t_idx]))
        txt_frame.set_text(f"Frame {t_idx + 1:03d}/{total_frames} | t = {t_ms:5.1f} ms")

        txt_freq_val.set_text(f"{f_now:6.2f} Hz")
        txt_snr_val.set_text(f"{snr_now:5.1f} dB")

        spec_line.set_ydata(spec_now)
        spec_fill.remove()
        spec_fill = ax_spec.fill_between(disp_freqs, 0.0, spec_now, color=accent_cyan, alpha=0.18)
        peak_vline.set_xdata([f_now, f_now])
        peak_dot.set_data([f_now], [1.0])

        # Position peak label neatly without clipping outside the axes
        if f_now > (f_disp_lo + 0.65 * (f_disp_hi - f_disp_lo)):
            txt_peak.set_position((f_now - 2.2, 0.87))
            txt_peak.set_ha("right")
        else:
            txt_peak.set_position((f_now + 2.2, 0.87))
            txt_peak.set_ha("left")
        txt_peak.set_text(f"{f_now:.2f} Hz")

        win_start = int(np.clip(t_idx - half_w, 0, max_start))
        win_patch.set_x(win_start / float(fs) * 1000.0)
        wave_vline.set_xdata([t_ms, t_ms])
        wave_dot.set_data([t_ms], [float(phase_sig[t_idx])])

        rgb = _figure_to_rgb_array(fig)
        rgb_img = Image.fromarray(rgb, mode="RGB")
        if palette_ref is None:
            palette_ref = rgb_img.quantize(
                colors=int(palette_colors),
                method=Image.Quantize.MEDIANCUT,
                dither=Image.Dither.NONE,
            )
            pil_frames.append(palette_ref)
        else:
            pil_frames.append(rgb_img.quantize(palette=palette_ref, dither=Image.Dither.NONE))

    plt.close(fig)

    duration_ms = max(20, int(round(1000.0 / float(gif_fps))))
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )

    size_bytes = out_path.stat().st_size
    sha256 = compute_sha256(out_path)
    width_px, height_px = pil_frames[0].size

    return {
        "output_path": str(out_path),
        "width_px": width_px,
        "height_px": height_px,
        "num_frames": len(pil_frames),
        "gif_fps": gif_fps,
        "duration_ms": duration_ms,
        "file_size_bytes": size_bytes,
        "sha256": sha256,
        "global_frequency_hz": float(v5_res.dominant_frequency_hz),
        "global_snr_db": float(v5_res.peak_snr_db),
        "realtime_freq_min_hz": float(np.min(sliding.f_realtime_hz)),
        "realtime_freq_median_hz": float(np.median(sliding.f_realtime_hz)),
        "realtime_freq_max_hz": float(np.max(sliding.f_realtime_hz)),
        "realtime_snr_min_db": float(np.min(sliding.snr_db)),
        "realtime_snr_median_db": float(np.median(sliding.snr_db)),
        "realtime_snr_max_db": float(np.max(sliding.snr_db)),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating the real-time vibrometry demo GIF."""
    spec = REAL_VIDEO_SPECS_BY_NAME["guitar"]
    parser = argparse.ArgumentParser(
        description="Generate side-by-side real-time video vibrometry demo GIF."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_VIDEO, help="Input video path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output GIF path.")
    parser.add_argument("--fs", type=float, default=spec.fs_hz, help="True sampling rate (Hz).")
    parser.add_argument("--freq-min", type=float, default=spec.freq_min, help="Min band (Hz).")
    parser.add_argument("--freq-max", type=float, default=spec.freq_max, help="Max band (Hz).")
    parser.add_argument("--alpha", type=float, default=spec.alpha_magnify, help="Magnification.")
    parser.add_argument("--window-size", type=int, default=96, help="Sliding STFT window (frames).")
    parser.add_argument("--num-frames", type=int, default=75, help="Number of frames in GIF.")
    parser.add_argument("--fps", type=int, default=15, help="Playback FPS of GIF.")
    args = parser.parse_args(argv)

    info = generate_realtime_demo_gif(
        input_video=args.input,
        output_gif=args.output,
        fs=args.fs,
        freq_min=args.freq_min,
        freq_max=args.freq_max,
        alpha=args.alpha,
        roi_frac=spec.roi_frac,
        window_size=args.window_size,
        num_gif_frames=args.num_frames,
        gif_fps=args.fps,
    )
    print(f"[OK] Generated {info['output_path']}")
    print(
        f"     Dimensions : {info['width_px']}x{info['height_px']} px, "
        f"{info['num_frames']} frames @ {info['gif_fps']} fps"
    )
    print(
        f"     File size  : {info['file_size_bytes']:,} bytes "
        f"({info['file_size_bytes'] / (1024 * 1024):.2f} MB)"
    )
    print(f"     SHA-256    : {info['sha256']}")
    print(
        f"     Real-time f: {info['realtime_freq_min_hz']:.2f} - {info['realtime_freq_max_hz']:.2f} Hz "
        f"(median {info['realtime_freq_median_hz']:.2f} Hz, global {info['global_frequency_hz']:.4f} Hz)"
    )
    print(
        f"     Instant SNR: {info['realtime_snr_min_db']:.1f} - {info['realtime_snr_max_db']:.1f} dB "
        f"(median {info['realtime_snr_median_db']:.1f} dB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
