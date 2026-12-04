"""Generate the 4 deterministic Phase 5 verification visual assets in docs/assets/.

Outputs:
1. docs/assets/csp_filterbank_and_reconstruction.png
2. docs/assets/synthetic_ablation_vibrometry.png
3. docs/assets/real_videos_vibrometry_spectra.png
4. docs/assets/motion_magnification_kymographs.png

100% Classical CV / DSP with NumPy, SciPy, OpenCV, Matplotlib (0% AI/ML/DL).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phase_video_vibrometry.baseline import run_v1_linear_evm
from phase_video_vibrometry.dataset import REAL_VIDEO_SPECS, compute_sha256, roi_from_fraction
from phase_video_vibrometry.eval import preprocess_real_video_roi
from phase_video_vibrometry.magnify import magnify_video_phase, run_csp_pipeline
from phase_video_vibrometry.metrics import compute_psnr, frequency_absolute_error
from phase_video_vibrometry.pyramid_csp import (
    build_csp_filter_bank,
    decompose_csp,
    reconstruct_csp,
)
from phase_video_vibrometry.synthetic import (
    create_bandlimited_texture,
    generate_synthetic_vibration,
    load_video,
)
from phase_video_vibrometry.vibrometry import run_csp_vibrometry

ASSETS_DIR = REPO_ROOT / "docs" / "assets"
BENCHMARKS_DIR = REPO_ROOT / "docs" / "benchmarks"
REAL_VIDEOS_DIR = REPO_ROOT / "data" / "real_videos"


def generate_asset_1_csp_filterbank_and_pr() -> Path:
    """Asset 1: 2D CSP frequency filter bank, subband amplitude/phase, and PR error map."""
    fb = build_csp_filter_bank(height=128, width=128, num_scales=3, num_orientations=4)
    img = create_bandlimited_texture(height=128, width=128, channels=1, seed=42)
    decomp = decompose_csp(img, filter_bank=fb)
    rec = reconstruct_csp(decomp)
    err_map = np.abs(rec - img)
    max_err = float(np.max(err_map))
    rmse = float(np.sqrt(np.mean(err_map**2)))
    psnr = compute_psnr(img, rec)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), dpi=160)
    fig.suptitle(
        "2D Complex Steerable Pyramid (CSP) Filter Bank & Perfect Reconstruction (alpha = 0)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Row 0: 4 oriented half-plane masks at scale k=0
    for m in range(4):
        mask_shifted = np.fft.fftshift(fb.band_filters[0, m])
        ax = axes[0, m]
        im = ax.imshow(mask_shifted, cmap="inferno", extent=[-1, 1, -1, 1], origin="lower")
        ax.set_title(f"Scale k=0, Orient m={m} ({m * 45} deg)", fontsize=9.5)
        ax.set_xlabel("u (norm. freq)", fontsize=8)
        if m == 0:
            ax.set_ylabel("v (norm. freq)", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 1: radial energy sum, subband amplitude, subband phase, PR error map
    radial_sum = np.fft.fftshift(
        fb.highpass**2 + np.sum(fb.radial_bands**2, axis=0) + fb.lowpass**2
    )
    im0 = axes[1, 0].imshow(
        radial_sum, cmap="viridis", vmin=0.999999, vmax=1.000001, extent=[-1, 1, -1, 1], origin="lower"
    )
    axes[1, 0].set_title(
        f"Radial Energy Sum\n(max dev = {np.max(np.abs(radial_sum - 1.0)):.1e})", fontsize=9
    )
    axes[1, 0].set_xlabel("u", fontsize=8)
    axes[1, 0].set_ylabel("v", fontsize=8)
    fig.colorbar(im0, ax=axes[1, 0], fraction=0.046, pad=0.04)

    sub00 = decomp.subbands[0][0]
    im1 = axes[1, 1].imshow(np.abs(sub00), cmap="magma")
    axes[1, 1].set_title("Subband |S_{0,0}(x,y)| Amplitude", fontsize=9)
    axes[1, 1].axis("off")
    fig.colorbar(im1, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im2 = axes[1, 2].imshow(np.angle(sub00), cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[1, 2].set_title("Subband arg(S_{0,0}) Phase (rad)", fontsize=9)
    axes[1, 2].axis("off")
    fig.colorbar(im2, ax=axes[1, 2], fraction=0.046, pad=0.04)

    im3 = axes[1, 3].imshow(err_map, cmap="cividis")
    axes[1, 3].set_title(
        f"PR Error |I_rec - I|\nMax={max_err:.2e}, RMSE={rmse:.2e}\nPSNR={psnr:.1f} dB",
        fontsize=8.8,
    )
    axes[1, 3].axis("off")
    fig.colorbar(im3, ax=axes[1, 3], fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = ASSETS_DIR / "csp_filterbank_and_reconstruction.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_asset_2_synthetic_ablation() -> Path:
    """Asset 2: V1-V5 zoomed off-bin spectrum, aggregate ablation bars, and X-T kymographs."""
    summary = json.loads((BENCHMARKS_DIR / "eval_summary.json").read_text(encoding="utf-8"))
    by_method = summary["synthetic_summary_by_method"]

    # Scenario s4 (7.37 Hz, 0.05 px, noise=2.0) for zoomed spectrum comparison
    f_gt = 7.37
    ds_spec = generate_synthetic_vibration(
        num_frames=128,
        height=64,
        width=64,
        fs=100.0,
        frequencies=f_gt,
        amplitudes=0.05,
        alpha=10.0,
        noise_std=2.0,
        seed=104,
    )
    res_v1 = run_v1_linear_evm(ds_spec.frames, 100.0, 2.0, 20.0, alpha=0.0)
    res_v3 = run_csp_vibrometry(ds_spec.frames, 100.0, 2.0, 20.0, method="v3-csp-raw")
    res_v5 = run_csp_vibrometry(ds_spec.frames, 100.0, 2.0, 20.0, method="v5-csp-subbin")

    # Scenario s5 (7.37 Hz, 0.05 px, noise=4.0, alpha=20) for kymograph magnification comparison
    ds_mag = generate_synthetic_vibration(
        num_frames=128,
        height=64,
        width=64,
        fs=100.0,
        frequencies=f_gt,
        amplitudes=0.05,
        alpha=20.0,
        noise_std=4.0,
        seed=105,
    )
    assert ds_mag.gt_magnified_frames is not None
    mag_v1 = run_v1_linear_evm(ds_mag.frames, 100.0, 2.0, 20.0, alpha=20.0)
    mag_v5 = run_csp_pipeline(
        ds_mag.frames, 100.0, 2.0, 20.0, method="v5-csp-subbin", alpha=20.0
    )
    assert mag_v1.magnified_frames is not None and mag_v5.magnified_frames is not None

    sl = slice(12, -12)
    psnr_v1 = compute_psnr(ds_mag.gt_magnified_frames[sl], mag_v1.magnified_frames[sl])
    psnr_v5 = compute_psnr(ds_mag.gt_magnified_frames[sl], mag_v5.magnified_frames[sl])

    fig = plt.figure(figsize=(14.5, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)
    fig.suptitle(
        "Synthetic Sub-Pixel Benchmark: V1-V5 Ablation, Sub-bin Peak Accuracy & Motion Magnification",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Top-left (span 1.5 -> col 0): Zoomed spectrum around 7.37 Hz
    ax_sp = fig.add_subplot(gs[0, 0])
    for label, res, color, ls in [
        ("V1 Linear EVM", res_v1, "#d62728", "--"),
        ("V3 CSP Raw", res_v3, "#ff7f0e", "-."),
        ("V5 CSP Sub-bin", res_v5, "#1f77b4", "-"),
    ]:
        norm_mag = res.spectrum_mag / (np.max(res.spectrum_mag) + 1e-12)
        ax_sp.plot(res.freqs_hz, norm_mag, label=label, color=color, linestyle=ls, linewidth=1.8, marker="o", markersize=3.5)

    ax_sp.axvline(f_gt, color="#2ca02c", linestyle=":", linewidth=2.2, label=f"GT f={f_gt:.2f} Hz")
    ax_sp.axvline(
        res_v5.dominant_frequency_hz,
        color="#1f77b4",
        linestyle="-",
        alpha=0.55,
        linewidth=1.5,
        label=f"V5 f_hat={res_v5.dominant_frequency_hz:.4f} Hz",
    )
    ax_sp.set_xlim(4.0, 11.0)
    ax_sp.set_ylim(-0.02, 1.12)
    ax_sp.set_title(
        f"Zoomed Spectrum (A0=0.05 px, sigma=2 DN)\nV5 err={frequency_absolute_error(res_v5.dominant_frequency_hz, f_gt):.4f} Hz vs bin df=0.781 Hz",
        fontsize=9.5,
    )
    ax_sp.set_xlabel("Frequency (Hz)", fontsize=9)
    ax_sp.set_ylabel("Normalized |X(f)|", fontsize=9)
    ax_sp.grid(True, alpha=0.3)
    ax_sp.legend(fontsize=7.5, loc="upper right")

    # Top-middle: Mean MAE bar chart (V1-V5)
    ax_mae = fig.add_subplot(gs[0, 1])
    methods = ["v1-linear", "v2-lk", "v3-csp-raw", "v4-csp-denoised", "v5-csp-subbin"]
    labels = ["V1\nLinear", "V2\nLK Flow", "V3\nCSP Raw", "V4\nCSP Den", "V5\nFull Sub"]
    maes = [by_method[m]["mean_abs_err_hz"] for m in methods]
    colors_bar = ["#d62728", "#9467bd", "#ff7f0e", "#17becf", "#2ca02c"]
    bars = ax_mae.bar(labels, maes, color=colors_bar, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, maes, strict=True):
        ax_mae.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.008,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_mae.set_title("Mean Frequency MAE (Hz) Across 7 Scenarios\n(Lower is Better)", fontsize=9.5)
    ax_mae.set_ylabel("Mean |f_hat - f_gt| (Hz)", fontsize=9)
    ax_mae.set_ylim(0, max(maes) * 1.22)
    ax_mae.grid(True, axis="y", alpha=0.3)

    # Top-right: Mean Magnified PSNR (dB) bar chart (V1, V3, V4, V5)
    ax_psnr = fig.add_subplot(gs[0, 2])
    mag_methods = ["v1-linear", "v3-csp-raw", "v4-csp-denoised", "v5-csp-subbin"]
    mag_labels = ["V1\nLinear", "V3\nCSP Raw", "V4\nCSP Den", "V5\nFull Sub"]
    psnrs = [by_method[m]["mean_mag_psnr_db"] for m in mag_methods]
    bars_p = ax_psnr.bar(
        mag_labels,
        psnrs,
        color=["#d62728", "#ff7f0e", "#17becf", "#2ca02c"],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, val in zip(bars_p, psnrs, strict=True):
        ax_psnr.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.6,
            f"{val:.2f} dB",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_psnr.set_title("Mean Magnified Motion PSNR (dB)\n(Higher is Better)", fontsize=9.5)
    ax_psnr.set_ylabel("PSNR vs Analytical GT (dB)", fontsize=9)
    ax_psnr.set_ylim(0, max(psnrs) * 1.18)
    ax_psnr.grid(True, axis="y", alpha=0.3)

    # Bottom row: X-T Kymographs (row y=32 across steady-state frames)
    row_y = 32
    kymo_gt = ds_mag.gt_magnified_frames[sl, row_y, :].T
    kymo_v1 = mag_v1.magnified_frames[sl, row_y, :].T
    kymo_v5 = mag_v5.magnified_frames[sl, row_y, :].T

    for idx, (title, kymo) in enumerate(
        [
            ("Ground-Truth Magnified X-T (alpha=20, clean)", kymo_gt),
            (f"V1 Linear EVM X-T (sigma=4 DN, PSNR={psnr_v1:.2f} dB)", kymo_v1),
            (f"V5 Phase CSP X-T (sigma=4 DN, PSNR={psnr_v5:.2f} dB)", kymo_v5),
        ]
    ):
        ax_k = fig.add_subplot(gs[1, idx])
        ax_k.imshow(kymo, cmap="gray", aspect="auto", vmin=0, vmax=255)
        ax_k.set_title(title, fontsize=9.5)
        ax_k.set_xlabel("Frame index (t)", fontsize=8.5)
        if idx == 0:
            ax_k.set_ylabel("Spatial x (px)", fontsize=8.5)

    out_path = ASSETS_DIR / "synthetic_ablation_vibrometry.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_asset_3_real_videos_spectra() -> Path:
    """Asset 3: 4-panel vibrometry overview on the 4 real MIT CSAIL videos."""
    fig, axes = plt.subplots(4, 3, figsize=(14.5, 11.8), dpi=160)
    fig.suptitle(
        "Real-World MIT CSAIL Videos: Non-Contact Sub-Hz Vibrometry (V5 Full CSP Pipeline)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    for row_idx, spec in enumerate(REAL_VIDEO_SPECS):
        video_path = REAL_VIDEOS_DIR / spec.filename
        frames_bgr, container_fps = load_video(video_path, as_gray=False)
        frames_gray = np.stack(
            [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr], axis=0
        )
        _, height, width = frames_gray.shape
        roi_px = roi_from_fraction(height, width, spec.roi_frac)
        proc = preprocess_real_video_roi(frames_gray, roi_px=roi_px, max_frames=300, max_spatial_dim=160)

        res = run_csp_vibrometry(
            proc,
            fs=spec.fs_hz,
            freq_min=spec.freq_min,
            freq_max=spec.freq_max,
            method="v5-csp-subbin",
            num_scales=3,
            num_orientations=4,
        )

        # Col 0: Reference frame + ROI box
        ax0 = axes[row_idx, 0]
        frame0_rgb = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2RGB)
        ax0.imshow(frame0_rgb)
        x, y, w, h = roi_px
        rect = patches.Rectangle(
            (x, y), w, h, linewidth=2.0, edgecolor="#00ff88", facecolor="none"
        )
        ax0.add_patch(rect)
        ax0.set_title(
            f"{spec.filename} ({width}x{height})\nfs={spec.fs_hz:.0f} Hz (container {container_fps:.2f} fps)",
            fontsize=9.2,
        )
        ax0.axis("off")

        # Col 1: Filtered temporal phase waveform
        ax1 = axes[row_idx, 1]
        t_axis = np.arange(res.temporal_signal.size) / spec.fs_hz
        ax1.plot(t_axis, res.temporal_signal, color="#1f77b4", linewidth=1.2)
        ax1.set_title(
            f"Filtered Phase Signal (Band {spec.freq_min}-{spec.freq_max} Hz)",
            fontsize=9.2,
        )
        ax1.set_xlabel("Time (s)", fontsize=8.5)
        ax1.set_ylabel("Phase (rad)", fontsize=8.5)
        ax1.grid(True, alpha=0.3)

        # Col 2: Frequency spectrum + peak annotation
        ax2 = axes[row_idx, 2]
        mask_plot = (res.freqs_hz >= max(0.0, spec.freq_min * 0.5)) & (
            res.freqs_hz <= min(spec.fs_hz * 0.5, spec.freq_max * 1.4)
        )
        ax2.plot(res.freqs_hz[mask_plot], res.spectrum_mag[mask_plot], color="#d62728", linewidth=1.5)
        ax2.axvline(
            res.dominant_frequency_hz,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.8,
            label=f"f_hat = {res.dominant_frequency_hz:.4f} Hz\nSNR = {res.peak_snr_db:.2f} dB",
        )
        ax2.axvspan(spec.freq_min, spec.freq_max, color="#2ca02c", alpha=0.08)
        ax2.set_title(
            f"V5 Spectrum: f_hat={res.dominant_frequency_hz:.4f} Hz | SNR={res.peak_snr_db:.2f} dB",
            fontsize=9.2,
            fontweight="bold",
        )
        ax2.set_xlabel("Frequency (Hz)", fontsize=8.5)
        ax2.set_ylabel("|X(f)|", fontsize=8.5)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8.2, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = ASSETS_DIR / "real_videos_vibrometry_spectra.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_asset_4_magnification_kymographs() -> Path:
    """Asset 4: Before (alpha=0) vs After (alpha>0) space-time kymographs on real videos."""
    selected = [
        ("crane_crop", "row", 0.50, 60.0),
        ("guitar", "col", 0.50, 25.0),
        ("baby", "col", 0.50, 15.0),
    ]
    spec_map = {s.name: s for s in REAL_VIDEO_SPECS}

    fig, axes = plt.subplots(len(selected), 3, figsize=(14.5, 9.2), dpi=160)
    fig.suptitle(
        "Phase-Based Motion Magnification on Real Videos: Space-Time Kymograph Comparison",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    for row_idx, (name, slice_axis, frac_pos, alpha) in enumerate(selected):
        spec = spec_map[name]
        frames_bgr, _ = load_video(REAL_VIDEOS_DIR / spec.filename, as_gray=False)
        # Crop to ROI & cap spatial dimension for fast, crisp magnification
        _, height, width, _ = frames_bgr.shape
        x, y, w, h = roi_from_fraction(height, width, spec.roi_frac)
        roi_bgr = frames_bgr[:180, y : y + h, x : x + w, :]
        if max(h, w) > 160:
            scale = 160.0 / float(max(h, w))
            nh = max(16, int(round(h * scale)))
            nw = max(16, int(round(w * scale)))
            roi_bgr = np.stack(
                [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in roi_bgr],
                axis=0,
            )

        mag_bgr = magnify_video_phase(
            roi_bgr,
            fs=spec.fs_hz,
            freq_min=spec.freq_min,
            freq_max=spec.freq_max,
            alpha=alpha,
            num_scales=3,
            num_orientations=4,
            phase_limit=np.pi,
        )

        # Exclude boundary frames of sosfiltfilt
        sl = slice(12, -12)
        orig_rgb = cv2.cvtColor(roi_bgr[0], cv2.COLOR_BGR2RGB)
        nh, nw = orig_rgb.shape[:2]

        ax0 = axes[row_idx, 0]
        ax0.imshow(orig_rgb)
        if slice_axis == "row":
            line_idx = int(round(frac_pos * (nh - 1)))
            ax0.axhline(line_idx, color="#00ffff", linestyle="--", linewidth=2.0)
            kymo_orig = cv2.cvtColor(roi_bgr[sl, line_idx, :, :].astype(np.uint8), cv2.COLOR_BGR2RGB).transpose(1, 0, 2)
            kymo_mag = cv2.cvtColor(np.clip(mag_bgr[sl, line_idx, :, :], 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB).transpose(1, 0, 2)
            slice_label = f"Horizontal X-T slice (y={line_idx})"
        else:
            line_idx = int(round(frac_pos * (nw - 1)))
            ax0.axvline(line_idx, color="#00ffff", linestyle="--", linewidth=2.0)
            kymo_orig = cv2.cvtColor(roi_bgr[sl, :, line_idx, :].astype(np.uint8), cv2.COLOR_BGR2RGB).transpose(1, 0, 2)
            kymo_mag = cv2.cvtColor(np.clip(mag_bgr[sl, :, line_idx, :], 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB).transpose(1, 0, 2)
            slice_label = f"Vertical Y-T slice (x={line_idx})"

        ax0.set_title(f"{spec.filename} ROI\n{slice_label}", fontsize=9.2)
        ax0.axis("off")

        ax1 = axes[row_idx, 1]
        ax1.imshow(kymo_orig, aspect="auto")
        ax1.set_title(f"Original (alpha = 0)\nSub-pixel motion nearly invisible", fontsize=9.2)
        ax1.set_xlabel("Frame index (t)", fontsize=8.5)
        ax1.set_ylabel("Spatial coordinate (px)", fontsize=8.5)

        ax2 = axes[row_idx, 2]
        ax2.imshow(kymo_mag, aspect="auto")
        ax2.set_title(
            f"Phase-Magnified (alpha = {alpha:.0f}, band {spec.freq_min}-{spec.freq_max} Hz)",
            fontsize=9.2,
            fontweight="bold",
        )
        ax2.set_xlabel("Frame index (t)", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = ASSETS_DIR / "motion_magnification_kymographs.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        generate_asset_1_csp_filterbank_and_pr(),
        generate_asset_2_synthetic_ablation(),
        generate_asset_3_real_videos_spectra(),
        generate_asset_4_magnification_kymographs(),
    ]
    print("Generated 4 verification assets:")
    for path in generated:
        print(f"  - {path.relative_to(REPO_ROOT)} | {path.stat().st_size} bytes | sha256={compute_sha256(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
