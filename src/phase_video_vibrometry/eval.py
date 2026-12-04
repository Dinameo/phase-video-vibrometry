"""Phase 4 Quantitative Evaluation & V1-V5 Ablation Benchmark Suite.

Runs:
1. CSP Perfect Reconstruction check (alpha = 0).
2. Multi-scenario synthetic sub-pixel vibration benchmark comparing V1-V5 across
   ultra-small amplitudes (0.02-0.15 px), off-bin frequencies (3.42, 7.37, 18.63 Hz),
   sensor noise (0, 2, 4 DN), and magnification factors (alpha = 10, 20).
3. Real-world MIT CSAIL video benchmark (guitar.mp4 @ 600 Hz, crane_crop.avi @ 24 Hz,
   wrist.mp4 @ 30 Hz, baby.mp4 @ 30 Hz) with SHA-256 verification.

Exports reproducible JSON & CSV artifacts to `docs/benchmarks/`.
100% Classical CV / DSP (0% AI/ML/DL).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from phase_video_vibrometry.baseline import run_v1_linear_evm, run_v2_sparse_lk
from phase_video_vibrometry.dataset import (
    REAL_VIDEO_SPECS,
    download_real_videos,
    load_real_video_manifest,
    roi_from_fraction,
)
from phase_video_vibrometry.magnify import run_csp_pipeline
from phase_video_vibrometry.metrics import (
    compute_psnr,
    compute_ssim,
    frequency_absolute_error,
    relative_frequency_error,
)
from phase_video_vibrometry.pyramid_csp import decompose_csp, reconstruct_csp
from phase_video_vibrometry.synthetic import generate_synthetic_vibration, load_video
from phase_video_vibrometry.vibrometry import run_csp_vibrometry

ABLATION_METHODS: tuple[str, ...] = (
    "v1-linear",
    "v2-lk",
    "v3-csp-raw",
    "v4-csp-denoised",
    "v5-csp-subbin",
)


@dataclass(frozen=True)
class SyntheticScenario:
    """Fixed-seed synthetic sub-pixel vibration benchmark scenario."""

    name: str
    f_gt_hz: float
    amplitude_px: float
    noise_std: float
    alpha: float
    freq_min: float
    freq_max: float
    seed: int
    fs_hz: float = 100.0
    num_frames: int = 128
    height: int = 64
    width: int = 64


SYNTHETIC_SCENARIOS: tuple[SyntheticScenario, ...] = (
    SyntheticScenario(
        name="s1_clean_low_005px",
        f_gt_hz=3.42,
        amplitude_px=0.05,
        noise_std=0.0,
        alpha=10.0,
        freq_min=1.0,
        freq_max=12.0,
        seed=101,
    ),
    SyntheticScenario(
        name="s2_clean_mid_015px",
        f_gt_hz=7.37,
        amplitude_px=0.15,
        noise_std=0.0,
        alpha=10.0,
        freq_min=2.0,
        freq_max=20.0,
        seed=102,
    ),
    SyntheticScenario(
        name="s3_micro_002px_clean",
        f_gt_hz=7.37,
        amplitude_px=0.02,
        noise_std=0.0,
        alpha=20.0,
        freq_min=2.0,
        freq_max=20.0,
        seed=103,
    ),
    SyntheticScenario(
        name="s4_noisy2_mid_005px",
        f_gt_hz=7.37,
        amplitude_px=0.05,
        noise_std=2.0,
        alpha=10.0,
        freq_min=2.0,
        freq_max=20.0,
        seed=104,
    ),
    SyntheticScenario(
        name="s5_noisy4_mid_005px",
        f_gt_hz=7.37,
        amplitude_px=0.05,
        noise_std=4.0,
        alpha=20.0,
        freq_min=2.0,
        freq_max=20.0,
        seed=105,
    ),
    SyntheticScenario(
        name="s6_noisy2_high_005px",
        f_gt_hz=18.63,
        amplitude_px=0.05,
        noise_std=2.0,
        alpha=10.0,
        freq_min=8.0,
        freq_max=30.0,
        seed=106,
    ),
    SyntheticScenario(
        name="s7_noisy4_low_015px",
        f_gt_hz=3.42,
        amplitude_px=0.15,
        noise_std=4.0,
        alpha=20.0,
        freq_min=1.0,
        freq_max=12.0,
        seed=107,
    ),
)


def evaluate_csp_perfect_reconstruction(seed: int = 42) -> dict[str, float]:
    """Measure CSP zero-amplification (alpha=0) Perfect Reconstruction error."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(10.0, 245.0, size=(64, 64))
    rec = reconstruct_csp(decompose_csp(img, num_scales=3, num_orientations=4))
    max_abs_err = float(np.max(np.abs(rec - img)))
    rmse = float(np.sqrt(np.mean((rec - img) ** 2)))
    psnr_db = compute_psnr(img, rec)
    return {
        "max_abs_err": max_abs_err,
        "rmse": rmse,
        "psnr_db": round(psnr_db, 2),
    }


def evaluate_synthetic_ablation(
    scenarios: tuple[SyntheticScenario, ...] = SYNTHETIC_SCENARIOS,
    methods: tuple[str, ...] = ABLATION_METHODS,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run V1-V5 ablation across all synthetic scenarios and compute per-method aggregates."""
    rows: list[dict[str, Any]] = []
    # Exclude filter boundary transient frames when evaluating steady-state magnified PSNR/SSIM
    steady_slice = slice(12, -12)

    for sc in scenarios:
        ds = generate_synthetic_vibration(
            num_frames=sc.num_frames,
            height=sc.height,
            width=sc.width,
            fs=sc.fs_hz,
            frequencies=sc.f_gt_hz,
            amplitudes=sc.amplitude_px,
            alpha=sc.alpha,
            noise_std=sc.noise_std,
            channels=1,
            dtype="float32",
            seed=sc.seed,
        )
        assert ds.gt_magnified_frames is not None

        for method in methods:
            if method == "v1-linear":
                res = run_v1_linear_evm(
                    frames=ds.frames,
                    fs=sc.fs_hz,
                    freq_min=sc.freq_min,
                    freq_max=sc.freq_max,
                    alpha=sc.alpha,
                )
            elif method == "v2-lk":
                res = run_v2_sparse_lk(
                    frames=ds.frames,
                    fs=sc.fs_hz,
                    freq_min=sc.freq_min,
                    freq_max=sc.freq_max,
                )
            else:
                res = run_csp_pipeline(
                    frames=ds.frames,
                    fs=sc.fs_hz,
                    freq_min=sc.freq_min,
                    freq_max=sc.freq_max,
                    method=method,
                    alpha=sc.alpha,
                    num_scales=3,
                    num_orientations=4,
                )

            abs_err = frequency_absolute_error(res.dominant_frequency_hz, sc.f_gt_hz)
            rel_err = relative_frequency_error(res.dominant_frequency_hz, sc.f_gt_hz)

            mag_psnr: float | None = None
            mag_ssim: float | None = None
            if res.magnified_frames is not None:
                mag_psnr = round(
                    compute_psnr(
                        ds.gt_magnified_frames[steady_slice],
                        res.magnified_frames[steady_slice],
                    ),
                    3,
                )
                mag_ssim = round(
                    compute_ssim(
                        ds.gt_magnified_frames[steady_slice],
                        res.magnified_frames[steady_slice],
                    ),
                    4,
                )

            rows.append(
                {
                    "scenario": sc.name,
                    "method": method,
                    "f_gt_hz": sc.f_gt_hz,
                    "amplitude_px": sc.amplitude_px,
                    "noise_std": sc.noise_std,
                    "alpha": sc.alpha,
                    "f_hat_hz": round(res.dominant_frequency_hz, 4),
                    "abs_err_hz": round(abs_err, 4),
                    "rel_err_pct": round(rel_err, 3),
                    "peak_snr_db": round(res.peak_snr_db, 2),
                    "mag_psnr_db": mag_psnr,
                    "mag_ssim": mag_ssim,
                    "runtime_ms_per_frame": round(res.runtime_ms_per_frame, 3),
                }
            )

    summary_by_method: dict[str, dict[str, Any]] = {}
    for method in methods:
        m_rows = [r for r in rows if r["method"] == method]
        psnr_vals = [r["mag_psnr_db"] for r in m_rows if r["mag_psnr_db"] is not None]
        ssim_vals = [r["mag_ssim"] for r in m_rows if r["mag_ssim"] is not None]
        summary_by_method[method] = {
            "num_scenarios": len(m_rows),
            "mean_abs_err_hz": round(float(np.mean([r["abs_err_hz"] for r in m_rows])), 4),
            "max_abs_err_hz": round(float(np.max([r["abs_err_hz"] for r in m_rows])), 4),
            "mean_rel_err_pct": round(float(np.mean([r["rel_err_pct"] for r in m_rows])), 3),
            "mean_peak_snr_db": round(float(np.mean([r["peak_snr_db"] for r in m_rows])), 2),
            "mean_mag_psnr_db": round(float(np.mean(psnr_vals)), 2) if psnr_vals else None,
            "mean_mag_ssim": round(float(np.mean(ssim_vals)), 4) if ssim_vals else None,
            "mean_runtime_ms_per_frame": round(
                float(np.mean([r["runtime_ms_per_frame"] for r in m_rows])), 3
            ),
        }

    return rows, summary_by_method


def preprocess_real_video_roi(
    frames: np.ndarray,
    roi_px: tuple[int, int, int, int],
    max_frames: int = 300,
    max_spatial_dim: int = 160,
) -> np.ndarray:
    """Crop video to ROI and optionally cap frame count / spatial resolution for fast CPU DSP."""
    x, y, w, h = roi_px
    roi_frames = frames[:max_frames, y : y + h, x : x + w]
    if max(h, w) > max_spatial_dim:
        scale = float(max_spatial_dim) / float(max(h, w))
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        roi_frames = np.stack(
            [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in roi_frames],
            axis=0,
        )
    return roi_frames


def evaluate_real_videos(
    data_dir: str | Path = "data/real_videos",
    auto_download: bool = False,
    max_frames: int = 300,
    max_spatial_dim: int = 160,
) -> list[dict[str, Any]]:
    """Evaluate V5 (primary), V3, and V1 on all 4 MIT CSAIL real-world vibration videos."""
    data_path = Path(data_dir)
    manifest_path = data_path / "manifest.json"
    if not manifest_path.exists():
        if auto_download:
            manifest = download_real_videos(output_dir=data_path)
        else:
            raise FileNotFoundError(
                f"Real video manifest not found at {manifest_path}. "
                "Run `python scripts/download_real_videos.py` first."
            )
    else:
        manifest = load_real_video_manifest(data_path)

    manifest_by_name = {v["name"]: v for v in manifest["videos"]}
    rows: list[dict[str, Any]] = []

    for spec in REAL_VIDEO_SPECS:
        info = manifest_by_name[spec.name]
        video_path = data_path / spec.filename
        frames_gray, _ = load_video(video_path, as_gray=True)
        total_frames, height, width = frames_gray.shape
        roi_px = roi_from_fraction(height, width, spec.roi_frac)
        proc_frames = preprocess_real_video_roi(
            frames_gray,
            roi_px=roi_px,
            max_frames=max_frames,
            max_spatial_dim=max_spatial_dim,
        )

        res_v5 = run_csp_vibrometry(
            proc_frames,
            fs=spec.fs_hz,
            freq_min=spec.freq_min,
            freq_max=spec.freq_max,
            method="v5-csp-subbin",
            num_scales=3,
            num_orientations=4,
        )
        res_v3 = run_csp_vibrometry(
            proc_frames,
            fs=spec.fs_hz,
            freq_min=spec.freq_min,
            freq_max=spec.freq_max,
            method="v3-csp-raw",
            num_scales=3,
            num_orientations=4,
        )
        res_v1 = run_v1_linear_evm(
            proc_frames,
            fs=spec.fs_hz,
            freq_min=spec.freq_min,
            freq_max=spec.freq_max,
            alpha=0.0,
        )

        lo_exp, hi_exp = spec.expected_range_hz
        in_range = bool(lo_exp <= res_v5.dominant_frequency_hz <= hi_exp)

        rows.append(
            {
                "video": spec.name,
                "filename": spec.filename,
                "sha256": info["sha256"],
                "resolution": f"{width}x{height}",
                "num_frames_total": int(total_frames),
                "num_frames_analyzed": int(proc_frames.shape[0]),
                "container_fps": float(info["container_fps"]),
                "fs_hz": float(spec.fs_hz),
                "freq_min_hz": float(spec.freq_min),
                "freq_max_hz": float(spec.freq_max),
                "expected_min_hz": float(lo_exp),
                "expected_max_hz": float(hi_exp),
                "roi_px": list(roi_px),
                "f_hat_v5_hz": round(res_v5.dominant_frequency_hz, 4),
                "snr_v5_db": round(res_v5.peak_snr_db, 2),
                "in_expected_range": in_range,
                "f_hat_v3_hz": round(res_v3.dominant_frequency_hz, 4),
                "snr_v3_db": round(res_v3.peak_snr_db, 2),
                "f_hat_v1_hz": round(res_v1.dominant_frequency_hz, 4),
                "snr_v1_db": round(res_v1.peak_snr_db, 2),
                "runtime_v5_ms_per_frame": round(res_v5.runtime_ms_per_frame, 2),
                "reference_desc": spec.reference_freq_desc,
                "citation": spec.citation,
            }
        )

    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = {
                k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()
            }
            writer.writerow(serialized)


def run_full_evaluation(
    real_videos_dir: str | Path | None = "data/real_videos",
    output_dir: str | Path = "docs/benchmarks",
    include_real_videos: bool = True,
    auto_download: bool = False,
) -> dict[str, Any]:
    """Run complete Phase 4 evaluation and export eval_summary.json + CSV tables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pr_metrics = evaluate_csp_perfect_reconstruction()
    synth_rows, synth_summary = evaluate_synthetic_ablation()
    _write_csv(out_dir / "synthetic_ablation.csv", synth_rows)

    real_rows: list[dict[str, Any]] = []
    if include_real_videos and real_videos_dir is not None:
        real_rows = evaluate_real_videos(
            data_dir=real_videos_dir,
            auto_download=auto_download,
        )
        _write_csv(out_dir / "real_videos_eval.csv", real_rows)

    summary = {
        "csp_perfect_reconstruction": pr_metrics,
        "synthetic_scenarios": [asdict(s) for s in SYNTHETIC_SCENARIOS],
        "synthetic_summary_by_method": synth_summary,
        "synthetic_ablation_rows": synth_rows,
        "real_videos_eval": real_rows,
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
