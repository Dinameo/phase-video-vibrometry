"""Command-line interface for phase-video-vibrometry."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from phase_video_vibrometry import __version__
from phase_video_vibrometry.baseline import run_v1_linear_evm, run_v2_sparse_lk
from phase_video_vibrometry.eval import run_full_evaluation
from phase_video_vibrometry.magnify import run_csp_pipeline
from phase_video_vibrometry.synthetic import (
    generate_synthetic_vibration,
    load_input_sequence,
    save_sequence_npz,
    save_video,
)
from phase_video_vibrometry.web_ui import run_web_ui


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="phase-video-vibrometry",
        description=(
            "Classical Phase-Based Video Vibrometry & Motion Magnification "
            "using Complex Steerable Pyramids, Butterworth/IIR filtering, and "
            "1D FFT / Welch PSD (0% AI/ML/DL)."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show package version and exit.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    synth_parser = subparsers.add_parser(
        "generate-synthetic",
        help="Generate synthetic sub-pixel vibration frame sequences with exact Hz ground truth.",
    )
    synth_parser.add_argument(
        "--output-dir",
        default="outputs/synthetic",
        help="Directory where synthetic sequences and ground-truth metadata will be saved.",
    )
    synth_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    synth_parser.add_argument("--num-frames", type=int, default=128, help="Number of frames T.")
    synth_parser.add_argument("--height", type=int, default=96, help="Frame height in pixels.")
    synth_parser.add_argument("--width", type=int, default=96, help="Frame width in pixels.")
    synth_parser.add_argument("--fs", type=float, default=100.0, help="Sampling rate in Hz.")
    synth_parser.add_argument(
        "--freq",
        type=float,
        nargs="+",
        default=[7.37],
        help="Ground-truth vibration frequency (or frequencies) in Hz.",
    )
    synth_parser.add_argument(
        "--amplitude",
        type=float,
        nargs="+",
        default=[0.10],
        help="Sub-pixel vibration amplitude(s) in pixels.",
    )
    synth_parser.add_argument(
        "--alpha",
        type=float,
        default=15.0,
        help="Ground-truth motion magnification factor alpha.",
    )
    synth_parser.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        help="Gaussian sensor noise standard deviation (gray levels).",
    )
    synth_parser.add_argument(
        "--channels",
        type=int,
        choices=[1, 3],
        default=1,
        help="Number of channels: 1 (grayscale) or 3 (BGR).",
    )
    synth_parser.add_argument(
        "--save-video",
        action="store_true",
        help="Also export .avi video files alongside the .npz archive.",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Measure structural vibration frequency (Hz) and optionally magnify micro-motion.",
    )
    analyze_parser.add_argument(
        "--input",
        required=False,
        help="Path to input video (.avi/.mp4) or sequence (.npz/.npy).",
    )
    analyze_parser.add_argument(
        "--fs",
        "--fps",
        dest="fs",
        type=float,
        default=None,
        help=(
            "True sampling rate in Hz (overrides container FPS; mandatory for high-speed "
            "slow-motion videos such as guitar.mp4 where container is 29.97 fps but fs=600 Hz)."
        ),
    )
    analyze_parser.add_argument(
        "--method",
        choices=["v1-linear", "v2-lk", "v3-csp-raw", "v4-csp-denoised", "v5-csp-subbin"],
        default="v5-csp-subbin",
        help="Vibrometry / magnification method to run.",
    )
    analyze_parser.add_argument(
        "--freq-min",
        type=float,
        default=1.0,
        help="Lower cutoff frequency of temporal bandpass filter (Hz).",
    )
    analyze_parser.add_argument(
        "--freq-max",
        type=float,
        default=20.0,
        help="Upper cutoff frequency of temporal bandpass filter (Hz).",
    )
    analyze_parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Motion magnification factor alpha (0 disables magnification).",
    )
    analyze_parser.add_argument(
        "--num-scales",
        type=int,
        default=3,
        help="Number of spatial octave scales K for Complex Steerable Pyramid.",
    )
    analyze_parser.add_argument(
        "--num-orientations",
        type=int,
        default=4,
        help="Number of orientation bands M for Complex Steerable Pyramid (e.g. 2 or 4).",
    )
    analyze_parser.add_argument(
        "--spatial-sigma",
        type=float,
        default=2.0,
        help="Gaussian sigma (px) for amplitude-weighted spatial phase smoothing.",
    )
    analyze_parser.add_argument(
        "--phase-limit",
        type=float,
        default=3.141592653589793,
        help="Phase clamping limit (radians) during motion magnification.",
    )
    analyze_parser.add_argument(
        "--output-dir",
        default="outputs/analyze",
        help="Directory to write JSON report and optional magnified video.",
    )
    analyze_parser.add_argument(
        "--save-video",
        action="store_true",
        help="Export magnified frames to magnified.avi when alpha > 0.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate frequency estimation accuracy, SNR, and V1-V5 ablation metrics.",
    )
    eval_parser.add_argument(
        "--dataset-dir",
        default="data/real_videos",
        help="Path to real video dataset directory containing manifest.json.",
    )
    eval_parser.add_argument(
        "--output-dir",
        default="docs/benchmarks",
        help="Directory to write eval_summary.json, synthetic_ablation.csv, and real_videos_eval.csv.",
    )
    eval_parser.add_argument(
        "--output-json",
        default=None,
        help="Optional legacy path to copy the quantitative evaluation JSON summary.",
    )
    eval_parser.add_argument(
        "--skip-real",
        action="store_true",
        help="Skip real MIT CSAIL video evaluation and run synthetic V1-V5 ablation only.",
    )
    eval_parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download real MIT CSAIL videos if not present locally.",
    )

    ui_parser = subparsers.add_parser(
        "ui",
        help="Launch the local minimalist Web UI (live camera, video upload, synced vibrometry charts).",
    )
    ui_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address to bind the local HTTP server (default: 127.0.0.1).",
    )
    ui_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port number to bind the local HTTP server (default: 8000).",
    )
    ui_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the Web UI in the default browser.",
    )

    return parser


def _cmd_generate_synthetic(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_synthetic_vibration(
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        fs=args.fs,
        frequencies=args.freq,
        amplitudes=args.amplitude,
        alpha=args.alpha,
        noise_std=args.noise_std,
        channels=args.channels,
        seed=args.seed,
    )

    npz_path = save_sequence_npz(out_dir / "synthetic_sequence.npz", dataset)
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(dataset.metadata, indent=2), encoding="utf-8")

    if args.save_video:
        save_video(out_dir / "synthetic_input.avi", dataset.frames, fps=min(args.fs, 60.0))
        if dataset.gt_magnified_frames is not None:
            save_video(
                out_dir / "synthetic_gt_magnified.avi",
                dataset.gt_magnified_frames,
                fps=min(args.fs, 60.0),
            )

    print(f"Saved synthetic sequence to {npz_path} (fs={dataset.fs} Hz, freqs={dataset.frequencies})")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    if not args.input:
        raise SystemExit("Error: --input is required for 'analyze'.")

    frames, detected_fs = load_input_sequence(args.input)
    fs = float(args.fs) if args.fs is not None else detected_fs
    if fs is None or fs <= 0.0:
        raise SystemExit("Error: sampling rate could not be determined; pass --fs <Hz>.")

    if args.method == "v1-linear":
        result = run_v1_linear_evm(
            frames=frames,
            fs=fs,
            freq_min=args.freq_min,
            freq_max=args.freq_max,
            alpha=args.alpha,
        )
    elif args.method == "v2-lk":
        result = run_v2_sparse_lk(
            frames=frames,
            fs=fs,
            freq_min=args.freq_min,
            freq_max=args.freq_max,
        )
    elif args.method in ("v3-csp-raw", "v4-csp-denoised", "v5-csp-subbin"):
        result = run_csp_pipeline(
            frames=frames,
            fs=fs,
            freq_min=args.freq_min,
            freq_max=args.freq_max,
            method=args.method,
            alpha=args.alpha,
            num_scales=args.num_scales,
            num_orientations=args.num_orientations,
            spatial_sigma=args.spatial_sigma,
            phase_limit=args.phase_limit,
        )
    else:
        raise SystemExit(f"Unsupported method: {args.method}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "method": result.method,
        "input": str(args.input),
        "fs_hz": fs,
        "dominant_frequency_hz": result.dominant_frequency_hz,
        "peak_snr_db": result.peak_snr_db,
        "runtime_ms_per_frame": result.runtime_ms_per_frame,
        "details": result.details,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.save_video and result.magnified_frames is not None:
        save_video(out_dir / "magnified.avi", result.magnified_frames, fps=min(fs, 60.0))

    print(
        f"[{result.method}] f_hat={result.dominant_frequency_hz:.4f} Hz | "
        f"SNR={result.peak_snr_db:.2f} dB | {result.runtime_ms_per_frame:.2f} ms/frame"
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    summary = run_full_evaluation(
        real_videos_dir=args.dataset_dir,
        output_dir=args.output_dir,
        include_real_videos=not args.skip_real,
        auto_download=args.auto_download,
    )
    if args.output_json:
        legacy_path = Path(args.output_json)
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    v5 = summary["synthetic_summary_by_method"]["v5-csp-subbin"]
    print(
        f"Evaluation complete -> {args.output_dir} | "
        f"V5 mean MAE={v5['mean_abs_err_hz']:.4f} Hz | "
        f"V5 mean SNR={v5['mean_peak_snr_db']:.2f} dB | "
        f"V5 mean PSNR={v5['mean_mag_psnr_db']:.2f} dB | "
        f"real_videos={len(summary['real_videos_eval'])}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"phase-video-vibrometry {__version__}")
        return 0

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "generate-synthetic":
        return _cmd_generate_synthetic(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    if args.command == "ui":
        return run_web_ui(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
