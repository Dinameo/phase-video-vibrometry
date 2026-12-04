"""Command-line interface for phase-video-vibrometry."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from phase_video_vibrometry import __version__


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
        help="Generate synthetic sub-pixel vibration frame sequences with exact Hz ground truth (Phase 2).",
    )
    synth_parser.add_argument(
        "--output-dir",
        default="outputs/synthetic",
        help="Directory where synthetic sequences and ground-truth metadata will be saved.",
    )
    synth_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation.",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Measure structural vibration frequency (Hz) and optionally magnify micro-motion (Phase 2-3).",
    )
    analyze_parser.add_argument(
        "--input",
        help="Path to input video or frame sequence.",
    )
    analyze_parser.add_argument(
        "--fps",
        type=float,
        default=60.0,
        help="Sampling frame rate in Hz.",
    )
    analyze_parser.add_argument(
        "--output-dir",
        default="outputs/analyze",
        help="Directory to write spectral diagnostics and magnified outputs.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate frequency estimation accuracy, SNR, and ablation metrics (Phase 2 & 4).",
    )
    eval_parser.add_argument(
        "--dataset-dir",
        help="Path to dataset directory containing sequences and ground-truth frequencies.",
    )
    eval_parser.add_argument(
        "--output-json",
        default="outputs/eval_report.json",
        help="Path to save the quantitative evaluation report.",
    )

    return parser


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

    print(
        f"Command '{args.command}' is scaffolded in Phase 1 and will be implemented in upcoming phases."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
