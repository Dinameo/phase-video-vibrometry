"""Phase 4 tests: V1-V5 ablation evaluation pipeline, CSV/JSON schema, and benchmark consistency."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from phase_video_vibrometry.cli import main
from phase_video_vibrometry.eval import (
    ABLATION_METHODS,
    SYNTHETIC_SCENARIOS,
    evaluate_csp_perfect_reconstruction,
    evaluate_synthetic_ablation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "docs" / "benchmarks"


def test_csp_perfect_reconstruction_eval_helper() -> None:
    """Verify PR benchmark helper reports < 1e-10 error and > 200 dB PSNR."""
    pr = evaluate_csp_perfect_reconstruction(seed=42)
    assert pr["max_abs_err"] < 1e-10
    assert pr["rmse"] < 1e-10
    assert pr["psnr_db"] > 200.0


def test_synthetic_ablation_pipeline_fast_subset() -> None:
    """Verify evaluate_synthetic_ablation runs all V1-V5 methods cleanly on a 2-scenario subset."""
    subset = (SYNTHETIC_SCENARIOS[3], SYNTHETIC_SCENARIOS[4])
    rows, summary = evaluate_synthetic_ablation(scenarios=subset, methods=ABLATION_METHODS)

    assert len(rows) == len(subset) * len(ABLATION_METHODS)
    assert set(summary.keys()) == set(ABLATION_METHODS)

    v1 = summary["v1-linear"]
    v3 = summary["v3-csp-raw"]
    v4 = summary["v4-csp-denoised"]
    v5 = summary["v5-csp-subbin"]

    assert v5["mean_abs_err_hz"] < 0.05
    assert v5["mean_abs_err_hz"] < v3["mean_abs_err_hz"]
    assert v5["mean_abs_err_hz"] < v1["mean_abs_err_hz"]
    assert v4["mean_mag_psnr_db"] > v1["mean_mag_psnr_db"]
    assert v5["mean_mag_psnr_db"] > v1["mean_mag_psnr_db"]


def test_cli_evaluate_skip_real(tmp_path: Path) -> None:
    """Verify CLI `evaluate --skip-real` produces valid eval_summary.json and synthetic_ablation.csv."""
    out_dir = tmp_path / "bench"
    rc = main(["evaluate", "--skip-real", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "eval_summary.json").exists()
    assert (out_dir / "synthetic_ablation.csv").exists()

    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert len(summary["synthetic_ablation_rows"]) == len(SYNTHETIC_SCENARIOS) * len(ABLATION_METHODS)


def test_committed_benchmark_artifacts_consistency() -> None:
    """Verify docs/benchmarks JSON and CSV artifacts exist and match 100% consistently."""
    summary_path = BENCHMARKS_DIR / "eval_summary.json"
    synth_csv_path = BENCHMARKS_DIR / "synthetic_ablation.csv"
    real_csv_path = BENCHMARKS_DIR / "real_videos_eval.csv"

    assert summary_path.exists(), f"Missing {summary_path}"
    assert synth_csv_path.exists(), f"Missing {synth_csv_path}"
    assert real_csv_path.exists(), f"Missing {real_csv_path}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    with synth_csv_path.open("r", encoding="utf-8", newline="") as fh:
        synth_csv_rows = list(csv.DictReader(fh))
    assert len(synth_csv_rows) == len(summary["synthetic_ablation_rows"])
    assert len(synth_csv_rows) == len(SYNTHETIC_SCENARIOS) * len(ABLATION_METHODS)

    # Check V5 clearly outperforms V1-V4 on mean absolute frequency error
    by_method = summary["synthetic_summary_by_method"]
    v5_mae = by_method["v5-csp-subbin"]["mean_abs_err_hz"]
    assert v5_mae < 0.05
    for other in ("v1-linear", "v2-lk", "v3-csp-raw", "v4-csp-denoised"):
        assert v5_mae < by_method[other]["mean_abs_err_hz"]

    with real_csv_path.open("r", encoding="utf-8", newline="") as fh:
        real_csv_rows = list(csv.DictReader(fh))
    assert len(real_csv_rows) == 4
    assert len(summary["real_videos_eval"]) == 4

    sha_set = {row["sha256"] for row in summary["real_videos_eval"]}
    assert len(sha_set) == 4, "Expected 4 unique SHA-256 hashes for real videos"
    for row in summary["real_videos_eval"]:
        assert row["in_expected_range"] is True, f"Video {row['video']} out of expected range"
