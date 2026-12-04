"""Real-world MIT CSAIL vibration video dataset downloader and SHA-256 verifier.

Downloads the 4 classic public research videos from MIT CSAIL (Wu et al., SIGGRAPH 2012;
Wadhwa et al., SIGGRAPH 2013) into a gitignored local directory (`data/real_videos/`),
verifies unique SHA-256 digests, and records container FPS vs. true sampling rate `fs_hz`.

100% Classical CV / DSP (0% AI/ML/DL).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import urllib.request

import cv2


@dataclass(frozen=True)
class RealVideoSpec:
    """Metadata and benchmark configuration for a real-world MIT CSAIL vibration video."""

    name: str
    filename: str
    url: str
    fs_hz: float
    freq_min: float
    freq_max: float
    expected_range_hz: tuple[float, float]
    reference_freq_desc: str
    alpha_magnify: float
    roi_frac: tuple[float, float, float, float]  # (x, y, w, h) in [0, 1]
    citation: str
    description: str


REAL_VIDEO_SPECS: tuple[RealVideoSpec, ...] = (
    RealVideoSpec(
        name="guitar",
        filename="guitar.mp4",
        url="https://people.csail.mit.edu/mrub/evm/video/guitar.mp4",
        fs_hz=600.0,
        freq_min=70.0,
        freq_max=125.0,
        expected_range_hz=(72.0, 115.0),
        reference_freq_desc="E2 ~82.4 Hz / A2 ~110.0 Hz (Wu et al. 2012: 72-82 Hz & 110 Hz)",
        alpha_magnify=25.0,
        roi_frac=(0.20, 0.25, 0.60, 0.50),
        citation="Wu et al., SIGGRAPH 2012 (MIT CSAIL EVM)",
        description="High-speed 600 fps guitar string vibration stored in 29.97 fps container",
    ),
    RealVideoSpec(
        name="crane_crop",
        filename="crane_crop.avi",
        url="https://people.csail.mit.edu/nwadhwa/phase-video/video/crane_crop.avi",
        fs_hz=24.0,
        freq_min=0.18,
        freq_max=0.60,
        expected_range_hz=(0.20, 0.45),
        reference_freq_desc="Structural crane sway ~0.20-0.45 Hz (Wadhwa et al. 2013)",
        alpha_magnify=60.0,
        roi_frac=(0.15, 0.15, 0.70, 0.70),
        citation="Wadhwa et al., SIGGRAPH 2013 (MIT CSAIL Phase-Based Motion Processing)",
        description="Construction crane structural sway in wind at 24 fps",
    ),
    RealVideoSpec(
        name="wrist",
        filename="wrist.mp4",
        url="https://people.csail.mit.edu/mrub/evm/video/wrist.mp4",
        fs_hz=30.0,
        freq_min=0.90,
        freq_max=2.00,
        expected_range_hz=(1.00, 1.60),
        reference_freq_desc="Radial arterial pulse ~1.0-1.6 Hz (60-96 bpm)",
        alpha_magnify=20.0,
        roi_frac=(0.25, 0.25, 0.50, 0.50),
        citation="Wu et al., SIGGRAPH 2012 (MIT CSAIL EVM)",
        description="Subtle wrist arterial pulse micro-motion at 30 fps",
    ),
    RealVideoSpec(
        name="baby",
        filename="baby.mp4",
        url="https://people.csail.mit.edu/mrub/evm/video/baby.mp4",
        fs_hz=30.0,
        freq_min=0.30,
        freq_max=1.10,
        expected_range_hz=(0.35, 0.90),
        reference_freq_desc="Infant respiration ~0.35-0.85 Hz (~21-51 breaths/min)",
        alpha_magnify=15.0,
        roi_frac=(0.25, 0.35, 0.50, 0.45),
        citation="Wu et al., SIGGRAPH 2012 (MIT CSAIL EVM)",
        description="Subtle infant chest breathing motion at 30 fps",
    ),
)

REAL_VIDEO_SPECS_BY_NAME: dict[str, RealVideoSpec] = {
    spec.name: spec for spec in REAL_VIDEO_SPECS
}


def compute_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def roi_from_fraction(
    height: int,
    width: int,
    roi_frac: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Convert fractional (x, y, w, h) ROI in [0, 1] to integer pixel ROI (x, y, w, h)."""
    fx, fy, fw, fh = roi_frac
    x = max(0, min(int(round(fx * width)), width - 1))
    y = max(0, min(int(round(fy * height)), height - 1))
    w = max(8, min(int(round(fw * width)), width - x))
    h = max(8, min(int(round(fh * height)), height - y))
    return (x, y, w, h)


def inspect_video_file(path: str | Path) -> dict[str, Any]:
    """Inspect frame count, dimensions, and container FPS using OpenCV VideoCapture."""
    in_path = Path(path)
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {in_path}")
    try:
        container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_count == 0 and (height == 0 or width == 0):
                height, width = frame.shape[:2]
            frame_count += 1
    finally:
        cap.release()

    if frame_count == 0:
        raise RuntimeError(f"Decoded 0 frames from video file: {in_path}")

    return {
        "num_frames": frame_count,
        "height": height,
        "width": width,
        "container_fps": round(container_fps, 4),
        "file_size_bytes": in_path.stat().st_size,
    }


def download_real_videos(
    output_dir: str | Path = "data/real_videos",
    force: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download all 4 MIT CSAIL real videos, verify unique SHA-256 hashes, and save manifest.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for spec in REAL_VIDEO_SPECS:
        dest = out_dir / spec.filename
        if force or not dest.exists() or dest.stat().st_size == 0:
            req = urllib.request.Request(
                spec.url,
                headers={"User-Agent": "phase-video-vibrometry/0.1.0 (Classical CV Benchmark)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)

        sha256 = compute_sha256(dest)
        if sha256 in seen_hashes:
            raise ValueError(
                f"Duplicate SHA-256 detected between {spec.filename} and {seen_hashes[sha256]}"
            )
        seen_hashes[sha256] = spec.filename

        video_info = inspect_video_file(dest)
        roi_px = roi_from_fraction(video_info["height"], video_info["width"], spec.roi_frac)

        entry = {
            **asdict(spec),
            "local_path": str(dest),
            "sha256": sha256,
            "roi_px": list(roi_px),
            **video_info,
        }
        entries.append(entry)

    manifest = {
        "dataset": "MIT CSAIL Real Vibration Videos (Wu et al. 2012; Wadhwa et al. 2013)",
        "num_videos": len(entries),
        "all_sha256_unique": len(seen_hashes) == len(entries),
        "videos": entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_real_video_manifest(data_dir: str | Path = "data/real_videos") -> dict[str, Any]:
    """Load the generated manifest.json from data_dir."""
    manifest_path = Path(data_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Real video manifest not found at {manifest_path}. "
            "Run `python scripts/download_real_videos.py` first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))
