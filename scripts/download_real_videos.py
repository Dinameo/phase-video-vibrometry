"""Download and verify the 4 MIT CSAIL real-world vibration benchmark videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phase_video_vibrometry.dataset import download_real_videos


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify the 4 MIT CSAIL real vibration videos."
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "data" / "real_videos"),
        help="Destination directory for real videos and manifest.json (gitignored).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download videos even if they already exist locally.",
    )
    args = parser.parse_args()

    manifest = download_real_videos(output_dir=args.output_dir, force=args.force)
    print(
        f"Verified {manifest['num_videos']} real videos "
        f"(all_sha256_unique={manifest['all_sha256_unique']}):"
    )
    for item in manifest["videos"]:
        print(
            f"  - {item['filename']:15s} | {item['width']}x{item['height']} x {item['num_frames']:3d}f | "
            f"container={item['container_fps']:6.2f} fps | true fs={item['fs_hz']:5.1f} Hz | "
            f"sha256={item['sha256'][:16]}..."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
