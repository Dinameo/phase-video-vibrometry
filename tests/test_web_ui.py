"""Unit and integration tests for the local minimalist Web UI (`phase-video-vibrometry ui`)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import urllib.request
from typing import Any

import cv2
import numpy as np
import pytest

from phase_video_vibrometry.synthetic import generate_synthetic_vibration, save_video
from phase_video_vibrometry.web_ui import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


@pytest.fixture()
def live_server():
    """Start a real VibrometryHTTPServer on an ephemeral port (port=0) in a background thread."""
    server = create_server(host="127.0.0.1", port=0, samples_dir=REPO_ROOT / "data" / "real_videos")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.app_state.opencv_camera.stop()
        server.server_close()
        thread.join(timeout=3.0)


def _http_get(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _build_multipart_body(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
) -> tuple[str, bytes]:
    boundary = "----PhaseVibroTestBoundary987654321"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(v.encode("utf-8") + b"\r\n")
    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: video/x-msvideo\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def test_index_html_and_static_assets(live_server: str) -> None:
    """GET / serves minimalist UI with Camera, Upload, video canvas, and chart canvases."""
    status, ctype, body = _http_get(f"{live_server}/")
    assert status == 200
    assert "text/html" in ctype
    html = body.decode("utf-8")
    assert "Bật Camera" in html
    assert "Upload Video" in html
    assert 'id="videoCanvas"' in html
    assert 'id="spectrumCanvas"' in html
    assert 'id="waveformCanvas"' in html

    css_status, css_ctype, _ = _http_get(f"{live_server}/static/styles.css")
    assert css_status == 200
    assert "text/css" in css_ctype

    js_status, js_ctype, _ = _http_get(f"{live_server}/static/app.js")
    assert js_status == 200
    assert "javascript" in js_ctype

    h_status, _, h_body = _http_get(f"{live_server}/api/health")
    assert h_status == 200
    health = json.loads(h_body.decode("utf-8"))
    assert health["status"] == "ok"
    assert health["zero_ai"] is True


def test_video_upload_avi_and_frame_synced_vibrometry(live_server: str, tmp_path: Path) -> None:
    """Upload synthetic .avi (7.37 Hz) -> accurate sub-Hz realtime trace + valid JPEG frames."""
    target_freq = 7.37
    fs = 100.0
    ds = generate_synthetic_vibration(
        num_frames=128,
        height=96,
        width=96,
        fs=fs,
        frequencies=[target_freq],
        amplitudes=[0.15],
        alpha=0.0,
        noise_std=0.0,
        channels=3,
        seed=123,
    )
    avi_path = tmp_path / "synth_7_37hz.avi"
    save_video(avi_path, ds.frames, fps=30.0)

    ctype, body = _build_multipart_body(
        fields={
            "fs": str(fs),
            "freq_min": "3.0",
            "freq_max": "15.0",
            "alpha": "12.0",
        },
        file_field="file",
        filename=avi_path.name,
        file_bytes=avi_path.read_bytes(),
    )
    req = urllib.request.Request(
        f"{live_server}/api/video/upload",
        data=body,
        headers={"Content-Type": ctype},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        assert resp.status == 200
        result = json.loads(resp.read().decode("utf-8"))

    assert result["num_frames"] == 128
    assert result["has_magnified"] is True
    assert len(result["f_realtime_hz"]) == 128
    assert len(result["snr_db"]) == 128
    assert len(result["phase_signal"]) == 128
    assert len(result["spectrum"]) == 128
    assert abs(result["f_global_hz"] - target_freq) < 0.08
    assert abs(float(np.median(result["f_realtime_hz"])) - target_freq) < 0.08

    # Verify both Original and Magnified JPEG frames download and decode cleanly
    sid = result["session_id"]
    for kind in ("original", "magnified"):
        f_status, f_ctype, jpg_bytes = _http_get(f"{live_server}/api/video/frame/{sid}/{kind}/0")
        assert f_status == 200
        assert "image/jpeg" in f_ctype
        assert jpg_bytes.startswith(b"\xff\xd8\xff")
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape[:2] == (96, 96)

    # Verify re-analysis on custom ROI
    a_status, a_res = _http_post_json(
        f"{live_server}/api/video/analyze",
        {
            "session_id": sid,
            "fs_hz": fs,
            "freq_min": 3.0,
            "freq_max": 15.0,
            "alpha": 0.0,
            "roi_frac": [0.15, 0.15, 0.70, 0.70],
        },
    )
    assert a_status == 200
    assert a_res["has_magnified"] is False
    assert abs(a_res["f_global_hz"] - target_freq) < 0.08


def test_camera_push_roi_ring_buffer_realtime(live_server: str) -> None:
    """Push oscillating ROI frames to /api/camera/push-roi -> accurate real-time Hz."""
    r_status, r_data = _http_post_json(f"{live_server}/api/camera/reset", {})
    assert r_status == 200
    assert r_data["reset"] is True

    target_freq = 4.35
    fs = 30.0
    ds = generate_synthetic_vibration(
        num_frames=64,
        height=48,
        width=48,
        fs=fs,
        frequencies=[target_freq],
        amplitudes=[0.20],
        alpha=0.0,
        noise_std=0.0,
        channels=1,
        seed=7,
    )
    frames_u8 = np.clip(ds.frames, 0.0, 255.0).astype(np.uint8)

    last_resp: dict[str, Any] = {}
    for k in range(frames_u8.shape[0]):
        raw_b64 = base64.b64encode(frames_u8[k].tobytes()).decode("ascii")
        status, data = _http_post_json(
            f"{live_server}/api/camera/push-roi",
            {
                "timestamp_s": float(k) / fs,
                "raw_gray_b64": raw_b64,
                "width": 48,
                "height": 48,
                "freq_min": 1.0,
                "freq_max": 10.0,
                "window_frames": 64,
            },
        )
        assert status == 200
        if k < 31:
            assert data["ready"] is False
        last_resp = data

    assert last_resp["ready"] is True
    assert abs(last_resp["f_realtime_hz"] - target_freq) < 0.08
    assert last_resp["snr_db"] > 10.0
    assert len(last_resp["freqs_hz"]) > 10
    assert len(last_resp["spectrum"]) == len(last_resp["freqs_hz"])
    assert len(last_resp["phase_signal"]) == 64


def test_camera_opencv_synthetic_poll(live_server: str) -> None:
    """Backend fallback /api/camera/opencv-poll?synthetic=1 measures synthetic Hz accurately."""
    target_freq = 5.25
    url = (
        f"{live_server}/api/camera/opencv-poll"
        f"?synthetic=1&freq={target_freq}&fs=30&freq_min=1.0&freq_max=12.0&batch=64"
    )
    status, _, body = _http_get(url)
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert data["active"] is True
    assert data["synthetic"] is True
    assert data["ready"] is True
    assert abs(data["f_realtime_hz"] - target_freq) < 0.08
    assert data["snr_db"] > 10.0
    assert len(data["frame_b64"]) > 100

    stop_status, stop_data = _http_post_json(f"{live_server}/api/camera/opencv-stop", {})
    assert stop_status == 200
    assert stop_data["active"] is False


def test_cli_ui_help() -> None:
    """CLI `phase-video-vibrometry ui --help` exits with code 0 and lists UI options."""
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(SRC_DIR)
    )
    proc = subprocess.run(
        [sys.executable, "-m", "phase_video_vibrometry.cli", "ui", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--host" in proc.stdout
    assert "--port" in proc.stdout
    assert "--no-browser" in proc.stdout
