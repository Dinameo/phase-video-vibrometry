"""Regression tests for Issue #1: Web UI ROI drag state ordering & propagation.

Executes the real `src/phase_video_vibrometry/static/app.js` inside a Node.js
DOM/Canvas harness (no regex/string grepping) to verify:
1. Valid ROI drags (>= 0.03 on both axes, forward & reverse) update `state.roiFrac`
   without reverting on `pointerup`, clean up drag state, redraw canvas/HUD, and
   propagate the new ROI to both Video (`/api/video/analyze`) and Camera
   (`pushBrowserCameraRoi` / `/api/camera/opencv-poll`) flows.
2. Too-small drags / accidental clicks (< 0.03) preserve `state.roiFrac`, reset
   `draggingRoi`, `dragStartNorm`, and `dragCurrentNorm`, redraw the old ROI, and
   do not trigger re-analysis.
3. `pointercancel` (and unexpected `lostpointercapture`) mid-drag cleanly cancels,
   preserves `state.roiFrac`, resets drag state, and does not trigger re-analysis.
4. Out-of-bounds drags outside `[0, 1]` normalize and clamp `[x, y, w, h]` into `[0, 1]`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import threading
import urllib.request
from typing import Any

import pytest

from phase_video_vibrometry.synthetic import generate_synthetic_vibration, save_video
from phase_video_vibrometry.web_ui import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_JS_PATH = REPO_ROOT / "src" / "phase_video_vibrometry" / "static" / "app.js"
NODE_BIN = shutil.which("node")


@pytest.fixture()
def live_server():
    """Start a real VibrometryHTTPServer on an ephemeral port in a background thread."""
    server = create_server(host="127.0.0.1", port=0, samples_dir=REPO_ROOT / "data" / "real_videos")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield server, base_url
    finally:
        server.shutdown()
        server.app_state.opencv_camera.stop()
        server.server_close()
        thread.join(timeout=3.0)


HARNESS_PRELUDE_JS = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const { performance } = require("node:perf_hooks");

function createHarness(options = {}) {
  const canvasWidth = options.canvasWidth || 640;
  const canvasHeight = options.canvasHeight || 360;
  const fetchCalls = [];
  const strokeRectCalls = [];
  const fillTextCalls = [];
  const offscreenDrawCalls = [];
  let hookApi = null;

  class MockClassList {
    constructor() {
      this._set = new Set();
    }
    add(...names) {
      for (const n of names) this._set.add(n);
    }
    remove(...names) {
      for (const n of names) this._set.delete(n);
    }
    toggle(name, force) {
      if (force === undefined) {
        if (this._set.has(name)) {
          this._set.delete(name);
          return false;
        }
        this._set.add(name);
        return true;
      }
      if (force) this._set.add(name);
      else this._set.delete(name);
      return Boolean(force);
    }
    contains(name) {
      return this._set.has(name);
    }
  }

  function make2dContext(tag) {
    return {
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
      font: "",
      textAlign: "left",
      save() {},
      restore() {},
      scale() {},
      clearRect() {},
      fillRect() {},
      strokeRect(x, y, w, h) {
        if (tag === "videoCanvas") {
          strokeRectCalls.push([x, y, w, h]);
        }
      },
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      arc() {},
      arcTo() {},
      stroke() {},
      fill() {},
      setLineDash() {},
      fillText(text, x, y) {
        if (tag === "videoCanvas") {
          fillTextCalls.push({ text: String(text), x, y });
        }
      },
      measureText(text) {
        return { width: String(text).length * 6 };
      },
      createLinearGradient() {
        return { addColorStop() {} };
      },
      drawImage(...args) {
        if (tag === "offscreen") {
          offscreenDrawCalls.push(args);
        }
      },
    };
  }

  class MockElement {
    constructor(id, tagName = "div") {
      this.id = id;
      this.tagName = tagName.toUpperCase();
      this.hidden = false;
      this.disabled = false;
      this.value = "";
      this.textContent = "";
      this.innerHTML = "";
      this.classList = new MockClassList();
      this._listeners = new Map();
      this._capturedPointers = new Set();
      this.children = [];
      this.width = canvasWidth;
      this.height = canvasHeight;
      this._rect = { left: 0, top: 0, width: canvasWidth, height: canvasHeight };
      this._ctx = null;
      this.readyState = 4;
      this.videoWidth = 640;
      this.videoHeight = 480;
      this.srcObject = null;
    }

    addEventListener(type, fn) {
      if (!this._listeners.has(type)) {
        this._listeners.set(type, []);
      }
      this._listeners.get(type).push(fn);
    }

    dispatchEvent(evt) {
      const eventObj = { target: this, ...evt };
      const handlers = this._listeners.get(eventObj.type) || [];
      for (const fn of [...handlers]) {
        fn.call(this, eventObj);
      }
      return true;
    }

    setPointerCapture(pointerId) {
      this._capturedPointers.add(pointerId);
    }

    hasPointerCapture(pointerId) {
      return this._capturedPointers.has(pointerId);
    }

    releasePointerCapture(pointerId) {
      if (!this._capturedPointers.has(pointerId)) {
        throw new Error(`InvalidPointerId: ${pointerId} is not captured`);
      }
      this._capturedPointers.delete(pointerId);
      // Real browsers fire lostpointercapture when capture is released;
      // firing synchronously here strictly tests the lostpointercapture trap.
      this.dispatchEvent({ type: "lostpointercapture", pointerId });
    }

    getBoundingClientRect() {
      return { ...this._rect };
    }

    getContext() {
      if (!this._ctx) {
        const tag = this.id === "videoCanvas" ? "videoCanvas" : this.id ? this.id : "offscreen";
        this._ctx = make2dContext(tag);
      }
      return this._ctx;
    }

    toDataURL() {
      return "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/";
    }

    appendChild(child) {
      this.children.push(child);
      return child;
    }

    click() {
      this.dispatchEvent({ type: "click" });
    }

    async play() {}
  }

  const elements = new Map();
  const knownDefaults = {
    inputFs: "100",
    inputFreqMin: "1.0",
    inputFreqMax: "15.0",
    inputAlpha: "0",
    speedSelect: "1",
    timelineSlider: "0",
  };

  function getEl(id) {
    if (!elements.has(id)) {
      const tag = id.endsWith("Canvas") ? "canvas" : id === "cameraVideo" ? "video" : "div";
      const el = new MockElement(id, tag);
      if (Object.prototype.hasOwnProperty.call(knownDefaults, id)) {
        el.value = knownDefaults[id];
      }
      elements.set(id, el);
    }
    return elements.get(id);
  }

  class MockImage {
    constructor() {
      this.complete = true;
      this.naturalWidth = canvasWidth;
      this.naturalHeight = canvasHeight;
      this._src = "";
      this.onload = null;
    }
    set src(val) {
      this._src = val;
      if (String(val).startsWith("data:image/")) {
        this.naturalWidth = 160;
        this.naturalHeight = 128;
      }
      this.complete = true;
      if (typeof this.onload === "function") {
        this.onload();
      }
    }
    get src() {
      return this._src;
    }
  }

  const defaultFetchImpl = async (url, init = {}) => {
    fetchCalls.push({
      url: String(url),
      method: (init && init.method) || "GET",
      body: init && init.body ? String(init.body) : null,
    });
    if (options.customFetch) {
      return options.customFetch(String(url), init);
    }
    const u = String(url);
    if (u === "/api/samples") {
      return { ok: true, json: async () => ({ samples: [] }) };
    }
    if (u === "/api/video/analyze") {
      const parsed = JSON.parse(init.body);
      return {
        ok: true,
        json: async () => makeVideoPayload({
          session_id: parsed.session_id,
          fs_hz: parsed.fs_hz,
          freq_min: parsed.freq_min,
          freq_max: parsed.freq_max,
          alpha: parsed.alpha,
          roi_frac: parsed.roi_frac,
        }),
      };
    }
    if (u === "/api/camera/reset") {
      return { ok: true, json: async () => ({ reset: true }) };
    }
    if (u === "/api/camera/push-roi") {
      return {
        ok: true,
        json: async () => ({
          ready: false,
          buffered_frames: 1,
          min_frames: 32,
          fs_hz: 30.0,
        }),
      };
    }
    if (u.startsWith("/api/camera/opencv-start")) {
      return {
        ok: true,
        json: async () => ({ active: true, synthetic: true, fs_hz: 30.0, width: 160, height: 128 }),
      };
    }
    if (u.startsWith("/api/camera/opencv-poll")) {
      return {
        ok: true,
        json: async () => ({
          active: true,
          synthetic: true,
          ready: false,
          buffered_frames: 1,
          min_frames: 32,
          fs_hz: 30.0,
          frame_b64: "/9j/4AAQSkZJRgABAQAAAQABAAD/",
        }),
      };
    }
    if (u === "/api/camera/opencv-stop") {
      return { ok: true, json: async () => ({ active: false }) };
    }
    return { ok: true, json: async () => ({}) };
  };

  let nextTimerId = 1;
  const intervals = new Map();

  const windowObj = {
    devicePixelRatio: 1,
    location: { search: "" },
    navigator: options.withUserMedia
      ? {
          mediaDevices: {
            async getUserMedia() {
              return {
                getTracks() {
                  return [{ stop() {} }];
                },
              };
            },
          },
        }
      : {},
    addEventListener() {},
    setInterval(fn, ms) {
      const id = nextTimerId++;
      intervals.set(id, { fn, ms });
      return id;
    },
    clearInterval(id) {
      intervals.delete(id);
    },
    requestAnimationFrame() {
      return 1;
    },
    __PHASE_VIBRO_TEST_HOOK__(exposed) {
      hookApi = exposed;
    },
  };

  const documentObj = {
    getElementById: getEl,
    createElement(tag) {
      return new MockElement("", tag);
    },
  };

  const sandbox = {
    window: windowObj,
    document: documentObj,
    navigator: windowObj.navigator,
    Image: MockImage,
    FormData: class {},
    URLSearchParams,
    performance,
    fetch: defaultFetchImpl,
    requestAnimationFrame: windowObj.requestAnimationFrame,
    setInterval: windowObj.setInterval,
    clearInterval: windowObj.clearInterval,
    Math,
    Number,
    Array,
    Object,
    String,
    Boolean,
    JSON,
    Map,
    Set,
    Error,
    parseFloat,
    parseInt,
    console,
  };

  const appCode = fs.readFileSync(process.env.APP_JS_PATH, "utf8");
  vm.runInNewContext(appCode, sandbox, { filename: process.env.APP_JS_PATH });

  return {
    api: hookApi,
    elements,
    viewportWrap: getEl("viewportWrap"),
    videoCanvas: getEl("videoCanvas"),
    statusToast: getEl("statusToast"),
    fetchCalls,
    strokeRectCalls,
    fillTextCalls,
    offscreenDrawCalls,
    intervals,
    clearLogs() {
      fetchCalls.length = 0;
      strokeRectCalls.length = 0;
      fillTextCalls.length = 0;
      offscreenDrawCalls.length = 0;
    },
  };
}

function makeVideoPayload(overrides = {}) {
  return {
    session_id: "sess_test_01",
    filename: "synth.avi",
    num_frames: 16,
    width: 640,
    height: 360,
    container_fps: 30,
    fs_hz: 100,
    freq_min: 1.0,
    freq_max: 15.0,
    alpha: 0.0,
    has_magnified: false,
    roi_frac: [0.2, 0.25, 0.6, 0.5],
    roi_px: [128, 90, 384, 180],
    window_frames: 8,
    f_global_hz: 7.25,
    f_median_hz: 7.25,
    snr_global_db: 18.4,
    runtime_ms: 12.3,
    f_realtime_hz: new Array(16).fill(7.25),
    snr_db: new Array(16).fill(18.4),
    times_s: Array.from({ length: 16 }, (_, i) => i / 100),
    phase_signal: Array.from({ length: 16 }, (_, i) => Math.sin(i * 0.4)),
    freqs_hz: [1.0, 5.0, 7.25, 10.0, 15.0],
    spectrum: Array.from({ length: 16 }, () => [0.05, 0.2, 1.0, 0.15, 0.04]),
    ...overrides,
  };
}

async function flushAsync() {
  for (let i = 0; i < 6; i++) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}
"""


def _run_node_scenario(scenario_js: str, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute a JS scenario against the real `app.js` in Node.js and return parsed JSON output."""
    assert NODE_BIN is not None, "Node.js binary is required to run Web UI JS regression tests"
    full_script = (
        HARNESS_PRELUDE_JS
        + "\n;(async () => {\n"
        + scenario_js
        + "\n})().then((res) => {\n"
        + "  process.stdout.write(JSON.stringify(res));\n"
        + "}).catch((err) => {\n"
        + "  console.error(err && err.stack ? err.stack : String(err));\n"
        + "  process.exit(1);\n"
        + "});\n"
    )
    env = dict(**__import__("os").environ)
    env["APP_JS_PATH"] = str(APP_JS_PATH)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [NODE_BIN, "-e", full_script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        pytest.fail(f"Node harness failed (exit {proc.returncode}):\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
    return json.loads(proc.stdout)


def _approx_list(actual: list[float], expected: list[float], abs_tol: float = 1e-6) -> None:
    assert len(actual) == len(expected), f"Length mismatch: {actual} vs {expected}"
    for idx, (a, e) in enumerate(zip(actual, expected)):
        assert abs(a - e) <= abs_tol, f"Index {idx} mismatch: {actual} vs {expected}"


def test_valid_roi_drag_video_mode_forward_and_reverse() -> None:
    """Scenario 1 (Video): Forward & reverse drags >= 0.03 update state.roiFrac, canvas, and /api/video/analyze."""
    result = _run_node_scenario(
        r"""
        const h = createHarness({ canvasWidth: 640, canvasHeight: 360 });
        await flushAsync();
        h.api.applyVideoAnalysis(makeVideoPayload(), { autoPlay: false });
        await flushAsync();
        h.clearLogs();

        // 1. Forward drag: top-left (0.10, 0.15) -> bottom-right (0.55, 0.75)
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 1, button: 0, clientX: 64, clientY: 54 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 1, clientX: 352, clientY: 270 });
        const previewDuringForward = [...h.api.getActiveDrawRoi()];
        const draggingDuringMove = h.api.state.draggingRoi;

        h.strokeRectCalls.length = 0;
        h.fillTextCalls.length = 0;
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 1, clientX: 352, clientY: 270 });

        // Capture synchronous post-pointerup state BEFORE async fetch settles
        const syncForwardRoi = [...h.api.state.roiFrac];
        const syncForwardDragState = {
          draggingRoi: h.api.state.draggingRoi,
          dragStartNorm: h.api.state.dragStartNorm,
          dragCurrentNorm: h.api.state.dragCurrentNorm,
          hasCapture: h.viewportWrap.hasPointerCapture(1),
        };
        const syncForwardCanvasRect = h.strokeRectCalls[h.strokeRectCalls.length - 1];
        const syncHudTexts = h.fillTextCalls.map((t) => t.text);

        await flushAsync();
        const forwardAnalyzeCalls = h.fetchCalls.filter((c) => c.url === "/api/video/analyze");
        const forwardAnalyzeBody = JSON.parse(forwardAnalyzeCalls[0].body);

        // 2. Reverse drag: bottom-right (0.85, 0.80) -> top-left (0.35, 0.20)
        h.clearLogs();
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 2, button: 0, clientX: 544, clientY: 288 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 2, clientX: 224, clientY: 72 });
        h.strokeRectCalls.length = 0;
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 2, clientX: 224, clientY: 72 });

        const syncReverseRoi = [...h.api.state.roiFrac];
        const syncReverseDragState = {
          draggingRoi: h.api.state.draggingRoi,
          dragStartNorm: h.api.state.dragStartNorm,
          dragCurrentNorm: h.api.state.dragCurrentNorm,
          hasCapture: h.viewportWrap.hasPointerCapture(2),
        };
        const syncReverseCanvasRect = h.strokeRectCalls[h.strokeRectCalls.length - 1];

        await flushAsync();
        const reverseAnalyzeCalls = h.fetchCalls.filter((c) => c.url === "/api/video/analyze");
        const reverseAnalyzeBody = JSON.parse(reverseAnalyzeCalls[0].body);

        // 3. Exact 0.03 threshold drag (0.20 -> 0.23 on both axes, enforcing min 0.05 ROI box size)
        h.clearLogs();
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 3, button: 0, clientX: 128, clientY: 72 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 3, clientX: 147.2, clientY: 82.8 });
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 3, clientX: 147.2, clientY: 82.8 });
        const thresholdRoi = [...h.api.state.roiFrac];
        await flushAsync();
        const thresholdAnalyzeCount = h.fetchCalls.filter((c) => c.url === "/api/video/analyze").length;

        return {
          draggingDuringMove,
          previewDuringForward,
          syncForwardRoi,
          syncForwardDragState,
          syncForwardCanvasRect,
          syncHudTexts,
          forwardAnalyzeCount: forwardAnalyzeCalls.length,
          forwardAnalyzeRoi: forwardAnalyzeBody.roi_frac,
          syncReverseRoi,
          syncReverseDragState,
          syncReverseCanvasRect,
          reverseAnalyzeCount: reverseAnalyzeCalls.length,
          reverseAnalyzeRoi: reverseAnalyzeBody.roi_frac,
          thresholdRoi,
          thresholdAnalyzeCount,
        };
        """
    )

    assert result["draggingDuringMove"] is True
    _approx_list(result["previewDuringForward"], [0.10, 0.15, 0.45, 0.60])
    _approx_list(result["syncForwardRoi"], [0.10, 0.15, 0.45, 0.60])
    assert result["syncForwardDragState"] == {
        "draggingRoi": False,
        "dragStartNorm": None,
        "dragCurrentNorm": None,
        "hasCapture": False,
    }
    _approx_list(result["syncForwardCanvasRect"], [64.0, 54.0, 288.0, 216.0])
    assert "ROI" in result["syncHudTexts"]
    assert any("Frame 1/16" in t for t in result["syncHudTexts"])
    assert result["forwardAnalyzeCount"] == 1
    _approx_list(result["forwardAnalyzeRoi"], [0.10, 0.15, 0.45, 0.60])

    _approx_list(result["syncReverseRoi"], [0.35, 0.20, 0.50, 0.60])
    assert result["syncReverseDragState"] == {
        "draggingRoi": False,
        "dragStartNorm": None,
        "dragCurrentNorm": None,
        "hasCapture": False,
    }
    _approx_list(result["syncReverseCanvasRect"], [224.0, 72.0, 320.0, 216.0])
    assert result["reverseAnalyzeCount"] == 1
    _approx_list(result["reverseAnalyzeRoi"], [0.35, 0.20, 0.50, 0.60])

    _approx_list(result["thresholdRoi"], [0.20, 0.20, 0.05, 0.05])
    assert result["thresholdAnalyzeCount"] == 1


def test_valid_roi_drag_camera_modes_browser_and_opencv() -> None:
    """Scenario 1 (Camera): Valid ROI drag updates pushBrowserCameraRoi and /api/camera/opencv-poll."""
    result = _run_node_scenario(
        r"""
        // Part A: Browser getUserMedia mode -> pushBrowserCameraRoi -> /api/camera/push-roi
        const hBrowser = createHarness({ canvasWidth: 640, canvasHeight: 480, withUserMedia: true });
        await flushAsync();
        await hBrowser.api.startCamera();
        await flushAsync();
        // Render once so renderRect matches 640x480 cameraVideo
        hBrowser.api.renderVideoViewport();
        hBrowser.clearLogs();

        // Drag [0.25, 0.20] -> [0.75, 0.70] on 640x480
        hBrowser.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 10, button: 0, clientX: 160, clientY: 96 });
        hBrowser.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 10, clientX: 480, clientY: 336 });
        hBrowser.strokeRectCalls.length = 0;
        hBrowser.fillTextCalls.length = 0;
        hBrowser.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 10, clientX: 480, clientY: 336 });

        const browserRoiAfterUp = [...hBrowser.api.state.roiFrac];
        const browserDragCleaned = {
          draggingRoi: hBrowser.api.state.draggingRoi,
          dragStartNorm: hBrowser.api.state.dragStartNorm,
          dragCurrentNorm: hBrowser.api.state.dragCurrentNorm,
        };
        const browserCanvasRect = hBrowser.strokeRectCalls[hBrowser.strokeRectCalls.length - 1];
        const browserHudTexts = hBrowser.fillTextCalls.map((t) => t.text);

        await flushAsync();
        const browserResetCalls = hBrowser.fetchCalls.filter((c) => c.url === "/api/camera/reset");
        const browserPushCalls = hBrowser.fetchCalls.filter((c) => c.url === "/api/camera/push-roi");
        const browserPushBody = JSON.parse(browserPushCalls[0].body);
        const cropArgs = hBrowser.offscreenDrawCalls[0].slice(1, 5);

        // Part B: Backend OpenCV / synthetic mode -> pollBackendCamera -> /api/camera/opencv-poll
        const hBackend = createHarness({ canvasWidth: 640, canvasHeight: 512, withUserMedia: false });
        await flushAsync();
        await hBackend.api.startCamera();
        await hBackend.api.pollBackendCamera();
        await flushAsync();
        hBackend.api.renderVideoViewport();
        hBackend.clearLogs();

        // Reverse drag [0.90, 0.85] -> [0.40, 0.25] on 640x512 (fits 160x128 exactly at 4x scale)
        hBackend.viewportWrap.dispatchEvent({
          type: "pointerdown",
          pointerId: 11,
          button: 0,
          clientX: 576,
          clientY: 435.2,
        });
        hBackend.viewportWrap.dispatchEvent({
          type: "pointermove",
          pointerId: 11,
          clientX: 256,
          clientY: 128,
        });
        hBackend.viewportWrap.dispatchEvent({
          type: "pointerup",
          pointerId: 11,
          clientX: 256,
          clientY: 128,
        });

        const backendRoiAfterUp = [...hBackend.api.state.roiFrac];
        const backendDragCleaned = {
          draggingRoi: hBackend.api.state.draggingRoi,
          dragStartNorm: hBackend.api.state.dragStartNorm,
          dragCurrentNorm: hBackend.api.state.dragCurrentNorm,
        };

        await flushAsync();
        const backendResetCalls = hBackend.fetchCalls.filter((c) => c.url === "/api/camera/reset");
        const backendPollCalls = hBackend.fetchCalls.filter((c) => c.url.startsWith("/api/camera/opencv-poll"));

        return {
          browserRoiAfterUp,
          browserDragCleaned,
          browserCanvasRect,
          browserHudTexts,
          browserStatus: hBrowser.statusToast.textContent,
          browserResetCount: browserResetCalls.length,
          browserPushCount: browserPushCalls.length,
          browserPushRoi: browserPushBody.roi_frac,
          cropArgs,
          backendRoiAfterUp,
          backendDragCleaned,
          backendResetCount: backendResetCalls.length,
          backendPollUrls: backendPollCalls.map((c) => c.url),
        };
        """
    )

    _approx_list(result["browserRoiAfterUp"], [0.25, 0.20, 0.50, 0.50])
    assert result["browserDragCleaned"] == {
        "draggingRoi": False,
        "dragStartNorm": None,
        "dragCurrentNorm": None,
    }
    _approx_list(result["browserCanvasRect"], [160.0, 96.0, 320.0, 240.0])
    assert any("LIVE CAMERA" in t for t in result["browserHudTexts"])
    assert result["browserResetCount"] == 1
    assert result["browserPushCount"] >= 1
    _approx_list(result["browserPushRoi"], [0.25, 0.20, 0.50, 0.50])
    assert result["cropArgs"] == [160, 96, 320, 240]

    _approx_list(result["backendRoiAfterUp"], [0.40, 0.25, 0.50, 0.60])
    assert result["backendDragCleaned"] == {
        "draggingRoi": False,
        "dragStartNorm": None,
        "dragCurrentNorm": None,
    }
    assert result["backendResetCount"] == 1
    assert len(result["backendPollUrls"]) >= 1
    assert "roi=0.4000,0.2500,0.5000,0.6000" in result["backendPollUrls"][0]


def test_too_small_drag_and_accidental_click_preserve_roi() -> None:
    """Scenario 2: Too-small drags (< 0.03 on either axis) preserve old ROI, clear drag state, no re-analysis."""
    result = _run_node_scenario(
        r"""
        const h = createHarness({ canvasWidth: 640, canvasHeight: 360 });
        await flushAsync();
        const initialRoi = [0.22, 0.28, 0.52, 0.44];
        h.api.applyVideoAnalysis(makeVideoPayload({ roi_frac: initialRoi }), { autoPlay: false });
        await flushAsync();
        h.clearLogs();

        const cases = [
          // Accidental click (dx = 0, dy = 0)
          { id: 1, x1: 200, y1: 120, x2: 200, y2: 120 },
          // Micro jitter (dx = 0.015, dy = 0.02)
          { id: 2, x1: 200, y1: 120, x2: 209.6, y2: 127.2 },
          // Wide X but too-thin Y (dx = 0.30, dy = 0.02 < 0.03)
          { id: 3, x1: 100, y1: 100, x2: 292, y2: 107.2 },
          // Tall Y but too-narrow X (dx = 0.02 < 0.03, dy = 0.30)
          { id: 4, x1: 100, y1: 100, x2: 112.8, y2: 208 },
        ];

        const snapshots = [];
        for (const c of cases) {
          h.strokeRectCalls.length = 0;
          h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: c.id, button: 0, clientX: c.x1, clientY: c.y1 });
          h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: c.id, clientX: c.x2, clientY: c.y2 });
          h.strokeRectCalls.length = 0;
          h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: c.id, clientX: c.x2, clientY: c.y2 });
          await flushAsync();
          snapshots.push({
            roiFrac: [...h.api.state.roiFrac],
            activeDrawRoi: [...h.api.getActiveDrawRoi()],
            draggingRoi: h.api.state.draggingRoi,
            dragStartNorm: h.api.state.dragStartNorm,
            dragCurrentNorm: h.api.state.dragCurrentNorm,
            hasCapture: h.viewportWrap.hasPointerCapture(c.id),
            lastCanvasRect: h.strokeRectCalls[h.strokeRectCalls.length - 1],
          });
        }

        // Also check too-small drag in Camera mode does not call /api/camera/reset
        const hCam = createHarness({ canvasWidth: 640, canvasHeight: 480, withUserMedia: true });
        await flushAsync();
        await hCam.api.startCamera();
        await flushAsync();
        hCam.api.renderVideoViewport();
        hCam.clearLogs();

        hCam.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 5, button: 0, clientX: 300, clientY: 200 });
        hCam.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 5, clientX: 305, clientY: 205 });
        await flushAsync();

        return {
          snapshots,
          videoFetchCount: h.fetchCalls.length,
          cameraResetCount: hCam.fetchCalls.filter((c) => c.url === "/api/camera/reset").length,
          cameraState: {
            roiFrac: [...hCam.api.state.roiFrac],
            draggingRoi: hCam.api.state.draggingRoi,
            dragStartNorm: hCam.api.state.dragStartNorm,
            dragCurrentNorm: hCam.api.state.dragCurrentNorm,
          },
        };
        """
    )

    expected_roi = [0.22, 0.28, 0.52, 0.44]
    expected_canvas = [0.22 * 640, 0.28 * 360, 0.52 * 640, 0.44 * 360]
    for snap in result["snapshots"]:
        _approx_list(snap["roiFrac"], expected_roi)
        _approx_list(snap["activeDrawRoi"], expected_roi)
        assert snap["draggingRoi"] is False
        assert snap["dragStartNorm"] is None
        assert snap["dragCurrentNorm"] is None
        assert snap["hasCapture"] is False
        _approx_list(snap["lastCanvasRect"], expected_canvas)

    assert result["videoFetchCount"] == 0
    assert result["cameraResetCount"] == 0
    _approx_list(result["cameraState"]["roiFrac"], [0.2, 0.25, 0.6, 0.5])
    assert result["cameraState"]["draggingRoi"] is False
    assert result["cameraState"]["dragStartNorm"] is None
    assert result["cameraState"]["dragCurrentNorm"] is None


def test_pointercancel_and_unexpected_lostpointercapture_mid_drag() -> None:
    """Scenario 3: pointercancel (and unexpected lostpointercapture) mid-drag cancels cleanly without re-analysis."""
    result = _run_node_scenario(
        r"""
        const h = createHarness({ canvasWidth: 640, canvasHeight: 360 });
        await flushAsync();
        const oldRoi = [0.18, 0.24, 0.55, 0.48];
        h.api.applyVideoAnalysis(makeVideoPayload({ roi_frac: oldRoi }), { autoPlay: false });
        await flushAsync();
        h.clearLogs();

        // Start a large valid drag, then fire pointercancel mid-drag
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 7, button: 0, clientX: 64, clientY: 36 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 7, clientX: 512, clientY: 288 });
        const midDragPreview = [...h.api.getActiveDrawRoi()];

        h.strokeRectCalls.length = 0;
        h.viewportWrap.dispatchEvent({ type: "pointercancel", pointerId: 7 });
        const afterCancelRect = h.strokeRectCalls[h.strokeRectCalls.length - 1];
        const afterCancelState = {
          roiFrac: [...h.api.state.roiFrac],
          draggingRoi: h.api.state.draggingRoi,
          dragStartNorm: h.api.state.dragStartNorm,
          dragCurrentNorm: h.api.state.dragCurrentNorm,
          hasCapture: h.viewportWrap.hasPointerCapture(7),
        };

        // Stray pointerup after pointercancel must be a complete no-op
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 7, clientX: 512, clientY: 288 });
        await flushAsync();

        // Also test unexpected mid-drag lostpointercapture (e.g. OS focus steal)
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 8, button: 0, clientX: 96, clientY: 54 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 8, clientX: 480, clientY: 300 });
        h.viewportWrap.dispatchEvent({ type: "lostpointercapture", pointerId: 8 });
        await flushAsync();

        const afterLostCaptureState = {
          roiFrac: [...h.api.state.roiFrac],
          draggingRoi: h.api.state.draggingRoi,
          dragStartNorm: h.api.state.dragStartNorm,
          dragCurrentNorm: h.api.state.dragCurrentNorm,
        };

        return {
          midDragPreview,
          afterCancelRect,
          afterCancelState,
          afterLostCaptureState,
          fetchCount: h.fetchCalls.length,
        };
        """
    )

    old_roi = [0.18, 0.24, 0.55, 0.48]
    _approx_list(result["midDragPreview"], [0.10, 0.10, 0.70, 0.70])
    _approx_list(result["afterCancelState"]["roiFrac"], old_roi)
    assert result["afterCancelState"]["draggingRoi"] is False
    assert result["afterCancelState"]["dragStartNorm"] is None
    assert result["afterCancelState"]["dragCurrentNorm"] is None
    assert result["afterCancelState"]["hasCapture"] is False
    _approx_list(result["afterCancelRect"], [0.18 * 640, 0.24 * 360, 0.55 * 640, 0.48 * 360])

    _approx_list(result["afterLostCaptureState"]["roiFrac"], old_roi)
    assert result["afterLostCaptureState"]["draggingRoi"] is False
    assert result["afterLostCaptureState"]["dragStartNorm"] is None
    assert result["afterLostCaptureState"]["dragCurrentNorm"] is None
    assert result["fetchCount"] == 0


def test_out_of_bounds_drag_clamped_to_unit_bounds() -> None:
    """Scenario 4: Drags starting/ending outside [0, 1] clamp cleanly to valid [x, y, w, h] within [0, 1]."""
    result = _run_node_scenario(
        r"""
        const h = createHarness({ canvasWidth: 640, canvasHeight: 360 });
        await flushAsync();
        h.api.applyVideoAnalysis(makeVideoPayload(), { autoPlay: false });
        await flushAsync();
        h.clearLogs();

        // 1. Full out-of-bounds drag: (-150, -90) -> (900, 600) => [0, 0, 1, 1]
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 21, button: 0, clientX: -150, clientY: -90 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 21, clientX: 900, clientY: 600 });
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 21, clientX: 900, clientY: 600 });
        const fullClampRoi = [...h.api.state.roiFrac];
        await flushAsync();

        // 2. Reverse partial out-of-bounds: beyond bottom-right (800, 500) -> interior (160, 90) => [0.25, 0.25, 0.75, 0.75]
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 22, button: 0, clientX: 800, clientY: 500 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 22, clientX: 160, clientY: 90 });
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 22, clientX: 160, clientY: 90 });
        const partialReverseRoi = [...h.api.state.roiFrac];
        await flushAsync();

        // 3. Near bottom-right boundary drag: (0.96, 0.96) -> outside (800, 500) => [0.95, 0.95, 0.05, 0.05]
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 23, button: 0, clientX: 614.4, clientY: 345.6 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 23, clientX: 800, clientY: 500 });
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 23, clientX: 800, clientY: 500 });
        const cornerClampRoi = [...h.api.state.roiFrac];
        await flushAsync();

        // 4. Direct helper test with extreme out-of-bounds values
        const directHelperRoi = h.api.computeDragRoi([-2.5, 4.2], [3.1, -1.7]);

        return {
          fullClampRoi,
          partialReverseRoi,
          cornerClampRoi,
          directHelperRoi,
        };
        """
    )

    _approx_list(result["fullClampRoi"], [0.0, 0.0, 1.0, 1.0])
    _approx_list(result["partialReverseRoi"], [0.25, 0.25, 0.75, 0.75])
    _approx_list(result["cornerClampRoi"], [0.95, 0.95, 0.05, 0.05])
    _approx_list(result["directHelperRoi"], [0.0, 0.0, 1.0, 1.0])

    for key in ("fullClampRoi", "partialReverseRoi", "cornerClampRoi", "directHelperRoi"):
        rx, ry, rw, rh = result[key]
        assert 0.0 <= rx <= 1.0
        assert 0.0 <= ry <= 1.0
        assert 0.05 <= rw <= 1.0
        assert 0.05 <= rh <= 1.0
        assert rx + rw <= 1.0 + 1e-9
        assert ry + rh <= 1.0 + 1e-9


def test_roi_drag_end_to_end_with_live_python_server(live_server, tmp_path: Path) -> None:
    """End-to-end integration: Node `app.js` ROI drag -> live Python server `/api/video/analyze` & `/api/camera/opencv-poll`."""
    server, base_url = live_server

    ds = generate_synthetic_vibration(
        num_frames=48,
        height=64,
        width=64,
        fs=60.0,
        frequencies=[6.25],
        amplitudes=[0.18],
        alpha=0.0,
        noise_std=0.0,
        channels=3,
        seed=42,
    )
    avi_path = tmp_path / "e2e_roi_drag.avi"
    save_video(avi_path, ds.frames, fps=30.0)

    req = urllib.request.Request(
        f"{base_url}/api/video/upload?fs=60&freq_min=2.0&freq_max=15.0&alpha=0.0",
        data=avi_path.read_bytes(),
        headers={"Content-Type": "application/octet-stream", "X-Filename": avi_path.name},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        assert resp.status == 200
        initial_video_data = json.loads(resp.read().decode("utf-8"))

    session_id = initial_video_data["session_id"]

    result = _run_node_scenario(
        r"""
        const baseUrl = process.env.LIVE_SERVER_URL;
        const initialData = JSON.parse(process.env.INITIAL_VIDEO_JSON);

        const h = createHarness({
          canvasWidth: 640,
          canvasHeight: 640,
          withUserMedia: false,
          customFetch: async (url, init = {}) => {
            if (url.startsWith("/api/camera/opencv-start") && !url.includes("synthetic=1")) {
              return { ok: false, status: 503, json: async () => ({ error: "no physical webcam" }) };
            }
            return globalThis.fetch(baseUrl + url, init);
          },
        });

        h.api.applyVideoAnalysis(initialData, { autoPlay: false });
        h.api.renderVideoViewport();

        // Drag new ROI [0.125, 0.25, 0.625, 0.5] on 640x640 video
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 31, button: 0, clientX: 80, clientY: 160 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 31, clientX: 480, clientY: 480 });
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 31, clientX: 480, clientY: 480 });

        // Wait for live /api/video/analyze HTTP round-trip
        for (let i = 0; i < 60; i++) {
          await new Promise((r) => setTimeout(r, 25));
          if (
            h.api.state.videoData &&
            Math.abs(h.api.state.videoData.roi_frac[0] - 0.125) < 1e-3 &&
            h.elements.get("loadingOverlay").hidden
          ) {
            break;
          }
        }
        const videoRoiAfterLiveAnalyze = [...h.api.state.roiFrac];
        const videoFreqHz = h.api.state.videoData.f_global_hz;

        // Switch to Camera mode (falls back to live synthetic backend OpenCV camera) and drag ROI
        await h.api.startCamera();
        await h.api.pollBackendCamera();
        h.api.renderVideoViewport();
        h.clearLogs();

        // renderRect for 160x128 inside 640x640 is { x: 0, y: 64, w: 640, h: 512 }
        // Drag from (192, 192) -> (576, 448) => norm (0.30, 0.25) -> (0.90, 0.75) => [0.30, 0.25, 0.60, 0.50]
        h.viewportWrap.dispatchEvent({ type: "pointerdown", pointerId: 32, button: 0, clientX: 192, clientY: 192 });
        h.viewportWrap.dispatchEvent({ type: "pointermove", pointerId: 32, clientX: 576, clientY: 448 });
        h.viewportWrap.dispatchEvent({ type: "pointerup", pointerId: 32, clientX: 576, clientY: 448 });

        for (let i = 0; i < 40; i++) {
          await new Promise((r) => setTimeout(r, 25));
          if (h.fetchCalls.some((c) => c.url.startsWith("/api/camera/opencv-poll"))) {
            break;
          }
        }
        const cameraPollUrls = h.fetchCalls
          .filter((c) => c.url.startsWith("/api/camera/opencv-poll"))
          .map((c) => c.url);
        const cameraRoiAfterDrag = [...h.api.state.roiFrac];
        h.api.stopCamera();

        return {
          videoRoiAfterLiveAnalyze,
          videoFreqHz,
          cameraRoiAfterDrag,
          cameraPollUrls,
        };
        """,
        extra_env={
            "LIVE_SERVER_URL": base_url,
            "INITIAL_VIDEO_JSON": json.dumps(initial_video_data),
        },
    )

    _approx_list(result["videoRoiAfterLiveAnalyze"], [0.125, 0.25, 0.625, 0.5], abs_tol=1e-3)
    assert abs(result["videoFreqHz"] - 6.25) < 0.12

    sess = server.app_state.get_session(session_id)
    assert sess is not None and sess.last_analysis is not None
    _approx_list(sess.last_analysis["roi_frac"], [0.125, 0.25, 0.625, 0.5], abs_tol=1e-3)

    _approx_list(result["cameraRoiAfterDrag"], [0.30, 0.25, 0.60, 0.50], abs_tol=1e-3)
    assert len(result["cameraPollUrls"]) >= 1
    assert "roi=0.3000,0.2500,0.6000,0.5000" in result["cameraPollUrls"][0]
