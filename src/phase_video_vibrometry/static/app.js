(() => {
  "use strict";

  // DOM Elements
  const btnCamera = document.getElementById("btnCamera");
  const btnCameraLabel = document.getElementById("btnCameraLabel");
  const btnUpload = document.getElementById("btnUpload");
  const fileInput = document.getElementById("fileInput");
  const sampleWrap = document.getElementById("sampleWrap");
  const sampleSelect = document.getElementById("sampleSelect");

  const inputFs = document.getElementById("inputFs");
  const inputFreqMin = document.getElementById("inputFreqMin");
  const inputFreqMax = document.getElementById("inputFreqMax");
  const inputAlpha = document.getElementById("inputAlpha");
  const btnReanalyze = document.getElementById("btnReanalyze");
  const statusToast = document.getElementById("statusToast");

  const videoMetaBadge = document.getElementById("videoMetaBadge");
  const btnViewOrig = document.getElementById("btnViewOrig");
  const btnViewMag = document.getElementById("btnViewMag");
  const viewportWrap = document.getElementById("viewportWrap");
  const videoCanvas = document.getElementById("videoCanvas");
  const cameraVideo = document.getElementById("cameraVideo");
  const emptyOverlay = document.getElementById("emptyOverlay");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingText = document.getElementById("loadingText");

  const btnPlayPause = document.getElementById("btnPlayPause");
  const timelineSlider = document.getElementById("timelineSlider");
  const frameCounter = document.getElementById("frameCounter");
  const speedSelect = document.getElementById("speedSelect");

  const kpiFreqNow = document.getElementById("kpiFreqNow");
  const kpiSnrNow = document.getElementById("kpiSnrNow");
  const kpiFreqMed = document.getElementById("kpiFreqMed");
  const spectrumMeta = document.getElementById("spectrumMeta");
  const waveformMeta = document.getElementById("waveformMeta");
  const spectrumCanvas = document.getElementById("spectrumCanvas");
  const waveformCanvas = document.getElementById("waveformCanvas");

  const videoCtx = videoCanvas.getContext("2d");
  const specCtx = spectrumCanvas.getContext("2d");
  const waveCtx = waveformCanvas.getContext("2d");

  // Offscreen canvas for cropping camera ROI
  const roiOffscreen = document.createElement("canvas");
  const roiOffCtx = roiOffscreen.getContext("2d");

  // Application State
  const state = {
    mode: "idle", // "idle" | "video" | "camera"
    roiFrac: [0.2, 0.25, 0.6, 0.5],
    renderRect: { x: 0, y: 0, w: 640, h: 360 },

    // Video mode state
    videoData: null,
    viewKind: "original", // "original" | "magnified"
    currentFrame: 0,
    isPlaying: false,
    playbackSpeed: 1.0,
    lastFrameTs: 0,
    frameCache: { original: new Map(), magnified: new Map() },

    // Camera mode state
    cameraStream: null,
    cameraBackendMode: false, // true when using OpenCV / synthetic fallback
    cameraBackendImg: null,
    cameraPushBusy: false,
    cameraPushTimer: null,
    cameraLiveData: null,
    cameraFreqHistory: [],

    // ROI drag state
    draggingRoi: false,
    dragStartNorm: null,
    dragCurrentNorm: null,
  };

  function setStatus(msg, tone = "neutral") {
    statusToast.textContent = msg;
    statusToast.classList.remove("is-error", "is-live");
    if (tone === "error") statusToast.classList.add("is-error");
    if (tone === "live") statusToast.classList.add("is-live");
  }

  function setLoading(show, text = "Đang phân tích V5 CSP…") {
    loadingOverlay.hidden = !show;
    loadingText.textContent = text;
  }

  function resizeHiDpiCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { width: rect.width, height: rect.height, dpr };
  }

  function computeFitRect(srcW, srcH, dstW, dstH) {
    if (!srcW || !srcH || !dstW || !dstH) {
      return { x: 0, y: 0, w: dstW, h: dstH };
    }
    const scale = Math.min(dstW / srcW, dstH / srcH);
    const w = srcW * scale;
    const h = srcH * scale;
    return { x: (dstW - w) * 0.5, y: (dstH - h) * 0.5, w, h };
  }

  // ---- Sample Video Discovery ----
  async function loadSamplesList() {
    try {
      const resp = await fetch("/api/samples");
      if (!resp.ok) return;
      const data = await resp.json();
      const samples = data.samples || [];
      if (samples.length === 0) return;

      sampleSelect.innerHTML = '<option value="">Thử video mẫu…</option>';
      for (const s of samples) {
        const opt = document.createElement("option");
        opt.value = s.name;
        opt.textContent = `${s.filename} (${s.fs_hz} Hz)`;
        sampleSelect.appendChild(opt);
      }
      sampleWrap.hidden = false;
    } catch (_) {
      // Optional convenience feature; ignore errors.
    }
  }

  // ---- Video Frame Cache ----
  function getFrameImage(kind, idx) {
    if (!state.videoData) return null;
    const sid = state.videoData.session_id;
    const effectiveKind = kind === "magnified" && state.videoData.has_magnified ? "magnified" : "original";
    const cache = state.frameCache[effectiveKind];
    if (cache.has(idx)) {
      return cache.get(idx);
    }
    const img = new Image();
    cache.set(idx, img);
    img.onload = () => {
      if (state.mode === "video" && state.currentFrame === idx) {
        renderVideoViewport();
      }
    };
    img.src = `/api/video/frame/${sid}/${effectiveKind}/${idx}`;
    return img;
  }

  function preloadFramesAround(centerIdx, radius = 12) {
    if (!state.videoData) return;
    const n = state.videoData.num_frames;
    for (let offset = 0; offset <= radius; offset++) {
      const idx = (centerIdx + offset) % n;
      getFrameImage(state.viewKind, idx);
    }
  }

  function applyVideoAnalysis(data, options = {}) {
    stopCamera();
    clearDragState();
    state.mode = "video";
    state.videoData = data;
    state.roiFrac =
      Array.isArray(data.roi_frac) && data.roi_frac.length === 4
        ? [...data.roi_frac]
        : options.fallbackRoiFrac
          ? [...options.fallbackRoiFrac]
          : [0.2, 0.25, 0.6, 0.5];
    state.frameCache.original.clear();
    state.frameCache.magnified.clear();

    const targetFrame = Number.isInteger(options.initialFrame)
      ? Math.max(0, Math.min(options.initialFrame, data.num_frames - 1))
      : 0;
    state.currentFrame = targetFrame;

    inputFs.value = data.fs_hz;
    inputFreqMin.value = data.freq_min;
    inputFreqMax.value = data.freq_max;
    inputAlpha.value = data.alpha;
    btnReanalyze.disabled = false;

    btnViewMag.disabled = !data.has_magnified;
    if (options.initialView === "magnified" && data.has_magnified) {
      setViewKind("magnified");
    } else if (!data.has_magnified) {
      setViewKind("original");
    }

    timelineSlider.min = "0";
    timelineSlider.max = String(Math.max(0, data.num_frames - 1));
    timelineSlider.value = String(targetFrame);
    timelineSlider.disabled = false;
    btnPlayPause.disabled = false;
    speedSelect.disabled = false;
    emptyOverlay.hidden = true;

    videoMetaBadge.textContent = `${data.filename} · ${data.num_frames} frames · ${data.fs_hz} Hz`;
    spectrumMeta.textContent = `Cửa sổ W=${data.window_frames} frames · Nội suy Parabol`;
    waveformMeta.textContent = `Đồng bộ từng khung hình · ${data.runtime_ms} ms`;

    state.isPlaying = options.autoPlay !== false;
    btnPlayPause.textContent = state.isPlaying ? "⏸" : "▶";
    state.lastFrameTs = performance.now();

    preloadFramesAround(targetFrame, 24);
    syncAllViews();
    setStatus(
      `Đã phân tích ${data.filename}: f = ${data.f_global_hz.toFixed(2)} Hz (SNR ${data.snr_global_db.toFixed(1)} dB)`,
      "live"
    );
  }

  function setViewKind(kind) {
    state.viewKind = kind;
    btnViewOrig.classList.toggle("active", kind === "original");
    btnViewMag.classList.toggle("active", kind === "magnified");
    if (state.mode === "video") {
      preloadFramesAround(state.currentFrame, 16);
      renderVideoViewport();
    }
  }

  // ---- Upload & Re-analyze ----
  async function handleFileUpload(file) {
    if (!file) return;
    setLoading(true, `Đang giải mã & phân tích ${file.name}…`);
    setStatus(`Đang tải lên ${file.name}…`);
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      fd.append("alpha", String(parseFloat(inputAlpha.value) || 0));
      const resp = await fetch("/api/video/upload", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Upload thất bại.");
      applyVideoAnalysis(data);
    } catch (err) {
      setStatus(`Lỗi: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  async function loadSampleVideo(sampleName, options = {}) {
    if (!sampleName) return;
    setLoading(true, `Đang phân tích mẫu ${sampleName}…`);
    setStatus(`Đang nạp video mẫu ${sampleName}…`);
    try {
      const resp = await fetch("/api/video/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: sampleName }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Không thể nạp video mẫu.");
      applyVideoAnalysis(data, options);
    } catch (err) {
      setStatus(`Lỗi: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  async function reanalyzeCurrentVideo() {
    if (state.mode !== "video" || !state.videoData) return;
    setLoading(true, "Đang tính lại V5 CSP trên vùng ROI & thông số mới…");
    try {
      const requestedRoi = [...state.roiFrac];
      const body = {
        session_id: state.videoData.session_id,
        fs_hz: parseFloat(inputFs.value) || state.videoData.fs_hz,
        freq_min: parseFloat(inputFreqMin.value) || 0.5,
        freq_max: parseFloat(inputFreqMax.value) || 10.0,
        alpha: parseFloat(inputAlpha.value) || 0.0,
        roi_frac: requestedRoi,
      };
      const resp = await fetch("/api/video/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Phân tích lại thất bại.");
      applyVideoAnalysis(data, {
        initialFrame: Math.min(state.currentFrame, data.num_frames - 1),
        initialView: state.viewKind,
        autoPlay: state.isPlaying,
        fallbackRoiFrac: requestedRoi,
      });
    } catch (err) {
      setStatus(`Lỗi: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  // ---- Live Camera Mode ----
  async function startCamera() {
    stopCamera();
    state.mode = "camera";
    state.videoData = null;
    state.cameraLiveData = null;
    state.cameraFreqHistory = [];

    btnPlayPause.disabled = true;
    timelineSlider.disabled = true;
    speedSelect.disabled = true;
    btnReanalyze.disabled = true;
    btnViewMag.disabled = true;
    setViewKind("original");
    frameCounter.textContent = "LIVE";

    btnCamera.classList.add("is-active");
    btnCameraLabel.textContent = "Tắt Camera";
    emptyOverlay.hidden = true;
    videoMetaBadge.textContent = "Camera trực tiếp · 30 FPS";
    setStatus("Đang khởi động Camera…");

    // Reset server ring buffer
    await fetch("/api/camera/reset", { method: "POST" }).catch(() => {});

    // Prefer browser getUserMedia for zero-latency local preview
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
          audio: false,
        });
        state.cameraStream = stream;
        state.cameraBackendMode = false;
        cameraVideo.srcObject = stream;
        await cameraVideo.play();
        setStatus("Camera đang chạy · Đang tích lũy khung hình ROI…", "live");
        state.cameraPushTimer = window.setInterval(pushBrowserCameraRoi, 55);
        return;
      } catch (_) {
        // Fallback to backend OpenCV / synthetic camera
      }
    }

    // Backend OpenCV fallback
    try {
      const startResp = await fetch("/api/camera/opencv-start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ synthetic: false }),
      });
      if (!startResp.ok) {
        // Fallback to synthetic stream if no physical webcam is attached
        const synthResp = await fetch("/api/camera/opencv-start?synthetic=1&freq=4.25&fs=30", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ synthetic: true, freq_hz: 4.25, fs_hz: 30.0 }),
        });
        if (!synthResp.ok) throw new Error("Không thể khởi động camera.");
        videoMetaBadge.textContent = "Camera mô phỏng (4.25 Hz)";
        setStatus("Không thấy webcam vật lý · Đang chạy Camera mô phỏng 4.25 Hz", "live");
      } else {
        videoMetaBadge.textContent = "Camera OpenCV trực tiếp";
        setStatus("Camera OpenCV đang chạy · Đang tích lũy khung hình…", "live");
      }
      state.cameraBackendMode = true;
      state.cameraPushTimer = window.setInterval(pollBackendCamera, 70);
    } catch (err) {
      stopCamera();
      setStatus(`Không thể bật Camera: ${err.message}`, "error");
    }
  }

  function stopCamera() {
    clearDragState();
    if (state.cameraPushTimer !== null) {
      clearInterval(state.cameraPushTimer);
      state.cameraPushTimer = null;
    }
    if (state.cameraStream) {
      for (const track of state.cameraStream.getTracks()) {
        track.stop();
      }
      state.cameraStream = null;
      cameraVideo.srcObject = null;
    }
    if (state.cameraBackendMode) {
      state.cameraBackendMode = false;
      fetch("/api/camera/opencv-stop", { method: "POST" }).catch(() => {});
    }
    btnCamera.classList.remove("is-active");
    btnCameraLabel.textContent = "Bật Camera";

    if (state.mode === "camera") {
      state.mode = "idle";
      emptyOverlay.hidden = false;
      videoMetaBadge.textContent = "Chưa có nguồn";
      setStatus("Đã tắt Camera");
      renderVideoViewport();
    }
  }

  async function pushBrowserCameraRoi() {
    if (state.mode !== "camera" || state.cameraPushBusy) return;
    if (cameraVideo.readyState < 2 || !cameraVideo.videoWidth) return;

    state.cameraPushBusy = true;
    try {
      const vw = cameraVideo.videoWidth;
      const vh = cameraVideo.videoHeight;
      const [fx, fy, fw, fh] = state.roiFrac;
      const sx = Math.min(Math.max(0, Math.round(fx * vw)), Math.max(0, vw - 1));
      const sy = Math.min(Math.max(0, Math.round(fy * vh)), Math.max(0, vh - 1));
      const sw = Math.min(Math.max(16, Math.round(fw * vw)), Math.max(1, vw - sx));
      const sh = Math.min(Math.max(16, Math.round(fh * vh)), Math.max(1, vh - sy));

      const targetW = 64;
      const targetH = Math.max(24, Math.min(64, Math.round((sh / sw) * 64) & ~1));
      roiOffscreen.width = targetW;
      roiOffscreen.height = targetH;
      roiOffCtx.drawImage(cameraVideo, sx, sy, sw, sh, 0, 0, targetW, targetH);

      const dataUrl = roiOffscreen.toDataURL("image/jpeg", 0.85);
      const resp = await fetch("/api/camera/push-roi", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          timestamp_s: performance.now() / 1000.0,
          image_b64: dataUrl,
          roi_frac: [...state.roiFrac],
          freq_min: parseFloat(inputFreqMin.value) || 0.5,
          freq_max: parseFloat(inputFreqMax.value) || 10.0,
          window_frames: 64,
        }),
      });
      if (resp.ok) {
        handleCameraAnalysis(await resp.json());
      }
    } catch (_) {
      // Ignore transient frame drop
    } finally {
      state.cameraPushBusy = false;
    }
  }

  async function pollBackendCamera() {
    if (state.mode !== "camera" || !state.cameraBackendMode || state.cameraPushBusy) return;
    state.cameraPushBusy = true;
    try {
      const fMin = parseFloat(inputFreqMin.value) || 0.5;
      const fMax = parseFloat(inputFreqMax.value) || 10.0;
      const roiParam = state.roiFrac.map((v) => v.toFixed(4)).join(",");
      const url = `/api/camera/opencv-poll?freq_min=${fMin}&freq_max=${fMax}&roi=${roiParam}`;
      const resp = await fetch(url);
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.frame_b64) {
        const img = new Image();
        img.onload = () => {
          state.cameraBackendImg = img;
        };
        img.src = `data:image/jpeg;base64,${data.frame_b64}`;
      }
      handleCameraAnalysis(data);
    } catch (_) {
      // Ignore transient poll error
    } finally {
      state.cameraPushBusy = false;
    }
  }

  function handleCameraAnalysis(data) {
    state.cameraLiveData = data;
    if (data.ready) {
      state.cameraFreqHistory.push(data.f_realtime_hz);
      if (state.cameraFreqHistory.length > 45) state.cameraFreqHistory.shift();
      inputFs.value = data.fs_hz;
      spectrumMeta.textContent = `Camera fs ≈ ${data.fs_hz.toFixed(1)} Hz · ${data.buffered_frames} mẫu`;
      waveformMeta.textContent = `Sóng pha trực tiếp trong vùng ROI`;
      setStatus(
        `Camera Live: ${data.f_realtime_hz.toFixed(2)} Hz · SNR ${data.snr_db.toFixed(1)} dB`,
        "live"
      );
      renderCharts();
    } else {
      setStatus(
        `Đang tích lũy khung hình Camera (${data.buffered_frames}/${data.min_frames})…`,
        "live"
      );
      kpiFreqNow.innerHTML = `${data.buffered_frames}/${data.min_frames} <small>frames</small>`;
      kpiSnrNow.innerHTML = `--.- <small>dB</small>`;
    }
  }

  // ---- Drawing: Video Viewport + ROI Overlay ----
  function renderVideoViewport() {
    const { width, height, dpr } = resizeHiDpiCanvas(videoCanvas);
    videoCtx.save();
    videoCtx.scale(dpr, dpr);
    videoCtx.fillStyle = "#0f172a";
    videoCtx.fillRect(0, 0, width, height);

    let drawn = false;
    let srcW = 0;
    let srcH = 0;

    if (state.mode === "video" && state.videoData) {
      const img = getFrameImage(state.viewKind, state.currentFrame);
      if (img && img.complete && img.naturalWidth > 0) {
        srcW = img.naturalWidth;
        srcH = img.naturalHeight;
        state.renderRect = computeFitRect(srcW, srcH, width, height);
        videoCtx.drawImage(img, state.renderRect.x, state.renderRect.y, state.renderRect.w, state.renderRect.h);
        drawn = true;
      }
    } else if (state.mode === "camera") {
      if (!state.cameraBackendMode && cameraVideo.readyState >= 2 && cameraVideo.videoWidth > 0) {
        srcW = cameraVideo.videoWidth;
        srcH = cameraVideo.videoHeight;
        state.renderRect = computeFitRect(srcW, srcH, width, height);
        videoCtx.drawImage(
          cameraVideo,
          state.renderRect.x,
          state.renderRect.y,
          state.renderRect.w,
          state.renderRect.h
        );
        drawn = true;
      } else if (state.cameraBackendMode && state.cameraBackendImg) {
        srcW = state.cameraBackendImg.naturalWidth;
        srcH = state.cameraBackendImg.naturalHeight;
        state.renderRect = computeFitRect(srcW, srcH, width, height);
        videoCtx.drawImage(
          state.cameraBackendImg,
          state.renderRect.x,
          state.renderRect.y,
          state.renderRect.w,
          state.renderRect.h
        );
        drawn = true;
      }
    }

    if (drawn) {
      // Draw ROI box
      const roi = getActiveDrawRoi();
      const r = state.renderRect;
      const rx = r.x + roi[0] * r.w;
      const ry = r.y + roi[1] * r.h;
      const rw = roi[2] * r.w;
      const rh = roi[3] * r.h;

      videoCtx.save();
      videoCtx.strokeStyle = state.viewKind === "magnified" ? "#34d399" : "#38bdf8";
      videoCtx.lineWidth = 2;
      videoCtx.setLineDash([6, 4]);
      videoCtx.strokeRect(rx, ry, rw, rh);
      videoCtx.setLineDash([]);
      videoCtx.fillStyle = state.viewKind === "magnified" ? "rgba(52,211,153,0.08)" : "rgba(56,189,248,0.08)";
      videoCtx.fillRect(rx, ry, rw, rh);

      // ROI pill label
      const label = "ROI";
      videoCtx.font = "600 11px Inter, Segoe UI, system-ui, sans-serif";
      const tw = videoCtx.measureText(label).width + 12;
      const ly = Math.max(r.y + 4, ry - 22);
      videoCtx.fillStyle = "rgba(15, 23, 42, 0.82)";
      roundRect(videoCtx, rx, ly, tw, 18, 4);
      videoCtx.fill();
      videoCtx.fillStyle = state.viewKind === "magnified" ? "#34d399" : "#38bdf8";
      videoCtx.fillText(label, rx + 6, ly + 12.5);
      videoCtx.restore();

      // Bottom-left HUD badge
      let hudText = "";
      if (state.mode === "video" && state.videoData) {
        const tMs = (state.videoData.times_s[state.currentFrame] || 0) * 1000.0;
        const modeTag = state.viewKind === "magnified" ? `α=${state.videoData.alpha}×` : "Gốc";
        hudText = `Frame ${state.currentFrame + 1}/${state.videoData.num_frames} · t = ${tMs.toFixed(1)} ms · ${modeTag}`;
      } else if (state.mode === "camera") {
        hudText = "● LIVE CAMERA · Kéo chuột để đổi ROI";
      }
      if (hudText) {
        videoCtx.font = "600 11.5px Inter, Segoe UI, system-ui, sans-serif";
        const hw = videoCtx.measureText(hudText).width + 16;
        videoCtx.fillStyle = "rgba(15, 23, 42, 0.78)";
        roundRect(videoCtx, 10, height - 30, hw, 22, 6);
        videoCtx.fill();
        videoCtx.fillStyle = "#f8fafc";
        videoCtx.fillText(hudText, 18, height - 15);
      }
    }

    videoCtx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  // ---- Drawing: Live Spectrum & Synchronized Phase Waveform ----
  function renderCharts() {
    let freqs = null;
    let spec = null;
    let fNow = null;
    let snrNow = null;
    let fMed = null;
    let fMin = parseFloat(inputFreqMin.value) || 0.5;
    let fMax = parseFloat(inputFreqMax.value) || 10.0;
    let phase = null;
    let times = null;
    let curIdx = -1;
    let winFrames = 0;

    if (state.mode === "video" && state.videoData) {
      const d = state.videoData;
      const k = state.currentFrame;
      freqs = d.freqs_hz;
      spec = d.spectrum[k];
      fNow = d.f_realtime_hz[k];
      snrNow = d.snr_db[k];
      fMed = d.f_median_hz;
      fMin = d.freq_min;
      fMax = d.freq_max;
      phase = d.phase_signal;
      times = d.times_s;
      curIdx = k;
      winFrames = d.window_frames;
    } else if (state.mode === "camera" && state.cameraLiveData && state.cameraLiveData.ready) {
      const c = state.cameraLiveData;
      freqs = c.freqs_hz;
      spec = c.spectrum;
      fNow = c.f_realtime_hz;
      snrNow = c.snr_db;
      fMin = c.freq_min;
      fMax = c.freq_max;
      phase = c.phase_signal;
      times = c.times_s;
      curIdx = phase ? phase.length - 1 : -1;
      if (state.cameraFreqHistory.length > 0) {
        const sorted = [...state.cameraFreqHistory].sort((a, b) => a - b);
        fMed = sorted[Math.floor(sorted.length / 2)];
      } else {
        fMed = fNow;
      }
    }

    if (fNow !== null) {
      kpiFreqNow.innerHTML = `${fNow.toFixed(2)} <small>Hz</small>`;
      kpiSnrNow.innerHTML = `${snrNow.toFixed(1)} <small>dB</small>`;
      kpiFreqMed.innerHTML = `${(fMed ?? fNow).toFixed(2)} <small>Hz</small>`;
    } else {
      kpiFreqNow.innerHTML = `--.-- <small>Hz</small>`;
      kpiSnrNow.innerHTML = `--.- <small>dB</small>`;
      kpiFreqMed.innerHTML = `--.-- <small>Hz</small>`;
    }

    drawSpectrumChart(freqs, spec, fNow, fMin, fMax);
    drawWaveformChart(times, phase, curIdx, winFrames);
  }

  function drawSpectrumChart(freqs, spec, fPeak, fMin, fMax) {
    const { width, height, dpr } = resizeHiDpiCanvas(spectrumCanvas);
    const ctx = specCtx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const pad = { top: 18, right: 28, bottom: 28, left: 44 };
    const plotW = Math.max(10, width - pad.left - pad.right);
    const plotH = Math.max(10, height - pad.top - pad.bottom);

    // Gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
    }

    if (!freqs || !spec || freqs.length < 2) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 12px Inter, Segoe UI, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Phổ tần số sẽ hiển thị tại đây khi phát video hoặc bật camera", width * 0.5, height * 0.5);
      ctx.restore();
      return;
    }

    const xLo = freqs[0];
    const xHi = freqs[freqs.length - 1];
    const xSpan = Math.max(1e-6, xHi - xLo);
    const toX = (f) => pad.left + ((f - xLo) / xSpan) * plotW;
    const toY = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

    // Shaded passband
    const bx1 = Math.max(pad.left, toX(fMin));
    const bx2 = Math.min(pad.left + plotW, toX(fMax));
    if (bx2 > bx1) {
      ctx.fillStyle = "rgba(37, 99, 235, 0.07)";
      ctx.fillRect(bx1, pad.top, bx2 - bx1, plotH);
    }

    // Spectrum area fill
    ctx.beginPath();
    ctx.moveTo(toX(freqs[0]), pad.top + plotH);
    for (let i = 0; i < freqs.length; i++) {
      ctx.lineTo(toX(freqs[i]), toY(spec[i]));
    }
    ctx.lineTo(toX(freqs[freqs.length - 1]), pad.top + plotH);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
    grad.addColorStop(0, "rgba(37, 99, 235, 0.28)");
    grad.addColorStop(1, "rgba(37, 99, 235, 0.02)");
    ctx.fillStyle = grad;
    ctx.fill();

    // Spectrum stroke
    ctx.beginPath();
    for (let i = 0; i < freqs.length; i++) {
      const px = toX(freqs[i]);
      const py = toY(spec[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Peak marker line + pill badge
    if (fPeak !== null && fPeak >= xLo && fPeak <= xHi) {
      const px = toX(fPeak);
      ctx.save();
      ctx.strokeStyle = "#e11d48";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#e11d48";
      ctx.beginPath();
      ctx.arc(px, pad.top + 2, 4, 0, Math.PI * 2);
      ctx.fill();

      const pill = `${fPeak.toFixed(2)} Hz`;
      ctx.font = "700 11px Inter, Segoe UI, system-ui, sans-serif";
      const pw = ctx.measureText(pill).width + 12;
      const pillX = px + pw + 10 < pad.left + plotW ? px + 7 : px - pw - 7;
      ctx.fillStyle = "#fff1f2";
      ctx.strokeStyle = "#fda4af";
      ctx.lineWidth = 1;
      roundRect(ctx, pillX, pad.top + 3, pw, 19, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#be123c";
      ctx.textAlign = "left";
      ctx.fillText(pill, pillX + 6, pad.top + 15.5);
      ctx.restore();
    }

    // Axes ticks
    ctx.fillStyle = "#64748b";
    ctx.font = "500 10.5px Inter, Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("1.0", pad.left - 6, pad.top + 4);
    ctx.fillText("0.5", pad.left - 6, pad.top + plotH * 0.5 + 3);
    ctx.fillText("0.0", pad.left - 6, pad.top + plotH + 3);

    const tickCount = 5;
    for (let i = 0; i <= tickCount; i++) {
      const fVal = xLo + (xSpan * i) / tickCount;
      const tx = pad.left + (plotW * i) / tickCount;
      const decimals = xSpan < 5 ? 2 : 1;
      ctx.textAlign = i === 0 ? "left" : i === tickCount ? "right" : "center";
      ctx.fillText(`${fVal.toFixed(decimals)} Hz`, tx, height - 8);
    }

    ctx.restore();
  }

  function drawWaveformChart(times, phase, curIdx, winFrames) {
    const { width, height, dpr } = resizeHiDpiCanvas(waveformCanvas);
    const ctx = waveCtx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const pad = { top: 14, right: 28, bottom: 26, left: 44 };
    const plotW = Math.max(10, width - pad.left - pad.right);
    const plotH = Math.max(10, height - pad.top - pad.bottom);

    // Zero line
    const midY = pad.top + plotH * 0.5;
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, midY);
    ctx.lineTo(pad.left + plotW, midY);
    ctx.stroke();

    if (!phase || !times || phase.length < 2) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 12px Inter, Segoe UI, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Sóng pha Δφ(t) sẽ đồng bộ với từng khung hình video", width * 0.5, height * 0.5);
      ctx.restore();
      return;
    }

    let maxAbs = 1e-5;
    for (let i = 0; i < phase.length; i++) {
      const a = Math.abs(phase[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const yLim = maxAbs * 1.22;
    const n = phase.length;
    const toX = (i) => pad.left + (i / Math.max(1, n - 1)) * plotW;
    const toY = (v) => pad.top + (0.5 - v / (2 * yLim)) * plotH;

    // Active STFT window highlight (video mode)
    if (winFrames > 0 && curIdx >= 0) {
      const half = Math.floor(winFrames / 2);
      const start = Math.max(0, Math.min(curIdx - half, n - winFrames));
      const end = Math.min(n - 1, start + winFrames - 1);
      const wx1 = toX(start);
      const wx2 = toX(end);
      ctx.fillStyle = "rgba(37, 99, 235, 0.09)";
      ctx.fillRect(wx1, pad.top, Math.max(2, wx2 - wx1), plotH);
    }

    // Phase waveform line
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = toX(i);
      const py = toY(phase[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "#059669";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Synchronized playhead cursor
    if (curIdx >= 0 && curIdx < n) {
      const cx = toX(curIdx);
      const cy = toY(phase[curIdx]);
      ctx.strokeStyle = "#e11d48";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx, pad.top);
      ctx.lineTo(cx, pad.top + plotH);
      ctx.stroke();

      ctx.fillStyle = "#e11d48";
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Axis labels
    ctx.fillStyle = "#64748b";
    ctx.font = "500 10.5px Inter, Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`+${maxAbs.toFixed(2)}`, pad.left - 6, pad.top + 8);
    ctx.fillText("0", pad.left - 6, midY + 3);
    ctx.fillText(`-${maxAbs.toFixed(2)}`, pad.left - 6, pad.top + plotH);

    const tEnd = times[times.length - 1] || 0;
    const useMs = tEnd < 2.0;
    for (let i = 0; i <= 4; i++) {
      const idx = Math.round(((n - 1) * i) / 4);
      const tVal = times[idx] || 0;
      const label = useMs ? `${(tVal * 1000).toFixed(0)} ms` : `${tVal.toFixed(2)} s`;
      ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
      ctx.fillText(label, toX(idx), height - 7);
    }

    ctx.restore();
  }

  function syncAllViews() {
    if (state.mode === "video" && state.videoData) {
      timelineSlider.value = String(state.currentFrame);
      frameCounter.textContent = `${state.currentFrame + 1} / ${state.videoData.num_frames}`;
    }
    renderVideoViewport();
    renderCharts();
  }

  // ---- Interactive ROI Dragging on Video Canvas ----
  const MIN_ROI_DRAG_DELTA = 0.03 - 1e-9;

  function clamp01(v) {
    return Math.max(0, Math.min(1, v));
  }

  function pointerToVideoNorm(evt) {
    if (!evt || !Number.isFinite(evt.clientX) || !Number.isFinite(evt.clientY)) {
      return null;
    }
    const rect = videoCanvas.getBoundingClientRect();
    const px = evt.clientX - rect.left;
    const py = evt.clientY - rect.top;
    const r = state.renderRect;
    if (!r.w || !r.h) return null;
    const nx = clamp01((px - r.x) / r.w);
    const ny = clamp01((py - r.y) / r.h);
    return [nx, ny];
  }

  function computeDragRoi(startNorm, currentNorm) {
    const x1 = clamp01(startNorm[0]);
    const y1 = clamp01(startNorm[1]);
    const x2 = clamp01(currentNorm[0]);
    const y2 = clamp01(currentNorm[1]);
    const rawW = Math.max(0.05, Math.abs(x2 - x1));
    const rawH = Math.max(0.05, Math.abs(y2 - y1));
    const x = Math.max(0, Math.min(Math.min(x1, x2), 1 - rawW));
    const y = Math.max(0, Math.min(Math.min(y1, y2), 1 - rawH));
    const w = Math.max(0.05, Math.min(rawW, 1 - x));
    const h = Math.max(0.05, Math.min(rawH, 1 - y));
    return [x, y, w, h];
  }

  function getActiveDrawRoi() {
    if (state.draggingRoi && state.dragStartNorm && state.dragCurrentNorm) {
      return computeDragRoi(state.dragStartNorm, state.dragCurrentNorm);
    }
    return state.roiFrac;
  }

  function releaseViewportPointerCapture(pointerId) {
    if (pointerId === undefined || pointerId === null) return;
    try {
      if (
        typeof viewportWrap.hasPointerCapture === "function" &&
        !viewportWrap.hasPointerCapture(pointerId)
      ) {
        return;
      }
      if (typeof viewportWrap.releasePointerCapture === "function") {
        viewportWrap.releasePointerCapture(pointerId);
      }
    } catch (_) {
      // Ignore if pointer capture is already released or unsupported.
    }
  }

  function clearDragState(pointerId) {
    state.draggingRoi = false;
    state.dragStartNorm = null;
    state.dragCurrentNorm = null;
    releaseViewportPointerCapture(pointerId);
  }

  function cancelRoiDrag(evt) {
    if (!state.draggingRoi) return;
    clearDragState(evt ? evt.pointerId : undefined);
    renderVideoViewport();
  }

  async function applyCameraRoiChange() {
    state.cameraFreqHistory = [];
    state.cameraLiveData = null;
    renderCharts();
    setStatus("Đã cập nhật vùng ROI · Đang đo lại trên Camera…", "live");
    try {
      await fetch("/api/camera/reset", { method: "POST" });
    } catch (_) {
      // Ignore transient reset error.
    }
    if (state.mode !== "camera") return;
    if (state.cameraBackendMode) {
      await pollBackendCamera();
    } else {
      await pushBrowserCameraRoi();
    }
  }

  viewportWrap.addEventListener("pointerdown", (evt) => {
    if (state.mode === "idle") return;
    if (evt.button !== undefined && evt.button !== 0) return;
    const norm = pointerToVideoNorm(evt);
    if (!norm) return;
    state.draggingRoi = true;
    state.dragStartNorm = norm;
    state.dragCurrentNorm = norm;
    if (evt.pointerId !== undefined && typeof viewportWrap.setPointerCapture === "function") {
      try {
        viewportWrap.setPointerCapture(evt.pointerId);
      } catch (_) {
        // Ignore synthetic events without active browser pointer state.
      }
    }
  });

  viewportWrap.addEventListener("pointermove", (evt) => {
    if (!state.draggingRoi) return;
    const norm = pointerToVideoNorm(evt);
    if (!norm) return;
    state.dragCurrentNorm = norm;
    renderVideoViewport();
  });

  viewportWrap.addEventListener("pointerup", (evt) => {
    if (!state.draggingRoi) return;
    const endNorm = pointerToVideoNorm(evt);
    if (endNorm) {
      state.dragCurrentNorm = endNorm;
    }

    const startNorm = state.dragStartNorm;
    const currentNorm = state.dragCurrentNorm;
    const dx = startNorm && currentNorm ? Math.abs(currentNorm[0] - startNorm[0]) : 0;
    const dy = startNorm && currentNorm ? Math.abs(currentNorm[1] - startNorm[1]) : 0;
    const isValidDrag = Boolean(
      startNorm && currentNorm && dx >= MIN_ROI_DRAG_DELTA && dy >= MIN_ROI_DRAG_DELTA
    );
    const nextRoi = isValidDrag ? computeDragRoi(startNorm, currentNorm) : null;

    clearDragState(evt.pointerId);

    if (!isValidDrag || !nextRoi) {
      renderVideoViewport();
      return;
    }

    state.roiFrac = nextRoi;
    renderVideoViewport();

    if (state.mode === "camera") {
      applyCameraRoiChange();
    } else if (state.mode === "video") {
      reanalyzeCurrentVideo();
    }
  });

  viewportWrap.addEventListener("pointercancel", cancelRoiDrag);
  viewportWrap.addEventListener("lostpointercapture", cancelRoiDrag);

  // Click on waveform to seek video frame directly
  waveformCanvas.addEventListener("click", (evt) => {
    if (state.mode !== "video" || !state.videoData) return;
    const rect = waveformCanvas.getBoundingClientRect();
    const x = evt.clientX - rect.left;
    const padLeft = 42;
    const padRight = 16;
    const frac = Math.max(0, Math.min(1, (x - padLeft) / Math.max(1, rect.width - padLeft - padRight)));
    state.currentFrame = Math.round(frac * (state.videoData.num_frames - 1));
    preloadFramesAround(state.currentFrame, 8);
    syncAllViews();
  });

  // ---- Main Animation Loop (requestAnimationFrame) ----
  function tick(now) {
    if (state.mode === "video" && state.videoData && state.isPlaying) {
      const displayFps = Math.max(8, Math.min(state.videoData.container_fps || 30, 30));
      const frameIntervalMs = 1000.0 / (displayFps * state.playbackSpeed);
      if (now - state.lastFrameTs >= frameIntervalMs) {
        state.lastFrameTs = now;
        state.currentFrame = (state.currentFrame + 1) % state.videoData.num_frames;
        preloadFramesAround(state.currentFrame, 10);
        syncAllViews();
      }
    } else if (state.mode === "camera") {
      renderVideoViewport();
    }
    requestAnimationFrame(tick);
  }

  // ---- Event Listeners ----
  btnCamera.addEventListener("click", () => {
    if (state.mode === "camera") stopCamera();
    else startCamera();
  });

  btnUpload.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFileUpload(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  sampleSelect.addEventListener("change", () => {
    const name = sampleSelect.value;
    if (name) {
      loadSampleVideo(name);
      sampleSelect.value = "";
    }
  });

  btnReanalyze.addEventListener("click", reanalyzeCurrentVideo);

  btnViewOrig.addEventListener("click", () => setViewKind("original"));
  btnViewMag.addEventListener("click", () => {
    if (!btnViewMag.disabled) setViewKind("magnified");
  });

  btnPlayPause.addEventListener("click", () => {
    if (state.mode !== "video" || !state.videoData) return;
    state.isPlaying = !state.isPlaying;
    btnPlayPause.textContent = state.isPlaying ? "⏸" : "▶";
    state.lastFrameTs = performance.now();
  });

  timelineSlider.addEventListener("input", () => {
    if (state.mode !== "video" || !state.videoData) return;
    state.currentFrame = parseInt(timelineSlider.value, 10) || 0;
    preloadFramesAround(state.currentFrame, 8);
    syncAllViews();
  });

  speedSelect.addEventListener("change", () => {
    state.playbackSpeed = parseFloat(speedSelect.value) || 1.0;
  });

  window.addEventListener("resize", () => {
    renderVideoViewport();
    renderCharts();
  });

  // ---- Initialize ----
  renderCharts();
  loadSamplesList();
  requestAnimationFrame(tick);

  // Optional URL query auto-load (e.g. ?sample=guitar&frame=120&view=magnified&autoplay=0)
  const params = new URLSearchParams(window.location.search);
  const autoSample = params.get("sample");
  if (autoSample) {
    const initFrame = params.has("frame") ? parseInt(params.get("frame"), 10) : 0;
    const initView = params.get("view") || "original";
    const autoPlay = params.get("autoplay") !== "0";
    loadSampleVideo(autoSample, {
      initialFrame: Number.isFinite(initFrame) ? initFrame : 0,
      initialView: initView,
      autoPlay,
    });
  }
  if (typeof window.__PHASE_VIBRO_TEST_HOOK__ === "function") {
    window.__PHASE_VIBRO_TEST_HOOK__({
      state,
      computeDragRoi,
      getActiveDrawRoi,
      pointerToVideoNorm,
      applyVideoAnalysis,
      reanalyzeCurrentVideo,
      startCamera,
      stopCamera,
      pushBrowserCameraRoi,
      pollBackendCamera,
      renderVideoViewport,
    });
  }
})();
