# phase-video-vibrometry

Đo tần số rung kết cấu không tiếp xúc (Hz) và khuếch đại chuyển động vi mô (*Phase-Based Video Vibrometry & Motion Magnification*) bằng **Thị giác máy tính cổ điển & Xử lý tín hiệu đa tỷ lệ thuần túy**.

> **Cam kết 0% AI / ML / DL (Pure Classical CV & Signal Processing):**
> Dự án tuyệt đối **không** sử dụng bất kỳ mô hình học sâu, mạng nơ-ron hay thư viện Machine Learning nào (`torch`, `tensorflow`, `keras`, `onnx`, `scikit-learn`, `ultralytics`, `cv2.dnn`, `cv2.ml`, v.v.). Toàn bộ pipeline dựa trên phân rã `Complex Steerable Pyramid` trong miền tần số 2D, lọc số `Butterworth/IIR` không trễ pha (`sosfiltfilt`) và phân tích phổ `1D FFT / Welch PSD`, được bảo vệ xuyên suốt trên cả `src/`, `scripts/` và `pyproject.toml` bằng bài kiểm thử AST tự động `test_zero_ai_dependencies_and_imports`.

---

## Demo Trực quan: Đo Tần số Dao động Real-Time (`V5` CSP Sub-Hz Vibrometry)

![Real-Time Vibrometry Demo](docs/assets/realtime_vibrometry_demo.gif)

- **Video thực tế:** MIT CSAIL `guitar.mp4` (tốc độ lấy mẫu thực **$f_s = 600.0\text{ Hz}$**, container `29.97 fps`, dải thông `70–125 Hz`), đối chiếu song song khung hình **Original** và bản **Phase-Magnified ($\alpha = 25\times$)** trên cùng vùng đo **ROI**.
- **Đo tần số thời gian thực:** Cửa sổ trượt STFT `Hann` độ dài $W = 96$ frames (`160 ms`) kèm zero-padding $4\times$ và **nội suy đỉnh Parabol trên phổ log-magnitude** (`compute_sliding_vibrometry`), bám sát dây đàn **E2** trong khoảng **`80.38–81.30 Hz`** (trung vị `81.02 Hz`, toàn cục `80.92 Hz`, SNR tức thời `11.7–18.9 dB`).
- **Tái tạo ảnh động:** `python scripts/generate_realtime_demo_gif.py`

---

## Giao diện Trực quan Web UI (`phase-video-vibrometry ui`)

![Web UI Preview](docs/assets/web_ui_preview.png)

Ứng dụng Web UI chạy trực tiếp trên trình duyệt local (dùng thuần `http.server.ThreadingHTTPServer` của Python chuẩn — không cần cài thêm FastAPI/Flask, giữ vững **0% AI/ML/DL**), tối giản gọn nhẹ với 4 thành phần trọng tâm:

- **📷 Bật / Tắt Camera:** Đo tần số dao động thời gian thực từ webcam trình duyệt (`getUserMedia` + `RingBuffer` trên server, hỗ trợ fallback OpenCV / mô phỏng).
- **📁 Upload Video & Thử video mẫu:** Giải mã trực tiếp mọi định dạng (`.mp4`, `.avi`, `.mov`, `.mkv`) bằng OpenCV ở backend, hỗ trợ chỉnh **`Fs (Hz)`** (ví dụ `600 Hz` cho `guitar.mp4`), dải tần `min–max (Hz)` và hệ số khuếch đại pha `α`.
- **Màn hình Xem Video & Chọn ROI:** Kéo chuột trực tiếp trên khung hình để chọn vùng đo **`ROI`** và chuyển đổi tức thì giữa **Video Gốc** và **Khuếch đại Pha (`V5 CSP`)**.
- **Biểu đồ Tần số Đồng bộ:** Hiển thị **Tần số tức thời (`Hz`)**, **SNR tức thời (`dB`)**, **Phổ STFT trực tiếp** (nội suy Parabol) và **Sóng pha $\Delta\phi(t)$** có con trỏ thời gian khớp chính xác từng khung hình khi phát, tạm dừng hoặc kéo thanh tua.

```bash
# Khởi chạy Web UI và tự mở trình duyệt tại http://127.0.0.1:8000
phase-video-vibrometry ui

# Tùy chỉnh host/port hoặc tắt tự mở trình duyệt
phase-video-vibrometry ui --host 127.0.0.1 --port 8000 --no-browser
```

---

## Điểm nổi bật & Kết quả chính

- **Tái tạo hoàn hảo Complex Steerable Pyramid ($\alpha = 0$):** Max Abs Error = `1.705e-13`, RMSE = `4.747e-14`, PSNR = `314.6 dB` (vector hóa toàn bộ trục thời gian `T` trên CPU).
- **Độ chính xác đo tần số Sub-Hz vượt độ phân giải bin FFT ($\Delta f = 0.78125\text{ Hz}$):** Trên 7 kịch bản dao động vi mô tổng hợp ($A_0 \in [0.02, 0.15]\text{ px}$, nhiễu $\sigma \in [0, 4]\text{ DN}$), cấu hình đề xuất **`V5`** đạt sai số trung bình **`0.0084 Hz`** (`0.172%`) — chính xác hơn **35 lần** so với `V1–V4` (`0.2950 Hz`).
- **Khuếch đại chuyển động bền vững với nhiễu cảm biến:** Trên kênh độ chói `Y` (`YCrCb`) kèm Phase Clamping, **`V5`** đạt `38.02 dB` PSNR (`0.9644` SSIM) so với Ground-Truth giải tích, vượt `+9.82 dB` so với `V1` Linear Intensity EVM (`28.20 dB`, `0.7297` SSIM).
- **Kiểm chứng trên 4 video thực tế MIT CSAIL:** Hỗ trợ bắt buộc tham số `--fs <Hz>` ghi đè container FPS cho video high-speed (`guitar.mp4` @ `600.0 Hz` lưu ở container `29.97 fps`).

---

## Kết quả Định lượng (Trích trực tiếp từ `docs/benchmarks/`)

### 1. Bảng Ablation `V1–V5` trên 7 Kịch bản Tổng hợp Sub-Pixel

| Cấu hình | Thành phần thuật toán | Mean MAE (Hz) $\downarrow$ | Max Err (Hz) $\downarrow$ | Mean Peak SNR (dB) $\uparrow$ | Mean Mag PSNR (dB) $\uparrow$ | Mean Mag SSIM $\uparrow$ | Runtime (ms/frame) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1-linear`** | Laplacian Pyramid + Butterworth trên cường độ (Linear EVM) | `0.2950` | `0.3388` | `28.42` | `28.20` | `0.7297` | `0.572` |
| **`v2-lk`** | Shi-Tomasi + Pyramidal Lucas-Kanade Optical Flow + 1D FFT | `0.2950` | `0.3388` | `44.76` | — | — | `0.410` |
| **`v3-csp-raw`** | CSP + pha thô $\Delta\phi$ + `unwrap` + `sosfiltfilt` + Argmax | `0.2950` | `0.3388` | `48.34` | `37.23` | `0.9431` | `9.870` |
| **`v4-csp-denoised`** | `V3` + Amplitude-Weighted Spatial Smoothing ($W = A^2$) | `0.2950` | `0.3388` | `48.10` | `38.02` | `0.9644` | `11.930` |
| **`v5-csp-subbin`** | **`V4` + Parabolic Log-Magnitude Sub-bin Peak (Proposed)** | **`0.0084`** | **`0.0153`** | **`48.10`** | **`38.02`** | **`0.9644`** | `13.006` |

### 2. Đo Tần số Rung trên 4 Video Thực tế MIT CSAIL

| Video | Độ phân giải | Container FPS → True $f_s$ | $\hat{f}_{V5}$ (Hz) | Peak SNR `V5` (dB) | Dải tham chiếu vật lý | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`guitar.mp4`** | `432x192` | `29.97` → **`600.0 Hz`** | **`80.8969`** | **`27.38`** | `72.0–115.0 Hz` (Dây E2 ~82.4 Hz) | **PASS** |
| **`crane_crop.avi`** | `280x280` | `24.00` → **`24.0 Hz`** | **`0.2229`** | **`20.43`** | `0.20–0.45 Hz` (Dao động cần cẩu) | **PASS** |
| **`wrist.mp4`** | `640x352` | `30.00` → **`30.0 Hz`** | **`1.0136`** | **`16.51`** | `1.00–1.60 Hz` (Mạch cổ tay ~61 bpm) | **PASS** |
| **`baby.mp4`** | `960x544` | `30.00` → **`30.0 Hz`** | **`0.5364`** | **`15.49`** | `0.35–0.90 Hz` (Nhịp thở ~32 lần/phút) | **PASS** |

Chi tiết phân tích từng kịch bản và mã SHA-256 xem tại [docs/evaluation.md](docs/evaluation.md).

---

## Minh họa Kiểm chứng (`docs/assets/`)

### 1. Bộ lọc Complex Steerable Pyramid & Tái tạo Hoàn hảo ($\alpha = 0$)
![CSP Filter Bank and Perfect Reconstruction](docs/assets/csp_filterbank_and_reconstruction.png)

### 2. So sánh Ablation `V1–V5`, Nội suy Sub-bin & Khuếch đại Kymograph
![Synthetic Ablation V1-V5 and Kymographs](docs/assets/synthetic_ablation_vibrometry.png)

### 3. Phổ Tần số Đo trên 4 Video Thực tế MIT CSAIL
![Real Videos Vibrometry Spectra](docs/assets/real_videos_vibrometry_spectra.png)

### 4. Đối chiếu Kymograph Trước ($\alpha = 0$) và Sau Khuếch đại Pha ($\alpha > 0$)
![Motion Magnification Kymographs](docs/assets/motion_magnification_kymographs.png)

---

## Cấu trúc thư mục

```text
phase-video-vibrometry/
├── pyproject.toml                           # Cấu hình gói thuần cổ điển (NumPy, SciPy, OpenCV, Matplotlib)
├── .gitignore                               # Loại trừ data/, outputs/, video gốc; giữ docs/assets/ & docs/benchmarks/
├── README.md                                # Tổng quan, bảng kết quả và hình ảnh kiểm chứng
├── docs/
│   ├── plan.md                              # Kế hoạch kỹ thuật 5 giai đoạn
│   ├── evaluation.md                        # Báo cáo định lượng chi tiết & Ablation V1-V5
│   ├── assets/                              # 4 ảnh kiểm chứng PNG + demo GIF real-time + Web UI preview PNG
│   └── benchmarks/                          # Kết quả định lượng JSON & CSV (eval_summary.json, *.csv)
├── scripts/
│   ├── download_real_videos.py              # Tải & xác thực SHA-256 cho 4 video MIT CSAIL vào data/real_videos/
│   ├── generate_verification_assets.py      # Sinh tất định 4 ảnh kiểm chứng PNG vào docs/assets/
│   └── generate_realtime_demo_gif.py        # Sinh ảnh động GIF kiểm thử real-time vào docs/assets/
├── src/phase_video_vibrometry/
│   ├── __init__.py                          # Public API & __version__
│   ├── cli.py                               # CLI: generate-synthetic, analyze (--fs, --method), evaluate, ui
│   ├── web_ui.py                            # Local Web UI HTTP server (stdlib) + API Video/Camera thời gian thực
│   ├── static/                              # Giao diện Web UI tối giản (index.html, styles.css, app.js)
│   ├── synthetic.py                         # Bộ sinh dao động sub-pixel giải tích Fourier & GT magnified video
│   ├── metrics.py                           # MAE, Rel Error, Spectral Peak SNR (dB), PSNR, SSIM, Runtime
│   ├── baseline.py                          # Baseline V1 (Linear Intensity EVM) & V2 (Sparse LK Optical Flow)
│   ├── pyramid_csp.py                       # 2D Complex Steerable Pyramid vector hóa (Perfect Reconstruction < 1e-10)
│   ├── vibrometry.py                        # Đo tần số sub-Hz (V3/V4/V5 & sliding-window STFT + Parabolic)
│   ├── magnify.py                           # Khuếch đại chuyển động pha trên kênh Y (YCrCb) + Phase Clamping
│   ├── dataset.py                           # Quản lý & kiểm chứng SHA-256 tập video thực tế MIT CSAIL
│   └── eval.py                              # Pipeline đánh giá định lượng & xuất CSV/JSON
└── tests/
    ├── test_smoke.py                        # Smoke CLI & Zero-AI AST guard (quét src/, scripts/, pyproject.toml)
    ├── test_phase2_baseline.py              # Kiểm thử bộ sinh tổng hợp, metrics, V1/V2 & CLI --fs override
    ├── test_phase3_core.py                  # Kiểm thử CSP PR < 1e-10, V5 sub-Hz < 0.05 Hz & PSNR vượt V1
    ├── test_phase4_eval.py                  # Kiểm thử pipeline evaluate và tính nhất quán JSON/CSV
    ├── test_realtime_gif.py                 # Kiểm thử sliding-window sub-Hz (< 0.08 Hz) & xác thực demo GIF
    └── test_web_ui.py                       # Kiểm thử tích hợp Web UI server (Upload .avi, Camera ROI, CLI ui)
```

---

## Cài đặt & Tái lập Thực nghiệm từ đầu

Yêu cầu **Python >= 3.11**.

```bash
# 1. Cài đặt gói ở chế độ phát triển kèm pytest
pip install -e ".[dev]"

# 2. Tải và xác thực SHA-256 cho 4 video thực tế MIT CSAIL (lưu vào data/real_videos/, gitignored)
python scripts/download_real_videos.py

# 3. Chạy toàn bộ benchmark Ablation V1-V5 + 4 video thực tế -> docs/benchmarks/
phase-video-vibrometry evaluate --dataset-dir data/real_videos --output-dir docs/benchmarks

# 4. Sinh lại 4 ảnh kiểm chứng trực quan -> docs/assets/
python scripts/generate_verification_assets.py

# 5. Chạy phân tích đơn lẻ trên video high-speed (ví dụ guitar.mp4 với --fs 600.0)
phase-video-vibrometry analyze --input data/real_videos/guitar.mp4 --fs 600.0 \
    --method v5-csp-subbin --freq-min 70 --freq-max 125 --alpha 25 --save-video

# 6. Chạy toàn bộ bộ kiểm thử (bao gồm Zero-AI AST guard trên src/ và scripts/)
pytest -v
```

---

## Nguồn dữ liệu & Trích dẫn
- **Wu et al., SIGGRAPH 2012 (MIT CSAIL EVM):** `guitar.mp4`, `wrist.mp4`, `baby.mp4` (`https://people.csail.mit.edu/mrub/vidmag/`).
- **Wadhwa et al., SIGGRAPH 2013 (MIT CSAIL Phase-Based Motion Processing):** `crane_crop.avi` (`https://people.csail.mit.edu/nwadhwa/phase-video/`).
