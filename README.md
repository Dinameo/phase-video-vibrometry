<div align="center">

# `phase-video-vibrometry`

**Đo tần số rung kết cấu không tiếp xúc (Sub-Hz Vibrometry) và Khuếch đại Chuyển động Vi mô bằng Complex Steerable Pyramid & Xử lý Tín hiệu Pha thuần túy — 0% AI/ML/DL.**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Pure Classical CV | 0% AI/ML](https://img.shields.io/badge/Pure_Classical_CV-0%25_AI%2FML-0F766E?style=flat-square)
![Pytest 34 passed](https://img.shields.io/badge/Pytest-34_passed-16A34A?style=flat-square&logo=pytest&logoColor=white)
![Datasets MIT CSAIL Research](https://img.shields.io/badge/Datasets-MIT_CSAIL_Research-4B5563?style=flat-square)

[Demo Trực quan](#demo-truc-quan) · [Tổng quan](#tong-quan) · [Kiến trúc & Toán học](#kien-truc-va-toan-hoc) · [Cài đặt & Quickstart](#cai-dat-va-quickstart) · [CLI & Giao diện Web UI](#cli-va-web-ui) · [Thực nghiệm & Ablation](#thuc-nghiem-va-ablation) · [Cấu trúc Thư mục](#cau-truc-thu-muc) · [Dữ liệu & Trích dẫn](#du-lieu-va-trich-dan)

</div>

---

<a id="demo-truc-quan"></a>
## Demo Trực quan

### 1. Đo Tần số Dao động Thời gian Thực (`V5` CSP Sub-Hz Vibrometry trên `guitar.mp4` @ `600 Hz`)
![Demo đo tần số rung thời gian thực và khuếch đại chuyển động pha trên video dây đàn guitar](docs/assets/realtime_vibrometry_demo.gif)
> Video thực tế MIT CSAIL `guitar.mp4` (tốc độ lấy mẫu thực $f_s = 600.0\text{ Hz}$, container `29.97 fps`, dải thông `70–125 Hz`): đối chiếu song song khung hình **Original** và bản **Phase-Magnified** ($\alpha = 25$) trên cùng vùng đo **ROI**. Cửa sổ trượt STFT `Hann` ($N_w = 96$ frames, zero-padding $4\times$) kết hợp **nội suy đỉnh Parabol trên phổ log-magnitude** bám sát dao động dây đàn **E2** trong khoảng **`80.38–81.30 Hz`** (trung vị `81.02 Hz`, toàn cục `80.92 Hz`, SNR tức thời `11.7–18.9 dB`). Tái tạo trực tiếp qua `python scripts/generate_realtime_demo_gif.py`.

### 2. Giao diện Web UI Trực quan (`phase-video-vibrometry ui`)
![Ảnh chụp giao diện Web UI đo tần số rung thời gian thực và phân tích video](docs/assets/web_ui_preview.png)
> Ứng dụng Web UI local chạy bằng thuần `http.server.ThreadingHTTPServer` của Python chuẩn (không cần FastAPI/Flask, giữ vững **0% AI/ML/DL**) gồm 4 khối chức năng trọng tâm: **Bật/Tắt Camera** đo live từ webcam, **Upload Video** (`.mp4`, `.avi`, `.mov`, `.mkv`) tùy chỉnh `Fs (Hz)` & dải tần `min–max (Hz)`, **Màn hình chọn vùng ROI** chuyển đổi tức thì giữa Video Gốc / Khuếch đại Pha (`V5 CSP`), và **Biểu đồ đồng bộ khung hình** (Tần số tức thời `Hz`, SNR `dB`, Phổ STFT Parabol và Sóng pha $\Delta\phi{(t)}$).

---

<a id="tong-quan"></a>
## Tổng quan & Triết lý 0% AI/ML

Các dao động cơ học công nghiệp, nhịp mạch hay cộng hưởng dây đàn thường có biên độ nhỏ hơn `0.1 pixel` — hoàn toàn vô hình trước mắt thường và dễ bị nhiễu cảm biến lấn át nếu chỉ dùng khuếch đại cường độ tuyến tính (*Linear EVM*).

`phase-video-vibrometry` giải quyết đồng thời hai bài toán **đo tần số rung không tiếp xúc độ chính xác Sub-Hz** và **khuếch đại chuyển động vi mô bền vững với nhiễu** hoàn toàn bằng toán học cổ điển:

- **Tất định, không cần huấn luyện, chạy 100% CPU:** Toàn bộ Complex Steerable Pyramid được vector hóa theo trục thời gian `T` bằng NumPy/SciPy, đạt **Perfect Reconstruction** ($\alpha = 0$) với `Max Abs Error = 1.705e-13`, `RMSE = 4.747e-14`, `PSNR = 314.6 dB`.
- **Vượt giới hạn phân giải bin FFT rời rạc:** Nội suy Parabol trên phổ log-magnitude (`V5`) hạ sai số đo tần số trung bình từ `0.2950 Hz` xuống **`0.0084 Hz`** (chính xác hơn **35 lần**, vượt xa độ phân giải bin $\Delta f = 0.78125\text{ Hz}$).
- **Chống khuếch đại nhiễu cảm biến:** Thao tác trên pha cục bộ thay vì cường độ sáng kèm làm mượt trọng số biên độ ($W = A^2$) và `Phase Clamping` giúp `V5` đạt **`38.02 dB` PSNR** (`0.9644` SSIM), vượt `+9.82 dB` so với Linear EVM (`28.20 dB`).
- **Hỗ trợ chuẩn video tốc độ cao (High-Speed Slow-Motion):** Tham số `--fs <Hz>` ghi đè container FPS để khôi phục đúng tần số vật lý (ví dụ `guitar.mp4` lưu ở `29.97 fps` nhưng tốc độ quay thực là `600.0 Hz`).
- **Cơ chế bảo vệ `Zero-AI AST Guard` tự động:** Bài kiểm thử `tests/test_smoke.py::test_zero_ai_dependencies_and_imports` quét AST toàn bộ `src/`, `scripts/` và `pyproject.toml` để đảm bảo **0%** sử dụng bất kỳ thư viện AI/ML/DL nào.

---

<a id="kien-truc-va-toan-hoc"></a>
## Kiến trúc & Cơ sở Toán học

```mermaid
flowchart TD
    I["Chuỗi khung hình Video I(x, y, t) + Tần số lấy mẫu Fs"] --> Y["Chuyển hệ màu YCrCb -> Tách kênh độ chói Y"]
    Y --> CSP["Phân rã Complex Steerable Pyramid 2D FFT (K tầng, M hướng)"]
    CSP --> PH["Trích xuất Biên độ A(x,y,t) & Độ lệch pha cục bộ Δφ(x,y,t)"]
    PH --> UNW["Gỡ cuộn pha theo thời gian (Unwrap) + Lọc băng thông Butterworth sosfiltfilt"]
    UNW --> WSM["Làm mượt không gian trọng số biên độ W = A^2 (V4/V5)"]

    WSM --> SPEC["Tổng hợp tín hiệu pha ROI -> 1D FFT / STFT cửa sổ Hann"]
    SPEC --> SUB["Nội suy đỉnh Parabol trên phổ Log-Magnitude (V5 Sub-Hz)"]
    SUB --> OUT1["Tần số rung f_hat (Hz) & Peak SNR (dB)"]

    WSM --> CLAMP["Khuếch đại pha α·Δφ_f kèm Phase Clamping |Δφ_amp| <= π"]
    CLAMP --> REC["Tổng hợp ngược CSP -> Ghép lại kênh Cr, Cb"]
    REC --> OUT2["Video khuếch đại chuyển động vi mô (magnified.avi)"]
```

### Tóm tắt Cơ sở Toán học

1. **Phân rã Complex Steerable Pyramid miền tần số 2D (`pyramid_csp.py`):**
   - Mỗi khung độ chói $Y(x,y,t)$ được biến đổi `2D FFT` và nhân với ngân hàng bộ lọc hướng giải tích nửa mặt phẳng (*raised-cosine radial & angular filters*), phân tách thành biểu diễn phức $S _ {k,\theta}(x,y,t) = A _ {k,\theta}(x,y,t)\thinspace e^{i\phi _ {k,\theta}(x,y,t)}$.
   - Theo định lý dịch pha Fourier, một chuyển động vi mô $\delta(t)$ tạo ra biến thiên pha tuyến tính $\Delta\phi _ {k,\theta}(x,y,t) \propto \omega_k \cdot \delta(t)$, trong khi nhiễu cộng cảm biến ảnh hưởng yếu hơn nhiều lên pha ở vùng có biên độ lớn.
2. **Lọc băng thông không trễ pha & Làm mượt trọng số biên độ (`vibrometry.py`, `magnify.py`):**
   - Lọc băng thông `[freq_min, freq_max]` bằng bộ lọc số `Butterworth` dạng `SOS` hai chiều (`scipy.signal.sosfiltfilt`) giữ độ trễ pha bằng `0`.
   - Khử nhiễu pha tại các vùng ít họa tiết bằng làm mượt Gaussian trọng số bình phương biên độ (với $\sigma_k = 1.25^k\thinspace\sigma$ theo tầng tỷ lệ $k$, mặc định $\sigma = 2.0\text{ px}$):

$$
\widetilde{\Delta\phi} = \frac{G _ {\sigma_k} \ast (A^2 \cdot \Delta\phi_f)}{G _ {\sigma_k} \ast A^2 + \varepsilon}
$$

3. **Ước lượng tần số Sub-Hz bằng Nội suy Parabol trên phổ Log-Magnitude (`V5`):**
   - Quanh bin cực đại $k^{\ast}$ của phổ biên độ log $L(k) = \ln(\lvert X[k] \rvert + \varepsilon)$, độ lệch dưới 1 bin được tính giải tích:

$$
\delta_k = \frac{1}{2}\thinspace\frac{L(k^{\ast} - 1) - L(k^{\ast} + 1)}{L(k^{\ast} - 1) - 2L(k^{\ast}) + L(k^{\ast} + 1)}, \qquad \hat{f} _ {V5} = (k^{\ast} + \delta_k)\thinspace\Delta f
$$

4. **Khuếch đại pha có giới hạn (`Phase Clamping`):**
   - Nhân pha đã lọc với hệ số $\alpha$ và kẹp biên độ $\lvert \alpha\thinspace \widetilde{\Delta\phi} \rvert \le \phi _ {\max}$ (mặc định $\pi\text{ rad}$) để ngăn hiện tượng gãy pha (*phase wrap artifacts*) trước khi tái tạo ngược CSP.

![Ngân hàng bộ lọc Complex Steerable Pyramid và kiểm chứng tái tạo hoàn hảo alpha=0](docs/assets/csp_filterbank_and_reconstruction.png)

---

<a id="cai-dat-va-quickstart"></a>
## Cài đặt & Quickstart 60 Giây

**Yêu cầu hệ thống:** `Python >= 3.11` (chỉ phụ thuộc `numpy`, `scipy`, `opencv-python-headless`, `matplotlib`).

```bash
# 1. Cài đặt gói ở chế độ phát triển kèm pytest
pip install -e ".[dev]"

# 2. Mở ngay giao diện Web UI tương tác (Camera live + Upload Video + Biểu đồ đồng bộ)
phase-video-vibrometry ui

# 3. Hoặc chạy nhanh qua CLI: sinh chuỗi dao động sub-pixel 7.37 Hz & đo lại bằng V5
phase-video-vibrometry generate-synthetic --output-dir outputs/synthetic --freq 7.37 --amplitude 0.10 --fs 100.0
phase-video-vibrometry analyze --input outputs/synthetic/synthetic_sequence.npz \
  --method v5-csp-subbin --freq-min 2 --freq-max 20 --alpha 15 --output-dir outputs/analyze
```

### Tái lập Toàn bộ Benchmark & Ảnh Kiểm chứng trên 4 Video Thật MIT CSAIL

```bash
# 1. Tải & xác thực SHA-256 duy nhất cho 4 video MIT CSAIL -> data/real_videos/ (gitignored)
python scripts/download_real_videos.py

# 2. Chạy toàn bộ Ablation V1-V5 (7 kịch bản tổng hợp) + 4 video thực tế -> docs/benchmarks/
phase-video-vibrometry evaluate --dataset-dir data/real_videos --output-dir docs/benchmarks

# 3. Phân tích đơn lẻ video high-speed guitar.mp4 (bắt buộc truyền --fs 600.0)
phase-video-vibrometry analyze --input data/real_videos/guitar.mp4 --fs 600.0 \
  --method v5-csp-subbin --freq-min 70 --freq-max 125 --alpha 25 --save-video

# 4. Tái sinh 4 ảnh kiểm chứng PNG + ảnh động GIF real-time -> docs/assets/
python scripts/generate_verification_assets.py
python scripts/generate_realtime_demo_gif.py
```

---

<a id="cli-va-web-ui"></a>
## Tham chiếu Lệnh CLI & Giao diện Web UI

Tất cả lệnh và cờ dưới đây được đối chiếu trực tiếp từ `phase-video-vibrometry <command> --help` (`src/phase_video_vibrometry/cli.py`):

| Lệnh | Mục đích | Các cờ chính & Giá trị mặc định |
| :--- | :--- | :--- |
| `phase-video-vibrometry --version` | Hiển thị phiên bản gói (`0.1.0`) | `--version` |
| `phase-video-vibrometry generate-synthetic` | Sinh chuỗi dao động sub-pixel giải tích Fourier có GT tần số & video khuếch đại | `--output-dir outputs/synthetic`, `--seed 42`, `--num-frames 128`, `--height 96`, `--width 96`, `--fs 100.0`, `--freq 7.37`, `--amplitude 0.10`, `--alpha 15.0`, `--noise-std 0.0`, `--channels {1,3}`, `--save-video` |
| `phase-video-vibrometry analyze` | Đo tần số rung (Hz) và tùy chọn khuếch đại chuyển động vi mô | `--input <PATH>`, `--fs` / `--fps <Hz>`, `--method {v1-linear,v2-lk,v3-csp-raw,v4-csp-denoised,v5-csp-subbin}` (mặc định `v5-csp-subbin`), `--freq-min 1.0`, `--freq-max 20.0`, `--alpha 0.0`, `--num-scales 3`, `--num-orientations 4`, `--spatial-sigma 2.0`, `--phase-limit 3.14159...`, `--output-dir outputs/analyze`, `--save-video` |
| `phase-video-vibrometry evaluate` | Chạy bộ đánh giá Ablation `V1–V5` + 4 video thật MIT CSAIL | `--dataset-dir data/real_videos`, `--output-dir docs/benchmarks`, `--output-json <PATH>`, `--skip-real`, `--auto-download` |
| `phase-video-vibrometry ui` | Khởi chạy Web UI local (Live Camera, Upload Video, ROI, biểu đồ đồng bộ) | `--host 127.0.0.1`, `--port 8000`, `--no-browser` |

### Khởi chạy Nhanh Web UI

```bash
# Khởi chạy Web UI và tự mở trình duyệt tại http://127.0.0.1:8000
phase-video-vibrometry ui

# Tùy chỉnh địa chỉ/cổng hoặc chạy nền không tự mở trình duyệt
phase-video-vibrometry ui --host 127.0.0.1 --port 8000 --no-browser
```

---

<a id="thuc-nghiem-va-ablation"></a>
## Thực nghiệm Định lượng & Nghiên cứu Ablation

Toàn bộ số liệu dưới đây khớp chính xác **100.0%** với [`docs/benchmarks/eval_summary.json`](docs/benchmarks/eval_summary.json), [`docs/benchmarks/synthetic_ablation.csv`](docs/benchmarks/synthetic_ablation.csv) và [`docs/benchmarks/real_videos_eval.csv`](docs/benchmarks/real_videos_eval.csv). Báo cáo chi tiết 7 kịch bản và mã SHA-256 xem tại [`docs/evaluation.md`](docs/evaluation.md).

### 1. Kiểm chứng Tái tạo Hoàn hảo CSP (α = 0)

| Chỉ số kiểm chứng ($\alpha = 0$) | Giá trị thực đo | Tiêu chí nghiệm thu | Trạng thái |
| :--- | :---: | :---: | :---: |
| **Max Absolute Error** $\lVert I _ {\text{rec}} - I \rVert _ \infty$ | `1.705e-13` | $\lt 10^{-10}$ | **PASS** |
| **RMSE** | `4.747e-14` | $\lt 10^{-10}$ | **PASS** |
| **Zero-Amp Reconstruction PSNR (dB)** | `314.6 dB` | $\gt 120\text{ dB}$ | **PASS** |

### 2. Bảng Ablation `V1–V5` trên 7 Kịch bản Dao động Sub-Pixel Tổng hợp

Bộ benchmark cố định seed ($N = 128$ khung, $64 \times 64$, $f_s = 100\text{ Hz}$, $\Delta f = 0.78125\text{ Hz}$, $A_0 \in \lbrace 0.02, 0.05, 0.15 \rbrace\text{ px}$, $\sigma_n \in \lbrace 0.0, 2.0, 4.0 \rbrace\text{ DN}$):

| Cấu hình | Thành phần thuật toán | Mean MAE (Hz) $\downarrow$ | Max Err (Hz) $\downarrow$ | Mean Rel Err (%) $\downarrow$ | Mean Peak SNR (dB) $\uparrow$ | Mean Mag PSNR (dB) $\uparrow$ | Mean Mag SSIM $\uparrow$ | Runtime (ms/frame) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1-linear`** | Laplacian Pyramid + Butterworth trên cường độ (Linear EVM) | `0.2950` | `0.3388` | `5.183%` | `28.42` | `28.20` | `0.7297` | `0.572` |
| **`v2-lk`** | Shi-Tomasi + Pyramidal Lucas-Kanade Optical Flow + 1D FFT | `0.2950` | `0.3388` | `5.183%` | `44.76` | — | — | `0.410` |
| **`v3-csp-raw`** | CSP + pha thô $\Delta\phi$ + `unwrap` + `sosfiltfilt` + Argmax | `0.2950` | `0.3388` | `5.183%` | `48.34` | `37.23` | `0.9431` | `9.870` |
| **`v4-csp-denoised`** | `V3` + Amplitude-Weighted Spatial Smoothing ($W = A^2$) | `0.2950` | `0.3388` | `5.183%` | `48.10` | `38.02` | `0.9644` | `11.930` |
| **`v5-csp-subbin`** | **`V4` + Parabolic Log-Magnitude Sub-bin Peak (Proposed)** | **`0.0084`** | **`0.0153`** | **`0.172%`** | **`48.10`** | **`38.02`** | **`0.9644`** | `13.006` |

![So sánh Ablation V1-V5 trên tập tổng hợp sub-pixel và kymograph khuếch đại](docs/assets/synthetic_ablation_vibrometry.png)

### 3. Đánh giá trên 4 Video Thực tế MIT CSAIL

| Video | Độ phân giải | Container FPS → True $f_s$ | Dải lọc (Hz) | $\hat{f} _ {V5}$ (Hz) | Peak SNR `V5` (dB) | $\hat{f} _ {V1}$ (Hz) / SNR `V1` | Dải tham chiếu vật lý | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`guitar.mp4`** | `432x192` | `29.97` → **`600.0 Hz`** | `70.0–125.0` | **`80.8969`** | **`27.38`** | `80.0000` / `7.94 dB` | `72.0–115.0 Hz` (Dây E2 ~82.4 Hz) | **PASS** |
| **`crane_crop.avi`** | `280x280` | `24.00` → **`24.0 Hz`** | `0.18–0.60` | **`0.2229`** | **`20.43`** | `0.2233` / `8.14 dB` | `0.20–0.45 Hz` (Dao động cần cẩu) | **PASS** |
| **`wrist.mp4`** | `640x352` | `30.00` → **`30.0 Hz`** | `0.90–2.00` | **`1.0136`** | **`16.51`** | `1.2000` / `4.07 dB` | `1.00–1.60 Hz` (Mạch cổ tay ~61 bpm) | **PASS** |
| **`baby.mp4`** | `960x544` | `30.00` → **`30.0 Hz`** | `0.30–1.10` | **`0.5364`** | **`15.49`** | `0.5000` / `10.63 dB` | `0.35–0.90 Hz` (Nhịp thở ~32 lần/phút) | **PASS** |

**Nhận xét kỹ thuật & Giới hạn thực tế:**
- Trên cả 4 video thật, `V5` vượt trội `V1` Linear EVM từ **`+4.86 dB` đến `+19.44 dB`** Peak SNR và ước lượng tần số sub-Hz khớp chính xác dải vật lý đã công bố.
- **Đánh đổi tính toán & Giới hạn vật lý:** `V5` tốn `13.006 ms/frame` trên `64×64` (chậm hơn `V1` và `V2` vì cần biến đổi 2D FFT đa hướng), đồng thời giả định camera cố định (không có chuyển động lớn của toàn khung hình) và cần truyền `--fs` tường minh với video quay chậm.

![Phổ tần số rung đo được trên 4 video thực tế MIT CSAIL](docs/assets/real_videos_vibrometry_spectra.png)

![Đối chiếu kymograph không gian-thời gian trước và sau khuếch đại pha](docs/assets/motion_magnification_kymographs.png)

---

<a id="cau-truc-thu-muc"></a>
## Cấu trúc Thư mục & Kiểm thử

```text
phase-video-vibrometry/
├── pyproject.toml                           # Cấu hình gói thuần cổ điển & package-data static/*
├── .gitignore                               # Loại trừ data/, outputs/, video gốc; giữ docs/assets/ & docs/benchmarks/
├── README.md                                # Tài liệu tổng quan dự án
├── docs/
│   ├── plan.md                              # Kế hoạch kỹ thuật 5 giai đoạn
│   ├── evaluation.md                        # Báo cáo định lượng chi tiết & Ablation V1-V5
│   ├── assets/
│   │   ├── csp_filterbank_and_reconstruction.png
│   │   ├── motion_magnification_kymographs.png
│   │   ├── real_videos_vibrometry_spectra.png
│   │   ├── realtime_vibrometry_demo.gif
│   │   ├── synthetic_ablation_vibrometry.png
│   │   └── web_ui_preview.png
│   └── benchmarks/
│       ├── eval_summary.json
│       ├── real_videos_eval.csv
│       └── synthetic_ablation.csv
├── scripts/
│   ├── download_real_videos.py              # Tải & xác thực SHA-256 cho 4 video MIT CSAIL vào data/real_videos/
│   ├── generate_verification_assets.py      # Sinh tất định 4 ảnh kiểm chứng PNG vào docs/assets/
│   └── generate_realtime_demo_gif.py        # Sinh ảnh động GIF real-time vào docs/assets/
├── src/phase_video_vibrometry/
│   ├── __init__.py                          # Public API & __version__ = "0.1.0"
│   ├── cli.py                               # CLI: generate-synthetic, analyze, evaluate, ui
│   ├── web_ui.py                            # Local Web UI HTTP server (stdlib) + API Video/Camera thời gian thực
│   ├── static/
│   │   ├── index.html
│   │   ├── styles.css
│   │   └── app.js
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

### Chạy Bộ Kiểm thử (`pytest`)

```bash
pytest -v
```

Bộ kiểm thử gồm **34 test cases** xác thực: Zero-AI AST guard, CSP Perfect Reconstruction `< 1e-10`, sai số sub-Hz `< 0.05 Hz` (toàn cục) và `< 0.08 Hz` (cửa sổ trượt real-time), tính nhất quán JSON/CSV benchmark, kiểm định định dạng GIF demo và kiểm thử tích hợp máy chủ Web UI.

---

<a id="du-lieu-va-trich-dan"></a>
## Bản quyền Dữ liệu & Trích dẫn Học thuật

- **Mã nguồn dự án:** Chưa khai báo tệp `LICENSE` riêng tại thư mục gốc repository (vui lòng liên hệ maintainer trước khi sử dụng thương mại).
- **Wu et al., SIGGRAPH 2012 (MIT CSAIL EVM — `guitar.mp4`, `wrist.mp4`, `baby.mp4`):**
  Wu, H.-Y., Rubinstein, M., Shih, E., Guttag, J., Durand, F., & Freeman, W. T. (2012). *Eulerian Video Magnification for Revealing Subtle Changes in the World*. ACM Transactions on Graphics (SIGGRAPH 2012), 31(4) (`https://people.csail.mit.edu/mrub/vidmag/`).
- **Wadhwa et al., SIGGRAPH 2013 (MIT CSAIL Phase-Based Motion Processing — `crane_crop.avi`):**
  Wadhwa, N., Rubinstein, M., Durand, F., & Freeman, W. T. (2013). *Phase-Based Video Motion Processing*. ACM Transactions on Graphics (SIGGRAPH 2013), 32(4) (`https://people.csail.mit.edu/nwadhwa/phase-video/`).
- **Simoncelli & Freeman, ICIP 1995 (Steerable Pyramid):**
  Simoncelli, E. P., & Freeman, W. T. (1995). *The Steerable Pyramid: A Flexible Architecture for Multi-Scale Derivative Computation*. IEEE ICIP 1995.
