# Kế hoạch Kỹ thuật 5 Giai đoạn — `phase-video-vibrometry`

Tài liệu này mô tả chi tiết lộ trình triển khai, kiến trúc phân rã module và tiêu chí nghiệm thu định lượng cho dự án **phase-video-vibrometry** — hệ thống đo tần số rung kết cấu không tiếp xúc (Hz) & khuếch đại chuyển động vi mô sử dụng **100% Thị giác máy tính cổ điển & Xử lý tín hiệu (0% AI/ML/DL)**.

---

## 1. Quy ước Nhánh Git & Checkpoint

- Không commit/push trực tiếp lên `main` khi chưa vượt qua QA Gate độc lập và chưa có xác nhận.
- Mỗi pha phát triển trên nhánh riêng, kết thúc bằng commit theo chuẩn Conventional Commits và gắn thẻ `checkpoint/phase-video-vibrometry/<ten-moc>-<YYYYMMDD>`.
- Ràng buộc **0% AI/ML/DL** được kiểm tra tự động ở mọi pha qua `tests/test_smoke.py::test_zero_ai_dependencies_and_imports`.

---

## 2. Phân rã Module Thực tế (`src/phase_video_vibrometry/` & `scripts/`)

```text
src/phase_video_vibrometry/
├── __init__.py          # Phiên bản gói (__version__ = "0.1.0") & public metadata
├── cli.py               # CLI entrypoint: generate-synthetic, analyze, evaluate, ui
├── synthetic.py         # (Pha 2) Bộ sinh chuỗi khung hình rung vi mô sub-pixel giải tích Fourier (Hz, biên độ A_0, pha)
├── baseline.py          # (Pha 2) Baseline V1 (Linear Intensity EVM) & V2 (Sparse Lucas-Kanade Optical Flow) + 1D Hann FFT
├── metrics.py           # (Pha 2 & 4) Sai số tần số tuyệt đối/tương đối (Hz, %), Spectral Peak SNR, PSNR, SSIM & runtime
├── pyramid_csp.py       # (Pha 3) Complex Steerable Pyramid miền tần số 2D vector hóa (Perfect Reconstruction < 1e-10)
├── vibrometry.py        # (Pha 3) Gỡ cuộn pha, Butterworth SOS (sosfiltfilt), làm mượt W = A^2, 1D Hann FFT / Welch PSD, Parabol V3-V5 & STFT
├── magnify.py           # (Pha 3) Khuếch đại chuyển động pha trên kênh Y (YCrCb) + Phase Clamping & run_csp_pipeline
├── dataset.py           # (Pha 4) Metadata & xác thực SHA-256 cho 4 video thật MIT CSAIL
├── eval.py              # (Pha 4) Pipeline đánh giá Perfect Reconstruction, Ablation V1-V5 & xuất JSON/CSV
├── web_ui.py            # (Pha 5) Local Web UI HTTP server (stdlib) hỗ trợ Live Camera, Upload Video & ROI
└── static/              # (Pha 5) Tài nguyên giao diện Web UI (index.html, styles.css, app.js)

scripts/
├── download_real_videos.py          # (Pha 4) Tải & xác thực SHA-256 cho 4 video MIT CSAIL vào data/real_videos/
├── generate_verification_assets.py  # (Pha 5) Sinh tất định 4 ảnh kiểm chứng PNG vào docs/assets/
└── generate_realtime_demo_gif.py    # (Pha 5) Sinh ảnh động GIF real-time vào docs/assets/
```

---

## 3. Kế hoạch Chi tiết Từng Giai đoạn & Tiêu chí Nghiệm thu

### Pha 1 (`chore/init-repo`): Khởi tạo Khung Dự án & Zero-AI Guard
- **Phạm vi:**
  - Thiết lập cấu trúc `src/` layout, `pyproject.toml` (chỉ gồm `numpy`, `scipy`, `opencv-python-headless`, `matplotlib` và optional `pytest`), `.gitignore`, `README.md`, `docs/plan.md`.
  - Xây dựng khung CLI (`--version`, `--help`, khai báo subcommand dự kiến `generate-synthetic`, `analyze`, `evaluate`).
  - Viết `tests/test_smoke.py` gồm kiểm thử import, CLI và `test_zero_ai_dependencies_and_imports` (phân tích `pyproject.toml` bằng `tomllib` và duyệt AST toàn bộ `src/`).
- **Tiêu chí nghiệm thu:**
  - `pytest -q` đạt **100% PASS** trên môi trường sạch.
  - `git status` sạch trên nhánh `chore/init-repo`, có commit chuẩn và tag `checkpoint/phase-video-vibrometry/phase1-scaffold-20261204`.

### Pha 2 (`feat/phase2-baseline`): Dữ liệu Tổng hợp & Pipeline Baseline
- **Phạm vi:**
  - Xây dựng `synthetic.py`: Sinh chuỗi khung hình (kết cấu dải tần giới hạn đa hướng) với dịch chuyển sub-pixel tức thời $\delta(t)$ chính xác bằng dịch pha Fourier (`fourier_shift_sequence`) ở các tần số $f_1, f_2$ (Hz) và biên độ vô hướng $A_0 \in [0.02, 0.5]\text{ px}$ kèm nhiễu cộng cảm biến Gaussian ($\sigma_n$).
  - Xây dựng `baseline.py` (`V1` Linear Intensity EVM trên Laplacian Pyramid + `1D Hann-windowed FFT`, và `V2` Sparse Shi-Tomasi + Pyramidal Lucas-Kanade Optical Flow + `1D Hann-windowed FFT`) và tích hợp vào `cli.py` (`generate-synthetic`, `analyze`, `evaluate`).
- **Tiêu chí nghiệm thu:**
  - Bộ sinh dữ liệu tái lập hoàn toàn theo `seed` (`deterministic`) với ground-truth tần số (Hz) và biên độ tuyệt đối.
  - Baseline chạy end-to-end qua CLI, xuất báo cáo JSON định lượng (MAE tần số Hz, Spectral SNR).
  - Unit test bao phủ sinh dữ liệu, metric và CLI; `pytest -q` PASS 100% kể cả Zero-AI guard.

### Pha 3 (`feat/phase3-core-algorithms`): Thuật toán Cốt lõi Vector hóa trên CPU
- **Phạm vi:**
  - `pyramid_csp.py`: Triển khai `Complex Steerable Pyramid` trong miền Fourier 2D (nhiều tỷ lệ & hướng), hỗ trợ cả phân rã và tái tạo hoàn hảo (perfect reconstruction).
  - `vibrometry.py`: Gỡ cuộn pha theo thời gian (`unwrap`), lọc thông dải `Butterworth/IIR` (dạng SOS bằng `scipy.signal.sosfiltfilt` không méo pha), làm mượt không gian trọng số $W = A^2$ ($\sigma_k = 1.25^k\thinspace\sigma$), tổng hợp tín hiệu ROI trọng số $A^2$, tính `1D Hann-windowed FFT` (tùy chọn `Welch PSD` khi $N \ge 256$), nội suy đỉnh Parabol 3 điểm trên phổ log-magnitude (`V3–V5`) và STFT cửa sổ trượt real-time (`compute_sliding_vibrometry`), xác định đỉnh tần số (Hz) và SNR.
  - `magnify.py`: Khuếch đại pha trên kênh độ chói `Y` (`YCrCb`) có kiểm soát hệ số $\alpha$ và `Phase Clamping` ($\lvert \alpha\thinspace \widetilde{\Delta\phi} \rvert \le \phi _ {\max}$), tái tạo khung hình khuếch đại qua `run_csp_pipeline`.
- **Tiêu chí nghiệm thu:**
  - Sai số ước lượng tần số trên video tổng hợp biên độ sub-pixel ($A_0 = 0.05\text{ px}$ có nhiễu) đạt **< 0.1 Hz** (hoặc **< 1%**).
  - Spectral SNR vượt trội rõ rệt so với baseline cường độ sáng ở biên độ cực nhỏ ($A_0 \le 0.1\text{ px}$).
  - Sai số tái tạo không khuếch đại ($\alpha = 0$) của `Complex Steerable Pyramid` đạt **PSNR > 50 dB** (thực đo đạt `314.6 dB`, sai số tuyệt đối $\lt 10^{-10}$).
  - Kiểm thử đơn vị và hồi quy PASS 100% trên CPU.

### Pha 4 (`feat/phase4-ablation-eval`): Dữ liệu Thật (SHA-256) & Nghiên cứu Ablation
- **Phạm vi:**
  - Tích hợp `dataset.py` và `scripts/download_real_videos.py` để tải 4 video rung công khai hợp lệ từ MIT CSAIL (`guitar.mp4`, `crane_crop.avi`, `wrist.mp4`, `baby.mp4`), bắt buộc xác thực **SHA-256** và lưu trong `data/real_videos/` (được `.gitignore` loại trừ).
  - Thực hiện nghiên cứu **Ablation Study** 5 mức (`V1–V5`) trong `eval.py` so sánh:
    1. `V1` (`v1-linear`): Baseline Linear Intensity EVM (Laplacian Pyramid + `Butterworth` trên cường độ sáng + `1D Hann-windowed FFT`, Argmax rời rạc)
    2. `V2` (`v2-lk`): Sparse Shi-Tomasi + Pyramidal Lucas-Kanade Optical Flow + `Butterworth` + `1D Hann-windowed FFT` (Argmax rời rạc)
    3. `V3` (`v3-csp-raw`): `Complex Steerable Pyramid` (`pyramid_csp.py`) + pha tương đối $\Delta\phi$ + `unwrap` + `Butterworth/IIR` SOS zero-phase (`sosfiltfilt`) + tổng hợp ROI trọng số $W = A^2$ + `1D Hann-windowed FFT` (Argmax rời rạc)
    4. `V4` (`v4-csp-denoised`): `V3` + làm mượt không gian Gaussian trọng số biên độ ($W = A^2$, $\sigma_k = 1.25^k\thinspace\sigma$)
    5. `V5` (`v5-csp-subbin` — Full Pipeline): `V4` + nội suy đỉnh Parabol 3 điểm trên phổ log-magnitude của `1D Hann-windowed FFT` (tùy chọn `Welch PSD` khi $N \ge 256$)
- **Tiêu chí nghiệm thu:**
  - Mọi tệp dữ liệu tải về đều vượt kiểm tra SHA-256 và ghi rõ nguồn/license.
  - Báo cáo định lượng đầy đủ (MAE tần số Hz, Spectral SNR, độ ổn định theo mức nhiễu, thời gian xử lý CPU) chứng minh hiệu quả từng thành phần trong bảng Ablation.

### Pha 5 (`docs/phase5-release` → `main`): Trực quan hóa, QA Gate & Phát hành
- **Phạm vi:**
  - Sinh bộ ảnh và GIF minh họa kiểm chứng bằng `scripts/generate_verification_assets.py` và `scripts/generate_realtime_demo_gif.py` vào `docs/assets/*.png` & `docs/assets/realtime_vibrometry_demo.gif` (ngân hàng bộ lọc CSP & tái tạo $\alpha = 0$, phổ `1D Hann-windowed FFT` trên 4 video thật đánh dấu đỉnh Hz, lát cắt không-thời gian *x-t / y-t slice* trước/sau khuếch đại chuyển động, biểu đồ Ablation `V1–V5`), đồng thời hoàn thiện giao diện Web UI local (`web_ui.py`).
  - Cập nhật `README.md` nhúng bảng kết quả định lượng và hình ảnh kiểm chứng.
  - Kiểm định QA Gate độc lập (reproducibility, zero-AI guard, clean git history, license compliance) trước khi gộp vào `main` và phát hành GitHub Public.
- **Tiêu chí nghiệm thu:**
  - Toàn bộ ảnh trong `docs/assets/*.png` sắc nét, tái sinh được từ CLI, dung lượng gọn nhẹ.
  - Vượt QA Gate độc lập không còn lỗi blocker, sẵn sàng phát hành phiên bản `v1.0.0`.
