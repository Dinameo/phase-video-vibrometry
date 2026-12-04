# Kế hoạch Kỹ thuật 5 Giai đoạn — `phase-video-vibrometry`

Tài liệu này mô tả chi tiết lộ trình triển khai, kiến trúc phân rã module và tiêu chí nghiệm thu định lượng cho dự án **phase-video-vibrometry** — hệ thống đo tần số rung kết cấu không tiếp xúc (Hz) & khuếch đại chuyển động vi mô sử dụng **100% Thị giác máy tính cổ điển & Xử lý tín hiệu (0% AI/ML/DL)**.

---

## 1. Quy ước Nhánh Git & Checkpoint

- Không commit/push trực tiếp lên `main` khi chưa vượt qua QA Gate độc lập và chưa có xác nhận.
- Mỗi pha phát triển trên nhánh riêng, kết thúc bằng commit theo chuẩn Conventional Commits và gắn thẻ `checkpoint/phase-video-vibrometry/<ten-moc>-<YYYYMMDD>`.
- Ràng buộc **0% AI/ML/DL** được kiểm tra tự động ở mọi pha qua `tests/test_smoke.py::test_zero_ai_dependencies_and_imports`.

---

## 2. Phân rã Module Dự kiến (`src/phase_video_vibrometry/`)

```text
src/phase_video_vibrometry/
├── __init__.py          # Phiên bản gói & metadata
├── cli.py               # CLI entrypoint: generate-synthetic, analyze, evaluate
├── synthetic.py         # (Pha 2) Bộ sinh chuỗi khung hình rung vi mô sub-pixel có ground-truth (Hz, biên độ, pha)
├── pyramid.py           # (Pha 3) Complex Steerable Pyramid (thiết kế bộ lọc miền tần số 2D, phân rã & tái tạo)
├── temporal.py          # (Pha 3) Gỡ quấn pha, lọc thông dải Butterworth/IIR (SOS zero-phase) & làm mượt không gian
├── spectrum.py          # (Pha 3) Tổng hợp pha trọng số biên độ, 1D FFT, Welch PSD & ước lượng đỉnh tần số (Hz)
├── magnification.py     # (Pha 3) Khuếch đại chuyển động vi mô dựa trên pha (Phase-Based Motion Magnification)
├── pipeline.py          # (Pha 2–3) Điều phối luồng đo rung & khuếch đại hoàn chỉnh
├── datasets.py          # (Pha 4) Tải và xác thực SHA-256 cho subset video rung thật hợp lệ license
├── metrics.py           # (Pha 2 & 4) Sai số tần số tuyệt đối/tương đối (Hz, %), Spectral SNR, PSNR/SSIM & runtime
└── visualization.py     # (Pha 5) Xuất đồ thị phổ rung, bản đồ biên độ & ảnh lát cắt không-thời gian vào docs/assets/*.png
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
  - Xây dựng `synthetic.py`: Sinh chuỗi khung hình (dầm công-xôn, màng rung, kết cấu đa tần) với dịch chuyển sub-pixel chính xác bằng nội suy Fourier (`phase shift`) ở các tần số $f_1, f_2$ (Hz) và biên độ $\delta \in [0.02, 0.5]$ pixel kèm nhiễu cảm biến Gaussian/Poisson.
  - Xây dựng baseline cường độ sáng (ROI temporal intensity mean + 1D FFT) và tích hợp vào CLI (`generate-synthetic`, `analyze`, `evaluate`).
- **Tiêu chí nghiệm thu:**
  - Bộ sinh dữ liệu tái lập hoàn toàn theo `seed` (`deterministic`) với ground-truth tần số (Hz) và biên độ tuyệt đối.
  - Baseline chạy end-to-end qua CLI, xuất báo cáo JSON định lượng (MAE tần số Hz, Spectral SNR).
  - Unit test bao phủ sinh dữ liệu, metric và CLI; `pytest -q` PASS 100% kể cả Zero-AI guard.

### Pha 3 (`feat/phase3-core-algorithms`): Thuật toán Cốt lõi Vector hóa trên CPU
- **Phạm vi:**
  - `pyramid.py`: Triển khai `Complex Steerable Pyramid` trong miền Fourier 2D (nhiều tỷ lệ & hướng), hỗ trợ cả phân rã và tái tạo hoàn hảo (perfect reconstruction).
  - `temporal.py`: Gỡ quấn pha theo thời gian, lọc thông dải `Butterworth/IIR` (dạng SOS bằng `scipy.signal.sosfiltfilt` không méo pha) và làm mượt không gian trọng số biên độ.
  - `spectrum.py`: Trích xuất tín hiệu rung toàn cục/cục bộ theo trọng số $A^2$, tính `1D FFT` (cửa sổ Hann + nội suy đỉnh parabol) và `Welch PSD`, xác định đa đỉnh tần số (Hz) và SNR.
  - `magnification.py`: Khuếch đại pha có kiểm soát hệ số $\alpha$ và giới hạn chống nhiễu, tái tạo khung hình khuếch đại.
- **Tiêu chí nghiệm thu:**
  - Sai số ước lượng tần số trên video tổng hợp biên độ sub-pixel ($\delta = 0.05$ pixel có nhiễu) đạt **< 0.1 Hz** (hoặc **< 1%**).
  - Spectral SNR vượt trội rõ rệt so với baseline cường độ sáng ở biên độ cực nhỏ ($\delta \le 0.1$ pixel).
  - Sai số tái tạo không khuếch đại ($\alpha = 0$) của `Complex Steerable Pyramid` đạt **PSNR > 50 dB**.
  - Kiểm thử đơn vị và hồi quy PASS 100% trên CPU.

### Pha 4 (`feat/phase4-ablation-eval`): Dữ liệu Thật (SHA-256) & Nghiên cứu Ablation
- **Phạm vi:**
  - Tích hợp script tải subset video rung công khai hợp lệ license (ví dụ MIT CSAIL Motion Magnification public sample clips với điều khoản rõ ràng), bắt buộc xác thực **SHA-256** và lưu trong `data/` (được `.gitignore` loại trừ).
  - Thực hiện nghiên cứu **Ablation Study** định lượng so sánh:
    1. Baseline (cường độ sáng ROI + 1D FFT)
    2. `Complex Steerable Pyramid` (pha thô không lọc thông dải)
    3. + Lọc thông dải `Butterworth/IIR` (zero-phase SOS)
    4. Full Pipeline (+ $A^2$-weighted pooling + `Welch PSD` + nội suy đỉnh)
- **Tiêu chí nghiệm thu:**
  - Mọi tệp dữ liệu tải về đều vượt kiểm tra SHA-256 và ghi rõ nguồn/license.
  - Báo cáo định lượng đầy đủ (MAE tần số Hz, Spectral SNR, độ ổn định theo mức nhiễu, thời gian xử lý CPU) chứng minh hiệu quả từng thành phần trong bảng Ablation.

### Pha 5 (`docs/phase5-release` → `main`): Trực quan hóa, QA Gate & Phát hành
- **Phạm vi:**
  - Sinh bộ ảnh minh họa kiểm chứng vào `docs/assets/*.png` (tín hiệu pha theo thời gian, phổ `1D FFT` & `Welch PSD` đánh dấu đỉnh Hz, lát cắt không-thời gian *x-t slice* trước/sau khuếch đại chuyển động, biểu đồ Ablation).
  - Cập nhật `README.md` nhúng bảng kết quả định lượng và hình ảnh kiểm chứng.
  - Kiểm định QA Gate độc lập (reproducibility, zero-AI guard, clean git history, license compliance) trước khi gộp vào `main` và phát hành GitHub Public.
- **Tiêu chí nghiệm thu:**
  - Toàn bộ ảnh trong `docs/assets/*.png` sắc nét, tái sinh được từ CLI, dung lượng gọn nhẹ.
  - Vượt QA Gate độc lập không còn lỗi blocker, sẵn sàng phát hành phiên bản `v1.0.0`.
