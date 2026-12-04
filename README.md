# phase-video-vibrometry

Đo tần số rung kết cấu không tiếp xúc (Hz) và khuếch đại chuyển động vi mô (*Phase-Based Video Vibrometry & Motion Magnification*) bằng **Thị giác máy tính cổ điển & Xử lý tín hiệu đa tỷ lệ thuần túy**.

> **Cam kết 0% AI / ML / DL (Pure Classical CV & Signal Processing):**
> Dự án tuyệt đối **không** sử dụng bất kỳ mô hình học sâu, mạng nơ-ron hay thư viện Machine Learning nào (`torch`, `tensorflow`, `keras`, `onnx`, `scikit-learn`, `ultralytics`, `cv2.dnn`, v.v.). Toàn bộ pipeline dựa trên phân rã `Complex Steerable Pyramid` trong miền tần số 2D, lọc số `Butterworth/IIR` và ước lượng mật độ phổ công suất `1D FFT / Welch PSD`, được bảo vệ xuyên suốt bằng bài kiểm thử tự động `test_zero_ai_dependencies_and_imports`.

---

## Mục tiêu bài toán

Trích xuất tín hiệu dao động dưới mức điểm ảnh (*sub-pixel micro-vibration*) trực tiếp từ chuỗi khung hình video mà không cần cảm biến gia tốc tiếp xúc, phục vụ:

- **Đo tần số riêng kết cấu (Modal Frequency Identification — Hz):** Xác định chính xác các đỉnh tần số dao động cơ học với sai số cực nhỏ ngay cả khi biên độ dịch chuyển chỉ ở mức `0.01–0.5 pixel`.
- **Khuếch đại chuyển động vi mô (Phase-Based Motion Magnification):** Phóng đại dao động trong dải tần số quan tâm mà ít khuếch đại nhiễu cộng so với phương pháp Eulerian tuyến tính theo cường độ sáng.
- **Chạy hoàn toàn trên CPU & Kiểm chứng định lượng:** Không cần GPU, kiểm chứng cả trên video tổng hợp có tần số ground-truth toán học tuyệt đối (Pha 2) và subset video rung kết cấu thật hợp lệ license kèm xác thực SHA-256 (Pha 4).

---

## Kiến trúc toán học cốt lõi dự kiến

1. **Phân rã `Complex Steerable Pyramid` (Miền tần số không gian 2D):**
   - Phân tách mỗi khung hình $I(x, y, t)$ thành các dải con định hướng phức $A_{\omega,\theta}(x, y, t) e^{i\phi_{\omega,\theta}(x, y, t)}$ trong miền Fourier 2D bằng các bộ lọc hướng cầu phương (*quadrature pair*).
   - Theo định lý dịch chuyển Fourier, dao động dịch chuyển nhỏ $\delta(t)$ tỷ lệ tuyến tính trực tiếp với biến thiên pha cục bộ $\Delta\phi(x, y, t)$.
2. **Lọc thông dải pha theo thời gian (`Butterworth / IIR Bandpass Filtering`):**
   - Gỡ quấn pha (*phase unwrapping*) và áp dụng bộ lọc thông dải không dịch pha (`scipy.signal.sosfiltfilt` với cấu trúc SOS của `Butterworth`) để cô lập dải tần số rung mục tiêu và loại bỏ trôi DC cũng như nhiễu tần số cao.
3. **Phân tích phổ rung (`1D FFT / Welch PSD`) & Tái tạo khuếch đại:**
   - Tổng hợp tín hiệu pha theo trọng số biên độ ($A^2$-weighted spatial pooling), tính phổ `1D FFT` (có cửa sổ Hann & nội suy đỉnh parabol) và `Welch Power Spectral Density (PSD)` để ước lượng tần số rung (Hz) và tỷ số SNR.
   - Khuếch đại pha cục bộ $\phi' = \phi_0 + \alpha \cdot \Delta\phi_{\text{filtered}}$ và biến đổi ngược kim tự tháp để tái tạo video khuếch đại chuyển động.

---

## Lộ trình 5 giai đoạn

| Giai đoạn | Nhánh Git | Mục tiêu chính |
| :--- | :--- | :--- |
| **Pha 1** | `chore/init-repo` | Khởi tạo khung dự án, cấu hình `pyproject.toml`, tài liệu kế hoạch và bài kiểm thử bảo vệ 0% AI. |
| **Pha 2** | `feat/phase2-baseline` | Bộ sinh video rung tổng hợp có tần số/biên độ ground-truth toán học tuyệt đối + baseline quang học + CLI. |
| **Pha 3** | `feat/phase3-core-algorithms` | Triển khai `Complex Steerable Pyramid`, lọc pha `Butterworth/IIR`, `1D FFT / Welch PSD` và tái tạo khuếch đại vector hóa trên CPU. |
| **Pha 4** | `feat/phase4-ablation-eval` | Tải subset video rung thật hợp lệ license (xác thực SHA-256), đánh giá sai số tần số (Hz)/SNR và bảng Ablation. |
| **Pha 5** | `docs/phase5-release` → `main` | Sinh bộ ảnh kiểm chứng `docs/assets/*.png`, hoàn thiện tài liệu, vượt QA Gate độc lập và phát hành GitHub. |

Chi tiết kỹ thuật từng giai đoạn xem tại [docs/plan.md](docs/plan.md).

---

## Cấu trúc thư mục

```text
phase-video-vibrometry/
├── pyproject.toml                  # Cấu hình gói, dependencies thuần cổ điển và CLI entrypoint
├── .gitignore                      # Loại trừ dữ liệu nặng/video/cache, giữ ngoại lệ docs/assets/*.png
├── README.md                       # Tổng quan dự án, kiến trúc và hướng dẫn sử dụng
├── docs/
│   └── plan.md                     # Kế hoạch kỹ thuật chi tiết 5 giai đoạn & tiêu chí nghiệm thu
├── src/
│   └── phase_video_vibrometry/
│       ├── __init__.py             # Khai báo phiên bản gói (__version__)
│       └── cli.py                  # Giao diện dòng lệnh (phase-video-vibrometry)
└── tests/
    └── test_smoke.py               # Kiểm thử smoke CLI và Zero-AI guard test (AST + pyproject.toml)
```

---

## Cài đặt & Kiểm thử

Yêu cầu **Python >= 3.11**.

```bash
# Cài đặt ở chế độ phát triển kèm công cụ kiểm thử
pip install -e ".[dev]"

# Kiểm tra CLI
phase-video-vibrometry --version
phase-video-vibrometry --help

# Chạy toàn bộ bộ kiểm thử
pytest -q
```
