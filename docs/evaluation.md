# Báo cáo Đánh giá Định lượng & Ablation (`phase-video-vibrometry`)

Tài liệu này tổng hợp kết quả kiểm chứng toán học, nghiên cứu Ablation **V1–V5** trên tập dao động vi mô tổng hợp có Ground-Truth tuyệt đối và kết quả đo tần số rung không tiếp xúc trên **4 video thực tế kinh điển của MIT CSAIL**.

> **Khớp 100% nguồn dữ liệu gốc:** Toàn bộ số liệu trong báo cáo được trích xuất trực tiếp từ [docs/benchmarks/eval_summary.json](benchmarks/eval_summary.json), [docs/benchmarks/synthetic_ablation.csv](benchmarks/synthetic_ablation.csv) và [docs/benchmarks/real_videos_eval.csv](benchmarks/real_videos_eval.csv).

---

## 1. Kiểm chứng Tái tạo Hoàn hảo Complex Steerable Pyramid (α = 0)

Khi không khuếch đại chuyển động ($\alpha = 0$), phép phân rã và tổng hợp ngược Complex Steerable Pyramid (CSP) miền tần số 2D (3 tầng octave, 4 hướng giải tích nửa mặt phẳng) đạt **Perfect Reconstruction** đến độ chính xác dấu phẩy động 64-bit (`float64`):

| Chỉ số kiểm chứng ($\alpha = 0$) | Giá trị thực đo | Tiêu chí nghiệm thu | Trạng thái |
| :--- | :---: | :---: | :---: |
| **Max Absolute Error** $\lVert I _ {\text{rec}} - I \rVert _ \infty$ | `1.705e-13` | $\lt 10^{-10}$ | **PASS** |
| **RMSE** | `4.747e-14` | $\lt 10^{-10}$ | **PASS** |
| **Zero-Amp Reconstruction PSNR (dB)** | `314.6 dB` | $\gt 120\text{ dB}$ | **PASS** |

![2D Complex Steerable Pyramid Filter Bank & Perfect Reconstruction](assets/csp_filterbank_and_reconstruction.png)

---

## 2. Kết quả Ablation `V1–V5` trên Tập Tổng hợp Sub-Pixel (7 Kịch bản)

Bộ benchmark gồm **7 kịch bản cố định seed** ($N = 128$ khung, $64 \times 64$, $f_s = 100\text{ Hz}$, độ phân giải bin rời rạc $\Delta f = 0.78125\text{ Hz}$), quét qua biên độ siêu nhỏ $A_0 \in \lbrace 0.02, 0.05, 0.15 \rbrace\text{ px}$, tần số lệch bin $f _ {\text{gt}} \in \lbrace 3.42, 7.37, 18.63 \rbrace\text{ Hz}$, nhiễu cảm biến $\sigma_n \in \lbrace 0.0, 2.0, 4.0 \rbrace\text{ DN}$ và hệ số khuếch đại $\alpha \in \lbrace 10, 20 \rbrace$.

### 2.1. Bảng Tổng hợp theo Phương pháp (`eval_summary.json`)

| Cấu hình | Mô tả ngắn | Mean MAE (Hz) $\downarrow$ | Max Err (Hz) $\downarrow$ | Mean Rel Err (%) $\downarrow$ | Mean Peak SNR (dB) $\uparrow$ | Mean Mag PSNR (dB) $\uparrow$ | Mean Mag SSIM $\uparrow$ | Runtime (ms/frame) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1-linear`** | Laplacian Pyramid + Butterworth trên cường độ sáng (Linear EVM) | `0.2950` | `0.3388` | `5.183%` | `28.42` | `28.20` | `0.7297` | `0.572` |
| **`v2-lk`** | Shi-Tomasi + Pyramidal Lucas-Kanade Optical Flow + 1D FFT | `0.2950` | `0.3388` | `5.183%` | `44.76` | — | — | `0.410` |
| **`v3-csp-raw`** | CSP + pha thô $\Delta\phi$ + `unwrap` + `sosfiltfilt` + Argmax FFT | `0.2950` | `0.3388` | `5.183%` | `48.34` | `37.23` | `0.9431` | `9.870` |
| **`v4-csp-denoised`** | `V3` + Amplitude-Weighted Spatial Smoothing ($W = A^2$) + Argmax | `0.2950` | `0.3388` | `5.183%` | `48.10` | `38.02` | `0.9644` | `11.930` |
| **`v5-csp-subbin`** | **Full Pipeline**: `V4` + Parabolic Log-Magnitude Sub-bin Peak | **`0.0084`** | **`0.0153`** | **`0.172%`** | **`48.10`** | **`38.02`** | **`0.9644`** | `13.006` |

### 2.2. Phân tích Đóng góp từng Thành phần
1. **Lọc pha CSP so với Linear Intensity EVM (`V3` vs `V1`):**
   - Trong môi trường có nhiễu cảm biến mạnh (`s5_noisy4_mid_005px`, $\sigma_n = 4.0\text{ DN}, \alpha = 20$), `V1` khuếch đại tuyến tính nhiễu khiến `PSNR` tụt xuống `14.846 dB` (`SSIM = 0.3045`, `SNR = 2.80 dB`), trong khi `V3` đạt `27.197 dB` (`SSIM = 0.8334`, `SNR = 34.13 dB`).
   - Trung bình trên cả 7 kịch bản, `V3` cải thiện `+9.03 dB` PSNR và `+19.92 dB` Peak SNR so với `V1`.
2. **Làm mượt không gian có trọng số biên độ (`V4` vs `V3`):**
   - Trong các kịch bản có nhiễu ($\sigma_n = 2.0, 4.0\text{ DN}$), `V4` tăng rõ rệt chất lượng tái tạo khuếch đại: ở `s4` tăng từ `35.519 dB` lên `38.404 dB` (`+2.89 dB`), ở `s5` tăng từ `27.197 dB` lên `29.514 dB` (`+2.32 dB`, `SSIM` từ `0.8334` lên `0.9118`).
   - Trung bình toàn bộ 7 kịch bản đạt `38.02 dB` PSNR (`+9.82 dB` so với `V1`) và `0.9644` SSIM (`+0.2347` so với `V1`).
3. **Nội suy đỉnh Parabol trên phổ Log-Biên độ (`V5` vs `V1–V4`):**
   - Các phương pháp chọn đỉnh rời rạc (`V1–V4`) bị chặn dưới bởi độ phân giải bin $\Delta f = 0.78125\text{ Hz}$ nên sai số trung bình dừng ở `0.2950 Hz`.
   - `V5` giảm sai số trung bình xuống còn **`0.0084 Hz`** (giảm **35 lần**, sai số tương đối chỉ **`0.172%`**, sai số lớn nhất `0.0153 Hz` ngay cả ở $\sigma_n = 4.0\text{ DN}$).

![Synthetic Sub-Pixel Ablation V1-V5 and Magnification Kymographs](assets/synthetic_ablation_vibrometry.png)

### 2.3. Chi tiết kết quả `V5` theo từng kịch bản (`synthetic_ablation.csv`)

| Kịch bản | $f _ {\text{gt}}$ (Hz) | $A_0$ (px) | $\sigma_n$ (DN) | $\alpha$ | $\hat{f} _ {V5}$ (Hz) | $\lvert \hat{f} - f _ {\text{gt}} \rvert$ (Hz) | Peak SNR (dB) | Mag PSNR `V1` vs `V5` (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1_clean_low_005px` | `3.42` | `0.05` | `0.0` | `10` | `3.4320` | `0.0120` | `71.94` | `43.263` vs `46.007` |
| `s2_clean_mid_015px` | `7.37` | `0.15` | `0.0` | `10` | `7.3771` | `0.0071` | `48.31` | `25.215` vs `36.950` |
| `s3_micro_002px_clean` | `7.37` | `0.02` | `0.0` | `20` | `7.3771` | `0.0071` | `48.12` | `48.975` vs `49.967` |
| `s4_noisy2_mid_005px` | `7.37` | `0.05` | `2.0` | `10` | `7.3809` | `0.0109` | `36.55` | `26.194` vs `38.404` |
| `s5_noisy4_mid_005px` | `7.37` | `0.05` | `4.0` | `20` | `7.3664` | `0.0036` | `34.34` | `14.846` vs `29.514` |
| `s6_noisy2_high_005px` | `18.63` | `0.05` | `2.0` | `10` | `18.6325` | `0.0025` | `42.18` | `25.339` vs `37.807` |
| `s7_noisy4_low_015px` | `3.42` | `0.15` | `4.0` | `20` | `3.4353` | `0.0153` | `55.26` | `13.545` vs `27.494` |

---

## 3. Đánh giá trên 4 Video Thực tế MIT CSAIL (`real_videos_eval.csv`)

Cả 4 video thực tế đều được tải tự động qua `scripts/download_real_videos.py` về thư mục gitignored `data/real_videos/` và kiểm tra mã băm **SHA-256 duy nhất**. Đặc biệt với `guitar.mp4` (đóng gói slow-motion `29.97 fps`), tham số `--fs 600.0` được truyền tường minh để khôi phục đúng tốc độ quay thực `600.0 Hz`.

| Video | Độ phân giải (Khung phân tích) | Container FPS → True $f_s$ | Dải lọc (Hz) | $\hat{f} _ {V5}$ (Hz) | SNR `V5` (dB) | $\hat{f} _ {V1}$ (Hz) / SNR `V1` | Khoảng tham chiếu bài báo | Khớp vật lý | SHA-256 (12 ký tự đầu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`guitar.mp4`** | `432x192` (`300/300`) | `29.97` → **`600.0 Hz`** | `70.0–125.0` | **`80.8969`** | **`27.38`** | `80.0000` / `7.94 dB` | `72.0–115.0 Hz` (E2 ~82.4 Hz) | **PASS** | `05ec305c9224` |
| **`crane_crop.avi`** | `280x280` (`215/215`) | `24.00` → **`24.0 Hz`** | `0.18–0.60` | **`0.2229`** | **`20.43`** | `0.2233` / `8.14 dB` | `0.20–0.45 Hz` (Dao động cần cẩu) | **PASS** | `fdd55b0df106` |
| **`wrist.mp4`** | `640x352` (`300/894`) | `30.00` → **`30.0 Hz`** | `0.90–2.00` | **`1.0136`** | **`16.51`** | `1.2000` / `4.07 dB` | `1.00–1.60 Hz` (~61 bpm) | **PASS** | `9d998b6ea673` |
| **`baby.mp4`** | `960x544` (`300/301`) | `30.00` → **`30.0 Hz`** | `0.30–1.10` | **`0.5364`** | **`15.49`** | `0.5000` / `10.63 dB` | `0.35–0.90 Hz` (~32 nhịp/phút) | **PASS** | `2c5e744384ab` |

> Trên cả 4 video thật, `V5` đều đạt **Peak SNR cao hơn rõ rệt so với `V1` Linear EVM** (`+4.86 dB` đến `+19.44 dB`) và cho tần số ước lượng sub-Hz nằm gọn trong dải vật lý đã công bố.

![Real-World MIT CSAIL Videos Vibrometry Spectra](assets/real_videos_vibrometry_spectra.png)

---

## 4. Kiểm chứng Khuếch đại Chuyển động Pha trên Video Thật (Space–Time Kymographs)

Hình dưới đối chiếu lát cắt không gian–thời gian (`X-T` / `Y-T` slice) trước ($\alpha = 0$) và sau khuếch đại pha trên kênh độ chói `Y` (`YCrCb`, có Phase Clamping $\lvert \Delta\phi _ {\text{amp}} \rvert \le \pi$) trên `crane_crop.avi` ($\alpha = 60$), `guitar.mp4` ($\alpha = 25$) và `baby.mp4` ($\alpha = 15$):

![Phase-Based Motion Magnification Kymographs on Real Videos](assets/motion_magnification_kymographs.png)

---

## 5. Tài liệu tham khảo & Nguồn dữ liệu
1. **Wu, H.-Y., Rubinstein, M., Shih, E., Guttag, J., Durand, F., & Freeman, W. T. (2012).** *Eulerian Video Magnification for Revealing Subtle Changes in the World*. ACM Transactions on Graphics (SIGGRAPH 2012), 31(4). Nguồn video: `https://people.csail.mit.edu/mrub/vidmag/` (`guitar.mp4`, `wrist.mp4`, `baby.mp4`).
2. **Wadhwa, N., Rubinstein, M., Durand, F., & Freeman, W. T. (2013).** *Phase-Based Video Motion Processing*. ACM Transactions on Graphics (SIGGRAPH 2013), 32(4). Nguồn video: `https://people.csail.mit.edu/nwadhwa/phase-video/` (`crane_crop.avi`).
3. **Simoncelli, E. P., & Freeman, W. T. (1995).** *The Steerable Pyramid: A Flexible Architecture for Multi-Scale Derivative Computation*. IEEE ICIP 1995.
