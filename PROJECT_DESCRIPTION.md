# Hệ thống Đánh giá Tương tác Sư phạm Sử dụng Thị giác Máy tính
# **Teacher–Student Interaction Index (TSII) System**

> [!IMPORTANT]
> Tài liệu này mô tả đặc điểm kỹ thuật chi tiết của hệ thống TSII, phục vụ làm cơ sở để viết bài báo gửi hội nghị. Mọi thông số và công thức đều được trích xuất trực tiếp từ mã nguồn và tài liệu gốc của nhóm nghiên cứu.

---

## 1. Tổng quan Hệ thống

Hệ thống TSII (Teacher–Student Interaction Index) là một nền tảng phân tích sư phạm thời gian thực, tự động đo lường mức độ tương tác giữa giáo viên và sinh viên trong lớp học thông qua dữ liệu Video / Camera IP. Điểm khác biệt cốt lõi của hệ thống so với các phương pháp tiếp cận trước đây là:

- **Không dùng Sinh trắc học (Zero-Biometrics):** Hệ thống hoàn toàn không nhận dạng khuôn mặt hay thu thập bất kỳ dữ liệu định danh cá nhân nào. Toàn bộ phân tích chỉ dựa trên **tọa độ vị trí 2D** của người trong lớp học.
- **Bảo đảm Quyền riêng tư (Privacy-Preserving):** Phù hợp triển khai trong môi trường giáo dục mà không vi phạm quy định về bảo vệ dữ liệu cá nhân.
- **Triển khai linh hoạt (Camera-Agnostic):** Chỉ yêu cầu một camera IP tiêu chuẩn, không cần phần cứng chuyên dụng.

### Kiến trúc tổng thể

Hệ thống bao gồm ba thành phần chính:

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| **Backend AI** | FastAPI + Python | Xử lý video, chạy mô hình AI, tính toán TSII |
| **Dashboard Phân tích** | Streamlit | Giao diện demo và phân tích offline video |
| **Web Frontend** | Next.js (TypeScript) | Giao diện quản lý lớp học, xem Live Camera, hiển thị Heatmap |

---

## 2. Pipeline Xử lý Hoàn chỉnh

Hệ thống xử lý dữ liệu video theo một pipeline tuyến tính 6 giai đoạn kế tiếp nhau, mỗi giai đoạn nhận đầu ra của giai đoạn trước làm đầu vào. Pipeline này chạy trong một **Background Thread độc lập** (xem `coding/ai_service/stream_manager.py`), không block các API request của Frontend.

```
┌─────────────────────────────────────────────────────────────────────────┐
│            PIPELINE XỬ LÝ THỜI GIAN THỰC — TSII SYSTEM                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   [Nguồn Video]                                                         │
│    Camera RTSP / Video file                                             │
│        │                                                                │
│        ▼                                                                │
│   [Giai đoạn 1] OBJECT DETECTION                                        │
│    YOLOv26m (conf ≥ 0.5)                                               │
│    → Danh sách Bounding Boxes [x1, y1, x2, y2, conf, cls]              │
│        │                                                                │
│        ▼                                                                │
│   [Giai đoạn 2] MULTI-OBJECT TRACKING                                  │
│    STGTracker (Spatio-Temporal Graph Tracker)                           │
│    → Tracked Objects: {ID, x, y, w, h, cls}                            │
│        │                                                                │
│        ▼                                                                │
│   [Giai đoạn 3] CALIBRATION & TEACHER LOCK                             │
│    Bayesian Probability + ID Lock + MeanShift Clustering                │
│    → Teacher Anchor M_t(x, y) + Student Anchors {M_s1, M_s2,...}       │
│        │                                                                │
│        ▼                                                                │
│   [Giai đoạn 4] SPATIAL ANALYSIS                                        │
│    Euclidean Distance + Exponential Decay + Arccosine Angle             │
│    → I_khoảng_cách(t) ∈ (0,1] + I_góc(t) ∈ [0,1]                    │
│        │                                                                │
│        ▼                                                                │
│   [Giai đoạn 5] TEMPORAL BEHAVIOR ANALYSIS                             │
│    D_5s(t) Window + Idle Counter n(t) + Penalty A_hoạt_động(t)         │
│    → C_tau = 1 - e^(-λ·n(t))                                           │
│        │                                                                │
│        ▼                                                                │
│   [Giai đoạn 6] TSII COMPUTATION + OUTPUT                              │
│    TSII(t) Formula + EMA Smoothing (30s) + Heatmap                     │
│    → TSII_live, TSII_30s, TSII_final, Heatmap PNG                      │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Giai đoạn 1: Object Detection — YOLOv26m

### Mục tiêu
Nhận diện tất cả **con người** xuất hiện trong khung hình với độ tin cậy cao và tốc độ đủ để xử lý thời gian thực.

### Mô hình sử dụng
- **YOLOv26m** — Phiên bản cải tiến cấu trúc mạng nơ-ron tích chập (CNN), được huấn luyện để phân biệt hai nhãn đối tượng:
  - `class = 0`: **Sinh viên** (ngồi tại bàn)
  - `class = 1`: **Giáo viên** (đứng, di chuyển)
- **Ngưỡng tin cậy (Confidence Threshold):** `conf ≥ 0.5` (xem `config.py`, dòng 14)

### Quy trình xử lý
1. Đọc khung hình từ Camera RTSP bằng `cv2.VideoCapture()`.
2. Thực hiện suy luận mô hình (Inference) mỗi **1 giây** (Frame skip theo FPS của camera, ví dụ camera 25fps → xử lý frame thứ 25, 50, 75...).
3. Lọc kết quả: chỉ giữ lại các Bounding Box có `cls ∈ {0, 1}` và `conf ≥ 0.5`.

### Đầu ra
```python
candidates = [
    {"x1": float, "y1": float, "x2": float, "y2": float,
     "conf": float, "cls": int, "track_id": int | None},
    ...
]
```

---

## Giai đoạn 2: Multi-Object Tracking — STGTracker

### Mục tiêu
Duy trì danh tính nhất quán (Consistent Identity) của từng người qua các khung hình liên tiếp, kể cả khi họ di chuyển, bị che khuất tạm thời, hoặc đứng gần nhau.

### Thuật toán sử dụng
**STGTracker — Spatio-Temporal Graph Tracker:** Xây dựng một đồ thị (Graph) kết nối các Bounding Box trong không gian và thời gian. Mỗi nút (Node) là một detection tại một thời điểm, các cạnh (Edge) biểu diễn xác suất hai detection thuộc về cùng một người. Thuật toán giải bài toán gán hợp lệ (Data Association) trên đồ thị này, mạnh mẽ hơn đáng kể so với IOU-only matching khi có nhiều người đứng gần nhau trong môi trường lớp học.

> **Lưu ý triển khai thực tế:** Trong trường hợp STGTracker không khả dụng, hệ thống tự động Fallback sang tích hợp ByteTrack có sẵn trong thư viện Ultralytics (`tracker="bytetrack.yaml"`). Xem dòng 38-42 và 209-215, file `stream_manager.py`.

### Đầu ra
Mỗi đối tượng được gắn một **Tracking ID** cố định (số nguyên dương), đi kèm tọa độ Bounding Box cập nhật liên tục theo từng frame:
```
Tracked Objects: {ID=1, x, y, w, h, cls=1}  ← Giáo viên (ứng viên)
                 {ID=2, x, y, w, h, cls=0}  ← Sinh viên
                 {ID=3, x, y, w, h, cls=0}  ← Sinh viên
                 ...
```

---

## Giai đoạn 3: Calibration & Teacher Lock

Đây là giai đoạn **quan trọng nhất và tinh tế nhất** của pipeline. Mục tiêu là xác định chính xác ai là Giáo viên, ai là Sinh viên, và biến đổi tọa độ Pixel thành tọa độ thực (mét) trên mặt sàn lớp học.

### 3a. Biến đổi Tọa độ: Pixel → Mét (Homography)
Hệ thống sử dụng ma trận Homography $H$ (3×3) để ánh xạ điểm neo dưới chân của mỗi người từ không gian Pixel sang không gian thực (mét):

$$\begin{pmatrix} x_m \\ y_m \\ 1 \end{pmatrix} \sim H \cdot \begin{pmatrix} x_{px} \\ y_{px} \\ 1 \end{pmatrix}$$

- **Điểm neo (Anchor Point):** Thay vì dùng tâm Bounding Box, hệ thống tính điểm neo tại chân người:
  - Giáo viên: `anchor = (cx, y2)` — điểm chân chính xác
  - Sinh viên (ngồi, bị bàn che): `anchor = (cx, y2 + K × box_height)` với `K = STUDENT_FOOT_K = 0.3` — ước tính điểm tiếp sàn của phần chân bị khuất
- **Ma trận H** được hiệu chỉnh thủ công một lần duy nhất bằng 4 điểm tham chiếu (góc khu vực bàn học), lưu vào `config/homography_config.json`.

### 3b. Teacher ID Lock — Khóa danh tính Giáo viên
Thuật toán Teacher Lock (xem `core/tracker.py`) hoạt động theo nguyên lý **Bayesian Probability kết hợp Temporal Continuity**:

1. **Tích lũy xác suất:** Với mỗi Tracking ID, xây dựng xác suất tích lũy làm giáo viên theo thời gian:
   ```
   teacher_probs[ID] = 0.25 × p_yolo + 0.75 × teacher_probs[ID]_trước
   ```
   Trong đó `p_yolo = conf` nếu YOLO phân loại là `cls=1` (giáo viên), ngược lại `p_yolo = 0`.

2. **Khóa ID (Lock):** Khi một ID đủ điều kiện (`cls=1` với `conf > 0.40` hoặc tích lũy `prob ≥ 0.15`), ID này được "khóa" làm giáo viên.

3. **Grace Period 15 giây:** Nếu giáo viên mất khỏi camera dưới 15 giây (tạm thời bị che khuất), hệ thống **giữ nguyên ID lock** và sử dụng tọa độ cuối cùng đã biết thay vì reset. Ngăn chặn hiện tượng flicker (nhấp nháy chỉ số).

4. **MeanShift Clustering — Xác định ghế ngồi Sinh viên:** Trong 3 giây hiệu chỉnh đầu tiên, hệ thống gom cụm (clustering) tất cả detection `cls=0` bằng thuật toán MeanShift với `bandwidth=40px` để xác định các **vị trí ghế ngồi cố định** của sinh viên. Cụm được cập nhật lại mỗi 5 giây. Điều này giúp hệ thống ổn định ngay cả khi YOLO tạm thời miss một sinh viên.

### Đầu ra
```
M_t = (x_m, y_m)                            ← Tọa độ Giáo viên (mét)
M_S = [(x1_m, y1_m), (x2_m, y2_m), ...]    ← Danh sách tọa độ N Sinh viên (mét)
```

---

## Giai đoạn 4: Spatial Analysis — Phân tích Không gian

### 4a. Chỉ số Khoảng cách $I_{\text{khoảng cách}}(t)$

**Bước 1 — Tính khoảng cách Euclid:**
Tại mỗi thời điểm $t$, tính khoảng cách thực (mét) từ giáo viên $T(t)$ đến từng sinh viên $S_i(t)$:

$$d_i(t) = \bigl\|S_i(t) - T(t)\bigr\| = \sqrt{(x_i - x_T)^2 + (y_i - y_T)^2}$$

**Bước 2 — Hàm suy giảm mũ (Exponential Decay):**
Khoảng cách thô $d_i(t)$ được ánh xạ qua hàm suy giảm để mô hình hóa quan sát thực tế: ảnh hưởng của sự gần gũi giảm phi tuyến theo khoảng cách (1m vs 2m quan trọng hơn nhiều so với 8m vs 9m):

$$f(d_i(t)) = e^{-\beta \cdot d_i(t)}, \quad \beta > 0$$

- Khi $d_i = 0$: $f = 1$ (giáo viên đứng ngay cạnh sinh viên)
- Khi $d_i \to \infty$: $f \to 0$
- **Giá trị mặc định:** $\beta = 0.15$ (xem `config.py`, dòng 96)

**Bước 3 — Tổng hợp toàn lớp:**
Lấy trung bình số học trên toàn bộ $N$ sinh viên đang có mặt:

$$\boxed{I_{\text{khoảng cách}}(t) = \frac{1}{N} \sum_{i=1}^{N} e^{-\beta \cdot d_i(t)}}$$

- $I_{\text{khoảng cách}} \in (0, 1]$
- $I_{\text{khoảng cách}} \to 1$: Giáo viên đang ở rất gần phần lớn sinh viên
- $I_{\text{khoảng cách}} \to 0$: Giáo viên ở xa phần lớn sinh viên

### 4b. Chỉ số Góc nhìn (Attention Zone) $I_{\text{góc}}(i, t)$

**Bước 1 — Tính góc hướng nhìn $\theta_i$:**
Sử dụng hệ tọa độ ảnh kỹ thuật số (gốc $O$ ở góc trên trái, trục $+Y$ hướng **xuống dưới**). Hướng nhìn bao quát của giáo viên từ bục giảng xuống lớp trùng với chiều $+Y$.

$$\Delta Y_i = y_i - Y_T \quad (\Delta Y_i > 0 \Leftrightarrow \text{sinh viên ở phía trước GV})$$

$$\theta_i = \arccos\!\left(\frac{\Delta Y_i}{d_i}\right) \times \frac{180}{\pi}, \quad \theta_i \in [0°, 180°]$$

**Bước 2 — Hàm phân nhánh suy giảm bậc hai:**
Ba vùng nhận thức được xác định dựa trên $\theta_i$:

$$I_{\text{góc}}(i, t) = \begin{cases} 0 & \text{nếu } 45° \le \theta_i \le 135° \quad \text{(Vùng chết)} \\ 1 - \left(\dfrac{\theta_i}{135}\right)^{\!2} & \text{các trường hợp còn lại} \end{cases}$$

| Vùng | Khoảng $\theta_i$ | Ý nghĩa |
|---|---|---|
| **Vùng Tập trung** | $0° \le \theta_i < 45°$ | Sinh viên trong tầm nhìn trực diện |
| **Vùng Chết** (ép về 0) | $45° \le \theta_i \le 135°$ | Ngoài tầm nhìn có hiệu quả |
| **Vùng sau lưng** | $135° < \theta_i \le 180°$ | Sinh viên sau lưng GV, suy giảm nhanh |

**Bước 3 — Tổng hợp toàn lớp:**

$$\boxed{I_{\text{chú ý}}(t) = \frac{1}{N} \sum_{i=1}^{N} I_{\text{góc}}(i, t)}$$

---

## Giai đoạn 5: Temporal Behavior Analysis — Phân tích Hành vi theo thời gian

### Mục tiêu
Đánh giá mức độ **di chuyển chủ động** của giáo viên trong lớp. Một giáo viên đứng cố định tại bục giảng cả buổi sẽ bị phạt dần theo thời gian.

### 5a. Tích lũy Quãng đường $D_{5s}(t)$
Đo tổng quãng đường giáo viên di chuyển trong cửa sổ quan sát $W = 5$ giây gần nhất:

$$D_{5s}(t) = \sum_{k=t-W+1}^{t} \bigl\|T(k) - T(k-1)\bigr\|$$

Trước khi tính khoảng cách pixel, hệ thống lọc noise bằng ngưỡng:

> Nếu $\|\Delta_{px}\| > \epsilon_{px}$ (với $\epsilon_{px} = 15$ pixel) → giáo viên đang di chuyển thực sự; ngược lại là đứng yên (noise rung lắc camera).

### 5b. Cơ chế cập nhật Bậc đứng yên $n(t)$
Sau mỗi cửa sổ $W$ giây, bậc đứng yên được cập nhật:

$$n(t) = \begin{cases} 0 & \text{nếu } D_{5s}(t) > d_{\min} \quad (d_{\min} = 0.5\,\text{m}) \\ n(t-W) + 1 & \text{nếu } D_{5s}(t) \le d_{\min} \end{cases}$$

Logic này đảm bảo: mọi di chuyển có ý nghĩa đều **reset hoàn toàn** bộ đếm đứng yên, trong khi chỉ những đoạn đứng yên **kéo dài và liên tiếp** mới tích lũy $n(t)$.

### 5c. Chỉ số phạt đứng yên $C_\tau$ (Idle Activity Penalty)
Từ bậc đứng yên $n(t)$, hàm mũ bão hòa biến $n(t)$ thành hệ số phạt $C_\tau \in [0, 1)$:

$$\boxed{C_\tau = A_{\text{hoạt động}}(t) = 1 - e^{-\lambda \cdot n(t)}, \quad \lambda > 0}$$

- **Giá trị mặc định:** $\lambda = 0.3$ (xem `config.py`, dòng 98)
- $n(t) = 0$ (vừa di chuyển): $C_\tau = 0$ — Không phạt
- $n(t) = 1$ (đứng yên 5 giây): $C_\tau = 1 - e^{-0.3} \approx 0.26$
- $n(t) = 2$ (đứng yên 10 giây): $C_\tau \approx 0.45$
- $n(t) \to \infty$: $C_\tau \to 1$ — Phạt tối đa

> **Thiết kế có chủ đích:** Hàm mũ bão hòa đảm bảo rằng những đoạn dừng ngắn tự nhiên trong giảng dạy (giải thích slide, lắng nghe sinh viên) không bị phạt nặng, trong khi trạng thái đứng yên kéo dài thực sự mới ảnh hưởng đến chỉ số.

---

## Giai đoạn 6: TSII Computation — Tính toán Chỉ số TSII

### 6a. Công thức TSII tức thời (Real-time TSII)

Tổng hợp ba thành phần từ các giai đoạn trước vào phương trình chính:

$$\boxed{\text{TSII}(t) = \frac{1}{2}\!\left(\frac{1}{N}\sum_{i=1}^{N} e^{-\beta \|S_i(t) - T(t)\|} + \frac{1}{N}\sum_{i=1}^{N} I_{\text{góc}}(i,\,t)\right) - \gamma \left(1 - e^{-\lambda\,n(t)}\right)}$$

- **Giá trị mặc định:** $\gamma = 0.15$, $\beta = 0.15$, $\lambda = 0.3$
- **Vai trò của $\gamma$:** Hệ số trọng số phạt tối đa (Maximum Penalty Weight). Dù giáo viên đứng im cả buổi, điểm TSII chỉ bị trừ tối đa $\gamma = 0.15$ — tức 15% thang đo. Điều này phản ánh triết lý: đứng yên làm giảm tương tác nhưng không phủ nhận hoàn toàn chất lượng giảng dạy.

### 6b. Làm mượt EMA — TSII_30s

Giá trị $\text{TSII}(t)$ tức thời dao động mạnh theo từng giây. Để hiển thị ổn định, hệ thống áp dụng Exponential Moving Average tương đương cửa sổ 30 giây:

$$\text{TSII}_{30s}(t) = \alpha_{\text{EMA}} \cdot \text{TSII}(t) + (1 - \alpha_{\text{EMA}}) \cdot \text{TSII}_{30s}(t-1)$$

$$\text{với } \alpha_{\text{EMA}} = \frac{2}{30 + 1} \approx 0.0645$$

### 6c. Chỉ số tổng kết cuối buổi — TSII_final

$$\text{TSII}_{\text{final}} = \frac{1}{T} \sum_{t=1}^{T} \text{TSII}(t)$$

- $T$: Tổng số giây của tiết học
- Là chỉ số duy nhất để so sánh chất lượng tương tác giữa các giáo viên hoặc giữa các tiết dạy theo thời gian.

### 6d. Phát hiện Khoảng trống tương tác (Gap Detection)
Mỗi $\Delta_T = 60$ giây, hệ thống kiểm tra phân đoạn thời gian hiện tại:
- Nếu **phương sai** $\sigma^2 < \tau_\sigma = 0.05$ **VÀ** trung bình $\bar{\phi} < \tau_\mu = 0.15$: Phân đoạn này bị ghi nhận là **Khoảng trống tương tác** (Interaction Gap) — một sự kiện cảnh báo sư phạm.

---

## Giai đoạn 7: Heatmap & Post-processing

### 7a. Lưu trữ Quỹ đạo
Tọa độ thực $M_t = (x_m, y_m)$ của giáo viên tại mỗi giây được đẩy vào một mảng lịch sử (History Array) trong suốt tiết học.

### 7b. Tạo Heatmap
Khi tiết học kết thúc (lệnh `DELETE /sessions/{id}` được gọi), hệ thống áp dụng **Gaussian Kernel Density Estimation (KDE)** lên toàn bộ mảng lịch sử tọa độ:

$$\hat{f}(x, y) = \frac{1}{n h^2} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}, \frac{y - y_i}{h}\right)$$

Trong đó $K$ là nhân Gaussian và $h$ là bandwidth tự động ước lượng. Kết quả là một **Bản đồ nhiệt (Heatmap)** dạng ảnh PNG, trực quan hóa các "điểm nóng" nơi giáo viên thường xuyên đứng. Xem `coding/core/heatmap_generator.py`.

---

## 3. Các Siêu tham số và Giá trị mặc định

| Ký hiệu | Tên | Giá trị | Ý nghĩa |
|---|---|---|---|
| $\beta$ | Hệ số suy giảm khoảng cách | `0.15` | Tốc độ giảm tác động tương tác theo khoảng cách |
| $\epsilon_{px}$ | Ngưỡng đứng yên pixel | `15 px` | Khoảng dịch chuyển tối thiểu để tính là "di chuyển" |
| $d_{\min}$ | Ngưỡng quãng đường tối thiểu | `0.5 m` | Để reset bậc đứng yên $n(t)$ |
| $W$ | Cửa sổ quan sát di chuyển | `5 giây` | Tích lũy $D_{5s}$ |
| $\lambda$ | Hệ số tốc độ phạt | `0.3` | Tốc độ tăng trưởng của hình phạt theo $n(t)$ |
| $\gamma$ | Trọng số phạt tối đa | `0.15` | Mức phạt tối đa (15% thang điểm) |
| $\alpha_{\text{EMA}}$ | Hệ số làm mượt EMA | `0.0645` | Tương đương Moving Average 30 giây |
| $d_{\text{threshold}}$ | Ngưỡng tương tác gần | `3.5 m` | Khoảng cách để hiển thị cảnh báo "Tiếp cận" |
| $\Delta_T$ | Chu kỳ kiểm tra Gap | `60 giây` | Tần suất phát hiện khoảng trống tương tác |

---

## 4. Luồng Dữ liệu Đầu ra (Output Streams)

Hệ thống cung cấp hai kênh phân phối dữ liệu song song:

### Kênh 1: MJPEG Video Stream
- **Endpoint:** `GET /video_feed/{session_id}`
- **Nội dung:** Frame gốc được vẽ đè (Overlay) Bounding Box, màu sắc phân biệt (Giáo viên: đỏ, Sinh viên: xanh), chỉ số HUD (TSII_live, n_gap, d_nearest, sec_idx) tại góc màn hình.
- **Tốc độ:** ~25 fps

### Kênh 2: WebSocket Stats Stream
- **Endpoint:** `WS /ws/{session_id}`
- **Nội dung:** JSON bao gồm: `tsii_live`, `tsii_cumulative`, `avg_A_30s` ($I_{\text{chú ý}}$), `avg_B_30s` ($I_{\text{khoảng cách}}$), `C_tau`, `n_gap`, `d_nearest`, danh sách sự kiện sư phạm.
- **Tần suất:** 2 lần/giây

---

## 5. Quy trình Tính toán (Bảng tóm tắt)

| Bước | Đầu vào | Xử lý | Đầu ra |
|---|---|---|---|
| 1 | Frame thô (RGB) | YOLOv26m inference | Bounding Boxes [x1,y1,x2,y2,cls,conf] |
| 2 | Bounding Boxes | STGTracker association | Tracked Objects {ID, box} |
| 3 | Tracked Objects | Teacher Lock + Homography | $M_t$ (mét), $\{M_{si}\}$ (mét) |
| 4a | $M_t$, $\{M_{si}\}$ | Euclidean + Exp Decay | $I_{\text{khoảng cách}}(t) \in (0,1]$ |
| 4b | $M_t$, $\{M_{si}\}$ | $\Delta Y_i$, Arccosine, Piecewise | $I_{\text{chú ý}}(t) \in [0,1]$ |
| 5 | $M_t$ lịch sử | $D_{5s}$, $n(t)$ counter, Exp Sat. | $C_\tau = 1 - e^{-\lambda n(t)}$ |
| 6 | $I_{\text{khoảng cách}}$, $I_{\text{chú ý}}$, $C_\tau$ | TSII Formula + EMA | TSII_live, TSII_30s |
| 7 | TSII_live (all $t$) | Mean | TSII_final |
| 8 | $M_t$ history | Gaussian KDE | Heatmap PNG |
