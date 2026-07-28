# Kế Hoạch Đánh Giá TSII

Mục tiêu là giúp nhóm nghiên cứu biết rõ:

- Cần đánh giá những gì.
- Cần chuẩn bị dữ liệu gì.
- Dùng metric nào.
- So sánh với baseline nào.
- Viết phần `Experiments and Results`, `Discussion`, `Conclusion` ra sao.

Ý tưởng quan trọng nhất:

> TSII không nên được đánh giá như một mô hình nhận diện ảnh đơn thuần. TSII nên được đánh giá như một **chỉ số phân tích tương tác không gian trong lớp học**.

---

## 1. Tóm Tắt Hướng Đánh Giá

Bài báo nên đánh giá theo 4 nhóm chính:

| Nhóm | Câu hỏi cần trả lời | Vai trò trong bài báo |
|---|---|---|
| 1. Kiểm tra detector | YOLO có phát hiện đúng giáo viên và sinh viên không? | Chứng minh tọa độ đầu vào đủ tin cậy. |
| 2. Phân tích TSII theo buổi học | Chỉ số TSII có phản ánh được các kiểu tương tác khác nhau không? | Chứng minh TSII hoạt động hợp lý trên dữ liệu thật. |
| 3. So sánh với baseline đơn giản | TSII có tốt hơn các chỉ số khoảng cách/di chuyển đơn giản không? | Chứng minh công thức TSII là cần thiết. |
| 4. Đánh giá với con người/chuyên gia | TSII có tương quan với cảm nhận của người đánh giá không? | Chứng minh ý nghĩa sư phạm của chỉ số. |

Nếu có thêm thời gian, nên làm thêm:

| Nhóm mở rộng | Mục đích |
|---|---|
| Phân tích độ nhạy tham số | Chứng minh TSII không phụ thuộc quá mạnh vào một bộ tham số duy nhất. |
| Đánh giá runtime | Chứng minh hệ thống có thể chạy real-time. |
| Phỏng vấn giáo viên | Chứng minh dashboard/heatmap có ích cho phản tư sư phạm. |

---

## 2. Bảng Check chi tiết

| Việc cần làm | Dữ liệu cần có | Metric / kết quả | Mức ưu tiên |
|---|---|---|---|
| Đánh giá YOLOv26 | Ảnh đã gán nhãn teacher/student | Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95 | Bắt buộc |
| Tính TSII cho từng session | Video hoặc log TSII của 18 buổi | TSII_final, TSII_mean, C_tau, interaction_time_pct | Bắt buộc |
| Vẽ timeline TSII | Log TSII theo giây | Đồ thị TSII theo thời gian | Bắt buộc |
| Vẽ heatmap giáo viên | Lịch sử tọa độ giáo viên | Heatmap/quỹ đạo di chuyển | Bắt buộc |
| So sánh baseline | TSII + các chỉ số đơn giản | Spearman, F1 gap, ranking stability | Rất nên có |
| Gán nhãn clip bởi con người | 30--100 clip ngắn | Human rating 1--5 | Rất nên có |
| Tính tương quan TSII với người đánh giá | TSII_mean mỗi clip + điểm người đánh giá | Spearman rho, Pearson r | Rất nên có |
| Tính độ đồng thuận người đánh giá | Điểm từ 2--3 người | ICC, Fleiss' Kappa hoặc Cronbach's alpha | Nên có |
| Phân tích độ nhạy tham số | Chạy lại TSII với nhiều tham số | Rank stability, sensitivity plot | Nâng cao |
| Đánh giá runtime | Log tốc độ xử lý | FPS, latency, memory | Nên có |

---

## 3. Nhóm 1 - Đánh Giá Detector

### Mục tiêu

Chứng minh YOLOv26 phát hiện giáo viên và sinh viên đủ tốt để lấy tọa độ tính TSII.

### Vì sao cần phần này?

Nếu detector sai nhiều, toàn bộ TSII phía sau sẽ không đáng tin. Vì vậy cần chứng minh tầng thị giác máy tính hoạt động ổn.

### Metric nên dùng

| Metric | Ý nghĩa dễ hiểu |
|---|---|
| Precision | Trong các box model phát hiện, bao nhiêu box là đúng. |
| Recall | Trong các đối tượng thật, model tìm được bao nhiêu. |
| F1-score | Trung hòa giữa Precision và Recall. |
| AP@0.5 | Độ chính xác phát hiện với ngưỡng IoU 0.5. |
| mAP@0.5 | Trung bình AP của các class tại IoU 0.5. |
| mAP@0.5:0.95 | Metric khó hơn, đánh giá độ chính xác localization chặt hơn. |

### Bảng nên đưa vào bài

| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| Teacher | ... | ... | ... | 98.5 | ... |
| Student | ... | ... | ... | 99.4 | ... |
| Overall | >97 | >92 | ... | 98.9 | 91.4 |

### Câu nên viết trong bài

> Detector validation confirms that the coordinate extraction layer is sufficiently reliable for downstream TSII computation.

Nói đơn giản: YOLO chỉ là tầng lấy tọa độ, không phải đóng góp chính của bài.

---

## 4. Nhóm 2 - Phân Tích TSII Theo Session

### Mục tiêu

Chứng minh TSII tạo ra các tín hiệu có ý nghĩa trên các buổi học thật.

### Cần tính gì cho mỗi buổi học?

| Chỉ số | Ý nghĩa |
|---|---|
| TSII_final | Điểm tương tác tổng kết cả buổi. |
| TSII_mean | Điểm tương tác trung bình. |
| TSII_std | Độ dao động tương tác theo thời gian. |
| I_distance_mean | Trung bình thành phần khoảng cách. |
| I_attention_mean | Trung bình thành phần hướng/chú ý. |
| C_tau_mean | Mức phạt đứng yên trung bình. |
| interaction_time_pct | % thời gian giáo viên ở gần sinh viên. |
| distribution_cv | Độ lệch phân phối tương tác giữa các sinh viên. |
| d_nearest_mean | Khoảng cách trung bình tới sinh viên gần nhất. |

### Bảng nên đưa vào bài

| Session | Duration | Students | TSII_final | Distance | Attention | Idle penalty | n_gap | Interaction % | Distribution CV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S01 | 45m | 18 | ... | ... | ... | ... | ... | ... | ... |
| S02 | 45m | 12 | ... | ... | ... | ... | ... | ... | ... |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

### Hình nên có

| Hình | Mục đích |
|---|---|
| TSII timeline | Cho thấy điểm TSII thay đổi theo thời gian. |
| Component timeline | Cho thấy Distance, Attention, Idle penalty đóng góp ra sao. |
| Heatmap giáo viên | Cho thấy giáo viên thường đứng/di chuyển ở đâu. |
| Boxplot TSII các session | So sánh phân phối TSII giữa các buổi. |
| Bar chart dwell time theo sinh viên | Xem giáo viên tương tác lệch về sinh viên nào không. |

### Cách diễn giải kết quả

Nếu TSII cao:

- Giáo viên thường di chuyển gần sinh viên hơn.
- Ít bị phạt đứng yên.
- Ít gap tương tác.
- Heatmap phân bố rộng hơn.

Nếu TSII thấp:

- Giáo viên có thể đứng lâu ở bục giảng.
- Ít tiếp cận sinh viên.
- Có nhiều gap tương tác.
- Heatmap tập trung một vùng hẹp.

---

## 5. Nhóm 3 - So Sánh TSII Với Baseline Đơn Giản

### Mục tiêu

Chứng minh TSII tốt hơn các chỉ số đơn giản chỉ dựa trên một yếu tố.

Không nên so TSII trực tiếp với YOLO/ST-GNN/VLM bằng accuracy, vì nhiệm vụ khác nhau. TSII là chỉ số tương tác liên tục, không phải classifier.

### Baseline nên dùng

| Baseline | Công thức / cách tính | Hạn chế |
|---|---|---|
| Distance-only | Trung bình `exp(-beta * distance)` | Chỉ biết gần/xa, không biết hướng hay đứng yên. |
| Nearest-distance | Khoảng cách tới sinh viên gần nhất | Gần một sinh viên không đại diện cả lớp. |
| Proxemic-zone score | Chấm điểm theo vùng Hall: personal/social/public | Bị nhảy bậc do threshold cứng. |
| Mobility-only | `1 - C_tau` | Di chuyển nhiều chưa chắc tương tác tốt. |
| Front-zone ratio | % thời gian đứng ở bục giảng/front zone | Quá thô, phụ thuộc layout phòng. |

### Metric so sánh

Nếu có điểm người đánh giá:

| Metric | Ý nghĩa |
|---|---|
| Spearman correlation | TSII có cùng xu hướng với đánh giá con người không. |
| Pearson correlation | Quan hệ tuyến tính giữa TSII và điểm người đánh giá. |
| MAE | Sai số giữa chỉ số và điểm người đánh giá. |

Nếu có nhãn high/low interaction:

| Metric | Ý nghĩa |
|---|---|
| Accuracy | Dự đoán đúng bao nhiêu clip. |
| Precision | Dự đoán high interaction có đáng tin không. |
| Recall | Có bỏ sót nhiều clip high interaction không. |
| F1 | Cân bằng giữa precision và recall. |
| AUC | Khả năng xếp hạng high/low interaction. |

### Bảng nên đưa vào bài

| Index | Spearman với expert rating | Gap F1 | Stability | Interpretability |
|---|---:|---:|---:|---|
| Distance-only | ... | ... | ... | Medium |
| Nearest-distance | ... | ... | ... | Medium |
| Proxemic-zone score | ... | ... | ... | High |
| Mobility-only | ... | ... | ... | Medium |
| Front-zone ratio | ... | ... | ... | High |
| TSII | ... | ... | ... | High |

### Kỳ vọng kết quả

TSII nên có tương quan cao hơn với expert rating so với baseline, vì TSII kết hợp nhiều yếu tố:

- khoảng cách,
- hướng/chú ý,
- đứng yên/di chuyển.

---

## 6. Nhóm 4 - Đánh Giá Bằng Con Người / Chuyên Gia

### Mục tiêu

Chứng minh TSII có ý nghĩa sư phạm, tức là điểm TSII khớp với cảm nhận của người đánh giá về mức độ tương tác.

### Cách làm đơn giản nhất

1. Chọn các clip ngắn 30--60 giây.
2. Mỗi clip lấy từ các tình huống khác nhau:
   - giảng bài ở bục,
   - đi quanh lớp,
   - hỗ trợ cá nhân,
   - đứng yên lâu,
   - tương tác nhóm.
3. Nhờ 2--3 người đánh giá.
4. Mỗi người chấm điểm tương tác từ 1 đến 5.
5. Tính tương quan giữa TSII và điểm trung bình của người đánh giá.

### Thang điểm đề xuất

| Điểm | Ý nghĩa |
|---:|---|
| 1 | Tương tác rất thấp |
| 2 | Tương tác thấp |
| 3 | Tương tác trung bình |
| 4 | Tương tác cao |
| 5 | Tương tác rất cao |

### Rubric tốt hơn

Nếu muốn bài mạnh hơn, thay vì hỏi một câu chung, hãy chấm 4 tiêu chí:

| Tiêu chí người đánh giá | Thành phần TSII tương ứng |
|---|---|
| Giáo viên có ở gần sinh viên không? | I_distance |
| Giáo viên có hướng/chú ý tới sinh viên không? | I_attention |
| Giáo viên có di chuyển/circulate không? | 1 - C_tau |
| Giáo viên có phân phối tương tác đều không? | distribution_cv |

### Metric nên tính

| Metric | Dùng để làm gì |
|---|---|
| Spearman rho | Metric chính, phù hợp với thang Likert 1--5. |
| Pearson r | Metric phụ, đo tương quan tuyến tính. |
| ICC | Độ đồng thuận giữa nhiều người chấm. |
| Fleiss' Kappa | Nếu chuyển điểm thành nhãn low/medium/high. |
| Cronbach's alpha | Nếu dùng rubric nhiều câu hỏi. |

### Bảng nên đưa vào bài

| Metric | TSII | Distance-only | Zone-score | Mobility-only |
|---|---:|---:|---:|---:|
| Spearman rho | ... | ... | ... | ... |
| Pearson r | ... | ... | ... | ... |
| MAE | ... | ... | ... | ... |

### Kỳ vọng kết quả

TSII nên có tương quan dương rõ ràng với điểm người đánh giá. Nếu có thể, TSII nên cao hơn các baseline đơn giản.

---

## 7. Nhóm Mở Rộng - Phân Tích Độ Nhạy Tham Số

### Mục tiêu

Chứng minh TSII không phụ thuộc quá nhiều vào một bộ tham số duy nhất.

### Tham số nên thử

| Tham số | Giá trị mặc định | Giá trị nên thử |
|---|---:|---|
| beta | 0.15 | 0.10, 0.15, 0.20 |
| gamma | 0.15 | 0.10, 0.15, 0.20 |
| lambda | 0.30 | 0.20, 0.30, 0.40 |
| W | 5s | 3s, 5s, 10s |
| epsilon_px | 15px offline | 10, 15, 25 |

### Metric

| Metric | Ý nghĩa |
|---|---|
| Rank stability | Thứ hạng session có thay đổi nhiều không. |
| Score variance | Điểm TSII thay đổi mạnh hay nhẹ khi đổi tham số. |
| Human-correlation stability | Tương quan với người đánh giá có giữ ổn định không. |



## Kết Luận Ngắn Gọn

Hướng đánh giá phù hợp nhất cho bài này là:

> Đánh giá TSII như một chỉ số phân tích tương tác không gian, không phải như một mô hình phân loại hành vi.

Do đó, bài nên chứng minh 4 điều:

1. Tọa độ đầu vào đủ chính xác.
2. TSII phản ứng hợp lý với hành vi giáo viên trong lớp.
3. TSII tốt hơn các baseline đơn giản.
4. TSII tương quan với đánh giá của con người.

Nếu làm được 4 điều này, phần thực nghiệm của bài sẽ có nền tảng rất tốt.


---------------------------------------------------------------------------
50 epochs completed in 5.109 hours.
Optimizer stripped from /kaggle/working/runs/classroom_yolo26/weights/last.pt, 44.0MB
Optimizer stripped from /kaggle/working/runs/classroom_yolo26/weights/best.pt, 44.0MB

Validating /kaggle/working/runs/classroom_yolo26/weights/best.pt...
Ultralytics 8.4.73 🚀 Python-3.12.12 torch-2.10.0+cu128 CUDA:0 (Tesla T4, 14912MiB)
YOLO26m summary (fused): 132 layers, 20,350,994 parameters, 0 gradients, 67.9 GFLOPs
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 68/68 3.0it/s 22.5s0.3ss
                   all       2161      28876      0.969      0.953      0.988      0.914
               student       2135      27015       0.98      0.976      0.993      0.941
               teacher       1760       1861      0.958      0.931      0.984      0.886
Speed: 0.1ms preprocess, 6.4ms inference, 0.0ms loss, 0.1ms postprocess per image
Results saved to /kaggle/working/runs/classroom_yolo26

============================================================
✅ Training Complete!
============================================================
Ultralytics 8.4.73 🚀 Python-3.12.12 torch-2.10.0+cu128 CUDA:0 (Tesla T4, 14912MiB)
YOLO26m summary (fused): 132 layers, 20,350,994 parameters, 0 gradients, 67.9 GFLOPs
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 3836.3±913.5 MB/s, size: 308.0 KB)
val: Scanning /kaggle/working/YOLO_Dataset/labels/val.cache... 2161 images, 5 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 2161/2161 906.4Mit/s 0.0s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 136/136 3.1it/s 44.2s0.3ss
                   all       2161      28876      0.969      0.953      0.988      0.914
               student       2135      27015       0.98      0.976      0.993      0.941
               teacher       1760       1861      0.958       0.93      0.984      0.887
Speed: 0.5ms preprocess, 16.9ms inference, 0.0ms loss, 0.2ms postprocess per image
Results saved to /kaggle/working/runs/detect/val

📊 Validation Metrics:
Precision   : 0.9691
Recall      : 0.9530
mAP50       : 0.9884
mAP50-95    : 0.9139
Accuracy(F1): 0.9610