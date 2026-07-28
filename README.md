# Teacher-Student Interaction Index (TSII) V3 - AI Microservices

Dự án này là hệ thống phân tích và đánh giá mức độ tương tác giữa giáo viên và học sinh trong không gian lớp học sử dụng Trí tuệ nhân tạo (Computer Vision & Deep Learning). Hệ thống tính toán chỉ số **TSII (Teacher-Student Interaction Index)** theo thời gian thực dựa trên các yếu tố:
- Khoảng cách từ giáo viên đến từng học sinh.
- Góc nhìn (Attention) của giáo viên.
- Sự phân bổ đều đặn và thời gian dừng (Dwell time / Gap penalty).

## 🏛 Kiến trúc Hệ Thống (Microservices Architecture)

Hệ thống được thiết kế theo chuẩn Microservice để sẵn sàng đưa lên môi trường Production thực tế (tích hợp vào Web Frontend):

- **Core AI (`core/`)**: Chứa lõi thuật toán (YOLOv26, TSII Engine, Ma trận Homography).
- **AI Service (`ai_service/`)**: Microservice (FastAPI - Port 8001) chịu trách nhiệm chạy ngầm YOLO và xuất luồng video MJPEG + Dữ liệu điểm số JSON.
- **API Gateway**: Được chạy ở repo Backend/NestJS, gọi tới AI Service qua `AI_SERVICE_URL`.
- **Testing UI (`app.py`, `ui/`)**: Giao diện Streamlit dùng để debug thuật toán và phân tích offline.

## 📁 Cấu trúc thư mục chính

```text
ai_service/          FastAPI app, schemas, session/stream manager
core/                Thuật toán YOLO tracking, TSII, heatmap, calibration
ui/                  Streamlit debug UI
app.py               Entrypoint Streamlit
requirements-ai.txt  Dependencies cho FastAPI AI service
.env.example         Template biến môi trường, không chứa secret thật
```

## 🚀 Hướng Dẫn Cài Đặt và Chạy (Docker)

Cách nhanh nhất để chạy hệ thống là sử dụng Docker Compose:

1. **Cấu hình môi trường:**
   ```bash
   cp .env.example .env
   # Sửa file .env để điền link RTSP Camera của lớp học
   ```

2. **Khởi chạy hệ thống:**
   ```bash
   docker-compose up --build
   ```

Hệ thống sẽ chạy ở 2 port:
- `http://localhost:8000/docs` : Danh sách các API của Gateway (Dành cho Frontend Web)
- `http://localhost:8001/docs` : Cổng gốc của AI Service

## 💻 Chạy Cục Bộ (Local - Dành cho Developer)

Nếu bạn muốn debug trực tiếp bằng Python:
```bash
# Cài đặt thư viện AI service
pip install -r requirements-ai.txt

# Bật AI Service
uvicorn ai_service.main:app --host 0.0.0.0 --port 8001 --reload
```

Chạy Streamlit debug UI:

```bash
pip install -r requirements-ai.txt -r requirements-streamlit.txt
streamlit run app.py
```

## 🧠 Tích hợp Frontend

Để hiển thị luồng Camera lên giao diện Web (React/Vue/HTML), bạn không cần cấu hình giải mã RTSP hay WebRTC phức tạp. Chỉ cần nhúng thẻ `<img>`:
```html
<img src="http://localhost:8000/api/v1/sessions/ID_PHIEN/video_feed" />
```

Dữ liệu để vẽ biểu đồ được cập nhật mỗi giây tại:
```http
GET http://localhost:8000/api/v1/sessions/ID_PHIEN/stats
```
