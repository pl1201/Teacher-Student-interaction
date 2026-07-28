# AI Service Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Cài đặt các thư viện hệ thống cần thiết cho OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt PyTorch CPU trước để tránh Docker tải CUDA nặng 5GB gây sập (EOF error)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copy requirements và cài đặt
COPY requirements-ai.txt .
RUN pip install --no-cache-dir -r requirements-ai.txt

# Copy toàn bộ mã nguồn
COPY core/ ./core/
COPY ai_service/ ./ai_service/

# Expose port 8001
EXPOSE 8001

# Chạy AI Service
CMD ["uvicorn", "ai_service.main:app", "--host", "0.0.0.0", "--port", "8001"]
