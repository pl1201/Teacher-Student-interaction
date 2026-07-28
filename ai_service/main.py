# -*- coding: utf-8 -*-
"""
ai_service/main.py
------------------
FastAPI entry point cho AI Service (port 8001).

AI Service chịu trách nhiệm:
  - Quản lý các phiên phân tích camera (Session)
  - Chạy YOLO + TSIIEngine trong background thread
  - Cung cấp MJPEG stream và JSON stats cho API Gateway hoặc Frontend

Chạy bằng lệnh (đứng tại thư mục coding/):
    uvicorn ai_service.main:app --host 0.0.0.0 --port 8001 --reload
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import asyncio
import json
import logging
import math
import os
import sys
from pathlib import Path

logger = logging.getLogger("ai_service")
USE_RABBITMQ = os.environ.get("RABBITMQ_URL") is not None

# Đảm bảo thư mục gốc trong sys.path để import được core/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_service.schemas import (
    StreamStartRequest,
    TSIIStatsResponse,
    StreamStatusResponse,
    SessionSummaryResponse,
    PreviewRequest,
    PreviewResponse,
)
from ai_service.stream_manager import SessionRegistry
from core.config import (
    DEFAULT_MODEL_PATH,
    CONF_THRESHOLD,
    AI_DETECT_FPS,
    AI_STREAM_TARGET_FPS,
    AI_ENABLE_VIDEO_PACING,
    AI_MAX_CONCURRENT_SESSIONS,
    AI_MAX_CONCURRENT_INFERENCE,
    AI_MAX_RECONNECT_ATTEMPTS,
)

# ---------------------------------------------------------------------------
# Lifespan: khởi động RabbitMQ consumer (nếu có cấu hình)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Khởi động RabbitMQ Consumer ngầm khi app start."""
    if USE_RABBITMQ:
        from ai_service.messaging import start_command_consumer
        task = asyncio.create_task(start_command_consumer(registry))
        logger.info("[MQ] RabbitMQ consumer đã khởi động.")
    else:
        task = None
        logger.info("[MQ] RABBITMQ_URL không được cấu hình — bỏ qua RabbitMQ.")
    yield
    registry.stop_all_sessions()
    if task:
        task.cancel()

# ---------------------------------------------------------------------------
# App & Middleware
# ---------------------------------------------------------------------------

app = FastAPI(lifespan=lifespan,
    title="TSII V3 - AI Inference Service",
    description=(
        "Microservice phân tích hành vi giáo viên - học sinh từ camera.\n\n"
        "Cung cấp:\n"
        "- Luồng video MJPEG đã qua xử lý YOLO\n"
        "- Chỉ số TSII tính toán real-time\n"
        "- Quản lý nhiều phiên phân tích song song"
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global Session Registry
# ---------------------------------------------------------------------------

registry = SessionRegistry()


def sanitize_json(value):
    """Convert numpy/scalar values and non-finite floats into JSON-safe data."""
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if hasattr(value, "item"):
        try:
            return sanitize_json(value.item())
        except Exception:
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value

# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "TSII AI Service",
        "version": "3.0.0",
        "status": "running",
    }

@app.get("/health", tags=["Health"])
def health():
    sessions = registry.list_sessions()
    return {
        "status": "ok",
        "active_sessions": len(sessions),
        "model_path": DEFAULT_MODEL_PATH,
        "model_loaded": Path(DEFAULT_MODEL_PATH).exists(),
        "config": {
            "confidence": CONF_THRESHOLD,
            "detect_fps": AI_DETECT_FPS,
            "stream_target_fps": AI_STREAM_TARGET_FPS,
            "video_pacing": AI_ENABLE_VIDEO_PACING,
            "max_concurrent_sessions": AI_MAX_CONCURRENT_SESSIONS,
            "max_concurrent_inference": AI_MAX_CONCURRENT_INFERENCE,
            "max_reconnect_attempts": AI_MAX_RECONNECT_ATTEMPTS,
        },
        "sessions": sessions,
    }

# ---------------------------------------------------------------------------
# Session Management
# ---------------------------------------------------------------------------

@app.post("/sessions/start", response_model=StreamStatusResponse, tags=["Session"])
def start_session(body: StreamStartRequest):
    """
    Tạo một phiên phân tích mới và bắt đầu đọc camera.
    Trả về session_id để sử dụng cho các lệnh gọi tiếp theo.
    NOTE: Backend must resolve the camera/video source before calling this endpoint.
    """
    if not body.rtsp_url:
        raise HTTPException(
            status_code=400,
            detail="rtsp_url is required. Resolve camera/video fallback in the backend before calling AI Service.",
        )
    
    try:
        session = registry.create_session(
            rtsp_url=body.rtsp_url,
            session_id=body.session_id,
            d_threshold=body.d_threshold,
            beta=body.beta,
            alpha=body.alpha,
            lambda_val=body.lambda_val,
            gamma_val=body.gamma_val,
            w_val=body.w_val,
            epsilon_px=body.epsilon_px,
            k_tau=body.k_tau,
            gamma_decay=body.gamma_decay,
            teacher_init_box=body.teacher_init_box
        )
    except ValueError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    return StreamStatusResponse(
        session_id=session.session_id,
        is_running=session.is_running,
        rtsp_url=session.rtsp_url,
        total_seconds_processed=0,
    )


@app.post("/sessions/preview", response_model=PreviewResponse, tags=["Session"])
def preview_session(body: PreviewRequest):
    """
    Trích xuất frame đầu tiên và bounding box để Frontend hiển thị chọn giáo viên.
    """
    import cv2
    import base64
    from core.tracker import load_yolo_model
    
    cap = cv2.VideoCapture(body.rtsp_url)
    model = load_yolo_model(DEFAULT_MODEL_PATH)
    
    frame = None
    boxes_out = []
    
    # Try up to 30 frames to find one with people detections (handles fade-ins/black frames)
    for _ in range(30):
        ret, temp_frame = cap.read()
        if not ret:
            break
            
        results = model(temp_frame, conf=0.25, verbose=False)
        r = results[0]
        
        temp_boxes = []
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                temp_boxes.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cls": cls_id,
                    "conf": conf
                })
        
        frame = temp_frame
        boxes_out = temp_boxes
        
        if len(boxes_out) > 0:
            break
            
    cap.release()

    if frame is None:
        raise HTTPException(status_code=400, detail="Không thể đọc frame từ URL video.")

    # Encode frame to base64
    ret_enc, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    frame_b64 = ""
    if ret_enc:
        frame_b64 = base64.b64encode(buffer).decode('utf-8')

    return PreviewResponse(frame_base64=frame_b64, boxes=boxes_out)





@app.delete("/sessions/{session_id}", tags=["Session"])
def stop_session(session_id: str):
    """
    Dừng và giải phóng phiên phân tích.
    Trả về toàn bộ report cuối cùng (kể cả timeline).
    """
    session = registry.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' không tồn tại.")
        
    # Lấy báo cáo cuối cùng
    final_report = session.tsii_engine.finish_session()
    final_report["runtime_metrics"] = dict(session._latest_metrics)
    
    # Lấy thêm heatmap
    try:
        from core.heatmap_generator import generate_heatmap_base64
        final_report["heatmap_base64"] = generate_heatmap_base64(
            session.tsii_engine.teacher_m_history,
            student_positions=session.tsii_engine.last_students_m,
        )
    except Exception as e:
        logger.warning(f"[AI Service] Heatmap generation failed for {session_id}: {e}")
        final_report["heatmap_base64"] = None
        
    stopped = registry.stop_session(session_id)
    return {
        "message": f"Session '{session_id}' đã dừng.",
        "report": final_report
    }


@app.get("/sessions", tags=["Session"])
def list_sessions():
    """
    Liệt kê tất cả các phiên phân tích đang chạy.
    """
    return registry.list_sessions()


@app.get("/sessions/{session_id}/status", response_model=StreamStatusResponse, tags=["Session"])
def get_session_status(session_id: str):
    """
    Lấy trạng thái của một phiên phân tích.
    Trả về ended_naturally=True nếu video MP4 đã kết thúc tự nhiên.
    """
    session = registry.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' không tồn tại.")
    return StreamStatusResponse(
        session_id=session.session_id,
        is_running=session.is_running,
        rtsp_url=session.rtsp_url,
        total_seconds_processed=session._total_seconds,
        ended_naturally=session.ended_naturally,
    )

# ---------------------------------------------------------------------------
# Data & Stream Endpoints
# ---------------------------------------------------------------------------

@app.get("/sessions/{session_id}/stats", tags=["Data"])
def get_stats(session_id: str):
    """
    Lấy dữ liệu TSII mới nhất của phiên phân tích dưới dạng JSON.
    Frontend gọi endpoint này theo định kỳ (polling) hoặc dùng WebSocket để nhận real-time.
    
    Cấu trúc JSON trả về đầy đủ theo schema TSIIStatsResponse.
    """
    session = registry.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' không tồn tại.")
    stats = session.get_latest_stats()
    if not stats:
        return {"session_id": session_id, "message": "Chưa có dữ liệu. Đang khởi động..."}
    return JSONResponse(content=sanitize_json(stats))


@app.get("/sessions/{session_id}/heatmap", tags=["Data"])
def get_heatmap(session_id: str):
    """
    Trả về base64 PNG của bản đồ nhiệt quỹ đạo giáo viên hiện tại.
    """
    session = registry.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' không tồn tại.")
        
    try:
        from core.heatmap_generator import generate_heatmap_base64
    except ImportError:
        return {"error": "heatmap_generator module not found. Please ensure dependencies are installed."}
        
    teacher_history = session.tsii_engine.teacher_m_history
    b64_str = generate_heatmap_base64(
        teacher_history,
        student_positions=session.tsii_engine.last_students_m
    )
    
    return {"heatmap_base64": b64_str}


@app.get("/sessions/{session_id}/video_feed", tags=["Stream"])
def video_feed(session_id: str):
    """
    MJPEG video stream của phiên phân tích.
    Dùng thẻ HTML: <img src="http://HOST:8002/sessions/{session_id}/video_feed">
    
    Frame đã được vẽ Bounding Box YOLO, thông số TSII Live, và HUD overlay.
    """
    session = registry.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' không tồn tại.")
    return StreamingResponse(
        session.generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/sessions/{session_id}/ws")
async def websocket_stats(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint — đẩy dữ liệu TSII JSON xuống Frontend mỗi 0.5 giây.

    Cách kết nối từ Frontend (JavaScript):
        const ws = new WebSocket('ws://HOST:8002/sessions/{session_id}/ws');
        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            console.log(data.tsii_live, data.distance_m);
        };
    """
    session = registry.get_session(session_id)
    if not session:
        await websocket.close(code=1008)  # Policy Violation — session không tồn tại
        return

    await websocket.accept()
    try:
        while True:
            stats = session.get_latest_stats()
            if stats:
                await websocket.send_text(json.dumps(sanitize_json(stats), ensure_ascii=False))
            else:
                # Chưa có dữ liệu (đang khởi động camera)
                await websocket.send_text(json.dumps({
                    "session_id": session_id,
                    "message": "Đang khởi động camera..."
                }, ensure_ascii=False))
            await asyncio.sleep(0.5)  # Đẩy xuống mỗi 500ms
    except WebSocketDisconnect:
        pass  # Client ngắt kết nối — thoát vòng lặp bình thường
