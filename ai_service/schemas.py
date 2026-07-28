# -*- coding: utf-8 -*-
"""
schemas.py
----------
Các Pydantic Schema dùng để định nghĩa Request / Response cho AI Service API.
Đây là "hợp đồng" dữ liệu giữa AI Service và bất kỳ client nào gọi vào
(có thể là API Gateway, Streamlit, hay Frontend Web trực tiếp).
"""
from pydantic import BaseModel, Field
from typing import List, Optional


# ---------------------------------------------------------------------------
# REQUEST SCHEMAS
# ---------------------------------------------------------------------------

class PreviewRequest(BaseModel):
    """Yêu cầu lấy frame đầu tiên và bounding box để chọn giáo viên."""
    rtsp_url: str = Field(description="URL của video cần preview")

class PreviewResponse(BaseModel):
    """Kết quả trả về cho preview."""
    frame_base64: str = Field(description="Frame đầu tiên dạng base64")
    boxes: List[dict] = Field(description="Danh sách bounding box [{x1, y1, x2, y2, cls}]")


class StreamStartRequest(BaseModel):
    """Yêu cầu bắt đầu phiên phân tích từ nguồn camera hoặc video."""
    rtsp_url: Optional[str] = Field(
        default=None,
        description="RTSP URL của camera IP. Nếu None sẽ dùng DEFAULT_RTSP trong config."
    )
    session_id: Optional[str] = Field(
        default=None,
        description="ID phiên phân tích. Nếu None hệ thống tự sinh."
    )
    d_threshold: float = Field(
        default=3.5, ge=0.5, le=10.0,
        description="Ngưỡng khoảng cách (mét) xác định 'tiếp cận gần'."
    )
    beta: float = Field(
        default=0.7, ge=0.1, le=3.0,
        description="Hệ số suy giảm theo cự ly (beta)."
    )
    alpha: float = Field(
        default=2.0, ge=0.0, le=10.0,
        description="Hệ số phạt khoảng trống (alpha)."
    )
    lambda_val: float = Field(default=0.3)
    gamma_val: float = Field(default=0.15)
    w_val: float = Field(default=5.0)
    epsilon_px: float = Field(default=50.0)
    k_tau: float = Field(default=1.0)
    gamma_decay: float = Field(default=0.9)
    teacher_init_box: Optional[List[float]] = Field(
        default=None,
        description="Tọa độ bounding box giáo viên chọn ban đầu [x1, y1, x2, y2]"
    )


# ---------------------------------------------------------------------------
# RESPONSE SCHEMAS
# ---------------------------------------------------------------------------

class BoundingBox(BaseModel):
    """Tọa độ Bounding Box của một đối tượng được phát hiện."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = Field(description="Độ tin cậy nhận dạng [0..1].")
    track_id: Optional[int] = Field(default=None, description="Track ID từ ByteTrack.")
    cls: int = Field(description="Class ID: 0=học sinh, 1=giáo viên.")


class StudentStats(BaseModel):
    """Số liệu tương tác của một học sinh tại giây hiện tại."""
    index: int = Field(description="Chỉ số học sinh (0-indexed).")
    phi: float = Field(description="Điểm tương tác phi_i tại giây hiện tại.")
    distance_m: float = Field(description="Khoảng cách tới giáo viên (mét).")
    angle_deg: float = Field(description="Góc nhìn từ giáo viên tới học sinh (độ).")
    is_in_attention: bool = Field(description="Học sinh có nằm trong vùng chú ý không.")


class TSIIStatsResponse(BaseModel):
    """
    Kết quả phân tích đầy đủ tại một giây của phiên học.
    Đây là payload JSON chính mà Frontend nhận được từ /stats endpoint.
    """
    session_id: str
    sec_idx: int = Field(description="Giây hiện tại của phiên phân tích.")

    # --- Chỉ số tổng quan ---
    tsii_live: float = Field(
        description="Chỉ số TSII Live (Moving Average 30s). Thang [-1, 1]."
    )
    tsii_cumulative: float = Field(
        description="Chỉ số TSII tích lũy từ đầu phiên."
    )
    DIVI_live: float = Field(
        description="Độ lệch chuẩn TSII (Đa dạng tương tác)."
    )
    C_tau: float = Field(
        description="Hình phạt đứng yên C(tau). Thang [0, 1]."
    )

    # --- Vị trí giáo viên ---
    teacher_detected: bool
    teacher_x_m: Optional[float] = Field(default=None, description="Tọa độ X mét của giáo viên.")
    teacher_y_m: Optional[float] = Field(default=None, description="Tọa độ Y mét của giáo viên.")
    d_nearest: float = Field(description="Khoảng cách tới học sinh gần nhất (mét).")

    # --- Số liệu trung bình 30s ---
    avg_A_30s: float = Field(description="I_chú_ý trung bình 30s (Attention Index).")
    avg_B_30s: float = Field(description="I_khoảng_cách trung bình 30s (Distance Index).")

    # --- Dữ liệu từng học sinh ---
    students: List[StudentStats] = Field(
        description="Số liệu tương tác chi tiết của từng học sinh."
    )

    # --- Ghi chú sự kiện ---
    latest_events: List[str] = Field(
        default=[],
        description="Các sự kiện mới nhất (SPE, Gap, Over-dwell) dưới dạng text thuần."
    )


class StreamStatusResponse(BaseModel):
    """Trạng thái của camera stream."""
    session_id: str
    is_running: bool
    rtsp_url: str
    total_seconds_processed: int
    ended_naturally: bool = Field(
        default=False,
        description="True nếu video MP4 đã kết thúc tự nhiên (cần FE gọi finalize)."
    )


class SessionSummaryResponse(BaseModel):
    """Kết quả tổng kết khi phiên phân tích kết thúc."""
    session_id: str
    total_seconds: int
    tsii_final: float
    spe_events: list
