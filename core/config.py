# -*- coding: utf-8 -*-
import os
import json
import numpy as np
from pathlib import Path


def _env_float(name: str, fallback: float) -> float:
    try:
        return float(os.environ.get(name, ""))
    except (TypeError, ValueError):
        return fallback


def _env_int(name: str, fallback: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except (TypeError, ValueError):
        return fallback
    return value if value > 0 else fallback


def _env_bool(name: str, fallback: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return fallback
    return value.strip().lower() in {"1", "true", "yes", "on"}

# --- PROJECT ROOT ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- YOLO & VIDEO DEFAULT PATHS ---
# Sử dụng biến môi trường nếu có, nếu không fallback về cấu trúc thư mục tương đối
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", str(PROJECT_ROOT / "models" / "best.pt"))
DEFAULT_MODEL_PATH = YOLO_MODEL_PATH
CONF_THRESHOLD = _env_float("AI_CONFIDENCE", 0.5)
VIDEO_SAMPLE_PATH = os.environ.get("VIDEO_SAMPLE_PATH", str(PROJECT_ROOT.parent / "Video" / "P.12A01.02_Taang 12A_2_3.mp4"))
DEFAULT_RTSP = os.environ.get("DEFAULT_RTSP", "D:\\CMC-DATN-AI\\p1202_kichban3.mp4")

# --- AI service runtime controls ---
AI_DETECT_FPS = _env_float("AI_DETECT_FPS", 1.0)
AI_STREAM_TARGET_FPS = _env_float("AI_STREAM_TARGET_FPS", 5.0)
AI_ENABLE_VIDEO_PACING = _env_bool("AI_ENABLE_VIDEO_PACING", True)
AI_MAX_CONCURRENT_SESSIONS = _env_int("AI_MAX_CONCURRENT_SESSIONS", 2)
AI_MAX_CONCURRENT_INFERENCE = _env_int("AI_MAX_CONCURRENT_INFERENCE", 1)
AI_MAX_RECONNECT_ATTEMPTS = _env_int("AI_MAX_RECONNECT_ATTEMPTS", 10)

SESSION_LOGS_DIR = PROJECT_ROOT / "session_logs"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

# --- HOMOGRAPHY CALIBRATION POINTS ---
# Path to local calibration config file
CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
HOMOGRAPHY_CONFIG_PATH = os.path.join(os.path.dirname(CONFIG_DIR), "config", "homography_config.json")

# Fallback default values
DEFAULT_PTS_PIXEL = np.array([
    [300.0, 350.0],   # Top-left of student seats area (Hàng đầu)
    [1600.0, 350.0],  # Top-right (Hàng đầu)
    [1800.0, 1000.0], # Bottom-right (Hàng cuối)
    [100.0, 1000.0]   # Bottom-left (Hàng cuối)
], dtype=np.float32)

DEFAULT_PTS_METER = np.array([
    [1.0, 3.5],   # [X, Y] Bàn đầu góc trái (Dịch Y thêm 1.5m để gốc tọa độ 0.0 nằm sát đỉnh camera)
    [6.2, 3.5],   # [X, Y] Bàn đầu góc phải 
    [6.2, 10.0],  # [X, Y] Bàn cuối góc phải 
    [1.0, 10.0]   # [X, Y] Bàn cuối góc trái 
], dtype=np.float32)

PTS_PIXEL = DEFAULT_PTS_PIXEL
PTS_METER = DEFAULT_PTS_METER

if os.path.exists(HOMOGRAPHY_CONFIG_PATH):
    try:
        with open(HOMOGRAPHY_CONFIG_PATH, "r", encoding="utf-8") as f:
            _config = json.load(f)
        PTS_PIXEL = np.array(_config["pts_pixel"], dtype=np.float32)
        PTS_METER = np.array(_config["pts_meter"], dtype=np.float32)
    except Exception as e:
        print(f"[WARN] Error loading homography_config.json: {e}. Fallback to defaults.")

# --- STUDENT SEATS (PHYSICAL WORLD IN METERS) ---
# Default seat positions on floor plane (meters)
# DEPRECATED: Vị trí ghế ngồi sẽ được xây dựng động, không dùng hard-code nữa.
SEATS_M = np.array([], dtype=np.float32)

# --- PERSON SCALE HEIGHTS (VIETNAM AVERAGE) ---
# Nguồn: Viện Dinh dưỡng Quốc gia, Tổng điều tra 2019-2020
TEACHER_HEIGHT_M = 1.62
STUDENT_SEATED_M = 1.00
STUDENT_STANDING_M = 1.62

# Chế độ chuyển đổi không gian:
# True = Dùng Implicit Scale (Tự suy ra mét từ chiều cao bbox người, không cần calibration)
# False = Dùng Homography H cứng (Cần click PTS_PIXEL và đo PTS_METER)
USE_IMPLICIT_SCALE = False

# Sơ đồ chỗ ngồi giả lập Demo 10s trong hệ mét (floor plan meters)
STUDENT_SEATS_DEMO_M = np.array([
    [-0.311375, 2.173077],
    [0.101064, 2.173077],
    [0.513502, 2.173077],
    [0.353634, 3.850269],
    [0.692799, 3.850269],
    [1.031965, 3.850269]
], dtype=np.float32)

# Quỹ đạo giáo viên di chuyển giả lập Demo 10s trong hệ mét
TEACHER_TRAJECTORY_DEMO_M = np.array([
    [6.147155, -1.008206],
    [6.083333, -0.711538],
    [6.022443, -0.428497],
    [4.783945, 1.029817],
    [3.538052, 2.173077],
    [0.130779, 2.257299],
    [0.109456, 2.273964],
    [0.158029, 2.257299],
    [1.222519, 2.807252],
    [2.322961, 3.361588]
], dtype=np.float32)


# --- TSII ALGORITHM CONSTANTS ---
DEFAULT_D_THRESHOLD = 3.5      # Ngưỡng khoảng cách tương tác gần (mét)
DEFAULT_BETA = 0.15          # Hệ số suy giảm cự ly
DEFAULT_ALPHA = 2.0            # Hệ số phạt khoảng trống \alpha
DEFAULT_LAMBDA = 0.3           # Hệ số lambda trong A_hoạt động (LaTeX)
DEFAULT_GAMMA = 0.15           # Hệ số gamma phạt thiếu hoạt động (LaTeX)
DEFAULT_W = 10.0               # Cửa sổ đứng yên liên tục W = 10s (LaTeX)

# Idle Penalty C(tau) parameters (kept for backward compatibility)
DEFAULT_K_TAU = 0.10           # Tốc độ tăng phạt đứng yên (k_tau)
DEFAULT_GAMMA_DECAY = 0.92     # Hệ số tha thứ khi di chuyển (\gamma)
DEFAULT_EPSILON_PX = 15.0      # Ngưỡng tốc độ pixel xem là "đứng yên" (\epsilon)

K_TAU = DEFAULT_K_TAU
GAMMA_DECAY = DEFAULT_GAMMA_DECAY
EPSILON_PX = DEFAULT_EPSILON_PX

# Gap Detection parameters
TAU_SIGMA = 0.05               # Ngưỡng phương sai phát hiện khoảng trống
TAU_MU = 0.15                  # Ngưỡng trung bình phát hiện khoảng trống
DELTA_T = 60                   # Khoảng cách kiểm tra gap (giây)

# EMA Smooth parameters
EMA_ALPHA = 0.3                # Hệ số EMA làm mượt tọa độ giáo viên
DIRECTION_WINDOW = 3           # Cửa sổ thời gian K tính hướng di chuyển

# Pseudo-foot Inference cho sinh viên ngồi (bị che khuất bởi bàn)
# y_foot = y_bottom + K * box_height
# K = 0.5: phần chân bị che dài bằng 50% phần thân trên nhìn thấy
# Tiếnh chỉnh bằng cách thay đổi giá trị, quan sát bản đồ 2D đến khi toạ độ khớp thực tế
STUDENT_FOOT_K = 0.3          # Hệ số Pseudo-foot (nên tuỳ chỉnh từ 0.3 - 0.7 tùy camera)


