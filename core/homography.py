# -*- coding: utf-8 -*-
import cv2
import numpy as np
from .config import PTS_PIXEL, PTS_METER, SEATS_M, STUDENT_SEATS_DEMO_M

# Initialize Homography Matrix
H, _ = cv2.findHomography(PTS_PIXEL, PTS_METER)
H_inv = np.linalg.inv(H)


def px_to_m_homo(px_x, px_y, H_mat=H):
    """
    Quy đổi tọa độ pixel trên ảnh sang tọa độ mét thực tế trên sàn lớp học
    bằng ma trận Homography.
    """
    w = H_mat[2, 0] * px_x + H_mat[2, 1] * px_y + H_mat[2, 2]
    if abs(w) < 1e-6:
        return 0.0, 0.0
    x_m = (H_mat[0, 0] * px_x + H_mat[0, 1] * px_y + H_mat[0, 2]) / w
    y_m = (H_mat[1, 0] * px_x + H_mat[1, 1] * px_y + H_mat[1, 2]) / w
    return float(x_m), float(y_m)

def m_to_px_homo(x_m, y_m, H_inv_mat=H_inv):
    """
    Chiếu ngược từ mét sàn lớp học sang pixel ảnh camera để vẽ lên frame.
    """
    pts_homo = np.array([x_m, y_m, 1.0])
    projected = H_inv_mat @ pts_homo
    if abs(projected[2]) < 1e-6:
        return 0.0, 0.0
    px_x = projected[0] / projected[2]
    px_y = projected[1] / projected[2]
    return float(px_x), float(px_y)

def px_to_m_linear(px_x, px_y, width_px=1280, height_px=720, room_w=10.0, room_h=7.0):
    """
    Quy đổi tuyến tính từ pixel sang mét (tỷ lệ trực tiếp).
    """
    return px_x / (width_px / room_w), px_y / (height_px / room_h)

def m_to_px_linear(x_m, y_m, width_px=1280, height_px=720, room_w=10.0, room_h=7.0):
    """
    Quy đổi tuyến tính từ mét sang pixel (tỷ lệ trực tiếp).
    """
    return x_m * (width_px / room_w), y_m * (height_px / room_h)

# Dynamic projection from physical world coordinates to pixel coordinates on the camera screen
SEATS_PX = np.array([m_to_px_homo(s[0], s[1], H_inv) for s in SEATS_M], dtype=np.float32)
STUDENT_SEATS_DEMO_PX = np.array([m_to_px_homo(s[0], s[1], H_inv) for s in STUDENT_SEATS_DEMO_M], dtype=np.float32)


def reload_homography(pts_pixel=None, pts_meter=None):
    """
    Cập nhật động ma trận H, H_inv và chiếu lại các tọa độ ghế ngồi học sinh.
    """
    import os
    import json
    global H, H_inv
    
    if pts_pixel is None or pts_meter is None:
        # Tải lại từ file JSON cấu hình nếu có, hoặc dùng mặc định
        from .config import HOMOGRAPHY_CONFIG_PATH, DEFAULT_PTS_PIXEL, DEFAULT_PTS_METER
        p_px = DEFAULT_PTS_PIXEL
        p_m = DEFAULT_PTS_METER
        if os.path.exists(HOMOGRAPHY_CONFIG_PATH):
            try:
                with open(HOMOGRAPHY_CONFIG_PATH, "r", encoding="utf-8") as f:
                    _config = json.load(f)
                p_px = np.array(_config["pts_pixel"], dtype=np.float32)
                p_m = np.array(_config["pts_meter"], dtype=np.float32)
            except Exception:
                pass
    else:
        p_px = np.array(pts_pixel, dtype=np.float32)
        p_m = np.array(pts_meter, dtype=np.float32)
        
    # Tính toán lại H và H_inv
    H_new, _ = cv2.findHomography(p_px, p_m)
    H_inv_new = np.linalg.inv(H_new)
    
    # Cập nhật các biến toàn cục
    H[:] = H_new
    H_inv[:] = H_inv_new
    
    # Cập nhật in-place các mảng tọa độ ghế ngồi pixel
    new_seats = np.array([m_to_px_homo(s[0], s[1], H_inv_new) for s in SEATS_M], dtype=np.float32)
    SEATS_PX[:] = new_seats
    
    new_demo_seats = np.array([m_to_px_homo(s[0], s[1], H_inv_new) for s in STUDENT_SEATS_DEMO_M], dtype=np.float32)
    STUDENT_SEATS_DEMO_PX[:] = new_demo_seats
    
    print("[INFO] Đã cập nhật động ma trận Homography và tọa độ ghế ngồi!")


