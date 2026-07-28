# -*- coding: utf-8 -*-
"""
visualizer.py
-------------
Tiện ích dùng chung để vẽ Bounding Box và giao diện (HUD) cho ứng dụng.
Được sử dụng bởi cả Streamlit (`app.py`), Script test (`live_camera.py`) và Backend (`video_service.py`).
"""

import cv2
from datetime import datetime

# Color HUD constants
COLOR_TEACHER = (0, 200, 255)     # Vàng-cam (BGR)
COLOR_STUDENT = (0, 255, 100)     # Xanh lá (BGR)
COLOR_INTERACT = (50, 100, 255)   # Đỏ-cam (học sinh đang được tiếp cận)
COLOR_HUD = (220, 220, 220)

def draw_overlay(frame, teacher_box, student_boxes, tsii_live, sec_idx, d_nearest):
    """
    Vẽ lớp overlay bao gồm bounding box của giáo viên, học sinh và bảng thông số HUD.
    """
    h, w = frame.shape[:2]

    # --- Teacher bounding box ---
    if teacher_box:
        x1, y1, x2, y2 = (int(teacher_box['x1']), int(teacher_box['y1']),
                          int(teacher_box['x2']), int(teacher_box['y2']))
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_TEACHER, 2)
        cv2.putText(frame, "TEACHER", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEACHER, 2)

    # --- Student bounding boxes ---
    for i, sb in enumerate(student_boxes):
        x1, y1, x2, y2 = int(sb['x1']), int(sb['y1']), int(sb['x2']), int(sb['y2'])
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_STUDENT, 1)
        cv2.putText(frame, f"S{i+1}", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_STUDENT, 1)

    # --- HUD panel ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (420, 115), (15, 15, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    tsii_color = (0, 220, 100) if tsii_live > 0.3 else ((0, 200, 255) if tsii_live >= -0.3 else (50, 50, 255))

    cv2.putText(frame, f"TSII Live: {tsii_live:+.3f}",
                (10, 28), cv2.FONT_HERSHEY_DUPLEX, 0.75, tsii_color, 2)
    cv2.putText(frame, f"Nearest: {d_nearest:.2f}m",
                (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 200, 50), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Sec: {sec_idx}s",
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 180), 1)
    cv2.putText(frame, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                (10, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 120), 1)

    return frame
