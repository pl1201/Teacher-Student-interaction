# -*- coding: utf-8 -*-
import math
import numpy as np

# Nguồn: Viện Dinh dưỡng Quốc gia VN (Tổng điều tra 2019-2020)
TEACHER_HEIGHT_M = 1.62
STUDENT_SEATED_M = 1.00
STUDENT_STANDING_M = 1.62

class PersonScaleEstimator:
    """
    Ước lượng tỷ lệ scale (mét/pixel) ngầm định từ chiều cao bounding box của người.
    Giúp tính khoảng cách vật lý mà không cần ma trận Homography hay đo đạc phòng học.
    """
    def __init__(self, alpha=0.3):
        self.current_scale = None
        self.alpha = alpha  # Hệ số Exponential Moving Average để làm mượt scale
        
        # Fallback scale ban đầu (giả sử 1 px = 1 cm cho màn hình HD thông thường)
        self.fallback_scale = 0.01 

    def update(self, teacher_box=None, student_boxes=None):
        """
        Cập nhật scale từ frame hiện tại dựa trên chiều cao bbox của giáo viên và học sinh.
        """
        scales = []
        
        # 1. Tính scale từ giáo viên (ưu tiên vì đứng thẳng)
        if teacher_box is not None:
            h_px = teacher_box['y2'] - teacher_box['y1']
            if h_px > 10:  # Tránh lỗi chia 0 hoặc bbox nhiễu
                s_t = TEACHER_HEIGHT_M / h_px
                scales.append(s_t)
                
        # 2. Tính scale từ học sinh (ngồi)
        if student_boxes is not None:
            for sb in student_boxes:
                h_px = sb['y2'] - sb['y1']
                if h_px > 10:
                    s_s = STUDENT_SEATED_M / h_px
                    scales.append(s_s)
                    
        # 3. Tính scale trung bình của frame này
        if len(scales) > 0:
            # Loại bỏ các scale nhiễu (quá lớn hoặc quá nhỏ do YOLO lỗi)
            median_scale = float(np.median(scales))
            
            # Cập nhật EMA
            if self.current_scale is None:
                self.current_scale = median_scale
            else:
                self.current_scale = self.alpha * median_scale + (1 - self.alpha) * self.current_scale

    def scale(self):
        """Trả về scale hiện tại (m/px)."""
        return self.current_scale if self.current_scale is not None else self.fallback_scale

    def foot_position_m(self, box):
        """
        Chuyển đổi tâm chân của bbox sang tọa độ Descartes (Oxy) tính bằng mét.
        Gốc (0,0) là góc trên bên trái màn hình. Trục X hướng phải, Trục Y hướng xuống.
        """
        if box is None:
            return (0.0, 0.0)
            
        cx_px = (box['x1'] + box['x2']) / 2.0
        cy_px = box['y2']
        
        s = self.scale()
        return (cx_px * s, cy_px * s)

    def foot_distance_m(self, box_a, box_b):
        """
        Tính khoảng cách thực tế (mét) giữa 2 người, sử dụng scale kết hợp.
        """
        if box_a is None or box_b is None:
            return 999.0
            
        cx_a = (box_a['x1'] + box_a['x2']) / 2.0
        cy_a = box_a['y2']
        
        cx_b = (box_b['x1'] + box_b['x2']) / 2.0
        cy_b = box_b['y2']
        
        # Euclidean distance trên pixel space
        d_px = math.sqrt((cx_a - cx_b)**2 + (cy_a - cy_b)**2)
        
        # Nhân với scale hiện tại để ra mét
        return d_px * self.scale()
