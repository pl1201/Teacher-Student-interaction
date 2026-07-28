# -*- coding: utf-8 -*-
import os
import math
import threading
import cv2
from pathlib import Path
import numpy as np
from .homography import px_to_m_homo

# Try to import YOLO from ultralytics
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

_MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.Lock()

def load_yolo_model(model_path):
    """Load và cache mô hình YOLO để detect giáo viên và học sinh."""
    if not YOLO_AVAILABLE:
        print("  ⚠️  Thư viện 'ultralytics' không khả dụng.")
        return None
    if not Path(model_path).exists():
        print(f"  ⚠️  Không tìm thấy mô hình YOLO tại: {model_path}")
        return None
    cache_key = str(Path(model_path).resolve())
    with _MODEL_CACHE_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

    import torch
    model = YOLO(model_path)
    # Ép chạy CPU để tránh xung đột torchvision CUDA (NotImplementedError: torchvision::nms CUDA)
    device = "cpu"
    try:
        if torch.cuda.is_available():
            # Thử warmup nhanh để kiểm tra CUDA có thực sự hoạt động không
            import torchvision
            test_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
            test_scores = torch.tensor([1.0], device="cuda")
            torchvision.ops.nms(test_boxes, test_scores, 0.5)
            device = "cuda"
            print("  ✅ CUDA khả dụng, dùng GPU.")
    except Exception:
        device = "cpu"
        print("  ⚠️  CUDA không tương thích với torchvision. Fallback sang CPU.")
    model.to(device)
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[cache_key] = model
    return model

def compute_color_histogram(frame, box):
    """Tính toán color histogram tập trung vào vùng thân trên (áo) để loại bỏ nhiễu phông nền (tường, bảng)."""
    x1, y1, x2, y2 = map(int, box)
    # Clip to frame boundaries
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    
    w = x2 - x1
    h = y2 - y1
    if w <= 10 or h <= 10:
        return None
        
    # Cắt gọn lề xung quanh: lấy vùng từ 15% đến 65% chiều cao (thân trên/áo)
    # và thu hẹp 20% mỗi bên chiều rộng để bỏ hoàn toàn phông nền đằng sau
    crop_x1 = int(x1 + 0.20 * w)
    crop_x2 = int(x2 - 0.20 * w)
    crop_y1 = int(y1 + 0.15 * h)
    crop_y2 = int(y1 + 0.65 * h)
    
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        roi = frame[y1:y2, x1:x2]
    else:
        roi = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Tính toán 2D histogram cho kênh H và S
    hist = cv2.calcHist([hsv_roi], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist

def compare_histograms(hist1, hist2):
    """So sánh 2 histograms bằng Bhattacharyya distance. Trả về độ giống nhau (1 - distance)."""
    if hist1 is None or hist2 is None:
        return 0.0
    dist = cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA)
    return 1.0 - dist


# ==============================================================================
# DEEP RE-ID FEATURE EXTRACTOR (PyTorch Deep Learning Feature Vector)
# ==============================================================================
import torch
import torch.nn as nn

try:
    import torchvision.transforms as T
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False


class DeepReIDExtractor:
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if HAS_TORCHVISION:
            weights = MobileNet_V3_Small_Weights.DEFAULT
            model = mobilenet_v3_small(weights=weights)
            model.classifier = nn.Identity()  # Lấy feature vector 576 chiều
            model.to(self.device).eval()
            self.model = model
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize((128, 64)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.model = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @torch.no_grad()
    def extract(self, frame, box):
        if not HAS_TORCHVISION or self.model is None:
            return None
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 - x1 < 10 or y2 - y1 < 10:
            return None
        
        roi = frame[y1:y2, x1:x2]
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        tensor = self.transform(roi_rgb).unsqueeze(0).to(self.device)
        
        feat = self.model(tensor)
        feat = torch.nn.functional.normalize(feat, p=2, dim=1)
        return feat.cpu().numpy()[0]


def extract_person_feature(frame, box):
    """Trích xuất Deep Feature Vector (576D) từ MobileNetV3 cho Re-ID."""
    try:
        extractor = DeepReIDExtractor.get_instance()
        return extractor.extract(frame, box)
    except Exception as e:
        print(f"[DeepReID Extractor Error] {e}")
        return None


def compute_feature_similarity(feat1, feat2):
    """Tính độ tương đồng Cosine Similarity giữa 2 Deep Feature Vectors."""
    if feat1 is None or feat2 is None:
        return 0.0
    sim = float(np.dot(feat1, feat2))
    return max(0.0, sim)


def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def detect_teacher_with_lock(*args, **kwargs):
    """
    Cập nhật xác suất giáo viên từ YOLO + ByteTrack candidates.
    Áp dụng Teacher ID Lock: bảo vệ ID đã xác nhận trước nhận dạng nhầm.
    Hỗ trợ tương thích ngược cho cả signature cũ (8 tham số) và mới (7-8 tham số).
    
    Returns:
        (teacher_box, student_boxes, current_teacher_id, teacher_last_seen_sec)
    """
    # 0. Giải mã tham số linh hoạt (tương thích ngược)
    if len(args) >= 8 and isinstance(args[1], np.ndarray) and args[1].shape == (3, 3):
        # Signature cũ: (candidates, H, sec_idx, seats_m, teacher_probs, track_history, current_teacher_id, teacher_last_seen_sec)
        candidates = args[0]
        H = args[1]
        sec_idx = args[2]
        # seats_m = args[3]
        teacher_probs = args[4]
        track_history = args[5]
        current_teacher_id = args[6]
        teacher_last_seen_sec = args[7]
        
        def get_metric_coords_fn(c):
            cx = (c['x1'] + c['x2']) / 2.0
            cy = c['y2']
            return px_to_m_homo(cx, cy, H)
        frame_height = kwargs.get('frame_height', 720)
    else:
        # Signature mới: (candidates, sec_idx, teacher_probs, track_history, current_teacher_id, teacher_last_seen_sec, get_metric_coords_fn, frame_height=720)
        candidates = args[0] if len(args) > 0 else kwargs.get('candidates')
        sec_idx = args[1] if len(args) > 1 else kwargs.get('sec_idx')
        teacher_probs = args[2] if len(args) > 2 else kwargs.get('teacher_probs')
        track_history = args[3] if len(args) > 3 else kwargs.get('track_history')
        current_teacher_id = args[4] if len(args) > 4 else kwargs.get('current_teacher_id')
        teacher_last_seen_sec = args[5] if len(args) > 5 else kwargs.get('teacher_last_seen_sec')
        get_metric_coords_fn = args[6] if len(args) > 6 else kwargs.get('get_metric_coords_fn')
        frame_height = args[7] if len(args) > 7 else kwargs.get('frame_height', 720)

    prev_id = current_teacher_id
    prev_active = False

    def bbox_stats(c):
        w = max(float(c['x2'] - c['x1']), 1.0)
        h = max(float(c['y2'] - c['y1']), 1.0)
        return w, h, h / w

    def standing_likelihood(c):
        _, h, aspect = bbox_stats(c)
        score = 0.0
        if aspect >= 1.7:
            score += min(1.0, (aspect - 1.7) / 1.3)
        if frame_height:
            rel_h = h / max(float(frame_height), 1.0)
            if rel_h >= 0.16:
                score += min(1.0, (rel_h - 0.16) / 0.18)
        return min(1.0, score)

    def movement_likelihood(tid):
        hist = track_history.get(tid, [])
        if len(hist) < 4:
            return 0.0
        recent = hist[-10:]
        dist = 0.0
        for a, b in zip(recent, recent[1:]):
            dist += math.hypot(b[0] - a[0], b[1] - a[1])
        return min(1.0, dist / 1.5)

    def is_near_seat_pixel(c_target):
        cx_t = (c_target['x1'] + c_target['x2']) / 2.0
        cy_t = c_target['y2']
        for c in candidates:
            if c.get('cls') == 0 and c.get('track_id') != c_target.get('track_id'):
                cx = (c['x1'] + c['x2']) / 2.0
                cy = c['y2']
                if abs(cx_t - cx) < 80 and abs(cy_t - cy) < 60:
                    return True
        return False

    # 1. Kiểm tra giáo viên frame trước còn active không
    prev_candidate = None
    if prev_id is not None:
        for c in candidates:
            if c['track_id'] == prev_id:
                prev_candidate = c
                break

    if prev_candidate is not None:
        # Nếu ByteTrack vẫn giữ ID cũ, tiếp tục coi là teacher (không giải phóng khóa)
        prev_active = True
        teacher_last_seen_sec = sec_idx
    else:
        prev_active = False

    # 2. Decay xác suất (bỏ qua giáo viên đang active)
    for tid in list(teacher_probs.keys()):
        if prev_active and tid == prev_id:
            continue
        teacher_probs[tid] *= 0.95
        if teacher_probs[tid] < 0.01:
            del teacher_probs[tid]
            track_history.pop(tid, None)

    # 3. Cập nhật xác suất + lịch sử di chuyển cho các candidate hiện tại
    for c in candidates:
        tid = c['track_id']
        if tid is None:
            continue
        
        mx, my = get_metric_coords_fn(c)
        locked = (prev_id is not None and tid == prev_id)
        
        # Đơn giản hóa: Chỉ tin vào YOLO phân loại cls=1 hoặc ID đã khóa
        stand_score = standing_likelihood(c)

        if locked:
            p_yolo = c['conf']
        elif c['cls'] == 1:
            p_yolo = c['conf']
        elif stand_score >= 0.55:
            p_yolo = c['conf'] * 0.45
        else:
            p_yolo = 0.0
        
        teacher_probs[tid] = 0.25 * p_yolo + 0.75 * teacher_probs.get(tid, 0.0)
        
        if tid not in track_history:
            track_history[tid] = []
        track_history[tid].append((mx, my))
        if len(track_history[tid]) > 30:
            track_history[tid].pop(0)

    # 4. Xác định ID giáo viên cho frame này
    # 4. Xác định ID giáo viên cho frame này
    current_id = None

    # Kịch bản Unlock: Nếu ID đang lock bỗng dưng bị YOLO nhận là học sinh (cls=0)
    # VÀ có một ứng viên khác rõ ràng là giáo viên (cls=1, conf cao), ta sẽ unlock.
    if prev_active and prev_candidate is not None:
        if prev_candidate.get('cls', 0) == 0:
            strong_other_teacher = False
            for c in candidates:
                if c['track_id'] != prev_id and c.get('cls', 0) == 1 and c['conf'] > 0.40:
                    strong_other_teacher = True
                    break
            if strong_other_teacher:
                prev_active = False  # Bỏ lock, cho phép tìm lại

    if prev_active and prev_candidate is not None:
        prev_stand_score = standing_likelihood(prev_candidate)
        prev_move_score = movement_likelihood(prev_id)
        prev_seat_like = is_near_seat_pixel(prev_candidate)

        strong_other_candidate = False
        for c in candidates:
            if c['track_id'] == prev_id:
                continue
            c_stand_score = standing_likelihood(c)
            c_seat_like = is_near_seat_pixel(c)
            if c.get('cls', 0) == 1 and c['conf'] > 0.40:
                strong_other_candidate = True
                break
            if c_stand_score >= 0.55 and not c_seat_like:
                strong_other_candidate = True
                break

        locked_like_student = (
            prev_candidate.get('cls', 0) == 0
            or (prev_seat_like and prev_move_score < 0.15 and prev_stand_score < 0.95)
        )
        if locked_like_student and strong_other_candidate:
            prev_active = False

    if prev_active:
        current_id = prev_id
    else:
        # Tìm candidate có cls=1 với confidence cao nhất
        best_tid = None
        best_score = -9999.0
        best_stand_score = 0.0

        for c in candidates:
            tid = c['track_id']
            if tid is None:
                continue

            prob = teacher_probs.get(tid, 0.0)
            stand_score = standing_likelihood(c)
            move_score = movement_likelihood(tid)
            seat_like = is_near_seat_pixel(c)
            if seat_like and move_score < 0.15:
                seat_penalty = 5.0 if c.get('cls', 0) == 1 else 2.0
            else:
                seat_penalty = 0.8 if (c.get('cls', 0) == 0 and seat_like and stand_score < 0.75) else 0.0
            cls_bonus = 10.0 * c['conf'] if c.get('cls', 0) == 1 else 0.0

            # Tính điểm thuần túy dựa trên YOLO và Tracker
            score = prob * 15.0 + cls_bonus + stand_score * 4.0 + move_score * 2.0 - seat_penalty

            if score > best_score:
                best_score = score
                best_tid = tid
                best_stand_score = stand_score

        # Khóa nếu tìm được ứng viên đủ mạnh
        if best_tid is not None:
            bp = teacher_probs.get(best_tid, 0.0)
            is_yolo_teacher = False
            for c in candidates:
                if c['track_id'] == best_tid and c.get('cls', 0) == 1 and c['conf'] > 0.40:
                    is_yolo_teacher = True
                    break

            if is_yolo_teacher or bp >= 0.15 or best_stand_score >= 0.65:
                current_id = best_tid
                teacher_last_seen_sec = sec_idx
            else:
                current_id = None
        else:
            current_id = None

        # Nếu không tìm thấy giáo viên trong frame này, kiểm tra xem có đang trong Grace Period 15s không
        if current_id is None:
            diff = sec_idx - teacher_last_seen_sec
            if prev_id is not None and diff <= 15:
                # Đang trong 15s grace -> giữ nguyên ID cũ (nhưng trả về None ở frame này để chờ nội suy)
                pass
            else:
                # Quá 15s -> Giải phóng ID cũ hoàn toàn
                prev_id = None

    # 5. Phân tách teacher / student boxes
    teacher_box = None
    student_boxes = []
    for c in candidates:
        bd = {'x1': c['x1'], 'y1': c['y1'], 'x2': c['x2'], 'y2': c['y2'],
              'conf': c['conf'], 'track_id': c['track_id'], 'cls': c.get('cls', 0)}
        if current_id is not None and c['track_id'] == current_id:
            teacher_box = bd
        else:
            student_boxes.append(bd)

    student_boxes.sort(key=lambda b: b['x1'])
    return teacher_box, student_boxes, current_id, teacher_last_seen_sec
