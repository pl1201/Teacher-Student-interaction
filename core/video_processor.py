# -*- coding: utf-8 -*-
import os
import gc
import cv2
import math
import json
import torch
import tempfile
import numpy as np
import pandas as pd
import torch.nn.functional as F
from pathlib import Path

from .config import (
    YOLO_MODEL_PATH, PTS_PIXEL, PTS_METER,
    DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA, DEFAULT_LAMBDA,
    DEFAULT_GAMMA, DEFAULT_W, DEFAULT_K_TAU, DEFAULT_GAMMA_DECAY, DEFAULT_EPSILON_PX,
    TAU_SIGMA, TAU_MU, DELTA_T, EMA_ALPHA, DIRECTION_WINDOW, STUDENT_FOOT_K, USE_IMPLICIT_SCALE
)

# --- Resolve ByteTrack YAML path ---
# Ưu tiên dùng file custom trong core/, fallback về ultralytics built-in
_CUSTOM_BYTETRACK = Path(__file__).resolve().parent / "bytetrack_custom.yaml"
try:
    import ultralytics as _ult
    _BUILTIN_BYTETRACK = Path(_ult.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
except Exception:
    _BUILTIN_BYTETRACK = None

if _CUSTOM_BYTETRACK.exists():
    BYTETRACK_YAML = str(_CUSTOM_BYTETRACK)
elif _BUILTIN_BYTETRACK and _BUILTIN_BYTETRACK.exists():
    BYTETRACK_YAML = str(_BUILTIN_BYTETRACK)
else:
    BYTETRACK_YAML = "bytetrack.yaml"  # fallback cuối cùng

# Số giây gap tối đa được phép nội suy (nếu gap dài hơn → để None)
MAX_INTERP_GAP = 5
from .scale_estimator import PersonScaleEstimator
from .homography import px_to_m_homo, H, SEATS_PX

from .tracker import load_yolo_model, detect_teacher_with_lock
from .tsii_engine import TSIIEngine

# Try to import STGTracker if available
STG_TRACKER_AVAILABLE = False
try:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from object_tracking.stg_tracker.stg_tracker import STGTracker
    STG_TRACKER_AVAILABLE = True
except ImportError:
    pass




def interpolate_teacher_bboxes(raw_detections, num_seconds, MAX_INTERP_GAP=5):
    t = 0
    while t < num_seconds:
        if raw_detections[t].get('teacher') is not None:
            t += 1
            continue

        k = t - 1
        while k >= 0 and raw_detections[k].get('teacher') is None:
            k -= 1

        k_double = t + 1
        while k_double < num_seconds and raw_detections[k_double].get('teacher') is None:
            k_double += 1

        gap_len = k_double - k - 1

        if k >= 0 and k_double < num_seconds and gap_len <= MAX_INTERP_GAP:
            box_k = raw_detections[k]['teacher']
            box_k2 = raw_detections[k_double]['teacher']
            
            for k_prime in range(k + 1, k_double):
                alpha_interp = (k_prime - k) / (k_double - k)
                interp_box = {
                    'x1': box_k['x1'] + alpha_interp * (box_k2['x1'] - box_k['x1']),
                    'y1': box_k['y1'] + alpha_interp * (box_k2['y1'] - box_k['y1']),
                    'x2': box_k['x2'] + alpha_interp * (box_k2['x2'] - box_k['x2']),
                    'y2': box_k['y2'] + alpha_interp * (box_k2['y2'] - box_k['y2']),
                    'conf': box_k.get('conf', 1.0) + alpha_interp * (box_k2.get('conf', 1.0) - box_k.get('conf', 1.0)),
                    'cls': box_k.get('cls', 0),
                    'track_id': box_k.get('track_id')
                }
                raw_detections[k_prime]['teacher'] = interp_box
                raw_detections[k_prime]['teacher_interpolated'] = True
            t = k_double + 1
        elif k >= 0 and gap_len > MAX_INTERP_GAP:
            t = k_double
        elif k < 0 and k_double < num_seconds:
            box_k2 = raw_detections[k_double]['teacher']
            for i in range(k_double):
                raw_detections[i]['teacher'] = dict(box_k2)
                raw_detections[i]['teacher_interpolated'] = True
            t = k_double + 1
        else:
            t += 1

def process_video(
    video_path,
    yolo_model,
    conf_threshold=0.5,
    d_threshold=DEFAULT_D_THRESHOLD,
    beta=DEFAULT_BETA,
    alpha=DEFAULT_ALPHA,
    k_tau=DEFAULT_K_TAU,
    gamma_decay=DEFAULT_GAMMA_DECAY,
    epsilon_px=DEFAULT_EPSILON_PX,
    progress_callback=None,
    frame_render_callback=None,
    app_mode="📊 Báo cáo Đánh giá TSII V3",
    accumulate_points=False,
    lambda_val=DEFAULT_LAMBDA,
    gamma_val=DEFAULT_GAMMA,
    W=DEFAULT_W
):
    """
    Hợp nhất quy trình xử lý video:
    Đọc frame -> Chạy YOLO + ByteTrack/STGTracker -> Lock ID GV -> Nội suy quỹ đạo -> Dự đoán STGT -> Tính toán TSII Engine -> Trả về kết quả.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Failed to open video: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(round(fps)))  # 1 frame mỗi giây
    expected_seconds = max(1, total_frames // frame_interval)

    # Thư mục tạm để lưu frames
    temp_dir = tempfile.mkdtemp(prefix='tsii_frames_')
    frame_paths = []

    # Khởi tạo STGTracker nếu khả dụng
    tracker = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if STG_TRACKER_AVAILABLE:
        try:
            tracker = STGTracker(device=device)
            weights_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                'object_tracking', 'object_tracking', 'stg_tracker', 'stg_encoder_weights.pt'
            )
            # Fallback path if nested differently
            if not os.path.exists(weights_path):
                weights_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                    'object_tracking', 'stg_tracker', 'stg_encoder_weights.pt'
                )
            tracker.load_pretrained_weights(weights_path)
        except Exception as e:
            print(f"  ⚠️  STGTracker init failed: {e}. Fallback to YOLO tracking.")
            tracker = None

    # Khởi tạo các trạng thái di chuyển/tracking giáo viên
    teacher_probs = {}
    track_history = {}
    current_teacher_id = None
    teacher_last_seen_sec = -999.0

    raw_detections = []
    teacher_positions_px = []
    accumulated_points_list = []
    
    scale_est = PersonScaleEstimator()
    student_track_slots = {}
    MAX_STUDENTS = 60

    frame_idx = 0
    sec_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # Lưu frame ra đĩa để tiết kiệm RAM
            frame_path = os.path.join(temp_dir, f"{sec_idx:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)

            try:
                if tracker is not None:
                    results = yolo_model(frame, conf=conf_threshold, verbose=False)
                else:
                    results = yolo_model.track(frame, persist=True, conf=conf_threshold, tracker=BYTETRACK_YAML, verbose=False)
            except Exception:
                try:
                    if tracker is not None:
                        results = yolo_model(frame, conf=conf_threshold, verbose=False, device="cpu")
                    else:
                        results = yolo_model.track(frame, persist=True, conf=conf_threshold, tracker=BYTETRACK_YAML, verbose=False, device="cpu")
                except Exception:
                    results = yolo_model(frame, conf=conf_threshold, verbose=False)
            
            r = results[0]
            candidates = []

            if r.boxes is not None:
                if tracker is not None:
                    # Sử dụng STGTracker
                    detections = []
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf_val = float(box.conf[0])
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        w = x2 - x1
                        h = y2 - y1
                        detections.append(([x1, y1, w, h], conf_val, cls_id))
                    
                    tracked_objects = tracker.update(detections, frame)
                    for t in tracked_objects:
                        tx1, ty1, tx2, ty2 = t.bbox
                        candidates.append({
                            'x1': float(tx1), 'y1': float(ty1), 'x2': float(tx2), 'y2': float(ty2),
                            'conf': float(t.confidence), 'track_id': t.track_id, 'cls': t.class_id
                        })
                else:
                    # Sử dụng YOLO + Bytetrack mặc định
                    # Nếu chạy video offline/online, yolo_model.track được gọi hoặc model.track ở trên
                    # Ở đây chúng ta chuẩn hóa các boxes từ YOLO
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf_val = float(box.conf[0])
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        track_id = None
                        if hasattr(box, 'id') and box.id is not None:
                            track_id = int(box.id[0].item())
                        
                        candidates.append({
                            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                            'conf': conf_val, 'cls': cls_id, 'track_id': track_id
                        })

            # Lựa chọn hàm quy đổi sang mét tùy theo cấu hình
            if USE_IMPLICIT_SCALE:
                get_metric_coords_fn = lambda c: scale_est.foot_position_m(c)
            else:
                get_metric_coords_fn = lambda c: px_to_m_homo((c['x1']+c['x2'])/2.0, c['y2'], H)

            # Lock ID giáo viên (có Teacher Zone Filter dựa vào frame_height)
            _frame_h = frame.shape[0]  # Chiều cao frame thực tế từ video
            teacher_box, student_boxes, current_teacher_id, teacher_last_seen_sec = detect_teacher_with_lock(
                candidates, sec_idx, teacher_probs, track_history, current_teacher_id, teacher_last_seen_sec,
                get_metric_coords_fn, frame_height=_frame_h
            )

            # Cập nhật scale_est và danh sách slot
            scale_est.update(teacher_box, student_boxes)
            for s in student_boxes:
                tid = s.get('track_id')
                if tid is not None and tid not in student_track_slots:
                    if len(student_track_slots) < MAX_STUDENTS:
                        student_track_slots[tid] = len(student_track_slots)

            raw_detections.append({
                'teacher': teacher_box,
                'students': student_boxes,
                'teacher_detected_before_interp': teacher_box is not None,
                'teacher_interpolated': False,
            })

            if accumulate_points:
                for sb in student_boxes:
                    cx = (sb['x1'] + sb['x2']) / 2.0
                    cy = sb['y2']
                    accumulated_points_list.append([cx, cy])

            if teacher_box:
                cx = (teacher_box['x1'] + teacher_box['x2']) / 2.0
                cy = teacher_box['y2']
                teacher_positions_px.append((cx, cy))
            else:
                teacher_positions_px.append(None)

            # Callback hiển thị frame và cập nhật giao diện trong khi xử lý
            if frame_render_callback is not None:
                frame_render_callback(
                    sec_idx, 
                    expected_seconds, 
                    frame, 
                    teacher_box, 
                    student_boxes, 
                    current_teacher_id,
                    tracker is not None
                )

            if progress_callback is not None:
                progress_callback(sec_idx, expected_seconds)

            # Giải phóng RAM
            del r
            del results
            gc.collect()

            sec_idx += 1

        frame_idx += 1

    cap.release()
    num_seconds = len(raw_detections)
    if num_seconds == 0:
        return None

    # --- 2. NỘI SUY TUYẾN TÍNH BOUNDING BOX GIÁO VIÊN (Tracking Interpolation) ---
    interpolate_teacher_bboxes(raw_detections, num_seconds, MAX_INTERP_GAP)

    # Trích xuất lại teacher_positions_px sau khi đã nội suy Box
    teacher_positions_px = []
    teacher_status = []
    for t in range(num_seconds):
        t_box = raw_detections[t].get('teacher')
        if raw_detections[t].get('teacher_detected_before_interp', False):
            teacher_status.append('detected')
        elif raw_detections[t].get('teacher_interpolated', False):
            teacher_status.append('interpolated')
        else:
            teacher_status.append('missing')
        if t_box is not None:
            cx = (t_box['x1'] + t_box['x2']) / 2.0
            cy = t_box['y2']
            
            # Dynamic Pseudo-foot Inference
            tw = max(t_box['x2'] - t_box['x1'], 1.0)
            th = t_box['y2'] - t_box['y1']
            if (th / tw) < 2.0:
                cy += th * 0.40  # Bù 40% nếu bị che lùn đi
                
            teacher_positions_px.append((cx, cy))
        else:
            teacher_positions_px.append(None)

    teacher_first_seen_sec = 0
    for t, pos in enumerate(teacher_positions_px):
        if pos is not None:
            teacher_first_seen_sec = t
            break

    # Quy đổi sang mét
    teacher_traj_px = teacher_positions_px
    teacher_traj_m = []
    for t_px in teacher_traj_px:
        if t_px is None:
            teacher_traj_m.append([-999.0, -999.0])
        else:
            if USE_IMPLICIT_SCALE:
                tx_m, ty_m = scale_est.foot_position_m({'x1': t_px[0], 'x2': t_px[0], 'y2': t_px[1]})
            else:
                tx_m, ty_m = px_to_m_homo(t_px[0], t_px[1], H)
            teacher_traj_m.append([tx_m, ty_m])
    teacher_traj_m = np.array(teacher_traj_m, dtype=np.float32)

    # --- 3. ĐỒNG BỘ HÓA SĨ SỐ HỌC SINH TỐI ĐA (N) ---
    N = max(len(student_track_slots), 1)

    student_seats_px = np.zeros((num_seconds, N, 2), dtype=np.float32)
    student_seats_m = np.zeros((num_seconds, N, 2), dtype=np.float32)
    student_active = np.zeros((num_seconds, N), dtype=bool)

    for t in range(num_seconds):
        students = raw_detections[t]['students']
        for s in students:
            tid = s.get('track_id')
            slot = student_track_slots.get(tid)
            if slot is None or slot >= N:
                continue
            
            scx = (s['x1'] + s['x2']) / 2.0
            # Pseudo-foot Inference: bù phần chân sinh viên bị bàn che khuất
            bh = s['y2'] - s['y1']
            scy = s['y2'] + STUDENT_FOOT_K * bh
            student_seats_px[t, slot] = [scx, scy]
            
            if USE_IMPLICIT_SCALE:
                mx, my = scale_est.foot_position_m(s)
            else:
                mx, my = px_to_m_homo(scx, scy, H)
            
            student_seats_m[t, slot] = [mx, my]
            student_active[t, slot] = True

    # --- 4. CHẠY BỘ MÁY TOÁN HỌC TSII ENGINE ---
    tsii_engine = TSIIEngine(
        num_students=N,
        d_threshold=d_threshold,
        beta=beta,
        alpha=alpha,
        k_tau=k_tau,
        gamma_decay=gamma_decay,
        epsilon_px=epsilon_px,
        lambda_val=lambda_val,
        gamma_val=gamma_val,
        W=W
    )

    tsii_history = []
    n_gap_history = []
    a_history = []
    b_history = []
    p_history = []
    c_history = []

    for t in range(num_seconds):
        t_m = teacher_traj_m[t]
        t_px = teacher_traj_px[t]
        s_m = student_seats_m[t]
        s_px = student_seats_px[t]
        s_act = student_active[t]

        res = tsii_engine.update(
            teacher_m=t_m,
            teacher_px=t_px,
            students_m=s_m,
            students_px=s_px,
            student_active=s_act
        )

        tsii_history.append(res["tsii_live"])
        n_gap_history.append(res.get("n_gap", 0.0))
        a_history.append(res["DIVI_live"])
        # Dùng 30s moving average để nhất quán với TSII_30s (LaTeX §8.2)
        b_history.append(res["avg_A_30s"])  # I_chú_ý(t) trung bình 30s (Angle/Attention)
        p_history.append(res["avg_B_30s"])  # I_khoảng_cách(t) trung bình 30s (Distance)
        c_history.append(res["C_tau"])

    session_res = tsii_engine.finish_session()

    # Sinh Heatmap từ lịch sử quỹ đạo giáo viên + vị trí học sinh
    heatmap_b64 = ""
    try:
        from core.heatmap_generator import generate_heatmap_base64
        heatmap_b64 = generate_heatmap_base64(
            tsii_engine.teacher_m_history,
            student_positions=tsii_engine.last_students_m
        )
    except Exception as e:
        print(f"[Heatmap] Lỗi sinh heatmap: {e}")

    return {
        'teacher_traj_px': teacher_traj_px,
        'teacher_traj_m': teacher_traj_m,
        'teacher_status': teacher_status,
        'student_seats_px': student_seats_px,
        'student_seats_m': student_seats_m,
        'student_active': student_active,
        'N': N,
        'num_seconds': num_seconds,
        'raw_detections': raw_detections,
        'frame_dir': temp_dir,
        'frame_paths': frame_paths,
        'teacher_first_seen_sec': teacher_first_seen_sec,
        
        # Lịch sử biến thiên phục vụ vẽ đồ thị
        'timeseries': tsii_engine.timeseries,
        'distribution_cv': session_res.get('distribution_cv', 0.0),
        'tsii_history': tsii_history,
        'n_gap_history': n_gap_history,
        'a_history': a_history,
        'b_history': b_history,
        'p_history': p_history,
        'c_history': c_history,
        
        # Kết quả STGT

        
        # Sự kiện và Nhật ký
        'spe_events': session_res["spe_events"],
        'realtime_logs': session_res["realtime_logs"],
        'tsii_final': session_res["tsii_final"],
        'n_gap_final': session_res.get("n_gap", 0.0),
        'accumulated_points': accumulated_points_list,
        # Heatmap tương tác (đã sinh sẵn)
        'heatmap_b64': heatmap_b64,
    }
