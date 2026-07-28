# -*- coding: utf-8 -*-
"""
stream_manager.py
-----------------
Quản lý toàn bộ vòng đời của một phiên phân tích camera:
  - Đọc RTSP / webcam trong background thread
  - Chạy YOLO + Teacher Lock mỗi giây
  - Gọi TSIIEngine để cập nhật điểm
  - Lưu frame mới nhất (JPEG bytes) và stats mới nhất để API lấy ra
"""

import cv2
import math
import time
import uuid
import threading
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional

# Import lõi AI từ thư mục core/ (dùng chung với Streamlit)
import sys
import os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import (
    DEFAULT_RTSP, DEFAULT_MODEL_PATH, CONF_THRESHOLD,
    DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA,
    SESSION_LOGS_DIR, STUDENT_FOOT_K,
    AI_DETECT_FPS, AI_STREAM_TARGET_FPS, AI_ENABLE_VIDEO_PACING,
    AI_MAX_CONCURRENT_SESSIONS, AI_MAX_CONCURRENT_INFERENCE,
    AI_MAX_RECONNECT_ATTEMPTS,
)
from core.homography import px_to_m_homo, H
from core.tracker import (
    load_yolo_model, detect_teacher_with_lock,
    compute_color_histogram, compare_histograms, calculate_iou,
    extract_person_feature, compute_feature_similarity
)
from core.tsii_engine import TSIIEngine
from core.visualizer import draw_overlay
from sklearn.cluster import MeanShift

STREAM_TARGET_FPS = max(0.1, float(AI_STREAM_TARGET_FPS))
INFERENCE_SEMAPHORE = threading.Semaphore(max(1, int(AI_MAX_CONCURRENT_INFERENCE)))

STG_TRACKER_AVAILABLE = False
try:
    from object_tracking.stg_tracker.stg_tracker import STGTracker
    STG_TRACKER_AVAILABLE = True
except ImportError:
    pass


class StreamSession:
    """
    Một phiên phân tích camera độc lập.
    Chạy trong một Thread riêng để không block API.
    """

    def __init__(
        self,
        rtsp_url: str = DEFAULT_RTSP,
        d_threshold: float = DEFAULT_D_THRESHOLD,
        beta: float = DEFAULT_BETA,
        alpha: float = DEFAULT_ALPHA,
        lambda_val: float = 0.15,
        gamma_val: float = 1.0,
        w_val: float = 10.0,
        epsilon_px: float = 50.0,
        k_tau: float = 1.0,
        gamma_decay: float = 0.9,
        session_id: Optional[str] = None,
        teacher_init_box: Optional[list] = None,
    ):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.teacher_init_box = teacher_init_box
        self.teacher_hist = None
        self.teacher_deep_feat = None
        self._teacher_ref_box = None
        self._last_valid_teacher_box = None
        self._teacher_lost_count = 0
        self.rtsp_url = rtsp_url
        self.is_running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # AI Components
        self.model = load_yolo_model(DEFAULT_MODEL_PATH)
        self.tracker = None
        if STG_TRACKER_AVAILABLE:
            self.tracker = STGTracker()
            
        self.tsii_engine = TSIIEngine(
            num_students=9,
            d_threshold=d_threshold,
            beta=beta,
            alpha=alpha,
            lambda_val=lambda_val,
            gamma_val=gamma_val,
            W=w_val,
            epsilon_px=epsilon_px,
            k_tau=k_tau,
            gamma_decay=gamma_decay
        )

        # Teacher lock state
        self.teacher_probs: dict = {}
        self.track_history: dict = {}
        self.current_teacher_id: Optional[int] = None
        self.teacher_last_seen_sec: float = -999.0

        # Shared state (thread-safe read by API)
        self._lock = threading.Lock()
        self._latest_frame_bytes: Optional[bytes] = None
        self._latest_stats: dict = {}
        self._last_teacher_box: Optional[dict] = None
        self._last_student_boxes: list = []
        self._total_seconds = 0
        self.ended_naturally = False  # True khi video MP4 tự kết thúc
        self.started_at = time.time()
        self._latest_metrics = {
            "inference_ms": 0.0,
            "processed_fps": 0.0,
            "latency_ms": 0.0,
            "queue_size": 0,
            "detect_fps": float(AI_DETECT_FPS),
            "stream_target_fps": float(STREAM_TARGET_FPS),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        """Bắt đầu luồng đọc camera trong background thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self.is_running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Dừng luồng camera."""
        self.is_running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def get_latest_frame(self) -> Optional[bytes]:
        """Trả về JPEG bytes của frame gần nhất (thread-safe)."""
        with self._lock:
            return self._latest_frame_bytes

    def get_latest_stats(self) -> dict:
        """Trả về dict số liệu phân tích gần nhất (thread-safe)."""
        with self._lock:
            stats = dict(self._latest_stats)
            stats["runtime_metrics"] = dict(self._latest_metrics)
            return stats

    def generate_mjpeg(self):
        """Generator cho MJPEG stream - dùng với StreamingResponse của FastAPI."""
        frame_delay = 1.0 / STREAM_TARGET_FPS
        while self.is_running:
            frame_bytes = self.get_latest_frame()
            if frame_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(frame_delay)

    def _run_model(self, frame, use_tracking: bool):
        start = time.perf_counter()
        with INFERENCE_SEMAPHORE:
            try:
                if self.tracker is not None or not use_tracking:
                    results = self.model(frame, conf=CONF_THRESHOLD, verbose=False)
                else:
                    results = self.model.track(
                        frame,
                        persist=True,
                        conf=CONF_THRESHOLD,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )
            except Exception:
                results = self.model(frame, conf=CONF_THRESHOLD, verbose=False)
        inference_ms = (time.perf_counter() - start) * 1000.0
        return results, inference_ms

    def _pace_video_frame(self, frame_count: int, fps: float, video_start: float) -> float:
        if not AI_ENABLE_VIDEO_PACING or fps <= 0:
            return 0.0
        expected_elapsed = frame_count / fps
        actual_elapsed = time.perf_counter() - video_start
        sleep_for = expected_elapsed - actual_elapsed
        if sleep_for > 0:
            time.sleep(min(sleep_for, 1.0))
            actual_elapsed = time.perf_counter() - video_start
        return max(0.0, (actual_elapsed - expected_elapsed) * 1000.0)

    def _sleep_while_running(self, seconds: float) -> bool:
        """Sleep in short chunks so DELETE/shutdown can stop reconnect waits quickly."""
        return not self._stop_event.wait(max(0.0, seconds))

    def _update_metrics(self, inference_ms: float, latency_ms: float, sec_idx: int):
        elapsed = max(time.time() - self.started_at, 0.001)
        self._latest_metrics = {
            "inference_ms": round(float(inference_ms), 2),
            "processed_fps": round(float(sec_idx) / elapsed, 3),
            "latency_ms": round(float(latency_ms), 2),
            "queue_size": 0,
            "detect_fps": float(AI_DETECT_FPS),
            "stream_target_fps": float(STREAM_TARGET_FPS),
        }

    # ------------------------------------------------------------------
    # Internal loop (runs in background thread)
    # ------------------------------------------------------------------

    def _run_loop(self):
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        detect_fps = max(0.1, float(AI_DETECT_FPS))
        frame_interval = max(1, int(round(fps / detect_fps)))
        display_interval = max(1, int(round(fps / STREAM_TARGET_FPS)))
        frame_count = 0
        sec_idx = 0
        reconnect_attempts = 0
        source_is_video = self.rtsp_url.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
        video_start = time.perf_counter()
        last_latency_ms = 0.0

        # Trạng thái Calibration & Clustering
        CALIBRATION_SECS = 3
        is_calibrated = False
        calibration_points = []
        realtime_seats_px = []
        realtime_seats_dims = []

        print(f"[AI Service][{self.session_id}] Bắt đầu stream: {self.rtsp_url}")

        while self.is_running and not self._stop_event.is_set():
            ret, frame = cap.read()

            if not ret:
                if source_is_video:
                    print(f"[AI Service][{self.session_id}] Video kết thúc. Tự động dừng phiên AI.")
                    self.ended_naturally = True
                    self.is_running = False
                    break
                else:
                    reconnect_attempts += 1
                    if reconnect_attempts > AI_MAX_RECONNECT_ATTEMPTS:
                        print(
                            f"[AI Service][{self.session_id}] Mất kết nối quá "
                            f"{AI_MAX_RECONNECT_ATTEMPTS} lần. Dừng phiên AI."
                        )
                        self.is_running = False
                        break
                    wait = min(30, 3 ** reconnect_attempts)
                    print(f"[AI Service][{self.session_id}] Mất kết nối. Thử lại sau {wait}s (lần {reconnect_attempts})...")
                    cap.release()
                    if not self._sleep_while_running(wait):
                        break
                    cap = cv2.VideoCapture(self.rtsp_url)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    continue

            reconnect_attempts = 0
            frame_count += 1
            h_f, w_f = frame.shape[:2]

            # Kiểm tra xem có phải frame cần xử lý YOLO không
            is_detect_frame = (frame_count % frame_interval == 0)

            if not is_detect_frame:
                # Frame trung gian: cập nhật ảnh nhưng ko xử lý YOLO
                if frame_count % display_interval == 0:
                    display = frame.copy()
                    with self._lock:
                        t_box = self._last_teacher_box
                        s_boxes = list(self._last_student_boxes)
                    display = draw_overlay(
                        display, t_box, s_boxes,
                        tsii_live=self.tsii_engine.tsii_live,
                        sec_idx=sec_idx,
                        d_nearest=self.tsii_engine.d_nearest,
                    )
                    ret_enc, buffer = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ret_enc:
                        with self._lock:
                            self._latest_frame_bytes = buffer.tobytes()
                if source_is_video:
                    last_latency_ms = self._pace_video_frame(frame_count, fps, video_start)
                else:
                    time.sleep(0.005)
                continue

            sec_idx += 1

            # === PHASE 1: CALIBRATION (3 giây đầu) ===
            if not is_calibrated:
                results, inference_ms = self._run_model(frame, use_tracking=True)

                r = results[0]
                
                # --- Teacher Re-ID Initialization (Run on very first frame to avoid moving teacher) ---
                if self.teacher_init_box and self.teacher_hist is None:
                    best_iou = 0.3
                    best_box = None
                    best_tid = None
                    if r.boxes is not None:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(float, box.xyxy[0])
                            iou = calculate_iou(self.teacher_init_box, [x1, y1, x2, y2])
                            if iou > best_iou:
                                best_iou = iou
                                best_box = [x1, y1, x2, y2]
                                best_tid = int(box.id[0].item()) if box.id is not None else None
                    if best_box is not None:
                        self.teacher_hist = compute_color_histogram(frame, best_box)
                        self.teacher_deep_feat = extract_person_feature(frame, best_box)
                        self._teacher_ref_box = list(best_box)
                        self._teacher_lost_count = 0
                        if best_tid is not None:
                            self.current_teacher_id = best_tid
                            self.teacher_last_seen_sec = sec_idx
                            print(f"[AI Service][{self.session_id}] Teacher locked (Deep Re-ID + Color) to ID: {best_tid} at sec {sec_idx}")
                
                calib_student_boxes = []
                if r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        if cls_id == 0:  # student
                            x1, y1, x2, y2 = map(float, box.xyxy[0])
                            cx = (x1 + x2) / 2.0
                            bw = x2 - x1
                            bh = y2 - y1
                            cy = y2 + STUDENT_FOOT_K * bh
                            calibration_points.append([cx, cy, bw, bh])
                            calib_student_boxes.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})

                if sec_idx >= CALIBRATION_SECS:
                    if len(calibration_points) > 0:
                        pts_arr = np.array(calibration_points)
                        pts_xy = pts_arr[:, :2]
                        ms = MeanShift(bandwidth=40, bin_seeding=True)
                        ms.fit(pts_xy)
                        centers = ms.cluster_centers_
                        labels = ms.labels_
                        for lbl in range(len(centers)):
                            mask = labels == lbl
                            avg_w = float(pts_arr[mask, 2].mean())
                            avg_h = float(pts_arr[mask, 3].mean())
                            realtime_seats_px.append(centers[lbl].tolist())
                            realtime_seats_dims.append((avg_w, avg_h))
                    else:
                        realtime_seats_px = [[w_f / 2, h_f / 2]]
                        realtime_seats_dims = [(60.0, 150.0)]
                    is_calibrated = True
                    print(f"[AI Service][{self.session_id}] Calibrated: {len(realtime_seats_px)} học sinh")

                # Lưu ảnh và bỏ qua logic tracking TSII
                display = frame.copy()
                display = draw_overlay(display, None, calib_student_boxes, 0.0, sec_idx, 0.0)
                ret_enc, buffer = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret_enc:
                    with self._lock:
                        self._latest_frame_bytes = buffer.tobytes()
                if source_is_video:
                    last_latency_ms = self._pace_video_frame(frame_count, fps, video_start)
                self._update_metrics(inference_ms, last_latency_ms, sec_idx)
                continue

            # === PHASE 2: Re-clustering mỗi 5s (Cập nhật s_boxes) ===
            results, inference_ms = self._run_model(frame, use_tracking=True)

            r = results[0]
            candidates = []
            current_student_dets = []

            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    
                    # Thêm TẤT CẢ ứng viên (kể cả cls=0) vào candidates để tracker và Re-ID không bỏ sót nếu YOLO phân loại sai
                    candidates.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "conf": conf, "cls": cls_id,
                        "track_id": int(box.id[0].item()) if box.id is not None else None,
                    })

                    if cls_id == 0:  # student
                        cx = (x1 + x2) / 2.0
                        bw = x2 - x1
                        bh = y2 - y1
                        cy = y2 + STUDENT_FOOT_K * bh
                        current_student_dets.append([cx, cy, bw, bh])

            if (sec_idx % 5 == 0) and len(current_student_dets) > 0:
                pts_arr = np.array(current_student_dets)
                pts_xy = pts_arr[:, :2]
                ms = MeanShift(bandwidth=40, bin_seeding=True)
                ms.fit(pts_xy)
                centers = ms.cluster_centers_
                labels = ms.labels_
                realtime_seats_px = []
                realtime_seats_dims = []
                for lbl in range(len(centers)):
                    mask = labels == lbl
                    avg_w = float(pts_arr[mask, 2].mean())
                    avg_h = float(pts_arr[mask, 3].mean())
                    realtime_seats_px.append(centers[lbl].tolist())
                    realtime_seats_dims.append((avg_w, avg_h))

            # Render s_boxes
            student_boxes = []
            for (cx, cy), (w, h) in zip(realtime_seats_px, realtime_seats_dims):
                x1 = max(0, cx - w/2)
                y1 = max(0, cy - h - STUDENT_FOOT_K*h)
                x2 = min(w_f, cx + w/2)
                y2 = min(h_f, cy - STUDENT_FOOT_K*h)
                student_boxes.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})

            # STGTracker cho giáo viên nếu có
            if self.tracker is not None:
                tracker_outputs = self.tracker.update(frame, candidates)
                for out in tracker_outputs:
                    out["track_id"] = out["id"]

            def get_metric_coords(c):
                cx = (c["x1"] + c["x2"]) / 2.0
                cy = c["y2"]
                return px_to_m_homo(cx, cy, H)

            # ========================================================================
            # TEACHER DETECTION: 2 chế độ
            # Chế độ 1: Chọn tay → Spatial Nearest-Neighbor + Velocity Prediction
            #           (Bám theo VỊ TRÍ liên tục, không phụ thuộc ngoại hình hay ByteTrack ID)
            # Chế độ 2: Tự động → detect_teacher_with_lock (logic cũ)
            # ========================================================================
            
            if self.teacher_init_box:
                # ===== CHẾ ĐỘ 1: MANUAL SELECTION =====
                # IoU Matching + Occlusion Freeze + EMA Smoothing + Deep Re-ID Recovery
                ref_box = self._teacher_ref_box if self._teacher_ref_box is not None else self.teacher_init_box

                scored = []
                for c in candidates:
                    iou = calculate_iou(ref_box, [c['x1'], c['y1'], c['x2'], c['y2']])
                    scored.append((c, iou))
                scored.sort(key=lambda x: x[1], reverse=True)

                if len(scored) > 0 and scored[0][1] >= 0.01:
                    best_c, best_iou = scored[0]

                    # Ambiguity tiebreaker: aspect ratio + YOLO class
                    if (len(scored) > 1 and scored[1][1] > 0.01
                            and scored[1][1] >= best_iou * 0.5):
                        def _rank(c):
                            h = c['y2'] - c['y1']
                            w = max(c['x2'] - c['x1'], 1.0)
                            return (h / w) + (1.0 if c.get('cls', 0) == 1 else 0.0)
                        if _rank(scored[1][0]) > _rank(scored[0][0]):
                            best_c = scored[1][0]

                    # Occlusion check → ĐÓNG BĂNG ref_box nếu bị che khuất
                    tb = [best_c['x1'], best_c['y1'], best_c['x2'], best_c['y2']]
                    is_occluded = any(
                        calculate_iou(tb, [c['x1'], c['y1'], c['x2'], c['y2']]) > 0.15
                        for c in candidates if c is not best_c
                    )
                    if not is_occluded:
                        nb = [best_c['x1'], best_c['y1'], best_c['x2'], best_c['y2']]
                        a = 0.6
                        self._teacher_ref_box = [a * nb[i] + (1 - a) * ref_box[i] for i in range(4)]

                    self.current_teacher_id = best_c.get('track_id')
                    self.teacher_last_seen_sec = sec_idx
                    self._teacher_lost_count = 0
                    self._last_valid_teacher_box = best_c
                    teacher_box = best_c
                else:
                    # Teacher bị mất → recovery
                    self._teacher_lost_count += 1
                    if self._teacher_lost_count <= 5:
                        teacher_box = self._last_valid_teacher_box
                    else:
                        teacher_box = None
                        if self.teacher_deep_feat is not None and len(candidates) > 0:
                            best_score, best_c_reid = -1.0, None
                            for c in candidates:
                                feat = extract_person_feature(frame, [c['x1'], c['y1'], c['x2'], c['y2']])
                                sc = compute_feature_similarity(self.teacher_deep_feat, feat)
                                if sc > best_score:
                                    best_score, best_c_reid = sc, c
                            if best_c_reid is not None and best_score >= 0.40:
                                self._teacher_ref_box = [best_c_reid['x1'], best_c_reid['y1'], best_c_reid['x2'], best_c_reid['y2']]
                                self.current_teacher_id = best_c_reid.get('track_id')
                                self.teacher_last_seen_sec = sec_idx
                                self._teacher_lost_count = 0
                                self._last_valid_teacher_box = best_c_reid
                                teacher_box = best_c_reid
                                print(f"[AI Service][{self.session_id}] Re-acquired via Deep Re-ID, score={best_score:.3f}")

                    
            else:
                # ===== CHẾ ĐỘ 2: TỰ ĐỘNG - dùng detect_teacher_with_lock (ByteTrack) =====
                teacher_box, _, self.current_teacher_id, self.teacher_last_seen_sec = (
                    detect_teacher_with_lock(
                        candidates, sec_idx, self.teacher_probs, self.track_history,
                        self.current_teacher_id, self.teacher_last_seen_sec, get_metric_coords,
                    )
                )

            # Phân tích TSII
            t_m, t_px = None, None
            if teacher_box:
                cx = (teacher_box["x1"] + teacher_box["x2"]) / 2.0
                cy = teacher_box["y2"]
                t_px = (cx, cy)
                t_m = px_to_m_homo(cx, cy, H)

            st_m, st_px, st_active = [], [], []
            for sb in student_boxes:
                sx = (sb["x1"] + sb["x2"]) / 2.0
                sy = sb["y2"]
                st_px.append([sx, sy])
                st_m.append(list(px_to_m_homo(sx, sy, H)))
                st_active.append(True)

            res = self.tsii_engine.update(
                teacher_m=t_m,
                teacher_px=t_px,
                students_m=st_m,
                students_px=st_px,
                student_active=st_active,
            )

            # Xây dựng stats dict chuẩn hoá cho API
            def safe_float(value, default=0.0, ndigits=None):
                import math
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    return default
                if not math.isfinite(value):
                    return default
                return round(value, ndigits) if ndigits is not None else value

            students_detail = []
            for i in range(len(res["phi_t"])):
                sx_m, sy_m = st_m[i] if i < len(st_m) else (None, None)
                if t_m is not None:
                    angle_deg = safe_float(res["angles_t"][i], default=180.0, ndigits=2)
                    distance_m = safe_float(res["distances_t"][i], default=999.0, ndigits=3)
                    attention_index = 0.0
                    if angle_deg <= 135.0:
                        attention_index = max(0.0, 1.0 - (angle_deg / 135.0) ** 2)
                    distance_index = math.exp(-self.tsii_engine.beta * distance_m) if distance_m < 999.0 else 0.0
                    phi_value = safe_float(res["phi_t"][i], ndigits=4)
                    is_in_attention = bool(angle_deg <= 90.0)
                else:
                    angle_deg = None
                    distance_m = None
                    attention_index = None
                    distance_index = None
                    phi_value = None
                    is_in_attention = False
                students_detail.append({
                    "index": int(i),
                    "phi": phi_value,
                    "student_x_m": safe_float(sx_m, ndigits=3) if sx_m is not None else None,
                    "student_y_m": safe_float(sy_m, ndigits=3) if sy_m is not None else None,
                    "distance_m": distance_m,
                    "angle_deg": angle_deg,
                    "attention_index": safe_float(attention_index, ndigits=4) if attention_index is not None else None,
                    "distance_index": safe_float(distance_index, ndigits=4) if distance_index is not None else None,
                    "is_in_attention": is_in_attention,
                })

            stats = {
                "session_id": self.session_id,
                "sec_idx": int(res["sec_idx"]),
                "tsii_instant": safe_float(res["tsii_instant"], ndigits=4),
                "tsii_live": safe_float(res["tsii_live"], ndigits=4),
                "tsii_cumulative": safe_float(res["tsii_cumulative"], ndigits=4),
                "DIVI_live": safe_float(res["DIVI_live"], ndigits=4),
                "C_tau": safe_float(res["C_tau"], ndigits=4),
                "teacher_detected": t_m is not None,
                "teacher_x_m": safe_float(t_m[0], ndigits=3) if t_m else None,
                "teacher_y_m": safe_float(t_m[1], ndigits=3) if t_m else None,
                "d_nearest": safe_float(res["d_nearest"], default=999.0, ndigits=3),
                "avg_A_30s": safe_float(res["avg_A_30s"], ndigits=4),
                "avg_B_30s": safe_float(res["avg_B_30s"], ndigits=4),
                "student_detected_count": len(current_student_dets),
                "students": students_detail,
                "latest_events": self._extract_plain_events(res.get("realtime_logs", [])),
                "runtime_metrics": dict(self._latest_metrics),
            }

            with self._lock:
                self._latest_stats = stats
                self._last_teacher_box = teacher_box
                self._last_student_boxes = student_boxes
                self._total_seconds = sec_idx

            display = frame.copy()
            display = draw_overlay(
                display, teacher_box, student_boxes,
                tsii_live=self.tsii_engine.tsii_live,
                sec_idx=sec_idx,
                d_nearest=self.tsii_engine.d_nearest,
            )
            ret_enc, buffer = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret_enc:
                with self._lock:
                    self._latest_frame_bytes = buffer.tobytes()
            if source_is_video:
                last_latency_ms = self._pace_video_frame(frame_count, fps, video_start)
            self._update_metrics(inference_ms, last_latency_ms, sec_idx)

        cap.release()
        print(f"[AI Service][{self.session_id}] Stream dừng lại.")

    def _match_manual_teacher(self, frame, candidates: list, sec_idx: int):
        """Match the manually selected teacher using appearance and motion continuity.

        IoU alone is unsafe when a student overlaps the teacher.  The selected
        person's appearance is therefore kept as a template and must agree with
        the current candidate before the box is allowed to switch.
        """
        ref_box = self._teacher_ref_box or self.teacher_init_box
        last_box = self._last_valid_teacher_box
        has_appearance = self.teacher_deep_feat is not None or self.teacher_hist is not None
        scored = []

        for candidate in candidates:
            candidate_box = [
                candidate["x1"], candidate["y1"],
                candidate["x2"], candidate["y2"],
            ]
            iou = calculate_iou(ref_box, candidate_box)
            continuity_iou = calculate_iou(
                [last_box["x1"], last_box["y1"], last_box["x2"], last_box["y2"]],
                candidate_box,
            ) if last_box else iou

            color_similarity = 0.0
            deep_similarity = 0.0
            current_hist = None
            current_feat = None

            if self.teacher_hist is not None:
                current_hist = compute_color_histogram(frame, candidate_box)
                color_similarity = max(0.0, min(1.0, compare_histograms(self.teacher_hist, current_hist)))
            if self.teacher_deep_feat is not None:
                current_feat = extract_person_feature(frame, candidate_box)
                deep_similarity = max(0.0, min(1.0, compute_feature_similarity(self.teacher_deep_feat, current_feat)))

            # YOLO class is a prior, not an absolute rule: the model can
            # occasionally classify the teacher as a student.
            class_score = 1.0 if candidate.get("cls") == 1 else 0.0
            if has_appearance:
                match_score = (
                    0.45 * deep_similarity
                    + 0.25 * color_similarity
                    + 0.20 * iou
                    + 0.10 * class_score
                )
                # Require stronger appearance evidence before accepting a
                # student-class box as the teacher.
                if candidate.get("cls") == 0:
                    match_score -= 0.12
            else:
                match_score = 0.65 * iou + 0.20 * continuity_iou + 0.15 * class_score

            scored.append({
                "candidate": candidate,
                "iou": iou,
                "continuity_iou": continuity_iou,
                "color": color_similarity,
                "deep": deep_similarity,
                "score": match_score,
                "hist": current_hist,
                "feat": current_feat,
            })

        scored.sort(key=lambda item: item["score"], reverse=True)
        best = scored[0] if scored else None
        second_score = scored[1]["score"] if len(scored) > 1 else -1.0

        accepted = False
        if best is not None:
            margin = best["score"] - second_score
            if has_appearance:
                appearance_ok = best["deep"] >= 0.62 or best["color"] >= 0.58
                # A candidate with no meaningful appearance match cannot steal
                # the lock merely because it is next to the teacher.
                accepted = (
                    best["score"] >= 0.46
                    and appearance_ok
                    and (margin >= 0.05 or best["score"] >= 0.72)
                )
                if best["candidate"].get("cls") == 0:
                    accepted = accepted and best["deep"] >= 0.70 and best["score"] >= 0.55
            else:
                accepted = best["score"] >= 0.18

        if not accepted:
            self._teacher_lost_count += 1
            # Freeze the last trusted box for a short occlusion window.  This
            # prevents the visible box from jumping to the nearby student.
            if self._last_valid_teacher_box is not None and self._teacher_lost_count <= 5:
                return dict(self._last_valid_teacher_box)
            return None

        best_candidate = best["candidate"]
        teacher_box = dict(best_candidate)
        self._teacher_lost_count = 0
        self._last_valid_teacher_box = dict(teacher_box)
        self.current_teacher_id = best_candidate.get("track_id")
        self.teacher_last_seen_sec = sec_idx

        teacher_cbox = [
            best_candidate["x1"], best_candidate["y1"],
            best_candidate["x2"], best_candidate["y2"],
        ]
        is_occluded = any(
            other is not best_candidate
            and calculate_iou(teacher_cbox, [other["x1"], other["y1"], other["x2"], other["y2"]]) > 0.15
            for other in candidates
        )

        if not is_occluded:
            alpha = 0.6
            self._teacher_ref_box = [
                alpha * teacher_cbox[i] + (1.0 - alpha) * ref_box[i]
                for i in range(4)
            ]

            # Adapt slowly only after a strong match; this avoids template drift
            # if a student is briefly selected by the detector.
            if best["score"] >= 0.72 and (best_candidate.get("cls") == 1 or best["deep"] >= 0.80):
                if self.teacher_deep_feat is not None and best["feat"] is not None:
                    blended = 0.90 * self.teacher_deep_feat + 0.10 * best["feat"]
                    norm = np.linalg.norm(blended)
                    if norm > 1e-8:
                        self.teacher_deep_feat = blended / norm
                if self.teacher_hist is not None and best["hist"] is not None:
                    self.teacher_hist = 0.90 * self.teacher_hist + 0.10 * best["hist"]

        return teacher_box

    @staticmethod
    def _extract_plain_events(logs: list) -> list:
        """Chuyển log HTML thành plain text để API trả về JSON sạch."""
        import re
        plain = []
        for entry in logs[-20:]:  # Chỉ lấy 20 sự kiện mới nhất
            text = re.sub(r"<[^>]+>", "", entry).strip()
            if text:
                plain.append(text)
        return plain


# ---------------------------------------------------------------------------
# Session Registry - quản lý nhiều phiên cùng lúc (multi-camera)
# ---------------------------------------------------------------------------

class SessionRegistry:
    """
    Registry toàn cục quản lý nhiều StreamSession chạy song song.
    Hỗ trợ scale lên nhiều camera / lớp học khác nhau.
    """

    def __init__(self):
        self._sessions: dict[str, StreamSession] = {}
        self._lock = threading.Lock()

    def create_session(self, **kwargs) -> StreamSession:
        session = StreamSession(**kwargs)
        with self._lock:
            existing = self._sessions.pop(session.session_id, None)
            if existing:
                existing.stop()
            elif (
                sum(1 for active_session in self._sessions.values() if active_session.is_running)
                >= AI_MAX_CONCURRENT_SESSIONS
            ):
                raise ValueError(
                    f"AI_MAX_CONCURRENT_SESSIONS={AI_MAX_CONCURRENT_SESSIONS} reached"
                )
            self._sessions[session.session_id] = session
        session.start()
        return session

    def get_session(self, session_id: str) -> Optional[StreamSession]:
        return self._sessions.get(session_id)

    def stop_session(self, session_id: str) -> bool:
        session = self._sessions.pop(session_id, None)
        if session:
            session.stop()
            return True
        return False

    def stop_all_sessions(self):
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.stop()

    def list_sessions(self) -> list:
        return [
            {
                "session_id": sid,
                "is_running": s.is_running,
                "rtsp_url": s.rtsp_url,
                "total_seconds_processed": s._total_seconds,
                "runtime_metrics": dict(s._latest_metrics),
            }
            for sid, s in self._sessions.items()
        ]
