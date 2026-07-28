# -*- coding: utf-8 -*-
"""
page_live_camera.py
-------------------
Streamlit page: Real-time camera analysis using TSII V3 pipeline.
Mirrors the stable pipeline from live_camera.py:
  - YOLO + ByteTrack tracking (model.track with persist=True)
  - Teacher ID Lock for consistent identification
  - 1 FPS TSII computation, stable overlay display
"""

import streamlit as st
import cv2
import time
import numpy as np
import pandas as pd
import math
from sklearn.cluster import MeanShift
from core.tracker import load_yolo_model, detect_teacher_with_lock
from core.tsii_engine import TSIIEngine
from core.homography import H, px_to_m_homo, SEATS_PX
from core.config import (
    DEFAULT_MODEL_PATH, STUDENT_FOOT_K, USE_IMPLICIT_SCALE,
    CONF_THRESHOLD
)
from core.scale_estimator import PersonScaleEstimator
from core.visualizer import draw_overlay
import os
import torch

STG_TRACKER_AVAILABLE = False
try:
    from object_tracking.stg_tracker.stg_tracker import STGTracker
    STG_TRACKER_AVAILABLE = True
except ImportError:
    pass

def render_live_camera_page(
    app_mode,
    d_threshold,
    BETA,
    ALPHA,
    LAMBDA_VAL,
    GAMMA_VAL,
    W_VAL,
    EPSILON_PX,
    K_TAU,
    GAMMA_DECAY,
    embedded_source=None,
    embedded_autostart=False,
):
    source_label = "Video upload" if embedded_source else "Webcam"
    st.markdown(f"<h1 class='main-title'>🎥 Phân tích Real-time ({source_label})</h1>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Tính toán trực tiếp chỉ số tương tác TSII V3 từ nguồn Camera hoặc RTSP.</div>", unsafe_allow_html=True)

    col_input, col_ctrl = st.columns([2, 1])
    with col_input:
        camera_source = st.text_input(
            "🔗 Nguồn Camera / Video (URL RTSP, số nguyên Webcam, hoặc file video):",
            value=embedded_source or "0",
            disabled=bool(embedded_source),
        )
        if embedded_source:
            st.caption("Đang dùng video vừa upload từ dashboard web.")
    with col_ctrl:
        st.write("")
        st.write("")
        run_live = st.checkbox(
            "▶️ Bắt đầu Live Stream",
            value=embedded_autostart,
            disabled=embedded_autostart,
        )

    st.markdown("---")

    if not run_live:
        return

    # --- Load YOLO model ---
    yolo_model = load_yolo_model(DEFAULT_MODEL_PATH)
    if yolo_model is None:
        st.error("❌ Không thể tải model YOLO!")
        st.stop()

    # --- Load STGTracker ---
    tracker = None
    if STG_TRACKER_AVAILABLE:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tracker = STGTracker(device=device)
            weights_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 
                'object_tracking', 'stg_tracker', 'stg_encoder_weights.pt'
            )
            tracker.load_pretrained_weights(weights_path)
            st.toast("✅ Đã load thành công STGTracker (Deep Tracking) giống Offline Video!", icon="🚀")
        except Exception as e:
            st.toast(f"⚠️ Không thể khởi tạo STGTracker: {e}. Fallback về YOLO ByteTrack.", icon="⚠️")
            tracker = None

    # --- Open camera ---
    # Xóa dấu nháy kép nếu người dùng copy paste đường dẫn Windows
    if isinstance(camera_source, str):
        camera_source = camera_source.strip('"').strip("'")
        
    try:
        cam_idx = int(camera_source)
    except ValueError:
        cam_idx = camera_source

    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        st.error(f"❌ Không thể mở nguồn camera: {camera_source}")
        st.stop()

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps_cam = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(round(fps_cam)))  # Detect mỗi N frames = 1 giây

    # --- UI Placeholders ---
    st.markdown("""
    <style>
        .live-stats {
            background: rgba(17, 17, 34, 0.85); border: 1px solid rgba(44, 44, 66, 0.8);
            border-radius: 12px; padding: 1.2rem; margin-bottom: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)
    col_video, col_stats = st.columns([3, 2])
    with col_video:
        st_frame = st.empty()
    with col_stats:
        st_stats = st.empty()
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            st.markdown("<div style='color:#ff9f43;font-weight:700;font-size:0.8rem;'>📐 I_khoảng_cách</div>", unsafe_allow_html=True)
            chart_idist = st.empty()
        with col_c2:
            st.markdown("<div style='color:#0abde3;font-weight:700;font-size:0.8rem;'>🎯 I_góc</div>", unsafe_allow_html=True)
            chart_iatt = st.empty()
        with col_c3:
            st.markdown("<div style='color:#2ecc71;font-weight:700;font-size:0.8rem;'>📈 TSII Live</div>", unsafe_allow_html=True)
            chart_tsii = st.empty()
        with col_c4:
            st.markdown("<div style='color:#ee5253;font-weight:700;font-size:0.8rem;'>⏱️ Phạt</div>", unsafe_allow_html=True)
            chart_penalty = st.empty()

    st.markdown("### 🔥 Bản đồ Tương tác & Bảng Tọa độ", unsafe_allow_html=True)
    col_hm, col_tbl = st.columns([1, 1.5])
    with col_hm:
        heatmap_placeholder = st.empty()
    with col_tbl:
        table_placeholder = st.empty()

    # --- State variables ---
    frame_count = 0
    sec_idx = 0

    # Calibration: gom tọa độ sinh viên trong 3 giây đầu
    CALIBRATION_SECS = 3
    is_calibrated = False
    calibration_points = []
    realtime_seats_px = []
    realtime_seats_dims = []
    live_engine = None

    # Teacher ID Lock state (giống live_camera.py)
    teacher_probs = {}
    track_history = {}
    current_teacher_id = None
    teacher_last_seen_sec = -999.0

    # Display state
    last_t_box = None
    last_s_boxes = []
    last_display_frame = None  # Cache frame đã vẽ overlay

    # Scale estimator
    scale_est = PersonScaleEstimator()

    hist_idist = []
    hist_iatt = []
    hist_tsii = []
    hist_ctau = []

    # Result cache
    res = {}

    while cap.isOpened() and run_live:
        ret, frame = cap.read()
        if not ret:
            st.error("Mất kết nối camera.")
            break

        frame_count += 1
        h_f, w_f = frame.shape[:2]

        # Hiển thị frame mượt mà (~5 FPS) bằng cách vẽ lại overlay từ cache
        # YOLO chỉ chạy 1 lần/giây, nhưng hiển thị frame mỗi ~5 frame để video mượt
        DISPLAY_INTERVAL = max(1, frame_interval // 5)  # ~5 FPS display
        is_detect_frame = (frame_count % frame_interval == 0)

        if not is_detect_frame:
            # Frame giữa: chỉ hiển thị video + overlay cache (không chạy YOLO)
            if frame_count % DISPLAY_INTERVAL == 0 and last_t_box is not None:
                display = frame.copy()
                display = draw_overlay(
                    display, last_t_box, last_s_boxes,
                    res.get('tsii_live', 0.0) if res else 0.0,
                    sec_idx,
                    res.get('d_nearest', 0.0) if res else 0.0
                )
                display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                st_frame.image(display_rgb, channels="RGB", use_container_width=True)
            time.sleep(0.005)

            continue

        sec_idx += 1

        # === PHASE 1: CALIBRATION (3 giây đầu) ===
        if not is_calibrated:
            try:
                if tracker is not None:
                    results = yolo_model(frame, conf=CONF_THRESHOLD, verbose=False)
                else:
                    results = yolo_model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                               tracker="bytetrack.yaml", verbose=False)
            except Exception:
                results = yolo_model(frame, conf=CONF_THRESHOLD, verbose=False)

            r = results[0]
            calib_student_boxes = []
            if r.boxes is not None:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == 0:  # student
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        cx = (x1 + x2) / 2.0
                        bw = x2 - x1
                        bh = y2 - y1
                        cy = y2 + STUDENT_FOOT_K * bh  # Pseudo-foot
                        calibration_points.append([cx, cy, bw, bh])
                        calib_student_boxes.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})

            # Vẽ frame calibration + overlay bbox
            display = frame.copy()
            display = draw_overlay(display, None, calib_student_boxes, 0.0, sec_idx, 0.0)
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            st_frame.image(display_rgb, channels="RGB", use_container_width=True)

            st_stats.markdown(f"""
            <div class='live-stats' style='text-align: center;'>
                <h4 style='color: #ffa502;'>🔄 ĐANG QUÉT TỌA ĐỘ LỚP HỌC...</h4>
                <div style='font-size: 2rem; color: #ff9f43; margin: 1rem 0;'>{sec_idx} / {CALIBRATION_SECS}s</div>
                <p style='color: #8c8c9e;'>Vui lòng chờ hệ thống thu thập đủ dữ liệu để chốt vị trí bàn học...</p>
            </div>
            """, unsafe_allow_html=True)

            # Chốt calibration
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

                live_engine = TSIIEngine(
                    num_students=len(realtime_seats_px),
                    d_threshold=d_threshold,
                    beta=BETA, alpha=ALPHA,
                    k_tau=K_TAU, gamma_decay=GAMMA_DECAY
                )
                is_calibrated = True
                sec_idx = 0  # Reset counter
                calibration_points = []
            continue  # Về đầu vòng lặp

        # === PHASE 2: DETECTION CHÍNH ===
        try:
            if tracker is not None:
                results = yolo_model(frame, conf=CONF_THRESHOLD, verbose=False)
            else:
                results = yolo_model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                           tracker="bytetrack.yaml", verbose=False)
        except Exception:
            results = yolo_model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                       tracker="bytetrack.yaml", verbose=False, device="cpu")
        r = results[0]

        # Thu thập candidates từ ByteTrack
        candidates = []
        if r.boxes is not None:
            if tracker is not None:
                # STGTracker extraction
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
                # ByteTrack default extraction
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

        # --- Teacher ID Lock (giống live_camera.py) ---
        def get_metric_coords(c):
            cx = (c['x1'] + c['x2']) / 2.0
            cy = c['y2']
            return px_to_m_homo(cx, cy, H)

        teacher_box, student_boxes_tracked, current_teacher_id, teacher_last_seen_sec = detect_teacher_with_lock(
            candidates, sec_idx, teacher_probs, track_history,
            current_teacher_id, teacher_last_seen_sec,
            get_metric_coords, frame_height=h_f
        )

        last_t_box = teacher_box
        last_s_boxes = student_boxes_tracked

        # Tích lũy calibration points cho re-cluster
        for sb in student_boxes_tracked:
            cx = (sb['x1'] + sb['x2']) / 2.0
            bw = sb['x2'] - sb['x1']
            bh = sb['y2'] - sb['y1']
            cy = sb['y2'] + STUDENT_FOOT_K * bh
            calibration_points.append([cx, cy, bw, bh])

        # Re-cluster mỗi 5 giây
        RECALIB_INTERVAL = 5
        if sec_idx > 0 and sec_idx % RECALIB_INTERVAL == 0 and len(calibration_points) > 0:
            try:
                pts_arr = np.array(calibration_points)
                pts_xy = pts_arr[:, :2]
                ms = MeanShift(bandwidth=40, bin_seeding=True)
                ms.fit(pts_xy)
                new_seats = [c.tolist() for c in ms.cluster_centers_]
                new_labels = ms.labels_
                new_dims = []
                for lbl in range(len(ms.cluster_centers_)):
                    mask = new_labels == lbl
                    avg_w = float(pts_arr[mask, 2].mean())
                    avg_h = float(pts_arr[mask, 3].mean())
                    new_dims.append((avg_w, avg_h))
                if len(new_seats) == len(realtime_seats_px):
                    realtime_seats_px = new_seats
                    realtime_seats_dims = new_dims
                else:
                    realtime_seats_px = new_seats
                    realtime_seats_dims = new_dims
                    # KHÔNG tạo lại live_engine để giữ nguyên lịch sử EMA và tích lũy
            except Exception:
                pass
            calibration_points = []

        # Update scale
        scale_est.update(teacher_box, student_boxes_tracked)

        # --- Tính tọa độ mét cho TSII ---
        st_m = []
        st_px = []
        st_active = []
        for cx, cy in realtime_seats_px:
            st_px.append([cx, cy])
            if USE_IMPLICIT_SCALE:
                mx, my = scale_est.foot_position_m({'x1': cx, 'x2': cx, 'y2': cy})
            else:
                mx, my = px_to_m_homo(cx, cy, H)
            st_m.append([mx, my])
            st_active.append(True)

        t_m = None
        t_px = None
        if teacher_box:
            cx = (teacher_box['x1'] + teacher_box['x2']) / 2.0
            cy = teacher_box['y2']
            tw = max(teacher_box['x2'] - teacher_box['x1'], 1.0)
            th = teacher_box['y2'] - teacher_box['y1']
            if (th / tw) < 2.0:
                cy += th * 0.40  # Bù nếu bị che
            t_px = [cx, cy]
            if USE_IMPLICIT_SCALE:
                t_m = scale_est.foot_position_m({'x1': cx, 'x2': cx, 'y2': cy})
            else:
                t_m = px_to_m_homo(cx, cy, H)

        # --- Cập nhật TSII ---
        res = live_engine.update(t_m, t_px, st_m, st_px, st_active)

        # === HIỂN THỊ ===

        # Vẽ overlay lên frame
        display = frame.copy()
        display = draw_overlay(
            display, last_t_box, last_s_boxes,
            res.get('tsii_live', 0.0),
            sec_idx,
            res.get('d_nearest', 0.0)
        )
        display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        st_frame.image(display_rgb, channels="RGB", use_container_width=True)

        # Render Live Stats
        tsii_val = res['tsii_live']
        t_info = f"({t_m[0]:+.2f}m, {t_m[1]:.2f}m)" if t_m else "Không phát hiện"
        recal_in = 5 - (sec_idx % 5)

        st_stats.markdown(f"""
        <div class='live-stats'>
            <h4 style='color: #00d2d3; margin-top: 0; text-transform: uppercase;'>📊 LIVE SCORE ({sec_idx}s)</h4>
            <div style='text-align: center; margin: 1rem 0; padding: 0.8rem; background: rgba(255,255,255,0.03); border-radius: 8px;'>
                <div style='font-size: 2.2rem; font-weight: 800; color: #00d2d3; margin: 0.2rem 0;'>{tsii_val:+.3f}</div>
            </div>
            <p>👨‍🏫 <b>Giáo viên:</b> <span style='color: {"#2ecc71" if t_m else "#ff4757"};'>{t_info}</span></p>
            <p>👥 <b>Học sinh YOLO:</b> <span style='color: #1e90ff;'>{len(student_boxes_tracked)} em</span>
               &nbsp;|&nbsp; <b>Chốt:</b> <span style='color: #a29bfe;'>{len(realtime_seats_px)} vị trí</span></p>
            <hr style='border-color: rgba(255,255,255,0.1);'>
            <p style='font-size:0.85rem; color:#8c8c9e;'>
                <span style='color:#ff9f43;'>■ I_dist</span> {res.get('avg_B_30s', 0.0):.3f}
                &nbsp;&nbsp;
                <span style='color:#0abde3;'>■ I_att</span> {res.get('avg_A_30s', 0.0):.3f}
            </p>
            <p style='font-size:0.75rem; color:#636e72;'>🔄 Re-cluster trong {recal_in}s</p>
        </div>
        """, unsafe_allow_html=True)

        hist_idist.append(res.get('avg_B_30s', 0.0))
        hist_iatt.append(res.get('avg_A_30s', 0.0))
        hist_tsii.append(res.get('tsii_live', 0.0))
        hist_ctau.append(res.get('C_tau', 0.0))

        chart_idist.line_chart(pd.DataFrame({'I_khoảng_cách': hist_idist}), color='#ff9f43')
        chart_iatt.line_chart(pd.DataFrame({'I_góc': hist_iatt}), color='#0abde3')
        chart_tsii.line_chart(pd.DataFrame({'TSII Live': hist_tsii}), color='#2ecc71')
        chart_penalty.line_chart(pd.DataFrame({'Phạt': hist_ctau}), color='#ee5253')

        # Bảng dữ liệu tọa độ
        if t_m is not None and st_m:
            table_rows = []
            for i, s_px in enumerate(st_px):
                sx_m, sy_m = st_m[i]
                d_i = res['distances_t'][i]
                theta_deg = res['angles_t'][i]
                I_goc = res['I_A_t'][i]
                B_i = res['I_B_t'][i]
                phi_i = res['phi_t'][i]

                table_rows.append({
                    "Học sinh": f"HS {i+1}",
                    "Tọa độ GV": f"({t_m[0]:.2f}m, {t_m[1]:.2f}m)",
                    "Tọa độ HS": f"({sx_m:.2f}m, {sy_m:.2f}m)",
                    "Khoảng cách": f"{d_i:.2f}m",
                    "Góc lệch": f"{theta_deg:.1f}°",
                    "I_góc": f"{I_goc:.3f}",
                    "I_khoảng_cách": f"{B_i:.3f}",
                    "Tương tác (φ)": f"{phi_i:.3f}"
                })
            df_sec = pd.DataFrame(table_rows)
            table_placeholder.dataframe(df_sec, hide_index=True, use_container_width=True)

        # Update Heatmap every 2 frames
        if frame_count % 2 == 0 and len(live_engine.teacher_m_history) > 0:
            try:
                from core.heatmap_generator import generate_heatmap_base64
                import base64
                hm_b64 = generate_heatmap_base64(
                    live_engine.teacher_m_history,
                    student_positions=live_engine.last_students_m
                )
                if hm_b64:
                    if hm_b64.startswith("data:image"):
                        hm_b64 = hm_b64.split(",", 1)[1]
                    heatmap_placeholder.image(base64.b64decode(hm_b64), use_container_width=True,
                                              caption=f"Màu đỏ: Vùng GV tương tác mạnh | Frame {frame_count}")
            except Exception as e:
                heatmap_placeholder.error(f"Lỗi render heatmap: {e}")
