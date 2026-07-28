# -*- coding: utf-8 -*-
"""
live_camera.py
--------------
Pipeline xá»­ lÃ½ camera RTSP real-time:
  - YOLO + ByteTrack detection & tracking
  - Teacher ID Lock (Seat Map Subtraction + 5s grace period)
  - EMA smoothing tá»a Ä‘á»™ giÃ¡o viÃªn
  - TSII V3 live calculation (tÃ­nh má»—i giÃ¢y)
  - Overlay káº¿t quáº£ lÃªn frame OpenCV (30fps display, 1fps compute)
"""

import cv2
import math
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

# --- Import Core Package modules ---
from core.config import (
    DEFAULT_RTSP, DEFAULT_MODEL_PATH, CONF_THRESHOLD,
    DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA,
    EMA_ALPHA,
    SESSION_LOGS_DIR, SCREENSHOTS_DIR
)
from core.homography import px_to_m_homo, m_to_px_homo, H, H_inv, SEATS_PX
from core.tracker import load_yolo_model, detect_teacher_with_lock
from core.tsii_engine import TSIIEngine
from core.visualizer import draw_overlay

def main(rtsp_url: str, model_path: str, d_th: float, beta_val: float, alpha_val: float):
    # Load YOLO model
    model = load_yolo_model(model_path)
    if model is None:
        print(f"[ERROR] KhÃ´ng load Ä‘Æ°á»£c YOLO model: {model_path}")
        return

    # Connect to RTSP stream
    print(f"[INFO] Káº¿t ná»‘i camera RTSP: {rtsp_url}")
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print("[ERROR] KhÃ´ng thá»ƒ káº¿t ná»‘i camera RTSP. Kiá»ƒm tra láº¡i URL/máº¡ng.")
        return

    fps_cam = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(round(fps_cam)))
    print(f"[INFO] Camera FPS: {fps_cam:.1f}  |  TSII compute má»—i {frame_interval} frames")

    # Khá»Ÿi táº¡o bá»™ mÃ¡y tÃ­nh toÃ¡n TSII
    tsii_engine = TSIIEngine(
        num_students=9,
        d_threshold=d_th,
        beta=beta_val,
        alpha=alpha_val
    )

    # CÃ¡c biáº¿n theo dÃµi ID Lock giÃ¡o viÃªn
    teacher_probs = {}
    track_history = {}
    current_teacher_id = None
    teacher_last_seen_sec = -999.0

    frame_idx = 0
    sec_idx = 0
    
    last_teacher_box = None
    last_student_boxes = []
    
    seats_m = np.array([px_to_m_homo(s[0], s[1], H) for s in SEATS_PX], dtype=np.float32)

    session_start = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_log_path = SESSION_LOGS_DIR / f"live_{session_start}.json"
    out_log_path.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Báº¯t Ä‘áº§u stream. PhÃ­m: 'q'/ESC=ThoÃ¡t, 's'=Screenshot, 'r'=Reset")
    print("â”€" * 60)
    
    reconnect_attempts = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            reconnect_attempts += 1
            wait_time = min(30, 3 ** reconnect_attempts)
            print(f"[WARN] Máº¥t káº¿t ná»‘i camera. Thá»­ káº¿t ná»‘i láº¡i sau {wait_time}s... (Láº§n {reconnect_attempts})")
            cap.release()
            time.sleep(wait_time)
            cap = cv2.VideoCapture(rtsp_url)
            continue
            
        reconnect_attempts = 0

        # Compute TSII frame-by-frame each second
        if frame_idx % frame_interval == 0:
            try:
                results = model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                      tracker="bytetrack.yaml", verbose=False)
            except Exception:
                results = model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                      tracker="bytetrack.yaml", verbose=False, device="cpu")
            r = results[0]

            candidates = []
            if r.boxes is not None:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    tid = int(box.id[0].item()) if box.id is not None else None
                    candidates.append({
                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                        'conf': conf, 'cls': cls_id, 'track_id': tid
                    })

            # Teacher ID Lock
            def get_metric_coords(c):
                cx = (c['x1'] + c['x2']) / 2.0
                cy = c['y2']
                return px_to_m_homo(cx, cy, H)

            _frame_h = frame.shape[0] if frame is not None else 720
            teacher_box, student_boxes, current_teacher_id, teacher_last_seen_sec = detect_teacher_with_lock(
                candidates, sec_idx, teacher_probs, track_history, current_teacher_id, teacher_last_seen_sec,
                get_metric_coords, frame_height=_frame_h
            )
            last_teacher_box = teacher_box
            last_student_boxes = student_boxes

            # Format coordinates for TSII calculation
            t_m = None
            t_px = None
            if teacher_box:
                cx, cy = (teacher_box['x1'] + teacher_box['x2']) / 2.0, teacher_box['y2']
                t_px = (cx, cy)
                tx_m, ty_m = px_to_m_homo(cx, cy, H)
                t_m = (tx_m, ty_m)

            st_m = []
            st_px = []
            st_active = []
            for sb in student_boxes:
                sx, sy = (sb['x1'] + sb['x2']) / 2.0, sb['y2']
                st_px.append([sx, sy])
                st_m.append(px_to_m_homo(sx, sy, H))
                st_active.append(True)

            # Update TSII calculations
            res = tsii_engine.update(
                teacher_m=t_m,
                teacher_px=t_px,
                students_m=st_m,
                students_px=st_px,
                student_active=st_active
            )

            if sec_idx % 10 == 0 and sec_idx > 0:
                print(f"  [t={sec_idx:4d}s] TSII Live={res['tsii_live']:+.3f} | "
                      f"d_near={res['d_nearest']:.2f}m")

            sec_idx += 1

        # Draw overlay on display frame
        display = frame.copy()
        display = draw_overlay(
            display,
            last_teacher_box,
            last_student_boxes,
            tsii_live=tsii_engine.tsii_live,
            sec_idx=tsii_engine.sec_idx,
            d_nearest=tsii_engine.d_nearest
        )

        cv2.imshow("TSII V3 - Live Camera", display)

        # Hotkeys handler
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
            shot_path = SCREENSHOTS_DIR / f"shot_{datetime.now().strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(shot_path), display)
            print(f"[INFO] Screenshot saved to: {shot_path}")
        elif key == ord('r'):
            tsii_engine.reset()
            teacher_probs = {}
            track_history = {}
            current_teacher_id = None
            teacher_last_seen_sec = -999.0
            print("[INFO] Session has been reset.")

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    # Session completion summary
    summary = tsii_engine.finish_session()
    
    try:
        from core.heatmap_generator import generate_heatmap_base64
        heatmap_save_path = f"heatmap_live_{session_start}.png"
        _ = generate_heatmap_base64(
            tsii_engine.teacher_m_history,
            student_positions=tsii_engine.last_students_m,
            save_path=heatmap_save_path
        )
    except Exception as e:
        print(f"[Heatmap] Failed to generate/save final heatmap: {e}")

    log_data = {
        'session_start': session_start,
        'total_seconds': sec_idx,
        'tsii_final': float(summary['tsii_final']),
        'spe_events': summary['spe_events'],
        'realtime_logs': summary['realtime_logs'][-200:],
    }

    with open(out_log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"\n[INFO] Session log written to: {out_log_path}")
    print(f"[INFO] Result: TSII={summary['tsii_final']:+.3f}  t={sec_idx}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TSII V3 Live Camera Pipeline")
    parser.add_argument("--rtsp", default=DEFAULT_RTSP, help="RTSP URL camera")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="ÄÆ°á»ng dáº«n YOLO model .pt")
    parser.add_argument("--d_threshold", type=float, default=DEFAULT_D_THRESHOLD, help="NgÆ°á»¡ng cá»± ly tiáº¿p cáº­n gáº§n D")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Há»‡ sá»‘ suy giáº£m cá»± ly beta")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Há»‡ sá»‘ pháº¡t khoáº£ng trá»‘ng alpha")
    args = parser.parse_args()

    main(args.rtsp, args.model, args.d_threshold, args.beta, args.alpha)
