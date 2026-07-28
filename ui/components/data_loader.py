import streamlit as st
import json
import numpy as np
from pathlib import Path
from core.homography import px_to_m_homo, SEATS_PX

@st.cache_data
def parse_all_session_jsons(session_dir, H_mat):
    session_dir = Path(session_dir)
    teacher_traj_px = []
    
    for t in range(633):
        json_path = session_dir / f"{t:05d}.json"
        t_box = None
        if json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for shape in data.get('shapes', []):
                    if shape['label'] == 'teacher':
                        pts = shape['points']
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        t_box = ((min(xs) + max(xs)) / 2.0, max(ys))
                        break
            except Exception:
                pass
        teacher_traj_px.append(t_box)
        
    for t in range(633):
        if teacher_traj_px[t] is None:
            left = t - 1
            right = t + 1
            found = False
            while left >= 0 or right < 633:
                if left >= 0 and teacher_traj_px[left] is not None:
                    teacher_traj_px[t] = teacher_traj_px[left]
                    found = True
                    break
                if right < 633 and teacher_traj_px[right] is not None:
                    teacher_traj_px[t] = teacher_traj_px[right]
                    found = True
                    break
                left -= 1
                right += 1
            if not found:
                teacher_traj_px[t] = None
                
    teacher_traj_px = [t if t is not None else None for t in teacher_traj_px]
    
    teacher_traj_m = []
    for t in range(633):
        t_px = teacher_traj_px[t]
        if t_px is None:
            teacher_traj_m.append([-999.0, -999.0])
        else:
            tx_m, ty_m = px_to_m_homo(t_px[0], t_px[1], H_mat)
            teacher_traj_m.append([tx_m, ty_m])
    teacher_traj_m = np.array(teacher_traj_m, dtype=np.float32)
    
    student_seats_m_per_sec = []
    student_seats_px_per_sec = []
    student_active_per_sec = []
    
    seats_m = np.array([px_to_m_homo(s[0], s[1], H_mat) for s in SEATS_PX], dtype=np.float32)

    for t in range(633):
        json_path = session_dir / f"{t:05d}.json"
        active_m = seats_m.copy()
        active_px = SEATS_PX.copy()
        active_mask = np.zeros(9, dtype=bool)
        
        if json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for shape in data.get('shapes', []):
                    if shape['label'] == 'student':
                        pts = shape['points']
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        cx = (min(xs) + max(xs)) / 2.0
                        cy = max(ys)
                        
                        dists = np.linalg.norm(SEATS_PX - [cx, cy], axis=1)
                        closest_idx = np.argmin(dists)
                        if dists[closest_idx] < 180:
                            mx, my = px_to_m_homo(cx, cy, H_mat)
                            active_m[closest_idx] = [mx, my]
                            active_px[closest_idx] = [cx, cy]
                            active_mask[closest_idx] = True
            except Exception:
                pass
                
        student_seats_m_per_sec.append(active_m)
        student_seats_px_per_sec.append(active_px)
        student_active_per_sec.append(active_mask)
        
    return (
        teacher_traj_px,
        teacher_traj_m,
        np.array(student_seats_px_per_sec, dtype=np.float32),
        np.array(student_seats_m_per_sec, dtype=np.float32),
        np.array(student_active_per_sec, dtype=bool)
    )

