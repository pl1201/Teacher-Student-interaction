import streamlit as st
import pandas as pd
import math
import cv2
from core.tsii_engine import TSIIEngine
from core.homography import px_to_m_homo, H
from core.config import STUDENT_FOOT_K

def make_streamlit_callbacks(
    image_placeholder, stats_placeholder, chart_placeholder, extra_charts,
    d_th, beta, alpha, lambda_val, gamma_val, W, epsilon_px,
    table_placeholder=None, heatmap_placeholder=None
):
    live_engine = TSIIEngine(
        d_threshold=d_th,
        beta=beta,
        alpha=alpha,
        lambda_val=lambda_val,
        gamma_val=gamma_val,
        W=W,
        epsilon_px=epsilon_px
    )
    live_tsii_history = []
    live_A_history = []
    live_B_history = []
    live_C_history = []
    
    # State cho cơ chế Causal Holding (giữ vị trí cuối cùng nếu mất detect)
    state = {'last_t_box': None, 'lost_count': 0, 'max_lost_secs': 5}
    
    # Store dynamic teacher smooth positions and metrics
    def render_callback(sec_idx, expected_seconds, frame, teacher_box, student_boxes, current_teacher_id, has_stg):
        plotted = frame.copy()
        
        # --- Causal Holding Logic ---
        is_held = False
        if teacher_box is not None:
            state['last_t_box'] = teacher_box.copy()
            state['lost_count'] = 0
        else:
            if state['last_t_box'] is not None and state['lost_count'] < state['max_lost_secs']:
                teacher_box = state['last_t_box'].copy()
                state['lost_count'] += 1
                is_held = True
            else:
                state['last_t_box'] = None
        
        # Format detection objects for TSII Engine
        t_box_data = None
        t_px = None
        t_m = None
        if teacher_box:
            cx = (teacher_box['x1'] + teacher_box['x2']) / 2.0
            cy = teacher_box['y2']
            t_px = (cx, cy)
            tx_m, ty_m = px_to_m_homo(cx, cy, H)
            t_m = (tx_m, ty_m)
            
            # Draw teacher BBox
            t_box_color = (0, 165, 255) if is_held else (0, 200, 255) # Cam nhạt nếu Held, Vàng/Cyan nếu Live
            thickness = 3 if is_held else 6
            cv2.rectangle(plotted, (int(teacher_box['x1']), int(teacher_box['y1'])), (int(teacher_box['x2']), int(teacher_box['y2'])), t_box_color, thickness)
            t_label = f"Teacher: ({tx_m:+.2f}m, {ty_m:.2f}m)" + (" [Live Interpolation]" if is_held else "")
            (tw, th), _ = cv2.getTextSize(t_label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(plotted, (int(teacher_box['x1']), int(teacher_box['y1']) - 32), (int(teacher_box['x1']) + tw, int(teacher_box['y1'])), t_box_color, -1)
            cv2.putText(plotted, t_label, (int(teacher_box['x1']), int(teacher_box['y1']) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        st_px = []
        st_m = []
        st_active = []
        for i, s in enumerate(student_boxes):
            scx = (s['x1'] + s['x2']) / 2.0
            # Pseudo-foot Inference: kéo dài xuống dưới để ước lượng vị trí chân thực
            # y2 là mép cái bàn (không phải sàn), cộng thêm K * h_box để bù phần chân bị che
            h_box = s['y2'] - s['y1']
            scy = s['y2'] + STUDENT_FOOT_K * h_box  # Điểm chân ảo (Pseudo-foot)
            st_px.append([scx, scy])
            sx_m, sy_m = px_to_m_homo(scx, scy, H)
            st_m.append([sx_m, sy_m])
            st_active.append(True)
            
            # Uniform cyan coloring for all student boxes (no distance thresholding)
            box_color = (211, 210, 0)  # BGR for cyan
            bg_color = (160, 140, 0)
            cv2.rectangle(plotted, (int(s['x1']), int(s['y1'])), (int(s['x2']), int(s['y2'])), box_color, 4)
            s_label = f"Student {i+1}: ({sx_m:+.2f}m, {sy_m:.2f}m)"
            if t_m:
                d_ti = math.sqrt((t_m[0] - sx_m)**2 + (t_m[1] - sy_m)**2)
                s_label += f" | d_teacher: {d_ti:.2f}m"
            (sw, sh), _ = cv2.getTextSize(s_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(plotted, (int(s['x1']), int(s['y1']) - 25), (int(s['x1']) + sw, int(s['y1'])), bg_color, -1)
            cv2.putText(plotted, s_label, (int(s['x1']), int(s['y1']) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Update Live engine for charts updates
        res = live_engine.update(t_m, t_px, st_m, st_px, st_active)
        live_tsii_history.append(res["tsii_live"])
        # Dùng 30s moving average để nhất quán với TSII_30s được hiển thị (LaTeX §8.2)
        live_A_history.append(res["avg_A_30s"])   # I_chú_ý trung bình 30s
        live_B_history.append(res["avg_B_30s"])   # I_khoảng_cách trung bình 30s
        live_C_history.append(res["C_tau"])

        # Draw frame overlay
        plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
        h_f, w_f, _ = plotted_rgb.shape
        if w_f > 720:
            scale = 720.0 / w_f
            plotted_rgb = cv2.resize(plotted_rgb, (720, int(h_f * scale)))
        image_placeholder.image(plotted_rgb, channels="RGB", use_container_width=True)

        # Render Live stats HTML panel
        t_info_str = f"({t_m[0]:+.2f}m, {t_m[1]:.2f}m)" if t_m else "Not detected"
        stats_placeholder.markdown(f"""
<div style='background: rgba(17, 17, 34, 0.85); border: 1px solid rgba(44, 44, 66, 0.8); border-radius: 12px; padding: 1.2rem; box-shadow: 0 4px 20px rgba(0,0,0,0.3); font-family: "Outfit", "Inter", sans-serif;'>
    <h4 style='color: #00d2d3; margin-top: 0; font-size: 1.2rem; border-bottom: 1px solid #2c2c42; padding-bottom: 0.5rem; text-transform: uppercase;'>📊 LIVE INTERACTION ANALYSIS ({sec_idx}s)</h4>
    <div style='text-align: center; margin: 1rem 0; padding: 0.8rem; background: rgba(255,255,255,0.03); border-radius: 8px; border: 1px dashed rgba(255,255,255,0.1);'>
        <span style='font-size: 0.85rem; color: #8c8c9e; text-transform: uppercase; font-weight: 600;'>Live TSII Score</span>
        <div style='font-size: 2.2rem; font-weight: 800; color: #00d2d3; margin: 0.2rem 0;'>{res["tsii_live"]:+.3f}</div>
    </div>
    <div style='border-top: 1px solid #2c2c42; padding-top: 0.8rem;'>
        <p style='margin: 0.4rem 0; font-size: 0.95rem;'>👨‍🏫 <b>Teacher:</b> <span style='color: {"#2ecc71" if t_m else "#ff4757"}; font-weight: bold;'>{t_info_str}</span></p>
        <p style='margin: 0.4rem 0; font-size: 0.95rem;'>👥 <b>Students:</b> <span style='color: #1e90ff; font-weight: bold;'>{len(student_boxes)}</span></p>
        <p style='margin: 0.4rem 0; font-size: 0.95rem;'>⏱️ <b>Idle Penalty C(τ):</b> <span style='color: #ee5253; font-weight: bold;'>{res["C_tau"]:.3f}</span></p>
        <p style='margin: 0.4rem 0; font-size: 0.95rem;'>📐 <b>I_dist₊₊ (30s):</b> <span style='color: #ff9f43; font-weight: bold;'>{res["avg_B_30s"]:.3f}</span> &nbsp; 🎯 <b>I_att₊₊ (30s):</b> <span style='color: #0abde3; font-weight: bold;'>{res["avg_A_30s"]:.3f}</span></p>
    </div>
    <div style='margin-top: 0.8rem; font-size: 0.8rem; color: #8c8c9e; text-align: center;'>
        Progress: {sec_idx}/{expected_seconds}s ({min(100, int(sec_idx*100/expected_seconds))}%)
    </div>
</div>""", unsafe_allow_html=True)

        # Draw charts
        chart_placeholder.line_chart(pd.DataFrame(live_tsii_history, columns=['TSII Live (30s MA)']))
        if extra_charts:
            c_d, c_a, c_p = extra_charts
            c_d.line_chart(pd.DataFrame({'I_dist (30s avg)': live_B_history}), color='#ff9f43')
            c_a.line_chart(pd.DataFrame({'I_att (30s avg)': live_A_history}), color='#0abde3')
            c_p.line_chart(pd.DataFrame({'Idle Penalty': live_C_history}), color='#ee5253')

        # Render real-time table of student metrics
        if table_placeholder is not None and t_m is not None:
            table_rows = []
            for i, s_px in enumerate(st_px):
                sx_m, sy_m = st_m[i]
                d_i = math.sqrt((t_m[0] - sx_m)**2 + (t_m[1] - sy_m)**2)
                
                # Tính góc θ_i
                delta_y = sy_m - t_m[1]
                cos_val = max(-1.0, min(1.0, delta_y / max(d_i, 1e-6)))
                theta_deg = math.degrees(math.acos(cos_val))
                
                # Tính I_góc
                if theta_deg <= 135.0:
                    I_goc = 1.0 - (theta_deg / 135.0) ** 2
                else:
                    I_goc = 0.0
                    
                # Tính B_i (Cự ly)
                B_i = math.exp(-beta * d_i)
                
                # C_tau (Hình phạt đứng yên)
                C_tau_val = res.get("C_tau", 0.0)
                phi_raw = (I_goc + B_i) / 2.0 - C_tau_val
                phi_i = max(0.0, min(1.0, (phi_raw + 1.0) / 2.0))
                
                table_rows.append({
                    "Student": f"Student {i+1}",
                    "Teacher Coord. (X, Y)": f"({t_m[0]:.2f}m, {t_m[1]:.2f}m)",
                    "Student Coord. (X, Y)": f"({sx_m:.2f}m, {sy_m:.2f}m)",
                    "Distance d (m)": f"{d_i:.2f}m",
                    "Bearing Angle θ (deg)": f"{theta_deg:.1f}°",
                    "Attention Index": f"{I_goc:.3f}",
                    "Distance Index": f"{B_i:.3f}",
                    "Interaction φ": f"{phi_i:.3f}"
                })
                
            if table_rows:
                df_sec = pd.DataFrame(table_rows)
                table_placeholder.dataframe(df_sec, use_container_width=True, hide_index=True)

        # Render dynamic heatmap every 3 seconds to avoid lag
        if heatmap_placeholder is not None and len(live_engine.teacher_m_history) > 0 and sec_idx % 3 == 0:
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
                                              caption=f"Red: high teacher interaction area | Updated at {sec_idx}s")
            except Exception as e:
                heatmap_placeholder.error(f"Live heatmap rendering error: {e}")

    return render_callback

