import streamlit as st
import numpy as np
import math
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import matplotlib.patches as patches
import cv2
from core.homography import px_to_m_homo, px_to_m_linear, m_to_px_homo, H, SEATS_PX
from core.config import (
    DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA,
    DEFAULT_LAMBDA, DEFAULT_GAMMA, DEFAULT_W
)
from core.data_resolver import resolve_session_data

def render_dashboard_page():
    d = resolve_session_data()
    has_data = d['has_data']
    num_seconds = d['num_seconds']
    
    if not has_data or num_seconds <= 1:
        st.warning("Insufficient valid analysis data (video must be longer than 1 second). Please upload a video and run the algorithm before viewing the dashboard.")
        return
        
    N = d['N']
    teacher_traj_px_arr = d['teacher_traj_px_arr']
    teacher_trajectory = d['teacher_trajectory']
    student_seats_px_arr = d['student_seats_px_arr']
    student_seats_m_arr = d['student_seats_m_arr']
    student_active_arr = d['student_active_arr']
    tsii_history = d['tsii_history']
    a_history = d['a_history']
    b_history = d['b_history']
    c_history = d['c_history']
    TSII_final = d['TSII_final']
    yolo_data = d['yolo_data']

    spe_events_log = d['spe_events_log']
    realtime_logs = d['realtime_logs']
    attn_weights = d['attn_weights']
    student_approach_distances = d['student_approach_distances']
    spe_duration = d['spe_duration']
    spe_confirmed = d['spe_confirmed']
    d_threshold = DEFAULT_D_THRESHOLD
    BETA = DEFAULT_BETA
    ALPHA = DEFAULT_ALPHA
    LAMBDA_VAL = DEFAULT_LAMBDA
    GAMMA_VAL = DEFAULT_GAMMA
    W_VAL = DEFAULT_W
    if TSII_final < 0.4:
        rating = "WEAK INTERACTION (Weak)"
        rating_color = "#ff4757"
    elif TSII_final <= 0.6:
        rating = "AVERAGE INTERACTION (Average)"
        rating_color = "#ffa502"
    else:
        rating = "STRONG / EXCELLENT INTERACTION (Strong/Excellent)"
        rating_color = "#2ecc71"

    st.markdown("<h1 class='main-title'>TSII V3 Pedagogical Interaction Analysis System</h1>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Spatio-Temporal Evaluation Tool & Real-time Classroom Perspective Homography Projection</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class='metric-container'>
        <div class='metric-card' style='border-top: 4px solid {rating_color};'>
            <div class='metric-label'>Overall TSII V3 Pooled Index - Scale [0, 1]</div>
            <div class='metric-value' style='color: {rating_color};'>{TSII_final:.3f}</div>
            <div class='metric-desc'>Rating: <b>{rating}</b><br><span style='font-size:0.78rem'>Weak &lt; 0.40 &nbsp;|&nbsp; Average 0.40-0.60 &nbsp;|&nbsp; Strong &gt; 0.60</span></div>
        </div>
        <div class='metric-card' style='border-top: 4px solid #1e90ff;'>
            <div class='metric-label'>Mean Instantaneous TSII</div>
            <div class='metric-value' style='color: #1e90ff;'>{np.mean(tsii_history) if len(tsii_history) else 0.0:.3f}</div>
            <div class='metric-desc'>Session average computed from instantaneous TSII values, not the EMA display curve.</div>
        </div>
        <div class='metric-card' style='border-top: 4px solid #9b59b6;'>
            <div class='metric-label'>Total Close Interaction Seconds (&Sigma;|T_i|)</div>
            <div class='metric-value' style='color: #9b59b6;'>{yolo_data.get('total_interact_count', sum(len(h) for h in yolo_data.get('phi_history', [[]]*N)))}</div>
            <div class='metric-desc'>Total seconds the teacher stood within &le; {d_threshold:.1f}m of each student<br><span style='font-size:0.78rem'>Higher = Teacher spends more time near students</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1.1, 0.9])
    with col1:
        st.markdown("<h3 style='color:#e2e2e9;'>Interaction Visualization on Real Camera Frame</h3>", unsafe_allow_html=True)
        max_sec = num_seconds - 1
        selected_second = st.slider("Navigate Class Time (Second t):", 0, max_sec, max_sec)

        tx_m, ty_m = teacher_trajectory[selected_second]
        student_seats_px_to_draw = student_seats_px_arr[selected_second]
        t_px_val = teacher_traj_px_arr[selected_second]
        tx_px, ty_px = t_px_val if t_px_val is not None else (640.0, 360.0)
        active_mask = student_active_arr[selected_second]
        student_seats_t_m = student_seats_m_arr[selected_second]

        selected_distances = [math.sqrt((tx_m-s[0])**2 + (ty_m-s[1])**2) for s in student_seats_t_m]
        d_near_sec = min(selected_distances)
        i_star_sec = selected_distances.index(d_near_sec)

        fig, ax = plt.subplots(figsize=(10, 7.5), facecolor='#0b0b14')
        ax.set_facecolor('#111122')

        img_file_frame = yolo_data['frame_paths'][selected_second] if selected_second < len(yolo_data['frame_paths']) else None
        if img_file_frame and os.path.exists(img_file_frame):
            img = cv2.imread(img_file_frame)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        else:
            rect = plt.Rectangle((0, 0), 1280, 720, fill=True, color='#1e1e2f')
            ax.add_patch(rect)
            ax.text(640, 360, "FRAME IMAGE NOT FOUND", color='#8c8c9e', fontsize=12, fontweight='bold', ha='center', va='center')

        det = yolo_data['raw_detections'][selected_second]
        teacher_shape_data = det.get('teacher')
        student_shapes_data = det.get('students', [])

        # Draw teacher bbox
        if teacher_shape_data:
            x1_t, y1_t = teacher_shape_data['x1'], teacher_shape_data['y1']
            x2_t, y2_t = teacher_shape_data['x2'], teacher_shape_data['y2']
            rect = patches.Rectangle((x1_t, y1_t), x2_t-x1_t, y2_t-y1_t, linewidth=2.5, edgecolor='#ff4757', facecolor='none', alpha=0.9, zorder=4)
            ax.add_patch(rect)
            teacher_label = f"Teacher ({tx_m:.2f}m, {ty_m:.2f}m)"
            if 'conf' in teacher_shape_data:
                teacher_label += f" [{teacher_shape_data['conf']:.0%}]"
            ax.text((x1_t+x2_t)/2, y1_t-12, teacher_label, color='#ff4757', fontsize=9.0, fontweight='bold', ha='center',
                    bbox=dict(boxstyle='round,pad=0.2', fc='#111122', ec='#ff4757', alpha=0.9, lw=1), zorder=6)

        # Draw student bboxes
        student_boxes_dict = {}
        for idx_dyn, s in enumerate(student_shapes_data):
            x1, y1, x2, y2 = s['x1'], s['y1'], s['x2'], s['y2']
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=1.5, edgecolor='#00d2d3', facecolor='none', alpha=0.7, zorder=3)
            ax.add_patch(rect)

            student_boxes_dict[idx_dyn] = (x1, y1, x2, y2)
            stu_label = f"Student {idx_dyn+1}"
            if 'conf' in s:
                stu_label += f" [{s['conf']:.0%}]"
            ax.text((x1+x2)/2, y1-10, stu_label, color='#00d2d3', fontsize=8.0, fontweight='bold', ha='center',
                    bbox=dict(boxstyle='round,pad=0.15', fc='#111122', ec='none', alpha=0.75), zorder=6)

        # No more target highlight or distance threshold constraints on figure
        ax.set_xlim(0, 1280)
        ax.set_ylim(720, 0)
        ax.axis('off')

        legend_patches = [
            patches.Patch(color='#ff4757', label='Teacher (Red BBox)'),
            patches.Patch(color='#00d2d3', label='Student (Cyan BBox)')
        ]
        ax.legend(handles=legend_patches, facecolor='#111122', edgecolor='#2c2c42', labelcolor='#e2e2e9', loc='lower right', fontsize=8.5)

        info_str = (
            f"Second: {selected_second:03d}s\n"
            f"Nearest Student: Student {i_star_sec+1 if i_star_sec != -1 else 'N/A'}\n"
            f"Nearest Student Distance: {d_near_sec:.2f}m\n"
            f"TSII Pooled: {tsii_history[selected_second]:.3f}"
        )
        ax.text(0.98, 0.96, info_str, color='#e2e2e9', fontsize=7.5, family='monospace', va='top', ha='right',
                transform=ax.transAxes, bbox=dict(boxstyle='round,pad=0.3', fc='#111122', ec='#2c2c42', alpha=0.85, lw=1))

        st.pyplot(fig)
        plt.close(fig)

        # Build and show dynamic coordinates & metrics table for the selected second
        table_rows = []
        tx_m, ty_m = teacher_trajectory[selected_second]
        for i in range(N):
            if student_active_arr[selected_second][i]:
                sx_m, sy_m = student_seats_m_arr[selected_second][i]
                d_i = math.sqrt((tx_m - sx_m)**2 + (ty_m - sy_m)**2)

                # TÃ­nh gÃ³c Î¸_i
                delta_y = sy_m - ty_m
                cos_val = max(-1.0, min(1.0, delta_y / max(d_i, 1e-6)))
                theta_deg = math.degrees(math.acos(cos_val))

                # TÃ­nh I_gÃ³c
                if theta_deg <= 135.0:
                    I_goc = 1.0 - (theta_deg / 135.0) ** 2
                else:
                    I_goc = 0.0

                # TÃ­nh B_i (Distance)
                B_i = math.exp(-BETA * d_i)

                # C_tau (Idle penalty at selected_second)
                C_tau_val = c_history[selected_second] if selected_second < len(c_history) else 0.0
                phi_raw = (I_goc + B_i) / 2.0 - C_tau_val
                phi_i = max(0.0, min(1.0, (phi_raw + 1.0) / 2.0))

                table_rows.append({
                    "Student": f"Student {i+1}",
                    "Teacher Coord. (X, Y)": f"({tx_m:.2f}m, {ty_m:.2f}m)" if tx_m != -999.0 else "N/A",
                    "Student Coord. (X, Y)": f"({sx_m:.2f}m, {sy_m:.2f}m)",
                    "Distance d (m)": f"{d_i:.2f}m",
                    "Bearing Angle θ (deg)": f"{theta_deg:.1f}°",
                    "I_angle (Attention)": f"{I_goc:.3f}",
                    "B_i (Distance)": f"{B_i:.3f}",
                    "Interaction φ": f"{phi_i:.3f}"
                })

        df_sec = pd.DataFrame(table_rows)
        st.markdown("<h4 style='color:#00d2d3; margin-top:1.5rem;'>Detailed Metrics Table for Second " + str(selected_second) + "s</h4>", unsafe_allow_html=True)
        st.dataframe(df_sec, width='stretch', hide_index=True)

    with col2:
        st.markdown("<h3 style='color:#e2e2e9;'>Overall Session TSII V3 Pooled Index Variation</h3>", unsafe_allow_html=True)
        fig_line, ax_line = plt.subplots(figsize=(9, 5.5), facecolor='#0b0b14')
        ax_line.set_facecolor('#111122')

        ticks = np.arange(len(tsii_history))
        ax_line.axhspan(0.60, 1.0, color='#2ed573', alpha=0.08, label='Strong')
        ax_line.axhspan(0.40, 0.60, color='#eccc68', alpha=0.05, label='Average')
        ax_line.axhspan(0.0, 0.40, color='#ff4757', alpha=0.08, label='Weak')

        ax_line.plot(ticks, tsii_history, color='#2ed573', linewidth=2.5, label='TSII Pooled V3', zorder=4)

        ax_line.axvline(selected_second, color='#ffa502', linestyle='-.', linewidth=1.5, label='Currently selected time')
        ax_line.axhline(0, color='#8c8c9e', linestyle='-.', alpha=0.4, linewidth=1)
        ax_line.set_xlim(0, len(tsii_history))
        ax_line.set_ylim(-0.05, 1.05)

        ax_line.set_xlabel("Time (Seconds)", color='#8c8c9e')
        ax_line.set_ylabel("TSII (Scale [0, 1])", color='#8c8c9e')
        ax_line.tick_params(colors='#8c8c9e')
        ax_line.grid(color='#2c2c42', linestyle=':', alpha=0.5)

        lines1, labels1 = ax_line.get_legend_handles_labels()
        ax_line.legend(lines1, labels1, facecolor='#111122', edgecolor='#2c2c42', labelcolor='#e2e2e9', loc='lower left', fontsize=9.0)

        st.pyplot(fig_line)
        plt.close(fig_line)

        # Real-time SPE log messages box
        st.markdown("<h4 style='color:#e2e2e9;'>Real-time Interaction Log</h4>", unsafe_allow_html=True)
        current_logs = [log for log in realtime_logs if int(log.split('[GiÃ¢y ')[1].split('s]')[0]) <= selected_second]
        log_content = "\n".join([f"<div class='log-entry'>{log}</div>" for log in current_logs[::-1]])

        st.markdown(f"""
        <div class='log-box'>
            {log_content if log_content else "<div class='log-entry' style='color:#8c8c9e;'>No interaction events have occurred yet...</div>"}
        </div>
        """, unsafe_allow_html=True)


    # --- TABS ANALYSIS SECTIONS ---
    st.write("---")
    st.markdown("<h3 style='color:#e2e2e9;'>Statistical Data & Detailed Analysis Table</h3>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Individual Student Interaction Metrics",
        "Statistical Table of Pedagogical Interaction Sessions",
        "Geometric Comparison (Linear vs Homography)",
        "Pedagogical Analysis & Recommendations",
        "Sandbox: Geometric & Tracking Testing",
        "Interaction Map (Heatmap)"
    ])

    with tab1:
        st.markdown("##### Detailed analysis table of Distance and Quality Interaction Time for each student")
        student_data = []
        for i in range(N):
            spe_status = "Covered (Interacted)" if spe_confirmed[i] else "Not covered"
            spe_time = f"{spe_duration[i]:.1f} seconds"
            avg_dist = f"{np.mean(student_approach_distances[i]):.2f} meters" if student_approach_distances[i] else "N/A"
            student_data.append({
                "Student": f"Student {i+1:02d}",
                "Interaction Status": spe_status,
                "Cumulative Interaction Duration": spe_time,
                "Average Approach Distance (m)": avg_dist
            })
        st.table(pd.DataFrame(student_data))

    with tab2:
        st.markdown("##### Log tracking all completed quality pedagogical interaction sessions (TTSP)")
        if len(spe_events_log) > 0:
            event_data = []
            for ev in spe_events_log:
                event_data.append({
                    "Student": f"Student {ev['student']+1:02d}",
                    "Start Second": f"{ev['start']:03d}s",
                    "End Second": f"{ev['end']:03d}s",
                    "Dwell Time Duration": f"{ev['duration']} seconds",
                    "Pedagogical Penalty Status": ev['status']
                })
            st.table(pd.DataFrame(event_data))
        else:
            st.info("No completed interaction session with at least 10 seconds of dwell time has been recorded.")

    with tab3:
        st.markdown("##### Comparison of geometric error between non-linear perspective projection (Homography) and linear scaling")
        comp_data = []
        for t in range(min(10, num_seconds)):
            pos_px = teacher_traj_px_arr[t]
            if pos_px is None:
                comp_data.append({
                    "Time (Seconds)": f"{t:02d}s",
                    "Image Coordinates (Pixel)": "Not detected",
                    "Linear Coordinates (m)": "N/A",
                    "Homography Coordinates (m)": "N/A",
                    "Distance deviation error": "N/A"
                })
                continue
            lin_x, lin_y = px_to_m_linear(pos_px[0], pos_px[1])
            hom_x, hom_y = px_to_m_homo(pos_px[0], pos_px[1], H)
            error = math.sqrt((lin_x-hom_x)**2 + (lin_y-hom_y)**2)
            comp_data.append({
                "Time (Seconds)": f"{t:02d}s",
                "Image Coordinates (Pixel)": f"({pos_px[0]:.0f}px, {pos_px[1]:.0f}px)",
                "Linear Coordinates (m)": f"({lin_x:.2f}m, {lin_y:.2f}m)",
                "Homography Coordinates (m)": f"({hom_x:.2f}m, {hom_y:.2f}m)",
                "Distance deviation error": f"<span style='color:#ff4757; font-weight:bold;'>{error:.2f} meters</span>"
            })
        st.write(pd.DataFrame(comp_data).to_html(escape=False), unsafe_allow_html=True)
        st.write("")
        st.info("**Scientific conclusion:** Homography projection better recovers the teacher's actual floor-plane position, while linear scaling can introduce large perspective-related deviations.")

    with tab4:
        st.markdown("##### Recommendations for improving teaching quality based on TSII V3 Pooled index analysis")
        total_session_secs = num_seconds
        total_interact_count = yolo_data.get('total_interact_count', sum(len(h) for h in yolo_data.get('phi_history', [[]]*N)))
        interact_ratio = total_interact_count / (total_session_secs * N) if total_session_secs * N > 0 else 0.0

        recs = []
        if interact_ratio < 0.1:
            recs.append(f"**Recommendation on Approach Frequency:** The close interaction rate only reached **{interact_ratio:.1%}** (sum |T_i| = {total_interact_count}s / possible {total_session_secs * N}s). The teacher should move down the aisles more to increase time spent within {d_threshold:.1f}m of the students.")
        else:
            recs.append(f"**Recommendation on Approach Frequency:** The close interaction rate reached **{interact_ratio:.1%}**. The teacher moves dynamically, covering the classroom space well.")

        if TSII_final < 0.4:
            recs.append("**Overall Recommendation:** The teaching session had an **AVERAGE/WEAK** overall interaction quality. The teacher needs to actively move closer to students to improve the class coverage index.")
        else:
            recs.append("**Overall Recommendation:** The teaching session achieved a **STRONG/EXCELLENT** overall interaction quality. The teacher maintained highly scientific positioning and approach distances, ideally covering the classroom.")

        for r in recs:
            st.write(r)

    with tab5:
        from ui.pages.page_sandbox import render_sandbox_panel
        render_sandbox_panel(key_prefix="tab_")

    with tab6:
        st.markdown("##### Interaction Density Map (Cumulative Over Time)")
        heatmap_b64 = d.get('heatmap_b64', '')
        if heatmap_b64:
            import base64
            # Xá»­ lÃ½ base64 prefix náº¿u cÃ³
            if heatmap_b64.startswith("data:image"):
                heatmap_b64 = heatmap_b64.split(",", 1)[1]
            try:
                st.image(base64.b64decode(heatmap_b64), use_container_width=True,
                         caption="Red: high teacher interaction area | Yellow dots: student seats")
            except Exception as e:
                st.error(f"Heatmap display error: {e}")
        else:
            st.info("No Heatmap data available. Please re-run the analysis algorithm.")
