import streamlit as st
import requests
import time
import pandas as pd
import base64
import streamlit.components.v1 as components

AI_URL = "http://localhost:8001"

def render_test_api_page(d_threshold, beta, alpha, lambda_val, gamma_val, w_val, epsilon_px, k_tau, gamma_decay):
    st.markdown("<h2 style='color:#00d2d3;'>🔧 Test AI Service (FastAPI)</h2>", unsafe_allow_html=True)
    st.write("This interface directly calls APIs from port 8001 (Microservice) to test the Data flow and Charts.")
    st.info("💡 Formula parameters on the left sidebar will be automatically loaded into the AI Service when clicking Start!")

    if 'api_session_id' not in st.session_state:
        st.session_state['api_session_id'] = None
    if 'api_is_running' not in st.session_state:
        st.session_state['api_is_running'] = False
    if 'api_final_report' not in st.session_state:
        st.session_state['api_final_report'] = None
    if 'api_last_heatmap' not in st.session_state:
        st.session_state['api_last_heatmap'] = None
    if 'api_last_stats' not in st.session_state:
        st.session_state['api_last_stats'] = {}

    # --- Kiểm tra kết nối AI Service ---
    try:
        ping = requests.get(f"{AI_URL}/health", timeout=1)
        ai_ok = ping.status_code == 200
    except Exception:
        ai_ok = False

    if not ai_ok:
        st.error("❌ AI Service (port 8001) is not running! Open terminal and type:")
        st.code("python -m uvicorn ai_service.main:app --port 8001 --reload", language="bash")
        return

    st.success("✅ AI Service is online (port 8001)")

    # --- Form nhập ---
    col1, col2 = st.columns([3, 1])
    with col1:
        rtsp_input = st.text_input("RTSP Path or Video File:", placeholder="Ex: C:\\PhungLinh\\Video\\test.mp4",
                                   disabled=st.session_state['api_is_running'])
    
    with col2:
        st.write(" ")
        st.write(" ")
        if not st.session_state['api_is_running']:
            if st.button("▶️ Start Session", use_container_width=True):
                try:
                    payload = {
                        "rtsp_url": rtsp_input if rtsp_input else "",
                        "d_threshold": d_threshold,
                        "beta": beta,
                        "alpha": alpha,
                        "lambda_val": lambda_val,
                        "gamma_val": gamma_val,
                        "w_val": w_val,
                        "epsilon_px": epsilon_px,
                        "k_tau": k_tau,
                        "gamma_decay": gamma_decay
                    }
                    res = requests.post(f"{AI_URL}/sessions/start", json=payload, timeout=10)
                    if res.status_code == 200:
                        st.session_state['api_session_id'] = res.json().get('session_id')
                        st.session_state['api_is_running'] = True
                        st.session_state['api_final_report'] = None
                        st.session_state['api_last_heatmap'] = None
                        st.session_state['api_last_stats'] = {}
                        st.rerun()
                    else:
                        st.error(f"Initialization error: {res.text}")
                except Exception as e:
                    st.error(f"Cannot connect to AI Service (8001): {e}")
        else:
            if st.button("⏹️ Stop & Get Report", use_container_width=True, type="primary"):
                try:
                    res = requests.delete(f"{AI_URL}/sessions/{st.session_state['api_session_id']}", timeout=15)
                    if res.status_code == 200:
                        st.session_state['api_final_report'] = res.json().get('report')
                        st.session_state['api_is_running'] = False
                        st.session_state['api_session_id'] = None
                        st.rerun()
                    elif res.status_code == 404:
                        st.warning("⚠️ Session was already cancelled (due to AI Service restart). Resetting state...")
                        st.session_state['api_is_running'] = False
                        st.session_state['api_session_id'] = None
                        st.session_state['api_final_report'] = None
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error(f"Error when stopping: {res.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")

    st.markdown("---")

    # --- Màn hình Live (Khi đang chạy) ---
    if st.session_state['api_is_running']:
        sid = st.session_state['api_session_id']

        # Lấy heatmap mới nhất từ AI Service (1 lần mỗi rerun)
        try:
            hm_res = requests.get(f"{AI_URL}/sessions/{sid}/heatmap", timeout=5)
            if hm_res.status_code == 200:
                b64 = hm_res.json().get('heatmap_base64', '')
                if b64 and len(b64) > 100:
                    if b64.startswith("data:image"):
                        b64 = b64.split(",", 1)[1]
                    st.session_state['api_last_heatmap'] = b64
        except Exception:
            pass

        # Lấy stats mới nhất
        try:
            stats_res = requests.get(f"{AI_URL}/sessions/{sid}/stats", timeout=5)
            if stats_res.status_code == 200:
                st.session_state['api_last_stats'] = stats_res.json()
        except Exception:
            pass

        # --- Hiển thị ---
        stats = st.session_state.get('api_last_stats', {})
        sec = stats.get('sec_idx', 0)
        tsii = stats.get('tsii_live', 0)
        tsii_cum = stats.get('tsii_cumulative', 0)

        st.success(f"🟢 Analyzing... (Session: `{sid}`) — Second: **{sec}** | TSII Live: **{tsii:.3f}** | Average: **{tsii_cum:.3f}**")

        c_video, c_heatmap = st.columns(2)
        
        with c_video:
            st.markdown("### 🎥 Live Camera (MJPEG Stream)")
            stream_url = f"{AI_URL}/sessions/{sid}/video_feed"
            components.html(
                f'<img src="{stream_url}" style="width:100%; border-radius:8px; border:2px solid #00d2d3;">',
                height=400
            )
        
        with c_heatmap:
            st.markdown("### 🔥 Live Heatmap (phi_t weighted interaction)")
            hm_b64 = st.session_state.get('api_last_heatmap')
            if hm_b64:
                try:
                    st.image(base64.b64decode(hm_b64), use_container_width=True,
                             caption="Heatmap: Red = high interaction | Yellow = student position")
                except Exception as e:
                    st.warning(f"Cannot display heatmap: {e}")
            else:
                st.info("⏳ Waiting for AI Service to process enough data to draw heatmap...")

        # Auto-refresh sau 3 giây (không dùng while loop)
        time.sleep(3)
        st.rerun()

    # --- Màn hình Report (Khi đã Stop) ---
    elif st.session_state['api_final_report'] is not None:
        rep = st.session_state['api_final_report']
        st.success("✅ Successfully stopped and retrieved Report!")
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Final TSII Score", f"{rep.get('tsii_final', 0):.3f}")
        c2.metric("% Interaction", f"{rep.get('interaction_time_pct', 0):.1f}%")
        c3.metric("CV Coefficient (Distribution)", f"{rep.get('distribution_cv', 0):.3f}")
        
        st.markdown("---")
        
        c_left, c_right = st.columns(2)
        
        with c_left:
            st.markdown("#### 🔥 Interaction Map (Heatmap 2.0)")
            hm_b64 = rep.get('heatmap_base64')
            if hm_b64:
                if hm_b64.startswith("data:image"):
                    hm_b64 = hm_b64.split(",", 1)[1]
                try:
                    st.image(base64.b64decode(hm_b64), use_container_width=True,
                             caption="End-of-session heatmap — Red: high interaction zone | Yellow dots: student desks")
                except Exception:
                    st.warning("Cannot decode heatmap.")
            else:
                st.warning("No Heatmap (teacher has not been tracked).")
                
            st.markdown("#### ⏳ Approach Time per Student")
            dwell_times = rep.get('student_dwell_times', [])
            if dwell_times:
                df_dwell = pd.DataFrame({
                    "Student": [f"Student {i+1}" for i in range(len(dwell_times))],
                    "Seconds": dwell_times
                }).set_index("Student")
                st.bar_chart(df_dwell, color="#2ecc71")
                
        with c_right:
            st.markdown("#### 📈 TSII Timeline")
            tsii_time = rep.get('tsii_timeline', [])
            if tsii_time:
                df_tsii = pd.DataFrame({"Seconds": range(len(tsii_time)), "TSII": tsii_time}).set_index("Seconds")
                st.line_chart(df_tsii, color="#3498db")
                
            st.markdown("#### 📏 Distance Timeline")
            dist_time = rep.get('distance_timeline', [])
            if dist_time:
                df_dist = pd.DataFrame({"Seconds": range(len(dist_time)), "Distance (m)": dist_time}).set_index("Seconds")
                st.line_chart(df_dist, color="#e67e22")

        with st.expander("📄 Raw JSON Data", expanded=False):
            st.json(rep)
