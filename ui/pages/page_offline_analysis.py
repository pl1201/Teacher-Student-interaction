import streamlit as st
import tempfile
import time
from pathlib import Path
from core.tracker import load_yolo_model
from core.video_processor import process_video
from core.config import YOLO_MODEL_PATH, VIDEO_SAMPLE_PATH

def render_offline_analysis_page(app_mode, d_threshold, BETA, ALPHA, LAMBDA_VAL, GAMMA_VAL, W_VAL, EPSILON_PX, make_streamlit_callbacks, table_placeholder):
    # --- VIDEO SUBMIT TRIGGER ---
    video_path_final = None
    conf_threshold = 0.5
    video_source = st.sidebar.radio("Video source:", ["Local path", "Upload file"])

    if video_source == "Upload file":
        uploaded_file = st.sidebar.file_uploader("Upload video:", type=['mp4', 'avi', 'mov'])
        if uploaded_file:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            tfile.close()
            video_path_final = tfile.name
    else:
        video_path_final = st.sidebar.text_input("Video path:", value=VIDEO_SAMPLE_PATH)

    conf_threshold = st.sidebar.slider("YOLO Confidence Threshold:", 0.1, 0.9, 0.5, 0.05)
    video_exists = video_path_final and Path(video_path_final).exists()

    if video_exists:
        process_btn = st.sidebar.button("🚀 Start Analysis", type="primary", use_container_width=True)
        if process_btn:
            model = load_yolo_model(YOLO_MODEL_PATH)
            if model is not None:
                st.markdown("<h1 class='main-title'>📐 Analyzing video in real-time...</h1>", unsafe_allow_html=True)
                st.markdown("<div class='subtitle'>YOLOv26 model is automatically detecting teachers and students.</div>", unsafe_allow_html=True)

                live_container = st.container()
                with live_container:
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.subheader("📺 YOLOv26 Detection Frame (Real-time)")
                        image_placeholder = st.empty()
                        st.markdown("<h4 style='color:#00d2d3; margin-top:1rem;'>📊 Detailed Metrics Table (Real-time)</h4>", unsafe_allow_html=True)
                        table_placeholder = st.empty()
                    with col2:
                        st.subheader("📊 Detection Data (Live)")
                        stats_placeholder = st.empty()
                        st.write("")
                        

                        st.subheader("📈 TSII Live Index Progression")
                        chart_placeholder = st.empty()
                        
                        # Hiển thị biểu đồ phân rã và Heatmap song song
                        st.markdown("<h4 style='color:#e2e2e9; font-size:14px'>📉 Index Breakdown & 🔥 Heatmap Map</h4>", unsafe_allow_html=True)
                        c_d, c_a, c_p = st.columns(3)
                        dist_placeholder = c_d.empty()
                        angle_placeholder = c_a.empty()
                        pen_placeholder = c_p.empty()
                        
                        st.write("")
                        heatmap_placeholder = st.empty()

                progress_bar = st.sidebar.progress(0, text="Initializing...")
                status_text = st.sidebar.empty()

                def progress_callback(sec_idx, expected_seconds):
                    progress_bar.progress(min(sec_idx / expected_seconds, 1.0),
                                         text=f"🔍 Analyzing frame {sec_idx}/{expected_seconds}...")

                render_callback = make_streamlit_callbacks(
                    image_placeholder, stats_placeholder, chart_placeholder,
                    (dist_placeholder, angle_placeholder, pen_placeholder),
                    d_threshold, BETA, ALPHA, LAMBDA_VAL, GAMMA_VAL, W_VAL, EPSILON_PX,
                    table_placeholder=table_placeholder,
                    heatmap_placeholder=heatmap_placeholder
                )

                result = process_video(
                    video_path=video_path_final,
                    yolo_model=model,
                    conf_threshold=conf_threshold,
                    d_threshold=d_threshold,
                    beta=BETA,
                    alpha=ALPHA,
                    epsilon_px=EPSILON_PX,
                    progress_callback=progress_callback,
                    frame_render_callback=render_callback,
                    app_mode=app_mode,
                    accumulate_points=(app_mode == "🛠️ Hiệu chuẩn Homography Tự động"),
                    lambda_val=LAMBDA_VAL,
                    gamma_val=GAMMA_VAL,
                    W=W_VAL
                )

                if result is not None:
                    st.session_state['yolo_data'] = result
                    st.session_state['yolo_processed'] = True
                    progress_bar.progress(1.0, text="✅ Completed!")
                    status_text.success(f"✅ Processed {result['num_seconds']} seconds, detected max {result['N']} students.")
                    time.sleep(2)
                    st.rerun()
                else:
                    progress_bar.empty()
                    status_text.error("❌ Cannot process video.")
            else:
                st.sidebar.error("⚠️ Cannot load YOLO model! Check model path.")
    elif video_path_final:
        st.sidebar.warning(f"⚠️ File does not exist: {video_path_final}")
