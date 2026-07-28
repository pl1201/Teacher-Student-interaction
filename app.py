import streamlit as st
import math
from ui.styles import apply_styles
from ui.components.data_loader import parse_all_session_jsons
from core.config import DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA, DEFAULT_LAMBDA, DEFAULT_GAMMA, DEFAULT_W, DEFAULT_EPSILON_PX, DEFAULT_K_TAU, DEFAULT_GAMMA_DECAY

st.set_page_config(page_title='TSII V3 Dashboard', page_icon='ðŸ“', layout='wide', initial_sidebar_state='expanded')
apply_styles()

embed_params = st.query_params
embedded_schedule_id = embed_params.get("schedule_id")
embedded_ai_session_id = embed_params.get("ai_session_id")
embedded_mode = embed_params.get("mode")
embedded_video_source = embed_params.get("video_source")

st.sidebar.markdown("<h2 style='color:#00d2d3;'>ðŸ“ PEDAGOGICAL DASHBOARD</h2>", unsafe_allow_html=True)
if embedded_schedule_id or embedded_ai_session_id:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Web Dashboard Context")
    if embedded_schedule_id:
        st.sidebar.caption(f"Schedule: {embedded_schedule_id}")
    if embedded_ai_session_id:
        st.sidebar.caption(f"AI session: {embedded_ai_session_id}")
    if embedded_mode:
        st.sidebar.caption(f"Mode: {embedded_mode}")
    if embedded_video_source:
        st.sidebar.caption(f"Video source: {embedded_video_source}")
st.sidebar.write("---")
app_mode_options = ['ðŸ“Š TSII V3 Evaluation Report', 'ðŸŽ¥ Real-time Analysis (Webcam)', 'ðŸ§ª TSII V3 Formula Sandbox', 'ðŸ”§ Test AI Service', 'ðŸ“– System Pipeline Guide']
embedded_realtime_mode = embedded_mode in {"live", "uploaded"} or bool(embedded_video_source)
app_mode = st.sidebar.selectbox(
    'ðŸ§­ Select App Mode:',
    app_mode_options,
    index=1 if embedded_realtime_mode else 0,
    disabled=embedded_realtime_mode,
)

_hide_params = app_mode in ['ðŸ§ª TSII V3 Formula Sandbox', 'ðŸ”§ Test AI Service']
if not _hide_params:
    st.sidebar.markdown("<h4 style='color:#ffa502;'>âš™ï¸ TSII V3 Pooled Parameters:</h4>", unsafe_allow_html=True)
    d_threshold = st.sidebar.slider('Close Interaction Distance Threshold D (m):', 1.0, 5.0, 3.5, 0.05)
    BETA = st.sidebar.slider('Distance Decay Coefficient (ð›½):', 0.3, 2.0, 0.7, 0.1)
    ALPHA = st.sidebar.slider('Gap Penalty Coefficient (ð›¼):', 0.0, 10.0, 2.0, 0.5)
    st.sidebar.markdown("<h4 style='color:#a29bfe;'>â±ï¸ Idle Penalty Parameters (LaTeX):</h4>", unsafe_allow_html=True)
    LAMBDA_VAL = st.sidebar.slider('Idle Penalty Growth Rate (lambda):', 0.05, 1.00, DEFAULT_LAMBDA, 0.05)
    GAMMA_VAL = DEFAULT_GAMMA
    W_VAL = st.sidebar.slider('Continuous Idle Window W (seconds):', 1.0, 20.0, DEFAULT_W, 0.5)
    EPSILON_PX = DEFAULT_EPSILON_PX
    K_TAU = DEFAULT_K_TAU
    GAMMA_DECAY = DEFAULT_GAMMA_DECAY
else:
    d_threshold = 3.5
    BETA = 0.7
    ALPHA = 2.0
    LAMBDA_VAL = DEFAULT_LAMBDA
    GAMMA_VAL = DEFAULT_GAMMA
    W_VAL = DEFAULT_W
    EPSILON_PX = DEFAULT_EPSILON_PX
    K_TAU = DEFAULT_K_TAU
    GAMMA_DECAY = DEFAULT_GAMMA_DECAY

if 'yolo_data' in st.session_state and st.session_state['yolo_data'] is not None:
    yd = st.session_state['yolo_data']
    st.sidebar.markdown("---")
    st.sidebar.markdown("<h3 style='color:#00d2d3;text-align:center;'>ðŸ“Œ CLASSROOM OVERVIEW</h3>", unsafe_allow_html=True)
    teacher_late_sec = yd.get('teacher_first_seen_sec', 0)
    late_status = '<span style="color:#2ecc71;font-weight:bold;">On Time</span>' if teacher_late_sec == 0 else f'<span style="color:#ff4757;font-weight:bold;">Entered at second {teacher_late_sec}</span>'
    st.sidebar.markdown(f"<div style='background: rgba(17,17,34,0.8); border: 1px dashed rgba(0,210,211,0.5); padding: 1rem; border-radius: 8px;'><p>ðŸ‘¥ <b>Max Attendance:</b> {yd.get('N', 'N/A')} students</p><p>ðŸ‘¨â€ðŸ« <b>Teacher:</b> {late_status}</p></div>", unsafe_allow_html=True)

if app_mode == 'ðŸŽ¥ Real-time Analysis (Webcam)':
    from ui.pages.page_live_camera import render_live_camera_page
    render_live_camera_page(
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
        embedded_source=embedded_video_source,
        embedded_autostart=bool(embedded_video_source),
    )
elif app_mode == 'ðŸ“– System Pipeline Guide':
    from ui.pages.page_guide import render_guide_page
    render_guide_page()
elif app_mode == 'ðŸ”§ Test AI Service':
    from ui.pages.page_test_api import render_test_api_page
    render_test_api_page(d_threshold, BETA, ALPHA, LAMBDA_VAL, GAMMA_VAL, W_VAL, EPSILON_PX, K_TAU, GAMMA_DECAY)
else:
    from ui.components.video_callbacks import make_streamlit_callbacks
    from ui.pages.page_offline_analysis import render_offline_analysis_page
    render_offline_analysis_page(app_mode, d_threshold, BETA, ALPHA, LAMBDA_VAL, GAMMA_VAL, W_VAL, EPSILON_PX, make_streamlit_callbacks, None)
    
    if app_mode == 'ðŸ§ª TSII V3 Formula Sandbox':
        from ui.pages.page_sandbox import render_sandbox_page
        render_sandbox_page()
    else:
        from ui.pages.page_dashboard import render_dashboard_page
        render_dashboard_page()
