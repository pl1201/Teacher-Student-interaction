import streamlit as st
import numpy as np

def resolve_session_data():
    has_data = False
    TSII_final = 0.0
    N = 9
    yolo_data = {}
    num_seconds = 0
    teacher_traj_px_arr = []
    teacher_trajectory = np.empty((0, 2))
    student_seats_px_arr = np.empty((0, N, 2))
    student_seats_m_arr = np.empty((0, N, 2))
    student_active_arr = np.empty((0, N), dtype=bool)
    tsii_history = []
    a_history = []
    b_history = []
    p_history = []
    c_history = []
    attn_weights = None
    spe_events_log = []
    realtime_logs = []
    student_approach_distances = [[] for _ in range(N)]
    spe_duration = [0.0] * N
    spe_confirmed = [False] * N

    if 'yolo_processed' in st.session_state and st.session_state['yolo_processed']:
        has_data = True
        yolo_data = st.session_state['yolo_data']
        N = yolo_data.get('N', N)
        teacher_traj_px_arr = yolo_data.get('teacher_traj_px', [])
        teacher_trajectory = yolo_data.get('teacher_traj_m', teacher_trajectory)
        student_seats_px_arr = yolo_data.get('student_seats_px', student_seats_px_arr)
        student_seats_m_arr = yolo_data.get('student_seats_m', student_seats_m_arr)
        student_active_arr = yolo_data.get('student_active', student_active_arr)
        num_seconds = yolo_data.get('num_seconds', 0)

        tsii_history = yolo_data.get('tsii_history', [])
        a_history = yolo_data.get('a_history', [])
        b_history = yolo_data.get('b_history', [])
        c_history = yolo_data.get('c_history', [])
        p_history = yolo_data.get('p_history', [])
        TSII_final = yolo_data.get('TSII_final', yolo_data.get('tsii_final', 0.0))
        attn_weights = yolo_data.get('attn_weights', None)
        spe_events_log = yolo_data.get('spe_events_log', yolo_data.get('spe_events', []))
        realtime_logs = yolo_data.get('realtime_logs', [])
        student_approach_distances = yolo_data.get('student_approach_distances', student_approach_distances)
        spe_duration = yolo_data.get('spe_duration', spe_duration)
        spe_confirmed = yolo_data.get('spe_confirmed', spe_confirmed)
        heatmap_b64 = yolo_data.get('heatmap_b64', "")
    else:
        heatmap_b64 = ""

    return {
        'has_data': has_data,
        'TSII_final': TSII_final,
        'N': N,
        'yolo_data': yolo_data,
        'num_seconds': num_seconds,
        'teacher_traj_px_arr': teacher_traj_px_arr,
        'teacher_trajectory': teacher_trajectory,
        'student_seats_px_arr': student_seats_px_arr,
        'student_seats_m_arr': student_seats_m_arr,
        'student_active_arr': student_active_arr,
        'tsii_history': tsii_history,
        'a_history': a_history,
        'b_history': b_history,
        'p_history': p_history,
        'c_history': c_history,
        'attn_weights': attn_weights,
        'spe_events_log': spe_events_log,
        'realtime_logs': realtime_logs,
        'student_approach_distances': student_approach_distances,
        'spe_duration': spe_duration,
        'spe_confirmed': spe_confirmed,
        'heatmap_b64': heatmap_b64
    }


