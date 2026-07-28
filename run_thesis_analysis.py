# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════╗
║  TSII Thesis Analysis — Nhóm 2 + Nhóm 3 Combined Script   ║
║  Nhóm 2: Phân tích TSII theo Session                       ║
║  Nhóm 3: So sánh TSII với Baseline đơn giản                ║
╚══════════════════════════════════════════════════════════════╝

Usage:
    python run_thesis_analysis.py                         # Phân tích video mặc định
    python run_thesis_analysis.py --video path/to/vid.mp4 # Chỉ định video
    python run_thesis_analysis.py --video-dir ./videos/   # Quét thư mục video
"""
import os
import sys
import json
import math
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from scipy import stats

# --- Setup project path ---
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    YOLO_MODEL_PATH, DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA,
    DEFAULT_LAMBDA, DEFAULT_GAMMA, DEFAULT_W, DEFAULT_K_TAU,
    DEFAULT_GAMMA_DECAY, DEFAULT_EPSILON_PX
)
from core.tracker import load_yolo_model
from core.video_processor import process_video
from core.heatmap_generator import generate_heatmap_base64

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "thesis_results"
FIGURE_DPI = 150

# Style nhất quán cho tất cả biểu đồ
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.facecolor': '#FFFFFF',
    'axes.facecolor': '#FAFAFA',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# Bảng màu
C_TSII = '#2563EB'       # xanh dương đậm
C_DISTANCE = '#10B981'   # xanh lá
C_ATTENTION = '#F59E0B'  # vàng cam
C_IDLE = '#EF4444'       # đỏ
C_BASELINE = ['#6366F1', '#EC4899', '#14B8A6', '#F97316', '#8B5CF6']


def format_duration(seconds):
    """Chuyển giây thành chuỗi 'Xm Ys'."""
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"


# ═════════════════════════════════════════════════════════════
# NHÓM 2: PHÂN TÍCH TSII THEO SESSION
# ═════════════════════════════════════════════════════════════

def compute_session_metrics(result, session_name="S01"):
    """Tính toàn bộ metrics cho 1 session từ result dict của process_video()."""
    ts = result.get('timeseries', [])
    if not ts:
        return None
    
    # Trích xuất arrays
    tsii_scores = np.array([r['tsii_score'] for r in ts])
    distance_idx = np.array([r['distance_index'] for r in ts])
    attention_idx = np.array([r['attention_index'] for r in ts])
    idle_penalty = np.array([r['idle_penalty'] for r in ts])
    d_nearest_arr = np.array([r.get('d_nearest', None) for r in ts], dtype=object)
    
    # Lọc d_nearest hợp lệ (không None)
    d_nearest_valid = np.array([d for d in d_nearest_arr if d is not None], dtype=float)
    
    # Tính % thời gian tương tác (teacher gần ít nhất 1 student trong d_threshold)
    interact_secs = sum(1 for d in d_nearest_valid if d <= DEFAULT_D_THRESHOLD)
    interaction_time_pct = (interact_secs / len(ts) * 100.0) if len(ts) > 0 else 0.0
    
    # Số students max
    student_counts = [r.get('student_count', 0) for r in ts]
    max_students = max(student_counts) if student_counts else 0
    
    # Đếm gap tương tác (khoảng thời gian > 60s liên tục mà TSII < 0.3)
    n_gap = 0
    gap_counter = 0
    for s in tsii_scores:
        if s < 0.3:
            gap_counter += 1
        else:
            if gap_counter >= 60:
                n_gap += 1
            gap_counter = 0
    if gap_counter >= 60:
        n_gap += 1
    
    metrics = {
        'Session': session_name,
        'Duration': format_duration(len(ts)),
        'Duration_sec': len(ts),
        'Students': max_students,
        'TSII_final': round(result.get('tsii_final', np.mean(tsii_scores)), 4),
        'TSII_mean': round(float(np.mean(tsii_scores)), 4),
        'TSII_std': round(float(np.std(tsii_scores)), 4),
        'I_distance_mean': round(float(np.mean(distance_idx)), 4),
        'I_attention_mean': round(float(np.mean(attention_idx)), 4),
        'C_tau_mean': round(float(np.mean(idle_penalty)), 4),
        'interaction_time_pct': round(interaction_time_pct, 2),
        'n_gap': n_gap,
        'distribution_cv': round(result.get('distribution_cv', 0.0), 4) if 'distribution_cv' in result else 0.0,
        'd_nearest_mean': round(float(np.mean(d_nearest_valid)), 4) if len(d_nearest_valid) > 0 else None,
    }
    return metrics


def plot_tsii_timeline(ts, session_name, out_dir):
    """Hình 1: TSII timeline (EMA smoothed)."""
    fig, ax = plt.subplots(figsize=(12, 4))
    
    seconds = [r['timestamp_sec'] for r in ts]
    tsii_ema = [r['tsii_ema'] for r in ts]
    tsii_raw = [r['tsii_score'] for r in ts]
    
    ax.fill_between(seconds, tsii_raw, alpha=0.15, color=C_TSII, label='TSII tức thời')
    ax.plot(seconds, tsii_ema, color=C_TSII, linewidth=1.5, label='TSII (EMA 30s)')
    
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, label='Ngưỡng trung bình')
    ax.set_xlabel('Thời gian (giây)')
    ax.set_ylabel('TSII Score')
    ax.set_title(f'TSII Timeline — {session_name}')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    path = out_dir / f'{session_name}_tsii_timeline.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


def plot_component_timeline(ts, session_name, out_dir):
    """Hình 2: Component timeline — Distance, Attention, Idle Penalty."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    
    seconds = [r['timestamp_sec'] for r in ts]
    distance_idx = [r['distance_index'] for r in ts]
    attention_idx = [r['attention_index'] for r in ts]
    idle_penalty = [r['idle_penalty'] for r in ts]
    
    # Distance
    axes[0].fill_between(seconds, distance_idx, alpha=0.3, color=C_DISTANCE)
    axes[0].plot(seconds, distance_idx, color=C_DISTANCE, linewidth=1)
    axes[0].set_ylabel('I_distance')
    axes[0].set_title(f'Component Timeline — {session_name}')
    axes[0].set_ylim(-0.05, 1.05)
    
    # Attention
    axes[1].fill_between(seconds, attention_idx, alpha=0.3, color=C_ATTENTION)
    axes[1].plot(seconds, attention_idx, color=C_ATTENTION, linewidth=1)
    axes[1].set_ylabel('I_attention')
    axes[1].set_ylim(-0.05, 1.05)
    
    # Idle Penalty
    axes[2].fill_between(seconds, idle_penalty, alpha=0.3, color=C_IDLE)
    axes[2].plot(seconds, idle_penalty, color=C_IDLE, linewidth=1)
    axes[2].set_ylabel('C_tau (Idle)')
    axes[2].set_xlabel('Thời gian (giây)')
    axes[2].set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    path = out_dir / f'{session_name}_component_timeline.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


def plot_heatmap(result, session_name, out_dir):
    """Hình 3: Heatmap giáo viên (decode từ base64)."""
    import base64
    heatmap_b64 = result.get('heatmap_b64', '')
    if not heatmap_b64:
        # Thử sinh lại
        try:
            heatmap_b64 = generate_heatmap_base64(
                result.get('teacher_m_history', []),
                student_positions=result.get('last_students_m', [])
            )
        except Exception:
            pass
    
    if heatmap_b64 and heatmap_b64.startswith('data:image/png;base64,'):
        img_data = base64.b64decode(heatmap_b64.split(',')[1])
        path = out_dir / f'{session_name}_heatmap.png'
        with open(path, 'wb') as f:
            f.write(img_data)
        print(f"  ✅ Saved: {path.name}")
        return path
    else:
        print(f"  ⚠️ Không thể sinh heatmap cho {session_name}")
        return None


def plot_dwell_time_bar(result, session_name, out_dir):
    """Hình 5: Bar chart dwell time theo sinh viên."""
    # Lấy từ finish_session hoặc tính từ spe_events
    spe_events = result.get('spe_events', [])
    N = result.get('N', 1)
    
    dwell_per_student = [0.0] * N
    for e in spe_events:
        s = e.get('student', 0)
        if 0 <= s < N:
            dwell_per_student[s] += e.get('duration', 0)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(N)
    colors = [C_TSII if d > 0 else '#D1D5DB' for d in dwell_per_student]
    bars = ax.bar(x, dwell_per_student, color=colors, edgecolor='white', linewidth=0.5)
    
    # Thêm label trên mỗi bar
    for bar, val in zip(bars, dwell_per_student):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{val:.0f}s', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Sinh viên (ID)')
    ax.set_ylabel('Thời gian tương tác gần (giây)')
    ax.set_title(f'Dwell Time theo Sinh viên — {session_name}')
    ax.set_xticks(x)
    ax.set_xticklabels([f'S{i+1}' for i in x], fontsize=8)
    
    plt.tight_layout()
    path = out_dir / f'{session_name}_dwell_time.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


def plot_boxplot_sessions(all_session_data, out_dir):
    """Hình 4: Boxplot TSII giữa các session."""
    if len(all_session_data) < 1:
        return None
    
    fig, ax = plt.subplots(figsize=(max(6, len(all_session_data) * 1.5), 5))
    
    data = []
    labels = []
    for name, result in all_session_data.items():
        ts = result.get('timeseries', [])
        scores = [r['tsii_score'] for r in ts]
        data.append(scores)
        labels.append(name)
    
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=True,
                     medianprops=dict(color='white', linewidth=2))
    
    colors_box = plt.cm.Blues(np.linspace(0.3, 0.8, len(data)))
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('TSII Score')
    ax.set_title('So sánh phân phối TSII giữa các Session')
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    path = out_dir / 'boxplot_sessions.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


# ═════════════════════════════════════════════════════════════
# NHÓM 3: SO SÁNH TSII VỚI BASELINE
# ═════════════════════════════════════════════════════════════

def compute_baselines(result):
    """Tính 5 baseline scores từ result dict, trả về dict {name: array_per_second}."""
    ts = result.get('timeseries', [])
    n_sec = len(ts)
    beta = DEFAULT_BETA
    
    baselines = {}
    
    # 1. Distance-only: mean(exp(-β * d_i)) — chính là distance_index
    baselines['Distance-only'] = np.array([r['distance_index'] for r in ts])
    
    # 2. Nearest-distance: exp(-β * d_nearest)
    nearest_scores = []
    for r in ts:
        d = r.get('d_nearest', None)
        if d is not None:
            nearest_scores.append(math.exp(-beta * d))
        else:
            nearest_scores.append(0.0)
    baselines['Nearest-distance'] = np.array(nearest_scores)
    
    # 3. Proxemic-zone score (Hall zones)
    proxemic_scores = []
    for r in ts:
        d = r.get('d_nearest', None)
        if d is None:
            proxemic_scores.append(0.0)
        elif d <= 0.45:
            proxemic_scores.append(1.0)    # Intimate
        elif d <= 1.2:
            proxemic_scores.append(0.75)   # Personal
        elif d <= 3.6:
            proxemic_scores.append(0.5)    # Social
        else:
            proxemic_scores.append(0.25)   # Public
    baselines['Proxemic-zone'] = np.array(proxemic_scores)
    
    # 4. Mobility-only: 1 - C_tau
    baselines['Mobility-only'] = np.array([1.0 - r['idle_penalty'] for r in ts])
    
    # 5. Front-zone ratio: Binary score, 1 nếu teacher ở vùng student (y > threshold), 0 nếu ở bục giảng
    # Xác định front zone: lấy median Y của tất cả frame có teacher
    teacher_ys = [r['teacher_y'] for r in ts if r.get('teacher_y') is not None]
    if teacher_ys:
        y_median = np.median(teacher_ys)
        y_range = max(teacher_ys) - min(teacher_ys)
        # Front zone = phần 30% Y thấp nhất (gần bục giảng)
        y_threshold = min(teacher_ys) + 0.3 * y_range if y_range > 0 else y_median
    else:
        y_threshold = 0
    
    front_zone_scores = []
    for r in ts:
        ty = r.get('teacher_y')
        if ty is not None and ty > y_threshold:
            front_zone_scores.append(1.0)  # Ở vùng student
        else:
            front_zone_scores.append(0.0)  # Ở bục giảng / front zone
    baselines['Front-zone ratio'] = np.array(front_zone_scores)
    
    return baselines


def compute_baseline_comparison_table(result, baselines):
    """Tạo bảng so sánh đặc tính giữa TSII và các baseline."""
    ts = result.get('timeseries', [])
    tsii_scores = np.array([r['tsii_score'] for r in ts])
    
    rows = []
    
    # TSII full
    rows.append({
        'Method': 'TSII (full)',
        'Distance': '✅',
        'Direction': '✅',
        'Idle': '✅',
        'Multi-student': '✅',
        'Score_mean': round(float(np.mean(tsii_scores)), 4),
        'Score_std': round(float(np.std(tsii_scores)), 4),
        'Correlation': 1.0,
    })
    
    for name, scores in baselines.items():
        # Tính correlation với TSII
        if len(tsii_scores) > 2 and np.std(scores) > 0:
            r_val, p_val = stats.pearsonr(tsii_scores, scores)
        else:
            r_val, p_val = 0.0, 1.0
        
        # Đặc tính
        has_distance = name in ['Distance-only', 'Nearest-distance', 'Proxemic-zone']
        has_direction = False  # Không baseline nào có direction
        has_idle = name == 'Mobility-only'
        has_multi = name == 'Distance-only'  # Chỉ distance-only tính trên tất cả SV
        
        rows.append({
            'Method': name,
            'Distance': '✅' if has_distance else '❌',
            'Direction': '✅' if has_direction else '❌',
            'Idle': '✅' if has_idle else '❌',
            'Multi-student': '✅' if has_multi else '❌',
            'Score_mean': round(float(np.mean(scores)), 4),
            'Score_std': round(float(np.std(scores)), 4),
            'Correlation': round(r_val, 4),
        })
    
    return pd.DataFrame(rows)


def plot_baseline_timeline(ts, baselines, session_name, out_dir):
    """Hình: Timeline overlay TSII + tất cả baseline."""
    fig, ax = plt.subplots(figsize=(14, 5))
    
    seconds = [r['timestamp_sec'] for r in ts]
    tsii_scores = [r['tsii_score'] for r in ts]
    
    # Vẽ TSII nổi bật nhất
    ax.plot(seconds, tsii_scores, color=C_TSII, linewidth=2, label='TSII (full)', zorder=10)
    
    # Vẽ baselines mờ hơn
    for idx, (name, scores) in enumerate(baselines.items()):
        ax.plot(seconds, scores, color=C_BASELINE[idx % len(C_BASELINE)],
                linewidth=1, alpha=0.7, linestyle='--', label=name)
    
    ax.set_xlabel('Thời gian (giây)')
    ax.set_ylabel('Score')
    ax.set_title(f'TSII vs. Baselines — {session_name}')
    ax.set_ylim(-0.05, 1.15)
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    
    plt.tight_layout()
    path = out_dir / f'{session_name}_baseline_timeline.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


def plot_scatter_baselines(ts, baselines, session_name, out_dir):
    """Hình: Scatter plots TSII vs từng baseline + Pearson r."""
    n_baselines = len(baselines)
    fig, axes = plt.subplots(1, n_baselines, figsize=(4 * n_baselines, 4))
    if n_baselines == 1:
        axes = [axes]
    
    tsii_scores = np.array([r['tsii_score'] for r in ts])
    
    for idx, (name, scores) in enumerate(baselines.items()):
        ax = axes[idx]
        ax.scatter(scores, tsii_scores, alpha=0.15, s=8, color=C_BASELINE[idx % len(C_BASELINE)])
        
        # Đường hồi quy
        if np.std(scores) > 0:
            r_val, _ = stats.pearsonr(tsii_scores, scores)
            z = np.polyfit(scores, tsii_scores, 1)
            p = np.poly1d(z)
            x_line = np.linspace(scores.min(), scores.max(), 100)
            ax.plot(x_line, p(x_line), color='red', linewidth=1, alpha=0.8)
            ax.set_title(f'{name}\nr = {r_val:.3f}', fontsize=10)
        else:
            ax.set_title(f'{name}\nr = N/A', fontsize=10)
        
        ax.set_xlabel(name, fontsize=8)
        ax.set_ylabel('TSII' if idx == 0 else '', fontsize=8)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
    
    plt.suptitle(f'Correlation: TSII vs. Baselines — {session_name}', fontsize=12, y=1.02)
    plt.tight_layout()
    path = out_dir / f'{session_name}_scatter_baselines.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


def plot_radar_comparison(comparison_df, session_name, out_dir):
    """Hình: Radar chart so sánh khả năng các method."""
    capabilities = ['Distance', 'Direction', 'Idle', 'Multi-student']
    
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    
    angles = np.linspace(0, 2 * np.pi, len(capabilities), endpoint=False).tolist()
    angles += angles[:1]  # Đóng vòng
    
    for idx, (_, row) in enumerate(comparison_df.iterrows()):
        values = [1 if row[c] == '✅' else 0 for c in capabilities]
        values += values[:1]  # Đóng vòng
        
        color = C_TSII if row['Method'] == 'TSII (full)' else C_BASELINE[idx - 1] if idx > 0 else C_BASELINE[0]
        linewidth = 2.5 if row['Method'] == 'TSII (full)' else 1.2
        alpha = 0.25 if row['Method'] == 'TSII (full)' else 0.1
        
        ax.plot(angles, values, color=color, linewidth=linewidth, label=row['Method'])
        ax.fill(angles, values, color=color, alpha=alpha)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(capabilities, fontsize=10)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(['0', '0.5', '1.0'], fontsize=8)
    ax.set_title(f'Feature Coverage — {session_name}', pad=20)
    ax.legend(loc='lower right', bbox_to_anchor=(1.3, 0), fontsize=8)
    
    plt.tight_layout()
    path = out_dir / f'{session_name}_radar.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


def plot_correlation_heatmap(ts, baselines, session_name, out_dir):
    """Hình: Correlation matrix heatmap."""
    tsii_scores = np.array([r['tsii_score'] for r in ts])
    
    all_methods = {'TSII': tsii_scores}
    all_methods.update(baselines)
    
    names = list(all_methods.keys())
    n = len(names)
    corr_matrix = np.zeros((n, n))
    
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if np.std(all_methods[ni]) > 0 and np.std(all_methods[nj]) > 0:
                corr_matrix[i, j], _ = stats.pearsonr(all_methods[ni], all_methods[nj])
            else:
                corr_matrix[i, j] = 0.0
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    cmap = plt.cm.RdYlBu_r
    im = ax.imshow(corr_matrix, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
    
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    
    # Annotate
    for i in range(n):
        for j in range(n):
            text_color = 'white' if abs(corr_matrix[i, j]) > 0.6 else 'black'
            ax.text(j, i, f'{corr_matrix[i, j]:.2f}', ha='center', va='center',
                    color=text_color, fontsize=10, fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Pearson r', shrink=0.8)
    ax.set_title(f'Correlation Matrix — {session_name}')
    
    plt.tight_layout()
    path = out_dir / f'{session_name}_correlation_heatmap.png'
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {path.name}")
    return path


# ═════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════

def process_single_session(video_path, session_name, yolo_model, out_dir):
    """Xử lý 1 video: chạy process_video → Nhóm 2 + Nhóm 3."""
    print(f"\n{'='*60}")
    print(f"  🎬 Processing: {session_name}")
    print(f"  📁 File: {video_path}")
    print(f"{'='*60}")
    
    # 1. Chạy YOLO + TSII Engine
    print("\n  ⏳ Bước 1/3: Chạy YOLO Detection + TSII Engine...")
    
    def progress_cb(sec, total):
        if sec % 30 == 0 or sec == total - 1:
            pct = sec / max(total, 1) * 100
            print(f"    [{pct:5.1f}%] Giây {sec}/{total}")
    
    result = process_video(
        video_path=str(video_path),
        yolo_model=yolo_model,
        progress_callback=progress_cb,
    )
    
    if result is None:
        print(f"  ❌ Lỗi xử lý video: {video_path}")
        return None, None
    
    ts = result.get('timeseries', [])
    print(f"  ✅ Hoàn tất! {len(ts)} giây dữ liệu, {result.get('N', 0)} sinh viên")
    
    # Bổ sung thêm fields từ TSIIEngine nếu chưa có
    # (process_video đã gọi finish_session và trả về các fields cần thiết)
    
    # 2. NHÓM 2: Tính metrics + sinh hình
    print(f"\n  📊 Bước 2/3: Nhóm 2 — Phân tích TSII theo Session...")
    metrics = compute_session_metrics(result, session_name)
    
    if metrics:
        print(f"    TSII_final  = {metrics['TSII_final']}")
        print(f"    TSII_mean   = {metrics['TSII_mean']}")
        print(f"    TSII_std    = {metrics['TSII_std']}")
        print(f"    Distance    = {metrics['I_distance_mean']}")
        print(f"    Attention   = {metrics['I_attention_mean']}")
        print(f"    Idle Penalty= {metrics['C_tau_mean']}")
        print(f"    Interact %  = {metrics['interaction_time_pct']}%")
    
    # Sinh hình Nhóm 2
    plot_tsii_timeline(ts, session_name, out_dir)
    plot_component_timeline(ts, session_name, out_dir)
    plot_heatmap(result, session_name, out_dir)
    plot_dwell_time_bar(result, session_name, out_dir)
    
    # 3. NHÓM 3: So sánh Baseline
    print(f"\n  🔬 Bước 3/3: Nhóm 3 — So sánh TSII với Baseline...")
    baselines = compute_baselines(result)
    comparison_df = compute_baseline_comparison_table(result, baselines)
    
    print(f"\n{comparison_df.to_string(index=False)}\n")
    
    # Sinh hình Nhóm 3
    plot_baseline_timeline(ts, baselines, session_name, out_dir)
    plot_scatter_baselines(ts, baselines, session_name, out_dir)
    plot_radar_comparison(comparison_df, session_name, out_dir)
    plot_correlation_heatmap(ts, baselines, session_name, out_dir)
    
    # Lưu comparison table
    csv_path = out_dir / f'{session_name}_baseline_comparison.csv'
    comparison_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  ✅ Saved: {csv_path.name}")
    
    # Lưu timeseries JSON (để có thể tái phân tích không cần chạy lại video)
    json_path = out_dir / f'{session_name}_timeseries.json'
    # Chỉ lưu các fields serializable
    serializable_ts = []
    for r in ts:
        serializable_ts.append({k: v for k, v in r.items()})
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_ts, f, indent=2, ensure_ascii=False)
    print(f"  ✅ Saved: {json_path.name}")
    
    return metrics, result


def main():
    parser = argparse.ArgumentParser(description='TSII Thesis Analysis — Nhóm 2 + 3')
    parser.add_argument('--video', type=str, help='Đường dẫn tới 1 file video')
    parser.add_argument('--video-dir', type=str, help='Thư mục chứa nhiều video')
    args = parser.parse_args()
    
    # Xác định danh sách video
    videos = []
    if args.video:
        p = Path(args.video)
        if p.exists():
            videos.append(p)
        else:
            print(f"❌ Không tìm thấy file: {args.video}")
            return
    elif args.video_dir:
        d = Path(args.video_dir)
        videos = sorted(d.glob('*.mp4'))
        if not videos:
            print(f"❌ Không tìm thấy video trong: {args.video_dir}")
            return
    else:
        # Mặc định: tìm video trong project root
        default_video = PROJECT_ROOT / "172.17.0.254_24_20260619104540577_2.mp4"
        if default_video.exists():
            videos.append(default_video)
        else:
            print("❌ Không tìm thấy video mặc định. Dùng --video hoặc --video-dir")
            return
    
    print(f"\n{'╔' + '═'*58 + '╗'}")
    print(f"║  TSII THESIS ANALYSIS                                    ║")
    print(f"║  Nhóm 2: Phân tích theo Session                          ║")
    print(f"║  Nhóm 3: So sánh với Baseline                            ║")
    print(f"{'╚' + '═'*58 + '╝'}")
    print(f"\n  📁 Số video: {len(videos)}")
    
    # Tạo output directory
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  📂 Output: {out_dir}")
    
    # Load YOLO model
    print(f"\n  🤖 Loading YOLO model: {YOLO_MODEL_PATH}")
    yolo_model = load_yolo_model(YOLO_MODEL_PATH)
    if yolo_model is None:
        print("❌ Không thể load YOLO model!")
        return
    print("  ✅ YOLO model loaded!")
    
    # Xử lý từng video
    all_metrics = []
    all_results = {}
    
    for idx, video_path in enumerate(videos):
        session_name = f"S{idx+1:02d}"
        metrics, result = process_single_session(video_path, session_name, yolo_model, out_dir)
        
        if metrics:
            all_metrics.append(metrics)
            all_results[session_name] = result
    
    # Sinh bảng tổng hợp
    if all_metrics:
        summary_df = pd.DataFrame(all_metrics)
        
        # Reorder columns cho đẹp
        col_order = ['Session', 'Duration', 'Students', 'TSII_final', 'TSII_mean', 'TSII_std',
                     'I_distance_mean', 'I_attention_mean', 'C_tau_mean',
                     'interaction_time_pct', 'n_gap', 'distribution_cv', 'd_nearest_mean']
        col_order = [c for c in col_order if c in summary_df.columns]
        summary_df = summary_df[col_order]
        
        csv_path = out_dir / 'session_summary.csv'
        summary_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*60}")
        print(f"  📋 BẢNG TỔNG HỢP SESSION")
        print(f"{'='*60}")
        print(summary_df.to_string(index=False))
        print(f"\n  ✅ Saved: {csv_path.name}")
    
    # Sinh boxplot nếu có nhiều session
    if len(all_results) >= 1:
        # Tạo dict đúng format cho boxplot
        boxplot_data = {}
        for name, result in all_results.items():
            # Lấy timeseries từ kết quả đã lưu
            ts = result.get('timeseries', [])
            boxplot_data[name] = {'timeseries': ts}
        plot_boxplot_sessions(boxplot_data, out_dir)
    
    print(f"\n{'╔' + '═'*58 + '╗'}")
    print(f"║  ✅ HOÀN TẤT! Tất cả kết quả lưu tại:                   ║")
    print(f"║  {str(out_dir):<57s}║")
    print(f"{'╚' + '═'*58 + '╝'}")


if __name__ == '__main__':
    main()
