import streamlit as st
import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from core.homography import px_to_m_homo, H
from core.config import DEFAULT_D_THRESHOLD
from core.data_resolver import resolve_session_data

def render_sandbox_panel(key_prefix=""):
    sim_col1, sim_col2 = st.columns([1, 1.2])
    with sim_col1:
        st.markdown("#### ⚙️ Coordinate Setup (Meters)")
        st.write("**📍 Teacher:**")
        sb_tx = st.slider("X_T (meters):", -5.0, 15.0, 3.5, 0.1, key=f"{key_prefix}sandbox_tx")
        sb_ty = st.slider("Y_T (meters):", 0.0, 15.0, 1.0, 0.1, key=f"{key_prefix}sandbox_ty")

        st.write("**📍 Student:**")
        sb_sx = st.slider("X_S (meters):", -5.0, 15.0, 3.5, 0.1, key=f"{key_prefix}sandbox_sx")
        sb_sy = st.slider("Y_S (meters):", 0.0, 15.0, 4.5, 0.1, key=f"{key_prefix}sandbox_sy")

        st.markdown("---")
        st.markdown("**📋 Quick check table for 3 standard cases:**")
        st.markdown("""
| Student Pos | ΔY | Expected θ | Expected I_angle |
|---|---|---|---|
| Straight ahead | +d | 0° | 1.0 |
| Same level | 0 | 90° | 0.0 (dead zone) |
| Behind back | -d | 180° | ~0 |
        """)

    with sim_col2:
        st.markdown("#### 📊 Formula Validation Results")

        # Công thức 1: distance d_i
        d_val = math.sqrt((sb_sx - sb_tx)**2 + (sb_sy - sb_ty)**2)
        d_val = max(d_val, 1e-6)

        # Công thức 2: góc θ_i = arccos(ΔY / d)
        delta_y   = sb_sy - sb_ty
        cos_val   = max(-1.0, min(1.0, delta_y / d_val))
        theta_deg = math.degrees(math.acos(cos_val))

        # Công thức 3: I_góc — hàm phân nhánh bậc hai
        if theta_deg <= 45.0:
            I_goc = 1.0 - (theta_deg / 135.0) ** 2
            zone_label = "🟢 Focus Zone (θ ≤ 45°)"
            zone_color = "#2ecc71"
        elif theta_deg <= 135.0:
            I_goc = 1.0 - (theta_deg / 135.0) ** 2
            zone_label = "🟡 Peripheral Vision Zone (45° < θ ≤ 135°)"
            zone_color = "#f1c40f"
        else:
            I_goc = 0.0
            zone_label = "🔴 Back Zone (θ > 135°)"
            zone_color = "#ff4757"

        tsii_instant = I_goc / 2.0

        # Metric cards
        c1, c2, c3 = st.columns(3)
        c1.metric("📏 d_i", f"{d_val:.3f} m")
        c2.metric("📐 θ_i", f"{theta_deg:.1f}°")
        c3.metric("🎯 Instant TSII", f"{tsii_instant:.4f}")

        st.markdown(f"""
        <div style='background:rgba(17,17,34,0.9);border:1px solid {zone_color};
                    border-radius:10px;padding:0.8rem;margin:0.5rem 0;'>
            <b>Perception Zone:</b> <span style='color:{zone_color};font-weight:bold;'>{zone_label}</span><br>
            ΔY_i = {delta_y:+.3f} m &nbsp;|&nbsp; cos(θ) = {cos_val:.4f}
        </div>
        """, unsafe_allow_html=True)

        # Hình không gian
        from matplotlib.patches import Wedge as MplWedge
        fig_sb, ax_sb = plt.subplots(figsize=(5.5, 5.5), facecolor='#0b0b14')
        ax_sb.set_facecolor('#111122')
        pad = max(d_val, 2.0) * 1.4
        focus_w = MplWedge((sb_tx, sb_ty), r=pad*0.85, theta1=270-45, theta2=270+45,
                            alpha=0.13, color='#2ecc71')
        dead_w  = MplWedge((sb_tx, sb_ty), r=pad*0.85, theta1=270+45, theta2=270-45+360,
                            alpha=0.07, color='#ff4757')
        ax_sb.add_patch(dead_w)
        ax_sb.add_patch(focus_w)
        # Mũi tên view direction +Y
        ax_sb.annotate('', xy=(sb_tx, sb_ty + pad*0.6), xytext=(sb_tx, sb_ty),
                       arrowprops=dict(arrowstyle='->', color='#00d2d3', lw=2))
        ax_sb.text(sb_tx+0.15, sb_ty+pad*0.35, "+Y (view direction)", color='#00d2d3', fontsize=8)
        # Teacher & Student
        ax_sb.scatter([sb_tx], [sb_ty], color='#ff6b81', s=220, zorder=6)
        ax_sb.text(sb_tx+0.15, sb_ty-0.35, f"T({sb_tx:.1f},{sb_ty:.1f})", color='#ff6b81', fontsize=9, weight='bold')
        ax_sb.scatter([sb_sx], [sb_sy], color=zone_color, s=180, zorder=6)
        ax_sb.text(sb_sx+0.15, sb_sy+0.15, f"S({sb_sx:.1f},{sb_sy:.1f})", color=zone_color, fontsize=9, weight='bold')
        ax_sb.annotate('', xy=(sb_sx, sb_sy), xytext=(sb_tx, sb_ty),
                       arrowprops=dict(arrowstyle='->', color=zone_color, lw=1.5, linestyle='dashed'))
        mid_x = (sb_tx + sb_sx)/2 + 0.15
        mid_y = (sb_ty + sb_sy)/2
        ax_sb.text(mid_x, mid_y, f"d={d_val:.2f}m\\nθ={theta_deg:.1f}°\\nI_att={I_goc:.3f}",
                   color='#e2e2e9', fontsize=8,
                   bbox=dict(boxstyle='round,pad=0.3', fc='#1a1a2e', ec='#444', alpha=0.85))
        ax_sb.set_xlim(sb_tx - pad, sb_tx + pad)
        ax_sb.set_ylim(sb_ty - pad*0.4, sb_ty + pad*1.1)
        ax_sb.set_aspect('equal', adjustable='box')
        ax_sb.set_xlabel("X (meters)", color='#8c8c9e', fontsize=9)
        ax_sb.set_ylabel("Y (meters, +downwards)", color='#8c8c9e', fontsize=9)
        ax_sb.tick_params(colors='#8c8c9e', labelsize=8)
        ax_sb.grid(color='#2c2c42', linestyle=':', alpha=0.4)
        ax_sb.set_title(f"Attention Index = {I_goc:.4f}  |  TSII = {tsii_instant:.4f}",
                        color='#00d2d3', fontsize=10, pad=8)
        st.pyplot(fig_sb)
        plt.close(fig_sb)

        # Bảng chi tiết từng thành phần đặt dưới đồ thị không gian
        comp_data = {
            "Parameter": [
                "Teacher Coords",
                "Student Coords",
                "d_i (distance)",
                "ΔY_i = y_S - y_T",
                "θ_i = arccos(ΔY/d) × 180/π",
                "I_att (attention index)"
            ],
            "Value": [
                f"({sb_tx:.2f}m, {sb_ty:.2f}m)",
                f"({sb_sx:.2f}m, {sb_sy:.2f}m)",
                f"{d_val:.4f} m",
                f"{delta_y:+.4f} m",
                f"{theta_deg:.2f}°",
                f"{I_goc:.4f}"
            ]
        }
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

    # Graph of function I_att(θ)
    st.markdown("---")
    st.markdown("#### 📈 Graph of function $I_{\\text{att}}(\\theta)$ — Quadratic Boundary Decay Function")
    theta_range = np.linspace(0, 180, 500)
    I_range = []
    for th in theta_range:
        if th <= 135.0:
            I_range.append(1.0 - (th / 135.0) ** 2)
        else:
            I_range.append(0.0)

    fig_curve, ax_curve = plt.subplots(figsize=(10, 3.5), facecolor='#0b0b14')
    ax_curve.set_facecolor('#111122')
    ax_curve.plot(theta_range, I_range, color='#00d2d3', lw=2.5, label='$I_{att}(θ)$')
    ax_curve.axvspan(45, 135, alpha=0.15, color='#ff4757', label='Dead zone [45°-135°]')
    ax_curve.axvspan(0,  45,  alpha=0.10, color='#2ecc71', label='Focus zone [0°-45°]')
    ax_curve.axvspan(135,180, alpha=0.08, color='#ffa502', label='Back zone [135°-180°]')
    ax_curve.axvline(theta_deg, color='#ffd32a', lw=2, linestyle='--', alpha=0.9)
    ax_curve.scatter([theta_deg], [I_goc], color='#ffd32a', s=120, zorder=7,
                     label=f'Current: θ={theta_deg:.1f}° → I_att={I_goc:.4f}')
    ax_curve.set_xlabel("θ_i (degrees)", color='#8c8c9e', fontsize=10)
    ax_curve.set_ylabel("$I_{att}$", color='#8c8c9e', fontsize=10)
    ax_curve.set_xlim(0, 180)
    ax_curve.set_ylim(-0.05, 1.05)
    ax_curve.tick_params(colors='#8c8c9e', labelsize=8)
    ax_curve.grid(color='#2c2c42', linestyle=':', alpha=0.4)
    ax_curve.legend(facecolor='#111122', edgecolor='#2c2c42', labelcolor='#e2e2e9', fontsize=8)
    st.pyplot(fig_curve)
    plt.close(fig_curve)

def render_sandbox_page():
    st.markdown("<h1 class='main-title'>🧪 TSII V3 Formula Sandbox</h1>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Interactive geometric sandbox for validating TSII coordinate, angle, and scoring formulas.</div>", unsafe_allow_html=True)
    render_sandbox_panel(key_prefix="mode_")
    st.stop()
