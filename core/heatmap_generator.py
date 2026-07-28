# -*- coding: utf-8 -*-
import io
import math
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from scipy.ndimage import gaussian_filter


# --- Light Mode Palette (Nền trắng theo yêu cầu) ---
BG_COLOR    = '#FFFFFF'   # Nền trắng
GRID_COLOR  = '#E0E0E0'   # Viền lưới xám nhạt
TEXT_COLOR  = '#000000'   # Chữ đen
ACCENT      = '#000000'   # Đen nhấn


def _exp_weight(phi: float) -> float:
    """
    Chuyển điểm TSII phi → trọng số heatmap bằng hàm mũ.

    Ý tưởng:
      - phi ≈ 0   (đứng im, không tương tác) → weight ≈ exp(0)    ≈ 1   (mờ, gần như không hiện)
      - phi ≈ 0.5 (tương tác trung bình)     → weight ≈ exp(1.5)  ≈ 4.5
      - phi ≈ 1.0 (tương tác xuất sắc)       → weight ≈ exp(3.0)  ≈ 20  (bùng nổ)

    Kết quả: 1 giây tương tác cực mạnh áp đảo hoàn toàn 10–20 giây đứng im.
    """
    return math.exp(max(phi, 0.0) * 3.0)


def generate_heatmap_base64(
    trajectory,
    student_positions=None,
    width: float = 10.0,
    height: float = 8.0,
    resolution: float = 0.05,
    sigma: float = 4.0,
    pad_m: float = 0.5,
    arrow_interval: int = 10,
    save_path: str = None,
) -> str:
    """
    Tạo Interaction Heatmap kết hợp Trajectory (Dark Mode).

    Args:
        trajectory     : List[(x_m, y_m)] hoặc List[(x_m, y_m, phi_t)]
        student_positions: List[(sx_m, sy_m)]
        width          : Chiều rộng phòng học (m)
        height         : Chiều dài phòng học (m)
        resolution     : Kích thước ô lưới (m)
        sigma          : Độ mờ Gaussian blur
        arrow_interval : Vẽ mũi tên hướng di chuyển mỗi N bước
        save_path      : Đường dẫn để lưu file ảnh (vd: "heatmap.png"). Bỏ trống nếu không muốn lưu file.

    Returns:
        "data:image/png;base64,..." hoặc "" nếu không đủ dữ liệu
    """
    valid_points = [p for p in trajectory if p is not None and len(p) >= 2 and p[0] != -999.0]
    if len(valid_points) < 2:
        return ""

    xs = np.array([p[0] for p in valid_points], dtype=float)
    ys = np.array([p[1] for p in valid_points], dtype=float)

    # --- 0. Auto-fit bounds từ dữ liệu thực tế ---
    # Gộp cả tọa độ học sinh vào để tính bounds bao phủ toàn bộ
    all_x = list(xs)
    all_y = list(ys)
    if student_positions:
        all_x += [p[0] for p in student_positions]
        all_y += [p[1] for p in student_positions]

    x_min = min(all_x) - pad_m
    x_max = max(all_x) + pad_m
    y_min = min(all_y) - pad_m
    y_max = max(all_y) + pad_m

    # Đảm bảo khoảng tối thiểu 2m mỗi chiều để tránh lưới quá nhỏ
    if x_max - x_min < 2.0:
        cx = (x_min + x_max) / 2
        x_min, x_max = cx - 1.0, cx + 1.0
    if y_max - y_min < 2.0:
        cy = (y_min + y_max) / 2
        y_min, y_max = cy - 1.0, cy + 1.0

    view_w = x_max - x_min
    view_h = y_max - y_min

    # --- 1. Trọng số heatmap: hàm mũ của TSII ---
    weights = np.array([
        _exp_weight(p[2]) if len(p) > 2 else 1.0
        for p in valid_points
    ], dtype=float)

    # --- 2. Tính toán Lưới Mật độ (Isotropic Blur) ---
    # Dùng Histogram2D siêu mịn kết hợp Gaussian Filter
    # Cách này ưu việt hơn KDE ở chỗ: KDE có xu hướng ép dẹt blob thành hình elip (dựa theo ma trận phương sai dữ liệu).
    # Histogram2D + Blur sẽ đảm bảo mỗi điểm sinh ra một hình tròn mượt mà hoàn hảo.
    
    # Tạo lưới 5cm (resolution = 0.05m)
    grid_w = max(10, int(view_w / resolution))
    grid_h = max(10, int(view_h / resolution))
    
    # Tính Histogram
    heatmap, _, _ = np.histogram2d(
        xs, ys,
        bins=[grid_w, grid_h],
        range=[[x_min, x_max], [y_min, y_max]],
        weights=weights,
    )
    heatmap = heatmap.T # Transpose sang hệ tọa độ ảnh
    
    # Áp dụng Gaussian Filter với bán kính mờ siêu rộng (sigma ~ 12-15 pixel)
    from scipy.ndimage import gaussian_filter
    Z = gaussian_filter(heatmap, sigma=5.0)
    
    # Tạo lưới meshgrid cho contourf
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_w), 
        np.linspace(y_min, y_max, grid_h)
    )

    # --- 3. Chuẩn hóa về [0, 1] KẾT HỢP Ngưỡng Khởi Điểm ---
    z_max = Z.max()
    
    if z_max > 0:
        # Ngưỡng nhiệt thực tế để bản đồ đạt đỉnh 1.0 (màu đỏ rực)
        TARGET_MAX_HEAT = 0.5 
        
        # Mặc định ban đầu đỉnh nhiệt luôn khởi động ở mốc 0.2 (Xanh lá). 
        # Tăng dần lên tối đa 1.0 (Đỏ) khi nhiệt độ z_max chạm mốc TARGET_MAX_HEAT
        peak_color = max(0.2, min(1.0, z_max / TARGET_MAX_HEAT))
        
        Z = (Z / z_max) * peak_color
        z_max = peak_color

    # Mask các vùng dưới 2% đỉnh để giấu đi, trả lại nền trắng
    threshold = 0.02 * z_max if z_max > 0 else 0
    Z_masked = np.where(Z >= threshold, Z, np.nan)

    # --- 4. Vẽ biểu đồ 
    fig, ax = plt.subplots(figsize=(9, 6.5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    # Thang màu tùy chỉnh: Xanh lá nhạt -> Xanh lá -> Vàng -> Cam -> Đỏ
    import matplotlib.colors as mcolors
    custom_colors = ['#c8e6c9', '#81c784', '#fff176', '#ffb74d', '#e53935', '#b71c1c']
    cmap_hm = mcolors.LinearSegmentedColormap.from_list('custom_football', custom_colors)
    cmap_hm.set_bad(color=BG_COLOR, alpha=0)   # NaN = nền trắng

    if z_max > threshold:
        # Dùng contourf với 60 cấp độ từ threshold đến 1.0
        levels = np.linspace(threshold, 1.0, 60)
        im = ax.contourf(xx, yy, Z_masked, levels=levels, cmap=cmap_hm, alpha=0.75, extend='max')
    else:
        im = ax.imshow(np.zeros((10,10)), cmap=cmap_hm, vmin=0, vmax=1) # Dummpy plot nếu trống


    # --- 4. Không vẽ Trajectory (Chỉ giữ Heatmap và Marker) ---
    # User yêu cầu bỏ đường đi thô, chỉ giữ hiệu ứng blob mật độ.

    # Điểm END (vị trí hiện tại của GV)
    ax.plot(xs[-1], ys[-1], '*', color='#d63031', markersize=14,
            markeredgecolor='white', markeredgewidth=0.8,
            label='Lecturer (Current Position)', zorder=7)

    # --- 5. Vị trí học sinh ---
    if student_positions:
        sxs = [p[0] for p in student_positions]
        sys_ = [p[1] for p in student_positions]
        ax.scatter(
            sxs, sys_, c='#ffeaa7', edgecolors='#636e72',
            s=120, marker='s', label='Student Seats', zorder=6, linewidths=1.2,
        )
        for i, (sx, sy) in enumerate(student_positions):
            ax.text(sx, sy, str(i), color='#2d3436',
                    fontsize=8, ha='center', va='center',
                    fontweight='bold', zorder=8)

    # --- 6. Trang trí trục & tiêu đề Dark Mode (auto-fit) ---
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.invert_yaxis()

    ax.set_title('Interaction Map & Lecturer Guidance',
                 color=TEXT_COLOR, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Classroom Width (m)', color=TEXT_COLOR, fontsize=10)
    ax.set_ylabel('Classroom Length (m)',  color=TEXT_COLOR, fontsize=10)

    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.5, linestyle='-', alpha=0.8)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label('Interaction Activity Level',
                   color=TEXT_COLOR, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COLOR)
    cbar.outline.set_edgecolor(GRID_COLOR)

    # Legend
    leg = ax.legend(loc='lower right', fontsize=8, framealpha=0.8,
                    facecolor='#FFFFFF', edgecolor='#E0E0E0', labelcolor=TEXT_COLOR)

    # --- 7. Xuất Base64 ---
    buf = io.BytesIO()
    plt.tight_layout()

    if save_path:
        try:
            plt.savefig(save_path, format='png', dpi=130, facecolor=BG_COLOR, bbox_inches='tight')
            print(f"[Heatmap] Saved successfully to: {save_path}")
        except Exception as e:
            print(f"[Heatmap] Failed to save {save_path}: {e}")

    plt.savefig(buf, format='png', dpi=130, facecolor=BG_COLOR, bbox_inches='tight')
    plt.close(fig)

    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode('utf-8')
