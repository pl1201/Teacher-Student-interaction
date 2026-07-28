# -*- coding: utf-8 -*-
import os
import json
import random
import numpy as np
import cv2
from sklearn.cluster import DBSCAN

# Tệp lưu cấu hình homography mặc định
DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "homography_config.json"
)

def load_homography_config(filepath=DEFAULT_CONFIG_PATH):
    """
    Tải cấu hình homography tự động từ tệp JSON.
    Trả về (pts_pixel, pts_meter) nếu tồn tại, ngược lại trả về None.
    """
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            pts_pixel = np.array(data["pts_pixel"], dtype=np.float32)
            pts_meter = np.array(data["pts_meter"], dtype=np.float32)
            return pts_pixel, pts_meter
        except Exception as e:
            print(f"[WARN] Lỗi khi đọc file cấu hình homography: {e}")
    return None

def save_homography_config(pts_pixel, pts_meter, filepath=DEFAULT_CONFIG_PATH):
    """
    Lưu cấu hình homography mới vào tệp JSON.
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "pts_pixel": np.array(pts_pixel).tolist(),
            "pts_meter": np.array(pts_meter).tolist()
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"[INFO] Đã ghi cấu hình homography vào: {filepath}")
        return True
    except Exception as e:
        print(f"[ERROR] Không thể lưu cấu hình homography: {e}")
        return False

def cluster_seat_coordinates(accumulated_points, eps=40.0, min_samples=10):
    """
    Sử dụng DBSCAN để tự động phát hiện vị trí các ghế ngồi (cụm điểm mật độ cao)
    từ danh sách tọa độ học sinh thu thập được qua video.
    """
    if len(accumulated_points) < min_samples:
        return np.empty((0, 2), dtype=np.float32)
        
    X = np.array(accumulated_points, dtype=np.float32)
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    labels = db.labels_
    
    unique_labels = set(labels)
    centers = []
    
    for label in unique_labels:
        if label == -1:  # Bỏ qua các điểm nhiễu (học sinh đi lại ngoài hành lang)
            continue
        class_member_mask = (labels == label)
        xy = X[class_member_mask]
        # Sử dụng trung vị (median) để giảm thiểu tối đa sai số do nhiễu bboxes
        center = np.median(xy, axis=0)
        centers.append(center)
        
    return np.array(centers, dtype=np.float32)

def ransac_homography_fit(pts_px, pts_m, iterations=10000, threshold_m=0.8):
    """
    Thuật toán khớp lưới điểm RANSAC để tự động tìm ma trận Homography H phù hợp nhất
    giữa các cụm điểm phát hiện được (pixel) và cấu hình ghế ngồi lý thuyết (mét).
    """
    pts_px = np.array(pts_px, dtype=np.float32)
    pts_m = np.array(pts_m, dtype=np.float32)
    
    num_px = len(pts_px)
    num_m = len(pts_m)
    
    if num_px < 4 or num_m < 4:
        print(f"[WARN] Cần tối thiểu 4 điểm ở mỗi tập hợp để tính toán H. Có: Pixel={num_px}, Mét={num_m}")
        return None, 0, {}
        
    best_H = None
    best_inliers = 0
    best_mapping = {}
    
    for _ in range(iterations):
        # Chọn ngẫu nhiên 4 điểm từ mỗi tập hợp làm mẫu thử
        idx_px = random.sample(range(num_px), 4)
        idx_m = random.sample(range(num_m), 4)
        
        src = pts_px[idx_px]
        dst = pts_m[idx_m]
        
        # Tính ma trận Homography ứng viên
        H_cand, _ = cv2.findHomography(src, dst, 0)
        if H_cand is None:
            continue
            
        # Chiếu thử toàn bộ các điểm pixel sang hệ mét
        pts_px_homo = np.hstack([pts_px, np.ones((num_px, 1), dtype=np.float32)])
        projected = (H_cand @ pts_px_homo.T).T
        w = projected[:, 2:3]
        w[np.abs(w) < 1e-6] = 1e-6
        projected_m = projected[:, :2] / w
        
        # Đếm số lượng điểm khớp (inliers)
        inliers = 0
        mapping = {}
        matched_m = set()
        
        for i, pm in enumerate(projected_m):
            dists = np.linalg.norm(pts_m - pm, axis=1)
            closest_idx = np.argmin(dists)
            if dists[closest_idx] < threshold_m and closest_idx not in matched_m:
                inliers += 1
                matched_m.add(closest_idx)
                mapping[i] = closest_idx
                
        if inliers > best_inliers:
            best_inliers = inliers
            best_H = H_cand
            best_mapping = mapping
            
    # Tinh chỉnh lại ma trận H sử dụng toàn bộ các cặp điểm khớp (inliers)
    if best_inliers >= 4:
        src_points = []
        dst_points = []
        for px_idx, m_idx in best_mapping.items():
            src_points.append(pts_px[px_idx])
            dst_points.append(pts_m[m_idx])
        src_points = np.array(src_points, dtype=np.float32)
        dst_points = np.array(dst_points, dtype=np.float32)
        best_H, _ = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)
        
    return best_H, best_inliers, best_mapping
