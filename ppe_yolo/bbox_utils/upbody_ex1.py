import numpy as np
from scipy.spatial import distance

# COCO indices
LS, RS, LH, RH = 5, 6, 11, 12  # LShoulder, RShoulder, LHip, RHip

def get_upbody_box(
    kpts: np.ndarray,
    # 축정렬 전용 하이퍼파라미터
    height_scale: float = 1.00,   # 세로 여유(축정렬에서는 보통 1.0 권장)
    width_scale:  float = 1.00,   # 가로 여유
    axis_scale_mult: float = 1.02,# 최종 크기에 소폭 여유(2%)
    axis_target_ar: float = 0.78, # 목표 종횡비 w/h ≈ 0.75~0.80 권장
    # 세로 과확장 방지 (neck–pelvis 거리 기준)
    min_h_ratio: float = 1.00,    # 최소 = torso_height
    max_h_ratio: float = 1.25     # 최대 = 1.25 * torso_height
):
    """
    kpts: numpy array (>=13,3)  # [x,y,conf]
    return: [cx, cy, w, h, theta=0.0]  (축정렬 박스)
    """
    if kpts is None or kpts.ndim != 2 or kpts.shape[1] < 3:
        return None

    # 읽기
    x_LS, y_LS, c_LS = kpts[LS]
    x_RS, y_RS, c_RS = kpts[RS]
    x_LH, y_LH, c_LH = kpts[LH]
    x_RH, y_RH, c_RH = kpts[RH]

    have_LS, have_RS = (c_LS > 0), (c_RS > 0)
    have_LH, have_RH = (c_LH > 0), (c_RH > 0)

    # 최소 2점 이상 필요
    if sum([have_LS, have_RS, have_LH, have_RH]) < 2:
        return None

    pts = []
    if have_LS: pts.append([x_LS, y_LS])
    if have_RS: pts.append([x_RS, y_RS])
    if have_LH: pts.append([x_LH, y_LH])
    if have_RH: pts.append([x_RH, y_RH])
    pts = np.asarray(pts, dtype=float)
    if pts.size == 0:
        return None

    # 기본 축정렬 박스
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    w_raw = max(1.0, xmax - xmin)
    h_raw = max(1.0, ymax - ymin)

    # neck & pelvis가 있으면 상체 높이 추정
    if (have_LS and have_RS):
        neck = np.array([(x_LS + x_RS) / 2.0, (y_LS + y_RS) / 2.0], float)
    elif (have_LH and have_RH):
        neck = np.array([(x_LH + x_RH) / 2.0, (y_LH + y_RH) / 2.0], float)
    else:
        neck = np.array([cx, cy], float)

    if (have_LH and have_RH):
        pelvis = np.array([(x_LH + x_RH) / 2.0, (y_LH + y_RH) / 2.0], float)
        torso_height = float(np.hypot(*(pelvis - neck)))
    else:
        # 골반이 없으면 어깨폭으로 추정
        if have_LS and have_RS:
            shoulder_width = float(np.hypot(x_RS - x_LS, y_RS - y_LS))
            torso_height = max(1.0, shoulder_width * 1.20)
        else:
            torso_height = max(1.0, h_raw)

    # 1) 종횡비 보정 (사람형 비율로 맞춤)
    w_adj, h_adj = w_raw, h_raw
    if (w_raw / h_raw) > axis_target_ar:
        h_adj = w_raw / axis_target_ar
    else:
        w_adj = h_raw * axis_target_ar

    # 2) 여유 적용
    w_pre = w_adj * max(1.0, width_scale)  * axis_scale_mult
    h_pre = h_adj * max(1.0, height_scale) * axis_scale_mult

    # 3) 세로 과확장 클램프 (neck–pelvis 실거리 기반)
    h_min = torso_height * min_h_ratio
    h_max = torso_height * max_h_ratio
    h = float(np.clip(h_pre, min(h_adj, h_min), max(h_adj, h_max)))

    w = float(w_pre)
    return [float(cx), float(cy), float(w), float(h), 0.0]
