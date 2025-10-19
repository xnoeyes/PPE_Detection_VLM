import numpy as np
from scipy.spatial import distance

# COCO indices
LS, RS, LH, RH = 5, 6, 11, 12  # LShoulder, RShoulder, LHip, RHip

def get_upbody_box(
    kpts: np.ndarray,
    height_scale: float = 1.30,     # 기본 1.30로 낮춤(과도 확장 방지)
    width_scale: float = 1.00,
    mode: str = "rotated",          # "rotated" | "axis" | "pca"
    # ↓ 과확장 방지 클램프(키포인트 거리 기준)
    min_h_ratio: float = 1.00,      # 최소 = torso_height
    max_h_ratio: float = 1.35,      # 최대 = 1.35 * torso_height
    # axis 모드용(확장 끄고 딱 붙게 보려면 1.0)
    axis_scale_mult: float = 1.00,
):
    """
    kpts: numpy array (>=13,3)  # [x,y,conf]
    return: [cx, cy, w, h, theta]  (theta in degrees, OpenCV RotatedRect 호환)
    """

    if kpts is None or kpts.ndim != 2 or kpts.shape[1] < 3:
        return None

    # Read points & conf
    x_LS, y_LS, c_LS = kpts[LS]
    x_RS, y_RS, c_RS = kpts[RS]
    x_LH, y_LH, c_LH = kpts[LH]
    x_RH, y_RH, c_RH = kpts[RH]

    have_LS = c_LS > 0
    have_RS = c_RS > 0
    have_LH = c_LH > 0
    have_RH = c_RH > 0

    have_shoulders = have_LS and have_RS
    have_hips = have_LH and have_RH

    # 가시 관절 최소 2개 없으면 중단
    if sum([have_LS, have_RS, have_LH, have_RH]) < 2:
        return None

    # 유틸
    def angle_deg(vec):
        return np.degrees(np.arctan2(vec[1], vec[0]))

    def safe_len(a, b):
        return float(distance.euclidean(a, b))

    pLS = np.array([x_LS, y_LS], dtype=float)
    pRS = np.array([x_RS, y_RS], dtype=float)
    pLH = np.array([x_LH, y_LH], dtype=float)
    pRH = np.array([x_RH, y_RH], dtype=float)

    # neck / pelvis (중앙점)
    if have_shoulders:
        neck = (pLS + pRS) / 2.0
        shoulder_width = safe_len(pLS, pRS)
    else:
        if have_hips:
            neck = (pLH + pRH) / 2.0
            shoulder_width = safe_len(pLH, pRH) * 0.8  # 보수적
        else:
            return None

    if have_hips:
        pelvis = (pLH + pRH) / 2.0
        torso_height = safe_len(neck, pelvis)
    else:
        pelvis = neck.copy()
        torso_height = shoulder_width * 1.20  # 어깨만 있을 때 세로 추정

    if torso_height < 1e-6 or shoulder_width < 1e-6:
        return None

    # -------------------------
    # case 판별 (1~4)
    # -------------------------
    case_id = None
    if have_shoulders and have_hips:
        case_id = 1
    elif have_shoulders and (not have_LH) and (not have_RH):
        case_id = 2
    elif have_LS and have_LH and (not have_RS) and (not have_RH):
        case_id = 3
    elif have_RS and have_RH and (not have_LS) and (not have_LH):
        case_id = 4
    else:
        # 혼합 가시 → rotated 일반식 또는 axis로 처리
        case_id = 1 if (have_shoulders and have_hips) else (2 if have_shoulders else None)
        if case_id is None:
            return None

    # -------------------------
    # mode별 동작
    # -------------------------

    # ========== axis (축정렬) ==========
    if mode == "axis":
        pts = []
        if have_LS: pts.append(pLS)
        if have_RS: pts.append(pRS)
        if have_LH: pts.append(pLH)
        if have_RH: pts.append(pRH)
        pts = np.array(pts, dtype=float)
        if pts.size == 0:
            return None

        xmin, ymin = pts.min(axis=0)
        xmax, ymax = pts.max(axis=0)
        cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0

        w_raw = max(1.0, (xmax - xmin))
        h_raw = max(1.0, (ymax - ymin))

        # 확장(너무 크면 IoU 떨어지므로 기본 1.0)
        w = w_raw * max(1.0, width_scale) * axis_scale_mult
        h_desired = h_raw * max(1.0, height_scale) * axis_scale_mult

        # 축정렬에서도 과확장 방지(목-골반 높이를 기준으로 참조 가능)
        h_min = torso_height * min_h_ratio
        h_max = torso_height * max_h_ratio
        # torso_height가 작게 잡히는 케이스 대비, 원시 h_raw도 함께 고려
        h = float(np.clip(h_desired, min(h_raw, h_min), max(h_raw, h_max)))

        return [float(cx), float(cy), float(w), float(h), 0.0]

    # ========== pca (4점 PCA 축) ==========
    if mode == "pca":
        pts = []
        if have_LS: pts.append(pLS)
        if have_RS: pts.append(pRS)
        if have_LH: pts.append(pLH)
        if have_RH: pts.append(pRH)
        pts = np.array(pts, dtype=float)
        if pts.shape[0] < 2:
            mode = "axis"  # 포인트 부족 → 회전 의미 없음
        else:
            mu = pts.mean(axis=0)
            X = pts - mu
            C = (X.T @ X) / max(1, X.shape[0] - 1)
            eigvals, eigvecs = np.linalg.eigh(C)
            v0 = eigvecs[:, np.argmax(eigvals)]          # 세로축(주성분)
            v1 = np.array([-v0[1], v0[0]], dtype=float)  # 가로축(직교)

            proj_v = X @ v0
            proj_u = X @ v1
            h_extent = (proj_v.max() - proj_v.min())
            w_extent = (proj_u.max() - proj_u.min())

            # 스케일 적용
            h_desired = max(1.0, h_extent * max(1.0, height_scale))
            w = max(1.0, w_extent * max(1.0, width_scale))

            # 세로 과확장 방지: torso_height 기반 클램프
            h_min = torso_height * min_h_ratio
            h_max = torso_height * max_h_ratio
            h = float(np.clip(h_desired, h_min, h_max))

            cx, cy = float(mu[0]), float(mu[1])
            angle = angle_deg(v0)
            theta = -angle + 90.0
            return [cx, cy, float(w), float(h), float(theta)]

    # ========== rotated (기본: 목–골반 축) ==========
    if mode == "rotated":
        if case_id == 1:
            # 어깨폭 = 가로, 세로 = (목-골반) * scale, 클램프 적용
            L_w = shoulder_width * max(1.0, width_scale)

            h_desired = torso_height * max(1.0, height_scale)
            h_min = torso_height * min_h_ratio
            h_max = torso_height * max_h_ratio
            L_h = float(np.clip(h_desired, h_min, h_max))

            # 중심
            cx, cy = (neck[0] + pelvis[0]) / 2.0, (neck[1] + pelvis[1]) / 2.0

            # 각도 보정(세로축이 height로 보이게)
            base = pelvis - neck
            theta = -angle_deg(base) + 90.0
            return [float(cx), float(cy), float(L_w), float(L_h), float(theta)]

        elif case_id == 2:
            # 어깨만 보임 → 세로를 어깨폭 기반 추정, 과확장 방지
            L_w = shoulder_width * max(1.0, width_scale)

            # 임시 torso 추정(어깨폭 기반) 후 클램프
            torso_guess = shoulder_width * 1.20
            h_desired = torso_guess * max(1.0, height_scale)
            h_min = torso_guess * min_h_ratio
            h_max = torso_guess * max_h_ratio
            L_h = float(np.clip(h_desired, h_min, h_max))

            cx = (x_LS + x_RS) / 2.0
            cy = (y_LS + y_RS) / 2.0 + L_h / 4.0  # 어깨 아래로 이동

            base = pRS - pLS
            theta = -angle_deg(base) + 90.0
            return [float(cx), float(cy), float(L_w), float(L_h), float(theta)]

        elif case_id == 3:
            # 왼쪽 어깨 + 왼쪽 골반
            dist_SH = safe_len(pLS, pLH)
            torso_guess = dist_SH

            h_desired = torso_guess * max(1.0, height_scale)
            h_min = torso_guess * min_h_ratio
            h_max = torso_guess * max_h_ratio
            L_h = float(np.clip(h_desired, h_min, h_max))

            L_w = dist_SH * 0.6 * max(1.0, width_scale)

            cx, cy = (x_LS + x_LH) / 2.0, (y_LS + y_LH) / 2.0
            base = pLH - pLS
            theta = -angle_deg(base) + 90.0
            return [float(cx), float(cy), float(L_w), float(L_h), float(theta)]

        elif case_id == 4:
            # 오른쪽 어깨 + 오른쪽 골반
            dist_SH = safe_len(pRS, pRH)
            torso_guess = dist_SH

            h_desired = torso_guess * max(1.0, height_scale)
            h_min = torso_guess * min_h_ratio
            h_max = torso_guess * max_h_ratio
            L_h = float(np.clip(h_desired, h_min, h_max))

            L_w = dist_SH * 0.6 * max(1.0, width_scale)

            cx, cy = (x_RS + x_RH) / 2.0, (y_RS + y_RH) / 2.0
            base = pRH - pRS
            theta = -angle_deg(base) + 90.0
            return [float(cx), float(cy), float(L_w), float(L_h), float(theta)]

    # 그 외
    return None
