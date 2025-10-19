import numpy as np
from scipy.spatial import distance

def get_upbody_box(kpts):
    """
    kpts: numpy array (18,3)  # [x,y,conf] for each keypoint
    return: [cx, cy, w, h, theta] or None
    """

    x_LShoulder, y_LShoulder, c_LShoulder = kpts[5]
    x_RShoulder, y_RShoulder, c_RShoulder = kpts[6]

    # neck은 따로 만듦
    x_neck = (x_LShoulder + x_RShoulder) / 2
    y_neck = (y_LShoulder + y_RShoulder) / 2

    x_LHip, y_LHip, c_LHip = kpts[11]
    x_RHip, y_RHip, c_RHip = kpts[12]

    visible = sum([c > 0 for (_, _, c) in [kpts[5], kpts[6], kpts[11], kpts[12]]])
    if visible < 2:
        return None

    # case1: 어깨, 골반 다 보임
    if c_LShoulder > 0 and c_RShoulder > 0 and c_LHip > 0 and c_RHip > 0:
        x_pelvis = (x_LHip + x_RHip) / 2
        y_pelvis = (y_LHip + y_RHip) / 2
        dist1 = distance.euclidean([x_LShoulder, y_LShoulder], [x_RShoulder, y_RShoulder])
        dist2 = distance.euclidean([x_neck, y_neck], [x_pelvis, y_pelvis])
        L_trans = 0.6 * dist2
        L_x = max(dist1, L_trans)
        L_y = dist2

        ang_1 = (y_neck - y_pelvis) / (x_neck - x_pelvis + 1e-6)
        theta = np.degrees(np.arctan(ang_1))
        if theta < 0: theta += 180

        return [ (x_neck + x_pelvis) / 2,
                 (y_neck + y_pelvis) / 2,
                 L_x, L_y, theta ]

    # case2: 어깨만 보임
    elif c_LShoulder > 0 and c_RShoulder > 0:
        dist = distance.euclidean([x_LShoulder, y_LShoulder], [x_RShoulder, y_RShoulder])
        L_x = dist
        L_y = dist / 0.6
        ang_2 = (y_RShoulder - y_LShoulder) / (x_RShoulder - x_LShoulder + 1e-6)
        theta = -np.degrees(np.arctan(ang_2))
        return [ (x_LShoulder + x_RShoulder) / 2,
                 (y_LShoulder + y_RShoulder) / 2,
                 L_x, L_y, theta ]

    # case3: 왼쪽 어깨 + 왼쪽 골반
    elif c_LShoulder > 0 and c_LHip > 0:
        dist = distance.euclidean([x_LShoulder, y_LShoulder], [x_LHip, y_LHip])
        L_y = dist
        L_x = dist * 0.6
        ang_2 = (y_LShoulder - y_LHip) / (x_LShoulder - x_LHip + 1e-6)
        theta = -np.degrees(np.arctan(ang_2))
        return [ (x_LShoulder + x_LHip) / 2,
                 (y_LShoulder + y_LHip) / 2,
                 L_x, L_y, theta ]

    # case4: 오른쪽 어깨 + 오른쪽 골반
    elif c_RShoulder > 0 and c_RHip > 0:
        dist = distance.euclidean([x_RShoulder, y_RShoulder], [x_RHip, y_RHip])
        L_y = dist
        L_x = dist * 0.6
        ang_2 = (y_RShoulder - y_RHip) / (x_RShoulder - x_RHip + 1e-6)
        theta = -np.degrees(np.arctan(ang_2))
        return [ (x_RShoulder + x_RHip) / 2,
                 (y_RShoulder + y_RHip) / 2,
                 L_x, L_y, theta ]

    else:
        return None
