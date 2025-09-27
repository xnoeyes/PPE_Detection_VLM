import numpy as np
from scipy.spatial import distance
import cv2

def get_head_box(kpts):
    """
    kpts: numpy array (18,3)  # [x,y,conf] for each keypoint
    return: [cx, cy, w, h, theta] or None
    """

    def make_box(points):
        rect = cv2.minAreaRect(np.array(points, dtype=np.float32))
        (cx, cy), (w, h), theta = rect
        return [cx, cy, w, h, theta]

    x_nose, y_nose, c_nose = kpts[0]
    x_LEar, y_LEar, c_LEar = kpts[3]
    x_REar, y_REar, c_REar = kpts[4]

    # Case 1: 양쪽 귀 + 코
    if c_LEar > 0 and c_REar > 0 and c_nose > 0:
        theta = -np.degrees(np.arctan2(y_LEar - y_REar, x_LEar - x_REar))
        xm = (x_LEar + x_REar) / 2
        ym = (y_LEar + y_REar) / 2
        dist = distance.euclidean([x_LEar, y_LEar], [x_REar, y_REar])
        L = 1.2 * dist
        x0 = xm - L/2 * np.cos(np.radians(theta))
        y0 = ym + L/2 * np.sin(np.radians(theta))
        x1 = xm + L/2 * np.cos(np.radians(theta))
        y1 = ym - L/2 * np.sin(np.radians(theta))
        x2 = x1 - L * np.sin(np.radians(theta))
        y2 = y1 - L * np.cos(np.radians(theta))
        x3 = x0 - L * np.sin(np.radians(theta))
        y3 = y0 - L * np.cos(np.radians(theta))
        return make_box([[x0,y0],[x1,y1],[x2,y2],[x3,y3]])

    # Case 2: 양쪽 귀만
    if c_LEar > 0 and c_REar > 0:
        theta = -np.degrees(np.arctan2(y_LEar - y_REar, x_LEar - x_REar))
        xm = (x_LEar + x_REar) / 2
        ym = (y_LEar + y_REar) / 2
        dist = distance.euclidean([x_LEar, y_LEar], [x_REar, y_REar])
        L = 1.2 * dist
        x0 = xm - L/2 * np.cos(np.radians(theta))
        y0 = ym + L/2 * np.sin(np.radians(theta))
        x1 = xm + L/2 * np.cos(np.radians(theta))
        y1 = ym - L/2 * np.sin(np.radians(theta))
        x2 = x1 - L * np.sin(np.radians(theta))
        y2 = y1 - L * np.cos(np.radians(theta))
        x3 = x0 - L * np.sin(np.radians(theta))
        y3 = y0 - L * np.cos(np.radians(theta))
        return make_box([[x0,y0],[x1,y1],[x2,y2],[x3,y3]])

    # Case 3: 왼귀 + 코
    if c_LEar > 0 and c_nose > 0:
        theta = -np.degrees(np.arctan2(y_LEar - y_nose, x_LEar - x_nose))
        L = 1.5 * distance.euclidean([x_LEar, y_LEar], [x_nose, y_nose])
        x0, y0 = x_nose, y_nose
        x1 = x0 + L*np.cos(np.radians(theta))
        y1 = y0 - L*np.sin(np.radians(theta))
        x2 = x1 - L*np.sin(np.radians(theta))
        y2 = y1 - L*np.cos(np.radians(theta))
        x3 = x0 - L*np.sin(np.radians(theta))
        y3 = y0 - L*np.cos(np.radians(theta))
        return make_box([[x0,y0],[x1,y1],[x2,y2],[x3,y3]])

    # Case 4: 오른귀 + 코
    if c_REar > 0 and c_nose > 0:
        theta = -np.degrees(np.arctan2(y_REar - y_nose, x_REar - x_nose))
        L = 1.5 * distance.euclidean([x_REar, y_REar], [x_nose, y_nose])
        x0, y0 = x_nose, y_nose
        x1 = x0 - L*np.cos(np.radians(theta))
        y1 = y0 + L*np.sin(np.radians(theta))
        x2 = x1 - L*np.sin(np.radians(theta))
        y2 = y1 - L*np.cos(np.radians(theta))
        x3 = x0 - L*np.sin(np.radians(theta))
        y3 = y0 - L*np.cos(np.radians(theta))
        return make_box([[x0,y0],[x1,y1],[x2,y2],[x3,y3]])

    return None
