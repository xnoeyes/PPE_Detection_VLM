import cv2

def xyxy_to_rotated(box_xyxy, theta=0.0):
    xmin, ymin, xmax, ymax = box_xyxy
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    w = xmax - xmin
    h = ymax - ymin
    return [cx, cy, w, h, theta]

def iou_rotate(box_1, box_2):
    area1 = box_1[2] * box_1[3]
    area2 = box_2[2] * box_2[3]
    rect1 = ((box_1[0], box_1[1]), (box_1[2], box_1[3]), box_1[4])
    rect2 = ((box_2[0], box_2[1]), (box_2[2], box_2[3]), box_2[4])
    int_pts = cv2.rotatedRectangleIntersection(rect1, rect2)[1]
    
    if int_pts is not None:
        order_pts = cv2.convexHull(int_pts, returnPoints=True)
        int_area = cv2.contourArea(order_pts)
        iou = int_area / (area1 + area2 - int_area)
    else:
        iou = 0
    return iou
