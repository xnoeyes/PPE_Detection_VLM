# utils_iou.py

import torch


def bbox_iou(b1, b2, xywh=True, eps=1e-7):
    """
    Computes IoU for two sets of boxes.
    b1, b2: (N,4) tensors
    If xywh=True → boxes are in [cx,cy,w,h] format
    If xywh=False → boxes are [x1,y1,x2,y2] format
    """
    if xywh:
        # b1
        b1_x1 = b1[:, 0] - b1[:, 2] / 2
        b1_y1 = b1[:, 1] - b1[:, 3] / 2
        b1_x2 = b1[:, 0] + b1[:, 2] / 2
        b1_y2 = b1[:, 1] + b1[:, 3] / 2

        # b2
        b2_x1 = b2[:, 0] - b2[:, 2] / 2
        b2_y1 = b2[:, 1] - b2[:, 3] / 2
        b2_x2 = b2[:, 0] + b2[:, 2] / 2
        b2_y2 = b2[:, 1] + b2[:, 3] / 2

    else:
        # b1, b2 are already x1,y1,x2,y2
        b1_x1, b1_y1, b1_x2, b1_y2 = b1.unbind(dim=1)
        b2_x1, b2_y1, b2_x2, b2_y2 = b2.unbind(dim=1)

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    area1 = (b1_x2 - b1_x1).clamp(min=0) * (b1_y2 - b1_y1).clamp(min=0)
    area2 = (b2_x2 - b2_x1).clamp(min=0) * (b2_y2 - b2_y1).clamp(min=0)

    union = area1 + area2 - inter_area + eps
    iou = inter_area / union

    return iou
